//! The passes of the encoder that look at all areas of all superblocks at once: motion search in
//! each reference, and what each kind of prediction costs. Areas are the blocks that a superblock
//! can be divided into.
use crate::{
    Buffer, Context, MemoryUse, Result,
    context::{
        Commands, HOST_READ, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, TRANSFER_WRITE,
        barrier,
    },
    program::{Program, shader},
    stored::{Item, Pictures, Stored},
};
use ash::vk;
use av2_dsp::plane::Plane;
use std::ops::Range;
use std::sync::Arc;

/// How many kinds of prediction have costs: the best reference, the second best one, the
/// interpolation, the average of two references, and warps of the two best references.
pub const KINDS: usize = 6;

/// The costs of areas that were skipped
pub const UNKNOWN: f32 = 1e30;

const SUPERBLOCK: usize = 64;

/// How many samples around each plane are copies of the nearest ones, as in shaders/prediction.glsl
pub(crate) const BORDER: usize = 96;

/// A block in a superblock
#[derive(Clone, Copy, Debug)]
pub struct PlanArea {
    pub at: (usize, usize),
    pub size: (usize, usize),
    /// The index of an area around this one. The first area is a whole superblock.
    pub parent: usize,
}

/// Mirrors `Found` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Found {
    vector: i32,
    /// Without the bits for the reference. At least [`UNKNOWN`] if the area was skipped, because it
    /// is not worth it to divide the one around it.
    pub cost: f32,
}

impl Found {
    pub fn mv(&self) -> [i32; 2] {
        unpack(self.vector)
    }
}

/// Mirrors `Pair` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Pair {
    references: i32,
    vectors: [i32; 2],
}

impl Pair {
    /// The two references and their vectors
    pub fn get(&self) -> Option<([usize; 2], [[i32; 2]; 2])> {
        let references = [self.references & 15, self.references >> 4].map(|r| r as usize);
        (self.references >= 0).then(|| (references, self.vectors.map(unpack)))
    }
}

fn unpack(vector: i32) -> [i32; 2] {
    [(vector as i16).into(), vector >> 16]
}

pub(crate) fn pack([row, column]: [i32; 2]) -> i32 {
    row & 0xffff | column << 16
}

/// Mirrors `Warp` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Warp {
    pub reference: i32,
    pub bits: f32,
    moved: i32,
    model: [i32; 2],
}

impl Warp {
    /// The movement of the center in samples, in y and in x
    pub fn moved(&self) -> [f32; 2] {
        unpack(self.moved).map(|v| v as f32 / 8.0)
    }

    /// How the movement in x and in y changes with the distances from the center in x and y
    pub fn model(&self) -> [f32; 4] {
        let [[a, b], [c, d]] = self.model.map(unpack);
        [a, b, c, d].map(|v| v as f32 / 64.0)
    }
}

/// Mirrors `Numbers` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PlanNumbers {
    /// Quantizer steps by the logarithms of width and height less 2, plane, and DC or AC
    pub steps: [[[[f32; 2]; 3]; 5]; 5],
    pub weights: [f32; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    /// How many absolute errors a bit is worth
    pub lambda_root: f32,
    /// The bits for references
    pub single_bits: [f32; 8],
    pub tip_bits: f32,
    pub pair_bits: [[f32; 8]; 8],
    /// 1 for references that are shown before the picture
    pub past: [f32; 8],
    /// How many bits intra modes take besides their coefficients, and the most that they may cost
    /// compared to motion. The costs of others are not found.
    pub intra_bits: f32,
    pub intra_most: f32,
    /// The fewest bits that it takes to divide an area
    pub divided_bits: f32,
    /// Areas get no warp if their squared error without one is worth fewer bits.
    pub warp_bits: f32,
    /// References are not tried in an area if they cost this times as much as the best one in the
    /// area around it.
    pub most_loss: f32,
    /// Areas are skipped after the motion search if the best division with them costs more than the
    /// best one by this part of the cost of the area.
    pub select_margin: f32,
}

/// A way to divide an area: its bits, and the up to four areas that are its parts
pub type PlanWay = (f32, Vec<usize>);

/// What a plan consists of
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    All,
    /// Only a vector in each reference
    Vectors,
    /// Vectors, and as the first `costs` of each area but the first of a superblock the transformed
    /// differences to intra modes, to the first reference, to the second and to their average.
    /// These areas have 16x16 samples, and only the first two references count.
    Needs,
}

pub struct PlanInput<'a> {
    /// The source, the references, and the interpolation between them if there is one. There are
    /// none for a key frame. They have three planes, or only luma if only vectors are needed.
    pub pictures: &'a [&'a [Plane]],
    /// Where the device keeps those that come again. It can have fewer than `pictures`, which have all
    /// their planes then.
    pub stored: &'a [Option<&'a Stored>],
    /// About the decoded picture, if it is known. Intra modes predict from this instead of the
    /// source.
    pub decoded: Option<&'a [Plane]>,
    /// The last reference is then the interpolation between two of the others.
    pub tip: Option<&'a TipInput>,
    pub bit_depth: u32,
    /// Parents come first, and areas with fewer areas around them.
    pub areas: &'a [PlanArea],
    /// The ways to divide each area if unlikely ones are to be skipped, otherwise none
    pub ways: &'a [Vec<PlanWay>],
    pub numbers: &'a PlanNumbers,
    /// Vectors are multiples of this, in units of 1/8 sample.
    pub step: i32,
    pub wanted: Wanted,
    /// The superblocks that are done one after the other, in the order of their numbers
    pub parts: &'a [Range<usize>],
}

/// What the interpolation between two references needs
pub struct TipInput {
    /// The indices of the references, without the picture itself
    pub references: [usize; 2],
    /// The movement to both for each block of 16x16 luma samples, in units of 1/8 sample
    pub vectors: Vec<[[i32; 2]; 2]>,
}

/// The results for each superblock of a part and area
pub struct PlanOutput<'a> {
    /// The interpolation, with the first part
    pub tip: Option<[Plane; 3]>,
    /// The vectors that the search begins with, for each superblock and reference
    pub starts: Vec<[[i32; 2]; 2]>,
    /// For each reference
    pub found: &'a [Found],
    pub pairs: &'a [Pair],
    pub costs: &'a [[f32; KINDS]],
    /// For the two best references
    pub warps: &'a [[Warp; 2]],
    /// Of luma and of chroma
    pub intra_costs: &'a [[f32; 2]],
}

/// How many samples a plane has with its borders
pub(crate) fn len_with_border(plane: &Plane) -> usize {
    (plane.width + 2 * BORDER) * (plane.height + 2 * BORDER)
}

/// Copies planes with their borders to `out`, one after the other. The threads are not those of
/// rayon: the caller has a pass, and other tasks of these could wait for it.
pub(crate) fn copy_with_borders(planes: &[&Plane], mut out: &mut [u16]) {
    let mut parts = Vec::new();
    for &plane in planes {
        let (own, rest) = out.split_at_mut(len_with_border(plane));
        parts.push((plane, own));
        out = rest;
    }
    std::thread::scope(|scope| {
        for (plane, own) in parts {
            scope.spawn(move || copy_with_border(plane, own));
        }
    });
}

/// The planes in `samples`, which have the sizes of others and borders
fn without_borders(like: &[Plane], mut samples: &[u16]) -> [Plane; 3] {
    std::array::from_fn(|i| {
        let (own, rest) = samples.split_at(len_with_border(&like[i]));
        samples = rest;
        let mut plane = Plane::new(like[i].width, like[i].height);
        let rows = own.chunks_exact(plane.width + 2 * BORDER).skip(BORDER).take(plane.height);
        for (out, row) in plane.data.chunks_exact_mut(plane.stride).zip(rows) {
            out[..plane.width].copy_from_slice(&row[BORDER..][..plane.width]);
        }
        plane
    })
}

fn copy_with_border(plane: &Plane, out: &mut [u16]) {
    let stride = plane.width + 2 * BORDER;
    for (y, out) in out.chunks_exact_mut(stride).enumerate() {
        let row = plane.row(y.saturating_sub(BORDER).min(plane.height - 1));
        out[..BORDER].fill(row[0]);
        out[BORDER..][..plane.width].copy_from_slice(&row[..plane.width]);
        out[BORDER + plane.width..].fill(row[plane.width - 1]);
    }
}

/// The ways for shaders/plan_select.comp
fn table_of_ways(ways: &[Vec<PlanWay>]) -> Vec<u32> {
    const ENTRIES: usize = 32;
    const NONE: usize = 0xffff;
    // Areas with no ways are level 0, and others come after all their parts.
    let mut levels = vec![0; ways.len()];
    loop {
        let level = |ways: &Vec<PlanWay>| {
            let parts = ways.iter().flat_map(|(_, parts)| parts);
            parts.map(|&part| levels[part] + 1).max().unwrap_or(0)
        };
        let new: Vec<usize> = ways.iter().map(level).collect();
        if new == levels {
            break;
        }
        levels = new;
    }
    let count = levels.iter().max().map_or(0, |last| last + 1);
    assert!(count + 2 <= ENTRIES && ways.len() <= 512);
    let mut table = vec![count as u32, 0];
    let mut entries = Vec::new();
    let mut lists = Vec::new();
    for level in 0..count {
        for (area, ways) in ways.iter().enumerate().filter(|(area, _)| levels[*area] == level) {
            let first = ENTRIES + 2 * levels.len() + lists.len();
            entries.extend([area as u32, (first | ways.len() << 24) as u32]);
            for (bits, parts) in ways {
                assert!(parts.len() <= 4);
                let part = |i: usize| parts.get(i).copied().unwrap_or(NONE) as u32;
                lists.extend([bits.to_bits(), part(0) | part(1) << 16, part(2) | part(3) << 16]);
            }
        }
        table.push(entries.len() as u32 / 2);
    }
    table.resize(ENTRIES, 0);
    table.into_iter().chain(entries).chain(lists).collect()
}

#[derive(Default)]
struct Buffers {
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
    ways: Staged<u32>,
    starts: Staged<[i32; 2]>,
    small: Option<Buffer<u16>>,
    numbers: Staged<PlanNumbers>,
    found: Staged<Found>,
    /// For each of `found`
    errors: Option<Buffer<f32>>,
    pairs: Staged<Pair>,
    costs: Staged<[f32; KINDS]>,
    intra_costs: Staged<[f32; 2]>,
    warps: Staged<[Warp; 2]>,
    projected: Staged<[i32; 2]>,
    tip: Option<Buffer<u16>>,
}
pub struct PlanPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    pictures: Pictures,
    submission: Submission,
}

impl PlanPass {
    fn program(context: &Arc<Context>, depth: u32) -> Result<Program> {
        let rounds = ["K_RA", "K_RB"].map(|name| std::env::var(name).ok().and_then(|v| v.parse().ok()));
        let rounds = [rounds[0].unwrap_or(3), rounds[1].unwrap_or(6)];
        let shaders: [(_, &[u32]); 12] = [
            (shader!("plan_motion"), &[0, depth, rounds[0], rounds[1]]),
            (shader!("plan_motion"), &[1, depth, 3, 6]),
            (shader!("plan_warp"), &[depth]),
            (shader!("plan_cost"), &[KINDS as u32, depth]),
            (shader!("plan_intra"), &[depth]),
            (shader!("plan_start"), &[0]),
            (shader!("plan_start"), &[1]),
            (shader!("plan_start"), &[2]),
            (shader!("plan_tip"), &[0, depth]),
            (shader!("plan_tip"), &[1, depth]),
            (shader!("plan_need"), &[KINDS as u32, depth]),
            (shader!("plan_select"), &[]),
        ];
        Program::new(context, 14, 28, &shaders)
    }

    /// Compiles the shaders for a bit depth, which otherwise the first frame does.
    pub fn load(context: &Arc<Context>, depth: u32) -> Result<()> {
        Self::program(context, depth).map(drop)
    }

    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            program: None,
            buffers: Buffers::default(),
            pictures: Pictures::new(context)?,
            submission: Submission::new(context)?,
        })
    }

    /// Passes the results of each of the parts to `finish` as soon as they are known.
    pub fn run(
        &mut self,
        input: &PlanInput,
        mut finish: impl FnMut(Range<usize>, PlanOutput),
    ) -> Result<()> {
        let t = crate::timers::now();
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            self.program = Some((depth, Self::program(&context, depth)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let source = &input.pictures[0][0];
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let superblocks = columns * rows;
        // With the interpolation
        let count_pictures = input.pictures.len() + usize::from(input.tip.is_some());
        let references = count_pictures - 1;
        let count = superblocks * input.areas.len();

        let buffers = &mut self.buffers;
        let mut items = Vec::new();
        for (i, planes) in input.pictures.iter().enumerate() {
            let used = if input.wanted == Wanted::All { planes.len() } else { 1 };
            items.push(Item { planes, used, stored: input.stored.get(i).copied().flatten() });
        }
        items.extend(input.decoded.map(|planes| Item { planes, used: planes.len(), stored: None }));
        let len_tip = match input.tip {
            Some(_) => input.pictures[0].iter().map(len_with_border).sum(),
            None => 0,
        };
        let mut loaded = self.pictures.load(&context, &items, len_tip)?;
        // It takes the place after the references, and is as large as the picture.
        let tip_start = loaded.end;
        if input.tip.is_some() {
            assert!(input.decoded.is_none() && input.pictures[0].len() == 3);
            let layouts = (0..3).map(|i| {
                let [first, rest @ ..] = loaded.layouts[i];
                [first + tip_start as u32, rest[0], rest[1], rest[2]]
            });
            let layouts: Vec<[u32; 4]> = layouts.collect();
            loaded.layouts.extend(layouts);
        }
        let layouts = &loaded.layouts;
        let layouts = buffers.layouts.upload(&context, layouts)?;
        let areas = input.areas.iter().map(|area| {
            let bytes = [area.at.0, area.at.1, area.size.0, area.size.1].map(|v| v as u8);
            [u32::from_le_bytes(bytes), area.parent as u32]
        });
        let areas: Vec<[u32; 2]> = areas.collect();
        let area_buffer = buffers.areas.upload(&context, &areas)?;
        let ways = buffers.ways.upload(&context, &table_of_ways(input.ways))?;
        // A quarter of the width and height, with a border
        let small_size = (source.width / 4 + BORDER / 2) * (source.height / 4 + BORDER / 2);
        let count_small = small_size * count_pictures;
        let small =
            Buffer::reserve(&mut buffers.small, &context, count_small, MemoryUse::Device)?.raw;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        let result = MemoryUse::Readback;
        let starts = buffers.starts.reserve(&context, superblocks * references, result)?;
        let found = buffers.found.reserve(&context, count * references, result)?;
        let count_errors = count * references;
        let errors =
            Buffer::reserve(&mut buffers.errors, &context, count_errors, MemoryUse::Device)?.raw;
        let pairs = buffers.pairs.reserve(&context, count, result)?;
        let costs = buffers.costs.reserve(&context, count, result)?;
        let modes = buffers.intra_costs.reserve(&context, count, result)?;
        let warps = buffers.warps.reserve(&context, count, result)?;
        let projected = input.tip.iter().flat_map(|tip| &tip.vectors).map(|mvs| mvs.map(pack));
        // Buffers are never empty.
        let projected: Vec<[i32; 2]> = projected.chain([[0; 2]]).collect();
        let projected = buffers.projected.upload(&context, &projected)?;
        let tip_host = Buffer::reserve(&mut buffers.tip, &context, len_tip, result)?;
        program.set_buffers(&[
            loaded.samples,
            layouts.device,
            area_buffer.device,
            starts.device,
            numbers.device,
            found.device,
            pairs.device,
            costs.device,
            warps.device,
            modes.device,
            small,
            projected.device,
            errors,
            ways.device,
        ]);

        // The areas with the same number of areas around them do not need each other.
        let mut depths = Vec::with_capacity(areas.len());
        for (i, area) in input.areas.iter().enumerate() {
            depths.push(if i == 0 { 0 } else { depths[area.parent] + 1 });
        }
        let levels: Vec<usize> = depths.chunk_by(|a, b| a == b).map(|level| level.len()).collect();
        // Without references, only the intra modes have results.
        let has_all = references > 0 && input.wanted == Wanted::All;
        let has_intra = input.wanted == Wanted::All;
        let has_needs = references > 0 && input.wanted == Wanted::Needs;
        // The values of some superblocks, if there are `each` for each area
        let values = |part: &Range<usize>, each: usize| {
            part.start * areas.len() * each..part.end * areas.len() * each
        };
        let starts_of = |part: &Range<usize>| part.start * references..part.end * references;
        crate::timers::span("plan-upload", t);
        self.submission.reset()?;
        let mut points = Vec::new();
        let names = std::cell::RefCell::new(Vec::<String>::new());
        for (i, part) in input.parts.iter().enumerate() {
            let after = if i == 0 { &loaded.after[..] } else { &[] }.iter().copied();
            let point = self.submission.submit(0, after, |commands: Commands| {
                let push = [
                    0,
                    areas.len() as i32,
                    references as i32,
                    input.tip.is_some().into(),
                    columns as i32,
                    input.step,
                    if input.decoded.is_some() { 3 * count_pictures as i32 } else { 0 },
                ];
                let wait = || barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                let mark = |name: &str| {
                    let mut names = names.borrow_mut();
                    context.write_timestamp(commands, 16 + names.len() as u32);
                    names.push(name.into());
                };
                mark("begin");
                if i == 0 {
                    loaded.record(&context, commands);
                    layouts.to_device(&context, commands);
                    area_buffer.to_device(&context, commands);
                    ways.to_device(&context, commands);
                    numbers.to_device(&context, commands);
                    projected.to_device(&context, commands);
                }
                program.push(commands, 0, &push);
                mark("load");
                if let Some(tip) = input.tip.filter(|_| i == 0) {
                    let [a, b] = tip.references;
                    for step in 0..2 {
                        program.bind(commands, 8 + step);
                        for (plane, size) in input.pictures[0].iter().enumerate() {
                            program.push(commands, 0, &[(plane | a << 4 | b << 8) as i32]);
                            let (width, height) = (size.width, size.height);
                            let size = match step {
                                0 => (width / 4, height / 4),
                                _ => (width / 2 + BORDER, height + 2 * BORDER),
                            };
                            program.dispatch(commands, (size.0.div_ceil(8), size.1.div_ceil(8)));
                        }
                        wait();
                    }
                    let bytes = |count: usize| (count * size_of::<u16>()) as u64;
                    let region = vk::BufferCopy::default().src_offset(bytes(tip_start));
                    let region = [region.size(bytes(len_tip))];
                    context.copy_regions(commands, loaded.samples, tip_host.raw, &region);
                    barrier(&context.device, commands, TRANSFER_WRITE, HOST_READ);
                }
                mark("tip");
                if i == 0 && references > 0 {
                    program.bind(commands, 5);
                    for picture in 0..count_pictures {
                        program.push(commands, 0, &[picture as i32]);
                        program.dispatch(commands, (small_size.div_ceil(2 * 64), 1));
                    }
                    wait();
                }
                mark("small");
                let run = |shader: usize, first: usize, count: usize| {
                    program.push(commands, 0, &[first as i32]);
                    program.bind(commands, shader);
                    program.dispatch_rows(commands, count, part.clone());
                };
                // Areas need those around them.
                let by_level = |shader: usize, each: usize| {
                    let mut first = 0;
                    for len in &levels {
                        run(shader, first, len * each);
                        wait();
                        mark(&format!("level{shader}of{len}"));
                        first += len;
                    }
                };
                if references > 0 {
                    run(6, 0, references);
                    run(7, 0, references);
                    wait();
                    mark("starts");
                    starts.range_to_host(&context, commands, starts_of(part));
                    by_level(0, references);
                    if !input.ways.is_empty() {
                        run(11, 0, 1);
                        wait();
                    }
                    mark("select");
                }
                if has_all {
                    // The warps do not need the pairs, so these run at the same time.
                    run(1, 0, areas.len());
                    wait();
                    mark("pairs");
                    by_level(2, 2);
                    run(3, 0, areas.len() * KINDS);
                    wait();
                    mark("costs");
                }
                if references > 0 {
                    found.range_to_host(&context, commands, values(part, references));
                }
                if has_needs {
                    // A workgroup looks at four areas.
                    assert!(areas.len() % 4 == 1);
                    run(10, 1, areas.len() / 4);
                    costs.range_to_host(&context, commands, values(part, 1));
                }
                if has_intra {
                    run(4, 0, areas.len());
                    mark("intra");
                    modes.range_to_host(&context, commands, values(part, 1));
                }
                if has_all {
                    pairs.range_to_host(&context, commands, values(part, 1));
                    costs.range_to_host(&context, commands, values(part, 1));
                    warps.range_to_host(&context, commands, values(part, 1));
                }
                mark("copies");
            })?;
            points.push(point);
        }
        for (part, point) in input.parts.iter().zip(points) {
            context.wait(point)?;
            crate::timers::span("part", t);
            let results = if has_all { values(part, 1) } else { 0..0 };
            let from = starts.host.slice_range(starts_of(part))?;
            let is_first = part.start == input.parts[0].start;
            let tip = match input.tip {
                Some(_) if is_first => {
                    let samples = tip_host.slice(len_tip)?;
                    Some(without_borders(input.pictures[0], samples))
                }
                _ => None,
            };
            let output = PlanOutput {
                tip,
                starts: from.iter().map(|mvs| mvs.map(unpack)).collect(),
                found: found.host.slice_range(values(part, references))?,
                pairs: pairs.host.slice_range(results.clone())?,
                costs: costs.host.slice_range(if has_needs {
                    values(part, 1)
                } else {
                    results.clone()
                })?,
                intra_costs: modes.host.slice_range(if has_intra {
                    values(part, 1)
                } else {
                    0..0
                })?,
                warps: warps.host.slice_range(results)?,
            };
            finish(part.clone(), output);
        }
        self.submission.wait()?;
        self.submission.print_marks("plan", &names.borrow())?;
        Ok(())
    }
}
