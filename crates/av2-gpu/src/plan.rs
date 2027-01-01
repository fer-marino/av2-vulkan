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
}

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
    /// Numbers of pictures that come again, which stay in device memory. No other picture may ever
    /// have the same one. It can have fewer than `pictures`.
    pub names: &'a [Option<u64>],
    /// About the decoded picture, if it is known. Intra modes predict from this instead of the
    /// source.
    pub decoded: Option<&'a [Plane]>,
    /// The last reference is then the interpolation between two of the others.
    pub tip: Option<&'a TipInput>,
    pub bit_depth: u32,
    /// Parents come first, and areas with fewer areas around them.
    pub areas: &'a [PlanArea],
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

#[derive(Default)]
struct Buffers {
    samples: Option<Buffer<u16>>,
    new_samples: Option<Buffer<u16>>,
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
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

/// How many pictures stay in device memory: some more than a frame can refer to
const KEPT: usize = 6;

/// The pictures that are in device memory. Each has `len` samples, and those of others come after
/// the room for [`KEPT`] of these.
#[derive(Default)]
struct Kept {
    len: usize,
    names: [Option<u64>; KEPT],
    /// When each was used last
    used: [u64; KEPT],
    time: u64,
}

impl Kept {
    /// The room for a picture, and whether it is already there
    fn room(&mut self, name: u64) -> (usize, bool) {
        self.time += 1;
        let known = self.names.iter().position(|known| *known == Some(name));
        let oldest = || (0..KEPT).min_by_key(|&i| self.used[i]).unwrap_or(0);
        let room = known.unwrap_or_else(oldest);
        (self.names[room], self.used[room]) = (Some(name), self.time);
        (room, known.is_some())
    }
}

pub struct PlanPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    kept: Kept,
    submission: Submission,
}

impl PlanPass {
    fn program(context: &Arc<Context>, depth: u32) -> Result<Program> {
        let shaders: [(_, &[u32]); 11] = [
            (shader!("plan_motion"), &[0, depth]),
            (shader!("plan_motion"), &[1, depth]),
            (shader!("plan_warp"), &[depth]),
            (shader!("plan_cost"), &[KINDS as u32, depth]),
            (shader!("plan_intra"), &[depth]),
            (shader!("plan_start"), &[0]),
            (shader!("plan_start"), &[1]),
            (shader!("plan_start"), &[2]),
            (shader!("plan_tip"), &[0, depth]),
            (shader!("plan_tip"), &[1, depth]),
            (shader!("plan_need"), &[KINDS as u32, depth]),
        ];
        Program::new(context, 13, 28, &shaders)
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
            kept: Kept::default(),
            submission: Submission::new(context)?,
        })
    }

    /// Passes the results of each of the parts to `finish` as soon as they are known.
    pub fn run(
        &mut self,
        input: &PlanInput,
        mut finish: impl FnMut(Range<usize>, PlanOutput),
    ) -> Result<()> {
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
        let pictures: Vec<&[Plane]> = input.pictures.iter().copied().chain(input.decoded).collect();
        let len_of = |picture: &[Plane]| picture.iter().map(len_with_border).sum::<usize>();
        let names = || input.names.iter().copied().chain(std::iter::repeat(None));
        // If this fails, it is not known what the device has.
        let mut kept = std::mem::take(&mut self.kept);
        assert!(input.names.len() <= input.pictures.len());
        assert!(input.names.iter().flatten().count() <= KEPT);
        let kept_len =
            names().zip(&pictures).find_map(|(name, picture)| name.map(|_| len_of(picture)));
        if kept_len.is_some_and(|len| len != kept.len) {
            kept = Kept { len: kept_len.unwrap_or(0), ..Kept::default() };
        }
        let len_tip = if input.tip.is_some() { len_of(input.pictures[0]) } else { 0 };
        let others = names().zip(&pictures).filter(|(name, _)| name.is_none());
        let count_samples =
            KEPT * kept.len + others.map(|(_, picture)| len_of(picture)).sum::<usize>() + len_tip;
        if buffers.samples.as_ref().is_none_or(|samples| samples.capacity < count_samples) {
            kept = Kept { len: kept.len, ..Kept::default() };
        }
        let samples =
            Buffer::reserve(&mut buffers.samples, &context, count_samples, MemoryUse::Device)?;
        let mut layouts = Vec::new();
        // The planes that the device does not have, and where they go
        let mut new: Vec<(&Plane, usize)> = Vec::new();
        let mut next = KEPT * kept.len;
        for (name, picture) in names().zip(&pictures) {
            let (mut start, is_known) = match name {
                Some(name) => {
                    let (room, is_known) = kept.room(name);
                    (room * kept.len, is_known)
                }
                None => (next, false),
            };
            for plane in *picture {
                let stride = plane.width + 2 * BORDER;
                let offset = start + BORDER * stride + BORDER;
                layouts.push([offset, stride, plane.width, plane.height].map(|v| v as u32));
                if !is_known {
                    new.push((plane, start));
                }
                start += len_with_border(plane);
            }
            if name.is_none() {
                next = start;
            }
            // The shaders expect three.
            layouts.resize(layouts.len().next_multiple_of(3), [0; 4]);
        }
        // It takes the place after the references, and is as large as the picture.
        let tip_start = next;
        if input.tip.is_some() {
            assert!(input.decoded.is_none() && input.pictures[0].len() == 3);
            for plane in input.pictures[0] {
                let stride = plane.width + 2 * BORDER;
                let offset = next + BORDER * stride + BORDER;
                layouts.push([offset, stride, plane.width, plane.height].map(|v| v as u32));
                next += len_with_border(plane);
            }
        }
        let planes: Vec<&Plane> = new.iter().map(|&(plane, _)| plane).collect();
        let count_new = planes.iter().map(|plane| len_with_border(plane)).sum();
        let upload =
            Buffer::reserve(&mut buffers.new_samples, &context, count_new, MemoryUse::Upload)?;
        copy_with_borders(&planes, upload.slice_mut(count_new));
        let mut regions = Vec::new();
        let mut from = 0;
        for &(plane, to) in &new {
            let len = len_with_border(plane);
            let bytes = |count: usize| (count * size_of::<u16>()) as u64;
            let region = vk::BufferCopy::default().src_offset(bytes(from));
            regions.push(region.dst_offset(bytes(to)).size(bytes(len)));
            from += len;
        }
        let layouts = buffers.layouts.upload(&context, &layouts)?;
        let areas = input.areas.iter().map(|area| {
            let bytes = [area.at.0, area.at.1, area.size.0, area.size.1].map(|v| v as u8);
            [u32::from_le_bytes(bytes), area.parent as u32]
        });
        let areas: Vec<[u32; 2]> = areas.collect();
        let area_buffer = buffers.areas.upload(&context, &areas)?;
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
            samples.raw,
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
        self.submission.reset()?;
        let mut points = Vec::new();
        for (i, part) in input.parts.iter().enumerate() {
            let point = self.submission.submit(0, [], |commands: Commands| {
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
                if i == 0 {
                    context.copy_regions(commands, upload.raw, samples.raw, &regions);
                    layouts.to_device(&context, commands);
                    area_buffer.to_device(&context, commands);
                    numbers.to_device(&context, commands);
                    projected.to_device(&context, commands);
                }
                program.push(commands, 0, &push);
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
                    context.copy_regions(commands, samples.raw, tip_host.raw, &region);
                    barrier(&context.device, commands, TRANSFER_WRITE, HOST_READ);
                }
                if i == 0 && references > 0 {
                    program.bind(commands, 5);
                    for picture in 0..count_pictures {
                        program.push(commands, 0, &[picture as i32]);
                        program.dispatch(commands, (small_size.div_ceil(2 * 64), 1));
                    }
                    wait();
                }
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
                        first += len;
                    }
                };
                if references > 0 {
                    run(6, 0, references);
                    run(7, 0, references);
                    wait();
                    starts.range_to_host(&context, commands, starts_of(part));
                    by_level(0, references);
                    found.range_to_host(&context, commands, values(part, references));
                }
                if has_all {
                    // The warps do not need the pairs, so these run at the same time.
                    run(1, 0, areas.len());
                    by_level(2, 2);
                    run(3, 0, areas.len() * KINDS);
                    wait();
                }
                if has_needs {
                    // A workgroup looks at four areas.
                    assert!(areas.len() % 4 == 1);
                    run(10, 1, areas.len() / 4);
                    costs.range_to_host(&context, commands, values(part, 1));
                }
                if has_intra {
                    run(4, 0, areas.len());
                    modes.range_to_host(&context, commands, values(part, 1));
                }
                if has_all {
                    pairs.range_to_host(&context, commands, values(part, 1));
                    costs.range_to_host(&context, commands, values(part, 1));
                    warps.range_to_host(&context, commands, values(part, 1));
                }
            })?;
            points.push(point);
        }
        for (part, point) in input.parts.iter().zip(points) {
            context.wait(point)?;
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
        self.kept = kept;
        Ok(())
    }
}
