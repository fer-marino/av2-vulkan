//! The passes of the encoder that look at all areas of all superblocks at once: motion search in
//! each reference, and what each kind of prediction costs. Areas are the blocks that a superblock
//! can be divided into.
use crate::{
    Context, MemoryUse, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::sync::Arc;

/// How many kinds of prediction have costs: the best reference, the second best one, the
/// interpolation, the average of two references, and warps of the two best references.
pub const KINDS: usize = 6;

/// The costs of areas that were skipped
pub const UNKNOWN: f32 = 1e30;

const SUPERBLOCK: usize = 64;

/// How many samples around each plane are copies of the nearest ones, as in shaders/plan.glsl
const BORDER: usize = 96;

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
    /// The squared error of luma
    pub error: f32,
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

fn pack([row, column]: [i32; 2]) -> i32 {
    row & 0xffff | column << 16
}

/// Mirrors `Warp` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Warp {
    pub reference: i32,
    pub bits: f32,
    pub moved: [f32; 2],
    pub model: [f32; 4],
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
}

pub struct PlanInput<'a> {
    /// The source, the references, and the interpolation between them if there is one. There are
    /// none for a key frame. They have three planes, or only luma if only vectors are needed.
    pub pictures: &'a [&'a [Plane]],
    /// About the decoded picture, if it is known. Intra modes predict from this instead of the
    /// source.
    pub decoded: Option<&'a [Plane]>,
    pub has_tip: bool,
    pub bit_depth: u32,
    /// Parents come first, and areas with fewer areas around them.
    pub areas: &'a [PlanArea],
    /// For each superblock and reference
    pub starts: &'a [[[i32; 2]; 2]],
    pub numbers: &'a PlanNumbers,
    /// Vectors are multiples of this, in units of 1/8 sample.
    pub step: i32,
    /// Finds nothing else than a vector in each reference.
    pub only_vectors: bool,
}

/// The results for each superblock and area
pub struct PlanOutput {
    /// For each reference
    pub found: Vec<Found>,
    pub pairs: Vec<Pair>,
    pub costs: Vec<[f32; KINDS]>,
    /// For the two best references
    pub warps: Vec<[Warp; 2]>,
    /// Of luma and of chroma
    pub intra_costs: Vec<[f32; 2]>,
}

fn with_border(plane: &Plane) -> Vec<u16> {
    let stride = plane.width + 2 * BORDER;
    let mut result = vec![0; stride * (plane.height + 2 * BORDER)];
    for (y, out) in result.chunks_exact_mut(stride).enumerate() {
        let row = plane.row(y.saturating_sub(BORDER).min(plane.height - 1));
        out[..BORDER].fill(row[0]);
        out[BORDER..][..plane.width].copy_from_slice(&row[..plane.width]);
        out[BORDER + plane.width..].fill(row[plane.width - 1]);
    }
    result
}

#[derive(Default)]
struct Buffers {
    samples: Staged<u16>,
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
    starts: Staged<i32>,
    numbers: Staged<PlanNumbers>,
    found: Staged<Found>,
    pairs: Staged<Pair>,
    costs: Staged<[f32; KINDS]>,
    intra_costs: Staged<[f32; 2]>,
    warps: Staged<[Warp; 2]>,
}

pub struct PlanPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl PlanPass {
    fn program(context: &Arc<Context>, depth: u32) -> Result<Program> {
        let shaders: [(_, &[u32]); 5] = [
            (shader!("plan_motion"), &[0, depth]),
            (shader!("plan_motion"), &[1, depth]),
            (shader!("plan_warp"), &[depth]),
            (shader!("plan_cost"), &[KINDS as u32, depth]),
            (shader!("plan_intra"), &[depth]),
        ];
        Program::new(context, 10, 28, &shaders)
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
            submission: Submission::new(context)?,
        })
    }

    pub fn run(&mut self, input: &PlanInput) -> Result<PlanOutput> {
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            self.program = Some((depth, Self::program(&context, depth)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let source = &input.pictures[0][0];
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let superblocks = columns * rows;
        let references = input.pictures.len() - 1;
        let count = superblocks * input.areas.len();
        let planes = || input.pictures.iter().copied().chain(input.decoded).flatten();
        let len = |plane: &Plane| (plane.width + 2 * BORDER) * (plane.height + 2 * BORDER);

        let buffers = &mut self.buffers;
        let count_samples = planes().map(len).sum();
        let samples = buffers.samples.reserve(&context, count_samples, MemoryUse::Upload)?;
        let mut layouts = Vec::new();
        let mut start = 0;
        // Not on threads of rayon: this has the pass, and other tasks of these could wait for it.
        let all: Vec<&Plane> = planes().collect();
        let copies: Vec<Vec<u16>> = std::thread::scope(|scope| {
            let copy = |plane| scope.spawn(move || with_border(plane));
            let threads: Vec<_> = all.into_iter().map(copy).collect();
            threads.into_iter().map(|t| t.join().expect("copying does not panic")).collect()
        });
        let mut copies = copies.iter();
        for picture in input.pictures.iter().copied().chain(input.decoded) {
            for (plane, copy) in picture.iter().zip(&mut copies) {
                samples.host.write(start, copy);
                let stride = plane.width + 2 * BORDER;
                let offset = start + BORDER * stride + BORDER;
                layouts.push([offset, stride, plane.width, plane.height].map(|v| v as u32));
                start += len(plane);
            }
            // The shaders expect three.
            layouts.resize(layouts.len().next_multiple_of(3), [0; 4]);
        }
        let layouts = buffers.layouts.upload(&context, &layouts)?;
        let areas = input.areas.iter().map(|area| {
            let bytes = [area.at.0, area.at.1, area.size.0, area.size.1].map(|v| v as u8);
            [u32::from_le_bytes(bytes), area.parent as u32]
        });
        let areas: Vec<[u32; 2]> = areas.collect();
        let area_buffer = buffers.areas.upload(&context, &areas)?;
        let starts: Vec<i32> = input.starts.iter().flatten().map(|&mv| pack(mv)).collect();
        assert_eq!(starts.len(), 2 * superblocks * references);
        let start_buffer = buffers.starts.upload(&context, &starts)?;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        let result = MemoryUse::Readback;
        let found = buffers.found.reserve(&context, count * references, result)?;
        let pairs = buffers.pairs.reserve(&context, count, result)?;
        let costs = buffers.costs.reserve(&context, count, result)?;
        let modes = buffers.intra_costs.reserve(&context, count, result)?;
        let warps = buffers.warps.reserve(&context, count, result)?;
        program.set_buffers(&[
            samples.device,
            layouts.device,
            area_buffer.device,
            start_buffer.device,
            numbers.device,
            found.device,
            pairs.device,
            costs.device,
            warps.device,
            modes.device,
        ]);

        // The areas with the same number of areas around them do not need each other.
        let mut depths = Vec::with_capacity(areas.len());
        for (i, area) in input.areas.iter().enumerate() {
            depths.push(if i == 0 { 0 } else { depths[area.parent] + 1 });
        }
        let levels: Vec<usize> = depths.chunk_by(|a, b| a == b).map(|level| level.len()).collect();
        self.submission.reset()?;
        self.submission.submit(0, [], |commands: Commands| {
            let push = [
                0,
                areas.len() as i32,
                references as i32,
                input.has_tip.into(),
                columns as i32,
                input.step,
                if input.decoded.is_some() { 3 * input.pictures.len() as i32 } else { 0 },
            ];
            let wait = || barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
            samples.to_device(&context, commands);
            layouts.to_device(&context, commands);
            area_buffer.to_device(&context, commands);
            start_buffer.to_device(&context, commands);
            numbers.to_device(&context, commands);
            program.push(commands, 0, &push);
            let intra = || {
                program.bind(commands, 4);
                program.dispatch(commands, (areas.len(), superblocks));
                modes.to_host(&context, commands);
            };
            if references == 0 {
                return intra();
            }
            program.bind(commands, 0);
            let mut first = 0;
            for len in &levels {
                program.push(commands, 0, &[first as i32]);
                program.dispatch(commands, (len * references, superblocks));
                wait();
                first += len;
            }
            if input.only_vectors {
                return found.to_host(&context, commands);
            }
            program.push(commands, 0, &[0]);
            program.bind(commands, 1);
            program.dispatch(commands, (areas.len(), superblocks));
            wait();
            program.bind(commands, 2);
            let mut first = 0;
            for len in &levels {
                program.push(commands, 0, &[first as i32]);
                program.dispatch(commands, (len * 2, superblocks));
                wait();
                first += len;
            }
            program.push(commands, 0, &[0]);
            program.bind(commands, 3);
            program.dispatch(commands, (areas.len() * KINDS, superblocks));
            wait();
            intra();
            found.to_host(&context, commands);
            pairs.to_host(&context, commands);
            costs.to_host(&context, commands);
            warps.to_host(&context, commands);
        })?;
        self.submission.wait()?;
        // Without references, only the intra modes have results.
        let results = if references == 0 || input.only_vectors { 0 } else { count };
        Ok(PlanOutput {
            found: found.host.slice(count * references)?.to_vec(),
            pairs: pairs.host.slice(results)?.to_vec(),
            costs: costs.host.slice(results)?.to_vec(),
            intra_costs: modes.host.slice(if input.only_vectors { 0 } else { count })?.to_vec(),
            warps: warps.host.slice(results)?.to_vec(),
        })
    }
}
