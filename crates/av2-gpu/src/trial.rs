//! The pass of the encoder that tries intra blocks one after the other, each with the decoded
//! samples around it. Squares can be divided in several ways at the same time, and the best one is
//! kept.
use crate::{
    Buffer, Context, MemoryUse, PlanNumbers, PlaneLayout, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
    predict::table_data,
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::{ops::Range, sync::Arc};

/// How many modes are tried, as in shaders/trial.comp
const LUMA_MODES: usize = 61;
const CHROMA_MODES: usize = 10;

/// About how many blocks are tried in one submission
const SUBMITTED_BLOCKS: usize = 5_000;

/// Samples and cells of 8x8 samples in a place
const PLACE_SAMPLES: usize = 64 * 64 * 3 / 2;
const PLACE_CELLS: usize = 64;

/// For samples that belong to the picture itself
pub const NO_PLACE: u32 = u32::MAX;

/// Mirrors `Trial` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialBlock {
    /// Of the luma block: x | y << 16
    pub position: u32,
    /// The logarithms of width | height << 8
    pub size: u32,
    /// Decoded samples above right | below left << 16, for luma and for chroma
    pub beyond: [u32; 2],
    /// Where the samples of the squares of 16, 32 and 64 around the block are, or [`NO_PLACE`]. The
    /// upper 8 bits have the position of the square in the superblock in units of 4 samples, x first.
    pub places: [u32; 3],
}

/// A square that can be divided in several ways. Mirrors `Node` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialNode {
    pub position: u32,
    pub log2_size: u32,
    /// Where the best way goes
    pub places: [u32; 3],
    pub first_way: u32,
    pub way_count: u32,
}

/// Mirrors `Way` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialWay {
    pub place: u32,
    pub first_item: u32,
    pub item_count: u32,
    pub bits: f32,
}

/// What happens at the same time: blocks that do not need each other, then nodes whose blocks were
/// complete one step before.
#[derive(Clone, Debug)]
pub struct TrialStep {
    pub blocks: Range<usize>,
    pub nodes: Range<usize>,
}

pub struct TrialInput<'a> {
    pub source: &'a [Plane; 3],
    pub bit_depth: u32,
    pub numbers: &'a PlanNumbers,
    pub blocks: &'a [TrialBlock],
    pub nodes: &'a [TrialNode],
    pub ways: &'a [TrialWay],
    /// Of all ways: indices of blocks, or of nodes after all blocks
    pub items: &'a [u32],
    pub steps: &'a [TrialStep],
    /// How many places there are
    pub places: usize,
}

pub struct TrialOutput {
    /// The four best luma modes of each block, as IntraJointMode, and the four best chroma
    /// candidates: DC, smooth, Paeth, vertical, horizontal, the luma mode, or from luma: derived, or
    /// filtered in three directions. The best is in the lowest byte. Those that seem much worse are
    /// replaced with the best.
    pub chosen: Vec<[u32; 2]>,
    /// The estimated cost of each block, and of each node with the best way
    pub totals: Vec<f32>,
}

#[derive(Default)]
struct Buffers {
    source: Staged<u16>,
    decoded: Option<Buffer<u16>>,
    scratch: Option<Buffer<u16>>,
    cells: Option<Buffer<u32>>,
    blocks: Staged<TrialBlock>,
    chosen: Staged<[u32; 2]>,
    costs: Option<Buffer<f32>>,
    totals: Staged<f32>,
    nodes: Staged<TrialNode>,
    ways: Staged<TrialWay>,
    items: Staged<u32>,
    tables: Staged<i32>,
    numbers: Staged<PlanNumbers>,
}

pub struct TrialPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl TrialPass {
    fn program(context: &Arc<Context>, depth: u32) -> Result<Program> {
        let stages = [0, 1, 2, 3, 4].map(|stage| [stage, depth]);
        let shaders = stages.each_ref().map(|stage| (shader!("trial"), &stage[..]));
        Program::new(context, 13, 17 * 4, &shaders)
    }

    /// Compiles the shaders for a bit depth, which otherwise the first key frame does.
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

    /// Calls `finish` several times with the number of steps that are complete and what is known
    /// then.
    pub fn run(
        &mut self,
        input: &TrialInput,
        mut finish: impl FnMut(usize, &TrialOutput),
    ) -> Result<()> {
        const COMPARE_LUMA: usize = 0;
        const COMPARE_CHROMA: usize = 1;
        const DECODE_LUMA: usize = 2;
        const DECODE_CHROMA: usize = 3;
        const CHOOSE: usize = 4;
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            self.program = Some((depth, Self::program(&context, depth)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let layouts = PlaneLayout::of(input.source);
        let samples = layouts.iter().map(|layout| layout.len).sum();
        let (width, height) = (input.source[0].width, input.source[0].height);
        let cell_columns = width / 8;
        let place_cells = cell_columns * (height / 8);
        let most = input.steps.iter().map(|step| step.blocks.len()).max().unwrap_or(0);

        let buffers = &mut self.buffers;
        let source = buffers.source.reserve(&context, samples, MemoryUse::Upload)?;
        for (layout, plane) in layouts.iter().zip(input.source) {
            assert_eq!(plane.data.len(), layout.len);
            source.host.write(layout.offset, &plane.data);
        }
        let (device, back) = (MemoryUse::Device, MemoryUse::Readback);
        let decoded = Buffer::reserve(&mut buffers.decoded, &context, samples, device)?;
        let scratch = input.places * PLACE_SAMPLES;
        let scratch = Buffer::reserve(&mut buffers.scratch, &context, scratch, device)?;
        let cells = place_cells + input.places * PLACE_CELLS;
        let cells = Buffer::reserve(&mut buffers.cells, &context, cells, device)?;
        let blocks = buffers.blocks.upload(&context, input.blocks)?;
        let count = input.blocks.len();
        let chosen = buffers.chosen.reserve(&context, count, back)?;
        let costs = most * (LUMA_MODES + CHROMA_MODES);
        let costs = Buffer::reserve(&mut buffers.costs, &context, costs, device)?;
        let total_count = count + input.nodes.len();
        let totals = buffers.totals.reserve(&context, total_count, back)?;
        let nodes = buffers.nodes.upload(&context, input.nodes)?;
        let ways = buffers.ways.upload(&context, input.ways)?;
        let items = buffers.items.upload(&context, input.items)?;
        let tables = buffers.tables.upload(&context, &table_data())?;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        program.set_buffers(&[
            source.device,
            decoded.raw,
            scratch.raw,
            cells.raw,
            blocks.device,
            chosen.device,
            costs.raw,
            totals.device,
            nodes.device,
            ways.device,
            items.device,
            tables.device,
            numbers.device,
        ]);

        let mut push = vec![0, count as i32, cell_columns as i32, place_cells as i32, 0];
        push.extend(layouts.iter().flat_map(PlaneLayout::words));
        // Devices stop programs that seem to hang, so there are several submissions.
        let mut parts = vec![0];
        let mut submitted = 0;
        for (i, step) in input.steps.iter().enumerate() {
            if submitted > SUBMITTED_BLOCKS {
                parts.push(i);
                submitted = 0;
            }
            submitted += step.blocks.len();
        }
        parts.push(input.steps.len());
        self.submission.reset()?;
        // The blocks and nodes that have their results after a part. Chroma of the last step belongs
        // to the next part.
        let finished = |part: &[usize]| {
            let block = |step: usize| match step {
                0 => 0,
                step if step == input.steps.len() => count,
                step => input.steps[step - 1].blocks.start,
            };
            let node = |step: usize| step.checked_sub(1).map_or(0, |i| input.steps[i].nodes.end);
            [block(part[0])..block(part[1]), node(part[0])..node(part[1])]
        };
        let mut points = Vec::new();
        let mut before = 0..0;
        for part in parts.windows(2) {
            let point = self.submission.submit(0, [], |commands: Commands| {
                let wait = || barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                if part[0] == 0 {
                    source.to_device(&context, commands);
                    blocks.to_device(&context, commands);
                    nodes.to_device(&context, commands);
                    ways.to_device(&context, commands);
                    items.to_device(&context, commands);
                    tables.to_device(&context, commands);
                    numbers.to_device(&context, commands);
                }
                program.push(commands, 0, &push);
                let chroma_costs = (most * LUMA_MODES) as i32;
                for step in &input.steps[part[0]..part[1]] {
                    let luma = step.blocks.clone();
                    let run = |shaders: [usize; 2], compares: bool| {
                        let parts = [
                            (luma.clone(), 0, LUMA_MODES, shaders[0]),
                            (before.clone(), chroma_costs, CHROMA_MODES, shaders[1]),
                        ];
                        for (blocks, costs, modes, shader) in parts {
                            if blocks.is_empty() {
                                continue;
                            }
                            let len = blocks.len();
                            program.bind(commands, shader);
                            program.push(commands, 4, &[costs]);
                            program.push(commands, 0, &[blocks.start as i32]);
                            program
                                .dispatch(commands, if compares { (modes, len) } else { (len, 1) });
                        }
                        wait();
                    };
                    if !(luma.is_empty() && before.is_empty()) {
                        run([COMPARE_LUMA, COMPARE_CHROMA], true);
                        run([DECODE_LUMA, DECODE_CHROMA], false);
                    }
                    if !step.nodes.is_empty() {
                        program.bind(commands, CHOOSE);
                        program.push(commands, 0, &[step.nodes.start as i32]);
                        program.dispatch(commands, (step.nodes.len(), 1));
                        wait();
                    }
                    before = luma;
                }
                let [blocks, nodes] = finished(part);
                let bytes = |range: &Range<usize>, size: usize| {
                    (range.start * size) as u64..(range.end * size) as u64
                };
                let nodes = count + nodes.start..count + nodes.end;
                let ranges = [&blocks, &nodes].map(|range| bytes(range, size_of::<f32>()));
                totals.ranges_to_host(&context, commands, ranges.into_iter());
                let ranges = [bytes(&blocks, size_of::<[u32; 2]>())];
                chosen.ranges_to_host(&context, commands, ranges.into_iter());
            })?;
            points.push(point);
        }
        let mut output =
            TrialOutput { chosen: vec![[0; 2]; count], totals: vec![0.0; total_count] };
        for (part, point) in parts.windows(2).zip(points) {
            context.wait(point)?;
            let [blocks, nodes] = finished(part);
            let nodes = count + nodes.start..count + nodes.end;
            // The device can still write other parts of these buffers.
            chosen.host.read(blocks.start, &mut output.chosen[blocks.clone()])?;
            for range in [blocks, nodes] {
                totals.host.read(range.start, &mut output.totals[range])?;
            }
            finish(part[1], &output);
        }
        self.submission.wait()
    }
}
