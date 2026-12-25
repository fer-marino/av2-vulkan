//! Intra prediction, which also adds the residuals.
use crate::{
    context::{barrier, SHADER_ACCESS},
    program::{shader, Program},
    transform::TransformBatch,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::recon::{Reconstruction, Residual, Step};
use av2_dsp::{
    cfl::{self, Alpha},
    intra::{DirectionalSetup, Prediction, Site, DR_INTERP_FILTER},
    tables::intra::{DIP_WEIGHTS, DR_INTRA_DERIVATIVE},
};
use std::sync::Arc;

/// Mirrors `Block` in shaders/predict.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Block {
    position: u32,
    info: u32,
    beyond: u32,
    direction: u32,
    edge_filter: u32,
    alpha: i32,
    superblock_top: u32,
    tile_right: u32,
    tile_bottom: u32,
    raw_residual: u32,
    map: u32,
    map_stride: u32,
    colors: [u32; 4],
}

// Kinds of prediction and flags in Block::info, as in the shader.
const DC: u32 = 0;
const PAETH: u32 = 1;
const SMOOTH: u32 = 2;
const SMOOTH_V: u32 = 3;
const SMOOTH_H: u32 = 4;
const DIRECTIONAL: u32 = 5;
const DIP: u32 = 6;
const PALETTE: u32 = 7;
const CFL_EXPLICIT: u32 = 8;
const CFL_DERIVED: u32 = 9;
const CFL_MULTI: u32 = 10;
const HAVE_ABOVE: u32 = 1 << 12;
const HAVE_LEFT: u32 = 1 << 13;
const RESIDUAL: u32 = 1 << 14;
const RAW_RESIDUAL: u32 = 1 << 15;
const IBP: u32 = 1 << 16;
const CORNER: u32 = 1 << 17;
const SECOND: u32 = 1 << 18;
const TRANSPOSE: u32 = 1 << 19;

/// The tables of the shader, in the order of its constants.
fn table_data() -> Vec<i32> {
    let mut data: Vec<i32> = DR_INTRA_DERIVATIVE.iter().map(|&v| v.into()).collect();
    data.extend(DR_INTERP_FILTER.as_flattened());
    data.extend(DIP_WEIGHTS.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data
}

impl Block {
    fn new(tx: &TxBlock, site: &Site, step: &Step, plane: &PlaneLayout) -> Self {
        let mut block = Self {
            position: site.x as u32 | (site.y as u32) << 16,
            beyond: site.above_right as u32 | (site.below_left as u32) << 16,
            ..Self::default()
        };
        let mut set_context = |c: &cfl::Context| {
            block.superblock_top = c.superblock_top as u32;
            block.tile_right = c.tile_right as u32;
            block.tile_bottom = c.tile_bottom as u32;
        };
        let (kind, mut flags) = match step {
            Step::Palette { colors, map, stride } => {
                block.map = *map as u32;
                block.map_stride = *stride as u32;
                for (pair, two) in block.colors.iter_mut().zip(colors.chunks(2)) {
                    *pair = u32::from(two[0]) | u32::from(two[1]) << 16;
                }
                (PALETTE, 0)
            }
            Step::Cfl { context, alpha } => {
                set_context(context);
                match alpha {
                    Alpha::Explicit(alpha) => {
                        block.alpha = i32::from(*alpha) * 32;
                        (CFL_EXPLICIT, 0)
                    }
                    Alpha::Derived => (CFL_DERIVED, 0),
                }
            }
            Step::CflMulti { context, dir } => {
                set_context(context);
                block.alpha = (*dir).into();
                (CFL_MULTI, 0)
            }
            Step::Intra(Prediction::Dip { mode, transpose }) => {
                block.alpha = (*mode).into();
                (DIP, if *transpose { TRANSPOSE } else { 0 })
            }
            Step::Intra(Prediction::Directional(d)) => {
                let setup = DirectionalSetup::new(site, (plane.width, plane.height), d);
                block.direction = setup.angle as u32
                    | (setup.line as u32) << 16
                    | (setup.line_above as u32) << 20;
                let [above, left] = setup.filter.map(|(n, strength)| (n | strength << 8) as u32);
                block.edge_filter = above | left << 16;
                let flag = |on: bool, flag: u32| if on { flag } else { 0 };
                let flags = flag(setup.ibp, IBP)
                    | flag(setup.filter_corner, CORNER)
                    | flag(setup.second, SECOND);
                (DIRECTIONAL, flags)
            }
            Step::Intra(Prediction::Basic { mode, ibp }) => match *mode {
                mode::PAETH => (PAETH, 0),
                mode::SMOOTH => (SMOOTH, 0),
                mode::SMOOTH_V => (SMOOTH_V, 0),
                mode::SMOOTH_H => (SMOOTH_H, 0),
                _ => (DC, if *ibp && (site.w, site.h) != (4, 4) { IBP } else { 0 }),
            },
            Step::Intra(Prediction::CflDc) => unreachable!("only part of other steps"),
        };
        flags |= if site.have_above { HAVE_ABOVE } else { 0 };
        flags |= if site.have_left { HAVE_LEFT } else { 0 };
        let (log2_w, log2_h) = tx.size.log2_dims();
        block.info = log2_w | log2_h << 3 | u32::from(tx.plane) << 6 | kind << 8 | flags;
        block
    }
}

/// Finds out which blocks can be predicted at the same time. The level of a
/// block is one more than the highest level among the blocks it reads.
struct Levels {
    /// The level that wrote each 4x4 unit of each plane; zero for none.
    units: [Vec<u32>; 3],
    stride: [usize; 3],
    ss: (u32, u32),
}

impl Levels {
    /// Room for blocks that end outside the frame, in units.
    const PADDING: usize = 32;

    fn new(layouts: &[PlaneLayout], ss: (u32, u32)) -> Self {
        let size = |i: usize| {
            layouts.get(i).map_or((0, 0), |plane| {
                (plane.width / 4 + Self::PADDING, plane.height / 4 + Self::PADDING)
            })
        };
        Self {
            units: std::array::from_fn(|i| vec![0; size(i).0 * size(i).1]),
            stride: std::array::from_fn(|i| size(i).0),
            ss,
        }
    }

    /// The highest level in a rectangle of units.
    fn highest(&self, plane: usize, (x, y): (usize, usize), (w, h): (usize, usize)) -> u32 {
        let (units, stride) = (&self.units[plane], self.stride[plane]);
        let end = (x + w).min(stride);
        let rows = (y..y + h).filter(|row| row * stride + end <= units.len());
        rows.flat_map(|row| &units[row * stride + x..row * stride + end])
            .copied()
            .max()
            .unwrap_or(0)
    }

    /// Returns the level of the next block in decoding order.
    fn add(&mut self, plane: usize, site: &Site, step: &Step) -> u32 {
        let (x, y, w, h) = (site.x / 4, site.y / 4, site.w / 4, site.h / 4);
        let (right, below) = (site.above_right / 4, site.below_left / 4);
        let (above, left) = (usize::from(site.have_above), usize::from(site.have_left));
        let mut level = 0;
        if !matches!(step, Step::Palette { .. }) {
            // The row above with both corners, then the column to the left.
            level = self
                .highest(plane, (x - left, y - above), (left + w + right, above))
                .max(self.highest(plane, (x - left, y), (left, h + below)));
        }
        if matches!(step, Step::Cfl { .. } | Step::CflMulti { .. }) {
            // The same area of luma with the block itself. The filters reach one
            // sample further than two chroma samples, so up to two units.
            let (sx, sy) = (|v: usize| v << self.ss.0, |v: usize| v << self.ss.1);
            let (x0, y0) = (sx(x) - 2 * left, sy(y) - 2 * above);
            let top = (2 * left + sx(w + right) + 1, 2 * above);
            level = level
                .max(self.highest(0, (x0, y0), top))
                .max(self.highest(0, (x0, sy(y)), (2 * left, sy(h + below) + 1)))
                .max(self.highest(0, (sx(x), sy(y)), (sx(w), sy(h))));
        }
        level += 1;
        for row in y..y + h {
            let start = row * self.stride[plane] + x;
            self.units[plane][start..start + w].fill(level);
        }
        level
    }
}

const PUSH_WORDS: usize = 18;

/// Predicts all blocks of an intra frame.
pub(crate) struct PredictPass {
    context: Arc<Context>,
    program: Program,
    tables: Buffer<i32>,
    // Kept between frames, because allocating is slow.
    blocks: Option<Buffer<Block>>,
    raw_residuals: Option<Buffer<i32>>,
    color_maps: Option<Buffer<u8>>,
    /// Number of blocks of each level.
    levels: Vec<usize>,
    push: [i32; PUSH_WORDS],
}

impl PredictPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_compute_work_group_size[0] < 64
            || limits.max_compute_shared_memory_size < 4096
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            context: context.clone(),
            program: Program::new(context, 6, PUSH_WORDS * 4, &[shader!("predict")])?,
            tables: Buffer::from_slice(context, &table_data())?,
            blocks: None,
            raw_residuals: None,
            color_maps: None,
            levels: Vec::new(),
            push: [0; PUSH_WORDS],
        })
    }

    /// Uploads the input of a frame except for the residuals that need an inverse
    /// transform. These are returned.
    pub fn prepare(
        &mut self,
        seq: &SequenceHeader,
        h: &FrameHeader,
        parsed: &ParsedFrame,
        layouts: &[PlaneLayout],
    ) -> Result<TransformBatch> {
        let reconstruction = Reconstruction::new(seq, h, parsed);
        let ss = seq.chroma_format.subsampling();
        let mut transforms = TransformBatch::default();
        let mut raw = Vec::new();
        let mut levels = Levels::new(layouts, ss);
        let mut blocks = Vec::with_capacity(parsed.tx_blocks.len());
        self.levels.clear();
        for tx in &parsed.tx_blocks {
            let layout = &layouts[usize::from(tx.plane)];
            let (site, step) = (reconstruction.site(tx), reconstruction.step(tx));
            let mut block = Block::new(tx, &site, &step, layout);
            match reconstruction.residual(tx) {
                None => {}
                Some(Residual::Transform(kind, coefs)) => {
                    block.info |= RESIDUAL;
                    let start = layout.offset + site.y * layout.stride + site.x;
                    transforms.push_at(start, layout.stride, tx.size, kind, &coefs);
                }
                Some(Residual::Lossless(residual)) => {
                    block.info |= RAW_RESIDUAL;
                    block.raw_residual = raw.len() as u32;
                    raw.extend(residual);
                }
            }
            let level = levels.add(tx.plane.into(), &site, &step) as usize - 1;
            self.levels.resize(self.levels.len().max(level + 1), 0);
            self.levels[level] += 1;
            blocks.push((level, block));
        }
        blocks.sort_by_key(|&(level, _)| level);
        let blocks: Vec<Block> = blocks.into_iter().map(|(_, block)| block).collect();

        let context = &self.context;
        let upload = MemoryUse::Upload;
        Buffer::reserve(&mut self.blocks, context, blocks.len(), upload)?.write(0, &blocks);
        Buffer::reserve(&mut self.raw_residuals, context, raw.len(), upload)?.write(0, &raw);
        // The shader reads whole words.
        let maps = &parsed.color_maps;
        let size = maps.len().next_multiple_of(4);
        Buffer::reserve(&mut self.color_maps, context, size, upload)?.write(0, maps);

        self.push[1..5].copy_from_slice(&[
            seq.bit_depth.into(),
            ss.0 as i32,
            ss.1 as i32,
            seq.cfl_ds_filter_index.into(),
        ]);
        for (values, plane) in self.push[6..].chunks_mut(4).zip(layouts) {
            let plane = [plane.width, plane.height, plane.stride, plane.offset];
            values.copy_from_slice(&plane.map(|v| v as i32));
        }
        Ok(transforms)
    }

    /// Number of dispatches that depend on each other.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Records the prediction of the prepared frame. `residuals` must be readable
    /// by shaders; the caller makes `samples` visible to what follows.
    pub fn record(&self, commands: vk::CommandBuffer, samples: vk::Buffer, residuals: vk::Buffer) {
        let (Some(blocks), Some(raw), Some(maps)) =
            (&self.blocks, &self.raw_residuals, &self.color_maps)
        else {
            panic!("prepare() comes first");
        };
        let buffers = [blocks.raw, samples, residuals, raw.raw, maps.raw, self.tables.raw];
        self.program.set_buffers(&buffers);
        self.program.bind(commands, 0);
        self.program.push(commands, 0, &self.push);
        let max_groups = self.context.limits.max_compute_work_group_count[0] as usize;
        let mut first = 0;
        for (level, &count) in self.levels.iter().enumerate() {
            if level > 0 {
                barrier(&self.context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            }
            let end = first + count;
            while first < end {
                let groups = (end - first).min(max_groups);
                self.program.push(commands, 0, &[first as i32]);
                self.program.dispatch(commands, (groups, 1));
                first += groups;
            }
        }
    }
}
