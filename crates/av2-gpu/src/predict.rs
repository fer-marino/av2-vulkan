//! Prediction from neighboring blocks, and the sum with the residuals.
use crate::{
    context::{barrier, Commands, SHADER_ACCESS},
    program::{shader, Program},
    transform::TransformBatch,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::{
    copy::BlockCopy,
    plan::{Blend, BlendStep},
    recon::{Reconstruction, Residual, Step},
};
use av2_dsp::{
    cfl::{self, Alpha},
    inter::{BawpSite, INTERINTRA_WEIGHTS},
    intra::{DirectionalSetup, Prediction, Site, DR_INTERP_FILTER},
    tables::intra::{DIP_WEIGHTS, DR_INTRA_DERIVATIVE},
};
use rayon::prelude::*;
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

/// Mirrors `Bawp` in shaders/predict.comp. Pairs are for luma and the plane of the block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Bawp {
    at: [[i32; 2]; 2],
    reference: [[i32; 2]; 2],
    size: [[i32; 2]; 2],
    scale: i32,
    reference_index: i32,
    have_above: i32,
    have_left: i32,
}

impl Bawp {
    /// `reference` is `None` for the frame itself.
    fn new(luma: &BawpSite, site: &BawpSite, scale: Option<i32>, reference: Option<i8>) -> Self {
        let pair = |(a, b): (usize, usize)| [a as i32, b as i32];
        Self {
            at: [pair(luma.at), pair(site.at)],
            reference: [luma.reference, site.reference].map(Into::into),
            size: [pair(luma.size), pair(site.size)],
            scale: scale.unwrap_or(0),
            reference_index: reference.map_or(-1, Into::into),
            have_above: site.have_above.into(),
            have_left: site.have_left.into(),
        }
    }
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
const INTER: u32 = 11;
const BAWP: u32 = 12;
const COPY: u32 = 13;
const HAVE_ABOVE: u32 = 1 << 12;
const HAVE_LEFT: u32 = 1 << 13;
const RESIDUAL: u32 = 1 << 14;
const RAW_RESIDUAL: u32 = 1 << 15;
const IBP: u32 = 1 << 16;
const CORNER: u32 = 1 << 17;
const SECOND: u32 = 1 << 18;
const TRANSPOSE: u32 = 1 << 19;
const INTERINTRA: u32 = 1 << 20;
const AWAITED: u32 = 1 << 21;

/// The tables of the shader, in the order of its constants.
fn table_data() -> Vec<i32> {
    let mut data: Vec<i32> = DR_INTRA_DERIVATIVE.iter().map(|&v| v.into()).collect();
    data.extend(DR_INTERP_FILTER.as_flattened());
    data.extend(DIP_WEIGHTS.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(INTERINTRA_WEIGHTS.map(i32::from));
    data
}

impl Block {
    /// A block whose prediction is complete, or `kind` completes it.
    fn inter(kind: u32, plane: u8, (x, y): (usize, usize), (w, h): (usize, usize)) -> Self {
        Self {
            position: x as u32 | (y as u32) << 16,
            info: w.ilog2() | h.ilog2() << 3 | u32::from(plane) << 6 | kind << 8,
            ..Self::default()
        }
    }

    fn new(plane_index: u8, site: &Site, step: &Step, plane: &PlaneLayout) -> Self {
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
        let (log2_w, log2_h) = (site.w.ilog2(), site.h.ilog2());
        block.info = log2_w | log2_h << 3 | u32::from(plane_index) << 6 | kind << 8 | flags;
        block
    }
}

/// One more than the index of the last block that wrote each 4x4 unit of each plane;
/// zero for none.
struct Writers {
    units: [Vec<u32>; 3],
    stride: [usize; 3],
    /// The first column and row, in units, after each block. Empty if blocks can write the
    /// same samples as others.
    ends: Vec<(u16, u16)>,
    ss: (u32, u32),
}

/// Finds the blocks that each block reads. Its level is one more than the highest
/// level among these.
struct Dependencies {
    writers: Writers,
    /// Level of each block, from zero on.
    levels: Vec<u32>,
    /// The end of the list of each block in `lists`.
    ends: Vec<u32>,
    /// Indices of the blocks that a block reads.
    lists: Vec<u32>,
    /// What the next blocks read around them.
    around: Vec<u32>,
}

impl Writers {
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
            ends: Vec::new(),
            ss,
        }
    }

    /// Adds the blocks before the block `limit` that wrote a rectangle of units to those
    /// in `list` from `start` on.
    fn find(
        &self,
        (list, start, limit): (&mut Vec<u32>, usize, u32),
        plane: usize,
        (x, y): (usize, usize),
        (w, h): (usize, usize),
    ) {
        let (units, stride) = (&self.units[plane], self.stride[plane]);
        let end = (x + w).min(stride);
        let mut row = y;
        while row < y + h && row * stride + end <= units.len() {
            // Units of the same block give the same result, so they can be skipped.
            let (mut column, mut next_row) = (x, usize::MAX);
            while column < end {
                let writer = units[row * stride + column];
                let block = (writer as usize).wrapping_sub(1);
                let (right, below) =
                    self.ends.get(block).map_or((0, 0), |&(x, y)| (x.into(), y.into()));
                column = right.max(column + 1);
                next_row = next_row.min(below);
                if writer != 0 && writer <= limit && !list[start..].contains(&(writer - 1)) {
                    list.push(writer - 1);
                }
            }
            row = next_row.clamp(row + 1, y + h);
        }
    }

    /// Adds the blocks that a block reads around it to `list`, as in [`Writers::find`].
    /// For steps that use luma, also those in the luma block at the same position.
    fn find_around(
        &self,
        (list, start, limit): (&mut Vec<u32>, usize, u32),
        plane: usize,
        site: &Site,
        uses_luma: bool,
    ) {
        let (x, y, w, h) = (site.x / 4, site.y / 4, site.w / 4, site.h / 4);
        let (right, below) = (site.above_right / 4, site.below_left / 4);
        let (above, left) = (usize::from(site.have_above), usize::from(site.have_left));
        let mut find = |plane: usize, at, size| {
            self.find((&mut *list, start, limit), plane, at, size);
        };
        // The row above with both corners, then the column to the left.
        find(plane, (x - left, y - above), (left + w + right, above));
        find(plane, (x - left, y), (left, h + below));
        if uses_luma {
            // The same area of luma with the block itself. The filters reach one
            // sample further than two chroma samples, so up to two units.
            let (sx, sy) = (|v: usize| v << self.ss.0, |v: usize| v << self.ss.1);
            let (x0, y0) = (sx(x) - 2 * left, sy(y) - 2 * above);
            find(0, (x0, y0), (2 * left + sx(w + right) + 1, 2 * above));
            find(0, (x0, sy(y)), (2 * left, sy(h + below) + 1));
            find(0, (sx(x), sy(y)), (sx(w), sy(h)));
        }
    }

    /// Notes that the block with this index writes a rectangle of samples.
    fn write(&mut self, index: u32, plane: usize, (x, y): (usize, usize), (w, h): (usize, usize)) {
        for row in y / 4..(y + h) / 4 {
            let start = row * self.stride[plane] + x / 4;
            self.units[plane][start..start + w / 4].fill(index + 1);
        }
    }
}

impl Dependencies {
    fn new(writers: Writers) -> Self {
        Self {
            writers,
            levels: Vec::new(),
            ends: Vec::new(),
            lists: Vec::new(),
            around: Vec::new(),
        }
    }

    /// Lets the next blocks read around a block, see [`Writers::find_around`].
    fn read_around(&mut self, plane: usize, site: &Site, uses_luma: bool) {
        self.around.clear();
        self.writers.find_around((&mut self.around, 0, u32::MAX), plane, site, uses_luma);
    }

    /// Lets the next blocks read nothing outside their own area.
    fn read_nothing(&mut self) {
        self.around.clear();
    }

    /// Lets the next block also read the samples from (left, top) to (right, bottom), or
    /// the nearest ones in the plane.
    fn read_area(&mut self, plane: usize, area: [i32; 4], layout: &PlaneLayout) {
        let unit = |v: i32, size: usize| v.clamp(0, size as i32 - 1) as usize / 4;
        let [x, right] = [area[0], area[2]].map(|v| unit(v, layout.width));
        let [y, bottom] = [area[1], area[3]].map(|v| unit(v, layout.height));
        let size = (right - x + 1, bottom - y + 1);
        self.writers.find((&mut self.around, 0, u32::MAX), plane, (x, y), size);
    }

    /// Adds a block. It also reads its own area, unless no block wrote there before.
    fn add(&mut self, plane: usize, at: (usize, usize), size: (usize, usize), is_first: bool) {
        let start = self.lists.len();
        self.lists.extend(&self.around);
        if !is_first {
            let units = |(x, y): (usize, usize)| (x / 4, y / 4);
            let list = (&mut self.lists, start, u32::MAX);
            self.writers.find(list, plane, units(at), units(size));
        }
        self.writers.write(self.levels.len() as u32, plane, at, size);
        self.end_list(start);
    }

    /// Completes a block whose list starts at `start`.
    fn end_list(&mut self, start: usize) {
        let level = |&i: &u32| self.levels[i as usize] + 1;
        let level = self.lists[start..].iter().map(level).max().unwrap_or(0);
        self.levels.push(level);
        self.ends.push(self.lists.len() as u32);
    }

    /// Adds the blocks of a frame in which no two blocks write the same samples. This
    /// allows to find the lists on all cores.
    fn add_all(&mut self, reconstruction: &Reconstruction, pieces: &[Piece], txs: &[TxBlock]) {
        let txs = || pieces.iter().zip(txs.chunks(Piece::BLOCKS));
        let mut starts = Vec::with_capacity(pieces.len());
        let mut index = 0;
        for (piece, txs) in txs() {
            starts.push(index);
            for (tx, _) in txs.iter().zip(&piece.blocks).filter(|(_, block)| block.is_some()) {
                let (at, size) = ((tx.x.into(), tx.y.into()), tx.size.dims());
                self.writers.write(index, tx.plane.into(), at, size);
                let end = ((at.0 + size.0) / 4, (at.1 + size.1) / 4);
                self.writers.ends.push((end.0 as u16, end.1 as u16));
                index += 1;
            }
        }
        let writers = &self.writers;
        let find = |((piece, txs), &first): ((&Piece, &[TxBlock]), &u32)| {
            let (mut list, mut ends) = (Vec::new(), Vec::new());
            for (tx, block) in txs.iter().zip(&piece.blocks) {
                let Some((_, reads)) = block else { continue };
                let start = ends.last().map_or(0, |&end| end);
                let to = (&mut list, start, first + ends.len() as u32);
                let (site, plane) = (reconstruction.site(tx), usize::from(tx.plane));
                match reads {
                    Reads::Nothing => {}
                    Reads::Plane => writers.find_around(to, plane, &site, false),
                    Reads::PlaneAndLuma => writers.find_around(to, plane, &site, true),
                }
                ends.push(list.len());
            }
            (list, ends)
        };
        let work: Vec<_> = txs().zip(&starts).collect();
        let found: Vec<_> = work.into_par_iter().map(find).collect();
        for (list, ends) in found {
            let mut start = 0;
            for end in ends {
                let first = self.lists.len();
                self.lists.extend_from_slice(&list[start..end]);
                self.end_list(first);
                start = end;
            }
        }
    }

    /// Number of blocks of each level.
    fn level_sizes(&self) -> Vec<usize> {
        let mut sizes = vec![0; self.levels.iter().max().map_or(0, |&max| max as usize + 1)];
        for &level in &self.levels {
            sizes[level as usize] += 1;
        }
        sizes
    }
}

const PUSH_WORDS: usize = 18;

/// The blocks of a frame in the order of decoding.
struct Blocks {
    blocks: Vec<Block>,
    bawps: Vec<Bawp>,
    dependencies: Dependencies,
}

impl Blocks {
    fn push(&mut self, plane: usize, at: (usize, usize), size: (usize, usize), block: Block) {
        self.dependencies.add(plane, at, size, false);
        self.blocks.push(block);
    }

    /// The indices of the blocks, sorted by level.
    fn order(&self, level_sizes: &[usize]) -> Vec<u32> {
        let mut next: Vec<usize> = level_sizes
            .iter()
            .scan(0, |sum, size| Some(std::mem::replace(sum, *sum + size)))
            .collect();
        let mut order = vec![0; self.blocks.len()];
        for (i, &level) in self.dependencies.levels.iter().enumerate() {
            let position = &mut next[level as usize];
            order[*position] = i as u32;
            *position += 1;
        }
        order
    }

    /// Splits the blocks into runs for the shader. Returns the blocks in their order with
    /// the contents of `Waits`, and the number of runs.
    fn runs(&self, order: &[u32]) -> (Vec<Block>, Vec<u32>, usize) {
        let Dependencies { ends, lists, .. } = &self.dependencies;
        let list = |i: usize| {
            let start = if i > 0 { ends[i - 1] } else { 0 };
            &lists[start as usize..ends[i] as usize]
        };
        let count = self.blocks.len();
        let mut run_of = vec![0u32; count];
        // The last block and the length of each run
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(count / 2);
        for &i in order {
            let own = list(i as usize);
            // A block can only wait for its own and earlier runs. It is best in the last one
            // of these if it needs the end of that run.
            let last = own.iter().map(|&other| run_of[other as usize]).max();
            let run = last.filter(|&run| own.contains(&runs[run as usize].0));
            run_of[i as usize] = match run {
                Some(run) => {
                    let (end, length) = &mut runs[run as usize];
                    (*end, *length) = (i, *length + 1);
                    run
                }
                None => {
                    runs.push((i, 1));
                    runs.len() as u32 - 1
                }
            };
        }

        let mut waits = Vec::with_capacity(runs.len() + count + 2 + lists.len());
        let mut start = 0;
        for &(_, length) in &runs {
            waits.push(start);
            start += length;
        }
        waits.push(start);
        let first_list = waits.len();
        waits.resize(first_list + count + 1, 0);
        let mut next = waits[..runs.len()].to_vec();
        let mut positions = vec![0u32; count];
        let mut sorted = vec![0u32; count];
        for &i in order {
            let position = &mut next[run_of[i as usize] as usize];
            positions[i as usize] = *position;
            sorted[*position as usize] = i;
            *position += 1;
        }
        let mut blocks: Vec<_> = sorted.iter().map(|&i| self.blocks[i as usize]).collect();
        for (position, &i) in sorted.iter().enumerate() {
            waits[first_list + position] = waits.len() as u32;
            for &other in list(i as usize) {
                if run_of[other as usize] != run_of[i as usize] {
                    let other = positions[other as usize];
                    waits.push(other);
                    blocks[other as usize].info |= AWAITED;
                }
            }
        }
        waits[first_list + count] = waits.len() as u32;
        (blocks, waits, runs.len())
    }

    /// Adds the steps that finish the prediction of an inter block.
    fn push_blend(&mut self, step: &BlendStep, layout: &PlaneLayout) {
        let plane = usize::from(step.plane);
        match step.blend {
            Blend::Intra { site, prediction, mode, wedge, size } => {
                let mut block = Block::new(step.plane, &site, &Step::Intra(prediction), layout);
                block.info |= INTERINTRA;
                block.map = mode.into();
                if let Some((index, sign)) = wedge {
                    block.map = 1 << 16 | u32::from(sign) << 17 | u32::from(index);
                }
                block.map_stride = size.0 as u32 | (size.1 as u32) << 16;
                self.dependencies.read_around(plane, &site, false);
                self.push(plane, (site.x, site.y), (site.w, site.h), block);
            }
            Blend::Copy(copy) => {
                let BlockCopy { at, size: (w, h), source, .. } = copy;
                let mut block = Block::inter(COPY, step.plane, at, (w, h));
                // In units of 1/16 sample.
                let (x, y) = (source.x >> 6, source.y >> 6);
                (block.map, block.map_stride) = (x as u32, y as u32);
                self.dependencies.read_nothing();
                let last = |v: i32, size: usize| ((v + 15) >> 4) + size as i32 - 1;
                let source = [x >> 4, y >> 4, last(x, w), last(y, h)];
                self.dependencies.read_area(plane, source, layout);
                if let Some(site) = copy.morph {
                    self.bawps.push(Bawp::new(&site, &site, None, None));
                    block.alpha = self.bawps.len() as i32;
                    let (w, h) = (w as i32, h as i32);
                    for (x, y) in [(at.0 as i32, at.1 as i32), site.reference] {
                        self.dependencies.read_area(plane, [x, y - 1, x + w - 1, y - 1], layout);
                        self.dependencies.read_area(plane, [x - 1, y, x - 1, y + h - 1], layout);
                    }
                }
                self.push(plane, at, (w, h), block);
            }
            Blend::Bawp { luma, site, scale, reference } => {
                let BawpSite { at: (x, y), size: (w, h), have_above, have_left, .. } = site;
                let index = self.bawps.len() as u32;
                self.bawps.push(Bawp::new(&luma, &site, scale, Some(reference)));
                let neighbors = Site {
                    x,
                    y,
                    w,
                    h,
                    have_above,
                    have_left,
                    above_right: 0,
                    below_left: 0,
                    bit_depth: 0,
                };
                self.dependencies.read_around(plane, &neighbors, plane > 0);
                // Each workgroup handles up to 64x64 samples.
                for y in (y..(y + h).min(layout.height)).step_by(64) {
                    for x in (x..(x + w).min(layout.width)).step_by(64) {
                        let size = (w.min(64), h.min(64));
                        let mut block = Block::inter(BAWP, step.plane, (x, y), size);
                        block.map = index;
                        self.push(plane, (x, y), size, block);
                    }
                }
            }
        }
    }
}

/// Which earlier blocks a block reads, apart from its own area.
#[derive(Clone, Copy)]
enum Reads {
    Nothing,
    /// The blocks around it.
    Plane,
    /// The blocks around it, and luma at the same position.
    PlaneAndLuma,
}

/// What some transform blocks need, without their order.
struct Piece {
    /// `None` if there is nothing to do.
    blocks: Vec<Option<(Block, Reads)>>,
    transforms: TransformBatch,
    /// Residuals that need no transform. `Block::raw_residual` is a position in it.
    raw: Vec<i32>,
}

impl Piece {
    /// Number of transform blocks in each but the last one.
    const BLOCKS: usize = 512;

    fn new(reconstruction: &Reconstruction, layouts: &[PlaneLayout], txs: &[TxBlock]) -> Self {
        let blocks = Vec::with_capacity(txs.len());
        let mut piece = Self { blocks, transforms: TransformBatch::default(), raw: Vec::new() };
        for tx in txs {
            let block = piece.block(reconstruction, &layouts[usize::from(tx.plane)], tx);
            piece.blocks.push(block);
        }
        piece
    }

    fn block(
        &mut self,
        reconstruction: &Reconstruction,
        layout: &PlaneLayout,
        tx: &TxBlock,
    ) -> Option<(Block, Reads)> {
        let site = reconstruction.site(tx);
        let (mut block, reads) = if reconstruction.is_inter(tx) {
            if tx.coefs == [None, None] {
                return None;
            }
            let block = Block::inter(INTER, tx.plane, (site.x, site.y), (site.w, site.h));
            (block, Reads::Nothing)
        } else {
            let step = reconstruction.step(tx);
            let reads = match step {
                Step::Palette { .. } => Reads::Nothing,
                Step::Cfl { .. } | Step::CflMulti { .. } => Reads::PlaneAndLuma,
                Step::Intra(_) => Reads::Plane,
            };
            (Block::new(tx.plane, &site, &step, layout), reads)
        };
        match reconstruction.residual(tx) {
            None => {}
            Some(Residual::Transform(kind, coefs)) => {
                block.info |= RESIDUAL;
                let start = layout.offset + site.y * layout.stride + site.x;
                self.transforms.push_at(start, layout.stride, tx.size, kind, &coefs);
            }
            Some(Residual::Lossless(residual)) => {
                block.info |= RAW_RESIDUAL;
                block.raw_residual = self.raw.len() as u32;
                self.raw.extend(residual);
            }
        }
        Some((block, reads))
    }
}

/// What the transform blocks of a frame need, apart from their order. This does not
/// depend on motion vectors.
pub(crate) struct PreparedBlocks {
    pieces: Vec<Piece>,
    transforms: TransformBatch,
    raw: Vec<i32>,
}

impl PreparedBlocks {
    pub fn new(frame: &CodedFrame, layouts: &[PlaneLayout]) -> Self {
        let CodedFrame { sequence: seq, header, parsed, .. } = frame;
        let reconstruction = Reconstruction::new(seq, header, parsed);
        let mut pieces: Vec<Piece> = parsed
            .tx_blocks
            .par_chunks(Piece::BLOCKS)
            .map(|txs| Piece::new(&reconstruction, layouts, txs))
            .collect();
        let mut transforms = TransformBatch::default();
        let mut raw = Vec::new();
        for piece in &mut pieces {
            for (block, _) in piece.blocks.iter_mut().flatten() {
                block.raw_residual += raw.len() as u32;
            }
            raw.append(&mut piece.raw);
            transforms.append(std::mem::take(&mut piece.transforms));
        }
        Self { pieces, transforms, raw }
    }
}

/// The input of the shader for a frame.
pub(crate) struct PredictInput {
    blocks: Vec<Block>,
    waits: Vec<u32>,
    /// Zero if blocks cannot wait for each other. Then they are sorted by level.
    run_count: usize,
    bawps: Vec<Bawp>,
    raw: Vec<i32>,
    /// Number of blocks of each level.
    levels: Vec<usize>,
}

/// Makes the input for a frame while its motion vectors become known.
pub(crate) struct PredictBuilder {
    pieces: Vec<Piece>,
    raw: Vec<i32>,
    blocks: Blocks,
    /// The next transform block
    next: usize,
    /// Steps that were not added yet, in decoding order.
    blends: Vec<BlendStep>,
}

impl PredictBuilder {
    /// Returns also the residuals that need an inverse transform.
    pub fn new(
        frame: &CodedFrame,
        prepared: PreparedBlocks,
        layouts: &[PlaneLayout],
    ) -> (Self, TransformBatch) {
        let PreparedBlocks { pieces, transforms, raw } = prepared;
        let ss = frame.sequence.chroma_format.subsampling();
        let blocks = Blocks {
            blocks: Vec::with_capacity(frame.parsed.tx_blocks.len()),
            bawps: Vec::new(),
            dependencies: Dependencies::new(Writers::new(layouts, ss)),
        };
        (Self { pieces, raw, blocks, next: 0, blends: Vec::new() }, transforms)
    }

    /// Adds steps of inter blocks. They must be complete for the blocks before `end`.
    pub fn add(
        &mut self,
        frame: &CodedFrame,
        blends: Vec<BlendStep>,
        end: usize,
        layouts: &[PlaneLayout],
    ) {
        self.blends.extend(blends);
        // Slices take blocks from several tiles.
        self.blends.sort_by_key(|step| step.block);
        let count = self.blends.partition_point(|step| (step.block as usize) < end);
        let later = self.blends.split_off(count);
        let mut blends = std::mem::replace(&mut self.blends, later).into_iter().peekable();
        let CodedFrame { sequence: seq, header, parsed, .. } = frame;
        let reconstruction = Reconstruction::new(seq, header, parsed);
        let blocks = &mut self.blocks;
        for tx in &parsed.tx_blocks[self.next..] {
            if tx.block as usize >= end {
                break;
            }
            let prepared = &self.pieces[self.next / Piece::BLOCKS].blocks;
            let prepared = &prepared[self.next % Piece::BLOCKS];
            self.next += 1;
            while let Some(step) = blends.next_if(|step| step.block <= tx.block) {
                blocks.push_blend(&step, &layouts[usize::from(step.plane)]);
            }
            let Some((block, reads)) = prepared else { continue };
            let (site, plane) = (reconstruction.site(tx), usize::from(tx.plane));
            match reads {
                Reads::Nothing => blocks.dependencies.read_nothing(),
                Reads::Plane => blocks.dependencies.read_around(plane, &site, false),
                Reads::PlaneAndLuma => blocks.dependencies.read_around(plane, &site, true),
            }
            // Only the steps of inter blocks write to the same samples.
            let is_first = !reconstruction.is_inter(tx);
            let (at, size) = ((site.x, site.y), (site.w, site.h));
            blocks.dependencies.add(plane, at, size, is_first);
            blocks.blocks.push(*block);
        }
        for step in blends {
            blocks.push_blend(&step, &layouts[usize::from(step.plane)]);
        }
    }

    /// Adds the remaining blocks, which have no steps of inter blocks except `blends`.
    /// `can_wait` tells whether blocks can wait for each other on the device.
    pub fn finish(
        mut self,
        frame: &CodedFrame,
        blends: Vec<BlendStep>,
        layouts: &[PlaneLayout],
        can_wait: bool,
    ) -> PredictInput {
        if self.next == 0 && self.blends.is_empty() && blends.is_empty() {
            let CodedFrame { sequence: seq, header, parsed, .. } = frame;
            let reconstruction = Reconstruction::new(seq, header, parsed);
            let own = self.pieces.iter().flat_map(|piece| piece.blocks.iter().flatten());
            self.blocks.blocks.extend(own.map(|(block, _)| block));
            self.blocks.dependencies.add_all(&reconstruction, &self.pieces, &parsed.tx_blocks);
        } else {
            self.add(frame, blends, usize::MAX, layouts);
        }
        let Self { mut blocks, raw, .. } = self;
        let levels = blocks.dependencies.level_sizes();
        let bawps = std::mem::take(&mut blocks.bawps);
        let order = blocks.order(&levels);
        let (blocks, waits, run_count) = if can_wait {
            blocks.runs(&order)
        } else {
            (order.iter().map(|&i| blocks.blocks[i as usize]).collect(), Vec::new(), 0)
        };
        PredictInput { blocks, waits, run_count, bawps, raw, levels }
    }
}

/// Predicts all blocks of a frame that need their neighbors, and adds all residuals.
pub(crate) struct PredictPass {
    context: Arc<Context>,
    program: Program,
    tables: Buffer<i32>,
    // Kept between frames, because allocating is slow.
    blocks: Option<Buffer<Block>>,
    waits: Option<Buffer<u32>>,
    progress: Option<Buffer<u32>>,
    bawps: Option<Buffer<Bawp>>,
    raw_residuals: Option<Buffer<i32>>,
    color_maps: Option<Buffer<u8>>,
    /// Number of blocks of each level.
    levels: Vec<usize>,
    run_count: usize,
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
            program: Program::new(context, 10, PUSH_WORDS * 4, &[shader!("predict")])?,
            tables: Buffer::from_slice(context, &table_data())?,
            blocks: None,
            waits: None,
            progress: None,
            bawps: None,
            raw_residuals: None,
            color_maps: None,
            levels: Vec::new(),
            run_count: 0,
            push: [0; PUSH_WORDS],
        })
    }

    /// Uploads the input for a frame, apart from the transforms.
    pub fn prepare(
        &mut self,
        frame: &CodedFrame,
        input: &PredictInput,
        layouts: &[PlaneLayout],
    ) -> Result<()> {
        let CodedFrame { sequence: seq, parsed, .. } = frame;
        let PredictInput { blocks, waits, run_count, bawps, raw, levels } = input;
        self.run_count = *run_count;
        self.levels.clone_from(levels);
        let ss = seq.chroma_format.subsampling();
        let context = &self.context;
        let upload = MemoryUse::Upload;
        Buffer::reserve(&mut self.blocks, context, blocks.len(), upload)?.write(0, blocks);
        Buffer::reserve(&mut self.waits, context, waits.len(), upload)?.write(0, waits);
        Buffer::reserve(&mut self.progress, context, blocks.len() + 1, MemoryUse::Device)?;
        Buffer::reserve(&mut self.bawps, context, bawps.len(), upload)?.write(0, bawps);
        Buffer::reserve(&mut self.raw_residuals, context, raw.len(), upload)?.write(0, raw);
        // The shader reads whole words.
        let maps = &parsed.color_maps;
        let size = maps.len().next_multiple_of(4);
        Buffer::reserve(&mut self.color_maps, context, size, upload)?.write(0, maps);

        self.push[1..6].copy_from_slice(&[
            seq.bit_depth.into(),
            ss.0 as i32,
            ss.1 as i32,
            seq.cfl_ds_filter_index.into(),
            *run_count as i32,
        ]);
        for (values, plane) in self.push[6..].chunks_mut(4).zip(layouts) {
            values.copy_from_slice(&plane.words());
        }
        Ok(())
    }

    /// Length of the longest chain of blocks that depend on each other.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Records the prediction of the prepared frame. `residuals` must be readable
    /// by shaders; the caller makes `samples` visible to what follows. `references`
    /// describes the reference frames.
    pub fn record(
        &self,
        commands: Commands,
        samples: vk::Buffer,
        residuals: vk::Buffer,
        references: vk::Buffer,
    ) {
        let (Some(blocks), Some(raw), Some(maps), Some(bawps)) =
            (&self.blocks, &self.raw_residuals, &self.color_maps, &self.bawps)
        else {
            panic!("prepare() comes first");
        };
        let (Some(waits), Some(progress)) = (&self.waits, &self.progress) else {
            panic!("prepare() comes first");
        };
        let buffers = [
            blocks.raw,
            samples,
            residuals,
            raw.raw,
            maps.raw,
            self.tables.raw,
            bawps.raw,
            references,
            waits.raw,
            progress.raw,
        ];
        self.program.set_buffers(&buffers);
        self.program.bind(commands, 0);
        self.program.push(commands, 0, &self.push);
        if self.run_count > 0 {
            self.context.clear_buffer(commands, progress.raw);
            self.program.dispatch_range(commands, 0..self.run_count);
            return;
        }
        let mut first = 0;
        for (level, &count) in self.levels.iter().enumerate() {
            if level > 0 {
                barrier(&self.context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            }
            self.program.dispatch_range(commands, first..first + count);
            first += count;
        }
    }
}
