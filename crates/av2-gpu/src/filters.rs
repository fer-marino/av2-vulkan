//! The in-loop filters of a frame.
use crate::{
    context::{barrier, Commands, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::{filters::gdf_tables, Stage, SubPu, SubPus};
use av2_dsp::{ccso, deblock, plane::Plane, restoration::Classifier, tables::restoration::*};
use rayon::prelude::*;
use std::{
    ops::Range,
    sync::Arc,
    time::{Duration, Instant},
};

const _: () = assert!(cfg!(target_endian = "little"));

/// Mirrors `Plane` in shaders/filters.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct PlaneInfo {
    size: [i32; 2],
    stride: i32,
    offset: i32,
    subsampling: [i32; 2],
    unit_offset: i32,
    unit_stride: i32,
    lr_unit_size: i32,
    lr_units: i32,
    lr_unit_cols: i32,
    lr_filters: i32,
    lr_filter_count: i32,
    ccso_step: i32,
    ccso_position: [i32; 2],
    ccso_classifier: i32,
    ccso_band_shift: i32,
    ccso_band_only: i32,
    ccso_offsets: i32,
}

/// Mirrors `Frame` in shaders/filters.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct FrameInfo {
    bit_depth: i32,
    mi_rows: i32,
    mi_cols: i32,
    cell_cols: i32,
    cells: i32,
    cdef_strengths: i32,
    subclasses: i32,
    class_bias: i32,
    cdef_damping: i32,
    luma_filter: i32,
    pc_wiener_set: i32,
    gdf: i32,
    gdf_reference: i32,
    gdf_pix_scale: i32,
    planes: [PlaneInfo; 3],
}

/// The tables that shaders/restoration.comp uses, in the order of its constants.
fn table_data() -> Vec<i32> {
    let mut data: Vec<i32> = Vec::new();
    data.extend(PC_WIENER_FILTERS.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(PC_WIENER_LUT_TO_CLASS.iter().map(|&v| i32::from(v)));
    data.extend(PC_WIENER_SUB_CLASSIFY.as_flattened().iter().map(|&v| i32::from(v)));
    let values = |values: &[i16]| values.iter().map(|&v| i32::from(v)).collect::<Vec<_>>();
    for (alphas, weights) in GDF_ALPHA.iter().flatten().zip(GDF_WEIGHT.iter().flatten()) {
        for (k, alphas) in alphas.iter().enumerate() {
            for (category, &alpha) in alphas.iter().enumerate() {
                let bits = |i: usize| (i32::from(weights[i][k][category]) & 0x3ff) << (10 * i);
                data.extend([alpha.into(), bits(0) | bits(1) | bits(2)]);
            }
        }
    }
    data.extend(values(GDF_BIAS.as_flattened().as_flattened()));
    data.extend(GDF_INTRA_ERROR.as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(GDF_INTER_ERROR.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data
}

/// Everything about a frame that the shaders read, except its samples.
pub(crate) struct FilterInput {
    frame: FrameInfo,
    units: Vec<u32>,
    side: Vec<i32>,
    /// What [`FilterInput::add_rows`] needs for each plane, unless there is nothing to add.
    unit_planes: Vec<UnitPlane>,
}

/// The parts of blocks from the row `first` on, in 4x4 luma units.
#[derive(Clone, Copy)]
pub(crate) struct SubPuRows<'a> {
    pub first: usize,
    pub grids: Option<&'a [Grid<SubPu>; 2]>,
}

impl SubPuRows<'_> {
    /// Rows that the ones after them need, which is one row of 4x4 chroma units.
    pub const BEFORE: usize = 2;
}

fn pack_filter(filter: &[i8; 18]) -> impl Iterator<Item = i32> + '_ {
    filter.chunks(4).map(|four| {
        let mut bytes = [0u8; 4];
        for (byte, &value) in bytes.iter_mut().zip(four) {
            *byte = value as u8;
        }
        i32::from_le_bytes(bytes)
    })
}

impl FilterInput {
    /// This does not need the motion vectors, but `add_rows` must follow for all rows.
    pub fn new(frame: &CodedFrame, planes: &[PlaneLayout]) -> Self {
        let mut unit_planes = Vec::new();
        let units = planes.iter().map(|plane| plane.width / 4 * (plane.height / 4)).sum();
        let mut units = Vec::with_capacity(units);
        let CodedFrame { sequence: seq, header: h, parsed, .. } = frame;
        let tip = tip_output(h);
        let bit_depth = u32::from(seq.bit_depth);
        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let mut side = Vec::new();

        // Deblocking thresholds: 512 pairs for each filter level.
        for i in 0..4 {
            let plane = [0, 0, 1, 2][i];
            for qindex in 0..512 {
                let delta = h.quant.ac_delta[plane];
                let q = if qindex == 0 && delta <= 0 {
                    0
                } else {
                    (qindex + delta).clamp(1, h.quant.max_q)
                };
                // DF_DELTA_SCALE is 8.
                let level = match tip {
                    Some(_) => h.quant.base_q_idx + delta,
                    None => q + 8 * h.deblock_delta_q[i],
                };
                let (q, s) = deblock::thresholds(level, h.quant.quantizer(level, 0), bit_depth);
                side.extend([q, s]);
            }
        }

        let cell_cols = mi_cols.div_ceil(16);
        let cells = side.len();
        for row in (0..mi_rows).step_by(16) {
            for col in (0..mi_cols).step_by(16) {
                let tile = h.tiles.bounds(h.tiles.containing(row, col), h.mi_rows, h.mi_cols);
                let region = if seq.disable_loopfilters_across_tiles {
                    tile.clone()
                } else {
                    [0..mi_rows, 0..mi_cols]
                };
                for [rows, cols] in [tile, region] {
                    let ends = [cols.start, cols.end, rows.start, rows.end];
                    side.extend(ends.map(|v| v as i32 * 4));
                }
                side.push(match h.cdef {
                    Some(_) => parsed.cdef_idx.at(row / 16, col / 16).into(),
                    None => -1,
                });
                let mut flags = 0;
                for plane in 0..planes.len() {
                    if h.ccso[plane].is_some() {
                        let shift = h.ccso_luma_size_log2 - 2;
                        let on = parsed.ccso_blocks[plane].at(row >> shift, col >> shift);
                        flags |= i32::from(on) << plane;
                    }
                }
                if let Some(gdf) = &h.gdf {
                    let size = gdf.block_size as usize / 4;
                    let on = !gdf.per_block || parsed.gdf_blocks.at(row / size, col / size);
                    flags |= i32::from(on) << 3;
                }
                if !parsed.active.at(row / 16, col / 16) {
                    // Without CCSO, and marked for the restoration.
                    flags = flags & 8 | 16;
                }
                side.push(flags);
            }
        }

        let cdef_strengths = side.len();
        for s in h.cdef.iter().flat_map(|cdef| &cdef.strengths) {
            side.extend([s.y_pri, s.y_sec, s.uv_pri, s.uv_sec].map(i32::from));
        }
        let subclasses = side.len();
        side.extend(h.subclass_lookup.iter().flat_map(|l| l.iter()).map(|&v| i32::from(v)));
        let class_bias = side.len();
        let base_q = h.quant.base_q_idx;
        let classifier = Classifier::new(base_q, h.quant.quantizer(base_q, 0), bit_depth);
        side.extend(classifier.bias.as_flattened());
        let gdf = h.gdf.as_ref().map(|gdf| gdf_tables(h, gdf, bit_depth));

        let mut infos = [PlaneInfo::default(); 3];
        for (i, plane) in planes.iter().enumerate() {
            let (ss_x, ss_y) = if i > 0 { seq.chroma_format.subsampling() } else { (0, 0) };
            let info = &mut infos[i];
            info.size = [plane.width as i32, plane.height as i32];
            info.stride = plane.stride as i32;
            info.offset = plane.offset as i32;
            info.subsampling = [ss_x as i32, ss_y as i32];
            info.unit_offset = units.len() as i32;
            info.unit_stride = (plane.width / 4) as i32;
            match tip {
                Some(tip) => tip_units(seq, h, tip, plane, (ss_x, ss_y), &mut units),
                None => {
                    let plane = UnitPlane::new(frame, i, (ss_x, ss_y), units.len());
                    units.resize(units.len() + plane.rows * plane.columns.len(), 0);
                    unit_planes.push(plane);
                }
            }

            let lr = &h.lr[i];
            if lr.restoration_type != RestorationType::None {
                let grid = &parsed.lr_units[i];
                info.lr_unit_size = lr.unit_size as i32;
                info.lr_units = side.len() as i32;
                info.lr_unit_cols = grid.cols as i32;
                for row in 0..grid.rows {
                    for col in 0..grid.cols {
                        let unit = grid.at(row, col);
                        side.push(match unit.restoration_type {
                            RestorationType::PcWiener => 1,
                            RestorationType::WienerNonsep => 2,
                            _ => 0,
                        });
                        side.extend(pack_filter(&unit.wiener));
                    }
                }
                // Only luma has classes.
                let count = lr.frame_filters.len().min(if i == 0 { usize::MAX } else { 1 });
                info.lr_filters = side.len() as i32;
                info.lr_filter_count = count as i32;
                side.extend(lr.frame_filters[..count].iter().flat_map(pack_filter));
            }
            if let Some(ccso) = &h.ccso[i] {
                let (scale, quant) = (usize::from(ccso.scale_idx), usize::from(ccso.quant_idx));
                let (dy, dx) = ccso::POSITIONS[usize::from(ccso.ext_filter)];
                info.ccso_step = ccso::QUANT_SIZE[scale][quant];
                info.ccso_position = [dy as i32, dx as i32];
                info.ccso_classifier = ccso.edge_clf.into();
                info.ccso_band_shift = bit_depth as i32 - i32::from(ccso.max_band_log2);
                info.ccso_band_only = ccso.bo_only.into();
                info.ccso_offsets = side.len() as i32;
                let offsets = ccso.offsets.as_flattened().as_flattened();
                side.extend(offsets.iter().map(|&v| i32::from(v)));
            }
        }
        let frame = FrameInfo {
            bit_depth: bit_depth as i32,
            mi_rows: mi_rows as i32,
            mi_cols: mi_cols as i32,
            cell_cols: cell_cols as i32,
            cells: cells as i32,
            cdef_strengths: cdef_strengths as i32,
            subclasses: subclasses as i32,
            class_bias: class_bias as i32,
            cdef_damping: h.cdef.as_ref().map_or(0, |c| c.damping.into()),
            luma_filter: seq.cfl_ds_filter_index.into(),
            pc_wiener_set: classifier.filter_set as i32,
            gdf: gdf.map_or(-1, |tables| tables.qp as i32),
            gdf_reference: gdf.map_or(0, |tables| tables.reference as i32),
            gdf_pix_scale: h.gdf.as_ref().map_or(0, |g| g.pix_scale),
            planes: infos,
        };
        Self { frame, units, side, unit_planes }
    }

    /// Adds some rows of 4x4 luma units. Their start and end must be multiples of 64, or the end
    /// of the frame. `sub_pus` must also contain [`SubPuRows::BEFORE`] rows before them.
    pub fn add_rows(&mut self, frame: &CodedFrame, rows: Range<usize>, sub_pus: SubPuRows) {
        for (i, plane) in self.unit_planes.iter().enumerate() {
            plane.add_rows(frame, i, rows.clone(), sub_pus, &mut self.units);
        }
    }
}

/// The parameters of a frame that is only made of the motion field.
fn tip_output(h: &FrameHeader) -> Option<&TipParams> {
    h.inter.as_ref().map(|inter| &inter.tip).filter(|tip| tip.mode == TipFrameMode::AsOutput)
}

/// Like [`UnitPlane`] for the deblocking filter for TIP process, section 7.16.
fn tip_units(
    seq: &SequenceHeader,
    h: &FrameHeader,
    tip: &TipParams,
    plane: &PlaneLayout,
    (ss_x, ss_y): (u32, u32),
    units: &mut Vec<u32>,
) {
    let fine = seq.enable_tip_refinemv && tip.interp_filter == interp_filter::SHARP;
    let part = if fine { 2 } else { 4 };
    let starts = |starts: &[u32], count: usize, ss: u32| -> Vec<bool> {
        let is_start = |at: usize| starts.iter().any(|&s| (s as usize) << h.tiles.sb_shift == at);
        (0..count).map(|at| is_start(at << ss)).collect()
    };
    let (rows, cols) = (plane.height / 4, plane.width / 4);
    let tile_cols = starts(&h.tiles.col_starts, cols, ss_x);
    let tile_rows = starts(&h.tiles.row_starts, rows, ss_y);
    let across_tiles = !seq.disable_loopfilters_across_tiles;
    let edge = |at: usize, ss: u32, tile_edge: bool| {
        at > 0 && (at << ss).is_multiple_of(part) && (across_tiles || !tile_edge)
    };
    let sizes = (part.ilog2() - ss_x) << 3 | (part.ilog2() - ss_y) << 6;
    for row in 0..rows {
        let top = u32::from(edge(row, ss_y, tile_rows[row])) << 1;
        units.extend((0..cols).map(|col| {
            let left = u32::from(edge(col, ss_x, tile_cols[col]));
            left | top | u32::from(tile_cols[col]) << 2 | sizes
        }));
    }
}

/// What the deblocking filter needs to know about a block.
#[derive(Clone, Copy, Default)]
struct BlockEdges {
    /// The bits of the block in each word, and those below.
    word: u32,
    /// The whole block
    size: SubPu,
}

impl BlockEdges {
    /// Only the edges of the block itself are filtered.
    const SKIP: u32 = 1 << 30;
    /// The left and top edges are not filtered at all: in copies of a reference.
    const INACTIVE: u32 = 1 << 31;
}

/// A row of units of one plane. The first entry repeats the first unit, so that it has no
/// left edge.
#[derive(Default)]
struct UnitRow {
    transforms: Vec<TxInfo>,
    /// The part of a block, or the whole block.
    sub_pus: Vec<SubPu>,
    blocks: Vec<u32>,
    /// Copied from the blocks
    words: Vec<u32>,
    sizes: Vec<SubPu>,
}

/// Reads one value for each unit from a row with one for each 4x4 luma unit.
fn read_units<T: Copy>(row: &[T], ss_x: u32, cols: usize, to: &mut Vec<T>) {
    to.clear();
    to.push(row[0]);
    if ss_x == 0 {
        to.extend_from_slice(&row[..cols]);
    } else {
        to.extend(row.as_chunks::<2>().0.iter().take(cols).map(|pair| pair[0]));
    }
}

/// A unit with the one on the other side of its edge.
struct UnitPair {
    transforms: [TxInfo; 2],
    sub_pus: [SubPu; 2],
    /// Whether these are different blocks.
    block_edge: bool,
    skip: bool,
}

impl UnitPair {
    /// The bits for the edge between two units, without the shifts for the direction:
    /// whether there is one, log2 of the size minus 2, whether it is weak. `length`
    /// selects the width or the height.
    ///
    /// There are no branches, so that the compiler can do this for several units at once.
    #[inline(always)]
    fn edge(&self, length: impl Fn((u32, u32)) -> u32) -> [u32; 3] {
        let Self { transforms: [tx_q, tx_p], sub_pus: [sub_q, sub_p], block_edge, skip } = *self;
        let tx_edge = tx_q.position() != tx_p.position();
        let sub_edge = sub_q.position() != sub_p.position();
        // filt_max_size(): the part of a block limits the size of the transform.
        let limit = |tx: u32, sub_pu: u32| {
            let inside = !tx_edge & ((tx == 3) | ((tx == 4) & (sub_pu == 4)));
            let limited = if inside { tx.wrapping_sub(1) } else { sub_pu };
            let is_inside = tx < sub_pu;
            (if is_inside | !sub_edge { tx } else { limited }, sub_edge & !is_inside)
        };
        let (size_q, is_edge) = limit(length(tx_q.log2_dims()), length(sub_q.log2_dims()));
        let (size_p, _) = limit(length(tx_p.log2_dims()), length(sub_p.log2_dims()));
        let on = (tx_edge & (block_edge | !skip)) | (is_edge & !block_edge);
        let on = u32::from(on);
        [on, on * size_q.min(size_p).wrapping_sub(2), on & u32::from(!tx_edge)]
    }
}

/// Writes the words of a row of units. `columns` has the bits that depend on the column, and
/// those that stay, like `top_mask`.
fn write_units(
    units: &mut [u32],
    own: &UnitRow,
    above: &UnitRow,
    columns: &[[u32; 2]],
    top_mask: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2(units: &mut [u32], own: &UnitRow, above: &UnitRow, c: &[[u32; 2]], top: u32) {
            write_units_portable(units, own, above, c, top);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has the feature.
            return unsafe { with_avx2(units, own, above, columns, top_mask) };
        }
    }
    write_units_portable(units, own, above, columns, top_mask);
}

#[inline(always)]
fn write_units_portable(
    units: &mut [u32],
    own: &UnitRow,
    above: &UnitRow,
    columns: &[[u32; 2]],
    top_mask: u32,
) {
    // Slices of the same length, so that the loop needs no checks.
    let (cols, n) = (units.len(), units.len() + 1);
    let UnitRow { transforms, sub_pus, blocks, words, .. } = own;
    let (transforms, sub_pus) = (&transforms[..n], &sub_pus[..n]);
    let (blocks, words) = (&blocks[..n], &words[..n]);
    let above_transforms = &above.transforms[..n];
    let (above_sub_pus, above_blocks) = (&above.sub_pus[..n], &above.blocks[..n]);
    let (units, columns) = (&mut units[..cols], &columns[..cols]);
    for at in 1..n {
        let word = words[at];
        let skip = word & BlockEdges::SKIP != 0;
        let left = UnitPair {
            transforms: [transforms[at], transforms[at - 1]],
            sub_pus: [sub_pus[at], sub_pus[at - 1]],
            block_edge: blocks[at] != blocks[at - 1],
            skip,
        };
        let top = UnitPair {
            transforms: [transforms[at], above_transforms[at]],
            sub_pus: [sub_pus[at], above_sub_pus[at]],
            block_edge: blocks[at] != above_blocks[at],
            skip,
        };
        let ([on, size, weak], [top_on, top_size, top_weak]) =
            (left.edge(|(w, _)| w), top.edge(|(_, h)| h));
        let edges = on | size << 3 | weak << 11;
        let edges = edges | top_on << 1 | top_size << 6 | top_weak << 12;
        let edges = if word & BlockEdges::INACTIVE != 0 { 0 } else { edges };
        let [tile, mask] = columns[at - 1];
        units[at - 1] = word & !(BlockEdges::SKIP | BlockEdges::INACTIVE)
            | u32::from(transforms[at].skip()) << 10
            | tile
            | edges & mask & top_mask;
    }
}

/// The words for the 4x4 units of a plane. The bits are those of the constants in
/// shaders/filters.glsl, with log2 of the filter size for the left and the top edge minus 2
/// from bits 3 and 6, and the quantizer index from bit 16.
struct UnitPlane {
    subsampling: (u32, u32),
    /// Position of the first one
    offset: usize,
    rows: usize,
    blocks: Vec<BlockEdges>,
    /// For `write_units`
    columns: Vec<[u32; 2]>,
}

impl UnitPlane {
    fn new(frame: &CodedFrame, plane: usize, (ss_x, ss_y): (u32, u32), offset: usize) -> Self {
        let CodedFrame { sequence: seq, header: h, parsed, .. } = frame;
        let blocks: Vec<_> = parsed
            .blocks
            .iter()
            .map(|b| {
                let qindex = h.qindex(b.segment_id.into(), Some(b.q_index.into()));
                let (row, col, size) = if plane > 0 {
                    (b.chroma_mi_row, b.chroma_mi_col, b.chroma_mi_size)
                } else {
                    (b.mi_row, b.mi_col, b.size)
                };
                let mut word = u32::from(b.lossless) << 9 | (qindex as u32) << 16;
                if b.skip && b.is_inter && b.has_luma {
                    word |= BlockEdges::SKIP;
                }
                if !parsed.active.at(usize::from(b.mi_row) / 16, usize::from(b.mi_col) / 16) {
                    word |= BlockEdges::INACTIVE;
                }
                // Max_Tx_Size_Rect
                let size = (size.width().min(64), size.height().min(64));
                BlockEdges { word, size: SubPu::new((row.into(), col.into()), size) }
            })
            .collect();
        let across_tiles = !seq.disable_loopfilters_across_tiles;
        let (rows, cols) = (h.mi_rows as usize >> ss_y, h.mi_cols as usize >> ss_x);
        let columns: Vec<[u32; 2]> = (0..cols)
            .map(|col| {
                let tile_edge = is_tile_start(h, &h.tiles.col_starts, col << ss_x);
                let filtered = across_tiles || !tile_edge;
                [u32::from(tile_edge) << 2, if filtered { !0 } else { !LEFT_EDGE }]
            })
            .collect();

        Self { subsampling: (ss_x, ss_y), offset, rows, blocks, columns }
    }

    fn add_rows(
        &self,
        frame: &CodedFrame,
        plane: usize,
        luma_rows: Range<usize>,
        sub_pus: SubPuRows,
        units: &mut [u32],
    ) {
        let Self { subsampling: (ss_x, ss_y), offset, rows, ref blocks, ref columns } = *self;
        let CodedFrame { sequence: seq, header: h, parsed, .. } = frame;
        let block_map = &parsed.block_map[usize::from(plane > 0)];
        let tx_map = &parsed.tx_map[plane];
        let filters_sub_pus = h.inter.as_ref().is_some_and(|inter| inter.allow_df_sub_pu);
        let SubPuRows { first, grids } = sub_pus;
        let sub_pus = grids.filter(|_| filters_sub_pus);
        let sub_pus = sub_pus.map(|sub_pus| &sub_pus[usize::from(plane > 0)]);
        let across_tiles = !seq.disable_loopfilters_across_tiles;
        let cols = columns.len();
        let read = |row: usize, above: Option<&UnitRow>, to: &mut UnitRow| {
            to.transforms.clear();
            to.transforms.push(tx_map.at(row, 0));
            to.transforms.extend_from_slice(&tx_map.row(row)[..cols]);
            read_units(block_map.row(row << ss_y), ss_x, cols, &mut to.blocks);
            // Most rows have the same blocks as the one above them.
            if let Some(above) = above.filter(|above| above.blocks == to.blocks) {
                to.words.clone_from(&above.words);
                to.sizes.clone_from(&above.sizes);
            } else {
                to.words.clear();
                to.words.extend(to.blocks.iter().map(|&b| blocks[b as usize].word));
                to.sizes.clear();
                to.sizes.extend(to.blocks.iter().map(|&b| blocks[b as usize].size));
            }
            match sub_pus {
                Some(sub_pus) => {
                    read_units(sub_pus.row((row << ss_y) - first), ss_x, cols, &mut to.sub_pus);
                    for (own, &size) in to.sub_pus.iter_mut().zip(&to.sizes) {
                        *own = if own.is_none() { size } else { *own };
                    }
                }
                None if filters_sub_pus => to.sub_pus.clone_from(&to.sizes),
                None => to.sub_pus.resize(cols + 1, SubPu::default()),
            }
        };
        let [start, end] = [luma_rows.start, luma_rows.end].map(|row| (row >> ss_y).min(rows));
        // Several bands for each task, because starting one takes some time as well.
        let units = &mut units[offset..][start * cols..end * cols];
        let bands = units.par_chunks_mut(cols * 32).enumerate().with_min_len(4);
        bands.for_each_init(<[UnitRow; 2]>::default, |[above, own], (band, units)| {
            let first = start + band * 32;
            read(first.saturating_sub(1), None, above);
            for (i, units) in units.chunks_exact_mut(cols).enumerate() {
                let row = first + i;
                read(row, Some(above), own);
                let is_start = is_tile_start(h, &h.tiles.row_starts, row << ss_y);
                let has_top = row > 0 && (across_tiles || !is_start);
                let top_mask = if has_top { !0 } else { !TOP_EDGE };
                write_units(units, own, above, columns, top_mask);
                std::mem::swap(above, own);
            }
        });
    }
}

fn is_tile_start(h: &FrameHeader, starts: &[u32], at: usize) -> bool {
    starts.iter().any(|&s| (s as usize) << h.tiles.sb_shift == at)
}

const LEFT_EDGE: u32 = 1;
const TOP_EDGE: u32 = 2;

// Indices of the shaders in the program.
const DEBLOCKING: usize = 0;
const CDEF: usize = 1;
const CCSO: usize = 2;
/// The first of those in [`RESTORATION_CONSTANTS`].
const RESTORATION: usize = 3;

/// Specialization constants: chroma, with GDF, [`FilterPass::same_region`].
const RESTORATION_CONSTANTS: [[u32; 3]; 6] =
    [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1]];

/// Where the time of one [`FilterPass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct FilterTimes {
    /// Deriving the input of the shaders from the parsed frame.
    pub prepare: Duration,
    /// Allocating buffers and copying the input to them.
    pub upload: Duration,
    /// From the submission until the queue is idle.
    pub submit: Duration,
    pub readback: Duration,
    /// Device times of the stages and of copying the result to host memory, if
    /// the device supports timestamps.
    pub gpu: Option<[Duration; 5]>,
}

const BINDINGS: usize = 7;

/// Applies the in-loop filters to reconstructed frames.
pub struct FilterPass {
    context: Arc<Context>,
    /// The shaders are at [`DEBLOCKING`] and the indices after it.
    program: Program,
    tables: Buffer<i32>,
    // Kept between runs, because allocating is slow.
    frame: Buffer<FrameInfo>,
    units: Option<Buffer<u32>>,
    side: Option<Buffer<i32>>,
    /// CurrFrame, CdefFrame and LrFrame.
    samples: [Option<Buffer<u16>>; 3],
    /// Buffers that can replace those that [`FilterPass::take`] took.
    spare: Vec<Buffer<u16>>,
    result: Option<Buffer<u16>>,
    layouts: Vec<PlaneLayout>,
    /// Whether the filters can read the same area from everywhere in a group of rows
    /// that contains the end of a tile.
    same_region: bool,
    times: FilterTimes,
}

impl FilterPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_per_stage_descriptor_storage_buffers < BINDINGS as u32
        {
            return Err(Error::Limit("compute workgroup or storage buffers"));
        }
        let shaders = [shader!("deblock"), shader!("cdef"), shader!("ccso")];
        let mut program = Program::new(context, BINDINGS, 8, &shaders)?;
        for constants in RESTORATION_CONSTANTS {
            program.add(shader!("restoration"), &constants)?;
        }
        Ok(Self {
            program,
            tables: Buffer::from_slice(context, &table_data())?,
            frame: Buffer::new(context, 1, MemoryUse::Upload)?,
            context: context.clone(),
            units: None,
            side: None,
            samples: [None, None, None],
            spare: Vec::new(),
            result: None,
            layouts: Vec::new(),
            same_region: true,
            times: FilterTimes::default(),
        })
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> FilterTimes {
        self.times
    }

    /// Makes room for the samples of a frame. `input_use` is the use of the buffer for
    /// the reconstructed ones.
    pub(crate) fn reserve(
        &mut self,
        frame: &CodedFrame,
        layouts: &[PlaneLayout],
        input_use: MemoryUse,
    ) -> Result<()> {
        let h = &frame.header;
        let max_groups = self.context.limits.max_compute_work_group_count;
        if h.mi_cols.div_ceil(8) > max_groups[0] || (h.mi_rows + 2).div_ceil(8) > max_groups[1] {
            return Err(Error::Limit("maxComputeWorkGroupCount"));
        }
        self.layouts = layouts.to_vec();
        self.same_region =
            !frame.sequence.disable_loopfilters_across_tiles || h.tiles.row_starts.len() <= 1;
        let count = self.sample_count();
        let uses = [input_use, MemoryUse::Device, MemoryUse::Device];
        for (samples, memory_use) in self.samples.iter_mut().zip(uses) {
            if samples.is_none() {
                *samples = self.spare.pop();
            }
            Buffer::reserve(samples, &self.context, count, memory_use)?;
        }
        Ok(())
    }

    /// Uploads everything but the samples, after [`FilterPass::reserve`].
    pub(crate) fn prepare(&mut self, input: &FilterInput) -> Result<()> {
        let FilterInput { frame, units, side, .. } = input;
        let (context, upload) = (&self.context, MemoryUse::Upload);
        self.frame.write(0, &[*frame]);
        let buffer = Buffer::reserve(&mut self.units, context, units.len(), upload)?;
        buffer.write(0, units);
        let units = buffer.raw;
        let buffer = Buffer::reserve(&mut self.side, context, side.len(), upload)?;
        buffer.write(0, side);
        let side = buffer.raw;
        let [a, b, c] = [0, 1, 2].map(|i| self.samples(i));
        self.program.set_buffers(&[self.frame.raw, units, a, b, c, side, self.tables.raw]);
        Ok(())
    }

    fn sample_count(&self) -> usize {
        self.layouts.last().map_or(0, |plane| plane.offset + plane.len)
    }

    fn samples(&self, i: usize) -> vk::Buffer {
        self.samples[i].as_ref().expect("reserve() comes first").raw
    }

    /// The buffer for the reconstructed samples of the prepared frame.
    pub(crate) fn input(&self) -> vk::Buffer {
        self.samples(0)
    }

    /// Takes the buffer with the result out, whose index `record` returned.
    pub(crate) fn take(&mut self, result: usize) -> Buffer<u16> {
        self.samples[result].take().expect("reserve() comes first")
    }

    /// Returns a buffer that `take` took.
    pub(crate) fn recycle(&mut self, buffer: Buffer<u16>) {
        self.spare.push(buffer);
    }

    /// Records the filters up to the stage `last` for the prepared frame, and four
    /// timestamps from index `timestamp` on. Returns the index of the buffer with the
    /// result.
    pub(crate) fn record(
        &self,
        commands: Commands,
        h: &FrameHeader,
        last: Stage,
        timestamp: u32,
    ) -> usize {
        let context = &self.context;
        let layouts = &self.layouts;
        let [a, b, c] = [0, 1, 2].map(|i| self.samples(i));
        let size = self.sample_count() as u64 * 2;
        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let wait = || barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
        let dispatch = |stage: usize, push: [usize; 2], (w, h): (usize, usize)| {
            self.program.bind(commands, stage);
            self.program.push(commands, 0, &push.map(|v| v as i32));
            self.program.dispatch(commands, (w.div_ceil(8), h.div_ceil(8)));
        };
        let units = |plane: usize| (layouts[plane].width / 4, layouts[plane].height / 4);

        let tip = tip_output(h);
        let deblock = tip.map_or(h.deblock[0] || h.deblock[1], |tip| tip.deblock);
        if last >= Stage::Deblocking && deblock {
            for pass in 0..2 {
                for plane in 0..layouts.len() {
                    if tip.is_some() || h.deblock[if plane == 0 { pass } else { plane + 1 }] {
                        dispatch(DEBLOCKING, [plane, pass], units(plane));
                    }
                }
                wait();
            }
        }
        context.write_timestamp(commands, timestamp);

        // Such frames have no other filters.
        let last = if tip.is_some() { Stage::Deblocking } else { last };
        let mut current = 0;
        if last >= Stage::Cdef {
            context.copy_buffer(commands, a, b, size);
            current = 1;
            if h.cdef.is_some() {
                let blocks = (mi_cols.div_ceil(2), mi_rows.div_ceil(2));
                dispatch(CDEF, [layouts.len(), 0], blocks);
                wait();
            }
        }
        context.write_timestamp(commands, timestamp + 1);

        if last >= Stage::Ccso {
            for plane in (0..layouts.len()).filter(|&plane| h.ccso[plane].is_some()) {
                dispatch(CCSO, [plane, 0], units(plane));
            }
        }
        context.write_timestamp(commands, timestamp + 2);

        let active = |&plane: &usize| {
            h.lr[plane].restoration_type != RestorationType::None || plane == 0 && h.gdf.is_some()
        };
        if last >= Stage::Restoration && (0..layouts.len()).any(|plane| active(&plane)) {
            context.copy_buffer(commands, b, c, size);
            current = 2;
            for plane in (0..layouts.len()).filter(active) {
                let constants =
                    [plane > 0, plane == 0 && h.gdf.is_some(), self.same_region].map(u32::from);
                let shader = RESTORATION_CONSTANTS.iter().position(|&c| c == constants);
                let shader = RESTORATION + shader.expect("chroma has no GDF");
                // The workgroups start two units above the frame.
                dispatch(shader, [plane, 0], (mi_cols, mi_rows + 2));
            }
        }
        context.write_timestamp(commands, timestamp + 3);
        current
    }

    /// Filters the reconstructed `planes` in place up to and including the stage
    /// `last`, and waits for the result.
    pub fn run(
        &mut self,
        frame: &CodedFrame,
        sub_pus: &SubPus,
        planes: &mut [Plane],
        last: Stage,
    ) -> Result<()> {
        let layouts = PlaneLayout::of(planes);
        let mut times = FilterTimes::default();
        let start = Instant::now();
        let mut input = FilterInput::new(frame, &layouts);
        let sub_pus = SubPuRows { first: 0, grids: sub_pus.as_ref() };
        input.add_rows(frame, 0..frame.header.mi_rows as usize, sub_pus);
        times.prepare = start.elapsed();
        let start = Instant::now();
        self.reserve(frame, &layouts, MemoryUse::Upload)?;
        self.prepare(&input)?;
        let context = self.context.clone();
        let count = self.sample_count();
        let result = Buffer::reserve(&mut self.result, &context, count, MemoryUse::Readback)?.raw;
        if let Some(input) = &mut self.samples[0] {
            for (plane, layout) in planes.iter().zip(&layouts) {
                input.write(layout.offset, &plane.data);
            }
        }
        times.upload += start.elapsed();

        (times.submit, times.gpu) = context.run(None, |commands| {
            context.write_timestamp(commands, 0);
            let current = self.record(commands, &frame.header, last, 1);
            let current = self.samples(current);
            context.copy_buffer(commands, current, result, count as u64 * 2);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            context.write_timestamp(commands, 5);
        })?;

        let start = Instant::now();
        if let Some(result) = &self.result {
            for (plane, layout) in planes.iter_mut().zip(&layouts) {
                result.read(layout.offset, &mut plane.data)?;
            }
        }
        times.readback = start.elapsed();
        self.times = times;
        Ok(())
    }
}
