//! The in-loop filters of a frame.
use crate::{
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
    bands::Bands,
    context::{ANY_ACCESS, Commands, HOST_READ, SHADER_ACCESS, barrier},
    program::{Program, shader},
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::{
    Stage, SubPu,
    filters::gdf_tables,
    plan::{self, SubPuArea},
};
use av2_dsp::{ccso, deblock, plane::Plane, restoration::Classifier, tables::restoration::*};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

mod trials;
pub use trials::FilterTrials;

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
    transform_lists: [i32; 2],
    block_list: i32,
    part_list: i32,
    has_parts: i32,
    across_tiles: i32,
    tip_part: i32,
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
    /// After the transform blocks of the frame in the buffer
    lists: Vec<u32>,
    counts: ListCounts,
    side: Vec<i32>,
}

/// Lengths of the lists for shaders/rasterize.comp.
#[derive(Clone, Copy, Debug, Default)]
struct ListCounts {
    /// Of luma and of chroma
    transforms: [usize; 2],
    blocks: usize,
    parts: usize,
    /// The units of luma and chroma
    units: usize,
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
    pub fn new(frame: &CodedFrame, planes: &[PlaneLayout]) -> Self {
        Self::with_lists(frame, planes, None)
    }

    /// `known` are the lengths of the lists if the shaders have already read these, which are
    /// then empty.
    fn with_lists(frame: &CodedFrame, planes: &[PlaneLayout], known: Option<ListCounts>) -> Self {
        let CodedFrame { sequence: seq, header: h, parsed, .. } = frame;
        let tip = tip_output(h);
        let bit_depth = u32::from(seq.bit_depth);
        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let cell_cols = mi_cols.div_ceil(16);
        let mut side = Vec::with_capacity(4 * 1024 + cell_cols * mi_rows.div_ceil(16) * 10 + 1024);

        // Deblocking thresholds: 512 pairs for each filter level.
        let mut table_keys: [(i32, i32); 4] = [(0, 0); 4];
        for i in 0..4 {
            let plane = [0, 0, 1, 2][i];
            let delta = h.quant.ac_delta[plane];
            let key = (delta, h.deblock_delta_q[i]);
            table_keys[i] = key;
            if let Some(prev) = table_keys[..i].iter().position(|&k| k == key) {
                side.extend_from_within(prev * 1024..(prev + 1) * 1024);
                continue;
            }
            if tip.is_some() {
                let level = h.quant.base_q_idx + delta;
                let (q, s) = deblock::thresholds(level, h.quant.quantizer(level, 0), bit_depth);
                side.extend(std::iter::repeat_n([q, s], 512).flatten());
                continue;
            }
            let max_q = h.quant.max_q;
            let mut qindex = 0;
            while qindex < 512 {
                let q =
                    if qindex == 0 && delta <= 0 { 0 } else { (qindex + delta).clamp(1, max_q) };
                // DF_DELTA_SCALE is 8.
                let level = q + 8 * key.1;
                let (tq, ts) = deblock::thresholds(level, h.quant.quantizer(level, 0), bit_depth);
                if qindex > 0 && qindex + delta >= max_q {
                    side.extend(std::iter::repeat_n([tq, ts], (512 - qindex) as usize).flatten());
                    break;
                }
                side.extend([tq, ts]);
                qindex += 1;
            }
        }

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

        let units = |plane: &PlaneLayout| plane.width / 4 * (plane.height / 4);
        let luma_units = units(&planes[0]);
        let mut infos = [PlaneInfo::default(); 3];
        for (i, plane) in planes.iter().enumerate() {
            let (ss_x, ss_y) = if i > 0 { seq.chroma_format.subsampling() } else { (0, 0) };
            let info = &mut infos[i];
            info.size = [plane.width as i32, plane.height as i32];
            info.stride = plane.stride as i32;
            info.offset = plane.offset as i32;
            info.subsampling = [ss_x as i32, ss_y as i32];
            // Both chroma planes have the same units.
            info.unit_offset = if i > 0 { luma_units as i32 } else { 0 };
            info.unit_stride = (plane.width / 4) as i32;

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
        let has_parts = h.inter.as_ref().is_some_and(|inter| inter.allow_df_sub_pu);
        let mut counts =
            ListCounts { units: planes.iter().take(2).map(units).sum(), ..ListCounts::default() };
        let mut lists = Vec::new();
        if let Some(known) = known {
            counts = known;
        } else if tip.is_none() {
            counts.transforms = parsed.tx_areas.each_ref().map(Vec::len);
            (counts.blocks, counts.parts) = add_lists(frame, planes.len() > 1, &mut lists);
        }
        let [luma, chroma] = counts.transforms;
        let block_list = (luma + chroma) * 2;
        let frame = FrameInfo {
            transform_lists: [0, luma as i32 * 2],
            block_list: block_list as i32,
            part_list: (block_list + counts.blocks * BLOCK_WORDS) as i32,
            has_parts: has_parts.into(),
            across_tiles: (!seq.disable_loopfilters_across_tiles).into(),
            tip_part: tip.map_or(0, |tip| tip_part(seq, tip)),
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
        Self { frame, lists, counts, side }
    }
}

/// The parameters of a frame that is only made of the motion field.
fn tip_output(h: &FrameHeader) -> Option<&TipParams> {
    h.inter.as_ref().map(|inter| &inter.tip).filter(|tip| tip.mode == TipFrameMode::AsOutput)
}

/// The size of the parts of a frame that is only made of the motion field, for the deblocking
/// filter for TIP process, section 7.16. In 4x4 luma units.
fn tip_part(seq: &SequenceHeader, tip: &TipParams) -> i32 {
    let fine = seq.enable_tip_refinemv && tip.interp_filter == interp_filter::SHARP;
    if fine { 2 } else { 4 }
}

/// Only the edges of the block itself are filtered. This and the next two are constants in
/// shaders/units.glsl and shaders/filters.glsl.
const BLOCK_SKIP: u32 = 1 << 30;
/// CDEF leaves 8x8 blocks alone where all units have this: without residuals, if the frame says so.
const BLOCK_WITHOUT_CDEF: u32 = 1 << 15;
/// The left and top edges are not filtered at all: in copies of a reference.
const BLOCK_INACTIVE: u32 = 1 << 31;
/// Words of a block and of a [`SubPuArea`] in the lists.
const BLOCK_WORDS: usize = 4;
const PART_WORDS: usize = 5;

/// Adds the blocks of a frame and the areas with smaller parts, and returns how many there are
/// of each. An entry starts with the rectangle in units of the plane and the plane.
fn add_lists(frame: &CodedFrame, has_chroma: bool, lists: &mut Vec<u32>) -> (usize, usize) {
    let CodedFrame { sequence: seq, header: h, parsed, .. } = frame;
    let ss = seq.chroma_format.subsampling();
    // Units of chroma belong to the block of their first unit of luma.
    let rectangle = |is_chroma: bool, (row, col): (usize, usize), (rows, cols): (usize, usize)| {
        let (ss_x, ss_y) = if is_chroma { ss } else { (0, 0) };
        let unit = |v: usize, ss: u32| ((v + (1 << ss) - 1) >> ss) as u32;
        let (x, y) = (unit(col, ss_x), unit(row, ss_y));
        let (w, h) = (unit(col + cols, ss_x) - x, unit(row + rows, ss_y) - y);
        [x | y << 16, w | h << 8 | u32::from(is_chroma) << 16]
    };
    lists.reserve(parsed.blocks.len() * 2 * BLOCK_WORDS);
    for b in &parsed.blocks {
        let qindex = h.qindex(b.segment_id.into(), Some(b.q_index.into()));
        let mut word = u32::from(b.lossless) << 9 | (qindex as u32) << 16;
        if b.skip && b.is_inter && b.has_luma {
            word |= BLOCK_SKIP;
        }
        if b.skip && h.cdef.as_ref().is_some_and(|cdef| !cdef.on_skip_txfm) {
            word |= BLOCK_WITHOUT_CDEF;
        }
        if !parsed.active.at(usize::from(b.mi_row) / 16, usize::from(b.mi_col) / 16) {
            word |= BLOCK_INACTIVE;
        }
        let luma = (false, b.mi_row, b.mi_col, b.size);
        let chroma = (true, b.chroma_mi_row, b.chroma_mi_col, b.chroma_mi_size);
        let trees = [(b.has_luma, luma), (b.has_chroma && has_chroma, chroma)];
        for (_, (is_chroma, row, col, size)) in trees.into_iter().filter(|(exists, _)| *exists) {
            let at = (row.into(), col.into());
            let [first, second] = rectangle(is_chroma, at, (size.h4(), size.w4()));
            // The low 7 bits of each coordinate, around the bit for lossless blocks.
            let position = (u32::from(row) & 0x7f) | (u32::from(col) & 0x7f) << 7;
            let position = position & 0x1ff | (position >> 9) << 10;
            // Max_Tx_Size_Rect
            let size = (size.width().min(64), size.height().min(64));
            lists.extend([first, second, word | position, SubPu::new(at, size).bits()]);
        }
    }
    let blocks = lists.len() / BLOCK_WORDS;
    let areas = plan::sub_pu_areas(frame);
    let parts = areas.iter().filter(|area| has_chroma || !area.is_chroma).map(|area| {
        let SubPuArea { is_chroma, at, size, step, part } = *area;
        let [first, second] = rectangle(is_chroma, at, size);
        let steps = step.1.ilog2() | step.0.ilog2() << 8;
        let size = SubPu::new((0, 0), part).bits();
        [first, second, at.1 as u32 | (at.0 as u32) << 16, steps, size]
    });
    let end = lists.len();
    lists.extend(parts.flatten());
    (blocks, (lists.len() - end) / PART_WORDS)
}

// Indices of the shaders in the program.
const DEBLOCKING: usize = 0;
const CDEF: usize = 1;
const CCSO: usize = 2;
/// The first of those in [`RESTORATION_CONSTANTS`].
const RESTORATION: usize = 3;
/// Transform blocks, blocks, and parts.
const RASTERIZE: usize = RESTORATION + RESTORATION_CONSTANTS.len();
const UNITS: usize = RASTERIZE + 3;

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

const BINDINGS: usize = 9;

/// How many luma rows before the end of the reconstructed ones the filters stop. The blocks
/// of the next band need the last rows without deblocking. A cell of 64 rows is more than
/// enough for that and for what the next step reads below its own rows.
const DEBLOCKING_MARGIN: usize = 64;
const CDEF_MARGIN: usize = DEBLOCKING_MARGIN + 64;
/// A stripe ends 8 rows before a multiple of 64.
const RESTORATION_MARGIN: usize = CDEF_MARGIN + 8;

/// Whether a filter of [`Stage::Restoration`] changes a plane.
fn is_restored(h: &FrameHeader, plane: usize) -> bool {
    h.lr[plane].restoration_type != RestorationType::None || plane == 0 && h.gdf.is_some()
}

/// The index of the buffer with the result of [`FilterPass::record`].
pub(crate) fn result_index(h: &FrameHeader, last: Stage) -> usize {
    if tip_output(h).is_some() || last < Stage::Cdef {
        return 0;
    }
    1 + usize::from(last >= Stage::Restoration && (0..3).any(|plane| is_restored(h, plane)))
}

/// The number of luma rows that are final after a band. The deblocking filter of the next one
/// changes some rows above it.
pub(crate) fn final_rows(h: &FrameHeader, last: Stage, bands: Bands, band: usize) -> usize {
    let margins = [DEBLOCKING_MARGIN + 16, CDEF_MARGIN, RESTORATION_MARGIN];
    bands.rows(band, margins[result_index(h, last)]).end
}

/// Applies the in-loop filters to reconstructed frames.
pub struct FilterPass {
    context: Arc<Context>,
    /// The shaders are at [`DEBLOCKING`] and the indices after it.
    program: Program,
    tables: Buffer<i32>,
    // Kept between runs, because allocating is slow.
    frame: Buffer<FrameInfo>,
    lists: Option<Buffer<u32>>,
    /// What shaders/rasterize.comp and shaders/units.comp make from the lists.
    raw_units: Option<Buffer<[u32; 4]>>,
    units: Option<Buffer<u32>>,
    counts: ListCounts,
    side: Option<Buffer<i32>>,
    /// CurrFrame, CdefFrame and LrFrame.
    samples: [Option<Buffer<u16>>; 3],
    /// The same, also after `take`
    raw_samples: [vk::Buffer; 3],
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
        let mut shaders: Vec<(_, &[u32])> =
            vec![(shader!("deblock"), &[]), (shader!("cdef"), &[]), (shader!("ccso"), &[])];
        shaders.extend(RESTORATION_CONSTANTS.iter().map(|c| (shader!("restoration"), &c[..])));
        shaders.extend([[0], [1], [2]].iter().map(|kind| (shader!("rasterize"), &kind[..])));
        shaders.push((shader!("units"), &[]));
        let program = Program::new(context, BINDINGS, 8, &shaders)?;
        Ok(Self {
            program,
            tables: Buffer::from_slice(context, &table_data())?,
            frame: Buffer::new(context, 1, MemoryUse::Upload)?,
            context: context.clone(),
            lists: None,
            raw_units: None,
            units: None,
            counts: ListCounts::default(),
            side: None,
            samples: [None, None, None],
            raw_samples: [vk::Buffer::null(); 3],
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
        let buffers = self.samples.iter_mut().zip(&mut self.raw_samples);
        for ((samples, raw), memory_use) in buffers.zip(uses) {
            if samples.is_none() {
                *samples = self.spare.pop();
            }
            *raw = Buffer::reserve(samples, &self.context, count, memory_use)?.raw;
        }
        Ok(())
    }

    /// Uploads everything but the samples, after [`FilterPass::reserve`]. `input` belongs to the
    /// frame.
    pub(crate) fn prepare(&mut self, coded: &CodedFrame, input: &FilterInput) -> Result<()> {
        let FilterInput { frame, lists, counts, side } = input;
        self.counts = *counts;
        let (context, upload) = (&self.context, MemoryUse::Upload);
        self.frame.write(0, &[*frame]);
        let transforms = &coded.parsed.tx_areas;
        let transforms = transforms.iter().zip(counts.transforms).map(|(list, n)| &list[..n]);
        let first = counts.transforms.iter().sum::<usize>() * 2;
        let buffer = Buffer::reserve(&mut self.lists, context, first + lists.len(), upload)?;
        let mut at = 0;
        for list in transforms.map(<[_]>::as_flattened).chain([lists.as_slice()]) {
            buffer.write(at, list);
            at += list.len();
        }
        let device = MemoryUse::Device;
        Buffer::reserve(&mut self.raw_units, context, counts.units, device)?;
        Buffer::reserve(&mut self.units, context, counts.units, device)?;
        Buffer::reserve(&mut self.side, context, side.len(), upload)?.write(0, side);
        self.set_buffers();
        Ok(())
    }

    /// Tells the program about the buffers, after all of them exist.
    fn set_buffers(&self) {
        let word =
            |buffer: &Option<Buffer<u32>>| buffer.as_ref().map_or(vk::Buffer::null(), |b| b.raw);
        let side = self.side.as_ref().map_or(vk::Buffer::null(), |b| b.raw);
        let raw = self.raw_units.as_ref().map_or(vk::Buffer::null(), |b| b.raw);
        let [a, b, c] = self.raw_samples;
        let (units, lists, tables) = (word(&self.units), word(&self.lists), self.tables.raw);
        self.program.set_buffers(&[self.frame.raw, units, a, b, c, side, tables, lists, raw]);
    }

    fn sample_count(&self) -> usize {
        self.layouts.last().map_or(0, |plane| plane.offset + plane.len)
    }

    /// The buffer for the reconstructed samples of the prepared frame.
    pub(crate) fn input(&self) -> vk::Buffer {
        self.raw_samples[0]
    }

    /// Takes the buffer out that will have the result, whose index is [`result_index`].
    pub(crate) fn take(&mut self, result: usize) -> Buffer<u16> {
        self.samples[result].take().expect("reserve() comes first")
    }

    /// Returns a buffer that `take` took.
    pub(crate) fn recycle(&mut self, buffer: Buffer<u16>) {
        self.spare.push(buffer);
    }

    /// Records the filters up to the stage `last` for a band of the prepared frame, whose
    /// blocks and those above it are reconstructed, and four timestamps from index
    /// `timestamp` on.
    ///
    /// Each step leaves out some rows at the end of the band, because it needs rows below
    /// that are not complete yet. The next band makes up for that.
    pub(crate) fn record(
        &self,
        commands: Commands,
        h: &FrameHeader,
        last: Stage,
        (bands, band): (Bands, usize),
        timestamp: Option<u32>,
    ) {
        if band == 0 {
            self.record_units(commands);
        }
        self.record_stages(commands, h, last, (bands, band), timestamp);
    }

    /// The part of [`FilterPass::record`] after the words of the units
    fn record_stages(
        &self,
        commands: Commands,
        h: &FrameHeader,
        last: Stage,
        (bands, band): (Bands, usize),
        timestamp: Option<u32>,
    ) {
        let context = &self.context;
        let layouts = &self.layouts;
        let [a, b, c] = self.raw_samples;
        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let wait = || barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
        let write_timestamp = |index: u32| {
            if let Some(first) = timestamp {
                context.write_timestamp(commands, first + index);
            }
        };
        let ss_y = |plane: usize| usize::from(layouts[0].height > layouts[plane].height);
        // `size` is that of the whole frame in invocations, and a workgroup handles `height`
        // luma rows.
        let dispatch =
            |stage: usize, push: [usize; 2], size: (usize, usize), height: usize, margin| {
                let rows = bands.rows(band, margin);
                let row = |luma: usize| (luma / height).min(size.1.div_ceil(8));
                self.program.bind(commands, stage);
                self.program.push(commands, 0, &push.map(|v| v as i32));
                self.program.dispatch_rows(
                    commands,
                    size.0.div_ceil(8),
                    row(rows.start)..row(rows.end),
                );
            };
        let units = |plane: usize| (layouts[plane].width / 4, layouts[plane].height / 4);
        let copy = |from: vk::Buffer, to: vk::Buffer, margin: usize| {
            let rows = bands.rows(band, margin);
            let ranges = layouts.iter().enumerate().map(|(i, plane)| {
                // The last band also copies what comes after the last row.
                let at = |luma: usize| ((luma >> ss_y(i)) * plane.stride).min(plane.len);
                let end = if rows.end == usize::MAX { plane.len } else { at(rows.end) };
                let bytes = |sample: usize| (plane.offset + sample) as u64 * 2;
                bytes(at(rows.start))..bytes(end)
            });
            context.copy_ranges(commands, from, to, ranges);
        };

        let tip = tip_output(h);
        let result = result_index(h, last);
        let deblock = tip.map_or(h.deblock[0] || h.deblock[1], |tip| tip.deblock);
        if last >= Stage::Deblocking && deblock {
            for pass in 0..2 {
                for plane in 0..layouts.len() {
                    if tip.is_some() || h.deblock[if plane == 0 { pass } else { plane + 1 }] {
                        let height = 32 << ss_y(plane);
                        dispatch(
                            DEBLOCKING,
                            [plane, pass],
                            units(plane),
                            height,
                            DEBLOCKING_MARGIN,
                        );
                    }
                }
                if pass == 0 || result == 0 {
                    wait();
                }
            }
        }
        write_timestamp(0);
        if result >= 1 {
            copy(a, b, CDEF_MARGIN);
            if h.cdef.is_some() {
                let blocks = (mi_cols.div_ceil(2), mi_rows.div_ceil(2));
                dispatch(CDEF, [layouts.len(), 0], blocks, 64, CDEF_MARGIN);
                wait();
            }
        }
        write_timestamp(1);

        if result >= 1 && last >= Stage::Ccso {
            for plane in (0..layouts.len()).filter(|&plane| h.ccso[plane].is_some()) {
                let height = 32 << ss_y(plane);
                dispatch(CCSO, [plane, 0], units(plane), height, CDEF_MARGIN);
            }
        }
        write_timestamp(2);

        if result == 2 {
            copy(b, c, RESTORATION_MARGIN);
            for plane in (0..layouts.len()).filter(|&plane| is_restored(h, plane)) {
                let constants =
                    [plane > 0, plane == 0 && h.gdf.is_some(), self.same_region].map(u32::from);
                let shader = RESTORATION_CONSTANTS.iter().position(|&c| c == constants);
                let shader = RESTORATION + shader.expect("chroma has no GDF");
                // The workgroups start two units above the frame, so those of a band end
                // where the rows of `copy` do.
                dispatch(shader, [plane, 0], (mi_cols, mi_rows + 2), 32, CDEF_MARGIN);
            }
        }
        write_timestamp(3);
    }

    /// Records the shaders that make the words of all 4x4 units from the lists.
    fn record_units(&self, commands: Commands) {
        let wait = || barrier(&self.context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
        let ListCounts { transforms, blocks, parts, .. } = self.counts;
        let rasterize = |kind: usize, plane: usize, count: usize| {
            if count > 0 {
                self.program.bind(commands, RASTERIZE + kind);
                self.program.push(commands, 1, &[plane as i32]);
                self.program.dispatch_range(commands, 0..count);
            }
        };
        rasterize(0, 0, transforms[0]);
        rasterize(0, 1, transforms[1]);
        rasterize(1, 0, blocks);
        wait();
        if parts > 0 {
            rasterize(2, 0, parts);
            wait();
        }
        self.program.bind(commands, UNITS);
        for (i, plane) in self.layouts.iter().take(2).enumerate() {
            self.program.push(commands, 0, &[i as i32, 0]);
            self.program.dispatch(commands, (plane.width.div_ceil(32), plane.height.div_ceil(32)));
        }
        wait();
    }

    /// Filters the reconstructed `planes` in place up to and including the stage
    /// `last`, and waits for the result.
    pub fn run(&mut self, frame: &CodedFrame, planes: &mut [Plane], last: Stage) -> Result<()> {
        let layouts = PlaneLayout::of(planes);
        let mut times = FilterTimes::default();
        let start = Instant::now();
        let input = FilterInput::new(frame, &layouts);
        times.prepare = start.elapsed();
        let start = Instant::now();
        self.reserve(frame, &layouts, MemoryUse::Upload)?;
        self.prepare(frame, &input)?;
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
            let bands = Bands::whole(frame);
            self.record(commands, &frame.header, last, (bands, 0), Some(1));
            let current = self.raw_samples[result_index(&frame.header, last)];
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
