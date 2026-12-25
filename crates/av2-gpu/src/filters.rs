//! The in-loop filters of a frame.
use crate::{
    context::{barrier, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::Stage;
use av2_dsp::{
    ccso, deblock, plane::Plane, restoration::Classifier, tables::restoration::*, transform::TxSize,
};
use std::{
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
    gdf_pix_scale: i32,
    planes: [PlaneInfo; 3],
}

/// The tables that shaders/restoration.comp uses, in the order of its constants.
fn table_data() -> Vec<i32> {
    let mut data: Vec<i32> = Vec::new();
    data.extend(PC_WIENER_FILTERS.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(PC_WIENER_LUT_TO_CLASS.iter().map(|&v| i32::from(v)));
    data.extend(PC_WIENER_SUB_CLASSIFY.as_flattened().iter().map(|&v| i32::from(v)));
    // Intra frames use the first of the six sets for reference distances.
    data.extend(GDF_ALPHA[0].as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(GDF_BIAS[0].as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(GDF_INTRA_ERROR.as_flattened().iter().map(|&v| i32::from(v)));
    let weights = GDF_WEIGHT[0].as_flattened().as_flattened().as_flattened();
    data.extend(weights.iter().map(|&v| i32::from(v)));
    data
}

/// Everything about a frame that the shaders read, except its samples.
struct Input {
    frame: FrameInfo,
    units: Vec<u32>,
    side: Vec<i32>,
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

impl Input {
    fn new(
        seq: &SequenceHeader,
        h: &FrameHeader,
        parsed: &ParsedFrame,
        planes: &[PlaneLayout],
    ) -> Self {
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
                let level = q + 8 * h.deblock_delta_q[i];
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
        let gdf_index = |gdf: &GdfParams| {
            let index = (base_q - 85 - 24 * (bit_depth as i32 - 8) - 37) / 25;
            index.clamp(0, 2) + i32::from(gdf.pic_qc_idx)
        };

        let mut units = Vec::new();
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
            plane_units(seq, h, parsed, i, (ss_x, ss_y), &mut units);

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
            gdf: h.gdf.as_ref().map_or(-1, gdf_index),
            gdf_pix_scale: h.gdf.as_ref().map_or(0, |g| g.pix_scale),
            planes: infos,
        };
        Self { frame, units, side }
    }
}

/// Appends one word for each 4x4 unit of a plane. The bits are those of the
/// constants in shaders/filters.glsl, with log2 of the transform width and height
/// minus 2 from bits 3 and 6, and the quantizer index from bit 16.
fn plane_units(
    seq: &SequenceHeader,
    h: &FrameHeader,
    parsed: &ParsedFrame,
    plane: usize,
    (ss_x, ss_y): (u32, u32),
    units: &mut Vec<u32>,
) {
    let block_map = &parsed.block_map[usize::from(plane > 0)];
    let tx_map = &parsed.tx_map[plane];
    let blocks: Vec<u32> = parsed
        .blocks
        .iter()
        .map(|b| {
            let qindex = h.qindex(b.segment_id.into(), Some(b.q_index.into()));
            u32::from(b.lossless) << 9 | (qindex as u32) << 16
        })
        .collect();
    let sizes: Vec<u32> = TxSize::all()
        .map(|size| {
            let (w, h) = size.log2_dims();
            (w - 2) << 3 | (h - 2) << 6
        })
        .collect();
    let across_tiles = !seq.disable_loopfilters_across_tiles;
    let is_start =
        |starts: &[u32], at: usize| starts.iter().any(|&s| (s as usize) << h.tiles.sb_shift == at);
    let (rows, cols) = (h.mi_rows as usize >> ss_y, h.mi_cols as usize >> ss_x);
    let tile_cols: Vec<bool> =
        (0..cols).map(|col| is_start(&h.tiles.col_starts, col << ss_x)).collect();
    units.reserve(rows * cols);
    for row in 0..rows {
        let top = row > 0 && (across_tiles || !is_start(&h.tiles.row_starts, row << ss_y));
        let mut left = None;
        for col in 0..cols {
            let tx = tx_map.at(row, col);
            let start = (tx.mi_row, tx.mi_col);
            let mut unit = sizes[usize::from(tx.size)]
                | blocks[block_map.at(row << ss_y, col << ss_x) as usize]
                | u32::from(tx.skip) << 10
                | u32::from(tile_cols[col]) << 2;
            if left.is_some_and(|l| l != start) && (across_tiles || !tile_cols[col]) {
                unit |= 1;
            }
            if top {
                let above = tx_map.at(row - 1, col);
                unit |= u32::from((above.mi_row, above.mi_col) != start) << 1;
            }
            left = Some(start);
            units.push(unit);
        }
    }
}

/// The filter shaders.
#[derive(Clone, Copy)]
enum FilterStage {
    Deblocking,
    Cdef,
    Ccso,
    Restoration,
}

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
    /// The shaders are in the order of [`FilterStage`].
    program: Program,
    tables: Buffer<i32>,
    // Kept between runs, because allocating is slow.
    frame: Buffer<FrameInfo>,
    units: Option<Buffer<u32>>,
    side: Option<Buffer<i32>>,
    /// CurrFrame, CdefFrame and LrFrame.
    samples: [Option<Buffer<u16>>; 3],
    result: Option<Buffer<u16>>,
    layouts: Vec<PlaneLayout>,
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
        let shaders =
            [shader!("deblock"), shader!("cdef"), shader!("ccso"), shader!("restoration")];
        Ok(Self {
            program: Program::new(context, BINDINGS, 8, &shaders)?,
            tables: Buffer::from_slice(context, &table_data())?,
            frame: Buffer::new(context, 1, MemoryUse::Upload)?,
            context: context.clone(),
            units: None,
            side: None,
            samples: [None, None, None],
            result: None,
            layouts: Vec::new(),
            times: FilterTimes::default(),
        })
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> FilterTimes {
        self.times
    }

    /// Uploads everything but the samples. `input_use` is the use of the buffer
    /// for the reconstructed samples.
    pub(crate) fn prepare(
        &mut self,
        seq: &SequenceHeader,
        h: &FrameHeader,
        parsed: &ParsedFrame,
        layouts: &[PlaneLayout],
        input_use: MemoryUse,
    ) -> Result<()> {
        let max_groups = self.context.limits.max_compute_work_group_count;
        if h.mi_cols.div_ceil(8) > max_groups[0] || h.mi_rows.div_ceil(8) > max_groups[1] {
            return Err(Error::Limit("maxComputeWorkGroupCount"));
        }
        let start = Instant::now();
        let input = Input::new(seq, h, parsed, layouts);
        self.times.prepare = start.elapsed();

        let start = Instant::now();
        let (context, upload) = (&self.context, MemoryUse::Upload);
        self.layouts = layouts.to_vec();
        let count = self.sample_count();
        self.frame.write(0, &[input.frame]);
        let units = Buffer::reserve(&mut self.units, context, input.units.len(), upload)?;
        units.write(0, &input.units);
        let side = Buffer::reserve(&mut self.side, context, input.side.len(), upload)?;
        side.write(0, &input.side);
        let uses = [input_use, MemoryUse::Device, MemoryUse::Device];
        let mut raw =
            [self.frame.raw, units.raw, side.raw, side.raw, side.raw, side.raw, self.tables.raw];
        for (i, memory_use) in uses.into_iter().enumerate() {
            raw[2 + i] = Buffer::reserve(&mut self.samples[i], context, count, memory_use)?.raw;
        }
        self.program.set_buffers(&raw);
        self.times.upload = start.elapsed();
        Ok(())
    }

    fn sample_count(&self) -> usize {
        self.layouts.last().map_or(0, |plane| plane.offset + plane.len)
    }

    fn samples(&self, i: usize) -> vk::Buffer {
        self.samples[i].as_ref().expect("prepare() comes first").raw
    }

    /// The buffer for the reconstructed samples of the prepared frame.
    pub(crate) fn input(&self) -> vk::Buffer {
        self.samples(0)
    }

    /// Records the filters up to the stage `last` for the prepared frame, and four
    /// timestamps from index `timestamp` on. Returns the buffer with the result.
    pub(crate) fn record(
        &self,
        commands: vk::CommandBuffer,
        h: &FrameHeader,
        last: Stage,
        timestamp: u32,
    ) -> vk::Buffer {
        let context = &self.context;
        let layouts = &self.layouts;
        let [a, b, c] = [0, 1, 2].map(|i| self.samples(i));
        let size = self.sample_count() as u64 * 2;
        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let wait = || barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
        let dispatch = |stage: FilterStage, push: [usize; 2], (w, h): (usize, usize)| {
            self.program.bind(commands, stage as usize);
            self.program.push(commands, 0, &push.map(|v| v as i32));
            self.program.dispatch(commands, (w.div_ceil(8), h.div_ceil(8)));
        };
        let units = |plane: usize| (layouts[plane].width / 4, layouts[plane].height / 4);

        if last >= Stage::Deblocking && (h.deblock[0] || h.deblock[1]) {
            for pass in 0..2 {
                for plane in 0..layouts.len() {
                    if h.deblock[if plane == 0 { pass } else { plane + 1 }] {
                        dispatch(FilterStage::Deblocking, [plane, pass], units(plane));
                    }
                }
                wait();
            }
        }
        context.write_timestamp(commands, timestamp);

        let mut current = a;
        if last >= Stage::Cdef {
            context.copy_buffer(commands, a, b, size);
            current = b;
            if h.cdef.is_some() {
                let blocks = (mi_cols.div_ceil(2), mi_rows.div_ceil(2));
                dispatch(FilterStage::Cdef, [layouts.len(), 0], blocks);
                wait();
            }
        }
        context.write_timestamp(commands, timestamp + 1);

        if last >= Stage::Ccso {
            for plane in (0..layouts.len()).filter(|&plane| h.ccso[plane].is_some()) {
                dispatch(FilterStage::Ccso, [plane, 0], units(plane));
            }
        }
        context.write_timestamp(commands, timestamp + 2);

        let active = |&plane: &usize| {
            h.lr[plane].restoration_type != RestorationType::None || plane == 0 && h.gdf.is_some()
        };
        if last >= Stage::Restoration && (0..layouts.len()).any(|plane| active(&plane)) {
            context.copy_buffer(commands, b, c, size);
            current = c;
            for plane in (0..layouts.len()).filter(active) {
                dispatch(FilterStage::Restoration, [plane, 0], (mi_cols, mi_rows));
            }
        }
        context.write_timestamp(commands, timestamp + 3);
        current
    }

    /// Filters the reconstructed `planes` in place up to and including the stage
    /// `last`, and waits for the result.
    pub fn run(
        &mut self,
        seq: &SequenceHeader,
        h: &FrameHeader,
        parsed: &ParsedFrame,
        planes: &mut [Plane],
        last: Stage,
    ) -> Result<()> {
        let layouts = PlaneLayout::of(planes);
        self.prepare(seq, h, parsed, &layouts, MemoryUse::Upload)?;
        let mut times = self.times;
        let start = Instant::now();
        let context = self.context.clone();
        let count = self.sample_count();
        let result = Buffer::reserve(&mut self.result, &context, count, MemoryUse::Readback)?.raw;
        if let Some(input) = &mut self.samples[0] {
            for (plane, layout) in planes.iter().zip(&layouts) {
                input.write(layout.offset, &plane.data);
            }
        }
        times.upload += start.elapsed();

        times.submit = context.run(|commands| {
            context.write_timestamp(commands, 0);
            let current = self.record(commands, h, last, 1);
            context.copy_buffer(commands, current, result, count as u64 * 2);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            context.write_timestamp(commands, 5);
        })?;
        times.gpu = context.timestamp_deltas()?;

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
