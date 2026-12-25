//! The in-loop filters of a frame.
use crate::{context::barrier, Buffer, Context, Error, MemoryUse, Result};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use av2_bitstream::*;
use av2_dsp::{
    ccso, deblock, plane::Plane, restoration::Classifier, tables::restoration::*, transform::TxSize,
};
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
    fn new(seq: &SequenceHeader, h: &FrameHeader, parsed: &ParsedFrame, planes: &[Plane]) -> Self {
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
        let mut offset = 0;
        for (i, plane) in planes.iter().enumerate() {
            let (ss_x, ss_y) = if i > 0 { seq.chroma_format.subsampling() } else { (0, 0) };
            let info = &mut infos[i];
            info.size = [plane.width as i32, plane.height as i32];
            info.stride = plane.stride as i32;
            info.offset = offset as i32;
            info.subsampling = [ss_x as i32, ss_y as i32];
            offset += plane.data.len();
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

/// The steps of the filter process, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FilterStage {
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
const SHADERS: usize = 4;

/// Applies the in-loop filters to reconstructed frames.
pub struct FilterPass {
    context: Arc<Context>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// In the order of [`FilterStage`].
    pipelines: [vk::Pipeline; SHADERS],
    tables: Buffer<i32>,
    // Kept between runs, because allocating is slow.
    frame: Buffer<FrameInfo>,
    units: Option<Buffer<u32>>,
    side: Option<Buffer<i32>>,
    /// CurrFrame, CdefFrame and LrFrame.
    samples: [Option<Buffer<u16>>; 3],
    result: Option<Buffer<u16>>,
    times: FilterTimes,
}

macro_rules! shader {
    ($name:literal) => {
        &include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))[..]
    };
}

impl FilterPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_per_stage_descriptor_storage_buffers < BINDINGS as u32
        {
            return Err(Error::Limit("compute workgroup or storage buffers"));
        }
        let mut pass = Self {
            tables: Buffer::from_slice(context, &table_data())?,
            frame: Buffer::new(context, 1, MemoryUse::Upload)?,
            context: context.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            pipelines: [vk::Pipeline::null(); SHADERS],
            units: None,
            side: None,
            samples: [None, None, None],
            result: None,
            times: FilterTimes::default(),
        };
        // `pass` destroys whatever was created if a later step fails.
        let device = &context.device;
        let bindings: [_; BINDINGS] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        pass.set_layout = unsafe { device.create_descriptor_set_layout(&info, None)? };
        let set_layouts = [pass.set_layout];
        let push =
            [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push);
        pass.layout = unsafe { device.create_pipeline_layout(&info, None)? };
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(BINDINGS as u32)];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        pass.pool = unsafe { device.create_descriptor_pool(&info, None)? };
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pass.pool)
            .set_layouts(&set_layouts);
        pass.set = unsafe { device.allocate_descriptor_sets(&info)?[0] };

        let shaders =
            [shader!("deblock"), shader!("cdef"), shader!("ccso"), shader!("restoration")];
        for (pipeline, spirv) in pass.pipelines.iter_mut().zip(shaders) {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
                .expect("the build script produces valid SPIR-V");
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = unsafe { device.create_shader_module(&info, None)? };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(pass.layout)];
            let cache = vk::PipelineCache::null();
            let created = unsafe { device.create_compute_pipelines(cache, &info, None) };
            unsafe { device.destroy_shader_module(module, None) };
            *pipeline = created.map_err(|(_, e)| e)?[0];
        }
        Ok(pass)
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> FilterTimes {
        self.times
    }

    /// Filters the reconstructed `planes` in place up to and including the stage
    /// `last`, and waits for the result.
    pub fn run(
        &mut self,
        seq: &SequenceHeader,
        h: &FrameHeader,
        parsed: &ParsedFrame,
        planes: &mut [Plane],
        last: FilterStage,
    ) -> Result<()> {
        let mut times = FilterTimes::default();
        let start = Instant::now();
        let input = Input::new(seq, h, parsed, planes);
        times.prepare = start.elapsed();

        let start = Instant::now();
        let context = &self.context;
        let count = planes.iter().map(|p| p.data.len()).sum();
        Buffer::reserve(&mut self.units, context, input.units.len(), MemoryUse::Upload)?;
        Buffer::reserve(&mut self.side, context, input.side.len(), MemoryUse::Upload)?;
        let uses = [MemoryUse::Upload, MemoryUse::Device, MemoryUse::Device];
        for (slot, memory_use) in self.samples.iter_mut().zip(uses) {
            Buffer::reserve(slot, context, count, memory_use)?;
        }
        Buffer::reserve(&mut self.result, context, count, MemoryUse::Readback)?;
        let (Some(units), Some(side), [Some(a), Some(b), Some(c)], Some(result)) =
            (&mut self.units, &mut self.side, &mut self.samples, &mut self.result)
        else {
            unreachable!("reserve fills the slots");
        };
        self.frame.write(0, &[input.frame]);
        units.write(0, &input.units);
        side.write(0, &input.side);
        let mut at = 0;
        for plane in planes.iter() {
            a.write(at, &plane.data);
            at += plane.data.len();
        }
        times.upload = start.elapsed();

        let raw = [self.frame.raw, units.raw, a.raw, b.raw, c.raw, side.raw, self.tables.raw];
        let infos =
            raw.map(|b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]);
        let writes: [_; BINDINGS] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[i])
        });
        let device = &context.device;
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let max_groups = context.limits.max_compute_work_group_count;
        if mi_cols.div_ceil(8) > max_groups[0] as usize
            || mi_rows.div_ceil(8) > max_groups[1] as usize
        {
            return Err(Error::Limit("maxComputeWorkGroupCount"));
        }
        let size = [vk::BufferCopy::default().size(count as u64 * 2)];
        let all_planes: Range<usize> = 0..planes.len();
        times.submit = context.run(|commands| {
            let shader = (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE);
            let any = (
                S::COMPUTE_SHADER | S::COPY,
                A::SHADER_STORAGE_READ
                    | A::SHADER_STORAGE_WRITE
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE,
            );
            let dispatch = |stage: FilterStage, push: [i32; 2], (w, h): (usize, usize)| unsafe {
                let compute = vk::PipelineBindPoint::COMPUTE;
                device.cmd_bind_pipeline(commands, compute, self.pipelines[stage as usize]);
                let bytes = push.map(i32::to_ne_bytes);
                let flags = vk::ShaderStageFlags::COMPUTE;
                device.cmd_push_constants(commands, self.layout, flags, 0, bytes.as_flattened());
                device.cmd_dispatch(commands, w.div_ceil(8) as u32, h.div_ceil(8) as u32, 1);
            };
            let copy = |from: vk::Buffer, to: vk::Buffer| unsafe {
                barrier(device, commands, any, any);
                device.cmd_copy_buffer(commands, from, to, &size);
                barrier(device, commands, any, any);
            };
            unsafe {
                device.cmd_bind_descriptor_sets(
                    commands,
                    vk::PipelineBindPoint::COMPUTE,
                    self.layout,
                    0,
                    &[self.set],
                    &[],
                );
            }
            context.write_timestamp(commands, 0);

            if h.deblock[0] || h.deblock[1] {
                for pass in 0..2 {
                    for plane in all_planes.clone() {
                        if h.deblock[if plane == 0 { pass } else { plane + 1 }] {
                            let units = (planes[plane].width / 4, planes[plane].height / 4);
                            let push = [plane as i32, pass as i32];
                            dispatch(FilterStage::Deblocking, push, units);
                        }
                    }
                    barrier(device, commands, shader, shader);
                }
            }
            context.write_timestamp(commands, 1);

            let mut current = a.raw;
            if last >= FilterStage::Cdef {
                copy(a.raw, b.raw);
                current = b.raw;
                if h.cdef.is_some() {
                    let units = (mi_cols.div_ceil(2), mi_rows.div_ceil(2));
                    dispatch(FilterStage::Cdef, [planes.len() as i32, 0], units);
                    barrier(device, commands, shader, shader);
                }
            }
            context.write_timestamp(commands, 2);

            if last >= FilterStage::Ccso {
                for plane in all_planes.clone().filter(|&plane| h.ccso[plane].is_some()) {
                    let units = (planes[plane].width / 4, planes[plane].height / 4);
                    dispatch(FilterStage::Ccso, [plane as i32, 0], units);
                }
            }
            context.write_timestamp(commands, 3);

            let active = |&plane: &usize| {
                h.lr[plane].restoration_type != RestorationType::None
                    || plane == 0 && h.gdf.is_some()
            };
            if last >= FilterStage::Restoration && all_planes.clone().any(|p| active(&p)) {
                copy(b.raw, c.raw);
                current = c.raw;
                for plane in all_planes.clone().filter(active) {
                    dispatch(FilterStage::Restoration, [plane as i32, 0], (mi_cols, mi_rows));
                }
            }
            context.write_timestamp(commands, 4);

            copy(current, result.raw);
            barrier(device, commands, any, (S::HOST, A::HOST_READ));
            context.write_timestamp(commands, 5);
        })?;
        times.gpu = context.timestamp_deltas()?;

        let start = Instant::now();
        let mut at = 0;
        for plane in planes {
            result.read(at, &mut plane.data)?;
            at += plane.data.len();
        }
        times.readback = start.elapsed();
        self.times = times;
        Ok(())
    }
}

impl Drop for FilterPass {
    fn drop(&mut self) {
        let device = &self.context.device;
        unsafe {
            for &pipeline in &self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
