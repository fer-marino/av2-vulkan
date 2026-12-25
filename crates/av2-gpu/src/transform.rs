use crate::{Buffer, Context, Error, MemoryUse, Result};
use ash::vk;
use av2_dsp::transform::{Tx1d, TxKind, TxSize};
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

// The shader reads two 16-bit samples as one word, the first in the low half.
const _: () = assert!(cfg!(target_endian = "little"));

/// Mirrors `Block` in shaders/inverse_transform.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Block {
    coefs: u32,
    dst: u32,
    types: u32,
    nonzero: u32,
}

/// (transform size, lossless): blocks that share a pipeline.
type Key = (usize, bool);

/// The transform blocks of a frame plane. Blocks must not overlap.
#[derive(Default)]
pub struct TransformBatch {
    blocks: BTreeMap<Key, Vec<Block>>,
    coefs: Vec<i32>,
    /// One past the largest (x, y) that a block touches.
    extent: (usize, usize),
    stride: usize,
}

impl TransformBatch {
    /// `stride` is the distance between rows of the plane, in samples.
    pub fn new(stride: usize) -> Self {
        assert!(stride.is_multiple_of(2), "rows must start on a word");
        Self { stride, ..Self::default() }
    }

    /// Adds a block at sample position (x, y). `coefs` holds the dequantized
    /// coefficients in `TxSize::coded_dims`, row by row.
    pub fn push(&mut self, (x, y): (usize, usize), size: TxSize, kind: TxKind, coefs: &[i32]) {
        let (w, h) = size.coded_dims();
        assert_eq!(coefs.len(), w * h);
        assert!(x % 4 == 0 && y % 4 == 0, "transform blocks are 4-aligned");
        let (full_w, full_h) = size.dims();
        assert!(x + full_w <= self.stride);
        self.extent = (self.extent.0.max(x + full_w), self.extent.1.max(y + full_h));

        let (types, lossless) = match kind {
            TxKind::Lossy { row, col } => {
                let valid = |t: Tx1d, n| t == Tx1d::Identity || t.kernel(n).is_some();
                assert!(valid(row, w) && valid(col, h), "no {kind:?} for {size:?}");
                (row as u32 | (col as u32) << 4, false)
            }
            TxKind::Wht => {
                assert_eq!(size, TxSize::TX_4X4);
                (0, true)
            }
        };
        // Lets the shader skip the zero high frequencies that most blocks have.
        let (mut columns, mut rows) = (0, 0);
        for (i, _) in coefs.iter().enumerate().filter(|(_, &c)| c != 0) {
            columns = columns.max(i % w + 1);
            rows = rows.max(i / w + 1);
        }
        let block = Block {
            coefs: self.coefs.len() as u32,
            dst: (y * self.stride + x) as u32,
            types,
            nonzero: columns as u32 | (rows as u32) << 16,
        };
        self.coefs.extend_from_slice(coefs);
        self.blocks.entry((size.index(), lossless)).or_default().push(block);
    }
}

/// All kernels in the order that kernel_offset() in the shader expects: by size,
/// then DCT, ADST, FDST, DDTX. There is no DDTX of size 4 (its slot is zero) and
/// size 32 has only the DCT.
fn kernel_table() -> Vec<i32> {
    let mut table = Vec::new();
    for size in [4, 8, 16, 32] {
        for kind in [Tx1d::Dct, Tx1d::Adst, Tx1d::Fdst, Tx1d::Ddtx] {
            match kind.kernel(size) {
                Some(kernel) => table.extend(kernel.iter().map(|&v| i32::from(v))),
                None if size == 32 => {}
                None => table.resize(table.len() + size * size, 0),
            }
        }
    }
    table
}

const BINDINGS: usize = 4;

/// Where the time of one [`TransformPass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunTimes {
    /// Creating buffers. Close to zero when those of an earlier run fit.
    pub allocate: Duration,
    /// Copying the input to buffers.
    pub upload: Duration,
    /// From the submission until the queue is idle.
    pub submit: Duration,
    /// Copying the result from the mapped buffer.
    pub readback: Duration,
    /// Time of the dispatches on the device, if it supports timestamps.
    pub gpu: Option<Duration>,
    /// Time on the device for copying the result to host memory.
    pub gpu_copy: Option<Duration>,
}

/// The inverse transform stage: adds residuals to a predicted plane.
pub struct TransformPass {
    context: Arc<Context>,
    kernels: Buffer<i32>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipelines: BTreeMap<Key, vk::Pipeline>,
    // Kept between runs, because allocating is slow.
    blocks: Option<Buffer<Block>>,
    coefs: Option<Buffer<i32>>,
    samples: Option<Buffer<u16>>,
    result: Option<Buffer<u16>>,
    times: RunTimes,
}

impl TransformPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_compute_work_group_size[0] < 64
            || limits.max_compute_shared_memory_size < 4096
        {
            return Err(Error::Limit("compute workgroup"));
        }
        let mut pass = Self {
            kernels: Buffer::from_slice(context, &kernel_table())?,
            context: context.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            module: vk::ShaderModule::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            pipelines: BTreeMap::new(),
            blocks: None,
            coefs: None,
            samples: None,
            result: None,
            times: RunTimes::default(),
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
            [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(16)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push);
        pass.layout = unsafe { device.create_pipeline_layout(&info, None)? };

        let spirv = include_bytes!(concat!(env!("OUT_DIR"), "/inverse_transform.spv"));
        let code = ash::util::read_spv(&mut std::io::Cursor::new(&spirv[..]))
            .expect("the build script produces valid SPIR-V");
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        pass.module = unsafe { device.create_shader_module(&info, None)? };

        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(BINDINGS as u32)];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        pass.pool = unsafe { device.create_descriptor_pool(&info, None)? };
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pass.pool)
            .set_layouts(&set_layouts);
        pass.set = unsafe { device.allocate_descriptor_sets(&info)?[0] };
        Ok(pass)
    }

    fn create_pipeline(&mut self, key: Key) -> Result<()> {
        if self.pipelines.contains_key(&key) {
            return Ok(());
        }
        let size = TxSize::from_index(key.0).expect("keys come from a TxSize");
        let (log2_w, log2_h) = size.log2_dims();
        let (row_shift, col_shift) = size.shifts();
        let values = [log2_w, log2_h, row_shift, col_shift, u32::from(key.1)];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let entries: [_; 5] = std::array::from_fn(|i| {
            vk::SpecializationMapEntry::default().constant_id(i as u32).offset(i as u32 * 4).size(4)
        });
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(c"main")
            .specialization_info(&specialization);
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
        let created = unsafe {
            self.context.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None)
        };
        self.pipelines.insert(key, created.map_err(|(_, e)| e)?[0]);
        Ok(())
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> RunTimes {
        self.times
    }

    /// Adds the residuals of `batch` to `plane`, whose rows are `batch.stride`
    /// samples apart, and waits for the result.
    pub fn run(&mut self, batch: &TransformBatch, bit_depth: u32, plane: &mut [u16]) -> Result<()> {
        assert!(matches!(bit_depth, 8 | 10));
        // Rows below the last block stay as they are.
        let plane = &mut plane[..batch.extent.1 * batch.stride];
        if batch.blocks.is_empty() {
            return Ok(());
        }
        for &key in batch.blocks.keys() {
            self.create_pipeline(key)?;
        }

        let context = &self.context;
        let mut times = RunTimes::default();
        let start = Instant::now();
        let block_count = batch.blocks.values().map(Vec::len).sum();
        Buffer::reserve(&mut self.blocks, context, block_count, MemoryUse::Upload)?;
        Buffer::reserve(&mut self.coefs, context, batch.coefs.len(), MemoryUse::Upload)?;
        Buffer::reserve(&mut self.samples, context, plane.len(), MemoryUse::Upload)?;
        Buffer::reserve(&mut self.result, context, plane.len(), MemoryUse::Readback)?;
        let (Some(blocks), Some(coefs), Some(samples), Some(result)) =
            (&mut self.blocks, &mut self.coefs, &mut self.samples, &mut self.result)
        else {
            unreachable!("reserve fills the slots");
        };
        times.allocate = start.elapsed();

        let start = Instant::now();
        let mut at = 0;
        for group in batch.blocks.values() {
            blocks.write(at, group);
            at += group.len();
        }
        coefs.write(0, &batch.coefs);
        samples.write(0, plane);
        times.upload = start.elapsed();

        let raw = [blocks.raw, coefs.raw, self.kernels.raw, samples.raw];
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

        let max_groups = context.limits.max_compute_work_group_count[0];
        times.submit = context.run(|commands| unsafe {
            context.write_timestamp(commands, 0);
            let compute = vk::PipelineBindPoint::COMPUTE;
            device.cmd_bind_descriptor_sets(commands, compute, self.layout, 0, &[self.set], &[]);
            let mut first = 0u32;
            for (key, blocks) in &batch.blocks {
                device.cmd_bind_pipeline(commands, compute, self.pipelines[key]);
                let (w, h) = TxSize::from_index(key.0).unwrap().coded_dims();
                let per_group = (64 / (w * h)).max(1) as u32;
                // Blocks do not overlap, so dispatches need no barriers between them.
                for chunk in blocks.chunks(max_groups.saturating_mul(per_group) as usize) {
                    let count = chunk.len() as u32;
                    let push = [first, count, batch.stride as u32, bit_depth];
                    let bytes: Vec<u8> = push.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let stage = vk::ShaderStageFlags::COMPUTE;
                    device.cmd_push_constants(commands, self.layout, stage, 0, &bytes);
                    device.cmd_dispatch(commands, count.div_ceil(per_group), 1, 1);
                    first += count;
                }
            }
            context.write_timestamp(commands, 1);

            let barrier = |from: (_, _), to: (_, _)| {
                let memory = [vk::MemoryBarrier2::default()
                    .src_stage_mask(from.0)
                    .src_access_mask(from.1)
                    .dst_stage_mask(to.0)
                    .dst_access_mask(to.1)];
                let info = vk::DependencyInfo::default().memory_barriers(&memory);
                device.cmd_pipeline_barrier2(commands, &info);
            };
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            barrier((S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE), (S::COPY, A::TRANSFER_READ));
            let region = [vk::BufferCopy::default().size(size_of_val(plane) as u64)];
            device.cmd_copy_buffer(commands, samples.raw, result.raw, &region);
            barrier((S::COPY, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ));
            context.write_timestamp(commands, 2);
        })?;
        if let Some([gpu, gpu_copy]) = context.timestamp_deltas()? {
            (times.gpu, times.gpu_copy) = (Some(gpu), Some(gpu_copy));
        }

        let start = Instant::now();
        result.read(plane)?;
        times.readback = start.elapsed();
        self.times = times;
        Ok(())
    }
}

impl Drop for TransformPass {
    fn drop(&mut self) {
        let device = &self.context.device;
        unsafe {
            for &pipeline in self.pipelines.values() {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
