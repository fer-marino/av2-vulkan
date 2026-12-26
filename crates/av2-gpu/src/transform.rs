use crate::{
    context::{barrier, Commands, ANY_ACCESS, HOST_READ},
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, Result,
};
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
    /// First of the coefficients, `nonzero` columns by rows.
    coefs: u32,
    dst: u32,
    /// Row type, column type (4 bits each) and stride.
    types: u32,
    /// Columns and rows from the first one to the last with a value.
    nonzero: u32,
}

/// (transform size, lossless): blocks that share a pipeline.
type Key = (usize, bool);

/// The transform blocks of a frame plane. Blocks must not overlap.
pub struct TransformBatch {
    /// Separate for each part that has its own commands
    parts: Vec<BTreeMap<Key, Vec<Block>>>,
    coefs: Vec<i32>,
    /// One past the largest (x, y) that a block touches.
    extent: (usize, usize),
    stride: usize,
}

impl Default for TransformBatch {
    fn default() -> Self {
        Self::with_parts(1)
    }
}

impl TransformBatch {
    /// A batch for a frame that is split.
    pub(crate) fn with_parts(count: usize) -> Self {
        let parts = vec![BTreeMap::new(); count];
        Self { parts, coefs: Vec::new(), extent: (0, 0), stride: 0 }
    }

    /// `stride` is the distance between rows of the plane, in samples.
    pub fn new(stride: usize) -> Self {
        assert!(stride.is_multiple_of(2), "rows must start on a word");
        Self { stride, ..Self::default() }
    }

    /// Adds a block at sample position (x, y). `coefs` holds the dequantized
    /// coefficients in `TxSize::coded_dims`, row by row.
    pub fn push(&mut self, (x, y): (usize, usize), size: TxSize, kind: TxKind, coefs: &[i32]) {
        assert!(x % 4 == 0 && y % 4 == 0, "transform blocks are 4-aligned");
        let (w, h) = size.dims();
        assert!(x + w <= self.stride);
        self.extent = (self.extent.0.max(x + w), self.extent.1.max(y + h));
        self.push_at(y * self.stride + x, self.stride, size, kind, coefs);
    }

    /// Adds a block whose first sample has the index `dst`. `coefs` can leave out rows of
    /// zeros at the end.
    pub(crate) fn push_at(
        &mut self,
        dst: usize,
        stride: usize,
        size: TxSize,
        kind: TxKind,
        coefs: &[i32],
    ) {
        let (w, h) = size.coded_dims();
        assert!(coefs.len() <= w * h && coefs.len().is_multiple_of(w));
        assert!(dst.is_multiple_of(2) && stride.is_multiple_of(2), "samples come in pairs");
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
        // Leave out the high frequencies, which are zero in most blocks.
        let (mut columns, mut rows) = (0, 0);
        for (y, row) in coefs.chunks(w).enumerate() {
            if let Some(last) = row[columns..].iter().rposition(|&c| c != 0) {
                columns += last + 1;
                rows = y + 1;
            } else if row[..columns].iter().any(|&c| c != 0) {
                rows = y + 1;
            }
        }
        let block = Block {
            coefs: self.coefs.len() as u32,
            dst: dst as u32,
            types: types | (stride as u32) << 8,
            nonzero: columns as u32 | (rows as u32) << 16,
        };
        if lossless {
            (columns, rows) = (w, h);
        }
        for row in coefs.chunks(w).take(rows) {
            self.coefs.extend_from_slice(&row[..columns]);
        }
        self.parts[0].entry((size.index(), lossless)).or_default().push(block);
    }

    /// Makes room for the coefficients of other batches, to avoid copies.
    pub(crate) fn reserve<'a>(&mut self, others: impl Iterator<Item = &'a Self>) {
        self.coefs.reserve(others.map(|other| other.coefs.len()).sum());
    }

    /// Adds the blocks of another batch for the same plane to a part.
    pub(crate) fn append(&mut self, part: usize, other: Self) {
        let start = self.coefs.len() as u32;
        self.coefs.extend_from_slice(&other.coefs);
        for (key, blocks) in other.parts.into_iter().flatten() {
            let moved = blocks.into_iter().map(|b| Block { coefs: b.coefs + start, ..b });
            self.parts[part].entry(key).or_default().extend(moved);
        }
        let (w, h) = other.extent;
        self.extent = (self.extent.0.max(w), self.extent.1.max(h));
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
    program: Program,
    /// Indices of the shaders in `program`.
    shaders: BTreeMap<Key, usize>,
    /// Whether residuals are stored instead of added to samples.
    store: bool,
    // Kept between runs, because allocating is slow.
    blocks: Option<Buffer<Block>>,
    coefs: Option<Buffer<i32>>,
    samples: Option<Buffer<u16>>,
    result: Option<Buffer<u16>>,
    times: RunTimes,
}

impl TransformPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Self::with_output(context, false)
    }

    /// A pass that stores the residuals instead of adding them to samples.
    pub(crate) fn for_residuals(context: &Arc<Context>) -> Result<Self> {
        Self::with_output(context, true)
    }

    fn with_output(context: &Arc<Context>, store: bool) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_compute_work_group_size[0] < 64
            || limits.max_compute_shared_memory_size < 4096
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            kernels: Buffer::from_slice(context, &kernel_table())?,
            context: context.clone(),
            program: Program::new(context, 4, 12, &[])?,
            shaders: BTreeMap::new(),
            store,
            blocks: None,
            coefs: None,
            samples: None,
            result: None,
            times: RunTimes::default(),
        })
    }

    fn add_shader(&mut self, key: Key) -> Result<()> {
        if !self.shaders.contains_key(&key) {
            let size = TxSize::from_index(key.0).expect("keys come from a TxSize");
            let (log2_w, log2_h) = size.log2_dims();
            let (row_shift, col_shift) = size.shifts();
            let (lossless, store) = (u32::from(key.1), u32::from(self.store));
            let constants = [log2_w, log2_h, row_shift, col_shift, lossless, store];
            let index = self.program.add(shader!("inverse_transform"), &constants)?;
            self.shaders.insert(key, index);
        }
        Ok(())
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> RunTimes {
        self.times
    }

    /// Uploads a batch and creates the pipelines it needs. No submission may use the last one.
    pub(crate) fn prepare(&mut self, batch: &TransformBatch) -> Result<()> {
        for &key in batch.parts.iter().flat_map(BTreeMap::keys) {
            self.add_shader(key)?;
        }
        let context = &self.context;
        let start = Instant::now();
        let count = batch.parts.iter().flat_map(BTreeMap::values).map(Vec::len).sum();
        let blocks = Buffer::reserve(&mut self.blocks, context, count, MemoryUse::Upload)?;
        let coefs =
            Buffer::reserve(&mut self.coefs, context, batch.coefs.len(), MemoryUse::Upload)?;
        self.times.allocate = start.elapsed();

        let start = Instant::now();
        let mut at = 0;
        for group in batch.parts.iter().flat_map(BTreeMap::values) {
            blocks.write(at, group);
            at += group.len();
        }
        coefs.write(0, &batch.coefs);
        self.times.upload = start.elapsed();
        Ok(())
    }

    /// Sets where the prepared batch adds or stores its residuals.
    pub(crate) fn set_target(&self, target: vk::Buffer) {
        let (Some(blocks), Some(coefs)) = (&self.blocks, &self.coefs) else {
            panic!("prepare() comes first");
        };
        self.program.set_buffers(&[blocks.raw, coefs.raw, self.kernels.raw, target]);
    }

    /// Records the transforms of a part of the prepared batch.
    pub(crate) fn record(
        &self,
        commands: Commands,
        batch: &TransformBatch,
        part: usize,
        bit_depth: u32,
    ) {
        assert!(matches!(bit_depth, 8 | 10));
        let max_groups = self.context.limits.max_compute_work_group_count[0] as usize;
        let earlier = batch.parts[..part].iter().flat_map(BTreeMap::values);
        let mut first = earlier.map(Vec::len).sum::<usize>() as i32;
        for (key, blocks) in &batch.parts[part] {
            self.program.bind(commands, self.shaders[key]);
            let (w, h) = TxSize::from_index(key.0).unwrap().coded_dims();
            let per_group = (64 / (w * h)).max(1);
            // Blocks do not overlap, so dispatches need no barriers between them.
            for chunk in blocks.chunks(max_groups.saturating_mul(per_group)) {
                let count = chunk.len();
                self.program.push(commands, 0, &[first, count as i32, bit_depth as i32]);
                self.program.dispatch(commands, (count.div_ceil(per_group), 1));
                first += count as i32;
            }
        }
    }

    /// Adds the residuals of `batch` to `plane`, whose rows are `batch.stride`
    /// samples apart, and waits for the result.
    pub fn run(&mut self, batch: &TransformBatch, bit_depth: u32, plane: &mut [u16]) -> Result<()> {
        // Rows below the last block stay as they are.
        let plane = &mut plane[..batch.extent.1 * batch.stride];
        if batch.parts.iter().all(BTreeMap::is_empty) {
            return Ok(());
        }
        let context = self.context.clone();
        let start = Instant::now();
        let samples = Buffer::reserve(&mut self.samples, &context, plane.len(), MemoryUse::Upload)?;
        let target = samples.raw;
        let result =
            Buffer::reserve(&mut self.result, &context, plane.len(), MemoryUse::Readback)?.raw;
        let allocated = start.elapsed();
        let start = Instant::now();
        samples.write(0, plane);
        let uploaded = start.elapsed();
        self.prepare(batch)?;
        self.set_target(target);
        let mut times = self.times;
        times.allocate += allocated;
        times.upload += uploaded;

        let (submit, gpu) = context.run(None, |commands| {
            context.write_timestamp(commands, 0);
            self.record(commands, batch, 0, bit_depth);
            context.write_timestamp(commands, 1);
            context.copy_buffer(commands, target, result, size_of_val(plane) as u64);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            context.write_timestamp(commands, 2);
        })?;
        times.submit = submit;
        if let Some([gpu, gpu_copy]) = gpu {
            (times.gpu, times.gpu_copy) = (Some(gpu), Some(gpu_copy));
        }

        let start = Instant::now();
        if let Some(result) = &self.result {
            result.read(0, plane)?;
        }
        times.readback = start.elapsed();
        self.times = times;
        Ok(())
    }
}
