//! Decoding of whole frames.
use crate::{
    context::{barrier, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::FilterPass,
    inter::InterPass,
    predict::PredictPass,
    transform::TransformPass,
    Buffer, Context, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{save_motion, ChromaFormat, CodedFrame};
use av2_decoder::{motion, plan::InterPlan, recon::Reconstruction, Reference, Stage};
use av2_dsp::plane::Plane;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Where the time of one [`FramePass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    /// Deriving the motion vectors of all blocks.
    pub motion: Duration,
    /// Deriving the input of the shaders from the parsed frame, and uploading it.
    pub prepare: Duration,
    /// From the submission until the queue is idle.
    pub submit: Duration,
    /// Storing the motion vectors for later frames.
    pub save: Duration,
    /// Device times of the steps in [`FrameTimes::STEPS`], if the device supports
    /// timestamps.
    pub gpu: Option<[Duration; 7]>,
    /// Number of dispatches for blocks that depend on each other.
    pub levels: usize,
}

impl FrameTimes {
    pub const STEPS: [&'static str; 7] =
        ["transform", "inter", "intra", "deblock", "cdef", "ccso", "restoration"];
}

/// A decoded picture in device memory.
pub struct Picture {
    context: Arc<Context>,
    pub(crate) samples: Buffer<u16>,
    pub(crate) layouts: Vec<PlaneLayout>,
    /// The size to show. The planes contain the coded area.
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
}

impl Picture {
    /// Copies the samples to the host.
    pub fn read(&self) -> Result<Vec<Plane>> {
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let copy = Buffer::<u16>::new(&self.context, count, MemoryUse::Readback)?;
        let context = &self.context;
        context.run(|commands| {
            context.copy_buffer(commands, self.samples.raw, copy.raw, count as u64 * 2);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        let read = |layout: &PlaneLayout| {
            let &PlaneLayout { width, height, stride, offset, len } = layout;
            let mut data = vec![0; len];
            copy.read(offset, &mut data)?;
            Ok(Plane { width, height, stride, data })
        };
        self.layouts.iter().map(read).collect()
    }
}

/// Reconstructs and filters frames.
pub struct FramePass {
    context: Arc<Context>,
    transform: TransformPass,
    inter: InterPass,
    predict: PredictPass,
    filters: FilterPass,
    residuals: Option<Buffer<u16>>,
    /// Pictures that were returned. Their memory is used again when nothing else
    /// refers to them.
    pictures: Vec<Arc<Picture>>,
    times: FrameTimes,
}

impl FramePass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            transform: TransformPass::for_residuals(context)?,
            inter: InterPass::new(context)?,
            predict: PredictPass::new(context)?,
            filters: FilterPass::new(context)?,
            residuals: None,
            pictures: Vec::new(),
            times: FrameTimes::default(),
        })
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> FrameTimes {
        self.times
    }

    /// Decodes a frame up to and including the stage `last`, and waits for it. `refs`
    /// are the reference frames in the order of `ref_frame_idx`.
    pub fn run(
        &mut self,
        frame: &CodedFrame,
        refs: &[Option<Reference<Picture>>],
        last: Stage,
    ) -> Result<Reference<Picture>> {
        let mut times = FrameTimes::default();
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = frame;
        let motion = motion(frame, refs)?;
        times.motion = start.elapsed();

        let start = Instant::now();
        let plan = InterPlan::new(frame, &motion);
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let planes: Vec<_> = sizes.into_iter().map(|(w, h)| Plane::new(w, h)).collect();
        let layouts = PlaneLayout::of(&planes);
        let count = planes.iter().map(|p| p.data.len()).sum();
        drop(planes);

        let context = &self.context;
        for picture in std::mem::take(&mut self.pictures) {
            match Arc::try_unwrap(picture) {
                Ok(picture) => self.filters.recycle(picture.samples),
                Err(picture) => self.pictures.push(picture),
            }
        }
        let pictures: Vec<_> = refs.iter().flatten().map(|r| &*r.picture).collect();
        self.inter.prepare(seq, header, &plan, &pictures, &layouts)?;
        let batch = self.predict.prepare(seq, header, parsed, &plan.blends, &layouts)?;
        self.transform.prepare(&batch)?;
        self.filters.prepare(frame, &plan.sub_pus, &layouts, MemoryUse::Device)?;
        let device_only = MemoryUse::Device;
        let residuals = Buffer::reserve(&mut self.residuals, context, count, device_only)?.raw;
        times.prepare = start.elapsed();
        times.levels = self.predict.level_count();

        let mut result = 0;
        times.submit = context.run(|commands| {
            let device = &context.device;
            context.write_timestamp(commands, 0);
            self.transform.record(commands, &batch, seq.bit_depth.into(), residuals);
            context.write_timestamp(commands, 1);
            let samples = self.filters.input();
            self.inter.record(commands, samples);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 2);
            self.predict.record(commands, samples, residuals, self.inter.references());
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 3);
            result = self.filters.record(commands, header, last, 4);
            barrier(device, commands, ANY_ACCESS, HOST_READ);
        })?;
        times.gpu = context.timestamp_deltas()?;

        let start = Instant::now();
        let cols = header.mi_cols as usize / 2;
        let refined = if plan.stores_mvs {
            self.inter.read_refined(cols * (header.mi_rows as usize / 2))?
        } else {
            Vec::new()
        };
        let motion = save_motion(frame, &motion, |row, col| {
            refined
                .get(row / 2 * cols + col / 2)
                .map_or([[0; 2]; 2], |mvs| mvs.map(|mv| mv.map(i32::from)))
        });
        times.save = start.elapsed();
        self.times = times;
        let picture = Arc::new(Picture {
            context: context.clone(),
            samples: self.filters.take(result),
            layouts,
            width: header.width,
            height: header.height,
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
        });
        self.pictures.push(picture.clone());
        Ok(Reference { picture, motion: Arc::new(motion) })
    }
}
