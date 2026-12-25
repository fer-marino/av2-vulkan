//! Decoding of whole frames.
use crate::{
    context::{barrier, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::FilterPass,
    predict::PredictPass,
    transform::TransformPass,
    Buffer, Context, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::CodedFrame;
use av2_decoder::{recon::Reconstruction, Stage};
use av2_dsp::plane::Plane;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Where the time of one [`FramePass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    /// Deriving the input of the shaders from the parsed frame, and uploading it.
    pub prepare: Duration,
    /// From the submission until the queue is idle.
    pub submit: Duration,
    pub readback: Duration,
    /// Device times of the steps in [`FrameTimes::STEPS`], if the device supports
    /// timestamps.
    pub gpu: Option<[Duration; 7]>,
    /// Number of dispatches for prediction that depend on each other.
    pub levels: usize,
}

impl FrameTimes {
    pub const STEPS: [&'static str; 7] =
        ["transform", "predict", "deblock", "cdef", "ccso", "restoration", "copy"];
}

/// Reconstructs and filters intra frames.
pub struct FramePass {
    context: Arc<Context>,
    transform: TransformPass,
    predict: PredictPass,
    filters: FilterPass,
    residuals: Option<Buffer<u16>>,
    result: Option<Buffer<u16>>,
    times: FrameTimes,
}

impl FramePass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            transform: TransformPass::for_residuals(context)?,
            predict: PredictPass::new(context)?,
            filters: FilterPass::new(context)?,
            residuals: None,
            result: None,
            times: FrameTimes::default(),
        })
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> FrameTimes {
        self.times
    }

    /// Decodes a frame up to and including the stage `last`, and waits for it.
    /// Returns its planes.
    pub fn run(&mut self, frame: &CodedFrame, last: Stage) -> Result<Vec<Plane>> {
        let mut times = FrameTimes::default();
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let mut planes: Vec<_> = sizes.into_iter().map(|(w, h)| Plane::new(w, h)).collect();
        let layouts = PlaneLayout::of(&planes);
        let count = planes.iter().map(|p| p.data.len()).sum();

        let context = &self.context;
        let batch = self.predict.prepare(seq, header, parsed, &layouts)?;
        self.transform.prepare(&batch)?;
        self.filters.prepare(seq, header, parsed, &layouts, MemoryUse::Device)?;
        let device_only = MemoryUse::Device;
        let residuals = Buffer::reserve(&mut self.residuals, context, count, device_only)?.raw;
        let result = Buffer::reserve(&mut self.result, context, count, MemoryUse::Readback)?;
        times.prepare = start.elapsed();
        times.levels = self.predict.level_count();

        times.submit = context.run(|commands| {
            let device = &context.device;
            context.write_timestamp(commands, 0);
            self.transform.record(commands, &batch, seq.bit_depth.into(), residuals);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 1);
            let samples = self.filters.input();
            self.predict.record(commands, samples, residuals);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 2);
            let current = self.filters.record(commands, header, last, 3);
            context.copy_buffer(commands, current, result.raw, count as u64 * 2);
            barrier(device, commands, ANY_ACCESS, HOST_READ);
            context.write_timestamp(commands, 7);
        })?;
        times.gpu = context.timestamp_deltas()?;

        let start = Instant::now();
        for (plane, layout) in planes.iter_mut().zip(&layouts) {
            result.read(layout.offset, &mut plane.data)?;
        }
        times.readback = start.elapsed();
        self.times = times;
        Ok(planes)
    }
}
