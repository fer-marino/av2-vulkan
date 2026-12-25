//! Decoding of whole frames.
use crate::{
    context::{barrier, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::FilterPass,
    inter::InterPass,
    predict::PredictPass,
    transform::TransformPass,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{
    derive_motion, save_motion, ChromaFormat, CodedFrame, FrameMotion, SavedMotion,
};
use av2_decoder::{plan::InterPlan, recon::Reconstruction, Stage};
use av2_dsp::plane::Plane;
use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

/// Where the time of one [`FramePass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    /// Waiting for motion vectors of earlier frames, or for a frame in flight to end.
    pub wait: Duration,
    /// Deriving the motion vectors of all blocks.
    pub motion: Duration,
    /// Deriving the input of the shaders from the parsed frame, and uploading it.
    pub prepare: Duration,
    /// From the submission until the frame is complete or the next frames waited for it.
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
        ["inter", "transform", "intra", "deblock", "cdef", "ccso", "restoration"];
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
    /// A picture of the same format with other samples.
    pub(crate) fn with_samples(&self, samples: Buffer<u16>) -> Self {
        let Self { context, layouts, .. } = self;
        Self { context: context.clone(), samples, layouts: layouts.clone(), ..*self }
    }

    /// Copies the samples to the host.
    pub fn read(&self) -> Result<Vec<Plane>> {
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let copy = Buffer::<u16>::new(&self.context, count, MemoryUse::Readback)?;
        let context = &self.context;
        context.run::<0>(|commands| {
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

/// A frame that the device decodes or has decoded.
#[derive(Clone)]
pub struct DecodedFrame {
    pub picture: Arc<Picture>,
    motion: Arc<StoredMotion>,
}

/// The motion vectors of a frame for later frames.
struct StoredMotion {
    value: OnceLock<SavedMotion>,
    /// The slot that will provide them.
    slot: usize,
}

/// What a slot still has to do for the last frame that it started.
struct Pending {
    frame: Arc<CodedFrame>,
    motion: FrameMotion,
    saved: Arc<StoredMotion>,
    /// Number of the submission that writes refined motion vectors, if it does.
    refined: Option<u64>,
    /// Everything that the device uses.
    _pictures: Vec<Arc<Picture>>,
    submitted: Instant,
    times: FrameTimes,
}

/// Everything for one frame in flight.
struct Slot {
    context: Arc<Context>,
    transform: TransformPass,
    inter: InterPass,
    predict: PredictPass,
    filters: FilterPass,
    residuals: Option<Buffer<u16>>,
    /// Pictures that were returned. Their memory is used again when nothing else
    /// refers to them.
    pictures: Vec<Arc<Picture>>,
    submission: Submission,
    pending: Option<Pending>,
}

impl Slot {
    fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            transform: TransformPass::for_residuals(context)?,
            inter: InterPass::new(context)?,
            predict: PredictPass::new(context)?,
            filters: FilterPass::new(context)?,
            residuals: None,
            pictures: Vec::new(),
            submission: Submission::new(context)?,
            pending: None,
        })
    }

    /// Prepares and submits a frame. The slot must not have a pending one.
    fn start(
        &mut self,
        frame: &Arc<CodedFrame>,
        motion: FrameMotion,
        refs: Vec<Arc<Picture>>,
        last: Stage,
        (index, mut times): (usize, FrameTimes),
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        self.submission.reset()?;
        let CodedFrame { sequence: seq, header, parsed, .. } = &**frame;
        let plan = InterPlan::new(frame, &motion);
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        let count = layouts.iter().map(|plane| plane.len).sum();

        for picture in std::mem::take(&mut self.pictures) {
            match Arc::try_unwrap(picture) {
                Ok(picture) => self.filters.recycle(picture.samples),
                Err(picture) => self.pictures.push(picture),
            }
        }
        let Self { context, transform, inter, predict, filters, .. } = self;
        let (batch, others) = rayon::join(
            || {
                let batch = predict.prepare(seq, header, parsed, &plan.blends, &layouts)?;
                transform.prepare(&batch)?;
                Ok::<_, Error>(batch)
            },
            || {
                let (filters, inter) = rayon::join(
                    || filters.prepare(frame, &plan.sub_pus, &layouts, MemoryUse::Device),
                    || inter.prepare(seq, header, &plan, &refs, &layouts),
                );
                filters.and(inter)
            },
        );
        others?;
        let batch = batch?;
        let device_only = MemoryUse::Device;
        let residuals = Buffer::reserve(&mut self.residuals, context, count, device_only)?.raw;
        times.prepare = start.elapsed();
        times.levels = predict.level_count();

        let submitted = Instant::now();
        let device = &context.device;
        let samples = filters.input();
        let record_inter = |commands| {
            context.write_timestamp(commands, 0);
            inter.record(commands, samples);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 1);
        };
        // Later frames need the refined motion vectors early.
        let refined = if plan.stores_mvs {
            let submit = self.submission.submit(|commands| {
                record_inter(commands);
                barrier(device, commands, SHADER_ACCESS, HOST_READ);
            });
            Some(submit?)
        } else {
            None
        };
        let mut result = 0;
        self.submission.submit(|commands| {
            if refined.is_none() {
                record_inter(commands);
            }
            transform.record(commands, &batch, seq.bit_depth.into(), residuals);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 2);
            predict.record(commands, samples, residuals, inter.references());
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 3);
            result = filters.record(commands, header, last, 4);
        })?;

        let picture = Arc::new(Picture {
            context: context.clone(),
            samples: filters.take(result),
            layouts,
            width: header.width,
            height: header.height,
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
        });
        self.pictures.push(picture.clone());
        let saved = Arc::new(StoredMotion { value: OnceLock::new(), slot: index });
        let mut pictures = refs;
        pictures.push(picture.clone());
        self.pending = Some(Pending {
            frame: frame.clone(),
            motion,
            saved: saved.clone(),
            refined,
            _pictures: pictures,
            submitted,
            times,
        });
        Ok(DecodedFrame { picture, motion: saved })
    }

    /// Stores the motion vectors of the pending frame. This may wait for the device.
    fn save_motion(&mut self) -> Result<()> {
        let Some(pending) = &mut self.pending else { return Ok(()) };
        if pending.saved.value.get().is_some() {
            return Ok(());
        }
        let header = &pending.frame.header;
        let cols = header.mi_cols as usize / 2;
        let refined = match pending.refined {
            Some(submission) => {
                self.context.wait(submission)?;
                self.inter.read_refined(cols * (header.mi_rows as usize / 2))?
            }
            None => Vec::new(),
        };
        let start = Instant::now();
        let motion = save_motion(&pending.frame, &pending.motion, |row, col| {
            refined
                .get(row / 2 * cols + col / 2)
                .map_or([[0; 2]; 2], |mvs| mvs.map(|mv| mv.map(i32::from)))
        });
        pending.times.save = start.elapsed();
        // Nothing else sets the value.
        let _ = pending.saved.value.set(motion);
        Ok(())
    }

    /// Waits for the pending frame. Returns its times.
    fn finish(&mut self) -> Result<Option<FrameTimes>> {
        self.save_motion()?;
        self.submission.wait()?;
        let Some(pending) = self.pending.take() else { return Ok(None) };
        let mut times = pending.times;
        times.submit = pending.submitted.elapsed().saturating_sub(times.save);
        times.gpu = self.submission.timestamp_deltas()?;
        Ok(Some(times))
    }
}

/// Reconstructs and filters frames.
pub struct FramePass {
    slots: Vec<Slot>,
    next: usize,
    times: FrameTimes,
}

impl FramePass {
    /// `frames` is the number of frames that the device can work on before
    /// [`FramePass::start`] waits.
    pub fn new(context: &Arc<Context>, frames: usize) -> Result<Self> {
        let slots = (0..frames.max(1)).map(|_| Slot::new(context)).collect::<Result<_>>()?;
        Ok(Self { slots, next: 0, times: FrameTimes::default() })
    }

    /// The times of the last frame that is complete.
    pub fn times(&self) -> FrameTimes {
        self.times
    }

    /// Lets the device decode a frame up to and including the stage `last`. `refs` are
    /// the reference frames in the order of `ref_frame_idx`, which this object must have
    /// returned.
    ///
    /// Commands that are submitted later see the complete picture.
    pub fn start(
        &mut self,
        frame: &Arc<CodedFrame>,
        refs: &[Option<DecodedFrame>],
        last: Stage,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        let refs: Option<Vec<_>> = refs.iter().map(Option::as_ref).collect();
        let refs = refs.ok_or(av2_bitstream::Error::Invalid("missing reference frame"))?;
        for reference in &refs {
            if reference.motion.value.get().is_none() {
                self.slots[reference.motion.slot].save_motion()?;
            }
        }
        let mut times = FrameTimes { wait: start.elapsed(), ..FrameTimes::default() };
        let start = Instant::now();
        let saved: Vec<_> = refs.iter().map(|r| r.motion.value.get()).collect();
        let motion = derive_motion(frame, &saved)?;
        times.motion = start.elapsed();

        let start = Instant::now();
        let index = self.next;
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        if let Some(times) = slot.finish()? {
            self.times = times;
        }
        times.wait += start.elapsed();
        let refs = refs.iter().map(|r| r.picture.clone()).collect();
        slot.start(frame, motion, refs, last, (index, times))
    }

    /// Waits until all frames are complete.
    pub fn finish(&mut self) -> Result<()> {
        let count = self.slots.len();
        for i in 0..count {
            if let Some(times) = self.slots[(self.next + i) % count].finish()? {
                self.times = times;
            }
        }
        Ok(())
    }

    /// Like [`FramePass::start`], and waits for the frame.
    pub fn run(
        &mut self,
        frame: &Arc<CodedFrame>,
        refs: &[Option<DecodedFrame>],
        last: Stage,
    ) -> Result<DecodedFrame> {
        let decoded = self.start(frame, refs, last)?;
        self.finish()?;
        Ok(decoded)
    }
}
