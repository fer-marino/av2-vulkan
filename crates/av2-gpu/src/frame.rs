//! Decoding of whole frames.
use crate::{
    context::{barrier, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::FilterPass,
    inter::{InterPass, RefinedMotion},
    predict::PredictPass,
    transform::TransformPass,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{save_motion, ChromaFormat, CodedFrame, FrameMotion};
use av2_decoder::{plan::InterPlan, recon::Reconstruction, Stage};
use av2_dsp::plane::Plane;
use std::{
    sync::{
        mpsc::{channel, Sender},
        Arc, OnceLock,
    },
    thread::JoinHandle,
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
}

/// A frame with all steps done that need neither the device nor the samples of other
/// frames. Different threads can prepare different frames of a stream.
pub struct PreparedFrame {
    frame: Arc<CodedFrame>,
    motion: FrameMotion,
    plan: InterPlan,
    times: FrameTimes,
}

impl AsRef<CodedFrame> for PreparedFrame {
    fn as_ref(&self) -> &CodedFrame {
        &self.frame
    }
}

impl PreparedFrame {
    /// Waits for the motion vectors of earlier frames. If the device refines these, the
    /// frames must be passed to [`FramePass::submit`] in the meantime.
    pub fn new(frame: Arc<CodedFrame>) -> Result<Self> {
        let mut times = FrameTimes::default();
        let start = Instant::now();
        let motion = frame.derive_motion()?;
        times.motion = start.elapsed();
        let start = Instant::now();
        let plan = InterPlan::new(&frame, &motion);
        times.prepare = start.elapsed();
        if !plan.stores_mvs {
            let start = Instant::now();
            frame.share_motion(Some(save_motion(&frame, &motion, |_, _| [[0; 2]; 2])));
            times.save = start.elapsed();
        }
        Ok(Self { frame, motion, plan, times })
    }
}

/// Stores the motion vectors of a frame for later frames when the device has refined them.
struct SaveTask {
    context: Arc<Context>,
    frame: Arc<CodedFrame>,
    motion: FrameMotion,
    /// Number of the submission that writes `refined`.
    submission: u64,
    refined: RefinedMotion,
    time: Arc<OnceLock<Duration>>,
}

impl Drop for SaveTask {
    fn drop(&mut self) {
        // This has no effect after a success.
        self.frame.share_motion(None);
    }
}

impl SaveTask {
    fn run(self) -> Result<()> {
        let header = &self.frame.header;
        let cols = header.mi_cols as usize / 2;
        self.context.wait(self.submission)?;
        let refined = self.refined.read(cols * (header.mi_rows as usize / 2))?;
        let start = Instant::now();
        let motion = save_motion(&self.frame, &self.motion, |row, col| {
            refined
                .get(row / 2 * cols + col / 2)
                .map_or([[0; 2]; 2], |mvs| mvs.map(|mv| mv.map(i32::from)))
        });
        let _ = self.time.set(start.elapsed());
        self.frame.share_motion(Some(motion));
        Ok(())
    }
}

/// What a slot still has to do for the last frame that it started.
struct Pending {
    frame: Arc<CodedFrame>,
    /// The time to store the refined motion vectors, if the device writes them.
    saved: Option<Arc<OnceLock<Duration>>>,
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
        frame: PreparedFrame,
        refs: Vec<Arc<Picture>>,
        last: Stage,
        saver: &Sender<SaveTask>,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        self.submission.reset()?;
        let PreparedFrame { frame, motion, plan, mut times } = frame;
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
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
                    || filters.prepare(&frame, &plan.sub_pus, &layouts, MemoryUse::Device),
                    || inter.prepare(seq, header, &plan, &refs, &layouts),
                );
                filters.and(inter)
            },
        );
        others?;
        let batch = batch?;
        let device_only = MemoryUse::Device;
        let residuals = Buffer::reserve(&mut self.residuals, context, count, device_only)?.raw;
        times.prepare += start.elapsed();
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
        let saved = refined.map(|submission| {
            let time = Arc::<OnceLock<_>>::default();
            let task = SaveTask {
                context: context.clone(),
                frame: frame.clone(),
                motion,
                submission,
                refined: inter.refined(),
                time: time.clone(),
            };
            // If the thread has stopped, the task tells the other frames so.
            let _ = saver.send(task);
            time
        });
        let mut pictures = refs;
        pictures.push(picture.clone());
        self.pending = Some(Pending { frame, saved, _pictures: pictures, submitted, times });
        Ok(DecodedFrame { picture })
    }

    /// Waits for the pending frame. Returns its times.
    fn finish(&mut self) -> Result<Option<FrameTimes>> {
        self.submission.wait()?;
        let Some(pending) = self.pending.take() else { return Ok(None) };
        let mut times = pending.times;
        if let Some(saved) = &pending.saved {
            // The next frame uses the same memory for its motion vectors.
            pending.frame.wait_for_motion();
            times.save = saved.get().copied().unwrap_or_default();
        }
        times.submit = pending.submitted.elapsed();
        if pending.saved.is_some() {
            times.submit = times.submit.saturating_sub(times.save);
        }
        times.gpu = self.submission.timestamp_deltas()?;
        Ok(Some(times))
    }
}

/// Reconstructs and filters frames.
pub struct FramePass {
    slots: Vec<Slot>,
    next: usize,
    times: FrameTimes,
    /// `None` when dropped
    saver: Option<(Sender<SaveTask>, JoinHandle<()>)>,
}

impl Drop for FramePass {
    fn drop(&mut self) {
        if let Some((sender, thread)) = self.saver.take() {
            drop(sender);
            let _ = thread.join();
        }
    }
}

impl FramePass {
    /// `frames` is the number of frames that the device can work on before
    /// [`FramePass::start`] waits.
    pub fn new(context: &Arc<Context>, frames: usize) -> Result<Self> {
        let slots = (0..frames.max(1)).map(|_| Slot::new(context)).collect::<Result<_>>()?;
        let (sender, tasks) = channel::<SaveTask>();
        let save = move || {
            for task in tasks {
                // After an error of the device, submitting the next frame fails too.
                let _ = task.run();
            }
        };
        let thread = std::thread::Builder::new().name("av2 motion".into()).spawn(save);
        let saver = Some((sender, thread.map_err(Error::Thread)?));
        Ok(Self { slots, next: 0, times: FrameTimes::default(), saver })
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
        self.submit(PreparedFrame::new(frame.clone())?, refs, last)
    }

    /// Like [`FramePass::start`] for a frame that is already prepared.
    pub fn submit(
        &mut self,
        mut frame: PreparedFrame,
        refs: &[Option<DecodedFrame>],
        last: Stage,
    ) -> Result<DecodedFrame> {
        let refs: Option<Vec<_>> =
            refs.iter().map(|r| r.as_ref().map(|r| r.picture.clone())).collect();
        let refs = refs.ok_or(av2_bitstream::Error::Invalid("missing reference frame"))?;
        let start = Instant::now();
        let index = self.next;
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        if let Some(times) = slot.finish()? {
            self.times = times;
        }
        frame.times.wait = start.elapsed();
        let (saver, _) = self.saver.as_ref().expect("only drop() removes it");
        slot.start(frame, refs, last, saver)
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
