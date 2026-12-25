//! Decoding of whole frames.
use crate::{
    context::{barrier, Point, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::{FilterInput, FilterPass},
    inter::{InterInput, InterPass, Reference, RefinedMotion, UsedReferences},
    predict::{PredictInput, PredictPass, PreparedBlocks},
    transform::TransformPass,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{ChromaFormat, CodedFrame, MotionDeriver, UnrefinedMotion, REFS_PER_FRAME};
use av2_decoder::{
    plan::{Blend, InterPlan},
    recon::Reconstruction,
    Stage,
};
use av2_dsp::plane::Plane;
use std::{
    sync::{
        mpsc::{channel, Sender},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

pub(crate) const MISSING_REFERENCE: av2_bitstream::Error =
    av2_bitstream::Error::Invalid("missing reference frame");

/// Where the time of one [`FramePass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    /// Waiting for motion vectors of earlier frames, or for a frame in flight to end.
    pub wait: Duration,
    /// Waiting until the references were submitted.
    pub references: Duration,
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
    /// When the samples are complete.
    pub(crate) ready: Point,
    /// The size to show. The planes contain the coded area.
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
}

impl Picture {
    /// A picture of the same format with other samples.
    pub(crate) fn with_samples(&self, samples: Buffer<u16>, ready: Point) -> Self {
        let Self { context, layouts, .. } = self;
        Self { context: context.clone(), samples, layouts: layouts.clone(), ready, ..*self }
    }

    /// Copies the samples to the host.
    pub fn read(&self) -> Result<Vec<Plane>> {
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let copy = Buffer::<u16>::new(&self.context, count, MemoryUse::Readback)?;
        let context = &self.context;
        context.run::<0>(Some(self.ready), |commands| {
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

/// A frame with the input that does not depend on motion vectors. Different threads can
/// prepare different frames of a stream.
pub(crate) struct PreparedFrame {
    frame: Arc<CodedFrame>,
    layouts: Vec<PlaneLayout>,
    blocks: PreparedBlocks,
    times: FrameTimes,
}

impl PreparedFrame {
    pub fn new(frame: Arc<CodedFrame>) -> Self {
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        let blocks = PreparedBlocks::new(&frame, &layouts);
        let times = FrameTimes { prepare: start.elapsed(), ..FrameTimes::default() };
        Self { frame, layouts, blocks, times }
    }
}

/// How the inter prediction reaches the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Submissions {
    /// One for each slice, so that the next frames get the refined motion vectors early.
    Slices,
    /// One for the whole frame, for measurements.
    Frame,
}

/// Stores the motion vectors of a slice for later frames when the device has refined them.
pub(crate) struct SaveTask {
    context: Arc<Context>,
    frame: Arc<CodedFrame>,
    slice: usize,
    motion: UnrefinedMotion,
    /// The submission that writes `refined`.
    submission: Point,
    refined: RefinedMotion,
    /// The sum for the frame
    time: Arc<Mutex<Duration>>,
}

impl SaveTask {
    fn run(self) {
        let Self { context, frame, slice, motion, submission, refined, time } = self;
        let positions = motion.positions();
        let first = positions.start;
        let refined = context.wait(submission).and_then(|()| refined.read(positions));
        let start = Instant::now();
        let saved = refined.map(|refined| {
            motion.finish(&frame, |index| refined[index - first].map(|mv| mv.map(i32::from)))
        });
        *time.lock().unwrap_or_else(|e| e.into_inner()) += start.elapsed();
        // After an error of the device, submitting the next frame fails too.
        frame.share_motion(slice, saved.ok());
    }
}

/// What a slot still has to do for the last frame that it started.
struct Pending {
    frame: Arc<CodedFrame>,
    /// The time to store the refined motion vectors.
    saved: Arc<Mutex<Duration>>,
    submitted: Instant,
    times: FrameTimes,
}

/// Everything for one frame in flight.
pub(crate) struct Slot {
    context: Arc<Context>,
    transform: TransformPass,
    /// One for each submission
    inter: Vec<InterPass>,
    refined: RefinedMotion,
    predict: PredictPass,
    filters: FilterPass,
    residuals: Option<Buffer<u16>>,
    /// Pictures that were returned. Their memory is used again when nothing else
    /// refers to them.
    pictures: Vec<Arc<Picture>>,
    /// Those of the last frame
    references: UsedReferences,
    /// For the steps after the inter prediction
    reference_table: Buffer<Reference>,
    submission: Submission,
    pending: Option<Pending>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // The device can still use the buffers. An error means that it is lost.
        let _ = self.submission.wait();
    }
}

impl Slot {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let refined = RefinedMotion::default();
        Ok(Self {
            context: context.clone(),
            transform: TransformPass::for_residuals(context)?,
            // The first one also compiles the shaders.
            inter: vec![InterPass::new(context, refined.clone())?],
            refined,
            predict: PredictPass::new(context)?,
            filters: FilterPass::new(context)?,
            residuals: None,
            pictures: Vec::new(),
            references: UsedReferences::default(),
            reference_table: Buffer::new(context, REFS_PER_FRAME, MemoryUse::Upload)?,
            submission: Submission::new(context)?,
            pending: None,
        })
    }

    /// Uploads and submits a frame. `reference` waits until a reference, given by its index in
    /// `ref_frame_idx`, is submitted. Waits also for the motion vectors of earlier frames. If
    /// the device refines these, other threads must submit the frames in the meantime. The
    /// slot must not have a pending frame.
    pub fn start(
        &mut self,
        frame: PreparedFrame,
        reference: impl Fn(usize) -> Result<Arc<Picture>>,
        last: Stage,
        submissions: Submissions,
        saver: &Sender<SaveTask>,
    ) -> Result<DecodedFrame> {
        let coded = frame.frame.clone();
        let decoded = self.try_start(frame, reference, last, submissions, saver);
        if decoded.is_err() {
            coded.abandon_motion();
            // The device can already work on a part of the frame.
            self.submission.wait()?;
            self.pending = None;
        }
        decoded
    }

    fn try_start(
        &mut self,
        prepared: PreparedFrame,
        reference: impl Fn(usize) -> Result<Arc<Picture>>,
        last: Stage,
        submissions: Submissions,
        saver: &Sender<SaveTask>,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        let PreparedFrame { frame, layouts, blocks, times } = prepared;
        let CodedFrame { sequence: seq, header, .. } = &*frame;
        self.submission.reset()?;
        let Self {
            context,
            transform,
            inter,
            refined,
            predict,
            filters,
            residuals,
            references,
            reference_table,
            pictures,
            submission,
            pending,
        } = self;
        *references = UsedReferences::default();
        for picture in std::mem::take(pictures) {
            match Arc::try_unwrap(picture) {
                Ok(picture) => filters.recycle(picture.samples),
                Err(picture) => pictures.push(picture),
            }
        }
        filters.reserve(&frame, &layouts, MemoryUse::Device)?;
        let samples = filters.input();
        let device = &context.device;
        let pending = pending.insert(Pending {
            frame: frame.clone(),
            saved: Arc::default(),
            submitted: Instant::now(),
            times,
        });
        let times = &mut pending.times;
        times.prepare += start.elapsed();

        let mut deriver = MotionDeriver::new(&frame);
        let mut plan = InterPlan::default();
        let mut queue = None;
        let mut passes = 0;
        let mut ended = false;
        // The first slice whose motion is not shared yet
        let mut unsaved = 0;
        for slice in 0.. {
            if deriver.is_complete() {
                break;
            }
            let start = Instant::now();
            let waited = frame.derive_slice(&mut deriver)?;
            times.wait += waited;
            times.motion += start.elapsed() - waited;
            let start = Instant::now();
            plan.add_slice(&frame, deriver.motion(), slice);
            let is_last = deriver.is_complete();
            let early = submissions == Submissions::Slices;
            let mut point = Point::default();
            if is_last || early && plan.stores_mvs {
                let input = InterInput::new(header, &plan);
                plan.clear_parts();
                times.prepare += start.elapsed();
                times.references += references.fetch(input.used, &reference)?;
                let start = Instant::now();
                if !input.is_empty() {
                    if passes == inter.len() {
                        inter.push(InterPass::new(context, refined.clone())?);
                    }
                    let pass = &mut inter[passes];
                    pass.prepare(seq, header, &input, references, &layouts)?;
                    let queue =
                        *queue.get_or_insert_with(|| context.choose_queue(references.ready()));
                    point = submission.submit(queue, references.ready(), |commands| {
                        if passes == 0 {
                            context.write_timestamp(commands, 0);
                        }
                        pass.record(commands, samples);
                        barrier(device, commands, SHADER_ACCESS, HOST_READ);
                        if is_last {
                            context.write_timestamp(commands, 1);
                        }
                    })?;
                    passes += 1;
                    ended = is_last;
                }
                times.prepare += start.elapsed();
            } else if !early {
                continue;
            }
            for slice in unsaved..=slice {
                let start = Instant::now();
                let motion = UnrefinedMotion::new(&frame, deriver.motion(), slice);
                if motion.is_complete() {
                    frame.share_motion(slice, Some(motion.finish(&frame, |_| [[0; 2]; 2])));
                } else {
                    let (context, frame) = (context.clone(), frame.clone());
                    let (refined, time) = (refined.clone(), pending.saved.clone());
                    let submission = point;
                    let task =
                        SaveTask { context, frame, slice, motion, submission, refined, time };
                    // If the thread has stopped, the end of the frame tells the others so.
                    let _ = saver.send(task);
                }
                times.save += start.elapsed();
            }
            unsaved = slice + 1;
        }
        plan.finish();

        let start = Instant::now();
        let can_wait = context.runs_all_workgroups;
        let (predict_input, filter_input) = rayon::join(
            || PredictInput::new(&frame, blocks, &plan.blends, &layouts, can_wait),
            || FilterInput::new(&frame, &plan.sub_pus, &layouts),
        );
        let used = plan.blends.iter().filter_map(|step| match step.blend {
            Blend::Bawp { reference, .. } => u32::try_from(reference).ok(),
            _ => None,
        });
        let waited = references.fetch(used.fold(0, |all, i| all | 1 << i), &reference)?;
        times.references += waited;
        reference_table.write(0, &Reference::table(header, references));
        let batch = &predict_input.transforms;
        let (transforms, others) = rayon::join(
            || transform.prepare(batch),
            || {
                filters.prepare(&filter_input)?;
                predict.prepare(&frame, &predict_input, &layouts)
            },
        );
        transforms.and(others)?;
        let count = layouts.iter().map(|plane| plane.len).sum();
        let residuals = Buffer::reserve(residuals, context, count, MemoryUse::Device)?.raw;
        times.prepare += start.elapsed() - waited;
        times.levels = predict.level_count();

        let mut result = 0;
        let queue = queue.unwrap_or_else(|| context.choose_queue(references.ready()));
        let ready = submission.submit(queue, references.ready(), |commands| {
            if passes == 0 {
                context.write_timestamp(commands, 0);
            }
            if !ended {
                context.write_timestamp(commands, 1);
            }
            transform.record(commands, batch, seq.bit_depth.into(), residuals);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 2);
            predict.record(commands, samples, residuals, reference_table.raw);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 3);
            result = filters.record(commands, header, last, 4);
        })?;
        pending.submitted = Instant::now();

        let picture = Arc::new(Picture {
            context: context.clone(),
            samples: filters.take(result),
            layouts,
            ready,
            width: header.width,
            height: header.height,
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
        });
        pictures.push(picture.clone());
        Ok(DecodedFrame { picture })
    }

    /// The times of the pending frame until its submission.
    pub fn times(&self) -> Option<&FrameTimes> {
        self.pending.as_ref().map(|pending| &pending.times)
    }

    /// Waits until the refined motion vectors of the pending frame are stored. The next
    /// frame uses the same memory.
    fn finish_motion(&self) {
        if let Some(Pending { frame, .. }) = &self.pending {
            frame.wait_for_motion();
        }
    }

    /// Waits for the pending frame. Returns its times.
    pub fn finish(&mut self) -> Result<Option<FrameTimes>> {
        self.submission.wait()?;
        self.finish_motion();
        let Some(pending) = self.pending.take() else { return Ok(None) };
        let mut times = pending.times;
        times.save += *pending.saved.lock().unwrap_or_else(|e| e.into_inner());
        self.references = UsedReferences::default();
        times.submit = pending.submitted.elapsed();
        times.gpu = self.submission.timestamp_deltas()?;
        Ok(Some(times))
    }
}

/// Threads that run each [`SaveTask`] as soon as the device allows it.
pub(crate) struct Savers {
    /// `None` when dropped
    tasks: Option<Sender<SaveTask>>,
    threads: Vec<JoinHandle<()>>,
}

impl Savers {
    pub fn new(count: usize) -> Result<Self> {
        let (sender, tasks) = channel::<SaveTask>();
        let tasks = Arc::new(Mutex::new(tasks));
        let mut new = Self { tasks: Some(sender), threads: Vec::new() };
        for _ in 0..count {
            let tasks = tasks.clone();
            let save = move || loop {
                let next = tasks.lock().unwrap_or_else(|e| e.into_inner()).recv();
                let Ok(task) = next else { return };
                task.run();
            };
            let thread = std::thread::Builder::new().name("av2 motion".into()).spawn(save);
            new.threads.push(thread.map_err(Error::Thread)?);
        }
        Ok(new)
    }

    pub fn sender(&self) -> &Sender<SaveTask> {
        self.tasks.as_ref().expect("only drop() removes it")
    }
}

impl Drop for Savers {
    /// The threads end when there are no more senders.
    fn drop(&mut self) {
        self.tasks = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Reconstructs and filters frames in stream order.
pub struct FramePass {
    slots: Vec<Slot>,
    next: usize,
    times: FrameTimes,
    savers: Savers,
}

impl FramePass {
    /// `frames` is the number of frames that the device can work on before
    /// [`FramePass::start`] waits.
    pub fn new(context: &Arc<Context>, frames: usize) -> Result<Self> {
        let slots = (0..frames.max(1)).map(|_| Slot::new(context)).collect::<Result<_>>()?;
        Ok(Self { slots, next: 0, times: FrameTimes::default(), savers: Savers::new(1)? })
    }

    /// The times of the last frame that is complete.
    pub fn times(&self) -> FrameTimes {
        self.times
    }

    /// Lets the device decode a frame up to and including the stage `last`. `refs` are
    /// the reference frames in the order of `ref_frame_idx`, which this object must have
    /// returned.
    ///
    /// The device may still work on the picture. Other frames and [`Picture::read`] wait for
    /// it.
    pub fn start(
        &mut self,
        frame: &Arc<CodedFrame>,
        refs: &[Option<DecodedFrame>],
        last: Stage,
    ) -> Result<DecodedFrame> {
        let mut frame = PreparedFrame::new(frame.clone());
        let start = Instant::now();
        let index = self.next;
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        if let Some(times) = slot.finish()? {
            self.times = times;
        }
        frame.times.wait += start.elapsed();
        let reference = |i: usize| {
            let decoded = refs.get(i).and_then(Option::as_ref).ok_or(MISSING_REFERENCE)?;
            Ok(decoded.picture.clone())
        };
        slot.start(frame, reference, last, Submissions::Frame, self.savers.sender())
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
