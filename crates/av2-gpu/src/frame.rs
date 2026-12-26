//! Decoding of whole frames.
use crate::{
    context::{barrier, Point, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::{FilterInput, FilterPass},
    inter::{InterInput, InterPass, Reference, RefinedMotion, UsedReferences},
    predict::{PredictInput, PredictPass, PreparedBlocks},
    team::Team,
    trace::Trace,
    transform::{TransformBatch, TransformPass},
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::{
    BlockDeriver, ChromaFormat, CodedFrame, FrameMotion, MotionDeriver, UnrefinedMotion,
    REFS_PER_FRAME,
};
use av2_decoder::{
    plan::{self, InterPlan},
    recon::Reconstruction,
    Stage,
};
use av2_dsp::plane::Plane;
use std::{
    sync::{
        mpsc::{channel, Receiver, Sender},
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
    transforms: TransformBatch,
    predict: PreparedPredict,
    filters: FilterInput,
    times: FrameTimes,
}

enum PreparedPredict {
    /// Lacks at most what [`PredictPass::set_bawps`] adds.
    Ready(PredictInput),
    /// The vectors of intra block copy decide which blocks wait for each other.
    NeedsMotion(PreparedBlocks),
}

impl PreparedFrame {
    pub fn new(context: &Context, frame: Arc<CodedFrame>) -> Self {
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        let filters = FilterInput::new(&frame, &plan::sub_pus(&frame), &layouts);
        let (blocks, transforms) = PreparedBlocks::new(&frame, &layouts);
        let predict = if parsed.blocks.iter().any(|b| b.inter.intrabc.is_some()) {
            PreparedPredict::NeedsMotion(blocks)
        } else {
            let blends = plan::blends(&frame, &FrameMotion::default());
            let can_wait = context.runs_all_workgroups;
            PreparedPredict::Ready(PredictInput::new(&frame, blocks, &blends, &layouts, can_wait))
        };
        let times = FrameTimes { prepare: start.elapsed(), ..FrameTimes::default() };
        Self { frame, layouts, transforms, predict, filters, times }
    }
}

/// How the inter prediction reaches the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Submissions {
    /// The blocks with refined motion vectors come first, in a submission for each slice, so
    /// that the next frames get these early.
    Slices,
    /// All in one, for measurements.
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
    /// Where to add when the steps ended, and those so far
    trace: Option<(Arc<Trace>, [Instant; 2])>,
}

impl SaveTask {
    fn run(self) {
        let Self { context, frame, slice, motion, submission, refined, time, trace } = self;
        let positions = motion.positions();
        let first = positions.start;
        let complete = context.wait(submission);
        let start = Instant::now();
        let refined = complete.and_then(|()| refined.read(positions));
        let saved = refined.map(|refined| {
            motion.finish(&frame, |index| refined[index - first].map(|mv| mv.map(i32::from)))
        });
        *time.lock().unwrap_or_else(|e| e.into_inner()) += start.elapsed();
        // After an error of the device, submitting the next frame fails too.
        frame.share_motion(slice, saved.ok());
        if let Some((trace, [derived, submitted])) = trace {
            let steps = [derived, submitted, start, Instant::now()];
            trace.add_slice(frame.header.order_hint, slice, steps);
        }
    }
}

/// The motion vectors of a slice, for [`SaveTask`].
struct Save {
    slice: usize,
    motion: UnrefinedMotion,
    derived: Instant,
}

/// The inter prediction of a slice of a frame.
struct InterTask {
    /// The parts whose refined motion vectors later frames wait for, and what to do with these
    refined: (InterInput, Vec<Save>),
    /// All others. A slice without refined parts can still have something to save.
    rest: (InterInput, Vec<Save>),
}

/// At most this many threads derive the motion vectors of a frame. Only one at a time can
/// work on the blocks; the others do what comes before and after that for other slices.
const MOTION_THREADS: usize = 3;

/// Derives the motion vectors of a frame and plans the inter prediction.
struct MotionWorker<'d, 'a> {
    frame: &'a Arc<CodedFrame>,
    deriver: &'d MotionDeriver<'a>,
    submissions: Submissions,
    tasks: Sender<InterTask>,
    /// The slices that this thread handles
    slices: Vec<SliceTurn<'d, 'a>>,
}

/// Lets the blocks of the slices of a frame follow each other.
struct SliceTurn<'d, 'a> {
    slice: usize,
    /// Receives nothing after an error in an earlier slice.
    own: Receiver<BlockDeriver<'d, 'a>>,
    next: Sender<BlockDeriver<'d, 'a>>,
}

impl MotionWorker<'_, '_> {
    /// Returns the parts of the times that belong to this.
    fn run(self) -> Result<FrameTimes> {
        let Self { frame, deriver, submissions, tasks, slices } = self;
        let CodedFrame { sequence: seq, header, .. } = &**frame;
        let mut times = FrameTimes::default();
        for SliceTurn { slice, own, next } in slices {
            let start = Instant::now();
            let mut waited = frame.project_motion(deriver, slice);
            let mut blocks = None;
            deriver.prepare(slice, || {
                blocks = own.try_recv().ok();
                blocks.is_some()
            });
            let turn = Instant::now();
            let mut blocks = match blocks {
                Some(blocks) => blocks,
                None => own.recv().map_err(|_| Error::Stopped)?,
            };
            waited += turn.elapsed();
            blocks.derive(slice)?;
            // There is none after the last slice.
            let _ = next.send(blocks);
            let derived = Instant::now();
            times.wait += waited;
            times.motion += (derived - start).saturating_sub(waited);

            let motion = UnrefinedMotion::new(frame, deriver.motion(), slice);
            let mut saves = Vec::new();
            if motion.is_complete() {
                frame.share_motion(slice, Some(motion.finish(frame, |_| [[0; 2]; 2])));
            } else {
                saves.push(Save { slice, motion, derived });
            }
            times.save += derived.elapsed();

            let start = Instant::now();
            let mut plan = InterPlan::default();
            plan.add_slice(frame, deriver.motion(), slice);
            if submissions == Submissions::Frame {
                plan.parts.append(&mut plan.refined);
            }
            let input = |parts| InterInput::new(seq, header, parts, &plan.warps);
            let (refined, rest) = (input(&plan.refined), input(&plan.parts));
            let (early, late) = if refined.is_empty() { (vec![], saves) } else { (saves, vec![]) };
            // Unless the thread has stopped after an error, which it returns at the end.
            let _ = tasks.send(InterTask { refined: (refined, early), rest: (rest, late) });
            times.prepare += start.elapsed();
        }
        Ok(times)
    }
}

/// Hands the inter prediction of a frame to the device.
struct Submitter<'a, F> {
    context: &'a Arc<Context>,
    frame: &'a Arc<CodedFrame>,
    layouts: &'a [PlaneLayout],
    samples: vk::Buffer,
    refined: &'a RefinedMotion,
    saved: &'a Arc<Mutex<Duration>>,
    saver: &'a Sender<SaveTask>,
    trace: &'a Option<Arc<Trace>>,
    /// Waits for a reference frame.
    reference: &'a F,
    inter: &'a mut Vec<InterPass>,
    references: &'a mut UsedReferences,
    submission: &'a mut Submission,
    points: Vec<Point>,
    /// That of the last part, if there is one
    queue: Option<usize>,
    /// The number of passes in use
    passes: usize,
}

impl<F: Fn(usize) -> Result<Arc<Picture>>> Submitter<'_, F> {
    /// `slices` is the number of tasks, unless there is an error.
    fn run(mut self, tasks: Receiver<InterTask>, slices: usize) -> Result<Self> {
        let mut last = Vec::with_capacity(slices);
        while let Ok(first) = tasks.recv() {
            self.references.fetch(first.refined.0.used, self.reference)?;
            // More slices may have arrived while this waited. One submission is faster.
            let tasks = std::iter::once(first).chain(tasks.try_iter());
            let (refined, rest): (Vec<_>, Vec<_>) =
                tasks.map(|task| (task.refined, task.rest)).unzip();
            last.extend(rest);
            self.submit(refined, false)?;
        }
        if last.len() == slices {
            self.submit(last, true)?;
        }
        Ok(self)
    }

    fn submit(&mut self, parts: Vec<(InterInput, Vec<Save>)>, is_last: bool) -> Result<()> {
        let (context, frame, samples) = (self.context, self.frame, self.samples);
        let first = self.passes;
        for (input, _) in parts.iter().filter(|(input, _)| !input.is_empty()) {
            self.references.fetch(input.used, self.reference)?;
            let pass = inter_pass(context, self.inter, self.passes, self.refined)?;
            pass.prepare(&frame.sequence, &frame.header, input, self.references, self.layouts)?;
            self.passes += 1;
        }
        let mut point = Point::default();
        let passes = &self.inter[first..self.passes];
        if !passes.is_empty() {
            let queue = if is_last {
                context.choose_queue(self.references.ready())
            } else {
                Context::URGENT_QUEUE
            };
            let after = self.references.ready().chain(self.points.iter().copied());
            point = self.submission.submit(queue, after, |commands| {
                if first == 0 {
                    context.write_timestamp(commands, 0);
                }
                // They write different samples.
                passes.iter().for_each(|pass| pass.record(commands, samples));
                barrier(&context.device, commands, SHADER_ACCESS, HOST_READ);
                if is_last {
                    context.write_timestamp(commands, 1);
                }
            })?;
            self.points.push(point);
            self.queue = is_last.then_some(queue);
        }
        let submitted = Instant::now();
        for Save { slice, motion, derived } in parts.into_iter().flat_map(|(_, saves)| saves) {
            let task = SaveTask {
                context: context.clone(),
                frame: frame.clone(),
                slice,
                motion,
                submission: point,
                refined: self.refined.clone(),
                time: self.saved.clone(),
                trace: self.trace.clone().map(|trace| (trace, [derived, submitted])),
            };
            // If the thread has stopped, the end of the frame tells the others so.
            let _ = self.saver.send(task);
        }
        Ok(())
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
    team: Team,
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

/// The pass for a submission of a frame.
fn inter_pass<'a>(
    context: &Arc<Context>,
    passes: &'a mut Vec<InterPass>,
    index: usize,
    refined: &RefinedMotion,
) -> Result<&'a mut InterPass> {
    if index == passes.len() {
        passes.push(InterPass::new(context, refined.clone())?);
    }
    Ok(&mut passes[index])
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
            team: Team::default(),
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
        reference: impl Fn(usize) -> Result<Arc<Picture>> + Sync,
        last: Stage,
        submissions: Submissions,
        saver: &Sender<SaveTask>,
        trace: &Option<Arc<Trace>>,
    ) -> Result<DecodedFrame> {
        let coded = frame.frame.clone();
        let decoded = self.try_start(frame, reference, last, submissions, saver, trace);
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
        reference: impl Fn(usize) -> Result<Arc<Picture>> + Sync,
        last: Stage,
        submissions: Submissions,
        saver: &Sender<SaveTask>,
        trace: &Option<Arc<Trace>>,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        let PreparedFrame {
            frame,
            layouts,
            transforms,
            predict: predict_input,
            filters: filter_input,
            times,
        } = prepared;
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
            team,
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

        // Another thread hands the inter prediction to the device, because it has to wait for
        // the references. The rest does not need them. A third thread uploads the input of
        // the later steps while this one derives the motion vectors.
        let (sender, tasks) = channel();
        let saved = pending.saved.clone();
        let submitter = Submitter {
            context,
            frame: &frame,
            layouts: &layouts,
            samples,
            refined,
            saved: &saved,
            saver,
            trace,
            reference: &reference,
            inter,
            references,
            submission,
            points: Vec::new(),
            queue: None,
            passes: 0,
        };
        let deriver = MotionDeriver::new(&frame);
        let slices = deriver.motion().slice_count();
        let threads = if header.inter.is_some() { MOTION_THREADS.min(slices) } else { 1 };
        let mut workers: Vec<_> = (0..threads)
            .map(|_| MotionWorker {
                frame: &frame,
                deriver: &deriver,
                submissions,
                tasks: sender.clone(),
                slices: Vec::new(),
            })
            .collect();
        drop(sender);
        let (first, mut own) = channel();
        let _ = first.send(BlockDeriver::new(&deriver));
        for slice in 0..slices {
            let (next, after) = channel();
            let turn = SliceTurn { slice, own: std::mem::replace(&mut own, after), next };
            workers[slice % threads].slices.push(turn);
        }
        team.scope(|scope| {
            let submitter = scope.spawn(move || submitter.run(tasks, slices))?;
            let (own_frame, own_layouts, own_transforms) = (&*frame, &*layouts, &transforms);
            let uploads = scope.spawn(move || {
                transform.prepare(own_transforms)?;
                filters.prepare(&filter_input)?;
                let blocks = match predict_input {
                    PreparedPredict::Ready(input) => {
                        predict.prepare(own_frame, &input, own_layouts)?;
                        None
                    }
                    PreparedPredict::NeedsMotion(blocks) => Some(blocks),
                };
                Ok::<_, Error>((transform, filters, predict, blocks))
            })?;
            let first = workers.remove(0);
            let others: Vec<_> = workers
                .into_iter()
                .map(|worker| scope.spawn(|| worker.run()))
                .collect::<Result<_>>()?;
            let results =
                std::iter::once(first.run()).chain(others.into_iter().map(|worker| worker.join()?));
            // The error of the slice that failed first is the reason for those of the others.
            let mut stopped = false;
            for result in results {
                match result {
                    Err(Error::Stopped) => stopped = true,
                    result => {
                        let part = result?;
                        times.wait += part.wait;
                        times.motion += part.motion;
                        times.save += part.save;
                        times.prepare += part.prepare;
                    }
                }
            }
            if stopped {
                return Err(Error::Stopped);
            }
            let start = Instant::now();
            let uploads = uploads.join()??;
            let (transform, filters, predict, blocks) = uploads;
            if let Some(blocks) = blocks {
                let blends = plan::blends(&frame, deriver.motion());
                let can_wait = context.runs_all_workgroups;
                let input = PredictInput::new(&frame, blocks, &blends, &layouts, can_wait);
                predict.prepare(&frame, &input, &layouts)?;
            } else if predict.needs_bawps() {
                predict.set_bawps(&plan::blends(&frame, deriver.motion()));
            }
            let count = layouts.iter().map(|plane| plane.len).sum();
            let residuals = Buffer::reserve(residuals, context, count, MemoryUse::Device)?.raw;
            times.prepare += start.elapsed();
            times.levels = predict.level_count();

            let start = Instant::now();
            let submitted = submitter.join()??;
            let Submitter { references, submission, points, queue, .. } = submitted;
            references.fetch(predict.used_references(), &reference)?;
            times.references += start.elapsed();
            reference_table.write(0, &Reference::table(header, references));

            let mut result = 0;
            let has_inter = !points.is_empty();
            let has_rest = queue.is_some();
            let queue = queue.unwrap_or_else(|| context.choose_queue(references.ready()));
            let after = references.ready().chain(points);
            let ready = submission.submit(queue, after, |commands| {
                if !has_inter {
                    context.write_timestamp(commands, 0);
                }
                if !has_rest {
                    context.write_timestamp(commands, 1);
                }
                // The device may have waited for this submission.
                context.write_timestamp(commands, 2);
                transform.record(commands, &transforms, seq.bit_depth.into(), residuals);
                barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
                context.write_timestamp(commands, 3);
                predict.record(commands, samples, residuals, reference_table.raw);
                barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
                context.write_timestamp(commands, 4);
                result = filters.record(commands, header, last, 5);
            })?;
            pending.submitted = Instant::now();

            let picture = Arc::new(Picture {
                context: context.clone(),
                samples: filters.take(result),
                layouts: layouts.clone(),
                ready,
                width: header.width,
                height: header.height,
                bit_depth: seq.bit_depth,
                chroma_format: seq.chroma_format,
            });
            pictures.push(picture.clone());
            Ok(DecodedFrame { picture })
        })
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
        // Without the time between the submissions for inter prediction and for the rest
        let deltas = self.submission.timestamp_deltas()?;
        times.gpu = deltas.map(|[inter, _, rest @ ..]: [_; 8]| {
            let [transform, intra, deblock, cdef, ccso, restoration] = rest;
            [inter, transform, intra, deblock, cdef, ccso, restoration]
        });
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
        let context = self.slots[self.next].context.clone();
        let mut frame = PreparedFrame::new(&context, frame.clone());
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
        slot.start(frame, reference, last, Submissions::Frame, self.savers.sender(), &None)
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
