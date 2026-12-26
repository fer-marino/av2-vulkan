//! Decoding of whole frames.
use crate::{
    context::{barrier, Point, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::{FilterInput, FilterPass, SubPuRows},
    inter::{InterInput, InterPass, Reference, RefinedMotion, UsedReferences},
    predict::{PredictBuilder, PredictInput, PredictPass, PreparedBlocks},
    trace::Trace,
    transform::{TransformBatch, TransformPass},
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::{
    ChromaFormat, CodedFrame, Grid, MotionDeriver, UnrefinedMotion, REFS_PER_FRAME, SLICE_ROWS,
};
use av2_decoder::{
    plan::{Blend, BlendStep, InterPlan, Part},
    recon::Reconstruction,
    Stage, SubPu,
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
    /// For a frame without motion vectors
    Complete(PredictInput),
    /// For any other
    Started(Box<PredictBuilder>),
}

impl PreparedFrame {
    pub fn new(context: &Context, frame: Arc<CodedFrame>) -> Self {
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        let blocks = PreparedBlocks::new(&frame, &layouts);
        let mut filters = FilterInput::new(&frame, &layouts);
        let (builder, transforms) = PredictBuilder::new(&frame, blocks, &layouts);
        let predict = if header.inter.is_none() && header.intrabc.is_none() {
            let sub_pus = SubPuRows { first: 0, grids: None };
            filters.add_rows(&frame, 0..header.mi_rows as usize, sub_pus);
            let can_wait = context.runs_all_workgroups;
            PreparedPredict::Complete(builder.finish(&frame, Vec::new(), &layouts, can_wait))
        } else {
            PreparedPredict::Started(builder.into())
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

/// Inter prediction of a part of a frame.
struct InterTask {
    input: InterInput,
    /// Those that this part refines
    saves: Vec<Save>,
    /// Whether this is everything that is left.
    is_last: bool,
}

/// The input for the other shaders that a slice of a frame adds.
struct SliceTask {
    slice: usize,
    blends: Vec<BlendStep>,
    /// All blocks before this one are in this slice or an earlier one.
    end: usize,
    /// The parts of blocks in the rows of the slice and [`SubPuRows::BEFORE`]
    sub_pus: Option<[Grid<SubPu>; 2]>,
}

/// Prepares the input for the shaders after the inter prediction.
struct Preparer<'a> {
    frame: &'a CodedFrame,
    layouts: &'a [PlaneLayout],
    predict: PredictBuilder,
    filters: FilterInput,
}

impl Preparer<'_> {
    fn run(mut self, tasks: Receiver<SliceTask>) -> Self {
        for SliceTask { slice, blends, end, sub_pus } in tasks {
            let start = slice * SLICE_ROWS;
            let first = start.saturating_sub(SubPuRows::BEFORE);
            let sub_pus = SubPuRows { first, grids: sub_pus.as_ref() };
            let rows = start..(start + SLICE_ROWS).min(self.frame.header.mi_rows as usize);
            self.filters.add_rows(self.frame, rows, sub_pus);
            self.predict.add(self.frame, blends, end, self.layouts);
        }
        self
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
    fn run(mut self, tasks: Receiver<InterTask>) -> Result<Self> {
        while let Ok(first) = tasks.recv() {
            self.references.fetch(first.input.used, self.reference)?;
            // More parts may have arrived while this waited. One submission is faster.
            let (last, parts): (Vec<_>, _) =
                std::iter::once(first).chain(tasks.try_iter()).partition(|task| task.is_last);
            self.submit(parts, false)?;
            self.submit(last, true)?;
        }
        Ok(self)
    }

    fn submit(&mut self, tasks: Vec<InterTask>, is_last: bool) -> Result<()> {
        let (context, frame, samples) = (self.context, self.frame, self.samples);
        let first = self.passes;
        for InterTask { input, .. } in tasks.iter().filter(|task| !task.input.is_empty()) {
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
        for Save { slice, motion, derived } in tasks.into_iter().flat_map(|task| task.saves) {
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
            predict: input,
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
        transform.prepare(&transforms)?;
        times.prepare += start.elapsed();

        // Another thread hands the inter prediction to the device, because it has to wait for
        // the references. The rest does not need them. A third thread prepares the input of
        // the later steps while this one derives the next motion vectors.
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
        std::thread::scope(|scope| {
            let submitter = scope.spawn(|| submitter.run(tasks));
            let (slices, slice_tasks) = channel();
            let (complete, preparer) = match input {
                PreparedPredict::Complete(input) => (Some((input, filter_input)), None),
                PreparedPredict::Started(predict) => {
                    let (frame, layouts) = (&*frame, &*layouts);
                    let predict = *predict;
                    let preparer = Preparer { frame, layouts, predict, filters: filter_input };
                    (None, Some(scope.spawn(|| preparer.run(slice_tasks))))
                }
            };
            let mut deriver = MotionDeriver::new(&frame);
            let mut plan = InterPlan::default();
            // Unless the thread has stopped after an error, which it returns at the end.
            let submit = |parts: &[Part], plan: &InterPlan, saves, is_last| {
                let input = InterInput::new(seq, header, parts, &plan.warps);
                let _ = sender.send(InterTask { input, saves, is_last });
            };
            let mut saves = Vec::new();
            // The number of slices that the third thread prepares
            let mut prepared = 0;
            // A bit for each reference that the steps after the inter prediction use
            let mut used = 0;
            for slice in 0.. {
                if deriver.is_complete() {
                    break;
                }
                let start = Instant::now();
                let waited = frame.derive_slice(&mut deriver)?;
                times.wait += waited;
                let derived = Instant::now();
                times.motion += derived - start - waited;
                let motion = UnrefinedMotion::new(&frame, deriver.motion(), slice);
                if motion.is_complete() {
                    frame.share_motion(slice, Some(motion.finish(&frame, |_| [[0; 2]; 2])));
                } else {
                    saves.push(Save { slice, motion, derived });
                }
                times.save += derived.elapsed();
                let start = Instant::now();
                let known = plan.blends.len();
                plan.add_slice(&frame, deriver.motion(), slice);
                for step in &plan.blends[known..] {
                    if let Blend::Bawp { reference, .. } = step.blend {
                        used |= u32::try_from(reference).map_or(0, |i| 1 << i);
                    }
                }
                if submissions == Submissions::Slices && !plan.refined.is_empty() {
                    submit(&plan.refined, &plan, std::mem::take(&mut saves), false);
                    plan.refined.clear();
                }
                let end = deriver.motion().first_block_from(slice + 1);
                if let Some(end) = end {
                    let first = (slice * SLICE_ROWS).saturating_sub(SubPuRows::BEFORE);
                    let rows = first..(slice + 1) * SLICE_ROWS;
                    let copy = |grids: &[Grid<SubPu>; 2]| {
                        grids.each_ref().map(|grid| grid.rows(rows.clone()))
                    };
                    let sub_pus = plan.sub_pus.as_ref().map(copy);
                    let blends = std::mem::take(&mut plan.blends);
                    let _ = slices.send(SliceTask { slice, blends, end, sub_pus });
                    prepared = slice + 1;
                }
                times.prepare += start.elapsed();
            }
            let start = Instant::now();
            plan.parts.append(&mut plan.refined);
            submit(&plan.parts, &plan, saves, true);
            drop(sender);

            drop(slices);

            if let Some((predict_input, filter_input)) = complete {
                predict.prepare(&frame, &predict_input, &layouts)?;
                filters.prepare(&filter_input)?;
            }
            if let Some(preparer) = preparer {
                let preparer = preparer.join().map_err(|_| Error::Stopped)?;
                let Preparer { predict: builder, filters: mut filter_input, .. } = preparer;
                let can_wait = context.runs_all_workgroups;
                let (predicted, filtered) = rayon::join(
                    || {
                        let input = builder.finish(&frame, plan.blends, &layouts, can_wait);
                        predict.prepare(&frame, &input, &layouts)
                    },
                    || {
                        let rows = prepared * SLICE_ROWS..header.mi_rows as usize;
                        let sub_pus = SubPuRows { first: 0, grids: plan.sub_pus.as_ref() };
                        filter_input.add_rows(&frame, rows, sub_pus);
                        filters.prepare(&filter_input)
                    },
                );
                predicted.and(filtered)?;
            }
            let count = layouts.iter().map(|plane| plane.len).sum();
            let residuals = Buffer::reserve(residuals, context, count, MemoryUse::Device)?.raw;
            times.prepare += start.elapsed();
            times.levels = predict.level_count();

            let start = Instant::now();
            let submitted = submitter.join().map_err(|_| Error::Stopped)??;
            let Submitter { references, submission, points, queue, .. } = submitted;
            references.fetch(used, &reference)?;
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
