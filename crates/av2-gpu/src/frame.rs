//! Decoding of whole frames.
use crate::{
    bands::{Bands, Progress},
    context::{barrier, Point, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::{final_rows, result_index, FilterInput, FilterPass},
    inter::{InterInput, InterPass, NeededRows, Reference, RefinedMotion, UsedReferences},
    predict::{PredictInput, PredictPass, PreparedBlocks, SharedBuffers},
    probe,
    team::{Handle, Team},
    trace::Trace,
    transform::{TransformBatch, TransformPass},
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{
    derive_copies, BlockDeriver, ChromaFormat, CodedFrame, FrameIds, FrameMotion, MotionDeriver,
    UnrefinedMotion, REFS_PER_FRAME,
};
use av2_decoder::{
    plan::{self, BlendStep, InterPlan},
    recon::Reconstruction,
    Stage,
};
use av2_dsp::plane::Plane;
use std::{
    collections::BTreeMap,
    ops::Range,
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
    pub(crate) progress: Progress,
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
        let progress = Progress::complete(ready);
        Self { context: context.clone(), samples, layouts: layouts.clone(), progress, ..*self }
    }

    /// Copies the samples to the host.
    pub fn read(&self) -> Result<Vec<Plane>> {
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let copy = Buffer::<u16>::new(&self.context, count, MemoryUse::Readback)?;
        let context = &self.context;
        context.run::<0>(Some(self.progress.end()?), |commands| {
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
    submissions: Submissions,
    bands: Bands,
    layouts: Vec<PlaneLayout>,
    transforms: TransformBatch,
    /// Lacks at most what [`PredictPass::set_bawps`] adds.
    predict: PredictInput,
    filters: FilterInput,
    times: FrameTimes,
}

impl PreparedFrame {
    pub fn new(context: &Context, frame: Arc<CodedFrame>, submissions: Submissions) -> Self {
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        let has_copies = parsed.blocks.iter().any(|b| b.inter.intrabc.is_some());
        // The vectors of intra block copy decide which blocks wait for each other. An error comes
        // up again when the frame starts.
        let motion = match has_copies {
            false => FrameMotion::default(),
            true => derive_copies(&frame).unwrap_or_default(),
        };
        let bands = match submissions {
            Submissions::Split => Bands::of(&frame, &motion),
            Submissions::Frame => Bands::whole(&frame),
        };
        let filters = FilterInput::new(&frame, &layouts);
        let (blocks, transforms) = PreparedBlocks::new(&frame, &layouts, bands);
        let blends = |band| band_blends(&frame, &motion, bands, band);
        let can_wait = context.runs_all_workgroups;
        let pool = &context.writers;
        let predict = PredictInput::new(&frame, blocks, bands, blends, &layouts, can_wait, pool);
        let times = FrameTimes { prepare: start.elapsed(), ..FrameTimes::default() };
        Self { frame, submissions, bands, layouts, transforms, predict, filters, times }
    }

    /// Uploads the largest part of the input. [`Slot::replace_transform`] takes the pass.
    pub fn upload(&self, transform: &mut TransformPass) -> Result<()> {
        transform.prepare(&self.transforms, &self.frame.parsed.coefs)
    }
}

/// The steps of the inter blocks in a band.
fn band_blends(
    frame: &CodedFrame,
    motion: &FrameMotion,
    bands: Bands,
    band: usize,
) -> Vec<BlendStep> {
    let blocks = frame.parsed.blocks.iter().enumerate();
    let own = blocks.filter(|(_, block)| bands.at(block.mi_row.into()) == band);
    plan::blends(frame, motion, own.map(|(index, _)| index))
}

/// How a frame reaches the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Submissions {
    /// In bands, so that later frames can start as soon as the rows that they need are
    /// complete. The blocks with refined motion vectors come first, in a submission for each
    /// slice, so that the next frames get these early.
    Split,
    /// All in one, for measurements.
    Frame,
}

/// Stores the motion vectors of a slice for later frames when the device has refined them.
pub(crate) struct SaveTask {
    context: Arc<Context>,
    frame: Arc<CodedFrame>,
    slice: usize,
    motion: Receiver<UnrefinedMotion>,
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
        let complete = context.wait(submission);
        let start = Instant::now();
        let saved = complete.and_then(|()| {
            let motion = motion.recv().map_err(|_| Error::Stopped)?;
            let positions = motion.positions();
            let first = positions.start;
            let refined = refined.read(positions)?;
            Ok(motion.finish(&frame, |index| refined[index - first].map(|mv| mv.map(i32::from))))
        });
        *time.lock().unwrap_or_else(|e| e.into_inner()) += start.elapsed();
        // After an error of the device, submitting the next frame fails too.
        frame.share_motion(slice, saved.ok());
        let (id, points) = (FrameIds::from(&frame).own, probe::points(&[submission]));
        probe::log(format_args!(
            "M {id} {slice} {:.3} {points} {:.3}",
            probe::now(),
            probe::ms(start)
        ));
        if let Some((trace, [derived, submitted])) = trace {
            let steps = [derived, submitted, start, Instant::now()];
            trace.add_slice(frame.header.order_hint, slice, steps);
        }
    }
}

/// The motion vectors of a slice, for [`SaveTask`].
struct Save {
    slice: usize,
    /// The thread that derived them sends this at the latest while the device refines them.
    motion: Receiver<UnrefinedMotion>,
    derived: Instant,
}

/// The inter prediction of a slice of a frame.
struct InterTask {
    slice: usize,
    kind: TaskKind,
    part: InterPart,
}

enum TaskKind {
    /// The parts whose refined motion vectors later frames wait for. This task comes first, if
    /// there are any.
    Refined,
    /// All others. A slice without refined parts can still have something to save.
    Rest,
}

/// At most this many threads derive the motion vectors of a frame. Only one at a time can
/// work on the blocks; the others do what comes before and after that for other slices.
const MOTION_THREADS: usize = 3;

/// The number of threads that compute trajectories ahead of the one that works on the blocks
/// of a slice. Later frames wait for that one.
const TRAJECTORY_THREADS: usize = 2;

/// Derives the motion vectors of a frame and plans the inter prediction.
struct MotionWorker<'d, 'a> {
    frame: &'a Arc<CodedFrame>,
    deriver: &'d MotionDeriver<'a>,
    submissions: Submissions,
    tasks: Sender<InterTask>,
    /// Receive each slice as soon as its motion field is known.
    helpers: Vec<Sender<usize>>,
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
        let Self { frame, deriver, submissions, tasks, helpers, slices } = self;
        let CodedFrame { sequence: seq, header, .. } = &**frame;
        let mut times = FrameTimes::default();
        let mut plan = InterPlan::default();
        for SliceTurn { slice, own, next } in slices {
            let start = Instant::now();
            let mut waited = frame.project_motion(deriver, slice);
            for helper in &helpers {
                // Without this help, the trajectories are computed later.
                let _ = helper.send(slice);
            }
            let (projected, motion_wait) = (probe::now(), waited);
            let mut blocks = None;
            deriver.prepare(slice, (0, helpers.len() + 1), || {
                blocks = own.try_recv().ok();
                blocks.is_some()
            });
            let turn = Instant::now();
            let mut blocks = match blocks {
                Some(blocks) => blocks,
                None => own.recv().map_err(|_| Error::Stopped)?,
            };
            let turn_wait = turn.elapsed();
            waited += turn_wait;
            blocks.derive(slice)?;
            // There is none after the last slice.
            let _ = next.send(blocks);
            let derived = Instant::now();
            if probe::is_on() {
                let ids = FrameIds::from(frame);
                let refs: Vec<_> = ids.refs.iter().flatten().map(u64::to_string).collect();
                probe::log(format_args!(
                    "D {} {slice} {:.3} {projected:.3} {:.3} {:.3} {:.3} -{}",
                    ids.own,
                    probe::ms(start),
                    probe::ms(turn) + turn_wait.as_secs_f64() * 1e3,
                    probe::ms(derived),
                    motion_wait.as_secs_f64() * 1e3,
                    refs.join(",")
                ));
            }
            times.wait += waited;
            times.motion += (derived - start).saturating_sub(waited);

            // What later frames wait for goes to the device before everything else.
            let send = |kind, planned: &[_], warps: &[_], save: Option<Save>| {
                let input = InterInput::new(seq, header, planned, warps);
                let part = (input, save.into_iter().collect());
                // Unless the thread has stopped after an error, which it returns at the end.
                let _ = tasks.send(InterTask { slice, kind, part });
            };
            let (sender, receiver) = channel();
            let mut save = Some(Save { slice, motion: receiver, derived });
            plan.clear();
            plan.add_refined(frame, deriver.motion(), slice);
            if submissions == Submissions::Split && !plan.refined.is_empty() {
                send(TaskKind::Refined, &plan.refined, &plan.warps, save.take());
                plan.clear();
                probe::log(format_args!(
                    "P {} {slice} {:.3}",
                    FrameIds::from(frame).own,
                    probe::now()
                ));
            }
            let planned = Instant::now();
            times.prepare += planned - derived;

            let motion = UnrefinedMotion::new(frame, deriver.motion(), slice);
            if save.is_some() && motion.is_complete() {
                frame.share_motion(slice, Some(motion.finish(frame, |_| [[0; 2]; 2])));
                probe::log(format_args!(
                    "M {} {slice} {:.3} -",
                    FrameIds::from(frame).own,
                    probe::now()
                ));
                save = None;
            } else {
                let _ = sender.send(motion);
            }
            times.save += planned.elapsed();

            let start = Instant::now();
            plan.add_rest(frame, deriver.motion(), slice);
            plan.parts.append(&mut plan.refined);
            send(TaskKind::Rest, &plan.parts, &plan.warps, save);
            probe::log(format_args!("Q {} {slice} {:.3}", FrameIds::from(frame).own, probe::now()));
            times.prepare += start.elapsed();
        }
        Ok(times)
    }
}

/// The passes after the inter prediction when their input is uploaded.
struct UploadedPasses<'a> {
    transform: &'a TransformPass,
    predict: &'a mut PredictPass,
    filters: &'a FilterPass,
}

type InterPart = (InterInput, Vec<Save>);

/// Hands a frame to the device.
struct Submitter<'a, 'd> {
    context: &'a Arc<Context>,
    frame: &'a Arc<CodedFrame>,
    bands: Bands,
    layouts: &'a [PlaneLayout],
    transforms: &'a TransformBatch,
    last: Stage,
    shared: SharedBuffers,
    deriver: &'a MotionDeriver<'d>,
    refined: &'a RefinedMotion,
    saved: &'a Arc<Mutex<Duration>>,
    saver: &'a Sender<SaveTask>,
    trace: &'a Option<Arc<Trace>>,
    inter: &'a mut Vec<InterPass>,
    references: &'a UsedReferences,
    picture: &'a Picture,
    submission: &'a mut Submission,
    /// The ends of the submissions for refined motion vectors
    points: Vec<Point>,
    /// That of the bands
    queue: Option<usize>,
    /// The number of inter passes in use
    passes: usize,
    /// Waiting for the references
    waited: Duration,
}

impl Submitter<'_, '_> {
    /// Returns how long this waited for references, and the most levels of a band.
    fn run(
        mut self,
        tasks: Receiver<InterTask>,
        uploads: Handle<Result<UploadedPasses>>,
    ) -> Result<(Duration, usize)> {
        let mut uploads = Some(uploads);
        let mut passes = None;
        // What is left of each slice
        let mut refined: BTreeMap<usize, InterPart> = BTreeMap::new();
        let mut rest: BTreeMap<usize, InterPart> = BTreeMap::new();
        let mut band = 0;
        while band < self.bands.count() {
            let slices = self.bands.slices(band);
            let is_known = slices.clone().all(|slice| rest.contains_key(&slice));
            let mut new: Vec<_> = tasks.try_iter().collect();
            if new.is_empty() && refined.is_empty() && !is_known {
                // The channel ends early after an error, which the other threads return.
                new.push(tasks.recv().map_err(|_| Error::Stopped)?);
            }
            if !new.is_empty() {
                for task in new {
                    let parts = match task.kind {
                        TaskKind::Refined => &mut refined,
                        TaskKind::Rest => &mut rest,
                    };
                    parts.insert(task.slice, task.part);
                }
                continue;
            }

            // Later frames wait for the refined motion vectors. One submission for several
            // slices is faster.
            let is_ready = |_: &usize, (input, _): &mut InterPart| {
                self.references.are_submitted(&input.needed)
            };
            let ready: Vec<_> = refined.extract_if(.., is_ready).map(|(_, part)| part).collect();
            if !ready.is_empty() {
                self.submit_refined(ready)?;
                continue;
            }
            if let Some((_, (input, _))) = refined.first_key_value() {
                if !is_known || refined.keys().any(|slice| slices.contains(slice)) {
                    let start = Instant::now();
                    self.references.wait(&input.needed)?;
                    self.waited += start.elapsed();
                    continue;
                }
            }
            if let Some(uploads) = uploads.take() {
                passes = Some(uploads.join()??);
            }
            let passes = passes.as_mut().ok_or(Error::Stopped)?;
            let parts = slices.filter_map(|slice| rest.remove(&slice)).collect();
            self.submit_band(band, passes, parts)?;
            band += 1;
        }
        Ok((self.waited, passes.map_or(0, |passes| passes.predict.level_count())))
    }

    /// Uploads the input for some parts. Returns which passes predict them.
    fn prepare(&mut self, parts: &[InterPart]) -> Result<Range<usize>> {
        let first = self.passes;
        for (input, _) in parts.iter().filter(|(input, _)| !input.is_empty()) {
            if self.passes == self.inter.len() {
                self.inter.push(InterPass::new(self.context, self.refined.clone())?);
            }
            let pass = &mut self.inter[self.passes];
            let CodedFrame { sequence, header, .. } = &**self.frame;
            pass.prepare(sequence, header, input, self.references, self.layouts)?;
            self.passes += 1;
        }
        Ok(first..self.passes)
    }

    fn submit_refined(&mut self, parts: Vec<InterPart>) -> Result<()> {
        let begin = probe::now();
        let passes = self.prepare(&parts)?;
        let mut needed = NeededRows::default();
        parts.iter().for_each(|(input, _)| needed.merge(&input.needed));
        let after = self.references.wait(&needed)?;
        let (ready, waits) = (probe::now(), probe::points(&after));
        let (context, inter, samples) = (self.context, &self.inter[passes], self.shared[0]);
        let point = self.submission.submit(Context::URGENT_QUEUE, after, |commands| {
            // They write different samples.
            inter.iter().for_each(|pass| pass.record(commands, samples));
            barrier(&context.device, commands, SHADER_ACCESS, HOST_READ);
            probe::mark("refined");
        })?;
        self.points.push(point);
        self.log_submit("R", &parts, point, [begin, ready], &waits);
        self.save(parts, point);
        Ok(())
    }

    /// Submits all of a band but the parts in `submit_refined`.
    fn submit_band(
        &mut self,
        band: usize,
        passes: &mut UploadedPasses,
        parts: Vec<InterPart>,
    ) -> Result<()> {
        let begin = probe::now();
        let (context, frame, bands) = (self.context, self.frame, self.bands);
        let CodedFrame { sequence: seq, header, .. } = &**frame;
        let UploadedPasses { transform, predict, filters } = passes;
        let motion = self.deriver.motion();
        if header.inter.is_some() {
            predict.set_bawps(band, || band_blends(frame, motion, bands, band));
        }
        let mut needed = predict.needed_rows(band);
        parts.iter().for_each(|(input, _)| needed.merge(&input.needed));
        let inter = self.prepare(&parts)?;

        let start = Instant::now();
        let mut after = self.references.wait(&needed)?;
        self.waited += start.elapsed();
        let queue = *self.queue.get_or_insert_with(|| context.choose_queue(after.iter().copied()));
        after.extend(&self.points);
        let (ready, waits) = (probe::now(), probe::points(&after));
        let inter = &self.inter[inter];
        let (samples, transforms, last) = (self.shared[0], self.transforms, self.last);
        let is_whole = bands.count() == 1;
        let point = self.submission.submit(queue, after, |commands| {
            let write_timestamp = |index| {
                if is_whole {
                    context.write_timestamp(commands, index);
                }
            };
            let wait = |to| barrier(&context.device, commands, SHADER_ACCESS, to);
            write_timestamp(0);
            inter.iter().for_each(|pass| pass.record(commands, samples));
            if is_whole {
                wait(SHADER_ACCESS);
            }
            write_timestamp(1);
            probe::mark("inter");
            transform.record(commands, transforms, band, seq.bit_depth.into());
            wait(SHADER_ACCESS);
            probe::mark("transform");
            write_timestamp(2);
            predict.record(commands, band);
            wait(SHADER_ACCESS);
            probe::mark("predict");
            write_timestamp(3);
            filters.record(commands, header, last, (bands, band), is_whole.then_some(4));
            wait(HOST_READ);
        })?;
        self.picture.progress.push(point);
        self.log_submit(&format!("B{band}"), &parts, point, [begin, ready], &waits);
        self.save(parts, point);
        Ok(())
    }

    fn log_submit(
        &self,
        kind: &str,
        parts: &[InterPart],
        point: Point,
        times: [f64; 2],
        waits: &str,
    ) {
        let slices: Vec<_> = match kind.strip_prefix('B') {
            Some(band) => self.bands.slices(band.parse().unwrap()).map(|s| s.to_string()).collect(),
            None => {
                parts.iter().flat_map(|(_, saves)| saves).map(|s| s.slice.to_string()).collect()
            }
        };
        let (id, [begin, ready]) = (FrameIds::from(self.frame).own, times);
        probe::log(format_args!(
            "S {} {} {id} {kind} {begin:.3} {ready:.3} {:.3} {waits} -{} 0",
            point.queue,
            point.number,
            probe::now(),
            slices.join(",")
        ));
    }

    /// Lets other threads store motion vectors when the device has refined them.
    fn save(&self, parts: Vec<InterPart>, submission: Point) {
        let submitted = Instant::now();
        for Save { slice, motion, derived } in parts.into_iter().flat_map(|(_, saves)| saves) {
            let task = SaveTask {
                context: self.context.clone(),
                frame: self.frame.clone(),
                slice,
                motion,
                submission,
                refined: self.refined.clone(),
                time: self.saved.clone(),
                trace: self.trace.clone().map(|trace| (trace, [derived, submitted])),
            };
            // If the thread has stopped, the end of the frame tells the others so.
            let _ = self.saver.send(task);
        }
    }
}

/// What a slot still has to do for the last frame that it started.
struct Pending {
    frame: Arc<CodedFrame>,
    /// The time to store the refined motion vectors.
    saved: Arc<Mutex<Duration>>,
    submitted: Instant,
    /// Whether there are timestamps for the whole frame
    is_whole: bool,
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

    /// Sets the pass with the transform blocks of the next frame, and returns the last one. The
    /// slot must not have a pending frame.
    pub fn replace_transform(&mut self, transform: TransformPass) -> TransformPass {
        std::mem::replace(&mut self.transform, transform)
    }

    /// Submits a frame after [`Slot::replace_transform`]. `reference` waits until the slot of a reference, given by
    /// its index in `ref_frame_idx`, has started. `announce` gets the picture as soon as
    /// other frames can refer to it; if this fails later, the caller must tell its progress.
    /// Waits also for the submission of rows of the references and for motion vectors of
    /// earlier frames, so other threads must submit these frames in the meantime, unless they
    /// are complete. The slot must not have a pending frame.
    pub fn start(
        &mut self,
        frame: PreparedFrame,
        reference: impl Fn(usize) -> Option<Arc<Picture>>,
        announce: impl FnOnce(&Arc<Picture>),
        last: Stage,
        saver: &Sender<SaveTask>,
        trace: &Option<Arc<Trace>>,
    ) -> Result<DecodedFrame> {
        let coded = frame.frame.clone();
        let decoded = self.try_start(frame, reference, announce, last, saver, trace);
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
        reference: impl Fn(usize) -> Option<Arc<Picture>>,
        announce: impl FnOnce(&Arc<Picture>),
        last: Stage,
        saver: &Sender<SaveTask>,
        trace: &Option<Arc<Trace>>,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        let PreparedFrame {
            frame,
            submissions,
            bands,
            layouts,
            transforms,
            predict: input,
            filters: filter_input,
            times,
        } = prepared;
        let CodedFrame { sequence: seq, header, .. } = &*frame;
        probe::log(format_args!(
            "J {} {} {:.3} {}",
            FrameIds::from(&frame).own,
            header.order_hint,
            probe::now(),
            bands.count()
        ));
        let id = FrameIds::from(&frame).own;
        let step = |name: &str| probe::log(format_args!("T {id} {name} {:.3}", probe::now()));
        self.submission.reset()?;
        step("reset");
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
        let count = header.inter.as_ref().map_or(0, |inter| inter.num_refs());
        *references = UsedReferences(std::array::from_fn(|i| reference(i).filter(|_| i < count)));
        step("references");
        reference_table.write(0, &Reference::table(header, references));
        for picture in std::mem::take(pictures) {
            match Arc::try_unwrap(picture) {
                Ok(picture) => filters.recycle(picture.samples),
                Err(picture) => pictures.push(picture),
            }
        }
        filters.reserve(&frame, &layouts, MemoryUse::Device)?;
        step("samples");
        let samples = filters.input();
        let count = layouts.iter().map(|plane| plane.len).sum();
        let residuals = Buffer::reserve(residuals, context, count, MemoryUse::Device)?.raw;
        step("residuals");
        let shared = [samples, residuals, reference_table.raw];
        let rows = (0..bands.count()).map(|band| final_rows(header, last, bands, band));
        let picture = Arc::new(Picture {
            context: context.clone(),
            samples: filters.take(result_index(header, last)),
            layouts: layouts.clone(),
            progress: Progress::new(rows.collect()),
            width: header.width,
            height: header.height,
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
        });
        pictures.push(picture.clone());
        announce(&picture);
        let pending = pending.insert(Pending {
            frame: frame.clone(),
            saved: Arc::default(),
            submitted: Instant::now(),
            is_whole: bands.count() == 1,
            times,
        });
        let times = &mut pending.times;
        times.prepare += start.elapsed();

        // Another thread hands the work to the device, because it has to wait for the
        // references. A third thread uploads the input that does not need motion vectors.
        let (sender, tasks) = channel();
        let saved = pending.saved.clone();
        let deriver = MotionDeriver::new(&frame);
        let slices = deriver.motion().slice_count();
        let threads = if header.inter.is_some() { MOTION_THREADS.min(slices) } else { 1 };
        let submitter = Submitter {
            context,
            frame: &frame,
            bands,
            layouts: &layouts,
            transforms: &transforms,
            last,
            shared,
            deriver: &deriver,
            refined,
            saved: &saved,
            saver,
            trace,
            inter,
            references,
            picture: &picture,
            submission,
            points: Vec::new(),
            queue: None,
            passes: 0,
            waited: Duration::ZERO,
        };
        let helpers = if header.inter.is_some() { TRAJECTORY_THREADS } else { 0 };
        let (helpers, helped): (Vec<_>, Vec<_>) = (0..helpers).map(|_| channel()).unzip();
        let mut workers: Vec<_> = (0..threads)
            .map(|_| MotionWorker {
                frame: &frame,
                deriver: &deriver,
                submissions,
                tasks: sender.clone(),
                helpers: helpers.clone(),
                slices: Vec::new(),
            })
            .collect();
        drop((sender, helpers));
        let (first, mut own) = channel();
        let _ = first.send(BlockDeriver::new(&deriver));
        for slice in 0..slices {
            let (next, after) = channel();
            let turn = SliceTurn { slice, own: std::mem::replace(&mut own, after), next };
            workers[slice % threads].slices.push(turn);
        }
        team.scope(|scope| {
            let (own_frame, own_layouts) = (&*frame, &*layouts);
            let uploads = scope.spawn(move || {
                step("thread");
                transform.set_target(residuals);
                step("target");
                filters.prepare(own_frame, &filter_input)?;
                step("filters");
                predict.prepare(own_frame, &input, own_layouts, shared)?;
                probe::log(format_args!("U {} {:.3}", FrameIds::from(own_frame).own, probe::now()));
                Ok::<_, Error>(UploadedPasses { transform, predict, filters })
            })?;
            let submitter = scope.spawn(move || submitter.run(tasks, uploads))?;
            let deriver = &deriver;
            for (i, slices) in helped.into_iter().enumerate() {
                scope.spawn(move || {
                    for slice in slices {
                        deriver.prepare(slice, (i + 1, TRAJECTORY_THREADS + 1), || false);
                    }
                })?;
            }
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
            (times.references, times.levels) = submitter.join()??;
            Ok::<_, Error>(())
        })?;
        pending.submitted = Instant::now();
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
        if pending.is_whole {
            times.gpu = self.submission.timestamp_deltas()?;
        }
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
        let mut frame = PreparedFrame::new(&context, frame.clone(), Submissions::Frame);
        let start = Instant::now();
        let index = self.next;
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        if let Some(times) = slot.finish()? {
            self.times = times;
        }
        frame.times.wait += start.elapsed();
        frame.upload(&mut slot.transform)?;
        let reference = |i: usize| Some(refs.get(i)?.as_ref()?.picture.clone());
        let saver = self.savers.sender();
        slot.start(frame, reference, |_| (), last, saver, &None)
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
