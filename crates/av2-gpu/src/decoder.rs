use crate::{
    frame::{PreparedFrame, SaveTask, Savers, Slot, Submissions},
    trace::Trace,
    transform::TransformPass,
    Context, Error, FrameTimes, GrainPass, Picture, Result,
};
use av2_bitstream::{FrameTask, Obu, ObuHeader, StreamParser};
use av2_decoder::{FrameStore, ParsedPart, Shown, Stage};
use std::{
    collections::VecDeque,
    sync::{
        mpsc::{channel, sync_channel, Receiver, Sender, SyncSender},
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Frames that the device can work on at the same time.
const FRAMES_IN_FLIGHT: usize = 8;
/// OBUs that wait for the parser.
const QUEUE_LENGTH: usize = 4;
/// Most threads that decode frames. Each needs memory for one.
const MAX_FRAME_THREADS: usize = 48;
/// More threads, which look for key frames further ahead in the stream. These take much longer
/// than others, all later frames wait for them, and a thread keeps its frame until the device has it.
const KEY_FRAME_THREADS: usize = 4;
/// How many frames after those that have a thread are searched for key frames.
const FRAMES_SEARCHED: usize = 32;
/// Frames whose input is uploaded while they wait for their turn on the device.
const FRAMES_WAITING: usize = 4;
/// Threads that store refined motion vectors. Mostly they wait for the device.
const SAVE_THREADS: usize = 8;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The picture of a frame that another thread may still have to submit.
#[derive(Clone, Default)]
struct PendingPicture(Arc<PictureState>);

#[derive(Default)]
struct PictureState {
    /// `None` after an error
    picture: OnceLock<Option<Arc<Picture>>>,
    error: Mutex<Option<Error>>,
}

impl PendingPicture {
    /// Waits until the work on the frame has started.
    fn wait(&self) -> Option<&Arc<Picture>> {
        self.0.picture.wait().as_ref()
    }

    /// Like `wait`, but for the one who reports the error.
    fn result(&self) -> Result<Arc<Picture>> {
        let error = || lock(&self.0.error).take().unwrap_or(Error::Stopped);
        let picture = self.wait().ok_or_else(error)?;
        picture.progress.end().map_err(|_| error())?;
        Ok(picture.clone())
    }
}

/// A frame for one of the threads.
struct Job {
    /// The position in the stream
    number: u64,
    task: Option<FrameTask>,
    refs: Vec<Option<PendingPicture>>,
    picture: PendingPicture,
}

impl Drop for Job {
    fn drop(&mut self) {
        // The other threads must not wait for ever after an error. This has no effect after a
        // success.
        if let Some(picture) = self.picture.0.picture.get_or_init(|| None) {
            picture.progress.fail();
        }
    }
}

/// The jobs that no thread has yet, in the order of the stream.
#[derive(Default)]
struct JobQueue {
    /// The flag tells whether more can come.
    jobs: Mutex<(VecDeque<Job>, bool)>,
    changed: Condvar,
}

impl JobQueue {
    fn push(&self, job: Job) {
        lock(&self.jobs).0.push_back(job);
        // Not every thread takes every job.
        self.changed.notify_all();
    }

    /// Waits for the next job, or the next key frame. Returns `None` at the end.
    fn next(&self, only_key_frames: bool) -> Option<Job> {
        let is_right = |job: &Job| {
            !only_key_frames || job.task.as_ref().is_some_and(|task| task.is_key_frame())
        };
        let mut guard = lock(&self.jobs);
        loop {
            let (jobs, is_complete) = &mut *guard;
            if let Some(index) = jobs.iter().position(is_right) {
                return jobs.remove(index);
            }
            if *is_complete {
                return None;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Adds jobs to a queue, and tells it when there are no more.
struct JobSender(Arc<JobQueue>);

impl Drop for JobSender {
    fn drop(&mut self) {
        lock(&self.0.jobs).1 = true;
        self.0.changed.notify_all();
    }
}

/// How much time the frames spent with waiting, as the sum over all threads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Waits {
    pub frames: u32,
    /// For the motion vectors of earlier frames.
    pub motion: Duration,
    /// Until all references were submitted.
    pub references: Duration,
    /// Until the device was done with an older frame.
    pub device: Duration,
}

/// Things that jobs use in the order of the stream, because they wait for earlier frames while
/// they have one.
struct Line<T> {
    queue: Mutex<Queue<T>>,
    changed: Condvar,
}

struct Queue<T> {
    /// Those that no thread uses, the one with the oldest frame first.
    free: VecDeque<T>,
    /// The number of the job that gets the next one.
    next: u64,
}

impl<T> Line<T> {
    fn new(free: VecDeque<T>) -> Self {
        Self { queue: Mutex::new(Queue { free, next: 0 }), changed: Condvar::new() }
    }

    fn put(&self, item: T) {
        lock(&self.queue).free.push_back(item);
        self.changed.notify_all();
    }
}

/// The right of a job to take something from a line. A job that ends early passes.
struct Turn<'a, T> {
    line: &'a Line<T>,
    number: u64,
    is_over: bool,
}

impl<'a, T> Turn<'a, T> {
    fn new(line: &'a Line<T>, job: &Job) -> Self {
        Self { line, number: job.number, is_over: false }
    }

    fn wait(&self, needs_item: bool) -> MutexGuard<'a, Queue<T>> {
        let must_wait =
            |queue: &mut Queue<T>| queue.next != self.number || needs_item && queue.free.is_empty();
        let queue = self.line.changed.wait_while(lock(&self.line.queue), must_wait);
        queue.unwrap_or_else(|e| e.into_inner())
    }

    fn take(mut self) -> T {
        let mut queue = self.wait(true);
        self.is_over = true;
        queue.next += 1;
        let item = queue.free.pop_front().expect("there is one");
        drop(queue);
        self.line.changed.notify_all();
        item
    }
}

impl<T> Drop for Turn<'_, T> {
    fn drop(&mut self) {
        if !self.is_over {
            self.wait(false).next += 1;
            self.line.changed.notify_all();
        }
    }
}

/// What the threads that decode frames share.
struct Workshop {
    context: Arc<Context>,
    jobs: Arc<JobQueue>,
    /// For the input of frames that wait for a slot. There are more of these than slots.
    uploads: Line<TransformPass>,
    slots: Line<Slot>,
    times: Arc<Mutex<(FrameTimes, Waits)>>,
    trace: Option<Arc<Trace>>,
}

impl Workshop {
    fn run(&self, saver: &Sender<SaveTask>, only_key_frames: bool) {
        // The threads for all frames take them in order, see FrameTask::run().
        while let Some(mut job) = self.jobs.next(only_key_frames) {
            match self.decode(&mut job, saver) {
                Ok(()) => {}
                Err(error) => *lock(&job.picture.0.error) = Some(error),
            }
        }
    }

    fn decode(&self, job: &mut Job, saver: &Sender<SaveTask>) -> Result<()> {
        let upload_turn = Turn::new(&self.uploads, job);
        let slot_turn = Turn::new(&self.slots, job);
        let task = job.task.take().ok_or(Error::Stopped)?;
        let start = Instant::now();
        let frame = task.run()?;
        let symbols = Instant::now();
        let order = frame.header.order_hint;
        let frame = PreparedFrame::new(&self.context, frame.into(), Submissions::Split);
        let built = Instant::now();
        let mut transform = upload_turn.take();
        let turn = Instant::now();
        if let Err(error) = frame.upload(&mut transform) {
            self.uploads.put(transform);
            return Err(error);
        }
        let prepared = Instant::now();
        // Waits until the device is done with an old frame.
        let mut slot = slot_turn.take();
        let finished = slot.finish();
        self.uploads.put(slot.replace_transform(transform));
        let free = Instant::now();
        let times = [start, symbols, built, turn, prepared, free].map(crate::probe::ms);
        crate::probe::log(format_args!("K {} {order} {times:.3?}", job.number));
        let reference = |i: usize| job.refs.get(i)?.as_ref()?.wait().cloned();
        let announce = |picture: &Arc<Picture>| {
            let _ = job.picture.0.picture.set(Some(picture.clone()));
        };
        let last = Stage::Restoration;
        let decoded = match &finished {
            Ok(_) => slot.start(frame, reference, announce, last, saver, &self.trace),
            Err(_) => Err(Error::Stopped),
        };
        {
            let (times, waits) = &mut *lock(&self.times);
            let own = slot.times().copied().unwrap_or_default();
            waits.frames += 1;
            waits.motion += own.wait;
            waits.references += own.references;
            waits.device += free - prepared;
            if let Ok(Some(last)) = finished {
                *times = last;
            }
            if let Some(trace) = &self.trace {
                let steps = [start, symbols, prepared, free, Instant::now()];
                trace.add_frame(order, steps, [own.wait, own.references]);
            }
        }
        self.slots.put(slot);
        finished?;
        decoded.map(drop)
    }
}

/// Decodes a stream to pictures in output order. One thread parses the headers. Some more
/// decode one frame each, from its symbols to the submission to the device: a frame waits for
/// its references, but not for others that come earlier in the stream. Another thread
/// collects the pictures to show in order.
///
/// With `AV2_TRACE` set to a path, writes there at the end when each frame was decoded, and
/// each slice of refined motion vectors.
pub struct Decoder {
    /// `None` at the end of the stream.
    input: Option<SyncSender<(ObuHeader, Vec<u8>)>>,
    output: Receiver<Result<Vec<Arc<Picture>>>>,
    threads: Vec<JoinHandle<()>>,
    times: Arc<Mutex<(FrameTimes, Waits)>>,
}

/// The pictures that a part of the stream decodes, and those that it shows.
type OutputPart = (Vec<PendingPicture>, Vec<Shown<PendingPicture>>);

impl Decoder {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        // For measurements
        let setting = |name| std::env::var(name).ok().and_then(|value| value.parse().ok());
        let in_flight = setting("AV2_FRAMES").unwrap_or(FRAMES_IN_FLIGHT).max(1);
        let slots = (0..in_flight).map(|_| Slot::new(context)).collect::<Result<_>>()?;
        let waiting = setting("AV2_WAITING").unwrap_or(FRAMES_WAITING).max(1);
        let uploads = (0..waiting).map(|_| TransformPass::for_residuals(context));
        let uploads = uploads.collect::<Result<_>>()?;
        let mut grain_pass = GrainPass::new(context, in_flight)?;
        let (input, obus) = sync_channel::<(ObuHeader, Vec<u8>)>(QUEUE_LENGTH);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // Many of them wait for the symbols or motion vectors of earlier frames.
        let frame_threads = setting("AV2_FRAME_THREADS");
        let frame_threads = frame_threads.unwrap_or((4 * cores).min(MAX_FRAME_THREADS)).max(1);
        // This also limits how many frames wait for a thread.
        let frames = frame_threads + FRAMES_SEARCHED;
        let (parts, waiting) = sync_channel::<Result<OutputPart>>(frames);
        let (pictures, output) = channel();
        let jobs = Arc::<JobQueue>::default();
        let sender = JobSender(jobs.clone());
        let times = Arc::<Mutex<_>>::default();
        let workshop = Arc::new(Workshop {
            context: context.clone(),
            jobs,
            uploads: Line::new(uploads),
            slots: Line::new(slots),
            times: times.clone(),
            trace: Trace::new().map(Arc::new),
        });

        crate::probe::watch(&context);
        let parse = move || {
            let mut parser = StreamParser::default();
            let mut store = FrameStore::<PendingPicture>::default();
            let mut numbers = 0..;
            let mut read = |obu: Option<&Obu>| -> Result<OutputPart> {
                let part = ParsedPart::read(&mut parser, obu)?;
                let mut decoded = Vec::new();
                let shown = store.apply(part, |task: FrameTask, refs| {
                    let picture = PendingPicture::default();
                    decoded.push(picture.clone());
                    let (task, refs) = (Some(task), refs.to_vec());
                    let number = numbers.next().unwrap_or_default();
                    sender.0.push(Job { number, task, refs, picture: picture.clone() });
                    Ok::<_, Error>(picture)
                })?;
                Ok((decoded, shown))
            };
            for (header, payload) in obus {
                let part = read(Some(&Obu { header, payload: &payload }));
                if matches!(&part, Ok((decoded, shown)) if decoded.is_empty() && shown.is_empty()) {
                    continue;
                }
                if parts.send(part).is_err() {
                    return;
                }
            }
            // The other thread ends early only if nobody waits for its output.
            let _ = parts.send(read(None));
        };
        let collect = move || {
            let mut finish = |(picture, grain): Shown<PendingPicture>| {
                let picture = picture.result()?;
                match grain {
                    Some(grain) => grain_pass.start(&picture, &grain),
                    None => Ok(picture),
                }
            };
            for part in waiting {
                let shown = part.and_then(|(decoded, shown)| {
                    // Also reports errors of pictures that are never shown.
                    decoded.iter().try_for_each(|picture| picture.result().map(drop))?;
                    shown.into_iter().map(&mut finish).collect()
                });
                if pictures.send(shown).is_err() {
                    return;
                }
            }
        };
        let spawn = |name: &str, run: Box<dyn FnOnce() + Send>| {
            std::thread::Builder::new().name(name.into()).spawn(run).map_err(Error::Thread)
        };
        let mut threads =
            vec![spawn("av2 parser", Box::new(parse))?, spawn("av2 output", Box::new(collect))?];
        let savers = Arc::new(Savers::new(SAVE_THREADS)?);
        let key_frame_threads = setting("AV2_KEY_FRAME_THREADS").unwrap_or(KEY_FRAME_THREADS);
        for i in 0..frame_threads + key_frame_threads {
            let (workshop, savers) = (workshop.clone(), savers.clone());
            let decode = move || workshop.run(savers.sender(), i >= frame_threads);
            threads.push(spawn("av2 frames", Box::new(decode))?);
        }
        Ok(Self { input: Some(input), output, threads, times })
    }

    /// Takes one OBU. Returns the pictures that became ready to show, which can belong
    /// to earlier OBUs. The same holds for errors. The device may still work on the
    /// pictures, but [`Picture::read`] waits for it.
    ///
    /// Waits if the decoder is too far behind.
    pub fn decode(&mut self, obu: &Obu) -> Result<Vec<Arc<Picture>>> {
        let input = self.input.as_ref().expect("finish() was not called");
        if input.send((obu.header, obu.payload.to_vec())).is_err() {
            return Err(Error::Stopped);
        }
        let mut shown = Vec::new();
        for pictures in self.output.try_iter() {
            shown.extend(pictures?);
        }
        Ok(shown)
    }

    /// The remaining pictures at the end of the stream. Waits until the device is done.
    pub fn finish(mut self) -> Result<Vec<Arc<Picture>>> {
        self.input = None;
        let mut shown = Vec::new();
        for pictures in &self.output {
            shown.extend(pictures?);
        }
        let mut panicked = false;
        for thread in self.threads.drain(..) {
            panicked |= thread.join().is_err();
        }
        if panicked {
            return Err(Error::Stopped);
        }
        Ok(shown)
    }

    /// The times of the last frame that is complete.
    pub fn times(&self) -> FrameTimes {
        lock(&self.times).0
    }

    /// How long the frames so far have waited.
    pub fn waits(&self) -> Waits {
        lock(&self.times).1
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // Without input and output, the threads end.
        self.input = None;
        self.output = channel().1;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
