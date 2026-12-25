use crate::{
    frame::{PreparedFrame, SaveTask, Savers, Slot, Submissions, MISSING_REFERENCE},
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
const MAX_FRAME_THREADS: usize = 16;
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
    /// Waits until the frame is submitted.
    fn wait(&self) -> Option<&Arc<Picture>> {
        self.0.picture.wait().as_ref()
    }

    /// Like `wait`, but for the one who reports the error.
    fn result(&self) -> Result<Arc<Picture>> {
        let error = || lock(&self.0.error).take().unwrap_or(Error::Stopped);
        self.wait().cloned().ok_or_else(error)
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
        let _ = self.picture.0.picture.set(None);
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

/// When the steps of each frame ended, for `AV2_TRACE`.
struct Trace {
    path: std::ffi::OsString,
    start: Instant,
    lines: Mutex<String>,
}

impl Trace {
    const HEADER: &str = "display order, ms: start, symbols, prepared, slot, submitted \
        (waited for motion, references)\n";

    fn new() -> Option<Self> {
        let path = std::env::var_os("AV2_TRACE")?;
        Some(Self { path, start: Instant::now(), lines: Mutex::new(Self::HEADER.into()) })
    }

    fn add(&self, order: i32, steps: [Instant; 5], waits: [Duration; 2]) {
        let steps = steps.map(|step| format!("{:.2}", (step - self.start).as_secs_f64() * 1e3));
        let [motion, references] = waits.map(|wait| wait.as_secs_f64() * 1e3);
        let steps = steps.join(" ");
        *lock(&self.lines) += &format!("{order}: {steps} ({motion:.2} {references:.2})\n");
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if let Err(error) = std::fs::write(&self.path, &*lock(&self.lines)) {
            eprintln!("cannot write the trace: {error}");
        }
    }
}

struct Slots {
    /// Those that no thread uses, the one with the oldest frame first.
    free: VecDeque<Slot>,
    /// The number of the job that gets the next one.
    next: u64,
}

/// The right of a job to take a slot. Frames take them in the order of the stream, because
/// they wait for earlier frames while they have one. A job that ends early passes.
struct Turn<'a> {
    workshop: &'a Workshop,
    number: u64,
    is_over: bool,
}

impl<'a> Turn<'a> {
    fn wait(&self, needs_slot: bool) -> MutexGuard<'a, Slots> {
        let slots = lock(&self.workshop.slots);
        let must_wait =
            |slots: &mut Slots| slots.next != self.number || needs_slot && slots.free.is_empty();
        let slots = self.workshop.slots_changed.wait_while(slots, must_wait);
        slots.unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until the device is done with an old frame.
    fn take_slot(mut self) -> Slot {
        let mut slots = self.wait(true);
        self.is_over = true;
        slots.next += 1;
        let slot = slots.free.pop_front().expect("there is one");
        drop(slots);
        self.workshop.slots_changed.notify_all();
        slot
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if !self.is_over {
            self.wait(false).next += 1;
            self.workshop.slots_changed.notify_all();
        }
    }
}

/// What the threads that decode frames share.
struct Workshop {
    jobs: Mutex<Receiver<Job>>,
    slots: Mutex<Slots>,
    slots_changed: Condvar,
    times: Arc<Mutex<(FrameTimes, Waits)>>,
    trace: Option<Trace>,
}

impl Workshop {
    fn run(&self, saver: &Sender<SaveTask>) {
        loop {
            // Threads take the tasks in order, see FrameTask::run().
            let next = lock(&self.jobs).recv();
            let Ok(mut job) = next else { return };
            match self.decode(&mut job, saver) {
                Ok(picture) => drop(job.picture.0.picture.set(Some(picture))),
                Err(error) => *lock(&job.picture.0.error) = Some(error),
            }
        }
    }

    fn decode(&self, job: &mut Job, saver: &Sender<SaveTask>) -> Result<Arc<Picture>> {
        let turn = Turn { workshop: self, number: job.number, is_over: false };
        let task = job.task.take().ok_or(Error::Stopped)?;
        let start = Instant::now();
        let frame = task.run()?;
        let symbols = Instant::now();
        let order = frame.header.order_hint;
        let frame = PreparedFrame::new(frame.into());
        let prepared = Instant::now();
        let mut slot = turn.take_slot();
        let finished = slot.finish();
        let free = Instant::now();
        let reference = |i: usize| {
            let picture = job.refs.get(i).and_then(Option::as_ref).and_then(PendingPicture::wait);
            Ok(picture.ok_or(MISSING_REFERENCE)?.clone())
        };
        let slices = Submissions::Slices;
        let decoded = match &finished {
            Ok(_) => slot.start(frame, reference, Stage::Restoration, slices, saver),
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
                trace.add(order, steps, [own.wait, own.references]);
            }
        }
        lock(&self.slots).free.push_back(slot);
        self.slots_changed.notify_all();
        finished?;
        Ok(decoded?.picture)
    }
}

/// Decodes a stream to pictures in output order. One thread parses the headers. Some more
/// decode one frame each, from its symbols to the submission to the device: a frame waits for
/// its references, but not for others that come earlier in the stream. Another thread
/// collects the pictures to show in order.
///
/// With `AV2_TRACE` set to a path, writes there at the end when each frame was decoded.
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
        let in_flight = std::env::var("AV2_FRAMES").ok().and_then(|frames| frames.parse().ok());
        let in_flight = in_flight.unwrap_or(FRAMES_IN_FLIGHT).max(1);
        let slots = (0..in_flight).map(|_| Slot::new(context)).collect::<Result<_>>()?;
        let mut grain_pass = GrainPass::new(context, in_flight)?;
        let (input, obus) = sync_channel::<(ObuHeader, Vec<u8>)>(QUEUE_LENGTH);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // Many of them wait for the symbols or motion vectors of earlier frames.
        let frame_threads = (2 * cores).min(MAX_FRAME_THREADS);
        // This also limits how many frames wait for a thread.
        let (parts, waiting) = sync_channel::<Result<OutputPart>>(frame_threads);
        let (pictures, output) = channel();
        let (jobs, tasks) = channel();
        let times = Arc::<Mutex<_>>::default();
        let workshop = Arc::new(Workshop {
            jobs: Mutex::new(tasks),
            slots: Mutex::new(Slots { free: slots, next: 0 }),
            slots_changed: Condvar::new(),
            times: times.clone(),
            trace: Trace::new(),
        });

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
                    // Fails only if the other threads are gone. Then the picture tells so.
                    let _ = jobs.send(Job { number, task, refs, picture: picture.clone() });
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
        for _ in 0..frame_threads {
            let (workshop, savers) = (workshop.clone(), savers.clone());
            let decode = move || workshop.run(savers.sender());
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
