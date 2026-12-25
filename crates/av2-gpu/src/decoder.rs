use crate::{
    Context, DecodedFrame, Error, FramePass, FrameTimes, GrainPass, Picture, PreparedFrame, Result,
    Waits,
};
use av2_bitstream::{FrameTask, Obu, ObuHeader, StreamParser};
use av2_decoder::{FrameStore, ParsedPart, Shown, Stage};
use std::{
    sync::{
        mpsc::{channel, sync_channel, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Frames that the device can work on at the same time.
const FRAMES_IN_FLIGHT: usize = 6;
/// OBUs that wait for the parser.
const QUEUE_LENGTH: usize = 4;
/// Most threads that decode symbols and motion vectors. Each needs memory for a frame.
const MAX_FRAME_THREADS: usize = 16;

type Prepared = Result<PreparedFrame>;

/// Decodes a stream to pictures in output order. One thread parses the headers, some more
/// the symbols of different frames and prepare the work of the GPU, and another one submits
/// it in order.
pub struct Decoder {
    /// `None` at the end of the stream.
    input: Option<SyncSender<(ObuHeader, Vec<u8>)>>,
    output: Receiver<Result<Vec<Arc<Picture>>>>,
    threads: Vec<JoinHandle<()>>,
    times: Arc<Mutex<(FrameTimes, Waits)>>,
}

impl Decoder {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        // For measurements
        let in_flight = std::env::var("AV2_FRAMES").ok().and_then(|frames| frames.parse().ok());
        let in_flight = in_flight.unwrap_or(FRAMES_IN_FLIGHT);
        let mut pass = FramePass::new(context, in_flight)?;
        let mut grain_pass = GrainPass::new(context, in_flight)?;
        let (input, obus) = sync_channel::<(ObuHeader, Vec<u8>)>(QUEUE_LENGTH);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // Many of them wait for the symbols or motion vectors of earlier frames.
        let frame_threads = (2 * cores).min(MAX_FRAME_THREADS);
        // This also limits how many frames wait for the reconstruction.
        let (parsed, parts) = sync_channel(frame_threads);
        let (pictures, output) = channel();
        let (tasks, waiting) = channel::<(FrameTask, SyncSender<Prepared>)>();
        let waiting = Arc::new(Mutex::new(waiting));
        let context = context.clone();
        let prepare = move || loop {
            // Threads take the tasks in order, see FrameTask::run().
            let next = waiting.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok((task, result)) = next else { return };
            // Nobody waits for the result after an error or the end of the decoder.
            let frame = task.run().map_err(Error::from);
            match frame.and_then(|frame| PreparedFrame::start(&context, frame.into())) {
                Ok((frame, rest)) => {
                    let _ = result.send(Ok(frame));
                    rest.run();
                }
                Err(error) => drop(result.send(Err(error))),
            }
        };
        let parse = move || {
            let mut parser = StreamParser::default();
            let mut read = |obu: Option<&Obu>| {
                let start = |task| {
                    let (sender, result) = sync_channel(1);
                    // Fails only if the other threads are gone. Then `result` tells so.
                    let _ = tasks.send((task, sender));
                    Ok::<Receiver<Prepared>, av2_bitstream::Error>(result)
                };
                ParsedPart::read(&mut parser, obu).and_then(|part| part.try_map(start))
            };
            for (header, payload) in obus {
                let part = read(Some(&Obu { header, payload: &payload }));
                if part.as_ref().is_ok_and(ParsedPart::is_empty) {
                    continue;
                }
                if parsed.send(part).is_err() {
                    return;
                }
            }
            // The other thread ends early only if nobody waits for its output.
            let _ = parsed.send(read(None));
        };
        let times = Arc::new(Mutex::new(Default::default()));
        let shared_times = times.clone();
        let reconstruct = move || {
            let mut store = FrameStore::<DecodedFrame>::default();
            let mut waited = Duration::ZERO;
            let mut start = Instant::now();
            for part in parts {
                let wait =
                    |result: Receiver<Prepared>| result.recv().map_err(|_| Error::Stopped)?;
                let part = part.map_err(Error::from).and_then(|part| part.try_map(wait));
                waited += start.elapsed();
                let shown = part.and_then(|part| {
                    store.apply(part, |frame, refs| pass.submit(frame, refs, Stage::Restoration))
                });
                let mut waits = pass.waits();
                waits.host += waited;
                *shared_times.lock().unwrap_or_else(|e| e.into_inner()) = (pass.times(), waits);
                let shown = shown.and_then(|frames| {
                    let mut finish = |(frame, grain): Shown<DecodedFrame>| match grain {
                        Some(grain) => grain_pass.start(&frame.picture, &grain),
                        None => Ok(frame.picture),
                    };
                    frames.into_iter().map(&mut finish).collect()
                });
                if pictures.send(shown).is_err() {
                    return;
                }
                start = Instant::now();
            }
            if let Err(error) = pass.finish() {
                let _ = pictures.send(Err(error));
            }
        };
        let spawn = |name: &str, run: Box<dyn FnOnce() + Send>| {
            std::thread::Builder::new().name(name.into()).spawn(run).map_err(Error::Thread)
        };
        let mut threads = vec![
            spawn("av2 parser", Box::new(parse))?,
            spawn("av2 reconstruction", Box::new(reconstruct))?,
        ];
        for _ in 0..frame_threads {
            threads.push(spawn("av2 frames", Box::new(prepare.clone()))?);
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
        self.times.lock().unwrap_or_else(|e| e.into_inner()).0
    }

    /// How long the thread that submits frames has waited so far.
    pub fn waits(&self) -> Waits {
        self.times.lock().unwrap_or_else(|e| e.into_inner()).1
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
