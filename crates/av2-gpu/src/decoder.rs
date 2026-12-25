use crate::{Context, DecodedFrame, Error, FramePass, FrameTimes, GrainPass, Picture, Result};
use av2_bitstream::{Obu, ObuHeader, StreamParser};
use av2_decoder::{FrameStore, ParsedPart, Shown, Stage};
use std::{
    sync::{
        mpsc::{channel, sync_channel, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::JoinHandle,
};

/// Frames that the device can work on at the same time.
const FRAMES_IN_FLIGHT: usize = 4;
/// OBUs that wait for the parser, and parsed ones that wait for the other thread.
const QUEUE_LENGTH: usize = 4;

/// Decodes a stream to pictures in output order. One thread parses the stream, another
/// one prepares the work of the GPU, and the GPU does the rest.
pub struct Decoder {
    /// `None` at the end of the stream.
    input: Option<SyncSender<(ObuHeader, Vec<u8>)>>,
    output: Receiver<Result<Vec<Arc<Picture>>>>,
    threads: Vec<JoinHandle<()>>,
    times: Arc<Mutex<FrameTimes>>,
}

impl Decoder {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let mut pass = FramePass::new(context, FRAMES_IN_FLIGHT)?;
        let mut grain_pass = GrainPass::new(context, FRAMES_IN_FLIGHT)?;
        let (input, obus) = sync_channel::<(ObuHeader, Vec<u8>)>(QUEUE_LENGTH);
        let (parsed, parts) = sync_channel(QUEUE_LENGTH);
        let (pictures, output) = channel();
        let parse = move || {
            let mut parser = StreamParser::default();
            for (header, payload) in obus {
                let part = ParsedPart::new(&mut parser, Some(&Obu { header, payload: &payload }));
                if parsed.send(part).is_err() {
                    return;
                }
            }
            // The other thread ends early only if nobody waits for its output.
            let _ = parsed.send(ParsedPart::new(&mut parser, None));
        };
        let times = Arc::new(Mutex::new(FrameTimes::default()));
        let shared_times = times.clone();
        let reconstruct = move || {
            let mut store = FrameStore::<DecodedFrame>::default();
            for part in parts {
                let shown = part.map_err(Error::from).and_then(|part| {
                    store.apply(part, |frame, refs| pass.start(frame, refs, Stage::Restoration))
                });
                *shared_times.lock().unwrap_or_else(|e| e.into_inner()) = pass.times();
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
            }
            if let Err(error) = pass.finish() {
                let _ = pictures.send(Err(error));
            }
        };
        let spawn = |name: &str, run: Box<dyn FnOnce() + Send>| {
            std::thread::Builder::new().name(name.into()).spawn(run).map_err(Error::Thread)
        };
        let threads = vec![
            spawn("av2 parser", Box::new(parse))?,
            spawn("av2 reconstruction", Box::new(reconstruct))?,
        ];
        Ok(Self { input: Some(input), output, threads, times })
    }

    /// Takes one OBU. Returns the pictures that became ready to show, which can belong
    /// to earlier OBUs. The same holds for errors. The device may still work on the
    /// pictures, but commands that are submitted from now on see them complete.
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
        *self.times.lock().unwrap_or_else(|e| e.into_inner())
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
