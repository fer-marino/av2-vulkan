//! Decoding of whole frames.
use crate::{
    context::{barrier, Point, Submission, ANY_ACCESS, HOST_READ, SHADER_ACCESS},
    filters::{FilterInput, FilterPass},
    inter::{InterInput, InterPass, RefinedMotion},
    predict::{PredictInput, PredictPass, PreparedBlocks},
    transform::TransformPass,
    Buffer, Context, Error, MemoryUse, PlaneLayout, Result,
};
use av2_bitstream::{save_motion, ChromaFormat, CodedFrame, FrameMotion};
use av2_decoder::{plan::InterPlan, recon::Reconstruction, Stage};
use av2_dsp::plane::Plane;
use std::{
    sync::{
        mpsc::{channel, sync_channel, Receiver, Sender, SyncSender},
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

/// A frame that is ready for [`FramePass::submit`]. Different threads can prepare different
/// frames of a stream.
pub struct PreparedFrame {
    frame: Arc<CodedFrame>,
    motion: FrameMotion,
    layouts: Vec<PlaneLayout>,
    inter: InterInput,
    rest: Receiver<Rest>,
    times: FrameTimes,
}

impl AsRef<CodedFrame> for PreparedFrame {
    fn as_ref(&self) -> &CodedFrame {
        &self.frame
    }
}

/// The input of the steps after the inter prediction.
struct Rest {
    predict: PredictInput,
    filters: FilterInput,
    time: Duration,
}

/// Prepares the steps after the inter prediction.
pub(crate) struct RestTask {
    frame: Arc<CodedFrame>,
    layouts: Vec<PlaneLayout>,
    blocks: PreparedBlocks,
    plan: InterPlan,
    can_wait: bool,
    result: SyncSender<Rest>,
}

impl RestTask {
    pub fn run(self) {
        let Self { frame, layouts, blocks, plan, can_wait, result } = self;
        let start = Instant::now();
        let (predict, filters) = rayon::join(
            || PredictInput::new(&frame, blocks, &plan.blends, &layouts, can_wait),
            || FilterInput::new(&frame, &plan.sub_pus, &layouts),
        );
        // Fails only if nobody needs the frame any more.
        let _ = result.send(Rest { predict, filters, time: start.elapsed() });
    }
}

impl PreparedFrame {
    /// Waits for the motion vectors of earlier frames. If the device refines these, the
    /// frames must be passed to [`FramePass::submit`] in the meantime.
    pub fn new(context: &Context, frame: Arc<CodedFrame>) -> Result<Self> {
        let (frame, rest) = Self::start(context, frame)?;
        rest.run();
        Ok(frame)
    }

    /// Like [`PreparedFrame::new`], but leaves a task that another thread can run while
    /// the device already works on the frame. Later frames can need motion vectors that
    /// the device refines, so it should start early.
    pub(crate) fn start(context: &Context, frame: Arc<CodedFrame>) -> Result<(Self, RestTask)> {
        let mut times = FrameTimes::default();
        let start = Instant::now();
        let CodedFrame { sequence: seq, header, parsed, .. } = &*frame;
        let sizes = Reconstruction::new(seq, header, parsed).plane_sizes();
        let layouts = PlaneLayout::for_sizes(&sizes);
        // Before the motion vectors, for which this thread can have to wait.
        let blocks = PreparedBlocks::new(&frame, &layouts);
        times.prepare = start.elapsed();
        let start = Instant::now();
        let (motion, waited) = frame.derive_motion()?;
        times.wait = waited;
        times.motion = start.elapsed() - waited;
        let start = Instant::now();
        let plan = InterPlan::new(&frame, &motion);
        let inter = InterInput::new(header, &plan);
        times.prepare += start.elapsed();
        if !plan.stores_mvs {
            let start = Instant::now();
            frame.share_motion(Some(save_motion(&frame, &motion, |_, _| [[0; 2]; 2])));
            times.save = start.elapsed();
        }
        let (result, rest) = sync_channel(1);
        let task = RestTask {
            frame: frame.clone(),
            layouts: layouts.clone(),
            blocks,
            plan,
            can_wait: context.runs_all_workgroups,
            result,
        };
        Ok((Self { frame, motion, layouts, inter, rest, times }, task))
    }
}

/// Stores the motion vectors of a frame for later frames when the device has refined them.
struct SaveTask {
    context: Arc<Context>,
    frame: Arc<CodedFrame>,
    motion: FrameMotion,
    /// The submission that writes `refined`.
    submission: Point,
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
    pictures: Vec<Arc<Picture>>,
    submitted: Instant,
    times: FrameTimes,
}

/// How long the thread that submits frames had to wait. A wait for the device shows that
/// the device limits the speed, one for the host that the preparation of the frames does.
#[derive(Clone, Copy, Debug, Default)]
pub struct Waits {
    pub device: Duration,
    pub host: Duration,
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

    /// Uploads and submits a frame. The slot must not have a pending one.
    fn start(
        &mut self,
        frame: PreparedFrame,
        refs: Vec<Arc<Picture>>,
        last: Stage,
        saver: &Sender<SaveTask>,
        waited: &mut Duration,
    ) -> Result<DecodedFrame> {
        let decoded = self.try_start(frame, refs, last, saver, waited);
        if decoded.is_err() {
            // The device can already work on a part of the frame.
            self.submission.wait()?;
            self.finish_motion();
            self.pending = None;
        }
        decoded
    }

    fn try_start(
        &mut self,
        prepared: PreparedFrame,
        refs: Vec<Arc<Picture>>,
        last: Stage,
        saver: &Sender<SaveTask>,
        waited: &mut Duration,
    ) -> Result<DecodedFrame> {
        let start = Instant::now();
        self.submission.reset()?;
        let PreparedFrame { frame, motion, layouts, inter: input, rest, times } = prepared;
        let CodedFrame { sequence: seq, header, .. } = &*frame;
        for picture in std::mem::take(&mut self.pictures) {
            match Arc::try_unwrap(picture) {
                Ok(picture) => self.filters.recycle(picture.samples),
                Err(picture) => self.pictures.push(picture),
            }
        }
        let Self { context, transform, inter, predict, filters, .. } = self;
        filters.reserve(&frame, &layouts, MemoryUse::Device)?;
        inter.prepare(seq, header, &input, &refs, &layouts)?;
        let samples = filters.input();
        let device = &context.device;
        let record_inter = |commands| {
            context.write_timestamp(commands, 0);
            inter.record(commands, samples);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 1);
        };
        let pending = self.pending.insert(Pending {
            frame: frame.clone(),
            saved: None,
            pictures: refs,
            submitted: Instant::now(),
            times,
        });
        pending.times.prepare += start.elapsed();
        let ready: Vec<_> = pending.pictures.iter().map(|picture| picture.ready).collect();
        let queue = context.choose_queue(ready.iter().copied());
        // Later frames need the refined motion vectors early.
        if input.stores_mvs {
            let submission = self.submission.submit(queue, ready.iter().copied(), |commands| {
                record_inter(commands);
                barrier(device, commands, SHADER_ACCESS, HOST_READ);
            })?;
            let time = Arc::<OnceLock<_>>::default();
            pending.saved = Some(time.clone());
            let refined = inter.refined();
            let context = context.clone();
            let frame = frame.clone();
            // If the thread has stopped, the task tells the other frames so.
            let _ = saver.send(SaveTask { context, frame, motion, submission, refined, time });
        }

        let start = Instant::now();
        let rest = rest.recv().map_err(|_| Error::Stopped)?;
        *waited += start.elapsed();
        pending.times.wait += start.elapsed();
        let start = Instant::now();
        let batch = &rest.predict.transforms;
        let (transforms, others) = rayon::join(
            || transform.prepare(batch),
            || {
                filters.prepare(&rest.filters)?;
                predict.prepare(&frame, &rest.predict, &layouts)
            },
        );
        transforms.and(others)?;
        let count = layouts.iter().map(|plane| plane.len).sum();
        let device_only = MemoryUse::Device;
        let residuals = Buffer::reserve(&mut self.residuals, context, count, device_only)?.raw;
        pending.times.prepare += rest.time + start.elapsed();
        pending.times.levels = predict.level_count();

        let mut result = 0;
        let ready = self.submission.submit(queue, ready, |commands| {
            if !input.stores_mvs {
                record_inter(commands);
            }
            transform.record(commands, batch, seq.bit_depth.into(), residuals);
            barrier(device, commands, SHADER_ACCESS, SHADER_ACCESS);
            context.write_timestamp(commands, 2);
            predict.record(commands, samples, residuals, inter.references());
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
        self.pictures.push(picture.clone());
        pending.pictures.push(picture.clone());
        Ok(DecodedFrame { picture })
    }

    /// Waits until the refined motion vectors of the pending frame are stored. The next
    /// frame uses the same memory.
    fn finish_motion(&self) {
        if let Some(Pending { frame, saved: Some(_), .. }) = &self.pending {
            frame.wait_for_motion();
        }
    }

    /// Waits for the pending frame. Returns its times.
    fn finish(&mut self) -> Result<Option<FrameTimes>> {
        self.submission.wait()?;
        self.finish_motion();
        let Some(pending) = self.pending.take() else { return Ok(None) };
        let mut times = pending.times;
        if let Some(saved) = pending.saved {
            times.save = saved.get().copied().unwrap_or_default();
        }
        times.submit = pending.submitted.elapsed();
        times.gpu = self.submission.timestamp_deltas()?;
        Ok(Some(times))
    }
}

/// Reconstructs and filters frames.
pub struct FramePass {
    slots: Vec<Slot>,
    next: usize,
    times: FrameTimes,
    waits: Waits,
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
        Ok(Self { slots, next: 0, times: FrameTimes::default(), waits: Waits::default(), saver })
    }

    /// The times of the last frame that is complete.
    pub fn times(&self) -> FrameTimes {
        self.times
    }

    /// The waits of all frames so far.
    pub fn waits(&self) -> Waits {
        self.waits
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
        let context = &self.slots[0].context;
        self.submit(PreparedFrame::new(context, frame.clone())?, refs, last)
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
        let waited = start.elapsed();
        self.waits.device += waited;
        frame.times.wait += waited;
        let (saver, _) = self.saver.as_ref().expect("only drop() removes it");
        slot.start(frame, refs, last, saver, &mut self.waits.host)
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
