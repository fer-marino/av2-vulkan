//! An encoder for AV2: key frames, and inter frames that refer to up to two others. It mostly runs
//! on the CPU, as a model for one on the GPU, which can search motion vectors already.
//!
//! Its stages are made for a device that works on many blocks at the same time:
//!
//! 1. [`importance`] finds out how much other pictures need each area, and [`denoise`] filters the
//!    pictures that many need.
//! 2. [`motion`] finds roughly where each superblock comes from.
//! 3. [`analysis`] divides each superblock into blocks, chooses their modes and quantizes them
//!    with [`recon`]. It works on superblocks on a diagonal at the same time.
//! 4. [`coder`] makes the symbols from the results. They are written with the parser of the
//!    decoder.
//! 5. [`filters`] chooses the in-loop filters.
#![forbid(unsafe_code)]

mod analysis;
mod coder;
mod cuts;
mod denoise;
mod filters;
mod importance;
mod motion;
mod plan;
mod recon;
mod schedule;
mod threads;
mod transform;
mod trellis;
mod trial;
mod warp;

use av2_bitstream::{
    CdefParams, ChromaFormat, CodedFrame, DrlReorder, FrameHeader, LevelBits, MotionCandidates,
    ObuIter, ObuType, ParsedFrame, SequenceHeader, TipFrameMode, interp_filter, motion_mode,
    write_obu, write_tiles,
};
use av2_decoder::{Decoder, Frame, StoredSlot};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, DenoisePass, FilterTrials, PlanPass, Stored, TrialPass};
use motion::{Reference, Search};
use schedule::Schedule;
pub use schedule::reorder_delay;
use std::collections::BTreeSet;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

/// Width and height of a superblock in luma samples
const SUPERBLOCK: usize = 64;

/// The samples of a frame with 4:2:0 chroma.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub planes: [Plane; 3],
}

impl Picture {
    /// Extends the planes to whole superblocks with copies of the last samples.
    fn padded(&self) -> [Plane; 3] {
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK);
        std::array::from_fn(|i| {
            let ss = usize::from(i > 0);
            let source = &self.planes[i];
            let (w, h) = (self.width.div_ceil(1 << ss), self.height.div_ceil(1 << ss));
            let mut plane = Plane::new(coded(self.width) >> ss, coded(self.height) >> ss);
            for y in 0..plane.height {
                let row = &source.row(y.min(h - 1))[..w];
                let width = plane.width;
                let target = &mut plane.block_mut(0, y)[..width];
                target[..w].copy_from_slice(row);
                target[w..].fill(row[w - 1]);
            }
            plane
        })
    }
}

/// Why a picture cannot be encoded.
#[derive(Debug)]
pub enum Error {
    Bitstream(av2_bitstream::Error),
    Gpu(av2_gpu::Error),
    /// Something that the encoder does not support
    Unsupported(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Bitstream(e) => e.fmt(f),
            Self::Gpu(e) => e.fmt(f),
            Self::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<av2_bitstream::Error> for Error {
    fn from(e: av2_bitstream::Error) -> Self {
        Self::Bitstream(e)
    }
}

impl From<av2_gpu::Error> for Error {
    fn from(e: av2_gpu::Error) -> Self {
        Self::Gpu(e)
    }
}

type Result<T, E = Error> = std::result::Result<T, E>;

/// A frame that is only an interpolation: its OBUs, its samples and the squared errors of each plane
type Interpolated = (Vec<u8>, [Plane; 3], [u64; 3]);

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// base_q_idx of inter frames: 1 to 255, or 303 with 10 bits. More is worse, and 24 more
    /// double the distance between levels.
    pub q_index: i32,
    /// After how many pictures a key frame comes at the latest, or 0 for only one at the start. With
    /// more than 8, it comes earlier where a scene begins.
    pub key_interval: u32,
    /// How many pictures are coded together, 1 to [`MAX_GROUP`]. With more than one, the last of
    /// them comes first, and those between refer to pictures on both sides. This takes less data,
    /// but the encoder has to wait for the pictures.
    pub group: usize,
    /// Divide pictures into blocks as the device plans it, without comparing other ways. This saves
    /// more than half of the work of the host, but takes about 4% more data. Needs
    /// [`Encoder::use_device`].
    pub fast: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { q_index: 120, key_interval: 0, group: 1, fast: false }
    }
}

/// The largest group of pictures
pub const MAX_GROUP: usize = 16;

/// The pictures before and after a group, its hidden frames that can be in use at the same time, and
/// the last picture of the next group
const SLOTS: usize = 8;
/// How many references a frame has at most
const REFERENCES: usize = 5;

/// Up to this quantizer index with 8 bits, vectors have 1/8 sample, and 1/4 above it.
const MAX_PRECISE_Q: i32 = 130;

/// How many pictures there are at least from a key frame to one for a new scene
const LEAST_SCENE: u32 = 8;

/// mv_precision of vectors with 1/4 sample. One more is for 1/8.
const QUARTER_SAMPLE: u8 = 5;

/// Added to the quantizer index of chroma, which would lose more than luma otherwise.
const CHROMA_DELTA_Q: i32 = -4;

/// A picture that others can refer to
struct Slot {
    picture: Arc<Frame>,
    /// The picture on the device
    stored: Stored,
    reference: Reference,
}

/// Width and height of what is shown of a luma plane, which has whole superblocks
fn visible(sequence: &SequenceHeader, luma: &Plane) -> [usize; 2] {
    let [_, right, _, bottom] = sequence.cropping_window.map(|size| size as usize);
    [luma.width - right, luma.height - bottom]
}

/// A picture as it is coded
struct Original {
    planes: [Plane; 3],
    /// The same on the device
    stored: Stored,
}

impl From<[Plane; 3]> for Original {
    fn from(planes: [Plane; 3]) -> Self {
        Self { planes, stored: Stored::default() }
    }
}

impl std::ops::Deref for Original {
    type Target = [Plane; 3];

    fn deref(&self) -> &[Plane; 3] {
        &self.planes
    }
}

/// What is known about a picture before it is coded
struct Task<'a> {
    source: &'a Original,
    /// [`Settings::fast`]
    fast: bool,
    q_index: i32,
    /// Pictures since the last key frame, or 0 for a key frame
    order_hint: i32,
    is_reference: bool,
    /// See [`schedule::Step`]
    level: usize,
}

/// What the frames before a frame in the stream mean for it
#[derive(Clone, Copy)]
struct Place {
    /// The first picture that is not shown before it
    next_shown: i32,
    /// Where it goes, if it is a reference
    slot: usize,
    /// Which slots have frames that are coded at the same time: a bit for each
    unknown_slots: u32,
}

/// What runs on a device. Frames that are coded at the same time take turns.
struct Passes {
    denoise: Mutex<DenoisePass>,
    plans: Shared<PlanPass>,
    trial: Mutex<TrialPass>,
    filters: Shared<FilterTrials>,
}

/// How many frames can have a plan on the device at the same time. While it works for one, the host
/// brings it the pictures of the next one and reads the results of the last one.
const PLANS: usize = 3;

/// Frames are not replaced by an interpolation if a rough one costs more than this times as much.
const TIP_LOSS: f32 = 1.4;

/// The same for the choice of the filters
const FILTERS: usize = 2;

/// Passes that do the same. Each frame gets one that no other has at the time.
struct Shared<T> {
    queue: Mutex<Queue<T>>,
    /// Whenever the queue changes
    changed: Condvar,
}

struct Queue<T> {
    free: Vec<T>,
    /// The level of each frame that waits, and its number
    waiting: BTreeSet<(usize, u64)>,
    /// How many frames came
    count: u64,
}

impl<T> Shared<T> {
    fn new(
        count: usize,
        pass: impl Fn() -> std::result::Result<T, av2_gpu::Error>,
    ) -> Result<Self> {
        let passes: std::result::Result<_, _> = (0..count).map(|_| pass()).collect();
        let queue = Queue { free: passes?, waiting: BTreeSet::new(), count: 0 };
        Ok(Self { queue: Mutex::new(queue), changed: Condvar::new() })
    }

    /// Runs `work` with a pass. It must not wait for threads that could wait for a pass. Those with a
    /// lower `level` come first: more frames wait for them.
    fn with<R>(&self, level: usize, work: impl FnOnce(&mut T) -> R) -> R {
        /// Returns the pass even after a panic.
        struct Used<'a, T>(&'a Shared<T>, Option<T>);
        impl<T> Drop for Used<'_, T> {
            fn drop(&mut self) {
                lock(&self.0.queue).free.extend(self.1.take());
                self.0.changed.notify_all();
            }
        }
        // The one that was used last has room for the pictures.
        let mut queue = lock(&self.queue);
        let own = (level, queue.count);
        queue.count += 1;
        queue.waiting.insert(own);
        let pass = loop {
            let is_next = queue.waiting.first() == Some(&own);
            if let Some(pass) = is_next.then(|| queue.free.pop()).flatten() {
                break pass;
            }
            queue = self.changed.wait(queue).unwrap_or_else(|error| error.into_inner());
        };
        queue.waiting.remove(&own);
        drop(queue);
        self.changed.notify_all();
        let mut used = Used(self, Some(pass));
        work(used.1.as_mut().expect("it is returned at the end"))
    }
}

fn lock<T>(pass: &Mutex<T>) -> MutexGuard<'_, T> {
    pass.lock().unwrap_or_else(|error| error.into_inner())
}

/// A frame that is coded, but not in the decoder yet
struct Coded {
    data: Vec<u8>,
    /// Decoded samples without filters, and with them
    planes: [Plane; 3],
    filtered: [Plane; 3],
}

/// What coding a frame needs to know about those before it
#[derive(Clone)]
struct Past {
    sequence: Arc<SequenceHeader>,
    device: Option<Arc<Passes>>,
    /// Has the pictures that later frames refer to
    decoder: Decoder,
    slots: [Option<Arc<Slot>>; SLOTS],
    scratch: Arc<analysis::Scratch>,
}

/// What a coded frame leaves for others in its slot
struct Change {
    stored: StoredSlot,
    slot: Arc<Slot>,
}

/// Encodes pictures of the same size.
pub struct Encoder {
    settings: Settings,
    bit_depth: u8,
    /// How many pictures came since the last key frame, with it. 0 if the next one is a key frame.
    position: u32,
    /// The last picture, if key frames depend on it
    last: Option<cuts::Thumbnail>,
    /// The last pictures, which are not coded yet
    waiting: Vec<Arc<Original>>,
    /// The key frame before them, if it waits too
    key: Option<Arc<Original>>,
    /// The last picture of the group before
    before: Option<Arc<Original>>,
    schedule: Schedule,
}

/// An encoded picture.
pub struct Encoded {
    /// OBUs in the length delimited format: a temporal unit
    pub data: Vec<u8>,
    pub is_key: bool,
    /// How many pictures after the last key frame it is shown
    pub order_hint: i32,
    /// What a decoder has before the in-loop filters
    pub planes: [Plane; 3],
    /// What a decoder shows
    pub picture: Arc<Frame>,
}

impl Encoder {
    pub fn new((width, height): (usize, usize), bit_depth: u8, settings: Settings) -> Result<Self> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(Error::Unsupported("the picture size"));
        }
        let max = match bit_depth {
            8 => 255,
            10 => 303,
            _ => return Err(Error::Unsupported("the bit depth")),
        };
        // 0 would mean lossless coding.
        if !(1..=max).contains(&settings.q_index) {
            return Err(Error::Unsupported("the quantizer index"));
        }
        if !(1..=MAX_GROUP).contains(&settings.group) {
            return Err(Error::Unsupported("the size of the group"));
        }
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK) as u32;
        let size = (coded(width), coded(height));
        let mut sequence = SequenceHeader::simple(size, bit_depth, ChromaFormat::Yuv420);
        let crop = |size: usize| coded(size) - size as u32;
        sequence.cropping_window = [0, crop(width), 0, crop(height)];
        sequence.enable_ext_partitions = true;
        sequence.enable_uneven_4way_partitions = true;
        sequence.enable_intra_edge_filter = true;
        sequence.enable_ibp = true;
        sequence.enable_intra_ist = true;
        sequence.enable_cfl_intra = true;
        sequence.enable_mhccp = true;
        sequence.enable_tcq = true;
        sequence.choose_tcq_per_frame = true;
        sequence.base_uv_ac_delta_q = CHROMA_DELTA_Q;
        sequence.base_uv_dc_delta_q = CHROMA_DELTA_Q;
        sequence.enable_chroma_dctonly = true;
        sequence.enable_ref_frame_mvs = true;
        sequence.enable_tip = settings.group > 1;
        sequence.enable_tip_output = settings.group > 1;
        sequence.enable_tip_hole_fill = settings.group > 1;
        sequence.max_drl_bits = 1;
        sequence.enabled_motion_modes |= 1 << motion_mode::DELTAWARP;
        sequence.enable_six_param_warp_delta = true;
        sequence.enable_refmvbank = true;
        sequence.drl_reorder = DrlReorder::Constrained;
        sequence.enable_mv_traj = true;
        sequence.enable_imp_msk_bld = true;
        sequence.df_par_bits = 3;
        // Without groups all slots are references.
        sequence.num_ref_frames = if settings.group > 1 { SLOTS } else { REFERENCES } as u8;
        sequence.explicit_ref_frame_map = settings.group > 1;
        sequence.monotonic_output_order = settings.group == 1;
        Ok(Self {
            settings,
            bit_depth,
            position: 0,
            last: None,
            waiting: Vec::new(),
            key: None,
            before: None,
            schedule: Schedule::new(Past {
                sequence: Arc::new(sequence),
                device: None,
                decoder: Decoder::default(),
                scratch: Default::default(),
                slots: Default::default(),
            }),
        })
    }

    /// Plans how to code pictures on a device. This is much faster, but takes a few percent more data.
    pub fn use_device(&mut self, context: &Arc<Context>) -> Result<()> {
        let passes = Passes {
            denoise: Mutex::new(DenoisePass::new(context)?),
            plans: Shared::new(PLANS, || PlanPass::new(context))?,
            trial: Mutex::new(TrialPass::new(context)?),
            filters: Shared::new(FILTERS, || FilterTrials::new(context))?,
        };
        self.schedule.use_device(context, passes);
        Ok(())
    }

    /// Makes the next picture a key frame.
    pub fn force_key_frame(&mut self) {
        self.position = 0;
    }

    /// Encodes a picture without delay. Needs groups of one picture.
    pub fn encode(&mut self, picture: &Picture) -> Result<Encoded> {
        if self.settings.group > 1 {
            return Err(Error::Unsupported("groups of pictures without delay"));
        }
        self.push(picture)?.pop().ok_or(Error::Unsupported("a picture without a frame"))
    }

    /// Takes the next picture. Returns the pictures that are coded now, in the order of the stream.
    pub fn push(&mut self, picture: &Picture) -> Result<Vec<Encoded>> {
        let source = Arc::new(Original::from(picture.padded()));
        let interval = self.settings.key_interval;
        let is_cut = interval > LEAST_SCENE && {
            let next = cuts::Thumbnail::new(&source[0], self.bit_depth);
            let last = self.last.replace(next);
            let is_cut = last.zip(self.last.as_ref()).is_some_and(|(a, b)| a.is_before_cut(b));
            is_cut && self.position >= LEAST_SCENE
        };
        if self.position > 0 && !is_cut && (interval == 0 || self.position < interval) {
            self.waiting.push(source);
            self.position += 1;
            if self.waiting.len() < self.settings.group {
                return Ok(Vec::new());
            }
            self.start_group();
            // The first frames of later groups do not have to wait for all of this one.
            let limit = if self.settings.group > 1 { 2 * self.settings.group } else { 0 };
            return self.schedule.advance(limit);
        }
        let mut encoded = self.finish()?;
        self.key = Some(source);
        self.position = 1;
        if self.settings.group == 1 || interval == 1 {
            encoded.extend(self.finish()?);
        }
        Ok(encoded)
    }

    /// Codes the pictures that still wait for others, at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Encoded>> {
        if self.key.is_some() || !self.waiting.is_empty() {
            self.start_group();
        }
        self.schedule.end_group();
        self.schedule.advance(0)
    }

    /// Lets the pictures that wait be coded.
    fn start_group(&mut self) {
        let key = self.key.take();
        let is_key = key.is_some();
        let mut sources: Vec<_> = key.or(self.before.take()).into_iter().collect();
        sources.append(&mut self.waiting);
        self.before = sources.last().cloned();
        self.schedule.add(&self.settings, sources, is_key);
    }
}

impl Past {
    /// The header of a frame, without in-loop filters.
    fn header(&self, task: &Task, place: &Place) -> Result<FrameHeader> {
        let seq = &self.sequence;
        if task.order_hint == 0 {
            return Ok(FrameHeader::simple_key_frame(seq, task.q_index)?);
        }
        let mut header = FrameHeader::simple_inter_frame(seq, task.q_index, task.order_hint)?;
        header.refresh_frame_flags = if task.is_reference { 1 << place.slot } else { 0 };
        header.immediate_output = task.order_hint == place.next_shown;
        header.implicit_output = !header.immediate_output;
        if let Some(inter) = &mut header.inter {
            inter.motion_modes = seq.enabled_motion_modes;
            inter.allow_warpmv_mode = true;
            let extra = 24 * (i32::from(seq.bit_depth) - 8);
            let is_precise = task.q_index - extra <= MAX_PRECISE_Q;
            inter.mv_precision = QUARTER_SAMPLE + u8::from(is_precise);
        }
        // The parser finds the references.
        let parsed = |data: &[u8]| {
            let obu = write_obu(ObuType::RegularTileGroup, data);
            let obu = ObuIter::new(&obu).next().ok_or(Error::Unsupported("an empty header"))??;
            Ok::<_, Error>(self.decoder.peek_header(&obu)?)
        };
        let mut first = parsed(&header.write_inter_frame(seq)?)?;
        if let (Some(inter), Some(found)) = (&mut header.inter, &first.inter) {
            let mut slots = found.ref_frame_idx.clone();
            slots.retain(|slot| place.unknown_slots >> slot & 1 == 0);
            slots.truncate(REFERENCES);
            // The decoder would also use the frames that are not known here.
            if place.unknown_slots != 0 || slots.len() < found.num_refs() {
                inter.has_explicit_refs = true;
                inter.ref_frame_idx = slots;
                first = parsed(&header.write_inter_frame(seq)?)?;
            }
        }
        if let (Some(inter), Some(first)) = (&mut header.inter, &first.inter) {
            // The symbol statistics go on from the frame with the nearest quantizer.
            let difference = |i: &usize| {
                let slot = self.decoder.refs()[usize::from(first.ref_frame_idx[*i])].as_ref();
                let q_index = slot.map_or(0, |slot| slot.header.quant.base_q_idx);
                ((q_index - task.q_index).abs(), first.frame_distance[*i].abs())
            };
            let primary = (0..first.num_refs()).min_by_key(difference).map(|i| i as u8);
            inter.primary_ref_frame = primary;
            inter.ref_frame_idx.clone_from(&first.ref_frame_idx);
            inter.disable_cross_frame_cdf_init = false;
            inter.use_ref_frame_mvs = seq.enable_ref_frame_mvs;
            inter.reference_select = first.num_past_refs > 0 && first.num_future_refs > 0;
        }
        let mut header = parsed(&header.write_inter_frame(seq)?)?;
        // Now it is known whether there are references to interpolate.
        if let Some(inter) = &mut header.inter
            && seq.enable_tip
            && !inter.closest.contains(&None)
        {
            inter.tip.mode = TipFrameMode::AsReference;
            inter.tip.allow_hole_fill = seq.enable_tip_hole_fill;
            return parsed(&header.write_inter_frame(seq)?);
        }
        Ok(header)
    }

    /// A frame that only shows the interpolation between the nearest references, its samples, and
    /// their squared errors. `header` is that of the frame that this could replace.
    fn interpolated(&self, task: &Task, header: &FrameHeader) -> Result<Option<Interpolated>> {
        let seq = &self.sequence;
        let mut header = header.clone();
        let Some(inter) = &mut header.inter else { return Ok(None) };
        if !seq.enable_tip_output || inter.closest.contains(&None) {
            return Ok(None);
        }
        inter.tip.mode = TipFrameMode::AsOutput;
        inter.tip.allow_hole_fill = seq.enable_tip_hole_fill;
        inter.tip.interp_filter = interp_filter::SHARP;
        let mut data = write_obu(ObuType::TemporalDelimiter, &[]);
        let start = data.len();
        data.extend(write_obu(ObuType::RegularTip, &header.write_tip_frame(seq)?));
        let obu = ObuIter::new(&data[start..]).next();
        let obu = obu.ok_or(Error::Unsupported("an empty header"))??;
        let header = Arc::new(self.decoder.peek_header(&obu)?);
        let slots = header.inter.iter().flat_map(|inter| &inter.ref_frame_idx);
        let refs: Vec<_> =
            slots.map(|&slot| self.decoder.reference(slot.into()).cloned()).collect();
        let mut frame = CodedFrame::of_encoder(seq, &header, ParsedFrame::new(seq, &header));
        frame.refs = self.decoder.refs().clone();
        let shown = av2_decoder::reconstruct(&frame, &refs, &mut |_, _| ())?.picture;
        let planes: [Plane; 3] = std::array::from_fn(|i| shown.planes[i].clone());
        describe(&header, &refs, self.decoder.refs(), &planes);
        let errors = std::array::from_fn(|i| filters::squared_errors(&planes[i], &task.source[i]));
        Ok(Some((data, planes, errors)))
    }

    /// Finds the best way to code a frame.
    fn code(&self, task: &Task, place: &Place) -> Result<Coded> {
        let seq = self.sequence.clone();
        let bit_depth = seq.bit_depth.into();
        let source = task.source;
        let is_key = task.order_hint == 0;
        let mut header = self.header(task, place)?;
        header.allow_tcq = true;
        // The parser prepares for the filter. The strengths do not change the symbols.
        header.cdef = Some(CdefParams {
            damping: 3,
            on_skip_txfm: true,
            strengths: vec![Default::default()],
        });
        let header = Arc::new(header);
        let base = header.quant.base_q_idx;
        let mut quant = recon::Quantizers::new(&header, base, recon::LAMBDA);
        let cdfs = header.initial_cdfs(&seq, self.decoder.refs())?;
        quant.set_bits(LevelBits::new(&cdfs));
        quant.set_visible(visible(&seq, &source[0]));
        let lambda = quant.lambda.sqrt();
        let has_device = self.device.is_some();
        let (tip_reference, tip_planes) = (OnceLock::new(), OnceLock::new());
        let inter = match &header.inter {
            Some(inter) => {
                let step = if inter.mv_precision > QUARTER_SAMPLE { 1 } else { 2 };
                let mut sources = Vec::new();
                for (&slot, distance) in inter.ref_frame_idx.iter().zip(inter.frame_distance) {
                    let slot = self.slots[usize::from(slot)].as_ref();
                    let slot = slot.ok_or(Error::Unsupported("a missing reference"))?;
                    let search = Search::new(&slot.reference, &source[0], lambda, step, has_device);
                    sources.push(analysis::Source {
                        search,
                        planes: &slot.picture.planes,
                        stored: &slot.stored,
                        distance,
                    });
                }
                let saved = |i: usize| {
                    let slot = *inter.ref_frame_idx.get(i)?;
                    Some(&*self.decoder.reference(slot.into())?.motion)
                };
                let refs = self.decoder.refs();
                let candidates = MotionCandidates::new(&seq, &header, refs, saved);
                let closest = inter.closest.map(|reference| reference.unwrap_or(0).into());
                let has_tip = inter.tip.mode == TipFrameMode::AsReference;
                Some(analysis::Inter {
                    sources,
                    candidates,
                    closest,
                    has_tip,
                    tip: OnceLock::new(),
                    tip_planes: &tip_planes,
                    step,
                })
            }
            None => None,
        };

        let set_tip = |luma: &Plane| {
            let Some(inter) = &inter else { return };
            let reference = tip_reference.get_or_init(|| self.motion_reference(luma));
            inter
                .tip
                .get_or_init(|| Search::new(reference, &source[0], lambda, inter.step, has_device));
        };
        if let Some(inter) = inter.as_ref().filter(|inter| inter.has_tip && !has_device) {
            set_tip(&inter.interpolated(0, &source[0], bit_depth));
        }
        let analysis =
            analysis::Analysis::new(source, bit_depth, &quant, inter.as_ref(), &self.scratch);
        let key = match self.device.as_deref() {
            Some(device) if is_key => {
                Some(plan::Key::new(device, source, bit_depth, &quant, task.fast)?)
            }
            _ => None,
        };
        let set_tip = |planes: [Plane; 3]| set_tip(&tip_planes.get_or_init(|| planes)[0]);
        let options = plan::Options {
            fast: task.fast,
            is_reference: task.is_reference,
            level: task.level,
            set_tip: &set_tip,
        };
        let (trees, planes) =
            analysis.frame(|finish| match (self.device.as_deref(), &inter, &key) {
                (Some(device), Some(inter), _) => {
                    plan::superblocks(device, inter, source, bit_depth, &quant, options, finish)
                }
                (Some(device), None, Some(key)) => key.superblocks(device, finish),
                _ => {
                    let count = source[0].width / SUPERBLOCK * (source[0].height / SUPERBLOCK);
                    (0..count).for_each(|i| finish(i, analysis::Known::default()));
                    Ok(())
                }
            })?;
        #[cfg(test)]
        if let (Some(inter), Some(planes)) = (&inter, tip_planes.get()) {
            for (i, plane) in planes.iter().enumerate() {
                let expected = inter.interpolated(i, &source[i], bit_depth);
                assert!((0..plane.height).all(|y| plane.row(y) == expected.row(y)), "plane {i}");
            }
            tests::COMPARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let size = (source[0].width, source[0].height);
        let mut coder = coder::Coder::new(size, &header);
        trees.iter().for_each(|tree| coder.superblock(tree));
        let symbols = coder.finish();
        let (tile, parsed) = symbols.encode(&seq, &header, self.decoder.refs(), 0)?;
        let frame = CodedFrame::of_encoder(&seq, &header, parsed);
        let choose =
            |pass: Option<&mut FilterTrials>| filters::choose(pass, &frame, &planes, source);
        let (header, mut filtered, errors) = match &self.device {
            Some(passes) => passes.filters.with(task.level, |pass| choose(Some(pass))),
            None => choose(None),
        }?;
        let mut group =
            if is_key { header.write_key_frame(&seq)? } else { header.write_inter_frame(&seq)? };

        let mut data = write_obu(ObuType::TemporalDelimiter, &[]);
        if is_key {
            // Decoders can start here.
            data.extend(write_obu(ObuType::SequenceHeader, &seq.write()?));
        }
        write_tiles(&header, &mut group, &[tile]);
        let kind = if is_key { ObuType::ClosedLoopKey } else { ObuType::RegularTileGroup };
        data.extend(write_obu(kind, &group));
        let mut planes = planes;
        // The interpolation for predictions is close to what a decoder shows.
        let cost = quant.frame_cost(errors, data.len());
        let is_hopeless = tip_planes.get().is_some_and(|tip: &[Plane; 3]| {
            let errors = std::array::from_fn(|i| filters::squared_errors(&tip[i], &source[i]));
            quant.frame_cost(errors, 0) > TIP_LOSS * cost
        });
        if !task.is_reference
            && !is_hopeless
            && let Some((tip, tip_planes, tip_errors)) = self.interpolated(task, &header)?
            && quant.frame_cost(tip_errors, tip.len()) < cost
        {
            (data, planes) = (tip, tip_planes);
            filtered = planes.clone();
        }
        Ok(Coded { data, planes, filtered })
    }

    /// A luma plane that blocks move from. With a device few vectors are left to compare here.
    fn motion_reference(&self, plane: &Plane) -> Reference {
        let bit_depth = self.sequence.bit_depth.into();
        match &self.device {
            Some(_) => Reference::of_few_blocks(plane, bit_depth),
            None => Reference::new(plane, bit_depth),
        }
    }

    /// Lets the decoder follow, and remembers a reference.
    fn finish_frame(
        &mut self,
        order_hint: i32,
        is_reference: bool,
        place: &Place,
        coded: Coded,
    ) -> Result<Encoded> {
        let Coded { data, planes, mut filtered } = coded;
        let is_key = order_hint == 0;
        let slot = if is_key { 0 } else { place.slot };
        let mut shown = Vec::new();
        for obu in ObuIter::new(&data) {
            let planes = || std::mem::take(&mut filtered).into();
            shown.extend(self.decoder.decode_known(&obu?, planes)?);
        }
        let own = |picture: &Arc<Frame>| picture.order_hint == order_hint;
        let stored = || {
            let reference = self.decoder.reference(slot).filter(|_| is_reference);
            reference.map(|reference| reference.picture.clone())
        };
        let picture = stored().or_else(|| shown.iter().find(|picture| own(picture)).cloned());
        let picture = picture.ok_or(Error::Unsupported("a frame that is not shown"))?;
        if is_key {
            self.slots = Default::default();
        }
        if is_reference {
            let reference = self.motion_reference(&picture.planes[0]);
            self.slots[slot] = Some(Arc::new(Slot {
                picture: picture.clone(),
                stored: Stored::default(),
                reference,
            }));
        }
        Ok(Encoded { data, is_key, order_hint, planes, picture })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// How many interpolations of the device [`Past::code`] compared with those of the CPU
    pub static COMPARED: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn a_device_interpolates_like_the_cpu() {
        let Ok(context) = Context::new() else { return };
        for bit_depth in [8, 10] {
            // Waves that leave the picture, over a background that stays
            let picture = |time: usize| {
                [(192, 128), (96, 64), (96, 64)].map(|(width, height)| {
                    let scale = 192 / width;
                    let mut plane = Plane::new(width, height);
                    for y in 0..height {
                        for x in 0..width {
                            let (u, v) = ((x * scale + 5 * time) as f32, (y * scale) as f32);
                            let wave = (u / 9.0).sin() * (v / 7.0).cos() + (u * v / 900.0).sin();
                            let still = ((x * scale) as f32 / 4.0).sin();
                            let value =
                                128.0 + if y < height / 2 { 50.0 * wave } else { 60.0 * still };
                            plane.data[y * plane.stride + x] = (value as u16) << (bit_depth - 8);
                        }
                    }
                    plane
                })
            };
            let settings = Settings { q_index: 100, key_interval: 0, group: 4, fast: true };
            let mut encoder = Encoder::new((192, 128), bit_depth, settings).unwrap();
            encoder.use_device(&context).unwrap();
            let mut count = 0;
            for time in 0..9 {
                let picture = Picture { width: 192, height: 128, planes: picture(time) };
                count += encoder.push(&picture).unwrap().len();
            }
            count += encoder.finish().unwrap().len();
            assert_eq!(count, 9);
        }
        assert!(COMPARED.load(Ordering::Relaxed) > 0);
        assert_eq!(context.validation_errors(), 0);
    }
}

/// Debug
pub fn describe(header: &FrameHeader, refs: &[Option<av2_decoder::Reference>], slots: &av2_bitstream::RefSlots, planes: &[Plane]) {
    use std::hash::{Hash, Hasher, DefaultHasher};
    let hash = |f: &dyn Fn(&mut DefaultHasher)| { let mut h = DefaultHasher::new(); f(&mut h); h.finish() % 1000000 };
    println!("D {} planes {} header {}", header.order_hint, hash(&|h| planes.iter().for_each(|p| (0..p.height).for_each(|y| p.row(y)[..p.width].hash(h)))), hash(&|h| format!("{header:?}").hash(h)));
    for (r, slot) in refs.iter().zip(&header.inter.as_ref().unwrap().ref_frame_idx) {
        let r = r.as_ref().unwrap();
        let s = slots[usize::from(*slot)].as_ref().unwrap();
        println!("D {}   ref {} planes {} motion {} header {}", header.order_hint, r.picture.order_hint, hash(&|h| r.picture.planes.iter().for_each(|p| (0..p.height).for_each(|y| p.row(y)[..p.width].hash(h)))), hash(&|h| format!("{:?}", r.motion).hash(h)), hash(&|h| format!("{:?}", s.header).hash(h)));
    }
}
