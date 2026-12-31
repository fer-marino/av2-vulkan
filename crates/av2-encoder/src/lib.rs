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
mod denoise;
mod filters;
mod importance;
mod motion;
mod plan;
mod recon;
mod transform;
mod trial;
mod warp;

use av2_bitstream::{
    CdefParams, ChromaFormat, CodedFrame, DrlReorder, FrameHeader, MotionCandidates, ObuIter,
    ObuType, ParsedFrame, SequenceHeader, TipFrameMode, interp_filter, motion_mode, write_obu,
    write_tiles,
};
use av2_decoder::{Decoder, Frame};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, FilterPass, MotionPass, PlanPass, TrialPass};
use motion::{Reference, Search};
use std::sync::{Arc, Mutex, MutexGuard};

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
    /// Every how many pictures a key frame comes, or 0 for only one at the start
    pub key_interval: u32,
    /// How many pictures are coded together, 1 to [`MAX_GROUP`]. With more than one, the last of
    /// them comes first, and those between refer to pictures on both sides. This takes less data,
    /// but the encoder has to wait for the pictures.
    pub group: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { q_index: 120, key_interval: 0, group: 1 }
    }
}

/// The largest group of pictures
pub const MAX_GROUP: usize = 16;

/// Added to the number of slots for the pictures before and after a group: its hidden frames that
/// can be in use at the same time.
const SLOTS: usize = 5;

/// By how much twice the weight lowers the quantizer index. The best quantizer is inverse to the
/// square root of the weight, and 24 more double it.
const WEIGHT_BOOST: f32 = 13.0;

/// How many levels of a group are filtered, and with how many pictures before and after
const FILTERED_LEVELS: usize = 2;
const FILTER_RANGE: usize = 4;
/// A key frame has only pictures after it.
const KEY_FILTER_RANGE: usize = 8;

/// Up to this quantizer index with 8 bits, vectors have 1/8 sample, and 1/4 above it.
const MAX_PRECISE_Q: i32 = 130;

/// mv_precision of vectors with 1/4 sample. One more is for 1/8.
const QUARTER_SAMPLE: u8 = 5;

/// Added to the quantizer index of chroma, which would lose more than luma otherwise.
const CHROMA_DELTA_Q: i32 = -4;

/// A picture of a group in the order of coding
struct Step {
    /// Position in the group, from 1
    offset: usize,
    /// How many pictures of the group enclose it
    level: usize,
    /// Whether others refer to it
    is_reference: bool,
}

/// The order in which a group of pictures is coded: the last one, and then the middle of each
/// part.
fn coding_order(count: usize) -> Vec<Step> {
    fn between(first: usize, last: usize, level: usize, steps: &mut Vec<Step>) {
        if last - first < 2 {
            return;
        }
        let offset = (first + last) / 2;
        steps.push(Step { offset, level, is_reference: last - first > 2 });
        between(first, offset, level + 1, steps);
        between(offset, last, level + 1, steps);
    }
    let mut steps = vec![Step { offset: count, level: 0, is_reference: true }];
    between(0, count, 1, &mut steps);
    steps
}

/// A picture that others can refer to
struct Slot {
    order_hint: i32,
    picture: Arc<Frame>,
    reference: Reference,
}

/// What is known about a picture before it is coded
struct Task<'a> {
    source: &'a [Plane; 3],
    q_index: i32,
    /// Pictures since the last key frame, or 0 for a key frame
    order_hint: i32,
    is_reference: bool,
}

/// Key frames get a finer quantizer if other frames follow, because these copy from them.
const KEY_FRAME_BOOST: i32 = 18;

/// What runs on a device. Frames that are coded at the same time take turns.
struct Passes {
    motion: MotionPass,
    plan: PlanPass,
    trial: TrialPass,
    filter: FilterPass,
}

fn lock(device: &Mutex<Passes>) -> MutexGuard<'_, Passes> {
    device.lock().unwrap_or_else(|error| error.into_inner())
}

/// A frame that is coded, but not in the decoder yet
struct Coded {
    data: Vec<u8>,
    /// Decoded samples without filters, and with them
    planes: [Plane; 3],
    filtered: [Plane; 3],
}

/// Encodes pictures of the same size.
pub struct Encoder {
    sequence: Arc<SequenceHeader>,
    settings: Settings,
    device: Option<Arc<Mutex<Passes>>>,
    /// How many pictures came since the last key frame, with it. 0 if the next one is a key frame.
    position: u32,
    /// The last pictures, which are not coded yet
    waiting: Vec<[Plane; 3]>,
    /// The key frame before them, if it waits too
    key: Option<[Plane; 3]>,
    /// The last picture of the group before
    before: Option<[Plane; 3]>,
    /// The order hint of the picture that a decoder shows next
    next_shown: i32,
    /// Has the pictures that later frames refer to
    decoder: Decoder,
    slots: [Option<Slot>; SLOTS],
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
        sequence.num_ref_frames = SLOTS as u8;
        sequence.monotonic_output_order = settings.group == 1;
        Ok(Self {
            sequence: Arc::new(sequence),
            settings,
            device: None,
            position: 0,
            waiting: Vec::new(),
            key: None,
            before: None,
            next_shown: 0,
            decoder: Decoder::default(),
            slots: Default::default(),
        })
    }

    /// Plans how to code pictures on a device. This is much faster, but takes a few percent more data.
    pub fn use_device(&mut self, context: &Arc<Context>) -> Result<()> {
        self.device = Some(Arc::new(Mutex::new(Passes {
            motion: MotionPass::new(context)?,
            plan: PlanPass::new(context)?,
            trial: TrialPass::new(context)?,
            filter: FilterPass::new(context)?,
        })));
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
        let source = picture.padded();
        let interval = self.settings.key_interval;
        if self.position > 0 && (interval == 0 || self.position < interval) {
            self.waiting.push(source);
            self.position += 1;
            let is_full = self.waiting.len() == self.settings.group;
            return if is_full { self.finish() } else { Ok(Vec::new()) };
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
        let key = self.key.take();
        let mut group = std::mem::take(&mut self.waiting);
        let steps = if group.is_empty() { Vec::new() } else { coding_order(group.len()) };
        let Settings { q_index, key_interval, group: size } = self.settings;
        let before = self.before.take();
        let first = key.as_ref().or(before.as_ref());
        let sources: Vec<&[Plane; 3]> = first.into_iter().chain(&group).collect();
        let has_filter = size > 1 && !group.is_empty();
        if has_filter && first.is_none() {
            return Err(Error::Unsupported("a group without a key frame"));
        }
        let header = FrameHeader::simple_key_frame(&self.sequence, q_index)?;
        let step = recon::Quantizers::new(&header, q_index, recon::LAMBDA).step();
        let bit_depth = self.sequence.bit_depth.into();
        let mut weights = Vec::new();
        if has_filter {
            let pictures: Vec<&Plane> = sources.iter().map(|planes| &planes[0]).collect();
            let mut device = self.device();
            let motion = device.as_mut().map(|passes| &mut passes.motion);
            weights = importance::weights(&pictures, &steps, bit_depth, step, motion)?;
        }
        // A picture without noise
        let device = self.device.clone();
        let clean = |picture: usize| {
            let range = if picture == 0 { KEY_FILTER_RANGE } else { FILTER_RANGE };
            denoise::filter(
                &sources,
                picture,
                range,
                bit_depth,
                step,
                |reference, source, lambda| {
                    let mut device = device.as_deref().map(lock);
                    let pass = device.as_mut().map(|passes| &mut passes.motion);
                    Search::new(reference, source, lambda, 1, pass)
                },
            )
        };
        let clean_key = if has_filter && key.is_some() { Some(clean(0)?) } else { None };
        let clean_later = || -> Result<Vec<Option<[Plane; 3]>>> {
            // Those that many others need
            let needs_it = |step: &&Step| has_filter && step.level < FILTERED_LEVELS;
            let mut cleaned = vec![None; sources.len()];
            for step in steps.iter().filter(needs_it) {
                cleaned[step.offset] = Some(clean(step.offset)?);
            }
            Ok(cleaned)
        };
        let task = |picture: usize, source, order_hint, is_reference, other: i32| {
            let boost =
                weights.get(picture).map_or(other, |weight| (weight * WEIGHT_BOOST).round() as i32);
            let q_index = (q_index - boost).max(1);
            Task { source, q_index, order_hint, is_reference }
        };
        let mut encoded = Vec::new();
        // The key frame does not keep all processors busy.
        let cleaned = std::thread::scope(|scope| {
            let Some(key) = &key else { return clean_later() };
            let later = scope.spawn(clean_later);
            let is_copied = size == 1 && key_interval != 1;
            let boost = if is_copied { KEY_FRAME_BOOST } else { 0 };
            let key = clean_key.as_ref().unwrap_or(key);
            encoded.extend(self.encode_frames(&[task(0, key, 0, true, boost)])?);
            later.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })?;
        let first = self.next_shown;
        let tasks: Vec<Task> = steps
            .iter()
            .map(|&Step { offset, is_reference, .. }| {
                let order_hint = first + offset as i32 - 1;
                let source = cleaned.get(offset).and_then(|clean| clean.as_ref());
                let source = source.unwrap_or(&group[offset - 1]);
                task(offset, source, order_hint, is_reference, 0)
            })
            .collect();
        // Those after a frame that is no reference do not need it.
        for tasks in tasks.chunk_by(|before, _| !before.is_reference) {
            encoded.extend(self.encode_frames(tasks)?);
        }
        self.before = group.pop().or(key).or(before);
        Ok(encoded)
    }

    /// The slot that a new reference replaces: an empty one, or that of the first picture
    fn oldest_slot(&self) -> usize {
        let hint = |i: &usize| self.slots[*i].as_ref().map_or(-1, |slot| slot.order_hint);
        (0..SLOTS).min_by_key(hint).unwrap_or(0)
    }

    /// The header of a frame, without in-loop filters. `next_shown` is the first picture that is
    /// not shown before it.
    fn header(&self, task: &Task, next_shown: i32) -> Result<FrameHeader> {
        let seq = &self.sequence;
        if task.order_hint == 0 {
            return Ok(FrameHeader::simple_key_frame(seq, task.q_index)?);
        }
        let mut header = FrameHeader::simple_inter_frame(seq, task.q_index, task.order_hint)?;
        header.refresh_frame_flags = if task.is_reference { 1 << self.oldest_slot() } else { 0 };
        header.immediate_output = task.order_hint == next_shown;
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
        let first = parsed(&header.write_inter_frame(seq)?)?;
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
        let frame = CodedFrame::of_encoder(seq, &header, ParsedFrame::new(seq, &header));
        let shown = av2_decoder::reconstruct(&frame, &refs, &mut |_, _| ())?.picture;
        let planes: [Plane; 3] = std::array::from_fn(|i| shown.planes[i].clone());
        let errors = std::array::from_fn(|i| filters::squared_errors(&planes[i], &task.source[i]));
        Ok(Some((data, planes, errors)))
    }

    fn device(&self) -> Option<MutexGuard<'_, Passes>> {
        self.device.as_deref().map(lock)
    }

    /// Codes frames at the same time. All but the last are no references.
    fn encode_frames(&mut self, tasks: &[Task]) -> Result<Vec<Encoded>> {
        // References are shown as soon as all pictures before them are.
        let mut next_shown = self.next_shown;
        let mut with_next = Vec::new();
        for task in tasks {
            with_next.push((task, next_shown));
            let is_known = |hint: i32| self.slots.iter().flatten().any(|s| s.order_hint == hint);
            if task.order_hint == next_shown {
                next_shown += 1;
                while is_known(next_shown) {
                    next_shown += 1;
                }
            }
        }
        let this = &*self;
        // These threads are not those of rayon: one of them could wait for the device in the middle
        // of the work of another that has it.
        let coded: Vec<Result<Coded>> = match &with_next[..] {
            [(task, next_shown)] => vec![this.code(task, *next_shown)],
            _ => std::thread::scope(|scope| {
                let start = |&(task, next)| scope.spawn(move || this.code(task, next));
                let threads: Vec<_> = with_next.iter().map(start).collect();
                let join = |thread: std::thread::ScopedJoinHandle<_>| {
                    thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                };
                threads.into_iter().map(join).collect()
            }),
        };
        tasks.iter().zip(coded).map(|(task, coded)| self.finish_frame(task, coded?)).collect()
    }

    /// Finds the best way to code a frame.
    fn code(&self, task: &Task, next_shown: i32) -> Result<Coded> {
        let seq = self.sequence.clone();
        let bit_depth = seq.bit_depth.into();
        let source = task.source;
        let is_key = task.order_hint == 0;
        let mut header = self.header(task, next_shown)?;
        // The parser prepares for the filter. The strengths do not change the symbols.
        header.cdef = Some(CdefParams {
            damping: 3,
            on_skip_txfm: true,
            strengths: vec![Default::default()],
        });
        let header = Arc::new(header);
        let base = header.quant.base_q_idx;
        let quant = recon::Quantizers::new(&header, base, recon::LAMBDA);
        let lambda = quant.lambda.sqrt();
        let tip_reference;
        let mut tip_planes: Option<[Plane; 3]> = None;
        let mut inter = match &header.inter {
            Some(inter) => {
                let step = if inter.mv_precision > QUARTER_SAMPLE { 1 } else { 2 };
                let mut sources = Vec::new();
                for (&slot, distance) in inter.ref_frame_idx.iter().zip(inter.frame_distance) {
                    let slot = self.slots[usize::from(slot)].as_ref();
                    let slot = slot.ok_or(Error::Unsupported("a missing reference"))?;
                    let mut device = self.device();
                    let pass = device.as_mut().map(|passes| &mut passes.motion);
                    let search = Search::new(&slot.reference, &source[0], lambda, step, pass)?;
                    sources.push(analysis::Source {
                        search,
                        planes: &slot.picture.planes,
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
                Some(analysis::Inter { sources, candidates, closest, has_tip, tip: None, step })
            }
            None => None,
        };

        if let Some(inter) = inter.as_mut().filter(|inter| inter.has_tip) {
            let interpolated = |i: usize| inter.interpolated(i, &source[i], bit_depth);
            let luma = interpolated(0);
            tip_reference = Reference::new(&luma, bit_depth);
            if self.device.is_some() {
                tip_planes = Some([luma, interpolated(1), interpolated(2)]);
            }
            let mut device = self.device();
            let pass = device.as_mut().map(|passes| &mut passes.motion);
            inter.tip = Some(Search::new(&tip_reference, &source[0], lambda, inter.step, pass)?);
        }
        let analysis = analysis::Analysis::new(source, bit_depth, &quant, inter.as_ref());
        let known = match (self.device.as_deref(), &inter) {
            (Some(device), Some(inter)) => Some(plan::superblocks(
                |input| Ok(lock(device).plan.run(input)?),
                inter,
                source,
                bit_depth,
                &quant,
                tip_planes.as_ref(),
            )?),
            (Some(device), None) => Some(plan::key_superblocks(
                |input| Ok(lock(device).plan.run(input)?),
                |input| Ok(lock(device).trial.run(input)?),
                source,
                bit_depth,
                &quant,
            )?),
            _ => None,
        };
        let clock = std::time::Instant::now();
        let (trees, planes) = analysis.frame(known);
        eprintln!("frame {} {:?}", task.order_hint, clock.elapsed());
        let size = (source[0].width, source[0].height);
        let mut coder = coder::Coder::new(size, header.inter.as_ref());
        trees.iter().for_each(|tree| coder.superblock(tree));
        let symbols = coder.finish();
        let (tile, parsed) = symbols.encode(&seq, &header, self.decoder.refs(), 0)?;
        let frame = CodedFrame::of_encoder(&seq, &header, parsed);
        let (header, mut filtered, errors) = {
            let mut device = self.device();
            let pass = device.as_mut().map(|passes| &mut passes.filter);
            filters::choose(pass, &frame, &planes, source)?
        };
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
        if !task.is_reference
            && let Some((tip, tip_planes, tip_errors)) = self.interpolated(task, &header)?
            && quant.frame_cost(tip_errors, tip.len()) < quant.frame_cost(errors, data.len())
        {
            (data, planes) = (tip, tip_planes);
            filtered = planes.clone();
        }
        Ok(Coded { data, planes, filtered })
    }

    /// Lets the decoder follow, and remembers a reference.
    fn finish_frame(&mut self, task: &Task, coded: Coded) -> Result<Encoded> {
        let Coded { data, planes, mut filtered } = coded;
        let is_key = task.order_hint == 0;
        let slot = if is_key { 0 } else { self.oldest_slot() };
        let mut shown = Vec::new();
        for obu in ObuIter::new(&data) {
            let planes = || std::mem::take(&mut filtered).into();
            shown.extend(self.decoder.decode_known(&obu?, planes)?);
        }
        let own = |picture: &Arc<Frame>| picture.order_hint == task.order_hint;
        let stored = || {
            let reference = self.decoder.reference(slot).filter(|_| task.is_reference);
            reference.map(|reference| reference.picture.clone())
        };
        let picture = stored().or_else(|| shown.iter().find(|picture| own(picture)).cloned());
        let picture = picture.ok_or(Error::Unsupported("a frame that is not shown"))?;
        if let Some(last) = shown.last() {
            self.next_shown = last.order_hint + 1;
        }
        if is_key {
            self.slots = Default::default();
        }
        if task.is_reference {
            let reference = Reference::new(&picture.planes[0], self.sequence.bit_depth.into());
            let order_hint = task.order_hint;
            self.slots[slot] = Some(Slot { order_hint, picture: picture.clone(), reference });
        }
        Ok(Encoded { data, is_key, order_hint: task.order_hint, planes, picture })
    }
}
