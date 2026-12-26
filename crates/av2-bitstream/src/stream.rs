//! The order of decoding and output: OBUs, reference frame slots and the output
//! processes of section 7.21.
//!
//! Symbols are independent of the samples of other frames, so a [`StreamParser`]
//! can run ahead of the reconstruction. They depend on the symbols of only a few other
//! frames, so threads can decode those of several frames at the same time.
use crate::block::FramePool;
use crate::film_grain::GrainModels;
use crate::inter_header::{
    HeaderContext, InterHeader, RefSymbols, SharedMotion, SharedSymbols, TipFrameMode,
    NUM_REF_FRAMES, RESTRICTED,
};
use crate::motion::SHARED_ROWS;
use crate::multi_frame::MultiFrameHeaders;
use crate::sequence::ceil_log2;
use crate::tile_data::{parse_tile, TileContext};
use crate::{
    slice_rows, BitReader, Cdfs, Error, FilmGrain, FrameHeader, FrameType, MotionDeriver, Obu,
    ObuType, ParsedFrame, RefFrame, RefSlots, Result, SavedMotion, SavedRows, SequenceHeader,
    TileData, TileGroup,
};
use rayon::prelude::*;
use std::cell::Cell;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

/// A frame whose symbols are decoded.
#[derive(Clone, Debug)]
pub struct CodedFrame {
    /// Different for each frame of a stream.
    pub id: u64,
    pub sequence: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    pub parsed: ParsedFrame,
    /// The reference slots before this frame changes them.
    pub refs: RefSlots,
    motion: Arc<MotionSource>,
    pool: FramePool,
}

/// The owner of a [`SharedMotion`]. If it never gets a value, others must not wait for it.
#[derive(Debug)]
struct MotionSource(Arc<SharedMotion>);

impl Drop for MotionSource {
    fn drop(&mut self) {
        self.abandon();
    }
}

impl MotionSource {
    fn abandon(&self) {
        // This does nothing if there is a value.
        self.0 .0.iter().for_each(|slice| drop(slice.set(None)));
    }
}

impl Drop for CodedFrame {
    fn drop(&mut self) {
        self.pool.put(std::mem::take(&mut self.parsed));
    }
}

/// The frame that `ref_frame_idx[index]` refers to.
fn reference<'a>(h: &FrameHeader, refs: &'a RefSlots, index: usize) -> Option<&'a Arc<RefFrame>> {
    let slot = *h.inter.as_ref()?.ref_frame_idx.get(index)?;
    refs[usize::from(slot)].as_ref()
}

/// The ids of a frame and of its references in the order of `ref_frame_idx`.
#[derive(Clone, Debug)]
pub struct FrameIds {
    pub own: u64,
    pub refs: Vec<Option<u64>>,
}

impl FrameIds {
    fn new(own: u64, h: &FrameHeader, refs: &RefSlots) -> Self {
        let count = h.inter.as_ref().map_or(0, InterHeader::num_refs);
        Self { own, refs: (0..count).map(|i| Some(reference(h, refs, i)?.id)).collect() }
    }
}

impl From<&CodedFrame> for FrameIds {
    fn from(frame: &CodedFrame) -> Self {
        Self::new(frame.id, &frame.header, &frame.refs)
    }
}

impl From<&Arc<CodedFrame>> for FrameIds {
    fn from(frame: &Arc<CodedFrame>) -> Self {
        Self::from(&**frame)
    }
}

impl From<&FrameTask> for FrameIds {
    fn from(task: &FrameTask) -> Self {
        Self::new(task.id, &task.header, &task.refs)
    }
}

impl CodedFrame {
    /// The frame that `ref_frame_idx[index]` refers to.
    pub fn reference(&self, index: usize) -> Option<&Arc<RefFrame>> {
        reference(&self.header, &self.refs, index)
    }

    /// Whether blocks can have motion vectors, also for intra block copy.
    pub fn has_motion(&self) -> bool {
        self.header.inter.is_some() || self.header.intrabc.is_some()
    }

    /// Shares the stored motion of a slice with the later frames of the stream, or that there
    /// will be none because of an error. Only the first call has an effect.
    pub fn share_motion(&self, slice: usize, motion: Option<SavedMotion>) {
        let rows = slice_rows(&self.header);
        let motion = motion.map(|motion| (slice * rows / 2, Arc::new(motion)));
        let count = rows / SHARED_ROWS;
        for part in self.motion.0 .0.iter().skip(slice * count).take(count) {
            let _ = part.set(motion.clone());
        }
    }

    /// Tells the later frames that they get no more motion from this one because of an error.
    pub fn abandon_motion(&self) {
        self.motion.abandon();
    }

    /// Waits until [`CodedFrame::share_motion`] was called for all slices.
    pub fn wait_for_motion(&self) {
        for slice in &self.motion.0 .0 {
            slice.wait();
        }
    }

    /// Computes the motion field of a slice with the motion that the earlier frames share.
    /// Waits for those that matter. Returns how long that took.
    pub fn project_motion<'a>(&'a self, deriver: &MotionDeriver<'a>, slice: usize) -> Duration {
        let waited = Cell::new(Duration::ZERO);
        deriver.project(slice, |i, part| {
            let start = Instant::now();
            let motion = self.reference(i)?.motion.0.get(part)?.wait().as_ref();
            waited.set(waited.get() + start.elapsed());
            let (first, motion) = motion?;
            Some(SavedRows { motion, first: *first })
        });
        waited.get()
    }
}

/// A step of the decoding process. `F` stands for a frame.
#[derive(Debug)]
pub enum Event<F = Box<CodedFrame>> {
    Decode(F),
    /// The frame with this id is the next one to show, with this film grain.
    Show(u64, Option<FilmGrain>),
}

/// A frame whose tiles are arriving.
struct PendingFrame {
    task: FrameTask,
    tlayer_id: u8,
    mlayer_id: u8,
}

/// A frame whose symbols are not decoded yet.
#[derive(Debug)]
pub struct FrameTask {
    id: u64,
    sequence: Arc<SequenceHeader>,
    header: Arc<FrameHeader>,
    refs: RefSlots,
    pool: FramePool,
    /// The data of each tile and [`TileData::active`].
    tiles: Vec<(Vec<u8>, bool)>,
    /// Where to store what later frames need.
    symbols: SharedSymbols,
    motion: Arc<MotionSource>,
}

impl Drop for FrameTask {
    fn drop(&mut self) {
        // Later frames must not wait for a frame with errors. This does nothing after
        // the success of the task.
        let _ = self.symbols.set(None);
    }
}

impl FrameTask {
    /// Decodes the symbols. Waits for the earlier frames that they depend on, so the tasks
    /// of a stream have to start in order, or the threads could all wait for a task that
    /// has not started.
    pub fn run(self) -> Result<Box<CodedFrame>> {
        let Self { sequence: seq, header: h, refs, .. } = &self;
        let mut ccso_blocks = [None, None, None];
        for (blocks, ccso) in ccso_blocks.iter_mut().zip(&h.ccso) {
            let slot = ccso.as_ref().and_then(|ccso| ccso.reuse_blocks);
            if let Some(reference) = slot.and_then(|slot| refs[usize::from(slot)].as_ref()) {
                *blocks = Some(reference.ccso_blocks()?);
            }
        }
        let cx = TileContext {
            seq: seq.clone(),
            header: h.clone(),
            cdfs: h.initial_cdfs(seq, refs)?,
            previous_segment_ids: h.previous_segment_ids(refs)?,
            ccso_blocks,
        };
        let mut frame = Box::new(CodedFrame {
            id: self.id,
            sequence: seq.clone(),
            header: h.clone(),
            parsed: self.pool.take(seq, h),
            refs: refs.clone(),
            motion: self.motion.clone(),
            pool: self.pool.clone(),
        });
        let tiles: Vec<_> =
            self.tiles.iter().map(|(data, active)| TileData { data, active: *active }).collect();
        let ends = parse_tiles(&cx, &mut frame, &tiles)?;
        let _ = self.symbols.set(Some(ref_symbols(cx, &frame.parsed, ends)));
        Ok(frame)
    }
}

/// frame_end_update_cdf() and the part of the reference frame update process of section
/// 7.23 that concerns symbols. `ends` are the CDFs at the end of each tile.
fn ref_symbols(cx: TileContext, parsed: &ParsedFrame, mut ends: Vec<Cdfs>) -> RefSymbols {
    let (seq, h) = (&*cx.seq, &*cx.header);
    let mut cdfs = cx.cdfs;
    if h.inter.as_ref().is_none_or(|i| i.tip.mode != TipFrameMode::AsOutput && !i.is_copy) {
        let averaged_log2 = averaged_tiles_log2(h);
        if seq.enable_avg_cdf && seq.avg_cdf_type {
            ends.truncate(1 << averaged_log2);
        } else {
            ends = ends.into_iter().skip(h.context_update_tile_id as usize).take(1).collect();
        }
        if let Some(saved) = Cdfs::average(ends, averaged_log2) {
            cdfs = saved;
        }
        cdfs.finish_frame();
    }
    let segment_ids = match &h.segmentation {
        Some(_) if h.segmentation_update_map => Some(Arc::new(parsed.segment_ids())),
        Some(_) => cx.previous_segment_ids,
        None => None,
    };
    RefSymbols { cdfs, segment_ids, ccso_blocks: Arc::new(parsed.ccso_blocks.clone()) }
}

/// Decodes the headers and symbols of a stream.
#[derive(Default)]
pub struct StreamParser {
    sequence: Option<Arc<SequenceHeader>>,
    current: Option<PendingFrame>,
    refs: RefSlots,
    pool: FramePool,
    /// FrameCounter
    next_id: u64,
    /// Frames with implicit output that were not shown yet.
    hidden: Vec<u64>,
    /// FirstPictureInTU
    first_in_unit: bool,
    /// OlkRefresh if OlkEncountered
    open_loop: Option<[u32; 8]>,
    /// OlkTUOrderHint
    open_loop_hint: i32,
    grain_models: GrainModels,
    multi_frame_headers: MultiFrameHeaders,
}

impl StreamParser {
    /// The reference slots. Frames that are in none of them can be dropped.
    pub fn refs(&self) -> &RefSlots {
        &self.refs
    }

    /// Reads one OBU and decodes the symbols in it. The events have to be handled in order.
    pub fn parse(&mut self, obu: &Obu) -> Result<Vec<Event>> {
        let run = |event| match event {
            Event::Decode(task) => FrameTask::run(task).map(Event::Decode),
            Event::Show(id, grain) => Ok(Event::Show(id, grain)),
        };
        self.read(obu)?.into_iter().map(run).collect()
    }

    /// Reads one OBU, but only the headers. The tasks can run on other threads.
    pub fn read(&mut self, obu: &Obu) -> Result<Vec<Event<FrameTask>>> {
        use ObuType::*;
        let mut events = Vec::new();
        match obu.header.obu_type {
            TemporalDelimiter => self.first_in_unit = true,
            SequenceHeader => self.sequence = Some(Arc::new(crate::SequenceHeader::parse(obu)?)),
            FilmGrain => self.grain_models.update(obu.payload)?,
            QuantizationMatrix => {
                return Err(Error::Unsupported("user defined quantizer matrices"))
            }
            MultiFrameHeader => self.multi_frame_headers.update(obu.payload)?,
            Msdo => return Err(Error::Unsupported("OBU type")),
            LeadingSef | RegularSef => self.show_existing(obu, &mut events)?,
            t @ (LeadingTip | RegularTip | BridgeFrame) => {
                self.start_frame(obu, &mut events)?;
                let seq = self.sequence()?;
                let r = &mut BitReader::new(obu.payload);
                let header = Arc::new(FrameHeader::parse(r, &self.context(&seq, obu))?);
                self.add_frame(obu, &seq, header);
                if let (BridgeFrame, Some(pending)) = (t, &mut self.current) {
                    pending.task.tiles.push((Vec::new(), false));
                }
                self.finish_frame(&mut events)?;
            }
            t if t.is_tile_group() => self.tile_group(obu, &mut events)?,
            _ => {}
        }
        Ok(events)
    }

    /// Shows the frames that are left at the end of the stream.
    pub fn finish<F>(&mut self) -> Vec<Event<F>> {
        let mut events = Vec::new();
        self.flush(None, &mut events);
        events
    }

    fn sequence(&self) -> Result<Arc<SequenceHeader>> {
        self.sequence.clone().ok_or(Error::Invalid("missing sequence header"))
    }

    fn context<'a>(&'a self, seq: &'a SequenceHeader, obu: &Obu) -> HeaderContext<'a> {
        let allowed = match self.open_loop {
            Some(slots) if is_regular(obu.header.obu_type) && !self.first_in_unit => {
                slots.iter().fold(0, |all, slots| all | slots)
            }
            _ => u32::MAX,
        };
        let Self { refs, grain_models, multi_frame_headers, .. } = self;
        HeaderContext { seq, obu: obu.header, refs, allowed, grain_models, multi_frame_headers }
    }

    /// The start of frame_header_info()
    fn start_frame(&mut self, obu: &Obu, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        if self.current.take().is_some() {
            return Err(Error::Invalid("incomplete frame"));
        }
        if !self.first_in_unit {
            return Ok(());
        }
        if obu.header.obu_type == ObuType::ClosedLoopKey {
            self.open_loop = None;
            self.flush(None, events);
            // The reference specification does this after reading refresh_frame_flags.
            self.refs = Default::default();
        } else if is_regular(obu.header.obu_type) {
            if let Some(slots) = self.open_loop.take() {
                self.flush(Some(self.open_loop_hint), events);
                let allowed = slots.iter().fold(0, |all, slots| all | slots);
                for (i, slot) in self.refs.iter_mut().enumerate() {
                    let long_term =
                        slot.as_ref().is_some_and(|r| r.header.long_term_id_plus_1 != 0);
                    if allowed >> i & 1 == 0 && !long_term {
                        *slot = None;
                    }
                }
            }
        }
        Ok(())
    }

    fn show_existing(&mut self, obu: &Obu, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        self.start_frame(obu, events)?;
        let seq = self.sequence()?;
        let cx = self.context(&seq, obu);
        let r = &mut BitReader::new(obu.payload);
        cx.multi_frame_headers.select(r, seq.seq_header_id, false)?;
        let index = r.f(ceil_log2(seq.num_ref_frames.into()))? as usize;
        let frame = self.refs[index].clone().ok_or(Error::Invalid("empty reference slot"))?;
        let (id, own_hint) = (frame.id, frame.header.order_hint);
        let derived = r.flag()?;
        let hint = if derived { own_hint } else { cx.order_hint(r.f(seq.order_hint_bits)?)? };
        let grain = cx.film_grain(r)?;
        if is_regular(obu.header.obu_type) && self.open_loop.is_some() && !self.first_in_unit {
            self.open_loop_hint = hint;
        }
        self.first_in_unit = false;
        if derived {
            let ordering = self.ordering(frame_ordering(&frame));
            self.show_in_order(id, grain, ordering, events);
        } else {
            let ordering = self.ordering((hint, obu.header.mlayer_id));
            // Showing a frame at another time does not count as its output.
            let hidden = self.hidden.contains(&id);
            self.show_in_order(id, grain, ordering, events);
            if hidden && !self.hidden.contains(&id) {
                self.hidden.push(id);
            }
        }
        Ok(())
    }

    fn tile_group(&mut self, obu: &Obu, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        // is_first_tile_group
        if obu.payload.first().is_some_and(|byte| byte >> 7 != 0) {
            self.start_frame(obu, events)?;
            if matches!(obu.header.obu_type, ObuType::Switch | ObuType::RasFrame) {
                self.restrict_references(obu, events)?;
            }
        }
        let seq = self.sequence()?;
        let header = self.current.as_ref().map(|c| c.task.header.clone());
        let group = TileGroup::parse(obu, &self.context(&seq, obu), header.as_deref())?;
        if let Some(header) = group.header {
            self.add_frame(obu, &seq, header);
        }
        let pending = self.current.as_mut().ok_or(Error::Invalid("missing frame header"))?;
        let tiles = &mut pending.task.tiles;
        if group.first_tile != tiles.len() {
            self.current = None;
            return Err(Error::Invalid("tile group order"));
        }
        tiles.extend(group.tiles.iter().map(|tile| (tile.data.to_vec(), tile.active)));
        if tiles.len() == pending.task.header.tiles.count() {
            self.finish_frame(events)?;
        }
        Ok(())
    }

    /// Reads restricted_prediction_switch at the start of a switch frame. If it is set, all
    /// frames until now are shown, and later frames can only use their samples.
    fn restrict_references(&mut self, obu: &Obu, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        let seq = self.sequence()?;
        let r = &mut BitReader::new(obu.payload);
        r.flag()?;
        self.multi_frame_headers.select(r, seq.seq_header_id, false)?;
        if !r.flag()? {
            return Ok(());
        }
        for i in 0..NUM_REF_FRAMES {
            let Some(old) = self.refs[i].clone() else { continue };
            if seq.mlayer_presence(old.mlayer_id) >> obu.header.mlayer_id & 1 == 0 {
                continue;
            }
            if self.is_hidden(i) {
                let ordering = self.ordering(frame_ordering(&old));
                self.show_in_order(old.id, old.header.film_grain.clone(), ordering, events);
            }
            let mut restricted = RefFrame::clone(&old);
            Arc::make_mut(&mut restricted.header).order_hint = RESTRICTED;
            self.refs[i] = Some(Arc::new(restricted));
        }
        Ok(())
    }

    /// Handles a new frame header.
    fn add_frame(&mut self, obu: &Obu, seq: &Arc<SequenceHeader>, header: Arc<FrameHeader>) {
        let layer = usize::from(obu.header.mlayer_id);
        let shown = header.immediate_output || header.implicit_output;
        match (obu.header.obu_type, &mut self.open_loop) {
            (ObuType::ClosedLoopKey, open_loop) => *open_loop = None,
            (ObuType::OpenLoopKey, open_loop) => {
                open_loop.get_or_insert([0; 8])[layer] = header.refresh_frame_flags;
                if shown {
                    self.open_loop_hint = header.order_hint;
                }
            }
            (t, Some(slots)) if is_regular(t) && !self.first_in_unit => {
                slots[layer] |= header.refresh_frame_flags;
                if shown {
                    self.open_loop_hint = header.order_hint;
                }
            }
            _ => {}
        }
        self.first_in_unit = false;
        let id = self.next_id;
        self.next_id += 1;
        let task = FrameTask {
            id,
            sequence: seq.clone(),
            motion: Arc::new(MotionSource(Arc::new(SharedMotion::new(&header)))),
            header,
            refs: self.refs.clone(),
            pool: self.pool.clone(),
            tiles: Vec::new(),
            symbols: SharedSymbols::default(),
        };
        let (tlayer_id, mlayer_id) = (obu.header.tlayer_id, obu.header.mlayer_id);
        self.current = Some(PendingFrame { task, tlayer_id, mlayer_id });
    }

    /// The reference frame update process of section 7.23 and the output of the frame.
    fn finish_frame(&mut self, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        let pending = self.current.take().ok_or(Error::Invalid("missing frame header"))?;
        let PendingFrame { task, tlayer_id, mlayer_id } = pending;
        let h = &task.header;
        let reference = Arc::new(RefFrame {
            id: task.id,
            header: h.clone(),
            tlayer_id,
            mlayer_id,
            symbols: task.symbols.clone(),
            motion: task.motion.0.clone(),
        });
        let (id, refresh) = (task.id, h.refresh_frame_flags);
        // Only the first slot of such a frame is valid.
        let once = matches!(h.frame_type, FrameType::Key | FrameType::Switch);
        let immediate = h.immediate_output;
        events.push(Event::Decode(task));

        if reference.header.implicit_output {
            self.hidden.push(id);
        }
        let mut first = true;
        for i in (0..NUM_REF_FRAMES).filter(|i| refresh >> i & 1 != 0) {
            if self.is_hidden(i) {
                if let Some(old) = self.refs[i].clone() {
                    let ordering = self.ordering(frame_ordering(&old));
                    self.show_in_order(old.id, old.header.film_grain.clone(), ordering, events);
                }
            }
            self.refs[i] = (first || !once).then(|| reference.clone());
            first = false;
        }
        if immediate {
            let ordering = self.ordering(frame_ordering(&reference));
            self.show_in_order(id, reference.header.film_grain.clone(), ordering, events);
        }
        Ok(())
    }

    /// output_ordering()
    fn ordering(&self, (order_hint, layer): (i32, u8)) -> i64 {
        let layers = self.sequence.as_ref().map_or(1, |seq| i64::from(seq.max_mlayer_id) + 1);
        i64::from(order_hint) * layers + i64::from(layer)
    }

    /// is_frame_eligible_for_output()
    fn is_hidden(&self, slot: usize) -> bool {
        let hidden =
            |r: &Arc<RefFrame>| r.header.order_hint != RESTRICTED && self.hidden.contains(&r.id);
        self.refs[slot].as_ref().is_some_and(hidden)
    }

    fn show<F>(&mut self, id: u64, grain: Option<FilmGrain>, events: &mut Vec<Event<F>>) {
        self.hidden.retain(|&hidden| hidden != id);
        events.push(Event::Show(id, grain));
    }

    /// The hidden frames in the slots.
    fn eligible(&self) -> impl Iterator<Item = (i64, Arc<RefFrame>)> + '_ {
        let slots = (0..NUM_REF_FRAMES).filter(|&i| self.is_hidden(i));
        slots.filter_map(|i| self.refs[i].clone()).map(|r| (self.ordering(frame_ordering(&r)), r))
    }

    /// The output frame buffers process: shows a frame, the hidden ones before it,
    /// and those that follow without a gap.
    fn show_in_order(
        &mut self,
        id: u64,
        grain: Option<FilmGrain>,
        ordering: i64,
        events: &mut Vec<Event<FrameTask>>,
    ) {
        loop {
            let earlier = self.eligible().filter(|(o, _)| *o < ordering).min_by_key(|(o, _)| *o);
            let Some((_, frame)) = earlier else { break };
            self.show(frame.id, frame.header.film_grain.clone(), events);
        }
        self.show(id, grain, events);
        for next in ordering + 1.. {
            let frames: Vec<_> = self.eligible().filter(|(o, _)| *o == next).collect();
            if frames.is_empty() {
                break;
            }
            for (_, frame) in frames {
                if self.hidden.contains(&frame.id) {
                    self.show(frame.id, frame.header.film_grain.clone(), events);
                }
            }
        }
    }

    /// The flush implicit output frames process.
    fn flush<F>(&mut self, limit: Option<i32>, events: &mut Vec<Event<F>>) {
        loop {
            let below = |r: &RefFrame| limit.is_none_or(|limit| r.header.order_hint < limit);
            let next = self.eligible().filter(|(_, r)| below(r)).min_by_key(|(o, _)| *o);
            let Some((_, frame)) = next else { break };
            self.show(frame.id, frame.header.film_grain.clone(), events);
        }
    }
}

/// Parses the tiles of a frame. Returns the CDFs at the end of each tile.
fn parse_tiles(cx: &TileContext, frame: &mut CodedFrame, tiles: &[TileData]) -> Result<Vec<Cdfs>> {
    /// Each thread needs memory for a whole frame.
    const MAX_THREADS: usize = 8;
    /// Sharing smaller frames takes longer than parsing them.
    const MIN_BYTES: usize = 4096;
    /// Copying the results together costs more than it gains if there are enough other frames
    /// to parse at the same time.
    const MAX_FRAMES: usize = 2;
    struct Parsing<'a>(&'a AtomicUsize);
    impl Drop for Parsing<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let counter = frame.pool.parsing.clone();
    let frames = counter.fetch_add(1, Ordering::Relaxed) + 1;
    let _parsing = Parsing(&counter);
    let threads = (rayon::current_num_threads() / frames).min(MAX_THREADS).min(tiles.len());
    if threads <= 1
        || frames > MAX_FRAMES
        || tiles.iter().map(|tile| tile.data.len()).sum::<usize>() < MIN_BYTES
    {
        let tiles = tiles.iter().enumerate();
        return tiles.map(|(i, &tile)| parse_tile(cx, i, tile, &mut frame.parsed)).collect();
    }

    let (seq, h) = (&*frame.sequence, &*frame.header);
    let next = AtomicUsize::new(0);
    // Every thread takes the next tile until none is left.
    let pool = &frame.pool;
    let parse = |_| {
        let mut parsed = pool.take(seq, h);
        let mut found = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(&tile) = tiles.get(i) else { return Ok((parsed, found)) };
            let start = parsed.list_ends();
            let cdfs = parse_tile(cx, i, tile, &mut parsed)?;
            found.push((i, start..parsed.list_ends(), cdfs));
        }
    };
    let parts: Vec<_> = (0..threads).into_par_iter().map(parse).collect::<Result<_>>()?;
    let mut order = Vec::with_capacity(tiles.len());
    for (parsed, found) in parts {
        let parsed = Arc::new(parsed);
        order.extend(found.into_iter().map(|(i, part, cdfs)| (i, part, cdfs, parsed.clone())));
    }
    order.sort_by_key(|(i, ..)| *i);
    let mut ends = Vec::with_capacity(tiles.len());
    for (i, part, cdfs, parsed) in order {
        let bounds = h.tiles.bounds(i, h.mi_rows, h.mi_cols);
        frame.parsed.add_tile((seq, h), &parsed, bounds, part);
        ends.push(cdfs);
        if let Ok(parsed) = Arc::try_unwrap(parsed) {
            frame.pool.put(parsed);
        }
    }
    Ok(ends)
}

fn frame_ordering(frame: &RefFrame) -> (i32, u8) {
    (frame.header.order_hint, frame.mlayer_id)
}

/// numLog2 of exit_symbol()
fn averaged_tiles_log2(h: &FrameHeader) -> u32 {
    h.tiles.count().ilog2().min(3)
}

/// IsRegular
fn is_regular(t: ObuType) -> bool {
    use ObuType::*;
    matches!(
        t,
        OpenLoopKey | RegularTileGroup | RegularTip | RegularSef | Switch | RasFrame | BridgeFrame
    )
}
