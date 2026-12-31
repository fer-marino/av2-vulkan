//! The order of decoding and output: OBUs, reference frame slots and the output
//! processes of section 7.21.
//!
//! Symbols are independent of the samples of other frames, so a [`StreamParser`]
//! can run ahead of the reconstruction. They depend on the symbols of only a few other
//! frames, so threads can decode those of several frames at the same time.
use crate::block::FramePool;
use crate::content_interpretation::{ColorInfo, ContentInterpretation, TimingInfo};
use crate::film_grain::GrainModels;
use crate::inter_header::{
    HeaderContext, InterHeader, NUM_REF_FRAMES, RESTRICTED, RefSymbols, SharedMotion,
    SharedSymbols, TipFrameMode,
};
use crate::multi_frame::MultiFrameHeaders;
use crate::sequence::ceil_log2;
use crate::symbol::SymbolDecoder;
use crate::tile_data::{TileContext, parse_tile};
use crate::{
    BitReader, Cdfs, Error, FilmGrain, FrameHeader, FrameType, MotionDeriver, Obu, ObuType,
    ParsedFrame, RefFrame, RefSlots, Result, SLICE_ROWS, SavedMotion, SavedRows, SequenceHeader,
    TileData, TileGroup,
};
use rayon::prelude::*;
use std::cell::Cell;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

/// A frame whose symbols are decoded.
#[derive(Clone, Debug)]
pub struct CodedFrame {
    /// Different for each frame of a stream.
    pub id: u64,
    pub sequence: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    pub color: ColorInfo,
    pub timing: Option<TimingInfo>,
    pub sar: Option<(u32, u32)>,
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
        self.0.0.iter().for_each(|slice| drop(slice.set(None)));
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
    /// A frame that an encoder knows without a stream. Its references are missing.
    pub fn of_encoder(
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        parsed: ParsedFrame,
    ) -> Self {
        Self {
            id: 0,
            sequence: seq.clone(),
            header: header.clone(),
            color: Default::default(),
            timing: None,
            sar: None,
            parsed,
            refs: Default::default(),
            motion: Arc::new(MotionSource(Arc::new(SharedMotion::new(header)))),
            pool: FramePool::default(),
        }
    }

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
        let _ = self.motion.0.0[slice].set(motion);
    }

    /// Tells the later frames that they get no more motion from this one because of an error.
    pub fn abandon_motion(&self) {
        self.motion.abandon();
    }

    /// Waits until [`CodedFrame::share_motion`] was called for all slices.
    pub fn wait_for_motion(&self) {
        for slice in &self.motion.0.0 {
            slice.wait();
        }
    }

    /// Computes the motion field of a slice with the motion that the earlier frames share.
    /// Waits for those that matter. Returns how long that took.
    pub fn project_motion<'a>(&'a self, deriver: &MotionDeriver<'a>, slice: usize) -> Duration {
        let waited = Cell::new(Duration::ZERO);
        deriver.project(slice, |i| {
            let start = Instant::now();
            let motion = self.reference(i)?.motion.0.get(slice)?.wait().as_ref();
            waited.set(waited.get() + start.elapsed());
            Some(SavedRows { motion: motion?, first: slice * SLICE_ROWS / 2 })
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
#[derive(Clone)]
struct PendingFrame {
    task: FrameTask,
    header_bits: usize,
    tlayer_id: u8,
    mlayer_id: u8,
}

/// A frame whose symbols are not decoded yet.
#[derive(Clone, Debug)]
pub struct FrameTask {
    id: u64,
    sequence: Arc<SequenceHeader>,
    header: Arc<FrameHeader>,
    color: ColorInfo,
    timing: Option<TimingInfo>,
    sar: Option<(u32, u32)>,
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
    pub fn is_key_frame(&self) -> bool {
        self.header.frame_type == FrameType::Key
    }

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
            color: self.color,
            timing: self.timing,
            sar: self.sar,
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

/// Default maximum allowed frame area in luma pixels (16384 x 9216).
pub const DEFAULT_MAX_FRAME_PIXELS: u64 = 16384 * 9216;

/// Decodes the headers and symbols of a stream.
#[derive(Clone)]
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
    content_info: [ContentInterpretation; 8],
    max_frame_pixels: u64,
}

impl Default for StreamParser {
    fn default() -> Self {
        Self {
            sequence: None,
            current: None,
            refs: RefSlots::default(),
            pool: FramePool::default(),
            next_id: 0,
            hidden: Vec::new(),
            first_in_unit: false,
            open_loop: None,
            open_loop_hint: 0,
            grain_models: GrainModels::default(),
            multi_frame_headers: MultiFrameHeaders::default(),
            content_info: [ContentInterpretation::default(); 8],
            max_frame_pixels: DEFAULT_MAX_FRAME_PIXELS,
        }
    }
}

impl StreamParser {
    /// Sets the maximum allowed frame area in luma pixels. `0` resets to
    /// [`DEFAULT_MAX_FRAME_PIXELS`].
    pub fn set_max_frame_pixels(&mut self, max_pixels: u64) {
        self.max_frame_pixels = if max_pixels == 0 { DEFAULT_MAX_FRAME_PIXELS } else { max_pixels };
    }

    fn check_size(&self, width: u32, height: u32) -> Result<()> {
        if u64::from(width) * u64::from(height) > self.max_frame_pixels {
            return Err(Error::Invalid("frame size exceeds limit"));
        }
        Ok(())
    }

    /// Puts a reference into a slot, for an encoder that codes frames out of order.
    pub fn set_reference(&mut self, slot: usize, reference: Arc<RefFrame>) {
        self.refs[slot] = Some(reference);
    }

    /// Sets the number of the next frame, which no other frame may have.
    pub fn set_next_id(&mut self, id: u64) {
        self.next_id = id;
    }

    /// The reference slots. Frames that are in none of them can be dropped.
    pub fn refs(&self) -> &RefSlots {
        &self.refs
    }

    /// Reads the header of a tile group or a TIP frame that could follow, for an encoder.
    pub fn peek_header(&self, obu: &Obu) -> Result<FrameHeader> {
        let seq = self.sequence()?;
        let r = &mut BitReader::new(obu.payload);
        let is_tip = obu.header.obu_type == ObuType::RegularTip;
        if !is_tip && (!obu.header.obu_type.is_tile_group() || !r.flag()?) {
            return Err(Error::Invalid("not the start of a frame"));
        }
        FrameHeader::parse(r, &self.context(&seq, obu))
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
            SequenceHeader => {
                let seq = crate::SequenceHeader::parse(obu)?;
                self.check_size(seq.max_frame_width, seq.max_frame_height)?;
                self.sequence = Some(Arc::new(seq));
            }
            FilmGrain => self.grain_models.update(obu.payload)?,
            ContentInterpretation => {
                let ci = crate::ContentInterpretation::parse(obu.payload)?;
                self.content_info[usize::from(obu.header.mlayer_id)] = ci;
            }
            QuantizationMatrix => {
                return Err(Error::Unsupported("user defined quantizer matrices"));
            }
            MultiFrameHeader => self.multi_frame_headers.update(obu.payload)?,
            Msdo => return Err(Error::Unsupported("OBU type")),
            LeadingSef | RegularSef => self.show_existing(obu, &mut events)?,
            t @ (LeadingTip | RegularTip | BridgeFrame) => {
                self.start_frame(obu, &mut events)?;
                let seq = self.sequence()?;
                let r = &mut BitReader::new(obu.payload);
                let header = Arc::new(FrameHeader::parse(r, &self.context(&seq, obu))?);
                self.add_frame(obu, &seq, header, 0)?;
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
        } else if is_regular(obu.header.obu_type)
            && let Some(slots) = self.open_loop.take()
        {
            self.flush(Some(self.open_loop_hint), events);
            let allowed = slots.iter().fold(0, |all, slots| all | slots);
            for (i, slot) in self.refs.iter_mut().enumerate() {
                let long_term = slot.as_ref().is_some_and(|r| r.header.long_term_id_plus_1 != 0);
                if allowed >> i & 1 == 0 && !long_term {
                    *slot = None;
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
        if index >= usize::from(seq.num_ref_frames) {
            return Err(Error::Invalid("show_existing"));
        }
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
        let current = self.current.as_ref().map(|c| (c.task.header.clone(), c.header_bits));
        let group = TileGroup::parse(
            obu,
            &self.context(&seq, obu),
            current.as_ref().map(|(h, bits)| (&**h, *bits)),
        )?;
        #[cfg(test)]
        tests::write_header_again(obu, &seq, &group);
        if let Some(header) = group.header {
            self.add_frame(obu, &seq, header, group.header_bits)?;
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
    fn add_frame(
        &mut self,
        obu: &Obu,
        seq: &Arc<SequenceHeader>,
        header: Arc<FrameHeader>,
        header_bits: usize,
    ) -> Result<()> {
        self.check_size(header.width, header.height)?;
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
        let ci = self.content_info[layer];
        let task = FrameTask {
            id,
            sequence: seq.clone(),
            motion: Arc::new(MotionSource(Arc::new(SharedMotion::new(&header)))),
            header,
            color: ci.color,
            timing: ci.timing,
            sar: ci.sar,
            refs: self.refs.clone(),
            pool: self.pool.clone(),
            tiles: Vec::new(),
            symbols: SharedSymbols::default(),
        };
        let (tlayer_id, mlayer_id) = (obu.header.tlayer_id, obu.header.mlayer_id);
        self.current = Some(PendingFrame { task, header_bits, tlayer_id, mlayer_id });
        Ok(())
    }

    /// The reference frame update process of section 7.23 and the output of the frame.
    fn finish_frame(&mut self, events: &mut Vec<Event<FrameTask>>) -> Result<()> {
        let pending = self.current.take().ok_or(Error::Invalid("missing frame header"))?;
        let PendingFrame { task, tlayer_id, mlayer_id, .. } = pending;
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

        if reference.header.implicit_output && refresh != 0 {
            self.hidden.push(id);
        }
        let mut first = true;
        for i in (0..NUM_REF_FRAMES).filter(|i| refresh >> i & 1 != 0) {
            if self.is_hidden(i)
                && let Some(old) = self.refs[i].clone()
            {
                let ordering = self.ordering(frame_ordering(&old));
                self.show_in_order(old.id, old.header.film_grain.clone(), ordering, events);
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

/// Parses one tile. Returns the CDFs at its end.
fn read_tile(cx: &TileContext, i: usize, tile: TileData, out: &mut ParsedFrame) -> Result<Cdfs> {
    #[cfg(test)]
    tests::write_again(cx, i, tile);
    let symbols = SymbolDecoder::new(tile.data, !cx.header.disable_cdf_update);
    Ok(parse_tile(cx, i, symbols, tile.active, out)?.0)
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
        return tiles.map(|(i, &tile)| read_tile(cx, i, tile, &mut frame.parsed)).collect();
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
            let cdfs = read_tile(cx, i, tile, &mut parsed)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol_writer::{Recorder, Replay};
    use crate::{
        ChromaFormat, FrameType, ObuIter, QuantParams, RefSlots, SequenceHeader, SuperblockSize,
        Symbols, TileEncoder, TileInfo, encode_tile,
    };

    /// Checks that the encoder makes the same tile data from the same symbols.
    pub fn write_again(cx: &TileContext, i: usize, tile: TileData) {
        if cx.header.inter.as_ref().is_some_and(|inter| inter.is_copy) {
            return; // without any data
        }
        let update_cdfs = !cx.header.disable_cdf_update;
        let mut out = FramePool::default().take(&cx.seq, &cx.header);
        let symbols = SymbolDecoder::new(tile.data, update_cdfs);
        let recorder = Recorder { symbols, values: Vec::new() };
        let (ends, recorder) = parse_tile(cx, i, recorder, tile.active, &mut out).unwrap();
        let replay = Replay::new(&recorder.values, update_cdfs);
        let mut out = FramePool::default().take(&cx.seq, &cx.header);
        let (new_ends, replay) = parse_tile(cx, i, replay, tile.active, &mut out).unwrap();
        assert!(ends == new_ends);
        assert!(tile.data == replay.into_data(), "tile data differs");
    }

    /// Checks that the encoder makes the same frame header, if it uses only the syntax that the
    /// encoder knows.
    pub fn write_header_again(obu: &Obu, seq: &SequenceHeader, group: &TileGroup) {
        let Some(header) = &group.header else { return };
        let is_key = obu.header.obu_type == ObuType::ClosedLoopKey;
        if !is_key || group.tiles.len() < header.tiles.count() {
            return;
        }
        match header.write_key_frame(seq) {
            Ok(mut written) => {
                let tiles: Vec<_> = group.tiles.iter().map(|tile| tile.data.to_vec()).collect();
                crate::write_tiles(header, &mut written, &tiles);
                assert!(written == obu.payload, "frame header differs");
                FRAME_HEADERS.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => println!("{e}"),
        }
    }

    static FRAME_HEADERS: AtomicUsize = AtomicUsize::new(0);

    /// A fixed sequence of symbol values, for encoding a tile by hand.
    struct Fixed(std::collections::VecDeque<usize>);
    impl Symbols for Fixed {
        fn symbol<const LEN: usize>(&mut self, _cdf: &mut [u16; LEN]) -> usize {
            self.0.pop_front().expect("answers left")
        }
        fn bit(&mut self) -> bool {
            self.0.pop_front().expect("answers left") != 0
        }
        fn finish(&self) -> Result<()> {
            assert!(self.0.is_empty(), "answers left over");
            Ok(())
        }
    }

    /// A 64x64 key-frame header with one tile, no filters and no segmentation.
    fn key_header_64() -> FrameHeader {
        FrameHeader {
            frame_type: FrameType::Key,
            immediate_output: true,
            implicit_output: false,
            order_hint: 0,
            long_term_id_plus_1: 0,
            refresh_frame_flags: 0xff,
            width: 64,
            height: 64,
            mi_cols: 16,
            mi_rows: 16,
            superblock_size: SuperblockSize::Sb64,
            allow_screen_content_tools: false,
            intrabc: None,
            force_integer_mv: false,
            disable_cdf_update: false,
            tiles: TileInfo::single(SuperblockSize::Sb64),
            context_update_tile_id: 0,
            tile_size_bytes: 4,
            quant: QuantParams { base_q_idx: 100, dc_delta: [0; 3], ac_delta: [0; 3], max_q: 255 },
            segmentation: None,
            segmentation_update_map: false,
            segmentation_temporal_update: false,
            qm: None,
            delta_q_present: false,
            delta_q_res: 0,
            coded_lossless: false,
            lossless: [false; 16],
            allow_tcq: false,
            allow_parity_hiding: false,
            deblock: [false; 4],
            deblock_delta_q: [0; 4],
            gdf: None,
            cdef: None,
            lr: Default::default(),
            num_filter_classes: 0,
            subclass_lookup: None,
            ccso: [None, None, None],
            ccso_luma_size_log2: 6,
            tx_mode_select: false,
            reduced_tx_set: 0,
            film_grain: None,
            inter: None,
        }
    }

    #[test]
    fn encoded_tile_decodes_to_the_same_symbols() {
        let seq = SequenceHeader::simple((64, 64), 8, ChromaFormat::Yuv420);
        let header = key_header_64();
        // partition, modes, txb_skip=0, eob 0, base 0, sign 0, chroma skips
        let answers: Vec<usize> = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1];
        let (tile, _ends) = encode_tile(
            &seq,
            &header,
            0,
            true,
            TileEncoder::new(true, Fixed(answers.clone().into())),
        )
        .unwrap();
        // Decode the tile and record the symbols.
        let refs: RefSlots = std::array::from_fn(|_| None);
        let cx = TileContext {
            seq: std::sync::Arc::new(seq.clone()),
            header: std::sync::Arc::new(header.clone()),
            cdfs: header.initial_cdfs(&seq, &refs).unwrap(),
            previous_segment_ids: header.previous_segment_ids(&refs).unwrap(),
            ccso_blocks: [None, None, None],
        };
        let mut out = FramePool::default().take(&seq, &header);
        let recorder = Recorder { symbols: SymbolDecoder::new(&tile, true), values: Vec::new() };
        let (_ends, recorder) = parse_tile(&cx, 0, recorder, true, &mut out).unwrap();
        assert!(
            recorder.values[..answers.len()]
                .iter()
                .map(|&v| v as usize)
                .eq(answers.iter().copied())
        );
    }

    /// Writes a one-tile stream to target/tile-test.obu, for cross-checking with AVM:
    /// cargo test -p av2-bitstream --lib write_tile_test -- --ignored
    #[test]
    #[ignore]
    fn write_tile_test() {
        let seq = SequenceHeader::simple((64, 64), 8, ChromaFormat::Yuv420);
        let header = key_header_64();
        // One luma coefficient (eob=1, base value 1, sign 0), chroma skipped.
        let answers: Vec<usize> = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1];
        let (tile, _ends) =
            encode_tile(&seq, &header, 0, true, TileEncoder::new(true, Fixed(answers.into())))
                .unwrap();
        let mut payload = header.write_key_frame(&seq).unwrap();
        crate::write_tiles(&header, &mut payload, std::slice::from_ref(&tile));
        let mut out = crate::write_obu(ObuType::SequenceHeader, &seq.write().unwrap());
        out.extend(crate::write_obu(ObuType::ClosedLoopKey, &payload));
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/tile-test.obu"), &out)
            .unwrap();
    }

    #[test]
    fn writes_the_tiles_of_the_reference_encoder() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data");
        let files = [data.to_string(), format!("{data}/inter")]
            .into_iter()
            .flat_map(|directory| std::fs::read_dir(directory).unwrap())
            .map(|file| file.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "obu"));
        let (mut count, mut headers) = (0, 0);
        for path in files {
            let stream = std::fs::read(path).unwrap();
            let mut parser = StreamParser::default();
            for obu in ObuIter::new(&stream) {
                let obu = obu.unwrap();
                let written = match obu.header.obu_type {
                    ObuType::SequenceHeader => SequenceHeader::parse(&obu).unwrap().write(),
                    _ => Err(Error::Unsupported("other OBU")),
                };
                parser.parse(&obu).unwrap();
                if let Ok(written) = written {
                    assert_eq!(written, obu.payload);
                    headers += 1;
                }
            }
            count += 1;
        }
        println!("{headers} sequence headers, {FRAME_HEADERS:?} frame headers");
        assert!(count > 20 && headers > 20);
    }

    /// Rewrites `bit_depth_idc` in a sequence header payload (`1` = 8-bit, `0` = 10-bit,
    /// `2` = 12-bit) and returns the new payload with trailing bits.
    fn rewrite_seq_bit_depth(payload: &[u8], new_idc: u32) -> Vec<u8> {
        let mut r = BitReader::new(payload);
        let _seq_header_id = r.uvlc().unwrap();
        let _profile_idc = r.f(5).unwrap();
        let single = r.flag().unwrap();
        let level_idx = r.f(5).unwrap();
        if level_idx > 3 && !single {
            let _tier = r.flag().unwrap();
        }
        let _chroma_idc = r.uvlc().unwrap();
        let idc_start = r.position();
        let _old_idc = r.uvlc().unwrap();
        let idc_end = r.position();

        // Copy bits before bit_depth_idc, emit new uvlc, copy remaining bits up to trailing 1.
        let mut bits = Vec::new();
        let mut reader = BitReader::new(payload);
        for _ in 0..idc_start {
            bits.push(reader.flag().unwrap());
        }
        let code = new_idc + 1;
        let len = 32 - code.leading_zeros();
        bits.extend(std::iter::repeat_n(false, len as usize - 1));
        for i in (0..len).rev() {
            bits.push((code >> i) & 1 != 0);
        }
        reader.skip(idc_end - idc_start).unwrap();
        while reader.remaining() > 0 {
            bits.push(reader.flag().unwrap());
        }
        // Strip existing trailing zero padding after trailing 1 if byte-length changed.
        while bits.last() == Some(&false) {
            bits.pop();
        }
        while !bits.len().is_multiple_of(8) {
            bits.push(false);
        }
        let mut out = vec![0u8; bits.len() / 8];
        for (i, b) in bits.into_iter().enumerate() {
            if b {
                out[i / 8] |= 1 << (7 - i % 8);
            }
        }
        out
    }

    #[test]
    fn parses_12bit_sequence_header() {
        let data = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../av2-decoder/tests/data/10bit.obu"
        ))
        .unwrap();
        let seq_obu = ObuIter::new(&data)
            .map(Result::unwrap)
            .find(|o| o.header.obu_type == ObuType::SequenceHeader)
            .unwrap();
        let orig = SequenceHeader::parse(&seq_obu).unwrap();
        assert_eq!(orig.bit_depth, 10);

        let rewritten = rewrite_seq_bit_depth(seq_obu.payload, 2);
        let obu_bytes = crate::write_obu(ObuType::SequenceHeader, &rewritten);
        let parsed_obu = ObuIter::new(&obu_bytes).next().unwrap().unwrap();
        let seq12 = SequenceHeader::parse(&parsed_obu).unwrap();
        assert_eq!(seq12.bit_depth, 12);
        assert_eq!(seq12.max_frame_width, orig.max_frame_width);
        assert_eq!(seq12.max_frame_height, orig.max_frame_height);
        assert_eq!(255 + 24 * (i32::from(seq12.bit_depth) - 8), 351);
    }

    #[test]
    fn repeated_frame_header_matches_original_stream() {
        let data = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../av2-decoder/tests/data/tiles.obu"
        ))
        .unwrap();
        let obus: Vec<_> = ObuIter::new(&data).map(Result::unwrap).collect();
        let mut ref_parser = StreamParser::default();
        let mut ref_frame = None;
        let mut seq_payload = Vec::new();
        let mut tg_obu_type = None;
        let mut tg_payload = Vec::new();
        let mut header_bits = 0usize;
        let mut tile_count = 0usize;
        let mut tile_size_bytes = 0usize;
        let mut bits_for_idx = 0u32;

        for obu in &obus {
            if obu.header.obu_type == ObuType::SequenceHeader {
                seq_payload = obu.payload.to_vec();
            }
            if obu.header.obu_type.is_tile_group() && tg_obu_type.is_none() {
                let seq = ref_parser.sequence().unwrap();
                let group = TileGroup::parse(obu, &ref_parser.context(&seq, obu), None).unwrap();
                if let Some(h) = &group.header
                    && h.tiles.count() > 1
                {
                    tg_obu_type = Some(obu.header.obu_type);
                    tg_payload = obu.payload.to_vec();
                    header_bits = group.header_bits;
                    tile_count = h.tiles.count();
                    tile_size_bytes = h.tile_size_bytes as usize;
                    bits_for_idx = h.tiles.cols_log2 + h.tiles.rows_log2;
                }
            }
            for event in ref_parser.parse(obu).unwrap() {
                if let Event::Decode(f) = event {
                    ref_frame = Some(f);
                }
            }
        }
        assert!(tile_count > 1, "expected multi-tile stream");
        let ref_frame = ref_frame.unwrap();
        let tg_type = tg_obu_type.unwrap();

        // Parse tile slices from the original tile group OBU.
        let mut r = BitReader::new(&tg_payload);
        assert!(r.flag().unwrap()); // is_first_tile_group
        let mut hdr_bits_vec = Vec::with_capacity(header_bits);
        for _ in 0..header_bits {
            hdr_bits_vec.push(r.flag().unwrap());
        }
        assert!(!r.flag().unwrap()); // tile_indices_present == 0 (all tiles)
        r.byte_alignment().unwrap();
        let mut rest = &tg_payload[r.position() / 8..];
        let mut raw_tiles = Vec::new();
        for _ in 0..tile_count - 1 {
            let (sz_bytes, after) = rest.split_at(tile_size_bytes);
            let sz = sz_bytes.iter().rev().fold(0usize, |v, &b| v << 8 | usize::from(b)) + 1;
            let (tile, after) = after.split_at(sz);
            raw_tiles.push(tile);
            rest = after;
        }
        raw_tiles.push(rest);

        // Helper to push MSB-first bits.
        let push_bits = |bits: &mut Vec<bool>, val: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push((val >> i) & 1 != 0);
            }
        };
        let pack = |bits: &[bool]| -> Vec<u8> {
            let mut out = vec![0u8; bits.len().div_ceil(8)];
            for (i, &b) in bits.iter().enumerate() {
                if b {
                    out[i / 8] |= 1 << (7 - i % 8);
                }
            }
            out
        };

        // First tile group: tile 0 only.
        let mut b1 = vec![true]; // is_first_tile_group = 1
        b1.extend_from_slice(&hdr_bits_vec);
        b1.push(true); // tile_indices_present = 1
        push_bits(&mut b1, 0, bits_for_idx);
        push_bits(&mut b1, 0, bits_for_idx);
        while !b1.len().is_multiple_of(8) {
            b1.push(false);
        }
        let mut p1 = pack(&b1);
        p1.extend_from_slice(raw_tiles[0]);

        // Second tile group: is_first = 0, send_uncompressed_header_flag = 1, repeated header.
        let mut b2 = vec![false, true]; // !first, repeated header
        b2.extend_from_slice(&hdr_bits_vec);
        b2.push(true); // tile_indices_present = 1
        push_bits(&mut b2, 1, bits_for_idx);
        push_bits(&mut b2, (tile_count - 1) as u32, bits_for_idx);
        while !b2.len().is_multiple_of(8) {
            b2.push(false);
        }
        let mut p2 = pack(&b2);
        for (i, tile) in raw_tiles[1..].iter().enumerate() {
            if i + 1 < raw_tiles[1..].len() {
                let sz = tile.len() - 1;
                for b in 0..tile_size_bytes {
                    p2.push((sz >> (8 * b)) as u8);
                }
            }
            p2.extend_from_slice(tile);
        }

        let mut split_stream = crate::write_obu(ObuType::SequenceHeader, &seq_payload);
        split_stream.extend(crate::write_obu(tg_type, &p1));
        split_stream.extend(crate::write_obu(tg_type, &p2));

        let mut parser = StreamParser::default();
        let mut got_frame = None;
        for obu in ObuIter::new(&split_stream) {
            for event in parser.parse(&obu.unwrap()).unwrap() {
                if let Event::Decode(f) = event {
                    got_frame = Some(f);
                }
            }
        }
        let got_frame = got_frame.unwrap();
        assert_eq!(got_frame.parsed.blocks.len(), ref_frame.parsed.blocks.len());
        assert_eq!(got_frame.parsed.tx_blocks.len(), ref_frame.parsed.tx_blocks.len());
        assert_eq!(got_frame.parsed.coefs, ref_frame.parsed.coefs);

        // Negative case: repeated frame header with no current frame must error.
        let mut bad_parser = StreamParser::default();
        let seq_obu_bytes = crate::write_obu(ObuType::SequenceHeader, &seq_payload);
        bad_parser.parse(&ObuIter::new(&seq_obu_bytes).next().unwrap().unwrap()).unwrap();
        let bad_tg_bytes = crate::write_obu(tg_type, &p2);
        let bad_tg = ObuIter::new(&bad_tg_bytes).next().unwrap().unwrap();
        assert!(bad_parser.parse(&bad_tg).is_err());

        // Negative case: truncated repeated header must error.
        let mut trunc_parser = StreamParser::default();
        trunc_parser.parse(&ObuIter::new(&seq_obu_bytes).next().unwrap().unwrap()).unwrap();
        let tg1_bytes = crate::write_obu(tg_type, &p1);
        trunc_parser.parse(&ObuIter::new(&tg1_bytes).next().unwrap().unwrap()).unwrap();
        let trunc_bytes = crate::write_obu(tg_type, &[0x40]); // is_first=0, repeated=1, truncated
        let trunc_tg = ObuIter::new(&trunc_bytes).next().unwrap().unwrap();
        assert!(trunc_parser.parse(&trunc_tg).is_err());
    }
}
