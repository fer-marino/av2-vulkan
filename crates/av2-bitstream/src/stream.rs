//! The order of decoding and output: OBUs, reference frame slots and the output
//! processes of section 7.21.
//!
//! Symbols are independent of the samples of other frames, so a [`StreamParser`]
//! can run ahead of the reconstruction.
use crate::block::FramePool;
use crate::film_grain::GrainModels;
use crate::inter_header::{HeaderContext, TipFrameMode, NUM_REF_FRAMES, RESTRICTED};
use crate::multi_frame::MultiFrameHeaders;
use crate::sequence::ceil_log2;
use crate::tile_data::{parse_tile, TileContext};
use crate::{
    BitReader, Cdfs, Error, FilmGrain, FrameHeader, FrameType, Obu, ObuType, ParsedFrame, RefFrame,
    RefSlots, Result, SequenceHeader, TileData, TileGroup,
};
use rayon::prelude::*;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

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
    pool: FramePool,
}

impl Drop for CodedFrame {
    fn drop(&mut self) {
        self.pool.put(std::mem::take(&mut self.parsed));
    }
}

impl CodedFrame {
    /// The frame that `ref_frame_idx[index]` refers to.
    pub fn reference(&self, index: usize) -> Option<&Arc<RefFrame>> {
        let slot = *self.header.inter.as_ref()?.ref_frame_idx.get(index)?;
        self.refs[usize::from(slot)].as_ref()
    }
}

/// A step of the decoding process.
#[derive(Debug)]
pub enum Event {
    Decode(Box<CodedFrame>),
    /// The frame with this id is the next one to show, with this film grain.
    Show(u64, Option<FilmGrain>),
}

/// A frame whose tiles are arriving.
struct PendingFrame {
    frame: Box<CodedFrame>,
    tlayer_id: u8,
    mlayer_id: u8,
    tiles: TileContext,
    done: usize,
    /// CDFs at the end of the tiles that matter for later frames.
    saved: Vec<Cdfs>,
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

    /// Reads one OBU. The events have to be handled in order.
    pub fn parse(&mut self, obu: &Obu) -> Result<Vec<Event>> {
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
                self.add_frame(obu, &seq, header)?;
                if let (BridgeFrame, Some(pending)) = (t, &mut self.current) {
                    parse_tiles(pending, &[TileData { data: &[], active: false }])?;
                }
                self.finish_frame(&mut events)?;
            }
            t if t.is_tile_group() => self.tile_group(obu, &mut events)?,
            _ => {}
        }
        Ok(events)
    }

    /// Shows the frames that are left at the end of the stream.
    pub fn finish(&mut self) -> Vec<Event> {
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
    fn start_frame(&mut self, obu: &Obu, events: &mut Vec<Event>) -> Result<()> {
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

    fn show_existing(&mut self, obu: &Obu, events: &mut Vec<Event>) -> Result<()> {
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

    fn tile_group(&mut self, obu: &Obu, events: &mut Vec<Event>) -> Result<()> {
        // is_first_tile_group
        if obu.payload.first().is_some_and(|byte| byte >> 7 != 0) {
            self.start_frame(obu, events)?;
            if matches!(obu.header.obu_type, ObuType::Switch | ObuType::RasFrame) {
                self.restrict_references(obu, events)?;
            }
        }
        let seq = self.sequence()?;
        let header = self.current.as_ref().map(|c| c.frame.header.clone());
        let group = TileGroup::parse(obu, &self.context(&seq, obu), header.as_deref())?;
        if let Some(header) = group.header {
            self.add_frame(obu, &seq, header)?;
        }
        let pending = self.current.as_mut().ok_or(Error::Invalid("missing frame header"))?;
        if group.first_tile != pending.done {
            self.current = None;
            return Err(Error::Invalid("tile group order"));
        }
        let ends = match parse_tiles(pending, &group.tiles) {
            Ok(ends) => ends,
            Err(error) => {
                self.current = None;
                return Err(error);
            }
        };
        for cdfs in ends {
            let h = &pending.frame.header;
            let needed = if seq.enable_avg_cdf && seq.avg_cdf_type {
                pending.done < 1 << averaged_tiles_log2(h)
            } else {
                pending.done == h.context_update_tile_id as usize
            };
            if needed {
                pending.saved.push(cdfs);
            }
            pending.done += 1;
        }
        if pending.done == pending.frame.header.tiles.count() {
            self.finish_frame(events)?;
        }
        Ok(())
    }

    /// Reads restricted_prediction_switch at the start of a switch frame. If it is set, all
    /// frames until now are shown, and later frames can only use their samples.
    fn restrict_references(&mut self, obu: &Obu, events: &mut Vec<Event>) -> Result<()> {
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
    ) -> Result<()> {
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
        let ccso_blocks = std::array::from_fn(|plane| {
            let slot = header.ccso[plane].as_ref()?.reuse_blocks?;
            Some(self.refs[usize::from(slot)].as_ref()?.ccso_blocks.clone())
        });
        let tiles = TileContext {
            seq: seq.clone(),
            header: header.clone(),
            cdfs: header.initial_cdfs(seq, &self.refs)?,
            previous_segment_ids: header.previous_segment_ids(&self.refs),
            ccso_blocks,
        };
        let frame = Box::new(CodedFrame {
            id,
            sequence: seq.clone(),
            parsed: self.pool.take(seq, &header),
            header,
            refs: self.refs.clone(),
            pool: self.pool.clone(),
        });
        let (tlayer_id, mlayer_id) = (obu.header.tlayer_id, obu.header.mlayer_id);
        let saved = Vec::new();
        self.current = Some(PendingFrame { frame, tlayer_id, mlayer_id, tiles, done: 0, saved });
        Ok(())
    }

    /// frame_end_update_cdf(), the reference frame update process of section 7.23
    /// and the output of the frame.
    fn finish_frame(&mut self, events: &mut Vec<Event>) -> Result<()> {
        let pending = self.current.take().ok_or(Error::Invalid("missing frame header"))?;
        let PendingFrame { frame, tlayer_id, mlayer_id, tiles, saved, .. } = pending;
        let h = &frame.header;
        let has_tiles =
            h.inter.as_ref().is_none_or(|i| i.tip.mode != TipFrameMode::AsOutput && !i.is_copy);
        let mut cdfs = tiles.cdfs;
        if has_tiles {
            if let Some(saved) = Cdfs::average(saved, averaged_tiles_log2(h)) {
                cdfs = saved;
            }
            cdfs.finish_frame();
        }
        let segment_ids = match &h.segmentation {
            Some(_) if h.segmentation_update_map => Some(Arc::new(frame.parsed.segment_ids())),
            Some(_) => tiles.previous_segment_ids,
            None => None,
        };
        let reference = Arc::new(RefFrame {
            id: frame.id,
            header: h.clone(),
            tlayer_id,
            mlayer_id,
            cdfs,
            segment_ids,
            ccso_blocks: Arc::new(frame.parsed.ccso_blocks.clone()),
        });
        let (id, refresh) = (frame.id, h.refresh_frame_flags);
        // Only the first slot of such a frame is valid.
        let once = matches!(h.frame_type, FrameType::Key | FrameType::Switch);
        let immediate = h.immediate_output;
        events.push(Event::Decode(frame));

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

    fn show(&mut self, id: u64, grain: Option<FilmGrain>, events: &mut Vec<Event>) {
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
        events: &mut Vec<Event>,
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
    fn flush(&mut self, limit: Option<i32>, events: &mut Vec<Event>) {
        loop {
            let below = |r: &RefFrame| limit.is_none_or(|limit| r.header.order_hint < limit);
            let next = self.eligible().filter(|(_, r)| below(r)).min_by_key(|(o, _)| *o);
            let Some((_, frame)) = next else { break };
            self.show(frame.id, frame.header.film_grain.clone(), events);
        }
    }
}

/// Parses the next tiles of a frame. Returns the CDFs at the end of each tile.
fn parse_tiles(pending: &mut PendingFrame, tiles: &[TileData]) -> Result<Vec<Cdfs>> {
    /// Each thread needs memory for a whole frame.
    const MAX_THREADS: usize = 8;
    let PendingFrame { frame, tiles: cx, done, .. } = pending;
    let (first, frame) = (*done, &mut **frame);
    /// Sharing smaller frames takes longer than parsing them.
    const MIN_BYTES: usize = 4096;
    let threads = rayon::current_num_threads().min(MAX_THREADS).min(tiles.len());
    if threads <= 1 || tiles.iter().map(|tile| tile.data.len()).sum::<usize>() < MIN_BYTES {
        let tiles = tiles.iter().enumerate();
        return tiles
            .map(|(i, &tile)| parse_tile(cx, first + i, tile, &mut frame.parsed))
            .collect();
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
            let cdfs = parse_tile(cx, first + i, tile, &mut parsed)?;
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
        let bounds = h.tiles.bounds(first + i, h.mi_rows, h.mi_cols);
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
