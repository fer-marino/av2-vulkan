//! A decoder for AV2 that runs on the CPU.
//!
//! It follows the specification stage by stage and is not optimized. Its stages
//! are the bit-exact model for the GPU decoder.
#![forbid(unsafe_code)]

#[doc(hidden)]
pub mod filters;
pub mod grain;
mod inter;
pub mod recon;

pub use inter::{SubPu, SubPus, copy, plan, tip_flow, tip_flow_references, warp_limits, warped};

use av2_bitstream::*;
use av2_dsp::math::round2_signed;
use av2_dsp::plane::Plane;
use std::{collections::HashMap, sync::Arc};

/// Points of the decoding process whose samples can be inspected, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Reconstruction,
    Deblocking,
    Cdef,
    Ccso,
    Restoration,
}

/// Metadata carried alongside an input packet and delivered with its decoded frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketMeta {
    pub pts: i64,
    pub user_data: usize,
}

impl PacketMeta {
    pub const NOPTS: i64 = i64::MIN;
}

impl Default for PacketMeta {
    fn default() -> Self {
        Self { pts: Self::NOPTS, user_data: 0 }
    }
}

/// A decoded frame. Planes contain the coded area, `width` and `height` the
/// size of the frame.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// How many luma samples at each side are not shown: left, right, top, bottom
    pub cropping: [u32; 4],
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
    pub order_hint: i32,
    pub color: ColorInfo,
    pub timing: Option<TimingInfo>,
    pub sar: Option<(u32, u32)>,
    pub planes: Vec<Plane>,
}

impl Frame {
    fn new(frame: &CodedFrame, planes: Vec<Plane>) -> Self {
        let CodedFrame { sequence: seq, header, .. } = frame;
        Self {
            width: header.width,
            height: header.height,
            cropping: header.cropping(seq),
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
            order_hint: header.order_hint,
            color: frame.color,
            timing: frame.timing,
            sar: frame.sar,
            planes,
        }
    }

    /// Appends the visible samples in raster order, with one byte per sample or,
    /// if `wide`, two in little endian order.
    pub fn write_raw(&self, wide: bool, out: &mut Vec<u8>) {
        write_raw(&self.planes, self.visible(), self.chroma_format, wide, out);
    }

    pub fn visible(&self) -> VisibleArea {
        VisibleArea::new((self.width, self.height), self.cropping)
    }
}

/// Appends the samples of a part of a picture to `out`.
pub fn write_raw(
    planes: &[Plane],
    area: VisibleArea,
    format: ChromaFormat,
    wide: bool,
    out: &mut Vec<u8>,
) {
    for (i, plane) in planes.iter().enumerate() {
        let (ss_x, ss_y) = if i > 0 { format.subsampling() } else { (0, 0) };
        let (start, [w, h]) = area.in_plane((ss_x, ss_y), plane.stride);
        for y in 0..h {
            let row = &plane.data[start + y * plane.stride..][..w];
            if wide {
                out.extend(row.iter().flat_map(|sample| sample.to_le_bytes()));
            } else {
                out.extend(row.iter().map(|&sample| sample as u8));
            }
        }
    }
}

/// Derives the motion vectors of a frame. `refs` are the reference frames in the order
/// of `ref_frame_idx`.
pub fn motion(frame: &CodedFrame, refs: &[Option<Reference>]) -> Result<FrameMotion> {
    if refs.iter().any(Option::is_none) {
        return Err(Error::Invalid("missing reference frame"));
    }
    derive_motion(frame, |i| refs.get(i)?.as_ref().map(|r| &*r.motion))
}

/// Predicts and filters a frame. `inspect` is called with the planes after each stage.
/// `refs` are the reference frames in the order of `ref_frame_idx`.
pub fn reconstruct(
    frame: &CodedFrame,
    refs: &[Option<Reference>],
    inspect: &mut dyn FnMut(Stage, &[Plane]),
) -> Result<Reference> {
    let motion = motion(frame, refs)?;
    let pictures: Vec<_> = refs.iter().map(|r| r.as_ref().map(|r| r.picture.clone())).collect();
    let (planes, saved, sub_pus) = recon::reconstruct(frame, &motion, &pictures);
    inspect(Stage::Reconstruction, &planes);
    let picture = filter(frame, planes, &sub_pus, inspect);
    Ok(Reference { picture: Arc::new(picture), motion: Arc::new(saved) })
}

/// Applies the in-loop filters to the reconstructed planes.
pub fn filter(
    frame: &CodedFrame,
    planes: Vec<Plane>,
    sub_pus: &SubPus,
    inspect: &mut dyn FnMut(Stage, &[Plane]),
) -> Frame {
    let CodedFrame { sequence: seq, header, parsed, .. } = frame;
    let mut deblocked = planes;
    let size = |plane: usize| {
        let (x, y) = if plane > 0 { seq.chroma_format.subsampling() } else { (0, 0) };
        (header.mi_rows as usize >> y, header.mi_cols as usize >> x)
    };
    let tx_maps = [0, 1].map(|plane| parsed.tx_map(plane, size(plane)));
    let filters = filters::Filters { seq, h: header, parsed, sub_pus, tx_maps };
    filters.deblock(&mut deblocked);
    inspect(Stage::Deblocking, &deblocked);
    let mut planes = filters.cdef(&deblocked);
    inspect(Stage::Cdef, &planes);
    filters.ccso(&deblocked[0], &mut planes);
    inspect(Stage::Ccso, &planes);
    let planes = filters.restore(&deblocked, planes);
    inspect(Stage::Restoration, &planes);
    Frame::new(frame, planes)
}

/// What later frames need of a decoded frame.
#[derive(Clone, Debug)]
pub struct Reference {
    pub picture: Arc<Frame>,
    pub motion: Arc<SavedMotion>,
}

/// The parsed form of a part of a stream. `F` stands for a frame.
#[derive(Debug)]
pub struct ParsedPart<F = Box<CodedFrame>> {
    events: Vec<Event<F>>,
    /// The frames in the reference slots after the events.
    referenced: Vec<u64>,
}

impl ParsedPart {
    /// Reads one OBU, or what is left at the end of the stream.
    pub fn new(parser: &mut StreamParser, obu: Option<&Obu>) -> Result<Self> {
        let events = match obu {
            Some(obu) => parser.parse(obu)?,
            None => parser.finish(),
        };
        Ok(Self { events, referenced: referenced(parser) })
    }
}

fn referenced(parser: &StreamParser) -> Vec<u64> {
    parser.refs().iter().flatten().map(|r| r.id).collect()
}

impl ParsedPart<FrameTask> {
    /// Like [`ParsedPart::new`], but does not decode the symbols.
    pub fn read(parser: &mut StreamParser, obu: Option<&Obu>) -> Result<Self> {
        let events = match obu {
            Some(obu) => parser.read(obu)?,
            None => parser.finish(),
        };
        Ok(Self { events, referenced: referenced(parser) })
    }
}

impl<F> ParsedPart<F> {
    /// Replaces the frames. Stops at the first error.
    pub fn try_map<G, E>(
        self,
        mut change: impl FnMut(F) -> std::result::Result<G, E>,
    ) -> std::result::Result<ParsedPart<G>, E> {
        let change = |event| match event {
            Event::Decode(frame) => change(frame).map(Event::Decode),
            Event::Show(id, grain) => Ok(Event::Show(id, grain)),
        };
        let events = self.events.into_iter().map(change).collect::<std::result::Result<_, E>>()?;
        Ok(ParsedPart { events, referenced: self.referenced })
    }

    /// Whether the part neither decodes nor shows a frame.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// A frame to show and the grain to add to it.
pub type Shown<R> = (R, Option<FilmGrain>);

/// Keeps decoded frames as long as they are needed. `R` is what later frames need of a
/// decoded frame.
#[derive(Clone)]
pub struct FrameStore<R> {
    parser: StreamParser,
    /// Decoded frames that are still referenced, by their id.
    frames: HashMap<u64, R>,
    /// Packet metadata for decoded frames, by their id.
    meta: HashMap<u64, PacketMeta>,
}

impl<R> Default for FrameStore<R> {
    fn default() -> Self {
        Self { parser: StreamParser::default(), frames: HashMap::new(), meta: HashMap::new() }
    }
}

impl<R> FrameStore<R> {
    /// Sets the maximum allowed frame area in luma pixels. `0` resets to the default.
    pub fn set_max_frame_pixels(&mut self, max_pixels: u64) {
        self.parser.set_max_frame_pixels(max_pixels);
    }
}

impl<R: Clone> FrameStore<R> {
    /// Reads one OBU, or what is left at the end of the stream, and handles it as in
    /// [`FrameStore::apply`].
    pub fn decode<E: From<Error>>(
        &mut self,
        obu: Option<&Obu>,
        decode: impl FnMut(&Arc<CodedFrame>, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<Shown<R>>, E> {
        self.decode_with_meta(obu, PacketMeta::default(), decode)
            .map(|shown| shown.into_iter().map(|(frame, _)| frame).collect())
    }

    /// Like [`FrameStore::decode`], but tracks [`PacketMeta`] per decoded frame.
    pub fn decode_with_meta<E: From<Error>>(
        &mut self,
        obu: Option<&Obu>,
        meta: PacketMeta,
        mut decode: impl FnMut(&Arc<CodedFrame>, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<(Shown<R>, PacketMeta)>, E> {
        let part = ParsedPart::new(&mut self.parser, obu)?;
        let part = part.try_map(|frame| Ok::<_, E>(Arc::<CodedFrame>::from(frame)))?;
        let override_show = matches!(
            obu.map(|o| o.header.obu_type),
            Some(ObuType::LeadingSef | ObuType::RegularSef)
        );
        self.apply_with_meta(part, meta, override_show, |frame, refs| decode(&frame, refs))
    }

    /// Calls `decode` for each frame with its references in the order of
    /// `ref_frame_idx`. Returns the frames that can be shown now, with their film grain.
    /// The parts of a stream must arrive in order.
    pub fn apply<F, E>(
        &mut self,
        part: ParsedPart<F>,
        decode: impl FnMut(F, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<Shown<R>>, E>
    where
        E: From<Error>,
        for<'a> &'a F: Into<FrameIds>,
    {
        self.apply_with_meta(part, PacketMeta::default(), false, decode)
            .map(|shown| shown.into_iter().map(|(frame, _)| frame).collect())
    }

    /// Like [`FrameStore::apply`], but tracks and returns [`PacketMeta`] for each shown frame.
    pub fn apply_with_meta<F, E>(
        &mut self,
        part: ParsedPart<F>,
        input_meta: PacketMeta,
        override_show_meta: bool,
        mut decode: impl FnMut(F, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<(Shown<R>, PacketMeta)>, E>
    where
        E: From<Error>,
        for<'a> &'a F: Into<FrameIds>,
    {
        let mut shown = Vec::new();
        for event in part.events {
            match event {
                Event::Decode(frame) => {
                    let ids: FrameIds = (&frame).into();
                    let get = |id: Option<u64>| self.frames.get(&id?).cloned();
                    let refs: Vec<_> = ids.refs.into_iter().map(get).collect();
                    let decoded = decode(frame, &refs)?;
                    self.frames.insert(ids.own, decoded);
                    self.meta.insert(ids.own, input_meta);
                }
                Event::Show(id, grain) => {
                    let frame = self
                        .frames
                        .get(&id)
                        .cloned()
                        .ok_or(Error::Invalid("missing shown frame"))?;
                    let stored = self.meta.get(&id).copied().unwrap_or_default();
                    let meta = if override_show_meta && input_meta != PacketMeta::default() {
                        input_meta
                    } else {
                        stored
                    };
                    shown.push(((frame, grain), meta));
                }
            }
        }
        self.frames.retain(|id, _| part.referenced.contains(id));
        self.meta.retain(|id, _| part.referenced.contains(id));
        Ok(shown)
    }
}

/// A decoded frame in a reference slot
#[derive(Clone)]
pub struct StoredSlot {
    header: Arc<RefFrame>,
    reference: Reference,
}

/// Adds the film grain to a frame.
fn finished_picture((frame, grain): Shown<Reference>) -> Arc<Frame> {
    match grain {
        Some(grain) => Arc::new(grain::add_grain(&frame.picture, &grain)),
        None => frame.picture,
    }
}

/// Decodes a stream to frames in output order. A clone shares the frames that both have.
#[derive(Clone, Default)]
pub struct Decoder {
    store: FrameStore<Reference>,
}

impl Decoder {
    /// What the store has for a reference slot.
    pub fn reference(&self, slot: usize) -> Option<&Reference> {
        self.store.frames.get(&self.refs().get(slot)?.as_ref()?.id)
    }

    /// What a slot has, for [`Decoder::set_slot`].
    pub fn slot(&self, slot: usize) -> Option<StoredSlot> {
        let header = self.refs().get(slot)?.clone()?;
        Some(StoredSlot { header, reference: self.reference(slot)?.clone() })
    }

    /// Puts what another decoder has in a slot into the same slot. An encoder can so decode frames
    /// out of order, if each one finds the slots that its header names.
    pub fn set_slot(&mut self, slot: usize, stored: &StoredSlot) {
        self.store.frames.insert(stored.header.id, stored.reference.clone());
        self.store.parser.set_reference(slot, stored.header.clone());
    }

    /// Sets the number of the next frame. No other frame of the stream may have it.
    pub fn set_next_id(&mut self, id: u64) {
        self.store.parser.set_next_id(id);
    }

    /// Reads the header at the start of a tile group that could follow.
    pub fn peek_header(&self, obu: &Obu) -> Result<FrameHeader> {
        self.store.parser.peek_header(obu)
    }

    /// What the headers and symbols of the next frame can refer to.
    pub fn refs(&self) -> &RefSlots {
        self.store.parser.refs()
    }

    /// Sets the maximum allowed frame area in luma pixels. `0` resets to the default.
    pub fn set_max_frame_pixels(&mut self, max_pixels: u64) {
        self.store.set_max_frame_pixels(max_pixels);
    }

    /// Reads one OBU. Returns the frames that can be shown now.
    pub fn decode(&mut self, obu: &Obu) -> Result<Vec<Arc<Frame>>> {
        self.decode_with(obu, &mut |_, _, _| ())
    }

    /// Like [`Decoder::decode`] for an encoder, which knows the samples: `planes` returns those of a
    /// frame. Only optical flow in TIP blocks may refine motion vectors.
    pub fn decode_known(
        &mut self,
        obu: &Obu,
        mut planes: impl FnMut() -> Vec<Plane>,
    ) -> Result<Vec<Arc<Frame>>> {
        let shown = self.store.decode(Some(obu), |frame, refs| {
            let motion = motion(frame, refs)?;
            let map = &frame.parsed.block_map[0];
            let inter = frame.header.inter.as_ref();
            let flow = inter.and_then(tip_flow_references).and_then(|(closest, distances)| {
                let [a, b] = closest.map(|reference| refs[reference].as_ref());
                Some(([&a?.picture.planes[0], &b?.picture.planes[0]], distances))
            });
            let bit_depth = frame.sequence.bit_depth.into();
            // Only the vectors of TIP blocks are missing. No other frame needs those of TIP frames,
            // which have no blocks.
            let motion = save_motion(frame, &motion, |row, col| {
                if frame.parsed.blocks.is_empty() {
                    return [[0; 2]; 2];
                }
                let mut mvs = motion.tip_mvs(frame, map.at(row, col) as usize, row, col);
                if let Some((planes, distances)) = flow {
                    let change = tip_flow(planes, distances, bit_depth, (4 * col, 4 * row), mvs);
                    for (mv, change) in mvs.iter_mut().zip(change) {
                        *mv = [0, 1].map(|c| mv[c] + round2_signed(change[c].into(), 1) as i32);
                    }
                }
                mvs
            });
            let picture = Arc::new(Frame::new(frame, planes()));
            Ok::<_, Error>(Reference { picture, motion: Arc::new(motion) })
        })?;
        Ok(shown.into_iter().map(finished_picture).collect())
    }

    /// Like [`Decoder::decode`], but preserves [`PacketMeta`] across reordering.
    pub fn decode_with_meta(
        &mut self,
        obu: &Obu,
        meta: PacketMeta,
    ) -> Result<Vec<(Arc<Frame>, PacketMeta)>> {
        let shown = self.store.decode_with_meta(Some(obu), meta, |frame, refs| {
            reconstruct(frame, refs, &mut |_, _| ())
        })?;
        Ok(shown.into_iter().map(|(frame, meta)| (finished_picture(frame), meta)).collect())
    }

    /// Like [`Decoder::decode`], but calls `inspect` after each stage.
    pub fn decode_with(
        &mut self,
        obu: &Obu,
        inspect: &mut dyn FnMut(&CodedFrame, Stage, &[Plane]),
    ) -> Result<Vec<Arc<Frame>>> {
        let shown = self.store.decode(Some(obu), |frame, refs| {
            reconstruct(frame, refs, &mut |stage, planes| inspect(frame, stage, planes))
        })?;
        Ok(shown.into_iter().map(finished_picture).collect())
    }

    /// The remaining frames at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Arc<Frame>>> {
        self.finish_with(&mut |_, _, _| ())
    }

    /// Like [`Decoder::finish`], but returns [`PacketMeta`] for each remaining frame.
    pub fn finish_with_meta(&mut self) -> Result<Vec<(Arc<Frame>, PacketMeta)>> {
        let shown = self.store.decode_with_meta(None, PacketMeta::default(), |frame, refs| {
            reconstruct(frame, refs, &mut |_, _| ())
        })?;
        Ok(shown.into_iter().map(|(frame, meta)| (finished_picture(frame), meta)).collect())
    }

    /// Like [`Decoder::finish`], but calls `inspect` after each stage.
    pub fn finish_with(
        &mut self,
        inspect: &mut dyn FnMut(&CodedFrame, Stage, &[Plane]),
    ) -> Result<Vec<Arc<Frame>>> {
        let decode = |frame: &Arc<_>, refs: &[_]| {
            reconstruct(frame, refs, &mut |stage, planes| inspect(frame, stage, planes))
        };
        let shown = self.store.decode(None, decode)?;
        Ok(shown.into_iter().map(finished_picture).collect())
    }
}
