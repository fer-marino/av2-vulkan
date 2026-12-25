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

pub use inter::{copy, plan, SubPu, SubPus};

use av2_bitstream::*;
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

/// A decoded frame. Planes contain the coded area, `width` and `height` the
/// size to show.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
    pub planes: Vec<Plane>,
}

impl Frame {
    /// Appends the visible samples in raster order, with one byte per sample or,
    /// if `wide`, two in little endian order.
    pub fn write_raw(&self, wide: bool, out: &mut Vec<u8>) {
        write_raw(&self.planes, (self.width, self.height), self.chroma_format, wide, out);
    }
}

/// Appends the top left `width` x `height` samples of a picture to `out`.
pub fn write_raw(
    planes: &[Plane],
    (width, height): (u32, u32),
    format: ChromaFormat,
    wide: bool,
    out: &mut Vec<u8>,
) {
    for (i, plane) in planes.iter().enumerate() {
        let (ss_x, ss_y) = if i > 0 { format.subsampling() } else { (0, 0) };
        let half = |size: u32, shift: u32| ((size + shift) >> shift) as usize;
        let (w, h) = (half(width, ss_x), half(height, ss_y));
        for y in 0..h {
            let row = &plane.row(y)[..w];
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
    let filters = filters::Filters { seq, h: header, parsed, sub_pus };
    filters.deblock(&mut deblocked);
    inspect(Stage::Deblocking, &deblocked);
    let mut planes = filters.cdef(&deblocked);
    inspect(Stage::Cdef, &planes);
    filters.ccso(&deblocked[0], &mut planes);
    inspect(Stage::Ccso, &planes);
    let planes = filters.restore(&deblocked, planes);
    inspect(Stage::Restoration, &planes);
    Frame {
        width: header.width,
        height: header.height,
        bit_depth: seq.bit_depth,
        chroma_format: seq.chroma_format,
        planes,
    }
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
pub struct FrameStore<R> {
    parser: StreamParser,
    /// Decoded frames that are still referenced, by their id.
    frames: HashMap<u64, R>,
}

impl<R> Default for FrameStore<R> {
    fn default() -> Self {
        Self { parser: StreamParser::default(), frames: HashMap::new() }
    }
}

impl<R: Clone> FrameStore<R> {
    /// Reads one OBU, or what is left at the end of the stream, and handles it as in
    /// [`FrameStore::apply`].
    pub fn decode<E: From<Error>>(
        &mut self,
        obu: Option<&Obu>,
        mut decode: impl FnMut(&Arc<CodedFrame>, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<Shown<R>>, E> {
        let part = ParsedPart::new(&mut self.parser, obu)?;
        let part = part.try_map(|frame| Ok::<_, E>(Arc::<CodedFrame>::from(frame)))?;
        self.apply(part, |frame, refs| decode(&frame, refs))
    }

    /// Calls `decode` for each frame with its references in the order of
    /// `ref_frame_idx`. Returns the frames that can be shown now, with their film grain.
    /// The parts of a stream must arrive in order.
    pub fn apply<F: AsRef<CodedFrame>, E>(
        &mut self,
        part: ParsedPart<F>,
        mut decode: impl FnMut(F, &[Option<R>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<Vec<Shown<R>>, E> {
        let mut shown = Vec::new();
        for event in part.events {
            match event {
                Event::Decode(frame) => {
                    let coded = frame.as_ref();
                    let id = coded.id;
                    let count = coded.header.inter.as_ref().map_or(0, InterHeader::num_refs);
                    let get = |i| self.frames.get(&coded.reference(i)?.id).cloned();
                    let refs: Vec<_> = (0..count).map(get).collect();
                    let decoded = decode(frame, &refs)?;
                    self.frames.insert(id, decoded);
                }
                Event::Show(id, grain) => {
                    shown.extend(self.frames.get(&id).cloned().map(|frame| (frame, grain)));
                }
            }
        }
        self.frames.retain(|id, _| part.referenced.contains(id));
        Ok(shown)
    }
}

/// Adds the film grain to a frame.
fn finished_picture((frame, grain): Shown<Reference>) -> Arc<Frame> {
    match grain {
        Some(grain) => Arc::new(grain::add_grain(&frame.picture, &grain)),
        None => frame.picture,
    }
}

/// Decodes a stream to frames in output order.
#[derive(Default)]
pub struct Decoder {
    store: FrameStore<Reference>,
}

impl Decoder {
    /// Reads one OBU. Returns the frames that can be shown now.
    pub fn decode(&mut self, obu: &Obu) -> Result<Vec<Arc<Frame>>> {
        self.decode_with(obu, &mut |_, _, _| ())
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
        let decode = |frame: &Arc<_>, refs: &[_]| reconstruct(frame, refs, &mut |_, _| ());
        let shown = self.store.decode(None, decode)?;
        Ok(shown.into_iter().map(finished_picture).collect())
    }
}
