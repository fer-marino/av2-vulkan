//! A decoder for AV2 that runs on the CPU.
//!
//! It follows the specification stage by stage and is not optimized. Its stages
//! are the bit-exact model for the GPU decoder.
#![forbid(unsafe_code)]

mod filters;
mod inter;
pub mod recon;

pub use inter::{SubPu, SubPus};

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

/// Predicts and filters a frame. `inspect` is called with the planes after each stage.
/// `refs` are the reference frames in the order of `ref_frame_idx`.
pub fn reconstruct(
    frame: &CodedFrame,
    refs: &[Option<Reference>],
    inspect: &mut dyn FnMut(Stage, &[Plane]),
) -> Result<Reference> {
    if refs.iter().any(Option::is_none) {
        return Err(Error::Invalid("missing reference frame"));
    }
    let saved: Vec<_> = refs.iter().map(|r| r.as_ref().map(|r| &*r.motion)).collect();
    let motion = derive_motion(frame, &saved)?;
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

/// Decodes a stream to frames in output order.
#[derive(Default)]
pub struct Decoder {
    parser: StreamParser,
    /// Decoded frames that are still referenced, by their id.
    frames: HashMap<u64, Reference>,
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
        let events = self.parser.parse(obu)?;
        self.handle(events, inspect)
    }

    /// The remaining frames at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Arc<Frame>>> {
        let events = self.parser.finish();
        self.handle(events, &mut |_, _, _| ())
    }

    fn handle(
        &mut self,
        events: Vec<Event>,
        inspect: &mut dyn FnMut(&CodedFrame, Stage, &[Plane]),
    ) -> Result<Vec<Arc<Frame>>> {
        let mut shown = Vec::new();
        for event in events {
            match event {
                Event::Decode(frame) => {
                    let mut inspect = |stage, planes: &[Plane]| inspect(&frame, stage, planes);
                    let count = frame.header.inter.as_ref().map_or(0, InterHeader::num_refs);
                    let get = |i| self.frames.get(&frame.reference(i)?.id).cloned();
                    let refs: Vec<_> = (0..count).map(get).collect();
                    let decoded = reconstruct(&frame, &refs, &mut inspect)?;
                    self.frames.insert(frame.id, decoded);
                }
                Event::Show(id) => {
                    shown.extend(self.frames.get(&id).map(|f| f.picture.clone()));
                }
            }
        }
        let refs = self.parser.refs();
        self.frames.retain(|id, _| refs.iter().flatten().any(|r| r.id == *id));
        Ok(shown)
    }
}
