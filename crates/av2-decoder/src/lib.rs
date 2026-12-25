//! A decoder for AV2 intra frames that runs on the CPU.
//!
//! It follows the specification stage by stage and is not optimized. Its stages
//! are the bit-exact model for the GPU decoder.
#![forbid(unsafe_code)]

mod filters;
mod recon;

use av2_bitstream::*;
use av2_dsp::plane::Plane;

/// Points of the decoding process whose samples can be inspected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Width and height of a plane in samples.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (x, y) = if plane > 0 { self.chroma_format.subsampling() } else { (0, 0) };
        let half = |size: u32, shift: u32| ((size + shift) >> shift) as usize;
        (half(self.width, x), half(self.height, y))
    }

    /// Appends the visible samples of planes of this frame in raster order, with
    /// one byte per sample or, if `wide`, two in little endian order.
    pub fn write_raw(&self, planes: &[Plane], wide: bool, out: &mut Vec<u8>) {
        for (i, plane) in planes.iter().enumerate() {
            let (w, h) = self.plane_size(i);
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
}

#[derive(Default)]
pub struct Decoder {
    sequence: Option<SequenceHeader>,
    current: Option<(FrameHeader, ParsedFrame, usize)>,
}

impl Decoder {
    /// Decodes one OBU. Returns a frame when its last tile has arrived.
    /// `inspect` is called with the planes after each stage.
    pub fn decode(
        &mut self,
        obu: &Obu,
        inspect: &mut dyn FnMut(Stage, &[Plane]),
    ) -> Result<Option<Frame>> {
        match obu.header.obu_type {
            ObuType::SequenceHeader => self.sequence = Some(SequenceHeader::parse(obu)?),
            ObuType::QuantizationMatrix => {
                return Err(Error::Unsupported("user defined quantizer matrices"))
            }
            t if t.is_tile_group() => return self.tile_group(obu, inspect),
            _ => {}
        }
        Ok(None)
    }

    fn tile_group(
        &mut self,
        obu: &Obu,
        inspect: &mut dyn FnMut(Stage, &[Plane]),
    ) -> Result<Option<Frame>> {
        let seq = self.sequence.as_ref().ok_or(Error::Invalid("missing sequence header"))?;
        let group = TileGroup::parse(obu, seq, self.current.as_ref().map(|c| &c.0))?;
        if let Some(header) = group.header {
            let parsed = ParsedFrame::new(seq, &header);
            self.current = Some((header, parsed, 0));
        }
        let (header, parsed, done) =
            self.current.as_mut().ok_or(Error::Invalid("missing frame header"))?;
        if group.first_tile != *done {
            return Err(Error::Invalid("tile group order"));
        }
        for tile in &group.tiles {
            parse_tile(seq, header, *done, tile, parsed)?;
            *done += 1;
        }
        if *done < header.tiles.count() {
            return Ok(None);
        }
        let (header, parsed, _) = self.current.take().unwrap();
        let mut deblocked = recon::reconstruct(seq, &header, &parsed);
        inspect(Stage::Reconstruction, &deblocked);
        let filters = filters::Filters { seq, h: &header, parsed: &parsed };
        filters.deblock(&mut deblocked);
        inspect(Stage::Deblocking, &deblocked);
        let mut planes = filters.cdef(&deblocked);
        inspect(Stage::Cdef, &planes);
        filters.ccso(&deblocked[0], &mut planes);
        inspect(Stage::Ccso, &planes);
        let planes = filters.restore(&deblocked, planes);
        inspect(Stage::Restoration, &planes);
        Ok(Some(Frame {
            width: header.width,
            height: header.height,
            bit_depth: seq.bit_depth,
            chroma_format: seq.chroma_format,
            planes,
        }))
    }
}
