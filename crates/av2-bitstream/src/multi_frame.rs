//! Headers that several frames share, section 5.7.
use crate::sequence::parse_segment_features;
use crate::{BitReader, Error, Result, SegmentationParams};

/// MAX_MFH_NUM
const MAX_HEADERS: usize = 16;

/// Values that replace those of the sequence header or the frame header.
#[derive(Debug)]
pub(crate) struct MultiFrameHeader {
    pub seq_header_id: u32,
    pub size: Option<(u32, u32)>,
    /// mfh_apply_deblocking_filter
    pub deblock: Option<[bool; 4]>,
    /// These only apply if enable_ext_seg gives the same number of segments.
    pub segmentation: Option<SegmentationParams>,
}

/// The headers by their number. The one with number 0 is always missing.
#[derive(Default)]
pub(crate) struct MultiFrameHeaders([Option<MultiFrameHeader>; MAX_HEADERS]);

impl MultiFrameHeaders {
    /// multi_frame_header_obu()
    pub fn update(&mut self, payload: &[u8]) -> Result<()> {
        let r = &mut BitReader::new(payload);
        let seq_header_id = r.uvlc()?;
        let id = r.uvlc()?.saturating_add(1) as usize;
        let slot = self.0.get_mut(id).ok_or(Error::Invalid("mfh_id"))?;
        let size = if r.flag()? {
            let (width_bits, height_bits) = (r.f(4)? + 1, r.f(4)? + 1);
            Some((r.f(width_bits)? + 1, r.f(height_bits)? + 1))
        } else {
            None
        };
        let deblock =
            if r.flag()? { Some([r.flag()?, r.flag()?, r.flag()?, r.flag()?]) } else { None };
        let segmentation = if r.flag()? {
            let segments = if r.flag()? { 16 } else { 8 };
            let allow_change = r.flag()?;
            Some(SegmentationParams {
                allow_change,
                features: parse_segment_features(r, segments)?,
            })
        } else {
            None
        };
        *slot = Some(MultiFrameHeader { seq_header_id, size, deblock, segmentation });
        Ok(())
    }

    /// Reads which header a frame refers to, if any, and checks its sequence header.
    pub fn select(
        &self,
        r: &mut BitReader,
        seq_header_id: u32,
        in_bridge_frame: bool,
    ) -> Result<Option<&MultiFrameHeader>> {
        let index = if in_bridge_frame { 0 } else { r.uvlc()? };
        let (header, id) = match index {
            0 => (None, r.uvlc()?),
            id => {
                let header = self.0.get(id as usize).and_then(Option::as_ref);
                let header = header.ok_or(Error::Invalid("missing multi-frame header"))?;
                (Some(header), header.seq_header_id)
            }
        };
        if id != seq_header_id {
            return Err(Error::Invalid("sequence header of the frame"));
        }
        Ok(header)
    }
}
