use crate::{bits::leb128, BitReader, Error, Result};

pub const GLOBAL_XLAYER_ID: u8 = 31;

/// obu_type, table 6.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObuType {
    SequenceHeader,
    TemporalDelimiter,
    MultiFrameHeader,
    ClosedLoopKey,
    OpenLoopKey,
    LeadingTileGroup,
    RegularTileGroup,
    MetadataShort,
    MetadataGroup,
    Switch,
    LeadingSef,
    RegularSef,
    LeadingTip,
    RegularTip,
    BufferRemovalTiming,
    LayerConfigurationRecord,
    AtlasSegment,
    OperatingPointSet,
    BridgeFrame,
    Msdo,
    RasFrame,
    QuantizationMatrix,
    FilmGrain,
    ContentInterpretation,
    Padding,
    Reserved(u8),
}

impl ObuType {
    fn from_raw(v: u8) -> Self {
        use ObuType::*;
        const TABLE: [ObuType; 25] = [
            SequenceHeader,
            TemporalDelimiter,
            MultiFrameHeader,
            ClosedLoopKey,
            OpenLoopKey,
            LeadingTileGroup,
            RegularTileGroup,
            MetadataShort,
            MetadataGroup,
            Switch,
            LeadingSef,
            RegularSef,
            LeadingTip,
            RegularTip,
            BufferRemovalTiming,
            LayerConfigurationRecord,
            AtlasSegment,
            OperatingPointSet,
            BridgeFrame,
            Msdo,
            RasFrame,
            QuantizationMatrix,
            FilmGrain,
            ContentInterpretation,
            Padding,
        ];
        match v {
            1..=25 => TABLE[v as usize - 1],
            _ => Reserved(v),
        }
    }

    pub fn is_tile_group(self) -> bool {
        use ObuType::*;
        matches!(
            self,
            LeadingTileGroup | RegularTileGroup | ClosedLoopKey | OpenLoopKey | Switch | RasFrame
        )
    }
}

/// obu_header(), section 5.2.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObuHeader {
    pub obu_type: ObuType,
    pub tlayer_id: u8,
    pub mlayer_id: u8,
    pub xlayer_id: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Obu<'a> {
    pub header: ObuHeader,
    /// Everything after the OBU header, including trailing bits.
    pub payload: &'a [u8],
}

impl<'a> Obu<'a> {
    /// Parses one OBU that fills `data`.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let mut r = BitReader::new(data);
        let extension = r.flag()?;
        let obu_type = ObuType::from_raw(r.f(5)? as u8);
        let tlayer_id = r.f(2)? as u8;
        let (mlayer_id, xlayer_id) = if extension {
            (r.f(3)? as u8, r.f(5)? as u8)
        } else if matches!(obu_type, ObuType::Msdo | ObuType::TemporalDelimiter) {
            (0, GLOBAL_XLAYER_ID)
        } else {
            (0, 0)
        };
        Ok(Self {
            header: ObuHeader { obu_type, tlayer_id, mlayer_id, xlayer_id },
            payload: &data[r.position() / 8..],
        })
    }
}

/// Iterates over a length delimited bitstream (annex B). Stops after an error.
pub struct ObuIter<'a> {
    data: &'a [u8],
}

impl<'a> ObuIter<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    fn step(&mut self) -> Result<Obu<'a>> {
        let (size, used) = leb128(self.data)?;
        let rest = &self.data[used..];
        let size = size as usize;
        if size > rest.len() {
            return Err(Error::UnexpectedEnd);
        }
        let (obu, rest) = rest.split_at(size);
        self.data = rest;
        Obu::parse(obu)
    }
}

impl<'a> Iterator for ObuIter<'a> {
    type Item = Result<Obu<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.is_empty() {
            return None;
        }
        let result = self.step();
        if result.is_err() {
            self.data = &[];
        }
        Some(result)
    }
}
