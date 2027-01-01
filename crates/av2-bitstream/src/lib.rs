//! AV2 bitstream parsing, following the AV2 v1.0.0 specification.
//!
//! Section numbers in comments refer to that document. Input is untrusted:
//! every read is bounds checked and malformed data returns an [`Error`].
//!
//! The crate has no `unsafe` code except for the SSE2 instructions of the symbol decoder
//! on x86-64, which every processor of that architecture provides.
#![deny(unsafe_code)]

mod bits;
mod block;
mod cdfs;
mod content_interpretation;
mod encode;
mod film_grain;
mod frame;
mod header_writer;
mod inter_header;
mod ivf;
mod level_bits;
mod motion;
mod multi_frame;
mod obu;
mod sequence;
mod stream;
mod symbol;
// The encoder is used by the tests so far, and by the encoder later.
#[allow(dead_code)]
mod symbol_writer;
pub mod tables;
mod tile;
mod tile_data;
mod tile_writer;

pub use bits::{BitReader, leb128};
pub use block::*;
pub use cdfs::Cdfs;
pub use content_interpretation::{ColorInfo, ContentInterpretation, TimingInfo};
pub use encode::{Encode, TileEncoder, encode_tile};
pub use film_grain::{ChromaMix, FilmGrain, GrainModel, GrainPoints};
pub use frame::*;
pub use header_writer::{write_obu, write_tiles};
pub use inter_header::*;
pub use ivf::{IvfFrame, IvfHeader, extract_obu_bytes, is_ivf, parse_ivf};
pub use level_bits::{LevelBits, LevelContext};
pub use motion::*;
pub use obu::{GLOBAL_XLAYER_ID, Obu, ObuHeader, ObuIter, ObuType};
pub use sequence::{
    ChromaFormat, DrlReorder, OpflRefine, SegmentationParams, SequenceHeader, SuperblockSize,
    VisibleArea,
};
pub use stream::{CodedFrame, DEFAULT_MAX_FRAME_PIXELS, Event, FrameIds, FrameTask, StreamParser};
pub use symbol::Symbols;
pub use tile::TileInfo;
pub use tile_data::{Partition, TCQ_NEXT_STATE, transform_types};
pub use tile_writer::{
    Blend, LumaTransform, Motion, TileSymbols, WarpChoice, WarpDelta, likely_y_modes,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The data ended before the syntax structure did.
    UnexpectedEnd,
    /// The bitstream breaks a conformance requirement.
    Invalid(&'static str),
    /// Valid or reserved syntax that this decoder does not handle.
    Unsupported(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnexpectedEnd => f.write_str("unexpected end of data"),
            Error::Invalid(m) => write!(f, "invalid bitstream: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported bitstream: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
