//! AV2 bitstream parsing, following the AV2 v1.0.0 specification.
//!
//! Section numbers in comments refer to that document. Input is untrusted:
//! every read is bounds checked and malformed data returns an [`Error`].
#![forbid(unsafe_code)]

mod bits;
mod block;
mod cdfs;
mod film_grain;
mod frame;
mod inter_header;
mod motion;
mod multi_frame;
mod obu;
mod sequence;
mod stream;
mod symbol;
pub mod tables;
mod tile;
mod tile_data;

pub use bits::BitReader;
pub use block::*;
pub use cdfs::Cdfs;
pub use film_grain::{ChromaMix, FilmGrain, GrainModel, GrainPoints};
pub use frame::*;
pub use inter_header::*;
pub use motion::*;
pub use obu::{Obu, ObuHeader, ObuIter, ObuType, GLOBAL_XLAYER_ID};
pub use sequence::{
    ChromaFormat, DrlReorder, OpflRefine, SegmentationParams, SequenceHeader, SuperblockSize,
};
pub use stream::{CodedFrame, Event, FrameIds, FrameTask, StreamParser};
pub use tile::TileInfo;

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
