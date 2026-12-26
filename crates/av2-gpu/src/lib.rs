//! Vulkan compute reconstruction for AV2.
//!
//! Portable by design: requires Vulkan 1.3 and a compute queue, and nothing
//! vendor specific. The device is chosen by type, or by name with `AV2_GPU`.

mod bands;
mod block_cache;
mod context;
mod decoder;
mod download;
mod filters;
mod frame;
mod grain;
mod inter;
mod predict;
mod probe;
mod program;
mod team;
mod trace;
mod transform;

pub use block_cache::BlockCache;
pub use context::{Buffer, Context, Error, MemoryUse};
pub use decoder::{Decoder, Waits};
pub use download::{Downloader, HostPicture, HostPlane};
pub use filters::{FilterPass, FilterTimes};
pub use frame::{DecodedFrame, FramePass, FrameTimes, Picture};
pub use grain::GrainPass;
pub use transform::{RunTimes, TransformBatch, TransformPass};

use av2_dsp::plane::Plane;

pub type Result<T> = std::result::Result<T, Error>;

/// Where a plane is in a buffer that holds all planes of a frame, in samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneLayout {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub offset: usize,
    pub len: usize,
}

impl PlaneLayout {
    /// One plane after the other.
    fn of(planes: &[Plane]) -> Vec<Self> {
        let sizes: Vec<_> = planes.iter().map(|plane| (plane.width, plane.height)).collect();
        Self::for_sizes(&sizes)
    }

    /// The layouts of planes with these widths and heights.
    fn for_sizes(sizes: &[(usize, usize)]) -> Vec<Self> {
        let mut offset = 0;
        let layout = |&(width, height): &(usize, usize)| {
            let (stride, len) = Plane::storage(width, height);
            offset += len;
            Self { width, height, stride, offset: offset - len, len }
        };
        sizes.iter().map(layout).collect()
    }

    /// `Plane` in the prediction shaders.
    fn words(&self) -> [i32; 4] {
        [self.width, self.height, self.stride, self.offset].map(|v| v as i32)
    }
}
