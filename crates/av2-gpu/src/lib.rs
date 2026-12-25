//! Vulkan compute reconstruction for AV2.
//!
//! Portable by design: requires Vulkan 1.3 and a compute queue, and nothing
//! vendor specific. The device is chosen by type, or by name with `AV2_GPU`.

mod context;
mod decoder;
mod filters;
mod frame;
mod inter;
mod predict;
mod program;
mod transform;

pub use context::{Buffer, Context, Error, MemoryUse};
pub use decoder::Decoder;
pub use filters::{FilterPass, FilterTimes};
pub use frame::{DecodedFrame, FramePass, FrameTimes, Picture};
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
        let mut offset = 0;
        let layout = |plane: &Plane| {
            let len = plane.data.len();
            offset += len;
            let &Plane { width, height, stride, .. } = plane;
            Self { width, height, stride, offset: offset - len, len }
        };
        planes.iter().map(layout).collect()
    }

    /// `Plane` in the prediction shaders.
    fn words(&self) -> [i32; 4] {
        [self.width, self.height, self.stride, self.offset].map(|v| v as i32)
    }
}
