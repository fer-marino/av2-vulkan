//! Vulkan compute for AV2: reconstruction when decoding, the forward transform
//! and quantization when encoding.
//!
//! Portable by design: requires Vulkan 1.3 and a compute queue, and nothing
//! vendor specific. The device is chosen by type, or by name with `AV2_GPU`.

mod bands;
mod block_cache;
mod context;
mod decoder;
mod denoise;
mod download;
mod filters;
mod forward;
mod frame;
mod grain;
mod inter;
mod plan;
mod predict;
mod program;
mod stored;
mod team;
mod trace;
pub mod timers;
mod transform;
mod trial;

pub use block_cache::BlockCache;
pub use context::{Buffer, Context, Error, MemoryUse};
pub use decoder::{Decoder, Waits};
pub use denoise::{DenoiseInput, DenoisePass};
pub use download::{Downloader, HostPicture, HostPlane};
pub use filters::{FilterPass, FilterTimes, FilterTrials};
pub use forward::{ForwardBlock, ForwardPass, LOG2_SIZES, coded, dct_shifts};
pub use frame::{DecodedFrame, FramePass, FrameTimes, Picture};
pub use grain::GrainPass;
pub use plan::{
    Found, KINDS, Pair, PlanArea, PlanInput, PlanNumbers, PlanOutput, PlanPass, PlanWay, TipInput,
    UNKNOWN, Wanted,
};
pub use stored::Stored;
pub use transform::{RunTimes, TransformBatch, TransformPass};
pub use trial::{
    NO_PLACE, TrialBlock, TrialInput, TrialNode, TrialOutput, TrialPass, TrialStep, TrialWay,
};

use av2_dsp::plane::Plane;

pub type Result<T> = std::result::Result<T, Error>;

/// A tuning knob from the environment, for measurements: `AV2_<NAME>` with a default.
pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default).max(1)
}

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
