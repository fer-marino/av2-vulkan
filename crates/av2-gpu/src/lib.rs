//! Vulkan compute reconstruction for AV2.
//!
//! Portable by design: requires Vulkan 1.3 and a compute queue, and nothing
//! vendor specific. The device is chosen by type, or by name with `AV2_GPU`.

mod context;
mod filters;
mod transform;

pub use context::{Buffer, Context, Error, MemoryUse};
pub use filters::{FilterPass, FilterStage, FilterTimes};
pub use transform::{RunTimes, TransformBatch, TransformPass};

pub type Result<T> = std::result::Result<T, Error>;
