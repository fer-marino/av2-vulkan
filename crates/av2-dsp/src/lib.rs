//! Scalar AV2 reconstruction kernels.
//!
//! These follow the specification literally and favour clarity over speed. They
//! are the bit-exact model that the GPU shaders are tested against, and are
//! themselves tested against the reference decoder.
#![forbid(unsafe_code)]

pub mod testing;
pub mod transform;

mod tables {
    pub mod kernels;
}
