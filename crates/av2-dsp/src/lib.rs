//! Scalar AV2 reconstruction kernels.
//!
//! These follow the specification literally and favour clarity over speed. They
//! are the bit-exact model that the GPU shaders are tested against, and are
//! themselves tested against the reference decoder.
#![forbid(unsafe_code)]

pub mod ccso;
pub mod cdef;
pub mod cfl;
pub mod deblock;
pub mod inter;
pub mod intra;
pub mod math;
pub mod plane;
pub mod restoration;
pub mod scan;
pub mod secondary;
pub mod tables;
pub mod testing;
pub mod transform;
