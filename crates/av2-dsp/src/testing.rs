//! Deterministic test data shared by the tests of several crates. The generator
//! is mirrored in tools/golden_txfm.c, so changes here invalidate golden files.

use crate::transform::TxSize;

/// xorshift32
pub struct Rng(pub u32);

impl Rng {
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Every coefficient spans the full legal range, which exercises clamping.
    Dense,
    /// Small coefficients in the low-frequency corner, as in real streams.
    Sparse,
    DcOnly,
}

pub const FILLS: [Fill; 3] = [Fill::Dense, Fill::Sparse, Fill::DcOnly];

pub fn coefficients(rng: &mut Rng, size: TxSize, bit_depth: u32, fill: Fill) -> Vec<i32> {
    let (w, h) = size.coded_dims();
    let limit = 1i32 << (bit_depth + 7);
    let mut coefs = vec![0; w * h];
    for (i, c) in coefs.iter_mut().enumerate() {
        let r = rng.next_u32();
        *c = match fill {
            Fill::Dense => (r % (2 * limit) as u32) as i32 - limit,
            Fill::Sparse if i % w < 4 && i / w < 4 => (r % 2048) as i32 - 1024,
            Fill::DcOnly if i == 0 => (r % 8192) as i32 - 4096,
            _ => 0,
        };
    }
    coefs
}

pub fn fnv1a(hash: u32, value: u16) -> u32 {
    value.to_le_bytes().iter().fold(hash, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}

pub const FNV_START: u32 = 0x811c_9dc5;
