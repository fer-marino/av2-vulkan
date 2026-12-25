//! Inverse primary transforms, section 7.15.

use crate::math::round2;
pub use crate::tables::kernels;
use kernels::*;

/// Transform sizes in bitstream order (table of TX_SIZES_ALL).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TxSize(u8);

/// (log2 width, log2 height, row shift, column shift)
const SIZES: [(u8, u8, u8, u8); 25] = [
    (2, 2, 7, 10),
    (3, 3, 7, 11),
    (4, 4, 6, 13),
    (5, 5, 6, 13),
    (6, 6, 6, 13),
    (2, 3, 7, 10),
    (3, 2, 7, 10),
    (3, 4, 7, 11),
    (4, 3, 7, 11),
    (4, 5, 6, 12),
    (5, 4, 6, 12),
    (5, 6, 6, 12),
    (6, 5, 6, 12),
    (2, 4, 6, 12),
    (4, 2, 6, 12),
    (3, 5, 6, 13),
    (5, 3, 6, 13),
    (4, 6, 6, 13),
    (6, 4, 6, 13),
    (2, 5, 7, 11),
    (5, 2, 7, 11),
    (3, 6, 6, 12),
    (6, 3, 6, 12),
    (2, 6, 6, 13),
    (6, 2, 6, 13),
];

impl TxSize {
    pub const TX_4X4: Self = Self(0);

    pub fn all() -> impl Iterator<Item = Self> {
        (0..SIZES.len() as u8).map(Self)
    }

    pub fn from_index(index: usize) -> Option<Self> {
        (index < SIZES.len()).then_some(Self(index as u8))
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// log2 of the width and height in samples.
    pub fn log2_dims(self) -> (u32, u32) {
        let s = SIZES[self.index()];
        (s.0.into(), s.1.into())
    }

    /// Width and height in samples.
    pub fn dims(self) -> (usize, usize) {
        let (w, h) = self.log2_dims();
        (1 << w, 1 << h)
    }

    /// Size of the coefficient block: only the lowest 32 frequencies are coded.
    pub fn coded_dims(self) -> (usize, usize) {
        let (w, h) = self.dims();
        (w.min(32), h.min(32))
    }

    /// Right shift after the row and after the column transform.
    pub fn shifts(self) -> (u32, u32) {
        let s = SIZES[self.index()];
        (s.2.into(), s.3.into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tx1d {
    Dct,
    Identity,
    Adst,
    Fdst,
    Ddtx,
    /// DDTX with the output order reversed.
    Fddt,
}

impl Tx1d {
    /// The kernel matrix, or `None` for identity and for sizes without this type.
    pub fn kernel(self, size: usize) -> Option<&'static [i8]> {
        Some(match (self, size) {
            (Self::Dct, 4) => &DCT4,
            (Self::Dct, 8) => &DCT8,
            (Self::Dct, 16) => &DCT16,
            (Self::Dct, 32) => &DCT32,
            (Self::Adst, 4) => &ADST4,
            (Self::Adst, 8) => &ADST8,
            (Self::Adst, 16) => &ADST16,
            (Self::Fdst, 4) => &FDST4,
            (Self::Fdst, 8) => &FDST8,
            (Self::Fdst, 16) => &FDST16,
            (Self::Ddtx | Self::Fddt, 8) => &DDTX8,
            (Self::Ddtx | Self::Fddt, 16) => &DDTX16,
            _ => return None,
        })
    }
}

/// The transform of one block after resolving PlaneTxType.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TxKind {
    Lossy {
        row: Tx1d,
        col: Tx1d,
    },
    /// Lossless 4x4 Walsh-Hadamard transform.
    Wht,
}

impl TxKind {
    /// Resolves PlaneTxType (`tx_type`, 0..16) for a size. `ddt` selects the data
    /// driven transforms (useDdt). `None` if the size has no such transform.
    pub fn from_tx_type(tx_type: usize, size: TxSize, ddt: bool) -> Option<Self> {
        use Tx1d::*;
        /// Transform_1d_Type: (row, column).
        const TYPES: [(Tx1d, Tx1d); 16] = [
            (Dct, Dct),
            (Dct, Adst),
            (Adst, Dct),
            (Adst, Adst),
            (Dct, Fdst),
            (Fdst, Dct),
            (Fdst, Fdst),
            (Fdst, Adst),
            (Adst, Fdst),
            (Identity, Identity),
            (Identity, Dct),
            (Dct, Identity),
            (Identity, Adst),
            (Adst, Identity),
            (Identity, Fdst),
            (Fdst, Identity),
        ];
        let resolve = |t: Tx1d, n: usize| {
            let t = match t {
                Adst if ddt && n != 4 => Ddtx,
                Fdst if ddt && n != 4 => Fddt,
                t => t,
            };
            (t == Identity || t.kernel(n).is_some()).then_some(t)
        };
        let (row, col) = *TYPES.get(tx_type)?;
        let (w, h) = size.coded_dims();
        Some(Self::Lossy { row: resolve(row, w)?, col: resolve(col, h)? })
    }
}

/// 1D transform of `src`, clamped to `range` signed bits.
fn inverse_1d(kind: Tx1d, src: &[i32], shift: u32, range: u32, out: &mut [i32]) {
    let n = src.len();
    let limit = 1 << (range - 1);
    for i in 0..n {
        let sum = match kind.kernel(n) {
            None => {
                debug_assert_eq!(kind, Tx1d::Identity);
                const SCALE: [i32; 4] = [128, 181, 256, 362];
                src[i] * SCALE[n.ilog2() as usize - 2]
            }
            Some(kernel) => {
                let column = if kind == Tx1d::Fddt { n - 1 - i } else { i };
                (0..n).map(|j| i32::from(kernel[j * n + column]) * src[j]).sum()
            }
        };
        out[i] = round2(sum, shift).clamp(-limit, limit - 1);
    }
}

fn inverse_wht(src: [i32; 4], shift: u32) -> [i32; 4] {
    let [mut a, mut c, mut d, mut b] = src.map(|v| v >> shift);
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    [a, b, c, d]
}

/// Residual of one block in coded_dims(), row by row (section 7.15.4.1).
pub fn inverse_2d(size: TxSize, kind: TxKind, bit_depth: u32, coefs: &[i32]) -> Vec<i32> {
    let (w, h) = size.coded_dims();
    assert_eq!(coefs.len(), w * h);
    let mut buf = coefs.to_vec();
    match kind {
        TxKind::Wht => {
            assert_eq!(size, TxSize::TX_4X4);
            for row in buf.as_chunks_mut::<4>().0 {
                *row = inverse_wht(*row, 3);
            }
            for x in 0..4 {
                let col = inverse_wht([buf[x], buf[x + 4], buf[x + 8], buf[x + 12]], 0);
                for (y, v) in col.into_iter().enumerate() {
                    buf[y * 4 + x] = v;
                }
            }
        }
        TxKind::Lossy { row, col } => {
            let (log2_w, log2_h) = size.log2_dims();
            let (row_shift, col_shift) = size.shifts();
            if (log2_w + log2_h) % 2 == 1 {
                for c in &mut buf {
                    *c = round2(*c * 2896, 12);
                }
            }
            let mut out = [0; 32];
            for line in buf.chunks_exact_mut(w) {
                inverse_1d(row, line, row_shift, bit_depth + 8, &mut out[..w]);
                line.copy_from_slice(&out[..w]);
            }
            let mut line = [0; 32];
            for x in 0..w {
                for y in 0..h {
                    line[y] = buf[y * w + x];
                }
                inverse_1d(col, &line[..h], col_shift, bit_depth + 1, &mut out[..h]);
                for y in 0..h {
                    buf[y * w + x] = out[y];
                }
            }
        }
    }
    buf
}

/// Adds the residual of one block to the prediction in `dst`. 64-sample
/// dimensions are reconstructed by sample duplication.
pub fn inverse_add(
    size: TxSize,
    kind: TxKind,
    bit_depth: u32,
    coefs: &[i32],
    dst: &mut [u16],
    stride: usize,
) {
    add_residual(size, &inverse_2d(size, kind, bit_depth, coefs), bit_depth, dst, stride);
}

/// The residual of a lossless block without a transform, in coded_dims().
pub fn lossless_identity(size: TxSize, coefs: &[i32]) -> Vec<i32> {
    let (w, h) = size.coded_dims();
    let shift = 3 - u32::from(w * h > 256) - u32::from(w * h > 1024);
    coefs.iter().map(|v| v >> shift).collect()
}

/// Undoes DPCM: each residual is the difference to the one before it.
pub fn accumulate(residual: &mut [i32], w: usize, vertical: bool) {
    for i in 0..residual.len() {
        if vertical && i >= w {
            residual[i] += residual[i - w];
        } else if !vertical && i % w > 0 {
            residual[i] += residual[i - 1];
        }
    }
}

pub fn add_residual(
    size: TxSize,
    residual: &[i32],
    bit_depth: u32,
    dst: &mut [u16],
    stride: usize,
) {
    let (w, h) = size.dims();
    let (coded_w, coded_h) = size.coded_dims();
    let max = (1 << bit_depth) - 1;
    for y in 0..h {
        for x in 0..w {
            let r = residual[(y * coded_h / h) * coded_w + x * coded_w / w];
            let p = &mut dst[y * stride + x];
            *p = (i32::from(*p) + r).clamp(0, max) as u16;
        }
    }
}
