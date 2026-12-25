//! Loop restoration filters and the guided detail filter, section 7.20.
//!
//! All filters read from [`Padded`], which holds one stripe with its borders.
use crate::math::{round2, round2_signed};
use crate::tables::restoration::*;

/// Samples of a stripe and up to 8 more on each side.
pub struct Padded {
    x0: isize,
    y0: isize,
    stride: usize,
    data: Vec<i32>,
}

impl Padded {
    const PAD: isize = 8;

    /// Evaluates `at(x, y)` for an area with its borders.
    pub fn new(
        (x, y): (usize, usize),
        (w, h): (usize, usize),
        at: impl Fn(isize, isize) -> i32,
    ) -> Self {
        let (x0, y0) = (x as isize - Self::PAD, y as isize - Self::PAD);
        let (stride, rows) = (w + 2 * Self::PAD as usize, h + 2 * Self::PAD as usize);
        let mut data = Vec::with_capacity(stride * rows);
        for row in 0..rows as isize {
            data.extend((0..stride as isize).map(|col| at(x0 + col, y0 + row)));
        }
        Self { x0, y0, stride, data }
    }

    /// The sample at a position of the plane.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> i32 {
        debug_assert!((0..self.stride as isize).contains(&(x - self.x0)));
        self.data[(y - self.y0) as usize * self.stride + (x - self.x0) as usize]
    }
}

/// (row, column, coefficient) of the taps of the luma filter.
const WIENER_NS_LUMA: [(isize, isize, usize); 32] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 1),
    (0, -1, 1),
    (2, 0, 2),
    (-2, 0, 2),
    (0, 2, 3),
    (0, -2, 3),
    (1, 1, 4),
    (-1, -1, 4),
    (-1, 1, 5),
    (1, -1, 5),
    (2, 1, 6),
    (-2, -1, 6),
    (2, -1, 7),
    (-2, 1, 7),
    (1, 2, 8),
    (-1, -2, 8),
    (1, -2, 9),
    (-1, 2, 9),
    (3, 0, 10),
    (-3, 0, 10),
    (0, 3, 11),
    (0, -3, 11),
    (4, 0, 12),
    (-4, 0, 12),
    (0, 4, 13),
    (0, -4, 13),
    (3, 3, 14),
    (-3, -3, 14),
    (3, -3, 15),
    (-3, 3, 15),
];

const WIENER_NS_CHROMA: [(isize, isize, usize); 12] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 1),
    (0, -1, 1),
    (1, 1, 2),
    (-1, -1, 2),
    (-1, 1, 3),
    (1, -1, 3),
    (2, 0, 4),
    (-2, 0, 4),
    (0, 2, 5),
    (0, -2, 5),
];

/// The non-separable Wiener filter for one sample. `luma` holds luma at the
/// resolution of the chroma plane and is only given for chroma.
pub fn wiener_ns(
    source: &Padded,
    luma: Option<&Padded>,
    (x, y): (isize, isize),
    filter: &[i8; 18],
    bit_depth: u32,
) -> u16 {
    let center = source.at(x, y);
    let mut sum = center << 7;
    let taps = if luma.is_some() { &WIENER_NS_CHROMA[..] } else { &WIENER_NS_LUMA[..] };
    for &(dy, dx, index) in taps {
        sum += (source.at(x + dx, y + dy) - center) * i32::from(filter[index]);
    }
    if let Some(luma) = luma {
        let center = luma.at(x, y);
        for (&(dy, dx, _), &weight) in taps.iter().zip(&filter[6..]) {
            sum += (luma.at(x + dx, y + dy) - center) * i32::from(weight);
        }
    }
    round2(sum, 7).clamp(0, (1 << bit_depth) - 1) as u16
}

/// The pixel classified Wiener filter with its frame level inputs.
#[derive(Clone, Debug)]
pub struct Classifier {
    /// Which of the four sets of filters is used.
    pub filter_set: usize,
    /// What is added to each feature, for each number of skipped samples.
    pub bias: [[i32; 4]; 37],
    pub bit_depth: u32,
}

impl Classifier {
    /// `quantizer` is get_q( qindex, 0 ).
    pub fn new(qindex: i32, quantizer: i32, bit_depth: u32) -> Self {
        const MODE_WEIGHTS: [[i64; 3]; 4] =
            [[-527, 15325, 321], [26436, -17705, 17905], [366, -147, -194], [202, -267, -179]];
        const MODE_OFFSETS: [i64; 4] = [-547, -21565, -573, -680];
        const QSTEP_SHIFT: u32 = 13;
        // get_filter_set_index()
        let filter_set = match qindex {
            ..130 => 0,
            130..190 => 1,
            190..220 => 2,
            _ => 3,
        };
        // get_qval_given_tskip()
        let qstep = i64::from(round2(quantizer, bit_depth - 8));
        let bias = std::array::from_fn(|skipped| {
            let skipped = 7 * skipped as i64;
            let product = (skipped * qstep + 128) >> 8;
            std::array::from_fn(|i| {
                let [skip_weight, step_weight, product_weight] = MODE_WEIGHTS[i];
                let value = skip_weight * (skipped << (QSTEP_SHIFT - 8))
                    + step_weight * qstep
                    + product_weight * product;
                let value = 255 * (MODE_OFFSETS[i] + round2_signed(value, QSTEP_SHIFT));
                // Features are below 2^29 and results above 2^22 all count as the
                // largest one, so this limit changes nothing. It avoids overflow.
                value.clamp(-(1 << 30), 1 << 30) as i32
            })
        });
        Self { filter_set, bias, bit_depth }
    }

    /// The class of the 4x4 block at (`x`, `y`). `block_end` is the last column
    /// of the 64x64 block inside the tile, `skip` returns LrTxSkip.
    pub fn class(
        &self,
        source: &Padded,
        (x, y): (isize, isize),
        block_end: isize,
        skip: impl Fn(isize, isize) -> bool,
    ) -> usize {
        const NORMALIZER: [i32; 3] = [3739, 3273, 3074];
        let mut features = [0; 4];
        let mut skipped = 0;
        for dy in -1..=4 {
            for dx in -1..=4 {
                let (col, row) = ((x + dx).min(block_end + 2), y + dy);
                let center = 2 * source.at(col, row);
                let second = |dx: isize, dy: isize| {
                    let sum = source.at(col + dx, row + dy) + source.at(col - dx, row - dy);
                    (sum - center).abs()
                };
                features[1] += second(0, 1);
                features[2] += second(1, -1);
                features[3] += second(1, 1);
                skipped += usize::from(skip(col, row));
            }
        }
        for (feature, normalizer) in features[1..].iter_mut().zip(NORMALIZER) {
            let shift = self.bit_depth - 8;
            *feature = (*feature * normalizer + (1 << shift >> 1)) >> shift;
        }
        let mut lut_index = 0;
        for (feature, bias) in features.iter().zip(self.bias[skipped]) {
            let value = round2_signed(i64::from(feature + bias), 14).clamp(0, 255) >> 5;
            lut_index = lut_index << 3 | value as usize;
        }
        PC_WIENER_LUT_TO_CLASS[lut_index].into()
    }

    /// Filters one sample with the filter of its class.
    pub fn filter(&self, source: &Padded, (x, y): (isize, isize), class: usize) -> u16 {
        let set = self.filter_set;
        let filter = &PC_WIENER_FILTERS[set][usize::from(PC_WIENER_SUB_CLASSIFY[set][class])];
        let mut sum = source.at(x, y) << 7;
        // The first 24 taps are those of the non-separable filter; then the center.
        for &(dy, dx, index) in &WIENER_NS_LUMA[..24] {
            sum += source.at(x + dx, y + dy) * i32::from(filter[index]);
        }
        sum += source.at(x, y) * i32::from(filter[12]);
        round2(sum, 7).clamp(0, (1 << self.bit_depth) - 1) as u16
    }
}

/// Which set of tables the guided detail filter uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdfTables {
    /// refDstIdx
    pub reference: usize,
    /// qpIdx
    pub qp: usize,
}

/// The guided detail filter of intra frames for one 4x4 block, added to `out`.
pub fn gdf(
    source: &Padded,
    (x, y): (isize, isize),
    tables: GdfTables,
    pixel_scale: i32,
    bit_depth: u32,
    out: &mut [u16],
    stride: usize,
) {
    /// Gdf_Coords
    const COORDS: [(isize, isize); 18] = [
        (6, 0),
        (5, 0),
        (4, 0),
        (3, 0),
        (2, 1),
        (2, 0),
        (2, -1),
        (1, 2),
        (1, 1),
        (1, 0),
        (1, -1),
        (1, -2),
        (0, 6),
        (0, 5),
        (0, 4),
        (0, 3),
        (0, 2),
        (0, 1),
    ];
    /// (row, column) for vertical, horizontal and the two diagonals.
    const GRADIENTS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];
    let GdfTables { reference, qp } = tables;
    let (alphas, biases) = (&GDF_ALPHA[reference][qp], &GDF_BIAS[reference][qp]);
    let weights = &GDF_WEIGHT[reference][qp];
    let (scale, errors) = match reference.checked_sub(1) {
        None => (8, &GDF_INTRA_ERROR[qp][..]),
        Some(i) => (5, &GDF_INTER_ERROR[i][qp][..]),
    };
    let max = (1 << bit_depth) - 1;
    for (block_y, block_x) in [(0, 0), (0, 2), (2, 0), (2, 2)] {
        let sums = GRADIENTS.map(|(dy, dx)| {
            let mut sum = 0;
            for row in y + block_y - 1..y + block_y + 3 {
                for col in x + block_x - 1..x + block_x + 3 {
                    sum += (2 * source.at(col, row)
                        - source.at(col - dx, row - dy)
                        - source.at(col + dx, row + dy))
                    .abs();
                }
            }
            sum
        });
        let class = usize::from(sums[0] <= sums[1]) + 2 * usize::from(sums[2] <= sums[3]);
        for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (row, col) = (block_y + i, block_x + j);
            let center = source.at(x + col, y + row);
            let mut index = [0; 3];
            for k in 0..22 {
                let alpha = i32::from(alphas[k][class]);
                let value = if let Some(&(dy, dx)) = COORDS.get(k) {
                    let detail = |sign: isize| {
                        let sample = source.at(x + col + sign * dx, y + row + sign * dy);
                        ((sample - center) << 10u32.saturating_sub(bit_depth)).clamp(-alpha, alpha)
                    };
                    (detail(-1) + detail(1)).clamp(-512, 511)
                } else {
                    (sums[k - 18] >> if bit_depth == 8 { 2 } else { 4 }).min(alpha)
                };
                for (sum, weights) in index.iter_mut().zip(weights) {
                    *sum += value * i32::from(weights[k][class]);
                }
            }
            let mut position = 0;
            for (sum, bias) in index.into_iter().zip(biases) {
                let v = round2_signed(i64::from((sum + i32::from(*bias)) * scale), 15) as i32;
                position = position * scale * 2 + v.clamp(-scale, scale - 1) + scale;
            }
            let error = i32::from(errors[position as usize]) * pixel_scale;
            let error = round2_signed(error.into(), 12 - bit_depth) as i32;
            let sample = &mut out[row as usize * stride + col as usize];
            *sample = (i32::from(*sample) + error).clamp(0, max) as u16;
        }
    }
}
