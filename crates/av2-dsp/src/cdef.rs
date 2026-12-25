//! The constrained directional enhancement filter, section 7.18.
use crate::plane::Plane;
use std::ops::Range;

/// CDEF direction process for the 8x8 luma block at (`x0`, `y0`): the direction
/// and the variance.
pub fn direction(luma: &Plane, x0: usize, y0: usize, bit_depth: u32) -> (usize, i32) {
    const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let x = (luma.at(x0 + j, y0 + i) >> (bit_depth - 8)) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    let square = |i: usize, j: usize| partial[i][j] * partial[i][j];
    let cost: [i32; 8] = std::array::from_fn(|i| match i {
        2 | 6 => (0..8).map(|j| square(i, j)).sum::<i32>() * DIV_TABLE[8],
        0 | 4 => {
            let pairs = (0..7).map(|j| (square(i, j) + square(i, 14 - j)) * DIV_TABLE[j + 1]);
            pairs.sum::<i32>() + square(i, 7) * DIV_TABLE[8]
        }
        _ => {
            let center = (3..8).map(|j| square(i, j)).sum::<i32>() * DIV_TABLE[8];
            let pairs = (0..3).map(|j| (square(i, j) + square(i, 10 - j)) * DIV_TABLE[2 * j + 2]);
            center + pairs.sum::<i32>()
        }
    });
    let mut best = 0;
    for i in 1..8 {
        if cost[i] > cost[best] {
            best = i;
        }
    }
    (best, (cost[best] - cost[(best + 4) & 7]) >> 10)
}

/// Strengths are scaled to the bit depth.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub primary: i32,
    pub secondary: i32,
    pub damping: i32,
    pub direction: usize,
    pub bit_depth: u32,
}

/// The CDEF filter process for a block. Samples outside `columns` and `rows`
/// are not available.
pub fn filter(
    source: &Plane,
    out: &mut Plane,
    (x0, y0): (usize, usize),
    (w, h): (usize, usize),
    (columns, rows): (&Range<usize>, &Range<usize>),
    params: &Params,
) {
    /// (row, column) of the two taps in each direction.
    const DIRECTIONS: [[(isize, isize); 2]; 8] = [
        [(-1, 1), (-2, 2)],
        [(0, 1), (-1, 2)],
        [(0, 1), (0, 2)],
        [(0, 1), (1, 2)],
        [(1, 1), (2, 2)],
        [(1, 0), (2, 1)],
        [(1, 0), (2, 0)],
        [(1, 0), (2, -1)],
    ];
    const PRIMARY_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
    const SECONDARY_TAPS: [i32; 2] = [2, 1];
    let primary_taps = PRIMARY_TAPS[(params.primary >> (params.bit_depth - 8) & 1) as usize];
    let constrain = |diff: i32, threshold: i32| {
        if threshold == 0 {
            return 0;
        }
        let shift = (params.damping - threshold.ilog2() as i32).max(0);
        (threshold - (diff.abs() >> shift)).clamp(0, diff.abs()) * diff.signum()
    };
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let center = source.at(x, y);
            let (mut sum, mut low, mut high) = (0, center, center);
            let mut tap = |direction: usize, k: usize, weight: i32, strength: i32| {
                let (dy, dx) = DIRECTIONS[direction & 7][k];
                for sign in [-1, 1] {
                    let col = x.wrapping_add_signed(sign * dx);
                    let row = y.wrapping_add_signed(sign * dy);
                    if columns.contains(&col) && rows.contains(&row) {
                        let sample = source.at(col, row);
                        sum += weight * constrain(sample - center, strength);
                        low = low.min(sample);
                        high = high.max(sample);
                    }
                }
            };
            for k in 0..2 {
                tap(params.direction, k, primary_taps[k], params.primary);
                tap(params.direction + 6, k, SECONDARY_TAPS[k], params.secondary);
                tap(params.direction + 2, k, SECONDARY_TAPS[k], params.secondary);
            }
            let value = center + ((8 + sum - i32::from(sum < 0)) >> 4);
            out.data[y * out.stride + x] = value.clamp(low, high) as u16;
        }
    }
}
