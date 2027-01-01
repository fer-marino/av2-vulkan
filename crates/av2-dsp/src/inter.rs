//! Inter prediction, section 7.13.3.
use crate::math::*;
use crate::plane::Plane;
use crate::tables::inter::{EXT_WARPED_FILTERS, WARPED_FILTERS};

/// Fractional bits of positions in the reference frame, SCALE_SUBPEL_BITS.
pub const POSITION_BITS: u32 = 10;
/// Scale factors are relative to `1 << REF_SCALE_SHIFT`.
const REF_SCALE_SHIFT: u32 = 14;
/// InterRound0
const ROUND0: u32 = 3;
/// The value of interp_filter for the bilinear filter
const BILINEAR: u8 = 3;
/// The sum of the taps of a filter is a power of two.
const FILTER_BITS: u32 = 7;
const WARP_BITS: u32 = 16;

/// How much precision the prediction keeps for the combination with another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Samples before Clip1().
    Single,
    /// With [`COMPOUND_BITS`] more bits.
    Compound,
}

/// InterPostRound of compound predictions.
pub const COMPOUND_BITS: u32 = 4;

impl Precision {
    /// InterRound1
    fn round(self) -> u32 {
        match self {
            Precision::Single => 11,
            Precision::Compound => 7,
        }
    }
}

/// The part of a reference plane that can be read; samples outside repeat its edge.
/// Coordinates are inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Bounds {
    pub fn of(plane: &Plane) -> Self {
        Self { left: 0, top: 0, right: plane.width as i32 - 1, bottom: plane.height as i32 - 1 }
    }

    /// The samples that the filters of a `w` x `h` block at `position` read.
    pub fn around(self, position: &Position, (w, h): (usize, usize)) -> Self {
        // Filters for four samples are shorter.
        self.limited(position, (w, h), [w, h].map(|n| if n == 4 { (1, 2) } else { (3, 4) }))
    }

    /// Like [`Bounds::around`], but for the long filters in any case.
    pub fn around_long(self, position: &Position, size: (usize, usize)) -> Self {
        self.limited(position, size, [(3, 4); 2])
    }

    fn limited(
        self,
        p: &Position,
        (w, h): (usize, usize),
        [across, down]: [(i32, i32); 2],
    ) -> Self {
        let range = |start: i32, step: i32, n: usize, (before, after): (i32, i32), last: i32| {
            let end = start + step * (n as i32 - 1);
            [
                ((start >> POSITION_BITS) - before).clamp(0, last),
                ((end >> POSITION_BITS) + after).clamp(0, last),
            ]
        };
        let [left, right] = range(p.x, p.step_x, w, across, self.right);
        let [top, bottom] = range(p.y, p.step_y, h, down, self.bottom);
        Self { left, top, right, bottom }
    }

    /// Samples of a row from `x` on, as many as `buffer` has, which is used at the edges
    fn row<'a>(&self, plane: &'a Plane, x: i32, y: i32, buffer: &'a mut [u16]) -> &'a [u16] {
        let row = &plane.data[y.clamp(self.top, self.bottom) as usize * plane.stride..];
        if x >= self.left && x + buffer.len() as i32 - 1 <= self.right {
            return &row[x as usize..][..buffer.len()];
        }
        // The samples inside, and those at the ends for the others
        let count = buffer.len() as i32;
        let start = (self.left - x).clamp(0, count);
        let end = (self.right + 1 - x).clamp(start, count);
        let (from, to) = (start as usize, end as usize);
        buffer[..from].fill(row[self.left as usize]);
        buffer[to..].fill(row[self.right as usize]);
        if from < to {
            buffer[from..to].copy_from_slice(&row[(x + start) as usize..(x + end) as usize]);
        }
        buffer
    }

    fn sample(&self, plane: &Plane, x: i32, y: i32) -> i32 {
        let (x, y) = (x.clamp(self.left, self.right), y.clamp(self.top, self.bottom));
        plane.at(x as usize, y as usize)
    }
}

/// Where a block starts in the reference frame, and the distance between its samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub x: i32,
    pub y: i32,
    pub step_x: i32,
    pub step_y: i32,
}

impl Position {
    /// The motion vector scaling process, section 7.13.3.17. `mv` is in units of
    /// 1/16 luma sample: row, column. `scales` is relative to `1 << 14`.
    pub fn new((x, y): (usize, usize), mv: [i32; 2], scales: [i32; 2]) -> Self {
        let map = |at: usize, mv: i32, scale: i32| {
            let origin = i64::from(at as i32 * 16 + mv + 8);
            let base = origin * i64::from(scale) - (8 << REF_SCALE_SHIFT);
            round2_signed(base, REF_SCALE_SHIFT + 4 - POSITION_BITS) as i32 + 32
        };
        let step = |scale: i32| round2_signed(scale.into(), REF_SCALE_SHIFT - POSITION_BITS) as i32;
        Self {
            x: map(x, mv[1], scales[0]),
            y: map(y, mv[0], scales[1]),
            step_x: step(scales[0]),
            step_y: step(scales[1]),
        }
    }

    /// RefStartX and RefStartY
    pub fn sample(&self) -> [i32; 2] {
        [self.x >> POSITION_BITS, self.y >> POSITION_BITS]
    }
}

/// The displacement in a plane, in units of 1/16 sample, of a motion vector in units
/// of 1/8 luma sample.
pub fn displacement(mv: [i32; 2], (ss_x, ss_y): (u32, u32)) -> [i32; 2] {
    [(2 * mv[0]) >> ss_y, (2 * mv[1]) >> ss_x]
}

/// Like [`displacement`], for a motion vector in units of 1/16 luma sample.
pub fn displacement_16th(mv: [i32; 2], (ss_x, ss_y): (u32, u32)) -> [i32; 2] {
    let half = |v: i32, shift: u32| round2_signed(v.into(), shift) as i32;
    [half(mv[0], ss_y), half(mv[1], ss_x)]
}

/// Index of the filter in SUBPEL_FILTERS for `n` samples along one side.
fn filter_index(filter: u8, n: usize) -> usize {
    match filter {
        0 | 2 if n <= 4 => 4,
        1 if n <= 4 => 5,
        _ => filter.into(),
    }
}

/// Sums the products of eight inputs with the taps of a filter.
#[inline(always)]
fn filter_row<T: Copy + Into<i32>>(rows: [&[T]; 8], taps: &[i32; 8], round: u32, out: &mut [i32]) {
    // Only sharp filters use the first and the last input.
    if taps[0] == 0 && taps[7] == 0 {
        filter_row_with::<T, 1, 7>(rows, taps, round, out);
    } else {
        filter_row_with::<T, 0, 8>(rows, taps, round, out);
    }
}

/// [`filter_row`] if the taps before `FIRST` and from `END` on are 0
#[inline(always)]
fn filter_row_with<T: Copy + Into<i32>, const FIRST: usize, const END: usize>(
    rows: [&[T]; 8],
    taps: &[i32; 8],
    round: u32,
    out: &mut [i32],
) {
    #[inline(always)]
    fn part<T: Copy + Into<i32>, const N: usize, const FIRST: usize, const END: usize>(
        rows: [&[T; N]; 8],
        taps: &[i32; 8],
        round: u32,
        out: &mut [i32; N],
    ) {
        let mut sums = [1 << (round - 1); N];
        for (row, tap) in rows[FIRST..END].iter().zip(&taps[FIRST..END]) {
            for i in 0..N {
                sums[i] += tap * row[i].into();
            }
        }
        *out = sums.map(|sum| sum >> round);
    }
    let (chunks, rest) = out.as_chunks_mut::<8>();
    let end = chunks.len() * 8;
    let chunks_of_rows = rows.map(|row| row.as_chunks::<8>().0);
    for (x, out) in chunks.iter_mut().enumerate() {
        part::<T, 8, FIRST, END>(chunks_of_rows.map(|row| &row[x]), taps, round, out);
    }
    // Blocks have 4 columns or a multiple of 8.
    let (chunks, rest) = rest.as_chunks_mut::<4>();
    for out in chunks {
        let row = |row: &'_ [T]| -> [T; 4] { std::array::from_fn(|i| row[end + i]) };
        let rows = rows.map(row);
        part::<T, 4, FIRST, END>(rows.each_ref(), taps, round, out);
    }
    for (i, out) in (rows[0].len() - rest.len()..).zip(rest) {
        *out = round2(rows.iter().zip(taps).map(|(row, tap)| tap * row[i].into()).sum(), round);
    }
}

/// The block inter prediction process, section 7.13.3.18. `filter` is a value of
/// interp_filter.
pub fn translate(
    plane: &Plane,
    bounds: &Bounds,
    position: &Position,
    (w, h): (usize, usize),
    filter: u8,
    precision: Precision,
) -> Vec<i32> {
    let &Position { x, y, step_x, step_y } = position;
    let one = 1 << POSITION_BITS;
    let filters = &SUBPEL_FILTERS[filter_index(filter, w)];
    if (step_x, step_y) == (one, one) && filter == BILINEAR {
        return bilinear(plane, bounds, (x, y), (w, h), precision);
    }
    if (step_x, step_y) == (one, one) {
        let (left, top) = ((x >> POSITION_BITS) - 3, (y >> POSITION_BITS) - 3);
        let across = filters[(x >> 6 & 15) as usize].map(i32::from);
        let down = SUBPEL_FILTERS[filter_index(filter, h)][(y >> 6 & 15) as usize].map(i32::from);
        // Without a fraction only the rows of the block matter.
        let (first, count) = if y >> 6 & 15 == 0 { (3, 1) } else { (0, 8) };
        let mut intermediate = vec![0; (h + count - 1) * w];
        let mut buffer = [0; 256 + 7];
        for (y, row) in (top + first..).zip(intermediate.chunks_exact_mut(w)) {
            let samples = bounds.row(plane, left, y, &mut buffer[..w + 7]);
            if x >> 6 & 15 == 0 {
                for (value, &sample) in row.iter_mut().zip(&samples[3..]) {
                    *value = i32::from(sample) << (FILTER_BITS - ROUND0);
                }
            } else {
                filter_row(std::array::from_fn(|t| &samples[t..t + w]), &across, ROUND0, row);
            }
        }
        let round = precision.round();
        if count == 1 {
            let scale = |value: &mut i32| *value = round2(*value << FILTER_BITS, round);
            intermediate.iter_mut().for_each(scale);
            return intermediate;
        }
        let mut predicted = vec![0; w * h];
        for (r, row) in predicted.chunks_exact_mut(w).enumerate() {
            let rows = std::array::from_fn(|t| &intermediate[(r + t) * w..][..w]);
            filter_row(rows, &down, round, row);
        }
        return predicted;
    }
    let rows = ((((h as i32 - 1) * step_y + one - 1) >> POSITION_BITS) + 8) as usize;
    let mut intermediate = vec![0; rows * w];
    for (r, row) in intermediate.chunks_exact_mut(w).enumerate() {
        let y = (y >> POSITION_BITS) + r as i32 - 3;
        for (c, value) in row.iter_mut().enumerate() {
            let p = x + step_x * c as i32;
            let taps = &filters[(p >> 6 & 15) as usize];
            let at = |t: usize| bounds.sample(plane, (p >> POSITION_BITS) + t as i32 - 3, y);
            let sum = (0..8).filter(|&t| taps[t] != 0).map(|t| i32::from(taps[t]) * at(t)).sum();
            *value = round2(sum, ROUND0);
        }
    }
    let filters = &SUBPEL_FILTERS[filter_index(filter, h)];
    let mut predicted = Vec::with_capacity(w * h);
    for r in 0..h {
        let p = (y & (one - 1)) + step_y * r as i32;
        let taps = &filters[(p >> 6 & 15) as usize];
        let start = (p >> POSITION_BITS) as usize * w;
        predicted.extend((start..start + w).map(|i| {
            let sum = (0..8).map(|t| i32::from(taps[t]) * intermediate[i + t * w]).sum();
            round2(sum, precision.round())
        }));
    }
    predicted
}

/// [`translate`] with the bilinear filter and without a change of size
fn bilinear(
    plane: &Plane,
    bounds: &Bounds,
    (x, y): (i32, i32),
    (w, h): (usize, usize),
    precision: Precision,
) -> Vec<i32> {
    let taps = |p: i32| {
        [3, 4].map(|t| i32::from(SUBPEL_FILTERS[BILINEAR as usize][(p >> 6 & 15) as usize][t]))
    };
    let ([a, b], [c, d]) = (taps(x), taps(y));
    let (left, top) = (x >> POSITION_BITS, y >> POSITION_BITS);
    let mut buffer = [0; 256 + 1];
    let mut before = [0; 256];
    let mut across = |y: i32, out: &mut [i32]| {
        let samples = bounds.row(plane, left, y, &mut buffer[..w + 1]);
        for (out, pair) in out.iter_mut().zip(samples.windows(2)) {
            *out = round2(a * i32::from(pair[0]) + b * i32::from(pair[1]), ROUND0);
        }
    };
    let before = &mut before[..w];
    across(top, before);
    let round = precision.round();
    let mut predicted = vec![0; w * h];
    for (y, out) in (top + 1..).zip(predicted.chunks_exact_mut(w)) {
        // Both rows that this one needs: the last one, and the next, which takes its place.
        across(y, out);
        for (out, before) in out.iter_mut().zip(before.iter_mut()) {
            let next = *out;
            *out = round2(c * *before + d * next, round);
            *before = next;
        }
    }
    predicted
}

/// A warp for a plane: the model and what is common to all blocks.
#[derive(Clone, Copy)]
pub struct Warp<'a> {
    pub plane: &'a Plane,
    /// Parameters of the affine model for luma positions.
    pub params: [i32; 6],
    pub ss: (u32, u32),
    pub precision: Precision,
}

impl Warp<'_> {
    /// Where a position of the plane moves to, with 16 fractional bits.
    fn target(&self, x: usize, y: usize) -> [i64; 2] {
        let p = self.params.map(i64::from);
        let (x, y) = ((x << self.ss.0) as i64, (y << self.ss.1) as i64);
        [(p[2] * x + p[3] * y + p[0]) >> self.ss.0, (p[4] * x + p[5] * y + p[1]) >> self.ss.1]
    }

    /// The block warp process, section 7.13.3.19: predicts the 8x8 block at (`x`, `y`)
    /// into `dst`. `shear` has alpha, beta, gamma and delta.
    pub fn block_8x8(&self, (x, y): (usize, usize), shear: [i32; 4], dst: &mut [i32], w: usize) {
        let [alpha, beta, gamma, delta] = shear;
        let [x4, y4] = self.target(x + 4, y + 4);
        let (ix, iy) = ((x4 >> WARP_BITS) as i32, (y4 >> WARP_BITS) as i32);
        let (sx, sy) = ((x4 & 0xffff) as i32, (y4 & 0xffff) as i32);
        let bounds = Bounds::of(self.plane);
        let mut samples = [[0; 15]; 15];
        for (y, row) in (iy - 7..).zip(&mut samples) {
            let mut buffer = [0; 15];
            row.copy_from_slice(bounds.row(self.plane, ix - 7, y, &mut buffer));
        }
        let across = |i: i32, j: i32| sx + alpha * (j - 4) + beta * (i - 7);
        let down = |i: i32, j: i32| sy + gamma * (j - 4) + delta * (i - 4);
        let round = self.precision.round();
        // Sums of products of 16 bits are much faster.
        if samples.as_flattened().iter().fold(0, |all, sample| all | sample) < 1 << 10 {
            warp_8x8(&samples, across, down, |sum| sum as i16, round, dst, w);
        } else {
            warp_8x8(&samples, across, down, |sum| sum, round, dst, w);
        }
    }

    /// The extended block warp process, section 7.13.3.20: moves the 4x4 block at
    /// (`x`, `y`) as a whole.
    pub fn block_4x4(
        &self,
        (x, y): (usize, usize),
        bounds: &Bounds,
        scales: [i32; 2],
        dst: &mut [i32],
        w: usize,
    ) {
        const ONE: i64 = 1 << WARP_BITS;
        let [x4, y4] = self.target(x + 2, y + 2);
        // Position of the first sample and the distance between samples.
        let scaled = scales != [1 << REF_SCALE_SHIFT; 2];
        let map = |at: i64, scale: i32| {
            let at = at - 2 * ONE;
            if !scaled {
                return (at, ONE);
            }
            let step = round2_signed(scale.into(), REF_SCALE_SHIFT - POSITION_BITS);
            let at = round2_signed(at * i64::from(scale), REF_SCALE_SHIFT);
            (at, step << (WARP_BITS - POSITION_BITS))
        };
        let ((x4, step_x), (y4, step_y)) = (map(x4, scales[0]), map(y4, scales[1]));
        let taps = |p: i64| {
            // EXT_WARP_ROUND_BITS
            &EXT_WARPED_FILTERS[round2((p & 0xffff) as i32, 10) as usize]
        };
        let top = y4 >> WARP_BITS;
        let rows = (((y4 + step_y * 3) >> WARP_BITS) - top + 6) as usize;
        let mut intermediate = vec![[0; 4]; rows];
        for (k, row) in intermediate.iter_mut().enumerate() {
            for (l, value) in row.iter_mut().enumerate() {
                let p = x4 + step_x * l as i64;
                let (taps, left) = (taps(p), (p >> WARP_BITS) as i32 - 2);
                let y = top as i32 + k as i32 - 2;
                let at = |t: usize| bounds.sample(self.plane, left + t as i32, y);
                let sum = (0..6).map(|t| i32::from(taps[t]) * at(t)).sum();
                *value = round2(sum, ROUND0);
            }
        }
        for k in 0..4 {
            let p = y4 + step_y * k as i64;
            let (taps, start) = (taps(p), ((p >> WARP_BITS) - top) as usize);
            for l in 0..4 {
                let sum = (0..6).map(|t| i32::from(taps[t]) * intermediate[start + t][l]).sum();
                dst[k * w + l] = round2(sum, self.precision.round());
            }
        }
    }
}

/// [`WARPED_FILTERS`] with 16 bits
static WARP_TAPS: [[i16; 8]; WARPED_FILTERS.len()] = {
    let mut taps = [[0; 8]; WARPED_FILTERS.len()];
    let mut i = 0;
    while i < taps.len() * 8 {
        taps[i / 8][i % 8] = WARPED_FILTERS[i / 8][i % 8] as i16;
        i += 1;
    }
    taps
};

/// The two filters of [`Warp::block_8x8`]. `across` and `down` have the positions between samples
/// for each row and column. `keep` stores a sum of the first filter.
#[inline(always)]
fn warp_8x8<T: Copy + Default + Into<i32>>(
    samples: &[[u16; 15]; 15],
    across: impl Fn(i32, i32) -> i32,
    down: impl Fn(i32, i32) -> i32,
    keep: impl Fn(i32) -> T,
    round: u32,
    dst: &mut [i32],
    w: usize,
) {
    let mut columns = [[T::default(); 15]; 8];
    for (i, row) in samples.iter().enumerate() {
        for (j, column) in columns.iter_mut().enumerate() {
            let taps = &WARP_TAPS[warp_phase(across(i as i32, j as i32))];
            let samples: &[u16; 8] = row[j..j + 8].try_into().expect("eight samples");
            let mut sum = 0;
            for t in 0..8 {
                // Samples have at most 12 bits.
                sum += i32::from(taps[t]) * i32::from(samples[t] as i16);
            }
            column[i] = keep(round2(sum, ROUND0));
        }
    }
    for (i, out) in dst.chunks_mut(w).take(8).enumerate() {
        for (j, out) in out[..8].iter_mut().enumerate() {
            let taps = &WARP_TAPS[warp_phase(down(i as i32, j as i32))];
            let values: &[T; 8] = columns[j][i..i + 8].try_into().expect("eight rows");
            let mut sum = 0;
            for t in 0..8 {
                sum += i32::from(taps[t]) * values[t].into();
            }
            *out = round2(sum, round);
        }
    }
}

/// Index in WARPED_FILTERS for a position with 16 fractional bits.
fn warp_phase(v: i32) -> usize {
    (round2(v, 10) + 3 * 64) as usize
}

/// get_sad(): the sum of absolute differences of two predictions, of all rows or
/// every second one.
pub fn sad(a: &[i32], b: &[i32], w: usize, every_second: bool, bit_depth: u32) -> i32 {
    let max = (1 << bit_depth) - 1;
    let step = if every_second { 2 } else { 1 };
    let rows = a.chunks_exact(w).zip(b.chunks_exact(w)).step_by(step);
    let difference = |(a, b): (&i32, &i32)| (a.clamp(&0, &max) - b.clamp(&0, &max)).abs();
    rows.flat_map(|(a, b)| a.iter().zip(b).map(difference)).sum::<i32>() >> (bit_depth - 8)
}

/// How far optical flow moves each of the predictions of a square block, in units of
/// 1/16 sample: for each reference the row and column.
pub type FlowDelta = [[i32; 2]; 2];

/// The get optflow based mv process, section 7.13.3.9: the refinement for each
/// `n` x `n` part of a `w` x `h` block. `distances` are the distances of the
/// references in display order.
pub fn optical_flow(
    predictions: [&[i32]; 2],
    (w, h): (usize, usize),
    n: usize,
    distances: [i32; 2],
    bit_depth: u32,
) -> Vec<FlowDelta> {
    let parts = (w / n) * (h / n);
    debug_assert!(n > 0 && w >= n && h >= n && w.is_multiple_of(n) && h.is_multiple_of(n));
    if distances.contains(&0) {
        return vec![[[0; 2]; 2]; parts];
    }
    // Only the ratio of the distances matters: 1:1, 1:2 or 2:1.
    let magnitudes = match distances[0].abs().cmp(&distances[1].abs()) {
        std::cmp::Ordering::Equal => [1, 1],
        std::cmp::Ordering::Greater => [2, 1],
        std::cmp::Ordering::Less => [1, 2],
    };
    let d = [0, 1].map(|i| magnitudes[i] * distances[i].signum());
    let max = (1 << bit_depth) - 1;
    let round = |v: i32| round_signed(v, bit_depth - 8);
    let count = w * h;
    let mut values = vec![0; 4 * count];
    let (blend, others) = values.split_at_mut(count);
    let (difference, gradients) = others.split_at_mut(count);
    let (across, down) = gradients.split_at_mut(count);
    let [first, second] = predictions.map(|samples| &samples[..count]);
    for i in 0..count {
        let (a, b) = (first[i].clamp(0, max), second[i].clamp(0, max));
        blend[i] = round(d[0] * a - d[1] * b);
        difference[i] = round(a - b);
    }
    for (row, out) in blend.chunks_exact(w).zip(across.chunks_exact_mut(w)) {
        for (row, out) in row.chunks(FLOW_UNIT).zip(out.chunks_mut(FLOW_UNIT)) {
            gradients_across(row, out);
        }
    }
    gradients_down(blend, w, down);
    let mut flow = Vec::with_capacity(parts);
    for top in (0..h).step_by(n) {
        for left in (0..w).step_by(n) {
            let rows = (top..top + n).map(|y| y * w + left);
            let planes = [&*across, &*down, &*difference];
            let mut sums = match n {
                4 => FlowSums::of::<4>(rows, planes),
                8 => FlowSums::of::<8>(rows, planes),
                _ => {
                    let columns = (left..left + n).step_by(4);
                    let starts =
                        (top..top + n).flat_map(|y| columns.clone().map(move |x| y * w + x));
                    FlowSums::of::<4>(starts, planes)
                }
            };
            sums.uu += (n * n) as i32;
            sums.vv += (n * n) as i32;
            let [x, y] = sums.solve();
            // OPFL_MV_DELTA_LIMIT
            flow.push(d.map(|d| [y, x].map(|v| (-v * d).clamp(-16, 16))));
        }
    }
    flow
}

/// Gradients do not look outside of squares of this size.
const FLOW_UNIT: usize = 16;

/// [`round2_signed`] for small numbers
#[inline(always)]
fn round_signed(v: i32, shift: u32) -> i32 {
    let sign = v >> 31;
    ((((v ^ sign) - sign) + (1 << shift >> 1)) >> shift ^ sign) - sign
}

/// The compute gradient process for one sample, from those one and two before and after it
#[inline(always)]
fn gradient([before_2, before, after, after_2]: [i32; 4], is_edge: bool) -> i32 {
    let v = 42 * (after - before) - 5 * (after_2 - before_2);
    round_signed(if is_edge { v * 2 } else { v }, 7)
}

/// The derivative along a row of at most [`FLOW_UNIT`] samples
fn gradients_across(row: &[i32], out: &mut [i32]) {
    let last = row.len() - 1;
    // The samples at the ends continue.
    let mut padded = [row[last]; FLOW_UNIT + 4];
    padded[..2].fill(row[0]);
    padded[2..][..row.len()].copy_from_slice(row);
    for (x, out) in out.iter_mut().enumerate() {
        let near = [padded[x], padded[x + 1], padded[x + 3], padded[x + 4]];
        *out = gradient(near, false);
    }
    for x in [0, last] {
        let near = [padded[x], padded[x + 1], padded[x + 3], padded[x + 4]];
        out[x] = gradient(near, true);
    }
}

/// The derivative along the columns of a block with rows of `w` samples
fn gradients_down(blend: &[i32], w: usize, out: &mut [i32]) {
    let h = blend.len() / w;
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        let start = y / FLOW_UNIT * FLOW_UNIT;
        let last = (start + FLOW_UNIT).min(h) - 1;
        let row = |y: usize| &blend[y.clamp(start, last) * w..][..w];
        let [a, b] = [2, 1].map(|k| row(y.saturating_sub(k)));
        let [c, d] = [1, 2].map(|k| row(y + k));
        let is_edge = y == start || y == last;
        for x in 0..w {
            out[x] = gradient([a[x], b[x], c[x], d[x]], is_edge);
        }
    }
}

/// The coefficients of a system of two linear equations.
struct FlowSums {
    uu: i32,
    vv: i32,
    uv: i32,
    uw: i32,
    vw: i32,
}

/// MAX_LS_BITS
const MAX_LS_BITS: i32 = 26;

/// GetMsb(), with zero for zero.
fn msb(v: i64) -> i32 {
    v.unsigned_abs().max(1).ilog2() as i32
}

impl FlowSums {
    /// The sums over groups of `N` samples from the indices `starts` on. The planes are the
    /// gradients across and down and the difference of both predictions.
    #[inline]
    fn of<const N: usize>(starts: impl Iterator<Item = usize>, planes: [&[i32]; 3]) -> Self {
        let mut sums = [[0; N]; 5];
        for start in starts {
            let [u, v, w] = planes.map(|plane| -> &[i32; N] {
                plane[start..start + N].try_into().expect("N samples")
            });
            for i in 0..N {
                sums[0][i] += u[i] * u[i];
                sums[1][i] += v[i] * v[i];
                sums[2][i] += u[i] * v[i];
                sums[3][i] += u[i] * w[i];
                sums[4][i] += v[i] * w[i];
            }
        }
        let [uu, vv, uv, uw, vw] = sums.map(|sums| sums.iter().sum());
        Self { uu, vv, uv, uw, vw }
    }

    /// The second part of section 7.13.3.12: the displacement in both directions.
    fn solve(&self) -> [i32; 2] {
        let bits = |v: i32| 1 + msb(v.into());
        let [uu, vv, uv, uw, vw] = [self.uu, self.vv, self.uv, self.uw, self.vw];
        let most = (bits(uu) + bits(vv))
            .max(bits(vv) + bits(uw))
            .max(bits(uv) + bits(vw))
            .max(bits(uu) + bits(vw))
            .max(bits(uv) + bits(uw));
        let shift = ((most - MAX_LS_BITS + 3).max(0) >> 1) as u32;
        let [uu, vv, uv, uw, vw] = [uu, vv, uv, uw, vw].map(|v| round2_signed(v.into(), shift));
        let det = uu * vv - uv * uv;
        if det <= 0 {
            return [0; 2];
        }
        // divide_and_round_array() with MV_REFINE_PREC_BITS - 1
        let (den_shift, inverse) = if det == 1 { (0, 1) } else { resolve_divisor64(det as u64) };
        let inverse = i64::from(inverse);
        [vv * uw - uv * vw, uu * vw - uv * uw].map(|v| {
            let mut t = v.abs();
            let reduce = (msb(t) + msb(inverse) + 4 - MAX_LS_BITS).max(0);
            t = round2_signed(t, reduce as u32);
            let shift = 3 + reduce - den_shift as i32;
            t = if shift <= -31 {
                round2_signed(round2_signed(t, (-shift - 30) as u32) * inverse, 30)
            } else if shift >= 0 {
                (t * inverse) << shift
            } else {
                round2_signed(t * inverse, -shift as u32)
            };
            (t * v.signum()) as i32
        })
    }
}

/// Direction and offset of the wedges with one angle: the first offset in units of
/// 1/8 of the block size, how it changes, and how many there are.
struct Wedges {
    /// Wedge_Cos_Lut and Wedge_Sin_Lut
    direction: [i32; 2],
    offset: [i32; 2],
    step: [i32; 2],
    count: usize,
}

/// Wedge_Codebook, by angle
const WEDGES: [Wedges; 20] = {
    const fn wedges(direction: [i32; 2], offset: [i32; 2], step: [i32; 2], count: usize) -> Wedges {
        Wedges { direction, offset, step, count }
    }
    [
        wedges([4, 0], [5, 4], [1, 0], 3),
        wedges([4, -1], [4, 4], [1, 0], 4),
        wedges([4, -2], [4, 4], [1, 0], 4),
        wedges([2, -2], [4, 4], [1, 0], 4),
        wedges([2, -4], [4, 4], [0, -1], 4),
        wedges([0, -4], [4, 3], [0, -1], 3),
        wedges([-2, -4], [4, 4], [0, -1], 4),
        wedges([-2, -2], [4, 4], [-1, 0], 4),
        wedges([-4, -2], [4, 4], [-1, 0], 4),
        wedges([-4, -1], [4, 4], [-1, 0], 4),
        wedges([-4, 0], [3, 4], [-1, 0], 3),
        wedges([-4, 1], [3, 4], [-1, 0], 3),
        wedges([-4, 2], [3, 4], [-1, 0], 3),
        wedges([-2, 2], [3, 4], [-1, 0], 3),
        wedges([-2, 4], [4, 5], [0, 1], 3),
        wedges([0, 4], [4, 5], [0, 1], 3),
        wedges([2, 4], [4, 5], [0, 1], 3),
        wedges([2, 2], [5, 4], [1, 0], 3),
        wedges([4, 2], [5, 4], [1, 0], 3),
        wedges([4, 1], [5, 4], [1, 0], 3),
    ]
};

/// The wedge mask process, section 7.13.3.27: the weight of the first prediction for
/// each luma sample of a block, in units of 1/64.
pub fn wedge_mask(w: usize, h: usize, index: usize, sign: bool) -> Vec<u8> {
    /// Pos_Dist_2_Bld_Weight
    const WEIGHTS: [i32; 32] = [
        8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 16, 16, 16, 16,
    ];
    let mut rest = index;
    let wedges = WEDGES.iter().find(|wedges| {
        let found = rest < wedges.count;
        rest -= if found { 0 } else { wedges.count };
        found
    });
    let &Wedges { direction, offset, step, .. } = wedges.expect("WedgeIndex is less than 68");
    let center = |c: usize, size: usize| ((offset[c] + step[c] * rest as i32) * size as i32) >> 3;
    let (x0, y0) = (center(0, w), center(1, h));
    // Small blocks have a sharper transition.
    let sharpness = if w <= 16 && h <= 16 { 2 } else { 1 };
    let mut mask = Vec::with_capacity(w * h);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let d = (2 * (x - x0) + 1) * direction[0] + (2 * (y - y0) + 1) * direction[1];
            let d = (d * sharpness).clamp(-31, 31);
            let weight = WEIGHTS[d.unsigned_abs() as usize];
            let weight = 4 * if d >= 0 { weight } else { 16 - weight };
            mask.push(if sign { 64 - weight } else { weight } as u8);
        }
    }
    mask
}

/// The difference weight mask process, section 7.13.3.28.
pub fn difference_mask(predictions: [&[i32]; 2], inverse: bool, bit_depth: u32) -> Vec<u8> {
    let weight = |(a, b): (&i32, &i32)| {
        let difference = round2((a - b).abs(), bit_depth - 8 + COMPOUND_BITS);
        let m = (38 + difference / 16).min(64) as u8;
        if inverse { 64 - m } else { m }
    };
    predictions[0].iter().zip(predictions[1]).map(weight).collect()
}

/// Values of interintra_mode.
pub mod interintra {
    pub const DC: u8 = 0;
    pub const V: u8 = 1;
    pub const H: u8 = 2;
    pub const SMOOTH: u8 = 3;
}

/// Ii_Weights_1d
#[rustfmt::skip]
pub const INTERINTRA_WEIGHTS: [u8; 128] = [
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32,
    31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16,
    16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11, 11, 10, 10, 10, 9, 9, 9, 8,
    8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4,
    4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// The intra mode variant mask process, section 7.13.3.29.
pub fn interintra_mask((w, h): (usize, usize), mode: u8) -> Vec<u8> {
    let scale = 128 / w.max(h);
    let mut mask = Vec::with_capacity(w * h);
    for i in 0..h {
        mask.extend((0..w).map(|j| match mode {
            interintra::V => INTERINTRA_WEIGHTS[i * scale],
            interintra::H => INTERINTRA_WEIGHTS[j * scale],
            interintra::SMOOTH => INTERINTRA_WEIGHTS[i.min(j) * scale],
            _ => 32,
        }));
    }
    mask
}

/// The mean of the mask values of the luma samples at a position of a plane with
/// `w` samples per row.
pub fn mask_at(mask: &[u8], w: usize, (ss_x, ss_y): (u32, u32), x: usize, y: usize) -> i32 {
    let stride = w << ss_x;
    let rows = (y << ss_y)..=((y << ss_y) + ss_y as usize);
    let columns = (x << ss_x)..=((x << ss_x) + ss_x as usize);
    let sum =
        rows.flat_map(|y| columns.clone().map(move |x| i32::from(mask[y * stride + x]))).sum();
    round2(sum, ss_x + ss_y)
}

/// The surroundings of a block for the block adaptive weighted prediction (BAWP).
#[derive(Clone, Copy, Debug)]
pub struct BawpSite {
    /// Position of the block, and of its prediction in the reference.
    pub at: (usize, usize),
    pub reference: (i32, i32),
    pub size: (usize, usize),
    pub have_above: bool,
    pub have_left: bool,
}

/// How a block scales its prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BawpModel {
    pub alpha: i32,
    pub beta: i32,
}

impl BawpModel {
    const SHIFT: i32 = 8;

    /// The first part of section 7.13.3.25. `alpha` is the scale, if it is not derived
    /// from the samples.
    pub fn new(
        current: &Plane,
        reference: &Plane,
        site: &BawpSite,
        luma: bool,
        alpha: Option<i32>,
    ) -> Self {
        let ((x, y), (ref_x, ref_y)) = (site.at, site.reference);
        let limit = |n: usize, end: usize| {
            let n = n.min(end).min(if luma { 16 } else { 8 });
            if n == 12 { 8 } else { n }
        };
        let width = limit(site.size.0, current.width - x);
        let height = limit(site.size.1, current.height - y);
        let (above, left) = match (site.have_above, site.have_left) {
            (true, true) if width == 16 && height == 16 => (16, 16),
            (true, true) if width > 4 && height > 4 => (8, 8),
            (true, true) if width < 16 && height < 16 => (4, 4),
            (true, true) if width == 16 => (16, 0),
            (true, true) => (0, 16),
            (true, false) => (width, 0),
            (false, true) => (0, height),
            (false, false) => (0, 0),
        };
        let bounds = Bounds::of(reference);
        let mut pairs = Vec::new();
        for (count, size, down) in [(above, width, false), (left, height, true)] {
            if count == 0 {
                continue;
            }
            let step = size / count;
            for i in (step >> 1..size).step_by(step) {
                let (dx, dy) = if down { (-1, i as i32) } else { (i as i32, -1) };
                let at = |x: usize, y: usize| {
                    current
                        .at(x.wrapping_add_signed(dx as isize), y.wrapping_add_signed(dy as isize))
                };
                pairs.push((bounds.sample(reference, ref_x + dx, ref_y + dy), at(x, y)));
            }
        }
        let count = pairs.len() as i32;
        let one = 1 << Self::SHIFT;
        if count == 0 {
            let alpha = if luma { alpha.unwrap_or(one) } else { one };
            return Self { alpha, beta: -(1 << (Self::SHIFT - 1)) };
        }
        let sum = |f: &dyn Fn(i32, i32) -> i32| pairs.iter().map(|&(a, b)| f(a, b)).sum::<i32>();
        let (sum_x, sum_y) = (sum(&|x, _| x), sum(&|_, y| y));
        let alpha = alpha.unwrap_or_else(|| {
            let covariance = sum(&|x, y| x * y)
                - (i64::from(sum_x) * i64::from(sum_y) / i64::from(count)) as i32;
            let variance = sum(&|x, _| x * x)
                - (i64::from(sum_x) * i64::from(sum_x) / i64::from(count)) as i32;
            if covariance == 0 || variance <= 0 {
                return one;
            }
            match resolve_division(covariance, variance as u32, Self::SHIFT) {
                0 => one,
                alpha => alpha,
            }
        });
        let beta = (i64::from(sum_y << Self::SHIFT) - i64::from(sum_x) * i64::from(alpha))
            / i64::from(count);
        Self { alpha, beta: beta as i32 }
    }

    pub fn apply(&self, sample: u16, bit_depth: u32) -> u16 {
        let v = (i32::from(sample) * self.alpha + self.beta) >> Self::SHIFT;
        v.clamp(0, (1 << bit_depth) - 1) as u16
    }
}

/// Subpel_Filters
#[rustfmt::skip]
pub static SUBPEL_FILTERS: [[[i16; 8]; 16]; 6] = [
    // regular
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [0, 2, -6, 126, 8, -2, 0, 0],
        [0, 2, -10, 122, 18, -4, 0, 0], [0, 2, -12, 116, 28, -8, 2, 0],
        [0, 2, -14, 110, 38, -10, 2, 0], [0, 2, -14, 102, 48, -12, 2, 0],
        [0, 2, -16, 94, 58, -12, 2, 0], [0, 2, -14, 84, 66, -12, 2, 0],
        [0, 2, -14, 76, 76, -14, 2, 0], [0, 2, -12, 66, 84, -14, 2, 0],
        [0, 2, -12, 58, 94, -16, 2, 0], [0, 2, -12, 48, 102, -14, 2, 0],
        [0, 2, -10, 38, 110, -14, 2, 0], [0, 2, -8, 28, 116, -12, 2, 0],
        [0, 0, -4, 18, 122, -10, 2, 0], [0, 0, -2, 8, 126, -6, 2, 0],
    ],
    // smooth
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [0, 2, 28, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0], [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0], [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0], [0, -2, 16, 54, 48, 12, 0, 0],
        [0, -2, 14, 52, 52, 14, -2, 0], [0, 0, 12, 48, 54, 16, -2, 0],
        [0, 0, 10, 46, 56, 16, 0, 0], [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0], [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0], [0, 0, 2, 34, 62, 28, 2, 0],
    ],
    // sharp
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [-2, 2, -6, 126, 8, -2, 2, 0],
        [-2, 6, -12, 124, 16, -6, 4, -2], [-2, 8, -18, 120, 26, -10, 6, -2],
        [-4, 10, -22, 116, 38, -14, 6, -2], [-4, 10, -22, 108, 48, -18, 8, -2],
        [-4, 10, -24, 100, 60, -20, 8, -2], [-4, 10, -24, 90, 70, -22, 10, -2],
        [-4, 12, -24, 80, 80, -24, 12, -4], [-2, 10, -22, 70, 90, -24, 10, -4],
        [-2, 8, -20, 60, 100, -24, 10, -4], [-2, 8, -18, 48, 108, -22, 10, -4],
        [-2, 6, -14, 38, 116, -22, 10, -4], [-2, 6, -10, 26, 120, -18, 8, -2],
        [-2, 4, -6, 16, 124, -12, 6, -2], [0, 2, -2, 8, 126, -6, 2, -2],
    ],
    // bilinear
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [0, 0, 0, 120, 8, 0, 0, 0],
        [0, 0, 0, 112, 16, 0, 0, 0], [0, 0, 0, 104, 24, 0, 0, 0],
        [0, 0, 0, 96, 32, 0, 0, 0], [0, 0, 0, 88, 40, 0, 0, 0],
        [0, 0, 0, 80, 48, 0, 0, 0], [0, 0, 0, 72, 56, 0, 0, 0],
        [0, 0, 0, 64, 64, 0, 0, 0], [0, 0, 0, 56, 72, 0, 0, 0],
        [0, 0, 0, 48, 80, 0, 0, 0], [0, 0, 0, 40, 88, 0, 0, 0],
        [0, 0, 0, 32, 96, 0, 0, 0], [0, 0, 0, 24, 104, 0, 0, 0],
        [0, 0, 0, 16, 112, 0, 0, 0], [0, 0, 0, 8, 120, 0, 0, 0],
    ],
    // regular, four taps
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [0, 0, -4, 126, 8, -2, 0, 0],
        [0, 0, -8, 122, 18, -4, 0, 0], [0, 0, -10, 116, 28, -6, 0, 0],
        [0, 0, -12, 110, 38, -8, 0, 0], [0, 0, -12, 102, 48, -10, 0, 0],
        [0, 0, -14, 94, 58, -10, 0, 0], [0, 0, -12, 84, 66, -10, 0, 0],
        [0, 0, -12, 76, 76, -12, 0, 0], [0, 0, -10, 66, 84, -12, 0, 0],
        [0, 0, -10, 58, 94, -14, 0, 0], [0, 0, -10, 48, 102, -12, 0, 0],
        [0, 0, -8, 38, 110, -12, 0, 0], [0, 0, -6, 28, 116, -10, 0, 0],
        [0, 0, -4, 18, 122, -8, 0, 0], [0, 0, -2, 8, 126, -4, 0, 0],
    ],
    // smooth, four taps
    [
        [0, 0, 0, 128, 0, 0, 0, 0], [0, 0, 30, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0], [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0], [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0], [0, 0, 14, 54, 48, 12, 0, 0],
        [0, 0, 12, 52, 52, 12, 0, 0], [0, 0, 12, 48, 54, 14, 0, 0],
        [0, 0, 10, 46, 56, 16, 0, 0], [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0], [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0], [0, 0, 2, 34, 62, 30, 0, 0],
    ],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    fn plane() -> Plane {
        let mut rng = Rng(5);
        let mut plane = Plane::new(64, 48);
        plane.data.iter_mut().for_each(|v| *v = (rng.next_u32() >> 7) as u16 & 0xfff);
        plane
    }

    /// The process as in the specification, sample by sample
    #[test]
    fn optical_flow_matches_the_specification() {
        let mut rng = Rng(7);
        for i in 0..400usize {
            let (w, h, n) =
                [(8, 8, 8), (8, 8, 4), (4, 8, 4), (16, 8, 8), (32, 24, 8), (16, 16, 16)][i % 6];
            let bit_depth = if i % 4 < 2 { 8 } else { 10 };
            let distances: [i32; 2] = [[1, -1], [2, -1], [-1, 3], [1, 2]][i % 4];
            // Noise, which is small in half of the cases, next to a slope
            let mask = if i % 2 == 0 { 15 } else { (1 << bit_depth) - 1 };
            let mut samples = || -> Vec<i32> {
                let noise = |i: usize| (i % w * 5 + i / w * 3) as i32 - 9;
                (0..w * h).map(|i| noise(i) + (rng.next_u32() >> 9 & mask) as i32).collect()
            };
            let (a, b) = (samples(), samples());
            let magnitudes = match distances[0].abs().cmp(&i32::abs(distances[1])) {
                std::cmp::Ordering::Equal => [1, 1],
                std::cmp::Ordering::Greater => [2, 1],
                std::cmp::Ordering::Less => [1, 2],
            };
            let d = [0, 1].map(|i| magnitudes[i] * i32::signum(distances[i]));
            let max = (1 << bit_depth) - 1;
            let round = |v: i32| round2_signed(v.into(), bit_depth - 8) as i32;
            let at = |plane: &[i32], i: usize| plane[i].clamp(0, max);
            let blend = |i: usize| round(d[0] * at(&a, i) - d[1] * at(&b, i));
            let gradient = |at: usize, end: usize, value: &dyn Fn(usize) -> i32| {
                let start = at & !15;
                let last = (start + 16).min(end) - 1;
                let before = |k: usize| value(at.saturating_sub(k).max(start));
                let after = |k: usize| value((at + k).min(last));
                let v = 42 * (after(1) - before(1)) - 5 * (after(2) - before(2));
                let v = if at == start || at == last { v * 2 } else { v };
                round2_signed(v.into(), 7) as i32
            };
            let mut expected = Vec::new();
            for part in 0..w * h / (n * n) {
                let (left, top) = (part % (w / n) * n, part / (w / n) * n);
                let first = (n * n) as i32;
                let mut sums = FlowSums { uu: first, vv: first, uv: 0, uw: 0, vw: 0 };
                for y in top..top + n {
                    for x in left..left + n {
                        let u = gradient(x, w, &|x| blend(y * w + x));
                        let v = gradient(y, h, &|y| blend(y * w + x));
                        let difference = round(at(&a, y * w + x) - at(&b, y * w + x));
                        sums.uu += u * u;
                        sums.vv += v * v;
                        sums.uv += u * v;
                        sums.uw += u * difference;
                        sums.vw += v * difference;
                    }
                }
                let [x, y] = sums.solve();
                expected.push(d.map(|d| [y, x].map(|v| (-v * d).clamp(-16, 16))));
            }
            assert_eq!(optical_flow([&a, &b], (w, h), n, distances, bit_depth), expected);
        }
    }

    #[test]
    fn translations_match_the_sums_of_the_specification() {
        let plane = plane();
        let bounds = Bounds { left: 1, top: 2, right: 60, bottom: 45 };
        let mut rng = Rng(9);
        for i in 0..2000u32 {
            let size =
                [(4, 4), (4, 16), (8, 4), (16, 8), (32, 32), (2, 2), (12, 8)][i as usize % 7];
            let mut at =
                || (rng.next_u32() >> 8) as i32 % (70 << POSITION_BITS) - (8 << POSITION_BITS);
            let (mut x, mut y) = (at(), at());
            if i % 5 == 0 {
                x &= !1023;
            }
            if i % 7 < 2 {
                y &= !1023;
            }
            let filter = (i % 4) as u8;
            let precision = [Precision::Single, Precision::Compound][i as usize / 4 % 2];
            let position =
                Position { x, y, step_x: 1 << POSITION_BITS, step_y: 1 << POSITION_BITS };
            let found = translate(&plane, &bounds, &position, size, filter, precision);
            let (across, down) = (filter_index(filter, size.0), filter_index(filter, size.1));
            let across = &SUBPEL_FILTERS[across][(x >> 6 & 15) as usize];
            let down = &SUBPEL_FILTERS[down][(y >> 6 & 15) as usize];
            for (k, &found) in found.iter().enumerate() {
                let (c, r) = ((k % size.0) as i32, (k / size.0) as i32);
                let row = |v: i32| {
                    let left = (x >> POSITION_BITS) + c - 3;
                    let sample = |t: i32| bounds.sample(&plane, left + t, v);
                    round2((0..8).map(|t| i32::from(across[t as usize]) * sample(t)).sum(), ROUND0)
                };
                let top = (y >> POSITION_BITS) + r - 3;
                let sum = (0..8).map(|t| i32::from(down[t as usize]) * row(top + t)).sum();
                assert_eq!(found, round2(sum, precision.round()), "{position:?} {size:?}");
            }
        }
    }
    #[test]
    fn warps_match_the_sums_of_the_specification() {
        let mut plane = plane();
        let mut rng = Rng(3);
        for i in 0..500 {
            if i == 250 {
                plane.data.iter_mut().for_each(|sample| *sample >>= 2);
            }
            // The extremes, too
            if i % 10 == 9 {
                let max = if i < 250 { 4095 } else { 1023 };
                plane
                    .data
                    .iter_mut()
                    .for_each(|sample| *sample = (rng.next_u32() >> 9 & 1) as u16 * max);
            }
            let mut change = |bits: u32| (rng.next_u32() >> 8) as i32 % (2 << bits) - (1 << bits);
            let params = [
                change(20),
                change(20),
                (1 << 16) + change(12),
                change(12),
                change(12),
                (1 << 16) + change(12),
            ];
            let shear = [0; 4].map(|_| change(12) & !63);
            let precision = [Precision::Single, Precision::Compound][i % 2];
            let warp = Warp { plane: &plane, params, ss: (0, 0), precision };
            let at = (i % 7 * 8, i % 6 * 8);
            let mut found = [0; 80];
            warp.block_8x8(at, shear, &mut found, 10);
            let [x4, y4] = warp.target(at.0 + 4, at.1 + 4).map(|v| (v >> 16, (v & 0xffff) as i32));
            let bounds = Bounds::of(&plane);
            for (r, c) in (0..64).map(|k| (k / 8, k % 8)) {
                let row = |k: i32| {
                    let taps =
                        &WARPED_FILTERS[warp_phase(x4.1 + shear[0] * (c - 4) + shear[1] * k)];
                    let sample =
                        |t: i32| bounds.sample(&plane, x4.0 as i32 + c - 7 + t, y4.0 as i32 + k);
                    round2((0..8).map(|t| i32::from(taps[t as usize]) * sample(t)).sum(), ROUND0)
                };
                let taps =
                    &WARPED_FILTERS[warp_phase(y4.1 + shear[2] * (c - 4) + shear[3] * (r - 4))];
                let sum = (0..8).map(|t| i32::from(taps[t as usize]) * row(r + t - 7)).sum();
                assert_eq!(found[(r * 10 + c) as usize], round2(sum, precision.round()), "{i}");
            }
        }
    }
}
