//! Forward transforms. Their coefficients have the scale of an orthonormal transform, so that
//! sums of squares are the same as for the samples.
use av2_dsp::transform::{Tx1d, TxSize};
use std::sync::OnceLock;

/// The matrix that undoes a transform of the decoder, one row for each frequency. Nearly
/// orthonormal.
fn matrix(kind: Tx1d, n: usize) -> &'static [f32] {
    &matrices(kind, n)[0]
}

/// `a * b + c`, in one step where processors are known to have it
#[inline(always)]
fn add_product(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") { a.mul_add(b, c) } else { a * b + c }
}

/// Writes to `out` the sum of `rows`, each scaled with one of `factors`. They have as many columns
/// as `out`, which is 4 or a multiple of 8.
#[inline]
fn combine(out: &mut [f32], factors: &[f32], rows: &[f32]) {
    #[inline(always)]
    fn part<const N: usize>(
        out: &mut [f32],
        factors: &[f32],
        rows: &[f32],
        (x, w): (usize, usize),
    ) {
        let mut sums = [0.0; N];
        for (row, &factor) in rows.chunks_exact(w).zip(factors) {
            let row: &[f32; N] = row[x..x + N].try_into().expect("N columns");
            for i in 0..N {
                sums[i] = add_product(row[i], factor, sums[i]);
            }
        }
        out[x..x + N].copy_from_slice(&sums);
    }
    let w = out.len();
    match w {
        4 => part::<4>(out, factors, rows, (0, w)),
        8 => part::<8>(out, factors, rows, (0, w)),
        _ => (0..w).step_by(16).for_each(|x| part::<16>(out, factors, rows, (x, w))),
    }
}

/// The matrix and the same one with rows and columns exchanged
fn matrices(kind: Tx1d, n: usize) -> &'static [Vec<f32>; 2] {
    static MATRICES: [OnceLock<[Vec<f32>; 2]>; 20] = [const { OnceLock::new() }; 20];
    let index = match kind {
        Tx1d::Dct => 0,
        Tx1d::Adst => 1,
        Tx1d::Fdst => 2,
        Tx1d::Ddtx => 3,
        Tx1d::Fddt => 4,
        _ => unreachable!("a transform without a matrix here"),
    };
    MATRICES[4 * index + n.ilog2() as usize - 2].get_or_init(|| {
        let kernel = kind.kernel(n).expect("a size of this transform");
        // The integers of a row do not have exactly the length that they should.
        let rows = kernel.chunks_exact(n).flat_map(|row| {
            let square: f32 = row.iter().map(|&v| f32::from(v).powi(2)).sum();
            row.iter().map(move |&v| f32::from(v) * 64.0 * (n as f32).sqrt() / square)
        });
        let mut matrix: Vec<f32> = rows.collect();
        if matches!(kind, Tx1d::Ddtx | Tx1d::Fddt) {
            // Their rows are not quite perpendicular, which a step towards the inverse corrects.
            let products = |i: usize, j: usize| -> f32 {
                let pairs = matrix[i * n..][..n].iter().zip(&kernel[j * n..][..n]);
                pairs.map(|(a, &b)| a * f32::from(b)).sum::<f32>() / (64.0 * (n as f32).sqrt())
            };
            let corrected = (0..n * n).map(|at| {
                let (i, x) = (at / n, at % n);
                let others = (0..n).filter(|&j| j != i);
                matrix[at] - others.map(|j| products(i, j) * matrix[j * n + x]).sum::<f32>()
            });
            matrix = corrected.collect();
        }
        if kind == Tx1d::Fddt {
            matrix.chunks_exact_mut(n).for_each(<[f32]>::reverse);
        }
        let transposed = (0..n * n).map(|i| matrix[i % n * n + i / n]).collect();
        [matrix, transposed]
    })
}

/// How much larger the coefficients of the decoder are than orthonormal ones.
pub fn coefficient_scale(size: TxSize) -> f32 {
    let ((w, h), (row_shift, col_shift)) = (size.coded_dims(), size.shifts());
    let gain = 64.0 * 64.0 * ((w * h) as f32).sqrt() / ((1u32 << (row_shift + col_shift)) as f32);
    let (w_log2, h_log2) = size.log2_dims();
    let gain = if (w_log2 + h_log2) % 2 == 1 { gain * 2896.0 / 4096.0 } else { gain };
    // The decoder repeats the samples of large blocks.
    let (full_w, full_h) = size.dims();
    1.0 / (gain * ((full_w * full_h / (w * h)) as f32).sqrt())
}

/// The sum of the squares
pub fn energy(values: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    let (parts, rest) = values.as_chunks::<16>();
    for part in parts {
        for (sum, v) in sums.iter_mut().zip(part) {
            *sum += v * v;
        }
    }
    sums.iter().sum::<f32>() + rest.iter().map(|v| v * v).sum::<f32>()
}

/// A residual of `size.dims()` for transforms of several kinds
pub struct Residual {
    size: TxSize,
    input: Vec<f32>,
    /// The sum of the squares of what is lost, because large blocks lose the high frequencies
    pub lost: f32,
    /// With each row transformed, for the kinds that were needed
    rows: Vec<(Tx1d, Vec<f32>)>,
}

impl Residual {
    pub fn new(size: TxSize, residual: &[f32]) -> Self {
        let ((full_w, full_h), (w, h)) = (size.dims(), size.coded_dims());
        debug_assert_eq!(residual.len(), full_w * full_h);
        let (step_x, step_y) = (full_w / w, full_h / h);
        if step_x * step_y == 1 {
            return Self { size, input: residual.to_vec(), lost: 0.0, rows: Vec::new() };
        }
        let mut input = vec![0.0; w * h];
        let scale = 1.0 / ((step_x * step_y) as f32).sqrt();
        for (y, row) in residual.chunks_exact(full_w).enumerate() {
            let out = &mut input[y / step_y * w..][..w];
            // Large blocks have half or all of the columns.
            if step_x == 2 {
                for (out, [a, b]) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *out = *out + a * scale + b * scale;
                }
            } else {
                out.iter_mut().zip(row).for_each(|(out, value)| *out += value * scale);
            }
        }
        let lost = (energy(residual) - energy(&input)).max(0.0);
        Self { size, input, lost, rows: Vec::new() }
    }

    /// The coefficients with `size.coded_dims()`
    pub fn forward(&mut self, (row_kind, col): (Tx1d, Tx1d)) -> Vec<f32> {
        let (w, h) = self.size.coded_dims();
        let known = self.rows.iter().position(|(kind, _)| *kind == row_kind);
        let known = known.unwrap_or_else(|| {
            let mut rows = vec![0.0; w * h];
            let transposed = &matrices(row_kind, w)[1];
            for (row, out) in self.input.chunks_exact(w).zip(rows.chunks_exact_mut(w)) {
                combine(out, row, transposed);
            }
            self.rows.push((row_kind, rows));
            self.rows.len() - 1
        });
        let rows = &self.rows[known].1;
        let mut result = vec![0.0; w * h];
        let outputs = result.chunks_exact_mut(w).zip(matrix(col, h).chunks_exact(h));
        if col != Tx1d::Dct {
            outputs.for_each(|(out, basis)| combine(out, basis, rows));
            return result;
        }
        // Even frequencies are symmetric, and odd ones change the sign.
        let half = w * h / 2;
        let mut folded = vec![0.0; w * h];
        let (sums, differences) = folded.split_at_mut(half);
        for (y, row) in rows[..half].chunks_exact(w).enumerate() {
            let other = &rows[(h - 1 - y) * w..][..w];
            let (sums, differences) = (&mut sums[y * w..][..w], &mut differences[y * w..][..w]);
            for x in 0..w {
                sums[x] = row[x] + other[x];
                differences[x] = row[x] - other[x];
            }
        }
        for (i, (out, basis)) in outputs.enumerate() {
            combine(out, &basis[..h / 2], if i % 2 == 0 { sums } else { differences });
        }
        result
    }
}

/// The sum of the absolute coefficients of the 4x4 Hadamard transforms of two parts, without the
/// first ones, which are returned with a quarter of the size.
#[inline(always)]
fn hadamard(rows: [[f32; 8]; 4]) -> (f32, [f32; 2]) {
    let pair = |a: [f32; 8], b: [f32; 8]| {
        let mut result = [[0.0; 8]; 2];
        for i in 0..8 {
            result[0][i] = a[i] + b[i];
            result[1][i] = a[i] - b[i];
        }
        result
    };
    let ([a, b], [c, d]) = (pair(rows[0], rows[1]), pair(rows[2], rows[3]));
    let ([first, third], [second, fourth]) = (pair(a, c), pair(b, d));
    // The same for the columns
    let mut sums = [0.0; 8];
    let mut averages = [0.0; 2];
    for (y, m) in [first, second, third, fourth].into_iter().enumerate() {
        let near = [m[1], m[0], m[3], m[2], m[5], m[4], m[7], m[6]];
        let mut half = [0.0; 8];
        for i in 0..8 {
            half[i] = near[i] + if i % 2 == 0 { m[i] } else { -m[i] };
        }
        let far = [half[2], half[3], half[0], half[1], half[6], half[7], half[4], half[5]];
        let mut whole = [0.0; 8];
        for i in 0..8 {
            whole[i] = far[i] + if i % 4 < 2 { half[i] } else { -half[i] };
        }
        if y == 0 {
            averages = [whole[0] / 4.0, whole[4] / 4.0];
            (whole[0], whole[4]) = (0.0, 0.0);
        }
        for i in 0..8 {
            sums[i] += whole[i].abs();
        }
    }
    (sums.iter().sum(), averages)
}

/// The sum of the absolute coefficients of 4x4 Hadamard transforms, about in the scale of a sum
/// of absolute orthonormal coefficients. The averages of the 4x4 parts are transformed again, so
/// that a difference of brightness counts as little as in a large transform.
pub fn satd(residual: &[f32], w: usize) -> f32 {
    let mut averages = Vec::with_capacity(residual.len() / 16);
    let mut sum = 0.0;
    for rows in residual.chunks_exact(4 * w) {
        let (first, rest) = rows.split_at(w);
        let (second, rest) = rest.split_at(w);
        let (third, fourth) = rest.split_at(w);
        let rows = [first, second, third, fourth];
        // Two parts next to each other at the same time
        let (parts, _) = first.as_chunks::<8>();
        for part in 0..parts.len() {
            let columns = rows.map(|row| row.as_chunks::<8>().0[part]);
            let (found, of_parts) = hadamard(columns);
            sum += found;
            averages.extend(of_parts);
        }
        if !w.is_multiple_of(8) {
            let mut columns = [[0.0; 8]; 4];
            for (row, out) in rows.iter().zip(&mut columns) {
                out[..4].copy_from_slice(&row[w - 4..]);
            }
            let (found, of_parts) = hadamard(columns);
            sum += found;
            averages.push(of_parts[0]);
        }
    }
    sum / 4.0 + of_averages(&averages, w / 4)
}

/// What the averages of the 4x4 parts add to [`satd`]. There are `w` in a row.
fn of_averages(averages: &[f32], w: usize) -> f32 {
    match (w, averages.len() / w) {
        (4.., 4..) => satd(averages, w),
        (2.., 2..) => {
            let mut sum = 0.0;
            for rows in averages.chunks_exact(2 * w) {
                for x in (0..w).step_by(2) {
                    let (a, b, c, d) = (rows[x], rows[x + 1], rows[w + x], rows[w + x + 1]);
                    sum += (a + b + c + d).abs() + (a - b + c - d).abs();
                    sum += (a + b - c - d).abs() + (a - b - c + d).abs();
                }
            }
            sum / 2.0
        }
        _ => averages.iter().map(|v| v.abs()).sum(),
    }
}

/// How many samples [`satd_between`] transforms at the same time
const LANES: usize = 16;

/// [`hadamard`] for differences of samples with up to 10 bits, whose sums have 15
#[inline(always)]
fn hadamard_of_samples(rows: [[i16; LANES]; 4]) -> (i32, [i16; LANES / 4]) {
    #[inline(always)]
    fn pair(a: [i16; LANES], b: [i16; LANES]) -> [[i16; LANES]; 2] {
        let mut result = [[0; LANES]; 2];
        for i in 0..LANES {
            result[0][i] = a[i].wrapping_add(b[i]);
            result[1][i] = a[i].wrapping_sub(b[i]);
        }
        result
    }
    let ([a, b], [c, d]) = (pair(rows[0], rows[1]), pair(rows[2], rows[3]));
    let ([first, third], [second, fourth]) = (pair(a, c), pair(b, d));
    // Four of the largest ones still have 16 bits.
    let mut sums = [0u16; LANES];
    let mut averages = [0; LANES / 4];
    for (y, m) in [first, second, third, fourth].into_iter().enumerate() {
        let mut half = [0i16; LANES];
        for i in 0..LANES / 2 {
            half[2 * i] = m[2 * i].wrapping_add(m[2 * i + 1]);
            half[2 * i + 1] = m[2 * i].wrapping_sub(m[2 * i + 1]);
        }
        if y == 0 {
            for (i, average) in averages.iter_mut().enumerate() {
                *average = half[4 * i].wrapping_add(half[4 * i + 2]);
            }
        }
        // The last sums are not needed: |a + b| + |a - b| is twice the larger one of |a| and |b|.
        let half = half.map(i16::unsigned_abs);
        for i in 0..LANES {
            sums[i] = sums[i].wrapping_add(half[i].max(half[i ^ 2]));
        }
    }
    let sum = sums.iter().map(|&v| i32::from(v)).sum::<i32>();
    let of_averages = averages.iter().map(|&v| i32::from(v).abs()).sum::<i32>();
    (sum - of_averages, averages)
}

/// [`satd`] of the difference of two blocks with samples of up to 10 bits. They have 8 columns or a
/// multiple of 16, and at least 8 rows. Each has its samples and the distance between rows.
pub fn satd_between(a: (&[u16], usize), b: (&[u16], usize), (w, h): (usize, usize)) -> f32 {
    #[inline(always)]
    fn differences<const N: usize>(a: &[u16], b: &[u16]) -> [i16; N] {
        let (a, b): (&[u16; N], &[u16; N]) =
            (a[..N].try_into().expect("N samples"), b[..N].try_into().expect("N samples"));
        std::array::from_fn(|i| a[i].wrapping_sub(b[i]) as i16)
    }
    const MOST: usize = 16 * 16;
    let mut averages = [0.0; MOST];
    let (chunks, _) = averages.as_chunks_mut::<{ LANES / 4 }>();
    let mut chunks = chunks.iter_mut();
    let mut sum = 0;
    let mut add = |rows: [[i16; LANES]; 4]| {
        let (found, of_parts) = hadamard_of_samples(rows);
        sum += found;
        *chunks.next().expect("up to 64x64 samples") = of_parts.map(|v| f32::from(v) * 0.25);
    };
    if w == LANES / 2 {
        // Two rows of parts at the same time
        for y in (0..h).step_by(8) {
            add(std::array::from_fn(|i| {
                let row = |y: usize| differences::<{ LANES / 2 }>(&a.0[y * a.1..], &b.0[y * b.1..]);
                let (first, second) = (row(y + i), row(y + i + 4));
                std::array::from_fn(|x| if x < 8 { first[x] } else { second[x - 8] })
            }));
        }
    } else {
        assert!(w.is_multiple_of(LANES));
        for y in (0..h).step_by(4) {
            let a: [&[u16]; 4] = std::array::from_fn(|i| &a.0[(y + i) * a.1..][..w]);
            let b: [&[u16]; 4] = std::array::from_fn(|i| &b.0[(y + i) * b.1..][..w]);
            for x in (0..w).step_by(LANES) {
                add(std::array::from_fn(|i| differences(&a[i][x..], &b[i][x..])));
            }
        }
    }
    sum as f32 / 4.0 + of_averages(&averages[..w * h / 16], w / 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::transform::{TxKind, inverse_add};

    #[test]
    fn the_decoder_undoes_the_transform() {
        for size in TxSize::all() {
            let (w, h) = size.dims();
            // Smooth, because large blocks lose the high frequencies.
            let value = |x: usize, y: usize| {
                let (x, y) = (x as f32 / w as f32, y as f32 / h as f32);
                (90.0 * (x * 3.0).cos() * (y * 2.0).sin() + 20.0 * x).round()
            };
            let residual: Vec<f32> = (0..w * h).map(|i| value(i % w, i / w)).collect();
            let scale = coefficient_scale(size);
            for (tx_type, ddt) in (0..9).flat_map(|i| [(i, false), (i, true)]) {
                let Some(kind) = TxKind::from_tx_type(tx_type, size, ddt) else { continue };
                let TxKind::Lossy { row, col } = kind else { unreachable!() };
                let coefs = Residual::new(size, &residual).forward((row, col));
                let coefs: Vec<i32> = coefs.iter().map(|c| (c * scale).round() as i32).collect();
                let mut samples = vec![500; w * h];
                inverse_add(size, kind, 10, &coefs, &mut samples, w);
                let limit = if w.max(h) > 32 { 8.0 } else { 2.0 };
                for (sample, expected) in samples.iter().zip(&residual) {
                    let actual = f32::from(*sample) - 500.0;
                    let error = (actual - expected).abs();
                    assert!(error <= limit, "{size:?} {kind:?}: {actual} for {expected}");
                }
            }
        }
    }

    #[test]
    fn samples_and_residuals_have_the_same_sums() {
        let mut state = 1u32;
        for (w, h) in [(8, 8), (8, 32), (16, 8), (16, 16), (32, 48), (64, 16), (64, 64)] {
            for extreme in [false, true] {
                let mut samples = || -> Vec<u16> {
                    let random = |_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        if extreme { (state >> 31) as u16 * 1023 } else { (state >> 22) as u16 }
                    };
                    (0..w * h).map(random).collect()
                };
                let (a, b) = (samples(), samples());
                let residual: Vec<f32> =
                    a.iter().zip(&b).map(|(&a, &b)| f32::from(a) - f32::from(b)).collect();
                assert_eq!(satd_between((&a, w), (&b, w), (w, h)), satd(&residual, w), "{w}x{h}");
            }
        }
    }
}
