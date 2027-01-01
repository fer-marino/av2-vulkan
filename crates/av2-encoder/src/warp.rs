//! Fits affine models to blocks: movement, zoom, rotation and shear.
use crate::SUPERBLOCK;
use crate::analysis::Inter;
use crate::motion::{self, Mv, Vectors};
use crate::recon::Quantizers;
use crate::transform::satd;
use av2_bitstream::{Blend, BlockSize, DEFAULT_WARP_PARAMS, WarpDelta, WarpParams, warp_with};
use av2_dsp::plane::Plane;

/// The differences of the parameters are at most this many units.
const MAX_DELTA: f32 = 14.0;

/// How many units of the differences are 1
const UNITS: f32 = 64.0;

const ONE: f32 = 65536.0;

/// How often the model is improved
const ROUNDS: usize = 3;
/// The same for one that a device found
const KNOWN_ROUNDS: usize = 1;

/// The four parameters besides the movement, and the movement of the center in samples: y and x
pub type Model = ([f32; 4], [f32; 2]);

/// A block
pub struct Target<'a, 'b> {
    pub inter: &'a Inter<'b>,
    pub source: &'a [Plane; 3],
    pub quant: &'a Quantizers,
    pub bit_depth: u32,
    pub at: (usize, usize),
    pub size: BlockSize,
    pub reference: usize,
    /// How many transformed differences a bit is worth
    pub lambda: f32,
    /// How many planes are compared: luma alone, or all three
    pub planes: usize,
}

/// A way to code a model
#[derive(Clone)]
pub struct Fitted {
    /// What is added to the parameters of a candidate
    pub delta: WarpDelta,
    /// Which candidate vector is used, what is added to it, and the result
    pub candidate: usize,
    pub difference: Mv,
    pub vectors: Vectors,
    pub bits: f32,
    /// The sum of transformed differences of luma
    pub satd: f32,
}

/// A warp that was tried
struct Attempt {
    cost: f32,
    fitted: Fitted,
    params: WarpParams,
    is_affine: bool,
    parts: Vec<Part>,
}

/// About how many bits the differences of the parameters take
fn delta_bits(delta: &[i32]) -> f32 {
    let bits = |v: i32| if v == 0 { 1.0 } else { 2.5 + 1.5 * (v.abs() as f32).log2() };
    1.0 + delta.iter().map(|&v| bits(v)).sum::<f32>()
}

impl Target<'_, '_> {
    /// Finds a model that predicts the block better than its movement by `mv`. `bases` are the
    /// candidates for the model, and `near` are those for the vector. `known` is a good model if
    /// there is one.
    pub fn fit(
        &self,
        bases: &[(Mv, WarpParams)],
        near: &[[Mv; 2]],
        mv: Mv,
        known: Option<Model>,
    ) -> Vec<Fitted> {
        let rounds = if known.is_some() { KNOWN_ROUNDS } else { ROUNDS };
        let samples = |mv: Mv| mv.map(|v| v as f32 / 8.0);
        // From what is known or the movement alone, and from the first warp of a neighbor
        let mut starts = vec![known.unwrap_or(([0.0; 4], samples(mv)))];
        let warp = bases.iter().find(|(_, params)| params[2..] != DEFAULT_WARP_PARAMS[2..]);
        starts.extend(warp.map(|(mv, params)| (deviation(params), samples(*mv))));
        let better = |a: Option<(f32, Fitted)>, b: Option<(f32, Fitted)>| {
            a.into_iter().chain(b).min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let mut similar = None;
        if known.is_some() {
            // Only the best place to begin is worth the rounds.
            let tried = starts
                .iter()
                .filter_map(|&(model, moved)| self.attempt(&bases[0].1, near, model, moved, false));
            let first = tried.min_by(|a, b| a.cost.total_cmp(&b.cost));
            similar = first.and_then(|first| self.improve(&bases[0].1, near, first, rounds));
        } else {
            for (model, moved) in starts {
                let first = self.attempt(&bases[0].1, near, model, moved, false);
                let found = first.and_then(|first| self.improve(&bases[0].1, near, first, rounds));
                similar = better(similar, found);
            }
        }
        let mut found = Vec::new();
        if let (Some(&(_, base)), Some((_, fitted))) = (bases.get(1), &similar)
            && let Some(params) = fitted.vectors.warp
        {
            let starts = match known {
                Some(known) => vec![known],
                None => {
                    let fitted = Some((fitted.vectors.mvs[0], params));
                    let starts = fitted.into_iter().chain(warp.copied());
                    starts.map(|(mv, params)| (deviation(&params), samples(mv))).collect()
                }
            };
            let mut affine = None;
            for (model, moved) in starts {
                let first = self.attempt(&base, near, model, moved, true);
                let found = first.and_then(|first| self.improve(&base, near, first, rounds));
                affine = better(affine, found);
            }
            found.extend(affine.map(|(_, fitted)| fitted));
        }
        found.extend(similar.map(|(_, fitted)| fitted));
        found
    }

    /// Predicts the block with the nearest warp that can be coded.
    fn attempt(
        &self,
        base: &WarpParams,
        near: &[[Mv; 2]],
        model: [f32; 4],
        moved: [f32; 2],
        is_affine: bool,
    ) -> Option<Attempt> {
        let base_of = deviation(base);
        let units: [i32; 4] = [0, 1, 2, 3]
            .map(|i| ((model[i] - base_of[i]) * UNITS).round().clamp(-MAX_DELTA, MAX_DELTA) as i32);
        let (delta, delta_bits) = if is_affine {
            (WarpDelta::Affine(units), delta_bits(&units) + 1.0)
        } else {
            (WarpDelta::Similar([units[0], units[1]]), delta_bits(&units[..2]))
        };
        let (candidate, difference, bits) = nearest(near, moved, self.inter.step)?;
        let mv = [0, 1].map(|c| near[candidate][0][c] + difference[c]);
        let params = warp_with(base, Some(delta), self.at, self.size, mv);
        let refs = [self.reference as i8, -1];
        let vectors =
            Vectors { refs, mvs: [mv, [0; 2]], warp: Some(params), blend: Blend::Average };
        let parts: Vec<Part> = (0..self.planes).map(|plane| self.part(plane, &vectors)).collect();
        let bits = bits + delta_bits;
        let satd: Vec<f32> = parts.iter().map(|part| satd(&part.residual, part.width)).collect();
        let cost = satd.iter().sum::<f32>() + self.lambda * bits;
        let fitted = Fitted { delta, candidate, difference, vectors, bits, satd: satd[0] };
        Some(Attempt { cost, fitted, params, is_affine, parts })
    }

    /// Goes on from a first attempt in a few rounds. Returns the best one with its cost.
    fn improve(
        &self,
        base: &WarpParams,
        near: &[[Mv; 2]],
        mut last: Attempt,
        rounds: usize,
    ) -> Option<(f32, Fitted)> {
        let dims = (self.size.width(), self.size.height());
        let is_affine = last.is_affine;
        let mut best = (last.cost, last.fitted.clone());
        for round in 1..=rounds {
            // From what can be coded
            let (parts, model) = (&last.parts, deviation(&last.params));
            let (change, [x, y]) = if is_affine {
                let [x, y, change @ ..] = improvement(parts, dims, |g, d| {
                    [g[0], g[1], g[0] * d[0], g[0] * d[1], g[1] * d[0], g[1] * d[1]]
                })?;
                (change, [x, y])
            } else {
                let [x, y, zoom, turn] = improvement(parts, dims, |g, d| {
                    [g[0], g[1], g[0] * d[0] + g[1] * d[1], g[0] * d[1] - g[1] * d[0]]
                })?;
                ([zoom, turn, -turn, zoom], [x, y])
            };
            let moved = last.fitted.vectors.mvs[0].map(|v| v as f32 / 8.0);
            let model = std::array::from_fn(|i| model[i] + change[i]);
            last = self.attempt(base, near, model, [moved[0] + y, moved[1] + x], is_affine)?;
            if last.cost < best.0 {
                best = (last.cost, last.fitted.clone());
            } else if round > 1 {
                break;
            }
        }
        Some(best)
    }

    fn part(&self, plane: usize, vectors: &Vectors) -> Part {
        let ss = usize::from(plane > 0);
        let (at, w, h) =
            ((self.at.0 >> ss, self.at.1 >> ss), self.size.width() >> ss, self.size.height() >> ss);
        let predicted = self.inter.prediction(plane, self.bit_depth, (at, (w, h)), vectors);
        let mut residual = Vec::with_capacity(w * h);
        for (y, row) in predicted.chunks(w).enumerate() {
            let source = &self.source[plane].row(at.1 + y)[at.0..][..w];
            residual.extend(source.iter().zip(row).map(|(&a, &b)| f32::from(a) - f32::from(b)));
        }
        self.quant.hide(plane, at, w, &mut residual);
        Part { predicted, residual, width: w, scale: (1 << ss) as f32 }
    }
}

/// One plane of a block
struct Part {
    predicted: Vec<u16>,
    residual: Vec<f32>,
    width: usize,
    /// How many luma samples are between two
    scale: f32,
}

/// How a warp differs from a movement: xx, xy, yx and yy
fn deviation(params: &WarpParams) -> [f32; 4] {
    let one = [ONE, 0.0, 0.0, ONE];
    std::array::from_fn(|i| (params[i + 2] as f32 - one[i]) / ONE)
}

/// The candidate from which a vector in samples takes the fewest bits, with the difference
fn nearest(near: &[[Mv; 2]], moved: [f32; 2], step: i32) -> Option<(usize, Mv, f32)> {
    let ways = near.iter().enumerate().map(|(i, [near, _])| {
        let difference =
            [0, 1].map(|c| ((moved[c] * 8.0 - near[c] as f32) / step as f32).round() as i32 * step);
        (i, difference, motion::NEAR_BITS[i] + motion::bits(difference, step))
    });
    ways.min_by(|a, b| a.2.total_cmp(&b.2))
}

/// How many products are added at the same time
const LANES: usize = 8;

/// The sum of the products of two rows with a multiple of [`LANES`] numbers
fn product(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    for (a, b) in a.as_chunks::<LANES>().0.iter().zip(b.as_chunks::<LANES>().0) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

/// The sum of a multiple of [`LANES`] numbers
fn sum(values: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    for values in values.as_chunks::<LANES>().0 {
        sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += value);
    }
    sums.iter().sum()
}

/// The change of the parameters that would remove most of the residual, if the samples were a
/// plane around each position. `terms` has how much each parameter changes a sample with a
/// gradient and a distance from the center. The first two are the movement.
fn improvement<const N: usize>(
    parts: &[Part],
    (w, h): (usize, usize),
    terms: impl Fn([f32; 2], [f32; 2]) -> [f32; N],
) -> Option<[f32; N]> {
    let center = [w as f32 / 2.0, h as f32 / 2.0];
    let mut matrix = [[0.0f32; N]; N];
    let mut right_side = [0.0f32; N];
    for Part { predicted, residual, width, scale } in parts {
        let (w, h) = (*width, predicted.len() / width);
        let mut sums = [0.0f32; N];
        let mut sum_of_differences = 0.0f32;
        // The terms and differences of a row of samples, with zeros behind them
        let mut of_row = [[0.0f32; SUPERBLOCK]; N];
        let mut differences = [0.0f32; SUPERBLOCK];
        let len = w.next_multiple_of(LANES);
        let row = |y: usize| &predicted[y * w..][..w];
        let from = |v: usize, center: f32| (v as f32 + 0.5) * scale - center;
        let dx: [f32; SUPERBLOCK] = std::array::from_fn(|x| from(x, center[0]));
        // The gradients, with zeros behind them like the terms
        let (mut gx, mut gy) = ([0.0f32; SUPERBLOCK], [0.0f32; SUPERBLOCK]);
        for y in 0..h {
            let (up, down) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let (above, own, below) = (row(up), row(y), row(down));
            let vertical = 1.0 / ((down - up) as f32 * scale);
            let inner = 0.5 / scale;
            for (gx, pair) in gx[1..].iter_mut().zip(own.windows(3)) {
                *gx = (f32::from(pair[2]) - f32::from(pair[0])) * inner;
            }
            gx[0] = (f32::from(own[1]) - f32::from(own[0])) / scale;
            gx[w - 1] = (f32::from(own[w - 1]) - f32::from(own[w - 2])) / scale;
            for ((gy, &below), &above) in gy.iter_mut().zip(below).zip(above) {
                *gy = (f32::from(below) - f32::from(above)) * vertical;
            }
            let dy = from(y, center[1]);
            for x in 0..len.min(SUPERBLOCK) {
                let terms = terms([gx[x], gy[x]], [dx[x], dy]);
                of_row.iter_mut().zip(terms).for_each(|(row, term)| row[x] = term);
            }
            differences[..w].copy_from_slice(&residual[y * w..][..w]);
            sum_of_differences += sum(&differences[..len]);
            for i in 0..N {
                sums[i] += sum(&of_row[i][..len]);
                for j in i..N {
                    matrix[i][j] += product(&of_row[i][..len], &of_row[j][..len]);
                }
                right_side[i] += product(&of_row[i][..len], &differences[..len]);
            }
        }
        // The best difference of brightness is no part of the model.
        let count = (w * h) as f32;
        for ((row, sum), a) in matrix.iter_mut().zip(&mut right_side).zip(sums) {
            for (sum, b) in row.iter_mut().zip(sums) {
                *sum -= a * b / count;
            }
            *sum -= a * sum_of_differences / count;
        }
    }
    for i in 0..N {
        for j in 0..i {
            matrix[i][j] = matrix[j][i];
        }
    }
    // A little of the diagonal keeps flat blocks from large changes.
    let area = (w * h) as f32;
    let radius = (center[0] * center[0] + center[1] * center[1]) / 3.0 + 1.0;
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = row[i] * 1.001 + area * if i < 2 { 1.0 } else { radius };
    }
    for i in 0..N {
        let (pivot, value) = (matrix[i], right_side[i]);
        if pivot[i] <= 0.0 {
            return None;
        }
        for j in (0..N).filter(|&j| j != i) {
            let factor = matrix[j][i] / pivot[i];
            matrix[j].iter_mut().zip(pivot).for_each(|(v, p)| *v -= factor * p);
            right_side[j] -= factor * value;
        }
    }
    let result: [f32; N] = std::array::from_fn(|i| right_side[i] / matrix[i][i]);
    result.iter().all(|v| v.is_finite()).then_some(result)
}
