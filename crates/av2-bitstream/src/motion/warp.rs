//! Affine motion models, sections 7.13.3.21 to 7.13.3.24.
use super::{Mv, MV_LIMIT};
use crate::{BlockSize, WarpParams, DEFAULT_WARP_PARAMS};
use av2_dsp::math::{resolve_divisor, resolve_divisor64, round2_signed};

/// WARP_PARAM_REDUCE_BITS
const REDUCE_BITS: u32 = 6;

/// The position and size of a block, for models that depend on its center.
#[derive(Clone, Copy)]
pub(super) struct Area {
    pub row: i32,
    pub col: i32,
    pub size: BlockSize,
}

impl Area {
    /// midY and midX
    pub fn center(self) -> [i32; 2] {
        [self.row * 4 + self.size.h4() as i32 * 2 - 1, self.col * 4 + self.size.w4() as i32 * 2 - 1]
    }
}

/// The displacement of a luma position by a warp, with 16 fractional bits: row, column.
fn displacement(p: &WarpParams, y: i32, x: i32) -> [i64; 2] {
    let p = p.map(i64::from);
    let (x, y) = (i64::from(x), i64::from(y));
    [p[4] * x + (p[5] - (1 << 16)) * y + p[1], (p[2] - (1 << 16)) * x + p[3] * y + p[0]]
}

/// The motion vector of a warp at a luma position, in units of `1 << unit` / 8 samples.
pub(super) fn mv_at(params: &WarpParams, y: i32, x: i32, unit: u32) -> Mv {
    let limit = i64::from(MV_LIMIT);
    displacement(params, y, x)
        .map(|d| (round2_signed(d, 13 + unit) << unit).clamp(-limit, limit) as i32)
}

/// Like the motion vector of a warp, but rounded down. This limits which samples the
/// extended block warp process reads.
pub fn warp_mv_floor(params: &WarpParams, y: i32, x: i32) -> Mv {
    let limit = i64::from(MV_LIMIT);
    displacement(params, y, x).map(|d| (d >> 13).clamp(-limit, limit) as i32)
}

/// reduce_warp_model()
pub(super) fn reduce(params: &[i64; 6]) -> WarpParams {
    let max = (1 << 15) - (1 << REDUCE_BITS);
    std::array::from_fn(|i| {
        if i < 2 {
            return params[i] as i32;
        }
        let center = DEFAULT_WARP_PARAMS[i];
        let v = (params[i] - i64::from(center)).clamp(-max, max);
        ((round2_signed(v, REDUCE_BITS) as i32) << REDUCE_BITS) + center
    })
}

fn clamp_translation(v: i64) -> i32 {
    v.clamp(-(1 << 27), (1 << 27) - (1 << REDUCE_BITS)) as i32
}

/// Reduces the precision of a model and replaces its translation, so that the
/// center of the block moves by `mv`; see get_warp_translation().
pub(super) fn with_translation(params: &[i64; 6], area: Area, mv: Mv) -> WarpParams {
    let mut params = reduce(params);
    (params[0], params[1]) = (0, 0);
    let [y, x] = area.center();
    let moved = displacement(&params, y, x);
    params[0] = clamp_translation((i64::from(mv[1]) << 13) - moved[1]);
    params[1] = clamp_translation((i64::from(mv[0]) << 13) - moved[0]);
    params
}

/// The model that moves three corners of a block: above left, above right and
/// below left. `points` are their positions and `mvs` their motion vectors.
pub(super) fn from_corners(
    points: &[[i32; 2]; 3],
    mvs: &[Mv; 3],
    size: BlockSize,
) -> Option<WarpParams> {
    if mvs[1] == mvs[0] && mvs[2] == mvs[0] {
        return None;
    }
    let moved: [[i64; 2]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|c| (i64::from(points[i][c]) << 16) + (i64::from(mvs[i][c]) << 13))
    });
    if moved.iter().flatten().any(|&v| v < 0) {
        return None;
    }
    let [y0, x0] = points[0].map(i64::from);
    let across = |c: usize| (moved[1][c] - moved[0][c]) >> (size.w4_log2() + 2);
    let down = |c: usize| (moved[2][c] - moved[0][c]) >> (size.h4_log2() + 2);
    let mut p = [0, 0, across(1), down(1), across(0), down(0)];
    p[0] = clamp_translation(moved[0][1] - p[2] * x0 - p[3] * y0).into();
    p[1] = clamp_translation(moved[0][0] - p[4] * x0 - p[5] * y0).into();
    Some(reduce(&p))
}

/// A sample for the least squares fit: a position in units of 1/8 sample and
/// where it moves to.
pub(super) type Sample = [Mv; 2];

/// The warp estimation process, section 7.13.3.23.
pub(super) fn fit(samples: &[Sample], area: Area, mv: Mv) -> WarpParams {
    let center = area.center().map(|v| v * 8);
    let product = |a: i32, b: i32| i64::from(((a * b) >> 2) + a + b);
    let (mut a, mut bx, mut by) = ([0i64; 3], [0i64; 2], [0i64; 2]);
    for [from, to] in samples {
        let [sy, sx] = [from[0] - center[0], from[1] - center[1]];
        let [dy, dx] = [to[0] - center[0] - mv[0], to[1] - center[1] - mv[1]];
        if (sx - dx).abs() < 256 && (sy - dy).abs() < 256 {
            a[0] += product(sx, sx) + 8;
            a[1] += product(sx, sy) + 4;
            a[2] += product(sy, sy) + 8;
            bx[0] += product(sx, dx) + 8;
            bx[1] += product(sy, dx) + 4;
            by[0] += product(sx, dy) + 4;
            by[1] += product(sy, dy) + 8;
        }
    }
    let det = a[0] * a[2] - a[1] * a[1];
    if det == 0 {
        return with_translation(&DEFAULT_WARP_PARAMS.map(i64::from), area, mv);
    }
    let (shift, factor) = resolve_divisor64(det.unsigned_abs());
    let factor = i128::from(factor) * i128::from(det.signum());
    let divide = |v: i64| {
        let v = i128::from(v) * factor;
        let result = if shift < 16 {
            v << (16 - shift)
        } else {
            let half = 1i128 << (shift - 16) >> 1;
            ((v.abs() + half) >> (shift - 16)) * v.signum()
        };
        result.clamp(i32::MIN.into(), i32::MAX.into()) as i64
    };
    let params = [
        0,
        0,
        divide(a[2] * bx[0] - a[1] * bx[1]),
        divide(a[0] * bx[1] - a[1] * bx[0]),
        divide(a[2] * by[0] - a[1] * by[1]),
        divide(a[0] * by[1] - a[1] * by[0]),
    ];
    with_translation(&params, area, mv)
}

/// The extend warp estimation process, section 7.13.3.24: continues the model of a
/// neighbor above or to the left.
pub(super) fn extend(neighbor: &WarpParams, above: bool, area: Area, mv: Mv) -> WarpParams {
    let p = neighbor.map(i64::from);
    let [y, x] = area.center().map(i64::from);
    let moved = [(y << 16) + (i64::from(mv[0]) << 13), (x << 16) + (i64::from(mv[1]) << 13)];
    // A point on the edge towards the neighbor.
    let (edge_y, edge_x) =
        if above { (i64::from(area.row) * 4 - 1, x) } else { (y, i64::from(area.col) * 4 - 1) };
    let edge = [p[4] * edge_x + p[5] * edge_y + p[1], p[2] * edge_x + p[3] * edge_y + p[0]];
    let size_log2 = if above { area.size.h4_log2() } else { area.size.w4_log2() } + 2;
    let slope = |c: usize| (moved[c] - edge[c] + (1 << (size_log2 - 1) >> 1)) >> (size_log2 - 1);
    let params = if above {
        [0, 0, p[2], slope(1), p[4], slope(0)]
    } else {
        [0, 0, slope(1), p[3], slope(0), p[5]]
    };
    with_translation(&params, area, mv)
}

/// The two shears that make up a warp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shear {
    pub alpha: i32,
    pub beta: i32,
    pub gamma: i32,
    pub delta: i32,
}

impl Shear {
    /// The setup shear process, section 7.13.3.21. `None` if warpValid is zero.
    pub fn new(params: &WarpParams) -> Option<Self> {
        let p = params.map(i64::from);
        if p[2] <= 0 {
            return None;
        }
        let reduce = |v: i64| {
            let v = v.clamp(-32768, 32767 - (1 << (REDUCE_BITS - 1)));
            (round2_signed(v, REDUCE_BITS) as i32) << REDUCE_BITS
        };
        let (shift, factor) = resolve_divisor(params[2] as u32);
        let divide = |v: i64| round2_signed(v * i64::from(factor), shift);
        let shear = Self {
            alpha: reduce(p[2] - (1 << 16)),
            beta: reduce(p[3]),
            gamma: reduce(divide(p[4] << 16)),
            delta: reduce(p[5] - divide(p[3] * p[4]) - (1 << 16)),
        };
        (4 * shear.alpha.abs() + 7 * shear.beta.abs() < 3 << 16
            && 4 * shear.gamma.abs() + 4 * shear.delta.abs() < 3 << 16)
            .then_some(shear)
    }
}
