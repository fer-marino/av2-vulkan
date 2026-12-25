//! Intra prediction, section 7.13.2.
use crate::math::*;
use crate::plane::Plane;
use crate::tables::intra::{DIP_WEIGHTS, DR_INTRA_DERIVATIVE};
use std::ops::{Index, IndexMut};

/// Values of YMode and UVMode.
pub mod mode {
    pub const DC: u8 = 0;
    pub const V: u8 = 1;
    pub const H: u8 = 2;
    pub const D45: u8 = 3;
    pub const D135: u8 = 4;
    pub const D113: u8 = 5;
    pub const D157: u8 = 6;
    pub const D203: u8 = 7;
    pub const D67: u8 = 8;
    pub const SMOOTH: u8 = 9;
    pub const SMOOTH_V: u8 = 10;
    pub const SMOOTH_H: u8 = 11;
    pub const PAETH: u8 = 12;
    pub const UV_CFL: u8 = 13;

    pub fn is_directional(mode: u8) -> bool {
        (V..=D67).contains(&mode)
    }

    /// Mode_To_Angle plus the angle delta; `None` if the mode is not directional.
    pub fn angle(mode: u8, delta: i8) -> Option<i32> {
        const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
        is_directional(mode).then(|| ANGLES[usize::from(mode - V)] + 3 * i32::from(delta))
    }

    /// wide_angle_mapping()
    pub fn wide_angle(mode: u8, (w, h): (usize, usize), angle: i32) -> (u8, i32) {
        // The threshold for each ratio between the longer and the shorter side.
        let limit = match w.max(h) / w.min(h) {
            2 => 61,
            4 => 73,
            8 => 82,
            16 => 86,
            _ => return (mode, angle),
        };
        if h > w && angle < limit {
            (D203, 180 + angle)
        } else if w > h && angle > 270 - limit {
            (D45, angle - 180)
        } else {
            (mode, angle)
        }
    }
}

const IBP_WEIGHT_MAX: i32 = 128;
const IBP_WEIGHT_SHIFT: u32 = 7;
/// log2 of the size of the directional weight arrays.
const IBP_WEIGHT_SIZE_LOG2: usize = 4;

const IBP_WEIGHTS: [[i32; 16]; 5] = [
    [96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [86, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [77, 90, 102, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [71, 78, 86, 92, 100, 107, 114, 121, 0, 0, 0, 0, 0, 0, 0, 0],
    [68, 72, 76, 79, 83, 87, 90, 94, 98, 102, 106, 109, 113, 117, 121, 124],
];

#[rustfmt::skip]
pub const DR_INTERP_FILTER: [[i32; 4]; 32] = [
    [0, 128, 0, 0],     [-2, 127, 4, -1],   [-3, 125, 8, -2],
    [-5, 123, 13, -3],  [-6, 121, 17, -4],  [-7, 118, 22, -5],
    [-9, 116, 27, -6],  [-9, 112, 32, -7],  [-10, 109, 37, -8],
    [-11, 106, 41, -8], [-11, 102, 46, -9], [-12, 98, 52, -10],
    [-12, 94, 56, -10], [-12, 90, 61, -11], [-12, 85, 66, -11],
    [-12, 81, 71, -12], [-12, 76, 76, -12], [-12, 71, 81, -12],
    [-11, 66, 85, -12], [-11, 61, 90, -12], [-10, 56, 94, -12],
    [-10, 52, 98, -12], [-9, 46, 102, -11], [-8, 41, 106, -11],
    [-8, 37, 109, -10], [-7, 32, 112, -9],  [-6, 27, 116, -9],
    [-5, 22, 118, -7],  [-4, 17, 121, -6],  [-3, 13, 123, -5],
    [-2, 8, 125, -3],   [-1, 4, 127, -2],
];

/// AboveRow or LeftCol: samples along one edge, starting at index -8.
#[derive(Clone)]
pub struct Edge([i32; Edge::START as usize + 64 + 64 + 8]);

impl Edge {
    const START: isize = 8;

    fn filled(value: i32) -> Self {
        Self([value; Self::START as usize + 64 + 64 + 8])
    }
}

impl Index<isize> for Edge {
    type Output = i32;

    #[inline]
    fn index(&self, i: isize) -> &i32 {
        &self.0[(i + Self::START) as usize]
    }
}

impl IndexMut<isize> for Edge {
    #[inline]
    fn index_mut(&mut self, i: isize) -> &mut i32 {
        &mut self.0[(i + Self::START) as usize]
    }
}

/// Neighbors of a block, at the distance given by the reference line.
#[derive(Clone)]
pub struct Edges {
    pub above: Edge,
    pub left: Edge,
}

/// Position and surroundings of a block that is predicted.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub have_above: bool,
    pub have_left: bool,
    /// Available samples to the right of the row above and below the left column.
    pub above_right: usize,
    pub below_left: usize,
    pub bit_depth: u32,
}

impl Site {
    /// Reads the edge samples. `line` is the distance of the left column,
    /// `line_above` that of the row above.
    fn edges(&self, plane: &Plane, line: usize, line_above: usize) -> Edges {
        let &Site { x, y, w, h, .. } = self;
        let half = 1 << (self.bit_depth - 1);
        let mut edges = Edges { above: Edge::filled(half - 1), left: Edge::filled(half + 1) };
        let (above, left) = (&mut edges.above, &mut edges.left);
        let count = (w + h + 2 * line).max(w + w / 4).max(h + h / 4) as isize;
        match (self.have_above, self.have_left) {
            (true, true) => {
                for i in 1..=1 + line {
                    above[-(i as isize)] = plane.at(x - i, y - 1 - line_above);
                    left[-(i as isize)] = plane.at(x - 1 - line, y - i.min(1 + line_above));
                }
            }
            (true, false) => *left = Edge::filled(plane.at(x, y - 1 - line_above)),
            (false, true) => *above = Edge::filled(plane.at(x - 1 - line, y)),
            (false, false) => {
                for i in -(1 + line as isize)..0 {
                    above[i] = half;
                    left[i] = half;
                }
            }
        }
        if self.have_above {
            let limit = (plane.width - 1).min(x + w + self.above_right - 1);
            for i in 0..count {
                above[i] = plane.at(limit.min(x + i as usize), y - 1 - line_above);
            }
        }
        if self.have_left {
            let limit = (plane.height - 1).min(y + h + self.below_left - 1);
            for i in 0..count {
                left[i] = plane.at(x - 1 - line, limit.min(y + i as usize));
            }
        }
        // The corner of a block at an outer edge repeats the edge that exists.
        for i in -(1 + line as isize)..0 {
            match (self.have_above, self.have_left) {
                (true, false) => above[i] = left[i],
                (false, true) => left[i] = above[i],
                _ => {}
            }
        }
        edges
    }

    fn max(&self) -> i32 {
        (1 << self.bit_depth) - 1
    }
}

/// How a block is predicted.
#[derive(Clone, Copy, Debug)]
pub enum Prediction {
    /// DC, smooth or Paeth.
    Basic {
        mode: u8,
        ibp: bool,
    },
    /// The DC base of chroma from luma.
    CflDc,
    Directional(Directional),
    Dip {
        mode: u8,
        transpose: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Directional {
    pub mode: u8,
    pub angle_delta: i8,
    pub luma: bool,
    pub mrl_index: u8,
    pub mrl_sec: bool,
    /// The row above belongs to another superblock, so only one line is kept.
    pub superblock_boundary: bool,
    /// enable_ibp
    pub ibp: bool,
    pub edge_filter: bool,
    /// Whether the block above and the block to the left use a smooth mode.
    pub smooth_above: bool,
    pub smooth_left: bool,
}

/// Predicted samples, row by row.
pub struct Predicted {
    w: usize,
    data: Vec<i32>,
}

impl Predicted {
    fn new(site: &Site, f: impl Fn(usize, usize) -> i32) -> Self {
        let mut data = Vec::with_capacity(site.w * site.h);
        for i in 0..site.h {
            data.extend((0..site.w).map(|j| f(i, j)));
        }
        Self { w: site.w, data }
    }

    fn at(&self, i: usize, j: usize) -> i32 {
        self.data[i * self.w + j]
    }
}

/// predict_intra(): writes the prediction to the plane.
pub fn predict(plane: &mut Plane, site: &Site, prediction: &Prediction) {
    let edges = || site.edges(plane, 0, 0);
    let predicted = match *prediction {
        Prediction::Basic { mode, ibp } => {
            let edges = edges();
            match mode {
                mode::DC => {
                    let mut predicted = dc(site, &edges);
                    if ibp && (site.w, site.h) != (4, 4) {
                        ibp_dc(site, &edges, &mut predicted);
                    }
                    predicted
                }
                mode::PAETH => paeth(site, &edges),
                _ => smooth(site, &edges, mode),
            }
        }
        Prediction::CflDc => dc_subsampled(site, &edges()),
        Prediction::Dip { mode, transpose } => dip(site, &edges(), mode, transpose),
        Prediction::Directional(ref d) => directional(site, plane, d),
    };
    let stride = plane.stride;
    let rows = plane.block_mut(site.x, site.y).chunks_mut(stride);
    for (dst, src) in rows.zip(predicted.data.chunks_exact(site.w)) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = *s as u16;
        }
    }
}

fn paeth(site: &Site, Edges { above, left }: &Edges) -> Predicted {
    let corner = above[-1];
    Predicted::new(site, |i, j| {
        let (above, left) = (above[j as isize], left[i as isize]);
        let base = above + left - corner;
        let (d_left, d_above) = ((base - left).abs(), (base - above).abs());
        let d_corner = (base - corner).abs();
        if d_left <= d_above && d_left <= d_corner {
            left
        } else if d_above <= d_corner {
            above
        } else {
            corner
        }
    })
}

fn dc(site: &Site, Edges { above, left }: &Edges) -> Predicted {
    let sum = |edge: &Edge, n: usize| (0..n as isize).map(|i| edge[i]).sum::<i32>();
    let (w, h) = (site.w, site.h);
    let average = match (site.have_above, site.have_left) {
        (true, true) => approx_divide(sum(above, w) + sum(left, h), (w + h) as u32).min(site.max()),
        (true, false) => round2(sum(above, w), w.ilog2()),
        (false, true) => round2(sum(left, h), h.ilog2()),
        (false, false) => 1 << (site.bit_depth - 1),
    };
    Predicted::new(site, |_, _| average)
}

/// The DC intra prediction subsampled process, which equals the regular one with
/// an approximate division for blocks up to 32x32.
fn dc_subsampled(site: &Site, edges: &Edges) -> Predicted {
    if site.w <= 32 && site.h <= 32 {
        return dc(site, edges);
    }
    let mut sum = 0;
    let mut count = 0;
    let sides = [(&edges.left, site.h, site.have_left), (&edges.above, site.w, site.have_above)];
    for (edge, n, available) in sides {
        if available {
            for i in (0..n).step_by(if n > 32 { 2 } else { 1 }) {
                sum += edge[i as isize];
                count += 1;
            }
        }
    }
    let average = if count == 0 {
        1 << (site.bit_depth - 1)
    } else {
        approx_divide(sum, count).min(site.max())
    };
    Predicted::new(site, |_, _| average)
}

fn ibp_dc(site: &Site, Edges { above, left }: &Edges, pred: &mut Predicted) {
    let &Site { w, h, have_above, have_left, .. } = site;
    let blend =
        |edge: i32, dc: i32, s: i32| round2(edge * (IBP_WEIGHT_MAX - s) + dc * s, IBP_WEIGHT_SHIFT);
    if have_above {
        let weights = &IBP_WEIGHTS[h.ilog2() as usize - 2];
        for r in 0..h >> 2 {
            for c in if w < h && have_left { w >> 2 } else { 0 }..w {
                let p = &mut pred.data[r * w + c];
                *p = blend(above[c as isize], *p, weights[r]);
            }
        }
    }
    if have_left {
        let weights = &IBP_WEIGHTS[w.ilog2() as usize - 2];
        for r in if w >= h && have_above { h >> 2 } else { 0 }..h {
            for c in 0..w >> 2 {
                let p = &mut pred.data[r * w + c];
                *p = blend(left[r as isize], *p, weights[c]);
            }
        }
    }
}

fn smooth(site: &Site, Edges { above, left }: &Edges, mode: u8) -> Predicted {
    let (w, h) = (site.w as i32, site.h as i32);
    let (log2_w, log2_h) = (site.w.ilog2(), site.h.ilog2());
    let (below_left, above_right) = (left[h as isize], above[w as isize]);
    let scale = (log2_w + log2_h - 4 + 2) >> 2;
    let weight = |i: i32| 32 >> ((i << 1) >> scale).min(6);
    Predicted::new(site, |i, j| {
        let (top, side) = (above[j as isize], left[i as isize]);
        let (i, j) = (i as i32, j as i32);
        let horz = above_right + round2((side - above_right) * (w - 1 - j), log2_w);
        let vert = below_left + round2((top - below_left) * (h - 1 - i), log2_h);
        let horz = horz + round2((side - horz) * weight(j), 6);
        let vert = vert + round2((top - vert) * weight(i), 6);
        match mode {
            mode::SMOOTH_H => horz,
            mode::SMOOTH_V => vert,
            _ => round2(vert + horz, 1),
        }
    })
}

/// The data driven intra prediction process, section 7.13.2.3.
fn dip(site: &Site, Edges { above, left }: &Edges, mode: u8, transpose: bool) -> Predicted {
    let (w, h) = (site.w, site.h);
    let average = |edge: &Edge, n: usize| -> [i32; 5] {
        let down = n >> 2;
        std::array::from_fn(|i| {
            let sum: i32 = (0..down).map(|j| edge[(i * down + j) as isize]).sum();
            (sum + (down >> 1) as i32) / down as i32
        })
    };
    let (mut first, mut second) = (average(above, w), average(left, h));
    if transpose {
        std::mem::swap(&mut first, &mut second);
    }
    let mut features = [above[-1]; 11];
    features[1..5].copy_from_slice(&first[..4]);
    features[5..9].copy_from_slice(&second[..4]);
    features[9] = first[4];
    features[10] = second[4];

    let mut small = [[0; 8]; 8];
    for (k, weights) in DIP_WEIGHTS[usize::from(mode)].iter().enumerate() {
        let sum = weights.iter().zip(&features).map(|(&w, f)| i32::from(w) * f).sum();
        let value = round2(sum, 10).clamp(0, site.max());
        if transpose {
            small[k % 8][k / 8] = value;
        } else {
            small[k / 8][k % 8] = value;
        }
    }

    // Resample to the block size, along rows first.
    let (up_x, up_y) = ((w / 8).max(1), (h / 8).max(1));
    let (down_x, down_y) = ((8 / w).max(1), (8 / h).max(1));
    let blend = |a: i32, b: i32, k: usize, n: usize| {
        ((n - 1 - k) as i32 * a + (k + 1) as i32 * b) / n as i32
    };
    let mut wide = [[0; 64]; 8];
    for i in 0..h.min(8) {
        for x in 0..w {
            let j = x / up_x;
            let start = if j == 0 {
                left[((i + 1) * up_y - 1) as isize]
            } else {
                small[i * down_y][(j - 1) * down_x]
            };
            wide[i][x] = blend(start, small[i * down_y][j * down_x], x % up_x, up_x);
        }
    }
    Predicted::new(site, |y, x| {
        let i = y / up_y;
        let start = if i == 0 { above[x as isize] } else { wide[i - 1][x] };
        blend(start, wide[i][x], y % up_y, up_y)
    })
}

/// The decisions of the directional intra prediction process that do not depend
/// on samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectionalSetup {
    /// pAngle after the adjustment for wide angles.
    pub angle: i32,
    pub line: usize,
    pub line_above: usize,
    pub filter_corner: bool,
    /// Number of samples from the corner on, and strength, for above and left.
    pub filter: [(usize, usize); 2],
    /// Whether the prediction from the nearest line is averaged.
    pub second: bool,
    /// Whether the prediction from the other edge is blended.
    pub ibp: bool,
}

impl DirectionalSetup {
    pub fn new(site: &Site, (plane_w, plane_h): (usize, usize), d: &Directional) -> Self {
        let &Site { x, y, w, h, .. } = site;
        let line = usize::from(d.mrl_index);
        let delta = [0, 1, -1, 0][line];
        let angle = mode::angle(d.mode, d.angle_delta).unwrap_or(90) + delta;
        let (_, angle) = mode::wide_angle(d.mode, (w, h), angle);
        let ibp = d.ibp && (w, h) != (4, 4);
        let mut filter_corner = false;
        let mut filter = [(0, 0); 2];
        if d.edge_filter && line == 0 && angle != 90 && angle != 180 {
            let (mut above_angle, mut left_angle) = (angle - 90, angle - 180);
            let (mut right, mut bottom) = (angle < 90, angle > 180);
            let (mut smooth_above, mut smooth_left) = (d.smooth_above, d.smooth_left);
            if ibp {
                (right, bottom) = (right || bottom, right || bottom);
                if above_angle > 90 {
                    above_angle -= 180;
                }
                if left_angle < -90 {
                    left_angle += 180;
                }
            } else {
                smooth_above |= smooth_left;
                smooth_left = smooth_above;
            }
            filter_corner = (ibp || (91..180).contains(&angle)) && w + h >= 24;
            if site.have_above {
                let count = w.min(plane_w - x) + if right { h } else { 0 } + 1;
                filter[0] = (count, edge_filter_strength(w + h, smooth_above, above_angle.abs()));
            }
            if site.have_left {
                let count = h.min(plane_h - y) + if bottom { w } else { 0 } + 1;
                filter[1] = (count, edge_filter_strength(w + h, smooth_left, left_angle.abs()));
            }
        }
        let outside = !(90..=180).contains(&angle);
        Self {
            angle,
            line,
            line_above: if d.superblock_boundary { 0 } else { line },
            filter_corner,
            filter,
            second: line > 0 && d.mrl_sec && (w, h) != (4, 4),
            ibp: ibp && d.angle_delta % 2 == 0 && d.luma && outside && line == 0,
        }
    }
}

/// The directional intra prediction process, section 7.13.2.7.
fn directional(site: &Site, plane: &Plane, d: &Directional) -> Predicted {
    let &Site { w, h, .. } = site;
    let setup = DirectionalSetup::new(site, (plane.width, plane.height), d);
    let DirectionalSetup { angle, line, .. } = setup;
    let mut edges = site.edges(plane, line, setup.line_above);
    if setup.filter_corner {
        let corner = edges.left[0] * 5 + edges.above[-1] * 6 + edges.above[0] * 5;
        edges.left[-1] = round2(corner, 4);
        edges.above[-1] = edges.left[-1];
    }
    for (edge, (count, strength)) in
        [&mut edges.above, &mut edges.left].into_iter().zip(setup.filter)
    {
        filter_edge(edge, count, strength);
    }
    let pred = single_directional(site, &mut edges, angle, line, d.luma);
    if setup.second {
        let near = single_directional(site, &mut site.edges(plane, 0, 0), angle, 0, d.luma);
        return Predicted::new(site, |r, c| (pred.at(r, c) + near.at(r, c) + 1) >> 1);
    }
    if !setup.ibp {
        return pred;
    }
    let steep = angle < 90;
    let weights = ibp_weights(if steep { angle } else { 270 - angle });
    let other = if steep { angle + 180 } else { angle - 180 };
    let other = single_directional(site, &mut edges, other, line, d.luma);
    let (c_shift, r_shift) = (w >> (IBP_WEIGHT_SIZE_LOG2 + 1), h >> (IBP_WEIGHT_SIZE_LOG2 + 1));
    Predicted::new(site, |r, c| {
        let (i, j) = (r >> r_shift, c >> c_shift);
        let s = if steep { weights[i][j] } else { weights[j][i] };
        let sum = pred.at(r, c) * s + other.at(r, c) * (IBP_WEIGHT_MAX - s);
        round2(sum, IBP_WEIGHT_SHIFT)
    })
}

fn ibp_weights(angle: i32) -> [[i32; 16]; 16] {
    let dy = i32::from(DR_INTRA_DERIVATIVE[(90 - angle.max(39)) as usize]);
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let y = dy * (c as i32 + 1);
            let (shift, factor) = resolve_divisor((((r as i32 + 1) << 6) + y) as u32);
            round2(y * factor, shift - 7)
        })
    })
}

/// The single directional prediction process, section 7.13.2.8.
fn single_directional(
    site: &Site,
    edges: &mut Edges,
    angle: i32,
    line: usize,
    luma: bool,
) -> Predicted {
    let Edges { above, left } = edges;
    let (w, h) = (site.w as isize, site.h as isize);
    let line = line as isize;
    let max_base = w + h - 1 + 2 * line;
    if luma {
        // Extend the edges for the four tap filter.
        let between = (91..180).contains(&angle);
        for (edge, n) in [(&mut *left, h), (&mut *above, w)] {
            let last = if between { n - 1 } else { max_base };
            edge[last + 1] = edge[last];
            edge[last + 2] = edge[last];
            edge[-(1 + line) - 1] = edge[-(1 + line)];
        }
    }
    let (above, left) = (&*above, &*left);
    let max = site.max();
    // The sample at a position with 6 fractional bits.
    let interpolate = |edge: &Edge, idx: isize, offset: isize| {
        let base = (idx >> 6) + offset;
        let shift = (idx >> 1) & 0x1f;
        if luma {
            let taps = &DR_INTERP_FILTER[shift as usize];
            let sum = (0..4).map(|t| taps[t as usize] * edge[base + t - 1]).sum();
            round2(sum, 7).clamp(0, max)
        } else {
            round2(edge[base] * (32 - shift as i32) + edge[base + 1] * shift as i32, 5)
        }
    };
    let slope = |angle: i32| DR_INTRA_DERIVATIVE[angle as usize] as isize;
    let one_edge = |edge: &Edge, idx: isize, offset: isize| {
        if (idx >> 6) + offset < max_base + isize::from(luma) {
            interpolate(edge, idx, offset)
        } else {
            edge[max_base]
        }
    };
    match angle {
        90 => Predicted::new(site, |_, j| above[j as isize]),
        180 => Predicted::new(site, |i, _| left[i as isize]),
        ..90 => {
            let dx = slope(angle);
            Predicted::new(site, |i, j| one_edge(above, (i as isize + 1 + line) * dx, j as isize))
        }
        181.. => {
            let dy = slope(270 - angle);
            Predicted::new(site, |i, j| one_edge(left, (j as isize + 1 + line) * dy, i as isize))
        }
        _ => {
            let (dx, dy) = (slope(180 - angle), slope(angle - 90));
            Predicted::new(site, |i, j| {
                let (i, j) = (i as isize, j as isize);
                let idx = (j << 6) - (i + 1 + line) * dx;
                if idx >> 6 >= -(1 + line) {
                    interpolate(above, idx, 0)
                } else {
                    interpolate(left, (i << 6) - (j + 1 + line) * dy, 0)
                }
            })
        }
    }
}

/// The intra edge filter strength selection process, section 7.13.2.17.
fn edge_filter_strength(size: usize, smooth: bool, angle: i32) -> usize {
    // The smallest angles for strengths 1, 2 and 3.
    const NEVER: i32 = i32::MAX;
    let limits = match (smooth, size) {
        (false, ..=8) => [56, NEVER, NEVER],
        (false, ..=16) => [40, NEVER, NEVER],
        (false, ..=24) => [8, 16, 32],
        (false, ..=32) => [0, 4, 32],
        (true, ..=8) => [40, 64, NEVER],
        (true, ..=16) => [20, 48, NEVER],
        (true, ..=24) => [4, 4, 4],
        _ => [0, 0, 0],
    };
    limits.iter().filter(|&&limit| angle >= limit).count()
}

/// The intra edge filter process, section 7.13.2.18.
fn filter_edge(edge: &mut Edge, count: usize, strength: usize) {
    const KERNEL: [[i32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let Some(kernel) = strength.checked_sub(1).map(|i| KERNEL[i]) else { return };
    let source = edge.clone();
    let last = count as isize - 1;
    for i in 1..=last {
        let tap = |j: isize| kernel[j as usize] * source[(i - 2 + j).clamp(0, last) - 1];
        edge[i - 1] = ((0..5).map(tap).sum::<i32>() + 8) >> 4;
    }
}
