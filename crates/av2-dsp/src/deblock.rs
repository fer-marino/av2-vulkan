//! Sample processes of the deblocking filter, sections 7.17.3 to 7.17.7.
use crate::math::round2;
use crate::tables::deblock::*;

/// Length of the edge that is filtered as one piece.
const EDGE: usize = 4;

/// One piece of an edge between a previous (P) and a current (Q) block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    /// Index of the first sample of the current block.
    pub start: usize,
    /// Distance between samples across and along the edge.
    pub across: usize,
    pub along: usize,
    /// maxWidthNeg and maxWidthPos: samples that can change on each side.
    pub max_width_p: usize,
    pub max_width_q: usize,
    pub q_threshold: i32,
    pub side_threshold: i32,
    pub lossless_p: bool,
    pub lossless_q: bool,
}

/// The adaptive filter strength process after the choice of the level: returns
/// qThr and side.
pub fn thresholds(level: i32, quantizer: i32, bit_depth: u32) -> (i32, i32) {
    let q = round2(quantizer, 3) >> 6;
    let index = (level - 24 * (bit_depth as i32 - 8)).clamp(0, SIDE_THRESHOLDS.len() as i32 - 1);
    let side = i32::from(SIDE_THRESHOLDS[index as usize]) + (1 << (12 - bit_depth));
    (q, side.max(0) >> (13 - bit_depth))
}

/// The filter maximum width process: `(maxWidthNeg, maxWidthPos)`.
pub fn max_widths(filter_size: usize, chroma: bool, superblock_edge: bool) -> (usize, usize) {
    let q = match (filter_size, chroma) {
        (..=4, _) => 1,
        (8, _) => 3,
        (_, true) => 4,
        (16, _) => 6,
        _ => 8,
    };
    let limit = if chroma { 2 } else { 6 };
    (if superblock_edge { q.min(limit) } else { q }, q)
}

/// Filters one piece of an edge in place.
pub fn filter(samples: &mut [u16], edge: &Edge, bit_depth: u32) {
    let width = choose_width(samples, edge);
    if width == 0 {
        return;
    }
    let max = (1 << bit_depth) - 1;
    let (width_p, width_q) = (width.min(edge.max_width_p), width.min(edge.max_width_q));
    let width = width_p.max(width_q);
    for i in 0..EDGE {
        let q = edge.start + i * edge.along;
        let at = |i: usize| i32::from(samples[i]);
        let (p0, p1) = (at(q - edge.across), at(q - 2 * edge.across));
        let limit = edge.q_threshold * i32::from(Q_THRESH_MULTS[width - 1]);
        let delta = 4 * (p1 - at(q + edge.across) + 3 * (at(q) - p0));
        let delta = delta.clamp(-limit, limit);
        // DF_SHIFT is 8.
        let step = |width: usize, i: usize| {
            round2(delta * i32::from(W_MULT[width - 1]) * (width - i) as i32, 3 + 8)
        };
        for i in 0..width_q {
            if !edge.lossless_q {
                let s = &mut samples[q + i * edge.across];
                *s = (i32::from(*s) - step(width_q, i)).clamp(0, max) as u16;
            }
        }
        for i in 0..width_p {
            if !edge.lossless_p {
                let s = &mut samples[q - (i + 1) * edge.across];
                *s = (i32::from(*s) + step(width_p, i)).clamp(0, max) as u16;
            }
        }
    }
}

/// The filter choice process, section 7.17.7.2.
fn choose_width(samples: &[u16], edge: &Edge) -> usize {
    let &Edge { max_width_p, max_width_q, q_threshold: q_thr, side_threshold: side, .. } = edge;
    if q_thr == 0 || side == 0 {
        return 0;
    }
    // Both ends of the edge are looked at; `i` counts across, from the first
    // sample of the current block.
    let ends = [edge.start, edge.start + (EDGE - 1) * edge.along];
    let average = |terms: [(isize, i32); 3]| {
        let [a, b] = ends.map(|start| {
            let term = |(i, weight): (isize, i32)| {
                let at = start.wrapping_add_signed(i * edge.across as isize);
                weight * i32::from(samples[at])
            };
            terms.map(term).iter().sum::<i32>().abs()
        });
        (a + b + 1) >> 1
    };
    let second = |i: isize| average([(i - 1, 1), (i, -2), (i + 1, 1)]);
    let outer = second(-2).max(second(1));
    if outer > side {
        return 0;
    }
    if max_width_q == 1 || outer > side >> 2 {
        return 1;
    }
    let inner = second(-1) + second(0);
    if inner > q_thr * 4 {
        return 1;
    }
    if outer > side >> 3 || inner > q_thr * 3 {
        return 2;
    }
    // How far the samples at a distance are from the slope next to the edge.
    let bend_p = |d: isize| average([(-1, 1 - d as i32), (-2, d as i32), (-d - 1, -1)]);
    let bend_q = |d: isize| average([(0, 1 - d as i32), (1, d as i32), (d, -1)]);
    let end = (side * 3) >> 4;
    if max_width_p > 2 && bend_p(3) > end || bend_q(3) > end {
        return 2;
    }
    if max_width_q == 3 {
        return 3;
    }
    let mut previous = 3;
    for width in (4..=max_width_q).step_by(2) {
        let end = (side * width as i32) >> 4;
        let distance = width.min(7);
        if inner << 4 > q_thr * i32::from(Q_FIRST[width - 4])
            || max_width_p >= distance && bend_p(distance as isize) > end
            || bend_q(distance as isize) > end
        {
            return previous;
        }
        previous = width;
    }
    max_width_q
}
