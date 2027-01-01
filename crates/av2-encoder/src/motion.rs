//! Motion vectors: the reference frame between its samples, and the search in it. All vectors
//! are rows and columns in units of 1/8 sample.
use crate::SUPERBLOCK;
use crate::transform::satd_between;
use av2_bitstream::ref_frame::TIP;
use av2_bitstream::{Motion, WarpParams};
use av2_dsp::inter::SUBPEL_FILTERS;
use av2_dsp::plane::Plane;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::OnceLock;

pub type Mv = [i32; 2];

/// Where a block comes from: one reference, or the average of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vectors {
    /// Indices in the list of the frame. The second is -1 if there is only one, or else more than
    /// the first.
    pub refs: [i8; 2],
    pub mvs: [Mv; 2],
    /// Replaces the vector of a single reference
    pub warp: Option<WarpParams>,
}

impl Vectors {
    pub fn single(reference: usize, mv: Mv) -> Self {
        Self { refs: [reference as i8, -1], mvs: [mv, [0; 2]], warp: None }
    }

    /// The references with their vectors
    pub fn iter(&self) -> impl Iterator<Item = (usize, Mv)> {
        self.refs.into_iter().zip(self.mvs).filter(|(r, _)| *r >= 0).map(|(r, mv)| (r as usize, mv))
    }
}

/// The ways to code vectors, and those that take few bits instead of them. `find` returns the
/// candidates for references. Each choice has what it takes in bits. New vectors are multiples of
/// `step`.
pub fn options(
    wanted: &Vectors,
    step: i32,
    find: impl Fn([i8; 2]) -> Vec<[Mv; 2]>,
) -> Vec<(Motion, Vectors, f32)> {
    let refs = wanted.refs;
    let mut options: Vec<(Motion, Vectors, f32)> = Vec::new();
    // Nothing is better than fewer bits for the same prediction.
    let mut add = |candidates: [usize; 2], predicted: [Mv; 2], is_new: [bool; 2]| {
        let mut motion = Motion { refs, candidates, differences: [None; 2], warp: None };
        let mut vectors = Vectors { refs, mvs: predicted, warp: None };
        let mut bits = NEAR_BITS[candidates[0]];
        if refs[1] >= 0 {
            bits += NEAR_BITS[candidates[1]];
        }
        for list in (0..2).filter(|&list| is_new[list]) {
            let difference =
                [0, 1].map(|c| (wanted.mvs[list][c] - predicted[list][c]) / step * step);
            motion.differences[list] = Some(difference);
            vectors.mvs[list] = [0, 1].map(|c| predicted[list][c] + difference[c]);
            bits += NEW_BITS + self::bits(difference, step) - NEAR_BITS[0];
        }
        match options.iter_mut().find(|(_, known, _)| *known == vectors) {
            Some(known) if known.2 <= bits => {}
            Some(known) => *known = (motion, vectors, bits),
            None => options.push((motion, vectors, bits)),
        }
    };
    if refs[1] < 0 {
        for (i, predicted) in find(refs).into_iter().enumerate() {
            add([i, 0], predicted, [false; 2]);
            add([i, 0], predicted, [true, false]);
        }
    } else {
        for (i, predicted) in find(refs).into_iter().enumerate() {
            add([i, 0], predicted, [true, false]);
            add([i, 0], predicted, [true; 2]);
        }
        let [first, second] = refs.map(|reference| find([reference, -1]));
        for (i, a) in first.iter().enumerate() {
            for (j, b) in second.iter().enumerate() {
                add([i, j], [a[0], b[0]], [false; 2]);
                add([i, j], [a[0], b[0]], [false, true]);
            }
        }
    }
    // Of the new vectors, only the one that takes the fewest bits
    let is_wanted = |vectors: &Vectors| vectors == wanted;
    if options.iter().any(|(_, vectors, _)| is_wanted(vectors)) {
        options.retain(|(motion, vectors, _)| {
            is_wanted(vectors) || refs[1] >= 0 || motion.differences == [None; 2]
        });
    }
    options
}

/// The positions next to one: those that share a side with it come first.
const AROUND: [[i32; 2]; 8] =
    [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]];

/// How many bits it takes to take over a warp
pub const WARP_BITS: [f32; 4] = [3.5, 4.5, 5.5, 6.0];

/// How many bits it takes to say that a block has a new warp and a new vector
pub const NEW_WARP_BITS: f32 = 3.5;

/// How many positions of a vector are between two samples
const PHASES: usize = 8;
/// Blocks can start this far outside of the picture.
const MARGIN: i32 = 8;
/// How many samples around the picture are stored
const BORDER: usize = 80;
/// Size of the blocks of the picture with a quarter of the width and height, and how far they
/// are moved
const COARSE_BLOCK: usize = SUPERBLOCK / 4;
const COARSE_RADIUS: i32 = 16;
/// The same for every second position
const WIDE_RADIUS: i32 = 48;

/// Samples with a border of copies
struct Extended {
    stride: usize,
    data: Vec<u16>,
}

impl Extended {
    fn new((width, height): (usize, usize)) -> Self {
        let stride = width + 2 * BORDER;
        Self { stride, data: vec![0; stride * (height + 2 * BORDER)] }
    }

    fn index(&self, x: i32, y: i32) -> usize {
        let at = |v: i32| (v + BORDER as i32) as usize;
        at(y) * self.stride + at(x)
    }
}

fn sad(a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (w, h): (usize, usize)) -> u32 {
    let rows = a.chunks(a_stride).zip(b.chunks(b_stride)).take(h);
    rows.map(|(a, b)| {
        a[..w].iter().zip(&b[..w]).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>()
    })
    .sum()
}

/// The filter for a fraction in units of 1/8
fn filter(phase: usize) -> [i32; 8] {
    SUBPEL_FILTERS[0][16 / PHASES * phase].map(i32::from)
}

/// Regular filters do not use the first and the last of eight samples.
const USED_TAPS: std::ops::Range<usize> = 1..7;

/// How many samples are filtered at the same time. Widths are multiples of this.
const LANES: usize = 8;

/// Filters a row, which has seven samples more than the result. The result has four fractional bits.
fn filter_row(samples: &[u16], taps: &[i32; 8], out: &mut [i16]) {
    for (x, out) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
        let samples: &[u16; LANES + 7] = samples[x * LANES..].first_chunk().expect("seven more");
        let mut sums = [4i32; LANES];
        for t in USED_TAPS {
            let tap = taps[t];
            for i in 0..LANES {
                sums[i] += tap * i32::from(samples[t + i]);
            }
        }
        *out = sums.map(|sum| (sum >> 3) as i16);
    }
}

/// Filters the columns of eight filtered rows.
fn filter_columns(rows: [&[i16]; 8], taps: &[i32; 8], max: i32, out: &mut [u16]) {
    let rows = rows.map(|row| row.as_chunks::<LANES>().0);
    for (x, out) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
        let mut sums = [1i32 << 10; LANES];
        for t in USED_TAPS {
            let (row, tap) = (&rows[t][x], taps[t]);
            for i in 0..LANES {
                sums[i] += tap * i32::from(row[i]);
            }
        }
        *out = sums.map(|sum| (sum >> 11).clamp(0, max) as u16);
    }
}

/// Space for a block that is predicted, and for its rows before the columns are filtered
#[derive(Clone, Default)]
pub struct Scratch {
    rows: Vec<i16>,
    samples: Vec<u16>,
    /// The samples around a block that are not all stored
    area: Vec<u16>,
}

/// A luma plane at all positions that motion vectors can have.
pub struct Reference {
    size: (usize, usize),
    /// The largest sample
    max: i32,
    /// The samples themselves
    whole: Extended,
    small: OnceLock<Vec<u16>>,
    /// The rows between the samples of each, before the columns are filtered, by the fraction of the
    /// column in units of 1/8
    rows: [OnceLock<Vec<i16>>; PHASES],
    /// All predictions by the fraction of the row and of the column, as far as they were needed, or
    /// nothing if each block is predicted on its own
    phases: Vec<OnceLock<Extended>>,
}

impl Reference {
    /// Block inter prediction of section 7.13.3.18 for every position. Blocks with more than
    /// four rows and columns all have the same filters.
    pub fn new(plane: &Plane, bit_depth: u32) -> Self {
        let phases = (0..PHASES * PHASES).map(|_| OnceLock::new()).collect();
        Self { phases, ..Self::of_few_blocks(plane, bit_depth) }
    }

    /// The same with much less memory. This is better if each area is only predicted a few times.
    pub fn of_few_blocks(plane: &Plane, bit_depth: u32) -> Self {
        let size = (plane.width, plane.height);
        let mut whole = Extended::new(size);
        let last = plane.height - 1;
        for (y, out) in whole.data.chunks_exact_mut(whole.stride).enumerate() {
            let row = &plane.row(y.saturating_sub(BORDER).min(last))[..plane.width];
            out[..BORDER].fill(row[0]);
            out[BORDER..][..plane.width].copy_from_slice(row);
            out[BORDER + plane.width..].fill(row[plane.width - 1]);
        }
        let max = (1 << bit_depth) - 1;
        let (small, rows) = Default::default();
        Self { size, max, whole, small, rows, phases: Vec::new() }
    }

    /// A quarter of the size, with a border
    fn small(&self) -> &[u16] {
        self.small.get_or_init(|| {
            let size = (small_stride(self.size.0), self.size.1 / 4 + 2 * SMALL_BORDER);
            smaller(&self.whole.data, self.whole.stride, size)
        })
    }

    fn rows(&self, phase: usize) -> &[i16] {
        self.rows[phase].get_or_init(|| {
            let (taps, stride) = (filter(phase), self.whole.stride);
            let mut rows = vec![0; stride * self.size.1];
            let mut line = vec![0; stride + 7];
            let samples = self.whole.data.chunks_exact(stride).skip(BORDER);
            for (row, out) in samples.zip(rows.chunks_exact_mut(stride)) {
                line[..3].fill(row[0]);
                line[3..][..stride].copy_from_slice(row);
                line[stride + 3..].fill(row[stride - 1]);
                filter_row(&line, &taps, out);
            }
            rows
        })
    }

    fn interpolate(&self, phase: usize) -> Extended {
        let (taps, rows) = (filter(phase / PHASES), self.rows(phase % PHASES));
        let mut result = Extended::new(self.size);
        let stride = result.stride;
        let last = self.size.1 as i32 - 1;
        let row = |y: i32| &rows[y.clamp(0, last) as usize * stride..][..stride];
        for (y, out) in result.data.chunks_exact_mut(stride).enumerate() {
            let first = y as i32 - BORDER as i32 - 3;
            filter_columns(std::array::from_fn(|t| row(first + t as i32)), &taps, self.max, out);
        }
        result
    }

    /// The prediction of a luma block that starts at (`x`, `y`), and its stride. It may be in
    /// `scratch`.
    pub fn block<'b>(
        &'b self,
        (x, y): (usize, usize),
        mv: Mv,
        (w, h): (usize, usize),
        scratch: &'b mut Scratch,
    ) -> (&'b [u16], usize) {
        let phase = (PHASES as i32 * (mv[0] & 7) + (mv[1] & 7)) as usize;
        let (left, top) = (x as i32 + (mv[1] >> 3), y as i32 + (mv[0] >> 3));
        let Scratch { rows, samples, area } = scratch;
        // The filters read three samples before the block and four after it.
        let is_stored = |at: i32, size: usize, end: usize| {
            let border = BORDER as i32;
            at - 3 >= -border && at + size as i32 + 4 <= end as i32 + border
        };
        let is_stored = is_stored(left, w, self.size.0) && is_stored(top, h, self.size.1);
        let (whole, start, stride) = if is_stored {
            let (start, stride) = (self.whole.index(left, top), self.whole.stride);
            if let Some(plane) = self.phases.get(phase).filter(|_| phase != 0) {
                return (&plane.get_or_init(|| self.interpolate(phase)).data[start..], stride);
            }
            (&self.whole.data, start, stride)
        } else {
            // Candidates can point farther away, where the samples at the edge go on.
            let inside = |at: i32, end: usize| at.clamp(0, end as i32 - 1);
            area.clear();
            for y in top - 3..top + h as i32 + 4 {
                let row = &self.whole.data[self.whole.index(0, inside(y, self.size.1))..];
                let columns = left - 3..left + w as i32 + 4;
                area.extend(columns.map(|x| row[inside(x, self.size.0) as usize]));
            }
            (&*area, 3 * (w + 7) + 3, w + 7)
        };
        if phase == 0 {
            return (&whole[start..], stride);
        }
        rows.resize((h + 7) * w, 0);
        let taps = filter(phase % PHASES);
        for (y, out) in rows.chunks_exact_mut(w).enumerate() {
            filter_row(&whole[start + y * stride - 3 * stride - 3..], &taps, out);
        }
        let taps = filter(phase / PHASES);
        samples.resize(w * h, 0);
        for (y, out) in samples.chunks_exact_mut(w).enumerate() {
            let rows = std::array::from_fn(|t| &rows[(y + t) * w..][..w]);
            filter_columns(rows, &taps, self.max, out);
        }
        (samples, w)
    }

    /// The nearest vector that does not leave the stored samples.
    fn limited(&self, (x, y): (usize, usize), (w, h): (usize, usize), mv: Mv) -> Mv {
        let limit = |v: i32, at: usize, size: usize, end: usize| {
            let (at, size, end) = (at as i32, size as i32, end as i32);
            v.clamp((-size - MARGIN - at) * 8, (end + MARGIN - at) * 8)
        };
        [limit(mv[0], y, h, self.size.1), limit(mv[1], x, w, self.size.0)]
    }
}

/// How many bits it takes to say that a vector is new, or which candidate it is
pub const NEW_BITS: f32 = 2.1;
pub const NEAR_BITS: [f32; 6] = [1.4, 2.4, 3.4, 4.4, 5.4, 6.0];

/// About how many bits it takes to say which references a block has. This depends on those of the
/// blocks around.
pub struct ReferenceBits {
    /// To have one reference or two
    compound: [f32; 2],
    /// Not to have a reference, and to have it
    flags: Vec<[f32; 2]>,
    /// Not to have the interpolation between references, and to have it
    tip: [f32; 2],
}

impl ReferenceBits {
    /// `near` are the references of the blocks at the lower left and the upper right. `count` is
    /// that of the frame.
    pub fn new(near: [[i8; 2]; 2], count: usize, reference_select: bool, has_tip: bool) -> Self {
        let uses = |r: usize| near.iter().flatten().filter(|&&near| near == r as i8).count();
        let flag = |r: usize| match uses(r).cmp(&(r + 1..count).map(uses).sum()) {
            Ordering::Less => [0.5, 1.8],
            Ordering::Equal => [1.0, 1.0],
            Ordering::Greater => [1.8, 0.5],
        };
        let compound = match near.iter().filter(|refs| refs[1] >= 0).count() {
            _ if !reference_select => [0.0; 2],
            0 => [0.3, 2.4],
            1 => [0.8, 1.2],
            _ => [1.6, 0.6],
        };
        let tip = match near.iter().filter(|refs| refs[0] == TIP).count() {
            _ if !has_tip => [0.0; 2],
            0 => [0.3, 2.4],
            1 => [0.8, 1.2],
            _ => [1.6, 0.6],
        };
        Self { compound, flags: (0..count - 1).map(flag).collect(), tip }
    }

    /// For a block with one reference
    pub fn single(&self, reference: usize) -> f32 {
        let before: f32 = self.flags.iter().take(reference).map(|flag| flag[0]).sum();
        self.tip[0]
            + self.compound[0]
            + before
            + self.flags.get(reference).map_or(0.0, |flag| flag[1])
    }

    /// For a block that is an interpolation
    pub fn tip(&self) -> f32 {
        self.tip[1]
    }

    /// For a block with two references
    pub fn pair(&self, [first, second]: [usize; 2]) -> f32 {
        let bits = |(r, flag): (usize, &[f32; 2])| flag[usize::from(r == first || r == second)];
        self.tip[0]
            + self.compound[1]
            + self.flags.iter().enumerate().take(second + 1).map(bits).sum::<f32>()
    }
}

/// About how many bits a difference of motion vectors takes, if all are multiples of `step`.
pub fn bits(difference: Mv, step: i32) -> f32 {
    match difference.map(|v| (v / step).abs()).iter().sum::<i32>() {
        0 => 1.0,
        sum => 4.0 + 2.5 * (sum as f32).log2(),
    }
}

/// What the search of a frame knows before it looks at blocks.
pub struct Search<'a> {
    pub reference: &'a Reference,
    source: &'a Plane,
    /// Good vectors for each superblock
    starts: Vec<[Mv; 2]>,
    columns: usize,
    /// How many absolute differences a bit is worth
    pub lambda: f32,
    /// The vectors that it finds are multiples of this.
    pub step: i32,
}

impl<'a> Search<'a> {
    /// Without the vectors to begin with if a device finds them
    pub fn new(
        reference: &'a Reference,
        source: &'a Plane,
        lambda: f32,
        step: i32,
        has_device: bool,
    ) -> Self {
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        if has_device {
            // The caller can have a pass, so this must not use rayon.
            return Self { reference, source, starts: Vec::new(), columns, lambda, step };
        }
        let near = (0..columns * rows).into_par_iter().map(|i| {
            let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
            near(reference, source, at)
        });
        let starts = near.zip(far(reference, source)).map(|(near, far)| [near, far]).collect();
        Self { reference, source, starts, columns, lambda, step }
    }

    /// The vectors to begin with in a superblock
    pub fn starts(&self, (x, y): (usize, usize)) -> [Mv; 2] {
        self.starts[y / SUPERBLOCK * self.columns + x / SUPERBLOCK]
    }

    /// Finds a vector near one of `starts` for a block, and its cost. The first of them is what the difference
    /// will be coded to.
    pub fn block(&self, at: (usize, usize), size: (usize, usize), starts: &[Mv]) -> (f32, Mv) {
        let source = &self.source.data[at.1 * self.source.stride + at.0..];
        let predicted = starts[0];
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (reference, stride) = self.reference.block(at, mv, size, &mut scratch);
            let difference = [mv[0] - predicted[0], mv[1] - predicted[1]];
            sad(source, self.source.stride, reference, stride, size) as f32
                + self.lambda * bits(difference, self.step)
        };
        let mut best = (f32::INFINITY, [0; 2]);
        let mut consider = |best: &mut (f32, Mv), mv: Mv| {
            let mv = self.reference.limited(at, size, mv);
            if mv != best.1 || best.0.is_infinite() {
                let cost = cost(mv);
                if cost < best.0 {
                    *best = (cost, mv);
                    return true;
                }
            }
            false
        };
        for &start in starts {
            consider(&mut best, start);
        }
        consider(&mut best, [0; 2]);
        for (step, rounds) in [(16, 4), (8, 8), (4, 2), (2, 2)] {
            for _ in 0..rounds {
                let [row, col] = best.1;
                let mut found = false;
                for [y, x] in [[0, -1], [0, 1], [-1, 0], [1, 0]] {
                    found |= consider(&mut best, [row + y * step, col + x * step]);
                }
                if step < 8 {
                    for [y, x] in [[-1, -1], [-1, 1], [1, -1], [1, 1]] {
                        found |= consider(&mut best, [row + y * step, col + x * step]);
                    }
                }
                if !found {
                    break;
                }
            }
        }
        self.refined(at, size, starts, best.1)
    }

    /// Finds the best vector near `best` and `starts`, with the cost of transformed differences.
    fn refined(
        &self,
        at: (usize, usize),
        size: (usize, usize),
        starts: &[Mv],
        best: Mv,
    ) -> (f32, Mv) {
        let source = &self.source.data[at.1 * self.source.stride + at.0..];
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (reference, stride) = self.reference.block(at, mv, size, &mut scratch);
            let difference = [0, 1].map(|c| mv[c] - starts[0][c]);
            satd_between((source, self.source.stride), (reference, stride), size)
                + self.lambda * bits(difference, self.step)
        };
        let mut known: Vec<Mv> = Vec::new();
        let mut best = (f32::INFINITY, best);
        let mut consider = |best: &mut (f32, Mv), mv: Mv| {
            let mv = self.reference.limited(at, size, mv);
            if known.contains(&mv) {
                return false;
            }
            known.push(mv);
            let cost = cost(mv);
            let is_better = cost < best.0;
            if is_better {
                *best = (cost, mv);
            }
            is_better
        };
        for start in [best.1].into_iter().chain(starts.iter().copied()) {
            consider(&mut best, start);
        }
        for step in [4, 2, 1].into_iter().filter(|&step| step >= self.step) {
            for _ in 0..2 {
                let [row, col] = best.1;
                let around = AROUND.map(|[y, x]| [row + y * step, col + x * step]);
                let found = around.map(|mv| consider(&mut best, mv));
                if found == [false; 8] {
                    break;
                }
            }
        }
        best
    }
}

impl Search<'_> {
    /// Improves a vector of a block that is the average of two predictions. `other` is the other
    /// one, and `candidates` are what the difference can be coded to.
    pub fn with_other(
        &self,
        at: (usize, usize),
        (w, h): (usize, usize),
        other: &[u16],
        candidates: &[Mv],
        start: Mv,
    ) -> Mv {
        let source =
            self.source.data[at.1 * self.source.stride + at.0..].chunks(self.source.stride);
        // The error is half of the difference to this.
        let target = source.zip(other.chunks(w)).take(h);
        let target: Vec<i32> = target
            .flat_map(|(source, other)| {
                source[..w].iter().zip(other).map(|(&s, &o)| 2 * i32::from(s) - i32::from(o))
            })
            .collect();
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (samples, stride) = self.reference.block(at, mv, (w, h), &mut scratch);
            let rows = target.chunks(w).zip(samples.chunks(stride));
            let row = |(a, b): (&[i32], &[u16])| {
                a.iter().zip(b).map(|(a, &b)| (a - i32::from(b)).unsigned_abs()).sum::<u32>()
            };
            let bits = |candidate: &Mv| bits([0, 1].map(|c| mv[c] - candidate[c]), self.step);
            let bits = candidates.iter().map(bits).fold(f32::INFINITY, f32::min);
            0.5 * rows.map(row).sum::<u32>() as f32 + self.lambda * bits
        };
        let mut best = (cost(start), start);
        for step in [8, 4, 2, 1].into_iter().filter(|&step| step >= self.step) {
            for _ in 0..2 {
                let [row, col] = best.1;
                let before = best.0;
                for [y, x] in AROUND {
                    let mv = [row + y * step, col + x * step];
                    let mv = self.reference.limited(at, (w, h), mv);
                    let cost = cost(mv);
                    if cost < best.0 {
                        best = (cost, mv);
                    }
                }
                if best.0 == before {
                    break;
                }
            }
        }
        best.1
    }
}

/// The best vector of a superblock among those of an even number of samples up to [`RADIUS`].
fn near(reference: &Reference, source: &Plane, at: (usize, usize)) -> Mv {
    let block = &source.data[at.1 * source.stride + at.0..];
    let radius = 16;
    let mut best = (u32::MAX, [0; 2]);
    for row in (-radius..=radius).step_by(2) {
        for col in (-radius..=radius).step_by(2) {
            let mv = [row * 8, col * 8];
            let samples = &reference.whole.data
                [reference.whole.index(at.0 as i32 + col, at.1 as i32 + row)..];
            let stride = reference.whole.stride;
            // Every second row is enough.
            let size = (SUPERBLOCK, SUPERBLOCK / 2);
            let sad = sad(block, 2 * source.stride, samples, 2 * stride, size);
            if sad < best.0 {
                best = (sad, mv);
            }
        }
    }
    best.1
}

/// The averages of squares of 4x4 samples
fn smaller(data: &[u16], stride: usize, (width, height): (usize, usize)) -> Vec<u16> {
    let mut small = Vec::with_capacity(width * height);
    for rows in data.chunks(4 * stride).take(height) {
        let rows: [&[u16]; 4] = std::array::from_fn(|i| &rows[i * stride..][..4 * width]);
        let rows = rows.map(|row| row.as_chunks::<4>().0);
        small.extend((0..width).map(|x| {
            let sum = |row: &[[u16; 4]]| row[x].iter().map(|&v| u32::from(v)).sum::<u32>();
            (rows.into_iter().map(sum).sum::<u32>() >> 4) as u16
        }));
    }
    small
}

const SMALL_BORDER: usize = BORDER / 4;

fn small_stride(width: usize) -> usize {
    width / 4 + 2 * SMALL_BORDER
}

fn small_source(source: &Plane) -> Vec<u16> {
    smaller(&source.data, source.stride, (source.width / 4, source.height / 4))
}

/// The best vector of each superblock in a wider area, from smaller pictures.
fn far(reference: &Reference, source: &Plane) -> Vec<Mv> {
    let (width, height) = (source.width / 4, source.height / 4);
    let (source, stride) = (small_source(source), small_stride(source.width));
    let reference = reference.small();
    let (columns, rows) = (width / COARSE_BLOCK, height / COARSE_BLOCK);
    (0..columns * rows)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % columns * COARSE_BLOCK, i / columns * COARSE_BLOCK);
            let block = &source[y * width + x..];
            let mut best = (u32::MAX, [0; 2]);
            let mut consider = |row: i32, col: i32| {
                let at = |at: usize, v: i32| (at + SMALL_BORDER).wrapping_add_signed(v as isize);
                let samples = &reference[at(y, row) * stride + at(x, col)..];
                let size = (COARSE_BLOCK, COARSE_BLOCK);
                // Small movements are better if nothing else differs.
                let sad =
                    16 * sad(block, width, samples, stride, size) + (row.abs() + col.abs()) as u32;
                if sad < best.0 {
                    best = (sad, [row * 32, col * 32]);
                }
            };
            for row in -COARSE_RADIUS..=COARSE_RADIUS {
                for col in -COARSE_RADIUS..=COARSE_RADIUS {
                    consider(row, col);
                }
            }
            let is_inside = |at: usize, v: i32, size: usize| {
                let (at, border) = (at as i32 + v, SMALL_BORDER as i32);
                at >= -border && at + COARSE_BLOCK as i32 <= size as i32 + border
            };
            for row in (-WIDE_RADIUS..=WIDE_RADIUS).step_by(2) {
                for col in (-WIDE_RADIUS..=WIDE_RADIUS).step_by(2) {
                    let is_new = row.abs().max(col.abs()) > COARSE_RADIUS;
                    if is_new && is_inside(y, row, height) && is_inside(x, col, width) {
                        consider(row, col);
                    }
                }
            }
            best.1
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::inter::{Bounds, Position, Precision, translate};
    use av2_gpu::{PlanArea, PlanInput, PlanNumbers, PlanPass, Wanted};

    fn noise(width: usize, height: usize) -> Plane {
        let mut plane = Plane::new(width, height);
        let mut state = 1u32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                plane.block_mut(x, y)[0] = (state >> 24) as u16;
            }
        }
        plane
    }

    #[test]
    fn has_the_predictions_of_the_decoder() {
        let plane = noise(128, 64);
        let references = [Reference::new(&plane, 8), Reference::of_few_blocks(&plane, 8)];
        let near = [((0, 0), [0, 0]), ((64, 32), [-30, 14]), ((112, 48), [70, 190])];
        // At the end of what is stored on each side, and far outside
        let far = [
            [0, -76],
            [0, -80],
            [0, -77],
            [0, 188],
            [0, 192],
            [-76, 0],
            [-80, 0],
            [124, 0],
            [125, 0],
            [128, 0],
            [-300, -400],
            [500, 600],
        ];
        for (at, mv) in near.into_iter().chain(far.map(|mv| ((0, 0), mv.map(|v| v * 8)))) {
            for fraction in 0..64 {
                let mv = [mv[0] + fraction / 8, mv[1] + fraction % 8];
                let position = Position::new(at, mv.map(|v| 2 * v), [1 << 14; 2]);
                let bounds = Bounds::of(&plane);
                let expected =
                    translate(&plane, &bounds, &position, (16, 16), 0, Precision::Single);
                for reference in &references {
                    let mut scratch = Scratch::default();
                    let (block, stride) = reference.block(at, mv, (16, 16), &mut scratch);
                    for (y, row) in expected.chunks(16).enumerate() {
                        for (x, value) in row.iter().enumerate() {
                            assert_eq!(i32::from(block[y * stride + x]), (*value).clamp(0, 255));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn finds_a_movement() {
        let source = noise(192, 128);
        // The reference has the samples 40 columns to the right and 24 rows up.
        let mut moved = Plane::new(192, 128);
        for y in 0..128usize {
            for x in 0..192usize {
                let from = (x.saturating_sub(40), (y + 24).min(127));
                moved.block_mut(x, y)[0] = source.at(from.0, from.1) as u16;
            }
        }
        let reference = Reference::new(&moved, 8);
        let search = Search::new(&reference, &source, 1.0, 2, false);
        let starts = search.starts((64, 64));
        assert_eq!(search.block((64, 64), (32, 32), &starts).1, [-24 * 8, 40 * 8]);
    }

    #[test]
    fn the_device_begins_with_the_same_vectors() {
        let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
        let mut pass = PlanPass::new(&context).unwrap();
        let mut moved = noise(192, 128);
        moved.data.rotate_left(6 + 4 * moved.stride);
        let mut far_away = noise(192, 128);
        far_away.data.rotate_left(40 + 24 * far_away.stride);
        let mut farther = noise(192, 128);
        farther.data.rotate_left(96 + 8 * farther.stride);
        let mut flat = noise(192, 128);
        flat.data.fill(90);
        let pictures = [noise(192, 128), moved, far_away, farther, flat];
        let area = PlanArea { at: (0, 0), size: (SUPERBLOCK, SUPERBLOCK), parent: 0 };
        let mut starts = Vec::new();
        let input = PlanInput {
            pictures: &pictures.each_ref().map(std::slice::from_ref),
            stored: &[],
            decoded: None,
            tip: None,
            bit_depth: 8,
            areas: &[area],
            numbers: &PlanNumbers::default(),
            step: 1,
            wanted: Wanted::Vectors,
            parts: &[0..3, 3..6],
        };
        pass.run(&input, |_, output| starts.extend(output.starts)).unwrap();
        let references = pictures[1..].iter().map(|plane| Reference::of_few_blocks(plane, 8));
        for (i, reference) in references.enumerate() {
            let search = Search::new(&reference, &pictures[0], 1.0, 1, false);
            let found: Vec<[Mv; 2]> = starts.iter().skip(i).step_by(4).copied().collect();
            assert_eq!(found, search.starts, "reference {i}");
        }
        assert_eq!(context.validation_errors(), 0);
    }
}
