//! Finds out how much the pictures of a group depend on each area of the others.
use crate::motion::{Mv, Reference, Scratch, Search};
use crate::threads::PREPARING;
use crate::transform::satd;
use crate::{Error, Original, Passes, plan, schedule::Step};
use av2_dsp::plane::Plane;
use rayon::prelude::*;

/// Size of the blocks that are looked at
const BLOCK: usize = 16;
const AREA: usize = BLOCK * BLOCK;

/// The difference of a sample, in steps between levels, that is too small to be coded
const FLOOR: f32 = 0.01;

/// For how many groups the last picture of one counts at most
const LONGEST_CHAIN: f32 = 8.0;

/// Where a block comes from
#[derive(Clone)]
struct Origin {
    /// About how many bits it takes without other pictures
    intra: f32,
    /// The part of it that other pictures save
    known: f32,
    /// These pictures, and the vectors to them
    from: Vec<(usize, Mv)>,
}

/// How much more the squared errors of each picture count than those of one that no other picture
/// needs: the average of the logarithms to base 2 of all blocks. The first picture is the reference
/// before the group. `device` searches.
pub fn weights(
    pictures: &[&Original],
    steps: &[Step],
    bit_depth: u32,
    step: f32,
    visible: [usize; 2],
    device: Option<&Passes>,
) -> Result<Vec<f32>, Error> {
    let lambda = 0.3 * step;
    let floor = AREA as f32 * step * FLOOR;
    let (columns, rows) = (pictures[0][0].width / BLOCK, pictures[0][0].height / BLOCK);
    let is_reference =
        |offset: usize| offset == 0 || steps.iter().any(|s| s.offset == offset && s.is_reference);
    let references: Vec<Option<Reference>> = pictures
        .iter()
        .enumerate()
        .map(|(i, planes)| {
            (device.is_none() && is_reference(i))
                .then(|| Reference::of_few_blocks(&planes[0], bit_depth))
        })
        .collect();
    let origins = |(i, step): (usize, &Step)| {
        // The nearest pictures before and after this one that are coded earlier
        let coded = || steps[..i].iter().filter(|s| s.is_reference).map(|s| s.offset).chain([0]);
        let past = coded().filter(|&offset| offset < step.offset).max();
        let future = coded().filter(|&offset| offset > step.offset).min();
        let near: Vec<usize> = past.into_iter().chain(future).collect();
        let original = pictures[step.offset];
        let source = &original[0];
        if let Some(device) = device {
            let references: Vec<&Original> = near.iter().map(|&i| pictures[i]).collect();
            let (vectors, costs) =
                plan::needs(device, original, &references, bit_depth, (lambda, 2))?;
            let origin = |(i, costs): (usize, &[f32; 4])| {
                let from = near.iter().zip(&vectors).map(|(&picture, mvs)| (picture, mvs[i]));
                origin(&from.collect::<Vec<_>>(), *costs, floor)
            };
            return Ok(costs.iter().enumerate().map(origin).collect());
        }
        let searches = near.iter().filter_map(|&i| references[i].as_ref());
        let searches: Vec<Search> =
            searches.map(|reference| Search::new(reference, source, lambda, 2, false)).collect();
        let block = |i: usize| {
            let at = (i % columns * BLOCK, i / columns * BLOCK);
            let vector = |search: &Search| {
                let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
                search.block(at, (BLOCK, BLOCK), &starts).1
            };
            let mvs: Vec<Mv> = searches.iter().map(vector).collect();
            let from: Vec<(usize, Mv)> = near.iter().copied().zip(mvs.iter().copied()).collect();
            origin(&from, costs(source, &searches, &mvs, at), floor)
        };
        Ok((0..rows * columns).into_par_iter().map(block).collect())
    };
    let origins: Vec<Vec<Origin>> = PREPARING
        .run(|| steps.par_iter().enumerate().map(origins).collect::<Result<_, Error>>())?;

    // What the blocks save for others
    let mut saved = vec![vec![0.0f32; rows * columns]; pictures.len()];
    for (step, origins) in steps.iter().zip(&origins).rev() {
        for (i, origin) in origins.iter().enumerate() {
            let mut own = saved[step.offset][i];
            if step.level == 0 {
                // The next groups go on like this one.
                let chain = origin.known / (1.0 - origin.known).max(0.05);
                own += origin.intra * chain.min(LONGEST_CHAIN);
                saved[step.offset][i] = own;
            }
            let amount = (origin.intra + own) * origin.known / origin.from.len().max(1) as f32;
            let at = [i / columns * BLOCK, i % columns * BLOCK];
            for &(picture, mv) in &origin.from {
                let [y, x] = [0, 1].map(|c| at[c] as i32 + (mv[c] >> 3));
                let size = BLOCK as i32;
                for row in [y.div_euclid(size), y.div_euclid(size) + 1] {
                    for col in [x.div_euclid(size), x.div_euclid(size) + 1] {
                        let inside =
                            (0..rows as i32).contains(&row) && (0..columns as i32).contains(&col);
                        let overlap = (size - (y - row * size).abs()).max(0)
                            * (size - (x - col * size).abs()).max(0);
                        if inside {
                            saved[picture][row as usize * columns + col as usize] +=
                                amount * overlap as f32 / AREA as f32;
                        }
                    }
                }
            }
        }
    }

    let intra = |picture: usize, i: usize| match steps.iter().position(|s| s.offset == picture) {
        Some(step) => origins[step][i].intra,
        None => {
            let at = (i % columns * BLOCK, i / columns * BLOCK);
            intra_cost(&pictures[picture][0], at) + 1.0
        }
    };
    let weights = saved.iter().enumerate().map(|(picture, saved)| {
        let log = |(i, saved): (usize, &f32)| (1.0 + saved / intra(picture, i)).log2();
        // Nobody sees the blocks that only fill up the last superblocks.
        let [width, height] = visible.map(|size| size.div_ceil(BLOCK));
        let shown =
            saved.iter().enumerate().filter(|(i, _)| i % columns < width && i / columns < height);
        shown.map(log).sum::<f32>() / (width.min(columns) * height.min(rows)) as f32
    });
    Ok(weights.collect())
}

fn difference(source: &Plane, (x, y): (usize, usize), f: impl Fn(usize, usize) -> f32) -> f32 {
    let mut residual = Vec::with_capacity(AREA);
    for row in 0..BLOCK {
        let line = &source.row(y + row)[x..][..BLOCK];
        residual.extend(line.iter().enumerate().map(|(col, &v)| f32::from(v) - f(row, col)));
    }
    satd(&residual, BLOCK)
}

/// The least sum of transformed differences to simple intra predictions
fn intra_cost(source: &Plane, at @ (x, y): (usize, usize)) -> f32 {
    let value = |x: usize, y: usize| f32::from(source.row(y)[x]);
    let above: Option<[f32; BLOCK]> = (y > 0).then(|| std::array::from_fn(|i| value(x + i, y - 1)));
    let left: Option<[f32; BLOCK]> = (x > 0).then(|| std::array::from_fn(|i| value(x - 1, y + i)));
    let edges = above.iter().chain(&left).flatten();
    let count = edges.clone().count();
    let dc = if count > 0 { edges.sum::<f32>() / count as f32 } else { 128.0 };
    let mut best = difference(source, at, |_, _| dc);
    if let Some(above) = above {
        best = best.min(difference(source, at, |_, col| above[col]));
    }
    if let Some(left) = left {
        best = best.min(difference(source, at, |row, _| left[row]));
    }
    best
}

/// The transformed differences of a block to intra modes, to one or two references, and to their
/// average
fn costs(source: &Plane, searches: &[Search], mvs: &[Mv], at: (usize, usize)) -> [f32; 4] {
    let mut costs = [intra_cost(source, at), f32::MAX, f32::MAX, f32::MAX];
    let mut scratches = vec![Scratch::default(); searches.len()];
    let mut found = Vec::new();
    for ((search, &mv), scratch) in searches.iter().zip(mvs).zip(&mut scratches) {
        let (samples, stride) = search.reference.block(at, mv, (BLOCK, BLOCK), scratch);
        found.push((samples, stride));
        costs[found.len()] =
            difference(source, at, |row, col| f32::from(samples[row * stride + col]));
    }
    if let [(first, a_stride), (second, b_stride)] = found[..] {
        costs[3] = difference(source, at, |row, col| {
            let [a, b] = [first[row * a_stride + col], second[row * b_stride + col]];
            (f32::from(a) + f32::from(b)) / 2.0
        });
    }
    costs
}

/// Chooses between one or two pictures with their vectors by the costs from [`costs`].
fn origin(from: &[(usize, Mv)], [intra, first, second, both]: [f32; 4], floor: f32) -> Origin {
    let intra = intra + 1.0;
    let mut best = Origin { intra, known: 0.0, from: Vec::new() };
    let mut least = intra;
    let singles = from.chunks(1).zip([first, second]);
    for (from, cost) in singles.chain((from.len() == 2).then_some((from, both))) {
        let cost = (cost - floor).max(0.0);
        if cost < least {
            least = cost;
            best.from = from.to_vec();
        }
    }
    best.known = (1.0 - least / intra).max(0.0);
    best
}
