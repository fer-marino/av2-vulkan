//! Averages a picture with the same content in the pictures around it, without noise that these do
//! not share. References without noise are smaller, and give better predictions.
use crate::motion::{Mv, Reference, Search};
use crate::threads::PREPARING;
use crate::{Error, Passes, plan};
use av2_bitstream::UNSCALED;
use av2_dsp::inter::{self, Bounds, Position, Precision};
use av2_dsp::plane::Plane;
use rayon::prelude::*;

const BLOCK: usize = 16;

/// The weight of another picture where it differs only by noise. More than 1 makes up for the noise
/// that is estimated too low.
const SHARE: f32 = 1.5;

/// How many times the noise a difference has to exceed it to lower the weight to 1/e
const TOLERANCE: f32 = 3.0;

/// The share of the samples whose differences count as noise alone
const QUIET: f32 = 0.4;

/// Filters one of `pictures` with those up to `range` before and after it. `step` is the distance
/// between levels. `device` searches.
pub fn filter(
    pictures: &[&[Plane; 3]],
    index: usize,
    range: usize,
    bit_depth: u32,
    step: f32,
    device: Option<&Passes>,
) -> Result<[Plane; 3], Error> {
    let source = pictures[index];
    let columns = source[0].width / BLOCK;
    let blocks = columns * (source[0].height / BLOCK);
    let around = index.saturating_sub(range)..(index + range + 1).min(pictures.len());
    let mut others: Vec<usize> = around.filter(|&other| other != index).collect();
    others.sort_by_key(|other| other.abs_diff(index));
    let vector = |search: &Search, i: usize| {
        let at = (i % columns * BLOCK, i / columns * BLOCK);
        let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
        search.block(at, (BLOCK, BLOCK), &starts).1
    };
    let reference = |&other: &usize| Reference::of_few_blocks(&pictures[other][0], bit_depth);
    let references: Vec<Reference> = PREPARING.run(|| others.par_iter().map(reference).collect());
    let pass = device.map(|passes| &passes.motion);
    let search = |reference| Search::new(reference, &source[0], 0.3 * step, 1, pass);
    let searches: Vec<Search> = references.iter().map(search).collect::<Result<_, Error>>()?;
    let vectors: Vec<Vec<Mv>> = match device {
        Some(device) => {
            let pictures: Vec<&Plane> = others.iter().map(|&other| &pictures[other][0]).collect();
            plan::vectors(device, &source[0], &searches, &pictures, bit_depth)?
        }
        None => {
            let blocks = |search| (0..blocks).into_par_iter().map(move |i| vector(search, i));
            PREPARING.run(|| searches.iter().map(|search| blocks(search).collect()).collect())
        }
    };

    // What each picture has for this one, and how much it differs
    let moved = |(&other, vectors): (&usize, &Vec<Mv>)| {
        let planes = (0..3).into_par_iter().map(|i| {
            let predicted = moved(&pictures[other][i], i, vectors, columns, bit_depth);
            let differences = around_each(&source[i], &predicted);
            (predicted, differences)
        });
        planes.collect()
    };
    let moved: Vec<Vec<(Vec<f32>, Vec<f32>)>> =
        PREPARING.run(|| others.par_iter().zip(&vectors).map(moved).collect());

    Ok(std::array::from_fn(|i| {
        let mut plane = source[i].clone();
        let Some(nearest) = moved.first() else { return plane };
        // The variance of the noise in both pictures
        let mut sorted: Vec<f32> = nearest[i].1.iter().step_by(7).copied().collect();
        sorted.sort_by(f32::total_cmp);
        let noise = sorted[(sorted.len() as f32 * QUIET) as usize].max(0.1);
        let scale = 1.0 / noise;
        let (width, height, stride) = (plane.width, plane.height, plane.stride);
        let rows = plane.block_mut(0, 0).par_chunks_mut(stride).take(height);
        let average = |(y, row): (usize, &mut [u16])| {
            let mut sums: Vec<[f32; 2]> = row[..width].iter().map(|&v| [v.into(), 1.0]).collect();
            for planes in &moved {
                let [values, differences] =
                    [&planes[i].0, &planes[i].1].map(|samples| &samples[y * width..][..width]);
                for ((sum, value), difference) in sums.iter_mut().zip(values).zip(differences) {
                    // Differences like those of noise do not matter.
                    let excess = (difference * scale - 1.0).max(0.0);
                    let weight = SHARE * (-excess / TOLERANCE).exp();
                    sum[0] += weight * value;
                    sum[1] += weight;
                }
            }
            for (out, [sum, weight]) in row.iter_mut().zip(sums) {
                *out = (sum / weight + 0.5) as u16;
            }
        };
        PREPARING.run(|| rows.enumerate().for_each(average));
        plane
    }))
}

/// A picture with its blocks moved to where another one has them
fn moved(plane: &Plane, index: usize, vectors: &[Mv], columns: usize, bit_depth: u32) -> Vec<f32> {
    let ss = u32::from(index > 0);
    let size = BLOCK >> ss;
    let max = (1 << bit_depth) - 1;
    let mut result = vec![0.0; plane.width * plane.height];
    for (i, mv) in vectors.iter().enumerate() {
        let at = (i % columns * size, i / columns * size);
        let position = Position::new(at, inter::displacement(*mv, (ss, ss)), [UNSCALED; 2]);
        let dims = (size, size);
        let block =
            inter::translate(plane, &Bounds::of(plane), &position, dims, 0, Precision::Single);
        for (row, samples) in block.chunks(size).enumerate() {
            let out = &mut result[(at.1 + row) * plane.width + at.0..][..size];
            for (out, value) in out.iter_mut().zip(samples) {
                *out = (*value).clamp(0, max) as f32;
            }
        }
    }
    result
}

/// The mean squared difference in the 5x5 samples around each one
fn around_each(source: &Plane, predicted: &[f32]) -> Vec<f32> {
    const RADIUS: usize = 2;
    let (width, height) = (source.width, source.height);
    let mut rows = Vec::with_capacity(width * height);
    let mut line = Vec::with_capacity(width);
    for (y, predicted) in predicted.chunks(width).enumerate() {
        line.clear();
        let pairs = source.row(y)[..width].iter().zip(predicted);
        line.extend(pairs.map(|(&a, b)| (f32::from(a) - b).powi(2)));
        rows.extend((0..width).map(|x| {
            let near = &line[x.saturating_sub(RADIUS)..(x + RADIUS + 1).min(width)];
            near.iter().sum::<f32>() / near.len() as f32
        }));
    }
    let mut result = vec![0.0f32; width * height];
    for (y, out) in result.chunks_mut(width).enumerate() {
        let near = y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(height);
        let count = near.len() as f32;
        for row in near {
            for (out, value) in out.iter_mut().zip(&rows[row * width..][..width]) {
                *out += value / count;
            }
        }
    }
    result
}
