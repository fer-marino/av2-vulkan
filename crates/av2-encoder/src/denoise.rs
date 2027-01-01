//! Averages a picture with the same content in the pictures around it, without noise that these do
//! not share. References without noise are smaller, and give better predictions.
use crate::motion::{Mv, Reference, Search};
use crate::threads::PREPARING;
use crate::{Error, Original, Passes, lock, plan};
use av2_bitstream::UNSCALED;
use av2_dsp::inter::{self, Bounds, Position, Precision};
use av2_dsp::plane::Plane;
use av2_gpu::DenoiseInput;
use rayon::prelude::*;

const BLOCK: usize = 16;

/// The weight of another picture where it differs only by noise. More than 1 makes up for the noise
/// that is estimated too low.
const SHARE: f32 = 1.5;

/// How many times the noise a difference has to exceed it to lower the weight to 1/e
const TOLERANCE: f32 = 3.0;

/// A picture with more noise than this, for 8 bits, or this many times the least has other contents.
const MOST_NOISE: f32 = 30.0;
const MOST_TIMES: f32 = 8.0;

/// The share of the samples whose differences count as noise alone
const QUIET: f32 = 0.4;

/// Filters one of `pictures` with those up to `range` before and after it. `step` is the distance
/// between levels. A device does the same with floating point numbers of less precision.
pub fn filter(
    pictures: &[&Original],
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
    let lambda = 0.3 * step;
    let originals: Vec<&Original> = others.iter().map(|&other| pictures[other]).collect();
    let near: Vec<&[Plane; 3]> = originals.iter().map(|original| &original.planes).collect();
    if near.is_empty() {
        return Ok(source.planes.clone());
    }
    if let Some(device) = device {
        let vectors = &plan::vectors(device, source, &originals, bit_depth, (lambda, 1))?;
        let stored = [source].into_iter().chain(originals).map(|original| Some(&original.stored));
        let stored: Vec<_> = stored.collect();
        let input = DenoiseInput { source, others: &near, stored: &stored, vectors, bit_depth };
        return Ok(lock(&device.denoise).run(&input)?);
    }
    let vector = |search: &Search, i: usize| {
        let at = (i % columns * BLOCK, i / columns * BLOCK);
        let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
        search.block(at, (BLOCK, BLOCK), &starts).1
    };
    let reference = |planes: &&[Plane; 3]| Reference::of_few_blocks(&planes[0], bit_depth);
    let references: Vec<Reference> = PREPARING.run(|| near.par_iter().map(reference).collect());
    let search = |reference| Search::new(reference, &source[0], lambda, 1, false);
    let searches: Vec<Search> = references.iter().map(search).collect();
    let blocks = |search| (0..blocks).into_par_iter().map(move |i| vector(search, i));
    let vectors: Vec<Vec<Mv>> =
        PREPARING.run(|| searches.iter().map(|search| blocks(search).collect()).collect());
    Ok(average(&DenoiseInput { source, others: &near, stored: &[], vectors: &vectors, bit_depth }))
}

/// The averages of a picture and others whose blocks are moved
fn average(input: &DenoiseInput) -> [Plane; 3] {
    let &DenoiseInput { source, others, vectors, bit_depth, .. } = input;
    let columns = source[0].width / BLOCK;
    // What each picture has for this one, and how much it differs
    let moved = |(other, vectors): (&&[Plane; 3], &Vec<Mv>)| {
        let planes = (0..3).into_par_iter().map(|i| {
            let predicted = moved(&other[i], i, vectors, columns, bit_depth);
            let differences = around_each(&source[i], &predicted);
            (predicted, differences)
        });
        planes.collect()
    };
    let moved: Vec<Vec<(Vec<f32>, Vec<f32>)>> =
        PREPARING.run(|| others.par_iter().zip(vectors).map(moved).collect());

    // The variance of the noise in both pictures
    let noise = |planes: &Vec<(Vec<f32>, Vec<f32>)>, i: usize| {
        let mut sorted: Vec<f32> = planes[i].1.iter().step_by(7).copied().collect();
        sorted.sort_by(f32::total_cmp);
        sorted[(sorted.len() as f32 * QUIET) as usize].max(0.1)
    };
    let unit = (1 << (2 * (bit_depth - 8))) as f32;
    let most = MOST_NOISE * unit;
    // One of the nearest two may belong to another scene.
    let least = |i: usize| moved.iter().take(2).map(|planes| noise(planes, i)).fold(most, f32::min);
    let limit = most.min(MOST_TIMES * least(0).max(unit));
    let is_same: Vec<bool> = moved.iter().map(|planes| noise(planes, 0) <= limit).collect();

    std::array::from_fn(|i| {
        let mut plane = source[i].clone();
        let noise = least(i);
        let scale = 1.0 / noise;
        let (width, height, stride) = (plane.width, plane.height, plane.stride);
        let rows = plane.block_mut(0, 0).par_chunks_mut(stride).take(height);
        let average = |(y, row): (usize, &mut [u16])| {
            let mut sums: Vec<[f32; 2]> = row[..width].iter().map(|&v| [v.into(), 1.0]).collect();
            for (planes, _) in moved.iter().zip(&is_same).filter(|(_, is_same)| **is_same) {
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
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use av2_gpu::{Context, DenoisePass};

    #[test]
    fn another_scene_does_not_matter() {
        let picture = |seed: usize| {
            [(64, 64), (32, 32), (32, 32)].map(|(width, height)| {
                let mut plane = Plane::new(width, height);
                let values = (0..plane.data.len()).map(|i| ((i / 8 * seed) % 200 + i % 3) as u16);
                plane.data = values.collect();
                plane
            })
        };
        let (source, other) = (picture(7), picture(31));
        let input = DenoiseInput {
            source: &source,
            others: &[&other, &source, &other],
            stored: &[],
            vectors: &[0; 3].map(|_| vec![[0; 2]; 16]),
            bit_depth: 8,
        };
        let mut results = vec![average(&input)];
        if let Ok(context) = Context::new() {
            results.push(DenoisePass::new(&context).unwrap().run(&input).unwrap());
        }
        for (i, plane) in results.iter().flat_map(|planes| planes.iter().enumerate()) {
            for y in 0..plane.height {
                let pairs = plane.row(y).iter().zip(source[i].row(y)).take(plane.width);
                assert!(pairs.clone().all(|(a, b)| a.abs_diff(*b) <= 2), "plane {i}, row {y}");
            }
        }
    }

    #[test]
    fn a_device_averages_like_the_cpu() {
        let Ok(context) = Context::new() else { return };
        let mut pass = DenoisePass::new(&context).unwrap();
        let mut random = 1u32;
        for bit_depth in [8, 10] {
            let one = 1 << (bit_depth - 8);
            // The same waves with noise, which differ in a part of the picture
            let mut picture = |shift: usize| {
                [(128, 64), (64, 32), (64, 32)].map(|(width, height)| {
                    let mut plane = Plane::new(width, height);
                    for y in 0..height {
                        for x in 0..width {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            let wave = ((x + shift) as f32 / 5.0).sin() * (y as f32 / 9.0).cos();
                            let extra = if x < 40 { 7.0 * shift as f32 } else { 0.0 };
                            let value = 128.0 + 60.0 * wave + extra + (random >> 29) as f32;
                            plane.data[y * plane.stride + x] = value as u16 * one;
                        }
                    }
                    plane
                })
            };
            let source = picture(0);
            let others = [picture(1), picture(4), picture(6)];
            let vectors: Vec<Vec<Mv>> = [8, 37, 50]
                .iter()
                .map(|&mv| (0..32).map(|i| [i % 5 - 2, i % 7 - mv]).collect())
                .collect();
            let input = DenoiseInput {
                source: &source,
                others: &others.each_ref(),
                stored: &[],
                vectors: &vectors,
                bit_depth,
            };
            let (expected, found) = (average(&input), pass.run(&input).unwrap());
            let mut changed = 0;
            for ((expected, found), source) in expected.iter().zip(&found).zip(&source) {
                for y in 0..expected.height {
                    for ((&a, &b), &c) in
                        expected.row(y).iter().zip(found.row(y)).zip(source.row(y))
                    {
                        assert!(a.abs_diff(b) <= one, "{a} and {b}");
                        changed += usize::from(a != c);
                    }
                }
            }
            assert!(changed > 4000, "{changed}");
        }
        assert_eq!(context.validation_errors(), 0);
    }
}
