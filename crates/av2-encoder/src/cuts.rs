//! Finds the first pictures of scenes, where a key frame costs less than elsewhere.
use av2_dsp::plane::Plane;

/// The width and height of the samples that one value stands for
const BLOCK: usize = 16;

/// Every how many rows one counts
const DISTANCE: usize = 4;

/// How far the values of the same scene can have moved
const RANGE: usize = 2;

/// How far values are outside of the old range on average if a scene begins, for 8 bits, and compared
/// to their distance from the value next to them. In the same scene, test clips had at most 0.3
/// from one picture to the next. Between scenes, they had at least 3.3, and half the distance.
const LEAST_CHANGE: f32 = 2.0;
const LEAST_SHARE: f32 = 0.35;

/// About the mean of each block of a picture
pub struct Thumbnail {
    width: usize,
    values: Vec<f32>,
}

impl Thumbnail {
    pub fn new(luma: &Plane, bit_depth: u8) -> Self {
        let width = luma.width / BLOCK;
        let scale = 1.0 / ((BLOCK * BLOCK / DISTANCE) << (bit_depth - 8)) as f32;
        let mut values = vec![0.0; width * (luma.height / BLOCK)];
        for (y, values) in values.chunks_mut(width).enumerate() {
            for row in (y * BLOCK..(y + 1) * BLOCK).step_by(DISTANCE) {
                for (value, samples) in values.iter_mut().zip(luma.row(row).chunks(BLOCK)) {
                    *value += samples.iter().map(|&v| u32::from(v)).sum::<u32>() as f32 * scale;
                }
            }
        }
        Self { width, values }
    }

    /// Whether `next` seems to belong to another scene: many of its values are outside of the range
    /// of those around the same place here.
    pub fn is_before_cut(&self, next: &Self) -> bool {
        let (width, height) = (self.width, self.values.len() / self.width);
        let (mut change, mut detail) = (0.0, 0.0);
        for (i, &value) in next.values.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            let rows = y.saturating_sub(RANGE)..(y + RANGE + 1).min(height);
            let columns = x.saturating_sub(RANGE)..(x + RANGE + 1).min(width);
            let near = rows.flat_map(|y| &self.values[y * width..][columns.clone()]);
            let (low, high) =
                near.fold((f32::MAX, f32::MIN), |(low, high), &v| (low.min(v), high.max(v)));
            change += (low - value).max(value - high).max(0.0);
            let right = next.values[i + usize::from(x + 1 < width)];
            detail += (value - right).abs();
        }
        change > (LEAST_CHANGE * next.values.len() as f32).max(LEAST_SHARE * detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_another_scene_is_a_cut() {
        // Areas of 200x150 samples with random levels
        let picture = |seed: usize, moved: usize, bit_depth: u8| {
            let mut plane = Plane::new(640, 384);
            for y in 0..384 {
                for (x, out) in plane.block_mut(0, y)[..640].iter_mut().enumerate() {
                    let cell = ((x + moved) / 200 + 100 * (y / 150) + 10_000 * seed) as u32;
                    *out = (cell.wrapping_mul(2_654_435_761) >> (32 - bit_depth)) as u16;
                }
            }
            Thumbnail::new(&plane, bit_depth)
        };
        for depth in [8, 10] {
            let first = picture(0, 0, depth);
            assert!(!first.is_before_cut(&picture(0, 0, depth)));
            assert!(!first.is_before_cut(&picture(0, 20, depth)));
            assert!(first.is_before_cut(&picture(1, 0, depth)));
        }
    }
}
