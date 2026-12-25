//! Film grain synthesis, section 7.21.7. It changes the shown pictures only.
use crate::Frame;
use av2_bitstream::{ChromaFormat, FilmGrain, GrainModel, GrainPoints};
use av2_dsp::{math::round2, tables::grain::GAUSSIAN_SEQUENCE};

/// Size of the noise templates for luma. Chroma uses the start of the rows.
pub const TEMPLATE_WIDTH: usize = 82;
pub const TEMPLATE_HEIGHT: usize = 73;
/// Entries of a scaling table. The last one is there twice.
pub const SCALES: usize = 257;

/// RandomRegister
struct Random(u16);

impl Random {
    /// get_random_number()
    fn next(&mut self, bits: u32) -> i32 {
        let r = self.0;
        let bit = (r ^ r >> 1 ^ r >> 3 ^ r >> 12) & 1;
        self.0 = r >> 1 | bit << 15;
        (self.0 >> (16 - bits)).into()
    }
}

/// Everything of the synthesis that does not depend on the samples.
pub struct GrainTables {
    /// LumaGrain, CbGrain and CrGrain with TEMPLATE_WIDTH samples per row
    pub templates: [Vec<i32>; 3],
    /// ScalingLut
    pub scales: [[i32; SCALES]; 3],
}

impl GrainTables {
    pub fn new(grain: &FilmGrain, format: ChromaFormat, bit_depth: u8) -> Self {
        let FilmGrain { model, seed } = grain;
        let points = |plane| &model.points[if model.chroma_scaling_from_luma { 0 } else { plane }];
        Self {
            templates: templates(model, *seed, format, bit_depth),
            scales: [0, 1, 2].map(|plane| scaling_table(points(plane))),
        }
    }
}

/// The generate grain process
fn templates(model: &GrainModel, seed: u16, format: ChromaFormat, bit_depth: u8) -> [Vec<i32>; 3] {
    let (ss_x, ss_y) = format.subsampling();
    let (ss_x, ss_y) = (ss_x as usize, ss_y as usize);
    let limit = 1 << (bit_depth - 1);
    let mut templates: [Vec<i32>; 3] = Default::default();
    for (plane, start) in [0, 0xb524, 0x49d8].into_iter().enumerate() {
        let mut noise = vec![0; TEMPLATE_WIDTH * TEMPLATE_HEIGHT];
        if model.has_grain(plane) {
            let (w, h) = match plane {
                0 => (TEMPLATE_WIDTH, TEMPLATE_HEIGHT),
                _ => ([TEMPLATE_WIDTH, 44][ss_x], [TEMPLATE_HEIGHT, 38][ss_y]),
            };
            let shift = 12 - u32::from(bit_depth) + model.grain_scale_shift;
            let mut random = Random(seed ^ start);
            for row in noise.chunks_mut(TEMPLATE_WIDTH).take(h) {
                for sample in &mut row[..w] {
                    let g = GAUSSIAN_SEQUENCE[random.next(11) as usize];
                    *sample = round2(g.into(), shift);
                }
            }
            let coeffs = &model.ar_coeffs[plane];
            let lag = model.ar_coeff_lag;
            for (y, x) in (3..h).flat_map(|y| (3..w - 3).map(move |x| (y, x))) {
                let at = y * TEMPLATE_WIDTH + x;
                let before = (0..=lag).rev().flat_map(|up| {
                    let count = if up == 0 { lag } else { 2 * lag + 1 };
                    let first = at - up * TEMPLATE_WIDTH - lag;
                    first..first + count
                });
                let mut sum = before.zip(coeffs).map(|(i, &c)| noise[i] * i32::from(c)).sum();
                if plane > 0 && model.has_grain(0) {
                    let (luma_x, luma_y) = (((x - 3) << ss_x) + 3, ((y - 3) << ss_y) + 3);
                    let luma: i32 = (luma_y..=luma_y + ss_y)
                        .flat_map(|y| (luma_x..=luma_x + ss_x).map(move |x| (y, x)))
                        .map(|(y, x)| templates[0][y * TEMPLATE_WIDTH + x])
                        .sum();
                    let last = coeffs.last().map_or(0, |&c| i32::from(c));
                    sum += round2(luma, (ss_x + ss_y) as u32) * last;
                }
                let value = noise[at] + round2(sum, model.ar_coeff_shift);
                noise[at] = value.clamp(-limit, limit - 1);
            }
        }
        templates[plane] = noise;
    }
    templates
}

/// The scaling lookup initialization process
fn scaling_table(points: &GrainPoints) -> [i32; SCALES] {
    let mut table = [0; SCALES];
    let (Some(&first), Some(&last)) = (points.first(), points.last()) else { return table };
    table[..first.0.into()].fill(first.1.into());
    for pair in points.windows(2) {
        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]].map(|(x, y)| (i32::from(x), i32::from(y)));
        let dx = x1 - x0;
        let delta = (y1 - y0) * ((65536 + (dx >> 1)) / dx);
        for x in 0..dx {
            table[(x0 + x) as usize] = y0 + round2(x * delta, 16);
        }
    }
    table[last.0.into()..].fill(last.1.into());
    table
}

/// The random (offsetX, offsetY) of the noise blocks in raster order, and the number of
/// blocks in a row.
pub fn block_offsets(grain: &FilmGrain, width: u32, height: u32) -> (Vec<(u8, u8)>, usize) {
    let large = u32::from(grain.model.large_blocks);
    let size = 16 << large;
    let (columns, rows) = (width.div_ceil(size), height.div_ceil(size));
    let mut offsets = Vec::with_capacity((columns * rows) as usize);
    for row in 0..rows {
        // The low byte of the row makes the seed, as all products are taken modulo 256.
        let luma = (row << large) as u8;
        let high = luma.wrapping_mul(37).wrapping_add(178);
        let low = luma.wrapping_mul(173).wrapping_add(105);
        let mut random = Random(grain.seed ^ u16::from_be_bytes([high, low]));
        let mut offset = || {
            let offset = (random.next(9) * (3 - large as i32)) >> 6;
            (0..3).for_each(|_| _ = random.next(1));
            offset as u8
        };
        offsets.extend((0..columns).map(|_| {
            let y = offset();
            (offset(), y)
        }));
    }
    (offsets, columns as usize)
}

/// The noise image of one plane.
struct Noise<'a> {
    template: &'a [i32],
    offsets: &'a [(u8, u8)],
    columns: usize,
    size_log2: [usize; 2],
    subsampling: [usize; 2],
    overlap: bool,
    limit: i32,
}

impl Noise<'_> {
    /// noiseImage[y][x]
    fn at(&self, x: usize, y: usize) -> i32 {
        let (row, i) = (y >> self.size_log2[1], y & ((1 << self.size_log2[1]) - 1));
        let g = self.stripe(x, row, i);
        if self.overlap && row > 0 && i < 2 >> self.subsampling[1] {
            let old = self.stripe(x, row - 1, i + (1 << self.size_log2[1]));
            return self.blend(old, g, i, self.subsampling[1]);
        }
        g
    }

    /// noiseStripe[row][i][x]
    fn stripe(&self, x: usize, row: usize, i: usize) -> i32 {
        let (column, j) = (x >> self.size_log2[0], x & ((1 << self.size_log2[0]) - 1));
        let g = self.block(column, row, j, i);
        if self.overlap && column > 0 && j < 2 >> self.subsampling[0] {
            let old = self.block(column - 1, row, j + (1 << self.size_log2[0]), i);
            return self.blend(old, g, j, self.subsampling[0]);
        }
        g
    }

    fn block(&self, column: usize, row: usize, j: usize, i: usize) -> i32 {
        let (x, y) = self.offsets[row * self.columns + column];
        let start =
            |offset: u8, ss: usize| [9 + 2 * usize::from(offset), 6 + usize::from(offset)][ss];
        let (x, y) = (start(x, self.subsampling[0]) + j, start(y, self.subsampling[1]) + i);
        self.template[y * TEMPLATE_WIDTH + x]
    }

    fn blend(&self, old: i32, new: i32, index: usize, subsampling: usize) -> i32 {
        let (a, b) = [[(27, 17), (17, 27)], [(23, 22); 2]][subsampling][index];
        round2(old * a + new * b, 5).clamp(-self.limit, self.limit - 1)
    }
}

/// scale_lut()
fn scale(table: &[i32; SCALES], index: i32, bit_depth: u8) -> i32 {
    let shift = u32::from(bit_depth) - 8;
    let x = (index >> shift) as usize;
    let rem = index & ((1 << shift) - 1);
    table[x] + round2((table[x + 1] - table[x]) * rem, shift)
}

/// The film grain synthesis process. Returns the picture to show.
pub fn add_grain(frame: &Frame, grain: &FilmGrain) -> Frame {
    let model = &*grain.model;
    let depth = frame.bit_depth;
    let (width, height) = (frame.width as usize, frame.height as usize);
    let tables = GrainTables::new(grain, frame.chroma_format, depth);
    let (offsets, columns) = block_offsets(grain, frame.width, frame.height);
    let (low, high) = sample_range(model, depth);
    let max = (1 << depth) - 1;
    let mut out = frame.clone();
    for (plane, target) in out.planes.iter_mut().enumerate() {
        if !model.has_grain(plane) {
            continue;
        }
        let (ss_x, ss_y) = if plane > 0 { frame.chroma_format.subsampling() } else { (0, 0) };
        let (ss_x, ss_y) = (ss_x as usize, ss_y as usize);
        let size_log2 = 4 + usize::from(model.large_blocks);
        let noise = Noise {
            template: &tables.templates[plane],
            offsets: &offsets,
            columns,
            size_log2: [size_log2 - ss_x, size_log2 - ss_y],
            subsampling: [ss_x, ss_y],
            overlap: model.overlap,
            limit: 1 << (depth - 1),
        };
        for y in 0..(height + ss_y) >> ss_y {
            let luma = frame.planes[0].row(y << ss_y);
            let start = y * target.stride;
            let row = &mut target.data[start..][..(width + ss_x) >> ss_x];
            for (x, sample) in row.iter_mut().enumerate() {
                let orig = i32::from(*sample);
                let index = if plane == 0 {
                    orig
                } else {
                    let x = x << ss_x;
                    let next = (x + ss_x).min(width - 1);
                    let average = (i32::from(luma[x]) + i32::from(luma[next]) + 1) >> 1;
                    if model.chroma_scaling_from_luma {
                        average
                    } else {
                        let mix = model.mix[plane - 1];
                        let sum = average * mix.luma + orig * mix.chroma;
                        ((sum >> 6) + (mix.offset << (depth - 8))).clamp(0, max)
                    }
                };
                let scale = scale(&tables.scales[plane], index, depth);
                let noise = round2(scale * noise.at(x, y), model.scaling_shift);
                *sample = (orig + noise).clamp(low, high[usize::from(plane > 0)]) as u16;
            }
        }
    }
    out
}

/// minValue, and maxLuma and maxChroma
pub fn sample_range(model: &GrainModel, bit_depth: u8) -> (i32, [i32; 2]) {
    let shift = bit_depth - 8;
    if model.restricted_range {
        let chroma = if model.identity_matrix { 235 } else { 240 };
        (16 << shift, [235 << shift, chroma << shift])
    } else {
        (0, [(256 << shift) - 1; 2])
    }
}
