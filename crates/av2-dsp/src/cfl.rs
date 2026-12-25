//! Chroma from luma, sections 7.13.5 to 7.13.8.
use crate::intra::Site;
use crate::math::*;
use crate::plane::Plane;

const MHCCP_BITS: i32 = 16;

/// Frame level parameters and the surroundings of a block.
#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub ss: (u32, u32),
    /// cfl_ds_filter_index
    pub filter: u8,
    /// First luma row of the superblock.
    pub superblock_top: usize,
    /// End of the tile in luma samples.
    pub tile_right: usize,
    pub tile_bottom: usize,
}

/// CflAlphaU or CflAlphaV, or the derived one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha {
    Explicit(i8),
    Derived,
}

impl Context {
    /// Sum of the luma samples at a chroma position, with 3 fractional bits.
    /// `at` reads luma at an offset from that position.
    #[inline]
    fn downsample(&self, at: impl Fn(isize, isize) -> i32) -> i32 {
        const FILTERS_420: [[[i32; 3]; 3]; 3] = [
            [[0, 0, 0], [0, 2, 2], [0, 2, 2]],
            [[0, 0, 0], [1, 2, 1], [1, 2, 1]],
            [[0, 1, 0], [1, 4, 1], [0, 1, 0]],
        ];
        const FILTERS_422: [[i32; 3]; 3] = [[0, 4, 4], [2, 4, 2], [0, 8, 0]];
        let index = usize::from(self.filter % 3);
        let row = |taps: &[i32; 3], dy: isize| {
            (0..3).filter(|&i| taps[i] != 0).map(|i| taps[i] * at(i as isize - 1, dy)).sum::<i32>()
        };
        match self.ss {
            (1, 1) => (0..3).map(|i| row(&FILTERS_420[index][i], i as isize - 1)).sum(),
            (1, _) => row(&FILTERS_422[index], 0),
            _ => 8 * at(0, 0),
        }
    }
}

fn offset(position: usize, delta: isize, clamp: bool) -> usize {
    position.saturating_add_signed(if clamp { delta.max(0) } else { delta })
}

/// Adds the scaled luma detail to the DC prediction in `chroma`.
pub fn predict(luma: &Plane, chroma: &mut Plane, site: &Site, context: &Context, alpha: Alpha) {
    let &Site { x, y, w, h, bit_depth, .. } = site;
    let (ss_x, ss_y) = context.ss;
    let (luma_x, luma_y) = (x << ss_x, y << ss_y);
    let (step_w, step_h) = (if w > 32 { 2 } else { 1 }, if h > 32 { 2 } else { 1 });
    let mut above = [0; 64];
    let mut left = [0; 64];
    let mut sum = 0;
    let mut count = 0;
    if site.have_above {
        let mut sample = 1 << (bit_depth - 1);
        // The row above the superblock is the only one kept from there.
        let first = context.superblock_top.saturating_sub(1);
        for i in 0..w {
            if x + i < chroma.width {
                sample = context.downsample(|dx, dy| {
                    let row = (luma_y - 1 - ss_y as usize).saturating_add_signed(dy).max(first);
                    luma.at(luma_x + offset(i << ss_x, dx, false), row)
                });
            }
            if i % step_w == 0 {
                sum += sample;
                above[i] = sample >> 3;
            }
        }
        count += w / step_w;
    }
    if site.have_left {
        let mut sample = 1 << (bit_depth - 1);
        for j in 0..h {
            if y + j < chroma.height {
                sample = context.downsample(|dx, dy| {
                    let col = (luma_x - 1 - ss_x as usize).saturating_add_signed(dx);
                    luma.at(col, luma_y + offset(j << ss_y, dy, false))
                });
            }
            if j % step_h == 0 {
                sum += sample;
                left[j] = sample >> 3;
            }
        }
        count += h / step_h;
    }
    let average = if count > 0 {
        approx_divide(sum, count as u32).min((8 << bit_depth) - 1)
    } else {
        8 << (bit_depth - 1)
    };
    let alpha = match alpha {
        Alpha::Explicit(alpha) => i32::from(alpha) * 32,
        Alpha::Derived => derive_alpha(chroma, site, &above, &left),
    };
    for i in 0..h {
        let row = (y + i) << ss_y;
        for j in 0..w {
            let col = (x + j) << ss_x;
            let sample = context.downsample(|dx, dy| {
                luma.at(
                    offset(col, dx, j == 0 || col % 64 == 0),
                    offset(row, dy, i == 0 || row % 64 == 0),
                )
            });
            let detail = round2_signed(i64::from(alpha * (sample - average)), 11) as i32;
            let p = &mut chroma.data[(y + i) * chroma.stride + x + j];
            *p = (i32::from(*p) + detail).clamp(0, (1 << bit_depth) - 1) as u16;
        }
    }
}

/// implicitAlpha: a least squares fit over up to 8 neighbors.
fn derive_alpha(chroma: &Plane, site: &Site, above: &[i32; 64], left: &[i32; 64]) -> i32 {
    const NUM_REF_SAMPLES: usize = 8;
    let &Site { x, y, w, h, bit_depth, have_above, have_left, .. } = site;
    let (num_above, num_left) = match (have_above, have_left) {
        (true, true) if w > h * 2 => (NUM_REF_SAMPLES, 0),
        (true, true) if h > w * 2 => (0, NUM_REF_SAMPLES),
        (true, true) => (NUM_REF_SAMPLES / 2, NUM_REF_SAMPLES / 2),
        (true, false) => (NUM_REF_SAMPLES, 0),
        (false, true) => (0, NUM_REF_SAMPLES),
        (false, false) => (0, 0),
    };
    let (mut count, mut sum_x, mut sum_y, mut sum_xy, mut sum_xx) = (0, 0, 0, 0, 0);
    let mut add = |x: i32, y: i32| {
        count += 1;
        sum_x += i64::from(x);
        sum_y += i64::from(y);
        sum_xy += i64::from(x * y);
        sum_xx += i64::from(x * x);
    };
    // Positions outside the frame repeat the last sample inside.
    if num_above > 0 {
        let step = w / num_above.min(w);
        for i in (step >> 1..w).step_by(step) {
            let col = (x + i).min(chroma.width - 1);
            add(
                above[i],
                if x < chroma.width { chroma.at(col, y - 1) } else { 1 << (bit_depth - 1) },
            );
        }
    }
    if num_left > 0 {
        let step = h / num_left.min(h);
        for j in (step >> 1..h).step_by(step) {
            let row = (y + j).min(chroma.height - 1);
            add(left[j], chroma.at(x - 1, row));
        }
    }
    if count == 0 {
        return 0;
    }
    let der = sum_xx - sum_x * sum_x / count;
    let nor = sum_xy - sum_x * sum_y / count;
    if der == 0 || nor == 0 {
        return 0;
    }
    resolve_division(nor as i32, der as u32, 8)
}

/// Width and height of the CflRef arrays.
const REF_SIZE: usize = 132;

/// CflRef: luma at chroma resolution, and chroma, with two rows and columns of
/// neighbors.
struct Reference {
    luma: Vec<i32>,
    chroma: Vec<i32>,
    above: usize,
    left: usize,
    width: usize,
    height: usize,
}

impl Reference {
    fn new(luma: &Plane, chroma: &Plane, site: &Site, context: &Context) -> Self {
        let &Site { x, y, w, h, .. } = site;
        let (ss_x, ss_y) = context.ss;
        let above = if site.have_above { 2 } else { 0 };
        let left = if site.have_left { 2 } else { 0 };
        let above_right = if w << ss_x <= 4 || !site.have_above { 0 } else { site.above_right };
        let below_left = if h << ss_y <= 4 || !site.have_left { 0 } else { site.below_left };
        let right = context.tile_right.min((x + w + above_right) << ss_x);
        let bottom = context.tile_bottom.min((y + h + below_left) << ss_y);
        let width = ((left << ss_x) + right - (x << ss_x)).min(128);
        let height = ((above << ss_y) + bottom - (y << ss_y)).min(128);
        let mut reference = Self {
            luma: vec![0; REF_SIZE * REF_SIZE],
            chroma: vec![0; REF_SIZE * REF_SIZE],
            above,
            left,
            width: width >> ss_x,
            height: height >> ss_y,
        };
        let limit = context.superblock_top.saturating_sub(1);
        let chroma_limit = (context.superblock_top >> ss_y).saturating_sub(1);
        for i in 0..(height + (1 << ss_y >> 1)) >> ss_y {
            for j in 0..(width + (1 << ss_x >> 1)) >> ss_x {
                let (col, row) = (x + j - left, y + i - above);
                let at = i * REF_SIZE + j;
                if i < above || j < left {
                    reference.chroma[at] = chroma.at(col, row.max(chroma_limit));
                }
                if (i < above || j < left + w) && (i < above + h || j < left) {
                    let sum = context.downsample(|dx, dy| {
                        luma.at(
                            offset(col << ss_x, dx, j == 0),
                            offset(row << ss_y, dy, i == 0).max(limit),
                        )
                    });
                    reference.luma[at] = sum >> 3;
                }
            }
        }
        reference
    }

    /// The two values that depend on luma, for the filter direction `dir`.
    fn terms(&self, i: usize, j: usize, dir: u8, bit_depth: u32) -> [i64; 3] {
        let center = self.luma[i * REF_SIZE + j];
        let first = match dir {
            0 => center,
            1 => self.luma[i.saturating_sub(1) * REF_SIZE + j],
            _ => self.luma[i * REF_SIZE + j.saturating_sub(1)],
        };
        [first, round2(center * center, bit_depth), 1 << (bit_depth - 1)].map(i64::from)
    }
}

/// The MHCCP process with cfl_mh_dir equal to `dir`.
pub fn predict_multi(luma: &Plane, chroma: &mut Plane, site: &Site, context: &Context, dir: u8) {
    let reference = Reference::new(luma, chroma, site, context);
    let params = derive_params(&reference, dir, site.bit_depth);
    let max = (1 << site.bit_depth) - 1;
    for i in 0..site.h {
        for j in 0..site.w {
            let terms =
                reference.terms(reference.above + i, reference.left + j, dir, site.bit_depth);
            let sum: i64 =
                params.iter().zip(terms).map(|(&p, v)| mul_fixed(p, v, MHCCP_BITS)).sum();
            chroma.data[(site.y + i) * chroma.stride + site.x + j] = sum.clamp(0, max) as u16;
        }
    }
}

/// mul_fixed32_adapt(): a product that fits in 32 bits, shifted right.
fn mul_fixed(a: i64, b: i64, shift: i32) -> i64 {
    let bits = |v: i64| v.unsigned_abs().checked_ilog2().map_or(0, |n| n as i32 + 1);
    let need = (bits(a) + bits(b) - 29).max(0);
    let first = need >> 1;
    let product = (a >> first) * (b >> (need - first));
    match shift - need {
        ..=0 => product,
        30.. => 0,
        shift => round2_signed(product, shift as u32),
    }
}

/// The derive multi param process, section 7.13.7.
fn derive_params(reference: &Reference, dir: u8, bit_depth: u32) -> [i64; 3] {
    let mut ata = [[0i64; 3]; 3];
    let mut b = [0i64; 3];
    let mut count = 0u32;
    for i in 1..reference.height.saturating_sub(1) {
        for j in 1..reference.width.saturating_sub(1) {
            if i >= reference.above && j >= reference.left {
                break;
            }
            let terms = reference.terms(i, j, dir, bit_depth);
            let target = i64::from(reference.chroma[i * REF_SIZE + j]);
            for (i0, &a) in terms.iter().enumerate() {
                for i1 in i0..3 {
                    ata[i0][i1] += a * terms[i1];
                }
                b[i0] += a * target;
            }
            count += 1;
        }
    }
    if count == 0 {
        return [0, 0, 1 << MHCCP_BITS];
    }
    let log2_count = count.next_power_of_two().ilog2() as i32;
    let shift = MHCCP_BITS + 6 - 2 * bit_depth as i32 - log2_count;
    let normalize = |v: i64| if shift > 0 { v << shift } else { v >> -shift };

    // Gaussian elimination, section 7.13.8.
    let mut c = [[0i64; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = normalize(ata[i.min(j)][i.max(j)]);
        }
        c[i][i] += 2 << (bit_depth - 8);
        c[i][3] = normalize(b[i]);
    }
    for i in 0..3 {
        let (scale, shift) = division_scale(c[i][i].abs().max(1));
        for j in i + 1..4 {
            c[i][j] = mul_fixed(c[i][j], scale, shift);
        }
        for j in i + 1..3 {
            let factor = c[j][i];
            for k in i + 1..4 {
                c[j][k] -= mul_fixed(factor, c[i][k], MHCCP_BITS);
            }
        }
    }
    let mut params = [0; 3];
    for i in (0..3).rev() {
        params[i] = c[i][3];
        for j in i + 1..3 {
            params[i] -= mul_fixed(c[i][j], params[j], MHCCP_BITS);
        }
    }
    params
}

/// get_division_scale_shift()
fn division_scale(denominator: i64) -> (i64, i32) {
    const W: [i64; 8] = [214, 153, 113, 86, 67, 53, 43, 35];
    const O: [i64; 8] = [4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466];
    const B: [i64; 8] = [12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782];
    const PREC_BITS: i32 = 14;
    let shift = denominator.ilog2() as i32;
    let rounded = ((denominator << PREC_BITS) + (1 << shift >> 1)) >> shift;
    let diff = rounded.clamp(1, 32767) & ((1 << PREC_BITS) - 1);
    let index = (diff >> (PREC_BITS - 3)) as usize;
    let rest = diff - O[index];
    let scale = ((W[index] * ((rest * rest) >> PREC_BITS)) >> 8) - (rest >> 1) + B[index];
    (scale << (MHCCP_BITS - PREC_BITS), shift)
}
