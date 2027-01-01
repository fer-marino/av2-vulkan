//! How many bits the levels of luma coefficients take with the probabilities of a frame.
use crate::Cdfs;
use crate::tables::lookup::{TX_SIZE_SQR, TX_SIZE_SQR_UP};
use av2_dsp::transform::TxSize;

/// Where the bits of a coefficient are
#[derive(Clone, Copy, Debug)]
pub struct LevelContext {
    base: u16,
    more: u8,
    is_low: bool,
}

#[derive(Clone, Debug)]
pub struct LevelBits {
    /// The levels up to 3 or 5, by size (5), place and neighbours (33 + 20), set of levels (2)
    base: Vec<[f32; 6]>,
    /// The next three levels: 14 for low frequencies, 7 for others
    more: Vec<[f32; 4]>,
    /// The same as `base` for the last coefficient by size, low frequency, place (4)
    last: Vec<[f32; 6]>,
}

const LOW_ROWS: usize = 33;
const ROWS: usize = 53;

fn bits<const N: usize>(cdf: &[u16]) -> [f32; N] {
    let count = cdf.len() - 1;
    let mut before = 0.0;
    std::array::from_fn(|i| {
        if i >= count {
            return 30.0;
        }
        let end = if i + 1 == count { 32768.0 } else { f32::from(cdf[i]) };
        let share = (end - before) / 32768.0;
        before = end;
        -share.max(1.0 / 2048.0).log2()
    })
}

impl LevelBits {
    pub fn new(cdfs: &Cdfs) -> Self {
        let cdf = &cdfs.coefs;
        let mut result = Self { base: Vec::new(), more: Vec::new(), last: Vec::new() };
        for size in 0..5 {
            let low = cdf.coeff_base_lf[size].iter().flatten().map(|cdf| bits(cdf));
            result.base.extend(low);
            result.base.extend(cdf.coeff_base[size].iter().flatten().map(|cdf| bits(cdf)));
            result.last.extend(cdf.coeff_base_eob[size].iter().map(|cdf| bits(cdf)));
            result.last.extend(cdf.coeff_base_lf_eob[size].iter().map(|cdf| bits(cdf)));
        }
        result.more.extend(cdf.coeff_br_lf.iter().chain(&cdf.coeff_br).map(|cdf| bits(cdf)));
        result
    }

    /// The index of a transform size in the functions below
    pub fn size_index(size: TxSize) -> usize {
        let [side, up] = [&TX_SIZE_SQR, &TX_SIZE_SQR_UP].map(|t| usize::from(t[size.index()]));
        (side + up + 1) >> 1
    }

    /// Needs the sum of five neighbours, each at most 5 for the first four diagonals or else 3, and
    /// that of the nearest three, each at most 5.
    #[inline]
    pub fn context(size: usize, diagonal: usize, five: u32, three: u32) -> LevelContext {
        let near = ((five + 1) >> 1) as usize;
        let row = match diagonal {
            0 => near.min(8),
            1 => near.min(6) + 9,
            2..4 => near.min(4) + 16,
            4..6 => LOW_ROWS + near.min(4),
            6..8 => LOW_ROWS + near.min(4) + 5,
            _ => LOW_ROWS + near.min(4) + 10,
        };
        let more = (three.div_ceil(2)).min(6) as u8 + [0, 7, 7, 7].get(diagonal).unwrap_or(&14);
        LevelContext { base: ((size * ROWS + row) * 2) as u16, more, is_low: diagonal < 4 }
    }

    #[inline]
    pub fn zero(&self, context: LevelContext, half: bool) -> f32 {
        self.base[usize::from(context.base) + usize::from(half)][0]
    }

    /// The bits of a level and its sign. `half` is for trellis coded quantization.
    #[inline]
    pub fn level(&self, context: LevelContext, half: bool, level: u32) -> f32 {
        let row = &self.base[usize::from(context.base) + usize::from(half)];
        let most = if context.is_low { 5 } else { 3 };
        let base = row[level.min(most) as usize];
        base + self.rest(&self.more[usize::from(context.more)], level, most)
    }

    /// The same for the last coefficient, with this index in the scan of `area` coefficients
    pub fn last(
        &self,
        size: usize,
        diagonal: usize,
        (at, area): (usize, usize),
        level: u32,
    ) -> f32 {
        let place =
            if at == 0 { 0 } else { 1 + usize::from(at > area / 8) + usize::from(at > area / 4) };
        let most = if diagonal < 4 { 5 } else { 3 };
        let row = &self.last[size * 8 + usize::from(diagonal < 4) * 4 + place];
        let more = match diagonal {
            0 => 0,
            1..4 => 7,
            _ => 14,
        };
        row[level.min(most) as usize - 1] + self.rest(&self.more[more], level, most)
    }

    fn rest(&self, more: &[f32; 4], level: u32, most: u32) -> f32 {
        if level < most {
            return if level > 0 { 1.0 } else { 0.0 };
        }
        let rest = level - most;
        let high = if rest < 3 { 0.0 } else { 2.0 + 1.5 * ((rest - 2) as f32).log2() };
        1.0 + more[rest.min(3) as usize] + high
    }
}
