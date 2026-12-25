//! Operations on whole sets of CDFs: section 7.5, blend_cdf() and avg_cdf().
use crate::tables::cdf::*;
use crate::SequenceHeader;

/// All CDFs of a frame or tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cdfs {
    pub(crate) modes: Box<ModeCdfs>,
    /// By MvCtx: for motion vectors, and for those of intra block copy.
    pub(crate) mvs: Box<[MvCdfs; 2]>,
    pub(crate) coefs: Box<CoefCdfs>,
}

/// Visits every CDF in a nested array, together with the same one of another array.
pub(crate) trait ZipCdfs {
    fn zip(&mut self, other: &Self, f: &mut impl FnMut(&mut [u16], &[u16]));
}

impl<const N: usize> ZipCdfs for [u16; N] {
    fn zip(&mut self, other: &Self, f: &mut impl FnMut(&mut [u16], &[u16])) {
        f(self, other);
    }
}

impl<T: ZipCdfs, const N: usize> ZipCdfs for [T; N] {
    fn zip(&mut self, other: &Self, f: &mut impl FnMut(&mut [u16], &[u16])) {
        for (a, b) in self.iter_mut().zip(other) {
            a.zip(b, f);
        }
    }
}

impl Cdfs {
    /// init_non_coeff_cdfs() and init_coeff_cdfs()
    pub fn new(seq: &SequenceHeader, base_q_idx: i32) -> Self {
        let mut modes = Box::new(DEFAULT_MODE_CDFS.clone());
        if seq.reduced_tx_part_set {
            modes.tx_partition_type = modes.tx_partition_type_reduced;
        }
        let set = match base_q_idx {
            ..=90 => 0,
            91..=140 => 1,
            141..=190 => 2,
            _ => 3,
        };
        let mvs = Box::new([DEFAULT_MV_CDFS.clone(), DEFAULT_MV_CDFS.clone()]);
        Self { modes, mvs, coefs: Box::new(DEFAULT_COEF_CDFS[set].clone()) }
    }

    /// Calls `f` for each CDF: N - 1 values, the rate and the use count.
    fn zip(&mut self, other: &Self, mut f: impl FnMut(&mut [u16], &[u16])) {
        self.modes.zip(&other.modes, &mut f);
        for (mvs, other) in self.mvs.iter_mut().zip(&*other.mvs) {
            mvs.zip(other, &mut f);
        }
        self.coefs.zip(&other.coefs, &mut f);
    }

    /// blend_cdfs()
    pub(crate) fn blend(&mut self, saved: &Self) {
        self.zip(saved, |cdf, saved| {
            let n = cdf.len();
            for i in (0..n - 2).chain([n - 1]) {
                let inverted = if i == n - 1 { 0 } else { 32768 };
                let flip = |v: u16| i32::from(v).abs_diff(inverted);
                let mixed = (flip(saved[i]) + 7 * flip(cdf[i]) + 4) >> 3;
                cdf[i] = mixed.abs_diff(inverted as u32) as u16;
            }
        });
    }

    /// The saved CDFs of exit_symbol() for a frame with `1 << log2` averaged tiles.
    pub(crate) fn average(mut tiles: Vec<Self>, log2: u32) -> Option<Self> {
        if tiles.len() < 2 {
            return tiles.pop();
        }
        let mut sum = tiles[0].clone();
        sum.zip(&tiles[0], |sum, _| {
            let n = sum.len();
            sum[..n - 2].fill(32768);
            sum[n - 1] = 0;
        });
        for tile in &tiles {
            sum.zip(tile, |sum, tile| {
                let n = sum.len();
                for i in 0..n - 2 {
                    sum[i] -= (32768 - tile[i]) >> log2;
                }
                sum[n - 1] += tile[n - 1] >> log2;
            });
        }
        Some(sum)
    }

    /// frame_end_update_cdf()
    pub(crate) fn finish_frame(&mut self) {
        let other = self.clone();
        self.zip(&other, |cdf, _| {
            if let Some(count) = cdf.last_mut() {
                *count = (3 * *count) >> 2;
            }
        });
    }
}
