use std::ops::Range;

use crate::{BitReader, Error, Result, SuperblockSize};

const MAX_TILE_COLS: u32 = 64;
const MAX_TILE_ROWS: u32 = 64;
const MAX_TILE_WIDTH: u32 = 4096;
const MAX_TILE_AREA: u32 = 4096 * 2304;

/// Result of tile_params(), section 5.18.7.3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileInfo {
    pub uniform_spacing: bool,
    /// Start of each tile column, in units of `1 << (sb_shift + 2)` samples.
    pub col_starts: Vec<u32>,
    /// Start of each tile row, in the same units.
    pub row_starts: Vec<u32>,
    pub cols_log2: u32,
    pub rows_log2: u32,
    pub sb_shift: u32,
}

/// (tile width, tile area) scaling factors for a level.
fn level_scaling(tier: bool, level: u8) -> Result<(u32, u32)> {
    let t = u32::from(tier);
    match level {
        0..=13 => Ok((4, 4)),
        14..=17 => Ok((4 << t, 8 << t)),
        18..=21 => Ok((8 << t, 16 << t)),
        _ => Err(Error::Unsupported("reserved level with tile info")),
    }
}

fn tile_log2(block: u32, target: u32) -> u32 {
    let mut k = 0;
    while u64::from(block) << k < u64::from(target) {
        k += 1;
    }
    k
}

fn uniform_starts(tile_log2: u32, mis: u32, shift: u32) -> Vec<u32> {
    let sbs = (mis + (1 << shift) - 1) >> shift;
    let full = mis >> shift;
    let tile = full >> tile_log2;
    let extra = if tile == 0 { sbs } else { full - (tile << tile_log2) };
    let mut starts = Vec::new();
    let mut start = 0;
    for i in 0..1u32 << tile_log2 {
        if start >= sbs {
            break;
        }
        starts.push(start);
        start += tile + u32::from(i < extra);
    }
    starts
}

impl TileInfo {
    /// Rows and columns of a tile in 4x4 units, for a frame of the given size.
    pub fn bounds(&self, tile: usize, mi_rows: u32, mi_cols: u32) -> [Range<usize>; 2] {
        let limits = |starts: &[u32], i: usize, end: u32| {
            let at = |i: usize| starts.get(i).map_or(end, |s| s << self.sb_shift) as usize;
            at(i)..at(i + 1)
        };
        let columns = self.col_starts.len();
        [
            limits(&self.row_starts, tile / columns, mi_rows),
            limits(&self.col_starts, tile % columns, mi_cols),
        ]
    }

    /// The tile that contains a position in 4x4 units.
    pub fn containing(&self, mi_row: usize, mi_col: usize) -> usize {
        let index = |starts: &[u32], at: usize| {
            starts.iter().filter(|&&s| (s as usize) << self.sb_shift <= at).count() - 1
        };
        index(&self.row_starts, mi_row) * self.col_starts.len() + index(&self.col_starts, mi_col)
    }

    pub(crate) fn parse(
        r: &mut BitReader,
        (width, height): (u32, u32),
        uniform_sb: SuperblockSize,
        sb: SuperblockSize,
        (tier, level): (bool, u8),
    ) -> Result<Self> {
        let mi_cols = 2 * ((width + 7) >> 3);
        let mi_rows = 2 * ((height + 7) >> 3);
        let mut sb_shift = sb.mi_log2();
        let round = (1 << sb_shift) - 1;
        let sb_cols = (mi_cols + round) >> sb_shift;
        let sb_rows = (mi_rows + round) >> sb_shift;
        let (max_width, max_area) = if level != 31 {
            let (w, a) = level_scaling(tier, level)?;
            (
                (w * MAX_TILE_WIDTH) >> (sb_shift + 4),
                (a * MAX_TILE_AREA) >> (2 * (sb_shift + 2) + 2),
            )
        } else {
            (sb_cols, sb_cols * sb_rows)
        };
        let min_cols_log2 = tile_log2(max_width, sb_cols);
        let max_cols_log2 = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_rows_log2 = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_tiles_log2 = min_cols_log2.max(tile_log2(max_area, sb_rows * sb_cols));

        let uniform_spacing = r.flag()?;
        let (col_starts, row_starts);
        if uniform_spacing {
            sb_shift = uniform_sb.mi_log2();
            let mut log2 = min_cols_log2;
            while log2 < max_cols_log2 && r.flag()? {
                log2 += 1;
            }
            col_starts = uniform_starts(log2, mi_cols, sb_shift);
            let mut log2 = min_tiles_log2.saturating_sub(tile_log2(1, col_starts.len() as u32));
            while log2 < max_rows_log2 && r.flag()? {
                log2 += 1;
            }
            row_starts = uniform_starts(log2, mi_rows, sb_shift);
        } else {
            let (cols, widest) = explicit_starts(r, sb_cols, max_width)?;
            let area = if min_tiles_log2 > 0 {
                (sb_rows * sb_cols) >> (min_tiles_log2 + 1)
            } else {
                sb_rows * sb_cols
            };
            col_starts = cols;
            row_starts = explicit_starts(r, sb_rows, (area / widest).max(1))?.0;
        }
        if col_starts.len() > MAX_TILE_COLS as usize || row_starts.len() > MAX_TILE_ROWS as usize {
            return Err(Error::Invalid("too many tiles"));
        }
        Ok(Self::new(uniform_spacing, col_starts, row_starts, sb_shift))
    }

    fn new(
        uniform_spacing: bool,
        col_starts: Vec<u32>,
        row_starts: Vec<u32>,
        sb_shift: u32,
    ) -> Self {
        Self {
            uniform_spacing,
            cols_log2: tile_log2(1, col_starts.len() as u32),
            rows_log2: tile_log2(1, row_starts.len() as u32),
            col_starts,
            row_starts,
            sb_shift,
        }
    }

    /// One tile for the whole frame.
    pub(crate) fn single(sb: SuperblockSize) -> Self {
        Self::new(true, vec![0], vec![0], sb.mi_log2())
    }

    pub fn count(&self) -> usize {
        self.col_starts.len() * self.row_starts.len()
    }

    /// reuse_tile_params() for a frame, or `None` if the layout does not fit it.
    pub(crate) fn reuse(
        &self,
        (mi_cols, mi_rows): (u32, u32),
        (seq_width, seq_height): (u32, u32),
        sb: SuperblockSize,
    ) -> Option<Self> {
        let shift = sb.mi_log2();
        let sbs = |mis: u32| (mis + (1 << shift) - 1) >> shift;
        if self.uniform_spacing {
            // uniform_eligible(): the last tile is not empty.
            let fits = |log2: u32, sbs: u32| sbs > ((1 << log2) - 1) * sbs.div_ceil(1 << log2);
            if !fits(self.cols_log2, sbs(mi_cols)) || !fits(self.rows_log2, sbs(mi_rows)) {
                return None;
            }
            let cols = uniform_starts(self.cols_log2, mi_cols, self.sb_shift);
            let rows = uniform_starts(self.rows_log2, mi_rows, self.sb_shift);
            Some(Self::new(true, cols, rows, self.sb_shift))
        } else {
            // SeqSbCols and SeqSbRows are counted in sequence superblocks.
            let seq_sbs =
                |size: u32| (2 * ((size + 7) >> 3) + (1 << self.sb_shift) - 1) >> self.sb_shift;
            (seq_sbs(seq_width) == sbs(mi_cols) && seq_sbs(seq_height) == sbs(mi_rows))
                .then(|| Self::new(false, self.col_starts.clone(), self.row_starts.clone(), shift))
        }
    }
}

/// Reads explicit tile sizes; returns the starts and the largest size.
fn explicit_starts(r: &mut BitReader, sbs: u32, max: u32) -> Result<(Vec<u32>, u32)> {
    let mut starts = Vec::new();
    let (mut start, mut widest) = (0, 1);
    while start < sbs {
        starts.push(start);
        let size = r.ns((sbs - start).min(max))? + 1;
        widest = widest.max(size);
        start += size;
    }
    Ok((starts, widest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_spacing_spreads_the_remainder() {
        // 10 superblocks of 64 in 4 columns.
        assert_eq!(uniform_starts(2, 160, 4), [0, 3, 6, 8]);
        // Fewer superblocks than tiles.
        assert_eq!(uniform_starts(3, 40, 4), [0, 1, 2]);
    }
}
