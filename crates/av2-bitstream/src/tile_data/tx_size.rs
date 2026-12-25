//! Transform sizes and partitions, section 5.20.6.
use super::*;
use crate::tables::lookup::*;
use av2_dsp::transform::TxSize;

/// Luma transform block that covers a 4x4 unit.
#[derive(Clone, Copy, Debug)]
pub(super) struct LumaTx {
    pub size: TxSize,
    /// LumaTxMiddle
    pub middle: bool,
    /// LumaTxScanOrder
    pub by_column: bool,
}

impl Default for LumaTx {
    fn default() -> Self {
        Self { size: TxSize::TX_4X4, middle: false, by_column: false }
    }
}

/// find_tx_size() for dimensions in samples.
pub(super) fn find_tx_size(w: usize, h: usize) -> Option<TxSize> {
    TxSize::all().find(|s| s.dims() == (w, h))
}

impl TileParser<'_> {
    /// read_block_tx_size()
    pub(super) fn read_block_tx_size(&mut self, b: &Block) {
        let (r, c, size) = (usize::from(b.mi_row), usize::from(b.mi_col), b.size);
        let mut tx = TxSize::TX_4X4;
        if b.lossless {
            if size != BlockSize::B4X4 && (b.fsc_mode || b.is_inter) && !b.skip {
                let ctx = usize::from(SIZE_GROUP[size.index()]);
                if self.sym.flag(&mut self.cdf.lossless_tx_size[ctx][usize::from(b.is_inter)]) {
                    let (w, h) = (size.width().min(32), size.height().min(32));
                    tx = find_tx_size(w, h).unwrap_or(tx);
                }
            }
        } else {
            tx = size.max_tx_size();
            let small = size.width() <= 64 && size.height() <= 64;
            if !b.skip && small && size != BlockSize::B4X4 && self.h.tx_mode_select {
                return self.read_tx_partition(b, tx);
            }
        }
        let tx = LumaTx { size: tx, ..Default::default() };
        self.luma_tx.fill((r, c), (size.h4(), size.w4()), tx);
    }

    /// read_tx_partition() for a block that is a single transform unit.
    fn read_tx_partition(&mut self, b: &Block, tx: TxSize) {
        let (w, h) = tx.dims();
        let horz = find_tx_size(w, h / 2).is_some();
        let vert = find_tx_size(w / 2, h).is_some();
        let (size, fsc) = (b.size.index(), usize::from(b.fsc_mode));
        let inter = usize::from(b.is_inter);
        let group = usize::from(SIZE_TO_TX_PART_GROUP_LOOKUP[size]);
        // Partition types in the order of the specification.
        let mut partition = 0;
        if self.sym.flag(&mut self.cdf.tx_do_partition[fsc][inter][group]) {
            let one_way = usize::from(SIZE_TO_TX_TYPE_GROUP_VERT_OR_HORZ[size]);
            partition = if horz && vert {
                let group = usize::from(SIZE_TO_TX_TYPE_GROUP_VERT_AND_HORZ[size]);
                1 + self.sym.symbol(&mut self.cdf.tx_partition_type[fsc][inter][group])
            } else {
                let four = one_way > 0
                    && !self.seq.reduced_tx_part_set
                    && self.sym.flag(&mut self.cdf.tx_2or3_partition_type[fsc][inter][one_way - 1]);
                2 + usize::from(!horz) + 2 * usize::from(four)
            };
        }
        // (row, column, height, width) of each part in 4x4 units.
        let (w, h) = (w / 4, h / 4);
        let parts: &[(usize, usize, usize, usize)] = match partition {
            0 => &[(0, 0, h, w)],
            1 => &[
                (0, 0, h / 2, w / 2),
                (0, w / 2, h / 2, w / 2),
                (h / 2, 0, h / 2, w / 2),
                (h / 2, w / 2, h / 2, w / 2),
            ],
            2 => &[(0, 0, h / 2, w), (h / 2, 0, h / 2, w)],
            3 => &[(0, 0, h, w / 2), (0, w / 2, h, w / 2)],
            4 => &[0, 1, 2, 3].map(|i| (i * (h / 4), 0, h / 4, w)),
            5 => &[0, 1, 2, 3].map(|i| (0, i * (w / 4), h, w / 4)),
            6 => &[
                (0, 0, h / 4, w / 2),
                (0, w / 2, h / 4, w / 2),
                (h / 4, 0, h / 2, w),
                (3 * (h / 4), 0, h / 4, w / 2),
                (3 * (h / 4), w / 2, h / 4, w / 2),
            ],
            _ => &[
                (0, 0, h / 2, w / 4),
                (h / 2, 0, h / 2, w / 4),
                (0, w / 4, h, w / 2),
                (0, 3 * (w / 4), h / 2, w / 4),
                (h / 2, 3 * (w / 4), h / 2, w / 4),
            ],
        };
        for (i, &(row, col, h, w)) in parts.iter().enumerate() {
            // Partition types that lead to sizes without a transform do not exist.
            let Some(size) = find_tx_size(w * 4, h * 4) else { continue };
            let tx = LumaTx { size, middle: partition >= 6 && i > 0, by_column: partition == 7 };
            let at = (usize::from(b.mi_row) + row, usize::from(b.mi_col) + col);
            self.luma_tx.fill(at, (h, w), tx);
        }
    }
}
