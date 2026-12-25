//! Transform classes and coefficient scan orders.
use std::sync::OnceLock;

/// get_tx_class()
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TxClass {
    TwoD = 0,
    Horz = 1,
    Vert = 2,
}

impl TxClass {
    pub fn new(tx_type: u8) -> Self {
        match tx_type {
            10 | 12 | 14 => Self::Vert,
            11 | 13 | 15 => Self::Horz,
            _ => Self::TwoD,
        }
    }

    /// Distance from the low frequencies, and the limit in luma and chroma.
    pub fn is_low_frequency(self, row: usize, col: usize, plane: usize) -> bool {
        match self {
            Self::TwoD => row + col < if plane == 0 { 4 } else { 1 },
            Self::Horz => col < if plane == 0 { 2 } else { 1 },
            Self::Vert => row < if plane == 0 { 2 } else { 1 },
        }
    }
}

/// get_scan() for a block with the given log2 dimensions, at most 32x32.
pub fn scan(w_log2: u32, h_log2: u32, class: TxClass) -> &'static [u16] {
    static SCANS: [OnceLock<Box<[u16]>>; 48] = [const { OnceLock::new() }; 48];
    let index = ((w_log2 - 2) * 4 + h_log2 - 2) as usize * 3 + class as usize;
    SCANS[index].get_or_init(|| {
        let (w, h) = (1u16 << w_log2, 1u16 << h_log2);
        let mut scan: Vec<u16> = (0..w * h).collect();
        match class {
            TxClass::Vert => {}
            TxClass::Horz => scan.sort_by_key(|pos| pos % w),
            // Diagonals from the bottom left to the top right.
            TxClass::TwoD => scan.sort_by_key(|pos| (pos % w + pos / w, pos % w)),
        }
        scan.into()
    })
}
