//! Block sizes, prediction modes and the parsed form of a frame.
use crate::frame::WienerNs;
use crate::tables::lookup::*;
use crate::{FrameHeader, SequenceHeader};
use av2_dsp::transform::TxSize;

/// MiSize, in the order of the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockSize(u8);

macro_rules! block_sizes {
    ($($name:ident = $index:literal),* $(,)?) => { $(pub const $name: Self = Self($index);)* };
}

impl BlockSize {
    block_sizes! {
        B4X4 = 0, B4X8 = 1, B8X4 = 2, B8X8 = 3, B8X16 = 4, B16X8 = 5, B16X16 = 6, B16X32 = 7,
        B32X16 = 8, B32X32 = 9, B32X64 = 10, B64X32 = 11, B64X64 = 12, B64X128 = 13, B128X64 = 14,
        B128X128 = 15, B128X256 = 16, B256X128 = 17, B256X256 = 18, B4X16 = 19, B16X4 = 20,
        B8X32 = 21, B32X8 = 22, B16X64 = 23, B64X16 = 24, B4X32 = 25, B32X4 = 26, B8X64 = 27,
        B64X8 = 28,
    }
    pub const COUNT: usize = 29;

    /// `None` for BLOCK_INVALID.
    pub fn from_index(index: u8) -> Option<Self> {
        (usize::from(index) < Self::COUNT).then_some(Self(index))
    }

    pub fn index(self) -> usize {
        self.0.into()
    }

    /// log2 of the width in 4x4 units.
    pub fn w4_log2(self) -> u32 {
        MI_WIDTH_LOG2[self.index()].into()
    }

    pub fn h4_log2(self) -> u32 {
        MI_HEIGHT_LOG2[self.index()].into()
    }

    /// Width in 4x4 units.
    pub fn w4(self) -> usize {
        1 << self.w4_log2()
    }

    pub fn h4(self) -> usize {
        1 << self.h4_log2()
    }

    /// Width in samples.
    pub fn width(self) -> usize {
        4 << self.w4_log2()
    }

    pub fn height(self) -> usize {
        4 << self.h4_log2()
    }

    pub fn max_tx_size(self) -> TxSize {
        TxSize::from_index(MAX_TX_SIZE_RECT[self.index()].into()).unwrap()
    }

    /// Subsampled_Size
    pub fn subsampled(self, (ss_x, ss_y): (u32, u32)) -> Option<Self> {
        let (w, h) = (self.w4_log2(), self.h4_log2());
        // A dimension of 4 samples can only be halved together with the other one.
        if self != Self::B4X4 && (ss_x > ss_y && w == 0 || ss_y > ss_x && h == 0) {
            return None;
        }
        let (w, h) = (w.saturating_sub(ss_x), h.saturating_sub(ss_y));
        (0..Self::COUNT as u8).map(Self).find(|s| s.w4_log2() == w && s.h4_log2() == h)
    }
}

/// Values of YMode and UVMode.
pub mod mode {
    pub const DC: u8 = 0;
    pub const V: u8 = 1;
    pub const H: u8 = 2;
    pub const D45: u8 = 3;
    pub const D135: u8 = 4;
    pub const D113: u8 = 5;
    pub const D157: u8 = 6;
    pub const D203: u8 = 7;
    pub const D67: u8 = 8;
    pub const SMOOTH: u8 = 9;
    pub const SMOOTH_V: u8 = 10;
    pub const SMOOTH_H: u8 = 11;
    pub const PAETH: u8 = 12;
    pub const UV_CFL: u8 = 13;

    pub fn is_directional(mode: u8) -> bool {
        (V..=D67).contains(&mode)
    }

    /// Mode_To_Angle plus the angle delta; `None` if the mode is not directional.
    pub fn angle(mode: u8, delta: i8) -> Option<i32> {
        const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
        is_directional(mode).then(|| ANGLES[usize::from(mode - V)] + 3 * i32::from(delta))
    }

    /// wide_angle_mapping()
    pub fn wide_angle(mode: u8, (w, h): (usize, usize), angle: i32) -> (u8, i32) {
        // The threshold for each ratio between the longer and the shorter side.
        let limit = match w.max(h) / w.min(h) {
            2 => 61,
            4 => 73,
            8 => 82,
            16 => 86,
            _ => return (mode, angle),
        };
        if h > w && angle < limit {
            (D203, 180 + angle)
        } else if w > h && angle > 270 - limit {
            (D45, angle - 180)
        } else {
            (mode, angle)
        }
    }
}

/// cfl_index with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cfl {
    /// CflAlphaU, CflAlphaV
    Explicit(i8, i8),
    Derived,
    /// cfl_mh_dir
    Multi(u8),
}

/// use_dip with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dip {
    pub transpose: bool,
    pub mode: u8,
}

/// The luma palette of a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Palette {
    /// PaletteSizeY; zero if the block has no palette.
    pub size: u8,
    pub colors: [u16; 8],
    /// Start of ColorMapY in [`ParsedFrame::color_maps`], with the stride of the block.
    pub map: u32,
}

/// Modes of one coding block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub mi_row: u16,
    pub mi_col: u16,
    pub size: BlockSize,
    /// False in the chroma partition tree.
    pub has_luma: bool,
    pub has_chroma: bool,
    pub chroma_mi_row: u16,
    pub chroma_mi_col: u16,
    pub chroma_mi_size: BlockSize,
    pub segment_id: u8,
    pub lossless: bool,
    /// CurrentQIndex
    pub q_index: u16,
    pub y_mode: u8,
    pub angle_delta_y: i8,
    /// IntraJointMode
    pub joint_mode: u8,
    pub use_dpcm_y: bool,
    pub uv_mode: u8,
    pub angle_delta_uv: i8,
    pub use_dpcm_uv: bool,
    pub cfl: Cfl,
    pub fsc_mode: bool,
    pub mrl_index: u8,
    pub mrl_sec_index: bool,
    pub dip: Option<Dip>,
    pub palette: Palette,
}

/// How a transform block combines the two chroma planes.
pub type CctxType = u8;

/// One step of the reconstruction: an intra prediction, then a residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxBlock {
    /// Index in [`ParsedFrame::blocks`].
    pub block: u32,
    pub plane: u8,
    pub size: TxSize,
    /// Position in samples of the plane.
    pub x: u16,
    pub y: u16,
    pub have_left: bool,
    pub have_above: bool,
    /// Decoded 4x4 units to the right of the row above and below the left column.
    pub above_right: u8,
    pub below_left: u8,
    pub tx_type: u8,
    /// sec_tx_type and most_probable_stx_set
    pub sec_tx_type: u8,
    pub stx_set: u8,
    /// Zero, or the rotation between the planes in `coefs`.
    pub cctx_type: CctxType,
    /// Starts of the dequantized coefficients in [`ParsedFrame::coefs`]. Without
    /// a rotation only the first is used; with one they belong to U and V.
    pub coefs: [Option<u32>; 2],
}

/// Transform block that covers a 4x4 unit, for the deblocking filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TxInfo {
    pub size: u8,
    /// TxRowBase and TxColBase, in luma 4x4 units.
    pub mi_row: u16,
    pub mi_col: u16,
    /// LrTxSkip; luma only.
    pub skip: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LrUnit {
    pub restoration_type: crate::RestorationType,
    /// Set if the filter is not signalled at the frame level.
    pub wiener: WienerNs,
}

/// A two dimensional array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid<T> {
    pub cols: usize,
    pub rows: usize,
    data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    pub fn new(rows: usize, cols: usize, value: T) -> Self {
        Self { cols, rows, data: vec![value; rows * cols] }
    }

    #[inline]
    pub fn at(&self, row: usize, col: usize) -> T {
        debug_assert!(col < self.cols);
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) {
        debug_assert!(col < self.cols);
        self.data[row * self.cols + col] = value;
    }

    /// Fills a rectangle, clipped to the array.
    pub fn fill(&mut self, (row, col): (usize, usize), (h, w): (usize, usize), value: T) {
        let end = (col + w).min(self.cols);
        for r in row..(row + h).min(self.rows) {
            if col < end {
                self.data[r * self.cols + col..r * self.cols + end].fill(value);
            }
        }
    }
}

/// Everything that reconstruction and filtering need from the tile data.
#[derive(Debug)]
pub struct ParsedFrame {
    pub blocks: Vec<Block>,
    /// In reconstruction order within each tile.
    pub tx_blocks: Vec<TxBlock>,
    /// Dequant arrays, `min(32, width)` values per row.
    pub coefs: Vec<i32>,
    pub color_maps: Vec<u8>,
    /// Index in `blocks` for each 4x4 luma unit: the luma block, the chroma block.
    pub block_map: [Grid<u32>; 2],
    /// For each plane and 4x4 unit of that plane.
    pub tx_map: [Grid<TxInfo>; 3],
    /// Per 64x64 block; -1 if CDEF is off.
    pub cdef_idx: Grid<i8>,
    /// ccso_blk for each plane.
    pub ccso_blocks: [Grid<bool>; 3],
    /// use_gdf
    pub gdf_blocks: Grid<bool>,
    pub lr_units: [Grid<LrUnit>; 3],
}

impl ParsedFrame {
    pub fn new(seq: &SequenceHeader, h: &FrameHeader) -> Self {
        let (rows, cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let (ss_x, ss_y) = seq.chroma_format.subsampling();
        let units = |size: u32| {
            let shift = size.trailing_zeros() - 2;
            (rows.div_ceil(1 << shift), cols.div_ceil(1 << shift))
        };
        let (cdef_rows, cdef_cols) = units(64);
        let (ccso_rows, ccso_cols) = units(1 << h.ccso_luma_size_log2.max(6));
        let (gdf_rows, gdf_cols) = units(h.gdf.as_ref().map_or(128, |g| g.block_size));
        Self {
            blocks: Vec::new(),
            tx_blocks: Vec::new(),
            coefs: Vec::new(),
            color_maps: Vec::new(),
            block_map: std::array::from_fn(|_| Grid::new(rows, cols, 0)),
            tx_map: std::array::from_fn(|p| {
                let (x, y) = if p > 0 { (ss_x, ss_y) } else { (0, 0) };
                Grid::new(rows >> y, cols >> x, TxInfo::default())
            }),
            cdef_idx: Grid::new(cdef_rows, cdef_cols, -1),
            ccso_blocks: std::array::from_fn(|_| Grid::new(ccso_rows, ccso_cols, false)),
            gdf_blocks: Grid::new(gdf_rows, gdf_cols, true),
            lr_units: std::array::from_fn(|p| {
                let (x, y) = if p > 0 { (ss_x, ss_y) } else { (0, 0) };
                let unit = h.lr[p].unit_size.max(32) as usize;
                // Tiles round their number of units on their own, hence the extra unit.
                let count = |size: usize| size / unit + 2;
                Grid::new(count((rows * 4) >> y), count((cols * 4) >> x), LrUnit::default())
            }),
        }
    }
}
