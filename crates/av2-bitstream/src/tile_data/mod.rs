//! Parsing of tile data, sections 5.20.2 to 5.20.10.
//!
//! Names follow the specification. Only intra frames are handled.
mod coefs;
mod filters;
mod modes;
mod partition;
mod residual;
mod tx_size;

use crate::block::*;
use crate::frame::{WienerNs, WIENER_NS_TAPS_K, WIENER_NS_TAPS_MIN};
use crate::symbol::SymbolDecoder;
use crate::tables::cdf::{CoefCdfs, ModeCdfs, DEFAULT_COEF_CDFS, DEFAULT_MODE_CDFS};
use crate::{ChromaFormat, Error, FrameHeader, Result, SequenceHeader};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tree {
    Shared,
    Luma,
    Chroma,
}

/// Contexts of one edge (above or left) for a plane, in 4x4 units.
#[derive(Clone, Default)]
struct EdgeContext {
    level: Vec<u8>,
    dc: Vec<u8>,
}

/// State of the restoration filter prediction for a plane.
struct WienerBank {
    filters: [WienerNs; 4],
    ptr: usize,
    size: usize,
}

/// BlockDecoded: which 4x4 units around a superblock are available.
struct DecodedFlags {
    flags: Vec<bool>,
}

impl DecodedFlags {
    /// Superblocks are up to 64 units wide; one unit left and one more superblock
    /// to the right can be asked for.
    const STRIDE: usize = 2 * 64 + 2;

    fn new() -> Self {
        Self { flags: vec![false; Self::STRIDE * 66] }
    }

    fn index(row: isize, col: isize) -> usize {
        (row + 1) as usize * Self::STRIDE + (col + 1) as usize
    }

    fn get(&self, row: isize, col: isize) -> bool {
        self.flags[Self::index(row, col)]
    }

    fn set(&mut self, row: isize, col: isize, value: bool) {
        self.flags[Self::index(row, col)] = value;
    }
}

struct TileParser<'a> {
    seq: &'a SequenceHeader,
    h: &'a FrameHeader,
    out: &'a mut ParsedFrame,
    sym: SymbolDecoder<'a>,
    cdf: Box<ModeCdfs>,
    coef_cdf: Box<CoefCdfs>,

    planes: usize,
    ss: (u32, u32),
    mi_rows: usize,
    mi_cols: usize,
    /// Tile limits in 4x4 units.
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
    /// Superblock size in 4x4 units.
    sb4: usize,

    above: [EdgeContext; 3],
    left: [EdgeContext; 3],
    /// AboveMiSizes and LeftMiSizes for the luma and chroma trees.
    above_sizes: [Vec<BlockSize>; 2],
    left_sizes: [Vec<BlockSize>; 2],
    decoded: [DecodedFlags; 3],
    wiener_banks: [WienerBank; 3],
    current_q_index: i32,
    read_deltas: bool,

    tree: Tree,
    chroma_row: usize,
    chroma_col: usize,
    chroma_size: BlockSize,
    /// State shared by the luma and chroma trees of a 64x64 block.
    sdp: partition::SdpState,

    /// LumaTxSizes, LumaTxMiddle and LumaTxScanOrder.
    luma_tx: Grid<tx_size::LumaTx>,
    level: Box<coefs::Levels>,
    /// EobU
    eob_u: usize,
    /// Residuals of chroma blocks that are reconstructed after parsing.
    saved: residual::ChromaResidual,
}

/// Parses one tile into `out`. `tile` counts in raster order.
pub fn parse_tile(
    seq: &SequenceHeader,
    h: &FrameHeader,
    tile: usize,
    data: &[u8],
    out: &mut ParsedFrame,
) -> Result<()> {
    let tiles = &h.tiles;
    let (row, col) = (tile / tiles.col_starts.len(), tile % tiles.col_starts.len());
    let limits = |starts: &[u32], i: usize, end: u32| {
        let at = |i: usize| starts.get(i).map_or(end, |s| s << tiles.sb_shift) as usize;
        (at(i), at(i + 1))
    };
    let (row_start, row_end) = limits(&tiles.row_starts, row, h.mi_rows);
    let (col_start, col_end) = limits(&tiles.col_starts, col, h.mi_cols);
    let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
    let sb4 = 1 << h.superblock_size.mi_log2();
    // Blocks can extend past the frame up to the end of the superblock.
    let (padded_rows, padded_cols) = (mi_rows.next_multiple_of(sb4), mi_cols.next_multiple_of(sb4));
    let edge = |n: usize| EdgeContext { level: vec![0; n], dc: vec![0; n] };
    let mut cdf = Box::new(DEFAULT_MODE_CDFS.clone());
    if seq.reduced_tx_part_set {
        cdf.tx_partition_type = cdf.tx_partition_type_reduced;
    }
    let coef_set = match h.quant.base_q_idx {
        ..=90 => 0,
        91..=140 => 1,
        141..=190 => 2,
        _ => 3,
    };
    let mut parser = TileParser {
        seq,
        h,
        out,
        sym: SymbolDecoder::new(data, !h.disable_cdf_update),
        cdf,
        coef_cdf: Box::new(DEFAULT_COEF_CDFS[coef_set].clone()),
        planes: if seq.chroma_format == ChromaFormat::Monochrome { 1 } else { 3 },
        ss: seq.chroma_format.subsampling(),
        mi_rows,
        mi_cols,
        row_start,
        row_end,
        col_start,
        col_end,
        sb4,
        above: std::array::from_fn(|_| edge(padded_cols)),
        left: std::array::from_fn(|_| edge(padded_rows)),
        above_sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; padded_cols]),
        left_sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; padded_rows]),
        decoded: std::array::from_fn(|_| DecodedFlags::new()),
        wiener_banks: std::array::from_fn(|plane| WienerBank {
            filters: [std::array::from_fn(|i| {
                let table = usize::from(plane > 0);
                WIENER_NS_TAPS_MIN[table][i] + ((1i8 << WIENER_NS_TAPS_K[table][i]) >> 1)
            }); 4],
            ptr: 0,
            size: 0,
        }),
        current_q_index: h.quant.base_q_idx,
        read_deltas: false,
        tree: Tree::Shared,
        chroma_row: 0,
        chroma_col: 0,
        chroma_size: BlockSize::B4X4,
        sdp: Default::default(),
        luma_tx: Grid::new(padded_rows, padded_cols, Default::default()),
        level: Default::default(),
        eob_u: 0,
        saved: Default::default(),
    };
    parser.decode_tile()?;
    parser.sym.finish()
}

impl TileParser<'_> {
    fn decode_tile(&mut self) -> Result<()> {
        for row in (self.row_start..self.row_end).step_by(self.sb4) {
            for edge in &mut self.left {
                edge.level.fill(0);
                edge.dc.fill(0);
            }
            for sizes in &mut self.left_sizes {
                sizes.fill(BlockSize::B256X256);
            }
            for col in (self.col_start..self.col_end).step_by(self.sb4) {
                self.read_deltas = self.h.delta_q_present;
                self.clear_block_decoded_flags(row, col);
                self.tree = Tree::Shared;
                let size = match self.sb4 {
                    16 => BlockSize::B64X64,
                    32 => BlockSize::B128X128,
                    _ => BlockSize::B256X256,
                };
                self.decode_partition(row, col, size, None, false, true)?;
            }
        }
        Ok(())
    }

    fn clear_block_decoded_flags(&mut self, row: usize, col: usize) {
        for plane in 0..self.planes {
            let (ss_x, ss_y) = self.subsampling(plane);
            let width4 = ((self.col_end - col) >> ss_x) as isize;
            let height4 = ((self.row_end - row) >> ss_y) as isize;
            let rows = (self.sb4 >> ss_y) as isize;
            let flags = &mut self.decoded[plane];
            for y in -1..=rows {
                for x in -1..=((2 * self.sb4) >> ss_x) as isize {
                    flags.set(y, x, y < 0 && x < width4 || x < 0 && y < height4);
                }
            }
            flags.set(rows, -1, false);
        }
    }

    fn subsampling(&self, plane: usize) -> (u32, u32) {
        if plane > 0 {
            self.ss
        } else {
            (0, 0)
        }
    }

    fn is_inside(&self, row: isize, col: isize) -> bool {
        (self.col_start as isize..self.col_end as isize).contains(&col)
            && (self.row_start as isize..self.row_end as isize).contains(&row)
    }

    /// The luma block that covers a unit, if it lies in this tile.
    fn neighbor(&self, row: isize, col: isize) -> Option<&Block> {
        self.is_inside(row, col).then(|| self.luma_block(row as usize, col as usize))
    }

    fn luma_block(&self, row: usize, col: usize) -> &Block {
        &self.out.blocks[self.out.block_map[0].at(row, col) as usize]
    }
}

/// Positions in the arrays of a frame are stored as 32 bits.
fn to_index(position: usize) -> Result<u32> {
    u32::try_from(position).map_err(|_| Error::Unsupported("tile data too large"))
}
