//! Parsing of tile data, sections 5.20.2 to 5.20.10.
//!
//! Names follow the specification.
mod coefs;
mod filters;
mod inter;
mod intrabc;
mod modes;
mod partition;
mod residual;
mod tx_size;

use crate::block::*;
use crate::frame::{WienerNs, WIENER_NS_TAPS_K, WIENER_NS_TAPS_MIN};
use crate::symbol::SymbolDecoder;
use crate::tables::cdf::{CoefCdfs, ModeCdfs, MvCdfs};
use crate::{Cdfs, ChromaFormat, Error, FrameHeader, Result, SequenceHeader, TileData};
use std::ops::Range;
use std::sync::Arc;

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

    fn fill(&mut self, rows: Range<isize>, cols: Range<isize>, value: bool) {
        for row in rows {
            self.flags[Self::index(row, cols.start)..Self::index(row, cols.end)].fill(value);
        }
    }
}

/// Luma units that chroma refers to later in the same block.
#[derive(Clone, Debug, Default)]
pub(crate) struct Scratch {
    luma_tx: Grid<tx_size::LumaTx>,
    tx_types: Grid<u8>,
}

/// What all tiles of a frame have in common.
pub(crate) struct TileContext {
    pub seq: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    /// CDFs at the start of each tile.
    pub cdfs: Cdfs,
    /// PrevSegmentIds; `None` if all are zero.
    pub previous_segment_ids: Option<Arc<Grid<u8>>>,
    /// The ccso_blk values of another frame, for the planes that reuse them.
    pub ccso_blocks: [Option<Arc<[Grid<bool>; 3]>>; 3],
}

struct TileParser<'a> {
    cx: &'a TileContext,
    seq: &'a SequenceHeader,
    h: &'a FrameHeader,
    out: &'a mut ParsedFrame,
    sym: SymbolDecoder<'a>,
    cdf: Box<ModeCdfs>,
    mv_cdf: Box<[MvCdfs; 2]>,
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
    /// AboveSegPredContext and LeftSegPredContext
    above_seg_pred: Vec<bool>,
    left_seg_pred: Vec<bool>,
    decoded: [DecodedFlags; 3],
    wiener_banks: [WienerBank; 3],
    current_q_index: i32,
    read_deltas: bool,
    /// BruTileActive, or true if the frame does not use backward reference updates
    active: bool,
    /// Whether bru_mode is BRU_ACTIVE. The other superblocks are copies.
    superblock_active: bool,

    tree: Tree,
    /// RegionType is INTRA_REGION
    intra_region: bool,
    chroma_row: usize,
    chroma_col: usize,
    chroma_size: BlockSize,
    /// State shared by the luma and chroma trees of a 64x64 block.
    sdp: partition::SdpState,
    /// Known results of `allowed_partitions`, or 0, by size and state of the parser.
    partitions: [[u16; 24]; BlockSize::COUNT],

    /// LumaTxSizes, LumaTxMiddle and LumaTxScanOrder.
    luma_tx: Grid<tx_size::LumaTx>,
    /// TxTypes
    tx_types: Grid<u8>,
    level: Box<coefs::Levels>,
    found: Box<coefs::FoundList>,
    /// EobU
    eob_u: usize,
    /// Residuals of chroma blocks that are reconstructed after parsing.
    saved: residual::ChromaResidual,
}

/// Parses one tile into `out`. `tile` counts in raster order. Returns the CDFs
/// at the end of the tile.
pub(crate) fn parse_tile(
    cx: &TileContext,
    tile: usize,
    coded: TileData,
    out: &mut ParsedFrame,
) -> Result<Cdfs> {
    let (seq, h) = (&*cx.seq, &*cx.header);
    let [rows, cols] = h.tiles.bounds(tile, h.mi_rows, h.mi_cols);
    let (mi_rows, mi_cols) = (h.mi_rows as usize, h.mi_cols as usize);
    let sb4 = 1 << h.superblock_size.mi_log2();
    // Blocks can extend past the frame up to the end of the superblock.
    let padded = |size: usize| size.next_multiple_of(sb4);
    let (padded_rows, padded_cols) = (padded(mi_rows), padded(mi_cols));
    let edge = |n: usize| EdgeContext { level: vec![0; n], dc: vec![0; n] };
    let Cdfs { modes, mvs, coefs } = cx.cdfs.clone();
    let Scratch { mut luma_tx, mut tx_types } = std::mem::take(&mut out.scratch);
    if (luma_tx.rows, luma_tx.cols) != (padded_rows, padded_cols) {
        luma_tx.reset(padded_rows, padded_cols, Default::default());
        tx_types.reset(padded_rows, padded_cols, 0);
    }
    let (start, size) = ((rows.start, cols.start), (padded(rows.len()), padded(cols.len())));
    luma_tx.fill(start, size, Default::default());
    tx_types.fill(start, size, 0);
    let mut parser = TileParser {
        cx,
        seq,
        h,
        out,
        sym: SymbolDecoder::new(coded.data, !h.disable_cdf_update),
        cdf: modes,
        mv_cdf: mvs,
        coef_cdf: coefs,
        planes: if seq.chroma_format == ChromaFormat::Monochrome { 1 } else { 3 },
        ss: seq.chroma_format.subsampling(),
        mi_rows,
        mi_cols,
        row_start: rows.start,
        row_end: rows.end,
        col_start: cols.start,
        col_end: cols.end,
        sb4,
        above: std::array::from_fn(|_| edge(padded_cols)),
        left: std::array::from_fn(|_| edge(padded_rows)),
        above_sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; padded_cols]),
        left_sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; padded_rows]),
        above_seg_pred: vec![false; padded_cols],
        left_seg_pred: vec![false; padded_rows],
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
        active: coded.active,
        superblock_active: true,
        tree: Tree::Shared,
        intra_region: false,
        chroma_row: 0,
        chroma_col: 0,
        chroma_size: BlockSize::B4X4,
        sdp: Default::default(),
        partitions: [[0; 24]; BlockSize::COUNT],
        luma_tx,
        tx_types,
        level: Default::default(),
        found: Box::new([Default::default(); 32 * 32]),
        eob_u: 0,
        saved: Default::default(),
    };
    parser.decode_tile()?;
    if !h.inter.as_ref().is_some_and(|inter| inter.is_copy) {
        parser.sym.finish()?;
    }
    parser.out.scratch = Scratch { luma_tx: parser.luma_tx, tx_types: parser.tx_types };
    Ok(Cdfs { modes: parser.cdf, mvs: parser.mv_cdf, coefs: parser.coef_cdf })
}

impl TileParser<'_> {
    fn decode_tile(&mut self) -> Result<()> {
        for row in (self.row_start..self.row_end).step_by(self.sb4) {
            for edge in &mut self.left {
                edge.level.fill(0);
                edge.dc.fill(0);
            }
            self.left_seg_pred.fill(false);
            for sizes in &mut self.left_sizes {
                sizes.fill(BlockSize::B256X256);
            }
            for col in (self.col_start..self.col_end).step_by(self.sb4) {
                self.read_deltas = self.h.delta_q_present;
                self.clear_block_decoded_flags(row, col);
                self.read_bru_mode(row, col);
                self.tree = Tree::Shared;
                let size = match self.sb4 {
                    16 => BlockSize::B64X64,
                    32 => BlockSize::B128X128,
                    _ => BlockSize::B256X256,
                };
                let extended_sdp = self.seq.enable_extended_sdp && self.is_inter_frame();
                self.decode_partition(row, col, size, None, (false, true), extended_sdp)?;
            }
        }
        Ok(())
    }

    /// Reads bru_mode.
    fn read_bru_mode(&mut self, row: usize, col: usize) {
        /// BRU_ACTIVE. The others are BRU_INACTIVE and BRU_SUPPORT, which only differ in
        /// the constraints on what is next to them.
        const ACTIVE: usize = 2;
        if self.h.inter.as_ref().is_none_or(|inter| inter.copied_ref.is_none()) {
            return;
        }
        self.superblock_active = self.active && self.sym.symbol(&mut self.cdf.bru_mode) == ACTIVE;
        let size = self.sb4 / 16;
        self.out.active.fill((row / 16, col / 16), (size, size), self.superblock_active);
    }

    fn clear_block_decoded_flags(&mut self, row: usize, col: usize) {
        for plane in 0..self.planes {
            let (ss_x, ss_y) = self.subsampling(plane);
            let width4 = ((self.col_end - col) >> ss_x) as isize;
            let height4 = ((self.row_end - row) >> ss_y) as isize;
            let rows = (self.sb4 >> ss_y) as isize;
            let flags = &mut self.decoded[plane];
            let cols = ((2 * self.sb4) >> ss_x) as isize;
            flags.fill(-1..rows + 1, -1..cols + 1, false);
            flags.fill(-1..0, -1..width4.min(cols + 1), true);
            flags.fill(0..height4.min(rows), -1..0, true);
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
