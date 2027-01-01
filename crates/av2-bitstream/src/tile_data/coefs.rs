//! Coefficient and transform type syntax, sections 5.20.7.27 to 5.20.8.3, and
//! dequantization, section 7.14.4.
use super::*;
use crate::tables::lookup::*;
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::tables::quant::{QM_OFFSET, QUANTIZER_MATRIX};
use av2_dsp::transform::TxSize;

// Values of TxType that need special treatment.
const DCT_DCT: u8 = 0;
const ADST_ADST: u8 = 3;
const IDTX: u8 = 9;
const V_DCT: u8 = 10;
const H_DCT: u8 = 11;

pub(crate) const NUM_BASE_LEVELS: u8 = 2;
pub(crate) const LF_NUM_BASE_LEVELS: u8 = 4;
/// NUM_BASE_LEVELS + COEFF_BASE_RANGE + 1
const MAX_LEVEL: u8 = 6;
/// The largest level that symbols with adaptive probabilities can tell, for coefficients that
/// do not hide parity.
#[inline]
pub(crate) fn max_level(low: bool, chroma: bool) -> u8 {
    match (low, chroma) {
        (false, _) => MAX_LEVEL,
        (true, false) => MAX_LEVEL + LF_NUM_BASE_LEVELS - NUM_BASE_LEVELS,
        (true, true) => LF_NUM_BASE_LEVELS + 1,
    }
}

/// PHTHRESH
pub const PARITY_HIDING_THRESHOLD: usize = 4;

/// What a level adds to the parity that is not coded
pub fn hidden_parity(level: u32) -> u32 {
    level.min(MAX_LEVEL.into()) & 1
}
/// Longest Golomb prefix that a conforming stream can contain.
const MAX_GOLOMB_LENGTH: u32 = 20;

const TCQ_NEXT_STATE: [[u8; 2]; 8] =
    [[0, 4], [4, 0], [1, 5], [5, 1], [6, 2], [2, 6], [7, 3], [3, 7]];

/// Tx_Type_Inv_Long[is_long_side_dct][tall]
const TX_TYPE_INV_LONG: [[[u8; 4]; 2]; 2] =
    [[[10, 12, 14, IDTX], [11, 13, 15, IDTX]], [[DCT_DCT, 1, 4, 11], [DCT_DCT, 2, 5, 10]]];

/// Tx_Type_In_Set_Intra, one bit per transform type.
const TX_TYPES_IN_SET: [u16; 7] = [0x0001, 0x0813, 0x0425, 0x5e13, 0xae25, 0xffff, 0xffff];

/// Tx_Type_In_Set_Inter
const INTER_TX_TYPES_IN_SET: [u16; 9] =
    [0x0001, 0x0813, 0x0425, 0x5e13, 0xae25, 0xffff, 0x0fff, 0x0201, 0x0e01];
/// Tx_Type_Inter_Inv_Set1 and Tx_Type_Inter_Inv_Set2
const INTER_TX_TYPES: [u8; 16] = [9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 4, 5, 3, 6, 7, 8];
const INTER_TX_TYPES_16X16: [u8; 12] = [9, 10, 11, 0, 1, 2, 4, 5, 3, 6, 7, 8];

/// Result of get_tx_set(), with the values of the specification.
const TX_SET_DCTONLY: usize = 0;
const TX_SET_WIDE_64: usize = 1;
const TX_SET_HIGH_64: usize = 2;
const TX_SET_WIDE_32: usize = 3;
const TX_SET_HIGH_32: usize = 4;
const TX_SET_INTRA_1: usize = 5;
const TX_SET_INTRA_2: usize = 6;
const TX_SET_INTER_1: usize = 5;
const TX_SET_INTER_2: usize = 6;
const TX_SET_DCT_IDTX: usize = 7;
const TX_SET_DCT_IDTX_IDDCT: usize = 8;

/// A parsed transform block.
#[derive(Clone, Copy, Default)]
pub(super) struct Residual {
    /// Start of the coefficients in [`ParsedFrame::coefs`]; `None` if all are zero.
    pub coefs: Option<CoefRange>,
    pub tx_type: u8,
    pub sec_tx_type: u8,
    pub stx_set: u8,
}

/// The Level array, with a border of zeros below and to the right.
pub(super) struct Levels([u8; Levels::STRIDE * Levels::STRIDE + 1]);

impl Default for Levels {
    fn default() -> Self {
        Self([0; Self::STRIDE * Self::STRIDE + 1])
    }
}

impl Levels {
    const STRIDE: usize = 32 + 4;

    /// Sum of the neighbors at a fixed number of `offsets`, each limited to `max`.
    #[inline(always)]
    fn sum_fixed<const N: usize>(
        &self,
        row: usize,
        col: usize,
        offsets: &[[u8; 2]; N],
        max: u8,
    ) -> usize {
        // One check of the position is enough, because offsets are at most 4.
        let start = row * Self::STRIDE + col;
        let near: &[u8; 4 * Self::STRIDE + 1] =
            self.0[start..][..4 * Self::STRIDE + 1].try_into().expect("same length");
        let mut sum = 0u8;
        for o in offsets {
            sum += near[usize::from(o[0]) * Self::STRIDE + usize::from(o[1])].min(max);
        }
        usize::from(sum)
    }

    /// Sum of the left and the above level, each limited to `max`.
    fn sum_before(&self, row: usize, col: usize, max: u8) -> usize {
        let at = |row: usize, col: usize| usize::from(self.get(row, col).min(max));
        let left = if col > 0 { at(row, col - 1) } else { 0 };
        left + if row > 0 { at(row - 1, col) } else { 0 }
    }

    #[inline]
    fn get(&self, row: usize, col: usize) -> u8 {
        self.0[row * Self::STRIDE + col]
    }

    #[inline]
    fn set(&mut self, row: usize, col: usize, level: u8) {
        self.0[row * Self::STRIDE + col] = level;
    }

    /// Clears the first `h` rows with one fill: the columns beyond the coefficients were
    /// never written, and the rows are stored one after the other.
    fn clear(&mut self, h: usize) {
        self.0[..h * Self::STRIDE].fill(0);
    }
}

/// get_tx_set(). `reduced` is reducedTxSet.
fn tx_set(size: TxSize, is_inter: bool, reduced: u8) -> usize {
    let (sqr, sqr_up) = (TX_SIZE_SQR[size.index()], TX_SIZE_SQR_UP[size.index()]);
    let (w, h) = size.dims();
    match (sqr, sqr_up) {
        (3, 3) if is_inter => TX_SET_DCT_IDTX,
        (3.., 3..) => TX_SET_DCTONLY,
        (_, 4..) if w > h => TX_SET_WIDE_64,
        (_, 4..) => TX_SET_HIGH_64,
        (_, 3) if w > h => TX_SET_WIDE_32,
        (_, 3) => TX_SET_HIGH_32,
        _ if is_inter => match reduced {
            1 | 2 => TX_SET_DCT_IDTX,
            3 => TX_SET_DCT_IDTX_IDDCT,
            _ if sqr == 2 => TX_SET_INTER_2,
            _ => TX_SET_INTER_1,
        },
        // Nothing is read for intra blocks if reduced_tx_set is 2.
        _ if reduced != 0 => TX_SET_INTRA_2,
        _ => TX_SET_INTRA_1,
    }
}

/// The transform types that a luma block can have, and the symbols for each. `intra` are the mode
/// and the angle of a block with intra prediction. For frames without reduced transform sets.
pub fn transform_types(size: TxSize, intra: Option<(u8, i8)>) -> Vec<(u8, [Option<u8>; 2])> {
    let (w, h) = size.dims();
    let numbered = |types: &[u8]| -> Vec<_> {
        (0..).zip(types).map(|(i, &tx_type)| (tx_type, [Some(i), None])).collect()
    };
    // Two groups with a flag before the index
    let grouped = |types: &[u8]| -> Vec<_> {
        let symbols = |i: u8| [Some(i / 8), Some(i % 8)];
        (0..).zip(types).map(|(i, &tx_type)| (tx_type, symbols(i))).collect()
    };
    let set = tx_set(size, intra.is_none(), 0);
    match (set, intra) {
        (TX_SET_DCTONLY, _) => vec![(DCT_DCT, [None; 2])],
        (TX_SET_DCT_IDTX, _) => numbered(&[IDTX, DCT_DCT]),
        (TX_SET_WIDE_64 | TX_SET_HIGH_64, _) => numbered(&TX_TYPE_INV_LONG[1][usize::from(h > w)]),
        (TX_SET_WIDE_32 | TX_SET_HIGH_32, _) => {
            let types = |dct: u8| {
                let types = TX_TYPE_INV_LONG[usize::from(dct)][usize::from(h > w)];
                (0..).zip(types).map(move |(i, tx_type)| (tx_type, [Some(dct), Some(i)]))
            };
            types(1).chain(types(0)).collect()
        }
        (_, Some((y_mode, angle_delta))) => {
            let dir = mode::angle(y_mode, angle_delta)
                .map_or(y_mode, |angle| mode::wide_angle(y_mode, (w, h), angle).0);
            numbered(&MD_IDX_TO_TYPE[usize::from(SIZE_CLASS[size.index()])][usize::from(dir)])
        }
        (TX_SET_INTER_2, None) => grouped(&INTER_TX_TYPES_16X16),
        _ => grouped(&INTER_TX_TYPES),
    }
}

/// Reads the Golomb coded part of a coefficient, read_quant() without the base.
fn read_high_range<S: Symbols>(sym: &mut S, predicted: u32) -> Result<u32> {
    let m = predicted.max(1).ilog2().clamp(1, 6);
    let max = (m + 4).min(6);
    let mut q = 0;
    while q < max && !sym.bit() {
        q += 1;
    }
    if q < max {
        return Ok((q << m) + sym.literal(m));
    }
    let mut length = 0;
    while !sym.bit() {
        length += 1;
        if length > MAX_GOLOMB_LENGTH {
            return Err(Error::Invalid("golomb_length_bit"));
        }
    }
    let k = m + 1;
    let length = length + k;
    Ok((q << m) + (1 << length) - (1 << k) + sym.literal(length))
}

impl<S: Symbols> TileParser<'_, S> {
    /// coeffs() for the transform block at (`y4`, `x4`), in units of the plane.
    pub(super) fn coeffs(
        &mut self,
        b: &Block,
        plane: usize,
        (y4, x4): (usize, usize),
        size: TxSize,
    ) -> Result<Residual> {
        let (w, h) = size.dims();
        let (ss_x, ss_y) = self.subsampling(plane);
        // The parts of the edges inside the frame, then all of them.
        let above = x4..(x4 + w / 4).min(self.mi_cols >> ss_x);
        let left = y4..(y4 + h / 4).min(self.mi_rows >> ss_y);
        let above_all = x4..(x4 + w / 4).min(self.above[plane].values.len());
        let left_all = y4..(y4 + h / 4).min(self.left[plane].values.len());
        let sqr = usize::from(TX_SIZE_SQR[size.index()]);
        let size_ctx = (sqr + usize::from(TX_SIZE_SQR_UP[size.index()]) + 1) >> 1;

        let above_level = self.above[plane].or_level(above.clone());
        let left_level = self.left[plane].or_level(left.clone());
        let all_zero = if plane == 0 {
            let ctx = if b.fsc_mode && self.seq.enable_fsc {
                9
            } else if (b.size.width(), b.size.height()) == (w, h) {
                0
            } else {
                usize::from(above_level.min(4) + left_level.min(4) + 3) >> 1
            };
            self.sym.flag(
                &mut self.coef_cdf.txb_skip[usize::from(b.is_inter || b.fsc_mode)][size_ctx][ctx],
            )
        } else {
            let above = above_level != 0 || self.above[plane].any_dc(above.clone());
            let left = left_level != 0 || self.left[plane].any_dc(left.clone());
            let ctx = usize::from(above) + usize::from(left);
            if plane == 1 {
                let kind = usize::from(b.is_inter || b.fsc_mode);
                self.sym.flag(&mut self.coef_cdf.txb_skip[kind][size_ctx][ctx + 6])
            } else {
                let block = b.chroma_mi_size.subsampled(self.ss);
                let larger = block.is_some_and(|s| s.width() * s.height() > w * h);
                let ctx = ctx + 3 * usize::from(larger) + 6 * usize::from(self.eob_u != 0);
                self.sym.flag(&mut self.coef_cdf.v_txb_skip[ctx])
            }
        };
        if all_zero {
            if plane == 1 {
                self.eob_u = 0;
                self.saved.cctx_type = 0;
            } else if plane == 0 {
                self.tx_types.fill((y4, x4), (h / 4, w / 4), DCT_DCT);
            }
            self.above[plane].fill(above_all, 0, 0);
            self.left[plane].fill(left_all, 0, 0);
            return Ok(Residual::default());
        }

        let eob = self.read_eob(plane, b.is_inter, size);
        let mut residual = Residual::default();
        if plane == 0 {
            self.transform_type(b, size, eob, &mut residual);
            self.tx_types.fill((y4, x4), (h / 4, w / 4), residual.tx_type);
        } else {
            residual.tx_type = self.chroma_tx_type(b, (y4, x4), size);
        }
        if plane == 1 {
            let chroma = b.chroma_mi_size.subsampled(self.ss).unwrap_or(BlockSize::B4X4);
            self.saved.cctx_type = if (b.is_inter || eob != 1) && self.is_cctx_allowed(b, chroma) {
                self.sym.symbol(&mut self.cdf.cctx_type) as u8
            } else {
                0
            };
            self.eob_u = eob;
        }

        let tx_type = residual.tx_type;
        let class = TxClass::new(tx_type);
        let (tw, th) = size.coded_dims();
        let scan = scan(tw.ilog2(), th.ilog2(), class);
        let use_fsc =
            self.seq.enable_fsc && tx_type == IDTX && plane == 0 && (b.fsc_mode || b.is_inter);
        let use_tcq =
            self.h.allow_tcq && plane == 0 && !b.lossless && class == TxClass::TwoD && !use_fsc;
        let start = self.out.coefs.len();
        let quant = self.dequantizer(b, plane, size, tx_type, use_tcq);

        let ((cul_level, dc_category), (columns, rows)) = if use_fsc {
            let bob = scan.len() - eob;
            let result = self.fsc_coefs(size_ctx.min(2), scan, bob, tw, start)?;
            // Dequantize the coefficients where they are stored. There is no quantizer
            // matrix for an identity transform, so only the first one needs its position.
            let coefs = &mut self.out.coefs[start..];
            for (i, value) in coefs.iter_mut().enumerate() {
                if *value != 0 {
                    *value = quant.apply_plain(i == 0, value.unsigned_abs(), *value < 0);
                }
            }
            result
        } else {
            let edges =
                [&self.above[plane].values[above.clone()], &self.left[plane].values[left.clone()]];
            let sum = |n: u8| {
                edges
                    .iter()
                    .map(|e| e.iter().filter(|&&v| v >> 8 == u16::from(n)).count())
                    .sum::<usize>()
            };
            let dc_sign_ctx = match sum(1).cmp(&sum(2)) {
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => 2,
            };
            let hiding = self.h.allow_parity_hiding && !b.lossless && plane == 0 && tx_type != IDTX;
            let area = tw * th;
            let block =
                Regular { plane, class, size_ctx, dc_sign_ctx, use_tcq, hiding, tw, area, quant };
            self.regular_coefs(&block, &scan[..eob])?
        };
        self.above[plane].fill(above_all, cul_level, dc_category);
        self.left[plane].fill(left_all, cul_level, dc_category);
        self.level.clear(rows);
        let (columns, rows) = (columns as u8, rows as u8);
        residual.coefs = Some(CoefRange { start: to_index(start)?, columns, rows });
        Ok(residual)
    }

    fn read_eob(&mut self, plane: usize, is_inter: bool, size: TxSize) -> usize {
        let ctx = if plane > 0 { 2 } else { usize::from(is_inter) };
        let (w, h) = size.coded_dims();
        let (sym, cdf) = (&mut self.sym, &mut self.coef_cdf);
        // The last symbol of the large sizes covers several classes.
        let extended = |sym: &mut S, symbol: usize, bits: u32| {
            if symbol == 7 { 8 + sym.literal(bits) as usize } else { symbol + 1 }
        };
        let class = match (w * h).ilog2() {
            4 => sym.symbol(&mut cdf.eob_pt_16[ctx]) + 1,
            5 => sym.symbol(&mut cdf.eob_pt_32[ctx]) + 1,
            6 => sym.symbol(&mut cdf.eob_pt_64[ctx]) + 1,
            7 => sym.symbol(&mut cdf.eob_pt_128[ctx]) + 1,
            8 => {
                let symbol = sym.symbol(&mut cdf.eob_pt_256[ctx]);
                extended(sym, symbol, 1)
            }
            9 => {
                let symbol = sym.symbol(&mut cdf.eob_pt_512[ctx]);
                extended(sym, symbol, 2)
            }
            _ => {
                let symbol = sym.symbol(&mut cdf.eob_pt_1024[ctx]);
                extended(sym, symbol, 2)
            }
        };
        let mut eob = if class < 2 { class } else { (1 << (class - 2)) + 1 };
        if class >= 3 {
            eob += usize::from(sym.flag(&mut cdf.eob_extra)) << (class - 3);
            eob += sym.literal(class as u32 - 3) as usize;
        }
        // Some values of the extra bits lie outside the block.
        eob.min(w * h)
    }

    /// transform_type()
    fn transform_type(&mut self, b: &Block, size: TxSize, eob: usize, out: &mut Residual) {
        let (w, h) = size.dims();
        let sqr = usize::from(TX_SIZE_SQR[size.index()]);
        let set = tx_set(size, b.is_inter, self.h.reduced_tx_set);
        out.tx_type = if b.fsc_mode {
            IDTX
        } else if b.is_inter {
            self.inter_tx_type(b, size, set, eob)
        } else if eob == 1 || b.lossless || self.h.reduced_tx_set == 2 {
            DCT_DCT
        } else {
            match set {
                TX_SET_DCTONLY => DCT_DCT,
                TX_SET_WIDE_64 | TX_SET_HIGH_64 | TX_SET_WIDE_32 | TX_SET_HIGH_32 => {
                    let short = matches!(set, TX_SET_WIDE_32 | TX_SET_HIGH_32);
                    let long_side_dct = !short || self.sym.flag(&mut self.cdf.is_long_side_dct[0]);
                    let index = self.sym.symbol(&mut self.cdf.intra_tx_type_long[sqr]);
                    TX_TYPE_INV_LONG[usize::from(long_side_dct)][usize::from(h > w)][index]
                }
                _ => {
                    let index = if set == TX_SET_INTRA_1 {
                        self.sym.symbol(&mut self.cdf.intra_tx_type_set1[sqr])
                    } else {
                        self.sym.symbol(&mut self.cdf.intra_tx_type_set2[sqr])
                    };
                    let delta = [0, 1, -1, 0][usize::from(b.mrl_index)];
                    let dir = mode::angle(b.y_mode, b.angle_delta_y).map_or(b.y_mode, |angle| {
                        mode::wide_angle(b.y_mode, (w, h), angle + delta).0
                    });
                    MD_IDX_TO_TYPE[usize::from(SIZE_CLASS[size.index()])][usize::from(dir)][index]
                }
            }
        };
        let cdf = &mut self.cdf;
        let large = w >= 8 && h >= 8;
        let max_eob = match (large, w * h, out.tx_type) {
            (false, ..) => 8,
            (true, 64, _) | (true, _, ADST_ADST) => 20,
            _ => 32,
        };
        let allowed = if b.is_inter {
            self.seq.enable_inter_ist && eob > 3 && out.tx_type == DCT_DCT && w >= 16 && h >= 16
        } else {
            self.seq.enable_intra_ist && eob != 1
        };
        if allowed
            && eob <= max_eob
            && !b.lossless
            && matches!(out.tx_type, ADST_ADST | DCT_DCT)
            && b.y_mode != mode::PAETH
        {
            out.sec_tx_type =
                self.sym.symbol(&mut cdf.sec_tx_type[usize::from(b.is_inter)][sqr]) as u8;
            if out.sec_tx_type != 0 && !b.is_inter {
                out.stx_set = if out.tx_type == ADST_ADST && large {
                    self.sym.symbol(&mut cdf.most_probable_stx_set_adst) as u8
                } else {
                    self.sym.symbol(&mut cdf.most_probable_stx_set) as u8
                };
            }
        }
    }

    /// The part of transform_type() for inter blocks.
    fn inter_tx_type(&mut self, b: &Block, size: TxSize, set: usize, eob: usize) -> u8 {
        let (w, h) = size.dims();
        let (sym, cdf) = (&mut self.sym, &mut *self.cdf);
        if b.lossless {
            let identity = size != TxSize::TX_4X4 || sym.flag(&mut cdf.lossless_inter_tx_type);
            return if identity { IDTX } else { DCT_DCT };
        }
        let sqr = usize::from(TX_SIZE_SQR[size.index()]);
        let (row, col) = ((eob - 1) / w.min(32), (eob - 1) % w.min(32));
        let ctx = match row + col {
            0 | 1 => 1,
            diagonal if diagonal > w.min(32) + h.min(32) - 4 => 2,
            _ => 0,
        };
        match set {
            TX_SET_DCTONLY => DCT_DCT,
            TX_SET_INTER_1 => {
                let index = if sym.flag(&mut cdf.inter_tx_type_set1[ctx][sqr]) {
                    8 + sym.symbol(&mut cdf.inter_tx_type_offset_set1[ctx])
                } else {
                    sym.symbol(&mut cdf.inter_tx_type_index_set1[ctx])
                };
                INTER_TX_TYPES[index]
            }
            TX_SET_INTER_2 => {
                let index = if sym.flag(&mut cdf.inter_tx_type_set2[ctx]) {
                    8 + sym.symbol(&mut cdf.inter_tx_type_offset_set2[ctx])
                } else {
                    sym.symbol(&mut cdf.inter_tx_type_index_set2[ctx])
                };
                INTER_TX_TYPES_16X16[index]
            }
            TX_SET_DCT_IDTX => {
                [IDTX, DCT_DCT][usize::from(sym.flag(&mut cdf.inter_tx_type_set3[ctx][sqr]))]
            }
            TX_SET_DCT_IDTX_IDDCT => {
                [DCT_DCT, V_DCT, H_DCT, IDTX][sym.symbol(&mut cdf.inter_tx_type_set4[ctx][sqr])]
            }
            _ => {
                let short = matches!(set, TX_SET_WIDE_32 | TX_SET_HIGH_32);
                let long_side_dct = !short || sym.flag(&mut cdf.is_long_side_dct[1]);
                let index = sym.symbol(&mut cdf.inter_tx_type_long[ctx][sqr]);
                TX_TYPE_INV_LONG[usize::from(long_side_dct)][usize::from(h > w)][index]
            }
        }
    }

    /// compute_tx_type() for the chroma transform block at (`y4`, `x4`).
    fn chroma_tx_type(&self, b: &Block, (y4, x4): (usize, usize), size: TxSize) -> u8 {
        if b.is_inter {
            let (row, col) = (usize::from(b.mi_row), usize::from(b.mi_col));
            let at = (row.max(y4 << self.ss.1), col.max(x4 << self.ss.0));
            let luma = self.tx_types.at(at.0, at.1);
            if b.lossless {
                let one_block = (self.chroma_row, self.chroma_col) == (row, col);
                return if size != TxSize::TX_4X4
                    || self.luma_tx.at(at.0, at.1).size != TxSize::TX_4X4
                {
                    IDTX
                } else if one_block {
                    luma
                } else {
                    self.tx_types.at(row, col)
                };
            }
            let set = tx_set(size, true, u8::from(self.seq.enable_chroma_dctonly));
            let allowed = INTER_TX_TYPES_IN_SET[set] >> luma & 1 != 0;
            return if allowed && !self.seq.enable_chroma_dctonly { luma } else { DCT_DCT };
        }
        if b.lossless {
            let fsc = if b.has_luma {
                b.fsc_mode
            } else {
                self.luma_block(self.chroma_row, self.chroma_col).fsc_mode
            };
            return if fsc { IDTX } else { DCT_DCT };
        }
        if self.seq.enable_chroma_dctonly {
            return DCT_DCT;
        }
        let dir = mode::angle(b.uv_mode, b.angle_delta_uv)
            .map_or(b.uv_mode, |angle| mode::wide_angle(b.uv_mode, size.dims(), angle).0);
        let tx_type = MODE_TO_TXFM[usize::from(dir)];
        let allowed = TX_TYPES_IN_SET[tx_set(size, false, 0)] >> tx_type & 1 != 0;
        if allowed { tx_type } else { DCT_DCT }
    }

    /// The part of coeffs() for useFsc. Returns culLevel and dcCategory, then the number
    /// of columns and rows of the smallest rectangle around the coefficients, which is
    /// what is stored, as for the other blocks.
    fn fsc_coefs(
        &mut self,
        size_ctx: usize,
        scan: &[u16],
        bob: usize,
        tw: usize,
        start: usize,
    ) -> Result<RegularResult> {
        let (sym, cdf, level) = (&mut self.sym, &mut self.coef_cdf, &mut self.level);
        let w_log2 = tw.ilog2();
        let split = |pos: u16| (usize::from(pos >> w_log2), usize::from(pos) & (tw - 1));
        let (mut rows, mut columns) = (0, 0);
        for (i, &pos) in scan[bob..].iter().enumerate() {
            let (row, col) = split(pos);
            let mut value = if i == 0 {
                let ctx = usize::from(bob > scan.len() >> 3) + usize::from(bob > scan.len() >> 2);
                sym.symbol(&mut cdf.coeff_base_bob[size_ctx][ctx]) as u8 + 1
            } else {
                let ctx = level.sum_before(row, col, 3);
                sym.symbol(&mut cdf.coeff_base_idtx[size_ctx][ctx]) as u8
            };
            if value > NUM_BASE_LEVELS {
                let ctx = level.sum_before(row, col, 5).min(6);
                value += sym.symbol(&mut cdf.coeff_br_idtx[size_ctx][ctx]) as u8;
            }
            level.set(row, col, value);
            if value != 0 {
                rows = rows.max(row + 1);
                columns = columns.max(col + 1);
            }
        }
        self.out.coefs.resize(start + rows * columns, 0);
        let quants = &mut self.out.coefs[start..];
        let mut average = 0;
        let mut cul_level = 0;
        let mut dc_category = 0;
        // Only the positions from bob on have a level.
        for &pos in &scan[bob..] {
            let (row, col) = split(pos);
            let value = level.get(row, col);
            if value == 0 {
                continue;
            }
            let pos = usize::from(pos);
            let at = row * columns + col;
            let sign_at = |available: bool, back: usize| {
                if available { quants[at - back].signum() } else { 0 }
            };
            let sum = sign_at(col > 0, 1)
                + sign_at(row > 0, columns)
                + sign_at(row > 0 && col > 0, columns + 1);
            let mut ctx = match sum {
                3 => 5,
                -3 => 6,
                1.. => 1,
                0 => 0,
                _ => 2,
            };
            if value > 3 && ctx != 0 {
                ctx += 2;
            }
            let sign = sym.flag(&mut cdf.idtx_sign[size_ctx][ctx]);
            let mut quant = u32::from(value);
            if value >= MAX_LEVEL {
                let high = read_high_range(sym, average)?;
                average = (high + average) >> 1;
                quant += high;
            }
            if pos == 0 {
                dc_category = if sign { 1 } else { 2 };
            }
            cul_level = (cul_level + quant).min(4);
            quants[at] = if sign { -(quant as i32) } else { quant as i32 };
        }
        Ok(((cul_level as u8, dc_category), (columns, rows)))
    }

    /// The part of coeffs() without useFsc.
    fn regular_coefs(&mut self, block: &Regular, scan: &[u16]) -> Result<RegularResult> {
        // Separate code for the most common kinds of blocks saves many branches.
        match (block.plane, block.class) {
            (0, TxClass::TwoD) => self.coefs_of_kind::<true, true>(block, scan),
            (_, TxClass::TwoD) => self.coefs_of_kind::<false, true>(block, scan),
            (0, _) => self.coefs_of_kind::<true, false>(block, scan),
            _ => self.coefs_of_kind::<false, false>(block, scan),
        }
    }

    fn coefs_of_kind<const LUMA: bool, const TWO_D: bool>(
        &mut self,
        block: &Regular,
        scan: &[u16],
    ) -> Result<RegularResult> {
        let &Regular { plane, class, size_ctx, dc_sign_ctx, use_tcq, hiding, tw, area, .. } = block;
        let plane = if LUMA { 0 } else { plane.max(1) };
        let class = if TWO_D { TxClass::TwoD } else { class };
        let (sym, cdf, level) = (&mut self.sym, &mut self.coef_cdf, &mut self.level);
        let found = &mut *self.found;
        let mut count = 0;
        // Most blocks only have coefficients in the first rows and columns.
        let (mut rows, mut columns) = (0, 0);
        let w_log2 = tw.ilog2();
        let split = |pos: u16| (usize::from(pos >> w_log2), usize::from(pos) & (tw - 1));
        let two_d = class == TxClass::TwoD;
        let offsets = &SIG_REF_DIFF_OFFSET[class as usize];
        // Fixed-size slices allow full unrolling in the hot coefficient loops.
        let br_first2: &[[u8; 2]; 2] = offsets[..2].try_into().unwrap();
        let br_first3: &[[u8; 2]; 3] = offsets[..3].try_into().unwrap();
        let tail3: &[[u8; 2]; 3] = offsets[2..].try_into().unwrap();
        let chroma_br_3 = two_d || plane == 0;

        let mut tcq_state = 0;
        let mut non_zero = 0;
        let mut parity = 0;
        let mut hidden = false;
        for (c, &pos) in scan.iter().enumerate().rev() {
            let (row, col) = split(pos);
            let low = class.is_low_frequency(row, col, plane);
            let mut value = if c == scan.len() - 1 {
                let ctx = if c == 0 {
                    0
                } else {
                    1 + usize::from(c > area / 8) + usize::from(c > area / 4)
                };
                1 + match (plane > 0, low) {
                    (true, true) => sym.symbol(&mut cdf.coeff_base_lf_eob_uv[ctx]),
                    (true, false) => sym.symbol(&mut cdf.coeff_base_eob_uv[ctx]),
                    (false, true) => sym.symbol(&mut cdf.coeff_base_lf_eob[size_ctx][ctx]),
                    (false, false) => sym.symbol(&mut cdf.coeff_base_eob[size_ctx][ctx]),
                }
            } else {
                let parity_coded = hidden && c == 0;
                let limit = if low && !parity_coded { 5 } else { 3 };
                let mag = if plane > 0 {
                    if chroma_br_3 {
                        level.sum_fixed(row, col, br_first3, limit)
                    } else {
                        level.sum_fixed(row, col, br_first2, limit)
                    }
                } else if two_d {
                    level.sum_fixed(row, col, offsets, limit)
                } else {
                    level.sum_fixed(row, col, br_first2, limit)
                        + level.sum_fixed(row, col, tail3, 3)
                };
                let ctx = (mag + 1) >> 1;
                let tcq = usize::from(tcq_state >> 1 & 1);
                if parity_coded {
                    sym.symbol(&mut cdf.coeff_base_ph[ctx.min(4)])
                } else if plane > 0 {
                    let ctx = ctx.min(3)
                        + if !two_d {
                            8
                        } else if plane == 1 {
                            0
                        } else {
                            4
                        };
                    if low {
                        sym.symbol(&mut cdf.coeff_base_lf_uv[ctx])
                    } else {
                        sym.symbol(&mut cdf.coeff_base_uv[ctx])
                    }
                } else if low {
                    let ctx = match (class, row + col) {
                        (TxClass::TwoD, _) if c == 0 => ctx.min(8),
                        (TxClass::TwoD, ..2) => ctx.min(6) + 9,
                        (TxClass::TwoD, _) => ctx.min(4) + 16,
                        (TxClass::Horz, _) if col == 0 => 21 + ctx.min(6),
                        (TxClass::Vert, _) if row == 0 => 21 + ctx.min(6),
                        _ => 28 + ctx.min(4),
                    };
                    sym.symbol(&mut cdf.coeff_base_lf[size_ctx][ctx][tcq])
                } else {
                    let base = match row + col {
                        _ if !two_d => 15,
                        ..6 => 0,
                        6..8 => 5,
                        _ => 10,
                    };
                    sym.symbol(&mut cdf.coeff_base[size_ctx][ctx.min(4) + base][tcq])
                }
            } as u8;
            let base_levels = if low { LF_NUM_BASE_LEVELS } else { NUM_BASE_LEVELS };
            if value > base_levels && !(low && plane > 0) {
                let sum = if chroma_br_3 {
                    level.sum_fixed(row, col, br_first3, 5)
                } else {
                    level.sum_fixed(row, col, br_first2, 5)
                };
                let mag = ((sum + 1) >> 1).min(6);
                value += if plane > 0 {
                    sym.symbol(&mut cdf.coeff_br_uv[mag.min(3)])
                } else if low {
                    let ctx = if pos == 0 && two_d { mag } else { mag + 7 };
                    sym.symbol(&mut cdf.coeff_br_lf[ctx])
                } else {
                    sym.symbol(&mut cdf.coeff_br[mag])
                } as u8;
            }
            // The remaining bits of a coefficient do not change whether it is even.
            let q0 = use_tcq && tcq_state >> 1 & 1 != 0;
            if use_tcq {
                tcq_state = TCQ_NEXT_STATE[usize::from(tcq_state)][usize::from(value & 1)];
            }
            if hiding && c > 0 && value != 0 {
                parity ^= hidden_parity(value.into());
                non_zero += 1;
                hidden = non_zero >= PARITY_HIDING_THRESHOLD;
            }
            level.set(row, col, value);
            if value != 0 || c == 0 && hidden && parity > 0 {
                found[count] = Found { pos, value, low, q0 };
                count += 1;
                (rows, columns) = (rows.max(row + 1), columns.max(col + 1));
            }
        }

        // Signs and the rest of large coefficients
        let start = self.out.coefs.len();
        self.out.coefs.resize(start + rows * columns, 0);
        let quants = &mut self.out.coefs[start..];
        let mut average = 0;
        let mut cul_level = 0;
        let mut dc_category = 0;
        for &Found { pos, value, low, q0 } in &found[..count] {
            let (row, col) = split(pos);
            let parity_coded = hidden && pos == 0;
            let mut quant = u32::from(value);
            let sign;
            {
                let on_edge = match class {
                    TxClass::TwoD => false,
                    TxClass::Horz => col == 0,
                    TxClass::Vert => row == 0,
                };
                sign = if plane == 0 && pos == 0 {
                    sym.flag(&mut cdf.dc_sign[0][usize::from(hidden)][dc_sign_ctx])
                } else if plane == 0 && on_edge {
                    sym.flag(&mut cdf.dc_sign[0][usize::from(hidden)][0])
                } else {
                    sym.bit()
                };
                let max_level =
                    if parity_coded { NUM_BASE_LEVELS + 1 } else { max_level(low, plane > 0) };
                if value >= max_level - u8::from(use_tcq) {
                    let shift = u32::from(pos == 0 && hidden);
                    let high = read_high_range(sym, average >> shift)?;
                    average = ((high << shift) + average) >> 1;
                    quant += high << u32::from(use_tcq);
                }
                if parity_coded {
                    quant = 2 * quant + parity;
                }
                if pos == 0 {
                    dc_category = if sign { 1 } else { 2 };
                }
                cul_level = (cul_level + quant).min(4);
            }
            if use_tcq {
                quant = (quant * 2).saturating_sub(u32::from(q0));
            }
            quants[row * columns + col] = block.quant.apply(usize::from(pos), quant, sign);
        }
        Ok(((cul_level as u8, dc_category), (columns, rows)))
    }

    /// The parameters of the dequantization process, section 7.14.4.
    fn dequantizer(
        &self,
        b: &Block,
        plane: usize,
        size: TxSize,
        tx_type: u8,
        use_tcq: bool,
    ) -> Dequantizer {
        let quant = &self.h.quant;
        let segment = usize::from(b.segment_id);
        let qindex = self.h.qindex(segment, Some(b.q_index.into()));
        let dc = quant.quantizer(qindex, quant.dc_delta[plane]) as u32;
        let ac = quant.quantizer(qindex, quant.ac_delta[plane]) as u32;
        let (w, h) = size.dims();
        let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024) + u32::from(use_tcq);
        let matrix = self.h.qm.as_ref().filter(|_| tx_type < IDTX).and_then(|qm| {
            let level = if w > 8 || h > 8 {
                qm.large_level[plane]
            } else {
                qm.segment_level[plane][segment]
            };
            let matrix = QUANTIZER_MATRIX.get(usize::from(level))?;
            Some(&matrix[usize::from(plane > 0)][usize::from(QM_OFFSET[size.index()])..])
        });
        Dequantizer { dc, ac, shift, matrix, max: 1 << (7 + self.seq.bit_depth) }
    }
}

struct Dequantizer {
    dc: u32,
    ac: u32,
    shift: u32,
    matrix: Option<&'static [u8]>,
    /// The limit of the results
    max: i32,
}

impl Dequantizer {
    #[inline]
    fn apply(&self, pos: usize, value: u32, negative: bool) -> i32 {
        let mut q = if pos == 0 { self.dc } else { self.ac };
        if let Some(matrix) = self.matrix {
            q = (q * u32::from(matrix[pos]) + 16) >> 5;
        }
        self.scale(q, value, negative)
    }

    /// The same without a quantizer matrix, for the coefficient at the top left or another.
    #[inline]
    fn apply_plain(&self, dc: bool, value: u32, negative: bool) -> i32 {
        debug_assert!(self.matrix.is_none());
        self.scale(if dc { self.dc } else { self.ac }, value, negative)
    }

    #[inline]
    fn scale(&self, q: u32, value: u32, negative: bool) -> i32 {
        let product = value.wrapping_mul(q) & 0xff_ffff;
        let magnitude = ((product + 4) >> self.shift) as i32;
        if negative { (-magnitude).max(-self.max) } else { magnitude.min(self.max - 1) }
    }
}

/// A coefficient that is not zero, between the two passes of
/// [`TileParser::regular_coefs`].
#[derive(Clone, Copy, Default)]
pub(super) struct Found {
    pos: u16,
    /// Level
    value: u8,
    /// Whether it belongs to the low frequencies.
    low: bool,
    /// Whether the trellis coded quantization uses the quantizer with odd multiples.
    q0: bool,
}

/// Memory for the coefficients of the largest block.
pub(super) type FoundList = [Found; 32 * 32];

/// culLevel and dcCategory, then the number of columns and rows that are stored.
type RegularResult = ((u8, u8), (usize, usize));

/// Properties of a block for [`TileParser::regular_coefs`].
struct Regular {
    plane: usize,
    class: TxClass,
    size_ctx: usize,
    dc_sign_ctx: usize,
    use_tcq: bool,
    hiding: bool,
    tw: usize,
    /// Number of coefficients that the block can have.
    area: usize,
    quant: Dequantizer,
}
