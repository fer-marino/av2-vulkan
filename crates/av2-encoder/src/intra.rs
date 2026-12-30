//! Intra key-frame encoding with residuals.
//!
//! Configuration: 64x64 superblocks with a searched partition tree (square splits down
//! to 16x16, plus HORZ/VERT with AV2_RECT_PART=1), a searched intra mode per block, a
//! searched luma tx partition (the max tx, the 4-way square split at 32x32 and up, and
//! with AV2_TX_PART the rect HORZ/VERT splits and splits at 16x16), quantized
//! residuals. The RDO compares distortion plus lambda times CDF-estimated bits (see
//! [`crate::rate`]); AV2_RD_MODEL=0 restores fixed per-symbol costs. Frame width and
//! height must be multiples of 64.
//!
//! The luma mode search tries every directional mode at every angle delta
//! (`AV2_ANGLE_STEP`, default 3 = all seven) and fully evaluates the best
//! `AV2_FULL_CANDIDATES*` of them; at high qindex (from `AV2_FULL_CANDIDATES_HI_Q`,
//! default 192) up to `AV2_FULL_CANDIDATES_HI` (default 61 = all), because there the
//! residual quantizes away and the mode choice is nearly pure prediction. Superblocks
//! are chosen in wavefronts of level `2*r + c`, so the above-right corner samples a
//! block at a superblock's top edge reads come from the already-merged superblock
//! (r-1, c+1), exactly as in the raster-order decoder.
//!
//! The chooser drives the tile parser of av2-bitstream: it holds one answer per symbol
//! or bit, in the order the parser asks for them. With the sequence header's
//! `enable_mrls` (av2enc's AV2_MRL=1), directional luma modes also search the outer
//! MRL reference lines 1..=3 and code the mrl_index symbol.
use crate::rate::{PartKind, RateModel, model_on, qp_lambda_scale, qp_scale_start};
use av2_bitstream::{FrameHeader, FrameType, Result, SequenceHeader, Symbols};
use av2_dsp::intra::{self, Directional, Prediction, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};
use std::collections::VecDeque;

/// One answer of the chooser: a symbol value, or a raw bit.
#[derive(Clone, Copy, Debug)]
enum Answer {
    Sym(usize),
    Bit(bool),
}

/// Drives the tile parser with precomputed answers.
pub struct Chooser {
    answers: VecDeque<Answer>,
}

impl Chooser {
    fn new() -> Self {
        Self { answers: VecDeque::new() }
    }

    fn sym(&mut self, v: usize) {
        self.answers.push_back(Answer::Sym(v));
    }
    fn bit(&mut self, b: bool) {
        self.answers.push_back(Answer::Bit(b));
    }
    /// A literal of `bits` bits, most significant first.
    fn literal(&mut self, bits: u32, v: u32) {
        for i in (0..bits).rev() {
            self.bit(v >> i & 1 != 0);
        }
    }
}

impl Symbols for Chooser {
    fn symbol<const LEN: usize>(&mut self, _cdf: &mut [u16; LEN]) -> usize {
        match self.answers.pop_front() {
            Some(Answer::Sym(s)) => s,
            other => panic!(
                "expected a symbol, got {other:?}; {} left, next: {:?}",
                self.answers.len(),
                self.answers.iter().take(10).collect::<Vec<_>>()
            ),
        }
    }

    fn bit(&mut self) -> bool {
        match self.answers.pop_front() {
            Some(Answer::Bit(b)) => b,
            other => panic!(
                "expected a bit, got {other:?}; {} left, next: {:?}",
                self.answers.len(),
                self.answers.iter().take(10).collect::<Vec<_>>()
            ),
        }
    }

    fn finish(&self) -> Result<()> {
        // Some extreme quantizers change the syntax; do not panic on leftover answers.
        debug_assert!(self.answers.is_empty(), "answers left over");
        Ok(())
    }
}

/// round2() of the specification.
fn round2(v: i64, shift: u32) -> i32 {
    ((v + (1 << (shift - 1))) >> shift) as i32
}

/// Forward 1D DCT with the kernel table, transposed relative to the inverse. Writes
/// into `out` (same length as `x`) so the 2D pass reuses row/column buffers.
fn forward_1d_into(x: &[i32], kernel: &[i8], shift: u32, out: &mut [i32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    for i in 0..n {
        let sum: i64 = (0..n).map(|j| i64::from(x[j]) * i64::from(kernel[i * n + j])).sum();
        out[i] = round2(sum, shift);
    }
}

/// Forward 2D DCT_DCT of a block of `w` by `h` samples, with the historical single
/// shift on both passes (see [`fwd_calib`]); test-only, the encoder goes through
/// [`forward_dct_tx`].
#[cfg(test)]
fn forward_dct(w: usize, h: usize, samples: &[i32]) -> Vec<i32> {
    let size = TxSize::all().find(|s| s.dims() == (w, h)).unwrap();
    let (row_shift, col_shift) = size.shifts();
    // Calibrated so that inverse_2d(forward(x)) is close to x (see the test below).
    let shift = row_shift + col_shift - 11;
    forward_dct_with(w, h, samples, shift, shift)
}

/// Forward 2D DCT_DCT of the coded samples of `tx`. With `calib` (see [`fwd_calib`])
/// each pass's shift complements the inverse's (`fwd + inv = 12 + log2 n`, the kernel
/// norm), so `inverse_2d(forward(x)) == x` and the coded levels carry the residual's
/// true scale. The historical single shift (`row + col - 11` on both passes) loses
/// 1-3 bits per pass, so at small transform sizes the coded residual comes out 2-8x
/// too small and under-corrects the prediction.
fn forward_dct_tx(tx: TxSize, samples: &[i32], calib: bool) -> Vec<i32> {
    let (cw, ch) = tx.coded_dims();
    let size = TxSize::all().find(|s| s.dims() == (cw, ch)).expect("a size with these coded dims");
    let (row_shift, col_shift) = size.shifts();
    let (shift_w, shift_h) = if calib {
        (12 + cw.ilog2() - row_shift, 12 + ch.ilog2() - col_shift)
    } else {
        let shift = row_shift + col_shift - 11;
        (shift, shift)
    };
    forward_dct_with(cw, ch, samples, shift_w, shift_h)
}

fn forward_dct_with(w: usize, h: usize, samples: &[i32], shift_w: u32, shift_h: u32) -> Vec<i32> {
    let kernel_w = Tx1d::Dct.kernel(w).expect("DCT kernel");
    let kernel_h = Tx1d::Dct.kernel(h).expect("DCT kernel");
    // Flat reusable buffers instead of one Vec per row and per column.
    let mut rows = vec![0; w * h];
    let mut row = vec![0; w];
    for (r, samples_row) in samples.chunks_exact(w).enumerate() {
        forward_1d_into(samples_row, kernel_w, shift_w, &mut row);
        rows[r * w..(r + 1) * w].copy_from_slice(&row);
    }
    let mut col = vec![0; h];
    let mut col_out = vec![0; h];
    let mut out = vec![0; w * h];
    for x in 0..w {
        for r in 0..h {
            col[r] = rows[r * w + x];
        }
        forward_1d_into(&col, kernel_h, shift_h, &mut col_out);
        for (y, v) in col_out.iter().enumerate() {
            out[y * w + x] = *v;
        }
    }
    out
}

/// The largest level the encoder writes; anything above max_level goes into the
/// high-range Golomb, so this only bounds its length (MAX_GOLOMB_LENGTH is 20).
const MAX_CODED_LEVEL: i32 = 4096;

/// Appends the answers for one transform block: skip flag, eob, tx type, coefficients.
fn tx_answers(
    out: &mut Chooser,
    plane: usize,
    size: TxSize,
    levels: &[i32], // quantized levels in coded order, row by row
    bit_depth: u32,
    is_inter: bool,
    lossless: bool,
) {
    let (tw, th) = size.coded_dims();
    let scan = scan(tw.ilog2(), th.ilog2(), TxClass::TwoD);
    let area = tw * th;
    // read_eob() extends the last eob_pt symbol with 1 bit for 16x16 and 2 bits for
    // larger transforms; its largest class caps eob at 1024, so bigger transforms
    // cannot code more than the first 1024 coefficients.
    let eob_cap = if area > 1024 { 1024 } else { area };
    let eob = scan
        .iter()
        .rposition(|&pos| levels[usize::from(pos)] != 0)
        .map_or(0, |i| i + 1)
        .min(eob_cap);
    // txb_skip: flag true means all coefficients are zero.
    out.sym(usize::from(eob == 0));
    if eob == 0 {
        return;
    }
    // eob_pt_1024 branch of read_eob(). The last symbol of the large sizes covers several
    // classes, extended by 1 bit at 16x16 and 2 bits above; at 8x16 and below (coded area
    // <= 128) there is no extension, so symbol 7 already means class 8.
    let e = eob;
    let class = if e == 1 { 1 } else { (e - 1).ilog2() + 2 } as usize;
    if class <= 7 || area.ilog2() <= 7 {
        out.sym(class - 1);
    } else {
        out.sym(7);
        let bits = if area == 256 { 1 } else { 2 };
        out.literal(bits, (class - 8) as u32);
    }
    if class >= 3 {
        let base = (1usize << (class - 2)) + 1;
        let rem = e - base;
        let extra = rem >> (class - 3);
        out.sym(extra);
        out.literal((class - 3) as u32, (rem & ((1 << (class - 3)) - 1)) as u32);
    }
    // The intra luma tx type, read when eob != 1 and the block is not lossless (lossless
    // always uses DCT_DCT, no symbol). The set depends on the square size classes
    // (TX_SIZE_SQR, TX_SIZE_SQR_UP): DCTONLY reads nothing (square 32x32 and up), the
    // WIDE/HIGH_64 sets read one intra_tx_type_long symbol and WIDE/HIGH_32 a
    // is_long_side_dct flag plus one; in every case index 0 is DCT_DCT with the long side
    // DCT. Chroma derives its type, no symbol.
    if plane == 0 && !is_inter && !lossless && eob != 1 {
        use av2_bitstream::tables::lookup::{TX_SIZE_SQR, TX_SIZE_SQR_UP};
        let (sqr, up) = (TX_SIZE_SQR[size.index()], TX_SIZE_SQR_UP[size.index()]);
        if sqr >= 3 && up >= 3 {
            // DCTONLY: no symbol.
        } else if up >= 4 {
            out.sym(0); // intra_tx_type_long index 0 -> DCT_DCT
        } else if up == 3 {
            out.sym(1); // is_long_side_dct: the long side is DCT
            out.sym(0); // intra_tx_type_long index 0 -> DCT_DCT
        } else {
            out.sym(0); // intra_tx_type_set1/set2 index 0 -> DCT_DCT
        }
    }
    // Inter luma transforms always read the tx type (inter_tx_type()); lossless reads
    // one flag at 4x4 (1 = IDTX, the identity the raw levels assume). Otherwise only
    // DCT_DCT is used, with the symbols of the tx set get_tx_set() picks for the size:
    // no symbol for DCTONLY (both sqr and up >= 3, except 32x32), a flag at 32x32
    // (DCT_IDTX set, 1 = DCT_DCT), one inter_tx_type_long index at the 64-long rect
    // sets, flag + index at the 32-long rect sets, flag + index at 16x16 (INTER_2,
    // index 3) and below (INTER_1, index 7).
    if plane == 0 && is_inter && lossless {
        out.sym(1); // lossless_inter_tx_type: IDTX
    } else if plane == 0 && is_inter {
        use av2_bitstream::tables::lookup::{TX_SIZE_SQR, TX_SIZE_SQR_UP};
        let (sqr, up) = (TX_SIZE_SQR[size.index()], TX_SIZE_SQR_UP[size.index()]);
        if sqr >= 3 && up >= 3 {
            if sqr == 3 && up == 3 {
                out.sym(1); // inter_tx_type_set3 (DCT_IDTX): 1 = DCT_DCT
            } // else DCTONLY: no symbol
        } else if up == 4 {
            out.sym(0); // inter_tx_type_long index 0 -> DCT_DCT (long side DCT implied)
        } else if up == 3 {
            out.sym(1); // is_long_side_dct: the long side is DCT
            out.sym(0); // inter_tx_type_long index 0
        } else if sqr == 2 {
            out.sym(0); // not the high set
            out.sym(3); // INTER_TX_TYPES_16X16[3] == DCT_DCT
        } else {
            out.sym(0);
            out.sym(7); // INTER_TX_TYPES[7] == DCT_DCT
        }
    }
    // First pass: base and br symbols, in reverse scan order. Each non-zero
    // coefficient remembers its high range for the second pass.
    let w_log2 = tw.ilog2();
    let mut found: Vec<(usize, i32, Option<u32>)> = Vec::new(); // (scan index, level, high)
    for c in (0..eob).rev() {
        let pos = usize::from(scan[c]);
        let level = levels[pos].unsigned_abs() as usize;
        let (row, col) = (pos >> w_log2, pos & (tw - 1));
        let low = TxClass::TwoD.is_low_frequency(row, col, plane);
        let base_levels = if low { 4 } else { 2 };
        let is_eob_pos = c == eob - 1;
        // max_level of read_coeffs(): a base value at or above it reads a high range.
        let max_level = if plane == 0 {
            if low { 8 } else { 6 }
        } else if low {
            5
        } else {
            6
        };
        // The largest symbol of this position's base CDF.
        let base_max = match (plane, low, is_eob_pos) {
            (0, true, true) => 4,   // coeff_base_lf_eob, LEN 6
            (0, false, true) => 2,  // coeff_base_eob, LEN 4
            (0, true, false) => 5,  // coeff_base_lf, LEN 7
            (0, false, false) => 3, // coeff_base, LEN 5
            (_, true, true) => 4,   // coeff_base_lf_eob_uv, LEN 6
            (_, false, true) => 2,  // coeff_base_eob_uv, LEN 4
            (_, true, false) => 5,  // coeff_base_lf_uv, LEN 7
            (_, false, false) => 3, // coeff_base_uv, LEN 5
        };
        let br_allowed = !(low && plane > 0);
        // The base value: the level itself below max_level, else max_level (the rest
        // of the level goes into the high range).
        let v = level.min(max_level);
        // Split v into the base symbol and the optional br symbol. At the eob position
        // the value is 1 + sym, plus br when 1 + sym > base_levels.
        let (sym, br): (usize, Option<usize>) = if is_eob_pos {
            if v <= base_levels {
                (v - 1, None)
            } else if br_allowed {
                let sym = base_max.min(v - 1);
                (sym, Some(v - 1 - sym))
            } else {
                (v - 1, None) // v <= 1 + base_max because v <= max_level
            }
        } else if v <= base_levels {
            (v, None)
        } else if br_allowed {
            (base_levels + 1, Some(v - base_levels - 1))
        } else {
            (v, None) // v <= base_max because v <= max_level
        };
        debug_assert!(sym <= base_max);
        if let Some(br) = br {
            debug_assert!(br <= 3);
        }
        out.sym(sym);
        if let Some(br) = br {
            out.sym(br);
        }
        if level != 0 {
            let high = (level >= max_level).then(|| (level - v) as u32);
            found.push((c, levels[pos], high));
        }
    }
    // Second pass: signs, then high ranges, over the non-zero coefficients in the same
    // order. `average` is the running average of the high ranges, as the decoder keeps it.
    let mut average: u32 = 0;
    for &(c, level, high) in &found {
        let pos = usize::from(scan[c]);
        let negative = level < 0;
        if plane == 0 && pos == 0 {
            out.sym(usize::from(negative)); // dc_sign
        } else {
            out.bit(negative);
        }
        if let Some(high) = high {
            write_high_range(out, high, average);
            average = (high + average) >> 1;
        }
    }
    let _ = bit_depth;
}

/// Writes the Golomb code of `high` that read_high_range() reads back, with the running
/// `average` as the prediction.
fn write_high_range(out: &mut Chooser, high: u32, predicted: u32) {
    let m = predicted.max(1).ilog2().clamp(1, 6);
    let max = (m + 4).min(6);
    let q = high >> m;
    if q < max {
        for _ in 0..q {
            out.bit(false);
        }
        out.bit(true);
        out.literal(m, high - (q << m));
    } else {
        // Escape: the decoder's q loop must reach max, so max zeros come first; the
        // length Golomb then follows.
        for _ in 0..max {
            out.bit(false);
        }
        let r = high - (max << m);
        let k = m + 1;
        let l = (r + (1 << k)).ilog2() - k;
        for _ in 0..l {
            out.bit(false);
        }
        out.bit(true);
        let lit = r - ((1 << (l + k)) - (1 << k));
        out.literal(l + k, lit);
    }
}

/// The chooser of an inter frame whose blocks all copy the closest reference with a zero
/// motion vector: per superblock, partition NONE, skip, select the first (closest)
/// reference, NEARMV, no DRL.
pub fn inter_chooser(width: usize, height: usize, segmentation: bool) -> Chooser {
    let mut out = Chooser::new();
    for _ in 0..(width / 64) * (height / 64) {
        out.sym(0); // do_split: no
        out.sym(1); // is_inter
        out.sym(1); // skip
        if segmentation {
            out.sym(0); // segment id: 0 (the predicted one), read even when skipping
        }
        out.sym(0); // single_mode: NEARMV
        out.sym(0); // drl: none
    }
    out
}

/// Integer-pel motion estimation on the CPU: the MV in [-R, R]^2 with the smallest SAD
/// against `ref` for the `w` x `h` block at (`bx`, `by`).
struct SadCtx<'a> {
    cur: &'a [u8],
    reference: &'a [u8],
    width: usize,
}

impl SadCtx<'_> {
    fn search(&self, bx: usize, by: usize, w: usize, h: usize, r: i32) -> ([i32; 2], u32) {
        let mut best = (u32::MAX, [0, 0]);
        // Even MVs only, so that the chroma MV (half of it) stays on integer samples.
        for dr in (-r..=r).step_by(2) {
            for dc in (-r..=r).step_by(2) {
                let mut sad = 0u32;
                'rows: for j in 0..h {
                    for i in 0..w {
                        let c = i32::from(self.cur[(by + j) * self.width + bx + i]);
                        let rx = bx as i32 + i as i32 + dc;
                        let ry = by as i32 + j as i32 + dr;
                        if rx < 0 || ry < 0 || rx >= self.width as i32 || ry >= self.height() as i32
                        {
                            sad += 255 * 255;
                            continue;
                        }
                        let v = i32::from(self.reference[ry as usize * self.width + rx as usize]);
                        sad += (c - v).unsigned_abs();
                    }
                    // Later rows only add non-negative terms, so once the partial sum
                    // reaches the best full SAD this candidate cannot win under strict `<`.
                    if sad >= best.0 {
                        break 'rows;
                    }
                }
                if sad < best.0 {
                    best = (sad, [dr, dc]);
                }
            }
        }
        (best.1, best.0)
    }

    fn height(&self) -> usize {
        self.cur.len() / self.width
    }
}

/// A plane view of a u8 plane.
fn plane_of(data: &[u8], width: usize, height: usize) -> Plane {
    let mut plane = Plane::new(width, height);
    for j in 0..height {
        for i in 0..width {
            plane.data[j * plane.stride + i] = u16::from(data[j * width + i]);
        }
    }
    plane
}

/// The chooser of an inter frame with motion estimation: per superblock, partition
/// NONE, the best MV against the previous frame (NEWMV with the coded difference, or
/// NEARMV when it is zero), and either skip or coded residuals, whichever reconstructs
/// better.
pub fn inter_chooser_me(
    seq: &SequenceHeader,
    width: usize,
    height: usize,
    cur: &Frame,
    reference: &Frame,
    header: &FrameHeader,
    me: Option<&mut av2_gpu::MotionPass>,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    let sb_cols = width / 64;
    let sb_rows = height / 64;
    let count = sb_cols * sb_rows;
    init_pool();
    // AV2_ME_RADIUS: the integer-pel search radius of the 64x64 superblock search
    // (default 16 = the GPU MotionPass's baked-in radius, so the GPU path is used; any
    // other value runs the search on the CPU instead — the stream is identical either
    // way, only the MV quality changes with the radius).
    let me_radius = env_f64("AV2_ME_RADIUS").map_or(av2_gpu::RADIUS as i32, |v| v as i32);
    // Motion estimation over all superblocks, on the GPU if available. The CPU search
    // runs on several threads; the stream is identical either way.
    let results: Vec<(i32, i32, i32)> =
        if let Some(me) = me.filter(|_| me_radius == av2_gpu::RADIUS as i32) {
        let mut planes = Vec::with_capacity(width * height * 2);
        planes.extend(cur.y.iter().map(|&v| u16::from(v)));
        let ref_base = planes.len() as u32;
        planes.extend(reference.y.iter().map(|&v| u16::from(v)));
        let blocks: Vec<av2_gpu::MeBlock> = (0..count)
            .map(|i| {
                let (r, c) = (i / sb_cols, i % sb_cols);
                av2_gpu::MeBlock {
                    cur_base: 0,
                    ref_base,
                    bx: (c * 64) as u32,
                    by: (r * 64) as u32,
                    cur_stride: width as u32,
                    ref_stride: width as u32,
                    dst: (i * 3) as u32,
                }
            })
            .collect();
        let mut out = vec![0i32; count * 3];
        me.run(&planes, &blocks, &mut out)?;
        (0..count).map(|i| (out[i * 3], out[i * 3 + 1], out[i * 3 + 2])).collect()
    } else {
        let sad = SadCtx { cur: cur.y, reference: reference.y, width };
        par_map(count, |i| {
            let (r, c) = (i / sb_cols, i % sb_cols);
            let (mv, sad) = sad.search(c * 64, r * 64, 64, 64, me_radius);
            (mv[0], mv[1], sad as i32)
        })
    };
    let bit_depth = 8;
    let rate = RateModel::new(seq, header);
    // The reference planes for subpel prediction, built once per frame.
    let ref_y = plane_of(reference.y, width, height);
    let ref_u = plane_of(reference.u, width / 2, height / 2);
    let ref_v = plane_of(reference.v, width / 2, height / 2);
    // Per superblock, choose a partition tree (square leaves down to 16x16). Superblocks
    // are independent — ME is against the reference frame, not the current one — so
    // they are chosen on the pool.
    let mut trees: Vec<InterNode> = par_map(count, |i| {
        let (r, c) = (i / sb_cols, i % sb_cols);
        choose_inter_node(
            cur,
            reference,
            header,
            rate.as_ref(),
            Some(results[i]),
            [0, 0],
            c * 64,
            r * 64,
            64,
            64,
            &ref_y,
            &ref_u,
            &ref_v,
        )
    });
    // Emit in raster order, tracking the MV and segment of each mi for the reference
    // base and segment prediction of later blocks.
    let mut out = Chooser::new();
    let mi_cols = width / 4;
    let mi_rows = height / 4;
    let mut mi_mvs = vec![[0i32; 2]; mi_rows * mi_cols];
    let mut mi_segs = vec![0u8; mi_rows * mi_cols];
    let segmentation = header.segmentation.is_some();
    let mv_precision = header.inter.as_ref().map_or(4, |i| i.mv_precision);
    // AV2_MV_SMOOTH (default on; =0 keeps the search-time MV): re-choose each leaf's
    // MV at emit time, where the real neighbor MVs are known — NEARMV on the first
    // (drl=0) or second (drl=1) mv-stack candidate beats NEWMV+mvd when its RD cost is
    // lower, which smooths the MV field and cuts the inter MV symbol bits at high qp.
    // The pass runs in raster order on one thread, exactly like the emission below, so
    // the CPU and GPU ME paths produce identical streams either way.
    let smooth = mv_smooth_on() && f64::from(header.quant.base_q_idx) >= mv_smooth_qmin();
    if smooth {
        let mut stats = SmoothStats::default();
        for tree in &mut trees {
            smooth_inter_node(
                tree,
                cur,
                header,
                rate.as_ref(),
                &ref_y,
                &ref_u,
                &ref_v,
                &mut mi_mvs,
                &mut mi_segs,
                mi_cols,
                mi_rows,
                &mut stats,
            );
        }
        if env_flag("AV2_ENC_STATS") {
            eprintln!(
                "inter mv smooth: leaves={} near0={} near1={} round8={} newmv={} newdrl1={}",
                stats.leaves, stats.near0, stats.near1, stats.round8, stats.newmv, stats.newdrl1
            );
        }
    }
    let tx_select = header.tx_mode_select;
    for tree in &trees {
        emit_inter_node(
            &mut out,
            tree,
            &mut mi_mvs,
            &mut mi_segs,
            mi_cols,
            mi_rows,
            bit_depth,
            segmentation,
            tx_select,
            mv_precision,
            smooth,
        );
    }
    Ok(out)
}

/// The find-mv-stack scan cells of a block (section 7.12.2.1), in order, as (row, col)
/// in 4x4 units. The below-left cell is never decoded yet, so it is not in the list.
fn inter_refmv_cells(mr: usize, mc: usize, h4: usize, w4: usize) -> [Option<(isize, isize)>; 6] {
    let border = mr.is_multiple_of(16);
    let b4 = usize::from(border);
    let (mr, mc) = (mr as isize, mc as isize);
    let (h4, w4) = (h4 as isize, w4 as isize);
    [
        Some((mr + h4 - 1, mc - 1)),
        Some((mr - 1, mc + w4 - 1 - b4 as isize)),
        (h4 >= 2).then_some((mr, mc - 1)),
        (w4 >= if border { 4 } else { 2 }).then_some((mr - 1, mc)),
        (w4 <= 16).then_some((mr - 1, mc + if border { w4.max(2) } else { w4 })),
        Some((mr - 1, mc - 1 - b4 as isize)),
    ]
}

/// The first two distinct MVs of the scan: candidates[0] (coded with drl=0) and, when
/// a second distinct neighbor MV exists, candidates[1] (drl=1). With the sequence
/// header's drl_reorder disabled, no refmvbank and no ref-frame MVs, the decoder's
/// stack holds exactly the distinct scan-point MVs in this order.
fn inter_refmvs(
    mi_mvs: &[[i32; 2]],
    mi_cols: usize,
    mi_rows: usize,
    mr: usize,
    mc: usize,
    h4: usize,
    w4: usize,
) -> ([i32; 2], Option<[i32; 2]>) {
    let mut found = false;
    let mut first = [0i32; 2];
    let mut second = None;
    for (r, c) in inter_refmv_cells(mr, mc, h4, w4).into_iter().flatten() {
        if r >= 0 && c >= 0 && (r as usize) < mi_rows && (c as usize) < mi_cols {
            let mv = mi_mvs[r as usize * mi_cols + c as usize];
            if !found {
                first = mv;
                found = true;
            } else if mv != first && second.is_none() {
                second = Some(mv);
            }
        }
    }
    (first, second)
}

/// The partition of an inter node: a leaf, a 2-way split (HORZ/VERT), or the 4-way
/// square split (coded as HORZ then VERT below 128x128, like intra blocks).
#[derive(Clone, Copy, PartialEq, Eq)]
enum InterPart {
    Leaf,
    Horz,
    Vert,
    Split,
}

/// One node of an inter frame's partition tree.
struct InterNode {
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    kind: InterPart,
    kids: Vec<InterNode>,
    leaf: Option<InterSb>,
    error: i64,
}

/// Chooses one inter node: the leaf alone, or a split. AV2_INTER_SPLIT=0 disables the
/// partition search; =32 stops at 32x32 leaves (default: square leaves down to 16x16).
/// AV2_INTER_RECT=1 also offers the 2-way HORZ/VERT partitions, whose sub-blocks keep
/// both dimensions >= 16 (so no implied rect types or chroma offsets arise).
#[allow(clippy::too_many_arguments)]
fn choose_inter_node(
    cur: &Frame,
    reference: &Frame,
    header: &FrameHeader,
    rate: Option<&RateModel>,
    sb_me: Option<(i32, i32, i32)>,
    parent_mv8: [i32; 2],
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    ref_y: &Plane,
    ref_u: &Plane,
    ref_v: &Plane,
) -> InterNode {
    let leaf = eval_inter_leaf(
        cur, reference, header, rate, sb_me, parent_mv8, bx, by, w, h, ref_y, ref_u, ref_v,
    );
    let mut best = InterNode {
        bx,
        by,
        w,
        h,
        kind: InterPart::Leaf,
        kids: Vec::new(),
        leaf: Some(leaf.clone()),
        error: 0,
    };
    best.error = best.leaf.as_ref().unwrap().error;
    let split_env = std::env::var_os("AV2_INTER_SPLIT");
    let splits = split_env.as_ref().is_none_or(|v| v != "0");
    let min_leaf = if split_env.as_ref().is_some_and(|v| v == "32") { 32 } else { 16 };
    // AV2_INTER_RECT=<level>: 1 = HORZ/VERT only at 64x64, 2 = at every node with both
    // dimensions >= 32, 3 or more = wherever the split direction is >= 32 (sub-blocks
    // keep both dimensions >= 16, so no implied rect types or chroma offsets arise).
    // On by default at level 3.
    let rect = inter_rect_level();
    let rect_at = |w: usize, h: usize| match rect {
        None => false,
        Some(1) => w == 64 && h == 64,
        Some(2) => w >= 32 && h >= 32,
        _ => true,
    };
    let split_cost = scaled_q(SPLIT_COST, header);
    // (kind, kid width, kid height) of every offered split. The 4-way square split
    // codes two symbols per level, HORZ/VERT one, so with rect partitions the
    // square split costs twice as much (as in the intra search).
    let mut options: Vec<(InterPart, usize, usize)> = Vec::new();
    if w == h && w > min_leaf && w >= 32 {
        options.push((InterPart::Split, w / 2, h / 2));
    }
    if rect_at(w, h) {
        if h >= 32 && h / 2 >= min_leaf {
            options.push((InterPart::Horz, w, h / 2));
        }
        if w >= 32 && w / 2 >= min_leaf {
            options.push((InterPart::Vert, w / 2, h));
        }
    }
    // Only search splits when the leaf can lose: with the rate model, when its RD cost
    // exceeds the cheapest split's symbol bits times the lambda.
    let guard = match rate {
        Some(rm) => options
            .iter()
            .map(|(k, _, _)| rm.rd(0, rm.partition_bits(sub_block(w, h), PartKind::from(*k))))
            .min()
            .unwrap_or(i64::MAX),
        None => split_cost,
    };
    if splits && !options.is_empty() && best.error > guard {
        // Every option's kids start the MV search from the unsplit leaf's MV.
        let seed_mv = best.leaf.as_ref().unwrap().mv8;
        for &(kind, kw, kh) in &options {
            let own = match rate {
                Some(rm) => rm.rd(0, rm.partition_bits(sub_block(w, h), PartKind::from(kind))),
                None if rect.is_some() && kind == InterPart::Split => 2 * split_cost,
                None => split_cost,
            };
            let offsets: &[(usize, usize)] = match kind {
                InterPart::Split => &[(0, 0), (0, kw), (kh, 0), (kh, kw)],
                InterPart::Horz => &[(0, 0), (kh, 0)],
                InterPart::Vert => &[(0, 0), (0, kw)],
                InterPart::Leaf => unreachable!(),
            };
            let mut kids = Vec::with_capacity(offsets.len());
            let mut err = own;
            for &(dy, dx) in offsets {
                let kid = choose_inter_node(
                    cur,
                    reference,
                    header,
                    rate,
                    None,
                    seed_mv,
                    bx + dx,
                    by + dy,
                    kw,
                    kh,
                    ref_y,
                    ref_u,
                    ref_v,
                );
                err += kid.error;
                kids.push(kid);
            }
            if err < best.error {
                best = InterNode { bx, by, w, h, kind, kids, leaf: None, error: err };
            }
        }
    }
    best
}

/// Evaluates one inter leaf: integer ME (the superblock's GPU/CPU result at 64x64),
/// half-pel refinement, the skip decision and the coded levels.
#[allow(clippy::too_many_arguments)]
fn eval_inter_leaf(
    cur: &Frame,
    reference: &Frame,
    header: &FrameHeader,
    rate: Option<&RateModel>,
    sb_me: Option<(i32, i32, i32)>,
    parent_mv8: [i32; 2],
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    ref_y: &Plane,
    ref_u: &Plane,
    ref_v: &Plane,
) -> InterSb {
    let width = cur.width;
    let sad_ctx = SadCtx { cur: cur.y, reference: reference.y, width };
    // 64x64 blocks get the (GPU or pool) search result; smaller blocks start from the
    // parent's MV. The MV is in 1/8 luma samples, on the half-pel grid (multiples of 4,
    // the coded precision at mv_precision=4).
    let mut mv8 = match sb_me {
        Some((mr, mc, sad)) if w == 64 && h == 64 => {
            let (_, zero_sad) = sad_ctx.search(bx, by, w, h, 0);
            if sad < zero_sad as i32 { [mr * 8, mc * 8] } else { [0, 0] }
        }
        _ => {
            // Smaller blocks get a small integer search around the parent's MV. With
            // AV2_INTER_RECT=1 (rectangular partitions) search a wider window;
            // AV2_ME_SUB_RADIUS overrides it.
            let radius = env_f64("AV2_ME_SUB_RADIUS").map_or(
                if inter_rect_level().is_some() { 4 } else { 2 },
                |v| v as i32,
            );
            let (best, _) = sad_ctx.search(bx, by, w, h, radius);
            let cand = [parent_mv8[0] + best[0] * 8, parent_mv8[1] + best[1] * 8];
            let zero = [parent_mv8[0], parent_mv8[1]];
            let e = |mv: [i32; 2]| {
                let pos = av2_dsp::inter::Position::new(
                    (bx, by),
                    [mv[0] * 2, mv[1] * 2],
                    [av2_bitstream::UNSCALED; 2],
                );
                let p = av2_dsp::inter::translate(
                    ref_y,
                    &av2_dsp::inter::Bounds::of(ref_y),
                    &pos,
                    (w, h),
                    0,
                    av2_dsp::inter::Precision::Single,
                );
                sse(cur.y, width, bx, by, w, h, &p)
            };
            if e(cand) < e(zero) { cand } else { zero }
        }
    };
    // Half-pel refinement around the integer MV, with the exact subpel prediction.
    let bounds = av2_dsp::inter::Bounds::of(ref_y);
    let pred_at = |mv8: [i32; 2]| {
        let pos = av2_dsp::inter::Position::new(
            (bx, by),
            [mv8[0] * 2, mv8[1] * 2], // Position mvs are in 1/16 luma samples
            [av2_bitstream::UNSCALED; 2],
        );
        av2_dsp::inter::translate(
            ref_y,
            &bounds,
            &pos,
            (w, h),
            0, // EIGHTTAP
            av2_dsp::inter::Precision::Single,
        )
    };
    let raw0 = pred_at(mv8);
    let mut best_err = sse_clamped(cur.y, width, bx, by, w, h, &raw0);
    // Half-pel refinement: a 3x3 grid around the best point, repeated until it stops
    // improving (at most 3 passes), then the +/-1 pel points around the best for 64x64+.
    // Only the errors are kept here; the winning prediction is rebuilt clipped below.
    // Grid points repeat across passes/stages, so memoize their errors; the current
    // best (`cand == mv8`) cannot improve under strict `<`, so skip it.
    let mut memo = std::collections::HashMap::from([(mv8, best_err)]);
    for _ in 0..3 {
        let mut improved = false;
        for d0 in [-4i32, 0, 4] {
            for d1 in [-4i32, 0, 4] {
                let cand = [mv8[0] + d0, mv8[1] + d1];
                if cand == mv8 {
                    continue;
                }
                let err = if let Some(&e) = memo.get(&cand) {
                    e
                } else {
                    let pred = pred_at(cand);
                    let e = sse_clamped(cur.y, width, bx, by, w, h, &pred);
                    memo.insert(cand, e);
                    e
                };
                if err < best_err {
                    best_err = err;
                    mv8 = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    if w >= 64 {
        for d0 in [-8i32, -4, 0, 4, 8] {
            for d1 in [-8i32, -4, 0, 4, 8] {
                if d0.abs() == 4 && d1.abs() == 4 {
                    continue; // already covered by the first stage
                }
                let cand = [mv8[0] + d0, mv8[1] + d1];
                if cand == mv8 {
                    continue;
                }
                let err = if let Some(&e) = memo.get(&cand) {
                    e
                } else {
                    let pred = pred_at(cand);
                    let e = sse_clamped(cur.y, width, bx, by, w, h, &pred);
                    memo.insert(cand, e);
                    e
                };
                if err < best_err {
                    best_err = err;
                    mv8 = cand;
                }
            }
        }
    }
    // At quarter-pel precision or finer, also refine on the quarter-pel grid (offsets of
    // 2 in 1/8-sample units). MVs stay multiples of 2, so mvd is codable at precision 5.
    if header.inter.as_ref().is_some_and(|i| i.mv_precision >= 5) {
        for _ in 0..2 {
            let mut improved = false;
            for d0 in [-2i32, 0, 2] {
                for d1 in [-2i32, 0, 2] {
                    let cand = [mv8[0] + d0, mv8[1] + d1];
                    if cand == mv8 {
                        continue;
                    }
                    let err = if let Some(&e) = memo.get(&cand) {
                        e
                    } else {
                        let pred = pred_at(cand);
                        let e = sse_clamped(cur.y, width, bx, by, w, h, &pred);
                        memo.insert(cand, e);
                        e
                    };
                    if err < best_err {
                        best_err = err;
                        mv8 = cand;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
    // Code the MV only when its distortion gain beats the bit cost of its mvd
    // symbols (priced like every other symbol, with the per-qindex factor): at high
    // qindex a small MV refinement is not worth its bits, so the leaf falls back
    // to the predicted MV (NEARMV), like AVM's inter frames at high qp.
    {
        let mvd = [mv8[0] - parent_mv8[0], mv8[1] - parent_mv8[1]];
        // Only at high qindex (above AV2_QP_SCALE_START): below it the stream stays
        // exactly as before.
        if mvd != [0, 0] && f64::from(header.quant.base_q_idx) > qp_scale_start() {
            let mv_precision = header.inter.as_ref().map_or(4, |i| i.mv_precision);
            let cost = match rate {
                // lambda * bits, in the same squared-error units as best_err.
                Some(rm) => rm.lambda * rm.mv_bits(mvd, mv_precision),
                None => {
                    // A rough bit count of the mvd, in symbol-cost units.
                    let m = mvd[0].unsigned_abs().max(mvd[1].unsigned_abs());
                    scaled_q(SYM * (6 + 2 * m.max(1).ilog2() as i64), header) as f64
                }
            };
            let zero_err = sse_clamped(cur.y, width, bx, by, w, h, &pred_at(parent_mv8));
            if best_err as f64 + cost >= zero_err as f64 {
                mv8 = parent_mv8;
            }
        }
    }
    // Price the MV symbols against the search-time base (the parent MV): NEWMV with
    // the coded mvd, or NEARMV when it is zero. The legacy path adds no MV cost here;
    // the high-qp check above already snapped the MV when its bits did not pay.
    let mv_precision = header.inter.as_ref().map_or(4, |i| i.mv_precision);
    let mvd = [mv8[0] - parent_mv8[0], mv8[1] - parent_mv8[1]];
    let new_mv = mvd != [0, 0];
    let (mv_bits, mv_cost) = match rate {
        Some(rm) => (
            rm.inter_mode_bits(new_mv) + if new_mv { rm.mv_bits(mvd, mv_precision) } else { 0.0 },
            0,
        ),
        None => (0.0, 0),
    };
    let mut sb = finish_inter_leaf(
        cur, header, rate, mv8, bx, by, w, h, ref_y, ref_u, ref_v, mv_bits, mv_cost,
    );
    sb.near_drl = (mvd == [0, 0]).then_some(0);
    sb
}

/// The DRL base of a candidate: NEWMV codes its mvd against candidates[drl] (drl 1 is
/// the second stack candidate), NEARMV is candidates[drl] itself with no mvd.
fn cand_base(cand0: [i32; 2], cand1: Option<[i32; 2]>, drl: u8) -> [i32; 2] {
    if drl == 1 { cand1.unwrap_or(cand0) } else { cand0 }
}

/// Evaluates one inter leaf with a fixed MV: the (clipped) prediction, residuals,
/// quantized levels, the skip decision, the lossless-segment candidate and the RD
/// `error`, with the MV symbols priced in — `mv_bits` (rate-model bits of single_mode,
/// drl and mvd) or `mv_cost` (legacy symbol cost in squared-error units). The search
/// passes zero for both (its MV was already RD-checked against the parent); the
/// emit-time MV smoothing passes the real per-candidate cost, so the candidates
/// compare on their true RD.
#[allow(clippy::too_many_arguments)]
fn finish_inter_leaf(
    cur: &Frame,
    header: &FrameHeader,
    rate: Option<&RateModel>,
    mv8: [i32; 2],
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    ref_y: &Plane,
    ref_u: &Plane,
    ref_v: &Plane,
    mv_bits: f64,
    mv_cost: i64,
) -> InterSb {
    let width = cur.width;
    let bounds = av2_dsp::inter::Bounds::of(ref_y);
    let pred_at = |mv8: [i32; 2]| {
        let pos = av2_dsp::inter::Position::new(
            (bx, by),
            [mv8[0] * 2, mv8[1] * 2], // Position mvs are in 1/16 luma samples
            [av2_bitstream::UNSCALED; 2],
        );
        av2_dsp::inter::translate(
            ref_y,
            &bounds,
            &pos,
            (w, h),
            0, // EIGHTTAP
            av2_dsp::inter::Precision::Single,
        )
    };
    // The decoder clips the prediction to the sample range when storing it.
    let pred_y = pred_at(mv8).into_iter().map(|v| v.clamp(0, 255)).collect::<Vec<i32>>();
    // Chroma at half resolution: 1/16 chroma samples = 1/8 luma samples.
    let pred_uv = |rp: &Plane| {
        let b = av2_dsp::inter::Bounds::of(rp);
        let pos =
            av2_dsp::inter::Position::new((bx / 2, by / 2), mv8, [av2_bitstream::UNSCALED; 2]);
        av2_dsp::inter::translate(
            rp,
            &b,
            &pos,
            (w / 2, h / 2),
            0,
            av2_dsp::inter::Precision::Single,
        )
        .into_iter()
        .map(|v| v.clamp(0, 255))
        .collect::<Vec<i32>>()
    };
    let pred_u = pred_uv(ref_u);
    let pred_v = pred_uv(ref_v);
    let y_tx = tx_size(w, h);
    let uv_tx = tx_size(w / 2, h / 2);
    let y_quant = Quant::of(header, 0, w, h);
    let uv_quant = Quant::of(header, 1, w / 2, h / 2);
    // The luma SSE of the final clipped prediction (`pred_y`), plus chroma.
    let skip_err = sse_clamped(cur.y, width, bx, by, w, h, &pred_y)
        + sse(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_u)
        + sse(cur.v, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_v);
    // Inter residuals are only consumed here (quantized levels are what gets coded), so
    // compute them into pooled buffers instead of allocating a Vec per plane.
    let mut ry = I32Buf::take(y_tx.coded_dims().0 * y_tx.coded_dims().1);
    let mut ru = I32Buf::take(uv_tx.coded_dims().0 * uv_tx.coded_dims().1);
    let mut rv = I32Buf::take(uv_tx.coded_dims().0 * uv_tx.coded_dims().1);
    residual_of_block_into(cur.y, width, bx, by, w, h, &pred_y, &mut ry);
    residual_of_block_into(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_u, &mut ru);
    residual_of_block_into(cur.v, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_v, &mut rv);
    let calib = fwd_calib(header);
    let mut ly = quantize_levels(&ry[..], y_quant, y_tx, calib);
    let mut lu = quantize_levels(&ru[..], uv_quant, uv_tx, calib);
    let mut lv = quantize_levels(&rv[..], uv_quant, uv_tx, calib);
    let res_err = recon_error(cur.y, width, bx, by, w, h, y_tx, &pred_y, &ly, header, 0)
        + recon_error(
            cur.u,
            width / 2,
            bx / 2,
            by / 2,
            w / 2,
            h / 2,
            uv_tx,
            &pred_u,
            &lu,
            header,
            1,
        )
        + recon_error(
            cur.v,
            width / 2,
            bx / 2,
            by / 2,
            w / 2,
            h / 2,
            uv_tx,
            &pred_v,
            &lv,
            header,
            2,
        );
    // Skip unless the residuals improve the RD cost by more than their bit cost: with
    // the rate model, the estimated bits of the coded coefficients times the lambda;
    // otherwise the historical rough per-nonzero cost scaled by the qp.
    let nonzero = ly.iter().chain(&lu).chain(&lv).filter(|&&l| l != 0).count() as i64;
    let rate_cost = nonzero * 16384 * i64::from(header.quant.base_q_idx.max(1)) / 100;
    let mut skip;
    let mut error;
    match rate {
        Some(rm) => {
            // The leaf's symbols: do_split=0, is_inter, skip, [segment], the mode and MV,
            // then (unless skipped) the tx partition flag and the coefficients.
            let bsize = sub_block(w, h);
            let mut head = rm.partition_bits(bsize, PartKind::Leaf) + mv_bits;
            if header.segmentation.is_some() {
                // The segment context is approximated (the neighbor segments are not
                // tracked per mi here); the coded value follows the predicted segment 0.
                head += rm.seg_bits(0, 0);
            }
            let skip_rd = rm.rd(skip_err, head + rm.skip_bits(0, true));
            // With tx_mode_select off the parser reads no tx-partition symbol here.
            let tx_bits =
                if header.tx_mode_select { rm.tx_part_bits(bsize, None, true) } else { 0.0 };
            let mut res_bits = head + rm.skip_bits(0, false) + tx_bits;
            res_bits += rm.coef_bits(0, y_tx, &ly, true, false, true)
                + rm.coef_bits(1, uv_tx, &lu, true, false, true)
                + rm.coef_bits(2, uv_tx, &lv, true, false, true);
            let res_rd = rm.rd(res_err, res_bits);
            skip = res_rd >= skip_rd;
            error = if skip { skip_rd } else { res_rd };
        }
        None => {
            skip = res_err + scaled_q(rate_cost, header) >= skip_err;
            error = (if skip { skip_err } else { res_err }) + mv_cost;
        }
    }
    // Lossless candidate (segment 1, qindex 0): inter blocks predict as a whole, and
    // lossless inter transforms are 4x4 IDTX — the raw residual as levels, no transform.
    // It wins when its RD cost is below the chosen candidate's.
    let mut seg = 0u8;
    if header.segmentation.is_some() {
        let raw_nonzero =
            ry.iter().chain(ru.iter()).chain(rv.iter()).filter(|&&r| r != 0).count() as i64;
        let txs = (w / 4 * h / 4) + 2 * (w / 8 * h / 8);
        let lossless_cost = scaled_q(raw_nonzero * 2 * SYM + txs as i64 * SYM, header);
        let lossless_rd = match rate {
            Some(rm) => {
                let bsize = sub_block(w, h);
                let mut b = rm.partition_bits(bsize, PartKind::Leaf)
                    + mv_bits
                    + rm.skip_bits(0, false)
                    + rm.seg_bits(0, 1)
                    + rm.lossless_tx_size_bits(bsize);
                // The raw residual as 4x4 IDTX levels, per transform like the emitter
                // (the raw residual is over the full plane, not the coded dims of ry).
                let mut blk = [0i32; 16];
                for plane in 0..3 {
                    let (orig, stride, ox, oy, pred) = match plane {
                        0 => (cur.y, width, bx, by, &pred_y[..]),
                        1 => (cur.u, width / 2, bx / 2, by / 2, &pred_u[..]),
                        _ => (cur.v, width / 2, bx / 2, by / 2, &pred_v[..]),
                    };
                    let (pw, ph) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
                    for ty in 0..ph / 4 {
                        for tx in 0..pw / 4 {
                            for j in 0..4 {
                                for i in 0..4 {
                                    blk[j * 4 + i] = i32::from(
                                        orig[(oy + ty * 4 + j) * stride + ox + tx * 4 + i],
                                    ) - pred[(ty * 4 + j) * pw + tx * 4 + i];
                                }
                            }
                            b += rm.coef_bits(plane, TxSize::TX_4X4, &blk, true, true, true);
                        }
                    }
                }
                rm.rd(0, b)
            }
            None => lossless_cost + mv_cost,
        };
        if lossless_rd < error {
            seg = 1;
            skip = false;
            // Raw residuals, row by row over each plane (4x4 transforms, IDTX).
            let raw = |orig: &[u8],
                       stride: usize,
                       ox: usize,
                       oy: usize,
                       pw: usize,
                       ph: usize,
                       pred: &[i32]| {
                (0..ph)
                    .flat_map(|j| {
                        (0..pw).map(move |i| {
                            i32::from(orig[(oy + j) * stride + ox + i]) - pred[j * pw + i]
                        })
                    })
                    .collect::<Vec<i32>>()
            };
            ly = raw(cur.y, width, bx, by, w, h, &pred_y);
            lu = raw(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_u);
            lv = raw(cur.v, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_v);
            error = lossless_rd;
        }
    }
    InterSb { mv8, skip, seg, ly, lu, lv, error, near_drl: None, new_drl: 0 }
}

/// Emits one inter node: partition symbols, then per leaf the mode, MV, segment and
/// coefficients. With `smooth`, a leaf whose MV smoothing picked a NEARMV candidate
/// (drl 0 or 1) codes NEARMV with that drl even when its MV differs from the drl=0 base.
#[allow(clippy::too_many_arguments)]
fn emit_inter_node(
    out: &mut Chooser,
    node: &InterNode,
    mi_mvs: &mut [[i32; 2]],
    mi_segs: &mut [u8],
    mi_cols: usize,
    mi_rows: usize,
    bit_depth: u32,
    segmentation: bool,
    tx_select: bool,
    mv_precision: u8,
    smooth: bool,
) {
    match node.kind {
        InterPart::Horz => {
            out.sym(1); // do_split
            out.sym(0); // rect_type: 0 -> HORZ
            for kid in &node.kids {
                emit_inter_node(
                    out,
                    kid,
                    mi_mvs,
                    mi_segs,
                    mi_cols,
                    mi_rows,
                    bit_depth,
                    segmentation,
                    tx_select,
                    mv_precision,
                    smooth,
                );
            }
            return;
        }
        InterPart::Vert => {
            out.sym(1); // do_split
            out.sym(1); // rect_type: 1 -> VERT
            for kid in &node.kids {
                emit_inter_node(
                    out,
                    kid,
                    mi_mvs,
                    mi_segs,
                    mi_cols,
                    mi_rows,
                    bit_depth,
                    segmentation,
                    tx_select,
                    mv_precision,
                    smooth,
                );
            }
            return;
        }
        InterPart::Split => {
            // A 4-way square split: HORZ (two halves), then VERT inside each half.
            out.sym(1); // do_split
            out.sym(0); // rect_type: 0 -> HORZ
            for half in 0..2 {
                out.sym(1); // do_split
                out.sym(1); // rect_type: 1 -> VERT
                for k in 0..2 {
                    emit_inter_node(
                        out,
                        &node.kids[half * 2 + k],
                        mi_mvs,
                        mi_segs,
                        mi_cols,
                        mi_rows,
                        bit_depth,
                        segmentation,
                        tx_select,
                        mv_precision,
                        smooth,
                    );
                }
            }
            return;
        }
        InterPart::Leaf => {}
    }
    let sb = node.leaf.as_ref().expect("a leaf");
    let (bx, by, w, h) = (node.bx, node.by, node.w, node.h);
    // The reference MV base: the first neighbor in the find-mv-stack scan order
    // (section 7.12.2.1) that exists, else zero. The cells are all above or left of the
    // block, so their MVs are already emitted.
    let (mr, mc) = (by / 4, bx / 4);
    let (refmv, cand1) = inter_refmvs(mi_mvs, mi_cols, mi_rows, mr, mc, h / 4, w / 4);
    for j in 0..h / 4 {
        for i in 0..w / 4 {
            mi_mvs[(mr + j) * mi_cols + mc + i] = sb.mv8;
            mi_segs[(mr + j) * mi_cols + mc + i] = sb.seg;
        }
    }
    // The mvd of a NEWMV block is coded against candidates[new_drl] (the drl=0 base,
    // or the second stack candidate when the smoothing picked drl=1).
    let base = if sb.new_drl == 1 { cand1.unwrap_or(refmv) } else { refmv };
    let mvd = [sb.mv8[0] - base[0], sb.mv8[1] - base[1]]; // in 1/8 sample units
    // NEARMV when the mvd to the drl=0 base is zero — or, with MV smoothing, when the
    // smoothing picked a NEARMV candidate (drl 0 or 1) whose MV differs from that base.
    let near = if mvd == [0, 0] && sb.new_drl == 0 {
        Some(sb.near_drl.unwrap_or(0))
    } else if smooth {
        sb.near_drl
    } else {
        None
    };
    out.sym(0); // do_split: no
    out.sym(1); // is_inter
    out.sym(usize::from(sb.skip)); // skip
    if segmentation {
        // The segment id, read after the skip flag: the difference to the predicted
        // segment (from the above/left/above-left blocks), two segments.
        let at = |r: isize, c: isize| -> Option<u8> {
            (r >= 0 && c >= 0).then(|| mi_segs[r as usize * mi_cols + c as usize])
        };
        let (up, left) = (at(mr as isize - 1, mc as isize), at(mr as isize, mc as isize - 1));
        let up_left = if up.is_some() && left.is_some() {
            at(mr as isize - 1, mc as isize - 1)
        } else {
            None
        };
        let predicted = match (up, left) {
            (None, l) => l.unwrap_or(0),
            (Some(u), None) => u,
            (Some(u), Some(l)) => {
                if up_left == Some(u) {
                    u
                } else {
                    l
                }
            }
        };
        let diff = if predicted == 0 { sb.seg } else { 1 - sb.seg };
        out.sym(usize::from(diff));
    }
    match near {
        Some(drl) => {
            out.sym(0); // single_mode: NEARMV
            out.sym(usize::from(drl)); // drl: stack candidate 0 or 1
        }
        None => {
            out.sym(2); // single_mode: NEWMV (NEARMV + 2)
            out.sym(usize::from(sb.new_drl)); // drl: mvd base is candidates[0] or [1]
            for answer in av2_bitstream::mv_answers(mvd, mv_precision) {
                match answer {
                    av2_bitstream::MvAnswer::Sym(s) => out.sym(s),
                    av2_bitstream::MvAnswer::Bit(b) => out.bit(b),
                }
            }
        }
    }
    if !sb.skip {
        if sb.seg == 1 {
            // Lossless: 4x4 IDTX transforms, raw residual levels, gathered per 4x4
            // transform (luma row by row, then U, then V). No tx partition symbol.
            out.sym(0); // lossless_tx_size: TX_4X4
            let mut blk = [0i32; 16];
            for ty in 0..h / 4 {
                for tx in 0..w / 4 {
                    for j in 0..4 {
                        for i in 0..4 {
                            blk[j * 4 + i] = sb.ly[(ty * 4 + j) * w + tx * 4 + i];
                        }
                    }
                    tx_answers(out, 0, TxSize::TX_4X4, &blk, bit_depth, true, true);
                }
            }
            for (plane, levels) in [(1usize, &sb.lu), (2, &sb.lv)] {
                let pw = w / 2;
                for ty in 0..h / 8 {
                    for tx in 0..w / 8 {
                        for j in 0..4 {
                            for i in 0..4 {
                                blk[j * 4 + i] = levels[(ty * 4 + j) * pw + tx * 4 + i];
                            }
                        }
                        tx_answers(out, plane, TxSize::TX_4X4, &blk, bit_depth, false, true);
                    }
                }
            }
            return;
        }
        // With tx_mode_select off in the header (high qindex) the parser reads no
        // tx-partition symbol for a non-lossless block: the max transform is implied.
        if tx_select {
            out.sym(0); // tx_do_partition: no
        }
        tx_answers(out, 0, tx_size(w, h), &sb.ly, bit_depth, true, false);
        tx_answers(out, 1, tx_size(w / 2, h / 2), &sb.lu, bit_depth, false, false);
        tx_answers(out, 2, tx_size(w / 2, h / 2), &sb.lv, bit_depth, false, false);
    }
}

/// What one inter leaf contributes to the stream: the chosen MV (1/8 luma samples,
/// half-pel grid), the skip decision, the coded levels, the chosen segment (1 =
/// lossless: raw residual levels in 4x4 IDTX transforms) and the resulting error.
/// `near_drl` is `Some(drl)` when the MV is coded as NEARMV on stack candidate `drl`
/// (set by the emit-time MV smoothing; `None` means NEWMV), and `new_drl` the DRL
/// index a NEWMV block codes its mvd against (1 = candidates[1] + mvd).
#[derive(Clone)]
struct InterSb {
    mv8: [i32; 2],
    skip: bool,
    seg: u8,
    ly: Vec<i32>,
    lu: Vec<i32>,
    lv: Vec<i32>,
    error: i64,
    near_drl: Option<u8>,
    new_drl: u8,
}

/// AV2_MV_SMOOTH: re-choose each inter leaf's MV at emit time (default on; =0 keeps
/// the search-time MV, byte-identical to the plain build).
fn mv_smooth_on() -> bool {
    std::env::var_os("AV2_MV_SMOOTH").is_none_or(|v| v != "0")
}

/// AV2_MV_SMOOTH_QMIN: the base qindex from which the emit-time MV smoothing runs.
/// Default AV2_QP_SCALE_START (128): below it the legacy fixed MV symbol costs are not
/// qp-calibrated (they would trade too much PSNR for bits — at low qindex the real
/// lambda makes the mvd bits cheap, so NEWMV wins a proper RD); with the rate model
/// on, AV2_MV_SMOOTH_QMIN=0 enables the smoothing at every qindex.
fn mv_smooth_qmin() -> f64 {
    env_f64("AV2_MV_SMOOTH_QMIN").unwrap_or_else(qp_scale_start)
}

/// Counters of the emit-time MV smoothing, printed with AV2_ENC_STATS=1.
#[derive(Default)]
struct SmoothStats {
    leaves: u64,
    near0: u64,
    near1: u64,
    round8: u64,
    newmv: u64,
    newdrl1: u64,
}

/// The legacy (no rate model) MV symbol cost of one leaf, in squared-error units:
/// the single_mode and drl symbols, plus a rough mvd count for NEWMV (as in the
/// high-qp check of [`eval_inter_leaf`]).
fn mv_sym_cost(header: &FrameHeader, new_mv: bool, drl: u8, mvd: [i32; 2]) -> i64 {
    if !new_mv {
        return scaled_q(SYM * (2 + i64::from(drl)), header);
    }
    let m = mvd[0].unsigned_abs().max(mvd[1].unsigned_abs());
    scaled_q(SYM * (2 + 6 + 2 * m.max(1).ilog2() as i64), header)
}

/// Re-chooses one node's leaves' MVs at emit time, in raster order (so the neighbor
/// MVs the find-mv-stack scans are the emitted, already-smoothed ones). Per leaf, the
/// candidates are the search MV and its integer-pel rounding (both NEWMV, mvd against
/// the drl=0 base) and the first two stack candidates (NEARMV, drl 0/1, no mvd); the
/// RD-cheapest wins, with AV2_MV_SMOOTH_EPS as an extra bias (in error units) toward
/// the NEARMV candidates so a near-tie smooths the MV field. The chosen leaf replaces
/// the search-time one, so the emitted residuals always match the emitted MV.
#[allow(clippy::too_many_arguments)]
fn smooth_inter_node(
    node: &mut InterNode,
    cur: &Frame,
    header: &FrameHeader,
    rate: Option<&RateModel>,
    ref_y: &Plane,
    ref_u: &Plane,
    ref_v: &Plane,
    mi_mvs: &mut [[i32; 2]],
    mi_segs: &mut [u8],
    mi_cols: usize,
    mi_rows: usize,
    stats: &mut SmoothStats,
) {
    if node.kind != InterPart::Leaf {
        for kid in &mut node.kids {
            smooth_inter_node(
                kid, cur, header, rate, ref_y, ref_u, ref_v, mi_mvs, mi_segs, mi_cols, mi_rows,
                stats,
            );
        }
        return;
    }
    let sb = node.leaf.as_mut().expect("a leaf");
    let (bx, by, w, h) = (node.bx, node.by, node.w, node.h);
    let (mr, mc) = (by / 4, bx / 4);
    let (cand0, cand1) = inter_refmvs(mi_mvs, mi_cols, mi_rows, mr, mc, h / 4, w / 4);
    stats.leaves += 1;
    if sb.mv8 != cand0 {
        let mv_precision = header.inter.as_ref().map_or(4, |i| i.mv_precision);
        let eps = env_f64("AV2_MV_SMOOTH_EPS").unwrap_or(0.0);
        // The search MV rounded to integer pel (a cheaper mvd class at high qp).
        let round8 = [sb.mv8[0] / 8 * 8, sb.mv8[1] / 8 * 8];
        // (mv, drl, new_mv): NEWMV candidates code mvd against candidates[drl] (drl 0
        // or 1 — the second stack candidate can give a smaller mvd, and the default
        // drl CDF even prices drl=1 cheaper for NEWMV), NEARMV ones are the stack
        // candidate itself with no mvd. NEWMV on a stack candidate is dominated by
        // its NEARMV, so those are not offered.
        let mut cands: Vec<([i32; 2], u8, bool)> = Vec::new();
        // AV2_MV_NEWDRL1=1 also offers NEWMV with drl=1 (mvd against the second stack
        // candidate). Measured slightly worse than the default on the gate clips at
        // high qp (smaller mvd, but the adapted drl CDF and the changed MV propagation
        // cost more), so it stays off by default.
        let newdrl1 = env_flag("AV2_MV_NEWDRL1");
        for mv in [sb.mv8, round8] {
            if mv == cand0 || Some(mv) == cand1 {
                continue;
            }
            cands.push((mv, 0, true));
            if newdrl1 && cand1.is_some_and(|c1| c1 != cand0) {
                cands.push((mv, 1, true));
            }
        }
        cands.push((cand0, 0, false));
        if let Some(c1) = cand1.filter(|&c1| c1 != cand0) {
            cands.push((c1, 1, false));
        }
        // (leaf, drl, new_mv, biased error) of the best candidate so far.
        let mut best: Option<(InterSb, u8, bool, f64)> = None;
        for &(mv, drl, new_mv) in &cands {
            let base = cand_base(cand0, cand1, drl);
            let mvd = [mv[0] - base[0], mv[1] - base[1]];
            let (mv_bits, mv_cost) = match rate {
                Some(rm) => (rm.mv_mode_bits(new_mv, usize::from(drl), mvd, mv_precision), 0),
                None => (0.0, mv_sym_cost(header, new_mv, drl, mvd)),
            };
            let cand = finish_inter_leaf(
                cur, header, rate, mv, bx, by, w, h, ref_y, ref_u, ref_v, mv_bits, mv_cost,
            );
            let err = cand.error as f64 - if new_mv { 0.0 } else { eps };
            let replace = match &best {
                None => true,
                // Ties go to the NEARMV candidate: a smooth MV field codes cheaper
                // for the following blocks too.
                Some((_, _, best_new, e)) => err < *e || (err == *e && !new_mv && *best_new),
            };
            if replace {
                best = Some((cand, drl, new_mv, err));
            }
        }
        if let Some((mut cand, drl, new_mv, _)) = best {
            if new_mv {
                stats.newmv += 1;
                if drl == 1 {
                    stats.newdrl1 += 1;
                }
                if cand.mv8 == round8 && round8 != sb.mv8 {
                    stats.round8 += 1;
                }
            } else if drl == 0 {
                stats.near0 += 1;
            } else {
                stats.near1 += 1;
            }
            cand.near_drl = (!new_mv).then_some(drl);
            cand.new_drl = if new_mv { drl } else { 0 };
            *sb = cand;
        }
    }
    // Publish this block's (possibly smoothed) MV and segment for the later blocks.
    let sb = node.leaf.as_ref().expect("a leaf");
    for j in 0..h / 4 {
        for i in 0..w / 4 {
            mi_mvs[(mr + j) * mi_cols + mc + i] = sb.mv8;
            mi_segs[(mr + j) * mi_cols + mc + i] = sb.seg;
        }
    }
}

/// The squared error of a prediction against the original block.
fn sse(orig: &[u8], stride: usize, bx: usize, by: usize, w: usize, h: usize, pred: &[i32]) -> i64 {
    let mut err = 0i64;
    for j in 0..h {
        for i in 0..w {
            let d = i64::from(pred[j * w + i]) - i64::from(orig[(by + j) * stride + bx + i]);
            err += d * d;
        }
    }
    err
}

/// [`sse`] with the decoder's store-time clip of the prediction, without materializing
/// the clipped plane (the inter search evaluates many candidate MVs and keeps only errors).
fn sse_clamped(
    orig: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    pred: &[i32],
) -> i64 {
    let mut err = 0i64;
    for j in 0..h {
        for i in 0..w {
            let p = pred[j * w + i].clamp(0, 255);
            let d = i64::from(p) - i64::from(orig[(by + j) * stride + bx + i]);
            err += d * d;
        }
    }
    err
}

/// The residual of a block in coded order, averaged per coded coefficient for
/// transforms larger than 32 (2x2 for 64x64).
#[allow(clippy::too_many_arguments)]
fn residual_of_block_into(
    orig: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    pred: &[i32],
    out: &mut [i32],
) {
    residual_of_tx_at_into(orig, stride, bx, by, tx_size(w, h), pred, out);
}

/// The quantized levels of a residual: forward DCT, then quantization. `calib` selects
/// the calibrated per-pass forward shifts (see [`fwd_calib`]).
fn quantize_levels(residual: &[i32], quant: Quant, tx: TxSize, calib: bool) -> Vec<i32> {
    let mut levels = forward_dct_tx(tx, residual, calib);
    let Quant { shift, q, cap } = quant;
    for c in &mut levels {
        *c = (((i64::from(*c) << shift) + i64::from(q) / 2) / i64::from(q))
            .clamp(-i64::from(cap), i64::from(cap)) as i32;
    }
    levels
}

/// The squared error of the reconstruction (prediction plus dequantized residual).
#[allow(clippy::too_many_arguments)]
fn recon_error(
    orig: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    tx: TxSize,
    pred: &[i32],
    levels: &[i32],
    header: &FrameHeader,
    plane: usize,
) -> i64 {
    let mut dequant = I32Buf::take(levels.len());
    dequantize_into(header, plane, w, h, levels, &mut dequant);
    let mut scratch = take_plane(w, h);
    let pstride = scratch.stride;
    {
        let data = &mut scratch.data;
        for j in 0..h {
            for i in 0..w {
                data[j * pstride + i] = pred[j * w + i].clamp(0, 255) as u16;
            }
        }
    }
    let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
    inverse_add(tx, kind, 8, &dequant[..], scratch.block_mut(0, 0), pstride);
    // Same sum as sse() over the scratch plane, without collecting it.
    let mut err = 0i64;
    for j in 0..h {
        for i in 0..w {
            let d = i64::from(scratch.at(i, j)) - i64::from(orig[(by + j) * stride + bx + i]);
            err += d * d;
        }
    }
    err
}

/// The planes of one input frame.
pub struct Frame<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// A luma mode candidate: the mode, its angle delta, and the MRL reference-line
/// index (0 = the adjacent line; only coded with `enable_mrls`, see AV2_MRL).
#[derive(Clone, Copy)]
struct YMode {
    mode: u8,
    angle: i8,
    mrl: u8,
}

/// A candidate with the adjacent reference line.
const fn ym(mode: u8, angle: i8) -> YMode {
    YMode { mode, angle, mrl: 0 }
}

/// Non-directional luma modes, in the order of REORDERED_Y_MODE (joint index = position).
const NON_DIR_Y: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// Directional luma modes, in the order of REORDERED_Y_MODE from index 5 on.
const DIR_Y: [u8; 8] =
    [mode::D45, mode::D67, mode::V, mode::D113, mode::D135, mode::D157, mode::H, mode::D203];

/// The luma modes searched: the non-directional ones, then every directional mode at
/// every angle delta in `-AV2_ANGLE_STEP..=AV2_ANGLE_STEP` (default 3 = all seven
/// angles; `AV2_ANGLE_STEP=1` restores the old three-angle set).
fn y_modes(angle_step: i8) -> Vec<YMode> {
    let mut out = Vec::with_capacity(5 + 8 * (2 * angle_step as usize + 1));
    for &m in &NON_DIR_Y {
        out.push(ym(m, 0));
    }
    for &m in &DIR_Y {
        for d in -angle_step..=angle_step {
            out.push(ym(m, d));
        }
    }
    out
}

/// The MRL reference-line indices searched for directional luma modes with AV2_MRL
/// (sequence `enable_mrls`): the adjacent line plus up to two lines away. A line is
/// only offered when it stays inside the frame, so the decoder's edge reads never
/// go out of bounds.
const MRL_LINES: [u8; 3] = [1, 2, 3];

/// Whether the block at frame origin (`x`, `y`) may use MRL reference line `mrl`:
/// every line the prediction reads must exist in the frame.
fn mrl_allowed(x: usize, y: usize, mrl: u8) -> bool {
    x > usize::from(mrl) && y > usize::from(mrl)
}

/// The modes searched for chroma by default: the five non-directional ones (a
/// directional luma mode shifts the uv list, which uv_mode_index_of accounts for).
/// AV2_UV13=1 also searches the whole DEFAULT_MODE_LIST_UV of the parser (V, H and the
/// directional modes).
const UV_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];
const UV_MODES_13: [u8; 13] = [
    mode::DC,
    mode::SMOOTH,
    mode::SMOOTH_V,
    mode::SMOOTH_H,
    mode::PAETH,
    mode::V,
    mode::H,
    mode::D45,
    mode::D135,
    mode::D67,
    mode::D113,
    mode::D157,
    mode::D203,
];

/// The chroma modes searched for a block.
fn uv_modes() -> &'static [u8] {
    if env_flag("AV2_UV13") { &UV_MODES_13 } else { &UV_MODES }
}

/// How many luma candidates are fully evaluated per block, after a cheap prediction-only
/// pass ranks them (8 with the rate model: more candidates win on the bench clips at
/// equal or fewer bits, e.g. gen512 qp100 6758 B / 30.85 dB vs 7723 B / 28.69 dB at 5).
/// AV2_FULL_CANDIDATES / AV2_FULL_CANDIDATES_LOSSY override the two counts; the
/// LOSSY one applies while segmentation is off (the default; see AV2_SEG_QMIN in
/// lib.rs). At high qindex the residual
/// quantizes away, so the mode choice is nearly pure prediction and more of the ranked
/// candidates are fully evaluated: from AV2_FULL_CANDIDATES_HI_Q (default 192) up,
/// AV2_FULL_CANDIDATES_HI (default 61 = all of them) fully evaluates that many.
const FULL_CANDIDATES: usize = 3;
const FULL_CANDIDATES_LOSSY: usize = 5;

fn full_candidates(segmentation: bool, qindex: i32) -> usize {
    let (mut a, b) = if segmentation {
        (FULL_CANDIDATES, "AV2_FULL_CANDIDATES")
    } else {
        (FULL_CANDIDATES_LOSSY, "AV2_FULL_CANDIDATES_LOSSY")
    };
    // The wider candidate set only pays off with the real rate model.
    if model_on() {
        a = 8;
    }
    let hi_q = env_f64("AV2_FULL_CANDIDATES_HI_Q").unwrap_or(192.0) as i32;
    if qindex >= hi_q {
        let hi =
            std::env::var("AV2_FULL_CANDIDATES_HI").ok().and_then(|s| s.parse().ok()).unwrap_or(61);
        a = a.max(hi);
    }
    std::env::var(b).ok().and_then(|s| s.parse().ok()).unwrap_or(a)
}

/// The cost of a SPLIT partition, in squared-error units, so splits only happen when they
/// really help.
const SPLIT_COST: i64 = 1 << 12;

/// The cost of splitting the luma transform of a 64x64 block, in squared-error units.
const TX_SPLIT_COST: i64 = 1 << 12;

/// One arithmetic-coded symbol, in the same squared-error units as the costs above.
const SYM: i64 = 1 << 11;

/// An env flag: set to anything but "0" to enable. Unset means off, so the default stream
/// is byte-identical to the plain build.
fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

/// Whether the forward DCT uses the calibrated per-pass shifts for `header`'s frame
/// (see [`forward_dct_tx`]). `AV2_FWD_CALIB=1` always calibrates, `=0` never (the
/// historical single shift); unset, the calibration applies at and below
/// `AV2_FWD_CALIB_QMAX` (default 160). Below that qindex the calibrated shifts are a
/// large PSNR win at a modest bit cost (the legacy shift under-codes the residual
/// 2-8x at small tx sizes — tex256 qp64 33.1 -> 45.8 dB); above it the rate model
/// misprices the larger levels on noise-like content (noise2f at qindex 186-220
/// loses PSNR), so the high-qindex frames keep the historical shift and their
/// streams stay byte-identical to the plain build. The GPU forward pass cannot run
/// the calibrated shifts (its shader uses the single shift), so with calibration on
/// the key frame's levels stay on the CPU — the stream is the same either way.
fn fwd_calib(header: &FrameHeader) -> bool {
    match std::env::var("AV2_FWD_CALIB").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => {
            f64::from(header.quant.base_q_idx.clamp(0, 255))
                <= env_f64("AV2_FWD_CALIB_QMAX").unwrap_or(160.0)
        }
    }
}

/// AV2_TX_PART: the extra luma tx partitions (rect HORZ/VERT splits, splits at 16x16).
/// On by default; AV2_TX_PART=0 restores the plain search (4-way square split at 32x32
/// and up only).
fn tx_part_on() -> bool {
    std::env::var_os("AV2_TX_PART").is_none_or(|v| v != "0")
}

/// AV2_INTER_RECT: HORZ/VERT partitions in the inter search. On by default at full
/// depth (level 3); =0 restores square-only splits, =1/2 limit the depth (1: only at
/// 64x64, 2: only where both dimensions are >= 32).
fn inter_rect_level() -> Option<u32> {
    match std::env::var("AV2_INTER_RECT") {
        Ok(v) if v == "0" => None,
        Ok(v) => v.parse::<u32>().ok().or(Some(3)),
        Err(_) => Some(3),
    }
}

/// AV2_RD_SCALE multiplies every per-symbol RD cost. With the rate model (AV2_RD_MODEL=1,
/// see [`crate::rate`]) it multiplies the lambda — unset then it is 1.0, AVM's own
/// rdmult formula. Without the model it multiplies the legacy fixed per-symbol costs,
/// where the scale is 4.0 with the extended partition/tx search (AV2_TX_PART /
/// AV2_INTER_RECT, on by default) and 1.0 with the plain search, which is what those
/// costs were calibrated with; larger values make splits and residuals cost
/// relatively more bits. `scaled_q` additionally applies the frame's per-qindex
/// factor (AV2_QP_SCALE_MAX / AV2_QP_SCALE_INTER_MAX).
fn scaled(cost: i64) -> i64 {
    // Unused while the rate model is on; there AV2_RD_SCALE multiplies the lambda.
    let default = if tx_part_on() || inter_rect_level().is_some() { 4.0 } else { 1.0 };
    (cost as f64 * env_f64("AV2_RD_SCALE").unwrap_or(default)) as i64
}

/// The per-qindex multiplier of the fixed symbol costs (legacy path; with the rate model
/// the same factor multiplies the lambda, see [`crate::rate::qp_lambda_scale`]). At
/// high qindex the partition/tx-split symbols cost relatively more, so the search keeps
/// large leaves — like AVM's encoder, which at high qp keeps ~64x64 blocks with one
/// large transform instead of splitting into many small ones.
fn qp_cost_scale(header: &FrameHeader) -> f64 {
    qp_lambda_scale(header.quant.base_q_idx, header.frame_type == FrameType::Inter)
}

/// `scaled` with the frame's per-qindex factor applied.
fn scaled_q(cost: i64, header: &FrameHeader) -> i64 {
    (scaled(cost) as f64 * qp_cost_scale(header)) as i64
}

/// The joint mode of a luma mode: non-directional modes are their REORDERED_Y_MODE
/// position, directional ones are 5 + position * 7 + (angle + 3).
fn joint_of(y: YMode) -> u8 {
    if let Some(pos) = NON_DIR_Y.iter().position(|&m| m == y.mode) {
        return pos as u8;
    }
    let pos = DIR_Y.iter().position(|&m| m == y.mode).expect("a directional mode");
    5 + (pos as i32 * 7 + i32::from(y.angle) + 3) as u8
}

/// The transform size of a block with these sample dimensions.
fn tx_size(w: usize, h: usize) -> TxSize {
    TxSize::all().find(|s| s.dims() == (w, h)).expect("tx size")
}

/// The luma transform partition of a block: none (one max-size transform), the 4-way
/// square split, or a 2-way HORZ/VERT split into rect transforms. Coded as
/// `tx_do_partition` + `tx_partition_type` (symbol 0 = SPLIT, 1 = HORZ, 2 = VERT).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TxPart {
    None,
    Split,
    Horz,
    Vert,
}

/// Whether a transform of these sample dimensions exists.
fn find_tx(w: usize, h: usize) -> Option<TxSize> {
    TxSize::all().find(|s| s.dims() == (w, h))
}

/// The transform blocks of a luma block for a partition, in the order the parser reads
/// them (row-major / Z order): each entry is the tx size and the block offset in samples.
fn tx_blocks(w: usize, h: usize, part: TxPart) -> Vec<(TxSize, usize, usize)> {
    match part {
        TxPart::None => vec![(tx_size(w, h), 0, 0)],
        TxPart::Split => {
            let half = w / 2; // w == h
            [(0, 0), (0, half), (half, 0), (half, half)]
                .into_iter()
                .map(|(dy, dx)| (tx_size(half, half), dx, dy))
                .collect()
        }
        TxPart::Horz => {
            vec![(tx_size(w, h / 2), 0, 0), (tx_size(w, h / 2), 0, h / 2)]
        }
        TxPart::Vert => {
            vec![(tx_size(w / 2, h), 0, 0), (tx_size(w / 2, h), w / 2, 0)]
        }
    }
}

/// The luma tx partitions offered for a block of these sample dimensions: by default
/// the 4-way square split at 32x32 and up plus (with AV2_TX_PART, on by default) the
/// 2-way HORZ/VERT (rect) splits and splits at 16x16, wherever the sub-transforms exist.
/// With `tx_select` off (the header's tx_mode_select = 0, at high qindex) only the
/// max-size transform is offered: the parser then reads no tx-partition symbol at all.
fn tx_options(w: usize, h: usize, tx_select: bool) -> Vec<TxPart> {
    let mut options = vec![TxPart::None];
    if !tx_select {
        return options;
    }
    if w == h && w >= 32 {
        options.push(TxPart::Split);
    }
    if tx_part_on() {
        if find_tx(w / 2, h / 2).is_some() && w >= 8 && h >= 8 {
            options.push(TxPart::Split);
        }
        if h >= 8 && find_tx(w, h / 2).is_some() {
            options.push(TxPart::Horz);
        }
        if w >= 8 && find_tx(w / 2, h).is_some() {
            options.push(TxPart::Vert);
        }
        options.sort_by_key(|p| *p as u8);
        options.dedup();
    }
    options
}

/// How many threads to search superblocks with: AV2_ENC_THREADS, else the available
/// parallelism, clamped to `max`.
fn enc_threads(max: usize) -> usize {
    let n = std::env::var("AV2_ENC_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    n.clamp(1, max.max(1))
}

/// Runs `f` over `0..n` on the rayon pool, returning the values in order. The result is
/// identical to a sequential run.
fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    use rayon::prelude::*;
    (0..n).into_par_iter().map(f).collect()
}

/// Installs the rayon pool with AV2_ENC_THREADS threads (default: available
/// parallelism). Returns immediately if a global pool already exists.
fn init_pool() {
    use rayon::ThreadPoolBuilder;
    let n = enc_threads(usize::MAX).max(1);
    let _ = ThreadPoolBuilder::new().num_threads(n).build_global();
}

/// Builds the chooser for one key frame of `frame`, on the CPU.
pub fn frame_chooser(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    frame_chooser_with(frame, seq, header, None)
}

/// Like [`frame_chooser`], but recomputes the levels of the chosen blocks of each
/// superblock on the GPU with `forward` (identical to the CPU's, so the streams match).
pub fn frame_chooser_with(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
    forward: Option<&mut av2_gpu::ForwardPass>,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    assert_eq!(header.superblock_size, av2_bitstream::SuperblockSize::Sb64);
    let (w, h) = (frame.width, frame.height);
    assert!(w % 64 == 0 && h % 64 == 0, "frame size must be a multiple of 64");
    let mut forward = forward;
    init_pool();
    let mut out = Chooser::new();
    let mi_rows = h / 4;
    let mi_cols = w / 4;
    let sb_rows = mi_rows / 16;
    let sb_cols = mi_cols / 16;
    let mut sh = Shared {
        frame,
        seq,
        header,
        recon: [Plane::new(w, h), Plane::new(w / 2, h / 2), Plane::new(w / 2, h / 2)],
        mi_joints: vec![0; mi_rows * mi_cols],
        mi_ymodes: vec![0; mi_rows * mi_cols],
        mi_uvmodes: vec![0; mi_rows * mi_cols],
        mi_segs: vec![0; mi_rows * mi_cols],
        mi_mrls: vec![0; mi_rows * mi_cols],
        mi_cols,
        segmentation_enabled: header.segmentation.is_some(),
        rate: RateModel::new(seq, header),
    };
    // Choose superblocks in wavefronts of level `2*r + c`: the superblock (r, c) predicts
    // from (r-1, c) and (r, c-1) — and, for the above-right corner samples of blocks at
    // its top edge, from (r-1, c+1), which the raster-order decoder has already decoded
    // (the parser's above-row flags span the whole superblock row). All three are at a
    // lower level, so each level runs in parallel, each superblock with its own local
    // state, which is merged after the level. The emitted stream is identical to a
    // raster-order run.
    let mut trees: Vec<Option<Node>> = (0..sb_rows * sb_cols).map(|_| None).collect();
    for l in 0..(2 * (sb_rows - 1) + sb_cols) {
        let diag: Vec<(usize, usize)> = (0..sb_rows)
            .filter_map(|r| {
                let c = l.checked_sub(2 * r)?;
                (c < sb_cols).then_some((r, c))
            })
            .collect();
        let results = par_map(diag.len(), |i| {
            let (r, c) = diag[i];
            let mut ctx = Ctx { sh: &sh, lc: SbLocal::new(c * 64, r * 64) };
            let root = Pos { r: r * 16, c: c * 16, size: av2_bitstream::BlockSize::B64X64 };
            let node = ctx.choose(root)?;
            Ok::<(Node, SbLocal), Box<dyn std::error::Error + Send + Sync>>((node, ctx.lc))
        });
        for (i, result) in results.into_iter().enumerate() {
            let (r, c) = diag[i];
            let (node, lc) = result.map_err(|e| -> Box<dyn std::error::Error> { e })?;
            trees[r * sb_cols + c] = Some(node);
            merge_sb(&mut sh, r, c, lc);
        }
    }
    let mut trees: Vec<Node> = trees.into_iter().map(|t| t.expect("every SB chosen")).collect();
    // Debug: dump the encoder's final (unfiltered) reconstruction, two bytes per sample,
    // to compare with av2dec's AV2_DUMP_PLANES=<base>.recon dump of the same stream.
    if let Some(path) = std::env::var_os("AV2_ENC_DUMP_RECON") {
        let mut bytes = Vec::new();
        for plane in &sh.recon {
            for j in 0..plane.height {
                for i in 0..plane.width {
                    bytes.extend((plane.at(i, j) as u16).to_le_bytes());
                }
            }
        }
        let _ = std::fs::write(path, &bytes);
    }
    // The GPU forward pass only handles square transforms: if the chosen trees use
    // rect block partitions (AV2_RECT_PART=1) or rect tx partitions (AV2_TX_PART),
    // the levels stay on the CPU (the stream is the same either way). Neither does it
    // run the calibrated forward shifts (AV2_FWD_CALIB, on by default): its shader
    // uses the historical single shift.
    forward = match forward {
        Some(f)
            if !env_flag("AV2_RECT_PART")
                && !fwd_calib(header)
                && trees.iter().all(all_square_tx) =>
        {
            Some(f)
        }
        _ => None,
    };
    // GPU forward pass and emission, in raster order.
    let mut gpu = GpuScratch::default();
    for row in 0..sb_rows {
        let row_trees = &mut trees[row * sb_cols..(row + 1) * sb_cols];
        if forward.is_some() {
            gpu.residuals.clear();
            gpu.gpu_blocks.clear();
            gpu.dst = 0;
            for tree in row_trees.iter() {
                collect_gpu_blocks(
                    sh.header,
                    tree,
                    &mut gpu.residuals,
                    &mut gpu.gpu_blocks,
                    &mut gpu.dst,
                );
            }
            let count = gpu.dst;
            gpu.levels.resize(count, 0);
            if let Some(forward) = &mut forward {
                forward.run(&gpu.residuals, &gpu.gpu_blocks, &mut gpu.levels)?;
            }
            let mut at = 0;
            for tree in row_trees.iter_mut() {
                Ctx::assign_gpu_levels(tree, &gpu.levels, &mut at);
            }
        }
        for tree in row_trees.iter() {
            Ctx::emit(&sh, &mut out, tree)?;
        }
    }
    Ok(out)
}

/// Whether every chosen luma tx partition of the tree is square (None or Split), the
/// only ones the GPU forward pass computes.
fn all_square_tx(node: &Node) -> bool {
    if node.kind != Part::Leaf {
        return node.kids.iter().all(all_square_tx);
    }
    node.leaf.as_ref().is_none_or(|l| matches!(l.y.tx_part, TxPart::None | TxPart::Split))
}

/// Merges one superblock's local state into the shared reconstruction and mode arrays.
fn merge_sb(sh: &mut Shared, r: usize, c: usize, lc: SbLocal) {
    let (sb_x, sb_y) = (c * 64, r * 64);
    for plane in 0..3 {
        let (sw, sh_, ox, oy) =
            if plane == 0 { (64usize, 64usize, sb_x, sb_y) } else { (32, 32, sb_x / 2, sb_y / 2) };
        let recon = &mut sh.recon[plane];
        for j in 0..sh_ {
            for i in 0..sw {
                recon.data[(oy + j) * recon.stride + ox + i] = lc.recon[plane][j * sw + i];
            }
        }
    }
    for (at, &(joint, ymode, uvmode, seg, mrl)) in &lc.mi {
        sh.mi_joints[*at] = joint;
        sh.mi_ymodes[*at] = ymode;
        sh.mi_uvmodes[*at] = uvmode;
        sh.mi_segs[*at] = seg;
        sh.mi_mrls[*at] = mrl;
    }
}

/// Scratch for the GPU forward pass over a row of superblocks.
#[derive(Default)]
struct GpuScratch {
    residuals: Vec<i32>,
    gpu_blocks: Vec<av2_gpu::ForwardBlock>,
    levels: Vec<i32>,
    dst: usize,
}

/// Collects the chosen blocks of a tree, in emission order, for the GPU pass.
fn collect_gpu_blocks(
    header: &FrameHeader,
    node: &Node,
    residuals: &mut Vec<i32>,
    gpu_blocks: &mut Vec<av2_gpu::ForwardBlock>,
    dst: &mut usize,
) {
    if node.kind != Part::Leaf {
        for kid in &node.kids {
            collect_gpu_blocks(header, kid, residuals, gpu_blocks, dst);
        }
        return;
    }
    let leaf = node.leaf.as_ref().expect("a leaf");
    if leaf.seg == 1 {
        return; // lossless levels are final; the GPU pass must not requantize them
    }
    let (w, h) = (leaf.pos.size.width(), leaf.pos.size.height());
    for (plane, cand, bw, bh) in
        [(0usize, &leaf.y, w, h), (1, &leaf.u, w / 2, h / 2), (2, &leaf.v, w / 2, h / 2)]
    {
        // One GPU block per transform block, in emission (Z) order.
        let txs = tx_blocks(bw, bh, if plane == 0 { cand.tx_part } else { TxPart::None });
        let mut at = 0;
        for &(ttx, _, _) in &txs {
            let (tw, th) = ttx.dims();
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            let quant = Quant::of(header, plane, tw, th);
            let log2_n = (tw.min(32) as u32).ilog2();
            let src = residuals.len() as u32;
            residuals.extend_from_slice(&cand.residual[at..at + n]);
            gpu_blocks.push(av2_gpu::ForwardBlock {
                src,
                dst: *dst as u32,
                q: quant.q,
                shift: quant.shift,
                cap: quant.cap,
                log2_n,
            });
            *dst += av2_gpu::coded(log2_n);
            at += n;
        }
    }
}

/// One block position and size, in 4x4 units (mi) for luma.
#[derive(Clone, Copy)]
struct Pos {
    r: usize,
    c: usize,
    size: av2_bitstream::BlockSize,
}

/// How the decoder dequantizes: level = round(F * 2^shift / q), capped at `cap`.
#[derive(Clone, Copy)]
struct Quant {
    shift: u32,
    q: i32,
    cap: i32,
}

impl Quant {
    fn of(header: &FrameHeader, plane: usize, w: usize, h: usize) -> Self {
        // The decoder dequantizes with magnitude = (level * q + 4) >> shift, so
        // level = round(F * 2^shift / q).
        let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024);
        let q = header.quant.quantizer(header.qindex(0, None), header.quant.dc_delta[plane]);
        // Cap the level at what the decoder can dequantize: its magnitude clip is
        // 2^(7+bit_depth) (32768 at 8 bits) and its dequant product is masked to 24
        // bits, so level*q must stay below both; and at MAX_CODED_LEVEL so the
        // high-range Golomb stays short (see write_high_range). AV2_LEVEL_CAP=0
        // restores the historical (2048 << shift) / q cap, which is 16x tighter than
        // the decoder's real clip and clamps the large coefficients that carry a
        // block's residual — most visibly at low qindex, where the quantizer is small
        // and the levels large, so the recon under-corrects and PSNR saturates.
        let cap = if std::env::var_os("AV2_LEVEL_CAP").is_some_and(|v| v == "0") {
            (((2048i64) << shift) / i64::from(q)).clamp(1, i64::from(MAX_CODED_LEVEL))
        } else {
            (((32768i64) << shift) / i64::from(q))
                .min((1i64 << 24) / i64::from(q))
                .clamp(1, i64::from(MAX_CODED_LEVEL))
        } as i32;
        Self { shift, q, cap }
    }
}

thread_local! {
    /// Scratch tiles for candidate prediction, reused across blocks on each worker thread.
    static SCRATCH_POOL: std::cell::RefCell<Vec<Plane>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A scratch tile from [`SCRATCH_POOL`]; the plane returns to the pool when dropped.
struct Scratch(Plane);

impl std::ops::Deref for Scratch {
    type Target = Plane;
    fn deref(&self) -> &Plane {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut Plane {
        &mut self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        SCRATCH_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < 8 {
                pool.push(std::mem::take(&mut self.0));
            }
        });
    }
}

/// Take a pooled scratch plane of at least `w` x `h` (stride is set to `w`).
fn take_plane(w: usize, h: usize) -> Scratch {
    SCRATCH_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        let fits = |p: &Plane| p.stride >= w && p.data.len() >= h * w;
        let mut p = match pool.iter().position(fits) {
            Some(i) => pool.swap_remove(i),
            None => Plane::new(w, h),
        };
        p.width = w;
        p.height = h;
        p.stride = w;
        Scratch(p)
    })
}

thread_local! {
    /// Reusable i32 coefficient buffers (dequantized residuals) per worker thread.
    static I32_POOL: std::cell::RefCell<Vec<Vec<i32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// An i32 buffer from [`I32_POOL`]; the Vec returns to the pool when dropped.
struct I32Buf(Vec<i32>);

impl I32Buf {
    fn take(n: usize) -> Self {
        I32Buf(I32_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            match pool.iter().position(|v| v.capacity() >= n) {
                Some(i) => {
                    let mut v = pool.swap_remove(i);
                    v.clear();
                    v.resize(n, 0);
                    v
                }
                None => vec![0; n],
            }
        }))
    }
}

impl std::ops::Deref for I32Buf {
    type Target = Vec<i32>;
    fn deref(&self) -> &Vec<i32> {
        &self.0
    }
}

impl std::ops::DerefMut for I32Buf {
    fn deref_mut(&mut self) -> &mut Vec<i32> {
        &mut self.0
    }
}

impl Drop for I32Buf {
    fn drop(&mut self) {
        I32_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < 8 {
                pool.push(std::mem::take(&mut self.0));
            }
        });
    }
}

/// One candidate mode of one block.
#[derive(Clone)]
struct Cand {
    ymode: YMode,
    /// The luma transform partition (chroma is never split).
    tx_part: TxPart,
    /// The residual of each transform block, concatenated in Z order.
    residual: Vec<i32>,
    /// The quantized levels of each transform block, concatenated in Z order.
    levels: Vec<i32>,
    /// The reconstructed samples of the block, row by row, as the decoder computes them.
    recon: Vec<u16>,
    /// The squared error of the reconstruction, for the search.
    error: i64,
    /// The estimated bit cost of the candidate's symbols (tx partition and coefficients),
    /// with the rate model; unused without it.
    bits: f64,
    /// The decoded flags of the superblock after this block's transforms (SB-local,
    /// in 4x4 units of this plane; chroma uses the top-left 8x8).
    flags: SbFlags,
}

impl From<Part> for PartKind {
    fn from(p: Part) -> Self {
        match p {
            Part::Leaf => PartKind::Leaf,
            Part::Horz => PartKind::Horz,
            Part::Vert => PartKind::Vert,
            Part::Split => PartKind::Split,
        }
    }
}

impl From<InterPart> for PartKind {
    fn from(p: InterPart) -> Self {
        match p {
            InterPart::Leaf => PartKind::Leaf,
            InterPart::Horz => PartKind::Horz,
            InterPart::Vert => PartKind::Vert,
            InterPart::Split => PartKind::Split,
        }
    }
}

/// Decoded flags of one superblock, in 4x4 units of the plane (luma 16x16, chroma 8x8).
type SbFlags = [[bool; 16]; 16];

/// The block origin's position in a candidate scratch tile (see `make_scratch`).
/// Four samples of margin above and left hold the MRL reference lines 1..=3.
const SCRATCH_OX: usize = 4;
const SCRATCH_OY: usize = 4;

/// The superblock-local state a partition split may overwrite, to roll back if the
/// unsplit leaf wins instead.
#[derive(Clone)]
struct SavedSbState {
    recon: [Vec<u16>; 3],
    flags: [SbFlags; 3],
    /// (joint, y_mode, uv_mode, segment, mrl) of the block's mi units, plus its mi
    /// origin and size.
    mi: Vec<(u8, u8, u8, u8, u8)>,
    mi_at0: (usize, usize, usize, usize),
}

/// A chosen leaf block: the best luma candidate and the best chroma mode for U and V.
struct Leaf {
    pos: Pos,
    y: Cand,
    uvmode: u8,
    u: Cand,
    v: Cand,
    /// Chosen segment: 1 means lossless (qindex 0), coded as 4x4 WHT transforms
    /// with the raw residual as levels.
    seg: u8,
}

/// A node of the partition tree chosen for one superblock.
struct Node {
    #[allow(dead_code)] // Set on construction, not read yet.
    pos: Pos,
    kind: Part,
    leaf: Option<Leaf>,
    kids: Vec<Node>,
    error: i64,
}

/// The partition of a node: a leaf, a 2-way split (HORZ/VERT), or the 4-way square
/// split (coded as HORZ then VERT below 128x128).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    Leaf,
    Horz,
    Vert,
    Split,
}

/// The block size with these sample dimensions.
fn sub_block(w: usize, h: usize) -> av2_bitstream::BlockSize {
    (0..av2_bitstream::BlockSize::COUNT as u8)
        .filter_map(av2_bitstream::BlockSize::from_index)
        .find(|s| s.width() == w && s.height() == h)
        .expect("a block size")
}

/// State shared by the superblock workers of one wavefront diagonal: the frame and the
/// reconstruction and neighbor modes of the superblocks merged so far. Read-only while
/// the diagonal runs.
struct Shared<'a> {
    frame: &'a Frame<'a>,
    seq: &'a SequenceHeader,
    header: &'a FrameHeader,
    recon: [Plane; 3],
    /// Chosen joint mode and luma/uv mode per mi (4x4 unit), for neighbor contexts.
    mi_joints: Vec<u8>,
    mi_ymodes: Vec<u8>,
    mi_uvmodes: Vec<u8>,
    /// Chosen segment per mi, for the segment-id prediction.
    mi_segs: Vec<u8>,
    /// Chosen luma MRL reference line per mi, for the mrl_index context.
    mi_mrls: Vec<u8>,
    mi_cols: usize,
    /// Whether the frame header enables segmentation (per-block lossless).
    segmentation_enabled: bool,
    /// The rate model of the frame, or None with AV2_RD_MODEL=0 (legacy fixed costs).
    rate: Option<RateModel>,
}

/// The superblock-local state of one worker: its own reconstruction patch (the SB's
/// 64x64 luma / 32x32 chroma region), the decoded flags and the mode patch. Merged into
/// [`Shared`] when the diagonal finishes.
struct SbLocal {
    /// Frame-sample origin of this superblock.
    sb_x: usize,
    sb_y: usize,
    /// The SB's region of each plane, row-major (64x64 luma, 32x32 chroma).
    recon: [Vec<u16>; 3],
    flags: [SbFlags; 3],
    /// (joint, y_mode, uv_mode, segment, mrl) per mi of the SB, keyed by `r * mi_cols + c`.
    mi: std::collections::HashMap<usize, (u8, u8, u8, u8, u8)>,
}

impl SbLocal {
    fn new(sb_x: usize, sb_y: usize) -> Self {
        Self {
            sb_x,
            sb_y,
            recon: [vec![0; 64 * 64], vec![0; 32 * 32], vec![0; 32 * 32]],
            flags: Default::default(),
            mi: Default::default(),
        }
    }

    fn mi_at(&self, sh: &Shared, idx: usize) -> (u8, u8, u8, u8, u8) {
        self.mi.get(&idx).copied().unwrap_or((
            sh.mi_joints[idx],
            sh.mi_ymodes[idx],
            sh.mi_uvmodes[idx],
            sh.mi_segs[idx],
            sh.mi_mrls[idx],
        ))
    }
}

/// One superblock's encoder context: shared read-only state plus its own local state.
struct Ctx<'a> {
    sh: &'a Shared<'a>,
    lc: SbLocal,
}

impl<'a> Ctx<'a> {
    /// The chosen luma / uv mode of the mi at (`r`, `c`): the local patch of this
    /// superblock if it covers the mi, else the merged shared state.
    fn mi_ymode(&self, r: usize, c: usize) -> u8 {
        self.lc.mi_at(self.sh, r * self.sh.mi_cols + c).1
    }
    fn mi_uvmode(&self, r: usize, c: usize) -> u8 {
        self.lc.mi_at(self.sh, r * self.sh.mi_cols + c).2
    }

    /// A scratch tile for one candidate: the block at (`SCRATCH_OX`, `SCRATCH_OY`), with
    /// the prediction edges around it copied from `recon`, edge-replicated at the
    /// frame border like the decoder's plane. Sized to hold the widest edge read
    /// (about `w + h` samples). Taken from a thread-local pool, returned on drop.
    /// With `border_only`, only the row above and column left of the block are copied:
    /// enough for a prediction-only pass, where `predict` overwrites the block before
    /// anything reads the tile interior.
    fn make_scratch(
        &self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        border_only: bool,
    ) -> Scratch {
        let (fw, fh) = if plane == 0 {
            (self.sh.frame.width, self.sh.frame.height)
        } else {
            (self.sh.frame.width / 2, self.sh.frame.height / 2)
        };
        let (sw, sh_) = if plane == 0 { (64usize, 64usize) } else { (32, 32) };
        let (sb_x, sb_y) = if plane == 0 {
            (self.lc.sb_x, self.lc.sb_y)
        } else {
            (self.lc.sb_x / 2, self.lc.sb_y / 2)
        };
        // The prediction reads the above row up to `above_right` samples past the block
        // (up to w more) and the left column up to `below_left` past it (up to h more),
        // so the tile must hold 2w+ by 2h+ samples around the origin offsets.
        let (tw, th) = (2 * w + 8, 2 * h + 8);
        let mut p = SCRATCH_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            let fits = |p: &Plane| p.stride >= tw && p.data.len() >= th * tw;
            match pool.iter().position(fits) {
                Some(i) => {
                    let mut p = pool.swap_remove(i);
                    p.width = tw;
                    p.height = th;
                    p.stride = tw;
                    p
                }
                None => Plane::new(tw, th),
            }
        });
        let recon = &self.sh.recon[plane];
        let patch = &self.lc.recon[plane];
        let value = |fx: usize, fy: usize| {
            // Samples inside this superblock come from the local patch (the shared
            // recon does not have them yet); everything else from the merged recon.
            if fx >= sb_x && fx < sb_x + sw && fy >= sb_y && fy < sb_y + sh_ {
                patch[(fy - sb_y) * sw + (fx - sb_x)]
            } else {
                recon.data[fy * recon.stride + fx]
            }
        };
        if border_only {
            // Only the edge rows/columns are read before the prediction overwrites the
            // block region; the tile interior may stay stale in a pooled plane. With MRL
            // the prediction may read up to three lines further out, so copy those too.
            let mrl_on = self.sh.seq.enable_mrls;
            let (r0, c0) = if mrl_on { (0, 0) } else { (SCRATCH_OY - 1, SCRATCH_OX - 1) };
            for ty in r0..SCRATCH_OY {
                for cx in 0..tw {
                    let fx = (x + cx).saturating_sub(SCRATCH_OX).min(fw - 1);
                    let fy = (y + ty).saturating_sub(SCRATCH_OY).min(fh - 1);
                    p.data[ty * p.stride + cx] = value(fx, fy);
                }
            }
            for ty in 0..th {
                for cx in c0..SCRATCH_OX {
                    let fx = (x + cx).saturating_sub(SCRATCH_OX).min(fw - 1);
                    let fy = (y + ty).saturating_sub(SCRATCH_OY).min(fh - 1);
                    p.data[ty * p.stride + cx] = value(fx, fy);
                }
            }
        } else {
            for ty in 0..th {
                let fy = (y + ty).saturating_sub(SCRATCH_OY).min(fh - 1);
                for cx in 0..tw {
                    let fx = (x + cx).saturating_sub(SCRATCH_OX).min(fw - 1);
                    p.data[ty * p.stride + cx] = value(fx, fy);
                }
            }
        }
        Scratch(p)
    }

    /// Chooses the partition of a node: NONE with the best modes, or a split. Commits the
    /// chosen leaf's reconstruction so later blocks predict from it.
    fn choose(
        &mut self,
        pos: Pos,
    ) -> std::result::Result<Node, Box<dyn std::error::Error + Send + Sync>> {
        let leaf = self.eval_leaf(pos)?;
        let error = match &self.sh.rate {
            // With the rate model the leaf's error is its RD cost: distortion plus
            // lambda times the estimated bits of all its symbols.
            Some(rm) => rm.rd(
                leaf.y.error + leaf.u.error + leaf.v.error,
                leaf.y.bits + leaf.u.bits + leaf.v.bits,
            ),
            None => leaf.y.error + leaf.u.error + leaf.v.error,
        };
        let mut best = Node { pos, kind: Part::Leaf, leaf: Some(leaf), kids: Vec::new(), error };
        // Splits are tried down to 16x16 leaves. The 4-way square split is always offered;
        // AV2_RECT_PART=1 also offers the 2-way HORZ/VERT splits (sub-blocks keep both
        // dimensions >= 16, so no implied rect types or chroma offsets arise).
        let (w, h) = (pos.size.width(), pos.size.height());
        let split_cost = scaled_q(SPLIT_COST, self.sh.header);
        let mut options: Vec<(Part, av2_bitstream::BlockSize)> = Vec::new();
        if w > 16 && h > 16 {
            options.push((Part::Split, sub_block(w / 2, h / 2)));
        }
        let rect_part = env_flag("AV2_RECT_PART");
        if rect_part {
            if h >= 32 {
                options.push((Part::Horz, sub_block(w, h / 2)));
            }
            if w >= 32 {
                options.push((Part::Vert, sub_block(w / 2, h)));
            }
        }
        // Only search splits when the leaf can lose: with the rate model, when its RD
        // cost exceeds the cheapest split's symbol bits times the lambda.
        let guard = match &self.sh.rate {
            Some(rm) => options
                .iter()
                .map(|(k, _)| rm.rd(0, rm.partition_bits(pos.size, PartKind::from(*k))))
                .min()
                .unwrap_or(i64::MAX),
            None => split_cost,
        };
        if !options.is_empty() && best.error > guard {
            // Every option is tried from the same clean pre-node state: a kid's
            // prediction must see only the blocks the emitted stream will have
            // before it, never the kids of a sibling option. The winner is then
            // re-run from that state, so its kids commit for real.
            let saved = self.save_sb_state(pos);
            let offsets_of = |kind: Part| -> Vec<(usize, usize)> {
                let (h4, w4) = (pos.size.h4(), pos.size.w4());
                match kind {
                    Part::Split => {
                        vec![(0, 0), (0, w4 / 2), (h4 / 2, 0), (h4 / 2, w4 / 2)]
                    }
                    Part::Horz => vec![(0, 0), (h4 / 2, 0)],
                    Part::Vert => vec![(0, 0), (0, w4 / 2)],
                    Part::Leaf => unreachable!(),
                }
            };
            let try_option = |this: &mut Self, kind, sub| {
                // Symbol cost of the option itself: with the rate model, the estimated
                // bits of the partition symbols this option emits times the lambda.
                // Otherwise the historical cost: the 4-way split codes two symbols at
                // this node plus one per half, HORZ/VERT two at this node.
                let own = match &this.sh.rate {
                    Some(rm) => rm.rd(0, rm.partition_bits(pos.size, PartKind::from(kind))),
                    None if rect_part => match kind {
                        Part::Split => 2 * split_cost,
                        _ => split_cost,
                    },
                    None => split_cost,
                };
                let mut kids = Vec::with_capacity(4);
                let mut err = own;
                for (dr, dc) in offsets_of(kind) {
                    let kid = this.choose(Pos { r: pos.r + dr, c: pos.c + dc, size: sub })?;
                    err += kid.error;
                    kids.push(kid);
                }
                Ok::<(Vec<Node>, i64), Box<dyn std::error::Error + Send + Sync>>((kids, err))
            };
            let mut winner: Option<(Part, av2_bitstream::BlockSize)> = None;
            for &(kind, sub) in &options {
                self.restore_sb_state(pos, saved.clone());
                let (kids, err) = try_option(self, kind, sub)?;
                if err < best.error {
                    best = Node { pos, kind, leaf: None, kids, error: err };
                    winner = Some((kind, sub));
                }
            }
            self.restore_sb_state(pos, saved);
            if let Some((kind, sub)) = winner {
                let (kids, err) = try_option(self, kind, sub)?;
                debug_assert_eq!(err, best.error);
                best = Node { pos, kind, leaf: None, kids, error: err };
            }
        }
        if best.kind == Part::Leaf {
            self.commit_leaf(best.leaf.as_ref().expect("a leaf"));
        }
        Ok(best)
    }

    /// The superblock-local state a split may overwrite: the reconstruction patch, the
    /// decoded flags and the chosen modes of the block's mi units.
    fn save_sb_state(&self, pos: Pos) -> SavedSbState {
        let (w, h) = (pos.size.width(), pos.size.height());
        let h4 = pos.size.h4();
        let w4 = pos.size.w4();
        // Read a block region out of the local patch (SB-region vectors).
        let save_recon = |plane: usize, pw: usize, ph: usize| {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y);
            let p = &self.lc.recon[plane];
            (0..ph)
                .flat_map(|j| (0..pw).map(move |i| p[(y + j - sb_y) * sw + (x + i - sb_x)]))
                .collect::<Vec<u16>>()
        };
        let save_mi = || {
            (0..h4)
                .flat_map(|r| {
                    (0..w4).map(move |c| {
                        let at = (pos.r + r) * self.sh.mi_cols + pos.c + c;
                        self.lc.mi_at(self.sh, at)
                    })
                })
                .collect::<Vec<(u8, u8, u8, u8, u8)>>()
        };
        SavedSbState {
            recon: [save_recon(0, w, h), save_recon(1, w / 2, h / 2), save_recon(2, w / 2, h / 2)],
            flags: self.lc.flags,
            mi: save_mi(),
            mi_at0: (pos.r, pos.c, w4, h4),
        }
    }

    /// (patch width, patch x, patch y) of a plane's SB region.
    fn patch_geom(plane: usize, sb_x: usize, sb_y: usize) -> (usize, usize, usize) {
        if plane == 0 { (64, sb_x, sb_y) } else { (32, sb_x / 2, sb_y / 2) }
    }

    fn restore_sb_state(&mut self, pos: Pos, saved: SavedSbState) {
        let (w, h) = (pos.size.width(), pos.size.height());
        let SavedSbState { recon, flags, mi, mi_at0 } = saved;
        let (pr, pc, w4, _h4) = mi_at0;
        let mut restore_recon = |plane: usize, pw: usize, ph: usize, data: &[u16]| {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y);
            let p = &mut self.lc.recon[plane];
            for j in 0..ph {
                for i in 0..pw {
                    p[(y + j - sb_y) * sw + (x + i - sb_x)] = data[j * pw + i];
                }
            }
        };
        restore_recon(0, w, h, &recon[0]);
        restore_recon(1, w / 2, h / 2, &recon[1]);
        restore_recon(2, w / 2, h / 2, &recon[2]);
        self.lc.flags = flags;
        for (k, entry) in mi.into_iter().enumerate() {
            let r = pr + k / w4;
            let c = pc + k % w4;
            self.lc.mi.insert(r * self.sh.mi_cols + c, entry);
        }
    }

    /// Commits a chosen leaf into the superblock-local patch: its reconstruction, decoded
    /// flags and modes become the state later blocks of this superblock predict from.
    fn commit_leaf(&mut self, leaf: &Leaf) {
        let pos = leaf.pos;
        let (w, h) = (pos.size.width(), pos.size.height());
        let h4 = pos.size.h4();
        let w4 = pos.size.w4();
        let joint = joint_of(leaf.y.ymode);
        for r in pos.r..pos.r + h4 {
            for c in pos.c..pos.c + w4 {
                let at = r * self.sh.mi_cols + c;
                self.lc.mi.insert(
                    at,
                    (joint, leaf.y.ymode.mode, leaf.uvmode, leaf.seg, leaf.y.ymode.mrl),
                );
            }
        }
        for (plane, cand, pw, ph) in
            [(0usize, &leaf.y, w, h), (1, &leaf.u, w / 2, h / 2), (2, &leaf.v, w / 2, h / 2)]
        {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y);
            let p = &mut self.lc.recon[plane];
            for j in 0..ph {
                for i in 0..pw {
                    p[(y + j - sb_y) * sw + (x + i - sb_x)] = cand.recon[j * pw + i];
                }
            }
            self.lc.flags[plane] = cand.flags;
        }
    }

    /// Evaluates one leaf block: the best luma mode and chroma mode, with their levels
    /// computed on the CPU (the GPU recomputes them after the tree is chosen).
    fn eval_leaf(
        &self,
        pos: Pos,
    ) -> std::result::Result<Leaf, Box<dyn std::error::Error + Send + Sync>> {
        let (w, h) = (pos.size.width(), pos.size.height());
        // Rank the luma modes by the error of the prediction alone, then fully evaluate
        // only the best few. Both run on the rayon pool — every candidate gets its own
        // scratch tile and only reads shared state, so results match a sequential run.
        let (x, y) = (pos.c * 4, pos.r * 4);
        // With MRL (sequence enable_mrls), directional luma modes also try the outer
        // reference lines, when they stay inside the frame.
        let mrl_on = self.sh.seq.enable_mrls;
        let angle_step = env_f64("AV2_ANGLE_STEP").unwrap_or(3.0).clamp(1.0, 3.0) as i8;
        let base_modes = y_modes(angle_step);
        let mut search: Vec<YMode> = Vec::with_capacity(base_modes.len() * 4);
        for &base in &base_modes {
            search.push(base);
            if mrl_on && mode::is_directional(base.mode) {
                for &line in &MRL_LINES {
                    if mrl_allowed(x, y, line) {
                        search.push(YMode { mrl: line, ..base });
                    }
                }
            }
        }
        // The neighbor joints and MRL counts of the mode-symbol contexts, shared by all
        // candidates of this block.
        let (h4, w4) = (pos.size.h4(), pos.size.w4());
        let neighbors = [
            if pos.c > 0 {
                self.lc.mi_at(self.sh, (pos.r + h4 - 1) * self.sh.mi_cols + pos.c - 1).0
            } else {
                0
            },
            if pos.r > 0 {
                self.lc.mi_at(self.sh, (pos.r - 1) * self.sh.mi_cols + pos.c + w4 - 1).0
            } else {
                0
            },
        ];
        let n_dir = neighbors.iter().filter(|&&j| j >= 5).count();
        let near_mrl = [
            if pos.c > 0 {
                self.lc.mi_at(self.sh, (pos.r + h4 - 1) * self.sh.mi_cols + pos.c - 1).4
            } else {
                0
            },
            if pos.r > 0 {
                self.lc.mi_at(self.sh, (pos.r - 1) * self.sh.mi_cols + pos.c + w4 - 1).4
            } else {
                0
            },
        ]
        .iter()
        .filter(|&&m| m > 0)
        .count();
        let rm = self.sh.rate.as_ref();
        // Rank the modes by the prediction error alone by default: at high qindex the
        // residuals quantize to zero, so the mode choice is pure prediction, and the
        // initial-CDF mode bits (which the rate model uses) would rank the best
        // prediction out of the fully evaluated set. AV2_RANK_RD=1 ranks by the RD-ish
        // cost instead (error plus lambda times the mode's symbol bits).
        let rank_rd = rm.is_some() && env_flag("AV2_RANK_RD");
        let mut ranked: Vec<(i64, YMode)> = par_map(search.len(), |i| {
            let ym = search[i];
            let mut scratch = self.make_scratch(0, x, y, w, h, true);
            let err = self.pred_error(pos, 0, ym, &mut scratch);
            let key = match rm.filter(|_| rank_rd) {
                Some(rm) => {
                    let mut bits = 0.0;
                    if let Some(index) =
                        av2_bitstream::y_mode_index_of(joint_of(ym), pos.size, neighbors)
                    {
                        bits += rm.y_mode_bits(index, n_dir);
                    }
                    if mrl_on && mode::is_directional(ym.mode) {
                        bits += rm.mrl_bits(near_mrl, ym.mrl);
                    }
                    rm.rd(err, bits)
                }
                None => err,
            };
            (key, ym)
        });
        ranked.sort_by_key(|&(key, _)| key);
        // The offered luma tx partitions, per best mode: by default only the 4-way
        // square split at 32x32 and up; AV2_TX_PART=1 also the rect splits and 16x16.
        // With tx_mode_select off in the header (high qindex) there is no split at all.
        let tx_opts = tx_options(w, h, self.sh.header.tx_mode_select);
        let mut cands: Vec<(YMode, TxPart)> = Vec::new();
        let full = full_candidates(self.sh.segmentation_enabled, self.sh.header.quant.base_q_idx);
        for &part in &tx_opts {
            for &(_, ym) in ranked.iter().take(full) {
                cands.push((ym, part));
            }
        }
        let results = par_map(cands.len(), |i| {
            let (ym, part) = cands[i];
            self.full_candidate(pos, 0, ym, part)
        });
        let tx_split_cost = scaled_q(TX_SPLIT_COST, self.sh.header);
        let mut y: Option<(i64, Cand)> = None;
        for (i, result) in results.into_iter().enumerate() {
            let cand = result?;
            let (_, part) = cands[i];
            // A split costs extra symbols, so it must really help: with the rate model
            // the candidate's cost is its RD cost, distortion plus lambda times the
            // estimated bits of its symbols; otherwise the historical tx-split cost.
            let cost = match rm {
                Some(rm) => rm.rd(cand.error, cand.bits),
                None => cand.error + if part == TxPart::None { 0 } else { tx_split_cost },
            };
            if y.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                y = Some((cost, cand));
            }
        }
        let (_, mut y) = y.expect("at least one candidate");
        // The chroma mode is shared by U and V of this block.
        let uv_modes = uv_modes();
        let uv_results = par_map(uv_modes.len(), |i| {
            let uvmode = uv_modes[i];
            let ym = ym(uvmode, 0);
            let u = self.full_candidate(pos, 1, ym, TxPart::None)?;
            let v = self.full_candidate(pos, 2, ym, TxPart::None)?;
            Ok::<(Cand, Cand), Box<dyn std::error::Error + Send + Sync>>((u, v))
        });
        let mut uv: Option<(u8, i64, Cand, Cand)> = None;
        for (i, result) in uv_results.into_iter().enumerate() {
            let (u, v) = result?;
            let cost = match rm {
                Some(rm) => rm.rd(u.error + v.error, u.bits + v.bits),
                None => u.error + v.error,
            };
            if uv.as_ref().is_none_or(|(_, bc, _, _)| cost < *bc) {
                uv = Some((uv_modes[i], cost, u, v));
            }
        }
        let (uvmode, _, mut u, mut v) = uv.expect("at least one uv candidate");
        // The bits of the mode and segment symbols, with the rate model: the luma mode
        // symbols (with the neighbor joints as context), the uv mode symbol and, when
        // segmentation is on, the segment-id symbol for segment 0 and for segment 1.
        let mut ymode_bits = 0.0;
        let mut uv_bits = 0.0;
        let mut seg0_bits = 0.0;
        let mut seg1_bits = 0.0;
        if let Some(rm) = rm {
            let h4 = pos.size.h4();
            let w4 = pos.size.w4();
            let neighbors = [
                if pos.c > 0 {
                    self.lc.mi_at(self.sh, (pos.r + h4 - 1) * self.sh.mi_cols + pos.c - 1).0
                } else {
                    0
                },
                if pos.r > 0 {
                    self.lc.mi_at(self.sh, (pos.r - 1) * self.sh.mi_cols + pos.c + w4 - 1).0
                } else {
                    0
                },
            ];
            let joint = joint_of(y.ymode);
            let index = av2_bitstream::y_mode_index_of(joint, pos.size, neighbors)
                .expect("every joint mode has an index");
            // NON_DIRECTIONAL_MODES is 5: the directional joint modes start there.
            let n_dir = neighbors.iter().filter(|&&j| j >= 5).count();
            ymode_bits = rm.y_mode_bits(index, n_dir);
            let uvi =
                av2_bitstream::uv_mode_index_of(uvmode, y.ymode.mode).expect("in the uv list");
            uv_bits = rm.uv_mode_bits(uvi, mode::is_directional(y.ymode.mode));
            if mrl_on && mode::is_directional(y.ymode.mode) {
                let near_mrl = [
                    if pos.c > 0 {
                        self.lc.mi_at(self.sh, (pos.r + h4 - 1) * self.sh.mi_cols + pos.c - 1).4
                    } else {
                        0
                    },
                    if pos.r > 0 {
                        self.lc.mi_at(self.sh, (pos.r - 1) * self.sh.mi_cols + pos.c + w4 - 1).4
                    } else {
                        0
                    },
                ]
                .iter()
                .filter(|&&m| m > 0)
                .count();
                ymode_bits += rm.mrl_bits(near_mrl, y.ymode.mrl);
            }
            if self.sh.segmentation_enabled {
                let (predicted, sctx) = seg_predict(
                    |r: usize, c: usize| self.lc.mi_at(self.sh, r * self.sh.mi_cols + c).3,
                    pos.r,
                    pos.c,
                );
                seg0_bits = rm.seg_bits(sctx, usize::from(predicted != 0));
                seg1_bits = rm.seg_bits(sctx, usize::from(predicted == 0));
            }
        }
        // Lossless candidate (segment 1, qindex 0): the residual of the chosen
        // prediction, forward-WHT coded per 4x4 transform, with zero reconstruction
        // error but a bit cost. It wins when its RD cost is below the quantized
        // candidate's — with the rate model, lambda times the estimated bits of its
        // symbols; otherwise the historical cost in the split-cost error units.
        let normal_error = y.error + u.error + v.error;
        let normal_rd = match rm {
            Some(rm) => {
                rm.rd(normal_error, y.bits + u.bits + v.bits + ymode_bits + uv_bits + seg0_bits)
            }
            None => normal_error,
        };
        let mut seg = 0u8;
        let mut lossless_levels = [Vec::new(), Vec::new(), Vec::new()];
        let mut ll_coef_bits = 0.0;
        {
            let mut nonzero = 0i64;
            for plane in 0..3 {
                let (pw, ph) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
                let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
                let stride = if plane == 0 { self.sh.frame.width } else { self.sh.frame.width / 2 };
                let (x, y0) = sample_origin(pos, plane);
                // Lossless blocks are predicted per 4x4 transform, like the decoder does:
                // each 4x4 gets its own prediction site, and the next one sees this one's
                // (exact) reconstruction.
                let ym = if plane == 0 { y.ymode } else { ym(uvmode, 0) };
                let mut scratch = self.make_scratch(plane, x, y0, pw, ph, true);
                let mut flags = self.lc.flags[plane];
                let mut lv = vec![0i32; pw * ph];
                for ty in 0..ph / 4 {
                    for tx in 0..pw / 4 {
                        let (dx, dy) = (tx * 4, ty * 4);
                        let pred = self.predict_tx(
                            pos,
                            plane,
                            x,
                            y0,
                            4,
                            4,
                            dx,
                            dy,
                            ym,
                            &mut scratch,
                            &flags,
                        );
                        let mut blk = [0i32; 16];
                        let sstride = scratch.stride;
                        {
                            let s = scratch.block_mut(SCRATCH_OX + dx, SCRATCH_OY + dy);
                            for j in 0..4 {
                                for i in 0..4 {
                                    let o = i32::from(orig[(y0 + dy + j) * stride + x + dx + i]);
                                    let d = o - pred[j * 4 + i];
                                    blk[j * 4 + i] = d;
                                    if d != 0 {
                                        nonzero += 1;
                                    }
                                    // The lossless reconstruction is the original sample.
                                    s[j * sstride + i] = o as u16;
                                }
                            }
                        }
                        mark_decoded(&mut flags, plane, x + dx, y0 + dy, 4, 4);
                        // Lossless intra/chroma blocks are 4x4 DCT_DCT, which the decoder
                        // inverts with the 4x4 WHT: code the forward WHT of the residual.
                        let fwd = av2_dsp::transform::lossless_forward(&blk);
                        if let Some(rm) = rm
                            && self.sh.segmentation_enabled
                        {
                            ll_coef_bits +=
                                rm.coef_bits(plane, TxSize::TX_4X4, &fwd[..], false, true, true);
                        }
                        for j in 0..4 {
                            for i in 0..4 {
                                lv[(ty * 4 + j) * pw + tx * 4 + i] = fwd[j * 4 + i];
                            }
                        }
                    }
                }
                lossless_levels[plane] = lv;
            }
            let txs = (w / 4 * h / 4) + 2 * (w / 8 * h / 8);
            // ~2 bits per non-zero coefficient plus one eob symbol per transform, at the
            // ~2k error units per symbol the split costs above use. It fires when the
            // quantized candidate degenerates to prediction-only (high qp on detailed
            // blocks), where its error exceeds this cost.
            let lossless_cost = scaled_q(nonzero * 2 * SYM + txs as i64 * SYM, self.sh.header);
            let lossless_rd = match rm {
                Some(rm) => rm.rd(0, ll_coef_bits + seg1_bits + rm.dpcm_bits()),
                None => lossless_cost,
            };
            if self.sh.segmentation_enabled && lossless_rd < normal_rd {
                seg = 1;
                for (plane, cand) in [(0usize, &mut y), (1, &mut u), (2, &mut v)] {
                    let (pw, ph) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
                    cand.levels = std::mem::take(&mut lossless_levels[plane]);
                    // Lossless reconstructs the original exactly.
                    let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
                    let stride =
                        if plane == 0 { self.sh.frame.width } else { self.sh.frame.width / 2 };
                    let (x, y0) = sample_origin(pos, plane);
                    for j in 0..ph {
                        for i in 0..pw {
                            cand.recon[j * pw + i] = orig[(y0 + j) * stride + x + i] as u16;
                        }
                    }
                    cand.error = match rm {
                        Some(_) => 0,
                        None => lossless_cost / 3,
                    };
                }
                if let Some(rm) = rm {
                    // The whole lossless leaf's bits: its coefficients, the modes, the
                    // segment-1 symbol and the two dpcm flags.
                    y.bits += ymode_bits + seg1_bits + rm.dpcm_bits() + ll_coef_bits;
                    u.bits += uv_bits;
                }
            } else if rm.is_some() {
                y.bits += ymode_bits + seg0_bits;
                u.bits += uv_bits;
            }
        }
        Ok(Leaf { pos, y, uvmode, u, v, seg })
    }

    /// Emits a node in the order the parser reads: partition symbols, then either the
    /// sub-blocks or the block itself (modes, then coefficients).
    fn emit(
        sh: &Shared,
        out: &mut Chooser,
        node: &Node,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        match node.kind {
            Part::Leaf => {
                out.sym(0); // do_split: no
                let leaf = node.leaf.as_ref().expect("a leaf");
                Self::emit_leaf(sh, out, leaf)?;
            }
            Part::Horz => {
                out.sym(1); // do_split
                out.sym(0); // rect_type: 0 -> HORZ
                for kid in &node.kids {
                    Self::emit(sh, out, kid)?;
                }
            }
            Part::Vert => {
                out.sym(1); // do_split
                out.sym(1); // rect_type: 1 -> VERT
                for kid in &node.kids {
                    Self::emit(sh, out, kid)?;
                }
            }
            Part::Split => {
                // AV2 has no PARTITION_SPLIT below 128x128: a 4-way square split is coded as
                // HORZ (two halves), then VERT inside each half. Two symbols per level.
                // Kids are in Z order (TL, TR, BL, BR), matching HORZ-then-VERT.
                out.sym(1); // do_split
                out.sym(0); // rect_type: 0 -> HORZ
                for half in 0..2 {
                    out.sym(1); // do_split
                    out.sym(1); // rect_type: 1 -> VERT
                    for k in 0..2 {
                        Self::emit(sh, out, &node.kids[half * 2 + k])?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Emits one leaf block's symbols. The reconstruction and the neighbor mode
    /// contexts were already committed when the leaf was chosen (see `commit_leaf`).
    fn emit_leaf(
        sh: &Shared,
        out: &mut Chooser,
        leaf: &Leaf,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let pos = leaf.pos;
        let (w, h) = (pos.size.width(), pos.size.height());
        let h4 = pos.size.h4();
        let w4 = pos.size.w4();
        // The segment id, read right after the partition symbol: the difference to the
        // predicted segment (from the above/left/above-left blocks), 2 segments.
        if sh.segmentation_enabled {
            let at = |r: isize, c: isize| -> Option<u8> {
                (r >= 0 && c >= 0).then(|| sh.mi_segs[r as usize * sh.mi_cols + c as usize])
            };
            let (up, left) =
                (at(pos.r as isize - 1, pos.c as isize), at(pos.r as isize, pos.c as isize - 1));
            let up_left = if up.is_some() && left.is_some() {
                at(pos.r as isize - 1, pos.c as isize - 1)
            } else {
                None
            };
            let predicted = match (up, left) {
                (None, l) => l.unwrap_or(0),
                (Some(u), None) => u,
                (Some(u), Some(l)) => {
                    if up_left == Some(u) {
                        u
                    } else {
                        l
                    }
                }
            };
            let diff = if predicted == 0 { leaf.seg } else { 1 - leaf.seg };
            out.sym(usize::from(diff));
        }
        // Lossless blocks read a use_dpcm flag before the modes; we never use DPCM.
        if leaf.seg == 1 {
            out.sym(0); // use_dpcm_y: no
        }
        // The luma mode symbols, with the neighbor joint modes as contexts.
        let joint = joint_of(leaf.y.ymode);
        // joint_modes(): the blocks at (r + h4 - 1, c - 1) and (r - 1, c + w4 - 1).
        let neighbors = [
            if pos.c > 0 { sh.mi_joints[(pos.r + h4 - 1) * sh.mi_cols + pos.c - 1] } else { 0 },
            if pos.r > 0 { sh.mi_joints[(pos.r - 1) * sh.mi_cols + pos.c + w4 - 1] } else { 0 },
        ];
        let index = av2_bitstream::y_mode_index_of(joint, pos.size, neighbors)
            .expect("every joint mode has an index");
        if index <= 12 {
            out.sym(0); // y_mode_set 0
            if index <= 6 {
                out.sym(index);
            } else {
                out.sym(7);
                out.sym(index - 7); // y_mode_offset
            }
        } else {
            out.sym(1 + (index - 13) / 16);
            out.literal(4, ((index - 13) % 16) as u32);
        }
        // With enable_mrls, a directional luma mode is followed by the mrl_index
        // symbol and, when it is > 0, the mrl_sec_index flag (we never average the
        // nearest line, so the flag is 0).
        if sh.seq.enable_mrls && mode::is_directional(leaf.y.ymode.mode) {
            out.sym(usize::from(leaf.y.ymode.mrl));
            if leaf.y.ymode.mrl > 0 {
                out.sym(0); // mrl_sec_index flag: no
            }
        }
        // The uv mode symbol; a directional luma mode comes first in its list.
        if leaf.seg == 1 {
            out.sym(0); // use_dpcm_uv: no
        }
        let uvi = av2_bitstream::uv_mode_index_of(leaf.uvmode, leaf.y.ymode.mode)
            .expect("in the uv list");
        if uvi <= 6 {
            out.sym(uvi);
        } else {
            out.sym(7);
            out.literal(3, (uvi - 7) as u32);
        }
        // The coefficients: per luma transform block in Z order, then U, then V.
        // A lossless block reads no tx partition symbol and is coded as 4x4 DCT_DCT
        // (inverted as the 4x4 WHT by the decoder) transforms.
        let bit_depth = if sh.seq.bit_depth == 8 { 8 } else { 10 };
        if leaf.seg == 1 {
            // Lossless: 4x4 transforms; the levels are stored row-major over the
            // block, gathered per 4x4 transform here.
            let mut tx_levels = vec![0i32; 16];
            for ty in 0..h / 4 {
                for tx in 0..w / 4 {
                    for j in 0..4 {
                        for i in 0..4 {
                            tx_levels[j * 4 + i] = leaf.y.levels[(ty * 4 + j) * w + tx * 4 + i];
                        }
                    }
                    tx_answers(out, 0, TxSize::TX_4X4, &tx_levels, bit_depth, false, true);
                }
            }
            // Chroma is coded plane by plane (no cctx), each as 4x4 transforms.
            for plane in 1..=2 {
                let cw = w / 8;
                let ch = h / 8;
                let pw = w / 2;
                let levels = if plane == 1 { &leaf.u.levels } else { &leaf.v.levels };
                for ty in 0..ch {
                    for tx in 0..cw {
                        for j in 0..4 {
                            for i in 0..4 {
                                tx_levels[j * 4 + i] = levels[(ty * 4 + j) * pw + tx * 4 + i];
                            }
                        }
                        tx_answers(out, plane, TxSize::TX_4X4, &tx_levels, bit_depth, false, true);
                    }
                }
            }
            return Ok(());
        }
        // The transform partition of the luma block (tx_do_partition, then the
        // partition type: 0 = 4-way split, 1 = HORZ, 2 = VERT). With tx_mode_select off
        // in the header the parser reads none of these: every block uses the max tx.
        if sh.header.tx_mode_select {
            match leaf.y.tx_part {
                TxPart::None => out.sym(0),
                TxPart::Split => {
                    out.sym(1);
                    out.sym(0);
                }
                TxPart::Horz => {
                    out.sym(1);
                    out.sym(1);
                }
                TxPart::Vert => {
                    out.sym(1);
                    out.sym(2);
                }
            }
        }
        let txs = tx_blocks(w, h, leaf.y.tx_part);
        let mut at = 0;
        for &(ttx, _, _) in &txs {
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            tx_answers(out, 0, ttx, &leaf.y.levels[at..at + n], bit_depth, false, false);
            at += n;
        }
        tx_answers(out, 1, tx_size(w / 2, h / 2), &leaf.u.levels, bit_depth, false, false);
        tx_answers(out, 2, tx_size(w / 2, h / 2), &leaf.v.levels, bit_depth, false, false);
        Ok(())
    }

    /// Copies the GPU levels back into the tree's candidates, in emission order.
    fn assign_gpu_levels(node: &mut Node, levels: &[i32], at: &mut usize) {
        if node.kind != Part::Leaf {
            for kid in &mut node.kids {
                Self::assign_gpu_levels(kid, levels, at);
            }
            return;
        }
        let leaf = node.leaf.as_mut().expect("a leaf");
        if leaf.seg == 1 {
            return; // lossless levels are final; the GPU pass must not requantize them
        }
        for cand in [&mut leaf.y, &mut leaf.u, &mut leaf.v] {
            let n = cand.levels.len();
            cand.levels.copy_from_slice(&levels[*at..*at + n]);
            *at += n;
        }
    }

    /// The squared error of a prediction alone, without the transform: ranks the modes.
    fn pred_error(&self, pos: Pos, plane: usize, ym: YMode, scratch: &mut Plane) -> i64 {
        let (w, h) = if plane == 0 {
            (pos.size.width(), pos.size.height())
        } else {
            (pos.size.width() / 2, pos.size.height() / 2)
        };
        let (x, y) = sample_origin(pos, plane);
        let flags = self.lc.flags[plane];
        let pred = self.predict_tx(pos, plane, x, y, w, h, 0, 0, ym, scratch, &flags);
        let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
        let stride = if plane == 0 { self.sh.frame.width } else { self.sh.frame.width / 2 };
        let mut err = 0i64;
        for j in 0..h {
            for i in 0..w {
                let d = i64::from(pred[j * w + i]) - i64::from(orig[(y + j) * stride + x + i]);
                err += d * d;
            }
        }
        err
    }

    /// One fully evaluated candidate: per-transform prediction, residual, levels,
    /// reconstruction and error, exactly as the decoder computes them, in its own
    /// scratch tile. The luma transform may be partitioned (`tx_part`); chroma never is.
    fn full_candidate(
        &self,
        pos: Pos,
        plane: usize,
        ym: YMode,
        tx_part: TxPart,
    ) -> std::result::Result<Cand, Box<dyn std::error::Error + Send + Sync>> {
        let (w, h) = if plane == 0 {
            (pos.size.width(), pos.size.height())
        } else {
            (pos.size.width() / 2, pos.size.height() / 2)
        };
        let (x, y) = sample_origin(pos, plane);
        let mut scratch = self.make_scratch(plane, x, y, w, h, false);
        let txs = tx_blocks(w, h, if plane == 0 { tx_part } else { TxPart::None });
        let mut flags = self.lc.flags[plane];
        let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
        let stride = if plane == 0 { self.sh.frame.width } else { self.sh.frame.width / 2 };
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let mut residual = Vec::new();
        let mut levels = Vec::new();
        let mut recon = vec![0u16; w * h];
        let mut error = 0i64;
        let mut bits = 0.0;
        if let Some(rm) = self.sh.rate.as_ref()
            && plane == 0
            && self.sh.header.tx_mode_select
        {
            // With tx_mode_select off the parser reads no tx-partition symbol, so the
            // candidate's only luma transform is the max-size one and costs nothing.
            let sym = match tx_part {
                TxPart::None => None,
                TxPart::Split => Some(0),
                TxPart::Horz => Some(1),
                TxPart::Vert => Some(2),
            };
            bits += rm.tx_part_bits(pos.size, sym, false);
        }
        for &(ttx, dx, dy) in &txs {
            let (tw, th) = ttx.dims();
            let (px, py) = (x + dx, y + dy);
            let pred = self.predict_tx(pos, plane, x, y, tw, th, dx, dy, ym, &mut scratch, &flags);
            let r = residual_of_tx_at(orig, stride, px, py, ttx, &pred);
            let tquant = Quant::of(self.sh.header, plane, tw, th);
            let l = quantize_levels(&r, tquant, ttx, fwd_calib(self.sh.header));
            if let Some(rm) = self.sh.rate.as_ref() {
                bits += rm.coef_bits(plane, ttx, &l, false, false, txs.len() == 1);
            }
            // Reconstruct the transform in the scratch tile, as the decoder will,
            // so the next transform's prediction sees it.
            let mut dequant = I32Buf::take(l.len());
            dequantize_into(self.sh.header, plane, tw, th, &l, &mut dequant);
            let (sx, sy) = (SCRATCH_OX + dx, SCRATCH_OY + dy);
            let pstride = scratch.stride;
            inverse_add(ttx, kind, 8, &dequant[..], scratch.block_mut(sx, sy), pstride);
            for j in 0..th {
                for i in 0..tw {
                    let rec = scratch.at(sx + i, sy + j);
                    recon[(dy + j) * w + dx + i] = rec as u16;
                    let d = i64::from(rec) - i64::from(orig[(py + j) * stride + px + i]);
                    error += d * d;
                }
            }
            mark_decoded(&mut flags, plane, px, py, tw, th);
            residual.extend_from_slice(&r);
            levels.extend_from_slice(&l);
        }
        Ok(Cand { ymode: ym, tx_part, residual, levels, recon, error, bits, flags })
    }

    /// The prediction of one transform block for one mode, exactly as the decoder
    /// computes it: the site is the transform's own origin, with the decoded corners and
    /// neighbor smoothness of the current superblock state. Written into `scratch`.
    #[allow(clippy::too_many_arguments)]
    fn predict_tx(
        &self,
        pos: Pos,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        dx: usize,
        dy: usize,
        ym: YMode,
        scratch: &mut Plane,
        flags: &SbFlags,
    ) -> Vec<i32> {
        let smooth = |m: u8| matches!(m, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H);
        let (smooth_above, smooth_left) = if plane == 0 {
            (
                pos.r > 0 && smooth(self.mi_ymode(pos.r - 1, pos.c)),
                pos.c > 0 && smooth(self.mi_ymode(pos.r, pos.c - 1)),
            )
        } else {
            let (r, c) = (pos.r >> 1, pos.c >> 1);
            (r > 0 && smooth(self.mi_uvmode(r - 1, c)), c > 0 && smooth(self.mi_uvmode(r, c - 1)))
        };
        let (above_right, below_left) = tx_corners(flags, plane, x + dx, y + dy, w, h);
        let (sx, sy) = (SCRATCH_OX + dx, SCRATCH_OY + dy);
        let prediction = if mode::is_directional(ym.mode) {
            Prediction::Directional(Directional {
                mode: ym.mode,
                angle_delta: ym.angle,
                luma: plane == 0,
                // Chroma never uses MRL (the decoder forces mrl_index 0 there).
                mrl_index: if plane == 0 { ym.mrl } else { 0 },
                mrl_sec: false,
                superblock_boundary: (y + dy) & 63 == 0,
                ibp: false,
                edge_filter: false,
                smooth_above,
                smooth_left,
            })
        } else {
            Prediction::Basic { mode: ym.mode, ibp: false }
        };
        let site = Site {
            x: sx,
            y: sy,
            w,
            h,
            have_above: dy > 0 || y > 0,
            have_left: dx > 0 || x > 0,
            above_right,
            below_left,
            bit_depth: 8,
        };
        // The prediction is written into the candidate's scratch tile, then read out.
        intra::predict(scratch, &site, &prediction);
        let mut pred = vec![0i32; w * h];
        for j in 0..h {
            for i in 0..w {
                pred[j * w + i] = scratch.at(sx + i, sy + j);
            }
        }
        pred
    }
}

/// count_top_right_avail/count_bottom_left_avail of the parser, in samples: the decoded
/// 4x4 units to the right of the row above / below the column left of the transform.
fn tx_corners(
    flags: &SbFlags,
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> (usize, usize) {
    let units = if plane == 0 { 16 } else { 8 };
    let fx = (x / 4) & (units - 1);
    let fy = (y / 4) & (units - 1);
    let (w4, h4) = (w / 4, h / 4);
    // At the superblock's top edge the row above belongs to the previous superblock
    // row, which is fully decoded (the parser pre-fills that whole flag line), so the
    // whole above-right region is available — unless it is the frame edge. At the
    // superblock's left edge the column left belongs to the left superblock, but only
    // down to this superblock's bottom: the row below is not decoded yet, even in
    // raster order, so below-left is capped there like the parser's flags are.
    let right = if y == 0 {
        0
    } else if fy == 0 {
        w4
    } else {
        (0..w4)
            .take_while(|&i| {
                flags.get(fy - 1).and_then(|r| r.get(fx + w4 + i)).copied().unwrap_or(false)
            })
            .count()
    };
    let below = if x == 0 {
        0
    } else if fx == 0 {
        h4.min(units.saturating_sub(fy + h4))
    } else {
        (0..h4)
            .take_while(|&i| {
                flags.get(fy + h4 + i).and_then(|r| r.get(fx - 1)).copied().unwrap_or(false)
            })
            .count()
    };
    (right * 4, below * 4)
}

/// Marks a transform's 4x4 units decoded in the superblock-local flags.
fn mark_decoded(flags: &mut SbFlags, plane: usize, x: usize, y: usize, w: usize, h: usize) {
    let units = if plane == 0 { 16 } else { 8 };
    let fx = (x / 4) & (units - 1);
    let fy = (y / 4) & (units - 1);
    for j in 0..h / 4 {
        for i in 0..w / 4 {
            flags[fy + j][fx + i] = true;
        }
    }
}

/// The residual of one transform block in coded order: a transform larger than 32 codes
/// one coefficient per fx x fy group of samples (2x2 for 64x64).
fn residual_of_tx_at_into(
    orig: &[u8],
    stride: usize,
    px: usize,
    py: usize,
    tx: TxSize,
    pred: &[i32],
    out: &mut [i32],
) {
    let (tw, th) = tx.dims();
    let (cw, ch) = tx.coded_dims();
    let (fx, fy) = (tw / cw, th / ch);
    let n = (fx * fy) as i32;
    let mut k = 0;
    for j in 0..ch {
        for i in 0..cw {
            let mut sum = 0i32;
            for ddy in 0..fy {
                for ddx in 0..fx {
                    let sx = px + fx * i + ddx;
                    let sy = py + fy * j + ddy;
                    sum += i32::from(orig[sy * stride + sx])
                        - pred[(fy * j + ddy) * tw + fx * i + ddx];
                }
            }
            out[k] = (sum + n / 2) / n;
            k += 1;
        }
    }
    debug_assert_eq!(k, out.len());
}

fn residual_of_tx_at(
    orig: &[u8],
    stride: usize,
    px: usize,
    py: usize,
    tx: TxSize,
    pred: &[i32],
) -> Vec<i32> {
    let (cw, ch) = tx.coded_dims();
    let mut out = vec![0; cw * ch];
    residual_of_tx_at_into(orig, stride, px, py, tx, pred, &mut out);
    out
}

/// The sample origin of a block of a plane: luma at (c*4, r*4), chroma at half that.
/// The predicted segment id of the block at (`r`, `c`) in 4x4 units and the segment_id
/// CDF context, from the above/left/above-left segments (get_segment_id()). `seg_at`
/// reads the segment of the mi at (`r`, `c`).
fn seg_predict(seg_at: impl Fn(usize, usize) -> u8, r: usize, c: usize) -> (u8, usize) {
    let at = |r: isize, c: isize| -> Option<u8> {
        (r >= 0 && c >= 0).then(|| seg_at(r as usize, c as usize))
    };
    let (up, left) = (at(r as isize - 1, c as isize), at(r as isize, c as isize - 1));
    let up_left =
        if up.is_some() && left.is_some() { at(r as isize - 1, c as isize - 1) } else { None };
    let predicted = match (up, left) {
        (None, l) => l.unwrap_or(0),
        (Some(u), None) => u,
        (Some(u), Some(l)) => {
            if up_left == Some(u) {
                u
            } else {
                l
            }
        }
    };
    let ctx = if up_left.is_none() {
        0
    } else if up_left == up && up_left == left {
        2
    } else {
        usize::from(up_left == up || up_left == left || up == left)
    };
    (predicted, ctx)
}

fn sample_origin(pos: Pos, plane: usize) -> (usize, usize) {
    if plane == 0 { (pos.c * 4, pos.r * 4) } else { (pos.c * 2, pos.r * 2) }
}

/// The dequantized coefficients of levels, as the decoder computes them, written into `out`.
fn dequantize_into(
    header: &FrameHeader,
    plane: usize,
    w: usize,
    h: usize,
    levels: &[i32],
    out: &mut [i32],
) {
    debug_assert_eq!(out.len(), levels.len());
    for (pos, slot) in out.iter_mut().enumerate() {
        let l = levels[pos];
        let q = header.quant.quantizer(
            header.qindex(0, None),
            if pos == 0 { header.quant.dc_delta[plane] } else { header.quant.ac_delta[plane] },
        );
        let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024);
        let product = (l.unsigned_abs() as u64 * q as u64) & 0xff_ffff;
        let magnitude = ((product + 4) >> shift) as i32;
        *slot = if l < 0 { -magnitude } else { magnitude };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::transform::inverse_2d;

    #[test]
    fn forward_dct_round_trips_through_the_inverse() {
        let size = TxSize::all().find(|s| s.dims() == (32, 32)).unwrap();
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let mut state = 12345u32;
        let x: Vec<i32> = (0..32 * 32)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) % 200) as i32 - 100
            })
            .collect();
        let f = forward_dct(32, 32, &x);
        let back = inverse_2d(size, kind, 8, &f);
        let err: f64 = back
            .iter()
            .zip(&x)
            .map(|(a, b)| {
                let d = *a as f64 - *b as f64;
                d * d
            })
            .sum::<f64>()
            / (32 * 32) as f64;
        let input: f64 = x
            .iter()
            .map(|v| {
                let d = *v as f64;
                d * d
            })
            .sum::<f64>()
            / (32 * 32) as f64;
        // The round trip keeps most of the energy (the i8 kernel is not exact).
        assert!(err < input / 4.0, "round-trip mse {err} vs input mse {input}");
    }
}
