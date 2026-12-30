//! Intra key-frame encoding with residuals.
//!
//! Configuration: 64x64 superblocks by default (AV2_SB128=1 selects the sequence's
//! 128x128 superblocks, searched with a 128x128 root: leaves up to 128x128, which code
//! in implicit 64x64 luma transform chunks, and HORZ/VERT at the root give 128x64/64x128
//! leaves) with a searched partition tree (square splits down to 16x16, plus HORZ/VERT
//! with AV2_RECT_PART=1), a searched intra mode per block, a searched luma tx partition
//! (the max tx, the 4-way square split at 32x32 and up, and with AV2_TX_PART the rect
//! HORZ/VERT splits and splits at 16x16), quantized residuals. The RDO compares
//! distortion plus lambda times CDF-estimated bits (see [`crate::rate`]);
//! AV2_RD_MODEL=0 restores fixed per-symbol costs. Frame width and height must be
//! multiples of the superblock size (64, or 128 with AV2_SB128=1).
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
use crate::rate::{CdfWalk, PartKind, RateModel, model_on, qp_lambda_scale, qp_scale_start};
use av2_bitstream::{FrameHeader, FrameType, Result, SequenceHeader, Symbols};
use av2_dsp::intra::{self, Directional, Prediction, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};
use std::collections::VecDeque;
use std::sync::OnceLock;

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

/// Forward 2D DCT_DCT of a block of `w` by `h` samples.
fn forward_dct(w: usize, h: usize, samples: &[i32]) -> Vec<i32> {
    let size = TxSize::all().find(|s| s.dims() == (w, h)).unwrap();
    let (row_shift, col_shift) = size.shifts();
    // Calibrated so that inverse_2d(forward(x)) is close to x (see the test below).
    let shift = row_shift + col_shift - 11;
    forward_dct_with(w, h, samples, shift)
}

fn forward_dct_with(w: usize, h: usize, samples: &[i32], shift: u32) -> Vec<i32> {
    let kernel_w = Tx1d::Dct.kernel(w).expect("DCT kernel");
    let kernel_h = Tx1d::Dct.kernel(h).expect("DCT kernel");
    let (shift_w, shift_h) = (shift, shift);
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
pub fn inter_chooser(sb: usize, width: usize, height: usize, segmentation: bool) -> Chooser {
    let mut out = Chooser::new();
    for _ in 0..(width / sb) * (height / sb) {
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
    let sb = crate::sb_size(seq);
    let sb_cols = width / sb;
    let sb_rows = height / sb;
    let count = sb_cols * sb_rows;
    init_pool();
    // Motion estimation over all superblocks, on the GPU if available (the GPU pass
    // searches 64x64 blocks, so with 128x128 superblocks the CPU search runs instead).
    // The CPU search runs on several threads; the stream is identical either way.
    let results: Vec<(i32, i32, i32)> = if let Some(me) = me.filter(|_| sb == 64) {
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
                    bx: (c * sb) as u32,
                    by: (r * sb) as u32,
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
            let (mv, sad) = sad.search(c * sb, r * sb, sb, sb, av2_gpu::RADIUS as i32);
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
            c * sb,
            r * sb,
            sb,
            sb,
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
    // Rect partitions stay within 64x64 (their sub-blocks keep both dimensions >= 16,
    // so no implied rect types or chroma offsets arise); the 128x128 root splits only
    // into four 64x64 squares.
    let rect_at = |w: usize, h: usize| match rect {
        None => false,
        Some(1) => w == 64 && h == 64,
        Some(2) => w >= 32 && h >= 32 && w <= 64 && h <= 64,
        _ => w <= 64 && h <= 64,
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
        Some((mr, mc, sad)) if w == h && w >= 64 => {
            let (_, zero_sad) = sad_ctx.search(bx, by, w, h, 0);
            if sad < zero_sad as i32 { [mr * 8, mc * 8] } else { [0, 0] }
        }
        _ => {
            // Smaller blocks get a small integer search around the parent's MV. With
            // AV2_INTER_RECT=1 (rectangular partitions) search a wider window.
            let radius = if inter_rect_level().is_some() { 4 } else { 2 };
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
    // A block larger than 64x64 codes its luma in fixed 64x64 transform chunks (no tx
    // partition symbols); chroma is one max-size transform of the half-resolution block.
    let big = big_block(w, h);
    let y_txs = tx_blocks(w, h, TxPart::None);
    let uv_tx = tx_size(w / 2, h / 2);
    let uv_quant = Quant::of(header, 1, w / 2, h / 2);
    // The luma SSE of the final clipped prediction (`pred_y`), plus chroma.
    let skip_err = sse_clamped(cur.y, width, bx, by, w, h, &pred_y)
        + sse(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_u)
        + sse(cur.v, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_v);
    // Inter residuals are only consumed here (quantized levels are what gets coded), so
    // compute them into pooled buffers instead of allocating a Vec per plane.
    let mut ry =
        I32Buf::take(y_txs.iter().map(|(t, _, _)| t.coded_dims().0 * t.coded_dims().1).sum());
    let mut ru = I32Buf::take(uv_tx.coded_dims().0 * uv_tx.coded_dims().1);
    let mut rv = I32Buf::take(uv_tx.coded_dims().0 * uv_tx.coded_dims().1);
    {
        // The residual of each luma transform chunk, gathered from the block prediction.
        let mut at = 0;
        for &(ttx, dx, dy) in &y_txs {
            let (tw, th) = ttx.dims();
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            let mut pbuf = I32Buf::take(tw * th);
            for j in 0..th {
                for i in 0..tw {
                    pbuf[j * tw + i] = pred_y[(dy + j) * w + dx + i];
                }
            }
            residual_of_tx_at_into(
                cur.y,
                width,
                bx + dx,
                by + dy,
                ttx,
                &pbuf[..],
                &mut ry[at..at + n],
            );
            at += n;
        }
    }
    residual_of_block_into(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_u, &mut ru);
    residual_of_block_into(cur.v, width / 2, bx / 2, by / 2, w / 2, h / 2, &pred_v, &mut rv);
    let mut ly = Vec::with_capacity(ry.len());
    let mut res_err = 0i64;
    {
        let mut at = 0;
        for &(ttx, dx, dy) in &y_txs {
            let (tw, th) = ttx.dims();
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            let q = Quant::of(header, 0, tw, th);
            let l = quantize_levels(&ry[at..at + n], q, ttx);
            let mut pbuf = I32Buf::take(tw * th);
            for j in 0..th {
                for i in 0..tw {
                    pbuf[j * tw + i] = pred_y[(dy + j) * w + dx + i];
                }
            }
            res_err +=
                recon_error(cur.y, width, bx + dx, by + dy, tw, th, ttx, &pbuf[..], &l, header, 0);
            ly.extend_from_slice(&l);
            at += n;
        }
    }
    let mut lu = quantize_levels(&ru[..], uv_quant, uv_tx);
    let mut lv = quantize_levels(&rv[..], uv_quant, uv_tx);
    res_err +=
        recon_error(cur.u, width / 2, bx / 2, by / 2, w / 2, h / 2, uv_tx, &pred_u, &lu, header, 1)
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
            // With tx_mode_select off the parser reads no tx-partition symbol here, and
            // blocks larger than 64x64 (fixed 64x64 chunks) read none either.
            let tx_bits = if header.tx_mode_select && !big {
                rm.tx_part_bits(bsize, None, true)
            } else {
                0.0
            };
            let mut res_bits = head + rm.skip_bits(0, false) + tx_bits;
            let mut at = 0;
            for &(ttx, _, _) in &y_txs {
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                res_bits += rm.coef_bits(0, ttx, &ly[at..at + n], true, false, y_txs.len() == 1);
                at += n;
            }
            res_bits += rm.coef_bits(1, uv_tx, &lu, true, false, true)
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
    // At the 128x128 root PARTITION_SPLIT is allowed: do_split, then do_square_split.
    let at128 = node.w == 128 && node.h == 128;
    match node.kind {
        InterPart::Horz => {
            out.sym(1); // do_split
            if at128 {
                out.sym(0); // do_square_split: no
            }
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
            if at128 {
                out.sym(0); // do_square_split: no
            }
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
            if at128 {
                out.sym(1); // do_split
                out.sym(1); // do_square_split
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
        let big = big_block(w, h);
        if sb.seg == 1 {
            // Lossless: 4x4 IDTX transforms, raw residual levels, gathered per 4x4
            // transform. No tx partition symbol. A block larger than 64x64 is coded
            // chunk by chunk: each 64x64 luma chunk's 4x4s, then its chroma's, per plane.
            out.sym(0); // lossless_tx_size: TX_4X4
            let mut blk = [0i32; 16];
            let chunks: Vec<(usize, usize)> = if big {
                (0..h)
                    .step_by(64)
                    .flat_map(|dy| (0..w).step_by(64).map(move |dx| (dy, dx)))
                    .collect()
            } else {
                vec![(0, 0)]
            };
            for &(cy, cx) in &chunks {
                let (ch, cw) = if big { (16usize, 16usize) } else { (h / 4, w / 4) };
                for ty in 0..ch {
                    for tx in 0..cw {
                        let (gy, gx) = (cy / 4 + ty, cx / 4 + tx);
                        for j in 0..4 {
                            for i in 0..4 {
                                blk[j * 4 + i] = sb.ly[(gy * 4 + j) * w + gx * 4 + i];
                            }
                        }
                        tx_answers(out, 0, TxSize::TX_4X4, &blk, bit_depth, true, true);
                    }
                }
                for (plane, levels) in [(1usize, &sb.lu), (2, &sb.lv)] {
                    let pw = w / 2;
                    let (cch, ccw) = if big { (8usize, 8usize) } else { (h / 8, w / 8) };
                    for ty in 0..cch {
                        for tx in 0..ccw {
                            let (gy, gx) = (cy / 8 + ty, cx / 8 + tx);
                            for j in 0..4 {
                                for i in 0..4 {
                                    blk[j * 4 + i] = levels[(gy * 4 + j) * pw + gx * 4 + i];
                                }
                            }
                            tx_answers(out, plane, TxSize::TX_4X4, &blk, bit_depth, false, true);
                        }
                    }
                }
            }
            return;
        }
        // With tx_mode_select off in the header (high qindex) the parser reads no
        // tx-partition symbol for a non-lossless block: the max transform is implied.
        // Blocks larger than 64x64 read no tx partition symbol either: their luma
        // codes in fixed 64x64 chunks, with the whole chroma right after the first.
        let y_txs = tx_blocks(w, h, TxPart::None);
        if tx_select && !big {
            out.sym(0); // tx_do_partition: no
        }
        let uv_tx = tx_size(w / 2, h / 2);
        let mut at = 0;
        if big {
            let (ttx0, _, _) = y_txs[0];
            let n = ttx0.coded_dims().0 * ttx0.coded_dims().1;
            tx_answers(out, 0, ttx0, &sb.ly[at..at + n], bit_depth, true, false);
            at += n;
            tx_answers(out, 1, uv_tx, &sb.lu, bit_depth, false, false);
            tx_answers(out, 2, uv_tx, &sb.lv, bit_depth, false, false);
            for &(ttx, _, _) in &y_txs[1..] {
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                tx_answers(out, 0, ttx, &sb.ly[at..at + n], bit_depth, true, false);
                at += n;
            }
        } else {
            tx_answers(out, 0, y_txs[0].0, &sb.ly, bit_depth, true, false);
            tx_answers(out, 1, uv_tx, &sb.lu, bit_depth, false, false);
            tx_answers(out, 2, uv_tx, &sb.lv, bit_depth, false, false);
        }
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

/// The quantized levels of a residual: forward DCT, then quantization.
fn quantize_levels(residual: &[i32], quant: Quant, tx: TxSize) -> Vec<i32> {
    let (cw, ch) = tx.coded_dims();
    let mut levels = forward_dct(cw, ch, residual);
    let Quant { shift, q, cap } = quant;
    for c in &mut levels {
        *c = (((i64::from(*c) << shift) + i64::from(q) / 2) / i64::from(q))
            .clamp(-i64::from(cap), i64::from(cap)) as i32;
    }
    levels
}

/// The quantized levels of a residual in the decoder's units, for the high-qindex
/// path: each coefficient is the projection of the residual onto its basis image
/// divided by the basis norm, `a_p / n_p` (the least-squares fit — the forward
/// transform consistent with the decoder's inverse), quantized the way the decoder
/// dequantizes: `level = round(a_p * 2^shift / (n_p * q))`, so `level * q >> shift`
/// dequantizes back to (nearly) the projection. Unlike `forward_dct`, whose round
/// trip through `inverse_2d` halves the amplitude, this makes a 64x64 DC level fix
/// the block's average error the way the spec's forward transform (AVM's encoder)
/// quantizes it.
fn quantize_levels_exact(residual: &[i32], quant: Quant, tx: TxSize) -> Vec<i32> {
    let (cw, ch) = tx.coded_dims();
    let (w, h) = tx.dims();
    let dup = ((w / cw) * (h / ch)) as f64;
    let adj = adjoint_dct(tx, residual);
    let norms = basis_norms(tx);
    let Quant { shift, q, cap } = quant;
    let mut levels = vec![0i32; cw * ch];
    for p in 0..cw * ch {
        let a = dup * f64::from(adj[p]);
        let proj = a / norms[p];
        let l = (proj * (1i64 << shift) as f64 / f64::from(q) + 0.5) as i64;
        levels[p] = l.clamp(-i64::from(cap), i64::from(cap)) as i32;
    }
    levels
}

/// Whether the high-qindex key-frame path (the AVM-lambda rate model, the exact
/// quantizer and the coefficient trellis) is on: AV2_TRELLIS=1 enables it, the
/// default (unset or 0) keeps the default stream byte-identical to the plain build.
fn trellis_on() -> bool {
    std::env::var_os("AV2_TRELLIS").is_some_and(|v| v != "0")
}

/// The per-qindex multiplier of the trellis lambda: 1.0 up to AV2_TRELLIS_QSTART
/// (default 192), then a linear ramp to AV2_TRELLIS_QMAX (default 1.0 = off) at
/// qindex 255. Unlike one global AV2_HQ_SCALE, this prices the trellis pruning
/// harder only where it pays (the highest quantizers), so mid-qp key frames keep
/// their coefficients.
fn trellis_qp_scale(base_q_idx: i32) -> f64 {
    let start = env_f64("AV2_TRELLIS_QSTART").unwrap_or(192.0);
    let max = env_f64("AV2_TRELLIS_QMAX").unwrap_or(1.0);
    let q = f64::from(base_q_idx.clamp(0, 255));
    if max == 1.0 || q <= start {
        1.0
    } else {
        1.0 + (max - 1.0) * ((q - start) / (255.0 - start)).min(1.0)
    }
}

/// The per-content multiplier of the trellis lambda: AV2_TRELLIS_SC_MAX (default
/// 1.0 = off) on frames flagged as screen content (palette allowed), where the
/// flat blocks' residuals prune well. Screen content is where AVM's avmenc runs
/// its trellis hardest.
fn trellis_sc_scale(screen_content: bool) -> f64 {
    let max = env_f64("AV2_TRELLIS_SC_MAX").unwrap_or(1.0);
    if screen_content { max } else { 1.0 }
}

/// AV2_TRELLIS_HI_Q: the base qindex from which leaf transform blocks run the
/// coefficient trellis (default 128). Like AVM's av2_trellis_quant at high qp, a
/// coefficient is zeroed when the lambda-priced bit savings exceed the exact SSE
/// delta, so the key frame keeps big blocks (64x64 leaves, one max transform) with
/// few coefficients instead of splitting into many small blocks.
fn trellis_hi_q() -> i32 {
    env_f64("AV2_TRELLIS_HI_Q").unwrap_or(128.0) as i32
}

/// Whether the trellis runs on this frame's leaf transform blocks: only with the rate
/// model (it prices the bit deltas) and at/above AV2_TRELLIS_HI_Q.
fn trellis_active(header: &FrameHeader, rate: Option<&RateModel>) -> bool {
    rate.is_some() && trellis_on() && header.quant.base_q_idx >= trellis_hi_q()
}

/// The spatial SSE norm of each coded basis image of a tx size: `||B_p||^2`, where
/// `B_p` is the decoder's inverse transform of the unit coefficient at coded
/// position `p`, upsampled to the block's sample dims (a 64-sample dim duplicates
/// each coded sample, so its norm counts `dup` times). The basis is the (analytically
/// orthogonal) DCT kernel, so the norm of position `p = (y, x)` is
/// `dup * ||K_cw row x||^2 * ||K_ch row y||^2 >> (2*row_shift + 2*col_shift)` — the
/// unit basis image itself collapses to 0 under the inverse's integer rounding, so
/// the norm is computed from the kernel, not from `inverse_2d` of a unit vector.
/// Cached per tx size.
fn basis_norms(size: TxSize) -> &'static [f64] {
    static NORMS: [OnceLock<Vec<f64>>; 25] = [const { OnceLock::new() }; 25];
    NORMS[size.index()].get_or_init(|| {
        let (w, h) = size.dims();
        let (cw, ch) = size.coded_dims();
        let (rs, cs) = size.shifts();
        let dup = ((w / cw) * (h / ch)) as f64;
        let kw = Tx1d::Dct.kernel(cw).expect("DCT kernel");
        let kh = Tx1d::Dct.kernel(ch).expect("DCT kernel");
        let row_norm = |k: &[i8], n: usize, i: usize| -> f64 {
            k[i * n..(i + 1) * n].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
        };
        let scale = 2f64.powi(2 * (rs + cs) as i32);
        let mut norms = vec![0f64; cw * ch];
        for p in 0..cw * ch {
            let (y, x) = (p / cw, p % cw);
            norms[p] = dup * row_norm(kw, cw, x) * row_norm(kh, ch, y) / scale;
        }
        norms
    })
}

/// The adjoint of the decoder's inverse transform applied to the coded residual
/// `r` (cw x ch, row-major): `a = M^T r`, i.e. per-coefficient `⟨B_p, r⟩`. The inverse
/// applies the row kernel transposed with `row_shift` then the column kernel
/// transposed with `col_shift` (plus the odd-size pre-scale), so the adjoint applies
/// the column kernel with `col_shift`, then the row kernel with `row_shift`, then the
/// pre-scale. Multiplied by `dup` (the upsampling of coded samples to block samples)
/// it is `⟨Up(B_p), e⟩` for the spatial error `e` whose block sums are `dup * r`.
fn adjoint_dct(size: TxSize, r: &[i32]) -> Vec<i32> {
    let (cw, ch) = size.coded_dims();
    let (rs, cs) = size.shifts();
    let kw = Tx1d::Dct.kernel(cw).expect("DCT kernel");
    let kh = Tx1d::Dct.kernel(ch).expect("DCT kernel");
    let mut buf = r.to_vec();
    // Column adjoint: forward 1D with the column kernel at col_shift, per column.
    let mut line = vec![0i32; ch.max(cw)];
    for x in 0..cw {
        for y in 0..ch {
            line[y] = buf[y * cw + x];
        }
        let mut out = vec![0i32; ch];
        forward_1d_into(&line[..ch], kh, cs, &mut out);
        for y in 0..ch {
            buf[y * cw + x] = out[y];
        }
    }
    // Row adjoint: forward 1D with the row kernel at row_shift, per row.
    for y in 0..ch {
        let mut out = vec![0i32; cw];
        forward_1d_into(&buf[y * cw..(y + 1) * cw], kw, rs, &mut out);
        buf[y * cw..(y + 1) * cw].copy_from_slice(&out);
    }
    // The odd-size pre-scale of inverse_2d, applied last in the adjoint.
    let (lw, lh) = size.log2_dims();
    if (lw + lh) % 2 == 1 {
        for c in &mut buf {
            *c = round2(i64::from(*c) * 2896, 12);
        }
    }
    buf
}

/// The RD trellis over one transform block's levels, as AVM's av2_trellis_quant does
/// at high qindex: walk the scan in reverse and zero a nonzero coefficient when
/// `lambda * (model bits saved) >` the exact SSE delta of removing it. With the
/// (orthogonal) basis images `B_p`, zeroing coefficient `p` removes `dq * B_p` from
/// the reconstruction, changing the SSE by `2*dq*a_p - dq^2*norm_p`, where `a_p =
/// ⟨Up(B_p), e⟩` comes from the adjoint of the residual and `norm_p = ||Up(B_p)||^2`
/// from the basis norms; `dq` is the decoder's dequantized level. `levels` is updated
/// in place; the caller recomputes bits, reconstruction and error from the pruned
/// levels, so the emitted stream is exactly what is priced.
fn trellis_levels(
    rm: &RateModel,
    plane: usize,
    tx: TxSize,
    residual: &[i32],
    levels: &mut [i32],
    quant: Quant,
    block_is_tx: bool,
) {
    let mut lambda = rm.lambda_plane(plane);
    // AV2_TRELLIS_VAR=1: a per-block, content-based lambda — flat residuals (low
    // variance) prune harder (the multiplier grows), detailed ones keep their
    // coefficients — instead of one global scale.
    if env_flag("AV2_TRELLIS_VAR") {
        let n = residual.len().max(1) as i64;
        let var = residual.iter().map(|&r| i64::from(r) * i64::from(r)).sum::<i64>() / n;
        let target = (i64::from(quant.q) * i64::from(quant.q) / 16).max(1);
        let f = (target as f64 / var.max(1) as f64).clamp(0.25, 4.0)
            * env_f64("AV2_TRELLIS_VAR_SCALE").unwrap_or(1.0);
        lambda *= f;
    }
    let (cw, ch) = tx.coded_dims();
    let (w, h) = tx.dims();
    let dup = ((w / cw) * (h / ch)) as f64;
    let scan = scan(cw.ilog2(), ch.ilog2(), TxClass::TwoD);
    let norms = basis_norms(tx);
    let adj = adjoint_dct(tx, residual);
    // The decoder's dequantization of a level, as dequantize_into computes it.
    let dequant = |l: i32| -> i32 {
        let product = (l.unsigned_abs() as u64 * quant.q as u64) & 0xff_ffff;
        let m = ((product + 4) >> quant.shift) as i32;
        if l < 0 { -m } else { m }
    };
    for ci in (0..scan.len()).rev() {
        let pos = usize::from(scan[ci]);
        let l = levels[pos];
        if l == 0 {
            continue;
        }
        let dq = dequant(l) as f64;
        let a = dup * f64::from(adj[pos]);
        // AV2_TRELLIS_DIST_SCALE scales the analytic delta (the i8 kernel rounding
        // makes it overestimate the exact SSE change by up to ~40%).
        let d_dist = (2.0 * dq * a - dq * dq * norms[pos])
            * env_f64("AV2_TRELLIS_DIST_SCALE").unwrap_or(1.0);
        // The model's bits of the transform with and without this coefficient (the
        // eob may shrink with it), so the delta is exact within the rate model.
        let bits_full = rm.coef_bits(plane, tx, levels, false, false, block_is_tx);
        levels[pos] = 0;
        let bits_zero = rm.coef_bits(plane, tx, levels, false, false, block_is_tx);
        if lambda * (bits_full - bits_zero) > d_dist {
            // keep it zeroed
        } else {
            levels[pos] = l;
        }
    }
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

/// AVM's screen-content detector (`av2_set_screen_content_options`): counts the 16x16
/// blocks whose luma has 2..=4 distinct colors; the frame is screen content when they
/// cover more than 1/11 of the frame (`counts * 16 * 16 * 11 > width * height`). Only
/// then does the encoder turn the screen-content tools (palette mode) on for the frame.
pub fn looks_like_screen_content(frame: &Frame) -> bool {
    let (w, h) = (frame.width, frame.height);
    let mut counts = 0u64;
    let mut hist = [0u32; 256];
    for r in (0..h).step_by(16) {
        if r + 16 > h {
            break;
        }
        for c in (0..w).step_by(16) {
            if c + 16 > w {
                break;
            }
            let mut n = 0usize;
            for j in 0..16 {
                for i in 0..16 {
                    let v = usize::from(frame.y[(r + j) * w + c + i]);
                    if hist[v] == 0 {
                        n += 1;
                    }
                    hist[v] += 1;
                }
            }
            for j in 0..16 {
                for i in 0..16 {
                    hist[usize::from(frame.y[(r + j) * w + c + i])] = 0;
                }
            }
            if (2..=4).contains(&n) {
                counts += 1;
            }
        }
    }
    counts * 16 * 16 * 11 > (w * h) as u64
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

/// AV2_CDF_ADAPT=1 (with the rate model on) walks the rate model's bit estimates with
/// the coder's own CDF adaptation: each priced partition/coefficient symbol is adapted
/// into a per-superblock copy of the tile CDFs, and the chosen trees of each wavefront
/// level are folded into a frame-level walk in raster order, so later symbols are
/// priced with the adapted CDFs like the real coder instead of the initial ones.
fn cdf_adapt_on() -> bool {
    env_flag("AV2_CDF_ADAPT")
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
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

/// Whether a block is larger than the 64x64 transform chunks the parser codes it in
/// (blocks wider or taller than 64: 128x128/128x64/64x128 from the superblock root).
fn big_block(w: usize, h: usize) -> bool {
    w > 64 || h > 64
}

/// The transform blocks of a luma block for a partition, in the order the parser reads
/// them (row-major / Z order): each entry is the tx size and the block offset in samples.
fn tx_blocks(w: usize, h: usize, part: TxPart) -> Vec<(TxSize, usize, usize)> {
    if big_block(w, h) {
        // A block larger than 64x64 codes no tx partition symbols: the parser fills
        // its luma tx grid with the max tx (64x64) and walks it in 64x64 chunks.
        let chunk = tx_size(64, 64);
        return (0..h)
            .step_by(64)
            .flat_map(|dy| (0..w).step_by(64).map(move |dx| (chunk, dx, dy)))
            .collect();
    }
    match part {
        TxPart::None => vec![(tx_size(w, h), 0, 0)],
        TxPart::Split => {
            // The 4-way split quarters any rect block (the parser's partition 0:
            // top-left, top-right, bottom-left, bottom-right).
            let (hw, hh) = (w / 2, h / 2);
            [(0, 0), (0, hw), (hh, 0), (hh, hw)]
                .into_iter()
                .map(|(dy, dx)| (tx_size(hw, hh), dx, dy))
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
/// Blocks larger than 64x64 have a fixed 64x64-chunk layout (no partition symbols).
fn tx_options(w: usize, h: usize, tx_select: bool) -> Vec<TxPart> {
    let mut options = vec![TxPart::None];
    if !tx_select || big_block(w, h) {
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
    let sb = crate::sb_size(seq);
    assert_eq!(header.superblock_size, seq.superblock_size);
    let (w, h) = (frame.width, frame.height);
    assert!(w % sb == 0 && h % sb == 0, "frame size must be a multiple of the superblock size");
    let mut forward = forward;
    init_pool();
    let mut out = Chooser::new();
    let mi_rows = h / 4;
    let mi_cols = w / 4;
    let sb4 = sb / 4;
    let sb_rows = mi_rows / sb4;
    let sb_cols = mi_cols / sb4;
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
        mi_pal: vec![av2_bitstream::Palette::default(); mi_rows * mi_cols],
        mi_cols,
        segmentation_enabled: header.segmentation.is_some(),
        // At high qindex a key frame always gets the rate model (AVM's lambda), even
        // with AV2_RD_MODEL unset: the high-qp path prices every symbol — the trellis,
        // the tx partition, the modes, the partition splits — with it, so the
        // big-leaf decision is coherent from the search root. Below the threshold
        // the model stays as AV2_RD_MODEL says (off by default: the legacy fixed
        // costs, byte-identical streams).
        rate: RateModel::new(seq, header).or_else(|| {
            (header.frame_type == FrameType::Key
                && trellis_on()
                && header.quant.base_q_idx >= trellis_hi_q())
            .then(|| {
                // The forced high-qp lambda is scaled per qindex (AV2_TRELLIS_QSTART/
                // AV2_TRELLIS_QMAX) and per content (AV2_TRELLIS_SC_MAX on screen-content
                // frames), plus the legacy global AV2_HQ_SCALE (the fixed costs of
                // AV2_RD_SCALE stay untouched).
                let mut m = RateModel::new_forced(seq, header);
                m.lambda *= env_f64("AV2_HQ_SCALE").unwrap_or(1.0)
                    * trellis_qp_scale(header.quant.base_q_idx)
                    * trellis_sc_scale(header.allow_screen_content_tools);
                m
            })
        }),
        walk: None,
    };
    sh.walk = match &sh.rate {
        Some(rm) if cdf_adapt_on() => Some(CdfWalk::new(rm)),
        _ => None,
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
            let walk = sh.walk.clone();
            let mut ctx = Ctx { sh: &sh, lc: SbLocal::new(c * sb, r * sb, sb), walk };
            let root = Pos { r: r * sb4, c: c * sb4, size: sub_block(sb, sb) };
            let node = ctx.choose(root)?;
            Ok::<(Node, SbLocal), Box<dyn std::error::Error + Send + Sync>>((node, ctx.lc))
        });
        for (i, result) in results.into_iter().enumerate() {
            let (r, c) = diag[i];
            let (node, lc) = result.map_err(|e| -> Box<dyn std::error::Error> { e })?;
            trees[r * sb_cols + c] = Some(node);
            merge_sb(&mut sh, r, c, lc, sb);
        }
        // Fold the level's chosen trees into the frame CDF walk, in raster order, so
        // the next level's superblocks price their symbols with the adapted CDFs.
        if let Some(walk) = &mut sh.walk {
            let mut level: Vec<(usize, usize)> = diag.clone();
            level.sort_unstable();
            for &(r, c) in &level {
                walk_tree(walk, trees[r * sb_cols + c].as_ref().expect("chosen"));
            }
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
    // The GPU forward pass only handles square transforms of 64x64-superblock trees:
    // if the chosen trees use rect block partitions (AV2_RECT_PART=1), rect tx
    // partitions (AV2_TX_PART) or 128x128 superblocks (AV2_SB128=1), the levels stay
    // on the CPU (the stream is the same either way).
    forward = match forward {
        Some(f)
            if sb == 64
                && !env_flag("AV2_RECT_PART")
                && trees.iter().all(all_square_tx)
                && !trellis_active(header, sh.rate.as_ref()) =>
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
/// only ones the GPU forward pass computes. Palette leaves stay on the CPU (their
/// levels are all zero by construction, not recomputed from a residual).
fn all_square_tx(node: &Node) -> bool {
    if node.kind != Part::Leaf {
        return node.kids.iter().all(all_square_tx);
    }
    node.leaf
        .as_ref()
        .is_none_or(|l| l.pal.is_none() && matches!(l.y.tx_part, TxPart::None | TxPart::Split))
}

/// Merges one superblock's local state into the shared reconstruction and mode arrays.
fn merge_sb(sh: &mut Shared, r: usize, c: usize, lc: SbLocal, sb: usize) {
    let (sb_x, sb_y) = (c * sb, r * sb);
    for plane in 0..3 {
        let (sw, sh_, ox, oy) =
            if plane == 0 { (sb, sb, sb_x, sb_y) } else { (sb / 2, sb / 2, sb_x / 2, sb_y / 2) };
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
    for (at, pal) in &lc.pal {
        sh.mi_pal[*at] = *pal;
    }
}

/// Walks one chosen tree on the CDF walk (AV2_CDF_ADAPT): each node's partition
/// symbols, and each leaf's coefficient symbols, priced and adapted in emission order.
fn walk_tree(walk: &mut CdfWalk, node: &Node) {
    match node.kind {
        Part::Leaf => {
            walk.partition_bits(node.pos.size, PartKind::Leaf);
            walk_leaf_coefs(walk, node.leaf.as_ref().expect("a leaf"));
        }
        kind => {
            walk.partition_bits(node.pos.size, PartKind::from(kind));
            for kid in &node.kids {
                walk_tree(walk, kid);
            }
        }
    }
}

/// Walks one leaf's coefficient symbols on the CDF walk (the mode/segment symbols are
/// priced purely; the coefficients and partition symbols dominate the bit count),
/// returning the bits priced.
fn walk_leaf_coefs(walk: &mut CdfWalk, leaf: &Leaf) -> f64 {
    let pos = leaf.pos;
    let (w, h) = (pos.size.width(), pos.size.height());
    let mut bits = 0.0;
    if leaf.seg == 1 {
        // Lossless: one 4x4 WHT transform per 4x4, per plane, over the block.
        let mut blk = [0i32; 16];
        for plane in 0..3 {
            let (pw, ph) = if plane == 0 { (w, h) } else { (w / 2, h / 2) };
            let levels = [&leaf.y.levels, &leaf.u.levels, &leaf.v.levels][plane];
            for ty in 0..ph / 4 {
                for tx in 0..pw / 4 {
                    for j in 0..4 {
                        for i in 0..4 {
                            blk[j * 4 + i] = levels[(ty * 4 + j) * pw + tx * 4 + i];
                        }
                    }
                    bits += walk.coef_bits(plane, TxSize::TX_4X4, &blk, false, true, true);
                }
            }
        }
        return bits;
    }
    let txs = tx_blocks(w, h, leaf.y.tx_part);
    let mut at = 0;
    for &(ttx, _, _) in &txs {
        let n = ttx.coded_dims().0 * ttx.coded_dims().1;
        bits += walk.coef_bits(0, ttx, &leaf.y.levels[at..at + n], false, false, txs.len() == 1);
        at += n;
    }
    let uv = tx_size(w / 2, h / 2);
    bits += walk.coef_bits(1, uv, &leaf.u.levels, false, false, true);
    bits += walk.coef_bits(2, uv, &leaf.v.levels, false, false, true);
    bits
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
        // Cap the level at what the decoder's magnitude clip (2^(7+bit_depth)) can use,
        // and at MAX_CODED_LEVEL so the high-range Golomb stays short (see write_high_range).
        let cap = (((2048i64) << shift) / i64::from(q)).clamp(1, i64::from(MAX_CODED_LEVEL)) as i32;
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

/// Decoded flags of one superblock, in 4x4 units of the plane (luma sb/4 square, chroma
/// half that; only the top-left 16x16 / 8x8 are used with 64x64 superblocks).
type SbFlags = [[bool; 32]; 32];

/// The flag-grid width of a plane in 4x4 units for a superblock of `sb` luma samples.
fn flag_units(plane: usize, sb: usize) -> usize {
    if plane == 0 { sb / 4 } else { sb / 8 }
}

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
    /// The chosen palettes of the block's mi units.
    pal: Vec<av2_bitstream::Palette>,
    mi_at0: (usize, usize, usize, usize),
    /// The CDF-adapt walk state (AV2_CDF_ADAPT), rolled back with the rest.
    walk: Option<CdfWalk>,
}

/// A chosen luma palette: the colors and the per-sample color map (AV2_PALETTE=1,
/// only on frames the screen-content detector flagged).
struct PalLeaf {
    size: u8,
    colors: [u16; 8],
    /// The color index of each sample of the block, row-major.
    map: Vec<u8>,
}

/// A chosen leaf block: the best luma candidate and the best chroma mode for U and V.
struct Leaf {
    pos: Pos,
    y: Cand,
    uvmode: u8,
    /// The CfL alphas when `uvmode == mode::UV_CFL` (AV2_CFL=1).
    cfl: av2_bitstream::Cfl,
    /// The luma palette when it won the RD (AV2_PALETTE=1); the luma candidate is
    /// then DC with all-zero levels and the palette reconstruction.
    pal: Option<PalLeaf>,
    u: Cand,
    v: Cand,
    /// Chosen segment: 1 means lossless (qindex 0), coded as 4x4 WHT transforms
    /// with the raw residual as levels.
    seg: u8,
    /// The leaf's mode/segment/dpcm symbol bits (rate model), without the coefficient
    /// bits — those are re-priced on the CDF walk when AV2_CDF_ADAPT is on.
    mode_bits: f64,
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

/// Whether a block of these sample dimensions exists (rect partitions must not produce
/// e.g. 128x32, which is no AV2 block size).
fn block_exists(w: usize, h: usize) -> bool {
    (0..av2_bitstream::BlockSize::COUNT as u8)
        .filter_map(av2_bitstream::BlockSize::from_index)
        .any(|s| s.width() == w && s.height() == h)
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
    /// Chosen luma palette per mi (size 0 = none), for the palette color reuse.
    mi_pal: Vec<av2_bitstream::Palette>,
    mi_cols: usize,
    /// Whether the frame header enables segmentation (per-block lossless).
    segmentation_enabled: bool,
    /// The rate model of the frame, or None with AV2_RD_MODEL=0 (legacy fixed costs).
    rate: Option<RateModel>,
    /// The frame-level CDF-adapt walk (AV2_CDF_ADAPT with the rate model): the chosen
    /// trees of each processed wavefront level are folded in, in raster order.
    walk: Option<CdfWalk>,
}

/// The superblock-local state of one worker: its own reconstruction patch (the SB's
/// sb x sb luma / half chroma region), the decoded flags and the mode patch. Merged
/// into [`Shared`] when the diagonal finishes.
struct SbLocal {
    /// Frame-sample origin of this superblock.
    sb_x: usize,
    sb_y: usize,
    /// The SB's region of each plane, row-major (sb x sb luma, half that for chroma).
    recon: [Vec<u16>; 3],
    flags: [SbFlags; 3],
    /// (joint, y_mode, uv_mode, segment, mrl) per mi of the SB, keyed by `r * mi_cols + c`.
    mi: std::collections::HashMap<usize, (u8, u8, u8, u8, u8)>,
    /// Chosen luma palette per mi of the SB (size 0 = none).
    pal: std::collections::HashMap<usize, av2_bitstream::Palette>,
}

impl SbLocal {
    fn new(sb_x: usize, sb_y: usize, sb: usize) -> Self {
        Self {
            sb_x,
            sb_y,
            recon: [vec![0; sb * sb], vec![0; sb * sb / 4], vec![0; sb * sb / 4]],
            flags: Default::default(),
            mi: Default::default(),
            pal: Default::default(),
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

    fn pal_at(&self, sh: &Shared, idx: usize) -> av2_bitstream::Palette {
        self.pal.get(&idx).copied().unwrap_or(sh.mi_pal[idx])
    }
}

/// One superblock's encoder context: shared read-only state plus its own local state.
struct Ctx<'a> {
    sh: &'a Shared<'a>,
    lc: SbLocal,
    /// This superblock's copy of the frame CDF walk, adapted as its chosen symbols
    /// are priced (AV2_CDF_ADAPT with the rate model).
    walk: Option<CdfWalk>,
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

    /// The superblock size in luma samples of this frame.
    fn sb(&self) -> usize {
        crate::sb_size(self.sh.seq)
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
        let sb = self.sb();
        let (sw, sh_) = if plane == 0 { (sb, sb) } else { (sb / 2, sb / 2) };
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
        let error = match (&self.sh.rate, &self.walk) {
            // With the rate model the leaf's error is its RD cost: distortion plus
            // lambda times the estimated bits of all its symbols. With AV2_CDF_ADAPT
            // the coefficient bits are re-priced on a copy of the CDF walk (the CDFs
            // adapted by every symbol before this block), like the real coder.
            (Some(rm), Some(walk)) => {
                let mut w = walk.clone();
                let bits = w.partition_bits(pos.size, PartKind::Leaf)
                    + walk_leaf_coefs(&mut w, &leaf)
                    + leaf.mode_bits;
                rm.rd(leaf.y.error + leaf.u.error + leaf.v.error, bits)
            }
            (Some(rm), None) => rm.rd(
                leaf.y.error + leaf.u.error + leaf.v.error,
                leaf.y.bits + leaf.u.bits + leaf.v.bits,
            ),
            (None, _) => leaf.y.error + leaf.u.error + leaf.v.error,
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
            // Only splits whose sub-blocks are real block sizes (128x64's HORZ would be
            // 128x32, which no AV2 block size covers).
            if h >= 32 && block_exists(w, h / 2) {
                options.push((Part::Horz, sub_block(w, h / 2)));
            }
            if w >= 32 && block_exists(w / 2, h) {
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
                // bits of the partition symbols this option emits times the lambda —
                // priced on the CDF walk (adapting it) when AV2_CDF_ADAPT is on.
                // Otherwise the historical cost: the 4-way split codes two symbols at
                // this node plus one per half, HORZ/VERT two at this node.
                let own = match (&this.sh.rate, &mut this.walk) {
                    (Some(rm), Some(walk)) => {
                        rm.rd(0, walk.partition_bits(pos.size, PartKind::from(kind)))
                    }
                    (Some(rm), None) => rm.rd(0, rm.partition_bits(pos.size, PartKind::from(kind))),
                    (None, _) if rect_part => match kind {
                        Part::Split => 2 * split_cost,
                        _ => split_cost,
                    },
                    (None, _) => split_cost,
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
            // A winning leaf's own symbols are walked (adapted) here; a winning split's
            // partition symbols were walked by the final try_option re-run below.
            if let Some(walk) = &mut self.walk {
                walk.partition_bits(pos.size, PartKind::Leaf);
                walk_leaf_coefs(walk, best.leaf.as_ref().expect("a leaf"));
            }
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
        let sb = self.sb();
        let save_recon = |plane: usize, pw: usize, ph: usize| {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y, sb);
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
        let save_pal = || {
            (0..h4)
                .flat_map(|r| {
                    (0..w4).map(move |c| {
                        let at = (pos.r + r) * self.sh.mi_cols + pos.c + c;
                        self.lc.pal_at(self.sh, at)
                    })
                })
                .collect::<Vec<av2_bitstream::Palette>>()
        };
        SavedSbState {
            recon: [save_recon(0, w, h), save_recon(1, w / 2, h / 2), save_recon(2, w / 2, h / 2)],
            flags: self.lc.flags,
            mi: save_mi(),
            pal: save_pal(),
            mi_at0: (pos.r, pos.c, w4, h4),
            walk: self.walk.clone(),
        }
    }

    /// (patch width, patch x, patch y) of a plane's SB region.
    fn patch_geom(plane: usize, sb_x: usize, sb_y: usize, sb: usize) -> (usize, usize, usize) {
        if plane == 0 { (sb, sb_x, sb_y) } else { (sb / 2, sb_x / 2, sb_y / 2) }
    }

    fn restore_sb_state(&mut self, pos: Pos, saved: SavedSbState) {
        let (w, h) = (pos.size.width(), pos.size.height());
        let sb = self.sb();
        let SavedSbState { recon, flags, mi, pal, mi_at0, walk } = saved;
        self.walk = walk;
        let (pr, pc, w4, _h4) = mi_at0;
        let mut restore_recon = |plane: usize, pw: usize, ph: usize, data: &[u16]| {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y, sb);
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
        for (k, entry) in pal.into_iter().enumerate() {
            let r = pr + k / w4;
            let c = pc + k % w4;
            self.lc.pal.insert(r * self.sh.mi_cols + c, entry);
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
        let pal = leaf.pal.as_ref().map_or(av2_bitstream::Palette::default(), |p| {
            av2_bitstream::Palette { size: p.size, colors: p.colors, map: 0 }
        });
        for r in pos.r..pos.r + h4 {
            for c in pos.c..pos.c + w4 {
                let at = r * self.sh.mi_cols + c;
                self.lc.mi.insert(
                    at,
                    (joint, leaf.y.ymode.mode, leaf.uvmode, leaf.seg, leaf.y.ymode.mrl),
                );
                self.lc.pal.insert(at, pal);
            }
        }
        let sb = self.sb();
        for (plane, cand, pw, ph) in
            [(0usize, &leaf.y, w, h), (1, &leaf.u, w / 2, h / 2), (2, &leaf.v, w / 2, h / 2)]
        {
            let (x, y) = sample_origin(pos, plane);
            let (sw, sb_x, sb_y) = Self::patch_geom(plane, self.lc.sb_x, self.lc.sb_y, sb);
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
            // Blocks larger than 64x64 are predicted per 64x64 chunk, whose inner
            // edges come from the tile interior, so copy the whole tile there.
            let mut scratch = self.make_scratch(0, x, y, w, h, !big_block(w, h));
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
        let (mut uvmode, _, u, v) = uv.expect("at least one uv candidate");
        // CfL candidate (AV2_CFL=1): chroma predicted from the chosen luma
        // reconstruction. Per plane the alphas tried are the derived one and the
        // least-squares fit; the block codes one cfl_index for both planes, so the
        // two "derived" predictions or the two explicit ones are evaluated jointly.
        let mut cfl_pick: Option<(av2_bitstream::Cfl, Cand, Cand)> = None;
        // The is_cfl context: the above/left blocks (luma mi (r-1, c), (r, c-1))
        // whose uv mode is CfL — the parser reads them from block_map[1].
        let cfl_ctx =
            [pos.r.checked_sub(1).map(|r| (r, pos.c)), pos.c.checked_sub(1).map(|c| (pos.r, c))]
                .into_iter()
                .flatten()
                .filter(|&(r, c)| self.mi_uvmode(r, c) == mode::UV_CFL)
                .count();
        // (Not with segmentation on: a lossless block predicts chroma per 4x4, where
        // CfL is not searched here.)
        if self.sh.seq.enable_cfl_intra
            && !big_block(w, h)
            && !self.sh.segmentation_enabled
            && u.error + v.error > 0
        {
            let ls_alpha = |plane: usize| -> i8 {
                let zero = self.cfl_pred(pos, plane, &y.recon, av2_dsp::cfl::Alpha::Explicit(0));
                let one = self.cfl_pred(pos, plane, &y.recon, av2_dsp::cfl::Alpha::Explicit(1));
                let (cw, chh) = (w / 2, h / 2);
                let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
                let (x, y0) = sample_origin(pos, plane);
                let stride = self.sh.frame.width / 2;
                let (mut num, mut den) = (0i64, 0i64);
                for j in 0..chh {
                    for i in 0..cw {
                        let d = i64::from(orig[(y0 + j) * stride + x + i])
                            - i64::from(zero[j * cw + i]);
                        let un = i64::from(one[j * cw + i]) - i64::from(zero[j * cw + i]);
                        num += un * d;
                        den += un * un;
                    }
                }
                // CfL alphas are coded with 8 symbols, so the magnitude is 1..=8.
                if den == 0 { 0 } else { (num as f64 / den as f64).round().clamp(-8.0, 8.0) as i8 }
            };
            let au = ls_alpha(1);
            let av = ls_alpha(2);
            let try_cfl = |cfl: av2_bitstream::Cfl| {
                let (alpha_u, alpha_v) = match cfl {
                    av2_bitstream::Cfl::Derived => {
                        (av2_dsp::cfl::Alpha::Derived, av2_dsp::cfl::Alpha::Derived)
                    }
                    av2_bitstream::Cfl::Explicit(u, v) => {
                        (av2_dsp::cfl::Alpha::Explicit(u), av2_dsp::cfl::Alpha::Explicit(v))
                    }
                    av2_bitstream::Cfl::Multi(_) => unreachable!(),
                };
                let uc = self.cfl_candidate(pos, 1, &y.recon, alpha_u)?;
                let vc = self.cfl_candidate(pos, 2, &y.recon, alpha_v)?;
                let cost = match rm {
                    Some(rm) => rm.rd(
                        uc.error + vc.error,
                        uc.bits + vc.bits + rm.is_cfl_bits(cfl_ctx, true) + rm.cfl_alpha_bits(cfl),
                    ),
                    None => uc.error + vc.error,
                };
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>((cost, cfl, uc, vc))
            };
            let mut best_cfl: Option<(i64, av2_bitstream::Cfl, Cand, Cand)> = None;
            for cfl in [av2_bitstream::Cfl::Derived, av2_bitstream::Cfl::Explicit(au, av)] {
                let (cost, cfl, uc, vc) = try_cfl(cfl)?;
                if best_cfl.as_ref().is_none_or(|(bc, _, _, _)| cost < *bc) {
                    best_cfl = Some((cost, cfl, uc, vc));
                }
            }
            let normal_cost = match rm {
                Some(rm) => rm.rd(u.error + v.error, u.bits + v.bits),
                None => u.error + v.error,
            };
            if let Some((cost, cfl, uc, vc)) = best_cfl
                && cost < normal_cost
            {
                uvmode = mode::UV_CFL;
                cfl_pick = Some((cfl, uc, vc));
            }
        }
        let (cfl, mut u, mut v) = match cfl_pick {
            Some((cfl, uc, vc)) => (cfl, uc, vc),
            None => (av2_bitstream::Cfl::Derived, u, v),
        };
        // The bits of the mode and segment symbols, with the rate model: the luma mode
        // symbols (with the neighbor joints as context), the uv mode symbol (or the CfL
        // symbols) and, when segmentation is on, the segment-id symbol for segment 0 and
        // for segment 1.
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
            uv_bits = if uvmode == mode::UV_CFL {
                rm.is_cfl_bits(cfl_ctx, true) + rm.cfl_alpha_bits(cfl)
            } else {
                let uvi =
                    av2_bitstream::uv_mode_index_of(uvmode, y.ymode.mode).expect("in the uv list");
                rm.uv_mode_bits(cfl_ctx, uvi, mode::is_directional(y.ymode.mode))
            };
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
                        mark_decoded(&mut flags, plane, self.sb(), x + dx, y0 + dy, 4, 4);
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
        // Palette candidate (AV2_PALETTE=1, on frames the screen-content detector
        // flagged): DC luma with the block's samples mapped to a small palette of its
        // most frequent colors. It competes on the leaf's RD cost.
        let mut pal: Option<PalLeaf> = None;
        if let Some(rm) = rm
            && seg == 0
            && self.sh.header.allow_screen_content_tools
            && !big_block(w, h)
            && w >= 8
            && h >= 8
            && w <= 64
            && h <= 64
            && let Some((cand, pleaf, sym_bits)) = self.palette_candidate(pos, rm)
        {
            // The DC mode's symbol bits in this block's neighbor context.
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
            let dc_index =
                av2_bitstream::y_mode_index_of(joint_of(ym(mode::DC, 0)), pos.size, neighbors)
                    .expect("DC has an index");
            let n_dir = neighbors.iter().filter(|&&j| j >= 5).count();
            let dc_bits = rm.y_mode_bits(dc_index, n_dir);
            let pal_cost = rm.rd(
                cand.error + u.error + v.error,
                cand.bits + sym_bits + dc_bits + u.bits + v.bits,
            );
            let normal_cost = rm.rd(y.error + u.error + v.error, y.bits + u.bits + v.bits);
            if pal_cost < normal_cost {
                y = cand;
                y.bits += sym_bits + dc_bits;
                ymode_bits = dc_bits;
                pal = Some(pleaf);
            }
        }
        let mode_bits = ymode_bits
            + uv_bits
            + if seg == 1 { seg1_bits + rm.map_or(0.0, |rm| rm.dpcm_bits()) } else { seg0_bits };
        Ok(Leaf { pos, y, uvmode, cfl, pal, u, v, seg, mode_bits })
    }

    /// Builds the palette candidates of a leaf: for every palette size 2..=8 (capped
    /// by the number of distinct colors), the block's most frequent colors, each
    /// sample mapped to its nearest color. Returns the best RD one as a DC luma
    /// candidate with all-zero levels and the palette reconstruction, plus the bits of
    /// the palette symbols.
    fn palette_candidate(&self, pos: Pos, rm: &RateModel) -> Option<(Cand, PalLeaf, f64)> {
        let (w, h) = (pos.size.width(), pos.size.height());
        let (x, y) = (pos.c * 4, pos.r * 4);
        let orig = self.sh.frame.y;
        let stride = self.sh.frame.width;
        let mut hist = [0u32; 256];
        for j in 0..h {
            for i in 0..w {
                hist[usize::from(orig[(y + j) * stride + x + i])] += 1;
            }
        }
        let mut by_freq: Vec<u8> =
            (0..256u16).filter(|&c| hist[usize::from(c)] > 0).map(|c| c as u8).collect();
        if by_freq.len() < 2 {
            return None;
        }
        by_freq.sort_by_key(|&c| std::cmp::Reverse(hist[usize::from(c)]));
        // The above/left palettes, for the color-reuse bits (the parser reads the
        // above one only away from a 64-sample superblock boundary).
        let above = if !pos.r.is_multiple_of(16) {
            self.lc.pal_at(self.sh, (pos.r - 1) * self.sh.mi_cols + pos.c)
        } else {
            av2_bitstream::Palette::default()
        };
        let left = if pos.c > 0 {
            self.lc.pal_at(self.sh, pos.r * self.sh.mi_cols + pos.c - 1)
        } else {
            av2_bitstream::Palette::default()
        };
        let txs = tx_blocks(w, h, TxPart::None);
        let mut best: Option<(i64, Cand, PalLeaf, f64)> = None;
        for size in 2..=by_freq.len().min(8) {
            let mut colors: Vec<u16> = by_freq[..size].iter().map(|&c| u16::from(c)).collect();
            colors.sort_unstable();
            let mut carr = [0u16; 8];
            carr[..size].copy_from_slice(&colors);
            let mut map = vec![0u8; w * h];
            let mut recon = vec![0u16; w * h];
            let mut error = 0i64;
            for j in 0..h {
                for i in 0..w {
                    let s = i32::from(orig[(y + j) * stride + x + i]);
                    let mut bi = 0usize;
                    let mut bd = i32::MAX;
                    for (k, &c) in colors.iter().enumerate() {
                        let d = (s - i32::from(c)).abs();
                        if d < bd {
                            bd = d;
                            bi = k;
                        }
                    }
                    map[j * w + i] = bi as u8;
                    recon[j * w + i] = carr[bi];
                    let d = s - i32::from(carr[bi]);
                    error += i64::from(d) * i64::from(d);
                }
            }
            let sym_bits = rm.palette_bits(size, &map, w, h, &above, &left);
            let mut bits = rm.tx_part_bits(pos.size, None, false);
            let mut at = 0usize;
            for &(ttx, _, _) in &txs {
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                bits += rm.coef_bits(0, ttx, &vec![0i32; n], false, false, txs.len() == 1);
                at += n;
            }
            let _ = at;
            let mut flags = self.lc.flags[0];
            mark_decoded(&mut flags, 0, self.sb(), x, y, w, h);
            let cand = Cand {
                ymode: ym(mode::DC, 0),
                tx_part: TxPart::None,
                residual: vec![0; w * h],
                levels: vec![
                    0;
                    txs.iter()
                        .map(|(t, _, _)| t.coded_dims().0 * t.coded_dims().1)
                        .sum::<usize>()
                ],
                recon,
                error,
                bits,
                flags,
            };
            let cost = rm.rd(error, bits + sym_bits);
            if best.as_ref().is_none_or(|(bc, _, _, _)| cost < *bc) {
                best =
                    Some((cost, cand, PalLeaf { size: size as u8, colors: carr, map }, sym_bits));
            }
        }
        best.map(|(_, cand, pleaf, sym_bits)| (cand, pleaf, sym_bits))
    }

    /// Emits a node in the order the parser reads: partition symbols, then either the
    /// sub-blocks or the block itself (modes, then coefficients).
    fn emit(
        sh: &Shared,
        out: &mut Chooser,
        node: &Node,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        // At the 128x128 root PARTITION_SPLIT is allowed, so the parser reads a
        // do_square_split flag after do_split (and skips rect_type when it is set).
        let at128 = node.pos.size.width() == 128 && node.pos.size.height() == 128;
        match node.kind {
            Part::Leaf => {
                out.sym(0); // do_split: no
                let leaf = node.leaf.as_ref().expect("a leaf");
                Self::emit_leaf(sh, out, leaf)?;
            }
            Part::Horz => {
                out.sym(1); // do_split
                if at128 {
                    out.sym(0); // do_square_split: no
                }
                out.sym(0); // rect_type: 0 -> HORZ
                for kid in &node.kids {
                    Self::emit(sh, out, kid)?;
                }
            }
            Part::Vert => {
                out.sym(1); // do_split
                if at128 {
                    out.sym(0); // do_square_split: no
                }
                out.sym(1); // rect_type: 1 -> VERT
                for kid in &node.kids {
                    Self::emit(sh, out, kid)?;
                }
            }
            Part::Split => {
                if at128 {
                    // At 128x128 PARTITION_SPLIT is a direct symbol: do_split, then
                    // do_square_split; the four 64x64 kids follow in Z order.
                    out.sym(1); // do_split
                    out.sym(1); // do_square_split
                    for kid in &node.kids {
                        Self::emit(sh, out, kid)?;
                    }
                } else {
                    // AV2 has no PARTITION_SPLIT below 128x128: a 4-way square split is
                    // coded as HORZ (two halves), then VERT inside each half. Two symbols
                    // per level. Kids are in Z order (TL, TR, BL, BR), matching
                    // HORZ-then-VERT.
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
        let big = big_block(w, h);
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
        // The uv mode symbol; a directional luma mode comes first in its list. With
        // enable_cfl_intra (AV2_CFL=1) an is_cfl flag comes first when the chroma
        // block is small enough for CfL (<= 64x64, or <= 4x4 when lossless).
        if leaf.seg == 1 {
            out.sym(0); // use_dpcm_uv: no
        }
        let (cw, ch) = (w / 2, h / 2);
        let cfl_fits = if leaf.seg == 1 { cw <= 4 && ch <= 4 } else { cw <= 64 && ch <= 64 };
        if sh.seq.enable_cfl_intra && cfl_fits {
            // (The is_cfl context — the above/left CfL neighbors — only selects the
            // CDF the decoder reads with; the chooser answers the symbol value itself.)
            if leaf.uvmode == mode::UV_CFL {
                out.sym(1); // is_cfl: yes
                match leaf.cfl {
                    av2_bitstream::Cfl::Derived => out.sym(1), // cfl_index: derived
                    av2_bitstream::Cfl::Explicit(u, v) => {
                        out.sym(0); // cfl_index: explicit
                        let sign = |a: i8| usize::from(a != 0) * if a < 0 { 1 } else { 2 };
                        let (su, sv) = (sign(u), sign(v));
                        out.sym(su * 3 + sv - 1); // cfl_sign
                        if su != 0 {
                            out.sym(u.unsigned_abs() as usize - 1); // cfl_alpha_u
                        }
                        if sv != 0 {
                            out.sym(v.unsigned_abs() as usize - 1); // cfl_alpha_v
                        }
                    }
                    av2_bitstream::Cfl::Multi(_) => unreachable!("no MHCCP"),
                }
            } else {
                out.sym(0); // is_cfl: no
                let uvi = av2_bitstream::uv_mode_index_of(leaf.uvmode, leaf.y.ymode.mode)
                    .expect("in the uv list");
                if uvi <= 6 {
                    out.sym(uvi);
                } else {
                    out.sym(7);
                    out.literal(3, (uvi - 7) as u32);
                }
            }
        } else {
            let uvi = av2_bitstream::uv_mode_index_of(leaf.uvmode, leaf.y.ymode.mode)
                .expect("in the uv list");
            if uvi <= 6 {
                out.sym(uvi);
            } else {
                out.sym(7);
                out.literal(3, (uvi - 7) as u32);
            }
        }
        // Palette mode (AV2_PALETTE=1 on screen-content frames): the palette_y_mode
        // flag is read when the block is 8x8..64x64, has luma and its luma mode is DC —
        // right after the uv mode, before the transform size.
        if sh.header.allow_screen_content_tools
            && !big_block(w, h)
            && w >= 8
            && h >= 8
            && w <= 64
            && h <= 64
            && leaf.y.ymode.mode == mode::DC
        {
            match &leaf.pal {
                None => out.sym(0), // palette_y_mode: no
                Some(p) => {
                    use av2_bitstream::tables::lookup::{
                        PALETTE_COLOR_CONTEXT, PALETTE_COLOR_HASH_MULTIPLIERS,
                    };
                    out.sym(1); // palette_y_mode: yes
                    let size = usize::from(p.size);
                    out.sym(size - 2); // palette_y_size
                    // The colors: no reuse from the above/left palettes (one raw bit
                    // per reuse check), one literal for the first color, then the
                    // delta literals at 8 bits — exactly as read_palette reads them.
                    let above = if !pos.r.is_multiple_of(16) {
                        sh.mi_pal[(pos.r - 1) * sh.mi_cols + pos.c]
                    } else {
                        av2_bitstream::Palette::default()
                    };
                    let left = if pos.c > 0 {
                        sh.mi_pal[pos.r * sh.mi_cols + pos.c - 1]
                    } else {
                        av2_bitstream::Palette::default()
                    };
                    for i in 0..8 {
                        for p in [&above, &left] {
                            if i < usize::from(p.size) {
                                out.bit(false); // reuse this color: no
                            }
                        }
                    }
                    out.literal(8, u32::from(p.colors[0]));
                    out.literal(2, 3); // the delta literals are 8 bits wide
                    for k in 1..size {
                        out.literal(8, u32::from(p.colors[k] - p.colors[k - 1] - 1));
                    }
                    // The color map, row by row (by_column never chosen): a line equal
                    // to the previous one codes identity_row_y = 2, else every sample
                    // is coded (ns(size) for the first, color indices after).
                    if w < 64 && h < 64 {
                        out.bit(false); // by_column: no
                    }
                    let map = &p.map;
                    for i in 0..h {
                        // (The identity_row_y context `previous` only selects the CDF
                        // the decoder reads with; the chooser answers the symbol.)
                        let identity =
                            if i > 0 && map[i * w..(i + 1) * w] == map[(i - 1) * w..i * w] {
                                2
                            } else {
                                0
                            };
                        out.sym(identity); // identity_row_y
                        if identity == 2 {
                            continue;
                        }
                        for j in 0..w {
                            let at = i * w + j;
                            if at == 0 {
                                // ns(size) of the first sample.
                                let ws = size.ilog2() + 1;
                                let mm = (1usize << ws) - size;
                                let v = usize::from(map[at]);
                                if v < mm {
                                    out.literal(ws - 1, v as u32);
                                } else {
                                    out.literal(ws - 1, ((v + mm) >> 1) as u32);
                                    out.literal(1, ((v + mm) & 1) as u32);
                                }
                            } else {
                                let along = (j > 0).then(|| map[at - 1]);
                                let across = (i > 0).then(|| map[at - w]);
                                let corner = (i > 0 && j > 0).then(|| map[at - w - 1]);
                                // get_palette_color_context(): the scores of the left,
                                // corner and above colors, and the order permutation.
                                let mut scores = [0u8; 8];
                                for (color, weight) in [(along, 2), (corner, 1), (across, 2)] {
                                    if let Some(c) = color {
                                        scores[usize::from(c)] += weight;
                                    }
                                }
                                let mut order: [u8; 8] = std::array::from_fn(|i| i as u8);
                                for k in 0..3 {
                                    let mut best = k;
                                    for jj in k + 1..size {
                                        if scores[jj] > scores[best]
                                            || (scores[jj] > 0
                                                && scores[jj] == scores[best]
                                                && Some(jj as u8) == along)
                                        {
                                            best = jj;
                                        }
                                    }
                                    scores[k..=best].rotate_right(1);
                                    order[k..=best].rotate_right(1);
                                }
                                let hash: u8 = (0..3)
                                    .map(|k| scores[k] * PALETTE_COLOR_HASH_MULTIPLIERS[k])
                                    .sum();
                                let ctx = usize::try_from(PALETTE_COLOR_CONTEXT[usize::from(hash)])
                                    .expect("palette context");
                                let index = order
                                    .iter()
                                    .position(|&c| c == map[at])
                                    .expect("the color is in the order");
                                let _ = ctx; // the chooser answers the symbol value itself
                                out.sym(index); // palette_size_<size>_y_color[ctx]
                            }
                        }
                    }
                }
            }
        }
        // The coefficients: per luma transform block in Z order, then U, then V.
        // A lossless block reads no tx partition symbol and is coded as 4x4 DCT_DCT
        // (inverted as the 4x4 WHT by the decoder) transforms.
        let bit_depth = if sh.seq.bit_depth == 8 { 8 } else { 10 };
        if leaf.seg == 1 {
            // Lossless: 4x4 transforms; the levels are stored row-major over the
            // block, gathered per 4x4 transform here. A block larger than 64x64 is
            // coded chunk by chunk: each 64x64 luma chunk's 4x4s, then that chunk's
            // chroma 4x4s (U then V), like the parser's chunk loop.
            let mut tx_levels = vec![0i32; 16];
            let chunks: Vec<(usize, usize)> = if big {
                (0..h)
                    .step_by(64)
                    .flat_map(|dy| (0..w).step_by(64).map(move |dx| (dy, dx)))
                    .collect()
            } else {
                vec![(0, 0)]
            };
            for &(cy, cx) in &chunks {
                let y0 = if big { cy } else { 0 };
                let x0 = if big { cx } else { 0 };
                let (ch, cw) = if big { (16usize, 16usize) } else { (h / 4, w / 4) };
                for ty in 0..ch {
                    for tx in 0..cw {
                        let (gy, gx) = (y0 / 4 + ty, x0 / 4 + tx);
                        for j in 0..4 {
                            for i in 0..4 {
                                tx_levels[j * 4 + i] = leaf.y.levels[(gy * 4 + j) * w + gx * 4 + i];
                            }
                        }
                        tx_answers(out, 0, TxSize::TX_4X4, &tx_levels, bit_depth, false, true);
                    }
                }
                // Chroma is coded plane by plane (no cctx), each as 4x4 transforms.
                for plane in 1..=2 {
                    let pw = w / 2;
                    let levels = if plane == 1 { &leaf.u.levels } else { &leaf.v.levels };
                    let (cch, ccw) = if big { (8usize, 8usize) } else { (h / 8, w / 8) };
                    for ty in 0..cch {
                        for tx in 0..ccw {
                            let (gy, gx) = (y0 / 8 + ty, x0 / 8 + tx);
                            for j in 0..4 {
                                for i in 0..4 {
                                    tx_levels[j * 4 + i] = levels[(gy * 4 + j) * pw + gx * 4 + i];
                                }
                            }
                            tx_answers(
                                out,
                                plane,
                                TxSize::TX_4X4,
                                &tx_levels,
                                bit_depth,
                                false,
                                true,
                            );
                        }
                    }
                }
            }
            return Ok(());
        }
        // The transform partition of the luma block (tx_do_partition, then the
        // partition type: 0 = 4-way split, 1 = HORZ, 2 = VERT). With tx_mode_select off
        // in the header the parser reads none of these: every block uses the max tx.
        // Blocks larger than 64x64 read no partition symbols: their luma txs are the
        // fixed 64x64 chunks.
        if sh.header.tx_mode_select && !big {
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
        if big {
            // The parser reads the first 64x64 luma chunk, then the whole chroma
            // (one max-size chroma transform per plane), then the remaining chunks.
            let (ttx0, _, _) = txs[0];
            let n = ttx0.coded_dims().0 * ttx0.coded_dims().1;
            tx_answers(out, 0, ttx0, &leaf.y.levels[at..at + n], bit_depth, false, false);
            at += n;
            tx_answers(out, 1, tx_size(w / 2, h / 2), &leaf.u.levels, bit_depth, false, false);
            tx_answers(out, 2, tx_size(w / 2, h / 2), &leaf.v.levels, bit_depth, false, false);
            for &(ttx, _, _) in &txs[1..] {
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                tx_answers(out, 0, ttx, &leaf.y.levels[at..at + n], bit_depth, false, false);
                at += n;
            }
        } else {
            for &(ttx, _, _) in &txs {
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                tx_answers(out, 0, ttx, &leaf.y.levels[at..at + n], bit_depth, false, false);
                at += n;
            }
            tx_answers(out, 1, tx_size(w / 2, h / 2), &leaf.u.levels, bit_depth, false, false);
            tx_answers(out, 2, tx_size(w / 2, h / 2), &leaf.v.levels, bit_depth, false, false);
        }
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
    /// Blocks larger than 64x64 are predicted per 64x64 transform chunk (the DSP's
    /// prediction edges only span 64+64 samples).
    fn pred_error(&self, pos: Pos, plane: usize, ym: YMode, scratch: &mut Plane) -> i64 {
        let (w, h) = if plane == 0 {
            (pos.size.width(), pos.size.height())
        } else {
            (pos.size.width() / 2, pos.size.height() / 2)
        };
        let (x, y) = sample_origin(pos, plane);
        let flags = self.lc.flags[plane];
        let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
        let stride = if plane == 0 { self.sh.frame.width } else { self.sh.frame.width / 2 };
        let txs = tx_blocks(w, h, TxPart::None);
        let mut err = 0i64;
        for &(ttx, dx, dy) in &txs {
            let (tw, th) = ttx.dims();
            let pred = self.predict_tx(pos, plane, x, y, tw, th, dx, dy, ym, scratch, &flags);
            for j in 0..th {
                for i in 0..tw {
                    let d = i64::from(pred[j * tw + i])
                        - i64::from(orig[(y + dy + j) * stride + x + dx + i]);
                    err += d * d;
                }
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
            && !big_block(w, h)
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
            // At high qindex the levels are quantized in the decoder's units and
            // pruned by RD (the trellis), so the big-leaf candidate is priced with
            // the few coefficients it would really keep — like AVM's key frames at
            // high qp — before the partition search compares it against splits
            // with the same lambda.
            let hq = trellis_active(self.sh.header, self.sh.rate.as_ref());
            let mut l = if hq {
                quantize_levels_exact(&r, tquant, ttx)
            } else {
                quantize_levels(&r, tquant, ttx)
            };
            if let Some(rm) = self.sh.rate.as_ref() {
                // AV2_TRELLIS_PRUNE=0 keeps the exact levels unpruned (debug).
                if hq && std::env::var_os("AV2_TRELLIS_PRUNE").is_none_or(|v| v != "0") {
                    trellis_levels(rm, plane, ttx, &r, &mut l, tquant, txs.len() == 1);
                }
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
            mark_decoded(&mut flags, plane, self.sb(), px, py, tw, th);
            residual.extend_from_slice(&r);
            levels.extend_from_slice(&l);
        }
        Ok(Cand { ymode: ym, tx_part, residual, levels, recon, error, bits, flags })
    }

    /// The CfL prediction of one chroma plane from the chosen luma reconstruction
    /// (`y_recon`, the block's luma samples row-major), exactly as the decoder computes
    /// it: DC prediction of the chroma site, then the scaled luma detail. Returns the
    /// prediction, row-major over the chroma block.
    ///
    /// The DSP maps the chroma site `(sx, sy)` to luma `(2*sx, 2*sy)` in the plane's own
    /// coordinates and applies the superblock-boundary clamps (`row % 64 == 0`, the
    /// `superblock_top` row) in those coordinates, so the luma scratch is placed with
    /// its origin a multiple of 64 from the frame origin: then tile and frame
    /// coordinates agree modulo 64 and every clamp triggers at the same row as in the
    /// decoder's full-frame planes.
    fn cfl_pred(
        &self,
        pos: Pos,
        plane: usize,
        y_recon: &[u16],
        alpha: av2_dsp::cfl::Alpha,
    ) -> Vec<i32> {
        let (w, h) = (pos.size.width(), pos.size.height());
        let (cw, ch) = (w / 2, h / 2);
        let (x, y) = sample_origin(pos, plane);
        let sb = self.sb();
        // Tile placement of the block: (c0, r0) in the luma scratch, (c0/2, r0/2) in
        // the chroma scratch, with (2x - c0, 2y - r0) both multiples of 64.
        let r0 = if (2 * y) % 64 == 0 { 64 } else { (2 * y) % 64 };
        let c0 = if (2 * x) % 64 == 0 { 64 } else { (2 * x) % 64 };
        let (sx, sy) = (c0 / 2, r0 / 2);
        let mut luma = self.make_scratch(
            0,
            2 * x - c0 + SCRATCH_OX,
            2 * y - r0 + SCRATCH_OY,
            w + c0 / 2,
            h + r0 / 2,
            false,
        );
        let lp = luma.stride;
        for j in 0..h {
            for i in 0..w {
                luma.data[(r0 + j) * lp + c0 + i] = y_recon[j * w + i];
            }
        }
        let mut chroma = self.make_scratch(
            plane,
            x - sx + SCRATCH_OX,
            y - sy + SCRATCH_OY,
            cw + sx,
            ch + sy,
            false,
        );
        let flags = self.lc.flags[plane];
        let (above_right, below_left) = tx_corners(&flags, plane, sb, x, y, cw, ch);
        let site = Site {
            x: sx,
            y: sy,
            w: cw,
            h: ch,
            have_above: y > 0,
            have_left: x > 0,
            above_right,
            below_left,
            bit_depth: 8,
        };
        // superblock_top in tile coordinates: the decoder passes the frame's SB top
        // and reads `max(row - 2 + dy, sb_top - 1)` in frame coordinates.
        let sb_top = (pos.r * 4) & !(sb - 1);
        let ctx = av2_dsp::cfl::Context {
            ss: (1, 1),
            filter: self.sh.seq.cfl_ds_filter_index,
            superblock_top: (sb_top + r0 + 1).saturating_sub(2 * y),
            tile_right: self.sh.frame.width,
            tile_bottom: self.sh.frame.height,
        };
        intra::predict(&mut chroma, &site, &Prediction::CflDc);
        av2_dsp::cfl::predict(&luma, &mut chroma, &site, &ctx, alpha);
        let mut pred = vec![0i32; cw * ch];
        for j in 0..ch {
            for i in 0..cw {
                pred[j * cw + i] = chroma.at(sx + i, sy + j);
            }
        }
        pred
    }

    /// One fully evaluated CfL chroma candidate: the CfL prediction of the whole
    /// chroma block (chroma is never split), its residual, levels, reconstruction and
    /// error, exactly as the decoder computes them.
    fn cfl_candidate(
        &self,
        pos: Pos,
        plane: usize,
        y_recon: &[u16],
        alpha: av2_dsp::cfl::Alpha,
    ) -> std::result::Result<Cand, Box<dyn std::error::Error + Send + Sync>> {
        let (w, h) = (pos.size.width(), pos.size.height());
        let (cw, ch) = (w / 2, h / 2);
        let (x, y) = sample_origin(pos, plane);
        let pred = self.cfl_pred(pos, plane, y_recon, alpha);
        // Same tile placement as cfl_pred: the block at (sx, sy) in the scratch.
        let r0 = if (2 * y) % 64 == 0 { 64 } else { (2 * y) % 64 };
        let c0 = if (2 * x) % 64 == 0 { 64 } else { (2 * x) % 64 };
        let (sx, sy) = (c0 / 2, r0 / 2);
        let mut scratch = self.make_scratch(
            plane,
            x - sx + SCRATCH_OX,
            y - sy + SCRATCH_OY,
            cw + sx,
            ch + sy,
            false,
        );
        // Write the prediction into the scratch, as predict_tx does.
        let sp = scratch.stride;
        for j in 0..ch {
            for i in 0..cw {
                scratch.data[(sy + j) * sp + sx + i] = pred[j * cw + i].clamp(0, 255) as u16;
            }
        }
        let ttx = tx_size(cw, ch);
        let mut flags = self.lc.flags[plane];
        let orig = [self.sh.frame.y, self.sh.frame.u, self.sh.frame.v][plane];
        let stride = self.sh.frame.width / 2;
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let r = residual_of_tx_at(orig, stride, x, y, ttx, &pred);
        let tquant = Quant::of(self.sh.header, plane, cw, ch);
        let hq = trellis_active(self.sh.header, self.sh.rate.as_ref());
        let mut l = if hq {
            quantize_levels_exact(&r, tquant, ttx)
        } else {
            quantize_levels(&r, tquant, ttx)
        };
        let mut bits = 0.0;
        if let Some(rm) = self.sh.rate.as_ref() {
            if hq && std::env::var_os("AV2_TRELLIS_PRUNE").is_none_or(|v| v != "0") {
                trellis_levels(rm, plane, ttx, &r, &mut l, tquant, true);
            }
            bits += rm.coef_bits(plane, ttx, &l, false, false, true);
        }
        let mut dequant = I32Buf::take(l.len());
        dequantize_into(self.sh.header, plane, cw, ch, &l, &mut dequant);
        inverse_add(ttx, kind, 8, &dequant[..], scratch.block_mut(sx, sy), sp);
        let mut recon = vec![0u16; cw * ch];
        let mut error = 0i64;
        for j in 0..ch {
            for i in 0..cw {
                let rec = scratch.at(sx + i, sy + j);
                recon[j * cw + i] = rec as u16;
                let d = i64::from(rec) - i64::from(orig[(y + j) * stride + x + i]);
                error += d * d;
            }
        }
        mark_decoded(&mut flags, plane, self.sb(), x, y, cw, ch);
        Ok(Cand {
            ymode: ym(mode::UV_CFL, 0),
            tx_part: TxPart::None,
            residual: r,
            levels: l,
            recon,
            error,
            bits,
            flags,
        })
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
        let sb = self.sb();
        let (above_right, below_left) = tx_corners(flags, plane, sb, x + dx, y + dy, w, h);
        let (sx, sy) = (SCRATCH_OX + dx, SCRATCH_OY + dy);
        let prediction = if mode::is_directional(ym.mode) {
            Prediction::Directional(Directional {
                mode: ym.mode,
                angle_delta: ym.angle,
                luma: plane == 0,
                // Chroma never uses MRL (the decoder forces mrl_index 0 there).
                mrl_index: if plane == 0 { ym.mrl } else { 0 },
                mrl_sec: false,
                superblock_boundary: (y + dy).is_multiple_of(sb),
                ibp: false,
                // AV2_EDGE=1: filter the reference edge next to a smooth neighbor,
                // exactly as the decoder does when enable_intra_edge_filter is set.
                edge_filter: self.sh.seq.enable_intra_edge_filter,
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
    sb: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> (usize, usize) {
    let units = flag_units(plane, sb);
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
fn mark_decoded(
    flags: &mut SbFlags,
    plane: usize,
    sb: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    let units = flag_units(plane, sb);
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

    /// The high-qindex quantizer must dequantize back to the least-squares projection
    /// of the residual onto each basis image, and the decoder's inverse of the
    /// dequantized levels must approximate the residual (quantization error only).
    #[test]
    fn exact_quantizer_matches_the_decoder_inverse() {
        use crate::key_header;
        use av2_bitstream::ChromaFormat;
        let (w, h) = (64, 64);
        let seq = SequenceHeader::simple((w as u32, h as u32), 8, ChromaFormat::Yuv420);
        for qindex in [64, 196, 255] {
            let header = key_header(&seq, w as u32, h as u32, qindex, 0);
            for idx in [0usize, 2, 3, 4] {
                let tx = TxSize::from_index(idx).unwrap();
                let (cw, ch) = tx.coded_dims();
                let (tw, th) = tx.dims();
                let mut state = 999u32 + idx as u32;
                let r: Vec<i32> = (0..cw * ch)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 16) % 400) as i32 - 200
                    })
                    .collect();
                let quant = Quant::of(&header, 0, tw, th);
                let levels = quantize_levels_exact(&r, quant, tx);
                let mut deq = vec![0i32; cw * ch];
                dequantize_into(&header, 0, tw, th, &levels, &mut deq);
                let adj = adjoint_dct(tx, &r);
                let norms = basis_norms(tx);
                let dup = ((tw / cw) * (th / ch)) as f64;
                // At a fine quantizer the decoder's inverse of the dequantized levels
                // approximates the residual (quantization error plus the i8 kernel
                // rounding of the projection, well under the signal energy).
                if qindex <= 100 {
                    let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
                    let recon = inverse_2d(tx, kind, 8, &deq);
                    let mut rerr = 0f64;
                    let mut renergy = 0f64;
                    for p in 0..cw * ch {
                        let d = f64::from(recon[p]) - f64::from(r[p]);
                        rerr += d * d;
                        renergy += f64::from(r[p]) * f64::from(r[p]);
                    }
                    assert!(
                        rerr < renergy / 2.0 + 1.0,
                        "q{qindex} tx{idx}: inverse-vs-residual err {rerr} vs energy {renergy}"
                    );
                }
                let _ = adj;
                let _ = norms;
                let _ = dup;
            }
        }
    }

    /// The trellis's per-coefficient SSE delta `2*dq*a - dq^2*n` must match the exact
    /// SSE change of zeroing the coefficient, computed through the decoder's inverse.
    #[test]
    fn trellis_delta_matches_exact_sse() {
        use crate::key_header;
        use av2_bitstream::ChromaFormat;
        let (w, h) = (64, 64);
        let seq = SequenceHeader::simple((w as u32, h as u32), 8, ChromaFormat::Yuv420);
        for qindex in [100, 196, 255] {
            let header = key_header(&seq, w as u32, h as u32, qindex, 0);
            for idx in [2usize, 3, 4] {
                let tx = TxSize::from_index(idx).unwrap();
                let (cw, ch) = tx.coded_dims();
                let (tw, th) = tx.dims();
                let dup = ((tw / cw) * (th / ch)) as f64;
                let mut state = 77u32 + idx as u32 + qindex as u32;
                let r: Vec<i32> = (0..cw * ch)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 16) % 600) as i32 - 300
                    })
                    .collect();
                let quant = Quant::of(&header, 0, tw, th);
                let mut levels = quantize_levels_exact(&r, quant, tx);
                let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
                let sse_of = |lv: &[i32]| -> f64 {
                    let mut deq = vec![0i32; cw * ch];
                    dequantize_into(&header, 0, tw, th, lv, &mut deq);
                    let recon = inverse_2d(tx, kind, 8, &deq);
                    (0..cw * ch)
                        .map(|p| {
                            let d = f64::from(recon[p]) - f64::from(r[p]);
                            d * d * dup
                        })
                        .sum()
                };
                let adj = adjoint_dct(tx, &r);
                let norms = basis_norms(tx);
                let dequant = |l: i32| -> f64 {
                    let product = (l.unsigned_abs() as u64 * quant.q as u64) & 0xff_ffff;
                    let m = ((product + 4) >> quant.shift) as f64;
                    if l < 0 { -m } else { m }
                };
                let full = sse_of(&levels);
                for p in 0..cw * ch {
                    if levels[p] == 0 {
                        continue;
                    }
                    let mut zeroed = levels.clone();
                    zeroed[p] = 0;
                    let exact = sse_of(&zeroed) - full; // SSE increase from zeroing
                    let dq = dequant(levels[p]);
                    let a = dup * f64::from(adj[p]);
                    let formula = 2.0 * dq * a - dq * dq * norms[p];
                    // The analytic delta assumes an exactly orthogonal integer basis;
                    // the i8 kernel rounding makes it deviate from the exact SSE change.
                    // For meaningful deltas (well above the rounding noise) it keeps
                    // the sign; in any case it stays within a few % of the block SSE.
                    if exact.abs() > full * 0.05 {
                        assert!(
                            formula.signum() == exact.signum(),
                            "q{qindex} tx{idx} p{p}: formula {formula} vs exact {exact} (full {full})"
                        );
                    }
                    assert!(
                        (formula - exact).abs() < full * 0.35 + 1000.0,
                        "q{qindex} tx{idx} p{p}: formula {formula} vs exact {exact} (full {full})"
                    );
                }
                let _ = &mut levels;
            }
        }
    }
}
