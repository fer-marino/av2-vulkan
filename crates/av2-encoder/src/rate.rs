//! A rate model for the encoder's RDO: the actual bit cost of each coded symbol,
//! estimated from the default CDFs (the tables the decoder starts each frame from,
//! with the coefficient set picked by `base_q_idx` exactly like `Cdfs::new`), and a
//! lambda derived from the frame's quantizer — AVM's `av2_compute_rd_mult_based_on_qindex`
//! (rd.c): `rdmult = round_pow2(q_dc^2 * 84 / 32, 2 * QUANT_TABLE_BITS)`, and the RD cost
//! is `distortion + (rdmult * bits) >> 6`, so one bit costs `rdmult / 64` squared-error
//! units. The old fixed per-symbol costs (`SPLIT_COST`/`SYM` scaled by `AV2_RD_SCALE`)
//! do not depend on the quantizer at all; `AV2_RD_MODEL=0` restores them byte-for-byte.
//!
//! With the model on, `AV2_RD_SCALE` multiplies the lambda (default 1.0, AVM's formula).
//!
//! The lambda can also be rescaled only at high quantizers, where AVM's encoder keeps
//! large leaves (64x64 blocks with one large transform and a few big coefficients)
//! while a flat lambda splits deep into small blocks whose per-transform symbols cost
//! more than the distortion they save. `qp_lambda_scale` ramps an extra multiplier
//! in from `AV2_QP_SCALE_START` (default 128) up to `AV2_QP_SCALE_MAX` (default 1.0,
//! i.e. off) at qindex 255; inter frames use `AV2_QP_SCALE_INTER_MAX` instead (so the
//! inter partition/MV symbols can be priced differently, keeping inter leaves near
//! 64x64 at high qp). The same factor multiplies the legacy fixed per-symbol costs
//! (see `scaled_q` in intra.rs).
//!
//! The contexts that depend on earlier symbols of the same tile (the adapted CDFs, the
//! above/left coefficient levels of neighbouring transforms, the neighbor block sizes
//! and skip flags) are approximated: the model uses the initial CDFs, zero above/left
//! levels outside the current transform, and fixed neighbor contexts. That is still a
//! far better estimate than a flat per-symbol cost: it knows which symbols are cheap
//! (a skip flag when the neighbors skip) and which are expensive (a large coefficient),
//! and the lambda scales with the quantizer the way the real rate-distortion tradeoff
//! does.
use av2_bitstream::tables::cdf::{
    CoefCdfs, DEFAULT_COEF_CDFS, DEFAULT_MODE_CDFS, DEFAULT_MV_CDFS, ModeCdfs,
};
use av2_bitstream::tables::lookup::{
    SIG_REF_DIFF_OFFSET, SIZE_TO_TX_PART_GROUP_LOOKUP, SIZE_TO_TX_TYPE_GROUP_VERT_AND_HORZ,
    TX_SIZE_SQR, TX_SIZE_SQR_UP,
};
use av2_bitstream::{BlockSize, FrameHeader, FrameType, SequenceHeader};
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::transform::TxSize;

/// `-log2` of the probability of `sym` in a CDF array of `LEN = N + 1` entries (N - 1
/// cumulative values, the rate and the count), with the decoder's convention:
/// `P(sym <= s) = (32768 - cdf[s]) / 32768` for `s < N - 1`, so
/// `P(sym = s) = (cdf[s] - cdf[s - 1]) / 32768` with `cdf[-1] = 0` and `cdf[N - 1] = 32768`.
pub fn cdf_bits(cdf: &[u16], sym: usize) -> f64 {
    let n = cdf.len() - 1;
    let lo = if sym == 0 { 0 } else { u32::from(cdf[sym - 1]) };
    let hi = if sym + 1 == n { 32768 } else { u32::from(cdf[sym]) };
    let p = ((hi - lo) as f64 / 32768.0).max(1.0 / 32768.0);
    -p.log2()
}

/// PARTITION_SIZE_ADJUST and PARTITION_SIZE_ADJUST_RECT_TYPE of tile_data::partition
/// (specification tables; the do_split / rect_type context offsets of a block size).
const PARTITION_SIZE_ADJUST: [u8; 29] =
    [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0];
const PARTITION_SIZE_ADJUST_RECT_TYPE: [u8; 29] = [
    0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 13, 14, 13, 14, 0, 0, 0, 0,
];

/// A partition decision of one node, as the encoder's trees express it (the 4-way split
/// is coded as HORZ then VERT inside each half below 128x128).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartKind {
    Leaf,
    Horz,
    Vert,
    Split,
}

/// The rate model of one frame: the bit cost of symbols from the initial CDFs, and the
/// lambda (squared-error units per bit) from the frame's quantizer.
pub struct RateModel {
    /// Distortion units (luma SSE) per bit, times AV2_RD_SCALE.
    pub lambda: f64,
    modes: ModeCdfs,
    coefs: CoefCdfs,
    mvs: av2_bitstream::tables::cdf::MvCdfs,
    /// Whether the sequence header allows CfL (an is_cfl symbol before the uv mode).
    cfl: bool,
    /// Whether segment ids are coded with an extension flag first.
    ext_seg: bool,
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

/// Whether the rate model is on: AV2_RD_MODEL=0 restores the legacy fixed per-symbol
/// costs (byte-identical streams to the pre-model default).
pub fn model_on() -> bool {
    std::env::var_os("AV2_RD_MODEL").is_some_and(|v| v != "0")
}

/// The qindex from which the per-qindex factor applies: AV2_QP_SCALE_START, default 128.
pub fn qp_scale_start() -> f64 {
    env_f64("AV2_QP_SCALE_START").unwrap_or(128.0)
}

/// The extra lambda multiplier of a frame at `base_q_idx`: 1.0 up to
/// `AV2_QP_SCALE_START` (default 128), then a linear ramp to the max at qindex 255.
/// Key/intra frames use `AV2_QP_SCALE_MAX` (default 1.0 = off), inter frames
/// `AV2_QP_SCALE_INTER_MAX` (default: the intra max) — at high qp the inter partition
/// and MV symbols can be priced higher so the leaves stay near 64x64, like AVM's.
pub fn qp_lambda_scale(base_q_idx: i32, is_inter: bool) -> f64 {
    let start = qp_scale_start();
    let max = env_f64(if is_inter { "AV2_QP_SCALE_INTER_MAX" } else { "AV2_QP_SCALE_MAX" })
        .or_else(|| env_f64("AV2_QP_SCALE_MAX"))
        .unwrap_or(1.0);
    let q = f64::from(base_q_idx.clamp(0, 255));
    if max == 1.0 || q <= start {
        return 1.0;
    }
    1.0 + (max - 1.0) * ((q - start) / (255.0 - start)).min(1.0)
}

impl RateModel {
    /// Builds the model of `header`, or `None` with `AV2_RD_MODEL=0` (the legacy fixed
    /// per-symbol costs).
    pub fn new(seq: &SequenceHeader, header: &FrameHeader) -> Option<Self> {
        if !model_on() {
            return None;
        }
        Some(Self::build(seq, header))
    }

    /// The model of `header` even with `AV2_RD_MODEL` unset or 0: the high-qindex
    /// key-frame path always prices its symbols with the AVM lambda — the legacy
    /// fixed per-symbol costs are only calibrated for low qindex, where they stay.
    pub fn new_forced(seq: &SequenceHeader, header: &FrameHeader) -> Self {
        Self::build(seq, header)
    }

    fn build(seq: &SequenceHeader, header: &FrameHeader) -> Self {
        let scale = env_f64("AV2_RD_SCALE").unwrap_or(1.0);
        // AVM's av2_compute_rd_mult_based_on_qindex for 8 bits: the luma DC quantizer q
        // (AVM v1.0.0 uses one table for DC and AC, equal_ac_dc_q), rdmult =
        // ROUND_POWER_OF_TWO_64(q^2 * RDMULT_FROM_Q2_NUM_LD / 32, 2 * QUANT_TABLE_BITS)
        // with the numerator 82 for --lag-in-frames=0 (rd.c), rounded to 12 bits.
        // RDCOST (rd.h) is (bits << 9) * rdmult >> 9 + (SSE << 4) << 7, so one bit costs
        // rdmult / 2048 squared-error units.
        let q = header.quant.quantizer(header.qindex(0, None), header.quant.dc_delta[0]);
        let rdmult = ((i64::from(q) * i64::from(q) * 82 / 32) + 2048) & !4095;
        let qscale =
            qp_lambda_scale(header.quant.base_q_idx, header.frame_type == FrameType::Inter);
        let lambda = (rdmult >> 11).max(1) as f64 * scale * qscale;
        // The coefficient CDF set init_coeff_cdfs() picks by base_q_idx (Cdfs::new).
        let set = match header.quant.base_q_idx {
            ..=90 => 0,
            91..=140 => 1,
            141..=190 => 2,
            _ => 3,
        };
        Self {
            lambda,
            modes: DEFAULT_MODE_CDFS.clone(),
            coefs: DEFAULT_COEF_CDFS[set].clone(),
            mvs: DEFAULT_MV_CDFS.clone(),
            cfl: seq.enable_cfl_intra,
            ext_seg: seq.enable_ext_seg,
        }
    }

    /// The RD cost in 1/1024 units: distortion (SSE) plus lambda * bits. Everything the
    /// search compares stays an integer, so the stream does not depend on the threads.
    #[inline]
    pub fn rd(&self, dist: i64, bits: f64) -> i64 {
        (dist as f64 * 1024.0 + self.lambda * bits * 1024.0) as i64
    }

    /// The lambda of a plane in SSE-per-bit units: AVM's av2_compute_rdmult_for_plane
    /// scales the base rdmult by `plane_rd_mult` (17 luma / 13 chroma, encodetxb.h) with
    /// the same rshift, so one chroma bit costs 13/17 of one luma bit.
    #[inline]
    pub fn lambda_plane(&self, plane: usize) -> f64 {
        if plane == 0 { self.lambda } else { self.lambda * 13.0 / 17.0 }
    }

    /// The bits of the partition symbols of one node. The above/left neighbor sizes of
    /// the `edges` context are approximated as "not smaller" (edges = 0), and so are the
    /// do_square_split context's left/above flags (ctx 0).
    pub fn partition_bits(&self, size: BlockSize, kind: PartKind) -> f64 {
        let m = &self.modes;
        let adjust = usize::from(PARTITION_SIZE_ADJUST[size.index()]) * 4;
        let adjust_rect = usize::from(PARTITION_SIZE_ADJUST_RECT_TYPE[size.index()]) * 4;
        let flag = |cdf: &[u16; 3], v: bool| cdf_bits(cdf, usize::from(v));
        // At 128x128 (and above) PARTITION_SPLIT is allowed, so the parser reads a
        // do_square_split flag after do_split, and skips rect_type when it is set.
        let at128 = size.width() >= 128 && size.height() >= 128;
        match kind {
            PartKind::Leaf => flag(&m.do_split[0][adjust], false),
            PartKind::Horz => {
                let mut bits = flag(&m.do_split[0][adjust], true);
                if at128 {
                    bits += flag(&m.do_square_split[0][0], false);
                }
                bits + flag(&m.rect_type[0][adjust_rect], false)
            }
            PartKind::Vert => {
                let mut bits = flag(&m.do_split[0][adjust], true);
                if at128 {
                    bits += flag(&m.do_square_split[0][0], false);
                }
                bits + flag(&m.rect_type[0][adjust_rect], true)
            }
            PartKind::Split => {
                if at128 {
                    return flag(&m.do_split[0][adjust], true)
                        + flag(&m.do_square_split[0][0], true);
                }
                // do_split + rect_type=HORZ here, then do_split + rect_type=VERT in each
                // half (the halves are sub-blocks of (w, h/2)).
                let (w, h) = (size.width(), size.height());
                let half = block_of(w, h / 2);
                let h_adjust = usize::from(PARTITION_SIZE_ADJUST[half.index()]) * 4;
                let h_adjust_rect = usize::from(PARTITION_SIZE_ADJUST_RECT_TYPE[half.index()]) * 4;
                flag(&m.do_split[0][adjust], true)
                    + flag(&m.rect_type[0][adjust_rect], false)
                    + 2.0
                        * (flag(&m.do_split[0][h_adjust], true)
                            + flag(&m.rect_type[0][h_adjust_rect], true))
            }
        }
    }

    /// The bits of the luma tx partition symbols of a block: `part_sym` is `None` for one
    /// max-size transform, else the tx_partition_type symbol (0 = SPLIT, 1 = HORZ,
    /// 2 = VERT). For every block the search offers, both split directions exist, so the
    /// parser takes the vert-and-horz group of tx_partition_type.
    pub fn tx_part_bits(&self, bsize: BlockSize, part_sym: Option<usize>, is_inter: bool) -> f64 {
        let m = &self.modes;
        let inter = usize::from(is_inter);
        let group = usize::from(SIZE_TO_TX_PART_GROUP_LOOKUP[bsize.index()]);
        let mut bits =
            cdf_bits(&m.tx_do_partition[0][inter][group], usize::from(part_sym.is_some()));
        if let Some(sym) = part_sym {
            let gvh = usize::from(SIZE_TO_TX_TYPE_GROUP_VERT_AND_HORZ[bsize.index()]);
            bits += cdf_bits(&m.tx_partition_type[0][inter][gvh], sym);
        }
        bits
    }

    /// The bits of the luma mode symbols: `index` is the joint mode index the encoder
    /// computes with y_mode_index_of, `n_dir` how many neighbor joints are directional.
    pub fn y_mode_bits(&self, index: usize, n_dir: usize) -> f64 {
        let m = &self.modes;
        let ctx = n_dir.min(2);
        if index <= 12 {
            let mut bits = cdf_bits(&m.y_mode_set, 0);
            let s = index.min(7);
            bits += cdf_bits(&m.y_mode_index[ctx], s);
            if index > 6 {
                bits += cdf_bits(&m.y_mode_offset[ctx], index - 7);
            }
            bits
        } else {
            cdf_bits(&m.y_mode_set, 1 + (index - 13) / 16) + 4.0
        }
    }

    /// The bits of the mrl_index symbol of a directional luma mode (cdf context
    /// `near_mrl`: how many of the two mode neighbors use an outer line), plus the
    /// mrl_sec_index flag when the index is > 0 (the encoder never sets it).
    pub fn mrl_bits(&self, near_mrl: usize, mrl: u8) -> f64 {
        let m = &self.modes;
        let ctx = near_mrl.min(2);
        let mut bits = cdf_bits(&m.mrl_index[ctx], usize::from(mrl));
        if mrl > 0 {
            bits += cdf_bits(&m.mrl_sec_index[ctx], 0);
        }
        bits
    }

    /// The bits of the is_cfl flag read before the uv mode when the sequence allows
    /// CfL: `ctx` counts the above/left chroma neighbors already using CfL.
    pub fn is_cfl_bits(&self, ctx: usize, on: bool) -> f64 {
        if self.cfl { cdf_bits(&self.modes.is_cfl[ctx.min(2)], usize::from(on)) } else { 0.0 }
    }

    /// The bits of the cfl_index / cfl_sign / cfl_alpha symbols of a CfL block
    /// (enable_cfl_intra on and no MHCCP, so the multi flag is never read).
    pub fn cfl_alpha_bits(&self, cfl: av2_bitstream::Cfl) -> f64 {
        use av2_bitstream::Cfl;
        let m = &self.modes;
        if !self.cfl {
            return 0.0;
        }
        match cfl {
            Cfl::Derived => cdf_bits(&m.cfl_index, 1),
            Cfl::Explicit(u, v) => {
                let sign = |a: i8| usize::from(a != 0) * if a < 0 { 1 } else { 2 };
                let (su, sv) = (sign(u), sign(v));
                let mut bits = cdf_bits(&m.cfl_index, 0) + cdf_bits(&m.cfl_sign, su * 3 + sv - 1);
                let alpha = |s: usize, other: usize, a: i8| {
                    if s == 0 {
                        0.0
                    } else {
                        cdf_bits(&m.cfl_alpha[(s - 1) * 3 + other], a.unsigned_abs() as usize - 1)
                    }
                };
                bits += alpha(su, sv, u) + alpha(sv, su, v);
                bits
            }
            Cfl::Multi(_) => 0.0, // MHCCP is off in this encoder
        }
    }

    /// The bits of the uv mode symbols: `uvi` is uv_mode_index_of's result, `directional`
    /// whether the luma mode is directional (it heads the uv list). With CfL allowed
    /// the is_cfl flag (coded "no" here) comes first.
    pub fn uv_mode_bits(&self, cfl_ctx: usize, uvi: usize, directional: bool) -> f64 {
        let m = &self.modes;
        let bits = self.is_cfl_bits(cfl_ctx, false);
        let d = usize::from(directional);
        if uvi <= 6 {
            bits + cdf_bits(&m.uv_mode_cfl_not_allowed[d], uvi)
        } else {
            bits + cdf_bits(&m.uv_mode_cfl_not_allowed[d], 7) + 3.0
        }
    }

    /// The bits of the palette_mode_info symbols of a luma palette block: the
    /// palette_y_mode flag, the palette_y_size symbol, the color bits (no reuse from
    /// the above/left palettes: one raw bit per reuse check, one literal for the first
    /// color, then delta literals at 8 bits) and the color-map tokens, mirroring
    /// tile_data::modes.rs exactly (by-column never chosen; a line copied from the
    /// previous one codes identity_row_y = 2, else every sample is coded).
    pub fn palette_bits(
        &self,
        size: usize,
        map: &[u8],
        w: usize,
        h: usize,
        above: &av2_bitstream::Palette,
        left: &av2_bitstream::Palette,
    ) -> f64 {
        use av2_bitstream::tables::lookup::{
            PALETTE_COLOR_CONTEXT, PALETTE_COLOR_HASH_MULTIPLIERS,
        };
        let m = &self.modes;
        let mut bits = cdf_bits(&m.palette_y_mode, 1) + cdf_bits(&m.palette_y_size, size - 2);
        // The reuse checks of read_palette: one raw bit each, all answered "no" (no
        // color is ever reused, so the collected count stays 0 < size throughout).
        for i in 0..8 {
            for p in [above, left] {
                if i < usize::from(p.size) {
                    bits += 1.0;
                }
            }
        }
        // One literal for the first color, then the delta literals (8 bits each).
        bits += 8.0 + 2.0 + 8.0 * (size - 2) as f64;
        // The map: by_column flag only below 64x64 (answered "no").
        if w < 64 && h < 64 {
            bits += 1.0;
        }
        let color_order = |left: Option<u8>, corner: Option<u8>, above: Option<u8>| {
            let mut scores = [0u8; 8];
            for (color, weight) in [(left, 2), (corner, 1), (above, 2)] {
                if let Some(c) = color {
                    scores[usize::from(c)] += weight;
                }
            }
            let mut order: [u8; 8] = std::array::from_fn(|i| i as u8);
            for i in 0..3 {
                let mut best = i;
                for j in i + 1..size {
                    if scores[j] > scores[best]
                        || (scores[j] > 0 && scores[j] == scores[best] && Some(j as u8) == left)
                    {
                        best = j;
                    }
                }
                scores[i..=best].rotate_right(1);
                order[i..=best].rotate_right(1);
            }
            let hash: u8 = (0..3).map(|i| scores[i] * PALETTE_COLOR_HASH_MULTIPLIERS[i]).sum();
            let ctx =
                usize::try_from(PALETTE_COLOR_CONTEXT[usize::from(hash)]).expect("palette context");
            (order, ctx)
        };
        let cdf_of = |n: usize, ctx: usize| -> &[u16] {
            match n {
                2 => &m.palette_size_2_y_color[ctx],
                3 => &m.palette_size_3_y_color[ctx],
                4 => &m.palette_size_4_y_color[ctx],
                5 => &m.palette_size_5_y_color[ctx],
                6 => &m.palette_size_6_y_color[ctx],
                7 => &m.palette_size_7_y_color[ctx],
                _ => &m.palette_size_8_y_color[ctx],
            }
        };
        let mut previous = 3usize;
        for i in 0..h {
            let identity =
                if i > 0 && map[i * w..(i + 1) * w] == map[(i - 1) * w..i * w] { 2 } else { 0 };
            bits += cdf_bits(&m.identity_row_y[previous], identity);
            previous = identity;
            if identity == 2 {
                continue;
            }
            for j in 0..w {
                let at = i * w + j;
                if at == 0 {
                    // ns(size): the n-symbol descriptor of the first sample.
                    let w_s = size.ilog2() + 1;
                    let mm = ((1usize << w_s) - size) as u32;
                    let v = u32::from(map[at]);
                    bits += if v < mm { (w_s - 1) as f64 } else { (w_s - 1) as f64 + 1.0 };
                } else {
                    let along = (j > 0).then(|| map[at - 1]);
                    let across = (i > 0).then(|| map[at - w]);
                    let corner = (i > 0 && j > 0).then(|| map[at - w - 1]);
                    let (order, ctx) = color_order(along, corner, across);
                    let index = order.iter().position(|&c| c == map[at]).expect("in the order");
                    bits += cdf_bits(cdf_of(size, ctx), index);
                }
            }
        }
        bits
    }

    /// The bits of the segment-id symbol: `ctx` as get_segment_id computes it from the
    /// above/left/above-left segments, `diff` the coded difference.
    pub fn seg_bits(&self, ctx: usize, diff: usize) -> f64 {
        let m = &self.modes;
        let mut bits = 0.0;
        if self.ext_seg {
            bits += cdf_bits(&m.seg_id_ext_flag[ctx], 0);
        }
        bits + cdf_bits(&m.segment_id[ctx], diff)
    }

    /// The bits of the two dpcm flags a lossless block reads (both coded "no").
    pub fn dpcm_bits(&self) -> f64 {
        cdf_bits(&self.modes.use_dpcm_y, 0) + cdf_bits(&self.modes.use_dpcm_uv, 0)
    }

    /// The bits of the palette_y_mode flag of a DC luma block (screen-content tools on).
    pub fn palette_y_mode_bits(&self, on: bool) -> f64 {
        cdf_bits(&self.modes.palette_y_mode, usize::from(on))
    }

    /// The bits of the palette_y_size symbol of a luma palette of `size` colors (size - 2).
    pub fn palette_y_size_bits(&self, size: usize) -> f64 {
        cdf_bits(&self.modes.palette_y_size, size - 2)
    }

    /// The bits of an identity_row_y symbol, context `ctx` (the previous line's identity).
    pub fn palette_identity_bits(&self, ctx: usize, sym: usize) -> f64 {
        cdf_bits(&self.modes.identity_row_y[ctx.min(3)], sym)
    }

    /// The bits of a palette color index symbol for a palette of `size` colors, context `ctx`.
    pub fn palette_color_bits(&self, size: usize, ctx: usize, sym: usize) -> f64 {
        let m = &self.modes;
        match size {
            2 => cdf_bits(&m.palette_size_2_y_color[ctx], sym),
            3 => cdf_bits(&m.palette_size_3_y_color[ctx], sym),
            4 => cdf_bits(&m.palette_size_4_y_color[ctx], sym),
            5 => cdf_bits(&m.palette_size_5_y_color[ctx], sym),
            6 => cdf_bits(&m.palette_size_6_y_color[ctx], sym),
            7 => cdf_bits(&m.palette_size_7_y_color[ctx], sym),
            _ => cdf_bits(&m.palette_size_8_y_color[ctx], sym),
        }
    }

    /// The bits of the lossless_tx_size flag an inter lossless block reads (TX_4X4).
    pub fn lossless_tx_size_bits(&self, bsize: BlockSize) -> f64 {
        let ctx = usize::from(av2_bitstream::tables::lookup::SIZE_GROUP[bsize.index()]);
        cdf_bits(&self.modes.lossless_tx_size[ctx][1], 0)
    }

    /// The bits of the skip flag of an inter leaf, `n_skip` neighboring skipped blocks
    /// (approximated by the caller).
    pub fn skip_bits(&self, n_skip: usize, skip: bool) -> f64 {
        cdf_bits(&self.modes.skip[n_skip.min(2)], usize::from(skip))
    }

    /// The bits of is_inter (all neighbors inter in this encoder, ctx 0), single_mode
    /// (NEARMV = 0 / NEWMV = 2) and the drl flag.
    pub fn inter_mode_bits(&self, new_mv: bool) -> f64 {
        let m = &self.modes;
        let mode_sym = if new_mv { 2 } else { 0 };
        cdf_bits(&m.is_inter[0], 1)
            + cdf_bits(&m.single_mode[0], mode_sym)
            + cdf_bits(&m.drl_mode[0][usize::from(new_mv)], 0)
    }

    /// The bits of the single_mode, drl and mvd symbols of one inter leaf, without
    /// is_inter (common to every candidate of a block, so it cancels in comparisons):
    /// `new_mv` selects NEWMV (symbol 2) over NEARMV (symbol 0), `drl` the DRL index of
    /// a NEARMV/NEWMV block (the base MV is candidates[drl]), and `mvd` is coded only
    /// for NEWMV, relative to that base.
    pub fn mv_mode_bits(&self, new_mv: bool, drl: usize, mvd: [i32; 2], precision: u8) -> f64 {
        let m = &self.modes;
        let mode_sym = if new_mv { 2 } else { 0 };
        cdf_bits(&m.single_mode[0], mode_sym)
            + cdf_bits(&m.drl_mode[0][usize::from(new_mv)], drl.min(2))
            + if new_mv { self.mv_bits(mvd, precision) } else { 0.0 }
    }

    /// The bits of a motion vector difference, mirroring read_mv() with the default MV
    /// CDFs (context 0). `mvd` is in 1/8 luma samples, `precision` the coded mv_precision.
    pub fn mv_bits(&self, mvd: [i32; 2], precision: u8) -> f64 {
        let c = &self.mvs;
        let start_lsb = 6 - precision;
        let sa = (mvd[0].unsigned_abs() >> start_lsb) as usize;
        let sb = (mvd[1].unsigned_abs() >> start_lsb) as usize;
        let index = sa + sb;
        let class = if index < 2 { 0 } else { index.ilog2() as usize };
        let base = if class == 0 { 0 } else { 1usize << class };
        let offset = index - base;
        let n0 = (11 + precision) as usize / 2;
        let high = class >= n0;
        let mut bits = cdf_bits(&c.joint_shell_set, usize::from(high));
        let class_cdf: &[u16] = match (precision, high) {
            (0, false) => &c.joint_shell0_class0,
            (0, true) => &c.joint_shell0_class1,
            (1, false) => &c.joint_shell1_class0,
            (1, true) => &c.joint_shell1_class1,
            (3, false) => &c.joint_shell3_class0,
            (3, true) => &c.joint_shell3_class1,
            (4, false) => &c.joint_shell4_class0,
            (4, true) => &c.joint_shell4_class1,
            (5, false) => &c.joint_shell5_class0,
            (5, true) => &c.joint_shell5_class1,
            (6, false) => &c.joint_shell6_class0,
            _ => &c.joint_shell6_class1,
        };
        let class_sym = if class < n0 { class } else { class - n0 };
        bits += cdf_bits(class_cdf, class_sym);
        let mut cls = class;
        if high {
            cls += (11 + precision as usize) >> 1;
        }
        match cls {
            0 | 1 => bits += cdf_bits(&c.shell_offset_low_class[cls], offset),
            2 => {
                // shell_offset_class2 flag, then a truncated unary of raw bits.
                bits += cdf_bits(&c.shell_offset_class2, usize::from(offset >= 1));
                if offset >= 1 {
                    bits += (offset - 1).min(2) as f64;
                }
            }
            _ => {
                for i in 0..cls {
                    bits += cdf_bits(&c.shell_offset_other_class[i], (offset >> i) & 1);
                }
            }
        }
        if index > 0 {
            let max_pair = index >> 1;
            let this_pair = if sb <= max_pair { sb } else { index - sb };
            let coded = this_pair.min(2);
            let max_bits = max_pair.min(2);
            for i in 0..max_bits {
                let v = usize::from(i < coded);
                bits += cdf_bits(&c.col_mv_greater[i], v);
                if v == 0 {
                    break;
                }
            }
            if max_pair > 2 && coded == 2 {
                // ns(max_pair - 1): w - 1 or w raw bits, w = ilog2(max_pair - 1) + 1.
                bits += (max_pair - 1).ilog2() as f64 + 1.0;
            }
            if !(this_pair == max_pair && index.is_multiple_of(2)) {
                bits += cdf_bits(&c.col_mv_index[cls.min(3)], usize::from(sb > max_pair));
            }
        }
        // The sign bits of the non-zero components.
        if mvd[0] != 0 {
            bits += 1.0;
        }
        if mvd[1] != 0 {
            bits += 1.0;
        }
        bits
    }

    /// The bits of one transform block's coefficients, walking the same symbols
    /// `tx_answers` writes (txb_skip, eob, the luma tx type, base/br, signs, high range)
    /// and costing each with the initial coefficient CDFs. The above/left levels outside
    /// the transform and the cross-block contexts are approximated with zero.
    /// `block_is_tx`: whether the block is a single transform (the txb_skip context).
    #[allow(clippy::too_many_arguments)]
    pub fn coef_bits(
        &self,
        plane: usize,
        size: TxSize,
        levels: &[i32],
        is_inter: bool,
        lossless: bool,
        block_is_tx: bool,
    ) -> f64 {
        let c = &self.coefs;
        let m = &self.modes;
        let (tw, th) = size.coded_dims();
        let scan = scan(tw.ilog2(), th.ilog2(), TxClass::TwoD);
        let area = tw * th;
        let eob_cap = if area > 1024 { 1024 } else { area };
        let eob = scan
            .iter()
            .rposition(|&pos| levels[usize::from(pos)] != 0)
            .map_or(0, |i| i + 1)
            .min(eob_cap);
        let sqr = usize::from(TX_SIZE_SQR[size.index()]);
        let size_ctx = (sqr + usize::from(TX_SIZE_SQR_UP[size.index()]) + 1) >> 1;
        // txb_skip, with the above/left levels approximated as zero.
        let mut bits = if plane == 0 {
            // With the above/left levels approximated as zero, the split context is 1.
            let ctx = if block_is_tx { 0 } else { 1 };
            cdf_bits(&c.txb_skip[usize::from(is_inter)][size_ctx][ctx], usize::from(eob == 0))
        } else if plane == 1 {
            cdf_bits(&c.txb_skip[usize::from(is_inter)][size_ctx][6], usize::from(eob == 0))
        } else {
            // v_txb_skip: no above/left, the chroma block is the transform, no U eob yet.
            cdf_bits(&c.v_txb_skip[0], usize::from(eob == 0))
        };
        if eob == 0 {
            return bits;
        }
        // read_eob(), as tx_answers writes it.
        let ctx = if plane > 0 { 2 } else { usize::from(is_inter) };
        let class = if eob == 1 { 1 } else { (eob - 1).ilog2() + 2 } as usize;
        let eob_cdf: &[u16] = match area.ilog2() {
            4 => &c.eob_pt_16[ctx],
            5 => &c.eob_pt_32[ctx],
            6 => &c.eob_pt_64[ctx],
            7 => &c.eob_pt_128[ctx],
            8 => &c.eob_pt_256[ctx],
            9 => &c.eob_pt_512[ctx],
            _ => &c.eob_pt_1024[ctx],
        };
        if class <= 7 || area.ilog2() <= 7 {
            bits += cdf_bits(eob_cdf, class - 1);
        } else {
            bits += cdf_bits(eob_cdf, 7) + if area == 256 { 1.0 } else { 2.0 };
        }
        if class >= 3 {
            let base = (1usize << (class - 2)) + 1;
            let rem = eob - base;
            let extra = rem >> (class - 3);
            bits += cdf_bits(&c.eob_extra, extra) + (class - 3) as f64;
        }
        // The luma tx type, as tx_answers writes it.
        if plane == 0 {
            let (w, h) = size.dims();
            let up = usize::from(TX_SIZE_SQR_UP[size.index()]);
            if is_inter {
                if lossless {
                    bits += cdf_bits(&m.lossless_inter_tx_type, 1); // IDTX at 4x4
                } else {
                    let (row, col) = ((eob - 1) / w.min(32), (eob - 1) % w.min(32));
                    let ictx = match row + col {
                        0 | 1 => 1,
                        d if d > w.min(32) + h.min(32) - 4 => 2,
                        _ => 0,
                    };
                    if sqr >= 3 && up >= 3 {
                        if sqr == 3 && up == 3 {
                            bits += cdf_bits(&m.inter_tx_type_set3[ictx][sqr], 1);
                        } // else DCTONLY: no symbol
                    } else if up == 4 {
                        bits += cdf_bits(&m.inter_tx_type_long[ictx][sqr], 0);
                    } else if up == 3 {
                        bits += cdf_bits(&m.is_long_side_dct[1], 1)
                            + cdf_bits(&m.inter_tx_type_long[ictx][sqr], 0);
                    } else if sqr == 2 {
                        bits += cdf_bits(&m.inter_tx_type_set2[ictx], 0)
                            + cdf_bits(&m.inter_tx_type_index_set2[ictx], 3);
                    } else {
                        bits += cdf_bits(&m.inter_tx_type_set1[ictx][sqr], 0)
                            + cdf_bits(&m.inter_tx_type_index_set1[ictx], 7);
                    }
                }
            } else if !lossless && eob != 1 {
                if sqr >= 3 && up >= 3 {
                    // DCTONLY: no symbol.
                } else if up >= 4 {
                    bits += cdf_bits(&m.intra_tx_type_long[sqr], 0);
                } else if up == 3 {
                    bits += cdf_bits(&m.is_long_side_dct[0], 1)
                        + cdf_bits(&m.intra_tx_type_long[sqr], 0);
                } else {
                    bits += cdf_bits(&m.intra_tx_type_set1[sqr], 0);
                }
            }
        }
        // The base/br pass, in reverse scan order, exactly as read_coeffs() walks it
        // (TCQ and parity hiding are off in this encoder's headers).
        let w_log2 = tw.ilog2();
        let offsets = &SIG_REF_DIFF_OFFSET[TxClass::TwoD as usize];
        let br_offsets = &offsets[..3];
        const STRIDE: usize = 36;
        let mut lv = [0u8; STRIDE * STRIDE + 1];
        let sum = |lv: &[u8; STRIDE * STRIDE + 1],
                   row: usize,
                   col: usize,
                   offs: &[[u8; 2]],
                   max: u8|
         -> usize {
            offs.iter()
                .map(|o| {
                    usize::from(
                        lv[(row + usize::from(o[0])) * STRIDE + col + usize::from(o[1])].min(max),
                    )
                })
                .sum()
        };
        let mut found: Vec<(usize, i32, Option<u32>)> = Vec::new(); // (scan index, level, high)
        for ci in (0..eob).rev() {
            let pos = usize::from(scan[ci]);
            let level = levels[pos].unsigned_abs() as usize;
            let (row, col) = (pos >> w_log2, pos & (tw - 1));
            let low = TxClass::TwoD.is_low_frequency(row, col, plane);
            let is_eob_pos = ci == eob - 1;
            let max_level = if plane == 0 {
                if low { 8 } else { 6 }
            } else if low {
                5
            } else {
                6
            };
            let base_levels = if low { 4 } else { 2 };
            let base_max = match (plane, low, is_eob_pos) {
                (0, true, true) => 4,
                (0, false, true) => 2,
                (0, true, false) => 5,
                (0, false, false) => 3,
                (_, true, true) => 4,
                (_, false, true) => 2,
                (_, true, false) => 5,
                (_, false, false) => 3,
            };
            let br_allowed = !(low && plane > 0);
            let v = level.min(max_level);
            let (sym, br): (usize, Option<usize>) = if is_eob_pos {
                if v <= base_levels {
                    (v - 1, None)
                } else if br_allowed {
                    let s = base_max.min(v - 1);
                    (s, Some(v - 1 - s))
                } else {
                    (v - 1, None)
                }
            } else if v <= base_levels {
                (v, None)
            } else if br_allowed {
                (base_levels + 1, Some(v - base_levels - 1))
            } else {
                (v, None)
            };
            // The base symbol's CDF, as coefs_of_kind() picks it.
            if is_eob_pos {
                let ectx = if ci == 0 {
                    0
                } else {
                    1 + usize::from(ci > area / 8) + usize::from(ci > area / 4)
                };
                bits += match (plane > 0, low) {
                    (true, true) => cdf_bits(&c.coeff_base_lf_eob_uv[ectx], sym),
                    (true, false) => cdf_bits(&c.coeff_base_eob_uv[ectx], sym),
                    (false, true) => cdf_bits(&c.coeff_base_lf_eob[size_ctx][ectx], sym),
                    (false, false) => cdf_bits(&c.coeff_base_eob[size_ctx][ectx], sym),
                };
            } else {
                let limit = if low { 5 } else { 3 };
                let mag = if plane > 0 {
                    sum(&lv, row, col, br_offsets, limit)
                } else {
                    sum(&lv, row, col, offsets, limit)
                };
                let ctx = (mag + 1) >> 1;
                if plane > 0 {
                    let uctx = ctx.min(3) + if plane == 1 { 0 } else { 4 };
                    bits += if low {
                        cdf_bits(&c.coeff_base_lf_uv[uctx], sym)
                    } else {
                        cdf_bits(&c.coeff_base_uv[uctx], sym)
                    };
                } else if low {
                    let lctx = match row + col {
                        _ if ci == 0 => ctx.min(8),
                        0..2 => ctx.min(6) + 9,
                        _ => ctx.min(4) + 16,
                    };
                    bits += cdf_bits(&c.coeff_base_lf[size_ctx][lctx][0], sym);
                } else {
                    let base = match row + col {
                        ..6 => 0,
                        6..8 => 5,
                        _ => 10,
                    };
                    bits += cdf_bits(&c.coeff_base[size_ctx][ctx.min(4) + base][0], sym);
                }
            }
            if let Some(br) = br {
                let mag = ((sum(&lv, row, col, br_offsets, 5) + 1) >> 1).min(6);
                bits += if plane > 0 {
                    cdf_bits(&c.coeff_br_uv[mag.min(3)], br)
                } else if low {
                    let bctx = if pos == 0 { mag } else { mag + 7 };
                    cdf_bits(&c.coeff_br_lf[bctx], br)
                } else {
                    cdf_bits(&c.coeff_br[mag], br)
                };
            }
            lv[row * STRIDE + col] = v as u8;
            if level != 0 {
                let high = (level >= max_level).then_some((level - v) as u32);
                found.push((ci, levels[pos], high));
            }
        }
        // The sign and high-range pass, over the non-zero coefficients in the same order.
        let mut average: u32 = 0;
        for &(ci, level, high) in &found {
            let pos = usize::from(scan[ci]);
            let negative = level < 0;
            if plane == 0 && pos == 0 {
                // dc_sign, with the edge sign context approximated as "equal" (0).
                bits += cdf_bits(&c.dc_sign[0][0][0], usize::from(negative));
            } else {
                bits += 1.0; // a raw sign bit
            }
            if let Some(high) = high {
                bits += high_range_bits(high, average);
                average = (high + average) >> 1;
            }
        }
        bits
    }
}

/// A mutable copy of the frame's tile CDFs that the rate model walks with the
/// coder's own adaptation (AV2_CDF_ADAPT=1, with the rate model on): every symbol
/// the walk prices is also adapted into the tables (av2-bitstream's adapt_cdf), so
/// later symbols of the same tile are priced with the adapted CDFs, like the real
/// coder, instead of the initial ones: the initial CDFs overprice the split
/// symbols of a deep tree several-fold.
#[derive(Clone)]
pub struct CdfWalk {
    pub modes: ModeCdfs,
    pub coefs: CoefCdfs,
    pub mvs: av2_bitstream::tables::cdf::MvCdfs,
}

impl CdfWalk {
    /// A walk over the model's initial CDFs.
    pub fn new(rm: &RateModel) -> Self {
        Self { modes: rm.modes.clone(), coefs: rm.coefs.clone(), mvs: rm.mvs.clone() }
    }

    /// Price one symbol with the walk's CDF, then adapt the CDF with it.
    #[inline]
    fn price(cdf: &mut [u16], sym: usize) -> f64 {
        let b = cdf_bits(cdf, sym);
        av2_bitstream::adapt_cdf_slice(cdf, sym);
        b
    }

    /// The bits of the partition symbols of one node. The above/left neighbor sizes of
    /// the `edges` context are approximated as "not smaller" (edges = 0), and so are the
    /// do_square_split context's left/above flags (ctx 0).
    pub fn partition_bits(&mut self, size: BlockSize, kind: PartKind) -> f64 {
        let m = &mut self.modes;
        let adjust = usize::from(PARTITION_SIZE_ADJUST[size.index()]) * 4;
        let adjust_rect = usize::from(PARTITION_SIZE_ADJUST_RECT_TYPE[size.index()]) * 4;
        let flag = |cdf: &mut [u16; 3], v: bool| Self::price(cdf, usize::from(v));
        // At 128x128 (and above) PARTITION_SPLIT is allowed, so the parser reads a
        // do_square_split flag after do_split, and skips rect_type when it is set.
        let at128 = size.width() >= 128 && size.height() >= 128;
        match kind {
            PartKind::Leaf => flag(&mut m.do_split[0][adjust], false),
            PartKind::Horz => {
                let mut bits = flag(&mut m.do_split[0][adjust], true);
                if at128 {
                    bits += flag(&mut m.do_square_split[0][0], false);
                }
                bits + flag(&mut m.rect_type[0][adjust_rect], false)
            }
            PartKind::Vert => {
                let mut bits = flag(&mut m.do_split[0][adjust], true);
                if at128 {
                    bits += flag(&mut m.do_square_split[0][0], false);
                }
                bits + flag(&mut m.rect_type[0][adjust_rect], true)
            }
            PartKind::Split => {
                if at128 {
                    return flag(&mut m.do_split[0][adjust], true)
                        + flag(&mut m.do_square_split[0][0], true);
                }
                // do_split + rect_type=HORZ here, then do_split + rect_type=VERT in each
                // half (the halves are sub-blocks of (w, h/2)).
                let (w, h) = (size.width(), size.height());
                let half = block_of(w, h / 2);
                let h_adjust = usize::from(PARTITION_SIZE_ADJUST[half.index()]) * 4;
                let h_adjust_rect = usize::from(PARTITION_SIZE_ADJUST_RECT_TYPE[half.index()]) * 4;
                flag(&mut m.do_split[0][adjust], true)
                    + flag(&mut m.rect_type[0][adjust_rect], false)
                    + 2.0
                        * (flag(&mut m.do_split[0][h_adjust], true)
                            + flag(&mut m.rect_type[0][h_adjust_rect], true))
            }
        }
    }

    /// The bits of one transform block's coefficients, walking the same symbols
    /// `tx_answers` writes (txb_skip, eob, the luma tx type, base/br, signs, high range)
    /// and costing each with the initial coefficient CDFs. The above/left levels outside
    /// the transform and the cross-block contexts are approximated with zero.
    /// `block_is_tx`: whether the block is a single transform (the txb_skip context).
    #[allow(clippy::too_many_arguments)]
    pub fn coef_bits(
        &mut self,
        plane: usize,
        size: TxSize,
        levels: &[i32],
        is_inter: bool,
        lossless: bool,
        block_is_tx: bool,
    ) -> f64 {
        let c = &mut self.coefs;
        let m = &mut self.modes;
        let (tw, th) = size.coded_dims();
        let scan = scan(tw.ilog2(), th.ilog2(), TxClass::TwoD);
        let area = tw * th;
        let eob_cap = if area > 1024 { 1024 } else { area };
        let eob = scan
            .iter()
            .rposition(|&pos| levels[usize::from(pos)] != 0)
            .map_or(0, |i| i + 1)
            .min(eob_cap);
        let sqr = usize::from(TX_SIZE_SQR[size.index()]);
        let size_ctx = (sqr + usize::from(TX_SIZE_SQR_UP[size.index()]) + 1) >> 1;
        // txb_skip, with the above/left levels approximated as zero.
        let mut bits = if plane == 0 {
            // With the above/left levels approximated as zero, the split context is 1.
            let ctx = if block_is_tx { 0 } else { 1 };
            Self::price(
                &mut c.txb_skip[usize::from(is_inter)][size_ctx][ctx][..],
                usize::from(eob == 0),
            )
        } else if plane == 1 {
            Self::price(
                &mut c.txb_skip[usize::from(is_inter)][size_ctx][6][..],
                usize::from(eob == 0),
            )
        } else {
            // v_txb_skip: no above/left, the chroma block is the transform, no U eob yet.
            Self::price(&mut c.v_txb_skip[0][..], usize::from(eob == 0))
        };
        if eob == 0 {
            return bits;
        }
        // read_eob(), as tx_answers writes it.
        let ctx = if plane > 0 { 2 } else { usize::from(is_inter) };
        let class = if eob == 1 { 1 } else { (eob - 1).ilog2() + 2 } as usize;
        let eob_cdf: &mut [u16] = match area.ilog2() {
            4 => &mut c.eob_pt_16[ctx],
            5 => &mut c.eob_pt_32[ctx],
            6 => &mut c.eob_pt_64[ctx],
            7 => &mut c.eob_pt_128[ctx],
            8 => &mut c.eob_pt_256[ctx],
            9 => &mut c.eob_pt_512[ctx],
            _ => &mut c.eob_pt_1024[ctx],
        };
        if class <= 7 || area.ilog2() <= 7 {
            bits += Self::price(eob_cdf, class - 1);
        } else {
            bits += Self::price(eob_cdf, 7) + if area == 256 { 1.0 } else { 2.0 };
        }
        if class >= 3 {
            let base = (1usize << (class - 2)) + 1;
            let rem = eob - base;
            let extra = rem >> (class - 3);
            bits += Self::price(&mut c.eob_extra[..], extra) + (class - 3) as f64;
        }
        // The luma tx type, as tx_answers writes it.
        if plane == 0 {
            let (w, h) = size.dims();
            let up = usize::from(TX_SIZE_SQR_UP[size.index()]);
            if is_inter {
                if lossless {
                    bits += Self::price(&mut m.lossless_inter_tx_type[..], 1); // IDTX at 4x4
                } else {
                    let (row, col) = ((eob - 1) / w.min(32), (eob - 1) % w.min(32));
                    let ictx = match row + col {
                        0 | 1 => 1,
                        d if d > w.min(32) + h.min(32) - 4 => 2,
                        _ => 0,
                    };
                    if sqr >= 3 && up >= 3 {
                        if sqr == 3 && up == 3 {
                            bits += Self::price(&mut m.inter_tx_type_set3[ictx][sqr][..], 1);
                        } // else DCTONLY: no symbol
                    } else if up == 4 {
                        bits += Self::price(&mut m.inter_tx_type_long[ictx][sqr][..], 0);
                    } else if up == 3 {
                        bits += Self::price(&mut m.is_long_side_dct[1][..], 1)
                            + Self::price(&mut m.inter_tx_type_long[ictx][sqr][..], 0);
                    } else if sqr == 2 {
                        bits += Self::price(&mut m.inter_tx_type_set2[ictx][..], 0)
                            + Self::price(&mut m.inter_tx_type_index_set2[ictx][..], 3);
                    } else {
                        bits += Self::price(&mut m.inter_tx_type_set1[ictx][sqr][..], 0)
                            + Self::price(&mut m.inter_tx_type_index_set1[ictx][..], 7);
                    }
                }
            } else if !lossless && eob != 1 {
                if sqr >= 3 && up >= 3 {
                    // DCTONLY: no symbol.
                } else if up >= 4 {
                    bits += Self::price(&mut m.intra_tx_type_long[sqr][..], 0);
                } else if up == 3 {
                    bits += Self::price(&mut m.is_long_side_dct[0][..], 1)
                        + Self::price(&mut m.intra_tx_type_long[sqr][..], 0);
                } else {
                    bits += Self::price(&mut m.intra_tx_type_set1[sqr][..], 0);
                }
            }
        }
        // The base/br pass, in reverse scan order, exactly as read_coeffs() walks it
        // (TCQ and parity hiding are off in this encoder's headers).
        let w_log2 = tw.ilog2();
        let offsets = &SIG_REF_DIFF_OFFSET[TxClass::TwoD as usize];
        let br_offsets = &offsets[..3];
        const STRIDE: usize = 36;
        let mut lv = [0u8; STRIDE * STRIDE + 1];
        let sum = |lv: &[u8; STRIDE * STRIDE + 1],
                   row: usize,
                   col: usize,
                   offs: &[[u8; 2]],
                   max: u8|
         -> usize {
            offs.iter()
                .map(|o| {
                    usize::from(
                        lv[(row + usize::from(o[0])) * STRIDE + col + usize::from(o[1])].min(max),
                    )
                })
                .sum()
        };
        let mut found: Vec<(usize, i32, Option<u32>)> = Vec::new(); // (scan index, level, high)
        for ci in (0..eob).rev() {
            let pos = usize::from(scan[ci]);
            let level = levels[pos].unsigned_abs() as usize;
            let (row, col) = (pos >> w_log2, pos & (tw - 1));
            let low = TxClass::TwoD.is_low_frequency(row, col, plane);
            let is_eob_pos = ci == eob - 1;
            let max_level = if plane == 0 {
                if low { 8 } else { 6 }
            } else if low {
                5
            } else {
                6
            };
            let base_levels = if low { 4 } else { 2 };
            let base_max = match (plane, low, is_eob_pos) {
                (0, true, true) => 4,
                (0, false, true) => 2,
                (0, true, false) => 5,
                (0, false, false) => 3,
                (_, true, true) => 4,
                (_, false, true) => 2,
                (_, true, false) => 5,
                (_, false, false) => 3,
            };
            let br_allowed = !(low && plane > 0);
            let v = level.min(max_level);
            let (sym, br): (usize, Option<usize>) = if is_eob_pos {
                if v <= base_levels {
                    (v - 1, None)
                } else if br_allowed {
                    let s = base_max.min(v - 1);
                    (s, Some(v - 1 - s))
                } else {
                    (v - 1, None)
                }
            } else if v <= base_levels {
                (v, None)
            } else if br_allowed {
                (base_levels + 1, Some(v - base_levels - 1))
            } else {
                (v, None)
            };
            // The base symbol's CDF, as coefs_of_kind() picks it.
            if is_eob_pos {
                let ectx = if ci == 0 {
                    0
                } else {
                    1 + usize::from(ci > area / 8) + usize::from(ci > area / 4)
                };
                bits += match (plane > 0, low) {
                    (true, true) => Self::price(&mut c.coeff_base_lf_eob_uv[ectx][..], sym),
                    (true, false) => Self::price(&mut c.coeff_base_eob_uv[ectx][..], sym),
                    (false, true) => Self::price(&mut c.coeff_base_lf_eob[size_ctx][ectx][..], sym),
                    (false, false) => Self::price(&mut c.coeff_base_eob[size_ctx][ectx][..], sym),
                };
            } else {
                let limit = if low { 5 } else { 3 };
                let mag = if plane > 0 {
                    sum(&lv, row, col, br_offsets, limit)
                } else {
                    sum(&lv, row, col, offsets, limit)
                };
                let ctx = (mag + 1) >> 1;
                if plane > 0 {
                    let uctx = ctx.min(3) + if plane == 1 { 0 } else { 4 };
                    bits += if low {
                        Self::price(&mut c.coeff_base_lf_uv[uctx][..], sym)
                    } else {
                        Self::price(&mut c.coeff_base_uv[uctx][..], sym)
                    };
                } else if low {
                    let lctx = match row + col {
                        _ if ci == 0 => ctx.min(8),
                        0..2 => ctx.min(6) + 9,
                        _ => ctx.min(4) + 16,
                    };
                    bits += Self::price(&mut c.coeff_base_lf[size_ctx][lctx][0][..], sym);
                } else {
                    let base = match row + col {
                        ..6 => 0,
                        6..8 => 5,
                        _ => 10,
                    };
                    bits += Self::price(&mut c.coeff_base[size_ctx][ctx.min(4) + base][0][..], sym);
                }
            }
            if let Some(br) = br {
                let mag = ((sum(&lv, row, col, br_offsets, 5) + 1) >> 1).min(6);
                bits += if plane > 0 {
                    Self::price(&mut c.coeff_br_uv[mag.min(3)][..], br)
                } else if low {
                    let bctx = if pos == 0 { mag } else { mag + 7 };
                    Self::price(&mut c.coeff_br_lf[bctx][..], br)
                } else {
                    Self::price(&mut c.coeff_br[mag][..], br)
                };
            }
            lv[row * STRIDE + col] = v as u8;
            if level != 0 {
                let high = (level >= max_level).then_some((level - v) as u32);
                found.push((ci, levels[pos], high));
            }
        }
        // The sign and high-range pass, over the non-zero coefficients in the same order.
        let mut average: u32 = 0;
        for &(ci, level, high) in &found {
            let pos = usize::from(scan[ci]);
            let negative = level < 0;
            if plane == 0 && pos == 0 {
                // dc_sign, with the edge sign context approximated as "equal" (0).
                bits += Self::price(&mut c.dc_sign[0][0][0][..], usize::from(negative));
            } else {
                bits += 1.0; // a raw sign bit
            }
            if let Some(high) = high {
                bits += high_range_bits(high, average);
                average = (high + average) >> 1;
            }
        }
        bits
    }
}

/// The Golomb code length of a high-range coefficient part, as write_high_range writes it.
fn high_range_bits(high: u32, predicted: u32) -> f64 {
    let m = predicted.max(1).ilog2().clamp(1, 6);
    let max = (m + 4).min(6);
    let q = high >> m;
    if q < max {
        (q + 1 + m) as f64
    } else {
        let r = high - (max << m);
        let k = m + 1;
        let l = (r + (1 << k)).ilog2() - k;
        (max + l + 1 + (l + k)) as f64
    }
}

/// The block size with these sample dimensions.
fn block_of(w: usize, h: usize) -> BlockSize {
    (0..BlockSize::COUNT as u8)
        .filter_map(BlockSize::from_index)
        .find(|s| s.width() == w && s.height() == h)
        .expect("a block size")
}

// ---------------------------------------------------------------------------
// Key-frame qindex, mirroring AVM's rate control for `avmenc --end-usage=q
// --qp=<qp> --lag-in-frames=0` (av2/encoder/ratectrl.c, pass2_strategy.c).
//
// With `--lag-in-frames=0` there is no stats stage, so `find_next_key_frame`
// sets `rc->kf_boost = DEFAULT_KF_BOOST = 2300` and `frames_to_key` to the
// remaining frame count. In AVM_Q mode `rc->active_worst_quality` is the qp, and
// a key frame goes through `get_intra_q_and_bounds` -> `get_kf_active_quality`
// (the kf-boost minq tables) plus a q_adj_factor of 0.75 for small formats, so a
// multi-frame clip's key frame is coded at a *lower* (better) qindex than the
// inter frames, which stay at the qp itself. A single-frame clip uses the qp
// directly (`frames_to_key <= 1`). AV2_KF_QINDEX=0 restores the old behaviour of
// using the qp for the key frame too.

/// `ac_qlookup_QTX` of av2/common/quant_common.c (the Q3 AC quantizer table).
const AC_QLOOKUP_QTX: [u16; 25] = [
    64, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54, 55, 57, 59, 60, 62, 64, 66, 68, 70, 72, 74, 76,
    78,
];

/// `qlookup` of quant_common.c: the AC quantizer value of a qindex (8-bit).
fn qlookup(qindex: i32) -> i32 {
    if qindex < 25 {
        i32::from(AC_QLOOKUP_QTX[qindex as usize])
    } else {
        i32::from(AC_QLOOKUP_QTX[((qindex - 1) % 24 + 1) as usize]) << ((qindex - 1) / 24)
    }
}

/// `av2_convert_qindex_to_q(qindex, AVM_BITS_8)`:
/// `av2_ac_quant_QTX(qindex, 0, 0, 8) / (8 * 2^QUANT_TABLE_BITS)`.
fn qindex_to_q(qindex: i32) -> f64 {
    qlookup(qindex) as f64 / 64.0
}

/// `av2_find_qindex(desired_q, AVM_BITS_8, 0, 255)`: the smallest qindex whose q
/// value is >= `desired_q`.
fn find_qindex(desired_q: f64) -> i32 {
    let (mut low, mut high) = (0, 255);
    while low < high {
        let mid = (low + high) >> 1;
        if qindex_to_q(mid) < desired_q {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

/// `get_minq_index(maxq, x3, x2, x1, AVM_BITS_8)` of ratectrl.c: the minq LUT entry.
fn minq_index(maxq: f64, x3: f64, x2: f64, x1: f64) -> i32 {
    let minqtarget = (((x3 * maxq + x2) * maxq + x1) * maxq).min(maxq);
    if minqtarget <= 1.0 { 0 } else { find_qindex(minqtarget) }
}

/// `get_active_quality(q, boost, low, high, low_motion_minq, high_motion_minq)`,
/// with the minq tables already indexed at `q`.
fn active_quality(boost: i32, low: i32, high: i32, low_m: i32, high_m: i32) -> i32 {
    if boost > high {
        low_m
    } else if boost < low {
        high_m
    } else {
        let gap = high - low;
        let offset = high - boost;
        let qdiff = high_m - low_m;
        low_m + ((offset * qdiff) + (gap >> 1)) / gap
    }
}

/// `av2_compute_qdelta(rc, qstart, qtarget, AVM_BITS_8)`.
fn compute_qdelta(qstart: f64, qtarget: f64) -> i32 {
    find_qindex(qtarget) - find_qindex(qstart)
}

/// The key-frame qindex AVM's `avmenc --end-usage=q --qp=<qp> --lag-in-frames=0`
/// picks for a clip of `frames` frames of `width`x`height` (8-bit): the qp
/// itself for a single frame, else the kf-boost minq mapping with
/// `kf_boost = DEFAULT_KF_BOOST = 2300`, `kf_low = 400`, `kf_high = 5000`, and the
/// 0.75 q adjustment for formats up to 352x288. Inter frames stay at the qp.
/// AV2_KF_QINDEX=0 uses the qp for the key frame as well (the old behaviour).
pub fn key_frame_qindex(qp: i32, width: u32, height: u32, frames: usize) -> i32 {
    if std::env::var_os("AV2_KF_QINDEX").is_some_and(|v| v == "0") {
        return qp.clamp(0, 255);
    }
    let qp = qp.clamp(0, 255);
    // `rc->frames_to_key <= 1 && mode == AVM_Q`: a single-frame clip uses the qp.
    if frames <= 1 {
        return qp;
    }
    // get_kf_active_quality with the no-stats kf_boost, over the 8-bit minq LUTs
    // (init_minq_luts): kf_low_motion = (4e-6, -8e-4, 0.15), kf_high = (8.4e-6, -2.5e-3, 0.45).
    let maxq = qindex_to_q(qp);
    let kf_low_m = minq_index(maxq, 0.000001 * 4.0, -0.0004 * 2.0, 0.15);
    let kf_high_m = minq_index(maxq, 0.0000021 * 4.0, -0.00125 * 2.0, 0.45);
    let mut best = active_quality(2300, 400, 5000, kf_low_m, kf_high_m);
    // The q_adj_factor adjustment for small image formats (width*height <= 352*288).
    let q_adj_factor = if u64::from(width) * u64::from(height) <= 352 * 288 { 0.75 } else { 1.0 };
    let q_val = qindex_to_q(best);
    best += compute_qdelta(q_val, q_val * q_adj_factor);
    // clamp(active_best_quality, best_quality, worst_quality) = [0, 255].
    best.clamp(0, 255)
}
