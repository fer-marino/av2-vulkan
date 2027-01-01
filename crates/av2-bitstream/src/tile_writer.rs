//! Turns the decisions of an encoder into the symbols of a tile, and these into its data.
use crate::block::{
    BlockSize, Cfl,
    inter_mode::{NEAR_NEARMV, NEAR_NEWMV, NEARMV, NEW_NEARMV, NEW_NEWMV, NEWMV},
};
use crate::symbol_writer::Replay;
use crate::tile_data::{
    DEFAULT_MODE_LIST_UV, LF_NUM_BASE_LEVELS, MV_PRECISION_EIGHTH_PEL, NUM_BASE_LEVELS, Partition,
    TileContext, allowed_parts, intra_y_mode, max_level, parse_tile,
};
use crate::{
    Cdfs, FrameHeader, InterHeader, OpflRefine, ParsedFrame, RefSlots, Result, SequenceHeader,
    TipFrameMode, allows_optflow, ref_frame,
};
use av2_dsp::intra::mode;
use av2_dsp::scan::{TxClass, scan};
use av2_dsp::transform::TxSize;
use std::sync::Arc;

/// The symbols of a tile in the order of the syntax: one value for each symbol and each bit
/// of a literal. The functions follow those of the parser. They do not check that the
/// syntax element is present at this place, but [`TileSymbols::encode`] fails if the numbers
/// of symbols differ.
#[derive(Clone, Debug, Default)]
pub struct TileSymbols {
    values: Vec<u8>,
    /// Trellis coded quantization for luma
    tcq: bool,
}

/// The transform of a luma block without identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LumaTransform {
    /// Those of [`transform_types`](crate::transform_types)
    pub symbols: [Option<u8>; 2],
    /// sec_tx_type and most_probable_stx_set of an intra block, and how many coefficients a
    /// secondary transform would have. The kind is 0 for no secondary transform. Must not be
    /// present if the sequence, the mode or the transform type does not allow one.
    pub secondary: Option<(u8, u8, usize)>,
}

/// The luma modes of an intra block that take the fewest symbols, as values of IntraJointMode. The
/// first seven take the least. `near` are the values of the blocks at the lower left and the upper
/// right.
pub fn likely_y_modes(size: BlockSize, near: [u8; 2]) -> impl Iterator<Item = u8> {
    (0..13).filter_map(move |index| intra_y_mode(index, size, near).ok())
}

/// How a block gets its motion vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Motion {
    /// The second is -1 if there is only one, and more than the first otherwise.
    pub refs: [i8; 2],
    /// ref_mv_idx: which candidates are used. If the second vector is new and the first is not, or
    /// both are not, each has its own list and index, but not with optical flow. Else only the
    /// first index counts.
    pub candidates: [usize; 2],
    /// What is added to the candidate, in units of 1/8 sample: row, column. Without it, the vector
    /// is that of the candidate.
    pub differences: [Option<[i32; 2]>; 2],
    pub warp: Option<WarpChoice>,
    pub blend: Blend,
}

/// How the predictions from two references become one
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Blend {
    #[default]
    Average,
    /// The average after optical flow changed the vectors. Only if [`allows_optflow`]
    Flow,
}

/// How a block with one reference gets its warp
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarpChoice {
    /// It takes over the candidate with this index, with its translation (WARPMV). The motion
    /// vector does not count.
    Inherited(u8),
    /// Its vector is new (WARP_NEWMV), and so are other parameters.
    Difference(WarpDelta),
}

/// What is added to the parameters of a warp, in units of 1/64
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarpDelta {
    /// To the zoom and the rotation of the first candidate. The model has no more than these.
    Similar([i32; 2]),
    /// To the second candidate: how much x and y change with x and y, in the order xx, xy, yx, yy
    Affine([i32; 4]),
}

impl TileSymbols {
    /// `tcq`: whether the frame has trellis coded quantization
    pub fn new(tcq: bool) -> Self {
        Self { values: Vec::new(), tcq }
    }

    fn push(&mut self, symbol: usize) {
        self.values.push(symbol as u8);
    }

    fn literal(&mut self, bits: u32, value: u32) {
        self.values.extend((0..bits).rev().map(|bit| (value >> bit & 1) as u8));
    }

    /// Needs a block inside the frame with 8x8 to 64x64 samples, and a sequence without separate
    /// trees, but with extended and uneven partitions. Blocks 8 times as long as wide cannot be
    /// divided.
    pub fn partition(&mut self, size: BlockSize, partition: Partition) {
        use Partition::*;
        let allowed = allowed_parts(size);
        let [horz, vert] = allowed.map(|kinds| kinds.contains(&true));
        if !horz && !vert {
            return debug_assert_eq!(partition, None);
        }
        self.push(usize::from(partition != None));
        if partition == None {
            return;
        }
        let is_vert = partition.is_vert();
        if horz && vert {
            self.push(is_vert.into());
        }
        let [plain, three, four] = allowed[usize::from(is_vert)];
        let is_plain = matches!(partition, Horz | Vert);
        if plain && (three || four) {
            self.push((!is_plain).into());
        }
        if is_plain {
            return;
        }
        let is_uneven = !matches!(partition, Horz3 | Vert3);
        if three && four {
            self.push(is_uneven.into());
        }
        if is_uneven {
            self.push(matches!(partition, Horz4B | Vert4B).into());
        }
    }

    /// The luma mode of an intra block, as in [`Block::joint_mode`](crate::Block). `near` are
    /// those of the blocks that cover the last sample to the left and the last one above, or 0
    /// if they are not in this tile.
    pub fn y_mode(&mut self, size: BlockSize, joint_mode: u8, near: [u8; 2]) {
        let index = (0..61).find(|&index| intra_y_mode(index, size, near) == Ok(joint_mode));
        let index = index.expect("joint modes are less than 61");
        if let Some(rest) = index.checked_sub(13) {
            self.push(1 + rest / 16);
            self.literal(4, rest as u32 % 16);
        } else {
            self.push(0);
            self.push(index.min(7));
            if index >= 7 {
                self.push(index - 7);
            }
        }
    }

    /// The mode of the chroma planes, for a sequence with chroma from luma of both kinds. A
    /// directional mode has the angle of the luma mode if it is the same.
    pub fn uv_mode(&mut self, uv_mode: u8, y_mode: u8) {
        self.push(0);
        let first = Some(y_mode).filter(|&mode| mode::is_directional(mode));
        let rest = DEFAULT_MODE_LIST_UV.into_iter().filter(|&m| Some(m) != first);
        let index = first.into_iter().chain(rest).position(|m| m == uv_mode);
        let index = index.expect("a mode of chroma planes");
        self.push(index.min(7));
        if index >= 7 {
            self.literal(3, index as u32 - 7);
        }
    }

    /// Chroma planes that are predicted from luma. `size` is that of the luma block, with at
    /// most 64x64 samples.
    pub fn cfl(&mut self, size: BlockSize, cfl: Cfl) {
        self.push(1);
        let allows_multi = (size.width(), size.height()) != (8, 8);
        if allows_multi {
            self.push(matches!(cfl, Cfl::Multi(_)).into());
        }
        match cfl {
            Cfl::Multi(direction) => self.push(direction.into()),
            Cfl::Derived => self.push(1),
            Cfl::Explicit(u, v) => {
                self.push(0);
                let sign = |alpha: i8| if alpha == 0 { 0 } else { 1 + usize::from(alpha > 0) };
                self.push(3 * sign(u) + sign(v) - 1);
                for alpha in [u, v].into_iter().filter(|&alpha| alpha != 0) {
                    self.push(usize::from(alpha.unsigned_abs()) - 1);
                }
            }
        }
    }

    /// Whether a block of an inter frame without skip mode uses inter prediction.
    pub fn is_inter(&mut self, is_inter: bool) {
        self.push(is_inter.into());
    }

    /// Whether an inter block has no coefficients.
    pub fn skip(&mut self, skip: bool) {
        self.push(skip.into());
    }

    /// The references and the motion vectors of a block, which has at least 8x8 samples. Warps can
    /// only be those of candidates.
    pub fn motion(&mut self, header: &InterHeader, motion: &Motion) {
        let Motion { refs, candidates, differences, warp, blend } = *motion;
        let new = || differences.into_iter().flatten();
        let compound = refs[1] >= 0;
        let is_tip = refs[0] == ref_frame::TIP;
        if header.tip.mode == TipFrameMode::AsReference {
            self.push(is_tip.into());
        }
        if is_tip {
            self.push(differences[0].is_some().into());
            self.unary(candidates[0], header.max_drl_bits.into());
            return self.mv_differences(new(), header.mv_precision);
        }
        if header.reference_select {
            self.push(compound.into());
        }
        let last = header.num_refs() - 1;
        if compound {
            let mut found = 0;
            for frame in 0..last {
                if found == 2 {
                    break;
                }
                let used = refs[found] as usize == frame;
                // The first is one of the first three, and leaves one for the second.
                if found == 1 || frame != 2 && frame + 1 != last {
                    self.push(used.into());
                }
                found += usize::from(used);
            }
        } else {
            for frame in 0..last.min(refs[0] as usize + 1) {
                self.push(usize::from(refs[0] as usize == frame));
            }
        }
        let is_new = differences.map(|difference| difference.is_some());
        let mut lists = 1;
        if compound {
            // Not JOINT_NEWMV
            self.push(0);
            let mode = match is_new {
                [false, false] => NEAR_NEARMV,
                [false, true] => NEAR_NEWMV,
                [true, false] => NEW_NEARMV,
                [true, true] => NEW_NEWMV,
            };
            self.push(usize::from(mode - NEAR_NEARMV));
            if header.opfl_refine == OpflRefine::Switchable && allows_optflow(header, refs) {
                self.push(usize::from(blend == Blend::Flow));
            }
            lists += usize::from(!is_new[0] && blend != Blend::Flow);
        } else {
            if header.allow_warpmv_mode {
                self.push(warp.is_some().into());
            }
            if let Some(WarpChoice::Difference(delta)) = warp {
                self.push(0);
                self.unary(matches!(delta, WarpDelta::Affine(_)).into(), 3);
                self.unary(candidates[0], header.max_drl_bits.into());
                self.mv_differences(new(), header.mv_precision);
                return match delta {
                    WarpDelta::Similar(delta) => self.warp_difference(&delta),
                    WarpDelta::Affine(delta) => self.warp_difference(&delta),
                };
            }
            if let Some(WarpChoice::Inherited(index)) = warp {
                self.push(1);
                self.unary(index.into(), 3);
                if index < 2 {
                    // Without a difference
                    self.push(0);
                }
                // No inter-intra prediction
                return self.push(0);
            }
            self.push(if is_new[0] { usize::from(NEWMV - NEARMV) } else { 0 });
        }
        for &candidate in &candidates[..lists] {
            self.unary(candidate, header.max_drl_bits.into());
        }
        self.mv_differences(new(), header.mv_precision);
    }

    /// The counterpart of read_warp_delta()
    fn warp_difference(&mut self, delta: &[i32]) {
        let is_precise = delta.iter().any(|v| v % 2 != 0);
        self.push(is_precise.into());
        for &value in delta {
            let size = value.unsigned_abs() as usize >> usize::from(!is_precise);
            self.push(size.min(7));
            if is_precise && size >= 7 {
                self.push(size - 7);
            }
            if value != 0 {
                self.push(usize::from(value < 0));
            }
        }
    }

    /// The counterpart of read_mvds()
    fn mv_differences(&mut self, new: impl Iterator<Item = [i32; 2]> + Clone, precision: u8) {
        new.clone().for_each(|difference| self.mv_difference(difference, precision));
        for value in new.flatten().filter(|&value| value != 0) {
            self.push(usize::from(value < 0));
        }
    }

    /// The counterpart of read_mv()
    fn mv_difference(&mut self, difference: [i32; 2], precision: u8) {
        let shift = MV_PRECISION_EIGHTH_PEL - precision;
        let [row, col] = difference.map(|v| (v.unsigned_abs() >> shift) as usize);
        debug_assert!(difference.iter().all(|v| v % (1 << shift) == 0));
        // The sum tells the shell, whose size doubles from class to class.
        let sum = row + col;
        let class = sum.max(1).ilog2() as usize;
        let low_classes = usize::from(11 + precision) >> 1;
        match class.checked_sub(low_classes) {
            None => {
                self.push(0);
                self.push(class);
            }
            Some(high) => {
                self.push(1);
                if precision == MV_PRECISION_EIGHTH_PEL && high >= 7 {
                    self.push(7);
                    self.push(high - 7);
                } else {
                    self.push(high);
                }
            }
        }
        let offset = if class == 0 { sum } else { sum - (1 << class) };
        match class {
            0 | 1 => self.push(offset),
            2 => self.unary(offset, 3),
            _ => (0..class).for_each(|bit| self.push(offset >> bit & 1)),
        }
        if sum > 0 {
            // The smaller component, then whether it is that of the columns
            let (max_pair, pair) = (sum / 2, row.min(col));
            self.unary(pair.min(2), max_pair.min(2));
            if max_pair > 2 && pair >= 2 {
                self.non_symmetric(max_pair as u32 - 1, pair as u32 - 2);
            }
            if row != col {
                self.push(usize::from(col > row));
            }
        }
    }

    /// As many ones as `value`, and a zero if it is less than `max`
    fn unary(&mut self, value: usize, max: usize) {
        (0..max.min(value + 1)).for_each(|i| self.push(usize::from(value > i)));
    }

    /// The counterpart of ns(): `value` is less than `n`.
    fn non_symmetric(&mut self, n: u32, value: u32) {
        let bits = n.ilog2() + 1;
        let short = (1 << bits) - n;
        if value < short {
            self.literal(bits - 1, value);
        } else {
            self.literal(bits, value + short);
        }
    }

    /// The quantized coefficients of a transform without identities, in the layout of
    /// [`TxSize::coded_dims`]. `transform` is present for a luma block. An intra block needs the DCT
    /// if only the first coefficient is not zero. Needs a frame without reduced transform sets,
    /// and parity hiding.
    pub fn coefs(
        &mut self,
        is_inter: bool,
        transform: Option<LumaTransform>,
        size: TxSize,
        coefs: &[i32],
    ) {
        let chroma = transform.is_none();
        let (w, h) = size.coded_dims();
        assert_eq!(coefs.len(), w * h);
        let scan = scan(w.ilog2(), h.ilog2(), TxClass::TwoD);
        let last = scan.iter().rposition(|&pos| coefs[usize::from(pos)] != 0);
        self.push(usize::from(last.is_none()));
        let Some(last) = last else { return };
        self.eob(last + 1, w * h);
        if is_inter || last > 0 {
            let symbols = transform.iter().flat_map(|transform| transform.symbols).flatten();
            symbols.for_each(|v| self.push(v.into()));
        }
        if let Some((kind, set, count)) = transform.and_then(|transform| transform.secondary)
            && (1..count).contains(&last)
        {
            self.push(kind.into());
            if kind > 0 {
                self.push(set.into());
            }
        }

        let is_low =
            |pos: usize| TxClass::TwoD.is_low_frequency(pos / w, pos % w, usize::from(chroma));
        for (c, &pos) in scan[..=last].iter().enumerate().rev() {
            let pos = usize::from(pos);
            let level = coefs[pos].unsigned_abs() as usize;
            let low = is_low(pos);
            let base = usize::from(if low { LF_NUM_BASE_LEVELS } else { NUM_BASE_LEVELS }) + 1;
            self.push(level.min(base) - usize::from(c == last));
            if level >= base && !(low && chroma) {
                let more = level - base;
                let is_odd = more % 2;
                self.push(if self.tcq && !chroma && more > 3 { 2 + is_odd } else { more.min(3) });
            }
        }
        let tcq = self.tcq && !chroma;
        let mut average = 0;
        for &pos in scan[..=last].iter().rev() {
            let pos = usize::from(pos);
            let (coef, level) = (coefs[pos], coefs[pos].unsigned_abs());
            if coef == 0 {
                continue;
            }
            self.push(usize::from(coef < 0));
            let max = u32::from(max_level(is_low(pos), chroma));
            // The last symbol with TCQ says whether the level is odd.
            let high = if tcq {
                (level + 1).checked_sub(max).map(|v| v / 2)
            } else {
                level.checked_sub(max)
            };
            if let Some(high) = high {
                self.high_range(high, average);
                average = (high + average) >> 1;
            }
        }
    }

    /// A transform block without coefficients.
    pub fn no_coefs(&mut self) {
        self.push(1);
    }

    /// The number of coefficients up to the last one that is not zero
    fn eob(&mut self, eob: usize, count: usize) {
        let class = if eob == 1 { 1 } else { (eob - 1).ilog2() as usize + 2 };
        let long_bits = match count.ilog2() {
            ..=7 => 0,
            8 => 1,
            _ => 2,
        };
        if long_bits > 0 && class >= 8 {
            self.push(7);
            self.literal(long_bits, class as u32 - 8);
        } else {
            self.push(class - 1);
        }
        if class >= 3 {
            self.literal(class as u32 - 2, (eob - 1 - (1 << (class - 2))) as u32);
        }
    }

    /// The counterpart of read_high_range()
    fn high_range(&mut self, value: u32, predicted: u32) {
        let m = predicted.max(1).ilog2().clamp(1, 6);
        let max = (m + 4).min(6);
        let q = value >> m;
        if q < max {
            self.literal(q + 1, 1);
            return self.literal(m, value & ((1 << m) - 1));
        }
        self.literal(max, 0);
        let k = m + 1;
        let rest = value - (max << m) + (1 << k);
        let length = rest.ilog2();
        self.literal(length - k + 1, 1);
        self.literal(length, rest - (1 << length));
    }

    /// Returns the data of a tile, and what a decoder reads from it. `refs` are the reference
    /// frames that a decoder has before this frame. `tile` counts in raster order.
    pub fn encode(
        &self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        refs: &RefSlots,
        tile: usize,
    ) -> Result<(Vec<u8>, ParsedFrame)> {
        let cx = TileContext {
            seq: seq.clone(),
            header: header.clone(),
            cdfs: header.initial_cdfs(seq, refs)?,
            previous_segment_ids: None,
            ccso_blocks: Default::default(),
        };
        let mut parsed = ParsedFrame::new(seq, header);
        let symbols = Replay::new(&self.values, !header.disable_cdf_update);
        let (_, symbols): (Cdfs, _) = parse_tile(&cx, tile, symbols, true, &mut parsed)?;
        Ok((symbols.into_data(), parsed))
    }
}
