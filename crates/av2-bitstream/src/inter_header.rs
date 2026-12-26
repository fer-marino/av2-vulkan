//! The parts of the frame header that only inter frames have, and the choice of
//! their reference frames, sections 5.18, 7.7 and 7.8.
use crate::film_grain::GrainModels;
use crate::frame::{signed_subexp_with_ref, FrameHeader, FrameType};
use crate::multi_frame::MultiFrameHeaders;
use crate::sequence::ceil_log2;
use crate::{
    BitReader, CcsoPlane, Cdfs, Error, FilmGrain, Grid, ObuHeader, ObuType, OpflRefine, Result,
    SavedMotion, SequenceHeader, SuperblockSize,
};
use av2_dsp::math::{resolve_divisor, round2_signed};
use std::sync::{Arc, OnceLock};

pub const REFS_PER_FRAME: usize = 7;
pub const NUM_REF_FRAMES: usize = 16;
/// RESTRICTED_OH: the order hint of frames from before a switch frame that must not be
/// used for more than their samples.
pub(crate) const RESTRICTED: i32 = -1;

/// 1 << REF_SCALE_SHIFT
pub const UNSCALED: i32 = 1 << 14;

/// Parameters of a warp: gm_params, LocalWarpParams and similar arrays.
pub type WarpParams = [i32; 6];
pub const DEFAULT_WARP_PARAMS: WarpParams = [0, 0, 1 << 16, 0, 0, 1 << 16];

/// What later frames need from a decoded frame, apart from samples and motion.
#[derive(Clone, Debug)]
pub struct RefFrame {
    pub header: Arc<FrameHeader>,
    pub tlayer_id: u8,
    pub mlayer_id: u8,
    /// RefCounter: different for each frame.
    pub id: u64,
    pub(crate) symbols: SharedSymbols,
    pub(crate) motion: Arc<SharedMotion>,
}

impl RefFrame {
    /// Waits until the symbols of the frame are decoded.
    fn symbols(&self) -> Result<&RefSymbols> {
        self.symbols.wait().as_ref().ok_or(Error::Invalid("the reference frame has errors"))
    }

    pub(crate) fn ccso_blocks(&self) -> Result<Arc<[Grid<bool>; 3]>> {
        Ok(self.symbols()?.ccso_blocks.clone())
    }
}

/// Rows of the stored motion with the first one in 8x8 units. `None` if the frame has errors.
type SharedRows = Option<(usize, Arc<SavedMotion>)>;

/// The stored motion of a frame for each part of [`SHARED_ROWS`], which can become known on
/// another thread.
#[derive(Debug)]
pub(crate) struct SharedMotion(pub Vec<OnceLock<SharedRows>>);

impl SharedMotion {
    pub fn new(h: &FrameHeader) -> Self {
        Self(vec![OnceLock::new(); (h.mi_rows as usize).div_ceil(crate::motion::SHARED_ROWS)])
    }
}

/// What the symbols of later frames depend on. `None` if the frame has errors.
pub(crate) type SharedSymbols = Arc<OnceLock<Option<RefSymbols>>>;

/// The part of a reference frame that is only known after its symbols.
#[derive(Debug)]
pub(crate) struct RefSymbols {
    pub cdfs: Cdfs,
    /// `None` if all are zero.
    pub segment_ids: Option<Arc<Grid<u8>>>,
    /// CcsoBlks
    pub ccso_blocks: Arc<[Grid<bool>; 3]>,
}

/// The reference frame slots. A slot is empty if RefValid is zero.
pub type RefSlots = [Option<Arc<RefFrame>>; NUM_REF_FRAMES];

/// The state that a frame header depends on.
pub(crate) struct HeaderContext<'a> {
    pub seq: &'a SequenceHeader,
    pub obu: ObuHeader,
    pub refs: &'a RefSlots,
    /// AllowedFrames
    pub allowed: u32,
    pub grain_models: &'a GrainModels,
    pub multi_frame_headers: &'a MultiFrameHeaders,
}

impl<'a> HeaderContext<'a> {
    /// film_grain_config() of a frame that will be shown
    pub fn film_grain(&self, r: &mut BitReader) -> Result<Option<FilmGrain>> {
        let seq = self.seq;
        if !seq.film_grain_params_present || !seq.single_picture_header && !r.flag()? {
            return Ok(None);
        }
        self.grain_models.config(r, seq.chroma_format).map(Some)
    }

    pub fn slot(&self, index: usize) -> Result<&'a RefFrame> {
        let slot = self.refs.get(index).and_then(Option::as_ref);
        slot.map(Arc::as_ref).ok_or(Error::Invalid("empty reference slot"))
    }

    /// Whether the layer of the current frame may depend on the layer of a slot.
    fn depends_on(&self, slot: &RefFrame) -> bool {
        let layer = usize::from(self.obu.mlayer_id);
        let temporal = self.seq.tlayer_dependency[layer][usize::from(self.obu.tlayer_id)];
        temporal >> slot.tlayer_id & 1 != 0
            && self.seq.mlayer_dependency[layer] >> slot.mlayer_id & 1 != 0
    }

    /// get_disp_order_hint()
    pub fn order_hint(&self, lsbs: u32) -> Result<i32> {
        if self.obu.obu_type == ObuType::ClosedLoopKey {
            return Ok(lsbs as i32);
        }
        let shown = |r: &&Arc<RefFrame>| {
            self.depends_on(r) && (r.header.implicit_output || r.header.immediate_output)
        };
        let slots = self.refs.iter().flatten().filter(shown);
        let max = slots.map(|r| r.header.order_hint).max().unwrap_or(0).max(0);
        let bits = self.seq.order_hint_bits;
        let offset = max - (1 << bits >> 1) - lsbs as i32;
        let hint = lsbs as i32 + if offset >= 0 { ((offset >> bits) + 1) << bits } else { 0 };
        if hint >= 1 << 29 {
            return Err(Error::Invalid("order hint"));
        }
        Ok(hint)
    }

    /// first_slot_with_ref()
    fn first_slot(&self, index: usize) -> bool {
        self.refs[index]
            .as_ref()
            .is_some_and(|r| !self.refs[..index].iter().flatten().any(|other| other.id == r.id))
    }

    /// get_ref_frames(). `size` is the frame size, if reference sizes are checked.
    fn ranked_references(&self, order_hint: i32, size: Option<(u32, u32)>) -> Vec<u8> {
        struct Score {
            slot: u8,
            score: i32,
            hint: i32,
            distance: i32,
            q: i32,
            layer: u8,
        }
        let restricted =
            |i: usize| self.refs[i].as_ref().is_some_and(|r| r.header.order_hint == RESTRICTED);
        let allowed = |i: usize| {
            self.allowed >> i & 1 != 0 && self.refs[i].as_ref().is_some_and(|r| self.depends_on(r))
        };
        let usable = |i: usize| self.first_slot(i) && !restricted(i) && allowed(i);
        let slots = self.refs.iter().enumerate();
        let slots = slots.filter_map(|(i, r)| Some((i, r.as_deref().filter(|_| usable(i))?)));
        let max_hint = slots.clone().map(|(_, r)| r.header.order_hint).max().unwrap_or(0).max(0);
        let mut ranked: Vec<Score> = Vec::new();
        for (i, r) in slots {
            let (w, h) = (r.header.width, r.header.height);
            if size.is_some_and(|size| !valid_reference_size(size, (w, h))) {
                continue;
            }
            let hint = r.header.order_hint;
            let q = r.header.quant.base_q_idx;
            let distance = relative_dist(order_hint, hint);
            let t = distance.abs() + i32::from(self.obu.mlayer_id) - i32::from(r.mlayer_id);
            let mut score = if max_hint > order_hint {
                (t << 6) + q
            } else {
                const DIST_SCORE: [i32; 7] = [0, 64, 96, 112, 120, 124, 126];
                DIST_SCORE[t.clamp(0, 6) as usize] + (t - 6).max(0) + q
            };
            score -= ((w * h).ilog2() << 5) as i32;
            let layer = r.mlayer_id;
            if !ranked.iter().any(|s| s.hint == hint && s.score == score && s.layer == layer) {
                ranked.push(Score { slot: i as u8, score, hint, distance, q, layer });
            }
        }
        if ranked.len() > REFS_PER_FRAME {
            let max = ranked.iter().map(|s| s.q).max().unwrap_or(0);
            let min = ranked.iter().map(|s| s.q).min().unwrap_or(0);
            let threshold = (max + min + 1) / 2;
            // get_unmapped_ref(): the most distant frame on the side with more frames.
            let furthest = |sign: i32| {
                let (mut count, mut distance, mut index) = (0, 0, 0);
                for (i, s) in ranked.iter().enumerate() {
                    if s.q >= threshold && s.distance * sign > 0 {
                        count += 1;
                        if s.distance * sign > distance {
                            distance = s.distance * sign;
                            index = i;
                        }
                    }
                }
                (count, distance, index)
            };
            let (past, future) = (furthest(1), furthest(-1));
            let dropped = match past.0.cmp(&future.0) {
                std::cmp::Ordering::Greater => Some(past.2),
                std::cmp::Ordering::Less => Some(future.2),
                _ if past.0 == 0 => None,
                _ => Some(if past.1 >= future.1 { past.2 } else { future.2 }),
            };
            if let Some(dropped) = dropped {
                ranked[dropped].score = i32::MAX;
            }
        }
        ranked.sort_by_key(|s| s.score);
        let max = REFS_PER_FRAME.min(self.seq.num_ref_frames.into());
        ranked.truncate(max);
        let mut slots: Vec<u8> = ranked.iter().map(|s| s.slot).collect();
        if size.is_some() {
            let others = (0..NUM_REF_FRAMES).filter(|&i| restricted(i) && allowed(i));
            slots.extend(others.map(|i| i as u8).take(max - slots.len()));
        }
        slots
    }
}

/// valid_ref_frame_size(): references may be up to twice as large and 16 times smaller.
fn valid_reference_size(size: (u32, u32), reference: (u32, u32)) -> bool {
    2 * size.0 >= reference.0
        && 2 * size.1 >= reference.1
        && size.0 <= 16 * reference.0
        && size.1 <= 16 * reference.1
}

/// get_relative_dist()
pub fn relative_dist(a: i32, b: i32) -> i32 {
    match (a == RESTRICTED, b == RESTRICTED) {
        (false, false) => (a - b).clamp(-127, 127),
        (true, true) => 0,
        (true, false) => 127,
        (false, true) => -127,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TipFrameMode {
    #[default]
    Disabled,
    AsReference,
    AsOutput,
}

/// The temporally interpolated prediction (TIP) frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TipParams {
    pub mode: TipFrameMode,
    pub allow_hole_fill: bool,
    /// Tip_Weighting_Factor[tip_global_wtd_index]
    pub weight: i32,
    /// TipGlobalMv
    pub global_mv: [i32; 2],
    /// TipInterpFilter
    pub interp_filter: u8,
    pub deblock: bool,
}

/// Values of motion_mode.
pub mod motion_mode {
    pub const SIMPLE: u8 = 0;
    pub const INTERINTRA: u8 = 1;
    pub const LOCALWARP: u8 = 2;
    pub const DELTAWARP: u8 = 3;
    pub const EXTENDWARP: u8 = 4;
}

/// Values of interp_filter and interpolation_filter.
pub mod interp_filter {
    pub const EIGHTTAP: u8 = 0;
    pub const SMOOTH: u8 = 1;
    pub const SHARP: u8 = 2;
    pub const BILINEAR: u8 = 3;
    pub const SWITCHABLE: u8 = 4;
}

/// Header elements of inter frames.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InterHeader {
    pub is_switch: bool,
    /// The reference that the superblocks without own data copy: bru_ref if use_bru, or
    /// the only reference of a bridge frame.
    pub copied_ref: Option<u8>,
    /// Whether the whole frame is a copy without tile data: a bridge frame or bru_inactive.
    pub is_copy: bool,
    /// Slot of each reference; the length is NumTotalRefs.
    pub ref_frame_idx: Vec<u8>,
    /// OrderHints; zero for unused entries.
    pub order_hints: [i32; REFS_PER_FRAME],
    /// FrameDistance
    pub frame_distance: [i32; REFS_PER_FRAME],
    /// Width and height of each reference relative to this frame, times `1 << 14`.
    pub scales: [[i32; 2]; REFS_PER_FRAME],
    pub num_same_ref_compound: u8,
    pub num_past_refs: u8,
    pub num_future_refs: u8,
    /// ClosestPast and ClosestFuture before and after the motion field estimation.
    pub orig_closest: [Option<u8>; 2],
    pub closest: [Option<u8>; 2],
    pub furthest_future: Option<u8>,
    pub skip_seg_frame: u8,

    /// Indices in `ref_frame_idx`, after the choice of default values.
    pub primary_ref_frame: Option<u8>,
    pub derived_primary_ref_frame: Option<u8>,
    pub secondary_ref_frame: Option<u8>,
    pub disable_cross_frame_cdf_init: bool,

    pub use_ref_frame_mvs: bool,
    /// ProjStep
    pub proj_step: usize,
    pub tip: TipParams,
    pub opfl_refine: OpflRefine,
    pub max_drl_bits: u8,
    pub force_integer_mv: bool,
    /// FrameMvPrecision, from 3 (integer) to 6 (1/8 sample)
    pub mv_precision: u8,
    pub per_block_mv_precision: bool,
    pub interpolation_filter: u8,
    /// Bit m is frame_enabled_motion_modes[m].
    pub motion_modes: u8,
    pub allow_df_sub_pu: bool,
    pub reference_select: bool,
    /// SkipModeFrame, if skip_mode_present
    pub skip_mode: Option<[u8; 2]>,
    pub allow_bawp: bool,
    pub allow_warpmv_mode: bool,
    /// gm_params, and whether GmType is not IDENTITY
    pub gm_params: [WarpParams; REFS_PER_FRAME],
    pub gm_warped: [bool; REFS_PER_FRAME],
}

impl InterHeader {
    pub fn num_refs(&self) -> usize {
        self.ref_frame_idx.len()
    }

    /// is_scaled()
    pub fn is_scaled(&self, reference: usize) -> bool {
        self.scales[reference] != [UNSCALED; 2]
    }

    /// Whether the reference is from before a switch frame that restricts its use.
    pub fn is_restricted(&self, reference: usize) -> bool {
        self.order_hints[reference] == RESTRICTED
    }

    /// Whether the decoder may adapt motion vectors or samples to this reference.
    pub fn allows_adaptation(&self, reference: usize) -> bool {
        !self.is_switch && !self.is_scaled(reference) && !self.is_restricted(reference)
    }

    /// get_relative_dist( OrderHint, OrderHints[ reference ] ), which has another sign
    /// than FrameDistance for restricted references.
    pub fn signed_distance(&self, reference: usize) -> i32 {
        let distance = self.frame_distance[reference];
        if self.is_restricted(reference) {
            -distance
        } else {
            distance
        }
    }
}

impl FrameHeader {
    /// The part for inter frames up to and including frame_enabled_motion_modes.
    pub(crate) fn parse_inter(
        &mut self,
        r: &mut BitReader,
        cx: &HeaderContext,
        size_override: bool,
        primary: (Option<u8>, bool),
        bridge: Option<u8>,
    ) -> Result<()> {
        let seq = cx.seq;
        let tip_frame = matches!(cx.obu.obu_type, ObuType::LeadingTip | ObuType::RegularTip);
        let is_switch = self.frame_type == FrameType::Switch;
        let explicit = is_switch || bridge.is_some() || seq.explicit_ref_frame_map && r.flag()?;
        let mut slots = if let Some(slot) = bridge {
            vec![slot]
        } else if explicit {
            let count = r.f(3)? as usize;
            if count > REFS_PER_FRAME.min(seq.num_ref_frames.into()) {
                return Err(Error::Invalid("num_total_refs"));
            }
            let bits = ceil_log2(seq.num_ref_frames.into());
            (0..count).map(|_| Ok(r.f(bits)? as u8)).collect::<Result<Vec<_>>>()?
        } else {
            cx.ranked_references(self.order_hint, None)
        };
        let mut size = None;
        if let Some(slot) = bridge {
            let h = &cx.slot(slot.into())?.header;
            let (width, height) = (r.f(seq.frame_width_bits)? + 1, r.f(seq.frame_height_bits)? + 1);
            size = Some((width.min(h.width), height.min(h.height)));
        } else if size_override && !is_switch {
            for &slot in &slots {
                if r.flag()? {
                    let h = &cx.slot(slot.into())?.header;
                    size = Some((h.width, h.height));
                    break;
                }
            }
        }
        match size {
            Some(size) => self.set_size(size),
            None => self.parse_size(r, seq, size_override)?,
        }
        if !explicit {
            slots = cx.ranked_references(self.order_hint, Some((self.width, self.height)));
        }
        if slots.is_empty() {
            return Err(Error::Invalid("inter frame without references"));
        }
        let (mut copied_ref, mut is_copy) = (bridge.map(|_| 0), bridge.is_some());
        if seq.enable_bru && !tip_frame && !is_switch && !is_copy && r.flag()? {
            let index = r.f(ceil_log2(slots.len() as u32))? as u8;
            let slot = *slots.get(usize::from(index)).ok_or(Error::Invalid("bru_ref"))?;
            let h = &cx.slot(slot.into())?.header;
            if h.order_hint == RESTRICTED || (h.width, h.height) != (self.width, self.height) {
                return Err(Error::Invalid("bru_ref"));
            }
            copied_ref = Some(index);
            is_copy = r.flag()?;
        }
        let mut order_hints = [0; REFS_PER_FRAME];
        let mut frame_distance = [0; REFS_PER_FRAME];
        let mut scales = [[UNSCALED; 2]; REFS_PER_FRAME];
        for (i, &slot) in slots.iter().enumerate() {
            let h = &cx.slot(slot.into())?.header;
            if !valid_reference_size((self.width, self.height), (h.width, h.height)) {
                return Err(Error::Invalid("reference frame size"));
            }
            order_hints[i] = h.order_hint;
            frame_distance[i] = match h.order_hint {
                RESTRICTED => -relative_dist(self.order_hint, RESTRICTED),
                hint => relative_dist(self.order_hint, hint),
            };
            let scale = |theirs: u32, ours: u32| (((theirs << 14) + ours / 2) / ours) as i32;
            scales[i] = [scale(h.width, self.width), scale(h.height, self.height)];
        }
        let num_refs = slots.len();
        let mut inter = InterHeader {
            is_switch,
            copied_ref,
            is_copy,
            num_same_ref_compound: seq.num_same_ref_compound.min(num_refs as u8),
            ref_frame_idx: slots,
            order_hints,
            frame_distance,
            scales,
            num_past_refs: 0,
            num_future_refs: 0,
            orig_closest: [None; 2],
            closest: [None; 2],
            furthest_future: None,
            skip_seg_frame: 0,
            primary_ref_frame: primary.0,
            derived_primary_ref_frame: None,
            secondary_ref_frame: None,
            disable_cross_frame_cdf_init: primary.1,
            use_ref_frame_mvs: false,
            proj_step: 1,
            tip: TipParams { weight: 8, ..Default::default() },
            opfl_refine: OpflRefine::None,
            max_drl_bits: seq.max_drl_bits,
            force_integer_mv: false,
            mv_precision: 3,
            per_block_mv_precision: false,
            interpolation_filter: 0,
            motion_modes: 1,
            allow_df_sub_pu: false,
            reference_select: false,
            skip_mode: None,
            allow_bawp: false,
            allow_warpmv_mode: false,
            gm_params: [DEFAULT_WARP_PARAMS; REFS_PER_FRAME],
            gm_warped: [false; REFS_PER_FRAME],
        };
        inter.find_past_and_future();
        if is_copy {
            inter.find_closest(cx, self.order_hint);
            self.inter = Some(inter);
            return Ok(());
        }
        inter.use_ref_frame_mvs = !is_switch && seq.enable_ref_frame_mvs && r.flag()?;
        if inter.use_ref_frame_mvs
            && num_refs > 1
            && self.superblock_size != SuperblockSize::Sb64
            && r.flag()?
        {
            inter.proj_step = 2;
        }
        if seq.enable_tip && inter.use_ref_frame_mvs && num_refs >= 2 {
            inter.parse_tip(r, seq, tip_frame)?;
        } else {
            inter.opfl_refine = parse_opfl_refine(r, seq, false)?;
        }
        if tip_frame != (inter.tip.mode == TipFrameMode::AsOutput) {
            return Err(Error::Invalid("TIP frame"));
        }
        if !tip_frame {
            self.parse_screen_content(r, seq)?;
            inter.force_integer_mv = self.force_integer_mv;
            if seq.allow_frame_max_drl_bits && r.flag()? {
                let bits = r.ns(4)? as u8 + 1;
                inter.max_drl_bits = bits + u8::from(bits >= seq.max_drl_bits);
            }
            if !inter.force_integer_mv {
                inter.mv_precision = match (r.flag()?, ()) {
                    (true, _) => 5,
                    _ if r.flag()? => 6,
                    _ => 4,
                };
                inter.per_block_mv_precision = seq.enable_flex_mvres;
            }
            inter.interpolation_filter =
                if r.flag()? { interp_filter::SWITCHABLE } else { r.f(2)? as u8 };
            for mode in 1..5 {
                let enabled = seq.enabled_motion_modes >> mode & 1 != 0;
                if enabled && (!seq.frame_motion_modes_present || r.flag()?) {
                    inter.motion_modes |= 1 << mode;
                }
            }
        }
        inter.find_closest(cx, self.order_hint);
        self.inter = Some(inter);
        Ok(())
    }

    /// choose_primary_secondary_ref_frame() and the start of set_primary_ref_frame_and_ctx()
    pub(crate) fn choose_primary_ref_frame(
        &mut self,
        cx: &HeaderContext,
        signalled: bool,
    ) -> Result<()> {
        struct Candidate {
            index: Option<u8>,
            qp_diff: i32,
            hint: i32,
            ratio: i32,
        }
        let (order_hint, base_q) = (self.order_hint, self.quant.base_q_idx);
        let Some(inter) = &mut self.inter else { return Ok(()) };
        let mut best: [Candidate; 2] =
            std::array::from_fn(|_| Candidate { index: None, qp_diff: 512, hint: 0, ratio: 0 });
        for (i, &slot) in inter.ref_frame_idx.iter().enumerate() {
            let h = &cx.slot(slot.into())?.header;
            if inter.is_switch
                || h.frame_type != FrameType::Inter
                || h.order_hint == RESTRICTED
                || !cx.first_slot(slot.into())
            {
                continue;
            }
            let new = Candidate {
                index: Some(i as u8),
                qp_diff: (h.quant.base_q_idx - base_q).abs(),
                hint: h.order_hint,
                ratio: (h.width * h.height).ilog2() as i32,
            };
            let better = |old: &Candidate| {
                let d = |c: &Candidate| relative_dist(order_hint, c.hint).abs() - (c.ratio << 1);
                (new.qp_diff, d(&new)) < (old.qp_diff, d(old))
                    || (new.qp_diff, d(&new)) == (old.qp_diff, d(old))
                        && relative_dist(new.hint, old.hint) > 0
            };
            if better(&best[0]) {
                best.swap(0, 1);
                best[0] = new;
            } else if better(&best[1]) {
                best[1] = new;
            }
        }
        let [mut primary, mut secondary] = best.map(|c| c.index);
        if signalled {
            let chosen = inter.primary_ref_frame;
            if chosen.is_none() {
                (primary, secondary) = (None, None);
            } else if chosen != primary {
                if secondary.is_none() || secondary == chosen {
                    secondary = primary;
                }
                primary = chosen;
            }
        } else {
            inter.primary_ref_frame = primary;
        }
        if primary.is_none() || inter.primary_ref_frame.is_none() {
            inter.primary_ref_frame = None;
            primary = None;
            inter.disable_cross_frame_cdf_init = true;
        }
        inter.derived_primary_ref_frame = primary;
        inter.secondary_ref_frame = secondary;
        Ok(())
    }

    /// The CDFs at the start of each tile: init_coeff_cdfs(), init_non_coeff_cdfs(),
    /// load_cdfs() and blend_cdfs().
    pub fn initial_cdfs(&self, seq: &SequenceHeader, refs: &RefSlots) -> Result<Cdfs> {
        let load = |inter: &InterHeader, index: u8| {
            let slot = inter.ref_frame_idx.get(usize::from(index)).copied();
            let slot = slot.and_then(|slot| refs[usize::from(slot)].as_ref());
            slot.ok_or(Error::Invalid("primary_ref_frame"))
        };
        if let Some(inter) = &self.inter {
            if let Some(primary) = inter.primary_ref_frame {
                if !inter.disable_cross_frame_cdf_init {
                    let mut cdfs = load(inter, primary)?.symbols()?.cdfs.clone();
                    let blended = if Some(primary) == inter.derived_primary_ref_frame {
                        inter.secondary_ref_frame
                    } else {
                        inter.derived_primary_ref_frame
                    };
                    if inter.tip.mode != TipFrameMode::AsOutput
                        && !inter.is_copy
                        && seq.enable_avg_cdf
                        && !seq.avg_cdf_type
                    {
                        if let Some(other) = blended {
                            cdfs.blend(&load(inter, other)?.symbols()?.cdfs);
                        }
                    }
                    return Ok(cdfs);
                }
            }
        }
        Ok(Cdfs::new(seq, self.quant.base_q_idx))
    }

    /// PrevSegmentIds; `None` if all are zero.
    pub fn previous_segment_ids(&self, refs: &RefSlots) -> Result<Option<Arc<Grid<u8>>>> {
        let previous = self.inter.as_ref().and_then(|inter| {
            let index = usize::from(inter.derived_primary_ref_frame?);
            refs[usize::from(*inter.ref_frame_idx.get(index)?)].as_ref()
        });
        let Some(previous) = previous else { return Ok(None) };
        let same_size = (previous.header.mi_cols, previous.header.mi_rows)
            == (self.mi_cols, self.mi_rows)
            && self.segmentation.is_some();
        if !same_size {
            return Ok(None);
        }
        Ok(previous.symbols()?.segment_ids.clone())
    }

    /// frame_reference_mode() and skip_mode_params()
    pub(crate) fn parse_reference_mode(&mut self, r: &mut BitReader) -> Result<()> {
        let Some(inter) = &mut self.inter else { return Ok(()) };
        inter.reference_select = r.flag()?;
        if inter.is_switch {
            return Ok(());
        }
        let mut frames = [0, 0];
        if inter.num_refs() > 1 {
            let distance =
                |i: usize| if inter.is_restricted(i) { 0 } else { inter.frame_distance[i].abs() };
            frames[1] = u8::from((distance(0) - distance(1)).abs() <= 1);
        }
        inter.skip_mode = r.flag()?.then_some(frames);
        Ok(())
    }

    /// global_motion_params()
    pub(crate) fn parse_global_motion(
        &mut self,
        r: &mut BitReader,
        cx: &HeaderContext,
    ) -> Result<()> {
        let Some(inter) = &mut self.inter else { return Ok(()) };
        if !cx.seq.enable_global_motion || !r.flag()? {
            return Ok(());
        }
        let num_refs = inter.num_refs();
        let (mut base, mut base_distance) = (DEFAULT_WARP_PARAMS, 1);
        let our_ref = if inter.is_switch { num_refs } else { r.ns(num_refs as u32 + 1)? as usize };
        if our_ref != num_refs {
            let slot = cx.slot(inter.ref_frame_idx[our_ref].into())?;
            if let Some(theirs) = &slot.header.inter {
                let index = r.ns(theirs.num_refs() as u32)? as usize;
                base = theirs.gm_params[index];
                base_distance =
                    relative_dist(inter.order_hints[our_ref], theirs.order_hints[index]);
            }
        }
        for i in 0..num_refs {
            let distance = inter.frame_distance[i];
            if distance == 0 || inter.is_restricted(i) {
                continue;
            }
            let previous = scale_warp_model(&base, base_distance, distance);
            if !r.flag()? {
                continue;
            }
            let rot_zoom = r.flag()?;
            let mut read = |i: usize| -> Result<i32> {
                let (bits, max) = if i < 2 { (3, (1 << 14) - 1) } else { (10, (1 << 9) - 1) };
                let shift = 16 - bits;
                let center = if i % 3 == 2 { 1 << 16 } else { 0 };
                let near = (previous[i] >> shift) - (center >> shift);
                let v = signed_subexp_with_ref(r, -max, max + 1, near, 3)?;
                Ok((v << shift) + center)
            };
            let params = &mut inter.gm_params[i];
            params[2] = read(2)?;
            params[3] = read(3)?;
            if rot_zoom {
                params[4] = -params[3];
                params[5] = params[2];
            } else {
                params[4] = read(4)?;
                params[5] = read(5)?;
            }
            params[0] = read(0)?;
            params[1] = read(1)?;
            inter.gm_warped[i] = true;
        }
        Ok(())
    }

    /// Reads reuse_ccso, sb_reuse_ccso and ccso_ref_idx. Returns the parameters
    /// to use and whether offsets have to be read.
    pub(crate) fn parse_ccso_reuse(
        &self,
        r: &mut BitReader,
        cx: &HeaderContext,
        plane: usize,
    ) -> Result<(Option<CcsoPlane>, bool)> {
        let Some(inter) = self.inter.as_ref().filter(|inter| !inter.is_switch) else {
            return Ok((Some(CcsoPlane::default()), true));
        };
        let (reuse, reuse_blocks) = (r.flag()?, r.flag()?);
        if !reuse && !reuse_blocks {
            return Ok((Some(CcsoPlane::default()), true));
        }
        let index = r.f(ceil_log2(inter.num_refs() as u32))? as usize;
        let slot = *inter.ref_frame_idx.get(index).ok_or(Error::Invalid("ccso_ref_idx"))?;
        let mut params = cx.slot(slot.into())?.header.ccso[plane].clone();
        if let Some(params) = &mut params {
            params.reuse_blocks = reuse_blocks.then_some(slot);
        }
        let read = params.is_some() && !reuse;
        Ok((params, read))
    }
}

impl InterHeader {
    /// get_past_future_cur_ref_lists()
    fn find_past_and_future(&mut self) {
        let mut current = None;
        for i in 0..self.num_refs() {
            if self.is_restricted(i) {
                continue;
            }
            let index = Some(i as u8);
            let hint = self.order_hints[i];
            let hint_of = |i: Option<u8>| i.map(|i| self.order_hints[usize::from(i)]);
            let distance = self.frame_distance[i];
            if distance > 0 {
                self.num_past_refs += 1;
                let best = self.orig_closest[0].map(|j| self.frame_distance[usize::from(j)]);
                if best.is_none_or(|best| distance < best) {
                    self.orig_closest[0] = index;
                }
            } else if distance < 0 {
                self.num_future_refs += 1;
                if hint_of(self.furthest_future).is_none_or(|h| h < hint) {
                    self.furthest_future = index;
                }
                if hint_of(self.orig_closest[1]).is_none_or(|h| hint < h) {
                    self.orig_closest[1] = index;
                }
            } else {
                current = current.or(index);
            }
        }
        self.skip_seg_frame = current.or(self.orig_closest[0]).unwrap_or(0);
        self.closest = self.orig_closest;
    }

    fn parse_tip(&mut self, r: &mut BitReader, seq: &SequenceHeader, output: bool) -> Result<()> {
        use interp_filter::*;
        let tip = &mut self.tip;
        tip.interp_filter = SHARP;
        tip.mode = if seq.enable_tip_output && output {
            TipFrameMode::AsOutput
        } else if r.flag()? {
            TipFrameMode::AsReference
        } else {
            TipFrameMode::Disabled
        };
        let output = tip.mode == TipFrameMode::AsOutput;
        let enabled = tip.mode != TipFrameMode::Disabled;
        self.opfl_refine = parse_opfl_refine(r, seq, output)?;
        tip.allow_hole_fill = enabled && seq.enable_tip_hole_fill && r.flag()?;
        let equal_weight = seq.enable_tip_refinemv
            && self.num_future_refs > 0
            && self.num_past_refs > 0
            && (self.opfl_refine != OpflRefine::None || seq.enable_refinemv);
        if enabled && !equal_weight {
            tip.weight = [8, 12, 16, 18, 20, 4, 6, -4][r.f(3)? as usize];
        }
        if output {
            if !r.flag()? {
                let size = [r.f(4)? as i32, r.f(4)? as i32];
                for i in 0..2 {
                    let negative = size[i] != 0 && r.flag()?;
                    tip.global_mv[i] = if negative { -size[i] } else { size[i] };
                }
            }
            if !r.flag()? {
                tip.interp_filter = if r.flag()? { EIGHTTAP } else { SMOOTH };
            }
        }
        Ok(())
    }

    /// The choice of ClosestPast and ClosestFuture in the motion field estimation,
    /// section 7.9.1.
    fn find_closest(&mut self, cx: &HeaderContext, order_hint: i32) {
        if !self.use_ref_frame_mvs || self.num_refs() < 2 {
            return;
        }
        let (past, future) = (self.num_past_refs, self.num_future_refs);
        self.closest = [None; 2];
        if cx.seq.enable_tip && (past > 0 && future > 0 || past >= 2) {
            let (sorted, current) = self.sorted_refs(order_hint);
            let Some(current) = current else { return };
            let other = if future > 0 { current + 1 } else { current.wrapping_sub(1) };
            self.closest = [Some(sorted[current]), sorted.get(other).copied()];
        }
    }

    /// sortRef and curIdx: the references by order hint, and the last one before
    /// the current frame.
    pub fn sorted_refs(&self, order_hint: i32) -> (Vec<u8>, Option<usize>) {
        let n = self.num_refs();
        let mut sorted: Vec<u8> = (0..n as u8).collect();
        let hint = |i: u8| self.order_hints[usize::from(i)];
        for i in 0..n {
            for j in i + 1..n {
                if relative_dist(hint(sorted[j]), hint(sorted[i])) < 0 {
                    sorted.swap(i, j);
                }
            }
        }
        let before = sorted.iter().take_while(|&&i| relative_dist(hint(i), order_hint) < 0);
        let before = before.count();
        (sorted, before.checked_sub(1))
    }
}

/// frame_opfl_refine_type()
fn parse_opfl_refine(
    r: &mut BitReader,
    seq: &SequenceHeader,
    tip_output: bool,
) -> Result<OpflRefine> {
    use OpflRefine::*;
    Ok(match seq.opfl_refine {
        refine if tip_output => {
            if !seq.enable_tip_refinemv || refine == None {
                None
            } else {
                All
            }
        }
        Auto if r.flag()? => Switchable,
        Auto if r.flag()? => All,
        Auto => None,
        refine => refine,
    })
}

/// scale_warp_model()
fn scale_warp_model(base: &WarpParams, mut base_distance: i32, mut distance: i32) -> WarpParams {
    if base_distance == 0 {
        return DEFAULT_WARP_PARAMS;
    }
    if base_distance < 0 {
        base_distance = -base_distance;
        distance = -distance;
    }
    let (div_shift, div_factor) = resolve_divisor(base_distance as u32);
    std::array::from_fn(|i| {
        let center = DEFAULT_WARP_PARAMS[i];
        let (shift, max) = if i < 2 { (13, (1 << 14) - 1) } else { (6, (1 << 9) - 1) };
        let limit = (1 << 22) - 1;
        let input = i64::from((base[i] - center).clamp(-limit, limit));
        let scaled = round2_signed(input * i64::from(div_factor), div_shift);
        let output = round2_signed(scaled * i64::from(distance), shift);
        center + ((output.clamp(-max, max) as i32) << shift)
    })
}
