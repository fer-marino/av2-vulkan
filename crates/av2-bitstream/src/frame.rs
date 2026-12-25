//! Frame headers and tile groups, sections 5.18 to 5.20.1.
use crate::inter_header::{motion_mode, HeaderContext, InterHeader, TipFrameMode, RESTRICTED};
use crate::sequence::{ceil_log2, parse_segment_features};
use crate::tables::lookup::PC_WIENER_SUB_CLASSIFY2;
use crate::{
    BitReader, ChromaFormat, Error, FilmGrain, Obu, ObuType, Result, SegmentationParams,
    SequenceHeader, SuperblockSize, TileInfo,
};
use av2_dsp::tables::restoration::PC_WIENER_FILTERS;
use std::sync::Arc;

pub const WIENER_NS_LUMA_COEFFS: usize = 16;
pub const WIENER_NS_CHROMA_COEFFS: usize = 18;
pub const WIENER_NS_SHORT_COEFFS: usize = 6;
/// Coefficients of one Wiener filter; luma filters leave the last two at zero.
pub type WienerNs = [i8; WIENER_NS_CHROMA_COEFFS];

pub(crate) const WIENER_NS_TAPS_MIN: [[i8; 18]; 2] = [
    [-24, -24, -14, -14, -16, -16, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8],
    [-24, -24, -14, -14, -16, -16, -16, -16, -16, -16, -8, -8, -8, -8, -8, -8, -8, -8],
];
pub(crate) const WIENER_NS_TAPS_K: [[u8; 18]; 2] = [
    [6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
    [6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4],
];
/// Bit j is Wiener_Ns_Taps_Present[plane != 0][subset][j].
pub(crate) const WIENER_NS_TAPS_PRESENT: [[u32; 4]; 2] =
    [[0x3f, 0xfc3, 0xfff, 0xffff], [0x3f, 0x3ff, 0x3ffff, 0]];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
    IntraOnly,
    /// An inter frame that depends on nothing but the samples of its references.
    Switch,
}

impl FrameType {
    /// FrameIsIntra
    pub fn is_intra(self) -> bool {
        matches!(self, Self::Key | Self::IntraOnly)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestorationType {
    #[default]
    None,
    PcWiener,
    WienerNonsep,
    Switchable,
}

/// quantization_params(). Deltas include the base deltas of the sequence header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantParams {
    pub base_q_idx: i32,
    pub dc_delta: [i32; 3],
    pub ac_delta: [i32; 3],
    /// Largest quantizer index at this bit depth.
    pub max_q: i32,
}

/// setup_qm_params().
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QmParams {
    /// Matrix levels of transforms wider or taller than 8.
    pub large_level: [u8; 3],
    /// SegQMLevel\[plane\]\[segment\].
    pub segment_level: [[u8; 16]; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdfParams {
    pub block_size: u32,
    pub per_block: bool,
    pub pic_qc_idx: u8,
    /// GdfPixScale.
    pub pix_scale: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CdefStrength {
    pub y_pri: u8,
    pub y_sec: u8,
    pub uv_pri: u8,
    pub uv_sec: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CdefParams {
    pub damping: u8,
    pub on_skip_txfm: bool,
    pub strengths: Vec<CdefStrength>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LrPlane {
    pub restoration_type: RestorationType,
    /// Width and height of a restoration unit in samples of this plane.
    pub unit_size: u32,
    /// Frame level filters, one per class; empty if units carry their own.
    pub frame_filters: Vec<WienerNs>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CcsoPlane {
    /// The reference slot whose block flags are used instead of signalled ones.
    pub reuse_blocks: Option<u8>,
    pub bo_only: bool,
    pub scale_idx: u8,
    pub quant_idx: u8,
    pub ext_filter: u8,
    pub edge_clf: u8,
    pub max_band_log2: u8,
    /// CcsoFilterOffset\[band\]\[d0\]\[d1\].
    pub offsets: Vec<[[i8; 3]; 3]>,
}

/// intrabc_params()
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntraBcParams {
    /// max_bvp_drl_bits_minus_1 + 1
    pub max_drl_bits: u8,
}

/// frame_header_info()
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub frame_type: FrameType,
    pub immediate_output: bool,
    pub implicit_output: bool,
    /// OrderHint
    pub order_hint: i32,
    pub long_term_id_plus_1: u32,
    pub refresh_frame_flags: u32,
    pub width: u32,
    pub height: u32,
    pub mi_cols: u32,
    pub mi_rows: u32,
    pub superblock_size: SuperblockSize,
    pub allow_screen_content_tools: bool,
    /// For intra block copy.
    pub intrabc: Option<IntraBcParams>,
    pub force_integer_mv: bool,
    pub disable_cdf_update: bool,
    pub tiles: TileInfo,
    pub context_update_tile_id: u32,
    pub tile_size_bytes: u32,
    pub quant: QuantParams,
    pub segmentation: Option<SegmentationParams>,
    /// segmentation_update_map; false without segmentation
    pub segmentation_update_map: bool,
    pub segmentation_temporal_update: bool,
    pub qm: Option<QmParams>,
    pub delta_q_present: bool,
    pub delta_q_res: u32,
    pub coded_lossless: bool,
    pub lossless: [bool; 16],
    pub allow_tcq: bool,
    pub allow_parity_hiding: bool,
    /// Luma vertical, luma horizontal, U and V.
    pub deblock: [bool; 4],
    pub deblock_delta_q: [i32; 4],
    pub gdf: Option<GdfParams>,
    pub cdef: Option<CdefParams>,
    pub lr: [LrPlane; 3],
    /// NumFilterClasses and SubclassLookup.
    pub num_filter_classes: usize,
    pub subclass_lookup: Option<&'static [u8; 256]>,
    pub ccso: [Option<CcsoPlane>; 3],
    pub ccso_luma_size_log2: u32,
    pub tx_mode_select: bool,
    pub reduced_tx_set: u8,
    /// The grain to add when the frame is shown.
    pub film_grain: Option<FilmGrain>,
    /// Only for inter frames.
    pub inter: Option<InterHeader>,
}

/// The tiles of one tile group OBU.
#[derive(Debug)]
pub struct TileGroup<'a> {
    /// Present in the first tile group of a frame.
    pub header: Option<Arc<FrameHeader>>,
    pub first_tile: usize,
    pub tiles: Vec<TileData<'a>>,
}

/// The coded symbols of a tile.
#[derive(Clone, Copy, Debug)]
pub struct TileData<'a> {
    pub data: &'a [u8],
    /// BruTileActive, or true if the frame does not use backward reference updates:
    /// whether superblocks of the tile can have own data.
    pub active: bool,
}

impl QuantParams {
    /// get_q(), section 7.14.2.
    pub fn quantizer(&self, qindex: i32, delta: i32) -> i32 {
        const AC_QLOOKUP: [i32; 25] = [
            64, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54, 55, 57, 59, 60, 62, 64, 66, 68, 70, 72,
            74, 76, 78,
        ];
        if qindex == 0 && delta <= 0 {
            return AC_QLOOKUP[0];
        }
        let q = (qindex + delta).clamp(1, self.max_q);
        AC_QLOOKUP[((q - 1) % 24 + 1) as usize] << ((q - 1) / 24)
    }

    /// quantization_params(); `tip` if the frame is a TIP frame without DC deltas.
    fn parse(r: &mut BitReader, seq: &SequenceHeader, tip: bool) -> Result<Self> {
        let (y_dc, uv_dc) = (!tip && seq.y_dc_delta_q_enabled, !tip && seq.uv_dc_delta_q_enabled);
        let delta = |r: &mut BitReader, enabled: bool| {
            if enabled && r.flag()? {
                r.su(7)
            } else {
                Ok(0)
            }
        };
        let base_q_idx = r.f(if seq.bit_depth == 8 { 8 } else { 9 })? as i32;
        let max_q = if seq.bit_depth == 8 { 255 } else { 255 + 2 * 24 };
        if base_q_idx > max_q {
            return Err(Error::Invalid("base_q_idx"));
        }
        let mut dc = [0; 3];
        let mut ac = [0; 3];
        dc[0] = delta(r, y_dc)?;
        let has_chroma = seq.chroma_format != ChromaFormat::Monochrome;
        if has_chroma && (seq.uv_ac_delta_q_enabled || uv_dc) {
            let diff_uv = seq.separate_uv_delta_q && r.flag()?;
            for plane in 1..=1 + usize::from(diff_uv) {
                dc[plane] = delta(r, uv_dc)?;
                ac[plane] = delta(r, seq.uv_ac_delta_q_enabled)?;
                if seq.equal_ac_dc_q {
                    dc[plane] = ac[plane];
                }
            }
            if !diff_uv {
                dc[2] = dc[1];
                ac[2] = ac[1];
            }
        }
        let (dc_y, dc_uv, ac_uv) =
            (seq.base_y_dc_delta_q, seq.base_uv_dc_delta_q, seq.base_uv_ac_delta_q);
        Ok(Self {
            base_q_idx,
            dc_delta: [dc[0] + dc_y, dc[1] + dc_uv, dc[2] + dc_uv],
            ac_delta: [0, ac[1] + ac_uv, ac[2] + ac_uv],
            max_q,
        })
    }
}

impl FrameHeader {
    /// get_qindex() with `current` set to CurrentQIndex, or `None` to ignore delta q.
    pub fn qindex(&self, segment: usize, current: Option<i32>) -> i32 {
        let base = match current {
            Some(q) if self.delta_q_present => q,
            _ => self.quant.base_q_idx,
        };
        match self.segment_feature(segment, 0) {
            Some(data) => (base + data).clamp(0, self.quant.max_q),
            None => base,
        }
    }

    /// The data of an active segmentation feature.
    pub fn segment_feature(&self, segment: usize, feature: usize) -> Option<i32> {
        self.segmentation.as_ref()?.features.get(segment)?[feature]
    }

    /// frame_header_info() of a frame that is not an existing one.
    pub(crate) fn parse(r: &mut BitReader, cx: &HeaderContext) -> Result<Self> {
        let (seq, obu_type) = (cx.seq, cx.obu.obu_type);
        let is_bridge = obu_type == ObuType::BridgeFrame;
        let shared = cx.multi_frame_headers.select(r, seq.seq_header_id, is_bridge)?;
        let mono = seq.chroma_format == ChromaFormat::Monochrome;
        let planes = if mono { 1 } else { 3 };
        let single = seq.single_picture_header;
        let key = obu_type == ObuType::ClosedLoopKey || obu_type == ObuType::OpenLoopKey;
        let tip_frame = matches!(obu_type, ObuType::LeadingTip | ObuType::RegularTip);
        let switch = matches!(obu_type, ObuType::Switch | ObuType::RasFrame);
        let (mut restricted, mut long_term_ids) = (false, Vec::new());
        let mut h = Self::new(seq);
        let bridge =
            if is_bridge { Some(r.f(ceil_log2(seq.num_ref_frames.into()))? as u8) } else { None };
        let max_size = (seq.max_frame_width, seq.max_frame_height);
        let size = shared.and_then(|shared| shared.size).unwrap_or(max_size);
        if size.0 > max_size.0 || size.1 > max_size.1 {
            return Err(Error::Invalid("frame size"));
        }
        h.set_size(size);
        if !single {
            if key {
                h.long_term_id_plus_1 = r.f(seq.long_term_frame_id_bits)?;
                if obu_type == ObuType::OpenLoopKey && seq.long_term_frame_id_bits != 0 {
                    for _ in 0..r.f(3)? {
                        r.f(seq.long_term_frame_id_bits)?;
                    }
                }
            } else if switch {
                h.frame_type = FrameType::Switch;
                restricted = r.flag()?;
                if obu_type == ObuType::RasFrame && seq.long_term_frame_id_bits != 0 {
                    let count = r.f(3)?;
                    long_term_ids = (0..count)
                        .map(|_| r.f(seq.long_term_frame_id_bits))
                        .collect::<Result<_>>()?;
                }
            } else if tip_frame || is_bridge {
                h.frame_type = FrameType::Inter;
            } else if matches!(obu_type, ObuType::RegularTileGroup | ObuType::LeadingTileGroup) {
                h.frame_type = if r.flag()? { FrameType::Inter } else { FrameType::IntraOnly };
            } else {
                return Err(Error::Unsupported("frame type"));
            }
            h.immediate_output = obu_type != ObuType::OpenLoopKey && !is_bridge && r.flag()?;
            h.implicit_output =
                !h.immediate_output && !is_bridge && !seq.monotonic_output_order && r.flag()?;
        }
        let is_inter = !h.frame_type.is_intra();
        // Intra frames never use superblocks larger than 128x128.
        h.superblock_size = match seq.superblock_size {
            SuperblockSize::Sb256 if !is_inter => SuperblockSize::Sb128,
            other => other,
        };
        let mut size_override = switch;
        if let Some(slot) = bridge {
            h.order_hint = cx.slot(slot.into())?.header.order_hint;
        } else {
            size_override |= !switch && !single && r.flag()?;
            let hint = r.f(seq.order_hint_bits)?;
            h.order_hint = if restricted { hint as i32 } else { cx.order_hint(hint)? };
        }
        let (mut signal_primary, mut primary) = (false, (None, false));
        if is_inter && !switch && !is_bridge {
            signal_primary = r.flag()?;
            primary.1 = !tip_frame && r.flag()?;
            if signal_primary {
                primary.0 = Some(r.f(3)? as u8).filter(|&index| index != 7);
            }
        }
        let ref_frames = u32::from(seq.num_ref_frames);
        // bridge_frame_overwrite_flag
        let in_place = match bridge {
            Some(slot) if !r.flag()? => Some(slot),
            _ => None,
        };
        h.refresh_frame_flags = if let Some(slot) = in_place {
            1 << slot
        } else if obu_type == ObuType::ClosedLoopKey && seq.max_mlayer_id == 0 || single {
            ((1u64 << ref_frames) - 1) as u32
        } else if obu_type == ObuType::RasFrame && seq.max_mlayer_id == 0 {
            // All slots but those with the long-term references that are in use.
            let used = |i: u32| {
                let slot = cx.refs[i as usize].as_ref();
                let id = slot.and_then(|r| r.header.long_term_id_plus_1.checked_sub(1));
                id.is_some_and(|id| long_term_ids.contains(&id))
            };
            (0..ref_frames).filter(|&i| !used(i)).fold(0, |slots, i| slots | 1 << i)
        } else if switch {
            r.f(ref_frames)?
        } else if seq.enable_short_refresh_frame_flags {
            if key || r.flag()? {
                1u32.checked_shl(r.f(ceil_log2(ref_frames))?).unwrap_or(0)
            } else {
                0
            }
        } else {
            r.f(ref_frames)?
        };
        if is_inter {
            h.parse_inter(r, cx, size_override, primary, bridge)?;
        } else {
            h.parse_size(r, seq, size_override)?;
            h.parse_screen_content(r, seq)?;
        }
        if tip_frame {
            h.parse_tip_frame(r, cx, signal_primary)?;
            return Ok(h);
        }
        if h.inter.as_ref().is_some_and(|inter| inter.is_copy) {
            // For a bridge frame, no primary reference frame is as good as signalled.
            h.parse_copied_frame(r, cx, signal_primary || is_bridge)?;
            return Ok(h);
        }
        h.disable_cdf_update = r.flag()?;
        h.parse_tile_info(r, seq)?;
        h.quant = QuantParams::parse(r, seq, false)?;
        h.choose_primary_ref_frame(cx, signal_primary)?;
        let max_segments = if seq.enable_ext_seg { 16 } else { 8 };
        if r.flag()? {
            let known = match shared.and_then(|shared| shared.segmentation.as_ref()) {
                Some(s) => Some(s).filter(|s| s.features.len() == max_segments),
                None => seq.segmentation.as_ref(),
            };
            h.segmentation = Some(match known {
                Some(s) if !s.allow_change || r.flag()? => s.clone(),
                _ => SegmentationParams {
                    allow_change: false,
                    features: parse_segment_features(r, max_segments)?,
                },
            });
            let independent =
                h.inter.as_ref().is_none_or(|i| i.derived_primary_ref_frame.is_none());
            h.segmentation_update_map = independent || r.flag()?;
            h.segmentation_temporal_update =
                !independent && h.segmentation_update_map && r.flag()?;
        }

        // setup_qm_params()
        let mut qm_levels = Vec::new();
        if r.flag()? {
            let count = if h.segmentation.is_some() { r.f(2)? + 1 } else { 1 };
            for _ in 0..count {
                let y = r.f(4)? as u8;
                let (mut u, mut v) = (y, y);
                if !mono && !r.flag()? {
                    u = r.f(4)? as u8;
                    v = if seq.separate_uv_delta_q { r.f(4)? as u8 } else { u };
                }
                qm_levels.push([y, u, v]);
            }
        }
        h.delta_q_present = h.quant.base_q_idx > 0 && r.flag()?;
        h.delta_q_res = if h.delta_q_present { r.f(2)? } else { 0 };

        let deltas_lossless = !h.delta_q_present
            && h.quant.dc_delta.iter().chain(&h.quant.ac_delta).all(|&delta| delta <= 0);
        let mut segment_level = [[15; 16]; 3];
        for segment in 0..max_segments {
            let lossless = deltas_lossless && h.qindex(segment, None) == 0;
            h.lossless[segment] = lossless;
            h.coded_lossless &= lossless;
            if !qm_levels.is_empty() && !lossless {
                let index = r.f(ceil_log2(qm_levels.len() as u32))? as usize;
                let levels = qm_levels.get(index).ok_or(Error::Invalid("qm_index"))?;
                for plane in 0..3 {
                    segment_level[plane][segment] = levels[plane];
                }
            }
        }
        h.qm = qm_levels.first().map(|&large_level| QmParams { large_level, segment_level });

        h.allow_tcq =
            !h.coded_lossless && if seq.choose_tcq_per_frame { r.flag()? } else { seq.enable_tcq };
        h.allow_parity_hiding =
            !h.coded_lossless && seq.enable_parity_hiding && !h.allow_tcq && r.flag()?;
        if !h.coded_lossless {
            let sub_pu = |inter: &&mut InterHeader| seq.enable_df_sub_pu && !inter.is_switch;
            if let Some(inter) = h.inter.as_mut().filter(sub_pu) {
                inter.allow_df_sub_pu = r.flag()?;
            }
            h.parse_deblock(r, seq, mono, shared.and_then(|shared| shared.deblock))?;
            h.parse_gdf(r, seq)?;
            h.parse_cdef(r, seq, mono)?;
            h.parse_lr(r, cx, planes)?;
            h.parse_ccso(r, cx, planes)?;
            h.tx_mode_select = r.flag()?;
        }
        h.parse_reference_mode(r)?;
        if let Some(inter) = &mut h.inter {
            inter.allow_bawp = seq.enable_bawp && r.flag()?;
            inter.allow_warpmv_mode =
                inter.motion_modes >> motion_mode::DELTAWARP & 1 != 0 && r.flag()?;
        }
        h.reduced_tx_set = r.f(2)? as u8;
        h.parse_global_motion(r, cx)?;
        h.parse_film_grain(r, cx)?;
        Ok(h)
    }

    /// A header with the inferred value of each element.
    fn new(seq: &SequenceHeader) -> Self {
        Self {
            frame_type: FrameType::Key,
            immediate_output: true,
            implicit_output: false,
            order_hint: 0,
            long_term_id_plus_1: 0,
            refresh_frame_flags: 0,
            width: 0,
            height: 0,
            mi_cols: 0,
            mi_rows: 0,
            superblock_size: seq.superblock_size,
            allow_screen_content_tools: false,
            intrabc: None,
            force_integer_mv: false,
            disable_cdf_update: false,
            tiles: TileInfo::single(seq.superblock_size),
            context_update_tile_id: 0,
            tile_size_bytes: 0,
            quant: QuantParams {
                base_q_idx: 0,
                dc_delta: [0; 3],
                ac_delta: [0; 3],
                max_q: if seq.bit_depth == 8 { 255 } else { 255 + 2 * 24 },
            },
            segmentation: None,
            segmentation_update_map: false,
            segmentation_temporal_update: false,
            qm: None,
            delta_q_present: false,
            delta_q_res: 0,
            coded_lossless: true,
            lossless: [false; 16],
            allow_tcq: false,
            allow_parity_hiding: false,
            deblock: [false; 4],
            deblock_delta_q: [0; 4],
            gdf: None,
            cdef: None,
            lr: Default::default(),
            num_filter_classes: 1,
            subclass_lookup: None,
            ccso: Default::default(),
            ccso_luma_size_log2: 0,
            tx_mode_select: false,
            reduced_tx_set: 0,
            film_grain: None,
            inter: None,
        }
    }

    /// The rest of the header of a frame that shows the TIP frame.
    fn parse_tip_frame(
        &mut self,
        r: &mut BitReader,
        cx: &HeaderContext,
        signal_primary: bool,
    ) -> Result<()> {
        let seq = cx.seq;
        let Some(inter) = &mut self.inter else { return Ok(()) };
        if inter.tip.mode != TipFrameMode::AsOutput {
            return Err(Error::Invalid("TIP frame"));
        }
        if seq.enable_tip_explicit_qp {
            self.quant = QuantParams::parse(r, seq, true)?;
        } else {
            let mut quants = Vec::new();
            for index in inter.closest.into_iter().flatten() {
                let slot = inter.ref_frame_idx[usize::from(index)];
                quants.push(&cx.slot(slot.into())?.header.quant);
            }
            let [past, future] = quants[..] else { return Err(Error::Invalid("TIP references")) };
            // The base deltas are part of the values, and must not be rounded.
            let average = |a: i32, b: i32, base: i32| ((a + b - 2 * base + 1) >> 1) + base;
            let base = seq.base_uv_ac_delta_q;
            self.quant = QuantParams {
                base_q_idx: average(past.base_q_idx, future.base_q_idx, 0),
                dc_delta: [seq.base_y_dc_delta_q, seq.base_uv_dc_delta_q, seq.base_uv_dc_delta_q],
                ac_delta: std::array::from_fn(|i| {
                    if i == 0 {
                        0
                    } else {
                        average(past.ac_delta[i], future.ac_delta[i], base)
                    }
                }),
                max_q: past.max_q,
            };
        }
        inter.allow_df_sub_pu = seq.enable_df_sub_pu && r.flag()?;
        inter.tip.deblock = inter.allow_df_sub_pu && r.flag()?;
        if inter.tip.deblock {
            self.parse_tile_info(r, seq)?;
        }
        self.parse_film_grain(r, cx)?;
        self.coded_lossless = false;
        self.choose_primary_ref_frame(cx, signal_primary)
    }

    /// The rest of the header of a frame that only copies a reference. The tiles do not
    /// matter for the result, so that it always gets a single one.
    fn parse_copied_frame(
        &mut self,
        r: &mut BitReader,
        cx: &HeaderContext,
        signal_primary: bool,
    ) -> Result<()> {
        let Some(inter) = &self.inter else { return Ok(()) };
        let slot = inter.ref_frame_idx[usize::from(inter.copied_ref.unwrap_or(0))];
        self.quant = cx.slot(slot.into())?.header.quant.clone();
        self.coded_lossless = false;
        self.parse_film_grain(r, cx)?;
        self.choose_primary_ref_frame(cx, signal_primary)
    }

    fn parse_film_grain(&mut self, r: &mut BitReader, cx: &HeaderContext) -> Result<()> {
        if self.immediate_output || self.implicit_output {
            self.film_grain = cx.film_grain(r)?;
        }
        Ok(())
    }

    /// frame_size(), if the frame already has the size without the override.
    pub(crate) fn parse_size(
        &mut self,
        r: &mut BitReader,
        seq: &SequenceHeader,
        size_override: bool,
    ) -> Result<()> {
        if size_override {
            let size = (r.f(seq.frame_width_bits)? + 1, r.f(seq.frame_height_bits)? + 1);
            if size.0 > seq.max_frame_width || size.1 > seq.max_frame_height {
                return Err(Error::Invalid("frame size"));
            }
            self.set_size(size);
        }
        Ok(())
    }

    pub(crate) fn set_size(&mut self, (width, height): (u32, u32)) {
        self.width = width;
        self.height = height;
        self.mi_cols = 2 * width.div_ceil(8);
        self.mi_rows = 2 * height.div_ceil(8);
    }

    /// screen_content_params() and intrabc_params()
    pub(crate) fn parse_screen_content(
        &mut self,
        r: &mut BitReader,
        seq: &SequenceHeader,
    ) -> Result<()> {
        self.allow_screen_content_tools = match seq.force_screen_content_tools {
            2 => r.flag()?,
            v => v != 0,
        };
        self.force_integer_mv = self.allow_screen_content_tools
            && match seq.force_integer_mv {
                2 => r.flag()?,
                v => v != 0,
            };
        if r.flag()? {
            // Whether to use only the area near the block, or also the rest of the frame,
            // only limits the motion vectors.
            if self.frame_type.is_intra() && r.flag()? {
                r.flag()?;
            }
            let mut max_drl_bits = seq.max_bvp_drl_bits;
            if seq.allow_frame_max_bvp_drl_bits && r.flag()? {
                let bits = r.ns(2)? as u8 + 1;
                max_drl_bits = bits + u8::from(bits >= seq.max_bvp_drl_bits);
            }
            self.intrabc = Some(IntraBcParams { max_drl_bits });
        }
        Ok(())
    }

    /// tile_info()
    fn parse_tile_info(&mut self, r: &mut BitReader, seq: &SequenceHeader) -> Result<()> {
        let seq_size = (seq.max_frame_width, seq.max_frame_height);
        let sb = self.superblock_size;
        let reused = seq
            .tile_info
            .as_ref()
            .and_then(|t| t.reuse((self.mi_cols, self.mi_rows), seq_size, sb));
        self.tiles = match reused {
            Some(tiles) if !seq.allow_tile_info_change || r.flag()? => tiles,
            _ => TileInfo::parse(
                r,
                (self.width, self.height),
                seq.superblock_size,
                sb,
                (seq.tier, seq.level_idx),
            )?,
        };
        if self.tiles.count() > 1 {
            if !seq.enable_avg_cdf || !seq.avg_cdf_type {
                self.context_update_tile_id = r.f(self.tiles.rows_log2 + self.tiles.cols_log2)?;
                if self.context_update_tile_id as usize >= self.tiles.count() {
                    return Err(Error::Invalid("context_update_tile_id"));
                }
            }
            self.tile_size_bytes = r.f(2)? + 1;
        }
        Ok(())
    }

    /// `shared` are the flags of a multi-frame header.
    fn parse_deblock(
        &mut self,
        r: &mut BitReader,
        seq: &SequenceHeader,
        mono: bool,
        shared: Option<[bool; 4]>,
    ) -> Result<()> {
        let mut flag = |i: usize| shared.map_or_else(|| r.flag(), |flags| Ok(flags[i]));
        self.deblock[0] = flag(0)?;
        self.deblock[1] = flag(1)?;
        if !mono && (self.deblock[0] || self.deblock[1]) {
            self.deblock[2] = flag(2)?;
            self.deblock[3] = flag(3)?;
        }
        for i in 0..4 {
            if self.deblock[i] {
                if r.flag()? {
                    let bits = seq.df_par_bits;
                    self.deblock_delta_q[i] = r.f(bits)? as i32 - (1 << (bits - 1));
                } else if i == 1 {
                    self.deblock_delta_q[1] = self.deblock_delta_q[0];
                }
            }
        }
        Ok(())
    }

    /// OR of all tile start positions in 4x4 units.
    fn tile_start_bits(&self) -> u32 {
        let starts = self.tiles.col_starts.iter().chain(&self.tiles.row_starts);
        starts.fold(0, |bits, start| bits | start << self.tiles.sb_shift)
    }

    fn parse_gdf(&mut self, r: &mut BitReader, seq: &SequenceHeader) -> Result<()> {
        if !seq.enable_gdf || !(seq.single_picture_header || r.flag()?) {
            return Ok(());
        }
        let sb = 4 << self.superblock_size.mi_log2();
        let mut block_size = sb.max(128);
        if seq.gdf_unit_matches_sb_size || sb == 64 && self.tile_start_bits() & 16 != 0 {
            block_size = sb;
        }
        let split = self.mi_cols * 4 > block_size
            || self.mi_rows * 4 > block_size
            || seq.disable_loopfilters_across_tiles && self.tiles.count() > 1;
        self.gdf = Some(GdfParams {
            block_size,
            per_block: split && r.flag()?,
            pic_qc_idx: r.f(2)? as u8,
            pix_scale: 1 + r.f(2)? as i32,
        });
        Ok(())
    }

    fn parse_cdef(&mut self, r: &mut BitReader, seq: &SequenceHeader, mono: bool) -> Result<()> {
        if !seq.enable_cdef || !(seq.single_picture_header || r.flag()?) {
            return Ok(());
        }
        let damping = r.f(2)? as u8 + 3;
        let count = r.f(3)? + 1;
        let on_skip_txfm = match seq.cdef_on_skip_txfm {
            2 => r.flag()?,
            v => v == 1,
        };
        let primary = |r: &mut BitReader| Ok(if r.flag()? { 0 } else { r.f(4)? as u8 });
        let secondary = |r: &mut BitReader| Ok([0, 1, 2, 4][r.f(2)? as usize]);
        let mut strengths = Vec::new();
        for _ in 0..count {
            let mut s =
                CdefStrength { y_pri: primary(r)?, y_sec: secondary(r)?, ..Default::default() };
            if !mono {
                s.uv_pri = primary(r)?;
                s.uv_sec = secondary(r)?;
            }
            strengths.push(s);
        }
        self.cdef = Some(CdefParams { damping, on_skip_txfm, strengths });
        Ok(())
    }

    fn parse_lr(&mut self, r: &mut BitReader, cx: &HeaderContext, planes: usize) -> Result<()> {
        let seq = cx.seq;
        // temporal_pred_flag
        let mut temporal = [false; 3];
        if !seq.enable_restoration {
            return Ok(());
        }
        for plane in 0..planes {
            use RestorationType::*;
            let disabled = seq.lr_tools_disable[usize::from(plane > 0)];
            let mut tools = vec![None];
            tools
                .extend([PcWiener, WienerNonsep].iter().filter(|&&t| disabled >> t as u8 & 1 == 0));
            if tools.len() > 2 {
                tools.push(Switchable);
            }
            let tool = r.ns(tools.len() as u32)? as usize;
            self.lr[plane].restoration_type = tools[tool];
            if matches!(tools[tool], WienerNonsep | Switchable) && r.flag()? {
                const CLASSES: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];
                let mut filters = Vec::new();
                if let Some(inter) = self.inter.as_ref().filter(|inter| !inter.is_switch) {
                    temporal[plane] = r.flag()?;
                    if temporal[plane] {
                        let index = r.f(ceil_log2(inter.num_refs() as u32))? as usize;
                        let slot = inter.ref_frame_idx.get(index);
                        let slot = *slot.ok_or(Error::Invalid("rst_ref_pic_idx"))?;
                        let lr = &cx.slot(slot.into())?.header.lr;
                        let own = plane == 0 || !lr[plane].frame_filters.is_empty();
                        filters = lr[if own { plane } else { 3 - plane }].frame_filters.clone();
                        if filters.is_empty() {
                            return Err(Error::Invalid("rst_ref_pic_idx"));
                        }
                    }
                }
                if plane == 0 {
                    let index = if temporal[0] {
                        let index = CLASSES.iter().position(|&n| n == filters.len());
                        index.ok_or(Error::Invalid("NumFilterClasses"))?
                    } else {
                        r.f(3)? as usize
                    };
                    self.num_filter_classes = CLASSES[index];
                    let set = match self.quant.base_q_idx {
                        ..=129 => 0,
                        130..=189 => 1,
                        190..=219 => 2,
                        _ => 3,
                    };
                    self.subclass_lookup = Some(&PC_WIENER_SUB_CLASSIFY2[set][index]);
                }
                if !temporal[plane] {
                    let classes = if plane == 0 { self.num_filter_classes } else { 1 };
                    filters = vec![[0; WIENER_NS_CHROMA_COEFFS]; classes];
                }
                self.lr[plane].frame_filters = filters;
            }
        }
        let (ss_x, ss_y) = seq.chroma_format.subsampling();
        for (plane, max) in [(0, 512), (1, 512 >> ss_x.max(ss_y))] {
            let used = |p: usize| self.lr[p].restoration_type != RestorationType::None;
            let shift = if !(if plane == 0 { used(0) } else { used(1) || used(2) }) {
                3
            } else if r.flag()? {
                1
            } else if self.superblock_size == SuperblockSize::Sb256 || r.flag()? {
                0
            } else if self.superblock_size == SuperblockSize::Sb128 || r.flag()? {
                2
            } else {
                3
            };
            self.lr[plane].unit_size = max >> shift;
        }
        self.lr[2].unit_size = self.lr[1].unit_size;
        for plane in 0..planes {
            if !self.lr[plane].frame_filters.is_empty() && !temporal[plane] {
                let no_pc_wiener = seq.lr_tools_disable[0] >> 1 & 1 != 0;
                let references = self.reference_filters(cx, plane, no_pc_wiener)?;
                let filters = &mut self.lr[plane].frame_filters;
                read_frame_filters(r, plane, no_pc_wiener, &references, filters)?;
            }
        }
        Ok(())
    }

    /// The filters of reference frames in the order of search_frame_filters().
    fn reference_filters(
        &self,
        cx: &HeaderContext,
        plane: usize,
        no_pc_wiener: bool,
    ) -> Result<Vec<WienerNs>> {
        let pc_wiener = if plane > 0 || no_pc_wiener { 0 } else { 16 };
        let classes = self.lr[plane].frame_filters.len();
        let max = if no_pc_wiener { 16 } else { 64 } - classes - pc_wiener;
        let mut filters = Vec::new();
        let inter = self.inter.iter().filter(|inter| !inter.is_switch);
        for &slot in inter.flat_map(|inter| &inter.ref_frame_idx) {
            let header = &cx.slot(slot.into())?.header;
            if header.order_hint == RESTRICTED {
                continue;
            }
            let lr = &header.lr;
            filters.extend(&lr[plane].frame_filters);
            if plane > 0 {
                filters.extend(&lr[3 - plane].frame_filters);
            }
        }
        filters.truncate(max);
        Ok(filters)
    }

    fn parse_ccso(&mut self, r: &mut BitReader, cx: &HeaderContext, planes: usize) -> Result<()> {
        let seq = cx.seq;
        if !seq.enable_ccso {
            return Ok(());
        }
        let starts = self.tile_start_bits();
        self.ccso_luma_size_log2 = if seq.ccso_unit_matches_sb_size {
            self.superblock_size.mi_log2() + 2
        } else if starts & 63 == 0 {
            8
        } else if starts & 31 == 0 {
            7
        } else {
            6
        };
        if !seq.single_picture_header && !r.flag()? {
            return Ok(());
        }
        for plane in 0..planes {
            if !r.flag()? {
                continue;
            }
            let (params, read) = self.parse_ccso_reuse(r, cx, plane)?;
            self.ccso[plane] = params;
            let Some(params) = self.ccso[plane].as_mut().filter(|_| read) else { continue };
            let bo_only = r.flag()?;
            let scale_idx = r.f(2)? as u8;
            let (mut quant_idx, mut ext_filter, mut edge_clf) = (0, 0, 0);
            if !bo_only {
                quant_idx = r.f(2)? as u8;
                ext_filter = r.f(3)? as u8;
                // CCSO_Quant_Sz is zero for the last entry only.
                if av2_dsp::ccso::QUANT_SIZE[usize::from(scale_idx)][usize::from(quant_idx)] != 0 {
                    edge_clf = r.f(1)? as u8;
                }
            }
            let max_band_log2 = r.f(2 + u32::from(bo_only))? as u8;
            if max_band_log2 > 6 {
                return Err(Error::Invalid("ccso_max_band_log2"));
            }
            let interval = if bo_only { 1 } else { 3 - usize::from(edge_clf) };
            let mut offsets = vec![[[0; 3]; 3]; 1 << max_band_log2];
            for d0 in 0..interval {
                for d1 in 0..interval {
                    for band in &mut offsets {
                        let offset = [0, 1, -1, 3, -3, 7, -7, -10][r.tu(7)? as usize];
                        band[d0][d1] = offset * (scale_idx as i8 + 1);
                    }
                }
            }
            *params = CcsoPlane {
                reuse_blocks: params.reuse_blocks,
                bo_only,
                scale_idx,
                quant_idx,
                ext_filter,
                edge_clf,
                max_band_log2,
                offsets,
            };
        }
        Ok(())
    }
}

pub(crate) fn inverse_recenter(r: u32, v: u32) -> u32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// decode_signed_subexp_with_ref(), section 5.18.9.3.
pub(crate) fn signed_subexp_with_ref(
    r: &mut BitReader,
    low: i32,
    high: i32,
    near: i32,
    k: u32,
) -> Result<i32> {
    let mx = (high - low) as u32;
    let near = (near - low) as u32;
    let (mut i, mut mk) = (0, 0);
    let v = loop {
        let bits = if i > 0 { k + i - 1 } else { k };
        let a = 1 << bits;
        if mx <= mk + 3 * a {
            break r.ns(mx - mk)? + mk;
        }
        if !r.flag()? {
            break r.f(bits)? + mk;
        }
        i += 1;
        mk += a;
    };
    if v >= mx {
        return Err(Error::Invalid("subexp value"));
    }
    let v = if near << 1 <= mx {
        inverse_recenter(near, v)
    } else {
        mx - 1 - inverse_recenter(mx - 1 - near, v)
    };
    Ok(v as i32 + low)
}

/// get_translated_pc_wiener(), section 5.20.10.6.
fn translated_pc_wiener(m: usize) -> WienerNs {
    const SHUFFLED_INDEX: [u8; 64] = [
        16, 7, 58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36, 17, 44, 32,
        34, 4, 24, 52, 31, 37, 11, 33, 19, 35, 6, 22, 53, 63, 25, 41, 47, 1, 59, 0, 28, 40, 55, 48,
        8, 5, 51, 9, 46, 56, 60, 15, 2, 13, 14, 57, 29, 3, 20, 39, 10,
    ];
    let filter = &PC_WIENER_FILTERS[0][usize::from(SHUFFLED_INDEX[m])];
    std::array::from_fn(|j| {
        if j >= 12 {
            return 0;
        }
        // PC_WIENER_PREC_BITS equals WIENER_NS_PREC_BITS, so no rounding is needed.
        let min = i16::from(WIENER_NS_TAPS_MIN[0][j]);
        filter[j].clamp(min, min + (1 << WIENER_NS_TAPS_K[0][j]) - 1) as i8
    })
}

/// read_wienerns_filter() with readFrameFilters equal to 1.
fn read_frame_filters(
    r: &mut BitReader,
    plane: usize,
    no_pc_wiener: bool,
    references: &[WienerNs],
    filters: &mut [WienerNs],
) -> Result<()> {
    let classes = filters.len();
    let known = classes + references.len();
    let pc_count = if plane > 0 || no_pc_wiener { 0 } else { 64 - known };
    let base = [0, classes, known];
    let mut hits = [0usize; 3];
    let mut matches = Vec::new();
    for c in 0..classes {
        let counts = [c + 1, references.len(), pc_count];
        let ranks = if c == 0 { counts } else { hits };
        let mut predicted = usize::from(c == 0 && counts[1] > 2);
        for i in if predicted == 1 { 3..3 } else { 1..3 } {
            if ranks[i] > ranks[predicted] {
                predicted = i;
            }
        }
        let others: Vec<_> = (0..3).filter(|&i| i != predicted && counts[i] != 0).collect();
        let mut group = predicted;
        if !others.is_empty() && r.flag()? {
            group = if let [other] = others[..] {
                other
            } else {
                let bit = r.f(1)? as usize;
                if predicted <= bit {
                    bit + 1
                } else {
                    bit
                }
            };
        }
        let (low, n) = (base[group] as i32, counts[group] as i32);
        if n == 0 {
            return Err(Error::Invalid("Wiener filter group"));
        }
        matches.push(if n == 1 {
            base[group]
        } else {
            signed_subexp_with_ref(r, low, low + n, low + (n >> 1), 4)? as usize
        });
        hits[group] += 1;
    }
    let chroma = usize::from(plane > 0);
    let coeffs = if plane > 0 { WIENER_NS_CHROMA_COEFFS } else { WIENER_NS_LUMA_COEFFS };
    let mut merged = Vec::new();
    for _ in 0..classes {
        merged.push(r.flag()?);
    }
    for c in 0..classes {
        let mut filter = match matches[c] {
            0 => [0; WIENER_NS_CHROMA_COEFFS],
            m if m < classes => filters[m - 1],
            m if m < known => references[m - classes],
            m => translated_pc_wiener(m - known),
        };
        if !merged[c] {
            let mut subset = 0;
            while subset < 3 - chroma && r.flag()? {
                subset += 1;
            }
            let symmetric = plane > 0 && subset > 0 && r.flag()?;
            let mut j = 0;
            while j < coeffs {
                let mut v = 0;
                if WIENER_NS_TAPS_PRESENT[chroma][subset] >> j & 1 != 0 {
                    let min = i32::from(WIENER_NS_TAPS_MIN[chroma][j]);
                    let k = u32::from(WIENER_NS_TAPS_K[chroma][j]);
                    v = signed_subexp_with_ref(r, min, min + (1 << k), filter[j].into(), k - 3)?;
                }
                filter[j] = v as i8;
                if symmetric && j >= WIENER_NS_SHORT_COEFFS {
                    j += 1;
                    filter[j] = v as i8;
                }
                j += 1;
            }
        }
        filters[c] = filter;
    }
    Ok(())
}

impl<'a> TileGroup<'a> {
    /// tile_group_obu(). `current` is the header of the frame being decoded, if any.
    pub(crate) fn parse(
        obu: &Obu<'a>,
        cx: &HeaderContext,
        current: Option<&FrameHeader>,
    ) -> Result<Self> {
        if !obu.header.obu_type.is_tile_group() {
            return Err(Error::Invalid("not a tile group OBU"));
        }
        let r = &mut BitReader::new(obu.payload);
        let first = r.flag()?;
        let mut header = None;
        if first {
            header = Some(Arc::new(FrameHeader::parse(r, cx)?));
        } else if r.flag()? {
            return Err(Error::Unsupported("repeated frame header"));
        }
        let frame = header.as_deref().or(current).ok_or(Error::Invalid("missing frame header"))?;
        if frame.inter.as_ref().is_some_and(|inter| inter.is_copy) {
            let tiles = vec![TileData { data: &[], active: false }];
            return Ok(Self { header, first_tile: 0, tiles });
        }
        let count = frame.tiles.count();
        let (mut start, mut end) = (0, count - 1);
        if count > 1 && r.flag()? {
            let bits = frame.tiles.cols_log2 + frame.tiles.rows_log2;
            start = r.f(bits)? as usize;
            end = r.f(bits)? as usize;
            if start > end || end >= count {
                return Err(Error::Invalid("tile group range"));
            }
        }
        let updates = frame.inter.as_ref().is_some_and(|inter| inter.copied_ref.is_some());
        let active = (start..=end)
            .map(|_| if updates && count > 1 { r.flag() } else { Ok(true) })
            .collect::<Result<Vec<_>>>()?;
        r.byte_alignment()?;
        let mut data = &obu.payload[r.position() / 8..];
        let mut tiles = Vec::new();
        for &active in &active[..end - start] {
            let bytes = frame.tile_size_bytes as usize;
            let (size, rest) = data.split_at_checked(bytes).ok_or(Error::UnexpectedEnd)?;
            let size = size.iter().rev().fold(0, |v, &b| v << 8 | usize::from(b)) + 1;
            let (tile, rest) = rest.split_at_checked(size).ok_or(Error::UnexpectedEnd)?;
            tiles.push(TileData { data: tile, active });
            data = rest;
        }
        if data.is_empty() {
            return Err(Error::UnexpectedEnd);
        }
        tiles.push(TileData { data, active: active[end - start] });
        Ok(Self { header, first_tile: start, tiles })
    }
}
