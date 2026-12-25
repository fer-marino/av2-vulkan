use crate::{BitReader, Error, Obu, ObuType, Result, TileInfo};

const MAX_MLAYERS: usize = 8;
const MAX_TLAYERS: usize = 4;
const MAX_REF_MV_STACK_SIZE: u32 = 6;
const MAX_REF_BV_STACK_SIZE: u32 = 4;
const DELTA_DCQUANT_MIN: i32 = 8 - 32 + 1;
const SEG_LVL_MAX: usize = 3;
const MAXQ_BITS: i32 = 255 + 4 * 24;
/// Value of a "force" element that leaves the choice to each frame.
const SELECT: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaFormat {
    Yuv420,
    Monochrome,
    Yuv444,
    Yuv422,
}

impl ChromaFormat {
    /// The format for a chroma_format_idc.
    pub(crate) fn from_idc(idc: u32) -> Result<Self> {
        match idc {
            0 => Ok(Self::Yuv420),
            1 => Ok(Self::Monochrome),
            2 => Ok(Self::Yuv444),
            3 => Ok(Self::Yuv422),
            _ => Err(Error::Unsupported("chroma_format_idc")),
        }
    }

    /// (SubsamplingX, SubsamplingY)
    pub fn subsampling(self) -> (u32, u32) {
        match self {
            Self::Yuv420 | Self::Monochrome => (1, 1),
            Self::Yuv422 => (1, 0),
            Self::Yuv444 => (0, 0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuperblockSize {
    Sb64,
    Sb128,
    Sb256,
}

impl SuperblockSize {
    /// log2 of the width in 4x4 units.
    pub fn mi_log2(self) -> u32 {
        4 + self as u32
    }
}

/// Whether motion vector candidates are sorted by weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrlReorder {
    Disabled,
    Constrained,
    Always,
}

/// enable_opfl_refine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpflRefine {
    #[default]
    None,
    Switchable,
    All,
    Auto,
}

/// seg_info(), section 5.4.9. `None` means that the feature is off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentationParams {
    pub allow_change: bool,
    pub features: Vec<[Option<i32>; SEG_LVL_MAX]>,
}

/// sequence_header_obu(), section 5.4. Field names follow the specification;
/// absent elements hold the value that the specification infers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceHeader {
    pub seq_header_id: u32,
    pub profile_idc: u8,
    pub single_picture_header: bool,
    pub level_idx: u8,
    pub tier: bool,
    pub chroma_format: ChromaFormat,
    pub bit_depth: u8,
    pub lcr_id: u8,
    pub still_picture: bool,
    pub max_tlayer_id: u8,
    pub max_mlayer_id: u8,
    pub max_mlayer_cnt: u8,
    pub monotonic_output_order: bool,
    pub frame_width_bits: u32,
    pub frame_height_bits: u32,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    /// Left, right, top, bottom.
    pub cropping_window: [u32; 4],
    pub initial_display_delay: Option<u8>,
    pub num_units_in_decoding_tick: Option<u32>,
    /// Decoder buffer delay, encoder buffer delay, low delay mode.
    pub decoder_model: Option<(u32, u32, bool)>,
    /// Bit r of `[m][t]`: temporal layer t of embedded layer m depends on r.
    pub tlayer_dependency: [[u8; MAX_TLAYERS]; MAX_MLAYERS],
    /// Bit r of `[m]`: embedded layer m depends on r.
    pub mlayer_dependency: [u8; MAX_MLAYERS],

    pub superblock_size: SuperblockSize,
    pub enable_sdp: bool,
    pub enable_extended_sdp: bool,
    pub enable_ext_partitions: bool,
    pub enable_uneven_4way_partitions: bool,
    pub max_pb_aspect_ratio_log2: u8,

    pub enable_ext_seg: bool,
    pub segmentation: Option<SegmentationParams>,

    pub enable_dip: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_mrls: bool,
    pub enable_cfl_intra: bool,
    pub cfl_ds_filter_index: u8,
    pub enable_mhccp: bool,
    pub enable_ibp: bool,

    /// Bit m is seq_enabled_motion_modes[m]; bit 0 (simple translation) is always set.
    pub enabled_motion_modes: u8,
    pub frame_motion_modes_present: bool,
    pub enable_six_param_warp_delta: bool,
    pub enable_masked_compound: bool,
    pub enable_ref_frame_mvs: bool,
    pub reduced_ref_frame_mvs_mode: bool,
    pub order_hint_bits: u32,
    pub enable_refmvbank: bool,
    /// 0 disabled, 1 constrained, 2 always.
    pub drl_reorder: DrlReorder,
    pub explicit_ref_frame_map: bool,
    pub num_ref_frames: u8,
    pub long_term_frame_id_bits: u32,
    pub max_drl_bits: u8,
    pub allow_frame_max_drl_bits: bool,
    pub max_bvp_drl_bits: u8,
    pub allow_frame_max_bvp_drl_bits: bool,
    pub num_same_ref_compound: u8,
    pub enable_tip: bool,
    pub enable_tip_output: bool,
    pub enable_tip_hole_fill: bool,
    pub enable_mv_traj: bool,
    pub enable_bawp: bool,
    pub enable_cwp: bool,
    pub enable_imp_msk_bld: bool,
    pub enable_df_sub_pu: bool,
    pub enable_tip_explicit_qp: bool,
    pub opfl_refine: OpflRefine,
    pub enable_refinemv: bool,
    pub enable_tip_refinemv: bool,
    pub enable_bru: bool,
    pub enable_adaptive_mvd: bool,
    pub enable_mvd_sign_derive: bool,
    pub enable_flex_mvres: bool,
    pub enable_global_motion: bool,
    pub enable_short_refresh_frame_flags: bool,

    /// 0 off, 1 on, 2 chosen per frame.
    pub force_screen_content_tools: u8,
    /// 0 off, 1 on, 2 chosen per frame.
    pub force_integer_mv: u8,

    pub enable_fsc: bool,
    pub enable_idtx_intra: bool,
    pub enable_intra_ist: bool,
    pub enable_inter_ist: bool,
    pub enable_chroma_dctonly: bool,
    pub enable_inter_ddt: bool,
    pub reduced_tx_part_set: bool,
    pub enable_cctx: bool,
    pub enable_tcq: bool,
    pub choose_tcq_per_frame: bool,
    pub enable_parity_hiding: bool,
    pub enable_avg_cdf: bool,
    pub avg_cdf_type: bool,
    pub separate_uv_delta_q: bool,
    pub equal_ac_dc_q: bool,
    pub base_y_dc_delta_q: i32,
    pub base_uv_dc_delta_q: i32,
    pub base_uv_ac_delta_q: i32,
    pub y_dc_delta_q_enabled: bool,
    pub uv_dc_delta_q_enabled: bool,
    pub uv_ac_delta_q_enabled: bool,

    pub disable_loopfilters_across_tiles: bool,
    pub enable_cdef: bool,
    pub enable_gdf: bool,
    pub gdf_unit_matches_sb_size: bool,
    pub enable_restoration: bool,
    /// Per luma/chroma: bit t is lr_tools_disable[][t].
    pub lr_tools_disable: [u8; 2],
    pub enable_ccso: bool,
    pub ccso_unit_matches_sb_size: bool,
    /// 0 disabled, 1 always on, 2 adaptive.
    pub cdef_on_skip_txfm: u8,
    pub df_par_bits: u32,

    pub allow_tile_info_change: bool,
    pub tile_info: Option<TileInfo>,
    pub film_grain_params_present: bool,
}

impl SequenceHeader {
    /// The embedded layers that a layer depends on, directly or not, and the layer
    /// itself: one row of MLayerPresenceMap.
    pub(crate) fn mlayer_presence(&self, layer: u8) -> u8 {
        (0..layer).rev().fold(1 << layer, |present, other| {
            let depends = self.mlayer_dependency[usize::from(layer)] >> other & 1 != 0;
            if depends {
                present | self.mlayer_presence(other)
            } else {
                present
            }
        })
    }

    pub fn parse(obu: &Obu) -> Result<Self> {
        if obu.header.obu_type != ObuType::SequenceHeader {
            return Err(Error::Invalid("not a sequence header OBU"));
        }
        let r = &mut BitReader::new(obu.payload);
        let header = Self::parse_body(r)?;
        // Extension data must be ignored by decoders of this version.
        if !r.flag()? {
            r.trailing_bits()?;
        }
        Ok(header)
    }

    // One function in bitstream order, so that it can be read next to section 5.4.
    fn parse_body(r: &mut BitReader) -> Result<Self> {
        let seq_header_id = r.uvlc()?;
        if seq_header_id >= 16 {
            return Err(Error::Invalid("seq_header_id"));
        }
        let profile_idc = r.f(5)? as u8;
        let single = r.flag()?;
        let level_idx = r.f(5)? as u8;
        let tier = level_idx > 3 && !single && r.flag()?;
        let chroma_format = ChromaFormat::from_idc(r.uvlc()?)?;
        let mono = chroma_format == ChromaFormat::Monochrome;
        let bit_depth = match r.uvlc()? {
            0 => 10,
            1 => 8,
            _ => return Err(Error::Unsupported("bit_depth_idc")),
        };
        let (mut lcr_id, mut still_picture) = (0, true);
        let (mut max_tlayer_id, mut max_mlayer_id, mut max_mlayer_cnt) = (0, 0, 1);
        let mut monotonic_output_order = true;
        if !single {
            lcr_id = r.f(3)? as u8;
            still_picture = r.flag()?;
            max_tlayer_id = r.f(2)? as u8;
            max_mlayer_id = r.f(3)? as u8;
            if max_mlayer_id > 0 {
                max_mlayer_cnt = r.f(ceil_log2(u32::from(max_mlayer_id) + 1))? as u8 + 1;
            }
            monotonic_output_order = r.flag()?;
        }
        let frame_width_bits = r.f(4)? + 1;
        let frame_height_bits = r.f(4)? + 1;
        let max_frame_width = r.f(frame_width_bits)? + 1;
        let max_frame_height = r.f(frame_height_bits)? + 1;
        let mut cropping_window = [0; 4];
        if r.flag()? {
            for offset in &mut cropping_window {
                *offset = r.uvlc()?;
            }
        }
        let mut initial_display_delay = None;
        let mut num_units_in_decoding_tick = None;
        let mut decoder_model = None;
        if !single {
            if r.flag()? {
                initial_display_delay = Some(r.f(4)? as u8 + 1);
            }
            if r.flag()? {
                num_units_in_decoding_tick = Some(r.f(32)?);
                if r.flag()? {
                    decoder_model = Some((r.uvlc()?, r.uvlc()?, r.flag()?));
                }
            }
        }
        let mlayer_dependency = parse_mlayer_dependency(r, max_mlayer_id)?;
        let tlayer_dependency = parse_tlayer_dependency(r, max_mlayer_id, max_tlayer_id)?;

        // sequence_partition_config()
        let superblock_size = if r.flag()? {
            SuperblockSize::Sb256
        } else if r.flag()? {
            SuperblockSize::Sb128
        } else {
            SuperblockSize::Sb64
        };
        let enable_sdp = !mono && r.flag()?;
        let enable_extended_sdp = enable_sdp && !single && r.flag()?;
        let enable_ext_partitions = r.flag()?;
        let enable_uneven_4way_partitions = enable_ext_partitions && r.flag()?;
        let max_pb_aspect_ratio_log2 = if r.flag()? { r.f(1)? as u8 + 1 } else { 3 };

        // sequence_segment_config()
        let enable_ext_seg = r.flag()?;
        let segmentation = if r.flag()? {
            Some(SegmentationParams {
                allow_change: r.flag()?,
                features: parse_segment_features(r, if enable_ext_seg { 16 } else { 8 })?,
            })
        } else {
            None
        };

        // sequence_intra_config()
        let enable_dip = r.flag()?;
        let enable_intra_edge_filter = r.flag()?;
        let enable_mrls = r.flag()?;
        let enable_cfl_intra = r.flag()?;
        let cfl_ds_filter_index = if mono { 0 } else { r.f(2)? as u8 };
        let enable_mhccp = r.flag()?;
        let enable_ibp = r.flag()?;

        // sequence_inter_config()
        let mut enabled_motion_modes = 1;
        let mut frame_motion_modes_present = false;
        let mut enable_six_param_warp_delta = false;
        let mut enable_masked_compound = false;
        let mut enable_ref_frame_mvs = false;
        let mut reduced_ref_frame_mvs_mode = false;
        let mut order_hint_bits = 0;
        if !single {
            for mode in 1..5 {
                enabled_motion_modes |= (r.f(1)? as u8) << mode;
            }
            frame_motion_modes_present = enabled_motion_modes != 1 && r.flag()?;
            const DELTAWARP: u8 = 3;
            enable_six_param_warp_delta = enabled_motion_modes >> DELTAWARP & 1 != 0 && r.flag()?;
            enable_masked_compound = r.flag()?;
            enable_ref_frame_mvs = r.flag()?;
            reduced_ref_frame_mvs_mode = enable_ref_frame_mvs && r.flag()?;
            order_hint_bits = r.f(4)? + 1;
        }
        let enable_refmvbank = r.flag()?;
        let drl_reorder = if r.flag()? {
            DrlReorder::Disabled
        } else if r.flag()? {
            DrlReorder::Constrained
        } else {
            DrlReorder::Always
        };
        let mut explicit_ref_frame_map = false;
        let mut num_ref_frames = 2;
        let mut long_term_frame_id_bits = 0;
        let mut max_drl_bits = 1;
        let mut allow_frame_max_drl_bits = false;
        if !single {
            explicit_ref_frame_map = r.flag()?;
            num_ref_frames = if r.flag()? { r.f(4)? as u8 + 1 } else { 8 };
            long_term_frame_id_bits = r.f(3)?;
            max_drl_bits = r.ns(MAX_REF_MV_STACK_SIZE - 1)? as u8 + 1;
            allow_frame_max_drl_bits = r.flag()?;
        }
        let max_bvp_drl_bits = r.ns(MAX_REF_BV_STACK_SIZE - 1)? as u8 + 1;
        let allow_frame_max_bvp_drl_bits = r.flag()?;
        // From here on, everything but enable_bawp is absent from single pictures.
        let multi = !single;
        let num_same_ref_compound = if multi { r.f(2)? as u8 } else { 0 };
        let enable_tip = multi && r.flag()?;
        let enable_tip_output = enable_tip && !r.flag()?;
        let enable_tip_hole_fill = enable_tip && r.flag()?;
        let enable_mv_traj = multi && r.flag()?;
        let enable_bawp = r.flag()?;
        let enable_cwp = multi && r.flag()?;
        let enable_imp_msk_bld = multi && r.flag()?;
        let enable_df_sub_pu = multi && r.flag()?;
        let enable_tip_explicit_qp = enable_tip_output && enable_df_sub_pu && r.flag()?;
        let opfl_refine = match if multi { r.f(2)? } else { 0 } {
            0 => OpflRefine::None,
            1 => OpflRefine::Switchable,
            2 => OpflRefine::All,
            _ => OpflRefine::Auto,
        };
        let enable_refinemv = multi && r.flag()?;
        let enable_tip_refinemv =
            enable_tip && (opfl_refine != OpflRefine::None || enable_refinemv) && r.flag()?;
        let enable_bru = multi && r.flag()?;
        let enable_adaptive_mvd = multi && r.flag()?;
        let enable_mvd_sign_derive = multi && r.flag()?;
        let enable_flex_mvres = multi && r.flag()?;
        let enable_global_motion = multi && r.flag()?;
        let enable_short_refresh_frame_flags = multi && r.flag()?;

        // sequence_scc_config()
        let (mut force_screen_content_tools, mut force_integer_mv) = (SELECT, SELECT);
        if !single {
            if !r.flag()? {
                force_screen_content_tools = r.f(1)? as u8;
            }
            if force_screen_content_tools > 0 && !r.flag()? {
                force_integer_mv = r.f(1)? as u8;
            }
        }

        // sequence_transform_quant_entropy_config()
        let enable_fsc = r.flag()?;
        let enable_idtx_intra = enable_fsc || r.flag()?;
        let enable_intra_ist = r.flag()?;
        let enable_inter_ist = r.flag()?;
        let enable_chroma_dctonly = !mono && r.flag()?;
        let enable_inter_ddt = !single && r.flag()?;
        let reduced_tx_part_set = r.flag()?;
        let enable_cctx = !mono && r.flag()?;
        let enable_tcq = r.flag()?;
        let choose_tcq_per_frame = enable_tcq && !single && r.flag()?;
        let enable_parity_hiding = (!enable_tcq || choose_tcq_per_frame) && r.flag()?;
        let enable_avg_cdf = single || r.flag()?;
        let avg_cdf_type = single || (enable_avg_cdf && r.flag()?);
        let separate_uv_delta_q = !mono && r.flag()?;
        let (mut base_y_dc_delta_q, mut base_uv_dc_delta_q, mut base_uv_ac_delta_q) = (0, 0, 0);
        let mut y_dc_delta_q_enabled = false;
        let mut uv_dc_delta_q_enabled = false;
        let mut uv_ac_delta_q_enabled = false;
        let equal_ac_dc_q = r.flag()?;
        if !equal_ac_dc_q {
            base_y_dc_delta_q = DELTA_DCQUANT_MIN + r.f(5)? as i32;
            y_dc_delta_q_enabled = r.flag()?;
        }
        if !mono {
            if !equal_ac_dc_q {
                base_uv_dc_delta_q = DELTA_DCQUANT_MIN + r.f(5)? as i32;
                uv_dc_delta_q_enabled = r.flag()?;
            }
            base_uv_ac_delta_q = DELTA_DCQUANT_MIN + r.f(5)? as i32;
            uv_ac_delta_q_enabled = r.flag()?;
            if equal_ac_dc_q {
                base_uv_dc_delta_q = base_uv_ac_delta_q;
            }
        }

        // sequence_filter_config()
        let disable_loopfilters_across_tiles = r.flag()?;
        let enable_cdef = r.flag()?;
        let enable_gdf = r.flag()?;
        let gdf_unit_matches_sb_size =
            enable_gdf && superblock_size == SuperblockSize::Sb64 && r.flag()?;
        let enable_restoration = r.flag()?;
        let mut lr_tools_disable = [0; 2];
        if enable_restoration {
            const PC_WIENER: u8 = 1 << 1;
            const WIENER_NONSEP: u8 = 1 << 2;
            if r.flag()? {
                lr_tools_disable[0] |= PC_WIENER;
            }
            if r.flag()? {
                lr_tools_disable[0] |= WIENER_NONSEP;
            }
            let uv_nonsep = if r.flag()? {
                if r.flag()? {
                    WIENER_NONSEP
                } else {
                    0
                }
            } else {
                lr_tools_disable[0] & WIENER_NONSEP
            };
            lr_tools_disable[1] = PC_WIENER | uv_nonsep;
        }
        let enable_ccso = r.flag()?;
        let ccso_unit_matches_sb_size = enable_ccso && r.flag()?;
        let cdef_on_skip_txfm = if single {
            2
        } else if r.flag()? {
            1
        } else if r.flag()? {
            0
        } else {
            2
        };
        let df_par_bits = r.f(2)? + 2;

        // sequence_tile_config()
        let mut allow_tile_info_change = false;
        let mut tile_info = None;
        if r.flag()? {
            allow_tile_info_change = r.flag()?;
            tile_info = Some(TileInfo::parse(
                r,
                (max_frame_width, max_frame_height),
                superblock_size,
                superblock_size,
                (tier, level_idx),
            )?);
        }
        let film_grain_params_present = r.flag()?;

        Ok(Self {
            seq_header_id,
            profile_idc,
            single_picture_header: single,
            level_idx,
            tier,
            chroma_format,
            bit_depth,
            lcr_id,
            still_picture,
            max_tlayer_id,
            max_mlayer_id,
            max_mlayer_cnt,
            monotonic_output_order,
            frame_width_bits,
            frame_height_bits,
            max_frame_width,
            max_frame_height,
            cropping_window,
            initial_display_delay,
            num_units_in_decoding_tick,
            decoder_model,
            tlayer_dependency,
            mlayer_dependency,
            superblock_size,
            enable_sdp,
            enable_extended_sdp,
            enable_ext_partitions,
            enable_uneven_4way_partitions,
            max_pb_aspect_ratio_log2,
            enable_ext_seg,
            segmentation,
            enable_dip,
            enable_intra_edge_filter,
            enable_mrls,
            enable_cfl_intra,
            cfl_ds_filter_index,
            enable_mhccp,
            enable_ibp,
            enabled_motion_modes,
            frame_motion_modes_present,
            enable_six_param_warp_delta,
            enable_masked_compound,
            enable_ref_frame_mvs,
            reduced_ref_frame_mvs_mode,
            order_hint_bits,
            enable_refmvbank,
            drl_reorder,
            explicit_ref_frame_map,
            num_ref_frames,
            long_term_frame_id_bits,
            max_drl_bits,
            allow_frame_max_drl_bits,
            max_bvp_drl_bits,
            allow_frame_max_bvp_drl_bits,
            num_same_ref_compound,
            enable_tip,
            enable_tip_output,
            enable_tip_hole_fill,
            enable_mv_traj,
            enable_bawp,
            enable_cwp,
            enable_imp_msk_bld,
            enable_df_sub_pu,
            enable_tip_explicit_qp,
            opfl_refine,
            enable_refinemv,
            enable_tip_refinemv,
            enable_bru,
            enable_adaptive_mvd,
            enable_mvd_sign_derive,
            enable_flex_mvres,
            enable_global_motion,
            enable_short_refresh_frame_flags,
            force_screen_content_tools,
            force_integer_mv,
            enable_fsc,
            enable_idtx_intra,
            enable_intra_ist,
            enable_inter_ist,
            enable_chroma_dctonly,
            enable_inter_ddt,
            reduced_tx_part_set,
            enable_cctx,
            enable_tcq,
            choose_tcq_per_frame,
            enable_parity_hiding,
            enable_avg_cdf,
            avg_cdf_type,
            separate_uv_delta_q,
            equal_ac_dc_q,
            base_y_dc_delta_q,
            base_uv_dc_delta_q,
            base_uv_ac_delta_q,
            y_dc_delta_q_enabled,
            uv_dc_delta_q_enabled,
            uv_ac_delta_q_enabled,
            disable_loopfilters_across_tiles,
            enable_cdef,
            enable_gdf,
            gdf_unit_matches_sb_size,
            enable_restoration,
            lr_tools_disable,
            enable_ccso,
            ccso_unit_matches_sb_size,
            cdef_on_skip_txfm,
            df_par_bits,
            allow_tile_info_change,
            tile_info,
            film_grain_params_present,
        })
    }
}

pub(crate) fn ceil_log2(v: u32) -> u32 {
    v.next_power_of_two().trailing_zeros()
}

fn parse_mlayer_dependency(r: &mut BitReader, max_id: u8) -> Result<[u8; MAX_MLAYERS]> {
    let mut map = [0u8; MAX_MLAYERS];
    let layers = usize::from(max_id) + 1;
    for (layer, deps) in map.iter_mut().enumerate().take(layers) {
        *deps = ((2u32 << layer) - 1) as u8;
    }
    if max_id > 0 && r.flag()? {
        for (layer, deps) in map.iter_mut().enumerate().take(layers).skip(1) {
            // Sent from the layer itself down to layer 0.
            *deps = r.f(layer as u32 + 1)? as u8;
        }
    }
    Ok(map)
}

fn parse_tlayer_dependency(
    r: &mut BitReader,
    max_mlayer_id: u8,
    max_tlayer_id: u8,
) -> Result<[[u8; MAX_TLAYERS]; MAX_MLAYERS]> {
    let mut map = [[0u8; MAX_TLAYERS]; MAX_MLAYERS];
    let mlayers = usize::from(max_mlayer_id) + 1;
    let tlayers = usize::from(max_tlayer_id) + 1;
    for layer in map.iter_mut().take(mlayers) {
        for (t, deps) in layer.iter_mut().enumerate().take(tlayers) {
            *deps = (2 << t) - 1;
        }
    }
    if max_tlayer_id > 0 && r.flag()? {
        let per_mlayer = max_mlayer_id > 0 && r.flag()?;
        for m in 0..mlayers {
            for t in 1..tlayers {
                map[m][t] = if m == 0 || per_mlayer { r.f(t as u32 + 1)? as u8 } else { map[0][t] };
            }
        }
    }
    Ok(map)
}

/// seg_info()
pub(crate) fn parse_segment_features(
    r: &mut BitReader,
    segments: usize,
) -> Result<Vec<[Option<i32>; SEG_LVL_MAX]>> {
    let mut features = vec![[None; SEG_LVL_MAX]; segments];
    for segment in &mut features {
        for (level, feature) in segment.iter_mut().enumerate() {
            if r.flag()? {
                // Only the quantizer feature carries a value.
                *feature =
                    Some(if level == 0 { r.su(10)?.clamp(-MAXQ_BITS, MAXQ_BITS) } else { 0 });
            }
        }
    }
    Ok(features)
}
