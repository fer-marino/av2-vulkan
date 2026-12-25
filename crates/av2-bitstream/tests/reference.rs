//! Compares parsed headers with values dumped by the reference decoder
//! (AVM v1.0.0 with tools/avm-v1.0.0-dump-seq.patch).
use av2_bitstream::*;
use std::{collections::BTreeMap, fs, path::PathBuf};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn sequence_header(stream: &[u8]) -> SequenceHeader {
    let obu = ObuIter::new(stream)
        .map(|o| o.unwrap())
        .find(|o| o.header.obu_type == ObuType::SequenceHeader)
        .expect("no sequence header");
    SequenceHeader::parse(&obu).unwrap()
}

/// Our header under the names and conventions of the reference decoder.
fn as_reference(h: &SequenceHeader) -> BTreeMap<&'static str, i64> {
    let (ss_x, ss_y) = h.chroma_format.subsampling();
    let mut m = BTreeMap::new();
    macro_rules! put { ($($name:literal: $value:expr),* $(,)?) => { $(m.insert($name, $value as i64);)* } }
    put! {
        "seq_header_id": h.seq_header_id, "seq_profile_idc": h.profile_idc,
        "single_picture_header_flag": h.single_picture_header, "seq_max_level_idx": h.level_idx,
        "seq_tier": h.tier, "subsampling_x": ss_x, "subsampling_y": ss_y,
        "monochrome": h.chroma_format == ChromaFormat::Monochrome, "bit_depth": h.bit_depth,
        "seq_lcr_id": h.lcr_id, "still_picture": h.still_picture,
        "max_tlayer_id": h.max_tlayer_id, "max_mlayer_id": h.max_mlayer_id,
        "seq_max_mlayer_cnt": h.max_mlayer_cnt,
        "monotonic_output_order_flag": h.monotonic_output_order,
        "max_frame_width": h.max_frame_width, "max_frame_height": h.max_frame_height,
        "conf_win_left_offset": h.cropping_window[0], "conf_win_right_offset": h.cropping_window[1],
        "conf_win_top_offset": h.cropping_window[2], "conf_win_bottom_offset": h.cropping_window[3],
        "decoder_model_info_present_flag": h.num_units_in_decoding_tick.is_some(),
        "mib_size": 1 << h.superblock_size.mi_log2(), "enable_sdp": h.enable_sdp,
        "enable_extended_sdp": h.enable_extended_sdp,
        "enable_ext_partitions": h.enable_ext_partitions,
        "enable_uneven_4way_partitions": h.enable_uneven_4way_partitions,
        "max_pb_aspect_ratio_log2_m1": h.max_pb_aspect_ratio_log2 - 1,
        "enable_ext_seg": h.enable_ext_seg, "seq_seg_info_present_flag": h.segmentation.is_some(),
        "enable_intra_dip": h.enable_dip, "enable_intra_edge_filter": h.enable_intra_edge_filter,
        "enable_mrls": h.enable_mrls, "enable_cfl_intra": h.enable_cfl_intra,
        "cfl_ds_filter_index": h.cfl_ds_filter_index, "enable_mhccp": h.enable_mhccp,
        "enable_ibp": h.enable_ibp, "seq_enabled_motion_modes": h.enabled_motion_modes,
        "seq_frame_motion_modes_present_flag": h.frame_motion_modes_present,
        "enable_six_param_warp_delta": h.enable_six_param_warp_delta,
        "enable_masked_compound": h.enable_masked_compound,
        "enable_ref_frame_mvs": h.enable_ref_frame_mvs,
        "reduced_ref_frame_mvs_mode": h.reduced_ref_frame_mvs_mode,
        "order_hint_bits_minus_1": i64::from(h.order_hint_bits) - 1,
        "enable_refmvbank": h.enable_refmvbank, "enable_drl_reorder": h.drl_reorder,
        "enable_explicit_ref_frame_map": h.explicit_ref_frame_map, "ref_frames": h.num_ref_frames,
        "number_of_bits_for_lt_frame_id": h.long_term_frame_id_bits,
        "def_max_drl_bits": h.max_drl_bits, "allow_frame_max_drl_bits": h.allow_frame_max_drl_bits,
        "def_max_bvp_drl_bits": h.max_bvp_drl_bits,
        "allow_frame_max_bvp_drl_bits": h.allow_frame_max_bvp_drl_bits,
        "num_same_ref_compound": h.num_same_ref_compound,
        "enable_tip": if h.enable_tip { 2 - h.enable_tip_output as i64 } else { 0 },
        "enable_tip_hole_fill": h.enable_tip_hole_fill, "enable_mv_traj": h.enable_mv_traj,
        "enable_bawp": h.enable_bawp, "enable_cwp": h.enable_cwp,
        "enable_imp_msk_bld": h.enable_imp_msk_bld, "enable_lf_sub_pu": h.enable_df_sub_pu,
        "enable_tip_explicit_qp": h.enable_tip_explicit_qp, "enable_opfl_refine": h.opfl_refine,
        "enable_refinemv": h.enable_refinemv, "enable_tip_refinemv": h.enable_tip_refinemv,
        "enable_bru": h.enable_bru, "enable_adaptive_mvd": h.enable_adaptive_mvd,
        "enable_mvd_sign_derive": h.enable_mvd_sign_derive, "enable_flex_mvres": h.enable_flex_mvres,
        "enable_global_motion": h.enable_global_motion,
        "enable_short_refresh_frame_flags": h.enable_short_refresh_frame_flags,
        "force_screen_content_tools": h.force_screen_content_tools,
        "force_integer_mv": h.force_integer_mv, "enable_fsc": h.enable_fsc,
        "enable_idtx_intra": h.enable_idtx_intra, "enable_ist": h.enable_intra_ist,
        "enable_inter_ist": h.enable_inter_ist, "enable_chroma_dctonly": h.enable_chroma_dctonly,
        "enable_inter_ddt": h.enable_inter_ddt, "reduced_tx_part_set": h.reduced_tx_part_set,
        "enable_cctx": h.enable_cctx,
        "enable_tcq": h.enable_tcq as i64 + h.choose_tcq_per_frame as i64,
        "enable_parity_hiding": h.enable_parity_hiding, "enable_avg_cdf": h.enable_avg_cdf,
        "avg_cdf_type": h.avg_cdf_type, "separate_uv_delta_q": h.separate_uv_delta_q,
        "equal_ac_dc_q": h.equal_ac_dc_q, "base_y_dc_delta_q": h.base_y_dc_delta_q,
        "base_uv_dc_delta_q": h.base_uv_dc_delta_q, "base_uv_ac_delta_q": h.base_uv_ac_delta_q,
        "y_dc_delta_q_enabled": h.y_dc_delta_q_enabled,
        "uv_dc_delta_q_enabled": h.uv_dc_delta_q_enabled,
        "uv_ac_delta_q_enabled": h.uv_ac_delta_q_enabled,
        "disable_loopfilters_across_tiles": h.disable_loopfilters_across_tiles,
        "enable_cdef": h.enable_cdef, "enable_gdf": h.enable_gdf,
        "gdf_unit_matches_sb_size": h.gdf_unit_matches_sb_size,
        "enable_restoration": h.enable_restoration,
        "lr_tools_disable_mask[0]": h.lr_tools_disable[0],
        "lr_tools_disable_mask[1]": h.lr_tools_disable[1], "enable_ccso": h.enable_ccso,
        "ccso_unit_matches_sb_size": h.ccso_unit_matches_sb_size,
        "enable_cdef_on_skip_txfm": h.cdef_on_skip_txfm, "df_par_bits_minus2": h.df_par_bits - 2,
        "seq_tile_info_present_flag": h.tile_info.is_some(),
        "film_grain_params_present": h.film_grain_params_present,
    }
    m
}

#[test]
fn sequence_headers_match_reference() {
    let mut streams = 0;
    for entry in fs::read_dir(data("")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "obu") {
            continue;
        }
        let header = sequence_header(&fs::read(&path).unwrap());
        let expected = fs::read_to_string(path.with_extension("seq")).unwrap();
        let expected: BTreeMap<_, i64> = expected
            .lines()
            .map(|l| l.split_once('=').unwrap())
            .map(|(k, v)| (k, v.parse().unwrap()))
            .collect();
        assert_eq!(as_reference(&header), expected, "{}", path.display());
        streams += 1;
    }
    assert!(streams >= 7, "test streams are missing");
}

#[test]
fn damaged_streams_never_panic() {
    let stream = fs::read(data("b8.obu")).unwrap();
    for len in 0..stream.len().min(64) {
        for bit in 0..len * 8 {
            let mut s = stream[..len].to_vec();
            s[bit / 8] ^= 0x80 >> (bit % 8);
            for obu in ObuIter::new(&s).flatten() {
                let _ = SequenceHeader::parse(&obu);
            }
        }
    }
}
