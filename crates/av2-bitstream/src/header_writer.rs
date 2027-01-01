//! Writes the headers that [`SequenceHeader::parse`] and
//! [`StreamParser`](crate::StreamParser) read, for the syntax that the encoder uses.
use crate::sequence::{DELTA_DCQUANT_MIN, SELECT, ceil_log2};
use crate::{
    ChromaFormat, DrlReorder, Error, FrameHeader, FrameType, InterHeader, ObuType, OpflRefine,
    Result, SequenceHeader, SuperblockSize, TIP_WEIGHTS, TipFrameMode, interp_filter,
};

/// The counterpart of [`BitReader`](crate::BitReader).
#[derive(Default)]
pub(crate) struct BitWriter {
    data: Vec<u8>,
    /// Bits of the last byte that are in use, or 0 for all.
    used: u32,
}

impl BitWriter {
    pub fn flag(&mut self, value: bool) {
        if self.used == 0 {
            self.data.push(0);
        }
        if let Some(last) = self.data.last_mut() {
            *last |= u8::from(value) << (7 - self.used);
        }
        self.used = (self.used + 1) % 8;
    }

    pub fn f(&mut self, bits: u32, value: u32) {
        debug_assert!(bits == 32 || value >> bits == 0);
        (0..bits).rev().for_each(|bit| self.flag(value >> bit & 1 != 0));
    }

    /// `value` must be less than `u32::MAX`.
    pub fn uvlc(&mut self, value: u32) {
        let bits = (value + 1).ilog2();
        self.f(bits, 0);
        self.f(bits + 1, value + 1);
    }

    pub fn su(&mut self, bits: u32, value: i32) {
        self.f(bits, value as u32 & ((1 << bits) - 1));
    }

    pub fn ns(&mut self, n: u32, value: u32) {
        let w = n.ilog2() + 1;
        let m = (1 << w) - n;
        if value < m {
            self.f(w - 1, value);
        } else {
            self.f(w, value + m);
        }
    }

    /// Truncated unary value in `0..=max`.
    pub fn tu(&mut self, max: u32, value: u32) {
        (0..value).for_each(|_| self.flag(true));
        if value < max {
            self.flag(false);
        }
    }

    /// byte_alignment(): zero bits up to the next byte boundary.
    pub fn byte_alignment(&mut self) {
        while self.used != 0 {
            self.flag(false);
        }
    }

    /// The data, up to the end of the last byte.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    pub fn trailing_bits(mut self) -> Vec<u8> {
        self.flag(true);
        self.data
    }
}

/// Fails for values that only the parser knows.
fn require(condition: bool, what: &'static str) -> Result<()> {
    condition.then_some(()).ok_or(Error::Unsupported(what))
}

/// An OBU with its size, for the length delimited format of annex B. It belongs to the first
/// layer.
pub fn write_obu(obu_type: ObuType, payload: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(payload.len() + 6);
    let mut size = payload.len() + 1;
    while size >= 0x80 {
        data.push(size as u8 | 0x80);
        size >>= 7;
    }
    data.push(size as u8);
    data.push(obu_type.to_raw() << 2);
    data.extend_from_slice(payload);
    data
}

impl SequenceHeader {
    /// A sequence with a single layer that uses none of the optional tools.
    pub fn simple((width, height): (u32, u32), bit_depth: u8, chroma_format: ChromaFormat) -> Self {
        let mono = chroma_format == ChromaFormat::Monochrome;
        let mut mlayer_dependency = [0; 8];
        mlayer_dependency[0] = 1;
        let mut tlayer_dependency = [[0; 4]; 8];
        tlayer_dependency[0][0] = 1;
        Self {
            seq_header_id: 0,
            profile_idc: 0,
            single_picture_header: false,
            level_idx: 31,
            tier: false,
            chroma_format,
            bit_depth,
            lcr_id: 0,
            still_picture: false,
            max_tlayer_id: 0,
            max_mlayer_id: 0,
            max_mlayer_cnt: 1,
            monotonic_output_order: true,
            frame_width_bits: width.ilog2() + 1,
            frame_height_bits: height.ilog2() + 1,
            max_frame_width: width,
            max_frame_height: height,
            cropping_window: [0; 4],
            initial_display_delay: None,
            num_units_in_decoding_tick: None,
            decoder_model: None,
            tlayer_dependency,
            mlayer_dependency,
            superblock_size: SuperblockSize::Sb64,
            enable_sdp: false,
            enable_extended_sdp: false,
            enable_ext_partitions: false,
            enable_uneven_4way_partitions: false,
            max_pb_aspect_ratio_log2: 3,
            enable_ext_seg: false,
            segmentation: None,
            enable_dip: false,
            enable_intra_edge_filter: false,
            enable_mrls: false,
            enable_cfl_intra: false,
            cfl_ds_filter_index: 0,
            enable_mhccp: false,
            enable_ibp: false,
            enabled_motion_modes: 1,
            frame_motion_modes_present: false,
            enable_six_param_warp_delta: false,
            enable_masked_compound: false,
            enable_ref_frame_mvs: false,
            reduced_ref_frame_mvs_mode: false,
            order_hint_bits: 7,
            enable_refmvbank: false,
            drl_reorder: DrlReorder::Disabled,
            explicit_ref_frame_map: false,
            num_ref_frames: 8,
            long_term_frame_id_bits: 0,
            max_drl_bits: 1,
            allow_frame_max_drl_bits: false,
            max_bvp_drl_bits: 1,
            allow_frame_max_bvp_drl_bits: false,
            num_same_ref_compound: 0,
            enable_tip: false,
            enable_tip_output: false,
            enable_tip_hole_fill: false,
            enable_mv_traj: false,
            enable_bawp: false,
            enable_cwp: false,
            enable_imp_msk_bld: false,
            enable_df_sub_pu: false,
            enable_tip_explicit_qp: false,
            opfl_refine: Default::default(),
            enable_refinemv: false,
            enable_tip_refinemv: false,
            enable_bru: false,
            enable_adaptive_mvd: false,
            enable_mvd_sign_derive: false,
            enable_flex_mvres: false,
            enable_global_motion: false,
            enable_short_refresh_frame_flags: false,
            force_screen_content_tools: 0,
            force_integer_mv: SELECT,
            enable_fsc: false,
            enable_idtx_intra: false,
            enable_intra_ist: false,
            enable_inter_ist: false,
            enable_chroma_dctonly: false,
            enable_inter_ddt: false,
            reduced_tx_part_set: false,
            enable_cctx: false,
            enable_tcq: false,
            choose_tcq_per_frame: false,
            enable_parity_hiding: false,
            enable_avg_cdf: true,
            avg_cdf_type: true,
            separate_uv_delta_q: false,
            equal_ac_dc_q: true,
            base_y_dc_delta_q: 0,
            base_uv_dc_delta_q: 0,
            base_uv_ac_delta_q: 0,
            y_dc_delta_q_enabled: false,
            uv_dc_delta_q_enabled: false,
            uv_ac_delta_q_enabled: false,
            disable_loopfilters_across_tiles: false,
            enable_cdef: true,
            enable_gdf: !mono,
            gdf_unit_matches_sb_size: false,
            enable_restoration: false,
            lr_tools_disable: [0; 2],
            enable_ccso: false,
            ccso_unit_matches_sb_size: false,
            cdef_on_skip_txfm: if mono { 0 } else { 2 },
            df_par_bits: 2,
            allow_tile_info_change: false,
            tile_info: None,
            film_grain_params_present: false,
        }
    }

    /// The payload of a sequence header OBU. Fails for syntax that the encoder does not use.
    pub fn write(&self) -> Result<Vec<u8>> {
        let w = &mut BitWriter::default();
        let mono = self.chroma_format == ChromaFormat::Monochrome;
        let single = self.single_picture_header;
        let multi = !single;
        w.uvlc(self.seq_header_id);
        w.f(5, self.profile_idc.into());
        w.flag(single);
        w.f(5, self.level_idx.into());
        if self.level_idx > 3 && multi {
            w.flag(self.tier);
        }
        w.uvlc(self.chroma_format as u32);
        w.uvlc(u32::from(self.bit_depth == 8));
        if multi {
            w.f(3, self.lcr_id.into());
            w.flag(self.still_picture);
            require(self.max_tlayer_id == 0 && self.max_mlayer_id == 0, "layers")?;
            w.f(2, 0);
            w.f(3, 0);
            w.flag(self.monotonic_output_order);
        }
        w.f(4, self.frame_width_bits - 1);
        w.f(4, self.frame_height_bits - 1);
        w.f(self.frame_width_bits, self.max_frame_width - 1);
        w.f(self.frame_height_bits, self.max_frame_height - 1);
        let is_cropped = self.cropping_window != [0; 4];
        w.flag(is_cropped);
        if is_cropped {
            self.cropping_window.iter().for_each(|&offset| w.uvlc(offset));
        }
        if multi {
            w.flag(self.initial_display_delay.is_some());
            if let Some(delay) = self.initial_display_delay {
                w.f(4, u32::from(delay) - 1);
            }
            w.flag(self.num_units_in_decoding_tick.is_some());
            if let Some(units) = self.num_units_in_decoding_tick {
                w.f(32, units);
                w.flag(self.decoder_model.is_some());
                if let Some((decoder, encoder, low_delay)) = self.decoder_model {
                    w.uvlc(decoder);
                    w.uvlc(encoder);
                    w.flag(low_delay);
                }
            }
        }

        // sequence_partition_config()
        w.flag(self.superblock_size == SuperblockSize::Sb256);
        if self.superblock_size != SuperblockSize::Sb256 {
            w.flag(self.superblock_size == SuperblockSize::Sb128);
        }
        if !mono {
            w.flag(self.enable_sdp);
        }
        if self.enable_sdp && multi {
            w.flag(self.enable_extended_sdp);
        }
        w.flag(self.enable_ext_partitions);
        if self.enable_ext_partitions {
            w.flag(self.enable_uneven_4way_partitions);
        }
        w.flag(self.max_pb_aspect_ratio_log2 < 3);
        if self.max_pb_aspect_ratio_log2 < 3 {
            w.f(1, u32::from(self.max_pb_aspect_ratio_log2) - 1);
        }

        // sequence_segment_config()
        w.flag(self.enable_ext_seg);
        require(self.segmentation.is_none(), "segmentation of the sequence")?;
        w.flag(false);

        // sequence_intra_config()
        w.flag(self.enable_dip);
        w.flag(self.enable_intra_edge_filter);
        w.flag(self.enable_mrls);
        w.flag(self.enable_cfl_intra);
        if !mono {
            w.f(2, self.cfl_ds_filter_index.into());
        }
        w.flag(self.enable_mhccp);
        w.flag(self.enable_ibp);

        self.write_inter_config(w);

        // sequence_scc_config()
        if multi {
            w.flag(self.force_screen_content_tools == SELECT);
            if self.force_screen_content_tools != SELECT {
                w.f(1, self.force_screen_content_tools.into());
            }
            if self.force_screen_content_tools > 0 {
                w.flag(self.force_integer_mv == SELECT);
                if self.force_integer_mv != SELECT {
                    w.f(1, self.force_integer_mv.into());
                }
            }
        }

        // sequence_transform_quant_entropy_config()
        w.flag(self.enable_fsc);
        if !self.enable_fsc {
            w.flag(self.enable_idtx_intra);
        }
        w.flag(self.enable_intra_ist);
        w.flag(self.enable_inter_ist);
        if !mono {
            w.flag(self.enable_chroma_dctonly);
        }
        if multi {
            w.flag(self.enable_inter_ddt);
        }
        w.flag(self.reduced_tx_part_set);
        if !mono {
            w.flag(self.enable_cctx);
        }
        w.flag(self.enable_tcq);
        if self.enable_tcq && multi {
            w.flag(self.choose_tcq_per_frame);
        }
        if !self.enable_tcq || self.choose_tcq_per_frame {
            w.flag(self.enable_parity_hiding);
        }
        if multi {
            w.flag(self.enable_avg_cdf);
            if self.enable_avg_cdf {
                w.flag(self.avg_cdf_type);
            }
        }
        if !mono {
            w.flag(self.separate_uv_delta_q);
        }
        let base_delta = |w: &mut BitWriter, delta: i32| w.f(5, (delta - DELTA_DCQUANT_MIN) as u32);
        w.flag(self.equal_ac_dc_q);
        if !self.equal_ac_dc_q {
            base_delta(w, self.base_y_dc_delta_q);
            w.flag(self.y_dc_delta_q_enabled);
        }
        if !mono {
            if !self.equal_ac_dc_q {
                base_delta(w, self.base_uv_dc_delta_q);
                w.flag(self.uv_dc_delta_q_enabled);
            }
            base_delta(w, self.base_uv_ac_delta_q);
            w.flag(self.uv_ac_delta_q_enabled);
        }

        // sequence_filter_config()
        w.flag(self.disable_loopfilters_across_tiles);
        w.flag(self.enable_cdef);
        w.flag(self.enable_gdf);
        if self.enable_gdf && self.superblock_size == SuperblockSize::Sb64 {
            w.flag(self.gdf_unit_matches_sb_size);
        }
        w.flag(self.enable_restoration);
        if self.enable_restoration {
            let disabled = |chroma: usize, tool: u8| self.lr_tools_disable[chroma] >> tool & 1 != 0;
            w.flag(disabled(0, 1));
            w.flag(disabled(0, 2));
            let is_different = disabled(0, 2) != disabled(1, 2);
            w.flag(is_different);
            if is_different {
                w.flag(disabled(1, 2));
            }
        }
        w.flag(self.enable_ccso);
        if self.enable_ccso {
            w.flag(self.ccso_unit_matches_sb_size);
        }
        if multi {
            w.flag(self.cdef_on_skip_txfm == 1);
            if self.cdef_on_skip_txfm != 1 {
                w.flag(self.cdef_on_skip_txfm == 0);
            }
        }
        w.f(2, self.df_par_bits - 2);

        // sequence_tile_config()
        require(self.tile_info.is_none(), "tiles of the sequence")?;
        w.flag(false);
        w.flag(self.film_grain_params_present);
        // No extension
        w.flag(false);
        Ok(std::mem::take(w).trailing_bits())
    }

    /// sequence_inter_config()
    fn write_inter_config(&self, w: &mut BitWriter) {
        let multi = !self.single_picture_header;
        if multi {
            for mode in 1..5 {
                w.flag(self.enabled_motion_modes >> mode & 1 != 0);
            }
            if self.enabled_motion_modes != 1 {
                w.flag(self.frame_motion_modes_present);
            }
            if self.enabled_motion_modes >> 3 & 1 != 0 {
                w.flag(self.enable_six_param_warp_delta);
            }
            w.flag(self.enable_masked_compound);
            w.flag(self.enable_ref_frame_mvs);
            if self.enable_ref_frame_mvs {
                w.flag(self.reduced_ref_frame_mvs_mode);
            }
            w.f(4, self.order_hint_bits - 1);
        }
        w.flag(self.enable_refmvbank);
        w.flag(self.drl_reorder == DrlReorder::Disabled);
        if self.drl_reorder != DrlReorder::Disabled {
            w.flag(self.drl_reorder == DrlReorder::Constrained);
        }
        if multi {
            w.flag(self.explicit_ref_frame_map);
            w.flag(self.num_ref_frames != 8);
            if self.num_ref_frames != 8 {
                w.f(4, u32::from(self.num_ref_frames) - 1);
            }
            w.f(3, self.long_term_frame_id_bits);
            w.ns(5, u32::from(self.max_drl_bits) - 1);
            w.flag(self.allow_frame_max_drl_bits);
        }
        w.ns(3, u32::from(self.max_bvp_drl_bits) - 1);
        w.flag(self.allow_frame_max_bvp_drl_bits);
        if !multi {
            w.flag(self.enable_bawp);
            return;
        }
        w.f(2, self.num_same_ref_compound.into());
        w.flag(self.enable_tip);
        if self.enable_tip {
            w.flag(!self.enable_tip_output);
            w.flag(self.enable_tip_hole_fill);
        }
        w.flag(self.enable_mv_traj);
        w.flag(self.enable_bawp);
        w.flag(self.enable_cwp);
        w.flag(self.enable_imp_msk_bld);
        w.flag(self.enable_df_sub_pu);
        if self.enable_tip_output && self.enable_df_sub_pu {
            w.flag(self.enable_tip_explicit_qp);
        }
        w.f(2, self.opfl_refine as u32);
        w.flag(self.enable_refinemv);
        if self.enable_tip && (self.opfl_refine as u32 != 0 || self.enable_refinemv) {
            w.flag(self.enable_tip_refinemv);
        }
        w.flag(self.enable_bru);
        w.flag(self.enable_adaptive_mvd);
        w.flag(self.enable_mvd_sign_derive);
        w.flag(self.enable_flex_mvres);
        w.flag(self.enable_global_motion);
        w.flag(self.enable_short_refresh_frame_flags);
    }
}

/// The slots of the references, if the header has them
fn write_references(w: &mut BitWriter, seq: &SequenceHeader, inter: &InterHeader) -> Result<()> {
    if !seq.explicit_ref_frame_map {
        return require(!inter.has_explicit_refs, "a list of references");
    }
    w.flag(inter.has_explicit_refs);
    if inter.has_explicit_refs {
        w.f(3, inter.ref_frame_idx.len() as u32);
        let bits = ceil_log2(seq.num_ref_frames.into());
        inter.ref_frame_idx.iter().for_each(|&slot| w.f(bits, slot.into()));
    }
    Ok(())
}

impl FrameHeader {
    /// The start of a tile group OBU that contains all tiles of a closed loop key frame, up to
    /// the first tile. Fails for syntax that the encoder does not use.
    pub fn write_key_frame(&self, seq: &SequenceHeader) -> Result<Vec<u8>> {
        let w = &mut BitWriter::default();
        let mono = seq.chroma_format == ChromaFormat::Monochrome;
        let single = seq.single_picture_header;
        require(self.frame_type == FrameType::Key, "frame type")?;
        // first_tile_group_in_frame
        w.flag(true);
        // No multi-frame header
        w.uvlc(0);
        w.uvlc(seq.seq_header_id);
        let size = (seq.max_frame_width, seq.max_frame_height);
        let has_size = (self.width, self.height) != size;
        if !single {
            w.f(seq.long_term_frame_id_bits, self.long_term_id_plus_1);
            w.flag(self.immediate_output);
            if !self.immediate_output && !seq.monotonic_output_order {
                w.flag(self.implicit_output);
            }
            w.flag(has_size);
        }
        w.f(seq.order_hint_bits, self.order_hint as u32);
        if has_size {
            w.f(seq.frame_width_bits, self.width - 1);
            w.f(seq.frame_height_bits, self.height - 1);
        }
        if seq.force_screen_content_tools == SELECT {
            w.flag(self.allow_screen_content_tools);
        }
        if self.allow_screen_content_tools && seq.force_integer_mv == SELECT {
            w.flag(self.force_integer_mv);
        }
        require(self.intrabc.is_none(), "intra block copy")?;
        w.flag(false);
        w.flag(self.disable_cdf_update);

        require(seq.tile_info.is_none(), "tiles of the sequence")?;
        let size = (self.width, self.height);
        self.tiles.write(
            w,
            size,
            seq.superblock_size,
            self.superblock_size,
            (seq.tier, seq.level_idx),
        )?;
        let has_many_tiles = self.tiles.count() > 1;
        if has_many_tiles {
            if !seq.enable_avg_cdf || !seq.avg_cdf_type {
                w.f(self.tiles.rows_log2 + self.tiles.cols_log2, self.context_update_tile_id);
            }
            w.f(2, self.tile_size_bytes - 1);
        }

        self.write_quant(w, seq)?;
        self.write_segmentation(w, seq)?;
        require(self.qm.is_none(), "quantizer matrices")?;
        w.flag(false);
        if self.quant.base_q_idx > 0 {
            w.flag(self.delta_q_present);
        }
        if self.delta_q_present {
            w.f(2, self.delta_q_res);
        }
        if !self.coded_lossless {
            if seq.choose_tcq_per_frame {
                w.flag(self.allow_tcq);
            }
            if seq.enable_parity_hiding && !self.allow_tcq {
                w.flag(self.allow_parity_hiding);
            }
            self.write_filters(w, seq, mono)?;
            w.flag(self.tx_mode_select);
        }
        w.f(2, self.reduced_tx_set.into());
        require(!seq.film_grain_params_present, "film grain")?;
        if has_many_tiles {
            // All tiles are in this group.
            w.flag(false);
        }
        // The tile group starts on a byte boundary.
        w.byte_alignment();
        Ok(std::mem::take(w).into_data())
    }

    /// seg_info() of the frame header: the segment features, when segmentation is on.
    /// `segmentation_update_map` is implied on (no primary reference is derived), and
    /// `segmentation_temporal_update` off, so no flags follow the features.
    fn write_segmentation(&self, w: &mut BitWriter, seq: &SequenceHeader) -> Result<()> {
        let Some(seg) = &self.segmentation else {
            w.flag(false);
            return Ok(());
        };
        w.flag(true);
        let max_segments = if seq.enable_ext_seg { 16 } else { 8 };
        require(seg.features.len() == max_segments, "segment count")?;
        for segment in &seg.features {
            for (level, feature) in segment.iter().enumerate() {
                if let Some(value) = feature {
                    w.flag(true);
                    if level == 0 {
                        w.su(10, *value);
                    }
                } else {
                    w.flag(false);
                }
            }
        }
        Ok(())
    }

    /// The start of a tile group OBU of an inter frame, up to the first tile. Fails for
    /// syntax that the encoder does not use.
    pub fn write_inter_frame(&self, seq: &SequenceHeader) -> Result<Vec<u8>> {
        let w = &mut BitWriter::default();
        let mono = seq.chroma_format == ChromaFormat::Monochrome;
        let single = seq.single_picture_header;
        require(self.frame_type == FrameType::Inter, "frame type")?;
        require(self.inter.is_some(), "inter header")?;
        // first_tile_group_in_frame, no multi-frame header.
        w.flag(true);
        w.uvlc(0);
        w.uvlc(seq.seq_header_id);
        if !single {
            w.flag(true); // frame_type: Inter
            w.flag(self.immediate_output);
            if !self.immediate_output && !seq.monotonic_output_order {
                w.flag(self.implicit_output);
            }
        }
        let size = (seq.max_frame_width, seq.max_frame_height);
        let has_size = (self.width, self.height) != size;
        w.flag(has_size); // size_override
        w.f(seq.order_hint_bits, self.order_hint as u32 & ((1 << seq.order_hint_bits) - 1));
        if has_size {
            w.f(seq.frame_width_bits, self.width - 1);
            w.f(seq.frame_height_bits, self.height - 1);
        }
        // choose_primary_ref_frame(): always signalled, 7 for none. Without one, the tile CDFs
        // come from the defaults.
        let inter = self.inter.as_ref().ok_or(Error::Invalid("inter header"))?;
        w.flag(true);
        w.flag(inter.disable_cross_frame_cdf_init);
        w.f(3, inter.primary_ref_frame.unwrap_or(7).into());
        require(self.segmentation.is_none(), "segmentation")?;
        // refresh_frame_flags (no short refresh flags in this sequence).
        w.f(u32::from(seq.num_ref_frames), self.refresh_frame_flags);
        require(
            !(has_size && inter.has_explicit_refs),
            "a size of a frame with a list of references",
        )?;
        write_references(w, seq, inter)?;
        if seq.enable_ref_frame_mvs {
            w.flag(inter.use_ref_frame_mvs);
        }
        require(inter.tip.mode != TipFrameMode::AsOutput, "a TIP frame")?;
        self.write_tip(w, seq, inter);
        require(self.superblock_size == SuperblockSize::Sb64, "superblock size")?;
        // The rest of the inter header is derived or disabled in this sequence: no
        // size override, no BRU.
        // screen_content_params(): no screen content tools; intrabc_params(): off.
        w.flag(false);
        // No force_integer_mv: the mv_precision flags, then the interpolation filter.
        // The parser reads the second MV flag only when the first is false.
        let mv_precision = self.inter.as_ref().map_or(4, |i| i.mv_precision);
        w.flag(mv_precision == 5); // quarter-pel
        if mv_precision != 5 {
            w.flag(mv_precision == 6); // only read when the first flag is false
        }
        w.flag(false); // interpolation filter: fixed
        w.f(2, 0); // EIGHTTAP
        require(!seq.frame_motion_modes_present, "motion modes of a frame")?;
        require(inter.motion_modes == seq.enabled_motion_modes, "motion modes")?;
        w.flag(self.disable_cdf_update);

        require(seq.tile_info.is_none(), "tiles of the sequence")?;
        self.tiles.write(
            w,
            (self.width, self.height),
            seq.superblock_size,
            self.superblock_size,
            (seq.tier, seq.level_idx),
        )?;
        let has_many_tiles = self.tiles.count() > 1;
        if has_many_tiles {
            if !seq.enable_avg_cdf || !seq.avg_cdf_type {
                w.f(self.tiles.rows_log2 + self.tiles.cols_log2, self.context_update_tile_id);
            }
            w.f(2, self.tile_size_bytes - 1);
        }

        self.write_quant(w, seq)?;
        self.write_segmentation(w, seq)?;
        require(self.qm.is_none(), "quantizer matrices")?;
        w.flag(false);
        if self.quant.base_q_idx > 0 {
            w.flag(self.delta_q_present);
        }
        if self.delta_q_present {
            w.f(2, self.delta_q_res);
        }
        if !self.coded_lossless {
            if seq.choose_tcq_per_frame {
                w.flag(self.allow_tcq);
            }
            if seq.enable_parity_hiding && !self.allow_tcq {
                w.flag(self.allow_parity_hiding);
            }
            self.write_filters(w, seq, mono)?;
            w.flag(self.tx_mode_select);
        }
        // frame_reference_mode() and skip_mode_params().
        w.flag(inter.reference_select);
        w.flag(false);
        if inter.motion_modes >> crate::motion_mode::DELTAWARP & 1 != 0 {
            w.flag(inter.allow_warpmv_mode);
        }
        w.f(2, self.reduced_tx_set.into());
        require(!seq.film_grain_params_present, "film grain")?;
        if has_many_tiles {
            w.flag(false);
        }
        // The tile group starts on a byte boundary.
        w.byte_alignment();
        Ok(std::mem::take(w).into_data())
    }

    /// The payload of the OBU of a frame without tiles that shows the interpolation between two
    /// references.
    pub fn write_tip_frame(&self, seq: &SequenceHeader) -> Result<Vec<u8>> {
        let mut w = BitWriter::default();
        let inter = self.inter.as_ref().ok_or(Error::Invalid("inter header"))?;
        require(inter.tip.mode == TipFrameMode::AsOutput, "a frame that is no TIP frame")?;
        require(seq.enable_tip_output && inter.use_ref_frame_mvs, "TIP frames")?;
        require((self.width, self.height) == (seq.max_frame_width, seq.max_frame_height), "size")?;
        require(!seq.enable_df_sub_pu && !seq.film_grain_params_present, "TIP frames")?;
        w.uvlc(0);
        w.uvlc(seq.seq_header_id);
        w.flag(self.immediate_output);
        if !self.immediate_output && !seq.monotonic_output_order {
            w.flag(self.implicit_output);
        }
        w.flag(false); // size_override
        w.f(seq.order_hint_bits, self.order_hint as u32 & ((1 << seq.order_hint_bits) - 1));
        w.flag(false); // the parser derives the primary reference
        w.f(u32::from(seq.num_ref_frames), self.refresh_frame_flags);
        write_references(&mut w, seq, inter)?;
        w.flag(true);
        self.write_tip(&mut w, seq, inter);
        Ok(w.trailing_bits())
    }

    /// The parameters of the interpolation between references
    fn write_tip(&self, w: &mut BitWriter, seq: &SequenceHeader, inter: &InterHeader) {
        // frame_opfl_refine_type(), which the parser derives for TIP frames
        let refines = |w: &mut BitWriter| {
            if seq.opfl_refine == OpflRefine::Auto {
                w.flag(inter.opfl_refine == OpflRefine::Switchable);
                if inter.opfl_refine != OpflRefine::Switchable {
                    w.flag(inter.opfl_refine == OpflRefine::All);
                }
            }
        };
        if !seq.enable_tip || !inter.use_ref_frame_mvs || inter.num_refs() < 2 {
            return refines(w);
        }
        let tip = &inter.tip;
        let is_output = tip.mode == TipFrameMode::AsOutput;
        if !is_output {
            w.flag(tip.mode == TipFrameMode::AsReference);
            refines(w);
        }
        if tip.mode == TipFrameMode::Disabled {
            return;
        }
        if seq.enable_tip_hole_fill {
            w.flag(tip.allow_hole_fill);
        }
        let can_refine = match is_output {
            true => seq.opfl_refine != OpflRefine::None,
            false => inter.opfl_refine != OpflRefine::None,
        };
        let has_equal_weights = seq.enable_tip_refinemv
            && inter.num_future_refs > 0
            && inter.num_past_refs > 0
            && (can_refine || seq.enable_refinemv);
        if !has_equal_weights {
            let index = TIP_WEIGHTS.iter().position(|&weight| weight == tip.weight).unwrap_or(0);
            w.f(3, index as u32);
        }
        if is_output {
            w.flag(true); // no global vector
            w.flag(tip.interp_filter == interp_filter::SHARP);
            if tip.interp_filter != interp_filter::SHARP {
                w.flag(tip.interp_filter == interp_filter::EIGHTTAP);
            }
        }
    }

    /// quantization_params()
    fn write_quant(&self, w: &mut BitWriter, seq: &SequenceHeader) -> Result<()> {
        let quant = &self.quant;
        let delta = |w: &mut BitWriter, enabled: bool, delta: i32| {
            if enabled {
                w.flag(delta != 0);
                if delta != 0 {
                    w.su(7, delta);
                }
            }
        };
        let bases = [seq.base_y_dc_delta_q, seq.base_uv_dc_delta_q, seq.base_uv_dc_delta_q];
        let dc: [i32; 3] = std::array::from_fn(|i| quant.dc_delta[i] - bases[i]);
        let ac = |i: usize| quant.ac_delta[i] - seq.base_uv_ac_delta_q;
        w.f(if seq.bit_depth == 8 { 8 } else { 9 }, quant.base_q_idx as u32);
        delta(w, seq.y_dc_delta_q_enabled, dc[0]);
        let has_chroma = seq.chroma_format != ChromaFormat::Monochrome;
        if has_chroma && (seq.uv_ac_delta_q_enabled || seq.uv_dc_delta_q_enabled) {
            let is_different = dc[1] != dc[2] || ac(1) != ac(2);
            if seq.separate_uv_delta_q {
                w.flag(is_different);
            } else {
                require(!is_different, "quantizers of the chroma planes")?;
            }
            for plane in 1..=1 + usize::from(is_different) {
                delta(w, seq.uv_dc_delta_q_enabled, dc[plane]);
                delta(w, seq.uv_ac_delta_q_enabled, ac(plane));
            }
        }
        Ok(())
    }

    /// The parameters of the in-loop filters
    fn write_filters(&self, w: &mut BitWriter, seq: &SequenceHeader, mono: bool) -> Result<()> {
        let single = seq.single_picture_header;
        let deblock = &self.deblock;
        w.flag(deblock[0]);
        w.flag(deblock[1]);
        if !mono && (deblock[0] || deblock[1]) {
            w.flag(deblock[2]);
            w.flag(deblock[3]);
        }
        for i in 0..4 {
            if deblock[i] {
                let delta = self.deblock_delta_q[i];
                let inferred = if i == 1 { self.deblock_delta_q[0] } else { 0 };
                w.flag(delta != inferred);
                if delta != inferred {
                    w.f(seq.df_par_bits, (delta + (1 << (seq.df_par_bits - 1))) as u32);
                }
            }
        }
        if seq.enable_gdf {
            require(!single, "single picture with GDF")?;
            w.flag(self.gdf.is_some());
        }
        if let Some(gdf) = &self.gdf {
            // Whether blocks have flags is only said where there is more than one.
            require(!gdf.per_block, "GDF for a part of the frame")?;
            let size = gdf.block_size;
            if self.mi_cols * 4 > size || self.mi_rows * 4 > size {
                w.flag(false);
            }
            w.f(2, gdf.pic_qc_idx.into());
            w.f(2, gdf.pix_scale as u32 - 1);
        }
        if seq.enable_cdef {
            if !single {
                w.flag(self.cdef.is_some());
            }
            require(self.cdef.is_some() || !single, "single picture without CDEF")?;
        }
        if let Some(cdef) = &self.cdef {
            w.f(2, u32::from(cdef.damping) - 3);
            w.f(3, cdef.strengths.len() as u32 - 1);
            if seq.cdef_on_skip_txfm == 2 {
                w.flag(cdef.on_skip_txfm);
            }
            let strength = |w: &mut BitWriter, primary: u8, secondary: u8| {
                w.flag(primary == 0);
                if primary > 0 {
                    w.f(4, primary.into());
                }
                w.f(2, u32::from(secondary.min(3)));
            };
            for s in &cdef.strengths {
                strength(w, s.y_pri, s.y_sec);
                if !mono {
                    strength(w, s.uv_pri, s.uv_sec);
                }
            }
        }
        require(!seq.enable_restoration, "restoration filters")?;
        require(!seq.enable_ccso, "CCSO")
    }
}

/// `tiles` in the order of the frame, after [`FrameHeader::write_key_frame`].
pub fn write_tiles(header: &FrameHeader, group: &mut Vec<u8>, tiles: &[Vec<u8>]) {
    for (i, tile) in tiles.iter().enumerate() {
        if i + 1 < tiles.len() {
            let size = (tile.len() - 1) as u32;
            group.extend_from_slice(&size.to_le_bytes()[..header.tile_size_bytes as usize]);
        }
        group.extend_from_slice(tile);
    }
}
