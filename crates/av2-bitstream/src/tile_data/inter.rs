//! Mode information of inter blocks, section 5.20.7.
//!
//! None of these symbols depends on the value of a motion vector, so vectors are
//! derived later from the values collected here.
use super::*;
use crate::frame::FrameType;
use crate::inter_header::{interp_filter, motion_mode, InterHeader, TipFrameMode};
use crate::tables::lookup::SIZE_GROUP;
use crate::OpflRefine;
use inter_mode::*;
use ref_frame::{INTRA, NONE, TIP};

const MV_PRECISION_ONE_PEL: u8 = 3;
const MV_PRECISION_HALF_PEL: u8 = 4;
const MV_PRECISION_QUARTER_PEL: u8 = 5;
const MV_PRECISION_EIGHTH_PEL: u8 = 6;

const AMVD_INDEX_TO_MVD: [i32; 8] = [2, 4, 6, 8, 16, 32, 64, 128];

/// A decoded neighbor, or `None` outside of the tile.
#[derive(Clone, Copy)]
struct Near {
    is_inter: bool,
    skip: bool,
    inter: InterBlock,
}

impl Near {
    /// NSingle
    fn single(&self) -> bool {
        !is_reference(self.inter.ref_frame[1])
    }
}

/// Up to two neighbors: NPos and NPosBuf.
struct NearBlocks {
    same_row: Vec<Near>,
    all: Vec<Near>,
}

/// Results of find_mode_ctx()
#[derive(Default)]
struct ModeContext {
    /// NewMvContext
    new_mv: usize,
    /// WarpMvCount
    warp_count: usize,
    /// WarpSampleFound
    warp_found: [bool; 2],
}

/// is_inter_ref_frame()
fn is_reference(frame: i8) -> bool {
    frame != INTRA && frame != NONE
}

fn has_newmv_for_list(mode: u8, list: usize) -> bool {
    matches!(mode, NEWMV | NEW_NEWMV)
        || if list == 0 { matches!(mode, NEW_NEARMV | JOINT_NEWMV) } else { mode == NEAR_NEWMV }
}

impl TileParser<'_> {
    fn inter_header(&self) -> Result<&'_ InterHeader> {
        self.h.inter.as_ref().ok_or(Error::Invalid("inter block in an intra frame"))
    }

    /// inter_frame_mode_info()
    pub(super) fn inter_frame_mode_info(&mut self, b: &mut Block) -> Result<()> {
        let (r, c, size) = (usize::from(b.mi_row), usize::from(b.mi_col), b.size);
        let near = self.near_blocks(b);
        self.inter_segment_id(b, true)?;
        self.read_is_inter(b, &near)?;
        if b.is_inter {
            b.skip = self.segment_id_pre_skip() && self.segment_feature(b, 1) || {
                let ctx = near.all.iter().filter(|n| n.skip).count();
                let ctx = ctx + if b.inter.skip_mode { 3 } else { 0 };
                self.sym.flag(&mut self.cdf.skip[ctx])
            };
        }
        if !self.segment_id_pre_skip() {
            self.inter_segment_id(b, false)?;
        }
        b.lossless = self.h.lossless[usize::from(b.segment_id)];
        if b.has_luma {
            self.read_gdf(r, c);
            if !b.skip || self.h.cdef.as_ref().is_some_and(|cdef| cdef.on_skip_txfm) {
                self.read_cdef(r, c, size);
            }
            self.read_ccso(r, c);
            if !(b.skip && size.w4() == self.sb4 && size.h4() == self.sb4) {
                self.read_delta_qindex();
            }
        }
        self.read_deltas = false;
        b.q_index = self.current_q_index as u16;
        if b.is_inter {
            self.inter_block_mode_info(b, &near)
        } else {
            self.intra_block_mode_info(b)
        }
    }

    fn near_blocks(&self, b: &Block) -> NearBlocks {
        let (r, c) = (b.mi_row as isize, b.mi_col as isize);
        let (h4, w4) = (b.size.h4() as isize, b.size.w4() as isize);
        let sb4 = self.sb4 as isize;
        let mut near = NearBlocks { same_row: Vec::with_capacity(2), all: Vec::with_capacity(2) };
        for (row, col) in [(r + h4 - 1, c - 1), (r - 1, c + w4 - 1), (r, c - 1), (r - 1, c)] {
            if let Some(n) = self.neighbor(row, col) {
                let n = Near { is_inter: n.is_inter, skip: n.skip, inter: n.inter };
                if near.all.len() < 2 {
                    near.all.push(n);
                }
                if near.same_row.len() < 2 && row.div_euclid(sb4) == r / sb4 {
                    near.same_row.push(n);
                }
            }
        }
        near
    }

    /// seg_feature_active()
    fn segment_feature(&self, b: &Block, feature: usize) -> bool {
        self.h.segment_feature(b.segment_id.into(), feature).is_some()
    }

    fn inter_segment_id(&mut self, b: &mut Block, pre_skip: bool) -> Result<()> {
        let (r, c, size) = (usize::from(b.mi_row), usize::from(b.mi_col), b.size);
        if !b.has_luma {
            b.segment_id = self.luma_block(r, c).segment_id;
            return Ok(());
        }
        if self.h.segmentation.is_none() {
            return Ok(());
        }
        // get_segment_id()
        let mut predicted = 0;
        if let Some(previous) = &self.cx.previous_segment_ids {
            let rows = r..(r + size.h4()).min(self.mi_rows);
            let cols = c..(c + size.w4()).min(self.mi_cols);
            let ids = rows.flat_map(|r| cols.clone().map(move |c| previous.at(r, c)));
            predicted = ids.min().unwrap_or(0);
        }
        if !self.h.segmentation_update_map {
            b.segment_id = predicted;
            return Ok(());
        }
        if pre_skip && !self.segment_id_pre_skip() {
            return Ok(());
        }
        let mut use_predicted = false;
        if !pre_skip && b.skip {
            b.segment_id = self.read_segment_id(r, c, true)?;
        } else if self.h.segmentation_temporal_update {
            let ctx = usize::from(self.left_seg_pred[r]) + usize::from(self.above_seg_pred[c]);
            use_predicted = self.sym.flag(&mut self.cdf.segment_id_predicted[ctx]);
            b.segment_id =
                if use_predicted { predicted } else { self.read_segment_id(r, c, false)? };
        } else {
            b.segment_id = self.read_segment_id(r, c, false)?;
            return Ok(());
        }
        let end = (c + size.w4()).min(self.above_seg_pred.len());
        self.above_seg_pred[c..end].fill(use_predicted);
        let end = (r + size.h4()).min(self.left_seg_pred.len());
        self.left_seg_pred[r..end].fill(use_predicted);
        Ok(())
    }

    /// is_comp_ref_allowed()
    fn compound_allowed(size: BlockSize) -> bool {
        size.w4().min(size.h4()) >= 2 || Self::is_thin(size)
    }

    /// is_thin_4xn_nx4_block()
    fn is_thin(size: BlockSize) -> bool {
        size.w4().min(size.h4()) == 1 && size.w4().max(size.h4()) >= 4
    }

    /// read_skip_mode() and read_is_inter()
    fn read_is_inter(&mut self, b: &mut Block, near: &NearBlocks) -> Result<()> {
        if self.intra_region {
            return Ok(());
        }
        let global = self.segment_feature(b, 2);
        if !global
            && !self.segment_feature(b, 1)
            && self.inter_header()?.skip_mode.is_some()
            && Self::compound_allowed(b.size)
        {
            let ctx = near.all.iter().filter(|n| n.inter.skip_mode).count();
            b.inter.skip_mode = self.sym.flag(&mut self.cdf.skip_mode[ctx]);
        }
        b.is_inter = b.inter.skip_mode
            || global
            || self.tree == Tree::Shared && b.size != self.chroma_size
            || {
                let intra = near.all.iter().filter(|n| !n.is_inter).count();
                let ctx = match (near.all.len(), intra) {
                    (2, 2) => 3,
                    (2, n) => n,
                    (_, n) => 2 * n,
                };
                self.sym.flag(&mut self.cdf.is_inter[ctx])
            };
        let small = b.size.width() <= 64 && b.size.height() <= 64;
        if !b.is_inter && self.h.allow_intrabc && small && b.size != BlockSize::B64X64 {
            // No neighbor uses intra block copy, so the context is always zero.
            if self.sym.flag(&mut self.cdf.intrabc[0]) {
                return Err(Error::Unsupported("intra block copy"));
            }
        }
        Ok(())
    }

    /// inter_block_mode_info()
    fn inter_block_mode_info(&mut self, b: &mut Block, near: &NearBlocks) -> Result<()> {
        let h = self.h;
        let header = h.inter.as_ref().ok_or(Error::Invalid("inter block in an intra frame"))?;
        let seq = self.seq;
        let size = b.size;
        let (w4, h4) = (size.w4(), size.h4());
        let large = w4.min(h4) >= 2;
        self.read_ref_frames(b, header, near)?;
        let mut m = b.inter;
        let refs = m.ref_frame;
        let compound = is_reference(refs[1]);
        let cx = self.find_mode_context(b, header, compound);
        let distance = |frame: i8| header.frame_distance[frame as usize];
        let same_side = compound && distance(refs[0]).signum() * distance(refs[1]).signum() > 0;
        let unscaled = compound && refs.iter().all(|&r| !header.is_scaled(r as usize));
        // opfl_allowed_for_refs()
        let opfl_allowed = unscaled && (distance(refs[0]) <= 0) != (distance(refs[1]) <= 0);

        let ctx = cx.new_mv;
        let mut mode = NEARMV;
        if m.skip_mode {
            mode = NEAR_NEARMV;
        } else if self.segment_feature(b, 1) || self.segment_feature(b, 2) {
            mode = GLOBALMV;
        } else if compound {
            if refs[0] == refs[1] {
                let same = self.sym.symbol(&mut self.cdf.compound_mode_same_refs[ctx]) as u8;
                mode = NEAR_NEARMV + same + u8::from(same >= 2);
            } else {
                let differ = distance(refs[0]).abs() != distance(refs[1]).abs();
                if self.sym.flag(&mut self.cdf.is_joint[usize::from(same_side || differ)]) {
                    mode = JOINT_NEWMV;
                } else {
                    let index = self.sym.symbol(&mut self.cdf.compound_mode_non_joint[ctx]);
                    mode = NEAR_NEARMV + index as u8;
                }
            }
            if header.opfl_refine == OpflRefine::Switchable
                && opfl_allowed
                && large
                && mode != GLOBAL_GLOBALMV
            {
                let ctx = usize::from(mode != NEAR_NEARMV);
                m.use_optflow = self.sym.flag(&mut self.cdf.use_optflow[ctx]);
            }
            m.use_amvd = self.read_use_amvd(mode, &m, near);
        } else if refs[0] == TIP {
            mode = [NEARMV, NEWMV][usize::from(self.sym.flag(&mut self.cdf.tip_pred_mode))];
            m.use_amvd = self.read_use_amvd(mode, &m, near);
        } else if header.allow_warpmv_mode
            && large
            && self.sym.flag(&mut self.cdf.is_warp[cx.warp_count])
        {
            let plain = header.force_integer_mv || self.sym.flag(&mut self.cdf.warp_mv);
            mode = if plain { WARPMV } else { WARP_NEWMV };
        } else {
            mode += self.sym.symbol(&mut self.cdf.single_mode[ctx]) as u8;
            m.use_amvd = self.read_use_amvd(mode, &m, near);
            if header.allow_bawp
                && large
                && mode != GLOBALMV
                && !header.is_scaled(refs[0] as usize)
                && self.sym.flag(&mut self.cdf.use_bawp)
            {
                let ctx = match mode {
                    NEARMV => 0,
                    _ if m.use_amvd => 1,
                    _ => 2,
                };
                let mut scale = None;
                if self.sym.flag(&mut self.cdf.explicit_bawp[ctx]) {
                    scale = Some(self.sym.symbol(&mut self.cdf.explicit_bawp_scale) as u8);
                }
                let chroma = b.has_chroma && self.sym.flag(&mut self.cdf.use_bawp_chroma);
                m.bawp = Some(Bawp { scale, chroma });
            }
        }
        b.y_mode = mode;

        self.read_motion_mode(b, &mut m, header, &cx, compound, near);
        if m.motion_mode == motion_mode::DELTAWARP {
            while m.warp_idx < 3 && self.sym.flag(&mut self.cdf.warp_idx[usize::from(m.warp_idx)]) {
                m.warp_idx += 1;
            }
        }
        m.warpmv_with_mvd =
            mode == WARPMV && m.warp_idx < 2 && self.sym.flag(&mut self.cdf.warp_with_mvd);
        if mode == JOINT_NEWMV {
            m.jmvd_scale_mode = if m.use_amvd {
                self.sym.symbol(&mut self.cdf.jmvd_adaptive_scale_mode)
            } else {
                self.sym.symbol(&mut self.cdf.jmvd_scale_mode)
            } as u8;
        }
        if has_newmv(mode) || has_nearmv(mode) {
            let max = header.max_drl_bits;
            m.drl[0] = self.read_drl(&m, 0, max, ctx);
            if m.has_second_drl(mode, header) {
                let same = refs[0] == refs[1] && mode == NEAR_NEARMV;
                let start = if same { m.drl[0] + 1 } else { 0 };
                m.drl[1] = self.read_drl(&m, start, max, ctx);
            }
        }
        m.mv_precision = header.mv_precision;
        m.most_probable_precision = true;
        if !m.use_amvd && header.per_block_mv_precision && has_newmv(mode) {
            let ctx = near.same_row.iter().filter(|n| n.inter.most_probable_precision).count();
            m.most_probable_precision =
                self.sym.flag(&mut self.cdf.use_most_probable_precision[ctx]);
            if !m.most_probable_precision {
                let lower = |n: &Near| n.inter.mv_precision < header.mv_precision;
                let ctx = usize::from(near.same_row.iter().any(lower));
                let kind = usize::from(header.mv_precision - MV_PRECISION_HALF_PEL);
                let index = self.sym.symbol(&mut self.cdf.pb_mv_precision[ctx][kind]) as u8;
                let adjusted = (header.mv_precision - 2).max(MV_PRECISION_ONE_PEL) - index;
                m.mv_precision = if adjusted <= 2 { adjusted.saturating_sub(1) } else { adjusted };
            }
        }
        self.read_mvds(mode, &mut m, header, compound)?;
        if m.motion_mode == motion_mode::DELTAWARP {
            self.read_warp_delta(size, mode, &mut m);
        }
        if mode == WARPMV && w4 <= 16 && h4 <= 16 {
            let ctx = usize::from(SIZE_GROUP[size.index()]);
            if self.sym.flag(&mut self.cdf.warp_inter_intra[ctx]) {
                self.read_interintra(size, &mut m);
            }
        }

        // read_refinemv()
        let switchable = !(mode == NEAR_NEARMV
            || mode == JOINT_NEWMV
                && m.use_optflow
                && header.opfl_refine == OpflRefine::Switchable);
        if seq.enable_refinemv
            && unscaled
            && w4.max(h4) >= 4
            && large
            && !m.skip_mode
            && mode != GLOBAL_GLOBALMV
            && m.motion_mode == motion_mode::SIMPLE
            && !(header.opfl_refine == OpflRefine::Switchable && has_newmv(mode) && !m.use_optflow)
            && distance(refs[0]) != 0
            && distance(refs[0]) == -distance(refs[1])
        {
            let ctx = 1 + usize::from(mode - NEAR_NEARMV) + 6 * usize::from(m.use_optflow)
                - usize::from(m.use_optflow && mode > GLOBAL_GLOBALMV);
            m.use_refinemv = !switchable || self.sym.flag(&mut self.cdf.use_refinemv[ctx]);
        }
        let refinemv = m.use_refinemv && switchable;
        let against_refinemv =
            self.read_compound_type(size, mode, &mut m, header, compound, refinemv, near);
        let average = m.compound_type == CompoundType::Average;
        if seq.enable_cwp
            && compound
            && !m.skip_mode
            && !m.use_refinemv
            && average
            && m.motion_mode == motion_mode::SIMPLE
            && !m.use_optflow
            && (mode == NEAR_NEARMV || mode == JOINT_NEWMV && m.jmvd_scale_mode == 0)
        {
            let mut index = 0;
            while index < 4 && self.sym.flag(&mut self.cdf.cwp_idx[index]) {
                index += 1;
            }
            m.cwp = [[8, 12, 4, 10, 6], [8, 12, 4, 20, -4]][usize::from(same_side)][index];
        }
        if compound
            && header.opfl_refine == OpflRefine::All
            && average
            && mode != GLOBAL_GLOBALMV
            && !m.skip_mode
            && m.cwp == InterBlock::CWP_EQUAL
            && opfl_allowed
            && large
        {
            m.use_optflow = true;
        }
        m.interp_filter =
            if m.skip_mode || m.use_optflow || m.use_refinemv || against_refinemv || refs[0] == TIP
            {
                interp_filter::SHARP
            } else if header.interpolation_filter != interp_filter::SWITCHABLE {
                header.interpolation_filter
            } else if m.motion_mode >= motion_mode::LOCALWARP
                || large && matches!(mode, GLOBALMV | GLOBAL_GLOBALMV)
            {
                interp_filter::EIGHTTAP
            } else {
                let of = |i: usize| {
                    let n = near.same_row.get(i).filter(|n| n.inter.ref_frame.contains(&refs[0]));
                    n.map_or(3, |n| usize::from(n.inter.interp_filter))
                };
                let ctx = match (of(0), of(1)) {
                    (left, above) if left == above => left,
                    (3, above) => above,
                    (left, 3) => left,
                    _ => 3,
                };
                self.sym.symbol(&mut self.cdf.interp_filter[ctx + 4 * usize::from(compound)]) as u8
            };
        b.inter = m;
        Ok(())
    }

    /// read_ref_frames()
    fn read_ref_frames(
        &mut self,
        b: &mut Block,
        header: &InterHeader,
        near: &NearBlocks,
    ) -> Result<()> {
        if b.inter.skip_mode {
            b.inter.ref_frame = skip_mode_frames(header, near)?;
            return Ok(());
        }
        let size = b.size;
        if header.tip.mode != TipFrameMode::Disabled
            && size.w4().min(size.h4()) >= 2
            && size == self.chroma_size
        {
            let ctx = near.all.iter().filter(|n| n.inter.ref_frame[0] == TIP).count();
            if self.sym.flag(&mut self.cdf.tip_mode[ctx]) {
                b.inter.ref_frame = [TIP, NONE];
                return Ok(());
            }
        }
        if self.segment_feature(b, 1) || self.segment_feature(b, 2) {
            b.inter.ref_frame = [header.skip_seg_frame as i8, NONE];
            return Ok(());
        }
        let mut compound = false;
        if header.reference_select && Self::compound_allowed(size) {
            let ctx = comp_mode_context(header, &near.all);
            compound = self.sym.flag(&mut self.cdf.comp_mode[ctx]);
        }
        let num_refs = header.num_refs();
        // count_refs() of a reference, compared to that of all later ones.
        let mut counts = [0u8; 8];
        for n in &near.all {
            for frame in n.inter.ref_frame {
                if (0..num_refs as i8).contains(&frame) {
                    counts[frame as usize] += 1;
                }
            }
        }
        let context = |frame: usize| {
            let later: u8 = counts[frame + 1..num_refs].iter().sum();
            match counts[frame].cmp(&later) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            }
        };
        let last = num_refs - 1;
        if !compound {
            let found = (0..last).find(|&frame| {
                let ctx = context(frame);
                self.sym.flag(&mut self.cdf.single_ref[ctx][frame])
            });
            b.inter.ref_frame = [found.unwrap_or(last) as i8, NONE];
            return Ok(());
        }
        // read_compound_ref()
        let same_refs = usize::from(header.num_same_ref_compound);
        let mut frames = [last; 2];
        let (mut found, mut frame) = (0, 0);
        while frame < last && found < 2 {
            let ctx = context(frame);
            let used = if found == 0 {
                frame == 2
                    || frame + 1 >= same_refs && frame + 1 == last
                    || self.sym.flag(&mut self.cdf.comp_ref0[ctx][frame])
            } else {
                let past = |frame: usize| header.frame_distance[frame] >= 0;
                let kind = usize::from(past(frames[0]) != past(frame));
                self.sym.flag(&mut self.cdf.comp_ref1[ctx][kind][frame])
            };
            if used {
                frames[found] = frame;
                found += 1;
            }
            if !used || frame >= same_refs {
                frame += 1;
            }
        }
        b.inter.ref_frame = frames.map(|frame| frame as i8);
        Ok(())
    }

    /// find_mode_ctx()
    fn find_mode_context(&self, b: &Block, header: &InterHeader, compound: bool) -> ModeContext {
        let (r, c) = (b.mi_row as isize, b.mi_col as isize);
        let (h4, w4) = (b.size.h4() as isize, b.size.w4() as isize);
        let refs = b.inter.ref_frame;
        let border = usize::from(b.mi_row).is_multiple_of(self.sb4);
        let mut cx = ModeContext::default();
        let mut warp = |delta_row: isize, mut delta_col: isize| {
            if delta_row < 0 && border {
                delta_col -= c & 1;
            }
            let near = self.neighbor(r + delta_row, c + delta_col).filter(|n| n.is_inter);
            let Some(near) = near else { return };
            if near.inter.ref_frame.contains(&refs[0]) {
                cx.warp_found[0] = true;
                cx.warp_count += usize::from(near.inter.motion_mode >= motion_mode::LOCALWARP);
            }
            if near.inter.ref_frame.contains(&refs[1]) {
                cx.warp_found[1] = true;
            }
        };
        warp(h4 - 1, -1);
        warp(-1, if border { (w4 - 2).max(0) } else { w4 - 1 });
        warp(0, -1);
        if w4 >= if border { 4 } else { 2 } {
            warp(-1, 0);
        }

        let mut new_mvs = 0;
        let mut point = |delta_row: isize, delta_col: isize| {
            let near = self.neighbor(r + delta_row, c + delta_col).filter(|n| n.is_inter);
            let Some(near) = near else { return false };
            let frames = near.inter.ref_frame;
            if compound {
                let tip = frames[0] == TIP && refs.map(|r| Some(r as u8)) == header.closest;
                let found = tip || frames == refs;
                new_mvs += usize::from(found && has_newmv(near.y_mode));
                return found;
            }
            let Some(list) = frames.iter().position(|&f| f == refs[0]) else { return false };
            new_mvs += usize::from(has_newmv_for_list(near.y_mode, list));
            true
        };
        let left = point(h4 - 1, -1) | point(0, -1);
        let above = point(-1, w4 - 1) | point(-1, 0);
        cx.new_mv = usize::from(left) + usize::from(above) + if new_mvs > 0 { 2 } else { 0 };
        cx
    }

    /// use_amvd, if allow_amvd_mode()
    fn read_use_amvd(&mut self, mode: u8, m: &InterBlock, near: &NearBlocks) -> bool {
        let optflow = usize::from(m.use_optflow);
        let index = match mode {
            NEAR_NEWMV => 2 * optflow,
            NEW_NEARMV => 1 + 2 * optflow,
            NEWMV => 4,
            JOINT_NEWMV => 5 + optflow,
            NEW_NEWMV => 7 + optflow,
            _ => return false,
        };
        let same = |n: &&Near| n.inter.ref_frame[0] == m.ref_frame[0] && n.inter.use_amvd;
        let ctx = near.all.iter().filter(same).count();
        self.seq.enable_adaptive_mvd && self.sym.flag(&mut self.cdf.use_amvd[index][ctx])
    }

    /// read_motion_mode()
    fn read_motion_mode(
        &mut self,
        b: &Block,
        m: &mut InterBlock,
        header: &InterHeader,
        cx: &ModeContext,
        compound: bool,
        near: &NearBlocks,
    ) {
        let mode = b.y_mode;
        let enabled = |mode: u8| header.motion_modes >> mode & 1 != 0;
        let warps = near.same_row.iter().filter(|n| n.inter.motion_mode >= motion_mode::LOCALWARP);
        let warps = warps.count();
        let local = near.same_row.iter().filter(|n| n.inter.motion_mode == motion_mode::LOCALWARP);
        let local_ctx = local.count() + usize::from(warps > 0);
        if mode == WARPMV {
            m.motion_mode = motion_mode::DELTAWARP;
            return;
        }
        if mode == WARP_NEWMV {
            m.motion_mode = if cx.warp_found[0]
                && enabled(motion_mode::EXTENDWARP)
                && self.sym.flag(&mut self.cdf.use_extend_warp[warps])
            {
                motion_mode::EXTENDWARP
            } else if cx.warp_found[0]
                && enabled(motion_mode::LOCALWARP)
                && self.sym.flag(&mut self.cdf.use_local_warp[local_ctx])
            {
                motion_mode::LOCALWARP
            } else {
                motion_mode::DELTAWARP
            };
            return;
        }
        if m.skip_mode
            || m.bawp.is_some()
            || m.ref_frame[0] == TIP
            || self.segment_feature(b, 1)
            || self.segment_feature(b, 2)
            || compound && Self::is_thin(b.size)
        {
            return;
        }
        let small = b.size.w4() <= 16 && b.size.h4() <= 16;
        if !compound && b.size >= BlockSize::B8X8 && small && enabled(motion_mode::INTERINTRA) {
            let ctx = usize::from(SIZE_GROUP[b.size.index()]);
            if self.sym.flag(&mut self.cdf.inter_intra[ctx]) {
                m.motion_mode = motion_mode::INTERINTRA;
                return self.read_interintra(b.size, m);
            }
        }
        if m.ref_frame[0] != m.ref_frame[1]
            && b.size.w4().min(b.size.h4()) >= 2
            && !header.force_integer_mv
            && mode == NEW_NEWMV
            && !m.use_optflow
            && header.opfl_refine != OpflRefine::All
            && cx.warp_found == [true; 2]
            && enabled(motion_mode::LOCALWARP)
            && self.sym.flag(&mut self.cdf.use_local_warp[local_ctx])
        {
            m.motion_mode = motion_mode::LOCALWARP;
        }
    }

    /// The part of read_interintra_mode() after inter_intra.
    fn read_interintra(&mut self, size: BlockSize, m: &mut InterBlock) {
        let ctx = usize::from(SIZE_GROUP[size.index()]);
        m.interintra_mode = Some(self.sym.symbol(&mut self.cdf.inter_intra_mode[ctx]) as u8);
        m.ref_frame[1] = INTRA;
        m.compound_type = CompoundType::Intra;
        if has_wedges(size) && self.sym.flag(&mut self.cdf.wedge_inter_intra) {
            m.compound_type = CompoundType::Wedge { index: self.read_wedge(), sign: false };
        }
    }

    /// read_wedge_mode()
    fn read_wedge(&mut self) -> u8 {
        let quad = self.sym.symbol(&mut self.cdf.wedge_quad);
        let angle = quad * 5 + self.sym.symbol(&mut self.cdf.wedge_angle[quad]);
        // These angles have no wedge through the center.
        let index = if angle >= 10 || angle == 0 || angle == 5 {
            let distance = self.sym.symbol(&mut self.cdf.wedge_dist2);
            match angle {
                0 => distance,
                5 => 19 + distance,
                _ => 38 + 3 * (angle - 10) + distance,
            }
        } else {
            let distance = self.sym.symbol(&mut self.cdf.wedge_dist1);
            4 * angle - usize::from(angle < 5) - usize::from(angle > 5) * 2 + distance
        };
        index as u8
    }

    /// read_compound_type(). Returns DecidedAgainstRefinemv.
    #[allow(clippy::too_many_arguments)]
    fn read_compound_type(
        &mut self,
        size: BlockSize,
        mode: u8,
        m: &mut InterBlock,
        header: &InterHeader,
        compound: bool,
        switchable_refinemv: bool,
        near: &NearBlocks,
    ) -> bool {
        if m.skip_mode
            || m.use_optflow
            || mode == JOINT_NEWMV && m.use_amvd
            || switchable_refinemv
            || !compound
        {
            return false;
        }
        if !self.seq.enable_masked_compound || Self::is_thin(size) {
            return false;
        }
        let of = |i: usize| match near.all.get(i) {
            Some(n) if !n.single() => usize::from(n.inter.masked_compound()),
            Some(n) if header.furthest_future.map(|f| f as i8) == Some(n.inter.ref_frame[0]) => 2,
            _ => 0,
        };
        let ctxs = [of(0), of(1)];
        let distances = m.ref_frame.map(|r| header.frame_distance[r as usize].abs());
        let ctx = ctxs[0]
            + ctxs[1]
            + usize::from(ctxs.iter().all(|&c| c > 0))
            + 6 * usize::from(distances[0] == distances[1]);
        if !self.sym.flag(&mut self.cdf.comp_group_idx[ctx]) {
            return false;
        }
        let against = m.use_refinemv;
        m.use_refinemv = false;
        m.compound_type = if !has_wedges(size) || self.sym.flag(&mut self.cdf.compound_type) {
            CompoundType::DiffWeighted { inverse: self.sym.bit() }
        } else {
            let index = self.read_wedge();
            CompoundType::Wedge { index, sign: self.sym.bit() }
        };
        against
    }

    fn read_drl(&mut self, m: &InterBlock, start: u8, max: u8, new_mv: usize) -> u8 {
        for index in start..max {
            let i = usize::from(index.min(2));
            let cdf = if m.ref_frame[0] == TIP {
                &mut self.cdf.tip_drl_mode[i]
            } else if m.skip_mode {
                &mut self.cdf.skip_drl_mode[i]
            } else {
                &mut self.cdf.drl_mode[i][new_mv]
            };
            if !self.sym.flag(cdf) {
                return index;
            }
        }
        max
    }

    /// The part of assign_mv() that reads differences.
    fn read_mvds(
        &mut self,
        mode: u8,
        m: &mut InterBlock,
        header: &InterHeader,
        compound: bool,
    ) -> Result<()> {
        let read = [0, 1].map(|list| {
            (list == 0 || compound)
                && match mode {
                    JOINT_NEWMV => list == usize::from(m.joint_base_list(header)),
                    WARPMV => m.warpmv_with_mvd,
                    WARP_NEWMV => true,
                    _ => has_newmv_for_list(mode, list),
                }
        });
        for list in 0..2 {
            if read[list] {
                m.mvd[list] = self.read_mv(m.mv_precision, m.use_amvd)?;
            }
        }
        let shift = MV_PRECISION_EIGHTH_PEL - m.mv_precision;
        let non_zero = m.mvd.iter().flatten().filter(|&&d| d != 0).count();
        let sum: i32 = m.mvd.iter().flatten().map(|d| d >> shift).sum();
        let sign_derived = self.seq.enable_mvd_sign_derive
            && m.motion_mode == motion_mode::SIMPLE
            && !m.use_amvd
            && !m.skip_mode
            && !self.h.allow_screen_content_tools
            && header.mv_precision <= MV_PRECISION_QUARTER_PEL
            && m.mv_precision < MV_PRECISION_QUARTER_PEL
            && !has_nearmv(mode)
            && (!compound || m.drl[0] == 0)
            && non_zero >= if mode == NEW_NEWMV { 4 } else { 1 };
        let mut left = non_zero;
        for value in m.mvd.iter_mut().flatten().filter(|d| **d != 0) {
            left -= 1;
            let negative = if sign_derived && left == 0 { sum & 1 != 0 } else { self.sym.bit() };
            if negative {
                *value = -*value;
            }
        }
        Ok(())
    }

    /// read_mv(), in units of 1/8 sample.
    fn read_mv(&mut self, precision: u8, adaptive: bool) -> Result<[i32; 2]> {
        let (sym, cdf) = (&mut self.sym, &mut *self.cdf);
        if adaptive {
            let joint = sym.symbol(&mut cdf.mv_joint_adaptive);
            let mut mv = [0; 2];
            for (i, value) in mv.iter_mut().enumerate() {
                // The first component is non-zero for 2 and 3, the other for 1 and 3.
                if joint == 3 || joint == 2 - i {
                    *value = AMVD_INDEX_TO_MVD[sym.symbol(&mut cdf.amvd_indices[i])];
                }
            }
            return Ok(mv);
        }
        let high = sym.flag(&mut cdf.joint_shell_set);
        let mut class = match (precision, high) {
            (0, false) => sym.symbol(&mut cdf.joint_shell0_class0),
            (0, true) => sym.symbol(&mut cdf.joint_shell0_class1),
            (1, false) => sym.symbol(&mut cdf.joint_shell1_class0),
            (1, true) => sym.symbol(&mut cdf.joint_shell1_class1),
            (3, false) => sym.symbol(&mut cdf.joint_shell3_class0),
            (3, true) => sym.symbol(&mut cdf.joint_shell3_class1),
            (4, false) => sym.symbol(&mut cdf.joint_shell4_class0),
            (4, true) => sym.symbol(&mut cdf.joint_shell4_class1),
            (5, false) => sym.symbol(&mut cdf.joint_shell5_class0),
            (5, true) => sym.symbol(&mut cdf.joint_shell5_class1),
            (6, false) => sym.symbol(&mut cdf.joint_shell6_class0),
            (6, true) => sym.symbol(&mut cdf.joint_shell6_class1),
            _ => return Err(Error::Invalid("MV precision")),
        };
        if high {
            let last = precision == MV_PRECISION_EIGHTH_PEL && class == 7;
            class += (11 + usize::from(precision)) >> 1;
            if last {
                class += usize::from(sym.flag(&mut cdf.joint_shell_last_two_classes));
            }
        }
        let mut offset = 0;
        match class {
            0 | 1 => offset = usize::from(sym.flag(&mut cdf.shell_offset_low_class[class])),
            2 => {
                if sym.flag(&mut cdf.shell_offset_class2) {
                    offset = 1;
                    while offset < 3 && sym.bit() {
                        offset += 1;
                    }
                }
            }
            _ => {
                for i in 0..class {
                    offset |= usize::from(sym.flag(&mut cdf.shell_offset_other_class[i])) << i;
                }
            }
        }
        let index = if class == 0 { offset } else { (1 << class) + offset };
        if index == 0 {
            return Ok([0; 2]);
        }
        let max_pair = index >> 1;
        let mut pair = 0;
        while pair < max_pair.min(2) && sym.flag(&mut cdf.col_mv_greater[pair]) {
            pair += 1;
        }
        if max_pair > 2 && pair == 2 {
            pair += sym.ns(max_pair as u32 - 1) as usize;
        }
        let col = if pair == max_pair && index & 1 == 0 {
            max_pair
        } else if sym.flag(&mut cdf.col_mv_index[class.min(3)]) {
            index - pair
        } else {
            pair
        };
        let shift = MV_PRECISION_EIGHTH_PEL - precision;
        Ok([((index - col) << shift) as i32, (col << shift) as i32])
    }

    /// The symbols of read_warp_delta()
    fn read_warp_delta(&mut self, size: BlockSize, mode: u8, m: &mut InterBlock) {
        let six = self.seq.enable_six_param_warp_delta && m.warp_idx == 1;
        if mode != WARP_NEWMV || !(six || m.warp_idx == 0) {
            return;
        }
        let (sym, cdf) = (&mut self.sym, &mut *self.cdf);
        let precise = sym.flag(&mut cdf.warp_precision[size.index()]);
        let mut delta = [0; 4];
        for i in 0..if six { 4 } else { 2 } {
            let kind = usize::from(i == 1 || i == 2);
            let mut value = sym.symbol(&mut cdf.warp_delta_param_low[kind]) as i32;
            if precise && value == 7 {
                value += sym.symbol(&mut cdf.warp_delta_param_high[kind]) as i32;
            }
            if value != 0 && sym.flag(&mut cdf.warp_delta_param_sign) {
                value = -value;
            }
            delta[i] = value << (11 - u32::from(precise));
        }
        m.warp_delta = Some(delta);
    }
}

/// Whether Wedge_Bits is not zero.
fn has_wedges(size: BlockSize) -> bool {
    let (w, h) = (size.width(), size.height());
    w.min(h) >= 8 && w.max(h) <= 64
}

/// skip_mode_frames()
fn skip_mode_frames(header: &InterHeader, near: &NearBlocks) -> Result<[i8; 2]> {
    for n in &near.all {
        let frames = n.inter.ref_frame;
        if frames[0] == TIP {
            let [Some(a), Some(b)] = header.closest else {
                return Err(Error::Invalid("TIP references"));
            };
            return Ok([a.min(b) as i8, a.max(b) as i8]);
        }
        if is_reference(frames[0]) {
            if is_reference(frames[1]) {
                return Ok(frames);
            }
            break;
        }
    }
    let frames = header.skip_mode.ok_or(Error::Invalid("skip_mode"))?;
    Ok(frames.map(|frame| frame as i8))
}

/// The context of comp_mode.
fn comp_mode_context(header: &InterHeader, near: &[Near]) -> usize {
    // check_backward()
    let backward = |n: &Near| {
        let frame = n.inter.ref_frame[0];
        frame == TIP || is_reference(frame) && header.frame_distance[frame as usize] < 0
    };
    match near {
        [a, b] => match (a.single(), b.single()) {
            (true, true) => usize::from(backward(a) != backward(b)),
            (true, false) => 2 + usize::from(backward(a) || !a.is_inter),
            (false, true) => 2 + usize::from(backward(b) || !b.is_inter),
            (false, false) => 4,
        },
        [a] if a.single() => usize::from(backward(a)),
        [_] => 3,
        _ => 1,
    }
}

impl TileParser<'_> {
    pub(super) fn is_inter_frame(&self) -> bool {
        self.h.frame_type == FrameType::Inter
    }
}
