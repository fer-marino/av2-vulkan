//! Blocks, and the mode information of intra blocks, sections 5.20.4, 5.20.5 and 5.20.8.
use super::{inter::MV_PRECISION_ONE_PEL, *};
use crate::inter_header::interp_filter;
use crate::tables::lookup::*;

const FSC_BSIZE_GROUPS: [u8; BlockSize::COUNT] =
    [0, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 3, 3, 4, 4, 6, 6, 4, 4, 6, 6];

/// Values of IntraJointMode from here on are directional: angle * 7 + delta.
const NON_DIRECTIONAL_MODES: u8 = 5;
const DIRECTIONAL_MODES: i32 = 56;
const REORDERED_Y_MODE: [u8; 13] = [
    mode::DC,
    mode::SMOOTH,
    mode::SMOOTH_V,
    mode::SMOOTH_H,
    mode::PAETH,
    mode::D45,
    mode::D67,
    mode::V,
    mode::D113,
    mode::D135,
    mode::D157,
    mode::H,
    mode::D203,
];
const DEFAULT_MODE_LIST_Y: [u8; 56] = [
    17, 45, 3, 10, 24, 31, 38, 52, 15, 19, 43, 47, 1, 5, 8, 12, 22, 26, 29, 33, 36, 40, 50, 54, 16,
    18, 44, 46, 2, 4, 9, 11, 23, 25, 30, 32, 37, 39, 51, 53, 14, 20, 42, 48, 0, 6, 7, 13, 21, 27,
    28, 34, 35, 41, 49, 55,
];
const DEFAULT_MODE_LIST_UV: [u8; 13] = [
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

/// Up to two decoded neighbors in the same superblock row (NPos).
#[derive(Default)]
struct Neighbors {
    fsc: usize,
    mrl: usize,
    mrl_sec: usize,
    dip: usize,
}

impl TileParser<'_> {
    pub(super) fn decode_block(
        &mut self,
        r: usize,
        c: usize,
        size: BlockSize,
        has_chroma: bool,
    ) -> Result<()> {
        let has_luma = self.tree != Tree::Chroma;
        let mut b = Block {
            mi_row: r as u16,
            mi_col: c as u16,
            size,
            has_luma,
            has_chroma,
            chroma_mi_row: self.chroma_row as u16,
            chroma_mi_col: self.chroma_col as u16,
            chroma_mi_size: self.chroma_size,
            segment_id: 0,
            lossless: false,
            q_index: 0,
            y_mode: mode::DC,
            angle_delta_y: 0,
            joint_mode: 0,
            use_dpcm_y: false,
            uv_mode: mode::DC,
            angle_delta_uv: 0,
            use_dpcm_uv: false,
            cfl: Cfl::Derived,
            fsc_mode: false,
            mrl_index: 0,
            mrl_sec_index: false,
            dip: None,
            palette: Palette::default(),
            is_inter: false,
            skip: false,
            inter: InterBlock::intra(self.h.inter.as_ref().map_or(3, |i| i.mv_precision)),
            first_tx: 0,
        };
        if !self.superblock_active {
            self.copied_mode_info(&mut b);
        } else if self.is_inter_frame() {
            self.inter_frame_mode_info(&mut b)?;
        } else {
            self.intra_frame_mode_info(&mut b)?;
        }
        if b.palette.size > 0 {
            self.palette_tokens(&mut b)?;
        }
        if has_luma {
            self.read_block_tx_size(&b);
        }
        if b.skip {
            self.reset_block_context(&b);
        }

        let index = to_index(self.out.blocks.len())?;
        if has_luma {
            self.out.block_map[0].fill((r, c), (size.h4(), size.w4()), index);
            set_sizes(&mut self.above_sizes[0], c, size.w4(), size);
            set_sizes(&mut self.left_sizes[0], r, size.h4(), size);
        }
        if has_chroma {
            let (r, c, size) = (self.chroma_row, self.chroma_col, self.chroma_size);
            self.out.block_map[1].fill((r, c), (size.h4(), size.w4()), index);
            set_sizes(&mut self.above_sizes[1], c, size.w4(), size);
            set_sizes(&mut self.left_sizes[1], r, size.h4(), size);
        }
        if b.inter.interintra_mode.is_some() {
            let size = (size.width(), size.height());
            b.inter.intra_corners[0] = self.corners(0, (r, c), size);
            if has_chroma && self.planes > 1 {
                let (ss, size) = (self.ss, self.chroma_size);
                let at = (self.chroma_row >> ss.1, self.chroma_col >> ss.0);
                let size = (size.width() >> ss.0, size.height() >> ss.1);
                b.inter.intra_corners[1] = self.corners(1, at, size);
            }
        }
        b.first_tx = to_index(self.out.tx_blocks.len())?;
        self.out.blocks.push(b.clone());
        self.residual(&b, index)
    }

    fn reset_block_context(&mut self, b: &Block) {
        for plane in 0..if b.has_chroma { self.planes } else { 1 } {
            let (ss_x, ss_y) = self.subsampling(plane);
            let (row, col, size) = if plane > 0 {
                (self.chroma_row, self.chroma_col, self.chroma_size)
            } else {
                (b.mi_row.into(), b.mi_col.into(), b.size)
            };
            let clear = |edge: &mut EdgeContext, start: usize, end: usize| {
                let end = end.min(edge.level.len());
                edge.level[start..end].fill(0);
                edge.dc[start..end].fill(0);
            };
            clear(&mut self.above[plane], col >> ss_x, (col + size.w4()) >> ss_x);
            clear(&mut self.left[plane], row >> ss_y, (row + size.h4()) >> ss_y);
        }
    }

    /// bru_mode_info(): the block is a copy of the same place in a reference.
    fn copied_mode_info(&mut self, b: &mut Block) {
        let (r, c) = (usize::from(b.mi_row), usize::from(b.mi_col));
        let reference = self.h.inter.as_ref().and_then(|inter| inter.copied_ref);
        self.current_q_index = self.h.quant.base_q_idx;
        b.q_index = self.current_q_index as u16;
        b.lossless = self.h.lossless[0];
        b.skip = true;
        b.is_inter = true;
        b.y_mode = inter_mode::NEWMV;
        b.inter = InterBlock {
            ref_frame: [reference.unwrap_or(0) as i8, ref_frame::NONE],
            interp_filter: interp_filter::SHARP,
            ..InterBlock::intra(MV_PRECISION_ONE_PEL)
        };
        self.read_gdf(r, c);
        self.read_ccso(r, c);
        self.left_seg_pred[r..][..b.size.h4()].fill(false);
        self.above_seg_pred[c..][..b.size.w4()].fill(false);
    }

    /// intra_frame_mode_info()
    fn intra_frame_mode_info(&mut self, b: &mut Block) -> Result<()> {
        let (r, c) = (usize::from(b.mi_row), usize::from(b.mi_col));
        if !b.has_luma {
            b.segment_id = self.luma_block(r, c).segment_id;
        } else if self.h.segmentation.is_some() && self.segment_id_pre_skip() {
            b.segment_id = self.read_segment_id(r, c, false)?;
        }
        let near = match self.h.intrabc {
            Some(_) => self.near_blocks(b),
            None => Default::default(),
        };
        self.read_use_intrabc(b, &near);
        if b.is_inter {
            b.skip = self.read_skip(b, &near);
        }
        if b.has_luma && self.h.segmentation.is_some() && !self.segment_id_pre_skip() {
            b.segment_id = self.read_segment_id(r, c, false)?;
        }
        b.lossless = self.h.lossless[usize::from(b.segment_id)];
        if b.has_luma {
            self.read_filters_and_delta_q(b);
        }
        self.read_deltas = false;
        b.q_index = self.current_q_index as u16;
        if b.is_inter {
            self.intrabc_info(b, &near)
        } else {
            self.intra_block_mode_info(b)
        }
    }

    /// read_gdf(), read_cdef(), read_ccso() and read_delta_qindex()
    pub(super) fn read_filters_and_delta_q(&mut self, b: &Block) {
        let (r, c, size) = (usize::from(b.mi_row), usize::from(b.mi_col), b.size);
        self.read_gdf(r, c);
        if !b.skip || self.h.cdef.as_ref().is_some_and(|cdef| cdef.on_skip_txfm) {
            self.read_cdef(r, c, size);
        }
        self.read_ccso(r, c);
        if !(b.skip && size.w4() == self.sb4 && size.h4() == self.sb4) {
            self.read_delta_qindex();
        }
    }

    /// intra_block_mode_info()
    pub(super) fn intra_block_mode_info(&mut self, b: &mut Block) -> Result<()> {
        let (r, c, size) = (usize::from(b.mi_row), usize::from(b.mi_col), b.size);
        let small = size.width() <= 64 && size.height() <= 64;
        let mut near = self.neighbors(r, c, size);
        if self.is_inter_frame() && !self.intra_region {
            near.fsc = 3;
        }
        if b.has_luma {
            self.read_y_mode(b, &near)?;
        } else {
            let luma = self.luma_block(r, c);
            b.y_mode = luma.y_mode;
            b.angle_delta_y = luma.angle_delta_y;
        }
        if b.has_chroma {
            self.read_uv_mode(b)?;
        }
        if size >= BlockSize::B8X8
            && small
            && self.h.allow_screen_content_tools
            && b.has_luma
            && b.y_mode == mode::DC
            && self.sym.flag(&mut self.cdf.palette_y_mode)
        {
            self.read_palette(b);
        }
        if b.has_luma
            && self.seq.enable_dip
            && b.y_mode == mode::DC
            && b.palette.size == 0
            && size.width() > 4
            && size.height() > 4
            && size.width() * size.height() >= 128
            && self.sym.flag(&mut self.cdf.use_dip[near.dip])
        {
            b.dip = Some(Dip {
                transpose: self.sym.bit(),
                mode: self.sym.symbol(&mut self.cdf.dip_mode) as u8,
            });
        }
        Ok(())
    }

    /// add_neighbor() for the positions of this block, reduced to the contexts.
    fn neighbors(&self, r: usize, c: usize, size: BlockSize) -> Neighbors {
        let (r, c) = (r as isize, c as isize);
        let (h4, w4) = (size.h4() as isize, size.w4() as isize);
        let sb4 = self.sb4 as isize;
        let positions = [(r + h4 - 1, c - 1), (r - 1, c + w4 - 1), (r, c - 1), (r - 1, c)];
        let mut near = Neighbors::default();
        positions
            .into_iter()
            .filter(|&(row, _)| row.div_euclid(sb4) == r / sb4)
            .filter_map(|(row, col)| self.neighbor(row, col))
            .take(2)
            .for_each(|n| {
                near.fsc += usize::from(n.fsc_mode);
                near.mrl += usize::from(n.mrl_index > 0);
                near.mrl_sec += usize::from(n.mrl_index > 0 && n.mrl_sec_index);
                near.dip += usize::from(n.dip.is_some());
            });
        near
    }

    /// SegIdPreSkip
    pub(super) fn segment_id_pre_skip(&self) -> bool {
        self.h
            .segmentation
            .iter()
            .flat_map(|s| &s.features)
            .any(|f| f[1].is_some() || f[2].is_some())
    }

    pub(super) fn read_segment_id(&mut self, r: usize, c: usize, skip: bool) -> Result<u8> {
        let (row, col) = (r as isize, c as isize);
        let id = |row, col| self.neighbor(row, col).map(|b| i32::from(b.segment_id));
        let (up, left) = (id(row - 1, col), id(row, col - 1));
        let up_left = up.and(left).and_then(|_| id(row - 1, col - 1));
        let predicted = match (up, left) {
            (None, left) => left.unwrap_or(0),
            (Some(up), None) => up,
            (Some(up), Some(left)) => {
                if up_left == Some(up) {
                    up
                } else {
                    left
                }
            }
        };
        if skip && !self.h.lossless.contains(&true) {
            return Ok(predicted as u8);
        }
        let ctx = if up_left.is_none() {
            0
        } else if up_left == up && up_left == left {
            2
        } else {
            usize::from(up_left == up || up_left == left || up == left)
        };
        let ext = self.seq.enable_ext_seg && self.sym.flag(&mut self.cdf.seg_id_ext_flag[ctx]);
        let diff = if ext {
            8 + self.sym.symbol(&mut self.cdf.segment_id_ext[ctx])
        } else {
            self.sym.symbol(&mut self.cdf.segment_id[ctx])
        };
        // LastActiveSegId + 1
        let max = self
            .h
            .segmentation
            .iter()
            .flat_map(|s| s.features.iter().rposition(|f| f.iter().any(Option::is_some)))
            .next()
            .unwrap_or(0) as i32
            + 1;
        let id = neg_deinterleave(diff as i32, predicted, max);
        if !(0..max).contains(&id) {
            return Err(Error::Invalid("segment_id"));
        }
        Ok(id as u8)
    }

    pub(super) fn read_delta_qindex(&mut self) {
        let max_q = self.h.quant.max_q;
        if self.read_deltas {
            let mut delta = self.sym.symbol(&mut self.cdf.delta_q) as i32;
            if delta == 7 {
                let bits = self.sym.literal(3) + 1;
                delta = self.sym.literal(bits) as i32 + (1 << bits) + 5;
            }
            if delta != 0 {
                if self.sym.bit() {
                    delta = -delta;
                }
                self.current_q_index =
                    (self.current_q_index + (delta << self.h.delta_q_res)).clamp(1, max_q);
            }
        }
        if self.h.delta_q_present {
            self.current_q_index = self.current_q_index.clamp(1, max_q);
        }
    }

    /// get_joint_mode() of the left and the above neighbor.
    fn joint_modes(&self, b: &Block) -> [u8; 2] {
        let (r, c) = (b.mi_row as isize, b.mi_col as isize);
        [(r + b.size.h4() as isize - 1, c - 1), (r - 1, c + b.size.w4() as isize - 1)]
            .map(|(row, col)| self.neighbor(row, col).map_or(0, |n| n.joint_mode))
    }

    fn read_y_mode(&mut self, b: &mut Block, near: &Neighbors) -> Result<()> {
        let fsc_allowed =
            self.seq.enable_idtx_intra && b.size.width() <= 32 && b.size.height() <= 32;
        let fsc_group = usize::from(FSC_BSIZE_GROUPS[b.size.index()]);
        if b.lossless && self.sym.flag(&mut self.cdf.use_dpcm_y) {
            b.use_dpcm_y = true;
            (b.y_mode, b.joint_mode) = if self.sym.flag(&mut self.cdf.dpcm_mode_y) {
                (mode::H, 50)
            } else {
                (mode::V, 22)
            };
            b.fsc_mode = fsc_allowed && self.sym.flag(&mut self.cdf.fsc_mode[near.fsc][fsc_group]);
            return Ok(());
        }
        let joint = self.joint_modes(b);
        let set = self.sym.symbol(&mut self.cdf.y_mode_set);
        let index = if set == 0 {
            let ctx = joint.iter().filter(|&&m| m >= NON_DIRECTIONAL_MODES).count();
            let index = self.sym.symbol(&mut self.cdf.y_mode_index[ctx]);
            if index == 7 {
                index + self.sym.symbol(&mut self.cdf.y_mode_offset[ctx])
            } else {
                index
            }
        } else {
            13 + (set - 1) * 16 + self.sym.literal(4) as usize
        };
        b.joint_mode = intra_y_mode(index, b.size, joint)?;
        if let Some(directional) = b.joint_mode.checked_sub(NON_DIRECTIONAL_MODES) {
            b.y_mode = REORDERED_Y_MODE[usize::from(directional / 7 + NON_DIRECTIONAL_MODES)];
            b.angle_delta_y = (directional % 7) as i8 - 3;
        } else {
            b.y_mode = REORDERED_Y_MODE[usize::from(b.joint_mode)];
        }
        b.fsc_mode = fsc_allowed && self.sym.flag(&mut self.cdf.fsc_mode[near.fsc][fsc_group]);
        if self.seq.enable_mrls && mode::is_directional(b.y_mode) {
            b.mrl_index = self.sym.symbol(&mut self.cdf.mrl_index[near.mrl]) as u8;
            b.mrl_sec_index =
                b.mrl_index > 0 && self.sym.flag(&mut self.cdf.mrl_sec_index[near.mrl_sec]);
        }
        Ok(())
    }

    /// read_intra_uv_mode() and read_cfl_alphas()
    fn read_uv_mode(&mut self, b: &mut Block) -> Result<()> {
        if b.lossless && self.sym.flag(&mut self.cdf.use_dpcm_uv) {
            b.use_dpcm_uv = true;
            b.uv_mode = if self.sym.flag(&mut self.cdf.dpcm_mode_uv) { mode::H } else { mode::V };
            b.angle_delta_uv = if b.uv_mode == b.y_mode { b.angle_delta_y } else { 0 };
            return Ok(());
        }
        let size = self.chroma_size.subsampled(self.ss).ok_or(Error::Invalid("chroma size"))?;
        let (w, h) = (size.width(), size.height());
        let tree_allows = self.tree != Tree::Chroma || self.sdp.cfl_allowed;
        let fits = |max: usize| w <= max && h <= max;
        let cfl =
            self.seq.enable_cfl_intra && tree_allows && if b.lossless { fits(4) } else { fits(64) };
        let mhccp = self.seq.enable_mhccp
            && tree_allows
            && if b.lossless { fits(4) } else { !fits(4) && fits(32) };
        if cfl || mhccp {
            let (r, c) = (self.chroma_row as isize, self.chroma_col as isize);
            let ctx = [(r - 1, c), (r, c - 1)]
                .into_iter()
                .filter(|&(r, c)| {
                    self.is_inside(r, c) && {
                        let index = self.out.block_map[1].at(r as usize, c as usize);
                        self.out.blocks[index as usize].uv_mode == mode::UV_CFL
                    }
                })
                .count();
            if self.sym.flag(&mut self.cdf.is_cfl[ctx]) {
                b.uv_mode = mode::UV_CFL;
                b.cfl = self.read_cfl(b.size, mhccp);
                return Ok(());
            }
        }
        let directional = mode::is_directional(b.y_mode);
        let mut index =
            self.sym.symbol(&mut self.cdf.uv_mode_cfl_not_allowed[usize::from(directional)]);
        if index == 7 {
            index += self.sym.literal(3) as usize;
        }
        // get_intra_uv_mode_set(): a directional luma mode comes first.
        let first = directional.then_some(b.y_mode);
        let rest = DEFAULT_MODE_LIST_UV.into_iter().filter(|&m| Some(m) != first);
        b.uv_mode = first.into_iter().chain(rest).nth(index).ok_or(Error::Invalid("uv_mode"))?;
        b.angle_delta_uv = if b.uv_mode == b.y_mode { b.angle_delta_y } else { 0 };
        Ok(())
    }

    fn read_cfl(&mut self, size: BlockSize, mhccp_allowed: bool) -> Cfl {
        let multi =
            !self.seq.enable_cfl_intra || mhccp_allowed && self.sym.flag(&mut self.cdf.cfl_mhccp);
        if multi {
            let ctx = usize::from(SIZE_GROUP[size.index()]);
            return Cfl::Multi(self.sym.symbol(&mut self.cdf.cfl_mh_dir[ctx]) as u8);
        }
        if self.sym.flag(&mut self.cdf.cfl_index) {
            return Cfl::Derived;
        }
        // Signs: 0 zero, 1 negative, 2 positive.
        let signs = self.sym.symbol(&mut self.cdf.cfl_sign) + 1;
        let (u, v) = (signs / 3, signs % 3);
        let mut alpha = |sign: usize, other: usize| {
            if sign == 0 {
                return 0;
            }
            let ctx = (sign - 1) * 3 + other;
            let alpha = 1 + self.sym.symbol(&mut self.cdf.cfl_alpha[ctx]) as i8;
            if sign == 1 {
                -alpha
            } else {
                alpha
            }
        };
        let alpha_u = alpha(u, v);
        Cfl::Explicit(alpha_u, alpha(v, u))
    }

    /// The part of palette_mode_info() after has_palette_y.
    fn read_palette(&mut self, b: &mut Block) {
        let size = self.sym.symbol(&mut self.cdf.palette_y_size) + 2;
        let (r, c) = (b.mi_row as isize, b.mi_col as isize);
        let above = if r % 16 != 0 { self.neighbor(r - 1, c) } else { None };
        let palette = |b: Option<&Block>| b.map_or(Palette::default(), |b| b.palette);
        let (above, left) = (palette(above), palette(self.neighbor(r, c - 1)));
        let mut colors = [0; 8];
        let mut n = 0;
        for i in 0..8 {
            for p in [&above, &left] {
                if i < usize::from(p.size) && n < size && self.sym.bit() {
                    colors[n] = p.colors[i];
                    n += 1;
                }
            }
        }
        let depth = u32::from(self.seq.bit_depth);
        if n < size {
            colors[n] = self.sym.literal(depth) as u16;
            n += 1;
        }
        if n < size {
            let mut bits = depth - 3 + self.sym.literal(2);
            while n < size {
                let delta = self.sym.literal(bits) + 1;
                let color = (u32::from(colors[n - 1]) + delta).min((1 << depth) - 1);
                colors[n] = color as u16;
                bits = bits.min(crate::sequence::ceil_log2((1 << depth) - color - 1));
                n += 1;
            }
        }
        colors[..size].sort_unstable();
        b.palette = Palette { size: size as u8, colors, map: 0 };
    }

    fn palette_tokens(&mut self, b: &mut Block) -> Result<()> {
        let (w, h) = (b.size.width(), b.size.height());
        let visible_w = w.min((self.mi_cols - usize::from(b.mi_col)) * 4);
        let visible_h = h.min((self.mi_rows - usize::from(b.mi_row)) * 4);
        let by_column = w < 64 && h < 64 && self.sym.bit();
        // `map` is stored in reading order: lines of `len` samples.
        let (lines, len) = if by_column { (visible_w, visible_h) } else { (visible_h, visible_w) };
        let size = b.palette.size.into();
        let mut map = vec![0u8; lines * len];
        let mut previous = 3;
        for i in 0..lines {
            let identity = self.sym.symbol(&mut self.cdf.identity_row_y[previous]);
            if identity == 2 && i == 0 {
                return Err(Error::Invalid("identity_row_y"));
            }
            for j in 0..len {
                let at = i * len + j;
                map[at] = if identity == 2 {
                    map[at - len]
                } else if identity == 1 && j > 0 {
                    map[at - 1]
                } else if at == 0 {
                    self.sym.ns(size as u32) as u8
                } else {
                    // Neighbors in sample space: the left one is on the previous
                    // line if the palette is read by column.
                    let along = (j > 0).then(|| map[at - 1]);
                    let across = (i > 0).then(|| map[at - len]);
                    let corner = (i > 0 && j > 0).then(|| map[at - len - 1]);
                    let (left, above) = if by_column { (across, along) } else { (along, across) };
                    self.read_color(left, corner, above, size)?
                };
            }
            previous = identity;
        }
        b.palette.map = to_index(self.out.color_maps.len())?;
        for y in 0..h {
            for x in 0..w {
                let (x, y) = (x.min(visible_w - 1), y.min(visible_h - 1));
                let at = if by_column { x * len + y } else { y * len + x };
                self.out.color_maps.push(map[at]);
            }
        }
        Ok(())
    }

    /// palette_color_idx_y with get_palette_color_context()
    fn read_color(
        &mut self,
        left: Option<u8>,
        corner: Option<u8>,
        above: Option<u8>,
        n: usize,
    ) -> Result<u8> {
        let mut scores = [0u8; 8];
        for (color, weight) in [(left, 2), (corner, 1), (above, 2)] {
            if let Some(color) = color {
                scores[usize::from(color)] += weight;
            }
        }
        let mut order: [u8; 8] = std::array::from_fn(|i| i as u8);
        for i in 0..3 {
            let mut best = i;
            for j in i + 1..n {
                if scores[j] > scores[best]
                    || scores[j] > 0 && scores[j] == scores[best] && Some(j as u8) == left
                {
                    best = j;
                }
            }
            scores[i..=best].rotate_right(1);
            order[i..=best].rotate_right(1);
        }
        let hash: u8 = (0..3).map(|i| scores[i] * PALETTE_COLOR_HASH_MULTIPLIERS[i]).sum();
        let ctx = PALETTE_COLOR_CONTEXT[usize::from(hash)];
        let ctx = usize::try_from(ctx).map_err(|_| Error::Invalid("palette context"))?;
        let index = match n {
            2 => self.sym.symbol(&mut self.cdf.palette_size_2_y_color[ctx]),
            3 => self.sym.symbol(&mut self.cdf.palette_size_3_y_color[ctx]),
            4 => self.sym.symbol(&mut self.cdf.palette_size_4_y_color[ctx]),
            5 => self.sym.symbol(&mut self.cdf.palette_size_5_y_color[ctx]),
            6 => self.sym.symbol(&mut self.cdf.palette_size_6_y_color[ctx]),
            7 => self.sym.symbol(&mut self.cdf.palette_size_7_y_color[ctx]),
            _ => self.sym.symbol(&mut self.cdf.palette_size_8_y_color[ctx]),
        };
        Ok(order[index])
    }
}

/// Fills AboveMiSizes or LeftMiSizes, clipped to the padded frame.
fn set_sizes(sizes: &mut [BlockSize], start: usize, len: usize, size: BlockSize) {
    let end = (start + len).min(sizes.len());
    sizes[start..end].fill(size);
}

/// get_intra_y_mode_set(): modes near those of the neighbors come first.
fn intra_y_mode(index: usize, size: BlockSize, joint: [u8; 2]) -> Result<u8> {
    let Some(mut index) = index.checked_sub(NON_DIRECTIONAL_MODES.into()) else {
        return Ok(index as u8);
    };
    let mut selected = [false; DIRECTIONAL_MODES as usize];
    let mut pick = |mode: u8| {
        if std::mem::replace(&mut selected[usize::from(mode)], true) {
            return false;
        }
        index = index.wrapping_sub(1);
        index == usize::MAX
    };
    if size >= BlockSize::B8X8 {
        let near = joint.map(|m| m.checked_sub(NON_DIRECTIONAL_MODES));
        for mode in near.into_iter().flatten() {
            if pick(mode) {
                return Ok(mode + NON_DIRECTIONAL_MODES);
            }
        }
        if size.width() * size.height() > 64 {
            for distance in 1..=4 {
                // If both neighbors agree, the second pass finds nothing new.
                for mode in near.into_iter().flatten() {
                    for step in [-distance, distance] {
                        let mode = (i32::from(mode) + step).rem_euclid(DIRECTIONAL_MODES) as u8;
                        if pick(mode) {
                            return Ok(mode + NON_DIRECTIONAL_MODES);
                        }
                    }
                }
            }
        }
    }
    DEFAULT_MODE_LIST_Y
        .into_iter()
        .find(|&mode| pick(mode))
        .map(|mode| mode + NON_DIRECTIONAL_MODES)
        .ok_or(Error::Invalid("y_mode"))
}

fn neg_deinterleave(diff: i32, near: i32, max: i32) -> i32 {
    if near == 0 {
        return diff;
    }
    if near >= max - 1 {
        return max - diff - 1;
    }
    let low = 2 * near < max;
    if diff <= if low { 2 * near } else { 2 * (max - near - 1) } {
        if diff & 1 != 0 {
            near + ((diff + 1) >> 1)
        } else {
            near - (diff >> 1)
        }
    } else if low {
        diff
    } else {
        max - (diff + 1)
    }
}
