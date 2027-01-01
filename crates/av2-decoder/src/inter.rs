//! Prediction of inter blocks, sections 5.20.7.22 and 7.13.3.
pub mod copy;
pub mod plan;

use crate::Frame;
use av2_bitstream::{inter_mode::*, ref_frame::*, *};
use av2_dsp::inter::{self, BawpSite, Bounds, COMPOUND_BITS, FlowDelta, Position, Precision, Warp};
use av2_dsp::intra::{self, Directional, Prediction, Site, mode};
use av2_dsp::math::{round2, round2_signed};
use av2_dsp::plane::Plane;
use std::cell::RefCell;
use std::sync::Arc;

type Mvs = [Mv; 2];

/// The size of a part of a block that is predicted on its own, for the deblocking
/// filter, with the place of the part. The default is no part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct SubPu(u32);

impl SubPu {
    /// SubPuRowBase and SubPuColBase in 4x4 luma units, and the size in samples of the
    /// plane.
    pub fn new((row, col): (usize, usize), (w, h): (usize, usize)) -> Self {
        let position = (row as u32 & 0xff) << 8 | (col as u32 & 0xff) << 16;
        Self(w.ilog2() | h.ilog2() << 3 | position | 1 << 31)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn is_none(self) -> bool {
        self.0 == 0
    }

    /// log2 of the width and height.
    pub fn log2_dims(self) -> (u32, u32) {
        (self.0 & 7, self.0 >> 3 & 7)
    }

    /// The low bits of the position, which differ between parts that touch.
    pub fn position(self) -> u32 {
        self.0 >> 8 & 0xffff
    }
}

/// SubPuSize of luma and chroma for each 4x4 luma block, where it differs from the
/// size of the block. `None` if it does so nowhere.
pub type SubPus = Option<[Grid<SubPu>; 2]>;

/// Predicts the inter blocks of a frame.
pub(crate) struct InterPredictor<'a> {
    frame: &'a CodedFrame,
    header: &'a InterHeader,
    motion: &'a FrameMotion,
    refs: &'a [Option<Arc<Frame>>],
    ss: (u32, u32),
    bit_depth: u32,
    /// Refined motion vectors for each 8x8 block, for the motion field.
    pub refined: Grid<Mvs>,
    /// Size of the frame in units of 4x4 samples: rows, columns.
    pub size: (usize, usize),
    pub sub_pus: SubPus,
}

/// Part of a plane.
#[derive(Clone, Copy)]
struct Rect {
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// What a call of predict_inter() works on, with the results of its luma part that
/// chroma uses.
struct Unit {
    block: usize,
    /// refFrames
    refs: [i8; 2],
    compound: bool,
    tip: bool,
    build_tip: bool,
    /// useRefinemv
    refine: bool,
    /// LumaUseOptflowRefinement
    flow: bool,
    filter: u8,
    warps: [Option<WarpParams>; 2],
    weight: i32,
    /// BawpAlpha
    bawp_alpha: i32,
    compound_type: CompoundType,
    /// The weights change where only one reference is inside the frame.
    favor_inside: bool,
    /// Whether the search of refined motion vectors includes no offset.
    allow_center: bool,
    /// Size of the prediction unit in luma samples.
    size: (usize, usize),
    mask: Vec<u8>,
    /// RefineMvs and OpflMvs for each 4x4 block, and MvDeltas. Empty before the
    /// prediction starts.
    refine_mvs: Grid<Mvs>,
    flow_mvs: Grid<Mvs>,
    deltas: Grid<FlowDelta>,
}

impl Unit {
    fn new(block: usize, refs: [i8; 2], size: (usize, usize)) -> Self {
        Self {
            block,
            refs,
            compound: (0..TIP).contains(&refs[1]),
            tip: false,
            build_tip: false,
            refine: false,
            flow: false,
            filter: 0,
            warps: [None; 2],
            weight: InterBlock::CWP_EQUAL.into(),
            bawp_alpha: 0,
            compound_type: CompoundType::Average,
            favor_inside: false,
            allow_center: true,
            size,
            mask: Vec::new(),
            refine_mvs: Grid::default(),
            flow_mvs: Grid::default(),
            deltas: Grid::default(),
        }
    }

    fn start_prediction(&mut self) {
        if self.deltas.rows == 0 {
            // TIP blocks that are 4 samples wide or high use larger parts.
            let (rows, cols) = (self.size.1.max(8) / 4, self.size.0.max(8) / 4);
            self.refine_mvs = Grid::new(rows, cols, [[0; 2]; 2]);
            self.flow_mvs = self.refine_mvs.clone();
            self.deltas = Grid::new(rows, cols, [[0; 2]; 2]);
        }
    }
}

impl Unit {
    /// For the parts of a chroma block that several luma blocks share: only the motion
    /// vectors and filters of these blocks matter, not how they are refined, combined
    /// or warped.
    fn simplify(&mut self) {
        if !self.tip {
            (self.compound, self.refine, self.flow) = (false, false, false);
            self.warps = [None; 2];
        }
    }

    /// Whether chroma ignores the second reference.
    fn has_single_chroma(&self) -> bool {
        let (w, h) = self.size;
        !self.tip && (w == 4 && h >= 16 || h == 4 && w >= 16)
    }
}

/// Motion vectors for predict_subblock().
#[derive(Clone, Copy)]
enum Vectors {
    /// In units of 1/8 luma sample.
    Eighths(Mvs),
    /// In units of 1/16 luma sample.
    Sixteenths(Mvs),
}

impl<'a> InterPredictor<'a> {
    pub fn new(
        frame: &'a CodedFrame,
        header: &'a InterHeader,
        motion: &'a FrameMotion,
        refs: &'a [Option<Arc<Frame>>],
    ) -> Self {
        let (rows, cols) = (frame.header.mi_rows as usize, frame.header.mi_cols as usize);
        Self {
            frame,
            header,
            motion,
            refs,
            ss: frame.sequence.chroma_format.subsampling(),
            bit_depth: frame.sequence.bit_depth.into(),
            // Without references there is no prediction, only a plan for it.
            refined: match refs {
                [] => Grid::default(),
                _ => Grid::new(rows / 2, cols / 2, [[0; 2]; 2]),
            },
            size: (rows, cols),
            sub_pus: None,
        }
    }

    /// Whether the motion field alone predicts the frame.
    pub fn is_tip_output(&self) -> bool {
        self.header.tip.mode == TipFrameMode::AsOutput
    }

    fn subsampling(&self, plane: usize) -> (u32, u32) {
        if plane > 0 { self.ss } else { (0, 0) }
    }

    fn reference(&self, reference: i8, plane: usize) -> &'a Plane {
        let frame = self.refs[reference as usize].as_ref();
        &frame.expect("the caller checked the references").planes[plane]
    }

    fn position(&self, r: &Rect, reference: i8, mvs: Vectors, list: usize) -> Position {
        let ss = self.subsampling(r.plane);
        let moved = match mvs {
            Vectors::Eighths(mvs) => inter::displacement(mvs[list], ss),
            Vectors::Sixteenths(mvs) => inter::displacement_16th(mvs[list], ss),
        };
        Position::new((r.x, r.y), moved, self.header.scales[reference as usize])
    }

    /// The get ref area process, section 7.13.3.4.
    fn area(&self, r: &Rect, refs: [i8; 2], mvs: Mvs) -> [Bounds; 2] {
        [0, 1].map(|list| {
            let reference = refs[if (0..TIP).contains(&refs[list]) { list } else { 0 }];
            let position = self.position(r, reference, Vectors::Eighths(mvs), list);
            Bounds::of(self.reference(reference, r.plane)).around(&position, (r.w, r.h))
        })
    }

    /// Forgets parts of earlier blocks that reach into a block.
    pub fn start_block(&mut self, b: &Block) {
        let Some(sub_pus) = &mut self.sub_pus else { return };
        if b.has_luma {
            let at = (b.mi_row.into(), b.mi_col.into());
            sub_pus[0].fill(at, (b.size.h4(), b.size.w4()), SubPu::default());
        }
        if b.has_chroma {
            let at = (b.chroma_mi_row.into(), b.chroma_mi_col.into());
            sub_pus[1].fill(at, (b.chroma_mi_size.h4(), b.chroma_mi_size.w4()), SubPu::default());
        }
    }

    /// compute_prediction() for an inter block of an inter frame.
    pub fn predict_block(&mut self, planes: &mut [Plane], index: usize) {
        let b = &self.frame.parsed.blocks[index];
        let mut unit = self.unit(index);
        if b.has_luma {
            let (x, y) = (usize::from(b.mi_col) * 4, usize::from(b.mi_row) * 4);
            let area = Rect { plane: 0, x, y, w: b.size.width(), h: b.size.height() };
            self.predict_plane(planes, &mut unit, area);
            if stores_refined_mvs(self.frame, b) {
                self.store_refined(&unit, (b.mi_row.into(), b.mi_col.into()));
            }
        }
        if !b.has_chroma || planes.len() == 1 {
            return;
        }
        let ss = self.ss;
        let (row, col) = (usize::from(b.chroma_mi_row), usize::from(b.chroma_mi_col));
        let rect = |plane, row: usize, col: usize, size: BlockSize| Rect {
            plane,
            x: (col * 4) >> ss.0,
            y: (row * 4) >> ss.1,
            w: size.width() >> ss.0,
            h: size.height() >> ss.1,
        };
        for plane in 1..3 {
            if b.chroma_mi_size == b.size {
                self.predict_plane(planes, &mut unit, rect(plane, row, col, b.size));
                continue;
            }
            // Small luma blocks share a chroma block; each part has its own motion.
            for part in self.chroma_parts(row, col, b.chroma_mi_size) {
                let near = &self.frame.parsed.blocks[part];
                let mut unit = self.unit(part);
                unit.simplify();
                let r = rect(plane, near.mi_row.into(), near.mi_col.into(), near.size);
                self.predict_unit(planes, &mut unit, r);
            }
        }
    }

    /// The inter blocks that share the chroma block at a position in 4x4 units.
    fn chroma_parts(&self, row: usize, col: usize, size: BlockSize) -> Vec<usize> {
        let parsed = &self.frame.parsed;
        let map = &parsed.block_map[0];
        let mut parts = Vec::new();
        for r in row..(row + size.h4()).min(map.rows) {
            for c in col..(col + size.w4()).min(map.cols) {
                let near = &parsed.blocks[map.at(r, c) as usize];
                if near.is_inter
                    && near.inter.intrabc.is_none()
                    && (near.mi_row.into(), near.mi_col.into()) == (r, c)
                {
                    parts.push(map.at(r, c) as usize);
                }
            }
        }
        parts
    }

    /// The first part of section 7.13.3.1.
    fn unit(&self, index: usize) -> Unit {
        let b = &self.frame.parsed.blocks[index];
        let (m, seq, header) = (&b.inter, &self.frame.sequence, self.header);
        let size = (b.size.width(), b.size.height());
        let switchable = header.opfl_refine == OpflRefine::Switchable;
        if m.ref_frame[0] == TIP {
            let [past, future] = header.closest.map(|c| c.map_or(NONE, |c| c as i8));
            let equal = header.tip.weight == InterBlock::CWP_EQUAL.into();
            let refs = [past, if header.tip.weight == 16 { NONE } else { future }];
            let (refine, flow) = self.refinement(b);
            return Unit {
                tip: true,
                refine,
                flow,
                weight: header.tip.weight,
                favor_inside: seq.enable_imp_msk_bld && equal && !self.is_scaled(refs),
                ..Unit::new(index, refs, size)
            };
        }
        let motion = self.motion.block(index);
        let mut unit = Unit::new(index, m.ref_frame, size);
        let global = matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV) && size.0.min(size.1) >= 8;
        let local = self.motion.warp_params(index);
        (unit.refine, unit.flow) = self.refinement(b);
        if !unit.refine && !unit.flow && !header.force_integer_mv {
            for list in 0..1 + usize::from(unit.compound) {
                let reference = m.ref_frame[list] as usize;
                unit.warps[list] = match local {
                    Some(params) => Some(params[list]),
                    None if global && header.gm_warped[reference] => {
                        Some(header.gm_params[reference])
                    }
                    None => None,
                };
            }
        }
        unit.filter = m.interp_filter;
        unit.weight = motion.cwp.into();
        unit.compound_type = m.compound_type;
        unit.favor_inside = unit.compound
            && seq.enable_imp_msk_bld
            && motion.cwp == InterBlock::CWP_EQUAL
            && b.y_mode != GLOBAL_GLOBALMV
            && !(b.y_mode == NEW_NEWMV && m.motion_mode == motion_mode::LOCALWARP)
            && !self.is_scaled(m.ref_frame);
        unit.allow_center =
            b.y_mode == NEAR_NEARMV || b.y_mode == JOINT_NEWMV && m.use_optflow && switchable;
        unit
    }

    /// useRefinemv and useOptflowRefinement of an inter block.
    fn refinement(&self, b: &Block) -> (bool, bool) {
        let (m, seq, header) = (&b.inter, &self.frame.sequence, self.header);
        if m.ref_frame[0] != TIP {
            let compound = (0..TIP).contains(&m.ref_frame[1]);
            let flow = compound && m.use_optflow && allows_optflow(header, m.ref_frame);
            return (m.use_refinemv, flow);
        }
        let both = header.num_future_refs > 0 && header.num_past_refs > 0;
        let flow = header.opfl_refine != OpflRefine::None
            && header.tip.weight == InterBlock::CWP_EQUAL.into()
            && seq.enable_tip_refinemv
            && !tip_uses_16x16(seq, b.size)
            && allows_optflow(header, header.closest.map(|c| c.map_or(NONE, |c| c as i8)));
        (both && seq.enable_refinemv && seq.enable_tip_refinemv, flow)
    }

    /// Only what does not depend on motion vectors.
    fn outline(&self, index: usize) -> Unit {
        let b = &self.frame.parsed.blocks[index];
        let refs = b.inter.ref_frame;
        let (refine, flow) = self.refinement(b);
        let size = (b.size.width(), b.size.height());
        Unit { tip: refs[0] == TIP, refine, flow, ..Unit::new(index, refs, size) }
    }

    fn is_scaled(&self, refs: [i8; 2]) -> bool {
        refs.iter().any(|&r| (0..TIP).contains(&r) && self.header.is_scaled(r as usize))
    }

    /// Prediction of one plane of a block that does not share its chroma.
    fn predict_plane(&mut self, planes: &mut [Plane], unit: &mut Unit, r: Rect) {
        let b = &self.frame.parsed.blocks[unit.block];
        let intra = b.inter.interintra_mode.map(|interintra_mode| {
            let (site, prediction) = self.intra_part(b, &r, interintra_mode);
            intra::predict(&mut planes[r.plane], &site, &prediction);
            copy(&planes[r.plane], &r)
        });
        if r.plane > 0 && unit.has_single_chroma() {
            unit.compound = false;
        }
        self.predict_unit(planes, unit, r);
        if let Some(bawp) = b.inter.bawp
            && (r.plane == 0 || bawp.chroma)
        {
            self.adapt_weights(planes, unit, &r, bawp);
        }
        let (Some(intra), Some(interintra_mode)) = (intra, b.inter.interintra_mode) else { return };
        let wedge = match b.inter.compound_type {
            CompoundType::Wedge { index, sign } => {
                Some(inter::wedge_mask(unit.size.0, unit.size.1, index.into(), sign))
            }
            _ => None,
        };
        let (mask, ss) = match wedge {
            Some(mask) => (mask, self.subsampling(r.plane)),
            None => (inter::interintra_mask((r.w, r.h), interintra_mode), (0, 0)),
        };
        let predicted = copy(&planes[r.plane], &r);
        store(&mut planes[r.plane], &r, |i, j| {
            let m = inter::mask_at(&mask, r.w, ss, j, i);
            let at = i * r.w + j;
            round2(m * intra[at] + (64 - m) * predicted[at], 6) as u16
        });
    }

    /// The intra prediction that is combined with inter prediction.
    fn intra_part(&self, b: &Block, r: &Rect, interintra_mode: u8) -> (Site, Prediction) {
        let chroma = r.plane > 0;
        let (row, col) =
            if chroma { (b.chroma_mi_row, b.chroma_mi_col) } else { (b.mi_row, b.mi_col) };
        let (have_above, have_left) = available(&self.frame.header, row.into(), col.into());
        let corners = b.inter.intra_corners[usize::from(chroma)];
        let corner = |units: u8, size: usize| {
            if chroma && size > 32 { 0 } else { 4 * usize::from(units) }
        };
        let site = Site {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            have_above,
            have_left,
            above_right: corner(corners.0, r.w),
            below_left: corner(corners.1, r.h),
            bit_depth: self.bit_depth,
        };
        let ibp = self.frame.sequence.enable_ibp;
        let directional = |mode| {
            Prediction::Directional(Directional {
                mode,
                angle_delta: 0,
                luma: !chroma,
                mrl_index: 0,
                mrl_sec: false,
                superblock_boundary: false,
                ibp,
                edge_filter: self.frame.sequence.enable_intra_edge_filter,
                smooth_above: false,
                smooth_left: false,
            })
        };
        let prediction = match interintra_mode {
            inter::interintra::DC => Prediction::Basic { mode: mode::DC, ibp },
            inter::interintra::V => directional(mode::V),
            inter::interintra::H => directional(mode::H),
            _ => Prediction::Basic { mode: mode::SMOOTH, ibp },
        };
        (site, prediction)
    }

    /// The parts of a block that have their own motion vectors, from section 7.13.3.1.
    fn predict_unit(&mut self, planes: &mut [Plane], unit: &mut Unit, r: Rect) {
        unit.start_prediction();
        let (ss_x, ss_y) = self.subsampling(r.plane);
        let b = &self.frame.parsed.blocks[unit.block];
        let part = match unit {
            Unit { tip: true, .. } if tip_uses_16x16(&self.frame.sequence, b.size) => 16,
            Unit { tip: true, .. } => 8,
            Unit { refine: true, .. } => 16,
            _ => {
                let mvs = self.motion.block(unit.block).mvs;
                return self.predict_part(planes, unit, &r, (0, 0), mvs, None);
            }
        };
        let (mut w, mut h) = (part >> ss_x, part >> ss_y);
        if !unit.tip {
            (w, h) = (w.min(r.w), h.min(r.h));
        }
        for i in (0..r.h).step_by(h) {
            for j in (0..r.w).step_by(w) {
                let at = Rect { x: r.x + j, y: r.y + i, w, h, ..r };
                let (row, col) = (at.y << ss_y >> 2, at.x << ss_x >> 2);
                if row >= self.size.0 || col >= self.size.1 {
                    continue;
                }
                let mvs = if unit.tip {
                    self.motion.tip_mvs(self.frame, unit.block, row, col)
                } else {
                    self.motion.block(unit.block).mvs
                };
                self.predict_refined(planes, unit, &at, (i, j), mvs);
            }
        }
    }

    /// The predict TIP and predict refine mv processes, sections 7.13.3.2 and
    /// 7.13.3.3. `offset` is the position in the block: down, right.
    fn predict_refined(
        &mut self,
        planes: &mut [Plane],
        unit: &mut Unit,
        r: &Rect,
        offset: (usize, usize),
        mut mvs: Mvs,
    ) {
        let (ss_x, ss_y) = self.subsampling(r.plane);
        let (row, col) = (offset.0 << ss_y >> 2, offset.1 << ss_x >> 2);
        let mut area = None;
        if unit.refine {
            let search = !unit.tip || self.allows_refinement(unit.refs);
            if search || r.plane > 0 && unit.flow {
                area = Some(self.area(r, unit.refs, mvs));
            }
            if r.plane > 0 {
                mvs = unit.refine_mvs.at(row, col);
            } else if let Some(area) = area {
                mvs = self.search(unit, r, mvs, &area);
            }
        }
        if r.plane == 0 {
            unit.refine_mvs.fill((row, col), (r.h / 4, r.w / 4), mvs);
        }
        self.predict_part(planes, unit, r, offset, mvs, area);
    }

    /// is_refinemv_allowed_reference()
    fn allows_refinement(&self, refs: [i8; 2]) -> bool {
        let [a, b] = refs.map(|r| self.header.frame_distance[r as usize]);
        refs.iter().all(|&r| self.header.allows_adaptation(r as usize)) && a != 0 && a == -b
    }

    /// The make inter predictions process, section 7.13.3.13.
    fn bilinear(
        &self,
        r: &Rect,
        refs: [i8; 2],
        mvs: Mvs,
        area: Option<&[Bounds; 2]>,
    ) -> [Vec<i32>; 2] {
        [0, 1].map(|list| {
            let plane = self.reference(refs[list], 0);
            let position = self.position(r, refs[list], Vectors::Eighths(mvs), list);
            let bounds = area.map_or(Bounds::of(plane), |a| a[list]);
            let (size, filter) = ((r.w, r.h), interp_filter::BILINEAR);
            inter::translate(plane, &bounds, &position, size, filter, Precision::Single)
        })
    }

    /// The search refine mv process, section 7.13.3.6.
    fn search(&self, unit: &Unit, r: &Rect, mvs: Mvs, area: &[Bounds; 2]) -> Mvs {
        const LIMIT: i32 = (1 << 16) - 1;
        if mvs.iter().flatten().any(|&v| v - 4 * 8 < -LIMIT || v + 2 * 8 > LIMIT) {
            return mvs;
        }
        // The region with two more samples on each side; its position can be negative.
        let shifted = mvs.map(|mv| mv.map(|v| v - 2 * 8));
        let wide = Rect { w: r.w + 4, h: r.h + 4, ..*r };
        let offset = |mvs: Mvs, dy: i32, dx: i32| {
            let [a, b] = mvs;
            [[a[0] + dy * 8, a[1] + dx * 8], [b[0] - dy * 8, b[1] - dx * 8]]
        };
        let sad = |dy: i32, dx: i32| {
            let [a, b] = self.bilinear(&wide, unit.refs, offset(shifted, dy, dx), Some(area));
            inter::sad(&a, &b, wide.w, true, self.bit_depth)
        };
        let mut best = None;
        if unit.allow_center {
            let center = sad(0, 0);
            let center = center - (center >> 3);
            if center < (wide.w * wide.h * 2) as i32 {
                return mvs;
            }
            best = Some((center, mvs));
        }
        for dy in -2..=2 {
            for dx in -2..=2 {
                if (dy, dx) == (0, 0) {
                    continue;
                }
                let sad = sad(dy, dx);
                if best.is_none_or(|(least, _)| sad < least) {
                    best = Some((sad, offset(mvs, dy, dx)));
                }
            }
        }
        best.map_or(mvs, |(_, mvs)| mvs)
    }

    /// The predict block and predict optflow block processes, sections 7.13.3.7 and
    /// 7.13.3.8.
    fn predict_part(
        &mut self,
        planes: &mut [Plane],
        unit: &mut Unit,
        r: &Rect,
        (i, j): (usize, usize),
        mvs: Mvs,
        area: Option<[Bounds; 2]>,
    ) {
        let (ss_x, ss_y) = self.subsampling(r.plane);
        let from_tip = unit.tip || unit.build_tip;
        if !unit.flow {
            return self.predict_subblock(planes, unit, r, Vectors::Eighths(mvs), area.as_ref());
        }
        if r.plane > 0 && from_tip {
            let area = area.unwrap_or_else(|| self.area(r, unit.refs, mvs));
            let mvs = unit.flow_mvs.at(i << ss_y >> 2, j << ss_x >> 2);
            return self.predict_subblock(planes, unit, r, Vectors::Sixteenths(mvs), Some(&area));
        }
        let small = !from_tip && r.h << ss_y <= 8 && r.w << ss_x <= 8;
        let n = if small { 4 } else { 8 };
        if r.plane == 0 {
            let double = mvs.map(|mv| mv.map(|v| v * 2));
            unit.flow_mvs.fill((i / 4, j / 4), (r.h / 4, r.w / 4), double);
            unit.deltas.fill((i / 4, j / 4), (r.h / 4, r.w / 4), [[0; 2]; 2]);
            let predictions = self.bilinear(r, unit.refs, mvs, area.as_ref());
            let [first, second] = &predictions;
            let threshold = if self.is_tip_output() { 15 } else { TIP_FLOW_THRESHOLD };
            if from_tip && inter::sad(first, second, r.w, false, self.bit_depth) < threshold {
                let mvs = Vectors::Eighths(mvs);
                return self.predict_subblock(planes, unit, r, mvs, area.as_ref());
            }
            let distances = unit.refs.map(|r| self.header.frame_distance[r as usize]);
            let flow =
                inter::optical_flow([first, second], (r.w, r.h), n, distances, self.bit_depth);
            for (k, delta) in flow.into_iter().enumerate() {
                let (row, col) = ((i + k / (r.w / n) * n) / 4, (j + k % (r.w / n) * n) / 4);
                let moved = [0, 1].map(|list| {
                    [0, 1].map(|c| {
                        (double[list][c] + delta[list][c]).clamp(-(1 << 17), (1 << 17) - 1)
                    })
                });
                unit.flow_mvs.fill((row, col), (n / 4, n / 4), moved);
                unit.deltas.fill((row, col), (n / 4, n / 4), delta);
            }
        }
        let area = area.or_else(|| {
            (unit.tip && unit.refine || unit.build_tip).then(|| self.area(r, unit.refs, mvs))
        });
        let (w, h) = ((n >> ss_x).max(4), (n >> ss_y).max(4));
        let own_area = area.is_none() && (unit.tip || r.plane > 0 || (w, h) == (8, 8));
        for y in (0..r.h).step_by(h) {
            for x in (0..r.w).step_by(w) {
                let part = Rect { x: r.x + x, y: r.y + y, w, h, ..*r };
                let area = if own_area { Some(self.area(&part, unit.refs, mvs)) } else { area };
                let mvs = unit.flow_mvs.at((i + y) << ss_y >> 2, (j + x) << ss_x >> 2);
                self.predict_subblock(planes, unit, &part, Vectors::Sixteenths(mvs), area.as_ref());
            }
        }
    }

    /// The predict subblock process, section 7.13.3.14.
    fn predict_subblock(
        &mut self,
        planes: &mut [Plane],
        unit: &mut Unit,
        r: &Rect,
        mvs: Vectors,
        area: Option<&[Bounds; 2]>,
    ) {
        self.store_sub_pu(unit, r);
        let precision = if unit.compound { Precision::Compound } else { Precision::Single };
        let filter = match unit {
            Unit { build_tip: true, .. } => self.header.tip.interp_filter,
            Unit { tip: true, .. } | Unit { refine: true, .. } | Unit { flow: true, .. } => {
                interp_filter::SHARP
            }
            _ => unit.filter,
        };
        let predict = |list: usize| {
            let reference = unit.refs[list];
            if let Some(params) = &unit.warps[list] {
                return self.warp(unit, r, reference, params, precision);
            }
            let plane = self.reference(reference, r.plane);
            let position = self.position(r, reference, mvs, list);
            let bounds = area.map_or(Bounds::of(plane), |a| a[list]);
            inter::translate(plane, &bounds, &position, (r.w, r.h), filter, precision)
        };
        let first = predict(0);
        let max = (1 << self.bit_depth) - 1;
        let clip = |v: i32| v.clamp(0, max) as u16;
        if !unit.compound {
            return store(&mut planes[r.plane], r, |i, j| clip(first[i * r.w + j]));
        }
        let second = predict(1);
        if r.plane == 0 {
            match unit.compound_type {
                CompoundType::Wedge { index, sign } => {
                    unit.mask = inter::wedge_mask(r.w, r.h, index.into(), sign);
                }
                CompoundType::DiffWeighted { inverse } => {
                    unit.mask = inter::difference_mask([&first, &second], inverse, self.bit_depth);
                }
                _ => {}
            }
        }
        let average = |i: usize, j: usize, weight: i32, log2: u32| {
            let at = i * r.w + j;
            let sum = weight * first[at] + ((1 << log2) - weight) * second[at];
            clip(round2(sum, log2 + COMPOUND_BITS))
        };
        let plane = &mut planes[r.plane];
        if unit.compound_type != CompoundType::Average {
            let (mask, ss) = (&unit.mask, self.subsampling(r.plane));
            store(plane, r, |i, j| average(i, j, inter::mask_at(mask, r.w, ss, j, i), 6));
        } else if unit.favor_inside {
            let (width, height) = (plane.width as i32, plane.height as i32);
            let starts = [0, 1].map(|l| self.position(r, unit.refs[l], mvs, l).sample());
            store(plane, r, |i, j| {
                let [inside0, inside1] = starts.map(|[x, y]| {
                    (0..width).contains(&(x + j as i32)) && (0..height).contains(&(y + i as i32))
                });
                average(i, j, 1 + i32::from(inside0) - i32::from(inside1), 1)
            });
        } else {
            store(plane, r, |i, j| average(i, j, unit.weight, 4));
        }
    }

    /// Warped prediction of a whole block.
    fn warp(
        &self,
        unit: &Unit,
        r: &Rect,
        reference: i8,
        params: &WarpParams,
        precision: Precision,
    ) -> Vec<i32> {
        let plane = self.reference(reference, r.plane);
        let warp = Warp { plane, params: *params, ss: self.subsampling(r.plane), precision };
        let limits = self.warp_limits(&self.frame.parsed.blocks[unit.block]);
        let scales = self.header.scales[reference as usize];
        let scales = self.header.is_scaled(reference as usize).then_some(scales);
        warped(&warp, ((r.x, r.y), (r.w, r.h)), scales, limits)
    }

    fn warp_limits(&self, b: &Block) -> [(i32, i32); 2] {
        let (at, size) = ((b.mi_row.into(), b.mi_col.into()), (b.size.h4(), b.size.w4()));
        let h = &self.frame.header;
        warp_limits(at, size, (h.mi_rows as usize, h.mi_cols as usize))
    }

    /// The save subpu size process, section 7.13.3.15.
    fn store_sub_pu(&mut self, unit: &Unit, r: &Rect) {
        let (ss_x, ss_y) = self.subsampling(r.plane);
        if (r.w << ss_x, r.h << ss_y) == unit.size {
            return;
        }
        let (row, col) = (r.y << ss_y >> 2, r.x << ss_x >> 2);
        let sub_pu = SubPu::new((row, col), (r.w, r.h));
        let (rows, cols) = (r.h << ss_y >> 2, r.w << ss_x >> 2);
        let (frame_rows, frame_cols) = self.size;
        let new = || std::array::from_fn(|_| Grid::new(frame_rows, frame_cols, SubPu::default()));
        let sub_pus = self.sub_pus.get_or_insert_with(new);
        sub_pus[usize::from(r.plane > 0)].fill((row, col), (rows, cols), sub_pu);
    }

    /// The motion vectors that motion_field_motion_vector_storage() reads with a
    /// mvMethod other than zero.
    fn store_refined(&mut self, unit: &Unit, (row, col): (usize, usize)) {
        let block = self.motion.block(unit.block).mvs;
        let small = !unit.tip && !unit.build_tip && unit.size.0 <= 8 && unit.size.1 <= 8;
        for r in (0..unit.size.1 / 4).step_by(2) {
            for c in (0..unit.size.0 / 4).step_by(2) {
                let base = if unit.refine || unit.tip { unit.refine_mvs.at(r, c) } else { block };
                let moved = |list: usize, i: usize| {
                    let delta = |r, c| i64::from(unit.deltas.at(r, c)[list][i]);
                    let change = match (unit.flow, small) {
                        (false, _) => 0,
                        (true, false) => round2_signed(delta(r, c), 1),
                        (true, true) => {
                            round2_signed(delta(0, 0) + delta(0, 1) + delta(1, 0) + delta(1, 1), 3)
                        }
                    };
                    base[list][i] + change as i32
                };
                let mvs = [0, 1].map(|list| [0, 1].map(|i| moved(list, i)));
                self.refined.fill(((row + r) / 2, (col + c) / 2), (1, 1), mvs);
            }
        }
    }

    /// The surroundings of a block for the block adaptive weighted prediction.
    fn bawp_site(&self, index: usize, r: &Rect) -> BawpSite {
        let b = &self.frame.parsed.blocks[index];
        let (ss_x, ss_y) = self.subsampling(r.plane);
        let mv = full_mv(self.motion.block(index).mvs[0]);
        let (have_above, have_left) =
            available(&self.frame.header, b.mi_row.into(), b.mi_col.into());
        BawpSite {
            at: (r.x, r.y),
            reference: (
                (i32::from(b.mi_col) * 4 + mv[1]) >> ss_x,
                (i32::from(b.mi_row) * 4 + mv[0]) >> ss_y,
            ),
            size: (r.w, r.h),
            have_above,
            have_left,
        }
    }

    /// The factor for luma, if it is not derived from samples.
    fn bawp_scale(&self, b: &Block, bawp: Bawp) -> Option<i32> {
        let m = &b.inter;
        bawp.scale.map(|scale| {
            let distance = self.header.frame_distance[m.ref_frame[0] as usize].abs();
            let index = match b.y_mode {
                NEARMV => 0,
                NEWMV if m.use_amvd => 1,
                _ => 2,
            };
            let step = 16 * (index + 1 + i32::from(distance > 4));
            256 + if scale == 0 { -step } else { step }
        })
    }

    /// The block adaptive weighted prediction process, section 7.13.3.25.
    fn adapt_weights(&self, planes: &mut [Plane], unit: &mut Unit, r: &Rect, bawp: Bawp) {
        let b = &self.frame.parsed.blocks[unit.block];
        let site = self.bawp_site(unit.block, r);
        let alpha = if r.plane > 0 { Some(unit.bawp_alpha) } else { self.bawp_scale(b, bawp) };
        let plane = &mut planes[r.plane];
        let reference = self.reference(b.inter.ref_frame[0], r.plane);
        let model = inter::BawpModel::new(plane, reference, &site, r.plane == 0, alpha);
        if r.plane == 0 {
            unit.bawp_alpha = model.alpha;
        }
        let predicted = copy(plane, r);
        store(plane, r, |i, j| model.apply(predicted[i * r.w + j] as u16, self.bit_depth));
    }

    /// The size of the parts of a frame that the motion field alone predicts.
    fn tip_part_size(&self) -> usize {
        let fine = self.frame.sequence.enable_tip_refinemv
            && self.header.tip.interp_filter == interp_filter::SHARP;
        if fine { 8 } else { 16 }
    }

    /// How to predict such a part.
    fn tip_unit(&self, size: usize) -> Unit {
        let (seq, header, tip) = (&self.frame.sequence, self.header, &self.header.tip);
        let refs = header.closest.map(|c| c.map_or(NONE, |c| c as i8));
        let refs = [refs[0], if tip.weight == 16 { NONE } else { refs[1] }];
        Unit {
            build_tip: true,
            flow: header.opfl_refine != OpflRefine::None
                && size == 8
                && refs[1] != NONE
                && allows_optflow(header, refs),
            weight: tip.weight,
            favor_inside: seq.enable_imp_msk_bld
                && tip.weight == InterBlock::CWP_EQUAL.into()
                && !self.is_scaled(refs),
            ..Unit::new(0, refs, (size, size))
        }
    }

    /// The motion vectors of such a part at a position in 4x4 units.
    fn tip_frame_mvs(&self, row: usize, col: usize) -> Mvs {
        let global = self.header.tip.global_mv;
        self.motion.field.tip_mvs(row / 2, col / 2).map(|mv| [0, 1].map(|c| mv[c] + global[c]))
    }

    /// Whether chroma of such a part only reads the samples near its position.
    fn limits_tip_chroma(&self, unit: &Unit) -> bool {
        self.frame.sequence.enable_tip_refinemv
            && self.header.num_future_refs > 0
            && self.header.num_past_refs > 0
            && (unit.flow || self.header.tip.interp_filter == interp_filter::SHARP)
    }

    /// The build TIP process, section 7.10.6: predicts a whole frame from the motion
    /// field.
    pub fn build_tip(&mut self, planes: &mut [Plane]) {
        let size = self.tip_part_size();
        let (rows, cols) = self.size;
        for row in (0..rows).step_by(size / 4) {
            for col in (0..cols).step_by(size / 4) {
                let mvs = self.tip_frame_mvs(row, col);
                let mut unit = self.tip_unit(size);
                unit.start_prediction();
                let refs = unit.refs;
                for plane in 0..planes.len() {
                    let (ss_x, ss_y) = self.subsampling(plane);
                    let (x, y) = ((col * 4) >> ss_x, (row * 4) >> ss_y);
                    let r = Rect { plane, x, y, w: size >> ss_x, h: size >> ss_y };
                    let area = (plane > 0 && self.limits_tip_chroma(&unit))
                        .then(|| self.area(&r, refs, mvs));
                    self.predict_part(planes, &mut unit, &r, (0, 0), mvs, area);
                }
                for r in (0..size / 4).step_by(2) {
                    for c in (0..size / 4).step_by(2) {
                        let moved = |list: usize, i: usize| {
                            let delta = unit.deltas.at(r, c)[list][i];
                            mvs[list][i] + round2_signed(delta.into(), 1) as i32
                        };
                        let mvs = [0, 1].map(|list| [0, 1].map(|i| moved(list, i)));
                        self.refined.fill(((row + r) / 2, (col + c) / 2), (1, 1), mvs);
                    }
                }
            }
        }
    }
}

/// The references of interpolated (TIP) blocks and how much later than these the frame is shown, if
/// optical flow refines such blocks. The sequence must allow to refine them.
pub fn tip_flow_references(header: &InterHeader) -> Option<([usize; 2], [i32; 2])> {
    let closest = header.closest.map(|reference| reference.map_or(NONE, |i| i as i8));
    let refines = header.opfl_refine != OpflRefine::None && allows_optflow(header, closest);
    let closest = closest.map(|reference| reference as usize);
    refines.then(|| (closest, closest.map(|reference| header.frame_distance[reference])))
}

/// How optical flow changes the two vectors of a part of 8x8 luma samples in an interpolated (TIP)
/// block that has no search, in units of 1/16 sample. `planes` are the luma planes of the references,
/// and `distances` how much later than these the frame is shown.
pub fn tip_flow(
    planes: [&Plane; 2],
    distances: [i32; 2],
    bit_depth: u32,
    at: (usize, usize),
    mvs: Mvs,
) -> FlowDelta {
    let size = (TIP_FLOW_PART, TIP_FLOW_PART);
    let [first, second] = predictions(planes, (at, size), mvs);
    if inter::sad(&first, &second, size.0, false, bit_depth) < TIP_FLOW_THRESHOLD {
        return [[0; 2]; 2];
    }
    inter::optical_flow([&first, &second], size, size.0, distances, bit_depth)[0]
}

/// How optical flow changes the two vectors of each square part of a block with two references, in
/// units of 1/16 sample, and the size of the parts. The arguments are those of [`tip_flow`], but for
/// a whole block.
pub fn block_flow(
    planes: [&Plane; 2],
    distances: [i32; 2],
    bit_depth: u32,
    (at, size): ((usize, usize), (usize, usize)),
    mvs: Mvs,
) -> (usize, Vec<FlowDelta>) {
    let n = if size.0 <= 8 && size.1 <= 8 { 4 } else { 8 };
    let [first, second] = predictions(planes, (at, size), mvs);
    (n, inter::optical_flow([&first, &second], size, n, distances, bit_depth))
}

/// What optical flow compares
fn predictions(
    planes: [&Plane; 2],
    (at, size): ((usize, usize), (usize, usize)),
    mvs: Mvs,
) -> [Vec<i32>; 2] {
    [0, 1].map(|list| {
        let position = Position::new(at, inter::displacement(mvs[list], (0, 0)), [UNSCALED; 2]);
        let (bounds, filter) = (Bounds::of(planes[list]), interp_filter::BILINEAR);
        inter::translate(planes[list], &bounds, &position, size, filter, Precision::Single)
    })
}

/// The vectors after optical flow that later frames use, without the prediction itself
pub(crate) struct Refined<'a> {
    frame: &'a CodedFrame,
    motion: &'a FrameMotion,
    pictures: &'a [Option<&'a Frame>],
    /// The references of TIP blocks with their distances, if these have optical flow
    tip: Option<([usize; 2], [i32; 2])>,
    /// The last block with two references
    last: RefCell<Option<(usize, usize, Vec<FlowDelta>)>>,
}

impl<'a> Refined<'a> {
    pub fn new(
        frame: &'a CodedFrame,
        motion: &'a FrameMotion,
        pictures: &'a [Option<&'a Frame>],
    ) -> Self {
        let tip = frame.header.inter.as_ref().and_then(tip_flow_references);
        Self { frame, motion, pictures, tip, last: RefCell::new(None) }
    }

    fn planes(&self, references: [usize; 2]) -> [&'a Plane; 2] {
        let picture = |reference: usize| self.pictures[reference];
        references.map(|r| &picture(r).expect("the caller checked the references").planes[0])
    }

    /// The vectors at a position in units of 4x4 samples, which is a multiple of 2
    pub fn at(&self, row: usize, col: usize) -> Mvs {
        let Some(header) = &self.frame.header.inter else { return Mvs::default() };
        // No other frame needs the vectors of TIP frames, which have no blocks.
        if self.frame.parsed.blocks.is_empty() {
            return Mvs::default();
        }
        let index = self.frame.parsed.block_map[0].at(row, col) as usize;
        let bit_depth = self.frame.sequence.bit_depth.into();
        let block = &self.frame.parsed.blocks[index];
        if block.inter.ref_frame[0] == TIP {
            let mvs = self.motion.tip_mvs(self.frame, index, row, col);
            let Some((references, distances)) = self.tip else { return mvs };
            let planes = self.planes(references);
            let change = tip_flow(planes, distances, bit_depth, (4 * col, 4 * row), mvs);
            return moved(mvs, &[change]);
        }
        let mvs = self.motion.block(index).mvs;
        let at = (4 * usize::from(block.mi_col), 4 * usize::from(block.mi_row));
        let size = (block.size.width(), block.size.height());
        let mut last = self.last.borrow_mut();
        if last.as_ref().is_none_or(|last| last.0 != index) {
            let references = block.inter.ref_frame.map(|reference| reference as usize);
            let distances = references.map(|reference| header.frame_distance[reference]);
            let planes = self.planes(references);
            let (n, changes) = block_flow(planes, distances, bit_depth, (at, size), mvs);
            *last = Some((index, n, changes));
        }
        let Some((_, n, changes)) = &*last else { return mvs };
        if *n == 4 {
            return moved(mvs, changes);
        }
        let (x, y) = ((4 * col - at.0) / n, (4 * row - at.1) / n);
        moved(mvs, &changes[y * (size.0 / n) + x..][..1])
    }
}

/// The vectors for 8x8 samples after the changes of this part or of its four parts
fn moved(mvs: Mvs, changes: &[FlowDelta]) -> Mvs {
    let shift = if changes.len() > 1 { 3 } else { 1 };
    let change = |list: usize, c: usize| changes.iter().map(|v| i64::from(v[list][c])).sum();
    let moved = |list: usize, c: usize| mvs[list][c] + round2_signed(change(list, c), shift) as i32;
    [0, 1].map(|list| [0, 1].map(|c| moved(list, c)))
}

/// The width and height of the parts of TIP blocks with optical flow
const TIP_FLOW_PART: usize = 8;
/// The least difference of both predictions of such a part for optical flow
const TIP_FLOW_THRESHOLD: i32 = 6;

/// AvailU and AvailL of a block: whether its neighbors are in the same tile.
fn available(h: &FrameHeader, row: usize, col: usize) -> (bool, bool) {
    let [rows, cols] = h.tiles.bounds(h.tiles.containing(row, col), h.mi_rows, h.mi_cols);
    (row > rows.start, col > cols.start)
}

/// to_fullmv(): a motion vector in whole samples.
fn full_mv(mv: Mv) -> Mv {
    mv.map(|v| (v + 3 + i32::from(v >= 0)) >> 3)
}

fn copy(plane: &Plane, r: &Rect) -> Vec<i32> {
    let mut out = vec![0; r.w * r.h];
    let stride = plane.stride;
    if r.x >= stride {
        return out;
    }
    let w = r.w.min(stride - r.x);
    let Some(start) = r.y.checked_mul(stride).and_then(|o| o.checked_add(r.x)) else {
        return out;
    };
    if start >= plane.data.len() {
        return out;
    }
    for (dst, src) in out.chunks_exact_mut(r.w).zip(plane.data[start..].chunks(stride)).take(r.h) {
        let n = w.min(src.len());
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
            *d = s.into();
        }
    }
    out
}

/// Writes the samples of a block that are inside the allocated plane.
fn store(plane: &mut Plane, r: &Rect, value: impl Fn(usize, usize) -> u16) {
    let stride = plane.stride;
    let w = r.w.min(stride - r.x);
    for (i, row) in plane.block_mut(r.x, r.y).chunks_mut(stride).take(r.h).enumerate() {
        for (j, sample) in row.iter_mut().take(w).enumerate() {
            *sample = value(i, j);
        }
    }
}

/// The warped prediction of a block at a position of the plane. `scales` are present if the
/// reference has another size than the frame, and `limits` are [`warp_limits`].
pub fn warped(
    warp: &Warp,
    ((left, top), (width, height)): ((usize, usize), (usize, usize)),
    scales: Option<[i32; 2]>,
    [rows, cols]: [(i32, i32); 2],
) -> Vec<i32> {
    let mut predicted = vec![0; width * height];
    let is_simple = width >= 8 && height >= 8 && scales.is_none();
    if let Some(shear) = Shear::new(&warp.params).filter(|_| is_simple) {
        let shear = [shear.alpha, shear.beta, shear.gamma, shear.delta];
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let dst = &mut predicted[y * width + x..];
                warp.block_8x8((left + x, top + y), shear, dst, width);
            }
        }
        return predicted;
    }
    let scales = scales.unwrap_or([UNSCALED; 2]);
    let (w, h) = (width.min(8), height.min(8));
    for y in (0..height).step_by(4) {
        for x in (0..width).step_by(4) {
            // The samples that can be read depend on the motion of 8x8 blocks.
            let part = (left + (x & !7), top + (y & !7));
            let center = [(part.1 + h / 2) << warp.ss.1, (part.0 + w / 2) << warp.ss.0];
            let mv = warp_mv_floor(&warp.params, center[0] as i32, center[1] as i32);
            let mv = [mv[0].clamp(rows.0, rows.1), mv[1].clamp(cols.0, cols.1)];
            let position = Position::new(part, inter::displacement(mv, warp.ss), scales);
            let bounds = Bounds::of(warp.plane).around_long(&position, (w, h));
            let dst = &mut predicted[y * width + x..];
            warp.block_4x4((left + x, top + y), &bounds, scales, dst, width);
        }
    }
    predicted
}

/// The limits of clamp_mv_row() and clamp_mv_col() for the warp of a block. Everything is in
/// units of 4x4 samples: rows, then columns.
pub fn warp_limits(
    (row, col): (usize, usize),
    (h4, w4): (usize, usize),
    (rows, cols): (usize, usize),
) -> [(i32, i32); 2] {
    let limits = |at: usize, size: usize, end: usize| {
        let border = 128;
        (-((at + size) as i32) * 32 - border, (end as i32 - at as i32) * 32 + border)
    };
    [limits(row, h4, rows), limits(col, w4, cols)]
}
