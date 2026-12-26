//! The work of inter prediction as a list of small independent parts, for the GPU.
//!
//! The list has everything about a part that does not depend on samples. It makes the
//! same decisions as [`InterPredictor`], which is the model for the shader.
use super::{copy::BlockCopy, *};

/// What the prediction of a part does, as bits of [`Part::flags`].
pub mod part_flags {
    pub const LUMA: u32 = 1 << 0;
    pub const CHROMA: u32 = 1 << 1;
    /// Luma, and chroma, have two references.
    pub const COMPOUND: u32 = 1 << 2;
    pub const CHROMA_COMPOUND: u32 = 1 << 3;
    /// The part belongs to a TIP block.
    pub const IN_TIP: u32 = 1 << 4;
    /// The part belongs to a frame that is only made of the motion field.
    pub const BUILD_TIP: u32 = 1 << 5;
    /// useRefinemv, and whether the search of motion vectors takes place.
    pub const REFINE: u32 = 1 << 6;
    pub const SEARCH: u32 = 1 << 7;
    /// useOptflowRefinement
    pub const FLOW: u32 = 1 << 8;
    /// Chroma of a [`BUILD_TIP`] part only reads the samples near its position.
    pub const LIMIT_CHROMA: u32 = 1 << 9;
    pub const ALLOW_CENTER: u32 = 1 << 10;
    pub const FAVOR_INSIDE: u32 = 1 << 11;
    /// Whether the first and second reference use a warp.
    pub const WARP: [u32; 2] = [1 << 12, 1 << 13];
    pub const WEDGE: u32 = 1 << 14;
    pub const DIFFERENCE: u32 = 1 << 15;
    /// Swaps the weights of the two references.
    pub const INVERSE: u32 = 1 << 16;
    /// The refined motion vectors are needed for later frames.
    pub const STORE: u32 = 1 << 17;
}
use part_flags::*;

/// A part of up to 16x16 luma samples with its chroma.
#[derive(Clone, Copy, Debug, Default)]
pub struct Part {
    pub flags: u32,
    /// Position and size in luma samples.
    pub x: u16,
    pub y: u16,
    pub w: u8,
    pub h: u8,
    pub filter: u8,
    pub wedge: u8,
    /// The area that moves as a whole, in luma samples: the block, or the part itself.
    pub area_x: u16,
    pub area_y: u16,
    pub area_w: u16,
    pub area_h: u16,
    /// Indices of references of the frame; the second one can be negative.
    pub refs: [i8; 2],
    pub weight: i8,
    /// Position of the first of two entries in [`InterPlan::warps`].
    pub warp: u32,
    pub mvs: Mvs,
}

/// A warp of a block.
#[derive(Clone, Copy, Debug, Default)]
pub struct WarpPlan {
    pub params: WarpParams,
    /// Alpha, beta, gamma and delta, if the model can be split into shears.
    pub shear: Option<[i32; 4]>,
    /// The least and greatest row, then column, of the motion that limits which
    /// samples are read.
    pub limits: [i32; 4],
}

/// Changes the prediction of a block with the help of its neighbors, which must be
/// complete.
#[derive(Clone, Copy, Debug)]
pub enum Blend {
    /// The block adaptive weighted prediction.
    Bawp {
        /// For chroma also the site of luma, which gives the factor.
        luma: BawpSite,
        site: BawpSite,
        /// The factor for luma, if it is not derived from samples.
        scale: Option<i32>,
        reference: i8,
    },
    /// Intra block copy, which makes the whole prediction.
    Copy(BlockCopy),
    /// The combination with an intra prediction.
    Intra {
        site: Site,
        prediction: Prediction,
        /// interintra_mode, which chooses the weights without a wedge.
        mode: u8,
        /// WedgeIndex and WedgeSign
        wedge: Option<(u8, bool)>,
        /// Size of the block in luma samples.
        size: (usize, usize),
    },
}

/// A [`Blend`] of one plane of a block.
#[derive(Clone, Copy, Debug)]
pub struct BlendStep {
    /// Index in [`ParsedFrame::blocks`]
    pub block: u32,
    pub plane: u8,
    pub blend: Blend,
}

/// The prediction of the inter blocks of a frame.
#[derive(Clone, Debug, Default)]
pub struct InterPlan {
    /// Without those in `refined`.
    pub parts: Vec<Part>,
    /// The parts with [`part_flags::STORE`]. Later frames wait for their motion vectors.
    pub refined: Vec<Part>,
    pub warps: Vec<WarpPlan>,
}

const PART: usize = 16;

/// The sizes of the parts that the deblocking filter needs. They do not depend on motion
/// vectors.
pub fn sub_pus(frame: &CodedFrame) -> SubPus {
    let motion = FrameMotion::default();
    let header = frame.header.inter.as_ref().filter(|header| header.allow_df_sub_pu)?;
    let mut predictor = InterPredictor::new(frame, header, &motion, &[]);
    if predictor.is_tip_output() {
        return None;
    }
    let blocks = &frame.parsed.blocks;
    for (index, b) in blocks.iter().enumerate() {
        predictor.start_block(b);
        if !b.is_inter || b.inter.intrabc.is_some() {
            continue;
        }
        let (planes, shares_chroma) = predictor.planes_of(b);
        predictor.plan_sub_pus(&predictor.outline(index), planes);
        if shares_chroma {
            let (row, col) = (usize::from(b.chroma_mi_row), usize::from(b.chroma_mi_col));
            for part in predictor.chroma_parts(row, col, b.chroma_mi_size) {
                let mut unit = predictor.outline(part);
                unit.simplify();
                predictor.plan_sub_pus(&unit, CHROMA);
            }
        }
    }
    predictor.sub_pus
}

/// The steps of some blocks, given by their indices in decoding order, that follow the
/// prediction of the parts.
pub fn blends(
    frame: &CodedFrame,
    motion: &FrameMotion,
    blocks: impl Iterator<Item = usize>,
) -> Vec<BlendStep> {
    let predictor = frame.header.inter.as_ref();
    let predictor = predictor.map(|header| InterPredictor::new(frame, header, motion, &[]));
    let mut steps = Vec::new();
    let blocks = blocks.map(|index| (index, &frame.parsed.blocks[index]));
    for (index, b) in blocks.filter(|(_, b)| b.is_inter) {
        if b.inter.intrabc.is_some() {
            steps.extend(BlockCopy::of_block(frame, motion, index).map(|copy| BlendStep {
                block: index as u32,
                plane: copy.plane as u8,
                blend: Blend::Copy(copy),
            }));
        } else if let Some(predictor) = &predictor {
            predictor.add_blends(index, &mut steps);
        }
    }
    steps
}

impl InterPlan {
    pub fn new(frame: &CodedFrame, motion: &FrameMotion) -> Self {
        let mut plan = Self::default();
        for slice in 0..(frame.header.mi_rows as usize).div_ceil(SLICE_ROWS) {
            plan.add_slice(frame, motion, slice);
        }
        plan
    }

    /// Removes everything, but keeps the memory.
    pub fn clear(&mut self) {
        self.parts.clear();
        self.refined.clear();
        self.warps.clear();
    }

    /// Adds the blocks of a slice of the frame, whose motion must be known.
    pub fn add_slice(&mut self, frame: &CodedFrame, motion: &FrameMotion, slice: usize) {
        self.add_refined(frame, motion, slice);
        self.add_rest(frame, motion, slice);
    }

    /// Adds only the parts of a slice whose refined motion vectors later frames need.
    pub fn add_refined(&mut self, frame: &CodedFrame, motion: &FrameMotion, slice: usize) {
        self.add_blocks(frame, motion, slice, true);
    }

    /// Adds the parts of a slice that [`InterPlan::add_refined`] leaves out.
    pub fn add_rest(&mut self, frame: &CodedFrame, motion: &FrameMotion, slice: usize) {
        self.add_blocks(frame, motion, slice, false);
    }

    fn add_blocks(
        &mut self,
        frame: &CodedFrame,
        motion: &FrameMotion,
        slice: usize,
        is_refined: bool,
    ) {
        let Some(header) = &frame.header.inter else { return };
        let predictor = InterPredictor::new(frame, header, motion, &[]);
        if predictor.is_tip_output() {
            if is_refined {
                self.add_tip(&predictor, slice);
            }
        } else {
            for index in motion.blocks_in(slice) {
                let b = &frame.parsed.blocks[index];
                if b.is_inter && b.inter.intrabc.is_none() {
                    self.add_block(&predictor, index, is_refined);
                }
            }
        }
    }

    fn add_block(&mut self, predictor: &InterPredictor, index: usize, is_refined: bool) {
        let b = &predictor.frame.parsed.blocks[index];
        let (planes, shares_chroma) = predictor.planes_of(b);
        let stores = planes & LUMA != 0 && stores_refined_mvs(predictor.frame, b);
        if planes != 0 && stores == is_refined {
            self.add_unit(predictor, &predictor.unit(index), planes);
        }
        if !shares_chroma || is_refined {
            return;
        }
        let (row, col) = (usize::from(b.chroma_mi_row), usize::from(b.chroma_mi_col));
        for part in predictor.chroma_parts(row, col, b.chroma_mi_size) {
            let mut unit = predictor.unit(part);
            unit.simplify();
            self.add_unit(predictor, &unit, CHROMA);
        }
    }

    fn add_unit(&mut self, predictor: &InterPredictor, unit: &Unit, planes: u32) {
        let b = &predictor.frame.parsed.blocks[unit.block];
        let (x, y) = (usize::from(b.mi_col) * 4, usize::from(b.mi_row) * 4);
        let (width, height) = (predictor.size.1 * 4, predictor.size.0 * 4);
        let flag = |on: bool, flag: u32| if on { flag } else { 0 };
        let mut part = Part {
            flags: planes
                | flag(unit.compound, COMPOUND)
                | flag(unit.compound && !unit.has_single_chroma(), CHROMA_COMPOUND)
                | flag(unit.tip, IN_TIP)
                | flag(unit.refine, REFINE)
                | flag(
                    unit.refine && (!unit.tip || predictor.allows_refinement(unit.refs)),
                    SEARCH,
                )
                | flag(unit.flow, FLOW)
                | flag(unit.allow_center, ALLOW_CENTER)
                | flag(unit.favor_inside, FAVOR_INSIDE)
                | flag(planes & LUMA != 0 && stores_refined_mvs(predictor.frame, b), STORE),
            filter: unit.filter,
            refs: unit.refs,
            weight: unit.weight as i8,
            ..Part::default()
        };
        if unit.compound {
            match unit.compound_type {
                CompoundType::Wedge { index, sign } => {
                    part.wedge = index;
                    part.flags |= WEDGE | flag(sign, INVERSE);
                }
                CompoundType::DiffWeighted { inverse } => {
                    part.flags |= DIFFERENCE | flag(inverse, INVERSE);
                }
                _ => {}
            }
        }
        if unit.warps != [None; 2] {
            part.warp = self.warps.len() as u32;
            for (warp, flag) in unit.warps.iter().zip(WARP) {
                self.warps.push(warp.map_or(WarpPlan::default(), |params| {
                    part.flags |= flag;
                    predictor.plan_warp(b, &params)
                }));
            }
        }
        let (size, own_motion) = (predictor.part_size(unit), unit.tip || unit.refine);
        let mvs = predictor.motion.block(unit.block).mvs;
        let parts = if part.flags & STORE != 0 { &mut self.refined } else { &mut self.parts };
        for i in (0..unit.size.1).step_by(size) {
            for j in (0..unit.size.0).step_by(size) {
                let (x, y) = (x + j, y + i);
                if x >= width || y >= height {
                    continue;
                }
                let (w, h) = (size.min(unit.size.0), size.min(unit.size.1));
                (part.x, part.y, part.w, part.h) = (x as u16, y as u16, w as u8, h as u8);
                part.mvs = mvs;
                if unit.tip {
                    part.mvs = predictor.motion.tip_mvs(predictor.frame, unit.block, y / 4, x / 4);
                }
                let (ax, ay, (aw, ah)) =
                    if own_motion { (x, y, (w, h)) } else { (x - j, y - i, unit.size) };
                (part.area_x, part.area_y) = (ax as u16, ay as u16);
                (part.area_w, part.area_h) = (aw as u16, ah as u16);
                parts.push(part);
            }
        }
    }

    /// The parts of a frame that the motion field alone predicts.
    fn add_tip(&mut self, predictor: &InterPredictor, slice: usize) {
        let (rows, cols) = predictor.size;
        let chroma = if predictor.has_chroma() { CHROMA } else { 0 };
        let size = predictor.tip_part_size();
        let slice = slice * SLICE_ROWS..rows.min((slice + 1) * SLICE_ROWS);
        for row in slice.step_by(size / 4) {
            for col in (0..cols).step_by(size / 4) {
                let unit = predictor.tip_unit(size);
                let flag = |on: bool, flag: u32| if on { flag } else { 0 };
                let (x, y) = (col as u16 * 4, row as u16 * 4);
                self.refined.push(Part {
                    flags: LUMA
                        | chroma
                        | BUILD_TIP
                        | STORE
                        | flag(unit.compound, COMPOUND | CHROMA_COMPOUND)
                        | flag(unit.flow, FLOW)
                        | flag(unit.favor_inside, FAVOR_INSIDE)
                        | flag(predictor.limits_tip_chroma(&unit), LIMIT_CHROMA),
                    x,
                    y,
                    w: size as u8,
                    h: size as u8,
                    filter: predictor.header.tip.interp_filter,
                    area_x: x,
                    area_y: y,
                    area_w: size as u16,
                    area_h: size as u16,
                    refs: unit.refs,
                    weight: unit.weight as i8,
                    mvs: predictor.tip_frame_mvs(row, col),
                    ..Part::default()
                });
            }
        }
    }
}

impl InterPredictor<'_> {
    fn has_chroma(&self) -> bool {
        self.frame.sequence.chroma_format != ChromaFormat::Monochrome
    }

    /// Adds the steps of a block that follow its prediction.
    fn add_blends(&self, index: usize, steps: &mut Vec<BlendStep>) {
        let b = &self.frame.parsed.blocks[index];
        let (planes, _) = self.planes_of(b);
        let size = (b.size.width(), b.size.height());
        let rect = |plane: usize| {
            let (ss_x, ss_y) = self.subsampling(plane);
            Rect {
                plane,
                x: (usize::from(b.mi_col) * 4) >> ss_x,
                y: (usize::from(b.mi_row) * 4) >> ss_y,
                w: size.0 >> ss_x,
                h: size.1 >> ss_y,
            }
        };
        let mut add = |plane: usize, blend| {
            steps.push(BlendStep { block: index as u32, plane: plane as u8, blend });
        };
        for (plane, flag) in [(0, LUMA), (1, CHROMA), (2, CHROMA)] {
            if planes & flag == 0 {
                continue;
            }
            let r = rect(plane);
            if let Some(bawp) = b.inter.bawp.filter(|bawp| plane == 0 || bawp.chroma) {
                add(
                    plane,
                    Blend::Bawp {
                        luma: self.bawp_site(index, &rect(0)),
                        site: self.bawp_site(index, &r),
                        scale: self.bawp_scale(b, bawp),
                        reference: b.inter.ref_frame[0],
                    },
                );
            }
            if let Some(mode) = b.inter.interintra_mode {
                let (site, prediction) = self.intra_part(b, &r, mode);
                let wedge = match b.inter.compound_type {
                    CompoundType::Wedge { index, sign } => Some((index, sign)),
                    _ => None,
                };
                add(plane, Blend::Intra { site, prediction, mode, wedge, size });
            }
        }
    }

    /// The planes that a block predicts as a whole, and whether it shares its chroma.
    fn planes_of(&self, b: &Block) -> (u32, bool) {
        let has_chroma = b.has_chroma && self.has_chroma();
        let shared = has_chroma && b.chroma_mi_size != b.size;
        let own_chroma = if has_chroma && !shared { CHROMA } else { 0 };
        (if b.has_luma { LUMA } else { 0 } | own_chroma, shared)
    }

    /// The largest width and height of the parts of a block.
    fn part_size(&self, unit: &Unit) -> usize {
        let b = &self.frame.parsed.blocks[unit.block];
        if unit.tip && !tip_uses_16x16(&self.frame.sequence, b.size) {
            8
        } else {
            PART
        }
    }

    fn plan_warp(&self, b: &Block, params: &WarpParams) -> WarpPlan {
        let [rows, cols] = self.warp_limits(b);
        let shear = Shear::new(params).map(|s| [s.alpha, s.beta, s.gamma, s.delta]);
        WarpPlan { params: *params, shear, limits: [rows.0, rows.1, cols.0, cols.1] }
    }

    /// Stores the sizes of the parts for which predict_subblock() is called, see
    /// `predict_part`.
    fn plan_sub_pus(&mut self, unit: &Unit, planes: u32) {
        if !self.header.allow_df_sub_pu || !(unit.flow || unit.tip || unit.refine) {
            return;
        }
        let size = self.part_size(unit);
        let size = (size.min(unit.size.0), size.min(unit.size.1));
        let b = &self.frame.parsed.blocks[unit.block];
        let (row, col) = (usize::from(b.mi_row), usize::from(b.mi_col));
        let (rows, cols) = self.size;
        let end = (cols - col).min(unit.size.0 / 4);
        for (plane, flag) in [(0, LUMA), (1, CHROMA)] {
            if planes & flag == 0 {
                continue;
            }
            let (ss_x, ss_y) = self.subsampling(plane);
            let (mut w, mut h) = (size.0 >> ss_x, size.1 >> ss_y);
            if unit.flow && !(unit.tip && plane > 0) {
                let small = !unit.tip && unit.size.0 <= 8 && unit.size.1 <= 8;
                let n = if small { 4 } else { 8 };
                (w, h) = ((n >> ss_x).max(4), (n >> ss_y).max(4));
            }
            if (w << ss_x, h << ss_y) == unit.size {
                continue;
            }
            let (step_rows, step_cols) = (h << ss_y >> 2, w << ss_x >> 2);
            let new = || std::array::from_fn(|_| Grid::new(rows, cols, SubPu::default()));
            let sub_pus = &mut self.sub_pus.get_or_insert_with(new)[plane];
            for top in (row..rows.min(row + unit.size.1 / 4)).step_by(step_rows) {
                for r in top..rows.min(top + step_rows) {
                    let parts = sub_pus.row_mut(r)[col..][..end].chunks_mut(step_cols);
                    for (left, part) in (col..).step_by(step_cols).zip(parts) {
                        part.fill(SubPu::new((top, left), (w, h)));
                    }
                }
            }
        }
    }
}
