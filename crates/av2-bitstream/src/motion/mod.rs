//! Motion vectors and warp models of inter blocks.
//!
//! This runs after the symbols of a frame are parsed, because it needs the final
//! motion of the reference frames, and before its samples are predicted.
mod field;
mod stack;
mod warp;

use crate::{inter_mode::*, motion_mode, ref_frame::*, *};
use av2_dsp::inter::wedge_mask;
pub use field::MotionField;
use field::{project, Trajectories};
use stack::{lower_precision, Target};
use std::ops::Range;
use warp::Area;
pub use warp::{warp_mv_floor, Shear};

/// A motion vector in units of 1/8 sample: row, column.
pub type Mv = [i32; 2];

/// MV_UPP - 1 and, negated, MV_LOW + 1
const MV_LIMIT: i32 = (1 << 16) - 1;

/// REF_MV_BANK_SIZE and WARP_PARAM_BANK_SIZE
const BANK_SIZE: usize = 4;
/// MAX_RMB_SB_HITS and MAX_WARP_SB_HITS
const MAX_BANK_HITS: u32 = 64;

/// is_inter_ref_frame()
fn is_reference(frame: i8) -> bool {
    (0..=TIP).contains(&frame)
}

/// The motion of one block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockMotion {
    /// BlockMvs. For TIP blocks the first is added to the motion field.
    pub mvs: [Mv; 2],
    /// CwpIdx
    pub cwp: i8,
    /// One plus the index of LocalWarpParams, or zero.
    warp: u32,
}

/// The motion of all blocks of a frame.
#[derive(Clone, Debug, Default)]
pub struct FrameMotion {
    pub field: MotionField,
    /// In the order of [`ParsedFrame::blocks`].
    pub blocks: Vec<BlockMotion>,
    warps: Vec<[WarpParams; 2]>,
}

impl FrameMotion {
    /// LocalWarpParams of a block, if its motion mode uses them.
    pub fn warp_params(&self, block: usize) -> Option<&[WarpParams; 2]> {
        self.warps.get((self.blocks[block].warp as usize).wrapping_sub(1))
    }

    /// get_tip_cand(): the motion vectors to both references at a position in a TIP
    /// block, in 4x4 units.
    pub fn tip_mvs(&self, frame: &CodedFrame, block: usize, row: usize, col: usize) -> [Mv; 2] {
        let b = &frame.parsed.blocks[block];
        let (base_row, base_col) = (usize::from(b.mi_row), usize::from(b.mi_col));
        let shift = if tip_uses_16x16(&frame.sequence, b.size) { 2 } else { 1 };
        let row8 = (base_row + ((row - base_row) >> shift << shift)) / 2;
        let col8 = (base_col + ((col - base_col) >> shift << shift)) / 2;
        let last = |mi: u32| (mi as usize / 2) - 1;
        let row8 = row8.min(last(frame.header.mi_rows));
        let col8 = col8.min(last(frame.header.mi_cols));
        let mv = self.blocks[block].mvs[0];
        self.field.tip_mvs(row8, col8).map(|projected| {
            std::array::from_fn(|c| (projected[c] + mv[c]).clamp(-MV_LIMIT, MV_LIMIT))
        })
    }
}

/// TipSizes16x16: whether a TIP block is predicted in parts of 16x16 samples
/// instead of 8x8.
pub fn tip_uses_16x16(seq: &SequenceHeader, size: BlockSize) -> bool {
    if seq.enable_tip_refinemv {
        size == BlockSize::B256X256
    } else {
        size.w4().min(size.h4()) >= 4
    }
}

/// Motion of an 8x8 block that later frames can use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedMv {
    /// SavedRefFrames
    pub refs: [i8; 2],
    /// SavedMvs, after uncompression_mv()
    pub mvs: [[i16; 2]; 2],
}

pub type SavedMotion = Grid<SavedMv>;

/// An entry of RefMvBankParams.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BankEntry {
    refs: [i8; 2],
    mvs: [Mv; 2],
    cwp: i8,
}

/// get_rmb_list_index()
fn bank_index(refs: [i8; 2]) -> usize {
    match refs {
        [r, NONE] if r <= 5 => r as usize,
        [0, 0] => 6,
        [0, 1] => 7,
        _ => 8,
    }
}

/// Moves an entry to the end of a bank or adds it there.
fn update_bank<T: Copy>(bank: &mut Vec<T>, new: T, same: impl Fn(&T) -> bool) {
    if let Some(i) = bank.iter().position(same) {
        bank[i..].rotate_left(1);
        return;
    }
    if bank.len() == BANK_SIZE {
        bank.remove(0);
    }
    bank.push(new);
}

/// mv_clamp_to_integer()
fn clamp_to_integer(v: i32) -> i32 {
    match v {
        v if v < -MV_LIMIT => -(1 << 16) + 8,
        v if v > MV_LIMIT => (1 << 16) - 8,
        v => v,
    }
}

struct Deriver<'a> {
    frame: &'a CodedFrame,
    header: &'a InterHeader,
    motion: FrameMotion,
    trajectories: Trajectories<'a>,
    mi_rows: usize,
    mi_cols: usize,
    /// Superblock size in 4x4 units.
    sb4: usize,
    tile_rows: Range<usize>,
    tile_cols: Range<usize>,
    /// RefMvBankParams, the oldest entry first.
    mv_banks: [Vec<BankEntry>; 9],
    /// WarpBankParams for each reference
    warp_banks: [Vec<WarpParams>; REFS_PER_FRAME],
    /// WarpBankHits, RefMvBankHits, RefMvRemainHits, RefMvUnitHits
    warp_hits: u32,
    mv_hits: u32,
    remaining_hits: u32,
    unit_hits: u32,
}

/// Derives the motion of all blocks. `saved` returns the stored motion of a reference of
/// the frame. It is only called for those that matter.
pub fn derive_motion<'s>(
    frame: &CodedFrame,
    saved: impl Fn(usize) -> Option<&'s SavedMotion>,
) -> Result<FrameMotion> {
    if frame.header.inter.is_none() && frame.header.intrabc.is_none() {
        return Ok(FrameMotion::default());
    }
    let mut motion = FrameMotion::default();
    motion.blocks.reserve(frame.parsed.blocks.len());
    // Intra block copy uses nothing of the header for inter frames.
    let empty = InterHeader::default();
    let header = frame.header.inter.as_ref().unwrap_or(&empty);
    let mut trajectories = Trajectories::default();
    if frame.header.inter.is_some() {
        (motion.field, trajectories) = field::estimate(frame, saved);
    }
    let mut deriver = Deriver {
        frame,
        header,
        motion,
        trajectories,
        mi_rows: frame.header.mi_rows as usize,
        mi_cols: frame.header.mi_cols as usize,
        sb4: 1 << frame.header.superblock_size.mi_log2(),
        tile_rows: 0..0,
        tile_cols: 0..0,
        mv_banks: Default::default(),
        warp_banks: Default::default(),
        warp_hits: 0,
        mv_hits: 0,
        remaining_hits: 0,
        unit_hits: 0,
    };
    let mut superblock = None;
    for (index, block) in frame.parsed.blocks.iter().enumerate() {
        let (row, col) = (usize::from(block.mi_row), usize::from(block.mi_col));
        let current = (row / deriver.sb4, col / deriver.sb4);
        if superblock != Some(current) {
            superblock = Some(current);
            deriver.start_superblock(index, current.0 * deriver.sb4, current.1 * deriver.sb4);
        }
        if !frame.parsed.active.at(row / 16, col / 16) {
            // The motion vector is zero, and the banks do not change.
            deriver.motion.blocks.push(BlockMotion { cwp: block.inter.cwp, ..Default::default() });
            continue;
        }
        let motion = if block.is_inter { deriver.derive(index)? } else { BlockMotion::default() };
        deriver.motion.blocks.push(motion);
        deriver.update_banks(index);
    }
    Ok(deriver.motion)
}

impl Deriver<'_> {
    /// Resets the banks and fills them from the superblock above; see
    /// clear_left_context() and reset_refmv_bank().
    fn start_superblock(&mut self, index: usize, row: usize, col: usize) {
        let h = &self.frame.header;
        let tile = h.tiles.containing(row, col);
        [self.tile_rows, self.tile_cols] = h.tiles.bounds(tile, h.mi_rows, h.mi_cols);
        if col == self.tile_cols.start {
            self.mv_banks.iter_mut().for_each(Vec::clear);
            self.warp_banks.iter_mut().for_each(Vec::clear);
        }
        (self.warp_hits, self.mv_hits) = (0, 0);
        (self.remaining_hits, self.unit_hits) = (0, 0);
        if row == self.tile_rows.start || h.inter.is_none() {
            return;
        }
        debug_assert!(index > 0);
        let parsed = &self.frame.parsed;
        let (mut hits, mut at) = (0, col);
        while at < self.mi_cols.min(col + self.sb4) && hits < 4 {
            let above = parsed.block_map[0].at(row - 1, at & !1) as usize;
            let block = &parsed.blocks[above];
            if block.is_inter {
                hits += 1;
                self.add_to_mv_bank(block, above);
                if let Some(&params) = self.motion.warp_params(above) {
                    self.add_to_warp_bank(block.inter.ref_frame, params, 1);
                }
            }
            at += block.size.w4();
        }
    }

    /// The end of decode_block()
    fn update_banks(&mut self, index: usize) {
        let block = &self.frame.parsed.blocks[index];
        if let Some(&params) = self.motion.warp_params(index) {
            let compound = is_reference(block.inter.ref_frame[1]);
            self.add_to_warp_bank(block.inter.ref_frame, params, 1 + usize::from(compound));
        }
        if !self.frame.sequence.enable_refmvbank || self.mv_hits >= MAX_BANK_HITS || !block.has_luma
        {
            return;
        }
        // update_ref_mv_count()
        let unit4 = self.sb4 >> 3;
        let units = (block.size.w4() / unit4).max(1) * (block.size.h4() / unit4).max(1);
        let (row, col) = (usize::from(block.mi_row), usize::from(block.mi_col));
        if row % self.sb4 == 0 && col % self.sb4 == 0 {
            (self.remaining_hits, self.unit_hits) = (units.max(4) as u32, 0);
        } else if row % unit4 == 0 && col % unit4 == 0 {
            (self.remaining_hits, self.unit_hits) = (self.remaining_hits + units as u32, 0);
        }
        if block.is_inter && self.remaining_hits > 0 && self.unit_hits < 16 {
            self.remaining_hits -= 1;
            self.unit_hits += 1;
            self.add_to_mv_bank(block, index);
        }
    }

    fn add_to_mv_bank(&mut self, block: &Block, index: usize) {
        self.mv_hits += 1;
        let BlockMotion { mut mvs, cwp, .. } = self.motion.blocks[index];
        let mut refs = block.inter.ref_frame;
        if !is_reference(refs[1]) {
            (refs[1], mvs[1]) = (NONE, [0; 2]);
        }
        let new = BankEntry { refs, mvs, cwp };
        let same = |old: &BankEntry| (old.refs, old.mvs) == (refs, mvs);
        update_bank(&mut self.mv_banks[bank_index(refs)], new, same);
    }

    fn add_to_warp_bank(&mut self, refs: [i8; 2], params: [WarpParams; 2], lists: usize) {
        for list in 0..lists {
            if self.warp_hits >= MAX_BANK_HITS {
                return;
            }
            self.warp_hits += 1;
            let new = params[list];
            let bank = &mut self.warp_banks[refs[list] as usize];
            update_bank(bank, new, |old| old[2..] == new[2..]);
        }
    }

    /// The motion vector of a block with intra block copy.
    fn derive_copy(&self, target: &Target, intrabc: &IntraBc) -> BlockMotion {
        let m = &self.frame.parsed.blocks[target.index].inter;
        let mut mv = self.find_candidates(target).candidates[usize::from(m.drl[0])].mvs[0];
        if intrabc.has_mvd {
            if intrabc.precision < 4 {
                mv = lower_precision(mv, intrabc.precision);
            }
            mv = std::array::from_fn(|c| clamp_to_integer(mv[c] + m.mvd[0][c]));
        }
        BlockMotion { mvs: [mv, [0; 2]], cwp: m.cwp, warp: 0 }
    }

    /// find_mv_stack(), assign_mv() and the warp model of an inter block.
    fn derive(&mut self, index: usize) -> Result<BlockMotion> {
        let block = &self.frame.parsed.blocks[index];
        let (m, mode) = (&block.inter, block.y_mode);
        let area = Area { row: block.mi_row.into(), col: block.mi_col.into(), size: block.size };
        let compound = is_reference(m.ref_frame[1]);
        let [first, second] = m.ref_frame;
        let mut target = Target {
            index,
            area,
            refs: [first, if compound { second } else { NONE }],
            skip_mode: m.skip_mode,
            compound,
            derive_warps: !m.skip_mode
                && !compound
                && first != TIP
                && block.size.w4().min(block.size.h4()) >= 2,
        };
        if let Some(intrabc) = &m.intrabc {
            target.derive_warps = false;
            return Ok(self.derive_copy(&target, intrabc));
        }
        let drl = m.drl.map(usize::from);
        let two_stacks = m.has_second_drl(mode, self.header);
        if two_stacks {
            target.compound = false;
            target.refs = [first, NONE];
        }
        let stack = self.find_candidates(&target);
        let mut candidate = stack.candidates[drl[0]];
        if two_stacks {
            target.refs[0] = second;
            candidate.mvs[1] = self.find_candidates(&target).candidates[drl[1]].mvs[0];
        }

        // assign_mv()
        let mut base = 0;
        let mut distances = [0; 2];
        if mode == JOINT_NEWMV {
            base = usize::from(m.joint_base_list(self.header));
            distances = m.ref_frame.map(|r| self.header.frame_distance[r as usize]);
        }
        let mut mvs = [[0; 2]; 2];
        for list in 0..1 + usize::from(compound) {
            let has_mvd = match mode {
                NEWMV | WARP_NEWMV | NEW_NEWMV => true,
                NEW_NEARMV => list == 0,
                NEAR_NEWMV => list == 1,
                JOINT_NEWMV => list == base,
                WARPMV => m.warpmv_with_mvd,
                _ => false,
            };
            let mut predicted = match mode {
                GLOBALMV | GLOBAL_GLOBALMV => stack.global_mvs[list],
                WARPMV => {
                    let precision = if m.warpmv_with_mvd { self.header.mv_precision } else { 6 };
                    self.warp_mv(&stack.warps[usize::from(m.warp_idx)], area, precision)
                }
                _ => candidate.mvs[list],
            };
            if has_mvd && !m.warpmv_with_mvd && m.mv_precision < 4 && !m.use_amvd {
                predicted = lower_precision(predicted, m.mv_precision);
            }
            let mut mvd = if has_mvd { m.mvd[list] } else { [0; 2] };
            if mode == JOINT_NEWMV && list != base {
                mvd = joint_mvd(m, distances, base);
            }
            mvs[list] = std::array::from_fn(|c| clamp_to_integer(predicted[c] + mvd[c]));
        }
        let cwp = if m.skip_mode { candidate.cwp } else { m.cwp };

        let refs = [first, second];
        let params = match m.motion_mode {
            motion_mode::DELTAWARP => {
                Some([self.delta_warp(m, &stack, area, mvs[0]), DEFAULT_WARP_PARAMS])
            }
            motion_mode::LOCALWARP => {
                let mut params = [DEFAULT_WARP_PARAMS; 2];
                for list in 0..1 + usize::from(compound) {
                    let samples = self.warp_samples(&target, refs[list]);
                    params[list] = warp::fit(&samples, area, mvs[list]);
                }
                Some(params)
            }
            motion_mode::EXTENDWARP => {
                let params = self.extended_warp(&target, candidate.offset, mvs[0])?;
                Some([params, DEFAULT_WARP_PARAMS])
            }
            _ => None,
        };
        let warp = params.map_or(0, |params| {
            self.motion.warps.push(params);
            self.motion.warps.len() as u32
        });
        Ok(BlockMotion { mvs, cwp, warp })
    }

    /// read_warp_delta()
    fn delta_warp(&self, m: &InterBlock, stack: &stack::Stack, area: Area, mv: Mv) -> WarpParams {
        let mut params = stack.warps[usize::from(m.warp_idx)].map(i64::from);
        if let Some(delta) = m.warp_delta {
            for i in 0..4 {
                params[i + 2] += i64::from(delta[i]);
            }
            if !(self.frame.sequence.enable_six_param_warp_delta && m.warp_idx == 1) {
                (params[4], params[5]) = (-params[3], params[2]);
            }
        }
        warp::with_translation(&params, area, mv)
    }

    /// Find warp samples process, section 7.12.3.
    fn warp_samples(&self, target: &Target, reference: i8) -> Vec<warp::Sample> {
        let Area { row, col, size } = target.area;
        let (h4, w4) = (size.h4() as i32, size.w4() as i32);
        let border = row % self.sb4 as i32 == 0;
        let mut samples = Vec::new();
        let mut add = |at: (i32, i32)| {
            let Some((index, near)) = self.decoded(target, at.0, at.1) else { return };
            for list in 0..2 {
                if near.inter.ref_frame[list] == reference && samples.len() < 8 {
                    let area =
                        Area { row: near.mi_row.into(), col: near.mi_col.into(), size: near.size };
                    let from = area.center().map(|v| v * 8);
                    let mv = self.motion.blocks[index].mvs[list];
                    samples.push([from, [from[0] + mv[0], from[1] + mv[1]]]);
                }
            }
        };
        // above_sample_stored(): of a superblock row above only every second column.
        let above_stored = |delta: i32| {
            let Some(near) = self.block_in_tile(row - 1, col + delta) else { return false };
            !border
                || (col + delta) % 2 == 0
                || near.size.w4() > 1 && col + delta + 1 < self.mi_cols as i32
        };
        let (mut top_left, mut top_right) = (true, true);
        if let Some(near) = self.block_in_tile(row - 1, col) {
            let mut i = i32::from(near.mi_col) - col;
            top_left &= i >= 0;
            let rest = self.mi_cols as i32 - col;
            while i < w4.min(rest) {
                if above_stored(i) {
                    add((row - 1, col + i));
                }
                i += self.block_in_tile(row - 1, col + i).map_or(w4, |b| b.size.w4() as i32);
            }
            top_right = i == w4 && i < rest;
        }
        if let Some(near) = self.block_in_tile(row, col - 1) {
            let mut i = i32::from(near.mi_row) - row;
            top_left &= i >= 0;
            while i < h4.min(self.mi_rows as i32 - row) {
                add((row + i, col - 1));
                i += self.block_in_tile(row + i, col - 1).map_or(h4, |b| b.size.h4() as i32);
            }
        }
        if top_left && above_stored(-1) {
            add((row - 1, col - 1));
        }
        if top_right && w4 <= 16 && above_stored(w4) {
            add((row - 1, col + w4));
        }
        samples
    }

    /// The extend warp estimation process, section 7.13.3.24.
    fn extended_warp(&self, target: &Target, offset: [i32; 2], mv: Mv) -> Result<WarpParams> {
        let Area { row, col, size } = target.area;
        let mut at = offset;
        if offset[0] != -1 && offset[1] != -1 {
            // ExtendDeltaRow and ExtendDeltaCol, section 7.11.4.
            let (h4, w4) = (size.h4() as i32, size.w4() as i32);
            let border = row % self.sb4 as i32 == 0;
            let odd = if border { col & 1 } else { 0 };
            let last = if border { (w4 - 2).max(0) } else { w4 - 1 };
            let places = [[h4 - 1, -1], [-1, last - odd], [0, -1], [-1, -odd]];
            let count = if w4 >= if border { 4 } else { 2 } { 4 } else { 3 };
            let matches = |&[r, c]: &[i32; 2]| {
                let near = self.decoded(target, row + r, col + c);
                near.is_some_and(|(_, b)| b.is_inter && b.inter.ref_frame.contains(&target.refs[0]))
            };
            let place = places[..count].iter().copied().find(matches);
            at = place.ok_or(Error::Invalid("extended warp without a neighbor"))?;
        }
        let near = self.decoded(target, row + at[0], col + at[1]);
        let (index, near) = near.ok_or(Error::Invalid("extended warp without a neighbor"))?;
        let list = usize::from(near.inter.ref_frame[0] != target.refs[0]);
        let params = if let Some(params) = self.motion.warp_params(index) {
            params[0]
        } else if self.uses_global_warp(near, list) {
            self.header.gm_params[near.inter.ref_frame[list] as usize]
        } else {
            let mv = self.motion.blocks[index].mvs[list];
            let mut params = DEFAULT_WARP_PARAMS;
            (params[0], params[1]) = (mv[1] << 13, mv[0] << 13);
            params
        };
        Ok(warp::extend(&params, at[0] == -1 && at[1] >= 0, target.area, mv))
    }
}

/// The difference for the list of a JOINT_NEWMV block that is not coded.
fn joint_mvd(m: &InterBlock, distances: [i32; 2], base: usize) -> Mv {
    let same_side = distances[0] * distances[1] > 0;
    let (first, second) = (distances[base].abs(), distances[1 - base].abs());
    let mut mvd = project(m.mvd[base], if same_side { second } else { -second }, first);
    let mode = usize::from(m.jmvd_scale_mode);
    if m.use_amvd {
        mvd = mvd.map(|v| [v, v * 2, v / 2][mode.min(2)]);
    } else if mode > 0 {
        let c = (mode - 1) & 1;
        mvd[c] = if mode <= 2 { mvd[c] * 2 } else { mvd[c] / 2 };
    }
    mvd
}

/// Whether the prediction can change the motion vectors that are stored for later
/// frames, so that [`save_motion`] needs the refined ones.
pub fn stores_refined_mvs(frame: &CodedFrame, block: &Block) -> bool {
    let Some(header) = &frame.header.inter else { return false };
    let m = &block.inter;
    if m.ref_frame[0] == TIP {
        return header.tip.weight == InterBlock::CWP_EQUAL.into()
            && frame.sequence.enable_tip_refinemv
            && header.num_future_refs > 0
            && header.num_past_refs > 0;
    }
    is_reference(m.ref_frame[1])
        && (m.use_optflow && allows_optflow(header, m.ref_frame)
            || m.use_refinemv && m.compound_type == CompoundType::Average)
}

/// opfl_allowed_for_refs(), for two references that are not TIP.
pub fn allows_optflow(header: &InterHeader, refs: [i8; 2]) -> bool {
    let [a, b] = refs.map(|r| r as usize);
    header.allows_adaptation(a)
        && header.allows_adaptation(b)
        && (header.frame_distance[a] <= 0) != (header.frame_distance[b] <= 0)
}

/// The motion field motion vector storage process, section 7.22, for the whole
/// frame. `refined` returns the refined motion vectors at a position in 4x4 units.
pub fn save_motion(
    frame: &CodedFrame,
    motion: &FrameMotion,
    refined: impl Fn(usize, usize) -> [Mv; 2],
) -> SavedMotion {
    let (rows, cols) = (frame.header.mi_rows as usize / 2, frame.header.mi_cols as usize / 2);
    const NO_MOTION: SavedMv = SavedMv { refs: [NONE; 2], mvs: [[0; 2]; 2] };
    let mut saved = Grid::new(rows, cols, NO_MOTION);
    let Some(header) = &frame.header.inter else { return saved };
    if !frame.sequence.enable_ref_frame_mvs {
        return saved;
    }
    let closest = header.closest.map(|c| c.map_or(NONE, |c| c as i8));
    let tip_refs = [closest[0], if header.tip.weight == 16 { NONE } else { closest[1] }];
    if header.tip.mode == TipFrameMode::AsOutput {
        for row8 in 0..rows {
            for col8 in 0..cols {
                let mvs = refined(row8 * 2, col8 * 2);
                saved.set(row8, col8, pack(header, tip_refs, mvs));
            }
        }
        return saved;
    }
    for (index, b) in frame.parsed.blocks.iter().enumerate() {
        if !b.is_inter {
            // Several small blocks can share an entry; the last one counts.
            if b.has_luma && b.size.w4().min(b.size.h4()) == 1 {
                let size = (b.size.h4().div_ceil(2), b.size.w4().div_ceil(2));
                saved.fill((usize::from(b.mi_row) / 2, usize::from(b.mi_col) / 2), size, NO_MOTION);
            }
            continue;
        }
        let m = &b.inter;
        let tip = m.ref_frame[0] == TIP;
        let is_refined = stores_refined_mvs(frame, b);
        let (row, col) = (usize::from(b.mi_row), usize::from(b.mi_col));
        let mask = match m.compound_type {
            CompoundType::Wedge { index, sign } if is_reference(m.ref_frame[1]) => {
                Some(wedge_mask(b.size.width(), b.size.height(), index.into(), sign))
            }
            _ => None,
        };
        for r in (0..b.size.h4()).step_by(2) {
            for c in (0..b.size.w4()).step_by(2) {
                let (row4, col4) = (row + r, col + c);
                if row4 >= rows * 2 || col4 >= cols * 2 {
                    continue;
                }
                let mut refs = if tip { tip_refs } else { m.ref_frame };
                if let Some(mask) = &mask {
                    let at = |i: usize| (r * 4 + i / 8) * b.size.width() + c * 4 + i % 8;
                    if (0..64).filter(|&i| mask[at(i)] > 60).count() >= 60 {
                        refs[1] = NONE;
                    } else if (0..64).filter(|&i| mask[at(i)] < 4).count() >= 60 {
                        refs[0] = NONE;
                    }
                }
                let warp_mv =
                    |params| warp::mv_at(params, row4 as i32 * 4 + 4, col4 as i32 * 4 + 4, 0);
                let mvs = if is_refined {
                    refined(row4, col4)
                } else if tip {
                    motion.tip_mvs(frame, index, row4, col4)
                } else {
                    [0, 1].map(|list| match motion.warp_params(index) {
                        _ if !(0..TIP).contains(&refs[list]) => [0; 2],
                        Some(params) if !header.force_integer_mv => warp_mv(&params[list]),
                        _ if matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV)
                            && header.gm_warped[refs[list] as usize]
                            && b.size.w4().min(b.size.h4()) >= 2
                            && !header.force_integer_mv =>
                        {
                            warp_mv(&header.gm_params[refs[list] as usize])
                        }
                        _ => motion.blocks[index].mvs[list],
                    })
                };
                saved.set(row4 / 2, col4 / 2, pack(header, refs, mvs));
            }
        }
    }
    saved
}

/// Drops motion vectors that are too long, orders the others by their reference
/// and reduces their precision.
fn pack(header: &InterHeader, refs: [i8; 2], mvs: [Mv; 2]) -> SavedMv {
    let usable = |list: usize| {
        is_reference(refs[list]) && mvs[list].iter().all(|v| v.abs() <= field::STORED_LIMIT)
    };
    let list = |i: usize| (refs[i], mvs[i]);
    let pair = match (usable(0), usable(1)) {
        (false, false) => [(NONE, [0; 2]); 2],
        (true, false) => [list(0); 2],
        (false, true) => [list(1); 2],
        (true, true) => {
            let distance = |i: usize| header.signed_distance(refs[i] as usize);
            let hint = |i: usize| header.order_hints[refs[i] as usize];
            // Distances are positive for frames before the current one.
            let (a, b) = (distance(0), distance(1));
            let swap = if a > 0 && b > 0 || a < 0 && b < 0 {
                relative_dist(hint(0), hint(1)) < 0
            } else {
                a < 0 && b > 0
            };
            if swap {
                [list(1), list(0)]
            } else {
                [list(0), list(1)]
            }
        }
    };
    SavedMv { refs: pair.map(|p| p.0), mvs: pair.map(|p| p.1.map(reduce_precision)) }
}

/// uncompression_mv(compression_mv()): keeps five significant bits.
fn reduce_precision(v: i32) -> i16 {
    let shift = (31 - (v.unsigned_abs() | 1).leading_zeros()).saturating_sub(4);
    let magnitude = v.abs() >> shift << shift;
    (magnitude * v.signum()) as i16
}
