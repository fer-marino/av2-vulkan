//! Motion vectors and warp models of inter blocks.
//!
//! This runs after the symbols of a frame are parsed, because it needs the final
//! motion of the reference frames, and before its samples are predicted.
mod candidates;
mod field;
mod stack;
mod warp;

use crate::{inter_mode::*, motion_mode, ref_frame::*, *};
use av2_dsp::inter::wedge_mask;
pub use candidates::{MotionCandidates, Moved, warp_with};
pub use field::MotionField;
use field::{Trajectories, project};
use stack::{Target, lower_precision};
use std::{
    ops::Range,
    sync::{LazyLock, OnceLock},
};
use warp::Area;
pub use warp::{Shear, warp_mv_floor};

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

/// The motion of all blocks of a frame, as far as it is known. Several threads can use it
/// while another one adds to it.
#[derive(Clone, Debug, Default)]
pub struct FrameMotion {
    pub field: MotionField,
    /// In the order of [`ParsedFrame::blocks`].
    blocks: Vec<OnceLock<BlockMotion>>,
    warps: Vec<OnceLock<[WarpParams; 2]>>,
    /// Ranges of the blocks in each slice, one for each tile there.
    slices: Vec<Vec<Range<usize>>>,
}

/// Number of rows of a slice in 4x4 units. The motion of a slice depends only on the same
/// rows of the stored motion of earlier frames, so that several frames can be derived at
/// the same time. This is the size of the largest superblock.
pub const SLICE_ROWS: usize = 64;
/// The same in 8x8 units.
const SLICE_ROWS8: usize = SLICE_ROWS / 2;

/// Rows of [`SavedMotion`].
#[derive(Clone, Copy, Debug)]
pub struct SavedRows<'a> {
    pub motion: &'a SavedMotion,
    /// The row of the frame where `motion` starts, in 8x8 units.
    pub first: usize,
}

impl<'a> SavedRows<'a> {
    fn row(&self, row8: usize) -> &'a [SavedMv] {
        self.motion.row(row8 - self.first)
    }
}

impl FrameMotion {
    /// Number of slices of [`SLICE_ROWS`].
    pub fn slice_count(&self) -> usize {
        self.slices.len()
    }

    /// The blocks of a slice, tile by tile.
    pub fn blocks_in(&self, slice: usize) -> impl Iterator<Item = usize> + '_ {
        self.slices.get(slice).into_iter().flatten().cloned().flatten()
    }

    /// The motion of a block, or zero while it is unknown.
    pub fn block(&self, index: usize) -> BlockMotion {
        self.blocks.get(index).and_then(OnceLock::get).copied().unwrap_or_default()
    }

    /// LocalWarpParams of a block, if its motion mode uses them.
    pub fn warp_params(&self, block: usize) -> Option<&[WarpParams; 2]> {
        self.warps.get((self.block(block).warp as usize).wrapping_sub(1))?.get()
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
        let mv = self.block(block).mvs[0];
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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct BankEntry {
    refs: [i8; 2],
    mvs: [Mv; 2],
    cwp: i8,
}

/// Fixed-capacity stack-allocated bank preserving insertion order (oldest first).
#[derive(Clone, Copy)]
struct SmallBank<T: Copy + Default, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> Default for SmallBank<T, N> {
    fn default() -> Self {
        Self { items: [T::default(); N], len: 0 }
    }
}

impl<T: Copy + Default, const N: usize> SmallBank<T, N> {
    fn clear(&mut self) {
        self.len = 0;
    }

    fn iter(&self) -> std::slice::Iter<'_, T> {
        self.items[..self.len].iter()
    }

    /// Moves a matching entry to the end of the bank or appends it (evicting the oldest).
    fn update(&mut self, new: T, same: impl Fn(&T) -> bool) {
        if let Some(i) = self.items[..self.len].iter().position(same) {
            self.items[i..self.len].rotate_left(1);
            return;
        }
        if self.len == N {
            self.items.rotate_left(1);
            self.items[N - 1] = new;
        } else {
            self.items[self.len] = new;
            self.len += 1;
        }
    }
}

/// get_rmb_list_index()
fn bank_index(refs: [i8; 2]) -> usize {
    match refs {
        [r, NONE] if (0..=5).contains(&r) => r as usize,
        [0, 0] => 6,
        [0, 1] => 7,
        _ => 8,
    }
}

/// mv_clamp_to_integer()
fn clamp_to_integer(v: i32) -> i32 {
    match v {
        v if v < -MV_LIMIT => -(1 << 16) + 8,
        v if v > MV_LIMIT => (1 << 16) - 8,
        v => v,
    }
}

/// Derives the motion of all blocks. `saved` returns the stored motion of a reference of
/// the frame. It is only called for those that matter.
pub fn derive_motion<'s>(
    frame: &'s CodedFrame,
    saved: impl Fn(usize) -> Option<&'s SavedMotion>,
) -> Result<FrameMotion> {
    let deriver = MotionDeriver::new(frame);
    let mut blocks = BlockDeriver::new(&deriver);
    for slice in 0..deriver.motion.slice_count() {
        deriver.project(slice, |i| Some(SavedRows { motion: saved(i)?, first: 0 }));
        blocks.derive(slice)?;
    }
    Ok(deriver.motion)
}

/// Derives only the motion of the blocks with intra block copy, which needs nothing of other
/// frames. That of all other blocks stays unknown.
pub fn derive_copies(frame: &CodedFrame) -> Result<FrameMotion> {
    let deriver = MotionDeriver::for_copies(frame);
    let mut blocks = BlockDeriver { only_copies: true, ..BlockDeriver::new(&deriver) };
    for slice in 0..deriver.motion.slice_count() {
        blocks.derive(slice)?;
    }
    Ok(deriver.motion)
}

/// The motion of a frame while it is derived slice by slice. Several threads can share it.
pub struct MotionDeriver<'a> {
    frame: &'a CodedFrame,
    header: &'a InterHeader,
    motion: FrameMotion,
    trajectories: Trajectories<'a>,
}

impl<'a> MotionDeriver<'a> {
    pub fn new(frame: &'a CodedFrame) -> Self {
        let mut new = Self::for_copies(frame);
        if frame.header.inter.is_some() {
            (new.motion.field, new.trajectories) = field::start(frame);
        }
        new
    }

    /// Without the motion field.
    fn for_copies(frame: &'a CodedFrame) -> Self {
        // Intra block copy uses nothing of the header for inter frames.
        static EMPTY: LazyLock<InterHeader> = LazyLock::new(InterHeader::default);
        let header = frame.header.inter.as_ref().unwrap_or(&EMPTY);
        let mut motion = FrameMotion::default();
        let mi_rows = frame.header.mi_rows as usize;
        motion.slices = vec![Vec::new(); mi_rows.div_ceil(SLICE_ROWS)];
        if frame.has_motion() {
            let blocks = &frame.parsed.blocks;
            motion.blocks = vec![OnceLock::new(); blocks.len()];
            let may_warp = |b: &&Block| b.is_inter && b.inter.motion_mode >= motion_mode::LOCALWARP;
            motion.warps = vec![OnceLock::new(); blocks.iter().filter(may_warp).count()];
            let mut start = 0;
            let slice_of = |block: &Block| usize::from(block.mi_row) / SLICE_ROWS;
            for run in blocks.chunk_by(|a, b| slice_of(a) == slice_of(b)) {
                motion.slices[slice_of(&run[0])].push(start..start + run.len());
                start += run.len();
            }
        }
        Self { frame, header, motion, trajectories: Trajectories::default() }
    }

    /// The motion so far.
    pub fn motion(&self) -> &FrameMotion {
        &self.motion
    }

    /// Computes the motion field of a slice, which must happen before its blocks are derived.
    /// `saved` returns the rows of the slice of the stored motion of a reference of the
    /// frame. It is only called for the references that matter.
    pub fn project(&self, slice: usize, saved: impl Fn(usize) -> Option<SavedRows<'a>>) {
        self.motion.field.add_slice(self.header, &self.trajectories, slice, saved);
    }

    /// Does work ahead that the blocks of a slice probably need, until `stop` returns true.
    /// `part` gives where to start: at the first of so many equal parts of the slice. The
    /// work ends where the next part starts.
    pub fn prepare(
        &self,
        slice: usize,
        (part, count): (usize, usize),
        mut stop: impl FnMut() -> bool,
    ) {
        let blocks = || self.motion.blocks_in(slice);
        let total = blocks().count();
        let (start, end) = (total * part / count, total * (part + 1) / count);
        for index in blocks().skip(start).take(end - start) {
            let block = &self.frame.parsed.blocks[index];
            if !block.is_inter || !(0..TIP).contains(&block.inter.ref_frame[0]) {
                continue;
            }
            if stop() {
                return;
            }
            // The first temporal candidate. Few blocks need others.
            let Some((down, across)) = stack::last_temporal_offset(block.size) else { continue };
            let row = usize::from(block.mi_row) + down;
            let col = usize::from(block.mi_col) + across;
            self.trajectories.prepare(&self.motion.field, row / 2, col / 2);
        }
    }
}

type MvBanks = [SmallBank<BankEntry, BANK_SIZE>; 9];
type WarpBanks = [SmallBank<WarpParams, BANK_SIZE>; REFS_PER_FRAME];

/// Derives the motion of the blocks of a frame one after the other.
pub struct BlockDeriver<'d, 'a> {
    frame: &'d CodedFrame,
    header: &'d InterHeader,
    motion: &'d FrameMotion,
    trajectories: &'d Trajectories<'a>,
    warp_count: usize,
    /// See [`derive_copies`].
    only_copies: bool,
    mi_rows: usize,
    mi_cols: usize,
    /// Superblock size in 4x4 units.
    sb4: usize,
    tile_rows: Range<usize>,
    tile_cols: Range<usize>,
    /// RefMvBankParams, the oldest entry first.
    mv_banks: MvBanks,
    /// WarpBankParams for each reference
    warp_banks: WarpBanks,
    /// WarpBankHits, RefMvBankHits, RefMvRemainHits, RefMvUnitHits
    warp_hits: u32,
    mv_hits: u32,
    remaining_hits: u32,
    unit_hits: u32,
}

impl<'d, 'a> BlockDeriver<'d, 'a> {
    pub fn new(deriver: &'d MotionDeriver<'a>) -> Self {
        let MotionDeriver { frame, header, motion, trajectories } = deriver;
        Self::of(frame, header, motion, trajectories)
    }

    fn of(
        frame: &'d CodedFrame,
        header: &'d InterHeader,
        motion: &'d FrameMotion,
        trajectories: &'d Trajectories<'a>,
    ) -> Self {
        Self {
            frame,
            header,
            motion,
            trajectories,
            warp_count: 0,
            only_copies: false,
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
        }
    }

    /// Derives the blocks of a slice. Those of all earlier slices must be complete.
    pub fn derive(&mut self, slice: usize) -> Result<()> {
        let (frame, motion) = (self.frame, self.motion);
        for run in &motion.slices[slice] {
            let mut superblock = None;
            for index in run.clone() {
                let block = &frame.parsed.blocks[index];
                let (row, col) = (usize::from(block.mi_row), usize::from(block.mi_col));
                let sb4 = self.sb4;
                let current = (row / sb4, col / sb4);
                if superblock != Some(current) {
                    superblock = Some(current);
                    self.start_superblock(index, current.0 * sb4, current.1 * sb4);
                }
                if !frame.parsed.active.at(row / 16, col / 16) {
                    // The motion vector is zero, and the banks do not change.
                    let own = BlockMotion { cwp: block.inter.cwp, ..BlockMotion::default() };
                    motion.blocks[index].get_or_init(|| own);
                    continue;
                }
                if block.is_inter && (!self.only_copies || block.inter.intrabc.is_some()) {
                    let own = self.derive_block(index)?;
                    motion.blocks[index].get_or_init(|| own);
                }
                self.update_banks(index);
            }
        }
        Ok(())
    }

    /// Resets the banks and fills them from the superblock above; see
    /// clear_left_context() and reset_refmv_bank().
    fn start_superblock(&mut self, index: usize, row: usize, col: usize) {
        let h = &self.frame.header;
        let tile = h.tiles.containing(row, col);
        [self.tile_rows, self.tile_cols] = h.tiles.bounds(tile, h.mi_rows, h.mi_cols);
        if col == self.tile_cols.start {
            self.mv_banks.iter_mut().for_each(SmallBank::clear);
            self.warp_banks.iter_mut().for_each(SmallBank::clear);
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
        self.update_warp_bank(index);
        let block = &self.frame.parsed.blocks[index];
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

    fn update_warp_bank(&mut self, index: usize) {
        if let Some(&params) = self.motion.warp_params(index) {
            let refs = self.frame.parsed.blocks[index].inter.ref_frame;
            self.add_to_warp_bank(refs, params, 1 + usize::from(is_reference(refs[1])));
        }
    }

    fn add_to_mv_bank(&mut self, block: &Block, index: usize) {
        self.mv_hits += 1;
        let BlockMotion { mut mvs, cwp, .. } = self.motion.block(index);
        let mut refs = block.inter.ref_frame;
        if !is_reference(refs[1]) {
            (refs[1], mvs[1]) = (NONE, [0; 2]);
        }
        let new = BankEntry { refs, mvs, cwp };
        let same = |old: &BankEntry| (old.refs, old.mvs) == (refs, mvs);
        self.mv_banks[bank_index(refs)].update(new, same);
    }

    fn add_to_warp_bank(&mut self, refs: [i8; 2], params: [WarpParams; 2], lists: usize) {
        for list in 0..lists {
            if self.warp_hits >= MAX_BANK_HITS {
                return;
            }
            self.warp_hits += 1;
            let new = params[list];
            self.warp_banks[refs[list] as usize].update(new, |old| old[2..] == new[2..]);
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
    fn derive_block(&mut self, index: usize) -> Result<BlockMotion> {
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
                    let (samples, len) = self.warp_samples(&target, refs[list]);
                    params[list] = warp::fit(&samples[..len], area, mvs[list]);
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
            self.motion.warps[self.warp_count].get_or_init(|| params);
            self.warp_count += 1;
            self.warp_count as u32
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
    fn warp_samples(&self, target: &Target, reference: i8) -> ([warp::Sample; 8], usize) {
        let Area { row, col, size } = target.area;
        let (h4, w4) = (size.h4() as i32, size.w4() as i32);
        let border = row % self.sb4 as i32 == 0;
        let mut samples = [[[0; 2]; 2]; 8];
        let mut len = 0usize;
        let mut add = |at: (i32, i32)| {
            let Some((index, near)) = self.decoded(target, at.0, at.1) else { return };
            for list in 0..2 {
                if near.inter.ref_frame[list] == reference && len < 8 {
                    let area =
                        Area { row: near.mi_row.into(), col: near.mi_col.into(), size: near.size };
                    let from = area.center().map(|v| v * 8);
                    let mv = self.motion.block(index).mvs[list];
                    samples[len] = [from, [from[0] + mv[0], from[1] + mv[1]]];
                    len += 1;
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
        (samples, len)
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
            let mv = self.motion.block(index).mvs[list];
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
    // NONE (-1) or TIP (7) would index past the reference tables.
    if !refs.iter().all(|&r| usize::try_from(r).is_ok_and(|i| i < REFS_PER_FRAME)) {
        return false;
    }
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
    let cols = frame.header.mi_cols as usize / 2;
    let mut saved = Grid::new(0, cols, NO_MOTION);
    for slice in 0..(frame.header.mi_rows as usize).div_ceil(SLICE_ROWS) {
        let rows = UnrefinedMotion::new(frame, motion, slice)
            .finish(frame, |index| refined(index / cols * 2, index % cols * 2));
        saved.append(rows);
    }
    saved
}

const NO_MOTION: SavedMv = SavedMv { refs: [NONE; 2], mvs: [[0; 2]; 2] };

/// The motion vectors that a slice of a frame stores for later frames, before those that
/// the prediction refines are known.
pub struct UnrefinedMotion {
    motion: SavedMotion,
    /// The first position of the slice
    first: usize,
    /// The positions in `motion` that need refined motion vectors, and the references of
    /// these.
    refined: Vec<(u32, [i8; 2])>,
}

impl UnrefinedMotion {
    /// The slice must be derived.
    pub fn new(frame: &CodedFrame, motion: &FrameMotion, slice: usize) -> Self {
        let cols = frame.header.mi_cols as usize / 2;
        let end = (frame.header.mi_rows as usize / 2).min((slice + 1) * SLICE_ROWS8);
        let top = slice * SLICE_ROWS8;
        let mut new = Self {
            motion: Grid::new(end - top, cols, NO_MOTION),
            first: top * cols,
            refined: Vec::new(),
        };
        let header = frame.header.inter.as_ref();
        if let Some(header) = header.filter(|_| frame.sequence.enable_ref_frame_mvs) {
            new.fill(frame, header, motion, slice);
        }
        new
    }

    fn fill(
        &mut self,
        frame: &CodedFrame,
        header: &InterHeader,
        motion: &FrameMotion,
        slice: usize,
    ) {
        let Self { motion: saved, refined, .. } = self;
        let (top, rows, cols) = (slice * SLICE_ROWS, saved.rows * 2, saved.cols * 2);
        let closest = header.closest.map(|c| c.map_or(NONE, |c| c as i8));
        let tip_refs = [closest[0], if header.tip.weight == 16 { NONE } else { closest[1] }];
        if header.tip.mode == TipFrameMode::AsOutput {
            refined.extend((0..saved.rows * saved.cols).map(|at| (at as u32, tip_refs)));
            return;
        }
        for index in motion.blocks_in(slice) {
            let b = &frame.parsed.blocks[index];
            // Rows count from the start of the slice.
            let (row, col) = (usize::from(b.mi_row) - top, usize::from(b.mi_col));
            let at = (row / 2, col / 2);
            let size = (b.size.h4().div_ceil(2), b.size.w4().div_ceil(2));
            if !b.is_inter {
                // Several blocks can share an entry if some are small; the last one counts.
                let is_small = b.size.w4().min(b.size.h4()) == 1;
                if b.has_luma && (is_small || (b.mi_row | b.mi_col) & 1 > 0) {
                    saved.fill(at, size, NO_MOTION);
                }
                continue;
            }
            let m = &b.inter;
            let tip = m.ref_frame[0] == TIP;
            let is_refined = stores_refined_mvs(frame, b);
            let mask = match m.compound_type {
                CompoundType::Wedge { index, sign } if is_reference(m.ref_frame[1]) => {
                    Some(wedge_mask(b.size.width(), b.size.height(), index.into(), sign))
                }
                _ => None,
            };
            let is_global = |reference: i8| {
                matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV)
                    && header.gm_warped[reference as usize]
                    && b.size.w4().min(b.size.h4()) >= 2
                    && !header.force_integer_mv
            };
            let warps = motion.warp_params(index);
            let is_global = |&reference: &i8| (0..TIP).contains(&reference) && is_global(reference);
            let is_uniform = !tip && !is_refined && mask.is_none() && warps.is_none();
            if is_uniform && !m.ref_frame.iter().any(is_global) {
                let mvs = std::array::from_fn(|list| {
                    let used = (0..TIP).contains(&m.ref_frame[list]);
                    if used { motion.block(index).mvs[list] } else { [0; 2] }
                });
                saved.fill(at, size, pack(header, m.ref_frame, mvs));
                continue;
            }
            for r in (0..b.size.h4()).step_by(2) {
                for c in (0..b.size.w4()).step_by(2) {
                    let (row4, col4) = (row + r, col + c);
                    if row4 >= rows || col4 >= cols {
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
                    let warp_mv = |params| {
                        let (y, x) = ((top + row4) as i32 * 4 + 4, col4 as i32 * 4 + 4);
                        warp::mv_at(params, y, x, 0)
                    };
                    let mvs = if is_refined {
                        let at = row4 / 2 * saved.cols + col4 / 2;
                        refined.push((at as u32, refs));
                        continue;
                    } else if tip {
                        motion.tip_mvs(frame, index, top + row4, col4)
                    } else {
                        [0, 1].map(|list| match warps {
                            _ if !(0..TIP).contains(&refs[list]) => [0; 2],
                            Some(params) if !header.force_integer_mv => warp_mv(&params[list]),
                            _ if is_global(&refs[list]) => {
                                warp_mv(&header.gm_params[refs[list] as usize])
                            }
                            _ => motion.block(index).mvs[list],
                        })
                    };
                    saved.set(row4 / 2, col4 / 2, pack(header, refs, mvs));
                }
            }
        }
    }

    /// Whether nothing is missing.
    pub fn is_complete(&self) -> bool {
        self.refined.is_empty()
    }

    /// The first and the end of the positions of the slice, in 8x8 units in raster order.
    pub fn positions(&self) -> Range<usize> {
        self.first..self.first + self.motion.rows * self.motion.cols
    }

    /// `refined` returns the refined motion vectors at a position of the frame.
    pub fn finish(self, frame: &CodedFrame, refined: impl Fn(usize) -> [Mv; 2]) -> SavedMotion {
        let Self { mut motion, first, refined: missing } = self;
        if let Some(header) = &frame.header.inter {
            for (at, refs) in missing {
                let at = at as usize;
                let (row, col) = (at / motion.cols, at % motion.cols);
                motion.set(row, col, pack(header, refs, refined(first + at)));
            }
        }
        motion
    }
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
            if swap { [list(1), list(0)] } else { [list(0), list(1)] }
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
