//! The motion vector and warp candidates of a block, section 7.12.2.
use super::{is_reference, project, warp, BlockDeriver, Mv, MV_LIMIT};
use crate::{inter_mode::*, ref_frame::*, *};

/// MAX_REF_MV_STACK_SIZE
const STACK_SIZE: usize = 6;
/// MAX_WARP_REF_CANDIDATES
const MAX_WARPS: usize = 4;
/// MAX_PR_NUM
const MAX_COMPARISONS: u32 = 16;
/// MAX_DR_STACK_SIZE and MAX_DR_PR_NUM
const DERIVED_SIZE: usize = 4;
const MAX_DERIVED_COMPARISONS: u32 = 2;

#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    /// RefStackMv; the second is zero for single prediction.
    pub mvs: [Mv; 2],
    pub cwp: i8,
    /// RefStackRowOffset and RefStackColOffset
    pub offset: [i32; 2],
    weight: i32,
}

impl Candidate {
    const NONE: Self =
        Self { mvs: [[0; 2]; 2], cwp: InterBlock::CWP_EQUAL, offset: [0; 2], weight: 0 };
}

/// The block for which candidates are collected.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub index: usize,
    pub area: warp::Area,
    pub refs: [i8; 2],
    pub skip_mode: bool,
    pub compound: bool,
    /// DeriveWrl
    pub derive_warps: bool,
}

/// Limits the number of comparisons with earlier candidates.
struct Pruning {
    count: u32,
    max: u32,
}

impl Pruning {
    fn position<T>(&mut self, items: &[T], mut same: impl FnMut(&T) -> bool) -> Option<usize> {
        if self.count >= self.max {
            return None;
        }
        let found = items.iter().position(&mut same);
        self.count += found.map_or(items.len(), |i| i + 1) as u32;
        found
    }
}

pub(super) struct Stack {
    pub candidates: [Candidate; STACK_SIZE],
    count: usize,
    /// WarpParamStack
    pub warps: [WarpParams; MAX_WARPS],
    warp_count: usize,
    pub global_mvs: [Mv; 2],
    pruning: Pruning,
    /// DerivedStackMv
    derived: Vec<[Mv; 2]>,
    derived_pruning: Pruning,
    /// SingleRefFrame and SingleMv
    singles: Vec<(i8, Mv)>,
    single_pruning: Pruning,
}

impl Stack {
    fn is_full(&self) -> bool {
        self.count >= STACK_SIZE
    }

    fn found(&self) -> &[Candidate] {
        &self.candidates[..self.count]
    }

    /// Adds a candidate unless the stack has it already, whose weight then grows.
    fn add(&mut self, new: Candidate) {
        let found = self.pruning.position(&self.candidates[..self.count], |c| c.mvs == new.mvs);
        if let Some(i) = found {
            self.candidates[i].weight += new.weight;
        } else if !self.is_full() {
            self.push(new);
        }
    }

    fn push(&mut self, new: Candidate) {
        self.candidates[self.count] = new;
        self.count += 1;
    }

    fn add_warp(&mut self, params: WarpParams) {
        if self.warp_count < MAX_WARPS {
            self.warps[self.warp_count] = params;
            self.warp_count += 1;
        }
    }

    fn add_derived(&mut self, mvs: [Mv; 2]) {
        if self.derived_pruning.position(&self.derived, |&d| d == mvs).is_none()
            && self.derived.len() < DERIVED_SIZE
        {
            self.derived.push(mvs);
        }
    }

    /// Fill mvp from derived smvp process, section 7.12.2.22.
    fn add_all_derived(&mut self, max: usize) {
        if self.count >= max {
            return;
        }
        for mvs in std::mem::take(&mut self.derived) {
            let found = self.pruning.position(&self.candidates[..self.count], |c| c.mvs == mvs);
            if found.is_none() && self.count < max {
                self.push(Candidate { mvs, ..Candidate::NONE });
            }
        }
    }

    /// Moves the first of the candidates with the highest weight to the front.
    fn sort(&mut self, count: usize) {
        let mut best = 0;
        for i in 1..count {
            if self.candidates[i].weight > self.candidates[best].weight {
                best = i;
            }
        }
        self.candidates.swap(0, best);
    }

    /// insert_mvp_candidate(): takes rows and columns from two candidates.
    fn add_mixed(&mut self, compound: bool, row: usize, col: usize) {
        if self.is_full() {
            return;
        }
        let (row, col) = (self.candidates[row].mvs, self.candidates[col].mvs);
        let mvs = [[row[0][0], col[0][1]], [row[1][0], col[1][1]]];
        debug_assert!(compound || mvs[1] == [0; 2]);
        if self.pruning.position(&self.candidates[..self.count], |c| c.mvs == mvs).is_none() {
            self.push(Candidate { mvs, ..Candidate::NONE });
        }
    }
}

impl BlockDeriver<'_, '_> {
    /// clamp_mv_row() and clamp_mv_col()
    fn clamp_mv(&self, area: warp::Area, mv: Mv) -> Mv {
        const BORDER: i32 = 128;
        let limit = |v: i32, at: i32, size: usize, end: usize| {
            v.clamp(-(at + size as i32) * 32 - BORDER, (end as i32 - at) * 32 + BORDER)
        };
        [
            limit(mv[0], area.row, area.size.h4(), self.mi_rows),
            limit(mv[1], area.col, area.size.w4(), self.mi_cols),
        ]
    }

    /// Get warp motion vector process, section 7.12.2.2.
    pub(super) fn warp_mv(&self, params: &WarpParams, area: warp::Area, precision: u8) -> Mv {
        let [y, x] = area.center();
        let mv = warp::mv_at(params, y, x, u32::from(precision != 6));
        let mv = self.clamp_mv(area, mv);
        if precision < 4 {
            lower_precision(mv, precision)
        } else {
            mv
        }
    }

    /// Section 7.12.2.1
    fn global_mv(&self, target: &Target, list: usize) -> Mv {
        match usize::try_from(target.refs[list]) {
            Ok(i) if i < REFS_PER_FRAME => {
                self.warp_mv(&self.header.gm_params[i], target.area, self.header.mv_precision)
            }
            _ => [0; 2],
        }
    }

    /// Find MV stack process.
    pub(super) fn find_candidates(&self, target: &Target) -> Stack {
        let Target { area, refs, compound, .. } = *target;
        let (h4, w4) = (area.size.h4() as i32, area.size.w4() as i32);
        let header = self.header;
        let border = area.row % self.sb4 as i32 == 0;
        let border4 = i32::from(border);
        let pruning = |max| Pruning { count: 0, max };
        let mut stack = Stack {
            candidates: [Candidate::NONE; STACK_SIZE],
            count: 0,
            warps: [DEFAULT_WARP_PARAMS; MAX_WARPS],
            warp_count: 0,
            global_mvs: [self.global_mv(target, 0), [0; 2]],
            pruning: pruning(MAX_COMPARISONS),
            derived: Vec::new(),
            derived_pruning: pruning(MAX_DERIVED_COMPARISONS),
            singles: Vec::new(),
            single_pruning: pruning(MAX_DERIVED_COMPARISONS),
        };
        if compound {
            stack.global_mvs[1] = self.global_mv(target, 1);
        }
        if target.derive_warps {
            stack.warp_count = 0;
            self.add_corner_warp(target, &mut stack, 0);
            if stack.warp_count == 0 && w4 <= 16 {
                self.add_corner_warp(target, &mut stack, 1);
            }
        }
        let copy = refs[0] == INTRA;
        let temporal = header.use_ref_frame_mvs
            && !copy
            && refs[0] != TIP
            && (target.skip_mode || refs[0] != refs[1]);
        let order = self.frame.sequence.drl_reorder;
        let temporal_first = order != DrlReorder::Always
            && header.use_ref_frame_mvs
            && refs[1] == NONE
            && refs[0] != TIP
            && !copy
            && header.orig_closest.contains(&None)
            && header.frame_distance[refs[0] as usize].abs() <= 2;
        if temporal && temporal_first {
            self.scan_temporal(target, &mut stack);
        }
        let mut scan = |row: i32, col: i32| self.scan_point(target, &mut stack, row, col);
        scan(h4 - 1, -1);
        scan(-1, (w4 - 1 - border4).max(0));
        if h4 >= 2 {
            scan(0, -1);
        }
        if w4 >= if border { 4 } else { 2 } {
            scan(-1, 0);
        }
        if h4 <= 16 {
            scan(h4, -1);
        }
        if w4 <= 16 {
            scan(-1, if border { w4.max(2) } else { w4 });
        }
        if temporal && !temporal_first {
            self.scan_temporal(target, &mut stack);
        }
        self.scan_point(target, &mut stack, -1, -1 - border4);
        let nearest = stack.count;
        self.scan_col(target, &mut stack);
        if order == DrlReorder::Always
            || order == DrlReorder::Constrained && !temporal_first && nearest >= 4
        {
            stack.sort(nearest);
        }
        let max_drl_bits = match self.frame.header.intrabc {
            Some(params) if copy => params.max_drl_bits,
            _ => header.max_drl_bits,
        };
        let max = usize::from(max_drl_bits) + 1;
        if compound {
            stack.add_all_derived(max);
        }
        if self.frame.sequence.enable_refmvbank {
            self.add_from_bank(target, &mut stack, max);
        }
        if !compound {
            stack.add_all_derived(max);
        }
        self.search_more(target, &mut stack);
        if copy {
            self.add_copy_candidates(target, &mut stack, max);
            return stack;
        }
        for i in 0..stack.count {
            self.clamp_candidate(target, &mut stack.candidates[i]);
        }
        stack
    }

    /// add_to_ref_bv()
    fn add_copy_candidates(&self, target: &Target, stack: &mut Stack, max: usize) {
        const DELAY: usize = 256;
        let (size, sb) = (target.area.size, self.sb4 * 4);
        for (dx, dy) in [(0, sb), (sb + DELAY, 0), (0, size.height()), (size.width(), 0)] {
            if stack.count < max {
                let mv = [dy, dx].map(|v| -(v as i32) * 8);
                stack.push(Candidate { mvs: [mv, [0; 2]], ..Candidate::NONE });
            }
        }
    }

    fn clamp_candidate(&self, target: &Target, candidate: &mut Candidate) {
        for mv in &mut candidate.mvs[..1 + usize::from(target.compound)] {
            *mv = self.clamp_mv(target.area, *mv);
        }
    }

    /// The luma block at a position, if it is in the same tile and already decoded.
    pub(super) fn decoded(&self, target: &Target, row: i32, col: i32) -> Option<(usize, &Block)> {
        let (r, c) = (usize::try_from(row).ok()?, usize::try_from(col).ok()?);
        if !self.tile_rows.contains(&r) || !self.tile_cols.contains(&c) {
            return None;
        }
        let index = self.frame.parsed.block_map[0].at(r, c) as usize;
        (index < target.index).then(|| (index, &self.frame.parsed.blocks[index]))
    }

    /// SubMvs: the motion vector at a position in a block.
    fn sub_mv(&self, index: usize, row: i32, col: i32, list: usize) -> Mv {
        let block = &self.frame.parsed.blocks[index];
        let motion = self.motion.block(index);
        match self.motion.warp_params(index) {
            Some(params) if list == 0 || is_reference(block.inter.ref_frame[1]) => {
                let (r, c) = (row - i32::from(block.mi_row), col - i32::from(block.mi_col));
                let y = (i32::from(block.mi_row) + (r & !1) + 1) * 4;
                let x = (i32::from(block.mi_col) + (c & !1) + 1) * 4;
                warp::mv_at(&params[list], y, x, 0)
            }
            _ => motion.mvs[list],
        }
    }

    /// get_mv(). `global` replaces the motion vector of blocks with global motion.
    fn candidate_mv(
        &self,
        (index, row, col): (usize, i32, i32),
        list: usize,
        global: Option<Mv>,
    ) -> Mv {
        let block = &self.frame.parsed.blocks[index];
        match global {
            Some(mv) if self.uses_global_warp(block, list) => mv,
            _ => self.sub_mv(index, row, col, list),
        }
    }

    /// is_global_mv_block()
    pub(super) fn uses_global_warp(&self, block: &Block, list: usize) -> bool {
        let reference = usize::try_from(block.inter.ref_frame[list]);
        matches!(block.y_mode, GLOBALMV | GLOBAL_GLOBALMV)
            && block.size.w4().min(block.size.h4()) >= 2
            && reference.is_ok_and(|i| i < REFS_PER_FRAME && self.header.gm_warped[i])
    }

    /// get_tip_cand()
    pub(super) fn tip_candidate(&self, index: usize, row: i32, col: i32) -> [Mv; 2] {
        self.motion.tip_mvs(self.frame, index, row as usize, col as usize)
    }

    /// Generate points from corners process, section 7.12.2.3.
    fn add_corner_warp(&self, target: &Target, stack: &mut Stack, adjust: i32) {
        let warp::Area { row, col, size } = target.area;
        let border = row % self.sb4 as i32 == 0;
        let corners =
            [(-1, -1, adjust), (-1, size.w4() as i32 - 1, adjust), (size.h4() as i32 - 1, -1, 0)];
        let (mut points, mut mvs) = ([[0; 2]; 3], [[0; 2]; 3]);
        for (i, (delta_row, mut delta_col, adjust)) in corners.into_iter().enumerate() {
            let (y4, x4) = (row + delta_row + 1, col + delta_col + 1);
            delta_col += adjust;
            let mv_col = if delta_row < 0 && border {
                (col & !1) + (delta_col & !1)
            } else {
                col + delta_col
            };
            if border && delta_col == 0 && size.w4() <= 2 {
                return;
            }
            let mv_row = row + delta_row;
            let near = self.decoded(target, mv_row, mv_col).filter(|(_, b)| b.is_inter);
            let Some((index, block)) = near else { return };
            let list = block.inter.ref_frame.iter().position(|&f| f == target.refs[0]);
            let Some(list) = list else { return };
            points[i] = [y4 * 4, x4 * 4];
            mvs[i] = match self.motion.warp_params(index) {
                Some(_) if list > 0 => return,
                Some(params) => {
                    let mv = warp::mv_at(&params[0], y4 * 4, x4 * 4, 0);
                    self.clamp_mv(target.area, mv)
                }
                None => self.sub_mv(index, mv_row, mv_col, list),
            };
        }
        if let Some(params) = warp::from_corners(&points, &mvs, size) {
            stack.add_warp(params);
        }
    }

    /// Section 7.12.2.5
    fn scan_col(&self, target: &Target, stack: &mut Stack) {
        let warp::Area { row, col, size } = target.area;
        let delta_col = if size.w4() == 1 { -3 + (col & 1) } else { -3 };
        let rows = [size.h4() as i32 - 1, 0];
        for delta_row in &rows[..if size.h4() > 1 { 2 } else { 1 }] {
            let r = row + delta_row;
            let far = self.block_in_tile(r, col + delta_col);
            if far.is_some_and(|far| {
                self.block_in_tile(r, col - 1).is_none_or(|near| near.mi_col != far.mi_col)
            }) {
                self.scan_point(target, stack, *delta_row, delta_col);
            }
        }
    }

    pub(super) fn block_in_tile(&self, row: i32, col: i32) -> Option<&Block> {
        let (r, c) = (usize::try_from(row).ok()?, usize::try_from(col).ok()?);
        (self.tile_rows.contains(&r) && self.tile_cols.contains(&c)).then(|| {
            let parsed = &self.frame.parsed;
            &parsed.blocks[parsed.block_map[0].at(r, c) as usize]
        })
    }

    /// Section 7.12.2.6
    fn scan_point(&self, target: &Target, stack: &mut Stack, delta_row: i32, delta_col: i32) {
        let warp::Area { row, col, .. } = target.area;
        let (mv_row, mut mv_col) = (row + delta_row, col + delta_col);
        if delta_row < 0 && row % self.sb4 as i32 == 0 {
            mv_col &= !1;
        }
        let delta_col = mv_col - col;
        let far = delta_row == -1 && delta_col == -1 || delta_col < -1;
        let Some((index, block)) = self.decoded(target, mv_row, mv_col) else { return };
        if !block.is_inter {
            return;
        }
        if let Some(params) = self.motion.warp_params(index) {
            if target.derive_warps && block.inter.ref_frame[0] == target.refs[0] {
                stack.add_warp(params[0]);
            }
        }
        if !stack.is_full() {
            let at = (index, mv_row, mv_col);
            if target.refs[0] == INTRA {
                if block.inter.intrabc.is_some() {
                    let mvs = self.motion.block(index).mvs;
                    stack.add(Candidate { mvs, weight: i32::from(!far), ..Candidate::NONE });
                }
            } else if target.compound {
                self.add_compound(target, stack, at, block, i32::from(!far));
            } else {
                self.add_single(target, stack, at, block, i32::from(!far));
            }
        }
    }

    /// Section 7.12.2.7
    fn scan_temporal(&self, target: &Target, stack: &mut Stack) {
        let size = target.area.size;
        let (h4, w4) = (size.h4() as i32, size.w4() as i32);
        let step = temporal_step;
        let (rows, cols) = (h4.min(16), w4.min(16));
        let start = stack.count;
        if let Some((down, across)) = last_temporal_offset(size) {
            self.add_temporal(target, stack, (down as i32, across as i32));
        }
        if (rows >= 3 * step(h4) || cols >= 3 * step(w4)) && stack.count == start {
            self.add_temporal(target, stack, (rows >> 1, cols >> 1));
        }
    }

    /// Section 7.12.2.8
    fn add_temporal(&self, target: &Target, stack: &mut Stack, delta: (i32, i32)) {
        let (row, col) = (target.area.row + delta.0, target.area.col + delta.1);
        let (row, col) = (row as usize, col as usize);
        if stack.is_full() || !self.tile_rows.contains(&row) || !self.tile_cols.contains(&col) {
            return;
        }
        let distance = |list: usize| self.header.signed_distance(target.refs[list] as usize);
        let mv = |list: usize| {
            self.trajectories.mv(
                &self.motion.field,
                target.refs[list] as usize,
                distance(list),
                row >> 1,
                col >> 1,
            )
        };
        let Some(first) = mv(0) else { return };
        let (mut mvs, mut weight) = ([first, [0; 2]], 1);
        if target.compound {
            let Some(second) = mv(1) else { return };
            mvs[1] = second;
        } else if distance(0).abs() <= 2 {
            weight = 2;
        }
        stack.add(Candidate { mvs, weight, ..Candidate::NONE });
    }

    /// The part of section 7.12.2.10 for single prediction.
    fn add_single(
        &self,
        target: &Target,
        stack: &mut Stack,
        at: (usize, i32, i32),
        block: &Block,
        weight: i32,
    ) {
        let (index, row, col) = at;
        let (reference, refs) = (target.refs[0], block.inter.ref_frame);
        let closest = self.header.closest.map(|c| c.map_or(NONE, |c| c as i8));
        let offset = [row - target.area.row, col - target.area.col];
        for list in 0..2 {
            if refs[list] == reference {
                let mv = self.candidate_mv(at, list, Some(stack.global_mvs[0]));
                let mvs = [mv, [0; 2]];
                stack.add(Candidate { mvs, weight, offset, ..Candidate::NONE });
            } else if refs[0] == TIP && reference == closest[list] {
                let mvs = [self.tip_candidate(index, row, col)[list], [0; 2]];
                stack.add(Candidate { mvs, weight, ..Candidate::NONE });
            } else if list == 0 && reference == TIP && refs == closest {
                // TIP add derived process, section 7.12.2.18.
                let mvs = [0, 1].map(|list| self.sub_mv(index, row, col, list));
                let linear = std::array::from_fn(|c| mvs[0][c] - mvs[1][c]);
                let [distance, past, _] = self.motion.field.tip_offsets();
                let projected = project(linear, past, distance);
                let mv =
                    std::array::from_fn(|c| (mvs[0][c] - projected[c]).clamp(-MV_LIMIT, MV_LIMIT));
                stack.add_derived([mv, [0; 2]]);
            } else if (refs[0] == TIP || is_reference(refs[list])) && reference != TIP {
                self.add_projected(target, stack, at, list, refs, closest);
            }
        }
    }

    /// Single add derived process, section 7.12.2.16.
    fn add_projected(
        &self,
        target: &Target,
        stack: &mut Stack,
        at: (usize, i32, i32),
        list: usize,
        refs: [i8; 2],
        closest: [i8; 2],
    ) {
        let (mv, other) = if refs[0] == TIP {
            (self.tip_candidate(at.0, at.1, at.2)[list], closest[list])
        } else {
            (self.candidate_mv(at, list, None), refs[list])
        };
        let (reference, other) = (target.refs[0] as usize, other as usize);
        let (row8, col8) = (target.area.row as usize / 2, target.area.col as usize / 2);
        let trajectory = |i: usize| self.trajectories.at(i, row8, col8);
        let distance = |i: usize| self.header.frame_distance[i];
        let projected = match (trajectory(reference), trajectory(other)) {
            (Some(ours), Some(theirs)) => shift(mv, ours, theirs),
            _ if distance(reference) * distance(other) > 0 => {
                project(mv, distance(reference).abs(), distance(other).abs())
            }
            _ => return,
        };
        stack.add_derived([projected, [0; 2]]);
    }

    /// The part of section 7.12.2.10 for compound prediction.
    fn add_compound(
        &self,
        target: &Target,
        stack: &mut Stack,
        at: (usize, i32, i32),
        block: &Block,
        weight: i32,
    ) {
        let (index, row, col) = at;
        let refs = block.inter.ref_frame;
        let closest = self.header.closest.map(|c| c.map_or(NONE, |c| c as i8));
        if refs[0] == TIP && target.refs == closest {
            let mvs = self.tip_candidate(index, row, col);
            stack.add(Candidate { mvs, weight, ..Candidate::NONE });
        } else if refs == target.refs {
            let mvs = [0, 1].map(|list| {
                // Only GLOBAL_GLOBALMV is possible here.
                self.candidate_mv(at, list, Some(stack.global_mvs[list]))
            });
            let offset = [row - target.area.row, col - target.area.col];
            stack.add(Candidate { mvs, weight, offset, cwp: self.motion.block(index).cwp });
        } else {
            self.add_compound_derived(target, stack, at, refs);
        }
    }

    /// Compound add derived process, section 7.12.2.14.
    fn add_compound_derived(
        &self,
        target: &Target,
        stack: &mut Stack,
        at: (usize, i32, i32),
        refs: [i8; 2],
    ) {
        let (row8, col8) = (target.area.row as usize / 2, target.area.col as usize / 2);
        let trajectory = |frame: i8| self.trajectories.at(usize::try_from(frame).ok()?, row8, col8);
        if target.refs[0] != target.refs[1] {
            for list in 0..2 {
                let ours = target.refs.map(trajectory);
                if let (Some(theirs), [Some(a), Some(b)]) = (trajectory(refs[list]), ours) {
                    let mv = self.candidate_mv(at, list, None);
                    // Comparisons do not count if the stack is full.
                    if stack.derived.len() < DERIVED_SIZE {
                        stack.add_derived([shift(mv, a, theirs), shift(mv, b, theirs)]);
                    }
                }
            }
        }
        let Some(ours) = target.refs.iter().position(|r| refs.contains(r)) else { return };
        let list = usize::from(refs[0] != target.refs[ours]);
        let mv = self.candidate_mv(at, list, Some(stack.global_mvs[ours]));
        if stack.derived.len() < DERIVED_SIZE {
            let other = stack.singles.iter().find(|s| s.0 == target.refs[1 - ours]).copied();
            if let Some((_, other)) = other {
                stack.add_derived(if ours == 0 { [mv, other] } else { [other, mv] });
            }
        }
        let new = (target.refs[ours], mv);
        if stack.single_pruning.position(&stack.singles, |&s| s == new).is_none()
            && stack.singles.len() < DERIVED_SIZE
        {
            stack.singles.push(new);
        }
    }

    /// Fill mvp from ref mv bank process, section 7.12.2.21.
    fn add_from_bank(&self, target: &Target, stack: &mut Stack, max: usize) {
        let warp::Area { row, col, size } = target.area;
        for entry in self.mv_banks[super::bank_index(target.refs)].iter().rev() {
            if stack.count >= max {
                return;
            }
            let lists = 1 + usize::from(target.compound);
            if entry.refs != target.refs {
                continue;
            }
            let found = stack.pruning.position(&stack.candidates[..stack.count], |c| {
                c.mvs[..lists] == entry.mvs[..lists]
            });
            let inside = entry.mvs[..lists].iter().all(|mv| {
                let (y, x) = (row * 4 + mv[0] / 8, col * 4 + mv[1] / 8);
                x > -(size.width() as i32)
                    && y > -(size.height() as i32)
                    && x < self.mi_cols as i32 * 4
                    && y < self.mi_rows as i32 * 4
            });
            if found.is_none() && inside {
                stack.push(Candidate { mvs: entry.mvs, cwp: entry.cwp, ..Candidate::NONE });
            }
        }
    }

    /// Extra search process, section 7.12.2.20.
    fn search_more(&self, target: &Target, stack: &mut Stack) {
        for i in 0..stack.count {
            self.clamp_candidate(target, &mut stack.candidates[i]);
        }
        let mvs = stack.global_mvs;
        if !stack.is_full()
            && target.refs[0] != INTRA
            && stack.pruning.position(&stack.candidates[..stack.count], |c| c.mvs == mvs).is_none()
        {
            stack.push(Candidate { mvs, ..Candidate::NONE });
        }
        let size = target.area.size;
        if size.w4() > 8 && size.h4() > 8 {
            let count = stack.found().len();
            let pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
            for (row, col) in &pairs[..[0, 0, 2, 6][count.min(3)]] {
                stack.add_mixed(target.compound, *row, *col);
            }
        }
        if target.derive_warps {
            let reference = target.refs[0] as usize;
            for params in self.warp_banks[reference].iter().rev() {
                stack.add_warp(*params);
            }
            stack.add_warp(self.header.gm_params[reference]);
            stack.add_warp(DEFAULT_WARP_PARAMS);
            stack.add_warp(DEFAULT_WARP_PARAMS);
        }
    }
}

/// The distance of temporal candidates for a width or height in 4x4 units.
fn temporal_step(size4: i32) -> i32 {
    if size4 >= 16 {
        4
    } else {
        2
    }
}

/// How far below and right of the start of a block the first temporal candidate is, in 4x4
/// units. Small blocks have none.
pub(super) fn last_temporal_offset(size: BlockSize) -> Option<(usize, usize)> {
    let offset = |size4: usize| {
        let size4 = size4 as i32;
        usize::try_from(size4.min(16) - temporal_step(size4)).ok()
    };
    Some((offset(size.h4())?, offset(size.w4())?))
}

/// Moves the end of a motion vector along a trajectory from one reference to another.
fn shift(mv: Mv, ours: Mv, theirs: Mv) -> Mv {
    std::array::from_fn(|c| (mv[c] + ours[c] - theirs[c]).clamp(-MV_LIMIT, MV_LIMIT))
}

/// lower_mv_precision()
pub(super) fn lower_precision(mv: Mv, precision: u8) -> Mv {
    let bits = 6 - precision;
    let radix = 1 << bits;
    mv.map(|v| {
        let rounded = ((v.abs() - 1 + (1 << bits >> 1)) >> bits) << bits;
        let v2 = rounded * if v < 0 { -1 } else { 1 };
        if rounded == v.abs() {
            v2
        } else {
            v2.clamp(-(1 << 16) + radix, (1 << 16) - radix)
        }
    })
}
