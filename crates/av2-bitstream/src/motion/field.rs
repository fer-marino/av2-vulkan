//! The motion field: motion vectors projected from the reference frames, sections
//! 7.9 and 7.10.
use super::{Mv, SavedMotion, MV_LIMIT};
use crate::{relative_dist, CodedFrame, FrameType, Grid, InterHeader, TipFrameMode};
use av2_dsp::math::round2_signed;

/// REFMVS_LIMIT
pub(super) const STORED_LIMIT: i32 = 2047;
const MAX_FRAME_DISTANCE: i32 = 31;
/// MFMV_STACK_SIZE and TIP_MFMV_STACK_SIZE
const MAX_PROJECTIONS: usize = 4;
const MAX_EARLY_PROJECTIONS: usize = 3;

/// An entry of MotionFieldMvs with its MotionFieldOffset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldMv {
    mv: Mv,
    offset: i32,
}

/// Position in 8x8 units: row, column.
type Position = [i32; 2];

/// Motion vectors for each 8x8 luma block of a frame.
#[derive(Clone, Debug, Default)]
pub struct MotionField {
    /// MotionFieldMvs; `None` where MotionFieldValid is zero.
    mvs: Option<Grid<Option<FieldMv>>>,
    /// TrajMv for each reference.
    trajectories: Vec<Grid<Option<Mv>>>,
    /// The result of get_tip_offsets()
    tip_offsets: [i32; 3],
}

impl MotionField {
    /// get_motion_field_mv(): a motion vector to a reference at `distance`.
    pub(super) fn mv(
        &self,
        reference: usize,
        distance: i32,
        row8: usize,
        col8: usize,
    ) -> Option<Mv> {
        // The caller checks MotionFieldValid first.
        let field = self.mvs.as_ref()?.at(row8, col8)?;
        let trajectory = self.trajectory(reference, row8, col8);
        Some(trajectory.unwrap_or_else(|| project(field.mv, distance, field.offset)))
    }

    /// TrajMv, if TrajValid
    pub(super) fn trajectory(&self, reference: usize, row8: usize, col8: usize) -> Option<Mv> {
        self.trajectories.get(reference)?.at(row8, col8)
    }

    /// The motion vectors to ClosestPast and ClosestFuture at a position.
    pub fn tip_mvs(&self, row8: usize, col8: usize) -> [Mv; 2] {
        let field = self.mvs.as_ref().and_then(|mvs| mvs.at(row8, col8));
        let [offset, past, future] = self.tip_offsets;
        field.map_or([[0; 2]; 2], |f| [project(f.mv, past, offset), project(f.mv, future, offset)])
    }

    /// get_tip_offsets(): the distances between the references, and from the
    /// current frame to each.
    pub(super) fn tip_offsets(&self) -> [i32; 3] {
        self.tip_offsets
    }
}

/// Motion field estimation and the setup of the TIP motion field. `saved` has the
/// stored motion of each reference.
pub(super) fn estimate(frame: &CodedFrame, saved: &[Option<&SavedMotion>]) -> MotionField {
    let Some(header) = &frame.header.inter else { return MotionField::default() };
    if !header.use_ref_frame_mvs {
        return MotionField::default();
    }
    let (rows, cols) = (frame.header.mi_rows as usize / 2, frame.header.mi_cols as usize / 2);
    let n = header.num_refs();
    let trajectories = if frame.sequence.enable_mv_traj { n } else { 0 };
    let sb64 = frame.header.superblock_size.mi_log2() == 4;
    let mut estimator = Estimator {
        frame,
        header,
        order_hint: frame.header.order_hint,
        rows: rows as i32,
        cols: cols as i32,
        step: header.proj_step,
        unit_log2: if sb64 || header.proj_step == 1 { 3 } else { 4 },
        mvs: Grid::new(rows, cols, None),
        trajectories: vec![Grid::new(rows, cols, None); trajectories],
        positions: vec![std::array::from_fn(|_| Grid::new(rows, cols, None)); trajectories],
    };
    for projection in estimator.choose_projections() {
        if let Some(Some(saved)) = saved.get(projection.reference) {
            estimator.project_frame(&projection, saved);
        }
    }
    if header.proj_step == 2 {
        estimator.fill_trajectory_gaps();
    }
    let mut tip_offsets = [0; 3];
    if header.tip.mode == TipFrameMode::Disabled {
        estimator.fill_gaps();
    } else if let [Some(past), Some(future)] = header.closest {
        let hint = |i: u8| header.order_hints[usize::from(i)];
        let distance = relative_dist(hint(future), hint(past));
        let both = header.num_future_refs > 0 && header.num_past_refs > 0;
        let distance = if both { distance } else { -distance }.min(MAX_FRAME_DISTANCE);
        let to = |i: u8| relative_dist(frame.header.order_hint, hint(i));
        tip_offsets = [distance, to(past), to(future)];
        estimator.prepare_tip(distance);
    }
    let Estimator { mvs, trajectories, .. } = estimator;
    MotionField { mvs: Some(mvs), trajectories, tip_offsets }
}

/// A recorded projection of the motion vectors of one list of a reference.
struct Projection {
    reference: usize,
    /// isBwd, which is also the list
    backward: bool,
    target: Option<usize>,
}

struct Estimator<'a> {
    frame: &'a CodedFrame,
    header: &'a InterHeader,
    order_hint: i32,
    /// Size in 8x8 units.
    rows: i32,
    cols: i32,
    /// ProjStep
    step: usize,
    /// get_tmvp_shift()
    unit_log2: u32,
    mvs: Grid<Option<FieldMv>>,
    trajectories: Vec<Grid<Option<Mv>>>,
    /// TrajPos for each reference and phase.
    positions: Vec<[Grid<Option<Position>>; 3]>,
}

impl Estimator<'_> {
    /// The order hints of the references that a reference used itself.
    fn hints_of(&self, reference: usize) -> &[i32] {
        let header = self.frame.reference(reference).and_then(|r| r.header.inter.as_ref());
        header.map_or(&[], |i| &i.order_hints[..i.num_refs()])
    }

    /// is_ref_motion_field_eligible()
    fn is_eligible(&self, reference: usize) -> bool {
        let (h, r) = (&self.frame.header, self.frame.reference(reference));
        r.is_some_and(|r| {
            matches!(r.header.frame_type, FrameType::Inter)
                && (r.header.width, r.header.height) == (h.width, h.height)
        })
    }

    /// topo_sort_refs()
    fn sort_topologically(
        &self,
        reference: usize,
        visited: &mut [bool; 7],
        stack: &mut Vec<usize>,
    ) {
        if std::mem::replace(&mut visited[reference], true) {
            return;
        }
        let hints = &self.header.order_hints[..self.header.num_refs()];
        for hint in self.hints_of(reference) {
            // is_ref_overlay() excludes references that show the same frame again.
            let same = |&j: &usize| hints[j] == *hint && !self.hints_of(j).contains(&hints[j]);
            if let Some(j) = (0..hints.len()).find(same) {
                self.sort_topologically(j, visited, stack);
            }
        }
        stack.push(reference);
    }

    /// get_dist_to_closest_interp_ref()
    fn closest_interpolation(&self, start: usize, forward: bool) -> i32 {
        if !self.is_eligible(start) {
            return i32::MAX;
        }
        let distances = self.hints_of(start).iter().filter_map(|&hint| {
            let from_start = relative_dist(self.header.order_hints[start], hint);
            let from_current = relative_dist(self.order_hint, hint);
            let sign = if forward { 1 } else { -1 };
            (from_start * sign > 0 && from_current * sign > 0).then_some(from_start.abs())
        });
        distances.min().unwrap_or(i32::MAX)
    }

    /// The first part of section 7.9.1: which motion vectors to project, in order.
    fn choose_projections(&self) -> Vec<Projection> {
        let n = self.header.num_refs();
        let hints = &self.header.order_hints;
        let (mut visited, mut stack) = ([false; 7], Vec::new());
        for reference in 0..n {
            self.sort_topologically(reference, &mut visited, &mut stack);
        }
        let mut chosen = Vec::new();
        if n < 2 {
            return chosen;
        }
        let mut checked = [[false; 2]; 7];
        let mut record = |reference: usize, backward: bool, target: Option<usize>, max: usize| {
            let distance = relative_dist(hints[reference], self.order_hint);
            let backward = target.map_or(backward, |target| hints[reference] < hints[target]);
            if self.is_eligible(reference)
                && distance.abs() <= MAX_FRAME_DISTANCE
                && chosen.len() < max
                && !checked[reference][usize::from(backward)]
            {
                checked[reference][usize::from(backward)] = true;
                chosen.push(Projection { reference, backward, target });
            }
        };
        if let [Some(past), Some(future)] = self.header.closest.map(|i| i.map(usize::from)) {
            let depth = |i: usize| stack.iter().position(|&r| r == i);
            if depth(past) > depth(future) {
                record(past, true, Some(future), MAX_EARLY_PROJECTIONS);
            } else {
                record(future, false, Some(past), MAX_EARLY_PROJECTIONS);
            }
        }
        let (sorted, current) = self.header.sorted_refs(self.order_hint);
        let sorted: Vec<usize> = sorted.into_iter().map(usize::from).collect();
        for group in 0..2 {
            let past = current.and_then(|i| i.checked_sub(group)).map(|i| sorted[i]);
            let future = sorted.get(current.map_or(0, |i| i + 1) + group).copied();
            // References that have references on the side of the current frame.
            let past = past.filter(|&i| self.hints_of(i).iter().any(|&hint| hint > hints[i]));
            let future = future.filter(|&i| self.hints_of(i).iter().any(|&hint| hint < hints[i]));
            let past_distance = past.map_or(-1, |i| self.closest_interpolation(i, false));
            let future_distance = future.map_or(-1, |i| self.closest_interpolation(i, true));
            let mut order = [(past, true), (future, false)];
            if future_distance < past_distance {
                order.reverse();
            }
            for (reference, backward) in order {
                if let Some(reference) = reference {
                    record(reference, backward, None, MAX_EARLY_PROJECTIONS);
                }
            }
        }
        if let Some(current) = current {
            record(sorted[current], false, None, MAX_EARLY_PROJECTIONS);
            if current > 0 {
                record(sorted[current - 1], false, None, MAX_EARLY_PROJECTIONS);
            }
        }
        for &reference in stack[1..].iter().rev() {
            let backward = hints[reference] < self.order_hint;
            record(reference, backward, None, MAX_PROJECTIONS);
            record(reference, !backward, None, MAX_PROJECTIONS);
        }
        if self.frame.sequence.reduced_ref_frame_mvs_mode {
            chosen.truncate(1);
        }
        chosen
    }

    /// get_sampled_position()
    fn sampled_position(&self, from: Position, sign: i32, mv: Mv) -> Option<Position> {
        let limits = [self.rows, self.cols];
        let mut to = [0; 2];
        for i in 0..2 {
            // Truncated towards zero to units of 8 samples.
            let at = from[i] + sign * (mv[i] / 64);
            if !(0..limits[i]).contains(&at) {
                return None;
            }
            to[i] = if self.step == 2 { at & !1 } else { at };
        }
        Some(to)
    }

    /// check_block_position(): whether `at` is close to the unit that contains `base`.
    fn is_close(&self, at: Position, base: Position) -> bool {
        let size = 1 << self.unit_log2;
        let margin = if self.step > 1 { size } else { size / 2 };
        let start = base.map(|v| v & -size);
        (start[0]..start[0] + size).contains(&at[0])
            && (start[1] - margin..start[1] + size + margin).contains(&at[1])
    }

    fn position(&self, reference: usize, phase: usize, at: Position) -> Option<Position> {
        self.positions[reference][phase].at(at[0] as usize, at[1] as usize)
    }

    fn set_position(&mut self, reference: usize, phase: usize, at: Position, value: Position) {
        self.positions[reference][phase].set(at[0] as usize, at[1] as usize, Some(value));
    }

    fn trajectory(&self, reference: usize, at: Position) -> Option<Mv> {
        self.trajectories[reference].at(at[0] as usize, at[1] as usize)
    }

    fn set_trajectory(&mut self, reference: usize, at: Position, mv: Mv) {
        let mv = clamp_stored(mv);
        self.trajectories[reference].set(at[0] as usize, at[1] as usize, Some(mv));
    }

    /// check_traj_intersect(): extends trajectories that pass through a block with a
    /// motion vector `mv` between two references.
    fn extend_trajectories(&mut self, start: usize, at: Position, end: usize, mv: Mv) {
        for phase in 0..3 {
            let Some(trajectory) = self.position(start, phase, at) else { continue };
            self.extend(start, end, phase, trajectory, mv, 1);
        }
        let Some(to) = self.sampled_position(at, 1, mv) else { return };
        for phase in 0..3 {
            let Some(trajectory) = self.position(end, phase, to) else { continue };
            if self.is_close(at, trajectory) {
                self.extend(end, start, phase, trajectory, mv, -1);
            }
        }
    }

    /// Continues the trajectory that starts at `at` from one reference to another.
    fn extend(&mut self, from: usize, to: usize, phase: usize, at: Position, mv: Mv, sign: i32) {
        if self.trajectory(to, at).is_some() {
            return;
        }
        let known = self.trajectory(from, at).unwrap_or_default();
        let mv = clamp_stored([known[0] + sign * mv[0], known[1] + sign * mv[1]]);
        self.set_trajectory(to, at, mv);
        if let Some(position) = self.sampled_position(at, 1, mv) {
            if self.is_close(position, at) {
                self.set_position(to, phase, position, at);
            }
        }
    }

    /// The projection process of section 7.9.3.
    fn project_frame(&mut self, projection: &Projection, saved: &SavedMotion) {
        let &Projection { reference: source, backward, target } = projection;
        let sign = if backward { -1 } else { 1 };
        let hints = self.header.order_hints;
        let to_current = relative_dist(hints[source], self.order_hint);
        let saved_hints = self.hints_of(source).to_vec();
        // startRefMap
        let same_frame = |hint: &i32| {
            (0..self.header.num_refs()).find(|&i| hints[i] == *hint && hints[i] != hints[source])
        };
        let ends: Vec<Option<usize>> = saved_hints.iter().map(same_frame).collect();
        for row in (0..self.rows).step_by(self.step) {
            for col in (0..self.cols).step_by(self.step) {
                let at = [row, col];
                let entry = saved.at(row as usize, col as usize);
                let list = usize::from(backward);
                let Ok(reference) = usize::try_from(entry.refs[list]) else { continue };
                let mv = entry.mvs[list].map(i32::from);
                let Some(&end) = ends.get(reference) else { continue };
                if let (true, Some(end)) = (!self.trajectories.is_empty(), end) {
                    self.extend_trajectories(source, at, end, mv);
                }
                let offset = relative_dist(hints[source], saved_hints[reference]);
                if offset.abs() > MAX_FRAME_DISTANCE || offset * sign < 0 {
                    continue;
                }
                let offset = offset.abs();
                let projected = project(mv, to_current * sign, offset);
                let Some(to) = self.sampled_position(at, 1, projected) else { continue };
                if !self.is_close(at, to) {
                    continue;
                }
                let old = self.mvs.at(to[0] as usize, to[1] as usize);
                let to_target = target.is_some() && target == end;
                if old.is_some_and(|old| !to_target || old.offset == offset) {
                    continue;
                }
                if !self.trajectories.is_empty() {
                    let phase = ((to[1] >> self.unit_log2) % 3) as usize;
                    self.set_position(source, phase, at, to);
                    self.set_trajectory(source, to, projected.map(|v| -v));
                    if let Some(end) = end {
                        let rest = project(mv, offset - to_current * sign, offset);
                        self.set_trajectory(end, to, rest);
                        if let Some(end_position) = self.sampled_position(at, 1, mv) {
                            if self.is_close(end_position, to) {
                                self.set_position(end, phase, end_position, to);
                            }
                        }
                    }
                }
                let mv = mv.map(|v| v * sign);
                self.mvs.set(to[0] as usize, to[1] as usize, Some(FieldMv { mv, offset }));
            }
        }
    }

    /// tmvp_avail()
    fn same_unit(&self, base: usize, at: usize, end: i32) -> bool {
        at < end as usize && base >> self.unit_log2 == at >> self.unit_log2
    }

    /// The positions two units to the right and below that may be averaged for the
    /// gap at an offset.
    fn gap_neighbors(&self, row: usize, col: usize, gap: (usize, usize)) -> Vec<(usize, usize)> {
        let (right, below) = (
            gap.1 > 0 && self.same_unit(col, col + 2, self.cols),
            gap.0 > 0 && self.same_unit(row, row + 2, self.rows),
        );
        let mut at = vec![(row, col)];
        at.extend(right.then_some((row, col + 2)));
        at.extend(below.then_some((row + 2, col)));
        at.extend((right && below).then_some((row + 2, col + 2)));
        at
    }

    /// Calls `fill` for the three gaps to fill in each group of 2x2 blocks.
    fn for_each_gap(&mut self, mut fill: impl FnMut(&mut Self, usize, usize, (usize, usize))) {
        let (rows, cols) = (self.rows as usize, self.cols as usize);
        for row in (0..rows).step_by(2) {
            for col in (0..cols).step_by(2) {
                for gap in [(0, 1), (1, 0), (1, 1)] {
                    if row + gap.0 < rows && col + gap.1 < cols {
                        fill(self, row, col, gap);
                    }
                }
            }
        }
    }

    /// Section 7.9.2
    fn fill_trajectory_gaps(&mut self) {
        for reference in 0..self.trajectories.len() {
            self.for_each_gap(|this, row, col, gap| {
                let grid = &this.trajectories[reference];
                if grid.at(row, col).is_none() {
                    return;
                }
                let near = this.gap_neighbors(row, col, gap);
                let mvs: Vec<Mv> = near.iter().filter_map(|&(r, c)| grid.at(r, c)).collect();
                let mv = average(&mvs);
                this.trajectories[reference].set(row + gap.0, col + gap.1, Some(mv));
            });
        }
    }

    /// Section 7.10.5
    fn fill_gaps(&mut self) {
        if self.step != 2 {
            return;
        }
        self.for_each_gap(|this, row, col, gap| {
            let Some(FieldMv { offset, mv: first }) = this.mvs.at(row, col) else { return };
            let mut mvs = vec![first];
            for (r, c) in this.gap_neighbors(row, col, gap).into_iter().skip(1) {
                if let Some(near) = this.mvs.at(r, c) {
                    mvs.push(clamp_stored(project(near.mv, offset, near.offset)));
                }
            }
            let mv = average(&mvs);
            this.mvs.set(row + gap.0, col + gap.1, Some(FieldMv { mv, offset }));
        });
    }

    /// The setup TIP motion field process of section 7.10. `distance` is refOffset.
    fn prepare_tip(&mut self, distance: i32) {
        let positions = |this: &Self| {
            let cols = (0..this.cols as usize).step_by(this.step);
            let rows = (0..this.rows as usize).step_by(this.step);
            rows.flat_map(move |r| cols.clone().map(move |c| (r, c))).collect::<Vec<_>>()
        };
        for (r, c) in positions(self) {
            let scaled = self.mvs.at(r, c).map(|old| {
                let mv = clamp_stored(project(old.mv, distance, old.offset));
                FieldMv { mv, offset: distance }
            });
            self.mvs.set(r, c, scaled);
        }
        if self.header.tip.allow_hole_fill {
            self.fill_holes();
            let mut smoothed = self.mvs.clone();
            for (r, c) in positions(self) {
                smoothed.set(r, c, self.average_around(r, c, distance));
            }
            self.mvs = smoothed;
        }
        self.fill_gaps();
    }

    /// The four neighbors of a position in its unit.
    fn neighbors(&self, row: usize, col: usize) -> impl Iterator<Item = (usize, usize)> {
        let (unit_log2, step) = (self.unit_log2, self.step);
        let limits = (self.rows as usize, self.cols as usize);
        let at = [
            (row.wrapping_sub(step), col),
            (row, col.wrapping_sub(step)),
            (row + step, col),
            (row, col + step),
        ];
        at.into_iter().filter(move |&(r, c)| {
            r >> unit_log2 == row >> unit_log2
                && c >> unit_log2 == col >> unit_log2
                && r < limits.0
                && c < limits.1
        })
    }

    /// Section 7.10.3
    fn fill_holes(&mut self) {
        let (rows, cols) = (self.rows as usize, self.cols as usize);
        let unit = 1 << self.unit_log2;
        for (top, left) in
            (0..rows).step_by(unit).flat_map(|r| (0..cols).step_by(unit).map(move |c| (r, c)))
        {
            for row in (top..(top + unit).min(rows)).step_by(self.step) {
                for col in (left..(left + unit).min(cols)).step_by(self.step) {
                    let Some(value) = self.mvs.at(row, col) else { continue };
                    for (r, c) in self.neighbors(row, col) {
                        if self.mvs.at(r, c).is_none() {
                            self.mvs.set(r, c, Some(value));
                        }
                    }
                }
            }
        }
    }

    /// Section 7.10.4
    fn average_around(&self, row: usize, col: usize, offset: i32) -> Option<FieldMv> {
        const WEIGHT_DIV_MULT: [i32; 6] = [0, 65536, 32768, 21845, 16384, 13107];
        let near = self.neighbors(row, col).chain([(row, col)]);
        let mvs: Vec<Mv> = near.filter_map(|(r, c)| Some(self.mvs.at(r, c)?.mv)).collect();
        let mv = std::array::from_fn(|i| {
            let sum: i32 = mvs.iter().map(|mv| mv[i]).sum();
            round2_signed(i64::from(sum) * i64::from(WEIGHT_DIV_MULT[mvs.len()]), 16) as i32
        });
        (!mvs.is_empty()).then_some(FieldMv { mv, offset })
    }
}

fn clamp_stored(mv: Mv) -> Mv {
    mv.map(|v| v.clamp(-STORED_LIMIT, STORED_LIMIT))
}

/// The mean of up to four motion vectors, see calc_avg().
fn average(mvs: &[Mv]) -> Mv {
    let (factor, shift) = [(1, 0), (1, 1), (85, 8), (1, 2)][mvs.len() - 1];
    std::array::from_fn(|i| {
        let sum: i32 = mvs.iter().map(|mv| mv[i]).sum();
        round2_signed(i64::from(sum * factor), shift) as i32
    })
}

/// get_mv_projection()
pub(super) fn project(mv: Mv, numerator: i32, denominator: i32) -> Mv {
    const DIV_MULT: [i32; 32] = [
        0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170,
        1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
    ];
    let numerator = numerator.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
    let factor = i64::from(numerator * DIV_MULT[denominator.min(MAX_FRAME_DISTANCE) as usize]);
    mv.map(|v| round2_signed(i64::from(v) * factor, 14) as i32)
        .map(|v| v.clamp(-MV_LIMIT, MV_LIMIT))
}
