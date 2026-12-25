//! The motion field: motion vectors projected from the reference frames, sections
//! 7.9 and 7.10.
use super::{Mv, SavedMotion, MV_LIMIT};
use crate::inter_header::RESTRICTED;
use crate::{relative_dist, CodedFrame, FrameType, InterHeader, TipFrameMode};
use av2_dsp::math::round2_signed;
use rayon::prelude::*;

/// REFMVS_LIMIT
pub(super) const STORED_LIMIT: i32 = 2047;
const MAX_FRAME_DISTANCE: i32 = 31;
/// MFMV_STACK_SIZE and TIP_MFMV_STACK_SIZE
const MAX_PROJECTIONS: usize = 4;
const MAX_EARLY_PROJECTIONS: usize = 3;

/// A motion vector or position, or [`NOTHING`].
type Packed = [i16; 2];
const NOTHING: Packed = [i16::MIN; 2];

fn pack(v: [i32; 2]) -> Packed {
    v.map(|v| v as i16)
}

fn unpack(v: Packed) -> Option<[i32; 2]> {
    (v != NOTHING).then(|| v.map(i32::from))
}

/// An entry of MotionFieldMvs with its MotionFieldOffset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldMv {
    /// Nothing where MotionFieldValid is zero.
    mv: Packed,
    offset: i16,
}

impl FieldMv {
    const NOTHING: Self = Self { mv: NOTHING, offset: 0 };

    fn new(mv: Mv, offset: i32) -> Self {
        Self { mv: pack(mv), offset: offset as i16 }
    }

    /// The motion vector and its offset.
    fn get(self) -> Option<(Mv, i32)> {
        unpack(self.mv).map(|mv| (mv, self.offset.into()))
    }
}

/// Position in 8x8 units: row, column. Rows count from the start of a [`Band`].
type Position = [i32; 2];

/// Motion vectors for each 8x8 luma block of a frame.
#[derive(Clone, Debug, Default)]
pub struct MotionField {
    /// Empty if the frame does not use motion vectors of references.
    mvs: Vec<FieldMv>,
    /// TrajMv: for each position that is a multiple of the step the values of all
    /// references.
    trajectories: Vec<Packed>,
    /// log2 of ProjStep
    step_log2: u32,
    unit_log2: u32,
    /// Number of references with trajectories.
    references: usize,
    cols: usize,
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
        let (mv, offset) = self.at(row8, col8)?;
        let trajectory = self.trajectory(reference, row8, col8);
        Some(trajectory.unwrap_or_else(|| project(mv, distance, offset)))
    }

    /// TrajMv, if TrajValid. Section 7.9.2 fills gaps between the positions that are a
    /// multiple of the step, which happens here, because few of them matter.
    pub(super) fn trajectory(&self, reference: usize, row8: usize, col8: usize) -> Option<Mv> {
        if reference >= self.references {
            return None;
        }
        let shift = self.step_log2;
        let cols = self.cols.div_ceil(1 << shift);
        let (row, col) = (row8 >> shift, col8 >> shift);
        let get = |down: usize, across: usize| {
            let at = (row + down) * cols + col + across;
            unpack(self.trajectories[at * self.references + reference])
        };
        let first = get(0, 0)?;
        let is_gap = |at: usize| shift > 0 && at & 1 > 0;
        if !is_gap(row8) && !is_gap(col8) {
            return Some(first);
        }
        let rows = self.mvs.len() / self.cols;
        // tmvp_avail()
        let next = |at: usize, end: usize| {
            is_gap(at) && at + 1 < end && at >> self.unit_log2 == (at + 1) >> self.unit_log2
        };
        let (below, right) = (next(row8, rows), next(col8, self.cols));
        let near = [
            Some(first),
            right.then(|| get(0, 1)).flatten(),
            below.then(|| get(1, 0)).flatten(),
            (right && below).then(|| get(1, 1)).flatten(),
        ];
        Some(average(near.into_iter().flatten()))
    }

    fn at(&self, row8: usize, col8: usize) -> Option<(Mv, i32)> {
        self.mvs.get(row8 * self.cols + col8)?.get()
    }

    /// The motion vectors to ClosestPast and ClosestFuture at a position.
    pub fn tip_mvs(&self, row8: usize, col8: usize) -> [Mv; 2] {
        let [offset, past, future] = self.tip_offsets;
        self.at(row8, col8)
            .map_or([[0; 2]; 2], |(mv, _)| [project(mv, past, offset), project(mv, future, offset)])
    }

    /// get_tip_offsets(): the distances between the references, and from the
    /// current frame to each.
    pub(super) fn tip_offsets(&self) -> [i32; 3] {
        self.tip_offsets
    }
}

/// Motion field estimation and the setup of the TIP motion field. `saved` has the
/// stored motion of each reference.
pub(super) fn estimate<'s>(
    frame: &CodedFrame,
    saved: impl Fn(usize) -> Option<&'s SavedMotion>,
) -> MotionField {
    let Some(header) = &frame.header.inter else { return MotionField::default() };
    if !header.use_ref_frame_mvs {
        return MotionField::default();
    }
    let (rows, cols) = (frame.header.mi_rows as usize / 2, frame.header.mi_cols as usize / 2);
    let references = if frame.sequence.enable_mv_traj { header.num_refs() } else { 0 };
    let sb64 = frame.header.superblock_size.mi_log2() == 4;
    let unit_log2 = if sb64 || header.proj_step == 1 { 3 } else { 4 };
    let estimator = Estimator { frame, header, order_hint: frame.header.order_hint };
    let projections: Vec<_> = estimator
        .choose_projections()
        .into_iter()
        .filter_map(|projection| estimator.prepare(projection, &saved))
        .collect();
    let mut tip_offsets = [0; 3];
    let mut tip_distance = None;
    if header.tip.mode != TipFrameMode::Disabled {
        if let [Some(past), Some(future)] = header.closest {
            let hint = |i: u8| header.order_hints[usize::from(i)];
            let distance = relative_dist(hint(future), hint(past));
            let both = header.num_future_refs > 0 && header.num_past_refs > 0;
            let distance = if both { distance } else { -distance }.min(MAX_FRAME_DISTANCE);
            let to = |i: u8| relative_dist(frame.header.order_hint, hint(i));
            tip_offsets = [distance, to(past), to(future)];
            tip_distance = Some(distance);
        }
    }

    let mut mvs = vec![FieldMv::NOTHING; rows * cols];
    let step_log2 = header.proj_step.ilog2();
    let sampled_cols = cols.div_ceil(header.proj_step);
    let sampled = rows.div_ceil(header.proj_step) * sampled_cols;
    let mut trajectories = vec![NOTHING; sampled * references];
    let size = cols << unit_log2;
    let sampled_size = sampled_cols << (unit_log2 - step_log2);
    // Without trajectories there are still as many chunks.
    let mut bands: Vec<_> = trajectories.chunks_mut((sampled_size * references).max(1)).collect();
    bands.resize_with(mvs.len().div_ceil(size), Default::default);
    let bands = mvs.par_chunks_mut(size).zip(bands).enumerate();
    bands.for_each_init(
        <(Vec<_>, Vec<_>)>::default,
        |(positions, smoothed), (index, (mvs, trajectories))| {
            positions.clear();
            positions.resize(trajectories.len() * 3, NOTHING);
            let mut band = Band {
                header,
                order_hint: frame.header.order_hint,
                top: index << unit_log2,
                rows: mvs.len() / cols,
                cols,
                step: header.proj_step,
                unit_log2,
                references,
                mvs,
                trajectories,
                positions,
                smoothed,
            };
            for projection in &projections {
                band.project_frame(projection);
            }
            if header.tip.mode == TipFrameMode::Disabled {
                band.fill_gaps();
            } else if let Some(distance) = tip_distance {
                band.prepare_tip(distance);
            }
        },
    );
    MotionField { mvs, trajectories, step_log2, unit_log2, references, cols, tip_offsets }
}

/// A recorded projection of the motion vectors of one list of a reference.
struct Projection {
    reference: usize,
    /// isBwd, which is also the list
    backward: bool,
    target: Option<usize>,
}

/// A projection with what it needs from its reference.
struct PreparedProjection<'a> {
    source: usize,
    backward: bool,
    target: Option<usize>,
    saved: &'a SavedMotion,
    /// For each reference of the reference: the same frame among the references of the
    /// current frame (startRefMap), and the distance.
    ends: Vec<(Option<usize>, i32)>,
}

struct Estimator<'a> {
    frame: &'a CodedFrame,
    header: &'a InterHeader,
    order_hint: i32,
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
            !r.header.frame_type.is_intra()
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
        let source = self.frame.reference(reference);
        let expand = source.is_some_and(|r| r.header.frame_type == FrameType::Inter);
        let theirs = if expand { self.hints_of(reference) } else { &[] };
        for hint in theirs.iter().filter(|&&hint| hint != RESTRICTED) {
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
        let usable = self.hints_of(start).iter().filter(|&&hint| hint != RESTRICTED);
        let distances = usable.filter_map(|&hint| {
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
        for reference in (0..n).filter(|&i| !self.header.is_restricted(i)) {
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
            let updated = self.header.copied_ref.map(usize::from);
            let replaced = updated.is_some_and(|i| i == reference || target == Some(i));
            if self.is_eligible(reference)
                && !replaced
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
            let between = |i: usize, sign: i32| {
                let mut theirs = self.hints_of(i).iter().filter(|&&hint| hint != RESTRICTED);
                !self.header.is_restricted(i) && theirs.any(|&hint| (hint - hints[i]) * sign > 0)
            };
            let past = past.filter(|&i| between(i, 1));
            let future = future.filter(|&i| between(i, -1));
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
        for &reference in stack.iter().skip(1).rev() {
            let backward = hints[reference] < self.order_hint;
            record(reference, backward, None, MAX_PROJECTIONS);
            record(reference, !backward, None, MAX_PROJECTIONS);
        }
        if self.frame.sequence.reduced_ref_frame_mvs_mode {
            chosen.truncate(1);
        }
        chosen
    }

    fn prepare<'s>(
        &self,
        projection: Projection,
        saved: impl Fn(usize) -> Option<&'s SavedMotion>,
    ) -> Option<PreparedProjection<'s>> {
        let Projection { reference: source, backward, target } = projection;
        let saved = saved(source)?;
        let hints = &self.header.order_hints[..self.header.num_refs()];
        let end = |&hint: &i32| {
            if hint == RESTRICTED {
                return (None, 0);
            }
            let same = hints.iter().position(|&h| h == hint && h != hints[source]);
            (same, relative_dist(hints[source], hint))
        };
        let ends = self.hints_of(source).iter().map(end).collect();
        Some(PreparedProjection { source, backward, target, saved, ends })
    }
}

/// A row of superblocks, or of parts of them. Motion vectors never move to another
/// band, so that bands can be handled in parallel.
struct Band<'a> {
    header: &'a InterHeader,
    order_hint: i32,
    /// The first row, and the size in 8x8 units.
    top: usize,
    rows: usize,
    cols: usize,
    /// ProjStep
    step: usize,
    /// get_tmvp_shift(): log2 of the number of rows, except at the end of the frame.
    unit_log2: u32,
    references: usize,
    mvs: &'a mut [FieldMv],
    /// Only for positions that are a multiple of `step`, as in [`MotionField`].
    trajectories: &'a mut [Packed],
    /// TrajPos for each reference and phase.
    positions: &'a mut Vec<Packed>,
    smoothed: &'a mut Vec<FieldMv>,
}

impl Band<'_> {
    /// get_sampled_position(), if it is in this band.
    #[inline]
    fn sampled_position(&self, from: Position, mv: Mv) -> Option<Position> {
        // Truncated towards zero to units of 8 samples.
        let [row, col] = [from[0] + mv[0] / 64, from[1] + mv[1] / 64];
        if !(0..self.rows as i32).contains(&row) || !(0..self.cols as i32).contains(&col) {
            return None;
        }
        let mask = -(self.step as i32);
        Some([row & mask, col & mask])
    }

    /// check_block_position(): whether `at` is close to the unit that contains `base`,
    /// for positions in the same band.
    #[inline]
    fn is_close(&self, at: Position, base: Position) -> bool {
        let size = 1 << self.unit_log2;
        let margin = if self.step > 1 { size } else { size / 2 };
        let start = base[1] & -size;
        (start - margin..start + size + margin).contains(&at[1])
    }

    fn index(&self, at: Position) -> usize {
        at[0] as usize * self.cols + at[1] as usize
    }

    /// The index among the positions that are a multiple of `step`.
    fn sampled_index(&self, at: Position) -> usize {
        let [row, col] = at.map(|v| v as usize >> self.step.ilog2());
        row * self.cols.div_ceil(self.step) + col
    }

    fn position(&self, reference: usize, phase: usize, at: Position) -> Option<Position> {
        unpack(self.positions[(self.sampled_index(at) * self.references + reference) * 3 + phase])
    }

    fn set_position(&mut self, reference: usize, phase: usize, at: Position, value: Position) {
        let index = (self.sampled_index(at) * self.references + reference) * 3 + phase;
        self.positions[index] = pack(value);
    }

    fn trajectory(&self, reference: usize, at: Position) -> Option<Mv> {
        unpack(self.trajectories[self.sampled_index(at) * self.references + reference])
    }

    fn set_trajectory(&mut self, reference: usize, at: Position, mv: Mv) {
        let index = self.sampled_index(at) * self.references + reference;
        self.trajectories[index] = pack(clamp_stored(mv));
    }

    /// check_traj_intersect(): extends trajectories that pass through a block with a
    /// motion vector `mv` between two references.
    fn extend_trajectories(&mut self, start: usize, at: Position, end: usize, mv: Mv) {
        for phase in 0..3 {
            let Some(trajectory) = self.position(start, phase, at) else { continue };
            self.extend(start, end, phase, trajectory, mv, 1);
        }
        let Some(to) = self.sampled_position(at, mv) else { return };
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
        if let Some(position) = self.sampled_position(at, mv) {
            if self.is_close(position, at) {
                self.set_position(to, phase, position, at);
            }
        }
    }

    /// The projection process of section 7.9.3.
    fn project_frame(&mut self, projection: &PreparedProjection) {
        let &PreparedProjection { source, backward, target, saved, ref ends } = projection;
        let sign = if backward { -1 } else { 1 };
        let to_current = relative_dist(self.header.order_hints[source], self.order_hint);
        let list = usize::from(backward);
        for row in (0..self.rows).step_by(self.step) {
            let entries = saved.row(self.top + row);
            for col in (0..self.cols).step_by(self.step) {
                let entry = &entries[col];
                let Ok(reference) = usize::try_from(entry.refs[list]) else { continue };
                let at = [row as i32, col as i32];
                let mv = entry.mvs[list].map(i32::from);
                let Some(&(end, offset)) = ends.get(reference) else { continue };
                if let (true, Some(end)) = (self.references > 0, end) {
                    self.extend_trajectories(source, at, end, mv);
                }
                if offset.abs() > MAX_FRAME_DISTANCE || offset * sign < 0 {
                    continue;
                }
                let offset = offset.abs();
                let projected = project(mv, to_current * sign, offset);
                let Some(to) = self.sampled_position(at, projected) else { continue };
                if !self.is_close(at, to) {
                    continue;
                }
                let to_target = target.is_some() && target == end;
                let field = self.index(to);
                if self.mvs[field].get().is_some_and(|(_, old)| !to_target || old == offset) {
                    continue;
                }
                if self.references > 0 {
                    let phase = ((to[1] >> self.unit_log2) % 3) as usize;
                    self.set_position(source, phase, at, to);
                    self.set_trajectory(source, to, projected.map(|v| -v));
                    if let Some(end) = end {
                        let rest = project(mv, offset - to_current * sign, offset);
                        self.set_trajectory(end, to, rest);
                        if let Some(end_position) = self.sampled_position(at, mv) {
                            if self.is_close(end_position, to) {
                                self.set_position(end, phase, end_position, to);
                            }
                        }
                    }
                }
                self.mvs[field] = FieldMv::new(mv.map(|v| v * sign), offset);
            }
        }
    }

    /// Calls `fill` for the three gaps to fill in each group of 2x2 blocks. Its arguments
    /// are the index of the block to fill, and of the blocks whose mean it gets: the
    /// first one of the group, and up to three neighbors.
    fn for_each_gap(&mut self, mut fill: impl FnMut(&mut Self, usize, [Option<usize>; 4])) {
        let (rows, cols) = (self.rows, self.cols);
        // tmvp_avail()
        let unit_log2 = self.unit_log2;
        let next = |at: usize, end: usize| at + 2 < end && at >> unit_log2 == (at + 2) >> unit_log2;
        for row in (0..rows).step_by(2) {
            let below = next(row, rows);
            for col in (0..cols).step_by(2) {
                let right = next(col, cols);
                let at = row * cols + col;
                for (down, across) in [(0, 1), (1, 0), (1, 1)] {
                    if row + down < rows && col + across < cols {
                        let (right, below) = (right && across > 0, below && down > 0);
                        let near = [
                            Some(at),
                            right.then_some(at + 2),
                            below.then_some(at + 2 * cols),
                            (right && below).then_some(at + 2 * cols + 2),
                        ];
                        fill(self, at + down * cols + across, near);
                    }
                }
            }
        }
    }

    /// Section 7.10.5
    fn fill_gaps(&mut self) {
        if self.step != 2 {
            return;
        }
        self.for_each_gap(|this, gap, near| {
            let Some((_, offset)) = near[0].and_then(|at| this.mvs[at].get()) else { return };
            let mvs = near.into_iter().enumerate().filter_map(|(i, at)| {
                let (mv, own) = this.mvs[at?].get()?;
                Some(if i == 0 { mv } else { clamp_stored(project(mv, offset, own)) })
            });
            this.mvs[gap] = FieldMv::new(average(mvs), offset);
        });
    }

    /// The setup TIP motion field process of section 7.10. `distance` is refOffset.
    fn prepare_tip(&mut self, distance: i32) {
        for row in (0..self.rows).step_by(self.step) {
            for col in (0..self.cols).step_by(self.step) {
                let field = &mut self.mvs[row * self.cols + col];
                if let Some((mv, offset)) = field.get() {
                    *field = FieldMv::new(clamp_stored(project(mv, distance, offset)), distance);
                }
            }
        }
        if self.header.tip.allow_hole_fill {
            self.fill_holes();
            self.smoothed.clear();
            self.smoothed.extend_from_slice(self.mvs);
            for row in (0..self.rows).step_by(self.step) {
                for col in (0..self.cols).step_by(self.step) {
                    self.smoothed[row * self.cols + col] = self.average_around(row, col, distance);
                }
            }
            self.mvs.copy_from_slice(self.smoothed);
        }
        self.fill_gaps();
    }

    /// The indices of the four neighbors of a position in its unit.
    #[inline]
    fn neighbors(&self, row: usize, col: usize) -> impl Iterator<Item = usize> {
        let (step, at) = (self.step, row * self.cols + col);
        let in_unit = (1 << self.unit_log2) - 1;
        let right = col + step;
        [
            (row > 0).then(|| at - step * self.cols),
            (col & in_unit > 0).then(|| at - step),
            (row + step < self.rows).then_some(at + step * self.cols),
            (right & in_unit > 0 && right < self.cols).then_some(at + step),
        ]
        .into_iter()
        .flatten()
    }

    /// Section 7.10.3
    fn fill_holes(&mut self) {
        let unit = 1 << self.unit_log2;
        for left in (0..self.cols).step_by(unit) {
            for row in (0..self.rows).step_by(self.step) {
                for col in (left..(left + unit).min(self.cols)).step_by(self.step) {
                    let value = self.mvs[row * self.cols + col];
                    if value.mv == NOTHING {
                        continue;
                    }
                    for near in self.neighbors(row, col) {
                        if self.mvs[near].mv == NOTHING {
                            self.mvs[near] = value;
                        }
                    }
                }
            }
        }
    }

    /// Section 7.10.4
    fn average_around(&self, row: usize, col: usize, offset: i32) -> FieldMv {
        const WEIGHT_DIV_MULT: [i32; 6] = [0, 65536, 32768, 21845, 16384, 13107];
        let near = self.neighbors(row, col).chain([row * self.cols + col]);
        let (mut sum, mut count) = ([0; 2], 0);
        for (mv, _) in near.filter_map(|at| self.mvs[at].get()) {
            sum = [sum[0] + mv[0], sum[1] + mv[1]];
            count += 1;
        }
        if count == 0 {
            return FieldMv::NOTHING;
        }
        let factor = i64::from(WEIGHT_DIV_MULT[count]);
        FieldMv::new(sum.map(|sum| round2_signed(i64::from(sum) * factor, 16) as i32), offset)
    }
}

fn clamp_stored(mv: Mv) -> Mv {
    mv.map(|v| v.clamp(-STORED_LIMIT, STORED_LIMIT))
}

/// The mean of one to four motion vectors, see calc_avg().
fn average(mvs: impl Iterator<Item = Mv>) -> Mv {
    let (sum, count) =
        mvs.fold(([0; 2], 0), |(sum, n), mv: Mv| ([sum[0] + mv[0], sum[1] + mv[1]], n + 1));
    let (factor, shift) = [(1, 0), (1, 1), (85, 8), (1, 2)][count - 1];
    sum.map(|sum: i32| round2_signed(i64::from(sum * factor), shift) as i32)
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
