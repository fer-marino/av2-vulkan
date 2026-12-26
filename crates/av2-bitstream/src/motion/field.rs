//! The motion field: motion vectors projected from the reference frames, sections
//! 7.9 and 7.10.
use super::{Mv, SavedRows, MV_LIMIT, SLICE_ROWS8};
use crate::inter_header::RESTRICTED;
use crate::{relative_dist, CodedFrame, FrameType, InterHeader, TipFrameMode, REFS_PER_FRAME};
use av2_dsp::math::round2_signed;
use rayon::prelude::*;
use std::cell::OnceCell;
use std::ops::Range;

/// REFMVS_LIMIT
pub(super) const STORED_LIMIT: i32 = 2047;
const MAX_FRAME_DISTANCE: i32 = 31;
/// MFMV_STACK_SIZE and TIP_MFMV_STACK_SIZE
const MAX_PROJECTIONS: usize = 4;
const MAX_EARLY_PROJECTIONS: usize = 3;

/// A motion vector or position, or [`NOTHING`].
/// One integer, because reading a pair right after writing its halves is slow.
type Packed = u32;
const NOTHING: Packed = 0x8000_8000;

#[inline(always)]
fn pack(v: [i32; 2]) -> Packed {
    v[0] as u32 & 0xffff | (v[1] as u32) << 16
}

#[inline(always)]
fn halves(v: Packed) -> [i32; 2] {
    [v as i16 as i32, v as i32 >> 16]
}

fn unpack(v: Packed) -> Option<[i32; 2]> {
    (v != NOTHING).then(|| halves(v))
}

/// A value for each reference at a position, or [`NOTHING`].
type PerReference = [Packed; REFS_PER_FRAME];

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
    cols: usize,
    /// The result of get_tip_offsets()
    tip_offsets: [i32; 3],
    /// The factors for [`scale`] that lead to ClosestPast and ClosestFuture.
    tip_scales: [i32; 2],
}

impl MotionField {
    /// MotionFieldMvs with its MotionFieldOffset, if MotionFieldValid.
    pub(super) fn at(&self, row8: usize, col8: usize) -> Option<(Mv, i32)> {
        self.mvs.get(row8 * self.cols + col8)?.get()
    }

    /// The motion vectors to ClosestPast and ClosestFuture at a position.
    pub fn tip_mvs(&self, row8: usize, col8: usize) -> [Mv; 2] {
        let mv = self.at(row8, col8).map_or([0; 2], |(mv, _)| mv);
        self.tip_scales.map(|factor| scale(mv, factor))
    }

    /// get_tip_offsets(): the distances between the references, and from the
    /// current frame to each.
    pub(super) fn tip_offsets(&self) -> [i32; 3] {
        self.tip_offsets
    }
}

/// Prepares the motion field estimation and the setup of the TIP motion field.
pub(super) fn start(frame: &CodedFrame) -> (MotionField, Trajectories<'_>) {
    let Some(header) = frame.header.inter.as_ref().filter(|h| h.use_ref_frame_mvs) else {
        return Default::default();
    };
    let (rows, cols) = (frame.header.mi_rows as usize / 2, frame.header.mi_cols as usize / 2);
    let references = if frame.sequence.enable_mv_traj { header.num_refs() } else { 0 };
    let sb64 = frame.header.superblock_size.mi_log2() == 4;
    let unit_log2 = if sb64 || header.proj_step == 1 { 3 } else { 4 };
    let estimator = Estimator { frame, header, order_hint: frame.header.order_hint };
    let projections = estimator.choose_projections();
    let projections = projections.into_iter().map(|p| estimator.prepare(p)).collect();
    let mut tip_offsets = [0; 3];
    if header.tip.mode != TipFrameMode::Disabled {
        if let [Some(past), Some(future)] = header.closest {
            let hint = |i: u8| header.order_hints[usize::from(i)];
            let distance = relative_dist(hint(future), hint(past));
            let both = header.num_future_refs > 0 && header.num_past_refs > 0;
            let distance = if both { distance } else { -distance }.min(MAX_FRAME_DISTANCE);
            let to = |i: u8| relative_dist(frame.header.order_hint, hint(i));
            tip_offsets = [distance, to(past), to(future)];
        }
    }
    let layout = Layout::new(header.proj_step, unit_log2, rows, cols);
    let unit_count = rows.div_ceil(1 << unit_log2) * layout.unit_cols();
    let mut likely = vec![false; unit_count];
    if references > 0 {
        mark_likely(frame, &layout, &mut likely);
    }
    let units = vec![OnceCell::new(); unit_count];
    let trajectories = Trajectories { projections, references, layout, units, likely };
    let [offset, past, future] = tip_offsets;
    let tip_scales = [past, future].map(|to| scale_factor(to, offset));
    let mvs = vec![FieldMv::NOTHING; rows * cols];
    (MotionField { mvs, cols, tip_offsets, tip_scales }, trajectories)
}

/// Marks the units with blocks that may use trajectories. About half of them do.
fn mark_likely(frame: &CodedFrame, layout: &Layout, likely: &mut [bool]) {
    let cols = layout.unit_cols();
    let units = |mi: u16, size4: usize, count: usize| {
        let (first, shift) = (usize::from(mi), layout.unit_log2 + 1);
        first >> shift..((first + size4 - 1) >> shift).min(count - 1) + 1
    };
    let has_reference = |refs: [i8; 2]| (0..REFS_PER_FRAME as i8).contains(&refs[0]);
    let blocks = frame.parsed.blocks.iter().filter(|b| b.is_inter);
    for block in blocks.filter(|b| has_reference(b.inter.ref_frame)) {
        for row in units(block.mi_row, block.size.h4(), likely.len() / cols) {
            likely[row * cols..][units(block.mi_col, block.size.w4(), cols)].fill(true);
        }
    }
}

impl MotionField {
    /// Computes the next slices. `saved` returns the rows of a slice of the stored motion of
    /// a reference.
    pub(super) fn add_slices<'s>(
        &mut self,
        header: &InterHeader,
        trajectories: &mut Trajectories<'s>,
        slices: Range<usize>,
        saved: impl Fn(usize, usize) -> Option<SavedRows<'s>>,
    ) {
        if self.mvs.is_empty() {
            return;
        }
        for projection in &mut trajectories.projections {
            let source = projection.source;
            projection.saved.extend(slices.clone().map(|slice| saved(source, slice)));
        }
        let Trajectories { projections, layout: frame_layout, units, likely, .. } = trajectories;
        let (projections, frame_layout) = (&*projections, *frame_layout);
        let Layout { unit_log2, rows, cols, .. } = frame_layout;
        let [first, last] = [slices.start, slices.end].map(|slice| (slice * SLICE_ROWS8).min(rows));

        let tip_distance = match header.closest {
            [Some(_), Some(_)] => Some(self.tip_offsets[0]),
            _ => None,
        };
        let unit_cols = frame_layout.unit_cols();
        let mvs = self.mvs[first * cols..last * cols].par_chunks_mut(cols << unit_log2);
        let first_unit = (first >> unit_log2) * unit_cols;
        let units = units[first_unit..].par_chunks_mut(unit_cols);
        let units = units.zip(likely[first_unit..].par_chunks(unit_cols));
        let bands = mvs.zip(units).enumerate();
        bands.for_each_init(SampledField::default, |sampled, (index, (mvs, (units, likely)))| {
            let layout = Layout::new(header.proj_step, unit_log2, mvs.len() / cols, cols);
            let top = first + (index << unit_log2);
            let mut band = Band { header, layout, top, mvs, sampled };
            for projection in projections {
                band.project_frame(projection);
            }
            if header.tip.mode == TipFrameMode::Disabled {
                band.fill_gaps();
            } else if let Some(distance) = tip_distance {
                band.prepare_tip(distance);
            }
            // Deriving the motion vectors happens block by block, so it is worth doing this
            // here even though it is not always necessary.
            for (col, unit) in units.iter_mut().enumerate().filter(|(col, _)| likely[*col]) {
                *unit = project_unit(projections, frame_layout, top >> unit_log2, col).into();
            }
        });
    }
}

/// A recorded projection of the motion vectors of one list of a reference.
struct Projection {
    reference: usize,
    /// isBwd, which is also the list
    backward: bool,
    target: Option<usize>,
}

/// A projection with what it needs from its reference.
#[derive(Debug)]
struct PreparedProjection<'a> {
    source: usize,
    backward: bool,
    target: Option<usize>,
    /// The rows of each slice so far, if the reference has no errors.
    saved: Vec<Option<SavedRows<'a>>>,
    /// For each reference of the reference
    ends: Vec<End>,
}

/// The frame that a projected motion vector refers to.
#[derive(Debug)]
struct End {
    /// The same frame among the references of the current frame (startRefMap)
    reference: Option<usize>,
    /// The distance, if the motion vectors matter for the motion field.
    offset: Option<i32>,
    /// Factors of [`scale`] for the parts of the motion vector from the source to the
    /// current frame and from there to the end.
    to_current: i32,
    rest: i32,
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

    fn prepare<'s>(&self, projection: Projection) -> PreparedProjection<'s> {
        let Projection { reference: source, backward, target } = projection;
        let hints = &self.header.order_hints[..self.header.num_refs()];
        let sign = if backward { -1 } else { 1 };
        let to_current = relative_dist(hints[source], self.order_hint) * sign;
        let end = |&hint: &i32| {
            let (reference, offset) = if hint == RESTRICTED {
                (None, 0)
            } else {
                let same = hints.iter().position(|&h| h == hint && h != hints[source]);
                (same, relative_dist(hints[source], hint))
            };
            let distance = offset.abs();
            End {
                reference,
                offset: (distance <= MAX_FRAME_DISTANCE && offset * sign >= 0).then_some(distance),
                to_current: scale_factor(to_current, distance),
                rest: scale_factor(distance - to_current, distance),
            }
        };
        let ends = self.hints_of(source).iter().map(end).collect();
        PreparedProjection { source, backward, target, saved: Vec::new(), ends }
    }
}

/// The size of a part of a frame, and how motion vectors can move there.
#[derive(Clone, Copy, Debug, Default)]
struct Layout {
    /// ProjStep
    step: usize,
    step_log2: u32,
    /// get_tmvp_shift(): log2 of the size of a unit. Motion vectors move at most to a
    /// unit beside their own.
    unit_log2: u32,
    rows: usize,
    cols: usize,
}

impl Layout {
    fn new(step: usize, unit_log2: u32, rows: usize, cols: usize) -> Self {
        Self { step, step_log2: step.ilog2(), unit_log2, rows, cols }
    }

    fn unit_cols(&self) -> usize {
        self.cols.div_ceil(1 << self.unit_log2)
    }

    /// get_sampled_position(), if it is inside.
    #[inline(always)]
    fn sampled_position(&self, from: Position, mv: Mv) -> Option<Position> {
        // Truncated towards zero to units of 8 samples.
        let row = self.sampled_row(from[0], mv[0])?;
        Some([row as i32, self.sampled_col(from[1], mv[1] / 64)? as i32])
    }

    #[inline(always)]
    fn sampled_row(&self, from: i32, mv: i32) -> Option<usize> {
        let row = (from + mv / 64) as u32 as usize;
        // Negative values are too large as well.
        (row < self.rows).then_some(row & self.step.wrapping_neg())
    }

    /// `blocks` is the motion in units of 8 samples.
    #[inline(always)]
    fn sampled_col(&self, from: i32, blocks: i32) -> Option<usize> {
        let col = (from + blocks) as u32 as usize;
        (col < self.cols).then_some(col & self.step.wrapping_neg())
    }

    /// check_block_position(): the columns that are close to the unit that contains
    /// column `col`. They can be outside of the frame.
    #[inline(always)]
    fn close_cols(&self, col: i32) -> Range<i32> {
        let size = 1 << self.unit_log2;
        let margin = if self.step > 1 { size } else { size / 2 };
        let start = col & -size;
        start - margin..start + size + margin
    }
}

/// The motion trajectories of section 7.9, which connect the references. Few of them
/// matter, so this projects the motion vectors again where someone needs the result.
#[derive(Debug, Default)]
pub(super) struct Trajectories<'s> {
    projections: Vec<PreparedProjection<'s>>,
    /// Number of references with trajectories.
    references: usize,
    /// Of the whole frame
    layout: Layout,
    /// TrajMv of each unit, for the positions that are a multiple of the step.
    units: Vec<OnceCell<Vec<PerReference>>>,
    /// The units that are known from the start, because their blocks may use them.
    likely: Vec<bool>,
}

impl Trajectories<'_> {
    /// The references whose motion the field needs.
    pub fn sources(&self) -> impl Iterator<Item = usize> + '_ {
        self.projections.iter().map(|projection| projection.source)
    }

    /// get_motion_field_mv(): a motion vector to a reference at `distance`.
    pub fn mv(
        &self,
        field: &MotionField,
        reference: usize,
        distance: i32,
        row8: usize,
        col8: usize,
    ) -> Option<Mv> {
        // The caller checks MotionFieldValid first.
        let (mv, offset) = field.at(row8, col8)?;
        let trajectory = self.at(reference, row8, col8);
        Some(trajectory.unwrap_or_else(|| project(mv, distance, offset)))
    }

    /// TrajMv, if TrajValid. Section 7.9.2 fills gaps between the positions that are a
    /// multiple of the step, which happens here.
    pub fn at(&self, reference: usize, row8: usize, col8: usize) -> Option<Mv> {
        if reference >= self.references {
            return None;
        }
        let Layout { step_log2, unit_log2, rows, cols, .. } = self.layout;
        let (unit_row, unit_col) = (row8 >> unit_log2, col8 >> unit_log2);
        let unit = &self.units[unit_row * self.layout.unit_cols() + unit_col];
        let unit =
            unit.get_or_init(|| project_unit(&self.projections, self.layout, unit_row, unit_col));
        let in_unit = |at: usize| (at & ((1 << unit_log2) - 1)) >> step_log2;
        let first = in_unit(row8) << (unit_log2 - step_log2) | in_unit(col8);
        let get = |down: usize, across: usize| {
            unpack(unit[first + (down << (unit_log2 - step_log2)) + across][reference])
        };
        let mv = get(0, 0)?;
        let is_gap = |at: usize| step_log2 > 0 && at & 1 > 0;
        if !is_gap(row8) && !is_gap(col8) {
            return Some(mv);
        }
        // tmvp_avail()
        let next = |at: usize, end: usize| {
            is_gap(at) && at + 1 < end && at >> unit_log2 == (at + 1) >> unit_log2
        };
        let (below, right) = (next(row8, rows), next(col8, cols));
        let near = [
            Some(mv),
            right.then(|| get(0, 1)).flatten(),
            below.then(|| get(1, 0)).flatten(),
            (right && below).then(|| get(1, 1)).flatten(),
        ];
        Some(average(near.into_iter().flatten()))
    }
}

/// The projection process of section 7.9.3 for the trajectories that start in one
/// unit.
fn project_unit(
    projections: &[PreparedProjection],
    layout: Layout,
    unit_row: usize,
    unit_col: usize,
) -> Vec<PerReference> {
    let Layout { step, step_log2, unit_log2, rows, cols } = layout;
    let (top, left) = (unit_row << unit_log2, unit_col << unit_log2);
    let size = 1 << unit_log2;
    let layout = Layout { rows: size.min(rows - top), ..layout };
    let close = layout.close_cols(left as i32);
    let first = close.start.max(0) as usize;
    let last = cols.min(close.end as usize);
    let mut unit = UnitTrajectories {
        layout,
        left: left as i32,
        first: first as i32,
        window: (last - first).div_ceil(step),
        offsets: vec![None; (size * size) >> (2 * step_log2)],
        trajectories: vec![[NOTHING; REFS_PER_FRAME]; (size * size) >> (2 * step_log2)],
        starts: Vec::new(),
    };
    let sampled_rows = layout.rows.div_ceil(step);
    unit.starts.resize(sampled_rows * unit.window, [NOTHING; REFS_PER_FRAME]);
    for projection in projections {
        unit.project_frame(projection, top, first..last);
    }
    unit.trajectories
}

/// The trajectories that start in one unit. All positions count rows from the top of the
/// unit.
struct UnitTrajectories {
    /// The columns are those of the frame.
    layout: Layout,
    left: i32,
    /// The first column that is close to the unit.
    first: i32,
    /// Number of close columns that are a multiple of the step.
    window: usize,
    /// MotionFieldOffset, where MotionFieldValid.
    offsets: Vec<Option<i32>>,
    /// TrajMv
    trajectories: Vec<PerReference>,
    /// TrajPos of the close positions: where the trajectory starts that passes through
    /// here in a reference. With only one unit there is only one phase.
    starts: Vec<PerReference>,
}

impl UnitTrajectories {
    /// The index of a position in the unit.
    #[inline(always)]
    fn index(&self, [row, col]: Position) -> usize {
        let Layout { step_log2, unit_log2, .. } = self.layout;
        ((row as usize >> step_log2) << (unit_log2 - step_log2))
            + ((col - self.left) as usize >> step_log2)
    }

    /// The index of a position in `starts`, if it is close to the unit.
    #[inline(always)]
    fn close_index(&self, [row, col]: Position) -> Option<usize> {
        let col = (col - self.first) as u32 as usize >> self.layout.step_log2;
        let row = row as usize >> self.layout.step_log2;
        (col < self.window).then_some(row * self.window + col)
    }

    /// Continues the trajectory that starts at `at` from one reference to another.
    #[inline(always)]
    fn extend(&mut self, from: usize, to: usize, at: Position, mv: Mv) {
        let index = self.index(at);
        let trajectories = &mut self.trajectories[index];
        if trajectories[to] != NOTHING {
            return;
        }
        let known = unpack(trajectories[from]).unwrap_or_default();
        let mv = clamp_stored([known[0] + mv[0], known[1] + mv[1]]);
        trajectories[to] = pack(mv);
        let position = self.layout.sampled_position(at, mv);
        if let Some(close) = position.and_then(|position| self.close_index(position)) {
            self.starts[close][to] = pack(at);
        }
    }

    fn project_frame(&mut self, projection: &PreparedProjection, top: usize, cols: Range<usize>) {
        let &PreparedProjection { source, backward, target, ref saved, ref ends } = projection;
        let Some(saved) = saved[top / SLICE_ROWS8] else { return };
        let list = usize::from(backward);
        let Layout { step, unit_log2, rows, .. } = self.layout;
        let mut index = 0;
        for row in (0..rows).step_by(step) {
            let entries = &saved.row(top + row)[cols.clone()];
            // Neighbors often belong to the same block.
            let mut last = None;
            let mut motion = None;
            for (col, entry) in entries.iter().enumerate().step_by(step) {
                let own = index;
                index += 1;
                let key = (entry.refs[list], entry.mvs[list]);
                if last != Some(key) {
                    last = Some(key);
                    let end = usize::try_from(key.0).ok().and_then(|i| ends.get(i));
                    let mv = key.1.map(i32::from);
                    motion = end.map(|end| (end, mv, scale(mv, end.to_current)));
                }
                let Some((end, mv, projected)) = motion else { continue };
                let at = [row as i32, (cols.start + col) as i32];
                let mut end_index = None;
                if let Some(end) = end.reference {
                    // check_traj_intersect(): extends trajectories that pass through a
                    // block with a motion vector between two references.
                    if let Some(start) = unpack(self.starts[own][source]) {
                        self.extend(source, end, start, mv);
                    }
                    let position = self.layout.sampled_position(at, mv);
                    end_index = position.and_then(|position| self.close_index(position));
                    if let Some(start) = end_index.and_then(|i| unpack(self.starts[i][end])) {
                        self.extend(end, source, start, mv.map(|v| -v));
                    }
                }
                let Some(offset) = end.offset else { continue };
                let Some(to) = self.layout.sampled_position(at, projected) else { continue };
                if (to[1] - self.left) as u32 >> unit_log2 != 0 {
                    continue;
                }
                let to_target = target.is_some() && target == end.reference;
                let index = self.index(to);
                let old = self.offsets[index];
                if old.is_some_and(|old| !to_target || old == offset) {
                    continue;
                }
                self.offsets[index] = Some(offset);
                self.starts[own][source] = pack(to);
                let trajectories = &mut self.trajectories[index];
                trajectories[source] = pack(clamp_stored(projected.map(|v| -v)));
                let Some(reference) = end.reference else { continue };
                trajectories[reference] = pack(clamp_stored(scale(mv, end.rest)));
                if let Some(end) = end_index {
                    self.starts[end][reference] = pack(to);
                }
            }
        }
    }
}

/// What the projection does for all blocks of a row with the same motion vector.
#[derive(Clone, Copy)]
struct Step {
    /// The index where the row starts that they move to.
    row: usize,
    /// How far they move, in units of 8 samples.
    cols: i32,
    to_target: bool,
    mv: FieldMv,
}

/// A row of superblocks, or of parts of them. Motion vectors never move to another
/// band, so that bands can be handled in parallel.
struct Band<'a> {
    header: &'a InterHeader,
    layout: Layout,
    top: usize,
    mvs: &'a mut [FieldMv],
    /// Memory for the setup of the TIP motion field.
    sampled: &'a mut SampledField,
}

impl Band<'_> {
    /// The projection process of section 7.9.3 without the trajectories.
    fn project_frame(&mut self, projection: &PreparedProjection) {
        let &PreparedProjection { backward, target, ref saved, ref ends, .. } = projection;
        let Some(saved) = saved[self.top / SLICE_ROWS8] else { return };
        let sign = if backward { -1 } else { 1 };
        let list = usize::from(backward);
        let layout = self.layout;
        for row in (0..layout.rows).step_by(layout.step) {
            let entries = saved.row(self.top + row);
            // Neighbors often belong to the same block.
            let mut last = None;
            let mut step = None;
            for (col, entry) in entries.iter().enumerate().step_by(layout.step) {
                let key = (entry.refs[list], entry.mvs[list]);
                if last != Some(key) {
                    last = Some(key);
                    step = usize::try_from(key.0).ok().and_then(|i| ends.get(i)).and_then(|end| {
                        let offset = end.offset?;
                        let mv = key.1.map(i32::from);
                        let moved = scale(mv, end.to_current);
                        Some(Step {
                            row: layout.sampled_row(row as i32, moved[0])? * layout.cols,
                            cols: moved[1] / 64,
                            to_target: target.is_some() && target == end.reference,
                            mv: FieldMv::new(mv.map(|v| v * sign), offset),
                        })
                    });
                }
                let Some(step) = step else { continue };
                let Some(to) = layout.sampled_col(col as i32, step.cols) else { continue };
                if !layout.close_cols(to as i32).contains(&(col as i32)) {
                    continue;
                }
                let old = &mut self.mvs[step.row + to];
                if old.mv == NOTHING || (step.to_target && old.offset != step.mv.offset) {
                    *old = step.mv;
                }
            }
        }
    }

    /// Calls `fill` for the three gaps to fill in each group of 2x2 blocks. Its arguments
    /// are the index of the block to fill, and of the blocks whose mean it gets: the
    /// first one of the group, and up to three neighbors.
    fn for_each_gap(&mut self, mut fill: impl FnMut(&mut Self, usize, [Option<usize>; 4])) {
        let (rows, cols) = (self.layout.rows, self.layout.cols);
        // tmvp_avail()
        let unit_log2 = self.layout.unit_log2;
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
        if self.layout.step != 2 {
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
        let Layout { step, step_log2, unit_log2, rows, cols } = self.layout;
        let factors: [i32; MAX_FRAME_DISTANCE as usize + 1] =
            std::array::from_fn(|offset| scale_factor(distance, offset as i32));
        let sampled = &mut *self.sampled;
        sampled.reset(rows.div_ceil(step), cols.div_ceil(step), unit_log2 - step_log2);
        let rows = self.mvs.chunks_exact(cols).step_by(step);
        for (row, mvs) in rows.enumerate() {
            let [to_row, to_col, valid] = sampled.rows_mut(row);
            for (col, mv) in mvs.iter().step_by(step).enumerate() {
                let [v0, v1] = halves(mv.mv);
                let found = mv.mv != NOTHING;
                let factor = factors[usize::from(mv.offset as u8 & 31)];
                let mv = clamp_stored(scale([v0, v1], if found { factor } else { 0 }));
                (to_row[col], to_col[col], valid[col]) = (mv[0], mv[1], i32::from(found));
            }
        }
        if self.header.tip.allow_hole_fill {
            sampled.fill_holes();
            sampled.smooth();
        }
        let rows = self.mvs.chunks_exact_mut(cols).step_by(step);
        for (row, mvs) in rows.enumerate() {
            let [from_row, from_col, valid] = sampled.rows_mut(row);
            for (col, mv) in mvs.iter_mut().step_by(step).enumerate() {
                let found = FieldMv::new([from_row[col], from_col[col]], distance);
                *mv = if valid[col] != 0 { found } else { FieldMv::NOTHING };
            }
        }
        self.fill_gaps();
    }
}

/// The motion vectors of a band at the positions that are a multiple of the step. The
/// loops over them have no branches, so that the compiler can handle several at once.
#[derive(Default)]
struct SampledField {
    rows: usize,
    cols: usize,
    /// log2 of the size of a unit
    unit_log2: u32,
    /// The rows and columns of the motion vectors, which are zero where nothing is valid,
    /// and one where something is.
    values: [Vec<i32>; 3],
    smoothed: [Vec<i32>; 3],
    /// Whether the left and the right neighbor are in the same unit.
    in_unit: Vec<[i32; 2]>,
}

impl SampledField {
    fn reset(&mut self, rows: usize, cols: usize, unit_log2: u32) {
        (self.rows, self.cols, self.unit_log2) = (rows, cols, unit_log2);
        for values in self.values.iter_mut().chain(&mut self.smoothed) {
            values.resize(rows * cols, 0);
        }
        let last = (1 << unit_log2) - 1;
        self.in_unit.clear();
        self.in_unit.extend((0..cols).map(|col| {
            let right = col & last < last && col + 1 < cols;
            [i32::from(col & last > 0), i32::from(right)]
        }));
    }

    fn rows_mut(&mut self, row: usize) -> [&mut [i32]; 3] {
        let cols = self.cols;
        self.values.each_mut().map(|values| &mut values[row * cols..][..cols])
    }

    /// Section 7.10.3: copies motion vectors to the neighbors in the same unit without
    /// one.
    fn fill_holes(&mut self) {
        let Self { rows, cols, .. } = *self;
        let unit = 1 << self.unit_log2;
        let [value_rows, value_cols, valid] = &mut self.values;
        for left in (0..cols).step_by(unit) {
            let end = (left + unit).min(cols);
            let is_full = |row: usize| {
                valid[row * cols + left..row * cols + end].iter().fold(1, |all, v| all & v) != 0
            };
            if (0..rows).all(is_full) {
                continue;
            }
            for row in 0..rows {
                for col in left..end {
                    let at = row * cols + col;
                    if valid[at] == 0 {
                        continue;
                    }
                    let mut fill = |near: usize| {
                        if valid[near] == 0 {
                            valid[near] = 1;
                            value_rows[near] = value_rows[at];
                            value_cols[near] = value_cols[at];
                        }
                    };
                    if row > 0 {
                        fill(at - cols);
                    }
                    if col > left {
                        fill(at - 1);
                    }
                    if row + 1 < rows {
                        fill(at + cols);
                    }
                    if col + 1 < end {
                        fill(at + 1);
                    }
                }
            }
        }
    }

    /// Section 7.10.4: the mean of each motion vector and its neighbors in the same unit.
    fn smooth(&mut self) {
        let Self { rows, cols, .. } = *self;
        // The sum of a position and its neighbors.
        for (values, sums) in self.values.iter().zip(&mut self.smoothed) {
            for row in 0..rows {
                let own = &values[row * cols..][..cols];
                let above = if row > 0 { &values[(row - 1) * cols..][..cols] } else { &[] };
                let below = values.get((row + 1) * cols..(row + 2) * cols).unwrap_or(&[]);
                let sums = &mut sums[row * cols..][..cols];
                sums.copy_from_slice(own);
                for near in [above, below] {
                    sums.iter_mut().zip(near).for_each(|(sum, v)| *sum += v);
                }
                let pairs = sums[1..].iter_mut().zip(own).zip(&self.in_unit[1..]);
                pairs.for_each(|((sum, left), in_unit)| *sum += left * in_unit[0]);
                let pairs = sums.iter_mut().zip(&own[1..]).zip(&self.in_unit);
                pairs.for_each(|((sum, right), in_unit)| *sum += right * in_unit[1]);
            }
        }
        let [sum_rows, sum_cols, counts] = &mut self.smoothed;
        for ((row, col), count) in sum_rows.iter_mut().zip(sum_cols).zip(counts) {
            // WEIGHT_DIV_MULT. Nothing is valid where the count is zero.
            let factor = match *count {
                ..=1 => 65536,
                2 => 32768,
                3 => 21845,
                4 => 16384,
                _ => 13107,
            };
            // At most 2047 * 65536, so this fits.
            let mean = |sum: i32| (sum * factor + (1 << 15) + (sum >> 31)) >> 16;
            (*row, *col) = (mean(*row), mean(*col));
            *count = i32::from(*count > 0);
        }
        std::mem::swap(&mut self.values, &mut self.smoothed);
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

/// The factor for [`scale`], which has 14 fractional bits.
fn scale_factor(numerator: i32, denominator: i32) -> i32 {
    const DIV_MULT: [i32; 32] = [
        0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170,
        1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
    ];
    let numerator = numerator.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
    numerator * DIV_MULT[denominator.min(MAX_FRAME_DISTANCE) as usize]
}

/// get_mv_projection() for a stored motion vector.
#[inline(always)]
fn scale(mv: Mv, factor: i32) -> Mv {
    // At most 2047 * 31 * 16384, so this fits.
    mv.map(|v| {
        let scaled = v * factor;
        // round2_signed()
        ((scaled + (1 << 13) + (scaled >> 31)) >> 14).clamp(-MV_LIMIT, MV_LIMIT)
    })
}

/// get_mv_projection()
pub(super) fn project(mv: Mv, numerator: i32, denominator: i32) -> Mv {
    let factor = i64::from(scale_factor(numerator, denominator));
    mv.map(|v| round2_signed(i64::from(v) * factor, 14) as i32)
        .map(|v| v.clamp(-MV_LIMIT, MV_LIMIT))
}
