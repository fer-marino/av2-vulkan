//! The in-loop filters, sections 7.17 to 7.20.
use crate::inter::{SubPu, SubPus};
use av2_bitstream::*;
use av2_dsp::plane::Plane;
use av2_dsp::restoration::{self, Classifier, GdfTables, Padded};
use av2_dsp::{ccso, cdef, deblock};
use std::ops::Range;

/// The frame that is filtered. Positions are in luma 4x4 units if not stated.
pub struct Filters<'a> {
    pub seq: &'a SequenceHeader,
    pub h: &'a FrameHeader,
    pub parsed: &'a ParsedFrame,
    pub sub_pus: &'a SubPus,
    /// Those of luma and of chroma
    pub tx_maps: [Grid<TxInfo>; 2],
}

impl Filters<'_> {
    fn bit_depth(&self) -> u32 {
        self.seq.bit_depth.into()
    }

    fn subsampling(&self, plane: usize) -> (u32, u32) {
        if plane > 0 { self.seq.chroma_format.subsampling() } else { (0, 0) }
    }

    /// The block that covers a position, in the partition tree of a plane.
    fn block(&self, plane: usize, row: usize, col: usize) -> &Block {
        let index = self.parsed.block_map[usize::from(plane > 0)].at(row, col);
        &self.parsed.blocks[index as usize]
    }

    /// Rows and columns that filters of a block can read.
    fn region(&self, row: usize, col: usize) -> [Range<usize>; 2] {
        let tiles = &self.h.tiles;
        if self.seq.disable_loopfilters_across_tiles {
            tiles.bounds(tiles.containing(row, col), self.h.mi_rows, self.h.mi_cols)
        } else {
            [0..self.h.mi_rows as usize, 0..self.h.mi_cols as usize]
        }
    }

    /// The deblocking filter for TIP process, section 7.16: filters the edges of the
    /// parts that were predicted from the motion field.
    fn deblock_tip(&self, planes: &mut [Plane], tip: &TipParams) {
        let quant = &self.h.quant;
        let fine = self.seq.enable_tip_refinemv && tip.interp_filter == interp_filter::SHARP;
        let part = if fine { 8 } else { 16 };
        let tiles = &self.h.tiles;
        for (plane, samples) in planes.iter_mut().enumerate() {
            let level = quant.base_q_idx + quant.ac_delta[plane];
            let (q_threshold, side_threshold) =
                deblock::thresholds(level, quant.quantizer(level, 0), self.bit_depth());
            let (ss_x, ss_y) = self.subsampling(plane);
            let sides = [
                (&tiles.col_starts, ss_x, samples.width, samples.height, 1, samples.stride),
                (&tiles.row_starts, ss_y, samples.height, samples.width, samples.stride, 1),
            ];
            for (pass, (starts, ss, end, length, across, along)) in sides.into_iter().enumerate() {
                let size = part >> ss;
                for position in (size..end).step_by(size) {
                    let luma = position << ss;
                    let tile_edge =
                        starts.iter().any(|&s| (s as usize) << tiles.sb_shift == luma / 4);
                    if tile_edge && self.seq.disable_loopfilters_across_tiles {
                        continue;
                    }
                    let strong_edge = if pass == 0 { tile_edge } else { luma % 64 == 0 };
                    let (max_width_p, max_width_q) =
                        deblock::max_widths(size, plane > 0, strong_edge);
                    for i in (0..length).step_by(4) {
                        let edge = deblock::Edge {
                            start: position * across + i * along,
                            across,
                            along,
                            max_width_p,
                            max_width_q,
                            q_threshold,
                            side_threshold,
                            lossless_p: false,
                            lossless_q: false,
                        };
                        deblock::filter(&mut samples.data, &edge, self.bit_depth());
                    }
                }
            }
        }
    }

    pub fn deblock(&self, planes: &mut [Plane]) {
        if let Some(tip) = self.h.inter.as_ref().map(|i| &i.tip)
            && tip.mode == TipFrameMode::AsOutput
        {
            if tip.deblock {
                self.deblock_tip(planes, tip);
            }
            return;
        }
        if !self.h.deblock[0] && !self.h.deblock[1] {
            return;
        }
        for (plane, samples) in planes.iter_mut().enumerate() {
            for pass in 0..2 {
                let index = if plane == 0 { pass } else { plane + 1 };
                if !self.h.deblock[index] {
                    continue;
                }
                let (ss_x, ss_y) = self.subsampling(plane);
                for row in (0..self.h.mi_rows as usize).step_by(1 << ss_y) {
                    for col in (0..self.h.mi_cols as usize).step_by(1 << ss_x) {
                        if let Some(edge) = self.deblock_edge(plane, pass, row, col, samples) {
                            deblock::filter(&mut samples.data, &edge, self.bit_depth());
                        }
                    }
                }
            }
        }
    }

    /// The edge deblocking filter process up to the filter choice. `pass` 0 is
    /// for vertical edges, 1 for horizontal ones.
    fn deblock_edge(
        &self,
        plane: usize,
        pass: usize,
        row: usize,
        col: usize,
        samples: &Plane,
    ) -> Option<deblock::Edge> {
        let vertical = pass == 0;
        let (ss_x, ss_y) = self.subsampling(plane);
        let position = if vertical { col } else { row };
        if position == 0 || !self.parsed.active.at(row / 16, col / 16) {
            return None;
        }
        let (starts, shift) = if vertical {
            (&self.h.tiles.col_starts, self.h.tiles.sb_shift)
        } else {
            (&self.h.tiles.row_starts, self.h.tiles.sb_shift)
        };
        let tile_edge = starts.iter().any(|&s| (s as usize) << shift == position);
        if tile_edge && self.seq.disable_loopfilters_across_tiles {
            return None;
        }
        let (previous_row, previous_col) =
            if vertical { (row, col - (1 << ss_x)) } else { (row - (1 << ss_y), col) };
        let info = |row: usize, col: usize| self.tx_maps[plane.min(1)].at(row >> ss_y, col >> ss_x);
        let (q, p) = (info(row, col), info(previous_row, previous_col));
        let tx_edge = q.position() != p.position();
        let sub_pus = self.h.inter.as_ref().is_some_and(|i| i.allow_df_sub_pu);
        if !tx_edge && !sub_pus {
            return None;
        }
        let (block_q, block_p) =
            (self.block(plane, row, col), self.block(plane, previous_row, previous_col));
        let length = |(w, h)| if vertical { w } else { h };
        let tx_length = |info: TxInfo| 1 << length(info.log2_dims());
        let (mut size_q, mut size_p) = (tx_length(q), tx_length(p));
        let mut sub_pu_edge = false;
        if sub_pus {
            let sub_q = self.sub_pu(plane, block_q, row, col);
            let sub_p = self.sub_pu(plane, block_p, previous_row, previous_col);
            if sub_q.position() != sub_p.position() {
                let length = |s: SubPu| 1 << length(s.log2_dims());
                (size_q, sub_pu_edge) = sub_pu_length(size_q, length(sub_q), tx_edge);
                (size_p, _) = sub_pu_length(size_p, length(sub_p), tx_edge);
            }
        }
        let start = match (plane > 0, vertical) {
            (false, true) => block_q.mi_col,
            (false, false) => block_q.mi_row,
            (true, true) => block_q.chroma_mi_col,
            (true, false) => block_q.chroma_mi_row,
        };
        let block_edge = usize::from(start) == position;
        sub_pu_edge &= !block_edge;
        // Chroma of a separate partition tree has no skip flag.
        let skip = block_q.skip && block_q.is_inter && block_q.has_luma;
        if !tx_edge && !sub_pu_edge || !block_edge && skip && !sub_pu_edge {
            return None;
        }
        if block_q.lossless && block_p.lossless {
            return None;
        }
        let (q_q, side_q) = self.deblock_strength(block_q, plane, pass);
        let (q_p, side_p) = self.deblock_strength(block_p, plane, pass);
        if (q_q == 0 || side_q == 0) && (q_p == 0 || side_p == 0) {
            return None;
        }
        let combine = |a: i32, b: i32| if a != 0 && b != 0 { (a + b + 1) >> 1 } else { a.max(b) };

        let mut size = size_q.min(size_p);
        // Long filters do not reach over the end of the frame.
        let reach = if plane == 0 { 16 } else { 8 };
        let (x, y) = ((col * 4) >> ss_x, (row * 4) >> ss_y);
        let left = if vertical { samples.width - x } else { samples.height - y };
        if left < reach {
            size = size.min(reach);
        }
        let weaker = if tx_edge { 0 } else { 3 };
        let superblock_edge = if vertical { tile_edge } else { row.is_multiple_of(16) };
        let (max_width_p, max_width_q) = deblock::max_widths(size, plane > 0, superblock_edge);
        let steps = (1, samples.stride);
        let (across, along) = if vertical { steps } else { (steps.1, steps.0) };
        Some(deblock::Edge {
            start: y * samples.stride + x,
            across,
            along,
            max_width_p,
            max_width_q,
            q_threshold: combine(q_q, q_p) >> weaker,
            side_threshold: combine(side_q, side_p) >> weaker,
            lossless_p: block_p.lossless,
            lossless_q: block_q.lossless,
        })
    }

    /// SubPuSize with its position, by default the whole block.
    fn sub_pu(&self, plane: usize, b: &Block, row: usize, col: usize) -> SubPu {
        let own = |grids: &[Grid<SubPu>; 2]| grids[usize::from(plane > 0)].at(row, col);
        let own = self.sub_pus.as_ref().map(own).filter(|own| !own.is_none());
        own.unwrap_or_else(|| {
            let (row, col, size) = if plane > 0 {
                (b.chroma_mi_row, b.chroma_mi_col, b.chroma_mi_size)
            } else {
                (b.mi_row, b.mi_col, b.size)
            };
            // Max_Tx_Size_Rect
            let size = (size.width().min(64), size.height().min(64));
            SubPu::new((row.into(), col.into()), size)
        })
    }

    /// The adaptive filter strength process, section 7.17.5.
    fn deblock_strength(&self, b: &Block, plane: usize, pass: usize) -> (i32, i32) {
        let quant = &self.h.quant;
        let qindex = self.h.qindex(b.segment_id.into(), Some(b.q_index.into()));
        let delta = quant.ac_delta[plane];
        let clamped =
            if qindex == 0 && delta <= 0 { 0 } else { (qindex + delta).clamp(1, quant.max_q) };
        let index = if plane == 0 { pass } else { plane + 1 };
        // DF_DELTA_SCALE is 8.
        let level = clamped + 8 * self.h.deblock_delta_q[index];
        deblock::thresholds(level, quant.quantizer(level, 0), self.bit_depth())
    }

    /// Returns CdefFrame.
    pub fn cdef(&self, planes: &[Plane]) -> Vec<Plane> {
        let mut out = planes.to_vec();
        let Some(params) = &self.h.cdef else { return out };
        for row in (0..self.h.mi_rows as usize).step_by(2) {
            for col in (0..self.h.mi_cols as usize).step_by(2) {
                let index = self.parsed.cdef_idx.at(row / 16, col / 16);
                if let Ok(index) = usize::try_from(index) {
                    self.cdef_block(planes, &mut out, row, col, params, params.strengths[index]);
                }
            }
        }
        out
    }

    fn cdef_block(
        &self,
        planes: &[Plane],
        out: &mut [Plane],
        row: usize,
        col: usize,
        params: &CdefParams,
        strength: CdefStrength,
    ) {
        /// Cdef_Uv_Dir for 4:2:2.
        const DIRECTIONS_422: [usize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
        let lossless = |plane: usize| {
            let units = [(0, 0), (0, 1), (1, 0), (1, 1)];
            units.iter().any(|(i, j)| self.block(plane, row + i, col + j).lossless)
        };
        if lossless(0) {
            return;
        }
        let skips = |(i, j): (usize, usize)| self.block(0, row + i, col + j).skip;
        if !params.on_skip_txfm && [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().all(skips) {
            return;
        }
        let bit_depth = self.bit_depth();
        let shift = bit_depth - 8;
        let (luma_direction, variance) = cdef::direction(&planes[0], col * 4, row * 4, bit_depth);
        let [rows, cols] = self.region(row, col);
        for plane in 0..planes.len() {
            if plane == 1 && lossless(1) {
                return;
            }
            let (primary, secondary) = if plane == 0 {
                (strength.y_pri, strength.y_sec)
            } else {
                (strength.uv_pri, strength.uv_sec)
            };
            let (mut primary, secondary) =
                (i32::from(primary) << shift, i32::from(secondary) << shift);
            let direction = if primary == 0 {
                0
            } else if plane > 0 && self.subsampling(1) == (1, 0) {
                DIRECTIONS_422[luma_direction]
            } else {
                luma_direction
            };
            if plane == 0 {
                let log2 = (variance >> 6).max(1).ilog2().min(12) as i32;
                primary = if variance != 0 { (primary * (4 + log2) + 8) >> 4 } else { 0 };
            }
            let params = cdef::Params {
                primary,
                secondary,
                damping: i32::from(params.damping) + shift as i32 - i32::from(plane > 0),
                direction,
                bit_depth,
            };
            let (ss_x, ss_y) = self.subsampling(plane);
            let scale = |r: &Range<usize>, ss: u32| (r.start * 4) >> ss..(r.end * 4) >> ss;
            cdef::filter(
                &planes[plane],
                &mut out[plane],
                ((col * 4) >> ss_x, (row * 4) >> ss_y),
                (8 >> ss_x, 8 >> ss_y),
                (&scale(&cols, ss_x), &scale(&rows, ss_y)),
                &params,
            );
        }
    }

    /// Adds offsets to `out`, based on the deblocked luma samples.
    pub fn ccso(&self, luma: &Plane, out: &mut [Plane]) {
        for (plane, out) in out.iter_mut().enumerate() {
            let Some(params) = &self.h.ccso[plane] else { continue };
            let (ss_x, ss_y) = self.subsampling(plane);
            let shift = self.h.ccso_luma_size_log2 - 2;
            for row in (0..self.h.mi_rows as usize).step_by(1 << ss_y) {
                for col in (0..self.h.mi_cols as usize).step_by(1 << ss_x) {
                    if self.parsed.ccso_blocks[plane].at(row >> shift, col >> shift)
                        && self.parsed.active.at(row / 16, col / 16)
                        && !self.block(plane, row, col).lossless
                    {
                        let at = ((row * 4) >> ss_y, (col * 4) >> ss_x);
                        self.ccso_block(luma, out, at, (ss_x, ss_y), self.region(row, col), params);
                    }
                }
            }
        }
    }

    /// Filters a 4x4 block at a position in samples of its plane.
    fn ccso_block(
        &self,
        luma: &Plane,
        out: &mut Plane,
        (y0, x0): (usize, usize),
        (ss_x, ss_y): (u32, u32),
        [rows, cols]: [Range<usize>; 2],
        params: &CcsoPlane,
    ) {
        let bit_depth = self.bit_depth();
        let quant_step =
            ccso::QUANT_SIZE[usize::from(params.scale_idx)][usize::from(params.quant_idx)];
        let (dy, dx) = ccso::POSITIONS[usize::from(params.ext_filter)];
        for y in y0..y0 + 4 {
            for x in x0..x0 + 4 {
                let (luma_x, luma_y) = (x << ss_x, y << ss_y);
                let center = luma.at(luma_x, luma_y);
                let band = center >> (bit_depth - u32::from(params.max_band_log2));
                let class = |sign: isize| {
                    if params.bo_only {
                        return 0;
                    }
                    let x = luma_x.saturating_add_signed(sign * dx);
                    let y = luma_y.saturating_add_signed(sign * dy);
                    let x = x.clamp(cols.start * 4, cols.end * 4 - 1);
                    let y = y.clamp(rows.start * 4, rows.end * 4 - 1);
                    ccso::score(luma.at(x, y) - center, quant_step, params.edge_clf)
                };
                let offset = params.offsets[band as usize][class(1)][class(-1)];
                let sample = &mut out.data[y * out.stride + x];
                let value = i32::from(*sample) + i32::from(offset);
                *sample = value.clamp(0, (1 << bit_depth) - 1) as u16;
            }
        }
    }

    /// Loop restoration and guided detail filter. `deblocked` is CurrFrame,
    /// `source` is the output of CCSO; returns LrFrame.
    pub fn restore(&self, deblocked: &[Plane], source: Vec<Plane>) -> Vec<Plane> {
        let needs = |plane: usize| {
            self.h.lr[plane].restoration_type != RestorationType::None
                || (plane == 0 && self.h.gdf.is_some())
        };
        if !(0..source.len()).any(needs) {
            return source;
        }
        let mut out: Vec<Option<Plane>> = vec![None; source.len()];
        for plane in 0..source.len() {
            if !needs(plane) {
                continue;
            }
            let mut target = source[plane].clone();
            for tile in 0..self.h.tiles.count() {
                let [rows, cols] = self.h.tiles.bounds(tile, self.h.mi_rows, self.h.mi_cols);
                // Stripes are 64 luma rows high and start 8 rows early.
                let mut row = rows.start;
                while row < rows.end {
                    let next = rows.start + ((row - rows.start + 2) / 16 + 1) * 16 - 2;
                    let stripe = Stripe {
                        filters: self,
                        deblocked,
                        source: &source,
                        tile: [rows.clone(), cols.clone()],
                        rows: row..next.min(rows.end),
                        start: (rows.start * 4 + (row - rows.start + 2) / 16 * 64) as isize - 8,
                    };
                    stripe.restore(plane, &mut target);
                    row = next;
                }
            }
            out[plane] = Some(target);
        }
        source
            .into_iter()
            .zip(out)
            .map(|(original, filtered)| filtered.unwrap_or(original))
            .collect()
    }
}

/// Chooses the tables of the guided detail filter; see section 7.20.1.
pub fn gdf_tables(h: &FrameHeader, gdf: &GdfParams, bit_depth: u32) -> GdfTables {
    let base = if h.inter.is_some() { 110 } else { 85 };
    let diff = h.quant.base_q_idx - base - 24 * (bit_depth as i32 - 8);
    let qp = ((diff - 37) / 25).clamp(0, 2) as usize + usize::from(gdf.pic_qc_idx);
    let reference = h.inter.as_ref().map_or(0, |inter| {
        let refs = (0..inter.num_refs().min(2)).filter(|&i| !inter.is_restricted(i));
        match refs.map(|i| inter.frame_distance[i].abs()).max().unwrap_or(0) {
            1 => 1,
            2 => 2,
            3..=5 => 3,
            6..=10 => 4,
            _ => 5,
        }
    });
    GdfTables { reference, qp }
}

/// filt_max_size(): the transform length to use at the edge of a part of a block that
/// was predicted on its own, and whether it counts as an edge.
fn sub_pu_length(tx: usize, sub_pu: usize, tx_edge: bool) -> (usize, bool) {
    if tx < sub_pu {
        (tx, false)
    } else if !tx_edge && tx == 8 {
        (4, true)
    } else if !tx_edge && tx == 16 && sub_pu == 16 {
        (8, true)
    } else {
        (sub_pu, true)
    }
}

/// A stripe of 64 luma rows, less at the start and end of a tile.
struct Stripe<'a> {
    filters: &'a Filters<'a>,
    deblocked: &'a [Plane],
    source: &'a [Plane],
    tile: [Range<usize>; 2],
    rows: Range<usize>,
    /// unclippedStripeStartY
    start: isize,
}

impl Stripe<'_> {
    /// LumaStartY, LumaEndY and LumaStartX, LumaEndX.
    fn limits(&self) -> [(isize, isize); 2] {
        let region = self.filters.region(self.rows.start, self.tile[1].start);
        region.map(|r| (r.start as isize * 4, r.end as isize * 4 - 1))
    }

    /// get_source_sample()
    fn sample(&self, plane: usize, limits: &[(isize, isize); 2], x: isize, y: isize) -> i32 {
        let (ss_x, ss_y) = self.filters.subsampling(plane);
        let [(start_y, end_y), (start_x, end_x)] = *limits;
        let x = x.clamp(start_x >> ss_x, end_x >> ss_x);
        let y = y.clamp(start_y >> ss_y, end_y >> ss_y);
        let first = start_y.max(self.start) >> ss_y;
        let last = end_y.min(self.start + 63) >> ss_y;
        let (samples, y) = if y < first {
            (&self.deblocked[plane], y.max(first - 2))
        } else if y > last {
            (&self.deblocked[plane], y.min(last + 2))
        } else {
            (&self.source[plane], y)
        };
        samples.at(x as usize, y as usize)
    }

    /// get_luma_sample(): luma at the resolution of the chroma planes.
    fn luma_sample(&self, limits: &[(isize, isize); 2], x: isize, y: isize) -> i32 {
        let (ss_x, ss_y) = self.filters.subsampling(1);
        let [_, (start_x, end_x)] = *limits;
        let last_y = self.filters.h.mi_rows as isize * 4 - 1 - ss_y as isize;
        let x = (x << ss_x).clamp(start_x, end_x - ss_x as isize);
        let y = (y << ss_y).clamp(0, last_y);
        let at = |dx: isize, dy: isize| self.sample(0, limits, x + dx, y + dy);
        match (ss_x, ss_y, self.filters.seq.cfl_ds_filter_index % 3) {
            (1, 1, 0) => (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) >> 2,
            (1, 1, 1) => (2 * at(0, 0) + 2 * at(0, 1)) >> 2,
            _ => at(0, 0),
        }
    }

    fn restore(&self, plane: usize, out: &mut Plane) {
        let Filters { h, parsed, .. } = *self.filters;
        let bit_depth = self.filters.bit_depth();
        let (ss_x, ss_y) = self.filters.subsampling(plane);
        let lr = &h.lr[plane];
        let [tile_rows, tile_cols] = &self.tile;
        let limits = self.limits();
        let origin = ((tile_cols.start * 4) >> ss_x, (self.rows.start * 4) >> ss_y);
        let size = ((tile_cols.len() * 4) >> ss_x, (self.rows.len() * 4) >> ss_y);
        let source = Padded::new(origin, size, |x, y| self.sample(plane, &limits, x, y));
        let luma =
            (plane > 0).then(|| Padded::new(origin, size, |x, y| self.luma_sample(&limits, x, y)));
        let base_q = h.quant.base_q_idx;
        let classifier = Classifier::new(base_q, h.quant.quantizer(base_q, 0), bit_depth);
        let gdf = h.gdf.as_ref().filter(|_| plane == 0);

        // The restoration unit of a position relative to the tile.
        let unit = lr.unit_size.max(1) as usize;
        let unit_index = |tile: &Range<usize>, position: usize, offset: usize, ss: u32| {
            let units = ((((tile.len() * 4) >> ss) + unit / 2) / unit).max(1);
            let index = (((position - tile.start) * 4 + offset) >> ss) / unit;
            ((tile.start * 4) >> ss) / unit + index.min(units - 1)
        };
        for row in self.rows.clone() {
            // The state of the whole stripe is that of its last rows.
            let stripe_row = ((row + 2) / 16 * 16).min(tile_rows.end - 1);
            for col in tile_cols.clone() {
                if self.filters.block(plane, row, col).lossless
                    || !parsed.active.at(stripe_row / 16, col / 16)
                {
                    continue;
                }
                let (x0, y0) = ((col * 4) >> ss_x, (row * 4) >> ss_y);
                let (w, h4) = (4 >> ss_x, 4 >> ss_y);
                let position = (x0 as isize, y0 as isize);
                let class = || {
                    let block = (col / 16 * 64) as isize;
                    let block_end = (tile_cols.end as isize * 4 - 1).min(block + 63);
                    let [(start_y, end_y), _] = limits;
                    let first = start_y.max(self.start).max(tile_rows.start as isize * 4);
                    let last = end_y.min(self.start + 63).min(tile_rows.end as isize * 4 - 1);
                    classifier.class(&source, position, block_end, |x, y| {
                        let (x, y) = (x.clamp(block, block_end), y.clamp(first, last));
                        self.filters.tx_maps[0].at(y as usize / 4, x as usize / 4).skip()
                    })
                };
                let mut write = |f: &dyn Fn((isize, isize)) -> u16| {
                    for y in y0..y0 + h4 {
                        for x in x0..x0 + w {
                            out.data[y * out.stride + x] = f((x as isize, y as isize));
                        }
                    }
                };
                let lr_unit = if lr.restoration_type == RestorationType::None {
                    LrUnit::default()
                } else {
                    parsed.lr_units[plane].at(
                        unit_index(tile_rows, row, 8, ss_y),
                        unit_index(tile_cols, col, 0, ss_x),
                    )
                };
                match lr_unit.restoration_type {
                    RestorationType::WienerNonsep => {
                        let subclass = match h.subclass_lookup {
                            Some(lookup) if plane == 0 && lr.frame_filters.len() > 1 => {
                                usize::from(lookup[class()])
                            }
                            _ => 0,
                        };
                        let filter = lr.frame_filters.get(subclass).unwrap_or(&lr_unit.wiener);
                        write(&|at| {
                            restoration::wiener_ns(&source, luma.as_ref(), at, filter, bit_depth)
                        });
                    }
                    RestorationType::PcWiener => {
                        let class = class();
                        write(&|at| classifier.filter(&source, at, class));
                    }
                    _ => {}
                }
                if let Some(gdf) = gdf {
                    let block = gdf.block_size as usize / 4;
                    if gdf.per_block && !parsed.gdf_blocks.at(stripe_row / block, col / block) {
                        continue;
                    }
                    let stride = out.stride;
                    restoration::gdf(
                        &source,
                        position,
                        gdf_tables(h, gdf, bit_depth),
                        gdf.pix_scale,
                        bit_depth,
                        out.block_mut(x0, y0),
                        stride,
                    );
                }
            }
        }
    }
}
