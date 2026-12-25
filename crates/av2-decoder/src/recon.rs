//! Prediction and residuals, sections 7.13 and 7.14.
use av2_bitstream::*;
use av2_dsp::cfl::{self, Alpha};
use av2_dsp::intra::{self, mode, Directional, Prediction, Site};
use av2_dsp::plane::Plane;
use av2_dsp::secondary::{self, Secondary};
use av2_dsp::transform::{self, TxKind};

// Values of PlaneTxType.
const ADST_ADST: u8 = 3;
const IDTX: u8 = 9;

struct Reconstructor<'a> {
    seq: &'a SequenceHeader,
    h: &'a FrameHeader,
    parsed: &'a ParsedFrame,
    planes: Vec<Plane>,
    ss: (u32, u32),
    /// log2 of the superblock size in samples.
    sb_log2: u32,
}

/// Reconstructs all blocks, without the in-loop filters.
pub fn reconstruct(seq: &SequenceHeader, h: &FrameHeader, parsed: &ParsedFrame) -> Vec<Plane> {
    let ss = seq.chroma_format.subsampling();
    let (w, h4) = (h.mi_cols as usize * 4, h.mi_rows as usize * 4);
    let mut planes = vec![Plane::new(w, h4)];
    if seq.chroma_format != ChromaFormat::Monochrome {
        planes.extend(vec![Plane::new(w >> ss.0, h4 >> ss.1); 2]);
    }
    let sb_log2 = h.superblock_size.mi_log2() + 2;
    let mut r = Reconstructor { seq, h, parsed, planes, ss, sb_log2 };
    for tx in &parsed.tx_blocks {
        let block = &parsed.blocks[tx.block as usize];
        r.predict(tx, block);
        r.add_residual(tx, block);
    }
    r.planes
}

impl Reconstructor<'_> {
    fn bit_depth(&self) -> u32 {
        self.seq.bit_depth.into()
    }

    /// make_intra_prediction()
    fn predict(&mut self, tx: &TxBlock, b: &Block) {
        let plane = usize::from(tx.plane);
        let (x, y) = (usize::from(tx.x), usize::from(tx.y));
        let (w, h) = tx.size.dims();
        if plane == 0 && b.palette.size > 0 {
            return self.predict_palette(b, (x, y), (w, h));
        }
        // Large chroma blocks do not use the samples beyond the corners.
        let corner = |units: u8, size: usize| {
            if plane > 0 && size > 32 {
                0
            } else {
                4 * usize::from(units)
            }
        };
        let site = Site {
            x,
            y,
            w,
            h,
            have_above: tx.have_above,
            have_left: tx.have_left,
            above_right: corner(tx.above_right, w),
            below_left: corner(tx.below_left, h),
            bit_depth: self.bit_depth(),
        };
        if plane > 0 && b.uv_mode == mode::UV_CFL {
            return self.predict_cfl(plane, b, &site);
        }
        let (mode, angle_delta) =
            if plane == 0 { (b.y_mode, b.angle_delta_y) } else { (b.uv_mode, b.angle_delta_uv) };
        let prediction = if let (0, Some(dip)) = (plane, b.dip) {
            Prediction::Dip { mode: dip.mode, transpose: dip.transpose }
        } else if mode::is_directional(mode) {
            let (smooth_above, smooth_left) = self.smooth_neighbors(b, plane > 0);
            Prediction::Directional(Directional {
                mode,
                angle_delta,
                luma: plane == 0,
                mrl_index: if plane == 0 { b.mrl_index } else { 0 },
                mrl_sec: b.mrl_sec_index,
                superblock_boundary: y & ((1 << self.sb_log2) - 1) == 0,
                ibp: self.seq.enable_ibp,
                edge_filter: self.seq.enable_intra_edge_filter,
                smooth_above,
                smooth_left,
            })
        } else {
            Prediction::Basic { mode, ibp: self.seq.enable_ibp }
        };
        intra::predict(&mut self.planes[plane], &site, &prediction);
    }

    fn predict_palette(&mut self, b: &Block, (x, y): (usize, usize), (w, h): (usize, usize)) {
        let (dx, dy) = (x - usize::from(b.mi_col) * 4, y - usize::from(b.mi_row) * 4);
        let map = &self.parsed.color_maps[b.palette.map as usize..];
        let plane = &mut self.planes[0];
        let stride = plane.stride;
        for (i, row) in plane.block_mut(x, y).chunks_mut(stride).take(h).enumerate() {
            let indices = &map[(dy + i) * b.size.width() + dx..];
            for (sample, &index) in row[..w].iter_mut().zip(indices) {
                *sample = b.palette.colors[usize::from(index)];
            }
        }
    }

    fn predict_cfl(&mut self, plane: usize, b: &Block, site: &Site) {
        // The end of the tile that contains the block, in 4x4 units.
        let end = |starts: &[u32], position: u16, total: u32| {
            let shift = self.h.tiles.sb_shift;
            starts
                .iter()
                .map(|s| s << shift)
                .find(|&start| start > u32::from(position))
                .map_or(total, |start| start.min(total)) as usize
        };
        let context = cfl::Context {
            ss: self.ss,
            filter: self.seq.cfl_ds_filter_index,
            superblock_top: (usize::from(b.mi_row) * 4) >> self.sb_log2 << self.sb_log2,
            tile_right: end(&self.h.tiles.col_starts, b.mi_col, self.h.mi_cols) * 4,
            tile_bottom: end(&self.h.tiles.row_starts, b.mi_row, self.h.mi_rows) * 4,
        };
        let (luma, chroma) = self.planes.split_at_mut(1);
        let (luma, chroma) = (&luma[0], &mut chroma[plane - 1]);
        let alpha = match b.cfl {
            Cfl::Multi(dir) => return cfl::predict_multi(luma, chroma, site, &context, dir),
            Cfl::Derived => Alpha::Derived,
            Cfl::Explicit(u, v) => Alpha::Explicit(if plane == 1 { u } else { v }),
        };
        intra::predict(chroma, site, &Prediction::CflDc);
        cfl::predict(luma, chroma, site, &context, alpha);
    }

    /// get_filter_type_above() and get_filter_type_left()
    fn smooth_neighbors(&self, b: &Block, chroma: bool) -> (bool, bool) {
        let (row, col) =
            if chroma { (b.chroma_mi_row, b.chroma_mi_col) } else { (b.mi_row, b.mi_col) };
        let (row, col) = (usize::from(row), usize::from(col));
        let smooth = |row: usize, col: usize| {
            let index = self.parsed.block_map[usize::from(chroma)].at(row, col);
            let b = &self.parsed.blocks[index as usize];
            let mode = if chroma { b.uv_mode } else { b.y_mode };
            matches!(mode, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H)
        };
        let starts_tile = |starts: &[u32], position: usize| {
            starts.iter().any(|&s| (s as usize) << self.h.tiles.sb_shift == position)
        };
        (
            !starts_tile(&self.h.tiles.row_starts, row) && smooth(row - 1, col),
            !starts_tile(&self.h.tiles.col_starts, col) && smooth(row, col - 1),
        )
    }

    /// reconstruct()
    fn add_residual(&mut self, tx: &TxBlock, b: &Block) {
        if tx.coefs == [None, None] {
            return;
        }
        let bit_depth = self.bit_depth();
        let (tw, th) = tx.size.coded_dims();
        let stored =
            |start: Option<u32>| start.map(|s| &self.parsed.coefs[s as usize..][..tw * th]);
        let mut coefs = vec![0; tw * th];
        if tx.cctx_type != 0 {
            let [u, v] = tx.coefs.map(stored);
            let plane = usize::from(tx.plane);
            secondary::inverse_cctx(tx.cctx_type, plane, u, v, bit_depth, &mut coefs);
        } else if let Some(source) = stored(tx.coefs[0]) {
            coefs.copy_from_slice(source);
        }
        if tx.sec_tx_type != 0 {
            let delta = [0, 1, -1, 0][usize::from(b.mrl_index)];
            let mode = mode::angle(b.y_mode, b.angle_delta_y).map_or(b.y_mode, |angle| {
                mode::wide_angle(b.y_mode, tx.size.dims(), angle + delta).0
            });
            let adst = tx.tx_type == ADST_ADST;
            let secondary = Secondary { kind: tx.sec_tx_type, set: tx.stx_set, adst, mode };
            secondary::inverse(tx.size, &secondary, bit_depth, &mut coefs);
        }
        let mut residual = if b.lossless && tx.tx_type == IDTX {
            transform::lossless_identity(tx.size, &coefs)
        } else {
            let kind = if b.lossless {
                TxKind::Wht
            } else {
                TxKind::from_tx_type(tx.tx_type.into(), tx.size, false)
                    .expect("the parser only returns valid transform types")
            };
            transform::inverse_2d(tx.size, kind, bit_depth, &coefs)
        };
        let (dpcm, mode) =
            if tx.plane == 0 { (b.use_dpcm_y, b.y_mode) } else { (b.use_dpcm_uv, b.uv_mode) };
        if dpcm {
            transform::accumulate(&mut residual, tw, mode == mode::V);
        }
        let plane = &mut self.planes[usize::from(tx.plane)];
        let stride = plane.stride;
        let dst = plane.block_mut(tx.x.into(), tx.y.into());
        transform::add_residual(tx.size, &residual, bit_depth, dst, stride);
    }
}
