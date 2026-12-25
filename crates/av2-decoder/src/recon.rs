//! Prediction and residuals, sections 7.13 and 7.14.
//!
//! [`Reconstruction`] turns parsed blocks into the inputs of the sample processes.
//! The GPU decoder uses it too.
use crate::inter::{copy::BlockCopy, InterPredictor, SubPus};
use crate::Frame;
use av2_bitstream::*;
use av2_dsp::cfl::{self, Alpha};
use av2_dsp::intra::{self, mode, Directional, Prediction, Site};
use av2_dsp::plane::Plane;
use av2_dsp::secondary::{self, Secondary};
use av2_dsp::transform::{self, TxKind};
use std::{borrow::Cow, sync::Arc};

// Values of PlaneTxType.
const ADST_ADST: u8 = 3;
const IDTX: u8 = 9;

/// How a transform block is predicted.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// `map` is the position of the first index in [`ParsedFrame::color_maps`],
    /// whose rows are `stride` apart.
    Palette {
        colors: [u16; 8],
        map: usize,
        stride: usize,
    },
    Intra(Prediction),
    Cfl {
        context: cfl::Context,
        alpha: Alpha,
    },
    /// Chroma from luma with several terms and a direction.
    CflMulti {
        context: cfl::Context,
        dir: u8,
    },
}

/// The residual of a transform block.
#[derive(Clone, Debug)]
pub enum Residual<'a> {
    /// Dequantized coefficients in `TxSize::coded_dims`, for this transform. Rows of zeros at
    /// the end can be missing.
    Transform(TxKind, Cow<'a, [i32]>),
    /// The residual itself, in `TxSize::coded_dims`.
    Lossless(Vec<i32>),
}

pub struct Reconstruction<'a> {
    seq: &'a SequenceHeader,
    h: &'a FrameHeader,
    parsed: &'a ParsedFrame,
    ss: (u32, u32),
    /// log2 of the superblock size in samples.
    sb_log2: u32,
}

/// Reconstructs all blocks, without the in-loop filters. `refs` are the reference
/// frames in the order of `ref_frame_idx`.
pub(crate) fn reconstruct(
    frame: &CodedFrame,
    motion: &FrameMotion,
    refs: &[Option<Arc<Frame>>],
) -> (Vec<Plane>, SavedMotion, SubPus) {
    let r = Reconstruction::new(&frame.sequence, &frame.header, &frame.parsed);
    let mut planes: Vec<_> = r.plane_sizes().into_iter().map(|(w, h)| Plane::new(w, h)).collect();
    let parsed = &frame.parsed;
    let header = frame.header.inter.as_ref();
    let mut inter = header.map(|header| InterPredictor::new(frame, header, motion, refs));
    match &mut inter {
        Some(inter) if inter.is_tip_output() => inter.build_tip(&mut planes),
        _ => {}
    }
    let mut tx_blocks = parsed.tx_blocks.iter().peekable();
    for (index, block) in parsed.blocks.iter().enumerate() {
        if let Some(inter) = &mut inter {
            inter.start_block(block);
            if block.is_inter && block.inter.intrabc.is_none() {
                inter.predict_block(&mut planes, index);
            }
        }
        for copy in BlockCopy::of_block(frame, motion, index) {
            copy.run(&mut planes, frame.sequence.bit_depth.into());
        }
        while let Some(tx) = tx_blocks.next_if(|tx| tx.block as usize == index) {
            if !block.is_inter {
                r.predict(&mut planes, tx);
            }
            r.add_residual(&mut planes[usize::from(tx.plane)], tx);
        }
    }
    let Some(inter) = inter else {
        return (planes, save_motion(frame, motion, |_, _| [[0; 2]; 2]), None);
    };
    let saved = save_motion(frame, motion, |row, col| inter.refined.at(row / 2, col / 2));
    (planes, saved, inter.sub_pus)
}

impl<'a> Reconstruction<'a> {
    pub fn new(seq: &'a SequenceHeader, h: &'a FrameHeader, parsed: &'a ParsedFrame) -> Self {
        let ss = seq.chroma_format.subsampling();
        Self { seq, h, parsed, ss, sb_log2: h.superblock_size.mi_log2() + 2 }
    }

    /// Width and height of the coded area of each plane.
    pub fn plane_sizes(&self) -> Vec<(usize, usize)> {
        let (w, h) = (self.h.mi_cols as usize * 4, self.h.mi_rows as usize * 4);
        let mut sizes = vec![(w, h)];
        if self.seq.chroma_format != ChromaFormat::Monochrome {
            sizes.extend([(w >> self.ss.0, h >> self.ss.1); 2]);
        }
        sizes
    }

    fn bit_depth(&self) -> u32 {
        self.seq.bit_depth.into()
    }

    pub fn site(&self, tx: &TxBlock) -> Site {
        let (w, h) = tx.size.dims();
        // Large chroma blocks do not use the samples beyond the corners.
        let corner = |units: u8, size: usize| {
            if tx.plane > 0 && size > 32 {
                0
            } else {
                4 * usize::from(units)
            }
        };
        Site {
            x: tx.x.into(),
            y: tx.y.into(),
            w,
            h,
            have_above: tx.have_above,
            have_left: tx.have_left,
            above_right: corner(tx.above_right, w),
            below_left: corner(tx.below_left, h),
            bit_depth: self.bit_depth(),
        }
    }

    /// Whether a transform block belongs to an inter block.
    pub fn is_inter(&self, tx: &TxBlock) -> bool {
        self.parsed.blocks[tx.block as usize].is_inter
    }

    /// The decisions of make_intra_prediction().
    pub fn step(&self, tx: &TxBlock) -> Step {
        let b = &self.parsed.blocks[tx.block as usize];
        let (x, y) = (usize::from(tx.x), usize::from(tx.y));
        if tx.plane == 0 && b.palette.size > 0 {
            let stride = b.size.width();
            let (dx, dy) = (x - usize::from(b.mi_col) * 4, y - usize::from(b.mi_row) * 4);
            let map = b.palette.map as usize + dy * stride + dx;
            return Step::Palette { colors: b.palette.colors, map, stride };
        }
        if tx.plane > 0 && b.uv_mode == mode::UV_CFL {
            let (row, col) = (usize::from(b.mi_row), usize::from(b.mi_col));
            let tiles = &self.h.tiles;
            let [rows, cols] =
                tiles.bounds(tiles.containing(row, col), self.h.mi_rows, self.h.mi_cols);
            let context = cfl::Context {
                ss: self.ss,
                filter: self.seq.cfl_ds_filter_index,
                superblock_top: (row * 4) >> self.sb_log2 << self.sb_log2,
                tile_right: cols.end * 4,
                tile_bottom: rows.end * 4,
            };
            return match b.cfl {
                Cfl::Multi(dir) => Step::CflMulti { context, dir },
                Cfl::Derived => Step::Cfl { context, alpha: Alpha::Derived },
                Cfl::Explicit(u, v) => {
                    Step::Cfl { context, alpha: Alpha::Explicit(if tx.plane == 1 { u } else { v }) }
                }
            };
        }
        let luma = tx.plane == 0;
        let (mode, angle_delta) =
            if luma { (b.y_mode, b.angle_delta_y) } else { (b.uv_mode, b.angle_delta_uv) };
        Step::Intra(if let (true, Some(dip)) = (luma, b.dip) {
            Prediction::Dip { mode: dip.mode, transpose: dip.transpose }
        } else if mode::is_directional(mode) {
            let (smooth_above, smooth_left) = self.smooth_neighbors(b, !luma);
            Prediction::Directional(Directional {
                mode,
                angle_delta,
                luma,
                mrl_index: if luma { b.mrl_index } else { 0 },
                mrl_sec: b.mrl_sec_index,
                superblock_boundary: y & ((1 << self.sb_log2) - 1) == 0,
                ibp: self.seq.enable_ibp,
                edge_filter: self.seq.enable_intra_edge_filter,
                smooth_above,
                smooth_left,
            })
        } else {
            Prediction::Basic { mode, ibp: self.seq.enable_ibp }
        })
    }

    fn predict(&self, planes: &mut [Plane], tx: &TxBlock) {
        let site = self.site(tx);
        let (luma, chroma) = planes.split_at_mut(1);
        let luma = &mut luma[0];
        match self.step(tx) {
            Step::Palette { colors, map, stride } => {
                let dst_stride = luma.stride;
                let rows = luma.block_mut(site.x, site.y).chunks_mut(dst_stride).take(site.h);
                for (row, indices) in rows.zip(self.parsed.color_maps[map..].chunks(stride)) {
                    for (sample, &index) in row[..site.w].iter_mut().zip(indices) {
                        *sample = colors[usize::from(index)];
                    }
                }
            }
            Step::Intra(prediction) => {
                let plane =
                    if tx.plane == 0 { luma } else { &mut chroma[usize::from(tx.plane) - 1] };
                intra::predict(plane, &site, &prediction);
            }
            Step::Cfl { context, alpha } => {
                let chroma = &mut chroma[usize::from(tx.plane) - 1];
                intra::predict(chroma, &site, &Prediction::CflDc);
                cfl::predict(luma, chroma, &site, &context, alpha);
            }
            Step::CflMulti { context, dir } => {
                let chroma = &mut chroma[usize::from(tx.plane) - 1];
                cfl::predict_multi(luma, chroma, &site, &context, dir);
            }
        }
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

    /// The part of reconstruct() before the inverse primary transform. `None` if
    /// the block has no residual.
    pub fn residual(&self, tx: &TxBlock) -> Option<Residual<'a>> {
        if tx.coefs == [None, None] {
            return None;
        }
        let b = &self.parsed.blocks[tx.block as usize];
        let bit_depth = self.bit_depth();
        let (tw, th) = tx.size.coded_dims();
        let stored = |range: Option<CoefRange>| range.map(|range| self.parsed.coefs_in(range));
        let mut coefs = Cow::Borrowed(stored(tx.coefs[0]).unwrap_or_default());
        if tx.cctx_type != 0 {
            let [u, v] = tx.coefs.map(stored);
            let plane = usize::from(tx.plane);
            coefs = vec![0; tw * th].into();
            secondary::inverse_cctx(tx.cctx_type, plane, u, v, bit_depth, coefs.to_mut());
        } else if tx.sec_tx_type != 0 || b.lossless {
            coefs.to_mut().resize(tw * th, 0);
        }
        if tx.sec_tx_type != 0 {
            let delta = [0, 1, -1, 0][usize::from(b.mrl_index)];
            let mode = mode::angle(b.y_mode, b.angle_delta_y).map_or(b.y_mode, |angle| {
                mode::wide_angle(b.y_mode, tx.size.dims(), angle + delta).0
            });
            let adst = tx.tx_type == ADST_ADST;
            let secondary = if b.is_inter {
                Secondary::inter(tx.sec_tx_type)
            } else {
                Secondary { kind: tx.sec_tx_type, set: tx.stx_set, adst, mode }
            };
            secondary::inverse(tx.size, &secondary, bit_depth, coefs.to_mut());
        }
        if !b.lossless {
            let ddt = self.seq.enable_inter_ddt && b.is_inter && b.inter.intrabc.is_none();
            let kind = TxKind::from_tx_type(tx.tx_type.into(), tx.size, ddt)
                .expect("the parser only returns valid transform types");
            return Some(Residual::Transform(kind, coefs));
        }
        let mut residual = if tx.tx_type == IDTX {
            transform::lossless_identity(tx.size, &coefs)
        } else {
            transform::inverse_2d(tx.size, TxKind::Wht, bit_depth, &coefs)
        };
        let (dpcm, mode) =
            if tx.plane == 0 { (b.use_dpcm_y, b.y_mode) } else { (b.use_dpcm_uv, b.uv_mode) };
        if dpcm {
            transform::accumulate(&mut residual, tw, mode == mode::V);
        }
        Some(Residual::Lossless(residual))
    }

    fn add_residual(&self, plane: &mut Plane, tx: &TxBlock) {
        let bit_depth = self.bit_depth();
        let residual = match self.residual(tx) {
            None => return,
            Some(Residual::Transform(kind, coefs)) => {
                let (tw, th) = tx.size.coded_dims();
                let mut coefs = coefs.into_owned();
                coefs.resize(tw * th, 0);
                transform::inverse_2d(tx.size, kind, bit_depth, &coefs)
            }
            Some(Residual::Lossless(residual)) => residual,
        };
        let stride = plane.stride;
        let dst = plane.block_mut(tx.x.into(), tx.y.into());
        transform::add_residual(tx.size, &residual, bit_depth, dst, stride);
    }
}
