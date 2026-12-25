//! Residual and transform block syntax, sections 5.20.7.23 to 5.20.7.26.
use super::coefs::Residual;
use super::*;
use av2_dsp::transform::TxSize;

/// SaveDequant and CctxEobs with what the inverse transform needs to know.
#[derive(Clone, Copy, Default)]
pub(super) struct ChromaResidual {
    planes: [Residual; 2],
    pub cctx_type: CctxType,
}

/// Which steps of transform_block() to do now.
#[derive(Clone, Copy)]
struct Steps {
    parse: bool,
    reconstruct: bool,
}

impl TileParser<'_> {
    pub(super) fn residual(&mut self, b: &Block, index: u32) -> Result<()> {
        let chunks = |samples: usize| (samples >> 6).max(1);
        let (cols, rows) = (chunks(b.size.width()), chunks(b.size.height()));
        let chunk_size = if cols > 1 || rows > 1 { BlockSize::B64X64 } else { b.size };
        // A chroma transform can cover the area of several luma chunks.
        let double_w = self.ss.0 > 0 && cols > 1 && !b.lossless;
        let double_h = self.ss.1 > 0 && rows > 1 && !b.lossless;
        let is_cfl = b.has_chroma && !b.is_inter && b.uv_mode == mode::UV_CFL;
        // Chroma from luma has to wait for all of the luma.
        let late = is_cfl && (double_w || double_h);
        let mut order = Vec::new();
        for start_y in (0..rows).step_by(2) {
            for start_x in (0..cols).step_by(2) {
                for y in start_y..(start_y + 2).min(rows) {
                    order.extend((start_x..(start_x + 2).min(cols)).map(|x| (y, x)));
                }
            }
        }
        for (y, x) in order {
            let at_start = (!double_w || x & 1 == 0) && (!double_h || y & 1 == 0);
            let at_end = (!double_w || x & 1 == 1) && (!double_h || y & 1 == 1);
            if b.has_luma {
                self.luma_chunk(b, index, (y, x), chunk_size)?;
            }
            let chroma = b.has_chroma && self.planes > 1;
            if chroma && at_start {
                let steps = Steps { parse: true, reconstruct: !late };
                self.chroma_chunk(b, index, (y, x), chunk_size, (double_w, double_h), steps)?;
            }
            if chroma && late && at_end {
                let chunk = (y - usize::from(double_h), x - usize::from(double_w));
                let steps = Steps { parse: false, reconstruct: true };
                self.chroma_chunk(b, index, chunk, chunk_size, (double_w, double_h), steps)?;
            }
        }
        Ok(())
    }

    fn luma_chunk(
        &mut self,
        b: &Block,
        index: u32,
        (chunk_y, chunk_x): (usize, usize),
        size: BlockSize,
    ) -> Result<()> {
        let (row, col) =
            (usize::from(b.mi_row) + chunk_y * 16, usize::from(b.mi_col) + chunk_x * 16);
        if row >= self.mi_rows || col >= self.mi_cols {
            return Ok(());
        }
        let by_column = self.luma_tx.at(row, col).by_column;
        let (outer, inner) =
            if by_column { (size.w4(), size.h4()) } else { (size.h4(), size.w4()) };
        let mut i = 0;
        while i < outer {
            let (mut j, mut step) = (0, 0);
            while j < inner {
                let (r, c) = if by_column { (row + j, col + i) } else { (row + i, col + j) };
                if r >= self.mi_rows || c >= self.mi_cols {
                    break;
                }
                let tx = self.luma_tx.at(r, c);
                self.luma_transform_block(b, index, (r, c), tx)?;
                let (w, h) = tx.size.dims();
                let (along, across) = if by_column { (h, w) } else { (w, h) };
                j += along / 4;
                step = across / 4;
            }
            if step == 0 {
                break;
            }
            i += step;
        }
        Ok(())
    }

    fn luma_transform_block(
        &mut self,
        b: &Block,
        index: u32,
        (r, c): (usize, usize),
        tx: tx_size::LumaTx,
    ) -> Result<()> {
        let have_left = c > usize::from(b.mi_col) || c > self.col_start;
        let have_above = r > usize::from(b.mi_row) || r > self.row_start;
        let corners = if tx.middle { (0, 0) } else { self.corners(0, (r, c), tx.size.dims()) };
        let residual =
            if b.skip { Residual::default() } else { self.coeffs(b, 0, (r, c), tx.size)? };
        // Inter blocks are predicted as a whole.
        if !b.is_inter || residual.coefs.is_some() {
            self.out.tx_blocks.push(TxBlock {
                block: index,
                plane: 0,
                size: tx.size,
                x: (c * 4) as u16,
                y: (r * 4) as u16,
                have_left,
                have_above,
                above_right: corners.0,
                below_left: corners.1,
                tx_type: residual.tx_type,
                sec_tx_type: residual.sec_tx_type,
                stx_set: residual.stx_set,
                cctx_type: 0,
                coefs: [residual.coefs, None],
            });
        }
        self.store_tx_info(0, (r, c), tx.size, residual.coefs.is_none());
        self.mark_decoded(0, (r, c), tx.size);
        Ok(())
    }

    /// Transform blocks of both chroma planes that belong to a chunk.
    fn chroma_chunk(
        &mut self,
        b: &Block,
        index: u32,
        (chunk_y, chunk_x): (usize, usize),
        chunk_size: BlockSize,
        (double_w, double_h): (bool, bool),
        steps: Steps,
    ) -> Result<()> {
        let (row, col) =
            (usize::from(b.mi_row) + chunk_y * 16, usize::from(b.mi_col) + chunk_x * 16);
        if row >= self.mi_rows || col >= self.mi_cols {
            return Ok(());
        }
        let whole = if self.chroma_size != b.size { self.chroma_size } else { chunk_size };
        let error = Error::Invalid("chroma size");
        let area = whole.subsampled(self.ss).ok_or(error.clone())?;
        let plane_size = self.chroma_size.subsampled(self.ss).ok_or(error)?;
        let size = if b.lossless { TxSize::TX_4X4 } else { plane_size.max_tx_size() };
        let (step_x, step_y) = (size.dims().0 / 4, size.dims().1 / 4);
        // Position in 4x4 units of the plane.
        let (ss_x, ss_y) = self.ss;
        let base = (self.chroma_row >> ss_y, self.chroma_col >> ss_x);
        let start = (base.0 + ((chunk_y * 16) >> ss_y), base.1 + ((chunk_x * 16) >> ss_x));
        let mut positions = Vec::new();
        // A late reconstruction covers the single transform of the first chunk.
        let (h, w) = if steps.parse {
            (area.h4() << u32::from(double_h), area.w4() << u32::from(double_w))
        } else {
            (1, 1)
        };
        for y in (0..h).step_by(step_y) {
            for x in (0..w).step_by(step_x) {
                let at = (start.0 + y, start.1 + x);
                if at.0 < self.mi_rows >> ss_y && at.1 < self.mi_cols >> ss_x {
                    positions.push(at);
                }
            }
        }
        if self.is_cctx_allowed(b, plane_size) {
            for at in positions {
                if steps.parse {
                    for plane in 1..=2 {
                        self.saved.planes[plane - 1] = self.chroma_coeffs(b, plane, at, size)?;
                        self.store_tx_info(plane, at, size, false);
                    }
                }
                if steps.reconstruct {
                    for plane in 1..=2 {
                        self.push_chroma(b, index, plane, at, base, size);
                    }
                }
            }
        } else {
            for plane in 1..=2 {
                for &at in &positions {
                    if steps.parse {
                        self.saved.planes[plane - 1] = self.chroma_coeffs(b, plane, at, size)?;
                        self.store_tx_info(plane, at, size, false);
                    }
                    if steps.reconstruct {
                        self.push_chroma(b, index, plane, at, base, size);
                    }
                }
            }
        }
        Ok(())
    }

    fn chroma_coeffs(
        &mut self,
        b: &Block,
        plane: usize,
        at: (usize, usize),
        size: TxSize,
    ) -> Result<Residual> {
        if b.skip {
            self.saved.cctx_type = 0;
            return Ok(Residual::default());
        }
        self.coeffs(b, plane, at, size)
    }

    fn push_chroma(
        &mut self,
        b: &Block,
        index: u32,
        plane: usize,
        (r, c): (usize, usize),
        (base_r, base_c): (usize, usize),
        size: TxSize,
    ) {
        let (above_right, below_left) = self.corners(plane, (r, c), size.dims());
        let [u, v] = self.saved.planes;
        let own = self.saved.planes[plane - 1];
        let cctx_type = self.saved.cctx_type;
        debug_assert_eq!(index as usize + 1, self.out.blocks.len());
        let coefs = if cctx_type == 0 { [own.coefs, None] } else { [u.coefs, v.coefs] };
        if b.is_inter && coefs == [None; 2] {
            return self.mark_decoded(plane, (r, c), size);
        }
        self.out.tx_blocks.push(TxBlock {
            block: index,
            plane: plane as u8,
            size,
            x: (c * 4) as u16,
            y: (r * 4) as u16,
            have_left: c > base_c || usize::from(b.chroma_mi_col) > self.col_start,
            have_above: r > base_r || usize::from(b.chroma_mi_row) > self.row_start,
            above_right,
            below_left,
            // Both planes have the same type, but it is only known with coefficients.
            tx_type: if own.coefs.is_some() { own.tx_type } else { u.tx_type },
            sec_tx_type: 0,
            stx_set: 0,
            cctx_type,
            coefs,
        });
        self.mark_decoded(plane, (r, c), size);
    }

    pub(super) fn is_cctx_allowed(&self, b: &Block, plane_size: BlockSize) -> bool {
        self.seq.enable_cctx
            && !b.lossless
            && (self.ss == (1, 1) || plane_size.width() < 32 || plane_size.height() < 32)
    }

    /// Position inside the superblock, in units of the plane.
    fn in_superblock(&self, plane: usize, (r, c): (usize, usize)) -> (isize, isize) {
        let (ss_x, ss_y) = self.subsampling(plane);
        ((r & ((self.sb4 >> ss_y) - 1)) as isize, (c & ((self.sb4 >> ss_x) - 1)) as isize)
    }

    /// count_top_right_avail() and count_bottom_left_avail()
    pub(super) fn corners(
        &self,
        plane: usize,
        at: (usize, usize),
        (w, h): (usize, usize),
    ) -> (u8, u8) {
        let (y, x) = self.in_superblock(plane, at);
        let (w, h) = ((w / 4) as isize, (h / 4) as isize);
        let flags = &self.decoded[plane];
        let right = (0..w).take_while(|i| flags.get(y - 1, x + w + i)).count();
        let below = (0..h).take_while(|i| flags.get(y + h + i, x - 1)).count();
        (right as u8, below as u8)
    }

    fn mark_decoded(&mut self, plane: usize, at: (usize, usize), size: TxSize) {
        let (y, x) = self.in_superblock(plane, at);
        for i in 0..size.dims().1 / 4 {
            for j in 0..size.dims().0 / 4 {
                self.decoded[plane].set(y + i as isize, x + j as isize, true);
            }
        }
    }

    fn store_tx_info(&mut self, plane: usize, (r, c): (usize, usize), size: TxSize, skip: bool) {
        let (ss_x, ss_y) = self.subsampling(plane);
        let info = TxInfo {
            size: size.index() as u8,
            mi_row: (r << ss_y) as u16,
            mi_col: (c << ss_x) as u16,
            skip,
        };
        self.out.tx_map[plane].fill((r, c), (size.dims().1 / 4, size.dims().0 / 4), info);
    }
}
