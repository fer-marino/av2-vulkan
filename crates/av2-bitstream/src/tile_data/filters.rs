//! Per block parameters of the in-loop filters, section 5.20.10.
use super::*;
use crate::frame::WIENER_NS_CHROMA_COEFFS;
use crate::frame::{
    inverse_recenter, WIENER_NS_LUMA_COEFFS, WIENER_NS_SHORT_COEFFS, WIENER_NS_TAPS_PRESENT,
};
use crate::RestorationType as R;

impl TileParser<'_> {
    /// read_cdef() of a block that is not skipped, in units of 64x64 blocks.
    pub(super) fn read_cdef(&mut self, r: usize, c: usize, size: BlockSize) {
        let Some(cdef) = &self.h.cdef else { return };
        let (row, col) = (r / 16, c / 16);
        if self.out.cdef_idx.at(row, col) != -1 {
            return;
        }
        let strengths = cdef.strengths.len();
        let mut index = 0;
        if strengths > 1 {
            let (mut zeros, mut count) = (0, 0);
            if col * 16 >= self.col_start + 16 {
                zeros += usize::from(self.out.cdef_idx.at(row, col - 1) == 0);
                count += 1;
            }
            let same_sb = row > 0 && (row - 1) * 16 / self.sb4 == r / self.sb4;
            if same_sb && (row - 1) * 16 >= self.row_start {
                zeros += usize::from(self.out.cdef_idx.at(row - 1, col) == 0);
                count += 1;
            }
            let ctx = if zeros != 0 && zeros == count { zeros + 1 } else { zeros };
            if !self.sym.flag(&mut self.cdf.cdef_index0[ctx]) {
                index = 1 + match strengths {
                    2 => 0,
                    3 => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with3),
                    4 => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with4),
                    5 => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with5),
                    6 => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with6),
                    7 => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with7),
                    _ => self.sym.symbol(&mut self.cdf.cdef_index_minus1_with8),
                };
            }
        }
        let units = (size.h4().div_ceil(16), size.w4().div_ceil(16));
        self.out.cdef_idx.fill((row, col), units, index as i8);
    }

    pub(super) fn read_ccso(&mut self, r: usize, c: usize) {
        if !self.seq.enable_ccso || self.h.ccso.iter().all(Option::is_none) {
            return;
        }
        let shift = self.h.ccso_luma_size_log2 - 2;
        if (r | c) & ((1 << shift) - 1) != 0 {
            return;
        }
        let (row, col) = (r >> shift, c >> shift);
        for plane in 0..self.planes {
            if let Some(reused) = &self.cx.ccso_blocks[plane] {
                let reused = &reused[plane];
                let used = row < reused.rows && col < reused.cols && reused.at(row, col);
                self.out.ccso_blocks[plane].set(row, col, used);
            } else if self.h.ccso[plane].is_some() {
                let blocks = &mut self.out.ccso_blocks[plane];
                let left = c >= self.col_start + (1 << shift) && blocks.at(row, col - 1);
                let used = self.sym.flag(&mut self.cdf.ccso_blk[plane][2 * usize::from(left)]);
                blocks.set(row, col, used);
            }
        }
    }

    pub(super) fn read_gdf(&mut self, r: usize, c: usize) {
        let Some(gdf) = self.h.gdf.as_ref().filter(|g| g.per_block) else { return };
        let unit = gdf.block_size as usize / 4;
        if r.is_multiple_of(unit) && c.is_multiple_of(unit) {
            let used = self.sym.flag(&mut self.cdf.use_gdf);
            self.out.gdf_blocks.set(r / unit, c / unit, used);
        }
    }

    /// read_lr() for the superblock at (row, col).
    pub(super) fn read_lr(&mut self, row: usize, col: usize) -> Result<()> {
        let planes = match self.tree {
            Tree::Shared => 0..self.planes,
            Tree::Luma => 0..1,
            Tree::Chroma => 1..self.planes,
        };
        for plane in planes {
            if self.h.lr[plane].restoration_type == R::None {
                continue;
            }
            let (ss_x, ss_y) = self.subsampling(plane);
            let unit = self.h.lr[plane].unit_size as usize;
            // First unit, and the units that start in this superblock.
            let range = |start: usize, end: usize, pos: usize, ss: u32| {
                let units = ((((end - start) * 4) >> ss) + unit / 2) / unit;
                let first = |pos: usize| ((pos - start) * (4 >> ss)).div_ceil(unit);
                let offset = ((start * 4) >> ss) / unit;
                offset + first(pos)..offset + first(pos + self.sb4).min(units.max(1))
            };
            let rows = range(self.row_start, self.row_end, row, ss_y);
            let cols = range(self.col_start, self.col_end, col, ss_x);
            for unit_row in rows {
                for unit_col in cols.clone() {
                    let lr = self.read_lr_unit(plane)?;
                    self.out.lr_units[plane].set(unit_row, unit_col, lr);
                }
            }
        }
        Ok(())
    }

    fn read_lr_unit(&mut self, plane: usize) -> Result<LrUnit> {
        let restoration_type = match self.h.lr[plane].restoration_type {
            R::WienerNonsep if self.sym.flag(&mut self.cdf.use_wiener_ns) => R::WienerNonsep,
            R::PcWiener if self.sym.flag(&mut self.cdf.use_pc_wiener) => R::PcWiener,
            R::Switchable => {
                let mut tool = R::WienerNonsep;
                for (i, t) in [R::None, R::PcWiener].into_iter().enumerate() {
                    if self.sym.flag(&mut self.cdf.flex_restoration_type[i][plane]) {
                        tool = t;
                        break;
                    }
                }
                tool
            }
            _ => R::None,
        };
        let mut wiener = WienerNs::default();
        if restoration_type == R::WienerNonsep && self.h.lr[plane].frame_filters.is_empty() {
            wiener = self.read_wiener_ns(plane);
        }
        Ok(LrUnit { restoration_type, wiener })
    }

    /// read_wienerns_filter() with readFrameFilters equal to 0.
    fn read_wiener_ns(&mut self, plane: usize) -> WienerNs {
        let chroma = usize::from(plane > 0);
        let merged = self.sym.bit();
        let bank = &mut self.wiener_banks[plane];
        let mut k = 0;
        while k + 1 < bank.size && !self.sym.bit() {
            k += 1;
        }
        let mut filter = bank.filters[(bank.ptr + 4 - k) % 4];
        if merged {
            bank.size = bank.size.max(1);
            return filter;
        }
        if bank.size < 4 {
            bank.ptr = bank.size;
            bank.size += 1;
        } else {
            bank.ptr = (bank.ptr + 1) % 4;
        }
        let mut subset = 0;
        while subset < 3 - chroma && self.sym.flag(&mut self.cdf.wiener_ns_length[chroma]) {
            subset += 1;
        }
        let symmetric = plane > 0 && subset > 0 && self.sym.flag(&mut self.cdf.wiener_ns_uv_sym);
        let coeffs = if plane > 0 { WIENER_NS_CHROMA_COEFFS } else { WIENER_NS_LUMA_COEFFS };
        let mut j = 0;
        while j < coeffs {
            let mut v = 0;
            if WIENER_NS_TAPS_PRESENT[chroma][subset] >> j & 1 != 0 {
                let min = i32::from(WIENER_NS_TAPS_MIN[chroma][j]);
                let k = u32::from(WIENER_NS_TAPS_K[chroma][j]);
                v = min + self.signed_4part(k, (i32::from(filter[j]) - min) as u32) as i32;
            }
            filter[j] = v as i8;
            if symmetric && j >= WIENER_NS_SHORT_COEFFS {
                j += 1;
                filter[j] = v as i8;
            }
            j += 1;
        }
        self.wiener_banks[plane].filters[self.wiener_banks[plane].ptr] = filter;
        filter
    }

    /// decode_unsigned_4part()
    fn signed_4part(&mut self, k: u32, near: u32) -> u32 {
        let mx = 1 << k;
        let base = self.sym.symbol(&mut self.cdf.wiener_ns_base) as u32;
        // decode_4part(6 - k)
        let bits = k - 4 + base.max(1);
        let v = if base == 0 { 0 } else { 1 << bits } + self.sym.literal(bits);
        if near << 1 <= mx {
            inverse_recenter(near, v)
        } else {
            mx - 1 - inverse_recenter(mx - 1 - near, v)
        }
    }
}
