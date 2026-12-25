//! Intra block copy, which predicts a block from an earlier part of the same frame.
//!
//! Such a block counts as an inter block with an intra reference frame.
use super::inter::{NearBlocks, MV_PRECISION_ONE_PEL, MV_PRECISION_QUARTER_PEL};
use super::*;
use crate::inter_header::interp_filter;

impl TileParser<'_> {
    /// use_intrabc
    pub(super) fn read_use_intrabc(&mut self, b: &mut Block, near: &NearBlocks) {
        let small = b.size.width() <= 64 && b.size.height() <= 64;
        if self.h.intrabc.is_none() || !b.has_luma || !small || b.size == BlockSize::B64X64 {
            return;
        }
        let ctx = near.same_row.iter().filter(|n| n.inter.intrabc.is_some()).count();
        if self.sym.flag(&mut self.cdf.intrabc[ctx]) {
            b.is_inter = true;
            b.inter.intrabc = Some(IntraBc { has_mvd: false, precision: 0, morph: false });
        }
    }

    /// read_intrabc_info()
    pub(super) fn intrabc_info(&mut self, b: &mut Block, near: &NearBlocks) -> Result<()> {
        let max_drl_bits = self.h.intrabc.map_or(0, |params| params.max_drl_bits);
        let has_mvd = !self.sym.flag(&mut self.cdf.intrabc_mode);
        let mut index = 0;
        while index < max_drl_bits && self.sym.bit() {
            index += 1;
        }
        let integer =
            self.h.force_integer_mv || has_mvd && !self.sym.flag(&mut self.cdf.intrabc_precision);
        let precision = if integer { MV_PRECISION_ONE_PEL } else { MV_PRECISION_QUARTER_PEL };
        let mut mvd = [0; 2];
        if has_mvd {
            mvd = self.read_mv(1, precision, false)?;
            for value in mvd.iter_mut().filter(|v| **v != 0) {
                if self.sym.bit() {
                    *value = -*value;
                }
            }
        }
        let allowed =
            !self.is_inter_frame() && self.h.allow_screen_content_tools && self.seq.enable_bawp;
        let ctx = near.same_row.iter().filter(|n| n.inter.intrabc.is_some_and(|i| i.morph));
        let morph = allowed && self.sym.flag(&mut self.cdf.morph_pred[ctx.count()]);
        b.inter.intrabc = Some(IntraBc { has_mvd, precision, morph });
        b.inter.interp_filter = interp_filter::BILINEAR;
        b.inter.drl[0] = index;
        b.inter.mvd[0] = mvd;
        Ok(())
    }
}
