//! Partition syntax, section 5.20.3.
use super::*;
use crate::tables::lookup::{H_PARTITION_MIDSIZE, PARTITION_SUBSIZE};
use BlockSize as B;

/// Partition types, in the order of the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Partition {
    None,
    Horz,
    Vert,
    Horz3,
    Vert3,
    Horz4A,
    Horz4B,
    Vert4A,
    Vert4B,
    Split,
}
use Partition::*;

const PARTITIONS: [Partition; 10] =
    [None, Horz, Vert, Horz3, Vert3, Horz4A, Horz4B, Vert4A, Vert4B, Split];

impl Partition {
    fn is_horz(self) -> bool {
        matches!(self, Horz | Horz3 | Horz4A | Horz4B)
    }

    fn is_vert(self) -> bool {
        matches!(self, Vert | Vert3 | Vert4A | Vert4B)
    }

    fn subsize(self, size: B) -> Option<B> {
        B::from_index(PARTITION_SUBSIZE[self as usize][size.index()])
    }
}

/// What the luma tree of a 64x64 block tells its chroma tree.
#[derive(Default)]
pub(super) struct SdpState {
    /// Partition of the 64x64 luma block; LumaPartitions.
    top_luma: Option<Partition>,
    /// ChromaFollowsLuma
    chroma_follows_luma: bool,
    /// CflAllowedInSdp
    pub cfl_allowed: bool,
}

fn midsize(size: B) -> Result<B> {
    B::from_index(H_PARTITION_MIDSIZE[size.index()]).ok_or(Error::Invalid("partition"))
}

const PARTITION_SIZE_ADJUST: [u8; B::COUNT] =
    [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0];
const PARTITION_SIZE_ADJUST_RECT_TYPE: [u8; B::COUNT] = [
    0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 13, 14, 13, 14, 0, 0, 0, 0,
];

impl TileParser<'_> {
    /// PlaneStart of the current tree, which also selects its contexts.
    pub(super) fn tree_index(&self) -> usize {
        usize::from(self.tree == Tree::Chroma)
    }

    pub(super) fn decode_partition(
        &mut self,
        r: usize,
        c: usize,
        size: B,
        parent: Option<B>,
        (mut chroma_offset, has_chroma): (bool, bool),
        mut extended_sdp: bool,
    ) -> Result<()> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        if self.seq.enable_sdp
            && self.tree == Tree::Shared
            && size == B::B64X64
            && !self.is_inter_frame()
        {
            for tree in [Tree::Luma, Tree::Chroma] {
                self.tree = tree;
                self.decode_partition(r, c, size, parent, (false, true), extended_sdp)?;
            }
            self.tree = Tree::Shared;
            return Ok(());
        }
        if size.w4() == self.sb4 && size.h4() == self.sb4 {
            self.read_lr(r, c)?;
        }
        let partition = self.read_partition(r, c, size, chroma_offset, has_chroma)?;
        let sub = partition.subsize(size).ok_or(Error::Invalid("partition"))?;

        // A region of an inter frame can be intra only, with a single chroma block.
        let mut intra_region = false;
        let (w, h) = (size.width(), size.height());
        if extended_sdp
            && self.tree == Tree::Shared
            && size.w4().min(size.h4()) < self.sb4
            && w.max(h) <= 64
            && w.min(h) >= 8
            && matches!(partition, Horz | Vert | Horz3 | Vert3)
            && self.superblock_active
        {
            let ctx = match w * h {
                ..=128 => 0,
                129..=512 => 1,
                513..=1024 => 2,
                _ => 3,
            };
            intra_region = !self.sym.flag(&mut self.cdf.region_type[ctx]);
            if intra_region {
                self.tree = Tree::Luma;
                self.intra_region = true;
            }
        }
        let splits_further = |s: B| s.w4() > 1 && s.h4() > 1;
        extended_sdp &= splits_further(sub);
        if matches!(partition, Horz3 | Vert3) {
            extended_sdp &= splits_further(midsize(size)?);
        }

        let top = self.sdp.top_luma;
        let top_is = |list: [Partition; 2]| top.is_some_and(|t| list.contains(&t));
        if self.is_inter_frame() {
            self.sdp.cfl_allowed = true;
        } else if self.tree == Tree::Luma && size == B::B64X64 {
            self.sdp.top_luma = Some(partition);
            self.sdp.chroma_follows_luma = matches!(partition, None | Horz | Horz3 | Vert | Vert3);
        } else if self.tree == Tree::Luma
            && parent == Some(B::B64X64)
            && (partition == None
                || top_is([Horz, Horz3]) && partition.is_horz()
                || top_is([Vert, Vert3]) && partition.is_vert())
        {
            self.sdp.chroma_follows_luma = false;
        } else if self.tree == Tree::Chroma && size == B::B64X64 {
            self.sdp.cfl_allowed = self.sdp.chroma_follows_luma
                || partition == None
                || top.is_some_and(Partition::is_horz) && partition.is_horz()
                || top.is_some_and(Partition::is_vert) && partition.is_vert();
        }

        if !chroma_offset && has_chroma {
            chroma_offset = self.is_chroma_offset_for_partition(partition, size);
            self.set_chroma(r, c, size);
        }
        let (w4, h4) = (size.w4(), size.h4());
        // Chroma belongs to the last sub-block unless every one has its own.
        let early = has_chroma && !chroma_offset;
        let me = Some(size);
        match partition {
            None => {
                let has_chroma = has_chroma && self.planes > 1 && self.tree != Tree::Luma;
                self.decode_block(r, c, sub, has_chroma)?;
            }
            Horz => {
                self.decode_partition(r, c, sub, me, (chroma_offset, early), extended_sdp)?;
                self.decode_partition(
                    r + h4 / 2,
                    c,
                    sub,
                    me,
                    (chroma_offset, has_chroma),
                    extended_sdp,
                )?;
            }
            Vert => {
                self.decode_partition(r, c, sub, me, (chroma_offset, early), extended_sdp)?;
                self.decode_partition(
                    r,
                    c + w4 / 2,
                    sub,
                    me,
                    (chroma_offset, has_chroma),
                    extended_sdp,
                )?;
            }
            Horz3 => {
                self.decode_partition(r, c, sub, me, (chroma_offset, early), extended_sdp)?;
                let middle = size == B::B8X32 && has_chroma && self.ss.0 > 0;
                if middle {
                    let pair = Horz.subsize(size).ok_or(Error::Invalid("partition"))?;
                    self.set_chroma(r + h4 / 4, c, pair);
                }
                let (mid, row, offset) = (midsize(size)?, r + h4 / 4, chroma_offset || middle);
                self.decode_partition(row, c, mid, me, (offset, early && !middle), extended_sdp)?;
                self.decode_partition(row, c + w4 / 2, mid, me, (offset, early), extended_sdp)?;
                self.decode_partition(
                    r + 3 * (h4 / 4),
                    c,
                    sub,
                    me,
                    (chroma_offset, has_chroma),
                    extended_sdp,
                )?;
            }
            Vert3 => {
                self.decode_partition(r, c, sub, me, (chroma_offset, early), extended_sdp)?;
                let middle = size == B::B32X8 && has_chroma && self.ss.1 > 0;
                if middle {
                    let pair = Vert.subsize(size).ok_or(Error::Invalid("partition"))?;
                    self.set_chroma(r, c + w4 / 4, pair);
                }
                let (mid, col, offset) = (midsize(size)?, c + w4 / 4, chroma_offset || middle);
                self.decode_partition(r, col, mid, me, (offset, early && !middle), extended_sdp)?;
                self.decode_partition(r + h4 / 2, col, mid, me, (offset, early), extended_sdp)?;
                self.decode_partition(
                    r,
                    c + 3 * (w4 / 4),
                    sub,
                    me,
                    (chroma_offset, has_chroma),
                    extended_sdp,
                )?;
            }
            Horz4A | Horz4B | Vert4A | Vert4B => {
                let half = if partition.is_horz() { Horz } else { Vert };
                let big = half.subsize(size).ok_or(Error::Invalid("partition"))?;
                let medium = half.subsize(big).ok_or(Error::Invalid("partition"))?;
                // Sizes and offsets are in eighths of the block.
                let parts = if matches!(partition, Horz4A | Vert4A) {
                    [(0, sub), (1, medium), (3, big), (7, sub)]
                } else {
                    [(0, sub), (1, big), (5, medium), (7, sub)]
                };
                for (start, part) in parts {
                    let (r, c) = if partition.is_horz() {
                        (r + start * (h4 / 8), c)
                    } else {
                        (r, c + start * (w4 / 8))
                    };
                    let chroma = if start == 7 { has_chroma } else { early };
                    self.decode_partition(r, c, part, me, (chroma_offset, chroma), extended_sdp)?;
                }
            }
            Split => {
                for (r, c) in [(r, c), (r, c + w4 / 2), (r + h4 / 2, c), (r + h4 / 2, c + w4 / 2)] {
                    self.decode_partition(r, c, sub, me, (false, has_chroma), extended_sdp)?;
                }
            }
        }
        if intra_region {
            self.tree = Tree::Chroma;
            self.set_chroma(r, c, size);
            self.decode_block(r, c, size, true)?;
            self.tree = Tree::Shared;
            self.intra_region = false;
        }
        Ok(())
    }

    fn set_chroma(&mut self, row: usize, col: usize, size: B) {
        (self.chroma_row, self.chroma_col, self.chroma_size) = (row, col, size);
    }

    fn is_chroma_offset_for_subsize(&self, size: B) -> bool {
        self.ss.1 > 0 && size.h4() == 1 || self.ss.0 > 0 && size.w4() == 1
    }

    fn is_chroma_offset_for_partition(&self, partition: Partition, size: B) -> bool {
        let offset = |s: Option<B>| s.is_some_and(|s| self.is_chroma_offset_for_subsize(s));
        offset(partition.subsize(size))
            || partition == Horz3
                && !(size == B::B8X32 && self.ss.0 > 0)
                && offset(B::from_index(H_PARTITION_MIDSIZE[size.index()]))
    }

    /// rect_type_implied_by_bsize(): `Some(true)` for RECT_HORZ.
    fn implied_rect_type(&self, size: B) -> Option<bool> {
        match size {
            B::B4X8 | B::B64X128 | B::B128X256 | B::B4X16 => Some(true),
            B::B8X4 | B::B128X64 | B::B256X128 | B::B16X4 => Some(false),
            B::B8X16 | B::B8X32 if self.tree == Tree::Chroma => Some(true),
            B::B16X8 | B::B32X8 if self.tree == Tree::Chroma => Some(false),
            _ => Option::None,
        }
    }

    /// One bit for each allowed partition; at least one is set.
    fn allowed_partitions(
        &mut self,
        (r, c): (usize, usize),
        size: B,
        chroma_offset: bool,
        has_chroma: bool,
    ) -> u16 {
        let find = |parser: &Self| {
            let bit = |p| {
                let allowed =
                    parser.is_partition_allowed((r, c), p, size, chroma_offset, has_chroma);
                u16::from(allowed) << p as u32
            };
            PARTITIONS.into_iter().map(bit).sum::<u16>().max(1)
        };
        // The position only matters at the edges of the frame.
        if r + size.h4() > self.mi_rows || c + size.w4() > self.mi_cols {
            return find(self);
        }
        let state = self.tree as usize * 8
            + usize::from(self.intra_region) * 4
            + usize::from(chroma_offset) * 2
            + usize::from(has_chroma);
        if self.partitions[size.index()][state] == 0 {
            self.partitions[size.index()][state] = find(self);
        }
        self.partitions[size.index()][state]
    }

    fn is_partition_allowed(
        &self,
        (r, c): (usize, usize),
        p: Partition,
        size: B,
        mut chroma_offset: bool,
        has_chroma: bool,
    ) -> bool {
        let Some(sub) = p.subsize(size) else { return false };
        match self.implied_rect_type(size) {
            Some(false) if p.is_horz() => return false,
            Some(true) if p.is_vert() => return false,
            _ => {}
        }
        if sub == B::B4X4 && self.is_inter_frame() && !self.intra_region {
            return false;
        }
        let (w, h) = (sub.width(), sub.height());
        let ratio = (w / h).max(h / w);
        if ratio > 1 << self.seq.max_pb_aspect_ratio_log2 && (p == None || ratio >= 8) {
            return false;
        }
        let chroma_tree = self.tree == Tree::Chroma;
        if has_chroma && !chroma_tree && !chroma_offset {
            chroma_offset = self.is_chroma_offset_for_partition(p, size);
        }
        let check_chroma = size.subsampled(self.ss).is_some()
            && self.tree == Tree::Luma
            && size.width() >= 64
            && size.height() >= 64;
        if (has_chroma && !chroma_offset && self.tree != Tree::Luma || check_chroma)
            && sub.subsampled(self.ss).is_none()
        {
            return false;
        }
        let (w4, h4) = (size.w4(), size.h4());
        let (length, breadth) =
            if p.is_horz() { (size.height(), size.width()) } else { (size.width(), size.height()) };
        if matches!(p, Horz3 | Vert3 | Horz4A | Horz4B | Vert4A | Vert4B)
            && !(self.seq.enable_ext_partitions && (!chroma_tree || length > 16 && breadth > 8))
        {
            return false;
        }
        if matches!(p, Horz4A | Horz4B | Vert4A | Vert4B)
            && !(self.seq.enable_uneven_4way_partitions && (!chroma_tree || length == 64))
        {
            return false;
        }
        if p == None
            && (!chroma_tree || size != B::B8X8)
            && (r + h4 / 2 >= self.mi_rows || c + w4 / 2 >= self.mi_cols)
        {
            return false;
        }
        if has_chroma && self.tree != Tree::Luma && self.planes > 1 && chroma_offset {
            // The sub-block that carries the chroma must be inside the frame.
            let (row, col) = match p {
                Horz => (r + h4 / 2, c),
                Vert => (r, c + w4 / 2),
                Horz3 => (r + 3 * (h4 / 4), c),
                Vert3 => (r, c + 3 * (w4 / 4)),
                Horz4A | Horz4B => (r + 7 * sub.h4(), c),
                Vert4A | Vert4B => (r, c + 7 * sub.w4()),
                None | Split => return true,
            };
            return row < self.mi_rows && col < self.mi_cols;
        }
        true
    }

    /// partition_implied()
    fn implied_partition(&self, r: usize, c: usize, size: B) -> Option<Partition> {
        if size == B::B4X4 || size >= B::B4X32 {
            return Some(None);
        }
        if self.tree == Tree::Chroma && size == B::B8X8 {
            return Some(None);
        }
        if self.tree == Tree::Chroma && size == B::B64X64 && self.sdp.chroma_follows_luma {
            return self.sdp.top_luma;
        }
        let (w4, h4) = (size.w4(), size.h4());
        let has_rows = r + h4 / 2 < self.mi_rows;
        let has_cols = c + w4 / 2 < self.mi_cols;
        if has_rows && has_cols {
            return Option::None;
        }
        if w4 == h4 {
            Some(if has_rows { Vert } else { Horz })
        } else if h4 > w4 {
            (!has_rows || w4 >= 4 && c + w4 / 4 >= self.mi_cols).then_some(Horz)
        } else {
            (!has_cols || h4 >= 4 && r + h4 / 4 >= self.mi_rows).then_some(Vert)
        }
    }

    fn read_partition(
        &mut self,
        r: usize,
        c: usize,
        size: B,
        chroma_offset: bool,
        has_chroma: bool,
    ) -> Result<Partition> {
        let allowed = self.allowed_partitions((r, c), size, chroma_offset, has_chroma);
        let allows = |p: Partition| allowed >> p as u32 & 1 != 0;
        if let Some(implied) = self.implied_partition(r, c, size) {
            if allows(implied) {
                return Ok(implied);
            }
        }
        if allowed.is_power_of_two() {
            return PARTITIONS.into_iter().find(|&p| allows(p)).ok_or(Error::Invalid("partition"));
        }
        if !self.superblock_active {
            return Ok(None);
        }

        let tree = self.tree_index();
        let narrower = |s: &[B], i: usize, w: u32| usize::from(s[i].w4_log2() < w);
        let shorter = |s: &[B], i: usize, h: u32| usize::from(s[i].h4_log2() < h);
        let (above, left) = (&self.above_sizes[tree], &self.left_sizes[tree]);
        let edges =
            shorter(left, r, size.h4_log2().max(1)) * 2 + narrower(above, c, size.w4_log2().max(1));
        let adjust = usize::from(PARTITION_SIZE_ADJUST[size.index()]) * 4;
        if allows(None) && !self.sym.flag(&mut self.cdf.do_split[tree][adjust + edges]) {
            return Ok(None);
        }
        if allows(Split) {
            let (row, col) = (r as isize, c as isize);
            let above =
                self.neighbor(row - 1, col).is_some_and(|b| b.size.w4_log2() < size.w4_log2());
            let left =
                self.neighbor(row, col - 1).is_some_and(|b| b.size.h4_log2() < size.h4_log2());
            let ctx =
                usize::from(size == B::B256X256) * 4 + usize::from(left) * 2 + usize::from(above);
            if self.sym.flag(&mut self.cdf.do_square_split[tree][ctx]) {
                return Ok(Split);
            }
        }
        let allows_any = |list: [Partition; 4]| list.into_iter().any(allows);
        let horz = if let Some(horz) = self.implied_rect_type(size) {
            horz
        } else if !allows_any([Horz, Horz3, Horz4A, Horz4B]) {
            false
        } else if !allows_any([Vert, Vert3, Vert4A, Vert4B]) {
            true
        } else {
            let adjust = usize::from(PARTITION_SIZE_ADJUST_RECT_TYPE[size.index()]) * 4;
            !self.sym.flag(&mut self.cdf.rect_type[tree][adjust + edges])
        };
        let (plain, three, four) = if horz {
            (allows(Horz), allows(Horz3), allows(Horz4A) || allows(Horz4B))
        } else {
            (allows(Vert), allows(Vert3), allows(Vert4A) || allows(Vert4B))
        };
        let halves = if horz {
            let h = size.h4_log2().saturating_sub(1).max(1);
            shorter(&self.left_sizes[tree], r, h) * 2
                + shorter(&self.left_sizes[tree], r + size.h4() / 2, h)
        } else {
            let w = size.w4_log2().saturating_sub(1).max(1);
            narrower(&self.above_sizes[tree], c, w) * 2
                + narrower(&self.above_sizes[tree], c + size.w4() / 2, w)
        };
        let mut extended = three || four;
        if plain && extended {
            extended = self.sym.flag(&mut self.cdf.do_ext_partition[tree][adjust + halves]);
        }
        if !extended {
            return Ok(if horz { Horz } else { Vert });
        }
        let mut uneven = four;
        if three && four {
            uneven = self.sym.flag(&mut self.cdf.do_uneven_4way_partition[tree][adjust + halves]);
        }
        Ok(match (uneven, horz) {
            (false, true) => Horz3,
            (false, false) => Vert3,
            (true, true) => [Horz4A, Horz4B][self.sym.literal(1) as usize],
            (true, false) => [Vert4A, Vert4B][self.sym.literal(1) as usize],
        })
    }
}
