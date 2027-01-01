//! Turns the blocks of a frame into symbols.
use crate::analysis::{Choice, Chroma, Tree, joint_mode, tx_of};
use crate::recon::Levels;
use av2_bitstream::{FrameHeader, InterHeader, Partition, TileSymbols};
use av2_dsp::transform::TxSize;

/// Codes the superblocks of a tile in order.
pub struct Coder<'a> {
    symbols: TileSymbols,
    /// IntraJointMode for each 8x8 luma samples
    joint_modes: Vec<u8>,
    columns: usize,
    /// For inter frames
    inter: Option<&'a InterHeader>,
}

impl<'a> Coder<'a> {
    /// Needs the size of the luma plane.
    pub fn new((width, height): (usize, usize), header: &'a FrameHeader) -> Self {
        let (columns, rows) = (width / 8, height / 8);
        let joint_modes = vec![0; columns * rows];
        Self {
            symbols: TileSymbols::new(header.allow_tcq),
            joint_modes,
            columns,
            inter: header.inter.as_ref(),
        }
    }

    pub fn finish(self) -> TileSymbols {
        self.symbols
    }

    /// Codes the next superblock.
    pub fn superblock(&mut self, tree: &Tree) {
        self.tree(tree);
    }

    fn tree(&mut self, tree: &Tree) {
        let (&at, &size, choice, levels) = match tree {
            Tree::Parts { size, partition, parts } => {
                self.symbols.partition(*size, *partition);
                return parts.iter().for_each(|part| self.tree(part));
            }
            Tree::Block { at, size, choice, levels } => (at, size, choice, levels),
        };
        self.symbols.partition(size, Partition::None);
        let dims = (size.width(), size.height());
        let mut own = 0;
        let mut is_skipped = false;
        match (choice, self.inter) {
            (Choice::Inter(_, motion), Some(header)) => {
                is_skipped = levels.iter().all(|levels| levels.is_none());
                self.symbols.is_inter(true);
                self.symbols.skip(is_skipped);
                self.symbols.motion(header, motion);
            }
            (Choice::Inter(..), None) => unreachable!("motion without a reference"),
            (Choice::Intra(modes), inter) => {
                if inter.is_some() {
                    self.symbols.is_inter(false);
                }
                own = joint_mode(modes.y_mode, modes.angle_delta);
                let (x, y) = at;
                let left = x.checked_sub(1).map(|x| (x, y + dims.1 - 1));
                let above = y.checked_sub(1).map(|y| (x + dims.0 - 1, y));
                let near = [left, above].map(|at| {
                    at.map_or(0, |(x, y)| self.joint_modes[y / 8 * self.columns + x / 8])
                });
                self.symbols.y_mode(size, own, near);
                match modes.chroma {
                    Chroma::Mode(mode) => self.symbols.uv_mode(mode, modes.y_mode),
                    Chroma::FromLuma(cfl) => self.symbols.cfl(size, cfl),
                }
            }
        }
        for row in self.joint_modes.chunks_mut(self.columns).skip(at.1 / 8).take(dims.1 / 8) {
            row[at.0 / 8..][..dims.0 / 8].fill(own);
        }
        if !is_skipped {
            let is_inter = matches!(choice, Choice::Inter(..));
            for (plane, levels) in levels.iter().enumerate() {
                self.levels(is_inter, tx_of(dims, plane > 0), levels);
            }
        }
    }

    fn levels(&mut self, is_inter: bool, size: TxSize, levels: &Option<Levels>) {
        match levels {
            Some(levels) => {
                if levels.luma.is_some() && std::env::var_os("K_ST").is_some() {
                    crate::trellis::print(size, &levels.values, self.symbols.tcq());
                }
                self.symbols.coefs(is_inter, levels.luma, size, &levels.values)
            }
            None => self.symbols.no_coefs(),
        }
    }
}
