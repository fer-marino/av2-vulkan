//! Prediction of blocks with intra block copy: from earlier samples of the same frame,
//! before the in-loop filters.
use super::*;

/// The copy of one plane of a block.
#[derive(Clone, Copy, Debug)]
pub struct BlockCopy {
    pub plane: usize,
    /// Position and size in samples of the plane.
    pub at: (usize, usize),
    pub size: (usize, usize),
    pub source: Position,
    /// For the build morphological prediction process, which adapts the samples like
    /// the block adaptive weighted prediction.
    pub morph: Option<BawpSite>,
}

impl BlockCopy {
    /// The copies of a block in the order in which they take place. None if it does not
    /// use intra block copy.
    pub fn of_block<'a>(
        frame: &'a CodedFrame,
        motion: &FrameMotion,
        index: usize,
    ) -> impl Iterator<Item = Self> + use<'a> {
        let b = &frame.parsed.blocks[index];
        let format = frame.sequence.chroma_format;
        let planes = match (b.has_luma, b.has_chroma && format != ChromaFormat::Monochrome) {
            _ if b.inter.intrabc.is_none() => 0..0,
            (true, true) => 0..3,
            (true, false) => 0..1,
            (false, true) => 1..3,
            (false, false) => 0..0,
        };
        let morph = b.inter.intrabc.is_some_and(|intrabc| intrabc.morph);
        let mv = if planes.is_empty() { [0; 2] } else { motion.blocks[index].mvs[0] };
        planes.map(move |plane| {
            let luma = plane == 0;
            let (row, col, size) = if luma {
                (b.mi_row, b.mi_col, b.size)
            } else {
                (b.chroma_mi_row, b.chroma_mi_col, b.chroma_mi_size)
            };
            let ss = if luma { (0, 0) } else { format.subsampling() };
            let at = ((usize::from(col) * 4) >> ss.0, (usize::from(row) * 4) >> ss.1);
            let size = (size.width() >> ss.0, size.height() >> ss.1);
            Self {
                plane,
                at,
                size,
                source: Position::new(at, inter::displacement(mv, ss), [1 << 14; 2]),
                morph: (luma && morph).then(|| {
                    let [dy, dx] = full_mv(mv);
                    let (have_above, have_left) = available(&frame.header, row.into(), col.into());
                    let reference = (at.0 as i32 + dx, at.1 as i32 + dy);
                    BawpSite { at, reference, size, have_above, have_left }
                }),
            }
        })
    }

    pub(crate) fn run(&self, planes: &mut [Plane], bit_depth: u32) {
        let plane = &mut planes[self.plane];
        let ((x, y), (w, h)) = (self.at, self.size);
        let filter = interp_filter::BILINEAR;
        let bounds = Bounds::of(plane);
        let copied =
            inter::translate(plane, &bounds, &self.source, (w, h), filter, Precision::Single);
        let max = (1 << bit_depth) - 1;
        let sample = |i: usize, j: usize| copied[i * w + j].clamp(0, max) as u16;
        // This does not depend on the samples of the block itself.
        let model = self.morph.map(|site| inter::BawpModel::new(plane, plane, &site, true, None));
        store(plane, &Rect { plane: self.plane, x, y, w, h }, |i, j| match &model {
            Some(model) => model.apply(sample(i, j), bit_depth),
            None => sample(i, j),
        });
    }
}
