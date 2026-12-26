//! Inter prediction from reference frames.
use crate::{
    context::{Commands, Point},
    frame::MISSING_REFERENCE,
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, Picture, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::plan::{part_flags::*, Part as PlannedPart, WarpPlan as PlannedWarp};
use av2_dsp::{
    inter::SUBPEL_FILTERS,
    tables::inter::{EXT_WARPED_FILTERS, WARPED_FILTERS},
};
use std::{
    ops::Range,
    sync::{Arc, Mutex, MutexGuard},
};

/// Mirrors `Part` in shaders/parts.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Part {
    flags: u32,
    position: u32,
    size: u32,
    area_position: u32,
    area_size: u32,
    references: u32,
    weight: i32,
    warp: u32,
    mvs: [i32; 4],
}

impl Part {
    fn new(part: &PlannedPart) -> Self {
        let pair = |a: u16, b: u16| u32::from(a) | u32::from(b) << 16;
        let [a, b] = part.mvs;
        Self {
            flags: part.flags,
            position: pair(part.x, part.y),
            size: u32::from_le_bytes([part.w, part.h, part.filter, part.wedge]),
            area_position: pair(part.area_x, part.area_y),
            area_size: pair(part.area_w, part.area_h),
            references: u32::from_le_bytes([part.refs[0] as u8, part.refs[1] as u8, 0, 0]),
            weight: part.weight.into(),
            warp: part.warp,
            mvs: [a[1], a[0], b[1], b[0]],
        }
    }
}

/// Kinds of parts that have their own shader. The first two are variants of
/// shaders/inter.comp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Other,
    /// Moves as a whole by motion vectors that are final, without scaling.
    Simple,
    /// What shaders/refine.comp can do: 8x8 luma samples of a TIP block with a refined motion
    /// vector.
    Refined,
}

impl Kind {
    const ALL: [Self; 3] = [Self::Other, Self::Simple, Self::Refined];

    fn of(part: &PlannedPart, seq: &SequenceHeader, scales: &[[i32; 2]]) -> Self {
        const SPECIAL: u32 = WARP[0] | WARP[1] | WEDGE | DIFFERENCE | BUILD_TIP;
        const REFINED: u32 = IN_TIP | REFINE | FLOW | LUMA | CHROMA | COMPOUND | CHROMA_COMPOUND;
        let is_common = seq.bit_depth <= 10 && seq.chroma_format.subsampling() == (1, 1);
        let is_scaled = |reference: i8| {
            usize::try_from(reference).is_ok_and(|i| scales.get(i).is_some_and(|&s| s != UNSCALED))
        };
        if part.flags & SPECIAL != 0 || part.refs.iter().any(|&reference| is_scaled(reference)) {
            Self::Other
        } else if part.flags & (SEARCH | FLOW | STORE) == 0 {
            Self::Simple
        } else if is_common && part.flags & REFINED == REFINED && (part.w, part.h) == (8, 8) {
            Self::Refined
        } else {
            Self::Other
        }
    }
}

/// Mirrors `Warp` in shaders/parts.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Warp {
    params: [i32; 6],
    has_shear: i32,
    unused: i32,
    shear: [i32; 4],
    limits: [i32; 4],
}

/// Mirrors `Reference` in shaders/references.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reference {
    address: [u32; 2],
    scale: [i32; 2],
    distance: i32,
    unused: [i32; 3],
    planes: [[i32; 4]; 3],
}

/// The pictures of the references of a frame in the order of `ref_frame_idx`. Those that are
/// missing have an error only if something uses them.
#[derive(Default)]
pub(crate) struct UsedReferences(pub [Option<Arc<Picture>>; REFS_PER_FRAME]);

impl UsedReferences {
    /// Whether [`UsedReferences::wait`] returns at once.
    pub fn are_submitted(&self, needed: &NeededRows) -> bool {
        self.0.iter().zip(needed.0).all(|(picture, rows)| {
            let submitted = |picture: &Arc<Picture>| picture.progress.is_submitted(rows);
            rows == 0 || picture.as_ref().is_none_or(submitted)
        })
    }

    /// Waits until the commands for some luma rows of each reference are submitted. Returns
    /// when the device completes them.
    pub fn wait(&self, needed: &NeededRows) -> Result<Vec<Point>> {
        let used = self.0.iter().zip(needed.0).filter(|&(_, rows)| rows > 0);
        used.map(|(picture, rows)| match picture {
            Some(picture) => picture.progress.wait(rows),
            None => Err(MISSING_REFERENCE.into()),
        })
        .collect()
    }
}

/// How many luma rows from the top a step needs of each reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NeededRows([usize; REFS_PER_FRAME]);

impl NeededRows {
    /// More rows than the filters read below a block, and than the motion vectors change by
    /// the refinement.
    const MARGIN: i32 = 16;

    /// Adds the rows before `end` and those that filters read after it. Negative references
    /// are none.
    pub fn add(&mut self, reference: i32, end: i32) {
        if let Some(rows) = usize::try_from(reference).ok().and_then(|i| self.0.get_mut(i)) {
            // The rows above the frame are copies of the first one.
            *rows = (*rows).max(end.saturating_add(Self::MARGIN).max(1) as usize);
        }
    }

    pub fn merge(&mut self, other: &Self) {
        for (rows, &other) in self.0.iter_mut().zip(&other.0) {
            *rows = (*rows).max(other);
        }
    }

    /// Adds the rows that a part needs.
    fn add_part(&mut self, part: &PlannedPart, warps: &[PlannedWarp], scales: &[[i32; 2]]) {
        let (x, y) = (i32::from(part.x), i32::from(part.y));
        let (right, bottom) = (x + i32::from(part.w), y + i32::from(part.h));
        for (list, &reference) in part.refs.iter().enumerate() {
            let Ok(index) = usize::try_from(reference) else { continue };
            let mut end = bottom + (part.mvs[list][0] >> 3) + 1;
            if scales.get(index).is_some_and(|&scale| scale != UNSCALED) {
                end = i32::MAX;
            } else if part.flags & WARP[list] != 0 {
                let params = &warps[part.warp as usize + list].params;
                // The model is linear, so that a corner is the lowest point. It uses blocks of
                // 8x8 samples.
                let (x, y, right, bottom) = (x & !7, y & !7, (right + 7) & !7, (bottom + 7) & !7);
                let corners = [(x, y), (right, y), (x, bottom), (right, bottom)];
                let ends = corners.map(|(x, y)| y + (warp_mv_floor(params, y, x)[0] >> 3) + 1);
                end = end.max(ends.into_iter().max().unwrap_or(end));
            }
            self.add(reference.into(), end);
        }
    }
}

impl Reference {
    pub fn table(h: &FrameHeader, refs: &UsedReferences) -> [Self; REFS_PER_FRAME] {
        let mut references = [Self::default(); REFS_PER_FRAME];
        let Some(inter) = &h.inter else { return references };
        for (i, (reference, picture)) in references.iter_mut().zip(&refs.0).enumerate() {
            let Some(picture) = picture else { continue };
            let address = picture.samples.address();
            *reference = Self {
                address: [address as u32, (address >> 32) as u32],
                scale: inter.scales[i],
                distance: inter.frame_distance[i],
                ..Self::default()
            };
            for (plane, layout) in reference.planes.iter_mut().zip(&picture.layouts) {
                *plane = layout.words();
            }
        }
        references
    }
}

/// The tables of the shader, in the order of its constants.
fn table_data() -> Vec<i32> {
    let mut data: Vec<i32> = Vec::new();
    data.extend(SUBPEL_FILTERS.as_flattened().as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(WARPED_FILTERS.as_flattened().iter().map(|&v| i32::from(v)));
    data.extend(EXT_WARPED_FILTERS.as_flattened().iter().map(|&v| i32::from(v)));
    data
}

/// The least shared memory that the shader needs, in bytes.
const SHARED_MEMORY: u32 = 13_000;
const PUSH_WORDS: usize = 18;
/// The scale of a reference with the size of the frame.
const UNSCALED: [i32; 2] = [1 << 14; 2];

/// The refined motion vectors of the last frame, for each 8x8 block: row and column for
/// each reference. Another thread can read them, and all slices of a frame share them.
#[derive(Clone, Default)]
pub(crate) struct RefinedMotion(Arc<Mutex<Option<Buffer<RefinedMvs>>>>);

type RefinedMvs = [[i16; 2]; 2];

impl RefinedMotion {
    fn lock(&self) -> MutexGuard<'_, Option<Buffer<RefinedMvs>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(&self, context: &Arc<Context>, count: usize) -> Result<()> {
        Buffer::reserve(&mut self.lock(), context, count, MemoryUse::Readback)?;
        Ok(())
    }

    /// Those at some positions. The device must be done with them.
    pub fn read(&self, positions: Range<usize>) -> Result<Vec<RefinedMvs>> {
        let mut refined = vec![[[0; 2]; 2]; positions.len()];
        if let Some(buffer) = &*self.lock() {
            buffer.read(positions.start, &mut refined)?;
        }
        Ok(refined)
    }
}

/// The input of the shader for some slices of a frame, apart from the reference frames.
pub(crate) struct InterInput {
    /// One kind after the other
    parts: Vec<Part>,
    /// The end of each kind in `parts`
    ends: [usize; Kind::ALL.len()],
    warps: Vec<Warp>,
    pub needed: NeededRows,
}

impl InterInput {
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// `warps` is [`av2_decoder::plan::InterPlan::warps`].
    pub fn new(
        seq: &SequenceHeader,
        header: &FrameHeader,
        planned: &[PlannedPart],
        warps: &[PlannedWarp],
    ) -> Self {
        let warp = |warp: &PlannedWarp| {
            let [top, bottom, left, right] = warp.limits;
            Warp {
                params: warp.params,
                has_shear: warp.shear.is_some().into(),
                unused: 0,
                shear: warp.shear.unwrap_or_default(),
                limits: [left, top, right, bottom],
            }
        };
        let scales = header.inter.as_ref().map_or(&[][..], |inter| &inter.scales);
        let kinds: Vec<_> = planned.iter().map(|part| Kind::of(part, seq, scales)).collect();
        let mut parts = Vec::with_capacity(planned.len());
        let ends = Kind::ALL.map(|kind| {
            let own = planned.iter().zip(&kinds).filter(|(_, &own)| own == kind);
            parts.extend(own.map(|(part, _)| Part::new(part)));
            parts.len()
        });
        let mut needed = NeededRows::default();
        planned.iter().for_each(|part| needed.add_part(part, warps, scales));
        let has_warps = planned.iter().any(|part| part.flags & (WARP[0] | WARP[1]) != 0);
        let warps = if has_warps { warps.iter().map(warp).collect() } else { Vec::new() };
        Self { parts, ends, needed, warps }
    }
}

/// Predicts the inter blocks of some slices of a frame.
pub(crate) struct InterPass {
    context: Arc<Context>,
    program: Program,
    tables: Buffer<i32>,
    // Kept between frames, because allocating is slow.
    parts: Option<Buffer<Part>>,
    warps: Option<Buffer<Warp>>,
    references: Buffer<Reference>,
    refined: RefinedMotion,
    ends: [usize; Kind::ALL.len()],
    push: [i32; PUSH_WORDS],
}

impl InterPass {
    /// `refined` is where the refined motion vectors go.
    pub fn new(context: &Arc<Context>, refined: RefinedMotion) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_shared_memory_size < SHARED_MEMORY {
            return Err(Error::Limit("maxComputeSharedMemorySize"));
        }
        let mut program = Program::new(context, 6, PUSH_WORDS * 4, &[])?;
        for kind in Kind::ALL {
            match kind {
                Kind::Other => program.add(shader!("inter"), &[0])?,
                Kind::Simple => program.add(shader!("inter"), &[1])?,
                Kind::Refined => program.add(shader!("refine"), &[])?,
            };
        }
        Ok(Self {
            context: context.clone(),
            program,
            tables: Buffer::from_slice(context, &table_data())?,
            parts: None,
            warps: None,
            references: Buffer::new(context, REFS_PER_FRAME, MemoryUse::Upload)?,
            refined,
            ends: Default::default(),
            push: [0; PUSH_WORDS],
        })
    }

    /// Uploads the input for a frame. `refs` are its reference frames in the order of
    /// `ref_frame_idx`.
    pub fn prepare(
        &mut self,
        seq: &SequenceHeader,
        h: &FrameHeader,
        input: &InterInput,
        refs: &UsedReferences,
        layouts: &[PlaneLayout],
    ) -> Result<()> {
        let InterInput { parts, ends, warps, .. } = input;
        self.ends = *ends;
        let Some(inter) = &h.inter else { return Ok(()) };
        self.references.write(0, &Reference::table(h, refs));

        let context = &self.context;
        let upload = MemoryUse::Upload;
        Buffer::reserve(&mut self.parts, context, parts.len(), upload)?.write(0, parts);
        Buffer::reserve(&mut self.warps, context, warps.len(), upload)?.write(0, warps);
        let blocks = (h.mi_rows as usize / 2) * (h.mi_cols as usize / 2);
        self.refined.reserve(context, blocks)?;

        let (ss_x, ss_y) = seq.chroma_format.subsampling();
        let threshold = if inter.tip.mode == TipFrameMode::AsOutput { 15 } else { 6 };
        self.push[1..6].copy_from_slice(&[
            seq.bit_depth.into(),
            ss_x as i32,
            ss_y as i32,
            layouts.len() as i32,
            threshold,
        ]);
        for (values, plane) in self.push[6..].chunks_mut(4).zip(layouts) {
            values.copy_from_slice(&plane.words());
        }
        Ok(())
    }

    /// Records the prediction of the prepared frame into `samples`.
    pub fn record(&self, commands: Commands, samples: vk::Buffer) {
        if self.ends.iter().all(|&end| end == 0) {
            return;
        }
        let refined = self.refined.lock();
        let (Some(parts), Some(warps), Some(refined)) = (&self.parts, &self.warps, &*refined)
        else {
            panic!("prepare() comes first");
        };
        let buffers =
            [parts.raw, samples, warps.raw, self.references.raw, self.tables.raw, refined.raw];
        self.program.set_buffers(&buffers);
        let mut start = 0;
        for (shader, &end) in self.ends.iter().enumerate() {
            if start < end {
                self.program.bind(commands, shader);
                self.program.push(commands, 0, &self.push);
                self.program.dispatch_range(commands, start..end);
            }
            start = end;
        }
    }
}
