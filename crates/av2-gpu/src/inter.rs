//! Inter prediction from reference frames.
use crate::{
    context::Commands,
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, Picture, PlaneLayout, Result,
};
use ash::vk;
use av2_bitstream::*;
use av2_decoder::plan::{part_flags::*, InterPlan, Part as PlannedPart, WarpPlan as PlannedWarp};
use av2_dsp::{
    inter::SUBPEL_FILTERS,
    tables::inter::{EXT_WARPED_FILTERS, WARPED_FILTERS},
};
use std::sync::{Arc, Mutex, MutexGuard};

/// Mirrors `Part` in shaders/inter.comp.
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

    /// Whether the part moves as a whole by motion vectors that are final, without scaling.
    fn is_simple(part: &PlannedPart, scales: &[[i32; 2]]) -> bool {
        const OTHERS: u32 =
            WARP[0] | WARP[1] | WEDGE | DIFFERENCE | SEARCH | FLOW | BUILD_TIP | STORE;
        let is_scaled = |reference: i8| {
            usize::try_from(reference).is_ok_and(|i| scales.get(i).is_some_and(|&s| s != UNSCALED))
        };
        part.flags & OTHERS == 0 && !part.refs.iter().any(|&reference| is_scaled(reference))
    }
}

/// Mirrors `Warp` in shaders/inter.comp.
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
struct Reference {
    address: [u32; 2],
    scale: [i32; 2],
    distance: i32,
    unused: [i32; 3],
    planes: [[i32; 4]; 3],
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
/// each reference. Another thread can read them.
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

    /// The first `count` ones. The device must be done with the frame.
    pub fn read(&self, count: usize) -> Result<Vec<RefinedMvs>> {
        let mut refined = vec![[[0; 2]; 2]; count];
        if let Some(buffer) = &*self.lock() {
            buffer.read(0, &mut refined)?;
        }
        Ok(refined)
    }
}

/// The input of the shader for a frame, apart from the reference frames.
pub(crate) struct InterInput {
    /// The simple ones come first, see [`Part::is_simple`].
    parts: Vec<Part>,
    simple_count: usize,
    warps: Vec<Warp>,
    /// Whether the refined motion vectors matter for later frames.
    pub stores_mvs: bool,
}

impl InterInput {
    pub fn new(header: &FrameHeader, plan: &InterPlan) -> Self {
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
        let is_simple = |part: &&PlannedPart| Part::is_simple(part, scales);
        let mut parts = Vec::with_capacity(plan.parts.len());
        parts.extend(plan.parts.iter().filter(is_simple).map(Part::new));
        let simple_count = parts.len();
        parts.extend(plan.parts.iter().filter(|part| !is_simple(part)).map(Part::new));
        Self {
            parts,
            simple_count,
            warps: plan.warps.iter().map(warp).collect(),
            stores_mvs: plan.stores_mvs,
        }
    }
}

/// Predicts the inter blocks of a frame.
pub(crate) struct InterPass {
    context: Arc<Context>,
    program: Program,
    tables: Buffer<i32>,
    // Kept between frames, because allocating is slow.
    parts: Option<Buffer<Part>>,
    warps: Option<Buffer<Warp>>,
    references: Buffer<Reference>,
    refined: RefinedMotion,
    part_count: usize,
    simple_count: usize,
    push: [i32; PUSH_WORDS],
}

impl InterPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_shared_memory_size < SHARED_MEMORY {
            return Err(Error::Limit("maxComputeSharedMemorySize"));
        }
        let mut program = Program::new(context, 6, PUSH_WORDS * 4, &[])?;
        for is_simple in [false, true] {
            program.add(shader!("inter"), &[is_simple.into()])?;
        }
        Ok(Self {
            context: context.clone(),
            program,
            tables: Buffer::from_slice(context, &table_data())?,
            parts: None,
            warps: None,
            references: Buffer::new(context, REFS_PER_FRAME, MemoryUse::Upload)?,
            refined: RefinedMotion::default(),
            part_count: 0,
            simple_count: 0,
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
        refs: &[Arc<Picture>],
        layouts: &[PlaneLayout],
    ) -> Result<()> {
        let InterInput { parts, simple_count, warps, stores_mvs } = input;
        self.simple_count = *simple_count;
        self.part_count = parts.len();
        let Some(inter) = &h.inter else { return Ok(()) };
        let mut references = [Reference::default(); REFS_PER_FRAME];
        for (i, (reference, picture)) in references.iter_mut().zip(refs).enumerate() {
            let address = picture.samples.address();
            *reference = Reference {
                address: [address as u32, (address >> 32) as u32],
                scale: inter.scales[i],
                distance: inter.frame_distance[i],
                ..Reference::default()
            };
            for (plane, layout) in reference.planes.iter_mut().zip(&picture.layouts) {
                *plane = layout.words();
            }
        }
        self.references.write(0, &references);

        let context = &self.context;
        let upload = MemoryUse::Upload;
        Buffer::reserve(&mut self.parts, context, parts.len(), upload)?.write(0, parts);
        Buffer::reserve(&mut self.warps, context, warps.len(), upload)?.write(0, warps);
        let blocks = (h.mi_rows as usize / 2) * (h.mi_cols as usize / 2);
        let count = if *stores_mvs { blocks } else { 0 };
        self.refined.reserve(context, count)?;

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

    /// The buffer that describes the reference frames.
    pub fn references(&self) -> vk::Buffer {
        self.references.raw
    }

    /// Records the prediction of the prepared frame into `samples`.
    pub fn record(&self, commands: Commands, samples: vk::Buffer) {
        if self.part_count == 0 {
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
        for (shader, parts) in [(1, 0..self.simple_count), (0, self.simple_count..self.part_count)]
        {
            if !parts.is_empty() {
                self.program.bind(commands, shader);
                self.program.push(commands, 0, &self.push);
                self.program.dispatch_range(commands, parts);
            }
        }
    }

    pub fn refined(&self) -> RefinedMotion {
        self.refined.clone()
    }
}
