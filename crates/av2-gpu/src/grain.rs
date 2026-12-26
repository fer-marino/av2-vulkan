//! Adds film grain to pictures that are shown.
use crate::{
    context::Submission,
    program::{shader, Program},
    Buffer, Context, MemoryUse, Picture, Result,
};
use av2_bitstream::FilmGrain;
use av2_decoder::grain::{block_offsets, sample_range, GrainTables};
use std::sync::Arc;

/// Mirrors the push constants in shaders/grain.comp.
#[derive(Default)]
struct Plane {
    size: [i32; 2],
    shown: [i32; 2],
    offset: i32,
    stride: i32,
    luma_stride: i32,
    last_luma: i32,
    subsampling: [i32; 2],
    bit_depth: i32,
    has_grain: i32,
    templates: i32,
    scales: i32,
    offsets: i32,
    columns: i32,
    block_log2: i32,
    overlap: i32,
    scaling_shift: i32,
    range: [i32; 2],
    mixing: i32,
    mix: [i32; 3],
}

impl Plane {
    const WORDS: usize = 25;

    fn words(&self) -> [i32; Self::WORDS] {
        let [w, h] = self.size;
        let [shown_w, shown_h] = self.shown;
        let [ss_x, ss_y] = self.subsampling;
        let [low, high] = self.range;
        let [chroma, luma, offset] = self.mix;
        [
            w,
            h,
            shown_w,
            shown_h,
            self.offset,
            self.stride,
            self.luma_stride,
            self.last_luma,
            ss_x,
            ss_y,
            self.bit_depth,
            self.has_grain,
            self.templates,
            self.scales,
            self.offsets,
            self.columns,
            self.block_log2,
            self.overlap,
            self.scaling_shift,
            low,
            high,
            self.mixing,
            chroma,
            luma,
            offset,
        ]
    }
}

/// Everything for one picture that the device works on.
struct Slot {
    /// The first field, because dropping it waits for the device.
    submission: Submission,
    program: Program,
    tables: Option<Buffer<i32>>,
    /// The picture without grain, which the device may still read.
    source: Option<Arc<Picture>>,
    /// The last result. Its memory is used again when nobody else has it.
    result: Option<Arc<Picture>>,
}

/// Adds film grain to pictures.
pub struct GrainPass {
    context: Arc<Context>,
    slots: Vec<Slot>,
    next: usize,
}

impl GrainPass {
    /// `pictures` is the number of pictures that the device can work on before
    /// [`GrainPass::start`] waits.
    pub fn new(context: &Arc<Context>, pictures: usize) -> Result<Self> {
        let slot = |_| {
            let shaders = [shader!("grain")];
            Ok(Slot {
                submission: Submission::new(context)?,
                program: Program::new(context, 3, Plane::WORDS * 4, &shaders)?,
                tables: None,
                source: None,
                result: None,
            })
        };
        let slots = (0..pictures.max(1)).map(slot).collect::<Result<_>>()?;
        Ok(Self { context: context.clone(), slots, next: 0 })
    }

    /// Lets the device make a copy of a picture with grain. Commands that are submitted
    /// later see the complete copy.
    pub fn start(&mut self, picture: &Arc<Picture>, grain: &FilmGrain) -> Result<Arc<Picture>> {
        let index = self.next;
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        slot.submission.reset()?;
        slot.source = None;

        let (planes, data) = prepare(picture, grain);
        let context = &self.context;
        let tables = Buffer::reserve(&mut slot.tables, context, data.len(), MemoryUse::Upload)?;
        tables.write(0, &data);

        let old = slot.result.take().and_then(|result| Arc::try_unwrap(result).ok());
        let samples = match old {
            Some(old) if old.layouts == picture.layouts => old.samples,
            _ => {
                let count = picture.layouts.iter().map(|plane| plane.len).sum();
                Buffer::new(context, count, MemoryUse::Device)?
            }
        };
        let program = &slot.program;
        program.set_buffers(&[picture.samples.raw, samples.raw, tables.raw]);
        let after = Some(picture.progress.end()?);
        let ready = slot.submission.submit(context.choose_queue(after), after, |commands| {
            program.bind(commands, 0);
            for plane in &planes {
                program.push(commands, 0, &plane.words());
                let [w, h] = plane.size.map(|size| size as usize);
                program.dispatch(commands, (w.div_ceil(16), h.div_ceil(8)));
            }
        })?;
        let result = Arc::new(picture.with_samples(samples, ready));
        slot.source = Some(picture.clone());
        slot.result = Some(result.clone());
        Ok(result)
    }
}

/// The push constants of each plane and the tables.
fn prepare(picture: &Picture, grain: &FilmGrain) -> (Vec<Plane>, Vec<i32>) {
    let model = &*grain.model;
    let depth = picture.bit_depth;
    let format = picture.chroma_format;
    let tables = GrainTables::new(grain, format, depth);
    let (offsets, columns) = block_offsets(grain, picture.width, picture.height);
    let (low, high) = sample_range(model, depth);

    let mut data: Vec<i32> =
        offsets.iter().map(|&(x, y)| i32::from(x) | i32::from(y) << 8).collect();
    let mut planes = Vec::new();
    for (i, layout) in picture.layouts.iter().enumerate() {
        let chroma = i > 0;
        let (ss_x, ss_y) = if chroma { format.subsampling() } else { (0, 0) };
        let templates = data.len() as i32;
        data.extend(&tables.templates[i]);
        let scales = data.len() as i32;
        data.extend(tables.scales[i]);
        let mix = if chroma { model.mix[i - 1] } else { Default::default() };
        planes.push(Plane {
            size: [layout.width as i32, layout.height as i32],
            shown: [(picture.width + ss_x) >> ss_x, (picture.height + ss_y) >> ss_y]
                .map(|size| size as i32),
            offset: layout.offset as i32,
            stride: layout.stride as i32,
            luma_stride: picture.layouts[0].stride as i32,
            last_luma: picture.width as i32 - 1,
            subsampling: [ss_x as i32, ss_y as i32],
            bit_depth: depth.into(),
            has_grain: model.has_grain(i).into(),
            templates,
            scales,
            offsets: 0,
            columns: columns as i32,
            block_log2: 4 + i32::from(model.large_blocks),
            overlap: model.overlap.into(),
            scaling_shift: model.scaling_shift as i32,
            range: [low, high[usize::from(chroma)]],
            mixing: match (chroma, model.chroma_scaling_from_luma) {
                (false, _) => 0,
                (true, true) => 1,
                (true, false) => 2,
            },
            mix: [mix.chroma, mix.luma, mix.offset << (depth - 8)],
        });
    }
    (planes, data)
}
