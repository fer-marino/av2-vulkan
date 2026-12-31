//! Averages a picture with the same content in the pictures around it, as far as these differ only by
//! noise.
use crate::{
    Buffer, Context, MemoryUse, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
    plan::pack,
    program::{Program, shader},
    stored::{Item, Pictures, Stored},
};
use av2_dsp::plane::Plane;
use std::sync::Arc;

/// The noise of each plane, that of the luma of each other picture, and the counts of a plane: as in
/// shaders/denoise.comp
const NOISE: usize = 4;
const MOST_OTHERS: usize = 16;
const COUNTS: usize = NOISE + MOST_OTHERS + 3 * 1024;

/// The size of the workgroups
const GROUP: usize = 8;

pub struct DenoiseInput<'a> {
    /// Its planes have multiples of 16 samples, and chroma half as many each way.
    pub source: &'a [Plane; 3],
    /// The nearest two come first. Their differences tell how much noise there is.
    pub others: &'a [&'a [Plane; 3]],
    /// Where the device keeps the source and the others. It can have fewer.
    pub stored: &'a [Option<&'a Stored>],
    /// For each of the others and each block of 16x16 samples, in units of 1/8 sample
    pub vectors: &'a [Vec<[i32; 2]>],
    pub bit_depth: u32,
}

pub struct DenoisePass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    pictures: Pictures,
    layouts: Staged<[u32; 4]>,
    vectors: Staged<i32>,
    counts: Staged<u32>,
    moved: Option<Buffer<f32>>,
    sums: Option<Buffer<[f32; 2]>>,
    results: Staged<u16>,
    submission: Submission,
}

impl DenoisePass {
    fn program(context: &Arc<Context>, depth: u32) -> Result<Program> {
        let steps: [[u32; 2]; 5] = std::array::from_fn(|step| [step as u32, depth]);
        let shaders = steps.each_ref().map(|step| (shader!("denoise"), &step[..]));
        Program::new(context, 7, 8, &shaders)
    }

    /// Compiles the shaders for a bit depth, which otherwise the first picture does.
    pub fn load(context: &Arc<Context>, depth: u32) -> Result<()> {
        Self::program(context, depth).map(drop)
    }

    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            program: None,
            pictures: Pictures::new(context)?,
            layouts: Staged::default(),
            vectors: Staged::default(),
            counts: Staged::default(),
            moved: None,
            sums: None,
            results: Staged::default(),
            submission: Submission::new(context)?,
        })
    }

    pub fn run(&mut self, input: &DenoiseInput) -> Result<[Plane; 3]> {
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            self.program = Some((depth, Self::program(&context, depth)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let mut items = Vec::new();
        for (i, planes) in [input.source].iter().chain(input.others).enumerate() {
            let stored = input.stored.get(i).copied().flatten();
            items.push(Item { planes: *planes, used: 3, stored });
        }
        let vectors: Vec<i32> = input.vectors.iter().flatten().map(|&mv| pack(mv)).collect();
        let sizes = input.source.each_ref().map(|plane| (plane.width, plane.height));
        let count: usize = sizes.iter().map(|(width, height)| width * height).sum();
        assert_eq!(input.vectors.len(), input.others.len());
        assert!(input.others.len() <= MOST_OTHERS);
        assert_eq!(vectors.len() * 256, sizes[0].0 * sizes[0].1 * input.others.len());

        let loaded = self.pictures.load(&context, &items, 0)?;
        let layouts = self.layouts.upload(&context, &loaded.layouts)?;
        let vectors = self.vectors.upload(&context, &vectors)?;
        let mut counts = [0; COUNTS];
        counts[..NOISE].fill(f32::MAX.to_bits());
        let counts = self.counts.upload(&context, &counts)?;
        let moved = Buffer::reserve(&mut self.moved, &context, count, MemoryUse::Device)?;
        let sums = Buffer::reserve(&mut self.sums, &context, count, MemoryUse::Device)?;
        let results = self.results.reserve(&context, count, MemoryUse::Readback)?;
        program.set_buffers(&[
            loaded.samples,
            layouts.device,
            vectors.device,
            moved.raw,
            sums.raw,
            counts.device,
            results.device,
        ]);

        let names = std::cell::RefCell::new(Vec::<String>::new());
        self.submission.reset()?;
        self.submission.submit(0, loaded.after.iter().copied(), |commands: Commands| {
            let mark = |name: &str| {
                context.write_timestamp(commands, 16 + names.borrow().len() as u32);
                names.borrow_mut().push(name.into());
            };
            mark("begin");
            loaded.record(&context, commands);
            layouts.to_device(&context, commands);
            vectors.to_device(&context, commands);
            counts.to_device(&context, commands);
            mark("load");
            // A step for the first `planes`. An invocation does `size` samples.
            let run = |step: usize, other: usize, planes: usize, size: (usize, usize)| {
                program.bind(commands, step);
                for (plane, (width, height)) in sizes.iter().enumerate().take(planes) {
                    program.push(commands, 0, &[plane as i32, other as i32]);
                    let groups = (
                        width.div_ceil(GROUP * size.0).min(*width),
                        height.div_ceil(GROUP * size.1).min(*height),
                    );
                    program.dispatch(commands, groups);
                }
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                mark(&format!("d{step}"));
            };
            let move_blocks = |other: usize| run(0, other, 3, (4, 4));
            let find_noise = |other: usize| {
                // The nearest two tell how much noise all planes have.
                let planes = if other < 2 { 3 } else { 1 };
                run(1, other, planes, (7, 1));
                run(2, other, planes, (usize::MAX / GROUP, usize::MAX / GROUP));
            };
            if input.others.len() > 1 {
                move_blocks(1);
                find_noise(1);
            }
            for other in 0..input.others.len() {
                move_blocks(other);
                if other != 1 {
                    find_noise(other);
                }
                run(3, other, 3, (4, 4));
            }
            run(4, 0, 3, (2, 1));
            results.to_host(&context, commands);
        })?;
        self.submission.wait()?;
        self.submission.print_marks("denoise", &names.borrow())?;

        let mut values = results.host.slice(count)?;
        Ok(input.source.each_ref().map(|source| {
            let mut plane = Plane::new(source.width, source.height);
            let (width, height) = (plane.width, plane.height);
            let (samples, rest) = values.split_at(width * height);
            values = rest;
            let stride = plane.stride;
            for (row, samples) in plane.data.chunks_mut(stride).zip(samples.chunks(width)) {
                row[..width].copy_from_slice(samples);
            }
            plane
        }))
    }
}
