//! Averages a picture with the same content in the pictures around it, as far as these differ only by
//! noise.
use crate::{
    Buffer, Context, MemoryUse, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
    plan::{BORDER, pack, with_borders},
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::sync::Arc;

/// The values before the counts, and the counts of a plane: as in shaders/denoise.comp
const COUNTS: usize = 4 + 3 * 1024;

/// The size of the workgroups
const GROUP: usize = 8;

pub struct DenoiseInput<'a> {
    /// Its planes have multiples of 16 samples, and chroma half as many each way.
    pub source: &'a [Plane; 3],
    /// The nearest one comes first. Its differences tell how much noise there is.
    pub others: &'a [&'a [Plane; 3]],
    /// For each of the others and each block of 16x16 samples, in units of 1/8 sample
    pub vectors: &'a [Vec<[i32; 2]>],
    pub bit_depth: u32,
}

pub struct DenoisePass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    samples: Staged<u16>,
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
            samples: Staged::default(),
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

        let planes: Vec<&Plane> =
            [input.source].iter().chain(input.others).flat_map(|picture| *picture).collect();
        let copies = with_borders(&planes);
        let mut offset = 0;
        let layout = |(plane, copy): (&&Plane, &Vec<u16>)| {
            let stride = plane.width + 2 * BORDER;
            let first = offset + BORDER * stride + BORDER;
            offset += copy.len();
            [first, stride, plane.width, plane.height].map(|v| v as u32)
        };
        let layouts: Vec<[u32; 4]> = planes.iter().zip(&copies).map(layout).collect();
        let vectors: Vec<i32> = input.vectors.iter().flatten().map(|&mv| pack(mv)).collect();
        let sizes = input.source.each_ref().map(|plane| (plane.width, plane.height));
        let count: usize = sizes.iter().map(|(width, height)| width * height).sum();
        assert_eq!(input.vectors.len(), input.others.len());
        assert_eq!(vectors.len() * 256, sizes[0].0 * sizes[0].1 * input.others.len());

        let samples = self.samples.reserve(&context, offset, MemoryUse::Upload)?;
        let mut from = 0;
        for copy in &copies {
            samples.host.write(from, copy);
            from += copy.len();
        }
        let layouts = self.layouts.upload(&context, &layouts)?;
        let vectors = self.vectors.upload(&context, &vectors)?;
        let counts = self.counts.upload(&context, &[0; COUNTS])?;
        let moved = Buffer::reserve(&mut self.moved, &context, count, MemoryUse::Device)?;
        let sums = Buffer::reserve(&mut self.sums, &context, count, MemoryUse::Device)?;
        let results = self.results.reserve(&context, count, MemoryUse::Readback)?;
        program.set_buffers(&[
            samples.device,
            layouts.device,
            vectors.device,
            moved.raw,
            sums.raw,
            counts.device,
            results.device,
        ]);

        self.submission.reset()?;
        self.submission.submit(0, [], |commands: Commands| {
            samples.to_device(&context, commands);
            layouts.to_device(&context, commands);
            vectors.to_device(&context, commands);
            counts.to_device(&context, commands);
            // A step for all planes. An invocation does `size` samples.
            let run = |step: usize, other: usize, size: (usize, usize)| {
                program.bind(commands, step);
                for (plane, (width, height)) in sizes.iter().enumerate() {
                    program.push(commands, 0, &[plane as i32, other as i32]);
                    let groups = (
                        width.div_ceil(GROUP * size.0).min(*width),
                        height.div_ceil(GROUP * size.1).min(*height),
                    );
                    program.dispatch(commands, groups);
                }
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
            };
            for other in 0..input.others.len() {
                run(0, other, (4, 4));
                if other == 0 {
                    run(1, other, (7, 1));
                    run(2, other, (usize::MAX / GROUP, usize::MAX / GROUP));
                }
                run(3, other, (1, 1));
            }
            run(4, 0, (2, 1));
            results.to_host(&context, commands);
        })?;
        self.submission.wait()?;

        let mut values = results.host.slice(count)?;
        Ok(input.source.each_ref().map(|source| {
            let mut plane = source.clone();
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
