//! Tries parameters of the in-loop filters. The samples stay on the device.
use super::*;

/// Tries parameters of the in-loop filters for a frame of an encoder.
pub struct FilterTrials {
    filters: FilterPass,
    errors: [Program; 3],
    /// The frame without filters
    input: Option<Buffer<u16>>,
    /// The picture that the frame should look like
    source: Option<Buffer<u16>>,
    /// What [`FilterInput::side`] is for each header of a submission
    sides: Option<Buffer<i32>>,
    /// The same for [`FilterInput::frame`]
    infos: Option<Buffer<FrameInfo>>,
    sums: Option<Buffer<u32>>,
    counts: ListCounts,
    /// Width and height of the part of each plane whose errors count
    visible: Vec<[usize; 2]>,
    /// Whether shaders made the words of the units of this frame
    has_units: bool,
}

/// The side of the squares that shaders/squared_errors.comp adds up
const SQUARE: usize = 32;

impl FilterTrials {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let program = || Program::new(context, 3, 20, &[(shader!("squared_errors"), &[])]);
        Ok(Self {
            filters: FilterPass::new(context)?,
            errors: [program()?, program()?, program()?],
            input: None,
            source: None,
            sides: None,
            infos: None,
            sums: None,
            counts: ListCounts::default(),
            visible: Vec::new(),
            has_units: false,
        })
    }

    /// Starts with a frame of up to 10 bits. `planes` are its samples without filters. `source`
    /// has the same size. Only errors within `visible` count, which is a width and height of luma.
    pub fn start(
        &mut self,
        frame: &CodedFrame,
        planes: &[Plane],
        source: &[Plane],
        visible: [usize; 2],
    ) -> Result<()> {
        assert!(frame.sequence.bit_depth <= 10);
        let layouts = PlaneLayout::of(planes);
        assert!(planes.iter().zip(source).all(|(a, b)| (a.width, a.height) == (b.width, b.height)));
        self.filters.reserve(frame, &layouts, MemoryUse::Device)?;
        let input = FilterInput::new(frame, &layouts);
        self.filters.prepare(frame, &input)?;
        (self.counts, self.has_units) = (input.counts, false);
        self.visible = (planes.iter())
            .map(|plane| {
                let all = [(planes[0].width, plane.width), (planes[0].height, plane.height)];
                [0, 1].map(|i| (visible[i] * all[i].1).div_ceil(all[i].0).min(all[i].1))
            })
            .collect();
        let context = &self.filters.context;
        let count = self.filters.sample_count();
        for (slot, planes) in [(&mut self.input, planes), (&mut self.source, source)] {
            let buffer = Buffer::reserve(slot, context, count, MemoryUse::Upload)?;
            for (plane, layout) in planes.iter().zip(&layouts) {
                buffer.write(layout.offset, &plane.data);
            }
        }
        Ok(())
    }

    /// The squared errors of each plane of the frame of [`FilterTrials::start`] after the stage
    /// `last`, for each of `headers`. `first` is a header whose filters up to deblocking come
    /// before that. Without one, each header starts with the frame without filters, or, if the
    /// headers have no deblocking, with what the last call used.
    pub fn errors(
        &mut self,
        frame: &CodedFrame,
        first: Option<&FrameHeader>,
        headers: &[FrameHeader],
        last: Stage,
    ) -> Result<Vec<[u64; 3]>> {
        let layouts = self.filters.layouts.clone();
        let squares =
            |[width, height]: [usize; 2]| (width.div_ceil(SQUARE), height.div_ceil(SQUARE));
        let counts: Vec<_> = self.visible.iter().map(|&v| squares(v).0 * squares(v).1).collect();
        let per_header: usize = counts.iter().sum();
        let context = self.filters.context.clone();
        let len = per_header * headers.len();
        let sums = Buffer::reserve(&mut self.sums, &context, len, MemoryUse::Readback)?.raw;
        let source = self.source.as_ref().expect("start() comes first").raw;
        for (program, samples) in self.errors.iter().zip(self.filters.raw_samples) {
            program.set_buffers(&[samples, source, sums]);
        }

        let record = |this: &Self, commands: Commands, i: usize| {
            let program = &this.errors[result_index(&headers[i], last)];
            barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            program.bind(commands, 0);
            let mut at = i * per_header;
            for ((plane, &visible), count) in layouts.iter().zip(&this.visible).zip(&counts) {
                let [width, height] = visible;
                let words = [width, height, plane.stride, plane.offset, at];
                program.push(commands, 0, &words.map(|v| v as i32));
                program.dispatch(commands, squares(visible));
                at += count;
            }
        };
        self.run(frame, first, headers, last, record, |commands| {
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        let sums = self.sums.as_ref().expect("reserved above").slice(len)?;
        let of_header = |sums: &[u32]| {
            let mut rest = sums;
            let mut errors = [0; 3];
            for (error, &count) in errors.iter_mut().zip(&counts) {
                let (plane, others) = rest.split_at(count);
                *error = plane.iter().map(|&sum| u64::from(sum)).sum();
                rest = others;
            }
            errors
        };
        Ok(sums.chunks(per_header).map(of_header).collect())
    }

    /// Writes the frame after the filters of `header` up to the stage `last` to `planes`.
    pub fn finish(
        &mut self,
        frame: &CodedFrame,
        header: &FrameHeader,
        planes: &mut [Plane],
        last: Stage,
    ) -> Result<()> {
        let context = self.filters.context.clone();
        let count = self.filters.sample_count();
        let result = &mut self.filters.result;
        let result = Buffer::reserve(result, &context, count, MemoryUse::Readback)?.raw;
        let samples = self.filters.raw_samples[result_index(header, last)];
        let headers = std::slice::from_ref(header);
        self.run(
            frame,
            None,
            headers,
            last,
            |_, _, _| (),
            |commands| {
                context.copy_buffer(commands, samples, result, count as u64 * 2);
                barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            },
        )?;
        let result = self.filters.result.as_ref().expect("reserved above");
        for (plane, layout) in planes.iter_mut().zip(&self.filters.layouts) {
            result.read(layout.offset, &mut plane.data)?;
        }
        Ok(())
    }

    /// Filters the frame for each header. `each` records what follows a header, and `end` what
    /// follows all.
    fn run(
        &mut self,
        frame: &CodedFrame,
        first: Option<&FrameHeader>,
        headers: &[FrameHeader],
        last: Stage,
        each: impl Fn(&Self, Commands, usize),
        end: impl FnOnce(Commands),
    ) -> Result<()> {
        let context = self.filters.context.clone();
        let mut frame = frame.clone();
        let mut inputs = Vec::new();
        for header in first.into_iter().chain(headers) {
            frame.header = Arc::new(header.clone());
            let layouts = &self.filters.layouts;
            inputs.push(FilterInput::with_lists(&frame, layouts, Some(self.counts)));
        }
        // The headers differ in these and in the side information.
        let infos = inputs.iter().map(|input| input.frame).collect::<Vec<_>>();
        let frames = Buffer::reserve(&mut self.infos, &context, infos.len(), MemoryUse::Upload)?;
        frames.write(0, &infos);
        let (frames, info) = (frames.raw, self.filters.frame.raw);
        let len = inputs.iter().map(|input| input.side.len()).max().unwrap_or(0);
        let sides =
            Buffer::reserve(&mut self.sides, &context, len * inputs.len(), MemoryUse::Upload)?;
        for (i, input) in inputs.iter().enumerate() {
            sides.write(i * len, &input.side);
        }
        let sides = sides.raw;
        // `prepare` made a buffer for one header, which may lack the strengths of CDEF.
        let old = self.filters.side.as_ref().map(|side| side.raw);
        let side = Buffer::reserve(&mut self.filters.side, &context, len, MemoryUse::Upload)?.raw;
        if old != Some(side) {
            self.filters.set_buffers();
        }

        let this = &*self;
        let (filters, bands) = (&this.filters, Bands::whole(&frame));
        let input = this.input.as_ref().expect("start() comes first").raw;
        let size = filters.sample_count() as u64 * 2;
        let select = |commands: Commands, i: usize, words: usize| {
            let region = vk::BufferCopy::default().src_offset((i * len) as u64 * 4);
            context.copy_regions(commands, sides, side, &[region.size(words as u64 * 4)]);
            let size = size_of::<FrameInfo>() as u64;
            let region = vk::BufferCopy::default().src_offset(i as u64 * size).size(size);
            context.copy_regions(commands, frames, info, &[region]);
        };
        context.run::<0>(None, |commands| {
            if !this.has_units {
                filters.record_units(commands);
            }
            if let Some(header) = first {
                select(commands, 0, inputs[0].side.len());
                context.copy_buffer(commands, input, filters.input(), size);
                filters.record_stages(commands, header, Stage::Deblocking, (bands, 0), None);
            }
            for (i, header) in headers.iter().enumerate() {
                let at = i + usize::from(first.is_some());
                select(commands, at, inputs[at].side.len());
                if header.deblock.contains(&true) {
                    context.copy_buffer(commands, input, filters.input(), size);
                }
                filters.record_stages(commands, header, last, (bands, 0), None);
                each(this, commands, i);
            }
            end(commands);
        })?;
        self.has_units = true;
        Ok(())
    }
}
