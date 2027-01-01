//! Pictures that stay in device memory as long as the encoder needs them, and what passes read
//! from them.
use crate::Result;
use crate::context::{Buffer, Commands, Context, MemoryUse, Point, Submission};
use crate::plan::{BORDER, copy_with_borders, len_with_border};
use ash::vk;
use av2_dsp::plane::Plane;
use std::sync::{Arc, Mutex};

/// A picture on the device, which the first pass that needs it brings there. It always has the same
/// samples.
#[derive(Default)]
pub struct Stored(Mutex<Option<(Buffer<u16>, Point)>>);

/// A picture for a pass
pub(crate) struct Item<'a> {
    pub planes: &'a [Plane],
    /// How many of the planes the pass needs
    pub used: usize,
    pub stored: Option<&'a Stored>,
}

/// The pictures of a pass with their borders, one after the other in a buffer
pub(crate) struct Pictures {
    samples: Option<Buffer<u16>>,
    /// Those that are not stored
    upload: Option<Buffer<u16>>,
    /// For those that will be stored
    new: Option<Buffer<u16>>,
    copies: Submission,
    queue: usize,
}

/// What a pass has to do before it reads the pictures
pub(crate) struct Loaded {
    pub samples: vk::Buffer,
    /// The first sample in the picture, the distance between rows, width and height. There are three
    /// for each picture.
    pub layouts: Vec<[u32; 4]>,
    /// Where the pictures end
    pub end: usize,
    /// Its first commands must come after these.
    pub after: Vec<Point>,
    regions: Vec<(vk::Buffer, vk::BufferCopy)>,
}

fn len_of(planes: &[Plane]) -> usize {
    planes.iter().map(len_with_border).sum()
}

fn region(from: usize, to: usize, len: usize) -> vk::BufferCopy {
    let bytes = |count: usize| (count * size_of::<u16>()) as u64;
    vk::BufferCopy::default().src_offset(bytes(from)).dst_offset(bytes(to)).size(bytes(len))
}

impl Pictures {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let (copies, queue) = match context.copy_queue() {
            Some(queue) => (Submission::for_copies(context)?, queue),
            None => (Submission::new(context)?, Context::URGENT_QUEUE),
        };
        Ok(Self { samples: None, upload: None, new: None, copies, queue })
    }

    /// Makes room for the pictures, and for `more` samples after them.
    pub fn load(&mut self, context: &Arc<Context>, items: &[Item], more: usize) -> Result<Loaded> {
        let end = items.iter().map(|item| len_of(&item.planes[..item.used])).sum();
        let samples =
            Buffer::reserve(&mut self.samples, context, end + more, MemoryUse::Device)?.raw;
        let mut loaded =
            Loaded { samples, layouts: Vec::new(), end, after: vec![], regions: vec![] };
        let (mut next, mut count_new) = (0, 0);
        let mut new = Vec::new();
        for item in items {
            let planes = &item.planes[..item.used];
            let len = len_of(planes);
            match item.stored {
                Some(stored) => {
                    let (buffer, point) = self.store(context, stored, item.planes)?;
                    loaded.regions.push((buffer, region(0, next, len)));
                    loaded.after.push(point);
                }
                None => {
                    // The buffer may still become another one.
                    loaded.regions.push((vk::Buffer::null(), region(count_new, next, len)));
                    count_new += len;
                    new.extend(planes);
                }
            }
            for plane in planes {
                let stride = plane.width + 2 * BORDER;
                let first = next + BORDER * stride + BORDER;
                loaded.layouts.push([first, stride, plane.width, plane.height].map(|v| v as u32));
                next += len_with_border(plane);
            }
            loaded.layouts.resize(loaded.layouts.len().next_multiple_of(3), [0; 4]);
        }
        if count_new > 0 {
            let upload = Buffer::reserve(&mut self.upload, context, count_new, MemoryUse::Upload)?;
            copy_with_borders(&new, upload.slice_mut(count_new));
            for (from, _) in
                loaded.regions.iter_mut().filter(|(from, _)| *from == vk::Buffer::null())
            {
                *from = upload.raw;
            }
        }
        Ok(loaded)
    }

    /// Where a picture is, and when it is there. Other passes that want the same one wait.
    fn store(
        &mut self,
        context: &Arc<Context>,
        stored: &Stored,
        planes: &[Plane],
    ) -> Result<(vk::Buffer, Point)> {
        let mut stored = stored.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, point)) = &*stored {
            return Ok((buffer.raw, *point));
        }
        // The last copy reads from the same buffer.
        self.copies.reset()?;
        let len = len_of(planes);
        let new = Buffer::reserve(&mut self.new, context, len, MemoryUse::Upload)?;
        copy_with_borders(&planes.iter().collect::<Vec<_>>(), new.slice_mut(len));
        let buffer = Buffer::new(context, len, MemoryUse::Device)?;
        let (from, to) = (new.raw, buffer.raw);
        let point = self.copies.submit(self.queue, [], |commands| {
            context.copy_regions(commands, from, to, &[region(0, 0, len)]);
        })?;
        *stored = Some((buffer, point));
        Ok((to, point))
    }
}

impl Loaded {
    pub fn record(&self, context: &Context, commands: Commands) {
        for (from, region) in &self.regions {
            context.copy_regions(commands, *from, self.samples, &[*region]);
        }
    }
}
