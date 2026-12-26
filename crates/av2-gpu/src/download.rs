//! Copies of decoded pictures in host memory.
use crate::{
    context::{barrier, Submission, ANY_ACCESS, HOST_READ},
    program::{shader, Program},
    Buffer, Context, MemoryUse, Picture, PlaneLayout, Result,
};
use av2_bitstream::ChromaFormat;
use std::sync::{Arc, Mutex};

/// Samples per workgroup of shaders/download.comp.
const GROUP_SAMPLES: usize = 1024;

/// Everything for one copy.
struct Slot {
    /// The first field, because dropping it waits for the device.
    submission: Submission,
    program: Program,
    bytes: Option<Buffer<u8>>,
    /// The picture that the device may still read.
    source: Option<Arc<Picture>>,
}

/// Slots that are not in use.
type Pool = Arc<Mutex<Vec<Slot>>>;

/// Copies pictures to host memory while the device and the host do other work.
pub struct Downloader {
    context: Arc<Context>,
    pool: Pool,
}

/// A picture in host memory, or soon there. Its memory is used again when it is dropped.
pub struct HostPicture {
    /// `None` when dropped
    slot: Option<Slot>,
    pool: Pool,
    layouts: Vec<PlaneLayout>,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
}

/// A plane of the coded area of a picture.
#[derive(Clone, Copy, Debug)]
pub struct HostPlane<'a> {
    /// One byte for each sample of up to 8 bits, or else two, the low one first.
    pub data: &'a [u8],
    /// In samples.
    pub width: usize,
    pub height: usize,
    /// Distance between rows, in bytes.
    pub stride: usize,
}

impl Downloader {
    pub fn new(context: &Arc<Context>) -> Self {
        Self { context: context.clone(), pool: Pool::default() }
    }

    /// Starts to copy a picture. This does not wait for the device.
    pub fn start(&self, picture: &Arc<Picture>) -> Result<HostPicture> {
        let context = &self.context;
        let free = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut slot = match free {
            Some(slot) => slot,
            None => Slot {
                submission: Submission::new(context)?,
                program: Program::new(context, 2, 4, &[shader!("download")])?,
                bytes: None,
                source: None,
            },
        };
        slot.submission.reset()?;
        let samples = picture.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let is_packed = picture.bit_depth <= 8;
        let size = if is_packed { samples } else { samples * 2 };
        let bytes = Buffer::reserve(&mut slot.bytes, context, size, MemoryUse::Readback)?.raw;
        let program = &slot.program;
        program.set_buffers(&[picture.samples.raw, bytes]);
        let after = Some(picture.progress.end()?);
        slot.submission.submit(context.choose_queue(after), after, |commands| {
            if is_packed {
                program.bind(commands, 0);
                program.dispatch_range(commands, 0..samples.div_ceil(GROUP_SAMPLES));
            } else {
                context.copy_buffer(commands, picture.samples.raw, bytes, size as u64);
            }
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        slot.source = Some(picture.clone());
        Ok(HostPicture {
            slot: Some(slot),
            pool: self.pool.clone(),
            layouts: picture.layouts.clone(),
            width: picture.width,
            height: picture.height,
            bit_depth: picture.bit_depth,
            chroma_format: picture.chroma_format,
        })
    }
}

impl HostPicture {
    /// The planes. Waits until the copy is complete.
    pub fn planes(&self) -> Result<Vec<HostPlane<'_>>> {
        let slot = self.slot.as_ref().expect("only drop() removes it");
        slot.submission.wait()?;
        let bytes = if self.bit_depth <= 8 { 1 } else { 2 };
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len) * bytes;
        let all = slot.bytes.as_ref().map_or(Ok(&[][..]), |buffer| buffer.slice(count))?;
        let plane = |layout: &PlaneLayout| {
            let &PlaneLayout { width, height, stride, offset, len } = layout;
            let data = &all[offset * bytes..(offset + len) * bytes];
            HostPlane { data, width, height, stride: stride * bytes }
        };
        Ok(self.layouts.iter().map(plane).collect())
    }
}

impl Drop for HostPicture {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            // Usually complete by now. The decoder needs the picture's memory.
            if slot.submission.wait().is_ok() {
                slot.source = None;
                self.pool.lock().unwrap_or_else(|e| e.into_inner()).push(slot);
            }
        }
    }
}
