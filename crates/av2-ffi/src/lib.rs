//! A C API for the av2-vulkan decoder, modeled on the dav1d API.
//!
//! The caller feeds a length-delimited AV2 stream (OBUs with leb128 size
//! prefixes) to [`av2_send_data`] in chunks of any size and takes decoded
//! pictures from [`av2_get_picture`], in output order. Sending `NULL` (or
//! zero bytes) flushes the decoder, as at the end of a stream.
//!
//! Pictures borrow the decoder's memory: [`av2_picture_unref`] releases them.
//! All functions must be called from the same thread; the decoder is not
//! thread-safe.
//!
//! The C declarations are in `include/av2.h`.
//!
//! # Example
//!
//! ```c
//! Av2Decoder *dec;
//! Av2Settings settings = { .use_gpu = 1, .gpu_name = NULL };
//! if (av2_decoder_open(&dec, &settings) == 0) {
//!     av2_send_data(dec, stream_bytes, stream_len);
//!     av2_send_data(dec, NULL, 0);  // flush
//!     Av2Picture pic;
//!     while (av2_get_picture(dec, &pic) == AV2_OK) {
//!         // use pic.data[0..2], pic.stride, pic.width, ...
//!         av2_picture_unref(&pic);
//!     }
//!     av2_decoder_close(dec);
//! }
//! ```

use av2_bitstream::{ChromaFormat, Error as StreamError, Obu, VisibleArea, leb128};

mod encoder;
#[cfg(feature = "gpu")]
use av2_bitstream::{ColorInfo, TimingInfo};
use av2_decoder::{Decoder as CpuDecoder, Frame, PacketMeta};
pub use encoder::*;
use std::{
    any::Any,
    collections::VecDeque,
    ffi::{CStr, CString, c_char, c_int, c_void},
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::Arc,
};

#[cfg(feature = "gpu")]
use av2_gpu::{BlockCache, Context, Decoder as GpuDecoder, Downloader, HostPicture};

/// Only for the memory of this library. Closing a decoder or encoder empties it.
#[cfg(feature = "gpu")]
#[global_allocator]
static ALLOCATOR: BlockCache = BlockCache::with_limit(DECODER_CACHE);

/// How much unused memory the library keeps. More makes only the encoder faster.
#[cfg(feature = "gpu")]
const DECODER_CACHE: usize = 64 << 20;
#[cfg(feature = "encoder")]
const ENCODER_CACHE: usize = 1 << 30;

/// Pixel layouts, with the values dav1d uses for the same layouts.
pub const AV2_PIXEL_LAYOUT_I400: c_int = 1;
pub const AV2_PIXEL_LAYOUT_I420: c_int = 2;
pub const AV2_PIXEL_LAYOUT_I422: c_int = 3;
pub const AV2_PIXEL_LAYOUT_I444: c_int = 4;

/// Return code of [`av2_get_picture`]: a picture is ready.
pub const AV2_OK: c_int = 0;
/// Return code of [`av2_get_picture`]: no picture ready, send more data.
pub const AV2_EAGAIN: c_int = 1;
/// Return code of every function: an error, see [`av2_last_error`].
pub const AV2_ERROR: c_int = -1;

/// Sentinel timestamp value meaning "no timestamp provided".
pub const AV2_NOPTS_VALUE: i64 = PacketMeta::NOPTS;

/// A decoded picture. When `sample_bytes` is `2` (default), samples are 16-bit,
/// one per array element of `data`, even for 8-bit streams (the value then fits
/// in a byte), and `stride[p]` is in 16-bit units (`bytes = 2 * stride`). When
/// `sample_bytes` is `1` (requested via `Av2Settings::pack_8bit` for 8-bit
/// streams), samples are packed as bytes and `stride[p]` is in bytes. `data[p]`
/// points into read-only memory owned by the decoder until [`av2_picture_unref`];
/// callers must not modify it because reference frames may be shared.
#[repr(C)]
pub struct Av2Picture {
    /// Read-only plane data. NULL for the chroma planes of a monochrome picture.
    pub data: [*mut c_void; 3],
    /// Row stride of each plane, in units of `sample_bytes`.
    pub stride: [isize; 3],
    /// Visible size in luma samples.
    pub width: c_int,
    pub height: c_int,
    /// Coded size of the luma plane; the planes are this large.
    pub coded_width: c_int,
    pub coded_height: c_int,
    /// Bits per sample: 8, 10, or 12.
    pub bpc: c_int,
    /// One of `AV2_PIXEL_LAYOUT_*`.
    pub layout: c_int,
    /// Frame order hint (sign-extended from `i32`).
    pub order_hint: u64,
    /// Owned by the library.
    pub internal: *mut c_void,
    /// Presentation timestamp, or [`AV2_NOPTS_VALUE`].
    pub pts: i64,
    /// Opaque pointer passed to [`av2_send_data_with_pts`].
    pub user_data: *mut c_void,
    /// CICP color primaries (`2` = unspecified).
    pub color_primaries: u8,
    /// CICP transfer characteristics (`2` = unspecified).
    pub transfer_characteristics: u8,
    /// CICP matrix coefficients (`2` = unspecified).
    pub matrix_coefficients: u8,
    /// `1` for full range, `0` for limited/video range.
    pub full_range: u8,
    /// Sample aspect ratio numerator (`0` = unspecified).
    pub sar_num: u32,
    /// Sample aspect ratio denominator (`0` = unspecified).
    pub sar_den: u32,
    /// Timing clock rate (`0` = unspecified).
    pub time_scale: u32,
    /// Display tick units per frame (`0` = unspecified).
    pub tick_units: u32,
    /// Bytes per sample in `data[]`: `1` (packed 8-bit) or `2`.
    pub sample_bytes: c_int,
}

/// Settings for [`av2_decoder_open`]. Pass NULL or initialize with [`av2_default_settings`].
#[repr(C)]
pub struct Av2Settings {
    /// 0: decode on the CPU. 1 (default): on the GPU when a Vulkan 1.3 device is
    /// available, else on the CPU. 2: GPU only, fail when there is no device.
    pub use_gpu: c_int,
    /// Only use a GPU whose name contains this string. NULL accepts any device
    /// (equivalent to the `AV2_GPU` environment variable).
    pub gpu_name: *const c_char,
    /// Maximum allowed luma pixels per frame; `0` uses the default limit.
    pub max_frame_pixels: u64,
    /// `0` (default): 16-bit samples for all bit depths. Non-zero: pack 8-bit
    /// pictures to 1 byte/sample (`sample_bytes == 1`).
    pub pack_8bit: c_int,
}

struct PackedCpuPic {
    planes: Vec<Vec<u8>>,
    strides: [usize; 3],
    area: VisibleArea,
    coded_width: usize,
    coded_height: usize,
    bit_depth: u8,
    chroma_format: ChromaFormat,
    order_hint: i32,
    color: av2_bitstream::ColorInfo,
    timing: Option<av2_bitstream::TimingInfo>,
    sar: Option<(u32, u32)>,
}

impl PackedCpuPic {
    fn from_frame(frame: &Frame) -> Self {
        let mut planes = Vec::with_capacity(frame.planes.len());
        let mut strides = [0usize; 3];
        for (i, plane) in frame.planes.iter().enumerate() {
            let mut packed = Vec::with_capacity(plane.height * plane.width);
            for y in 0..plane.height {
                let row = plane.row(y);
                packed.extend(row.iter().map(|&s| s as u8));
            }
            strides[i] = plane.width;
            planes.push(packed);
        }
        let luma = frame.planes.first();
        Self {
            planes,
            strides,
            area: frame.visible(),
            coded_width: luma.map_or(0, |p| p.width),
            coded_height: luma.map_or(0, |p| p.height),
            bit_depth: frame.bit_depth,
            chroma_format: frame.chroma_format,
            order_hint: frame.order_hint,
            color: frame.color,
            timing: frame.timing,
            sar: frame.sar,
        }
    }
}

enum DecodedPic {
    Cpu(Arc<Frame>),
    CpuPacked(Box<PackedCpuPic>),
    #[cfg(feature = "gpu")]
    Gpu {
        copy: Box<HostPicture>,
        order_hint: i32,
        color: ColorInfo,
        timing: Option<TimingInfo>,
        sar: Option<(u32, u32)>,
    },
}

/// The decoder. Opaque to C callers.
pub struct Av2Decoder {
    /// Stream bytes that do not yet form a whole OBU.
    pending: Vec<u8>,
    /// End offsets within `pending` paired with their packet metadata.
    marks: VecDeque<(usize, PacketMeta)>,
    /// Pictures that can be shown now, in output order.
    ready: VecDeque<(DecodedPic, PacketMeta)>,
    backend: Backend,
    error: Option<CString>,
    /// The decoder is not thread-safe.
    _single_thread: PhantomData<*const ()>,
}

enum Backend {
    Cpu {
        decoder: Box<CpuDecoder>,
        max_frame_pixels: u64,
        pack_8bit: bool,
    },
    #[cfg(feature = "gpu")]
    Gpu {
        context: Arc<Context>,
        downloader: Downloader,
        decoder: Option<Box<GpuDecoder>>,
        max_frame_pixels: u64,
        pack_8bit: bool,
    },
}

impl Backend {
    fn decode(
        &mut self,
        obu: &Obu,
        meta: PacketMeta,
        ready: &mut VecDeque<(DecodedPic, PacketMeta)>,
    ) -> Result<(), String> {
        match self {
            Backend::Cpu { decoder, pack_8bit, .. } => {
                for (frame, out_meta) in
                    decoder.decode_with_meta(obu, meta).map_err(|e| e.to_string())?
                {
                    let pic = if *pack_8bit && frame.bit_depth <= 8 {
                        DecodedPic::CpuPacked(Box::new(PackedCpuPic::from_frame(&frame)))
                    } else {
                        DecodedPic::Cpu(frame)
                    };
                    ready.push_back((pic, out_meta));
                }
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu { context, downloader, decoder: slot, max_frame_pixels, pack_8bit } => {
                let decoder = match slot {
                    Some(decoder) => decoder,
                    None => {
                        let new = GpuDecoder::with_max_frame_pixels(context, *max_frame_pixels)
                            .map_err(|e| e.to_string())?;
                        slot.insert(Box::new(new))
                    }
                };
                for (picture, out_meta) in
                    decoder.decode_with_meta(obu, meta).map_err(|e| e.to_string())?
                {
                    let copy = if *pack_8bit {
                        downloader.start(&picture)
                    } else {
                        downloader.start_u16(&picture)
                    }
                    .map_err(|e| e.to_string())?;
                    ready.push_back((
                        DecodedPic::Gpu {
                            copy: Box::new(copy),
                            order_hint: picture.order_hint,
                            color: picture.color,
                            timing: picture.timing,
                            sar: picture.sar,
                        },
                        out_meta,
                    ));
                }
            }
        }
        Ok(())
    }

    fn flush(&mut self, ready: &mut VecDeque<(DecodedPic, PacketMeta)>) -> Result<(), String> {
        match self {
            Backend::Cpu { decoder, pack_8bit, .. } => {
                for (frame, out_meta) in decoder.finish_with_meta().map_err(|e| e.to_string())? {
                    let pic = if *pack_8bit && frame.bit_depth <= 8 {
                        DecodedPic::CpuPacked(Box::new(PackedCpuPic::from_frame(&frame)))
                    } else {
                        DecodedPic::Cpu(frame)
                    };
                    ready.push_back((pic, out_meta));
                }
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu { downloader, decoder: slot, pack_8bit, .. } => {
                if let Some(decoder) = slot.take() {
                    for (picture, out_meta) in
                        decoder.finish_with_meta().map_err(|e| e.to_string())?
                    {
                        let copy = if *pack_8bit {
                            downloader.start(&picture)
                        } else {
                            downloader.start_u16(&picture)
                        }
                        .map_err(|e| e.to_string())?;
                        ready.push_back((
                            DecodedPic::Gpu {
                                copy: Box::new(copy),
                                order_hint: picture.order_hint,
                                color: picture.color,
                                timing: picture.timing,
                                sar: picture.sar,
                            },
                            out_meta,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        match self {
            Backend::Cpu { decoder, max_frame_pixels, .. } => {
                let mut fresh = Box::<CpuDecoder>::default();
                fresh.set_max_frame_pixels(*max_frame_pixels);
                *decoder = fresh;
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu { decoder: slot, .. } => {
                *slot = None;
            }
        }
    }
}

fn open_backend(
    use_gpu: c_int,
    _gpu_name: Option<String>,
    max_frame_pixels: u64,
    pack_8bit: bool,
) -> Result<Backend, String> {
    match use_gpu {
        0 => {
            let mut cpu = Box::<CpuDecoder>::default();
            cpu.set_max_frame_pixels(max_frame_pixels);
            return Ok(Backend::Cpu { decoder: cpu, max_frame_pixels, pack_8bit });
        }
        1 | 2 => {}
        _ => return Err("invalid use_gpu setting".into()),
    }
    #[cfg(feature = "gpu")]
    {
        match Context::with_device_filter(_gpu_name) {
            Ok(context) => match GpuDecoder::with_max_frame_pixels(&context, max_frame_pixels) {
                Ok(decoder) => {
                    let downloader = Downloader::new(&context);
                    return Ok(Backend::Gpu {
                        context,
                        downloader,
                        decoder: Some(Box::new(decoder)),
                        max_frame_pixels,
                        pack_8bit,
                    });
                }
                Err(e) if use_gpu == 2 => return Err(e.to_string()),
                Err(_) => {}
            },
            Err(e) if use_gpu == 2 => return Err(e.to_string()),
            Err(_) => {}
        }
    }
    #[cfg(not(feature = "gpu"))]
    if use_gpu == 2 {
        return Err("GPU support is not enabled".into());
    }
    let mut cpu = Box::<CpuDecoder>::default();
    cpu.set_max_frame_pixels(max_frame_pixels);
    Ok(Backend::Cpu { decoder: cpu, max_frame_pixels, pack_8bit })
}

fn set_error(decoder: &mut Av2Decoder, message: String) {
    let sanitized = message.replace('\0', " ");
    decoder.error = Some(CString::new(sanitized).expect("interior NULs were replaced"));
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "internal panic".to_string()
    }
}

/// Initializes `*settings` to default values.
///
/// # Safety
/// If not NULL, `settings` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_default_settings(settings: *mut Av2Settings) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !settings.is_null() {
            unsafe {
                settings.write(Av2Settings {
                    use_gpu: 1,
                    gpu_name: ptr::null(),
                    max_frame_pixels: 0,
                    pack_8bit: 0,
                });
            }
        }
    }));
}

/// Opens a decoder. `settings` may be NULL for the defaults. Returns [`AV2_OK`]
/// and stores the decoder in `*out`, or [`AV2_ERROR`].
///
/// # Safety
/// `out` must be valid for writes and `settings`, if not NULL, must point to a
/// valid `Av2Settings` whose `gpu_name` is a valid C string or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_decoder_open(
    out: *mut *mut Av2Decoder,
    settings: *const Av2Settings,
) -> c_int {
    if out.is_null() {
        return AV2_ERROR;
    }
    unsafe { *out = ptr::null_mut() };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let (use_gpu, gpu_name, max_frame_pixels, pack_8bit) = if settings.is_null() {
            (1, None, 0, false)
        } else {
            let settings = unsafe { &*settings };
            let name = if settings.gpu_name.is_null() {
                None
            } else {
                Some(unsafe { CStr::from_ptr(settings.gpu_name) }.to_string_lossy().into_owned())
            };
            (settings.use_gpu, name, settings.max_frame_pixels, settings.pack_8bit != 0)
        };
        let backend = match open_backend(use_gpu, gpu_name, max_frame_pixels, pack_8bit) {
            Ok(backend) => backend,
            Err(_) => return AV2_ERROR,
        };
        let decoder = Av2Decoder {
            pending: Vec::new(),
            marks: VecDeque::new(),
            ready: VecDeque::new(),
            backend,
            error: None,
            _single_thread: PhantomData,
        };
        unsafe { *out = Box::into_raw(Box::new(decoder)) };
        AV2_OK
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            unsafe { *out = ptr::null_mut() };
            AV2_ERROR
        }
    }
}

/// Feeds stream bytes to the decoder: a length-delimited AV2 stream, in chunks
/// of any size. `data` NULL or `size` 0 flushes the decoder, as at the end of
/// the stream. Returns [`AV2_OK`] or [`AV2_ERROR`], see [`av2_last_error`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`], and `data` must be readable for
/// `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_send_data(
    dec: *mut Av2Decoder,
    data: *const u8,
    size: usize,
) -> c_int {
    unsafe { av2_send_data_with_pts(dec, data, size, AV2_NOPTS_VALUE, ptr::null_mut()) }
}

/// Feeds stream bytes with a presentation timestamp and opaque `user_data`
/// pointer that are delivered on the corresponding [`Av2Picture`] after
/// reordering. `data` NULL or `size` 0 flushes the decoder.
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`], and `data` must be readable for
/// `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_send_data_with_pts(
    dec: *mut Av2Decoder,
    data: *const u8,
    size: usize,
    pts: i64,
    user_data: *mut c_void,
) -> c_int {
    if dec.is_null() {
        return AV2_ERROR;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let decoder = unsafe { &mut *dec };
        decoder.error = None;
        if data.is_null() || size == 0 {
            decoder.pending.clear();
            decoder.marks.clear();
            return match decoder.backend.flush(&mut decoder.ready) {
                Ok(()) => AV2_OK,
                Err(e) => {
                    set_error(decoder, e);
                    AV2_ERROR
                }
            };
        }
        if size > isize::MAX as usize {
            set_error(decoder, "input buffer size exceeds isize::MAX".into());
            return AV2_ERROR;
        }
        decoder.pending.extend_from_slice(unsafe { std::slice::from_raw_parts(data, size) });
        let meta = PacketMeta { pts, user_data: user_data as usize };
        decoder.marks.push_back((decoder.pending.len(), meta));
        let mut offset = 0usize;
        let mut err = None;
        loop {
            let (len, used) = match leb128(&decoder.pending[offset..]) {
                Ok(value) => value,
                // Not enough bytes for the whole size prefix yet.
                Err(StreamError::UnexpectedEnd) => break,
                Err(e) => {
                    decoder.pending.clear();
                    decoder.marks.clear();
                    offset = 0;
                    err = Some(e.to_string());
                    break;
                }
            };
            let Ok(len) = usize::try_from(len) else {
                decoder.pending.clear();
                decoder.marks.clear();
                offset = 0;
                err = Some("OBU size overflow".into());
                break;
            };
            let Some(end) = offset.checked_add(used).and_then(|v| v.checked_add(len)) else {
                decoder.pending.clear();
                decoder.marks.clear();
                offset = 0;
                err = Some("OBU size overflow".into());
                break;
            };
            if decoder.pending.len() < end {
                break;
            }
            while decoder.marks.front().is_some_and(|&(mark_end, _)| mark_end <= offset) {
                decoder.marks.pop_front();
            }
            let obu_meta = decoder.marks.front().map(|&(_, m)| m).unwrap_or_default();
            let obu = match Obu::parse(&decoder.pending[offset + used..end]) {
                Ok(obu) => obu,
                Err(e) => {
                    offset = end;
                    err = Some(e.to_string());
                    break;
                }
            };
            offset = end;
            if let Err(e) = decoder.backend.decode(&obu, obu_meta, &mut decoder.ready) {
                err = Some(e);
                break;
            }
        }
        if offset > 0 {
            decoder.pending.drain(..offset);
            decoder.marks.retain_mut(|(mark_end, _)| {
                if *mark_end <= offset {
                    false
                } else {
                    *mark_end -= offset;
                    true
                }
            });
        }
        if let Some(e) = err {
            set_error(decoder, e);
            AV2_ERROR
        } else {
            AV2_OK
        }
    }));
    match result {
        Ok(code) => code,
        Err(payload) => {
            let decoder = unsafe { &mut *dec };
            set_error(decoder, panic_message(payload));
            AV2_ERROR
        }
    }
}

/// Takes the next picture in output order. Returns [`AV2_OK`] and fills `*out`
/// (which then owns `internal` and must be released with [`av2_picture_unref`]),
/// [`AV2_EAGAIN`] when more input is needed, or [`AV2_ERROR`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`] and `out` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_get_picture(dec: *mut Av2Decoder, out: *mut Av2Picture) -> c_int {
    if dec.is_null() || out.is_null() {
        return AV2_ERROR;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let decoder = unsafe { &mut *dec };
        match decoder.ready.pop_front() {
            Some((decoded, meta)) => {
                let boxed = Box::new(decoded);
                let mut pic = match fill_picture(&boxed, meta) {
                    Ok(pic) => pic,
                    Err(e) => {
                        set_error(decoder, e);
                        return AV2_ERROR;
                    }
                };
                pic.internal = Box::into_raw(boxed) as *mut c_void;
                unsafe { out.write(pic) };
                AV2_OK
            }
            None => {
                if decoder.error.is_some() {
                    AV2_ERROR
                } else {
                    AV2_EAGAIN
                }
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(payload) => {
            let decoder = unsafe { &mut *dec };
            set_error(decoder, panic_message(payload));
            AV2_ERROR
        }
    }
}

fn fill_picture(decoded: &DecodedPic, meta: PacketMeta) -> Result<Av2Picture, String> {
    let mut data = [ptr::null_mut(); 3];
    let mut stride = [0; 3];
    let (
        width,
        height,
        coded_width,
        coded_height,
        bpc,
        format,
        order_hint,
        color,
        timing,
        sar,
        sample_bytes,
    ) = match decoded {
        DecodedPic::Cpu(frame) => {
            let area = frame.visible();
            for (i, plane) in frame.planes.iter().enumerate() {
                let ss = if i > 0 { frame.chroma_format.subsampling() } else { (0, 0) };
                let (start, _) = area.in_plane(ss, plane.stride);
                data[i] = plane.data[start..].as_ptr() as *mut c_void;
                stride[i] = plane.stride as isize;
            }
            let luma = frame.planes.first();
            (
                area.width as c_int,
                area.height as c_int,
                luma.map_or(0, |p| p.width as c_int),
                luma.map_or(0, |p| p.height as c_int),
                frame.bit_depth as c_int,
                frame.chroma_format,
                frame.order_hint,
                frame.color,
                frame.timing,
                frame.sar,
                2 as c_int,
            )
        }
        DecodedPic::CpuPacked(pic) => {
            let area = pic.area;
            for (i, plane) in pic.planes.iter().enumerate() {
                let ss = if i > 0 { pic.chroma_format.subsampling() } else { (0, 0) };
                let (start, _) = area.in_plane(ss, pic.strides[i]);
                data[i] = plane[start..].as_ptr() as *mut c_void;
                stride[i] = pic.strides[i] as isize;
            }
            (
                area.width as c_int,
                area.height as c_int,
                pic.coded_width as c_int,
                pic.coded_height as c_int,
                pic.bit_depth as c_int,
                pic.chroma_format,
                pic.order_hint,
                pic.color,
                pic.timing,
                pic.sar,
                1 as c_int,
            )
        }
        #[cfg(feature = "gpu")]
        DecodedPic::Gpu { copy, order_hint, color, timing, sar } => {
            let planes = copy.planes().map_err(|e| e.to_string())?;
            let sb = if copy.is_packed() { 1 } else { 2 };
            let area = copy.visible();
            for (i, plane) in planes.iter().enumerate() {
                let ss = if i > 0 { copy.chroma_format.subsampling() } else { (0, 0) };
                let (start, _) = area.in_plane(ss, plane.stride / sb);
                data[i] = plane.data[sb * start..].as_ptr() as *mut c_void;
                stride[i] = (plane.stride / sb) as isize;
            }
            let luma = planes.first();
            (
                area.width as c_int,
                area.height as c_int,
                luma.map_or(0, |p| p.width as c_int),
                luma.map_or(0, |p| p.height as c_int),
                copy.bit_depth as c_int,
                copy.chroma_format,
                *order_hint,
                *color,
                *timing,
                *sar,
                sb as c_int,
            )
        }
    };
    let layout = match format {
        ChromaFormat::Monochrome => AV2_PIXEL_LAYOUT_I400,
        ChromaFormat::Yuv420 => AV2_PIXEL_LAYOUT_I420,
        ChromaFormat::Yuv422 => AV2_PIXEL_LAYOUT_I422,
        ChromaFormat::Yuv444 => AV2_PIXEL_LAYOUT_I444,
    };
    let (sar_num, sar_den) = sar.unwrap_or((0, 0));
    let (time_scale, tick_units) = timing
        .and_then(|t| t.fps_ratio())
        .and_then(|(n, d)| Some((u32::try_from(n).ok()?, u32::try_from(d).ok()?)))
        .unwrap_or((0, 0));
    Ok(Av2Picture {
        data,
        stride,
        width,
        height,
        coded_width,
        coded_height,
        bpc,
        layout,
        order_hint: order_hint as u64,
        internal: ptr::null_mut(),
        pts: meta.pts,
        user_data: meta.user_data as *mut c_void,
        color_primaries: color.color_primaries,
        transfer_characteristics: color.transfer_characteristics,
        matrix_coefficients: color.matrix_coefficients,
        full_range: u8::from(color.full_range),
        sar_num,
        sar_den,
        time_scale,
        tick_units,
        sample_bytes,
    })
}

/// Releases a picture from [`av2_get_picture`].
///
/// # Safety
/// `pic` must come from a successful [`av2_get_picture`] and not be unref'd twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_picture_unref(pic: *mut Av2Picture) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(pic) = unsafe { pic.as_mut() }
            && !pic.internal.is_null()
        {
            drop(unsafe { Box::from_raw(pic.internal as *mut DecodedPic) });
            pic.data = [ptr::null_mut(); 3];
            pic.stride = [0; 3];
            pic.internal = ptr::null_mut();
        }
    }));
}

/// Discards buffered input, pending frames, and errors so decoding can restart
/// (for example after a seek) without tearing down the Vulkan context.
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_decoder_flush(dec: *mut Av2Decoder) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(decoder) = unsafe { dec.as_mut() } {
            decoder.pending.clear();
            decoder.marks.clear();
            decoder.ready.clear();
            decoder.error = None;
            decoder.backend.reset();
        }
    }));
}

/// Closes a decoder and frees it. Pictures that were taken stay valid until
/// [`av2_picture_unref`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`] and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_decoder_close(dec: *mut Av2Decoder) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !dec.is_null() {
            drop(unsafe { Box::from_raw(dec) });
            #[cfg(feature = "gpu")]
            ALLOCATOR.clear();
        }
    }));
}

/// The error of the last failed call on this decoder, or NULL. The pointer is
/// valid until the next call on the decoder.
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_last_error(dec: *mut Av2Decoder) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe { dec.as_ref() }.and_then(|d| d.error.as_ref()).map_or(ptr::null(), |e| e.as_ptr())
    }))
    .unwrap_or(ptr::null())
}

/// The library version string.
#[unsafe(no_mangle)]
pub extern "C" fn av2_version() -> *const c_char {
    // A string literal is 'static, so the pointer stays valid.
    concat!("av2-vulkan ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
