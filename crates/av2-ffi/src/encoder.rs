//! C API for the av2-vulkan encoder (YUV 4:2:0 with 8 or 10 bits, length-delimited Temporal Units).

#[cfg(not(feature = "encoder"))]
use crate::AV2_ERROR;
#[cfg(not(feature = "encoder"))]
use std::marker::PhantomData;
use std::{
    ffi::{c_char, c_int, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

/// Settings for [`av2_encoder_open`]. Initialize with [`av2_default_encoder_settings`].
#[repr(C)]
pub struct Av2EncoderSettings {
    /// Visible luma width (must be positive).
    pub width: c_int,
    /// Visible luma height (must be positive).
    pub height: c_int,
    /// Quantizer index in `1..=255` (default `120`). More is worse and smaller.
    pub qp: c_int,
    /// Most frames from one keyframe to the next (default `30`), or `0` for only one at the start.
    /// If more than 8, there is also one where a scene begins.
    pub keyint: c_int,
    /// 0: CPU. 1 (default): GPU if available, else CPU. 2: GPU only.
    pub use_gpu: c_int,
    /// Optional Vulkan device name substring, or NULL.
    pub gpu_name: *const c_char,
    /// How many pictures are coded together, `1..=16` (default `1`). More take less data and less
    /// time with a GPU, but the encoder has to wait for the pictures, so they need
    /// [`av2_encoder_send_i420`].
    pub group: c_int,
    /// `1` lets a GPU decide more, which takes less than half of the time and a few percent more
    /// data (default `0`).
    pub fast: c_int,
    /// `8` (default) or `10`. Samples of 10 bits take two bytes each, in the order of the host.
    /// `qp` means about the same quality for both.
    pub bit_depth: c_int,
    /// With how many bits the stream has the samples: `0` (default) for `bit_depth`, or `10`.
    /// Pictures with 8 bits take less data with 10, but decoders then give pictures with 10.
    pub coded_bit_depth: c_int,
}

/// An encoded Temporal Unit (leb128 length-delimited OBUs).
/// Release with [`av2_packet_unref`].
#[repr(C)]
pub struct Av2Packet {
    /// Encoded bytes.
    pub data: *mut u8,
    /// Number of bytes in `data`.
    pub size: usize,
    /// Presentation timestamp copied from input.
    pub pts: i64,
    /// Decoding timestamp: increases from packet to packet, and is never above `pts`.
    pub dts: i64,
    /// `1` for keyframe Temporal Units, `0` for inter.
    pub is_keyframe: c_int,
    /// Owned by the library.
    pub internal: *mut c_void,
}

#[cfg(feature = "encoder")]
mod imp {
    use super::{Av2EncoderSettings, Av2Packet};
    use crate::{AV2_EAGAIN, AV2_ERROR, AV2_OK};
    use av2_dsp::plane::Plane;
    use av2_encoder::{Encoded, Encoder, MAX_GROUP, Picture, Settings, reorder_delay};
    use av2_gpu::Context;
    use std::{
        any::Any,
        collections::VecDeque,
        ffi::{CStr, CString, c_char, c_int, c_void},
        marker::PhantomData,
        panic::{AssertUnwindSafe, catch_unwind},
        ptr,
    };

    pub struct Av2Encoder {
        encoder: Encoder,
        group: usize,
        sample_bytes: usize,
        /// How many bits the stream has more than the samples of the caller
        more_bits: u32,
        picture: Picture,
        times: Times,
        ready: VecDeque<(Encoded, i64, i64)>,
        error: Option<CString>,
        _single_thread: PhantomData<*const ()>,
    }

    /// Finds the timestamps of packets, which come in another order than the pictures.
    #[derive(Default)]
    struct Times {
        /// How many packets the order of packets can be behind that of pictures
        delay: usize,
        /// Of pictures, from the one with the number `first` on
        pts: VecDeque<i64>,
        first: usize,
        /// The first timestamp, and the distance to the second one
        start: (i64, i64),
        /// How many packets there were, and how many before the last key frame
        count: usize,
        before_key: usize,
    }

    impl Times {
        fn new(group: usize) -> Self {
            Self { delay: reorder_delay(group), ..Default::default() }
        }

        /// The timestamps for presentation and decoding of the next packet
        fn next(&mut self, encoded: &Encoded) -> (i64, i64) {
            let number = self.count;
            self.count += 1;
            if encoded.is_key {
                self.before_key = number;
            }
            if number == 0 {
                let step = self.pts.get(1).map_or(1, |pts| pts.saturating_sub(self.pts[0]));
                self.start = (self.pts[0], step);
            }
            let picture = self.before_key + encoded.order_hint as usize;
            let pts = self.pts[picture - self.first];
            let Some(at) = number.checked_sub(self.delay) else {
                let (start, step) = self.start;
                let back = (self.delay - number) as i64;
                return (pts, start.saturating_sub(step.saturating_mul(back)));
            };
            let dts = self.pts[at - self.first];
            self.pts.drain(..=at - self.first);
            self.first = at + 1;
            (pts, dts)
        }
    }

    fn set_error(enc: &mut Av2Encoder, msg: String) {
        let sanitized = msg.replace('\0', " ");
        enc.error = Some(CString::new(sanitized).expect("interior NULs were replaced"));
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

    impl Av2Encoder {
        fn open(settings: &Av2EncoderSettings) -> Result<Self, String> {
            let size = |size: c_int| usize::try_from(size).ok().filter(|&size| size > 0);
            let (Some(width), Some(height)) = (size(settings.width), size(settings.height)) else {
                return Err("width and height must be positive".into());
            };
            let key_interval = u32::try_from(settings.keyint);
            let key_interval = key_interval.map_err(|_| "keyint must not be negative")?;
            let group = usize::try_from(settings.group).ok();
            let group = group.filter(|group| (1..=MAX_GROUP).contains(group));
            let group = group.ok_or_else(|| format!("group must be 1 to {MAX_GROUP}"))?;
            let fast = match settings.fast {
                0 => false,
                1 => true,
                _ => return Err("fast must be 0 or 1".into()),
            };
            crate::ALLOCATOR.set_limit(crate::ENCODER_CACHE);
            let bit_depth = match settings.bit_depth {
                8 => 8,
                10 => 10,
                _ => return Err("bit_depth must be 8 or 10".into()),
            };
            let coded_bits = match settings.coded_bit_depth {
                0 => bit_depth,
                10 => 10,
                8 if bit_depth == 8 => 8,
                _ => return Err("coded_bit_depth must be 0, 10, or bit_depth".into()),
            };
            if !(1..=255).contains(&settings.qp) {
                return Err("qp must be 1 to 255".into());
            }
            // 24 more double the distance between levels.
            let q_index = settings.qp + 24 * (coded_bits - 8);
            let own = Settings { q_index, key_interval, group, fast };
            let mut encoder =
                Encoder::new((width, height), coded_bits as u8, own).map_err(|e| e.to_string())?;
            let use_device = |encoder: &mut Encoder| {
                let name = settings.gpu_name;
                let name = (!name.is_null())
                    .then(|| unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned());
                let context = Context::with_device_filter(name).map_err(|e| e.to_string())?;
                encoder.use_device(&context).map_err(|e| e.to_string())
            };
            match settings.use_gpu {
                0 => {}
                // Without a device, it only takes longer.
                1 => drop(use_device(&mut encoder)),
                2 => use_device(&mut encoder)?,
                _ => return Err("invalid use_gpu setting".into()),
            }
            let (w, h) = (width.div_ceil(2), height.div_ceil(2));
            let planes = [Plane::new(width, height), Plane::new(w, h), Plane::new(w, h)];
            let picture = Picture { width, height, planes };
            Ok(Self {
                encoder,
                group,
                sample_bytes: if bit_depth > 8 { 2 } else { 1 },
                more_bits: (coded_bits - bit_depth) as u32,
                picture,
                times: Times::new(group),
                ready: VecDeque::new(),
                error: None,
                _single_thread: PhantomData,
            })
        }

        unsafe fn send_i420(
            &mut self,
            planes: [(*const u8, isize); 3],
            pts: i64,
            force_keyframe: bool,
        ) -> Result<(), String> {
            for (&(data, stride), plane) in planes.iter().zip(&self.picture.planes) {
                if data.is_null() {
                    return Err("input plane pointer is NULL".into());
                }
                if stride < (plane.width * self.sample_bytes) as isize {
                    return Err("input plane stride is smaller than visible width".into());
                }
            }
            for ((data, stride), plane) in planes.into_iter().zip(&mut self.picture.planes) {
                let (width, bytes, more) = (plane.width, self.sample_bytes, self.more_bits);
                for y in 0..plane.height {
                    // The caller promises that all rows are readable.
                    let row = unsafe {
                        std::slice::from_raw_parts(data.offset(y as isize * stride), width * bytes)
                    };
                    let target = &mut plane.block_mut(0, y)[..width];
                    if bytes == 1 {
                        let sample = |from: u8| u16::from(from) << more;
                        target.iter_mut().zip(row).for_each(|(to, &from)| *to = sample(from));
                    } else {
                        let samples = row.as_chunks::<2>().0;
                        let sample = |from: [u8; 2]| u16::from_ne_bytes(from).min(1023);
                        target.iter_mut().zip(samples).for_each(|(to, &from)| *to = sample(from));
                    }
                }
            }
            if force_keyframe {
                self.encoder.force_key_frame();
            }
            self.times.pts.push_back(pts);
            let encoded = self.encoder.push(&self.picture).map_err(|e| e.to_string())?;
            self.keep(encoded);
            Ok(())
        }

        fn finish(&mut self) -> Result<(), String> {
            let encoded = self.encoder.finish().map_err(|e| e.to_string())?;
            self.keep(encoded);
            Ok(())
        }

        fn keep(&mut self, encoded: Vec<Encoded>) {
            for encoded in encoded {
                let (pts, dts) = self.times.next(&encoded);
                self.ready.push_back((encoded, pts, dts));
            }
        }

        fn receive(&mut self) -> Option<Av2Packet> {
            let (encoded, pts, dts) = self.ready.pop_front()?;
            let mut bytes = Box::new(encoded.data);
            Some(Av2Packet {
                data: bytes.as_mut_ptr(),
                size: bytes.len(),
                pts,
                dts,
                is_keyframe: encoded.is_key.into(),
                internal: Box::into_raw(bytes) as *mut c_void,
            })
        }
    }

    pub unsafe fn open(out: *mut *mut Av2Encoder, settings: *const Av2EncoderSettings) -> c_int {
        if out.is_null() {
            return AV2_ERROR;
        }
        unsafe { *out = ptr::null_mut() };
        if settings.is_null() {
            return AV2_ERROR;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let settings = unsafe { &*settings };
            match Av2Encoder::open(settings) {
                Ok(enc) => {
                    unsafe { *out = Box::into_raw(Box::new(enc)) };
                    AV2_OK
                }
                Err(_) => AV2_ERROR,
            }
        }));
        match result {
            Ok(code) => code,
            Err(_) => {
                unsafe { *out = ptr::null_mut() };
                AV2_ERROR
            }
        }
    }

    /// Calls `f` and keeps its error.
    unsafe fn with(
        enc: *mut Av2Encoder,
        f: impl FnOnce(&mut Av2Encoder) -> Result<c_int, String>,
    ) -> c_int {
        if enc.is_null() {
            return AV2_ERROR;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let enc = unsafe { &mut *enc };
            enc.error = None;
            f(enc)
        }));
        let error = match result {
            Ok(Ok(code)) => return code,
            Ok(Err(error)) => error,
            Err(payload) => panic_message(payload),
        };
        set_error(unsafe { &mut *enc }, error);
        AV2_ERROR
    }

    pub unsafe fn encode_i420(
        enc: *mut Av2Encoder,
        planes: [(*const u8, isize); 3],
        pts: i64,
        force_keyframe: c_int,
        out: *mut Av2Packet,
    ) -> c_int {
        if out.is_null() {
            return AV2_ERROR;
        }
        unsafe {
            with(enc, |enc| {
                if enc.group > 1 {
                    return Err("groups of pictures need av2_encoder_send_i420".into());
                }
                enc.send_i420(planes, pts, force_keyframe != 0)?;
                out.write(enc.receive().ok_or("a picture without a packet")?);
                Ok(AV2_OK)
            })
        }
    }

    pub unsafe fn send_i420(
        enc: *mut Av2Encoder,
        planes: [(*const u8, isize); 3],
        pts: i64,
        force_keyframe: c_int,
    ) -> c_int {
        unsafe { with(enc, |enc| enc.send_i420(planes, pts, force_keyframe != 0).map(|()| AV2_OK)) }
    }

    pub unsafe fn finish(enc: *mut Av2Encoder) -> c_int {
        unsafe { with(enc, |enc| enc.finish().map(|()| AV2_OK)) }
    }

    pub unsafe fn receive_packet(enc: *mut Av2Encoder, out: *mut Av2Packet) -> c_int {
        if out.is_null() {
            return AV2_ERROR;
        }
        unsafe {
            with(enc, |enc| {
                let Some(packet) = enc.receive() else { return Ok(AV2_EAGAIN) };
                out.write(packet);
                Ok(AV2_OK)
            })
        }
    }

    pub unsafe fn packet_unref(pkt: *mut Av2Packet) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if let Some(pkt) = unsafe { pkt.as_mut() }
                && !pkt.internal.is_null()
            {
                drop(unsafe { Box::from_raw(pkt.internal as *mut Vec<u8>) });
                pkt.data = ptr::null_mut();
                pkt.size = 0;
                pkt.is_keyframe = 0;
                pkt.internal = ptr::null_mut();
            }
        }));
    }

    pub unsafe fn close(enc: *mut Av2Encoder) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !enc.is_null() {
                drop(unsafe { Box::from_raw(enc) });
                crate::ALLOCATOR.set_limit(crate::DECODER_CACHE);
                crate::ALLOCATOR.clear();
            }
        }));
    }

    pub unsafe fn last_error(enc: *mut Av2Encoder) -> *const c_char {
        catch_unwind(AssertUnwindSafe(|| {
            unsafe { enc.as_ref() }
                .and_then(|e| e.error.as_ref())
                .map_or(ptr::null(), |s| s.as_ptr())
        }))
        .unwrap_or(ptr::null())
    }
}

#[cfg(feature = "encoder")]
pub use imp::Av2Encoder;

#[cfg(not(feature = "encoder"))]
pub struct Av2Encoder {
    _private: PhantomData<*const ()>,
}

/// Initializes `*settings` to default encoder values.
///
/// # Safety
/// If not NULL, `settings` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_default_encoder_settings(settings: *mut Av2EncoderSettings) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !settings.is_null() {
            unsafe {
                settings.write(Av2EncoderSettings {
                    width: 0,
                    height: 0,
                    qp: 120,
                    keyint: 30,
                    use_gpu: 1,
                    gpu_name: ptr::null(),
                    group: 1,
                    fast: 0,
                    bit_depth: 8,
                    coded_bit_depth: 0,
                });
            }
        }
    }));
}

/// Opens an encoder. Returns [`AV2_OK`] and stores it in `*out`, or [`AV2_ERROR`].
///
/// # Safety
/// `out` must be valid for writes and `settings`, if not NULL, must point to a
/// valid `Av2EncoderSettings` whose `gpu_name` is a valid C string or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_open(
    out: *mut *mut Av2Encoder,
    settings: *const Av2EncoderSettings,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::open(out, settings) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = settings;
        if !out.is_null() {
            unsafe { *out = ptr::null_mut() };
        }
        AV2_ERROR
    }
}

/// Encodes one YUV 4:2:0 frame into a Temporal Unit [`Av2Packet`]. Needs groups of one
/// picture.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`], plane pointers must be readable
/// for the visible height and stride, and `out` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_encode_i420(
    enc: *mut Av2Encoder,
    y: *const u8,
    y_stride: isize,
    u: *const u8,
    u_stride: isize,
    v: *const u8,
    v_stride: isize,
    pts: i64,
    force_keyframe: c_int,
    out: *mut Av2Packet,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        let planes = [(y, y_stride), (u, u_stride), (v, v_stride)];
        unsafe { imp::encode_i420(enc, planes, pts, force_keyframe, out) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = (enc, y, y_stride, u, u_stride, v, v_stride, pts, force_keyframe, out);
        AV2_ERROR
    }
}

/// Gives the encoder the next YUV 4:2:0 frame, which it copies. Then call
/// [`av2_encoder_receive_packet`] until it returns [`crate::AV2_EAGAIN`].
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`], and plane pointers must be readable
/// for the visible height and stride.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_send_i420(
    enc: *mut Av2Encoder,
    y: *const u8,
    y_stride: isize,
    u: *const u8,
    u_stride: isize,
    v: *const u8,
    v_stride: isize,
    pts: i64,
    force_keyframe: c_int,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        let planes = [(y, y_stride), (u, u_stride), (v, v_stride)];
        unsafe { imp::send_i420(enc, planes, pts, force_keyframe) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = (enc, y, y_stride, u, u_stride, v, v_stride, pts, force_keyframe);
        AV2_ERROR
    }
}

/// Encodes the frames that still wait for others, at the end of the stream.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_finish(enc: *mut Av2Encoder) -> c_int {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::finish(enc) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = enc;
        AV2_ERROR
    }
}

/// Takes the next packet in decoding order. Returns [`crate::AV2_OK`],
/// [`crate::AV2_EAGAIN`] if none is ready, or [`crate::AV2_ERROR`].
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`], and `out` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_receive_packet(
    enc: *mut Av2Encoder,
    out: *mut Av2Packet,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::receive_packet(enc, out) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = (enc, out);
        AV2_ERROR
    }
}

/// Releases a packet returned by the encoder.
///
/// # Safety
/// `pkt` must come from a successful call of the encoder and not be unref'd twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_packet_unref(pkt: *mut Av2Packet) {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::packet_unref(pkt) };
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = pkt;
    }
}

/// Closes and frees an encoder. Outstanding packets stay valid until unref'd.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`] and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_close(enc: *mut Av2Encoder) {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::close(enc) };
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = enc;
    }
}

/// Returns the error of the last failed call on this encoder, or NULL.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_last_error(enc: *mut Av2Encoder) -> *const c_char {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::last_error(enc) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = enc;
        ptr::null()
    }
}
