//! End-to-end tests of the C API: every test stream is fed in odd-sized chunks,
//! and the output must match the AVM v1.0.0 hashes in reference.txt.

use av2::{
    AV2_EAGAIN, AV2_ERROR, AV2_NOPTS_VALUE, AV2_OK, Av2Decoder, Av2Encoder, Av2EncoderSettings,
    Av2Packet, Av2Picture, Av2Settings, av2_decoder_close, av2_decoder_flush, av2_decoder_open,
    av2_default_encoder_settings, av2_default_settings, av2_encoder_open, av2_get_picture,
    av2_last_error, av2_picture_unref, av2_send_data, av2_send_data_with_pts, av2_version,
};
#[cfg(feature = "encoder")]
use av2::{
    av2_encoder_close, av2_encoder_encode_i420, av2_encoder_finish, av2_encoder_last_error,
    av2_encoder_receive_packet, av2_encoder_send_i420, av2_packet_unref,
};
use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::path::Path;
use std::ptr;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data");

fn open(use_gpu: i32) -> Result<*mut Av2Decoder, String> {
    let settings =
        Av2Settings { use_gpu, gpu_name: ptr::null(), max_frame_pixels: 0, pack_8bit: 0 };
    let mut dec = ptr::null_mut();
    let r = unsafe { av2_decoder_open(&mut dec, &settings) };
    if r == AV2_OK { Ok(dec) } else { Err(format!("av2_decoder_open failed: {r}")) }
}

fn open_packed(use_gpu: i32) -> Result<*mut Av2Decoder, String> {
    let settings =
        Av2Settings { use_gpu, gpu_name: ptr::null(), max_frame_pixels: 0, pack_8bit: 1 };
    let mut dec = ptr::null_mut();
    let r = unsafe { av2_decoder_open(&mut dec, &settings) };
    if r == AV2_OK { Ok(dec) } else { Err(format!("av2_decoder_open failed: {r}")) }
}

fn err(dec: *mut Av2Decoder) -> String {
    unsafe {
        let p = av2_last_error(dec);
        if p.is_null() {
            "unknown error".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// The bytes that av2dec would write for one picture, from its C fields.
unsafe fn raw_bytes(pic: &Av2Picture, out: &mut Vec<u8>) {
    let wide = pic.bpc > 8;
    for plane in 0..3 {
        let data = pic.data[plane];
        if data.is_null() {
            continue;
        }
        let (ss_x, ss_y) = match pic.layout {
            av2::AV2_PIXEL_LAYOUT_I420 => (1, 1),
            av2::AV2_PIXEL_LAYOUT_I422 => (1, 0),
            av2::AV2_PIXEL_LAYOUT_I444 => (0, 0),
            _ => (0, 0),
        };
        let (w, h) = if plane == 0 {
            (pic.width as u32, pic.height as u32)
        } else {
            ((pic.width as u32 + ss_x) >> ss_x, (pic.height as u32 + ss_y) >> ss_y)
        };
        if pic.sample_bytes == 1 {
            let bytes = data as *const u8;
            let stride = pic.stride[plane] as usize;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    out.push(unsafe { *bytes.add(y * stride + x) });
                }
            }
        } else {
            let samples = data as *const u16;
            let stride = pic.stride[plane] as usize;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let s = unsafe { *samples.add(y * stride + x) };
                    if wide {
                        out.extend(s.to_le_bytes());
                    } else {
                        out.push(s as u8);
                    }
                }
            }
        }
    }
}

/// Feeds `data` in chunks of `chunk` bytes, draining pictures after each chunk,
/// and returns the concatenated raw bytes of all pictures.
fn decode(dec: *mut Av2Decoder, data: &[u8], chunk: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let end = (offset + chunk).min(data.len());
        let r = unsafe { av2_send_data(dec, data[offset..end].as_ptr(), end - offset) };
        assert_eq!(r, AV2_OK, "send: {}", err(dec));
        offset = end;
        drain(dec, &mut out);
    }
    let r = unsafe { av2_send_data(dec, ptr::null(), 0) };
    assert_eq!(r, AV2_OK, "flush: {}", err(dec));
    drain(dec, &mut out);
    Ok(out)
}

fn empty_picture() -> Av2Picture {
    Av2Picture {
        data: [ptr::null_mut(); 3],
        stride: [0; 3],
        width: 0,
        height: 0,
        coded_width: 0,
        coded_height: 0,
        bpc: 0,
        layout: 0,
        order_hint: 0,
        internal: ptr::null_mut(),
        pts: AV2_NOPTS_VALUE,
        user_data: ptr::null_mut(),
        color_primaries: 2,
        transfer_characteristics: 2,
        matrix_coefficients: 2,
        full_range: 0,
        sar_num: 0,
        sar_den: 0,
        time_scale: 0,
        tick_units: 0,
        sample_bytes: 0,
    }
}

fn drain(dec: *mut Av2Decoder, out: &mut Vec<u8>) {
    loop {
        let mut pic = empty_picture();
        let r = unsafe { av2_get_picture(dec, &mut pic) };
        if r == AV2_EAGAIN {
            break;
        }
        assert_eq!(r, AV2_OK, "get: {}", err(dec));
        assert!(pic.width > 0 && pic.height > 0 && matches!(pic.bpc, 8 | 10 | 12));
        unsafe {
            raw_bytes(&pic, out);
            av2_picture_unref(&mut pic);
        }
    }
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The reference streams: (file, expected FNV-1a of the rawvideo output).
fn reference(dir: &str) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(Path::new(DATA).join(dir).join("reference.txt")).unwrap();
    text.lines()
        .filter_map(|line| {
            let (name, hash) = line.split_once(' ')?;
            Some((name.to_string(), hash.to_string()))
        })
        .collect()
}

fn check(use_gpu: i32, dir: &str, chunk: usize) -> Result<(), String> {
    for (name, expected) in reference(dir) {
        let path = Path::new(DATA).join(dir).join(format!("{name}.obu"));
        let data = std::fs::read(&path).unwrap();
        let dec = open(use_gpu)?;
        let out = decode(dec, &data, chunk)?;
        unsafe { av2_decoder_close(dec) };
        // reference.txt mixes zero-padded and bare hex, so compare numerically.
        let expected = u64::from_str_radix(&expected, 16).unwrap();
        assert_eq!(fnv1a(&out), expected, "{dir}/{name} (use_gpu={use_gpu}, chunk={chunk})");
    }
    Ok(())
}

#[test]
fn cpu_matches_avm() {
    check(0, ".", 4096).unwrap();
    // Odd chunk sizes exercise the OBU reassembly in av2_send_data.
    check(0, ".", 997).unwrap();
    check(0, "inter", 1024).unwrap();
    check(0, "inter", 13).unwrap();
}

#[test]
fn gpu_matches_avm_when_a_device_exists() {
    // use_gpu = 2 requires a Vulkan 1.3 device; without one, skip.
    if open(2).is_err() {
        eprintln!("no Vulkan device, skipping the GPU test");
        return;
    }
    check(2, ".", 4096).unwrap();
    check(2, "inter", 2048).unwrap();
}

#[test]
fn version_string() {
    let v = unsafe { CStr::from_ptr(av2_version()) };
    assert!(v.to_string_lossy().starts_with("av2-vulkan "));
}

#[test]
fn errors_are_reported() {
    let dec = open(0).unwrap();
    // Garbage is not a length-delimited OBU stream.
    let garbage = [0xffu8; 64];
    let r = unsafe { av2_send_data(dec, garbage.as_ptr(), garbage.len()) };
    assert_eq!(r, AV2_ERROR);
    assert!(!err(dec).is_empty());
    let mut pic = empty_picture();
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_ERROR);
    unsafe { av2_decoder_close(dec) };
}

#[test]
fn uninit_picture_and_invalid_settings_and_single_chunk() {
    for invalid in [-1, 3] {
        let settings = Av2Settings {
            use_gpu: invalid,
            gpu_name: ptr::null(),
            max_frame_pixels: 0,
            pack_8bit: 0,
        };
        let mut dec = std::ptr::dangling_mut::<Av2Decoder>();
        assert_eq!(unsafe { av2_decoder_open(&mut dec, &settings) }, AV2_ERROR);
        assert!(dec.is_null());
    }

    let dec = open(0).unwrap();
    let mut uninit = MaybeUninit::<Av2Picture>::uninit();
    assert_eq!(unsafe { av2_get_picture(dec, uninit.as_mut_ptr()) }, AV2_EAGAIN);

    // A malformed leb128 clears pending bytes so a subsequent valid stream can decode.
    let garbage = [0xffu8; 16];
    assert_eq!(unsafe { av2_send_data(dec, garbage.as_ptr(), garbage.len()) }, AV2_ERROR);
    assert!(!err(dec).is_empty());

    let (name, expected) = reference(".").into_iter().next().unwrap();
    let data = std::fs::read(Path::new(DATA).join(format!("{name}.obu"))).unwrap();
    assert_eq!(unsafe { av2_send_data(dec, data.as_ptr(), data.len()) }, AV2_OK);
    assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);

    let mut out = Vec::new();
    let mut pictures = 0;
    loop {
        let mut slot = MaybeUninit::<Av2Picture>::uninit();
        let r = unsafe { av2_get_picture(dec, slot.as_mut_ptr()) };
        if r == AV2_EAGAIN {
            break;
        }
        assert_eq!(r, AV2_OK);
        let mut pic = unsafe { slot.assume_init() };
        unsafe {
            raw_bytes(&pic, &mut out);
            av2_picture_unref(&mut pic);
        }
        assert!(pic.internal.is_null());
        assert_eq!(pic.data, [ptr::null_mut(); 3]);
        assert_eq!(pic.stride, [0; 3]);
        pictures += 1;
    }
    assert!(pictures > 0);
    let expected = u64::from_str_radix(&expected, 16).unwrap();
    assert_eq!(fnv1a(&out), expected, "{name}");
    unsafe { av2_decoder_close(dec) };
}

#[cfg(not(feature = "gpu"))]
#[test]
fn gpu_only_fails_without_gpu_feature() {
    let settings =
        Av2Settings { use_gpu: 2, gpu_name: ptr::null(), max_frame_pixels: 0, pack_8bit: 0 };
    let mut dec = std::ptr::dangling_mut::<Av2Decoder>();
    assert_eq!(unsafe { av2_decoder_open(&mut dec, &settings) }, AV2_ERROR);
    assert!(dec.is_null());
}

#[test]
fn default_settings_initializes_uninit() {
    let mut settings = MaybeUninit::<Av2Settings>::uninit();
    unsafe { av2_default_settings(settings.as_mut_ptr()) };
    let settings = unsafe { settings.assume_init() };
    assert_eq!(settings.use_gpu, 1);
    assert!(settings.gpu_name.is_null());
    assert_eq!(settings.max_frame_pixels, 0);
    assert_eq!(settings.pack_8bit, 0);
}

#[derive(Default)]
struct TestBits {
    bytes: Vec<u8>,
    used: u32,
}

impl TestBits {
    fn flag(&mut self, value: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        if let Some(last) = self.bytes.last_mut() {
            *last |= u8::from(value) << (7 - self.used);
        }
        self.used = (self.used + 1) % 8;
    }

    fn f(&mut self, bits: u32, value: u32) {
        for bit in (0..bits).rev() {
            self.flag((value >> bit) & 1 != 0);
        }
    }

    fn uvlc(&mut self, value: u32) {
        let bits = (value + 1).ilog2();
        self.f(bits, 0);
        self.f(bits + 1, value + 1);
    }

    fn trailing_bits(&mut self) {
        self.flag(true);
        while self.used != 0 {
            self.flag(false);
        }
    }
}

/// Builds a valid length-delimited SequenceHeader OBU declaring `width x height`
/// (single picture, monochrome, 8-bit).
fn make_sequence_header_obu(width: u32, height: u32) -> Vec<u8> {
    let mut b = TestBits::default();
    b.uvlc(0); // seq_header_id
    b.f(5, 0); // profile_idc
    b.flag(true); // single_picture_header
    b.f(5, 0); // level_idx
    b.uvlc(1); // chroma_format_idc = monochrome
    b.uvlc(1); // bit_depth_idc = 8
    b.f(4, 15); // frame_width_bits = 16
    b.f(4, 15); // frame_height_bits = 16
    b.f(16, width - 1); // max_frame_width
    b.f(16, height - 1); // max_frame_height
    b.flag(false); // cropping_window_flag
    // mlayer/tlayer dependency absent for single=true
    // sequence_partition_config
    b.flag(false); // Sb256
    b.flag(false); // Sb128 -> Sb64
    // enable_sdp absent (mono)
    b.flag(false); // enable_ext_partitions
    b.flag(false); // max_pb_aspect_ratio_log2 present
    // sequence_segment_config
    b.flag(false); // enable_ext_seg
    b.flag(false); // segmentation present
    // sequence_intra_config
    b.flag(false); // enable_dip
    b.flag(false); // enable_intra_edge_filter
    b.flag(false); // enable_mrls
    b.flag(false); // enable_cfl_intra
    // cfl_ds_filter_index absent (mono)
    b.flag(false); // enable_mhccp
    b.flag(false); // enable_ibp
    // sequence_inter_config
    b.flag(false); // enable_refmvbank
    b.flag(true); // drl_reorder = Disabled
    b.flag(false); // max_bvp_drl_bits (ns(3) -> 0: 1 bit)
    b.flag(false); // allow_frame_max_bvp_drl_bits
    b.flag(false); // enable_bawp
    // sequence_transform_quant_entropy_config
    b.flag(false); // enable_fsc
    b.flag(false); // enable_idtx_intra
    b.flag(false); // enable_intra_ist
    b.flag(false); // enable_inter_ist
    // enable_chroma_dctonly absent (mono)
    b.flag(false); // reduced_tx_part_set
    // enable_cctx absent (mono)
    b.flag(false); // enable_tcq
    b.flag(false); // enable_parity_hiding
    // separate_uv_delta_q absent (mono)
    b.flag(true); // equal_ac_dc_q
    // sequence_filter_config
    b.flag(false); // disable_loopfilters_across_tiles
    b.flag(false); // enable_cdef
    b.flag(false); // enable_gdf
    b.flag(false); // enable_restoration
    b.flag(false); // enable_ccso
    b.f(2, 0); // df_par_bits
    // sequence_tile_config
    b.flag(false); // tile_info present
    b.flag(false); // film_grain_params_present
    b.flag(false); // extension_data
    b.trailing_bits();

    let mut obu = Vec::with_capacity(1 + b.bytes.len());
    obu.push(0x04); // extension=0, obu_type=SequenceHeader(1), tlayer_id=0
    obu.extend_from_slice(&b.bytes);
    let mut len = obu.len();
    let mut out = Vec::new();
    while len >= 0x80 {
        out.push((len as u8) | 0x80);
        len >>= 7;
    }
    out.push(len as u8);
    out.extend_from_slice(&obu);
    out
}

#[test]
fn oversized_header_is_rejected() {
    let mut settings =
        Av2Settings { use_gpu: 0, gpu_name: ptr::null(), max_frame_pixels: 0, pack_8bit: 0 };
    let dec = {
        let mut ptr_dec = ptr::null_mut();
        assert_eq!(unsafe { av2_decoder_open(&mut ptr_dec, &settings) }, AV2_OK);
        ptr_dec
    };
    let huge = make_sequence_header_obu(65536, 65536);
    assert_eq!(unsafe { av2_send_data(dec, huge.as_ptr(), huge.len()) }, AV2_ERROR);
    assert!(err(dec).contains("frame size exceeds limit"), "got: {}", err(dec));
    unsafe { av2_decoder_close(dec) };

    // A small custom cap also rejects a normal reference stream.
    settings.max_frame_pixels = 64 * 64;
    let dec = {
        let mut ptr_dec = ptr::null_mut();
        assert_eq!(unsafe { av2_decoder_open(&mut ptr_dec, &settings) }, AV2_OK);
        ptr_dec
    };
    let (name, _) = reference(".").into_iter().next().unwrap();
    let data = std::fs::read(Path::new(DATA).join(format!("{name}.obu"))).unwrap();
    assert_eq!(unsafe { av2_send_data(dec, data.as_ptr(), data.len()) }, AV2_ERROR);
    assert!(err(dec).contains("frame size exceeds limit"), "got: {}", err(dec));
    unsafe { av2_decoder_close(dec) };
}

fn leb128_bytes(mut value: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
    out
}

fn check_pts_reordering(use_gpu: i32) {
    let entries = reference("inter");
    let (name, _) = entries
        .iter()
        .find(|(n, _)| n.contains("bframe") || n.contains("reorder"))
        .unwrap_or(&entries[0]);
    let data = std::fs::read(Path::new(DATA).join("inter").join(format!("{name}.obu"))).unwrap();

    // Split the annex-B stream into individual length-delimited OBUs.
    let mut packets = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let mut len = 0usize;
        let mut shift = 0;
        let mut used = 0;
        loop {
            let byte = data[pos + used];
            used += 1;
            len |= usize::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        let end = pos + used + len;
        packets.push(data[pos..end].to_vec());
        pos = end;
    }

    let dec = open(use_gpu).unwrap();
    let mut got = Vec::new();
    let mut expected_by_pts = std::collections::HashMap::new();
    let mut pts = 1000i64;
    for packet in packets {
        let user_tag = (pts as usize) ^ 0x5a5a;
        expected_by_pts.insert(pts, user_tag);
        // Feed in two pieces to test mark tracking across split packets.
        let split = packet.len() / 2;
        if split > 0 {
            let r = unsafe {
                av2_send_data_with_pts(
                    dec,
                    packet[..split].as_ptr(),
                    split,
                    pts,
                    user_tag as *mut c_void,
                )
            };
            assert_eq!(r, AV2_OK, "send part 1: {}", err(dec));
        }
        let rest = &packet[split..];
        let r = unsafe {
            av2_send_data_with_pts(dec, rest.as_ptr(), rest.len(), pts, user_tag as *mut c_void)
        };
        assert_eq!(r, AV2_OK, "send part 2: {}", err(dec));
        pts += 100;
        loop {
            let mut pic = empty_picture();
            let r = unsafe { av2_get_picture(dec, &mut pic) };
            if r == AV2_EAGAIN {
                break;
            }
            assert_eq!(r, AV2_OK, "get: {}", err(dec));
            got.push((pic.pts, pic.user_data as usize, pic.order_hint));
            unsafe { av2_picture_unref(&mut pic) };
        }
    }
    assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
    loop {
        let mut pic = empty_picture();
        let r = unsafe { av2_get_picture(dec, &mut pic) };
        if r == AV2_EAGAIN {
            break;
        }
        assert_eq!(r, AV2_OK, "flush get: {}", err(dec));
        got.push((pic.pts, pic.user_data as usize, pic.order_hint));
        unsafe { av2_picture_unref(&mut pic) };
    }
    unsafe { av2_decoder_close(dec) };

    assert!(!got.is_empty(), "expected decoded pictures for {name}");
    for (p, tag, _oh) in &got {
        assert_ne!(*p, AV2_NOPTS_VALUE);
        assert_eq!(expected_by_pts.get(p), Some(tag), "pts/user_data mismatch for {name}");
    }
}

#[test]
fn pts_and_user_data_survive_reordering() {
    check_pts_reordering(0);
    if open(2).is_ok() {
        check_pts_reordering(2);
    }
}

#[test]
fn malformed_streams_never_crash_ffi() {
    let mut settings = Av2Settings {
        use_gpu: 0,
        gpu_name: ptr::null(),
        max_frame_pixels: 256 * 256,
        pack_8bit: 0,
    };
    let inputs: Vec<Vec<u8>> = vec![
        vec![],
        vec![0xff; 16],
        vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
        {
            let mut v = leb128_bytes(4);
            v.extend_from_slice(&[0x04, 0xde, 0xad, 0xbe]);
            v
        },
        make_sequence_header_obu(512, 512),
    ];
    for input in inputs {
        let mut dec = ptr::null_mut();
        settings.use_gpu = 0;
        assert_eq!(unsafe { av2_decoder_open(&mut dec, &settings) }, AV2_OK);
        if !input.is_empty() {
            let _ = unsafe { av2_send_data(dec, input.as_ptr(), input.len()) };
        }
        let _ = unsafe { av2_send_data(dec, ptr::null(), 0) };
        let mut pic = empty_picture();
        while unsafe { av2_get_picture(dec, &mut pic) } == AV2_OK {
            unsafe { av2_picture_unref(&mut pic) };
        }
        unsafe { av2_decoder_close(dec) };
    }
}

fn check_flush_reuse(use_gpu: i32) {
    let (name, expected) = reference(".").into_iter().next().unwrap();
    let data = std::fs::read(Path::new(DATA).join(format!("{name}.obu"))).unwrap();
    let expected = u64::from_str_radix(&expected, 16).unwrap();

    let dec = open(use_gpu).unwrap();
    let partial = (data.len() / 3).max(1);
    let _ = unsafe { av2_send_data(dec, data.as_ptr(), partial) };
    unsafe { av2_decoder_flush(dec) };
    let mut pic = empty_picture();
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_EAGAIN);

    let out = decode(dec, &data, 997).unwrap();
    unsafe { av2_decoder_close(dec) };
    assert_eq!(fnv1a(&out), expected, "flush reuse failed for {name} (use_gpu={use_gpu})");
}

#[test]
fn flush_resets_state_and_reuses_decoder() {
    check_flush_reuse(0);
    if open(2).is_ok() {
        check_flush_reuse(2);
    }
}

fn find_c_compiler() -> Option<std::path::PathBuf> {
    let candidates = ["gcc", "cc", r"C:\Strawberry\c\bin\gcc.exe"];
    for cand in candidates {
        if std::process::Command::new(cand)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(std::path::PathBuf::from(cand));
        }
    }
    None
}

#[test]
fn c_header_abi_matches_rust() {
    let Some(cc) = find_c_compiler() else {
        eprintln!("no C compiler found, skipping C ABI header check");
        return;
    };
    let include_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/include");
    let pid = std::process::id();
    let c_path = std::env::temp_dir().join(format!("av2_abi_check_{pid}.c"));
    let exe_name = if cfg!(windows) {
        format!("av2_abi_check_{pid}.exe")
    } else {
        format!("av2_abi_check_{pid}")
    };
    let exe_path = std::env::temp_dir().join(exe_name);

    let c_src = format!(
        r#"#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <av2.h>

int main(void) {{
    assert(AV2_PIXEL_LAYOUT_I400 == {i400});
    assert(AV2_PIXEL_LAYOUT_I420 == {i420});
    assert(AV2_PIXEL_LAYOUT_I422 == {i422});
    assert(AV2_PIXEL_LAYOUT_I444 == {i444});
    assert(AV2_OK == {ok});
    assert(AV2_EAGAIN == {eagain});
    assert(AV2_ERROR == {err});
    assert(AV2_NOPTS_VALUE == INT64_MIN);

    assert(sizeof(Av2Picture) == {pic_size});
    assert(offsetof(Av2Picture, data) == {pic_data});
    assert(offsetof(Av2Picture, stride) == {pic_stride});
    assert(offsetof(Av2Picture, width) == {pic_width});
    assert(offsetof(Av2Picture, height) == {pic_height});
    assert(offsetof(Av2Picture, coded_width) == {pic_coded_width});
    assert(offsetof(Av2Picture, coded_height) == {pic_coded_height});
    assert(offsetof(Av2Picture, bpc) == {pic_bpc});
    assert(offsetof(Av2Picture, layout) == {pic_layout});
    assert(offsetof(Av2Picture, order_hint) == {pic_order_hint});
    assert(offsetof(Av2Picture, internal) == {pic_internal});
    assert(offsetof(Av2Picture, pts) == {pic_pts});
    assert(offsetof(Av2Picture, user_data) == {pic_user_data});
    assert(offsetof(Av2Picture, color_primaries) == {pic_cp});
    assert(offsetof(Av2Picture, transfer_characteristics) == {pic_tc});
    assert(offsetof(Av2Picture, matrix_coefficients) == {pic_mc});
    assert(offsetof(Av2Picture, full_range) == {pic_fr});
    assert(offsetof(Av2Picture, sar_num) == {pic_sar_num});
    assert(offsetof(Av2Picture, sar_den) == {pic_sar_den});
    assert(offsetof(Av2Picture, time_scale) == {pic_time_scale});
    assert(offsetof(Av2Picture, tick_units) == {pic_tick_units});
    assert(offsetof(Av2Picture, sample_bytes) == {pic_sample_bytes});

    assert(sizeof(Av2Settings) == {set_size});
    assert(offsetof(Av2Settings, use_gpu) == {set_use_gpu});
    assert(offsetof(Av2Settings, gpu_name) == {set_gpu_name});
    assert(offsetof(Av2Settings, max_frame_pixels) == {set_max_pixels});
    assert(offsetof(Av2Settings, pack_8bit) == {set_pack_8bit});

    assert(sizeof(Av2EncoderSettings) == {eset_size});
    assert(offsetof(Av2EncoderSettings, width) == {eset_width});
    assert(offsetof(Av2EncoderSettings, height) == {eset_height});
    assert(offsetof(Av2EncoderSettings, qp) == {eset_qp});
    assert(offsetof(Av2EncoderSettings, keyint) == {eset_keyint});
    assert(offsetof(Av2EncoderSettings, use_gpu) == {eset_use_gpu});
    assert(offsetof(Av2EncoderSettings, gpu_name) == {eset_gpu_name});
    assert(offsetof(Av2EncoderSettings, group) == {eset_group});
    assert(offsetof(Av2EncoderSettings, fast) == {eset_fast});
    assert(offsetof(Av2EncoderSettings, bit_depth) == {eset_bit_depth});
    assert(offsetof(Av2EncoderSettings, coded_bit_depth) == {eset_coded_bits});

    assert(sizeof(Av2Packet) == {pkt_size});
    assert(offsetof(Av2Packet, data) == {pkt_data});
    assert(offsetof(Av2Packet, size) == {pkt_size_field});
    assert(offsetof(Av2Packet, pts) == {pkt_pts});
    assert(offsetof(Av2Packet, dts) == {pkt_dts});
    assert(offsetof(Av2Packet, is_keyframe) == {pkt_is_kf});
    assert(offsetof(Av2Packet, internal) == {pkt_internal});
    return 0;
}}
"#,
        i400 = av2::AV2_PIXEL_LAYOUT_I400,
        i420 = av2::AV2_PIXEL_LAYOUT_I420,
        i422 = av2::AV2_PIXEL_LAYOUT_I422,
        i444 = av2::AV2_PIXEL_LAYOUT_I444,
        ok = AV2_OK,
        eagain = AV2_EAGAIN,
        err = AV2_ERROR,
        pic_size = std::mem::size_of::<Av2Picture>(),
        pic_data = std::mem::offset_of!(Av2Picture, data),
        pic_stride = std::mem::offset_of!(Av2Picture, stride),
        pic_width = std::mem::offset_of!(Av2Picture, width),
        pic_height = std::mem::offset_of!(Av2Picture, height),
        pic_coded_width = std::mem::offset_of!(Av2Picture, coded_width),
        pic_coded_height = std::mem::offset_of!(Av2Picture, coded_height),
        pic_bpc = std::mem::offset_of!(Av2Picture, bpc),
        pic_layout = std::mem::offset_of!(Av2Picture, layout),
        pic_order_hint = std::mem::offset_of!(Av2Picture, order_hint),
        pic_internal = std::mem::offset_of!(Av2Picture, internal),
        pic_pts = std::mem::offset_of!(Av2Picture, pts),
        pic_user_data = std::mem::offset_of!(Av2Picture, user_data),
        pic_cp = std::mem::offset_of!(Av2Picture, color_primaries),
        pic_tc = std::mem::offset_of!(Av2Picture, transfer_characteristics),
        pic_mc = std::mem::offset_of!(Av2Picture, matrix_coefficients),
        pic_fr = std::mem::offset_of!(Av2Picture, full_range),
        pic_sar_num = std::mem::offset_of!(Av2Picture, sar_num),
        pic_sar_den = std::mem::offset_of!(Av2Picture, sar_den),
        pic_time_scale = std::mem::offset_of!(Av2Picture, time_scale),
        pic_tick_units = std::mem::offset_of!(Av2Picture, tick_units),
        pic_sample_bytes = std::mem::offset_of!(Av2Picture, sample_bytes),
        set_size = std::mem::size_of::<Av2Settings>(),
        set_use_gpu = std::mem::offset_of!(Av2Settings, use_gpu),
        set_gpu_name = std::mem::offset_of!(Av2Settings, gpu_name),
        set_max_pixels = std::mem::offset_of!(Av2Settings, max_frame_pixels),
        set_pack_8bit = std::mem::offset_of!(Av2Settings, pack_8bit),
        eset_size = std::mem::size_of::<Av2EncoderSettings>(),
        eset_width = std::mem::offset_of!(Av2EncoderSettings, width),
        eset_height = std::mem::offset_of!(Av2EncoderSettings, height),
        eset_qp = std::mem::offset_of!(Av2EncoderSettings, qp),
        eset_keyint = std::mem::offset_of!(Av2EncoderSettings, keyint),
        eset_use_gpu = std::mem::offset_of!(Av2EncoderSettings, use_gpu),
        eset_gpu_name = std::mem::offset_of!(Av2EncoderSettings, gpu_name),
        eset_group = std::mem::offset_of!(Av2EncoderSettings, group),
        eset_fast = std::mem::offset_of!(Av2EncoderSettings, fast),
        eset_bit_depth = std::mem::offset_of!(Av2EncoderSettings, bit_depth),
        eset_coded_bits = std::mem::offset_of!(Av2EncoderSettings, coded_bit_depth),
        pkt_size = std::mem::size_of::<Av2Packet>(),
        pkt_data = std::mem::offset_of!(Av2Packet, data),
        pkt_size_field = std::mem::offset_of!(Av2Packet, size),
        pkt_pts = std::mem::offset_of!(Av2Packet, pts),
        pkt_dts = std::mem::offset_of!(Av2Packet, dts),
        pkt_is_kf = std::mem::offset_of!(Av2Packet, is_keyframe),
        pkt_internal = std::mem::offset_of!(Av2Packet, internal),
    );
    std::fs::write(&c_path, c_src).unwrap();
    let compile = std::process::Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I", include_dir])
        .arg(&c_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap();
    let run = if compile.status.success() {
        Some(std::process::Command::new(&exe_path).output().unwrap())
    } else {
        None
    };
    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&exe_path);
    assert!(
        compile.status.success(),
        "C compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = run.unwrap();
    assert!(run.status.success(), "ABI check failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn content_interpretation_sets_picture_color() {
    // OBU_CONTENT_INTERPRETATION: progressive(1), color_desc=1, csp=0, sar=1, timing=1,
    // reserved=0, rice_golomb(k=2) value 2 (BT.2100 PQ: 9, 16, 9), full_range=1,
    // sar_idc=14 (4:3), timing 30000/1001, ext=0, trailing=1.
    let mut b = TestBits::default();
    b.f(2, 1); // scan_type_idc
    b.flag(true); // color_description_present_flag
    b.flag(false); // chroma_sample_position_present_flag
    b.flag(true); // aspect_ratio_info_present_flag
    b.flag(true); // timing_info_present_flag
    b.f(2, 0); // reserved
    b.flag(false); // rice2 quotient 0
    b.f(2, 2); // rice2 remainder 2 -> idc = 2 (BT.2100 PQ)
    b.flag(true); // full_range
    b.f(8, 14); // sar_idc = 14 -> 4:3
    b.f(32, 1001); // num_units_in_display_tick
    b.f(32, 30000); // time_scale
    b.flag(false); // num_ticks_per_elemental_duration absent
    b.flag(false); // extension_present
    b.trailing_bits();

    let mut obu = Vec::with_capacity(1 + b.bytes.len());
    obu.push(0x60); // extension=0, obu_type=ContentInterpretation(24), tlayer_id=0
    obu.extend_from_slice(&b.bytes);
    let mut stream = leb128_bytes(obu.len());
    stream.extend_from_slice(&obu);

    let (name, _) = reference(".").into_iter().next().unwrap();
    stream.extend_from_slice(&std::fs::read(Path::new(DATA).join(format!("{name}.obu"))).unwrap());

    let dec = open(0).unwrap();
    assert_eq!(unsafe { av2_send_data(dec, stream.as_ptr(), stream.len()) }, AV2_OK);
    assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
    let mut pic = empty_picture();
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_OK);
    assert_eq!(pic.color_primaries, 9);
    assert_eq!(pic.transfer_characteristics, 16);
    assert_eq!(pic.matrix_coefficients, 9);
    assert_eq!(pic.full_range, 1);
    assert_eq!((pic.sar_num, pic.sar_den), (4, 3));
    assert_eq!((pic.time_scale, pic.tick_units), (30000, 1001));
    unsafe {
        av2_picture_unref(&mut pic);
        av2_decoder_close(dec);
    }
}

fn rewrite_seq_bit_depth_12(stream: &[u8]) -> Vec<u8> {
    use av2_bitstream::{BitReader, ObuIter, ObuType, write_obu};
    let mut out = Vec::with_capacity(stream.len() + 2);
    for obu in ObuIter::new(stream) {
        let obu = obu.unwrap();
        if obu.header.obu_type != ObuType::SequenceHeader {
            out.extend(write_obu(obu.header.obu_type, obu.payload));
            continue;
        }
        let mut r = BitReader::new(obu.payload);
        let _seq_header_id = r.uvlc().unwrap();
        let _profile_idc = r.f(5).unwrap();
        let single = r.flag().unwrap();
        let level_idx = r.f(5).unwrap();
        if level_idx > 3 && !single {
            let _tier = r.flag().unwrap();
        }
        let _chroma_idc = r.uvlc().unwrap();
        let idc_start = r.position();
        let _old_idc = r.uvlc().unwrap();
        let idc_end = r.position();

        let mut bits = Vec::new();
        let mut reader = BitReader::new(obu.payload);
        for _ in 0..idc_start {
            bits.push(reader.flag().unwrap());
        }
        bits.extend([false, true, true]); // uvlc(2) = 011
        reader.skip(idc_end - idc_start).unwrap();
        while reader.remaining() > 0 {
            bits.push(reader.flag().unwrap());
        }
        while bits.last() == Some(&false) {
            bits.pop();
        }
        while !bits.len().is_multiple_of(8) {
            bits.push(false);
        }
        let mut payload = vec![0u8; bits.len() / 8];
        for (i, b) in bits.into_iter().enumerate() {
            if b {
                payload[i / 8] |= 1 << (7 - i % 8);
            }
        }
        out.extend(write_obu(ObuType::SequenceHeader, &payload));
    }
    out
}

#[test]
fn twelve_bit_and_picture_outlives_decoder() {
    let data = rewrite_seq_bit_depth_12(&std::fs::read(Path::new(DATA).join("10bit.obu")).unwrap());
    let dec = open(0).unwrap();
    let cpu_raw = decode(dec, &data, 4096).unwrap();
    unsafe { av2_decoder_close(dec) };

    let dec = open(0).unwrap();
    assert_eq!(unsafe { av2_send_data(dec, data.as_ptr(), data.len()) }, AV2_OK);
    assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
    let mut pic = empty_picture();
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_OK);
    assert_eq!(pic.bpc, 12);
    // Close decoder before unref'ing picture to verify borrowed memory stays valid.
    unsafe { av2_decoder_close(dec) };
    let mut bytes = Vec::new();
    unsafe {
        raw_bytes(&pic, &mut bytes);
        av2_picture_unref(&mut pic);
    }
    assert_eq!(bytes, cpu_raw);

    if let Ok(gpu_dec) = open(2) {
        assert_eq!(unsafe { av2_send_data(gpu_dec, data.as_ptr(), data.len()) }, AV2_OK);
        assert_eq!(unsafe { av2_send_data(gpu_dec, ptr::null(), 0) }, AV2_OK);
        let mut gpic = empty_picture();
        assert_eq!(unsafe { av2_get_picture(gpu_dec, &mut gpic) }, AV2_OK);
        assert_eq!(gpic.bpc, 12);
        // Close GPU decoder before reading and unref'ing pooled HostPicture.
        unsafe { av2_decoder_close(gpu_dec) };
        let mut gbytes = Vec::new();
        unsafe {
            raw_bytes(&gpic, &mut gbytes);
            av2_picture_unref(&mut gpic);
        }
        assert_eq!(gbytes, cpu_raw);
    }
}

#[test]
fn pack_8bit_matches_u16_cpu_and_gpu() {
    let cases = [(".", "coarse"), ("inter", "coarse"), (".", "10bit")];
    let check_backend = |use_gpu: i32| {
        for (dir, name) in cases {
            let expected = reference(dir)
                .into_iter()
                .find(|(n, _)| n == name)
                .map(|(_, h)| u64::from_str_radix(&h, 16).unwrap())
                .unwrap();
            let data =
                std::fs::read(Path::new(DATA).join(dir).join(format!("{name}.obu"))).unwrap();
            let dec = open_packed(use_gpu).unwrap();
            let mut out = Vec::new();
            let mut pictures = 0usize;
            assert_eq!(unsafe { av2_send_data(dec, data.as_ptr(), data.len()) }, AV2_OK);
            assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
            loop {
                let mut pic = empty_picture();
                let r = unsafe { av2_get_picture(dec, &mut pic) };
                if r == AV2_EAGAIN {
                    break;
                }
                assert_eq!(r, AV2_OK, "get: {}", err(dec));
                let expected_sb = if pic.bpc <= 8 { 1 } else { 2 };
                assert_eq!(pic.sample_bytes, expected_sb, "{dir}/{name} (use_gpu={use_gpu})");
                unsafe {
                    raw_bytes(&pic, &mut out);
                    av2_picture_unref(&mut pic);
                }
                pictures += 1;
            }
            unsafe { av2_decoder_close(dec) };
            assert!(pictures > 0);
            assert_eq!(fnv1a(&out), expected, "{dir}/{name} packed (use_gpu={use_gpu})");
        }
    };
    check_backend(0);
    if open(2).is_ok() {
        check_backend(2);
    }
}

#[cfg(feature = "encoder")]
#[test]
fn encoder_roundtrip_cpu_and_gpu() {
    let has_gpu = open(2).is_ok();
    for (width, height) in [(128usize, 128usize), (160, 100), (75, 53)] {
        let encode_all = |use_gpu: i32| -> Vec<Vec<u8>> {
            let mut settings = MaybeUninit::<Av2EncoderSettings>::uninit();
            unsafe { av2_default_encoder_settings(settings.as_mut_ptr()) };
            let mut settings = unsafe { settings.assume_init() };
            settings.width = width as i32;
            settings.height = height as i32;
            settings.qp = 110;
            settings.keyint = 10;
            settings.use_gpu = use_gpu;
            let mut enc = ptr::null_mut::<Av2Encoder>();
            assert_eq!(unsafe { av2_encoder_open(&mut enc, &settings) }, AV2_OK);
            let mut packets = Vec::new();
            for f in 0..4usize {
                let y: Vec<u8> = (0..width * height)
                    .map(|i| (((i % width) * 2 + i / width + f * 4) & 0xff) as u8)
                    .collect();
                let u = vec![128u8; (width.div_ceil(2)) * (height.div_ceil(2))];
                let v = vec![128u8; (width.div_ceil(2)) * (height.div_ceil(2))];
                let mut pkt = MaybeUninit::<Av2Packet>::uninit();
                let pts = (f as i64) * 1000;
                let r = unsafe {
                    av2_encoder_encode_i420(
                        enc,
                        y.as_ptr(),
                        width as isize,
                        u.as_ptr(),
                        (width.div_ceil(2)) as isize,
                        v.as_ptr(),
                        (width.div_ceil(2)) as isize,
                        pts,
                        0,
                        pkt.as_mut_ptr(),
                    )
                };
                if r != AV2_OK {
                    let msg = unsafe {
                        let p = av2_encoder_last_error(enc);
                        if p.is_null() {
                            "unknown".to_string()
                        } else {
                            CStr::from_ptr(p).to_string_lossy().into_owned()
                        }
                    };
                    panic!("encode failed ({width}x{height} f={f} gpu={use_gpu}): {msg}");
                }
                let mut pkt = unsafe { pkt.assume_init() };
                assert_eq!(pkt.pts, pts);
                assert_eq!(pkt.is_keyframe, i32::from(f == 0));
                assert!(pkt.size > 0 && !pkt.data.is_null());
                let bytes = unsafe { std::slice::from_raw_parts(pkt.data, pkt.size) }.to_vec();
                unsafe { av2_packet_unref(&mut pkt) };
                packets.push(bytes);
            }
            unsafe { av2_encoder_close(enc) };
            packets
        };

        // The GPU plans the blocks, so the streams differ.
        for use_gpu in [0, 2] {
            if use_gpu == 2 && !has_gpu {
                continue;
            }
            let packets = encode_all(use_gpu);

            // Decode through Av2Decoder (packed 8-bit) and check count, dimensions, and PTS.
            let dec = open_packed(0).unwrap();
            let mut pts_list = Vec::new();
            for (i, pkt) in packets.iter().enumerate() {
                let pts = (i as i64) * 1000;
                assert_eq!(
                    unsafe {
                        av2_send_data_with_pts(dec, pkt.as_ptr(), pkt.len(), pts, ptr::null_mut())
                    },
                    AV2_OK
                );
                loop {
                    let mut pic = empty_picture();
                    let r = unsafe { av2_get_picture(dec, &mut pic) };
                    if r == AV2_EAGAIN {
                        break;
                    }
                    assert_eq!(r, AV2_OK, "decode: {}", err(dec));
                    assert_eq!((pic.width as usize, pic.height as usize), (width, height));
                    assert_eq!(pic.sample_bytes, 1);
                    pts_list.push(pic.pts);
                    unsafe { av2_picture_unref(&mut pic) };
                }
            }
            assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
            loop {
                let mut pic = empty_picture();
                let r = unsafe { av2_get_picture(dec, &mut pic) };
                if r == AV2_EAGAIN {
                    break;
                }
                assert_eq!(r, AV2_OK);
                assert_eq!((pic.width as usize, pic.height as usize), (width, height));
                assert_eq!(pic.sample_bytes, 1);
                pts_list.push(pic.pts);
                unsafe { av2_picture_unref(&mut pic) };
            }
            unsafe { av2_decoder_close(dec) };
            assert_eq!(pts_list, vec![0, 1000, 2000, 3000], "PTS mismatch for {width}x{height}");
        }
    }
}

#[cfg(feature = "encoder")]
#[test]
fn encoder_groups_have_timestamps() {
    const COUNT: usize = 21;
    const FORCED: usize = 11;
    let pts_of = |i: usize| 500 + 40 * i as i64;
    for (group, keyint, use_gpu, fast) in
        [(1, 0, 0, 0), (2, 9, 0, 0), (3, 0, 0, 0), (8, 0, 1, 1), (11, 7, 0, 0), (16, 0, 1, 0)]
    {
        let mut settings = MaybeUninit::<Av2EncoderSettings>::uninit();
        unsafe { av2_default_encoder_settings(settings.as_mut_ptr()) };
        let mut settings = unsafe { settings.assume_init() };
        (settings.width, settings.height) = (64, 64);
        (settings.group, settings.keyint) = (group, keyint);
        (settings.use_gpu, settings.fast) = (use_gpu, fast);
        let mut enc = ptr::null_mut::<Av2Encoder>();
        assert_eq!(unsafe { av2_encoder_open(&mut enc, &settings) }, AV2_OK);
        let dec = open_packed(0).unwrap();
        let (mut shown, mut keys, mut last) = (Vec::new(), Vec::new(), i64::MIN);
        let mut show = || loop {
            let mut pic = empty_picture();
            if unsafe { av2_get_picture(dec, &mut pic) } != AV2_OK {
                break;
            }
            shown.push(pic.pts);
            unsafe { av2_picture_unref(&mut pic) };
        };
        for i in 0..=COUNT {
            let y: Vec<u8> = (0..64 * 64).map(|at| (at % 64 * 2 + at / 64 + i * 4) as u8).collect();
            let c = [128u8; 32 * 32];
            let (y, c) = (y.as_ptr(), c.as_ptr());
            let force = (i == FORCED).into();
            let result = unsafe {
                if i < COUNT {
                    av2_encoder_send_i420(enc, y, 64, c, 32, c, 32, pts_of(i), force)
                } else {
                    av2_encoder_finish(enc)
                }
            };
            assert_eq!(result, AV2_OK);
            loop {
                let mut pkt = MaybeUninit::<Av2Packet>::uninit();
                let result = unsafe { av2_encoder_receive_packet(enc, pkt.as_mut_ptr()) };
                if result == AV2_EAGAIN {
                    break;
                }
                assert_eq!(result, AV2_OK);
                let mut pkt = unsafe { pkt.assume_init() };
                assert!(last < pkt.dts && pkt.dts <= pkt.pts, "{last} {} {}", pkt.dts, pkt.pts);
                last = pkt.dts;
                if pkt.is_keyframe == 1 {
                    keys.push(pkt.pts);
                }
                let (data, size) = (pkt.data, pkt.size);
                let result =
                    unsafe { av2_send_data_with_pts(dec, data, size, pkt.pts, ptr::null_mut()) };
                assert_eq!(result, AV2_OK);
                unsafe { av2_packet_unref(&mut pkt) };
                show();
            }
        }
        assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
        show();
        unsafe { av2_decoder_close(dec) };
        unsafe { av2_encoder_close(enc) };
        assert_eq!(shown, (0..COUNT).map(pts_of).collect::<Vec<_>>(), "groups of {group}");
        let is_key = |&i: &usize| match (i, i.checked_sub(FORCED).unwrap_or(i), keyint as usize) {
            (0 | FORCED, ..) => true,
            (_, _, 0) => false,
            (_, after, interval) => after % interval == 0,
        };
        assert_eq!(keys, (0..COUNT).filter(is_key).map(pts_of).collect::<Vec<_>>());
    }
}

#[cfg(feature = "encoder")]
#[test]
fn encoder_codes_ten_bits() {
    let luma: Vec<u16> = (0..64 * 64).map(|at| (at % 64 * 11 + at / 64 * 5) as u16 & !3).collect();
    let bytes_of = |samples: &[u16], bits: i32| -> Vec<u8> {
        match bits {
            8 => samples.iter().map(|v| (v >> 2) as u8).collect(),
            _ => samples.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        }
    };
    let mut streams = Vec::new();
    for bit_depth in [8, 10] {
        let mut settings = MaybeUninit::<Av2EncoderSettings>::uninit();
        unsafe { av2_default_encoder_settings(settings.as_mut_ptr()) };
        let mut settings = unsafe { settings.assume_init() };
        (settings.width, settings.height, settings.qp) = (64, 64, 40);
        (settings.bit_depth, settings.coded_bit_depth, settings.use_gpu) = (bit_depth, 10, 0);
        let mut enc = ptr::null_mut::<Av2Encoder>();
        assert_eq!(unsafe { av2_encoder_open(&mut enc, &settings) }, AV2_OK);
        let (y, c) = (bytes_of(&luma, bit_depth), bytes_of(&[700; 32 * 32], bit_depth));
        let (y, c) = (y.as_ptr(), c.as_ptr());
        let bytes = if bit_depth == 8 { 1 } else { 2 };
        let mut pkt = MaybeUninit::<Av2Packet>::uninit();
        let mut encode = |w: isize| unsafe {
            let pkt = pkt.as_mut_ptr();
            av2_encoder_encode_i420(enc, y, w, c, 32 * bytes, c, 32 * bytes, 0, 0, pkt)
        };
        assert_eq!(encode(64 * bytes - 1), AV2_ERROR);
        assert_eq!(encode(64 * bytes), AV2_OK);
        let mut pkt = unsafe { pkt.assume_init() };
        streams.push(unsafe { std::slice::from_raw_parts(pkt.data, pkt.size) }.to_vec());
        unsafe { av2_packet_unref(&mut pkt) };
        unsafe { av2_encoder_close(enc) };
    }
    assert!(streams[0] == streams[1]);
    let dec = open(0).unwrap();
    assert_eq!(unsafe { av2_send_data(dec, streams[0].as_ptr(), streams[0].len()) }, AV2_OK);
    assert_eq!(unsafe { av2_send_data(dec, ptr::null(), 0) }, AV2_OK);
    let mut pic = empty_picture();
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_OK);
    assert_eq!((pic.bpc, pic.sample_bytes), (10, 2));
    for (i, row) in luma.chunks(64).enumerate() {
        let at = i as isize * pic.stride[0];
        let shown = unsafe { std::slice::from_raw_parts(pic.data[0].cast::<u16>().offset(at), 64) };
        assert!(row.iter().zip(shown).all(|(a, b)| a.abs_diff(*b) < 24), "row {i}");
    }
    unsafe { av2_picture_unref(&mut pic) };
    unsafe { av2_decoder_close(dec) };
}

#[cfg(not(feature = "encoder"))]
#[test]
fn encoder_open_fails_without_encoder_feature() {
    let mut settings = MaybeUninit::<Av2EncoderSettings>::uninit();
    unsafe { av2_default_encoder_settings(settings.as_mut_ptr()) };
    let mut settings = unsafe { settings.assume_init() };
    settings.width = 128;
    settings.height = 128;
    let mut enc = std::ptr::dangling_mut::<Av2Encoder>();
    assert_eq!(unsafe { av2_encoder_open(&mut enc, &settings) }, AV2_ERROR);
    assert!(enc.is_null());
}

#[test]
fn ivf_and_midstream_flush_resilience() {
    use av2_bitstream::parse_ivf;
    // Truncated / malformed IVF headers must error cleanly.
    let bad_ivf: [&[u8]; 3] = [
        b"DKIF",
        b"DKIF\x00\x00\x20\x00AV02\x00\x01\x00\x01\x19\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff",
        b"DKIF\x00\x00\x20\x00AV02\x40\x00\x40\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04",
    ];
    for input in bad_ivf {
        let _ = parse_ivf(input);
    }

    // Exercise deterministic bit flips + mid-stream flush across packed & unpacked modes.
    let base = std::fs::read(Path::new(DATA).join("coarse.obu")).unwrap();
    for pack_8bit in [0, 1] {
        let settings = Av2Settings {
            use_gpu: 0,
            gpu_name: ptr::null(),
            max_frame_pixels: 256 * 256,
            pack_8bit,
        };
        let mut dec = ptr::null_mut();
        assert_eq!(unsafe { av2_decoder_open(&mut dec, &settings) }, AV2_OK);
        for step in 0..base.len() {
            let mut mutated = base.clone();
            mutated[step] ^= 0x55;
            let mid = mutated.len() / 2;
            let _ = unsafe {
                av2_send_data_with_pts(dec, mutated[..mid].as_ptr(), mid, 10, ptr::null_mut())
            };
            unsafe { av2_decoder_flush(dec) };
            let _ = unsafe {
                av2_send_data_with_pts(
                    dec,
                    mutated[mid..].as_ptr(),
                    mutated.len() - mid,
                    20,
                    ptr::null_mut(),
                )
            };
            let _ = unsafe { av2_send_data(dec, ptr::null(), 0) };
            let mut pic = empty_picture();
            while unsafe { av2_get_picture(dec, &mut pic) } == AV2_OK {
                assert!(pic.sample_bytes == 1 || pic.sample_bytes == 2);
                unsafe { av2_picture_unref(&mut pic) };
            }
            unsafe { av2_decoder_flush(dec) };
        }
        unsafe { av2_decoder_close(dec) };
    }
}
