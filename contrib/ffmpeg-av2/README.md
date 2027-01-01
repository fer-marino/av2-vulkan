# FFmpeg integration for av2-vulkan

`libav2dec.c` and `libav2enc.c` are FFmpeg `FFCodec` wrappers for AV2 using the
`av2-vulkan` C library (`crates/av2-ffi`, header `crates/av2-ffi/include/av2.h`).

- `libav2dec.c` (modeled on FFmpeg's `libavcodec/libdav1d.c`): supports both GPU
  (Vulkan compute) and CPU backends, requests packed 8-bit readback (`pack_8bit = 1`,
  using `Downloader::start` to halve PCIe bandwidth for 8-bit streams while keeping
  10/12-bit at 16-bit), hands frames to FFmpeg zero-copy via `AVBufferRef`
  (`AV_BUFFER_FLAG_READONLY`), preserves PTS across frame reordering via
  `av2_send_data_with_pts`, propagates CICP color metadata and SAR, supports
  8/10/12-bit layouts, and keeps the Vulkan context warm across seeks via
  `av2_decoder_flush`.
- `libav2enc.c`: wraps `av2_encoder_*` for YUV 4:2:0 encoding with 8 or 10 bits. The motion search runs
  on the GPU if there is one, everything else on the CPU. Any picture size works.

This directory includes:
- `libav2dec.c` — `FFCodec` decoder wrapper.
- `libav2enc.c` — `FFCodec` encoder wrapper.
- `ffmpeg-7.1-av2.patch` — patch for FFmpeg `release/7.1` adding `AV_CODEC_ID_AV2`,
  `AV02` IVF tags, the Temporal-Unit-framed `av2obu` demuxer (grouping by
  `TemporalDelimiter` or frame/sequence boundaries with keyframe flags), the
  `av2obu` muxer, and `configure` / `Makefile` / `allcodecs.c` wiring.
- `build-ffmpeg.sh` — builds `av2-ffi`, clones/patches FFmpeg 7.1 into
  `target/ffmpeg`, and compiles `ffmpeg` / `ffprobe` (Linux and Windows MinGW-w64).

Verified against a real FFmpeg 7.1 build (Strawberry MinGW-w64 GCC on Windows):
- Decoding bit-exact vs `av2dec`/`av2dec-gpu` on `coarse.obu` (CPU & GPU),
  `10bit.obu` (CPU & GPU), and 1080p `clips/tears1080.obu` (33 shown frames on GPU
  and remuxed `AV02` IVF).
- Encoding to `.ivf` and `.obu` and decoding again (8 bit, 640x384 and 130x98, on Linux):
  FFmpeg on the CPU and on lavapipe, and `avmdec` give the same pictures. The stream is the
  one of `av2enc`.
- Groups of 1, 3, 8 and 16 pictures, and forced key frames, in IVF. Groups of 8 also in Matroska and
  raw `.obu`. Those two keep no presentation times, so the decoder gives the pictures the times of
  the packets in order.
- IVF packets have no keyframe flags yet, because FFmpeg has no AV2 parser.

## 1. Automated build (FFmpeg 7.1)

```sh
bash contrib/ffmpeg-av2/build-ffmpeg.sh
```

Produces `target/ffmpeg/ffmpeg` (or `ffmpeg.exe` with `av2.dll` next to it).

## 2. Manual installation / integration

```sh
cargo build --release -p av2-ffi
```

Produces `libav2.so` / `av2.dll` and `libav2.a` / `av2.lib` under
`target/release/`, with header `crates/av2-ffi/include/av2.h`, Windows export
list `crates/av2-ffi/av2.def`, and pkg-config template `crates/av2-ffi/av2.pc.in`.

Install into a prefix (e.g. `/usr/local`), apply `ffmpeg-7.1-av2.patch`, and copy
`libav2dec.c` and `libav2enc.c` into `libavcodec/`. Configure FFmpeg with
`--enable-libav2` and build.

## 3. Usage

```sh
# Decode raw .obu (use -fps_mode passthrough for streams with B-frame reordering
# because raw .obu carries no container timestamps)
ffmpeg -f av2obu -c:v libav2 -i input.obu -fps_mode passthrough output.y4m

# Force CPU or pick a specific Vulkan device, with a custom pixel limit
ffmpeg -f av2obu -c:v libav2 -gpu 0 -i input.obu -fps_mode passthrough output.y4m
ffmpeg -f av2obu -c:v libav2 -gpu 2 -gpu_name "7900" -max_frame_pixels 33177600 -i input.obu -fps_mode passthrough output.y4m

# IVF containers carrying AV02 work directly
ffmpeg -c:v libav2 -i input.ivf output.y4m

# Remux raw .obu <-> .ivf without re-encoding
ffmpeg -f av2obu -i input.obu -c:v copy output.ivf

# Encode YUV 4:2:0 to AV2 in IVF or raw .obu
ffmpeg -i input.mp4 -c:v libav2 -qp 120 -an output.ivf
ffmpeg -i input.mp4 -vf "scale=1280:704,format=yuv420p" -c:v libav2 -qp 120 -an -f av2obu output.obu
```

### Decoder options

| Option | Default | Description |
| --- | --- | --- |
| `gpu` | `1` | `0`: CPU only, `1`: GPU if available else CPU, `2`: GPU only |
| `gpu_name` | `NULL` | Only use a Vulkan device whose name contains this substring |
| `max_frame_pixels` | `0` | Maximum allowed luma pixels per frame (`0` = library default) |

### Encoder options

| Option | Default | Description |
| --- | --- | --- |
| `qp` | `120` | Quantizer index (`1..=255`), more is smaller and worse |
| `group` | `16` | Pictures coded together (`1..=16`). More take less data and less time, `1` has no delay |
| `fast` | `1` | `1`: let the GPU decide more, which takes less than half of the time and a few percent more data. Without a GPU it changes nothing |
| `bits` | `10` | Bits of each sample in the stream. Input with 8 bits takes 5 to 7% less data with `10`, but is then decoded as `yuv420p10`. `8` keeps `yuv420p`, which is better if the pictures are converted to it in the end: with `-pix_fmt yuv420p` FFmpeg dithers, and that loses about half of the gain for luma and more than all of it for chroma |
| `gpu` | `1` | `0`: CPU only, `1`: GPU if available else CPU, `2`: GPU only |
| `gpu_name` | `NULL` | Only use a Vulkan device whose name contains this substring |
| `-g` | `240` | Most pictures from one key frame to the next; if more than 8, there is also one where a scene begins. Fewer make it faster to jump to a place, but take more data |

The same `qp` gives better pictures and larger files with groups: for one film clip 4.6 dB more with
groups of 8 than with single pictures, for 1.9 times the size. Take a higher `qp` for the same size.
