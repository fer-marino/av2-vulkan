# av2-vulkan

An AV2 video codec in Rust, with reconstruction in Vulkan compute shaders.
It targets the [AV2 v1.0.0 specification](https://av2.aomedia.org/). The decoder
came first. The encoder uses its parser and its reconstruction.

**Status: early work. It decodes key frames and inter frames, on the CPU or with all
sample work on the GPU. There is a C library, a demo player (`av2play`) and a VLC module
patch; speed is still to be worked on.**

| Part | State |
| --- | --- |
| Headers, symbol decoding, block parsing | done, except for user-defined quantizer matrices |
| Motion vectors | done, on the CPU |
| Prediction, transforms and in-loop filters on the CPU | done, bit-exact with the reference decoder |
| Prediction, transforms and in-loop filters on the GPU | done, bit-exact with the CPU decoder |
| Film grain | bit-exact with AVM, on the CPU and the GPU |
| Encoder | key frames and inter frames with up to two references per block, in or out of order, 8 and 10 bit, any size; mostly on the CPU so far (see docs/encoder.md) |

"Bit-exact" means that every sample matches AVM v1.0.0 on the test streams.
These cover 8 and 10 bit, 4:0:0 to 4:4:4, lossless, screen content, tiles,
scaled references, and all prediction tools for inter blocks.

## Layout

- `crates/av2-bitstream`: parses headers and tile data. No unsafe code except for the
  SSE2 instructions of its symbol decoder on x86-64, where SSE2 is part of the baseline.
- `crates/av2-dsp`: scalar kernels that follow the specification literally. They
  are the model that the shaders are tested against.
- `crates/av2-decoder`: the CPU decoder, which is the model for the GPU decoder.
  It is written for clarity, not speed.
- `crates/av2-gpu`: Vulkan device handling and compute stages.
- `crates/av2-ffi`: C API for the decoder (dav1d-style) and encoder, as `av2.dll` /
  `libav2.so` / `libav2.a`; header in `crates/av2-ffi/include/av2.h`, pkg-config
  template in `crates/av2-ffi/av2.pc.in`.
- `crates/av2-player`: `av2play`, a minimal windowed player (winit + Vulkan swapchain,
  zero-copy shared GPU device by default).
- `crates/av2-encoder`: the encoder (`av2enc`), see docs/encoder.md.
- `contrib/vlc-av2`: a VLC codec module patch, modeled on VLC's dav1d module.
- `contrib/ffmpeg-av2`: FFmpeg `FFCodec` decoder (`libav2dec.c`, zero-copy
  `AVBufferRef` + packed 8-bit) and encoder (`libav2enc.c`) wrappers, plus a
  TU-framed `av2obu` demuxer/muxer patch for FFmpeg 7.1.
- `fuzz`: standalone libFuzzer harness (`parse_stream` with IVF framing, and
  `ffi_decode` with `pack_8bit` toggling and mid-stream flush).
- `docs/architecture.md`: what runs where, and why.
- `docs/encoder.md`: how the encoder drives the bitstream parser, and its benchmarks.
- `tools`: generators for tables and reference test data.

## Build and test

Needs Rust 1.95+ (`rust-version` in `Cargo.toml`; Cargo refuses older toolchains) and,
for the GPU tests, a Vulkan 1.3 driver. A software driver such as
lavapipe (`mesa-vulkan-drivers`) is enough to check correctness.

The x86-64 targets are built for x86-64-v3 (`.cargo/config.toml`): the binaries need
AVX2, BMI and FMA, which every x86-64 processor since about 2013 (Intel) or 2017 (AMD)
has, and the parser and the DSP kernels are noticeably faster with them. A `RUSTFLAGS`
environment variable replaces these flags.

    cargo test --workspace

To decode a stream (`.obu` or `.ivf`) to raw planar video or YUV4MPEG2 (`.y4m`):

    cargo run --release --bin av2dec -- input.obu output.yuv
    cargo run --release --bin av2dec -- input.ivf output.y4m --info
    cargo run --release --bin av2dec-gpu -- input.obu - --y4m | mpv -

Both CLIs support `--y4m` (auto-enabled for `.y4m` outputs), `-` for stdout, `--null`
to discard output, and `--info` for a summary on stderr; `av2dec-gpu` also takes
`--gpu <name>`.

- `AV2_GPU=<text>` selects the device whose name contains the text.
- `AV2_WAIT=0` or `1` selects how blocks wait for their neighbours, see the prediction
  stage in docs/architecture.md.
- `AV2_VALIDATION=1` enables the Khronos validation layer.

`glslangValidator` is used if installed; otherwise the build uses the checked-in
SPIR-V. Prebuilt Windows binaries are on the glslang GitHub releases (`glslang.exe`
in `bin`, which the build finds through `GLSLANG`). After a shader change, update
those files too:

    cd crates/av2-gpu/shaders
    for s in *.comp; do glslangValidator -V --target-env vulkan1.3 $s -o ${s%.comp}.spv; done

To time the decoding of a stream, encode a large clip and run the benchmark:

    cargo run --release -p av2-decoder --example test_clip -- 3840 2160 10 clip.y4m 4
    avmenc --obu --cpu-used=9 --end-usage=q --qp=120 clip.y4m -o clip.obu
    cargo run --release -p av2-gpu --example bench_decode -- clip.obu

`bench_decode` checks every frame against the CPU decoder before it times; `thr` with
the same argument gives the throughput alone in a few seconds.

To encode a Y4M file with 4:2:0 chroma, here 10 frames with a quantizer index of 120:

    cargo run --release --bin av2enc -- input.y4m out.obu 120 10

Verify the output decodes identically everywhere:

    cargo run --release --bin av2dec -- out.obu out.yuv
    avmdec --rawvideo -o out-avm.yuv out.obu   # AVM v1.0.0, see docs/encoder.md

`AV2_ENC_GPU=1` plans the blocks of a picture on the GPU, for about 3% more data. How it works and how good it is:
docs/encoder.md.

## Library API and player

- `cargo build --release -p av2-ffi` builds a C library with a dav1d-style decoder API
  and a YUV 4:2:0 encoder API for 8 and 10 bits (`crates/av2-ffi/include/av2.h`,
  `crates/av2-ffi/av2.pc.in`): `av2_default_settings`, `av2_decoder_open`,
  `av2_send_data`, `av2_send_data_with_pts`, `av2_get_picture`, `av2_picture_unref`,
  `av2_decoder_flush`, `av2_decoder_close`, plus `av2_default_encoder_settings`,
  `av2_encoder_open`, `av2_encoder_encode_i420` or, for groups of pictures,
  `av2_encoder_send_i420`, `av2_encoder_receive_packet` and `av2_encoder_finish`,
  `av2_packet_unref`, `av2_encoder_close`, `av2_encoder_last_error`. `Av2Settings` supports `use_gpu`,
  `gpu_name`, `max_frame_pixels` (`0` = default 16384×9216), and `pack_8bit` (using
  pooled async GPU readback via `Downloader::start` / `Downloader::start_u16`);
  `Av2Picture` exposes `sample_bytes` (`1` or `2`), `order_hint`, `pts`, `user_data`,
  CICP color fields (`color_primaries`, `transfer_characteristics`,
  `matrix_coefficients`, `full_range`), SAR (`sar_num`/`sar_den`), and timing
  (`time_scale`/`tick_units`).
- `cargo run --release -p av2-player -- clips/tears1080.obu` plays `.obu` or `.ivf`
  streams in a window using single-device zero-copy GPU presentation, SAR-aware
  letterboxing, pause/resize redraw, BT.601 / BT.709 / BT.2020 / Identity / full-range
  color conversion, and HDR PQ/HLG tone-mapping with BT.2020→BT.709 gamut mapping.
  Auto-detects frame rate from `--fps`, IVF headers, or `ContentInterpretation` timing
  OBUs (default 25 fps). Supports `--fps N`, `--cpu`, `--loop`, `--uncapped`,
  `--gpu <name>`, Space to pause/resume, `.`/Right to step one frame while paused,
  Left/Home to seek to the previous keyframe/start, `R` to restart, `S` to save the
  current frame as PPM, `F`/`F11` to toggle fullscreen, and Q/Esc to quit.
- `contrib/vlc-av2/` has a VLC codec module (`av2.c`) and `contrib/ffmpeg-av2/` has an
  FFmpeg decoder wrapper (`libav2dec.c`) plus `ffmpeg-7.1-av2.patch` and
  `build-ffmpeg.sh`. Both support 8/10/12-bit layouts, preserve PTS, CICP color
  metadata, and SAR, and reuse the Vulkan context via `av2_decoder_flush`.
  `tools/check-contrib.sh` syntax-checks both plugins and runs a C linkage smoke test
  against `libav2`; `libav2dec.c` is also built and verified bit-exact inside FFmpeg 7.1.

## Performance

Decode speed, pictures per second with the output left on the GPU, median of 5
interleaved runs against dav2d 293407c (CPU, auto threads) on the same machine —
AMD Ryzen 5 5600X + Radeon RX 7900 XT, Windows, Vulkan 1.4.367 (shared PC at
60-80% background load). Every frame is bit-exact with AVM v1.0.0.

| Clip | av2-vulkan (GPU) | dav2d (CPU) | ratio |
| --- | --- | --- | --- |
| 1080p synthetic, 2000 frames | 758 | 337 | 2.2x |
| 720p synthetic, 2000 frames | 1299 | 749 | 1.7x |
| 4K synthetic 2160p, 240 frames | 117 | 72 | 1.6x |
| 1080p film, 612 frames | 544 | 318 | 1.7x |
| 4K film, 216 frames | 189 | 97 | 2.0x |

Reproduce with `cargo run --release -p av2-gpu --example thr -- clip.obu`, which
takes seconds. `bench_decode` measures the same speed after checking every frame
against the CPU decoder (see "Build and test" above for making clips).

## FAQ

**How much of the AV2 v1.0.0 standard is implemented?**

The decoder handles everything the test streams exercise, and every output is
bit-exact with AVM v1.0.0 (hashes in `crates/av2-decoder/tests/data/reference.txt`):

- Formats: 8, 10, and 12 bit (normative AV2 profiles are 8/10 bit; 12 bit matches
  AVM's 12-bit path); monochrome, 4:2:0, 4:2:2 and 4:4:4; any `profile_idc`.
- Frames and OBUs: closed- and open-loop key frames, intra-only, inter, switch,
  bridge, TIP and RAS frames, show-existing-frame, multi-frame headers, repeated
  frame headers across tile groups, content-interpretation OBUs (CICP color/range,
  SAR, timing), film-grain OBUs, tiles (tile rows, weighted tile corners), and native
  IVF container parsing in `av2dec`, `av2dec-gpu`, and `av2play`.
- Coding tools: segmentation, delta-q, lossless, TCQ, deblocking, CDEF, CCSO,
  loop restoration (Wiener, per-channel Wiener, non-separable Wiener, switchable),
  film grain, palette, intra block copy, frame resizing and scaled references,
  64/128/256 superblocks, global and warped motion (local warp, warp deltas),
  optical-flow refined motion vectors, reference-frame motion vectors, and all
  compound prediction modes.
- All of the above reconstructs on the CPU or entirely on the GPU, bit-exact
  between the two.

Not yet:

- User-defined quantizer matrices (rejected; `avmenc` cannot produce them, so
  no test covers them).
- The MSDO OBU type.
- Many tools in the encoder, see docs/encoder.md.
- Speed: still being optimized, with dav2d as the mark to beat.

**How is correctness verified?**

In three levels, all exact: `av2-dsp` against AVM golden hashes, `av2-decoder`
against AVM output hashes (`tests/data/reference.txt`), and `av2-gpu` against the
CPU decoder stage by stage. `cargo test --workspace` runs all of them (the GPU
tests need a Vulkan 1.3 device; lavapipe is enough for correctness).

**What do I need to run it?**

Rust for the CPU decoder, and on x86-64 a processor with AVX2 (see "Build and test").
For the GPU path, any Vulkan 1.3 device; `AV2_GPU=<text>` picks the device whose name
contains `<text>`.

**How does it compare to dav2d?**

dav2d decodes on the CPU (AVX2/NEON SIMD). There is no AV2 hardware decoder and no
AV2 profile in Vulkan Video, so compute shaders are the only GPU path today; this
project moves all sample work — inverse transforms, prediction, in-loop filters,
film grain — into Vulkan compute. Time a stream with
`cargo run --release -p av2-gpu --example thr -- clip.obu` and compare with dav2d on
the same machine.

**How can I test it and report a divergence?**

Encode a clip with AVM's `avmenc --obu`, decode it with
`cargo run --release --bin av2dec -- clip.obu out.yuv`, and compare the output
with `avmdec --rawvideo`. If they differ, the recipe in `tools/README.md` finds
the first divergence (per-stage plane dumps plus a symbol trace). Please file an
issue with the stream and the two hashes. There are no official AV2 conformance
streams yet; the synthetic test streams live in `crates/av2-decoder/tests/data`.

## Credits

This project builds on the work of others. Thank you to:

- the [Alliance for Open Media](https://aomedia.org/) for AV2 itself: the
  [AV2 specification](https://av2.aomedia.org/) ([source](https://github.com/AOMediaCodec/av2-spec)),
  which this codec is written from, and the reference software
  [AVM](https://github.com/AOMediaCodec/avm), which it is tested against. Every "bit-exact" here
  means the same samples as AVM v1.0.0, and the encoder is measured against `avmenc`.
- [dav2d](https://code.videolan.org/videolan/dav2d) by VideoLAN and its contributors, the fast AV2
  decoder for CPUs. It is the mark for the decoder's speed.
- [dav1d](https://code.videolan.org/videolan/dav1d), the model for the C API of the decoder.
- [VLC](https://www.videolan.org/vlc/) ([source](https://code.videolan.org/videolan/vlc)) and
  [FFmpeg](https://ffmpeg.org/) ([source](https://git.ffmpeg.org/ffmpeg.git)). The modules in
  `contrib` plug into them and are modeled on their dav1d wrappers.
- the Blender Foundation for the film [Tears of Steel](https://mango.blender.org/) (CC BY 3.0), the
  source of the film clips in the benchmarks.

These projects do not endorse this one.

## License

BSD 2-Clause, see `LICENSE`, except for the third-party material below and the modules for
other programs: `contrib/ffmpeg-av2` and `contrib/vlc-av2` are modeled on the dav1d wrappers of
FFmpeg and VLC, and are under the LGPL, version 2.1 or later, like these.

## Third-party material

The transform kernels come from the tables attached to the AV2 specification.
`tools/avm-v1.0.0-dump.patch` contains lines of the AVM reference software,
which is under the BSD 3-Clause Clear License (`third_party/avm/LICENSE`). That
license grants no patent rights; the Alliance for Open Media Patent License 1.0
is in `PATENTS`.
