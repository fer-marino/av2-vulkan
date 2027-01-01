# AGENTS.md — av2-vulkan

AV2 v1.0.0 decoder in Rust: the CPU parses the bitstream, Vulkan compute shaders do
the sample work (inverse transform, prediction, in-loop filters, film grain). The goal is
bit-exactness with the AVM v1.0.0 reference decoder on the test streams. See
`docs/architecture.md` for the stage pipeline and why it is split this way.

## Layout

- `crates/av2-bitstream` — OBU/header/tile parsing. The only unsafe code is the SSE2 symbol
  decoder on x86-64 (`symbol.rs`). Feature `trace` prints every symbol (for diffing against
  a traced AVM). The x86-64 targets build for x86-64-v3 (`.cargo/config.toml`).
- `crates/av2-dsp` — scalar kernels that follow the spec literally. This is the model the
  shaders are tested against.
- `crates/av2-decoder` — CPU decoder, written for clarity; it is the model the GPU decoder
  is tested against. Binary `av2dec` (`.obu`/`.ivf`, `--y4m`, `-`, `--null`, `--info`)
  lives here.
- `crates/av2-gpu` — Vulkan 1.3 compute device handling and stages, for decoding
  (inverse transform, prediction, filters, grain) and for encoding (motion search,
  `me.comp` / `MotionPass`, and the forward transform and quantization,
  `forward_transform.comp` / `ForwardPass`). Binary
  `av2dec-gpu` lives here. Shaders in
  `crates/av2-gpu/shaders/*.comp` with checked-in compiled `*.spv` next to them.
- `crates/av2-encoder` — encoder for key frames and inter frames with one reference, see
  `docs/encoder.md`. It hands symbols to `TileSymbols` in the bitstream crate, whose tile
  parser finds their contexts; headers go through `header_writer`. The tests compare its
  reconstruction with that of the decoder. Also verify streams with AVM's `avmdec`. Write
  encoder code from the specification and measurements, not from AVM's source.
- `crates/av2-ffi` — C API for the decoder (dav1d-style: `av2_default_settings` /
  `av2_decoder_open` / `av2_send_data` / `av2_send_data_with_pts` / `av2_get_picture` /
  `av2_picture_unref` / `av2_decoder_flush` / `av2_decoder_close`) and encoder
  (`av2_default_encoder_settings` / `av2_encoder_open` / `av2_encoder_encode_i420` /
  `av2_encoder_send_i420` / `av2_encoder_receive_packet` / `av2_encoder_finish` /
  `av2_packet_unref` / `av2_encoder_close` / `av2_encoder_last_error`, feature
  `encoder`), built as cdylib+staticlib (`lib name = "av2"`); header in `include/av2.h`,
  Windows export list in `av2.def`, pkg-config template in `av2.pc.in`. Uses pooled
  async GPU readback (`Downloader::start` when `pack_8bit != 0`, else `start_u16`),
  supports `max_frame_pixels`, `sample_bytes`, PTS/`user_data` passthrough, CICP color
  fields, SAR (`sar_num`/`sar_den`), and timing (`time_scale`/`tick_units`). Tests check
  all reference streams in odd-sized chunks, packed 8-bit decode, 12-bit +
  picture-outlives-decoder, encoder round-trip (also with odd
  sizes), `gcc` header ABI layout (`sizeof`/`offsetof`), flush reuse, PTS reordering,
  IVF/mutation resilience, and color/SAR/timing metadata. Not thread-safe; pictures
  borrow decoder memory until unref'd.
- `crates/av2-player` — `av2play`, a minimal windowed player: decodes `.obu` or `.ivf`
  streams (zero-copy shared GPU device by default, `--cpu` otherwise; auto-FPS from
  `--fps`, IVF headers, or `ContentInterpretation` timing; `--loop`, `--uncapped`,
  `--gpu <name>`, Space pause/resume, `.`/Right step frame, Left/Home keyframe seek,
  `R` restart, `S` save PPM frame, `F`/`F11` fullscreen, Q/Esc quit, SAR-aware
  letterboxing, pause/resize redraw, live fps title) and presents it with a Vulkan
  swapchain (`src/present.rs`); the YUV→RGB shader is in `shaders/yuv.frag` (BT.601 /
  BT.709 / BT.2020 / Identity / full-range, HDR PQ/HLG tone-mapping, BT.2020→BT.709
  gamut mapping). Own build.rs compiles `shaders/*.vert|frag` (add new shaders to its
  `SHADERS` list).
- `contrib/vlc-av2/` — a VLC codec module (`av2.c`, modeled on VLC's dav1d.c) plus a
  README with the meson/fourcc steps to build VLC with AV2 playback. Requests
  `pack_8bit = 1` for direct `memcpy` plane copies. Syntax-checked with
  `tools/check-contrib.sh` (`gcc -std=c11 -Wall -Wextra -Werror` against stub headers,
  plus a C linkage smoke test against `libav2`); not yet compiled against a VLC tree.
- `contrib/ffmpeg-av2/` — FFmpeg `FFCodec` decoder (`libav2dec.c`, modeled on
  FFmpeg's `libdav1d.c`, zero-copy `AVBufferRef` + `pack_8bit = 1`) and encoder
  (`libav2enc.c`) wrappers, `ffmpeg-7.1-av2.patch` (adds `AV_CODEC_ID_AV2`, `AV02` IVF
  tags, TU-framed `av2obu` demuxer, and `av2obu` muxer), `build-ffmpeg.sh`, and README.
  Syntax-checked with `tools/check-contrib.sh` and verified bit-exact inside a real
  FFmpeg 7.1 build.
- `fuzz/` — standalone libFuzzer crate (excluded from workspace) with `parse_stream`
  (including IVF parsing) and `ffi_decode` (toggling `pack_8bit` and mid-stream flush)
  targets capped at `256 * 256` pixels.
- `tools/` — generators for kernel tables and reference test data (AVM v1.0.0). See
  `tools/README.md` before regenerating anything in `*/tests/data`.

Testing model, three levels: `av2-dsp` vs AVM golden hashes → `av2-decoder` vs AVM output
hashes (`crates/av2-decoder/tests/data/reference.txt`) → `av2-gpu` vs the CPU decoder per
stage. Keep all three exact; "bit-exact" is the bar, not approximate match.

## Commands

- Rust 1.95+ is required (`rust-version` in `Cargo.toml`); Cargo refuses older
  toolchains. (The default toolchain of this PC is older: run `rustup update stable`
  once, or use `cargo +1.95-x86_64-pc-windows-msvc`.)
- Full check (what CI runs, `.github/workflows/test.yml`):
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo clippy -p av2-player --no-default-features --all-targets -- -D warnings`,
  `cargo test --release --workspace` (`AV2_VALIDATION=1`), and
  `cargo test --release -p av2-ffi --no-default-features`.
- GPU tests need a Vulkan 1.3 device and panic with "this test needs a Vulkan device"
  otherwise. A software driver (lavapipe / `mesa-vulkan-drivers`) is enough for
  correctness. On a machine without any Vulkan device, test only the CPU crates:
  `cargo test -p av2-bitstream -p av2-dsp -p av2-decoder`.
- One package / one test: `cargo test -p av2-gpu` or `cargo test -p av2-gpu --test frames`.
- Decode a stream: `cargo run --release --bin av2dec -- input.obu output.yuv`.
- Benchmarks/examples: `cargo run --release -p av2-gpu --example bench_decode -- clip.obu`,
  plus `bench_transform`, `bench_cpu`, `bench_parse`, and `test_clip` (see README).

## Shaders (edit this before touching a `.comp`)

`crates/av2-gpu/build.rs` (and `crates/av2-player/build.rs`) run `glslangValidator -V
--target-env vulkan1.3` when a compiler is installed (`$GLSLANG`, `glslangValidator`, or
`glslang` — glslang 15+ merged the validator into the main binary) and otherwise copy the
checked-in `.spv`. Without a compiler they warn only when a source is newer than its `.spv`.
So after editing any `shaders/*.comp` you must regenerate the checked-in SPIR-V and commit both:

    cd crates/av2-gpu/shaders
    for s in *.comp; do glslangValidator -V --target-env vulkan1.3 $s -o ${s%.comp}.spv; done

(PowerShell: `foreach ($s in Get-ChildItem *.comp) { glslangValidator -V --target-env vulkan1.3 $s.Name -o "$($s.BaseName).spv" }`.)
If you add a new shader, also add its name to the `SHADERS` array in `build.rs`.

## Environment variables

- `AV2_GPU=<text>` — pick the device whose name contains `<text>`.
- `AV2_ENC_GPU=1` — `av2enc` searches motion vectors on the GPU; the stream is the same.
- `AV2_VALIDATION=1` — enable the Khronos validation layer (any value except `0` enables it).
- `AV2_WAIT=0|1` — force how prediction workgroups wait for neighbouring blocks
  (default: wait-in-one-dispatch on AMD/NVIDIA/Intel/CPU devices, else one dispatch per
  level; see `docs/architecture.md`).
- `AV2_STREAMS=<dir>` — run the `av2-gpu` tests on the `.obu` files in `<dir>` instead of
  the built-in test data.
- `AV2_TRACE=<path>` — write per-frame/per-slice timing trace to `<path>`.
- `AV2_FRAMES`, `AV2_FRAME_THREADS`, `AV2_KEY_FRAME_THREADS`, `AV2_UPLOADS`, `AV2_SAVERS`,
  `AV2_MOTION_THREADS`, `AV2_TRAJECTORY_THREADS`, `AV2_INTRA_THREADS`, `AV2_PREP_THREADS`,
  `AV2_REFINED_GROUP`, `AV2_QUEUE`,
  `AV2_QUEUES`, `AV2_QUEUE_FAMILY`, `AV2_COPY_QUEUE` — tuning knobs for frames in flight,
  threads, OBU parse-ahead, upload passes and queues (parsed in `av2-gpu/src/decoder.rs`,
  `frame.rs`, `predict.rs` and `context.rs`). Benchmark with
  `cargo run --release -p av2-gpu --example thr -- <clip.obu>` (median of several runs; the
  shared PC's load swings timings by ~2x, so compare interleaved runs). `AV2_REFINED_GROUP`
  defaults to 1 (one refined-MV submission per slice), measured fastest at 1080p on the
  7900 XT.
- `AV2_DUMP_PLANES=ref` with `av2dec` dumps planes after each stage; compare with AVM's
  dumps per `tools/README.md`.

## Gotchas

- Software Vulkan drivers (lavapipe) prove correctness only — never quote their timings as
  GPU performance. The real target is a Radeon RX 7900 XT (RDNA 3).
- User-defined quantizer matrices are not implemented (AVM's encoder cannot produce them,
  so no test covers them).
- Workspace lints: `unused_must_use` is denied; clippy `needless_range_loop` is allowed
  (loops index several arrays). `rustfmt.toml` sets `use_small_heuristics = "Max"` — run
  `cargo fmt` before committing.
- The repo is public: no personal details in files or commits.
- Test streams are synthetic clips encoded with `avmenc` (AVM v1.0.0); there are no official
  conformance streams. To find the first divergence in a stream, follow the
  compare-planes-then-symbols recipe in `tools/README.md`.
