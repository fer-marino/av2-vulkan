# Backlog

Ordered by current plan.

1. **Decoder: `av2-gpu` motion-wait chain.** PARTIAL: `1a9901c` defaults
   `AV2_MOTION_THREADS=2`, cutting the reported tears1080 motion wait from ~28 ms to
   ~18 ms with fps unchanged (`av2-gpu` tests/clippy pass). Still open: the structural
   share→derive→refine→readback chain is not removed by default.

   Findings from a validated default-off `AV2_MOTION_HOST=1` prototype (unpushed in a
   worktree): it really breaks the chain — 0 `SaveTask` GPU readbacks, 118/118 tears1080
   slices host-shared, 59 streams bit-exact across `av2dec`/`avmdec`/GPU/GPU-host — but on
   the idle RX 7900 XT the inline CPU refine/optical-flow is far slower than the GPU path:
   `thr tears1080` default motion-wait median ~23.3 ms / ~460 fps vs host ~897 ms / ~12 fps.
   So keep `AV2_MOTION_HOST` off and unpushed. The earlier "neutral" prototype numbers were
   an artifact: its env gate used `env_usize(...).max(1)`, i.e. always on, plus a loaded PC.
   Remaining ideas if revisited: run CPU refine on the saver threads instead of inline in
   `MotionWorker`, growable/partial row copies in the host cache, and an
   `AV2_MOTION_HOST=1` regression test over `tests/data/inter`. Only enable when the GPU is
   the bottleneck, after interleaved `tears1080` `thr` benches.

   Update (2026-12-30): `bench_decode` on `clips/tears1080.obu` (RX 7900 XT) shows GPU
   compute is ~1.0 ms/frame on typical inter frames, while CPU `motion` (~1.8–3.0 ms),
   `prep` (~0.9–1.7 ms; ~17 ms on key frames), and `save` (~0.4–0.9 ms) drive the wait
   chain. Landed: wait-any timeline semaphore `Savers` (1 waiter + up to 4 workers instead
   of 8 blocking FIFO threads), zero-copy `RwLock<Option<Buffer>>` `RefinedMotion`,
   narrowed `SHADER_WRITE -> HOST_READ` barriers, thread-local `SampledField` scratch +
   unrolled 2×2 `Band::fill_gaps` in `motion/field.rs`, stack-allocated `SmallBank` in
   `motion/mod.rs`, and single-pass `all_band_blends` + dense `BlendedSet` bitset in
   `frame.rs`/`predict.rs`. All 34 `tears1080` frames match the CPU decoder; single-frame
   `bench_decode` `call` time dropped across most inter frames (e.g. 11.09→5.32 ms on
   frame 3, 8.76→4.03 ms on frame 10, 10.88→4.12 ms on frame 14, 8.51→5.45 ms on frame 27).
   Next lever if pursued further: decouple motion-wait from `Slot` ownership so frames
   waiting on earlier frames' motion do not hold GPU slots idle.

   Update 2 (2026-12-30): landed slice-0 motion pre-projection before GPU slot
   acquisition (`bcef2e8`, dropping per-frame `device` wait to ~0.1 ms), plus
   CPU-prep optimizations in `predict.rs` (pre-allocated dependency vectors, 4×4
   `Writers::write` fast path, hoisted `row_start` in `Writers::find`, single-pass
   `Blocks::runs`, per-band piece grouping), `filters.rs` (deduplicated/clamped
   deblocking threshold tables and pre-allocated `side`), and `frame.rs` (skip
   `all_band_blends` on key frames without intrabc). `bench_decode` on
   `clips/tears1080.obu` (all 34 frames match CPU): key-frame `prep` 16.67→16.04 ms;
   inter-frame `prep` trimmed across the clip (e.g. frame 2 1.35→1.22, frame 11
   1.24→1.08, frame 12 1.11→0.83, frame 20 1.66→1.20 ms).

   Update 3 (2026-12-30): stack-allocated `Stack::derived`/`singles` in
   `motion/stack.rs` and `warp_samples` in `motion/mod.rs`, and added fixed-tap
   `Levels::sum_fixed<const N: usize>` in `tile_data/coefs.rs` (`29c6106`).
   `bench_decode` (RX 7900 XT, all frames match CPU):
   `clips/tears1080.obu` 471.2 fps on-device / 485.8 fps to host (`device` wait
   0.1 ms); `clips/tears4k.obu` baseline 153.8 / 137.4 fps → 148.6 / 153.0 fps
   (`device` wait 0.2 ms; inter `parse` e.g. frame 6 1.9→1.4, frame 12 3.0→1.9,
   frame 14 2.0→1.5 ms).

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** PARTIAL: adaptive
   tile CDFs are on by default (25-39% fewer bits, bit-identical decode;
   `AV2_CDF_UPDATE=0` restores the old streams), `AV2_RECT_PART=1` opts into
   HORZ/VERT partitions in the key-frame search, the default search offers inter
   HORZ/VERT partitions (`AV2_INTER_RECT`) and the extra luma tx partitions
   (`AV2_TX_PART`), and the RDO now uses a real rate model: bits estimated from the
   default CDFs (coefficient set by qp, contexts approximated) times a lambda from
   AVM's own rdmult formula (`rdmult/2048` SSE per bit, qp-scaled) — `AV2_RD_MODEL=0`
   plus `AV2_FULL_CANDIDATES=3;AV2_FULL_CANDIDATES_LOSSY=5` reproduces the
   pre-model default byte-for-byte; `AV2_RD_SCALE` multiplies the lambda (default 1.0)
   or the legacy per-symbol costs. 8 luma candidates are fully evaluated per block
   (default; `AV2_FULL_CANDIDATES*`). Effects (table in docs/encoder.md): tex256
   qp64 and noise2f qp220/255 dominate the old default, gen512 qp64 +3.7 dB for
   2.4x bits; at qp220/255 sizes now match AVM almost exactly (tex256 61 B vs AVM
   59 B) but PSNR does not — the remaining gap is intra prediction/search depth
   (prediction-only is ~17 dB on gen512 vs AVM's ~33 dB), not the rate model. AVM
   full RDO is still stronger per bit (gen512 at AVM qp220: 548 B at 34.3 dB vs our
   1558 B at 19.4 dB). Remaining ideas: more intra modes/angles (wide angles) and
   deeper partitions at high qp where they win under the real lambda, non-DCT tx
   types for small blocks, CfL/palette/warp where they win. Quarter-pel MVs
   (`AV2_MV_PRECISION=5`) measured slightly worse per bit than the half-pel default
   and stay opt-in. Gate every change on bit-identical streams + AVM SHA-256
   equality.
   Update (wt-enc13): the high-qp prediction gap is fixed — the root causes were
   (a) the wavefront diagonals `r+c` reading stale above-right samples from the
   same-diagonal superblock (r-1, c+1) that the raster decoder has decoded (now
   wavefronts of level `2r+c`), (b) below-left not capped at the superblock bottom
   like the parser's flags, (c) only 3 angle deltas searched and only 3 (5) candidates
   fully evaluated. Now: all 7 angle deltas (`AV2_ANGLE_STEP=3`), up to 61 fully
   evaluated candidates at qindex >= 192 (`AV2_FULL_CANDIDATES_HI*`). Key-frame
   prediction-only on gen512 1f qp255: 19.75 -> 28.36 dB (AVM 29.05); gen512 10f
   qp255 25.41 -> 28.89 dB (AVM 27.82), qp220 31.24 -> 31.69 (AVM 34.16). Luma recon now
   matches av2dec's reconstruction dump byte-for-byte (`AV2_ENC_DUMP_RECON`); chroma
   recon still differs by +-1-2 when residuals are coded (open, small). Remaining:
   inter ME depth on the 9 inter frames of gen512, CfL/palette for chroma, and the
   chroma recon mismatch.

   Findings from a validated default-off experiment bundle (kept unpushed): opt-in
   AV2_FWD_CALIB=1 fixes a forward-transform scale bug (levels were 2-8x off at small
   tx sizes) and closes tex256 qp220 on quality (199 B @ 27.08 dB vs AVM 59 B @
   27.17 dB) but costs PSNR on smooth multi-SB gen512, so it is not default;
   AV2_WIDE_ANGLE=1, AV2_TX_TYPES=1, AV2_MV_RDO=1 are also validated opt-in.
   Headline remaining gap is gen512 high qp (AVM qp220 10f: 635 B @ 34.36 dB vs our
   2616 B @ 31.65 dB); leading root cause is cross-superblock intra prediction using
   the unfiltered reconstruction while the decoder loop-filters between superblocks.
   Next lever: model/apply the loop filter in the encoder cross-SB prediction, then
   wider high-qp candidate search under AV2_RD_MODEL=1.
    wt-enc6 (key qindex + MRL): AVM vmenc --end-usage=q --qp=N --lag-in-frames=0 does
    NOT code a multi-frame clip's key frame at the qp — with no stats stage
    kf_boost = DEFAULT_KF_BOOST = 2300, and the key goes through
    get_kf_active_quality (the kf minq LUTs, kf_low=400/kf_high=5000) plus a
    0.75 q adjustment for frames up to 352x288; inter frames stay at the qp, and a
    single-frame clip uses the qp directly (rames_to_key <= 1). Measured on AVM
    streams: gen512 10f key = 21/55/196/255 at qp 64/100/220/255, noise2f 2f key =
    11/45/186/245, tex256 1f key = qp. v2_encoder::rate::key_frame_qindex
    reproduces this exactly (unit test) and av2enc now uses it for the key frame
    (AV2_KF_QINDEX=0 restores the old qp-for-key streams byte-for-byte). Gate bench
    (all rows SHA-equal under av2dec and avmdec): gen512 qp220 2388 B/32.96 dB vs old
    2616 B/31.65 dB, qp255 unchanged (key clamps at 255), qp64/100 spend more bits
    like AVM does (88771 B/30.93 vs 37142/30.81 at qp64); tex256 unchanged (1f);
    noise2f qp220 2940 B/11.35 dB vs AVM 4073 B/12.90 dB (old 459 B/10.70).
    MRL (enable_mrls, av2enc AV2_MRL=1) is implemented and bit-exact but stays
    default-off: gen512 qp220 drops to 3133 B/27.53 dB (vs 2388/32.96), tex256 gains
    ~+0.1-0.2 dB for ~+1-30 B, noise2f unchanged.
   Addendum (AVM reference column now complete): the low-qp PSNR gaps (tex256 qp64
   33.03 dB vs AVM 57.15; noise2f qp64 12.47 vs 49.87) were mostly the forward-calibration
   bug (levels alpha x too small). AV2_FWD_CALIB=1 lands near AVM quality at comparable
   sizes (tex256 17598 B/51.50 dB, noise2f 49761 B/45.59 dB). High-qp gen512 remains
   prediction-dominated (AVM 723 B/34.16 vs our best 2378 B/32.63 at qp220).
    Update (wt-enc21): the experiment-bundle pieces (SB128, exact-SSE trellis with
    AV2_HQ_SCALE, CDF-adapt pricing, screen-content detector) are merged env-gated with
    default-off byte-identical streams; see the table in docs/encoder.md. Best opt-in
    is AV2_SB128=1 (gen512 qp220 1082 B/32.05 vs 1184/31.70 at base). No variant was a
    uniform Pareto win on all 12 gate rows, so nothing became default. Still open:
    CFL/edge-filter/palette coding in the chooser (only the detector landed), the
    forward-calibration fix (AV2_FWD_CALIB, non-uniform), deeper inter ME, and the
    SB128+RECT_PART desync on multi-SB frames.

3. **FFmpeg integration & real-world transcode test.** PARTIAL (decoder done):
   FFmpeg 7.1 builds and links against `libav2` via
   `contrib/ffmpeg-av2/build-ffmpeg.sh` + `ffmpeg-7.1-av2.patch` (adds
   `AV_CODEC_ID_AV2`, `AV02` IVF tags, `av2obu` demuxer, and `libav2dec.c`),
   verified bit-exact vs `av2dec`/`av2dec-gpu` on `coarse.obu` (CPU & GPU) and
   `clips/tears1080.obu` (33 shown frames on GPU with `-fps_mode passthrough`).
   Still open: add an FFI encoder API + `libav2enc.c` wrapper once encoder parity
   is ready, then transcode representative local movies to AV2 via FFmpeg with our
   codec to validate end-to-end encoding, muxing, and playback.
