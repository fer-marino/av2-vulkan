# Encoder

`av2enc` writes an AV2 v1.0.0 stream from a raw YUV 4:2:0 file:

    cargo run --release --bin av2enc -- input.yuv <width> <height> out.obu [frames] [qp]

The first frame is a key frame with full mode/partition/transform search; the rest
are inter frames with integer + half-pel motion estimation against the previous
*decoded* frame. Environment variables:

- `AV2_ENC_GPU=1` — run the forward transform and motion estimation on the Vulkan
  device (`ForwardPass` / `MotionPass` in `crates/av2-gpu`). Key-frame streams are
  bit-identical either way; inter streams use the GPU's MVs, which may differ from
  the CPU's — both decode identically under `av2dec` and AVM's `avmdec`.
- `AV2_ENC_THREADS=<n>` — threads for the RDO (default: available parallelism). The
  encoded stream does not depend on it.
- `AV2_INTER_SPLIT=0` — disable the inter partition search; `=32` stops at 32x32 leaves
  (default: leaves down to 16x16).
- At `base_q_idx` above `AV2_QP_SCALE_START` (default 128) an inter leaf codes its MV
  only when the distortion gain beats the bit cost of the mvd symbols, so at high qp
  the leaf falls back to the predicted MV (NEARMV) instead of spending bits on small
  refinements — like AVM's inter frames at high qp.
- `AV2_MV_SMOOTH` (default on) re-chooses each inter leaf's MV at emit time, where the
  real neighbor MVs are known: among the search MV, its integer-pel rounding (both
  NEWMV), the first mv-stack candidate (NEARMV, drl=0) and the second (NEARMV, drl=1),
  the RD-cheapest wins, smoothing the MV field and cutting the NEWMV+mvd symbol bits at
  high qp. Runs from `AV2_MV_SMOOTH_QMIN` (default `AV2_QP_SCALE_START` = 128; below
  it the legacy fixed MV costs are not qp-calibrated and would trade PSNR for bits;
  `=0` enables it everywhere). `=0` disables it entirely (byte-identical to the plain
  build). `AV2_MV_SMOOTH_EPS=<n>` adds an RD bias (in error units) toward the NEARMV
  candidates; `AV2_MV_NEWDRL1=1` also offers NEWMV with drl=1 (mvd against the second
  stack candidate; measured slightly worse on the bench clips, so off). The pass runs
  in raster order on one thread, identically for the CPU and GPU ME paths.
  `AV2_ENC_STATS=1` prints the per-frame pick counters.
- `AV2_QP_SCALE_MAX` / `AV2_QP_SCALE_INTER_MAX` — an extra per-qindex multiplier of the
  RD symbol costs (the rate-model lambda with `AV2_RD_MODEL=1`, else the fixed
  per-symbol costs), ramped in linearly from `AV2_QP_SCALE_START` (default 128) to the
  max at qindex 255 (default 1.0 = off; inter frames use `AV2_QP_SCALE_INTER_MAX`,
  defaulting to the intra max). At high qp this prices partition/tx-split/MV symbols
  higher, biasing the search toward large leaves (~64x64 with one large transform, as
  AVM does) instead of deep splits whose per-transform symbols cost more than they save.
- `AV2_INTER_RECT` — offer the 2-way HORZ/VERT partitions in the inter search, not just
  the 4-way square split, with a wider integer ME window for sub-blocks. On by default
  at full depth; `=0` restores square-only splits, `=1`/`=2` limit the depth (1: only
  at 64x64, 2: only where both dimensions are >= 32).
- `AV2_TX_PART` — offer the extra luma tx partitions in the key-frame search: the
  rect HORZ/VERT splits and splits at 16x16, next to the 4-way square split at 32x32
  and up. On by default; `=0` restores the plain search. Where the chosen tree uses
  rect transforms the forward pass runs on the CPU (the GPU pass only handles square
  transforms); the stream is the same either way.
- `AV2_CDF_UPDATE=0` — keep the tile CDFs at their defaults instead of letting the
  arithmetic coder adapt them within each frame. The default (adapt on) codes the
  same symbols 25-39% smaller with a bit-identical decode, so it is on unless this
  is set.
- `AV2_RECT_PART=1` — also offer the 2-way HORZ/VERT partitions in the intra key-frame
  search (not just the 4-way square split), down to 16-sample leaves. Much stronger at
  high qp (see the table below); it forces the CPU forward transform (the GPU pass
  only handles square transforms). Default off.
- `AV2_RD_MODEL=0` — disable the rate model (below) and use the legacy fixed
  per-symbol RD costs again, byte-identical to the pre-model default together with
  `AV2_FULL_CANDIDATES=3;AV2_FULL_CANDIDATES_LOSSY=5`.
- `AV2_RD_SCALE=<f>` — multiply the lambda (with the rate model, the default) or every
  legacy per-symbol RD cost (with `AV2_RD_MODEL=0`). Default 1.0 with the rate model —
  AVM's own rdmult formula, so no fudge; 4.0 with the extended partition/tx search
  (`AV2_TX_PART` / `AV2_INTER_RECT`, on by default) and 1.0 with the plain search in
  the legacy mode, which is what those costs were calibrated with. Larger values make
  splits and residuals cost relatively more bits.
- `AV2_FULL_CANDIDATES=<n>` / `AV2_FULL_CANDIDATES_LOSSY=<n>` — how many luma mode
  candidates are fully evaluated per block after the prediction-only ranking (default
  8; the LOSSY one applies while segmentation is off, qp < 128).

Frame sizes must be multiples of 64 (the superblock size used).

## The rate model (default)

The RDO compares `distortion + lambda * bits` instead of distortion plus fixed
per-symbol costs (`crates/av2-encoder/src/rate.rs`):

- **bits** are estimated from the *default CDFs* — the same tables the decoder starts
  each frame from, with the coefficient set picked by `base_q_idx` exactly like
  `Cdfs::new` — by walking the same symbols the emitter writes (partition, tx
  partition, modes, segment, skip, MV, txb_skip/eob/tx type/base/br/sign/high-range)
  and summing `-log2(p)` of each. Contexts that depend on earlier symbols of the tile
  (the adapted CDFs, above/left coefficient levels of neighbouring transforms,
  neighbor sizes and skip flags) are approximated: initial CDFs, zero above/left
  outside the current transform, fixed neighbor contexts.
- **lambda** comes from the frame's quantizer, AVM's `av2_compute_rd_mult_based_on_qindex`:
  `rdmult = round_pow2(q_dc^2 * 84 / 32, 6)`, and since `RDCOST` is
  `(bits << 9) * rdmult >> 9 + (SSE << 4) << 7`, one bit costs `rdmult / 2048`
  squared-error units (e.g. ~79 at qp 64, ~635 at qp 100, ~650k at qp 220). The old
  fixed costs did not depend on the quantizer at all.

Costs stay integers (1/1024 RD units), so the stream is identical at any thread count
(verified: `AV2_ENC_THREADS=1/3/default` give the same obu hash). `AV2_RD_MODEL=0`
restores the legacy costs byte-for-byte.

## How it works

The encoder does not write symbols itself; it *drives the decoder's own parser*.
`crates/av2-bitstream` exposes `encode_tile` / `TileEncoder`, which run the tile
parser with a `Symbols` implementation that answers each symbol from a precomputed
queue instead of reading it. The `Chooser` (in `crates/av2-encoder/src/intra.rs`)
precomputes those answers by doing the RDO itself; headers go through
`header_writer` (`write_key_frame` / `write_inter_frame`). Because the bitstream
crate's parser is the same code the decoder uses, the emitted stream is valid by
construction.

Key frame, per superblock, in raster order:

1. **Partition search** — NONE vs. a 4-way square split down to 16x16 (and with
   `AV2_RECT_PART=1` the 2-way HORZ/VERT splits). AV2 has no `PARTITION_SPLIT` below
   128x128, so a 4-way split is coded as HORZ then VERT (two symbols per level).
2. **Mode search** — all 13 luma modes; the 8 directional ones at angle deltas
   -1/0/+1. Candidates are ranked by prediction-only error, then the best few are
   fully evaluated (prediction + residual + quantized reconstruction error).
   Chroma uses the 5 non-directional UV modes, shared by U and V.
3. **Transform search** — the max tx size, the 4-way square split at 32x32 and up,
   and (on by default, `AV2_TX_PART`) the 2-way HORZ/VERT rect splits and splits at
   16x16 (`tx_do_partition` + `tx_partition_type`). Only DCT_DCT is used.
4. **Coefficient coding** — `tx_answers` emits txb_skip, eob (with the 1-bit
   extension for 16x16), the intra tx type for <=16x16 luma with eob != 1, then base/
   br/sign/high-range symbols exactly as `coefs.rs` reads them (eob capped at 1024,
   levels capped so the high-range Golomb stays short).

Prediction is done per transform block with the same site the decoder computes
(transform origin, per-tx `have_above`/`have_left`, superblock-local
`count_top_right/bottom_left_avail` corners, `superblock_boundary`, smooth-neighbor
flags), and each chosen block is committed to the reconstruction before the next is
predicted from it — so the coded residuals match the decoder's prediction exactly.
That matters: predicting per whole block instead made decoded output overshoot on
smooth content (a test clip went from 6.5 dB to 23.7 dB PSNR after the fix).

Inter frames search a partition tree per superblock (square leaves down to 16x16, plus
HORZ/VERT rect splits by default — `AV2_INTER_RECT`, coded HORZ-then-VERT like intra),
each leaf with its own motion vector against the previous
frame *as the decoder will have it* — `av2enc` decodes its own stream with `av2-decoder` and
uses the loop-filtered reconstruction as the reference. MVs are integer-search plus
half-pel refinement at the coded mv_precision=4, coded NEARMV/NEWMV against the exact
drl=0 predictor (the first neighbor in the find-mv-stack scan order), with skip-vs-
residual per leaf. Loop filters: deblocking on all edges with default levels, plus one
qp-scaled CDEF strength.

`disable_cdf_update` is set frame-wide (the chooser does not model CDF adaptation),
and only reference slot 0 is refreshed.

## Verification

Every stream produced is checked by decoding it with both this repo's `av2dec` and
AVM v1.0.0's `avmdec` and comparing SHA-256 of the raw output; they must match with
no warnings. The av2-encoder test suite (`cargo test -p av2-encoder`) round-trips
synthetic textured, moving and gradient frames through the CPU decoder, including
a case that exercises splits, tx splits, 16x16 eob and the high-range path.

## Performance

Encode speed, median of 3 interleaved runs on the shared dev box (Ryzen 5 5600X +
RX 7900 XT, Windows). Reproduce with the bundled clip generator:

    cargo run --release -p av2-encoder --example gen_clip -- 512 512 10 clip.yuv
    cargo run --release --bin av2enc -- clip.yuv 512 512 clip.obu 10 100

Every stream below is bit-identical under `av2dec` and `avmdec`:

| Clip | qp | Size | PSNR (luma) | CPU | GPU (`AV2_ENC_GPU=1`) |
| --- | --- | --- | --- | --- | --- |
| 512x512, 1 key frame | 60 | 37.7 KB | 21.6 dB | 0.68 s | 0.86 s |
| 512x512, 1 key frame | 100 | 6.2 KB | 24.1 dB | 0.60 s | — |
| 512x512, 10 frames | 60 | 45.5 KB | 25.7 dB | 2.2 s | — |
| 512x512, 10 frames | 100 | 12.6 KB | 28.2 dB | 2.2 s | 2.0 s |
| 1920x1024, 3 frames | 100 | 44.7 KB | 23.6 dB | 6.5 s | 6.9 s |
| 256x256, 10 frames | 100 | 5.1 KB | 26.0 dB | 0.64 s | 0.75 s |

(Times are medians on a shared 12-thread PC and swing with its load. A 1920x1024 key
frame alone encodes in ~4.6 s at 12 threads; it was ~28 s with the first sequential
version of the search. The inter reference planes are built once per frame, not per
block — that alone took the 3-frame 1080p clip from ~19 s to ~3.4 s at
`AV2_INTER_SPLIT=16`.)

For reference, AVM's `avmenc` (full RDO, lossless signaling) on the 256x256
textured frame at its qp 220-255: 59-73 B at ~26-27 dB in 0.5-1.7 s — much stronger
per bit on noise-like content (it can code blocks losslessly), while this encoder is
a deliberately simple RDO. AVM's `--qp` scale is not comparable to ours.

At `base_q_idx >= 128` the frame header (key and inter) enables segmentation with two
segments: segment 0 at the frame's qp, segment 1 at qindex 0 (lossless). Per block
the chooser codes the segment-id difference, and may move the block to segment 1 when
the lossless bit cost (estimated in the same error units the split costs use, times
`AV2_RD_SCALE`) is below the quantized candidate's error — so blocks whose quantized
error is huge (pure noise at high qp) can still go lossless, while ordinary content
stays in segment 0 like AVM's lossy RDO. At lower qp lossless can never win, so
segmentation stays off and no per-block symbol is spent.

Lossless intra/chroma blocks are coded as 4x4 DCT_DCT, which the decoder inverts with
the 4x4 WHT; the encoder writes the exact integer inverse of that butterfly
(`av2_dsp::transform::lossless_forward`, round-trip tested in
`av2-dsp/tests/wht_roundtrip.rs`), and predicts per 4x4 transform, as the decoder
does. Lossless inter blocks use 4x4 IDTX (no transform) with the raw residual as levels;
the inter prediction is clipped to the sample range exactly as the decoder stores it.
Inter headers signal "no primary reference" (7) so no reference frame is derived and no
segmentation update-map flag is read — the writer and parser stay in sync on every
frame.

Key frames are chosen in wavefront diagonals of superblocks (a superblock only depends
on the ones above and left of it), each with its own local reconstruction patch that is
merged after the diagonal; the per-leaf RDO also runs on the rayon pool. Both are
bit-identical to a sequential run at any thread count. Inter motion estimation is likewise
multi-threaded. `AV2_ENC_THREADS` sizes the rayon pool (default: available
parallelism).

## Parity measurements (gen512 512x512 10f, tex256 256x256 1f, noise2f 128x128 2f)

All streams below decode bit-identically under `av2dec` and AVM's `avmdec` (SHA-256
equal). "old" is the pre-CDF-update build (`AV2_CDF_UPDATE=0`, gen512 qp100 obu
8483a49b34b8…, 14941 B); "cdf" is the default now — the decoded pictures are
bit-identical to "old", only the obu bytes shrink. Sizes in bytes, PSNR luma in dB,
encode time in seconds on the shared 12-thread dev PC.

| clip | qp | old size/PSNR | cdf (default) | cdf+RECT_PART=1 |
| --- | --- | --- | --- | --- |
| gen512 | 64 | 45503 / 27.85 | 41626 / 27.85 | 51034 / 29.17 |
| gen512 | 100 | 14941 / 28.15 | 11182 / 28.15 | 22374 / 27.71 |
| gen512 | 220 | 93573 / 23.25 | 56823 / 23.25 | 4302 / 30.10 |
| gen512 | 255 | 55508 / 24.21 | 33597 / 24.21 | 39905 / 26.45 |
| tex256 | 64 | 6837 / 27.64 | 6093 / 27.64 | 12881 / 32.93 |
| tex256 | 100 | 3316 / 27.25 | 2395 / 27.25 | 5639 / 32.71 |
| tex256 | 220 | 1308 / 19.47 | 939 / 19.47 | 548 / 27.12 |
| tex256 | 255 | 646 / 23.24 | 489 / 23.24 | 131 / 25.44 |
| noise2f | 100 | 13186 / 12.32 | 11427 / 12.32 | 14470 / 11.39 |
| noise2f | 220/255 | 92885 / lossless | 58542 / lossless | 58367 / lossless |

So: CDF adaptation is a pure win (same decode, fewer bits) and is the default.
Rectangular partitions are a big win per bit at high qp (gen512 qp220: 13x smaller
at +6.9 dB; tex256 qp220: 548 B at +7.7 dB) and buy PSNR at low qp for more bits,
so they stay opt-in (`AV2_RECT_PART=1`, ~4x slower). AVM `avmenc` full RDO remains
stronger still, especially on noise-like content.

## Parity measurements, extended search (current default)

The default search now also offers inter HORZ/VERT partitions (`AV2_INTER_RECT`,
full depth, plus a wider sub-block ME window) and the extra luma tx partitions
(`AV2_TX_PART`: rect HORZ/VERT splits, splits at 16x16), with the per-symbol RD
costs scaled by 4 (`AV2_RD_SCALE` default with the extended search). All streams
decode bit-identically under `av2dec` and AVM's `avmdec`. "before" is the previous
default (`AV2_TX_PART=0;AV2_INTER_RECT=0;AV2_RD_SCALE=1`, reproducible byte-for-byte);
sizes in bytes, PSNR luma in dB, encode time in seconds on the shared 12-thread dev
PC (the extended search is ~3.5x slower on 512x512):

| clip | qp | before size/PSNR | new default size/PSNR | obu SHA-256 (new, 16 hex) |
| --- | --- | --- | --- | --- |
| gen512 | 64 | 41626 / 27.85 | 37142 / 30.81 | a5089bc9a31ed59d |
| gen512 | 100 | 11182 / 28.15 | 11842 / 31.45 | 3250be188ac92761 |
| gen512 | 220 | 56823 / 23.25 | 2616 / 31.65 | e877a26b122eca55 |
| gen512 | 255 | 33597 / 24.21 | 3018 / 26.28 | ce305145daee9eb7 |
| tex256 | 64 | 6093 / 27.64 | 7903 / 33.03 | e6078673c4bafd1a |
| tex256 | 100 | 2395 / 27.25 | 2811 / 32.80 | 39d1558f1f4a1f12 |
| tex256 | 220 | 939 / 19.47 | 172 / 25.22 | 4f5b849aecfc6114 |
| tex256 | 255 | 489 / 23.24 | 116 / 24.99 | cb9c1c661e3ca564 |
| noise2f | 64 | 16873 / 12.43 | 16871 / 12.45 | 3f6fdc279a17fdd0 |
| noise2f | 100 | 11427 / 12.32 | 11916 / 12.43 | 272fe6d19420ed32 |
| noise2f | 220 | 58542 / lossless | 459 / 10.70 | 4699b928a9072ed7 |
| noise2f | 255 | 58542 / lossless | 80 / 10.77 | 3c24c520dae20db2 |

For reference, AVM `avmenc` (its `--qp` scale is not comparable) codes gen512 at
its qp 220/255 in 548 B / 273 B at 34.3 / 28.4 dB, tex256 at its qp 220/255 in
49 B / 37 B at 27.0 / 26.2 dB, and noise2f at its qp 255 in 50 B at 10.8 dB — the
same ballpark as the new default's tex256 and noise2f rows. Note the high-qp
lossless behavior change: with the RD costs scaled, pure noise at qp 220/255 no
longer wins the lossless segment (459 B / 80 B at 10.7 / 10.8 dB instead of
58542 B lossless), matching AVM's lossy high-qp behavior (50 B at 10.8 dB);
blocks that still win stay lossless.

## Parity measurements, rate model (current default)

The default now uses the rate model above (lambda from the quantizer, bits from the
default CDFs) with 8 fully evaluated luma candidates per block. Every stream decodes
bit-identically under `av2dec` and AVM's `avmdec` (SHA-256 equal, checked per row).
"old" is the pre-model default at 16c41f2 (`AV2_RD_MODEL=0;
AV2_FULL_CANDIDATES=3;AV2_FULL_CANDIDATES_LOSSY=5`, reproducible byte-for-byte);
"AVM" is `avmenc --qp=<qp> --end-usage=q --cpu-used=8` (its `--qp` *is* the qindex,
so these rows are directly comparable). Sizes in bytes, PSNR luma in dB, encode time
in seconds on the shared 12-thread dev PC:

| clip | qp | old size/PSNR | new default size/PSNR (time) | obu SHA-256 (new, 16 hex) | AVM size/PSNR |
| --- | --- | --- | --- | --- | --- |
| gen512 | 64 | 37142 / 30.81 | 87944 / 34.49 (9.8 s) | 66b567ee53855c11 | 78717 / 47.91 (1f) |
| gen512 | 100 | 11842 / 31.45 | 6758 / 30.85 (9.2 s) | eb716b0051a2a24e | 14892 / 37.82 (1f) |
| gen512 | 220 | 2616 / 31.65 | 1558 / 19.35 (10.1 s) | f55733e31727e119 | 159 / 33.38 (1f); 548 / 34.3 (10f) |
| gen512 | 255 | 3018 / 26.28 | 1579 / 17.31 (9.8 s) | 5a4f3ccfdcb9a83d | 88 / 29.03 (1f); 273 / 28.4 (10f) |
| tex256 | 64 | 7903 / 33.03 | 5451 / 33.20 (0.5 s) | 16a2f592727c52e7 | 10779 / 57.21 |
| tex256 | 100 | 2811 / 32.80 | 1084 / 31.32 (0.8 s) | 461588974f21897e | 4951 / 51.69 |
| tex256 | 220 | 172 / 25.22 | 61 / 12.08 (0.4 s) | 088162bbced3b112 | 59 / 27.17 |
| tex256 | 255 | 116 / 24.99 | 53 / 11.74 (0.4 s) | bd3b3ca5cf7fc562 | 47 / 26.23 |
| noise2f | 64 | 16871 / 12.45 | 36746 / 18.18 (0.3 s) | 22265db554ddc9f5 | 49074 / 49.28 |
| noise2f | 100 | 11916 / 12.43 | 21536 / 14.14 (0.3 s) | 4941e2fc91697a73 | 36998 / 40.62 |
| noise2f | 220 | 459 / 10.70 | 73 / 10.76 (0.3 s) | e237b48b607bd1fb | 3101 / 12.48 |
| noise2f | 255 | 80 / 10.77 | 75 / 10.76 (0.3 s) | e1ce211d26cc8883 | 53 / 10.76 |

Reading: the rate model is a clear win where the search can pay for its bits —
tex256 qp64 dominates old (5451 B / 33.20 dB vs 7903 B / 33.03), noise2f qp220/255
dominate (73/75 B at the same 10.76 dB as old's 459/80 B), and gen512 qp64 gains
+3.7 dB for 2.4x bits. At qp 220/255 the model matches AVM's *sizes* almost exactly
(tex256 61 B vs AVM 59 B) but not its quality, because the remaining gap there is
intra prediction/search depth (our prediction-only is ~17 dB on gen512 vs AVM's
~33 dB), not the rate model: with residuals priced at AVM's lambda, coding them
cannot pay on blocks our modes predict badly. `AV2_RD_SCALE` below 1 recovers some
of that PSNR at high qp (e.g. tex256 qp220: 90 B / 23.1 dB at 0.05) at the cost of
bits; the default stays at AVM's own 1.0. Encode time is ~1.3-1.5x the old default
on 512x512 (the per-candidate bit walks).

## Parity measurements, prediction-faithful key-frame search (current default)

Four changes to the key-frame intra search, all validated bit-exact (every stream
below decodes SHA-256-identical under `av2dec` and AVM's `avmdec`, and the streams are
identical at any `AV2_ENC_THREADS`):

1. **Wavefront level `2*r + c` instead of diagonals `r + c`.** A block at a
   superblock's top edge may read above-right samples from superblock (r-1, c+1) —
   the raster-order decoder has that superblock decoded (the parser's above-row flag
   line spans the whole superblock row). On diagonal `r + c` that superblock is in the
   *same* wavefront, so the encoder predicted from stale (zero) samples — an
   encoder/decoder prediction mismatch that accumulated across the frame. Levels
   `2r + c` put (r-1, c+1) strictly earlier.
2. **Below-left capped at the superblock bottom** in `tx_corners`, like the parser's
   flags are: the row below the superblock is not decoded yet even in raster order.
   (The encoder's luma reconstruction now matches `av2dec`'s reconstruction-stage
   dump byte-for-byte; checkable with `AV2_ENC_DUMP_RECON=<path>`.)
3. **All seven angle deltas** per directional luma mode (`AV2_ANGLE_STEP`, default 3;
   `=1` restores the old three).
4. **More fully evaluated candidates at high qindex**: from `AV2_FULL_CANDIDATES_HI_Q`
   (default 192) up, `AV2_FULL_CANDIDATES_HI` (default 61 = all of them) candidates are
   fully evaluated per block, because there the residual quantizes away and the mode
   choice is nearly pure prediction. Mode *ranking* stays prediction-error based by
   default; `AV2_RANK_RD=1` ranks by error plus lambda times the mode's symbol bits
   (only with the rate model, `AV2_RD_MODEL=1`). `AV2_UV13=1` additionally searches
   the full 13-mode chroma list (default: the five non-directional uv modes).

Sizes in bytes, PSNR luma in dB, encode time in seconds on the shared 12-thread dev
PC; "base" is 0b0ec85, "AVM" is `avmenc --qp=<qp> --end-usage=q --cpu-used=8
--threads=12 --kf-max-dist=1000 --lag-in-frames=0`:

| clip | qp | base | new default (time) | AVM |
| --- | --- | --- | --- | --- |
| gen512 | 64 | 88771 / 30.93 | 86183 / 32.62 (6.8 s) | 872483 / 47.84 |
| gen512 | 100 | 47813 / 31.52 | 42887 / 32.12 (6.7 s) | 230016 / 38.26 |
| gen512 | 220 | 1880 / 31.24 | 1848 / 31.69 (13.7 s) | 723 / 34.16 |
| gen512 | 255 | 1954 / 25.41 | 1607 / 28.89 (13.9 s) | 345 / 27.82 |
| tex256 | 64 | 7903 / 33.03 | 6423 / 33.13 (0.3 s) | 11022 / 57.15 |
| tex256 | 100 | 2811 / 32.80 | 2600 / 32.95 (0.3 s) | 4630 / 51.57 |
| tex256 | 220 | 172 / 25.22 | 160 / 25.78 (1.8 s) | 60 / 27.15 |
| tex256 | 255 | 116 / 24.99 | 124 / 25.45 (1.8 s) | 47 / 26.30 |
| noise2f | 64 | 24342 / 12.47 | 24369 / 12.47 (0.2 s) | 51220 / 49.87 |
| noise2f | 100 | 19718 / 12.45 | 19741 / 12.45 (0.2 s) | 39146 / 40.89 |
| noise2f | 220 | 2915 / 11.30 | 2962 / 11.29 (0.2 s) | 3101 / 12.48 |
| noise2f | 255 | 72 / 10.76 | 64 / 10.76 (0.5 s) | 53 / 10.76 |

Key-frame prediction-only PSNR (1-frame gen512 at qp255, residual ~ 0):
19.75 dB at base, **28.36 dB** now, AVM 29.05 dB (the old "~17 vs ~33 dB" estimate
was measured differently; at 1f qp220 we now get 369 B / 32.51 dB vs AVM's
160 B / 33.33 dB). At low qp AVM still spends ~10x the bits for much higher PSNR
(gen512 qp64: AVM 872483 B / 47.84 dB) — that gap is the known forward-transform
calibration area (`AV2_FWD_CALIB`), not the mode search. noise2f pays +23..47 B at
equal PSNR for the wider angle search (pure noise: the extra angle deltas overfit
slightly); it stays well below AVM's sizes there.
Remaining gap: AVM's full RDO still wins per bit (gen512 10f qp220: AVM 723 B / 34.16
dB vs our 1848 B / 31.69 dB) — mostly inter-frame ME depth on the 9 inter frames and
CfL/palette for chroma, which the encoder does not code yet. The rate model stays
opt-in (`AV2_RD_MODEL=1`). `AV2_ANGLE_STEP=1` and `AV2_FULL_CANDIDATES_HI=0` restore
the 0b0ec85 search breadth (the streams still differ from 0b0ec85 because the
wavefront and below-left changes are correctness fixes, not knobs).

## Parity measurements, experiment bundle (wt-enc21, all env-gated, default off)

The unpushed pieces from the earlier experiment worktrees were combined here:
`AV2_SB128` (128x128 superblocks), `AV2_TRELLIS` + `AV2_TRELLIS_HI_Q` /
`AV2_TRELLIS_DIST_SCALE` / `AV2_TRELLIS_PRUNE` + `AV2_HQ_SCALE` (the exact-SSE
coefficient trellis with AVM's lambda, force-enabled on key frames at high qindex),
`AV2_CDF_ADAPT` (re-price every symbol on the adapted CDF walk), the
screen-content detector (`intra::looks_like_screen_content`; palette coding itself is
not wired to the chooser, so `palette_on()` stays off), and two bug fixes: a 4-way
*transform* split of a non-square block now quarters the rect (`tx_blocks` assumed
`w == h` — `AV2_RECT_PART` on rect blocks crashed before), and rect *partition*
options are only offered when the sub-block is a real block size (128x32 is not).
With no env var set the streams are byte-identical to 6b76736 (SHA-256 checked on the
gate rows), and every variant below decodes SHA-256-identical under `av2dec` and
`avmdec`. Sizes in bytes, PSNR luma avg over the clip in dB; "base" is 6b76736.

| clip | qp | base | SB128 | SB128+TRELLIS HQ=0.01 | RECT_PART | TRELLIS HQ=0.01 |
| --- | --- | --- | --- | --- | --- | --- |
| gen512 | 64 | 86183 / 32.78 | 86442 / 32.63 | = base | — | = base |
| gen512 | 100 | 42887 / 32.32 | 43215 / 32.28 | = base | — | = base |
| gen512 | 220 | 1184 / 31.70 | **1082 / 32.05** | 1173 / 31.70 | 1416 / 31.87 | 1290 / 31.58 |
| gen512 | 255 | 931 / 28.87 | 829 / 28.16 | 784 / 27.99 | **915 / 29.65** | 871 / 28.42 |
| tex256 | 64 | 6423 / 33.13 | 6328 / 33.09 | = base | — | = base |
| tex256 | 100 | 2600 / 32.95 | 2605 / 32.93 | = base | — | = base |
| tex256 | 220 | 152 / 25.78 | 156 / 25.77 | 72 / 25.98 | 155 / 26.22 | **77 / 26.03** |
| tex256 | 255 | 116 / 25.45 | 116 / 25.50 | 50 / 24.42 | **98 / 26.00** | 55 / 24.37 |
| noise2f | 64 | 24369 / 13.45 | 24365 / 13.46 | = base | — | = base |
| noise2f | 100 | 19741 / 13.39 | 19737 / 13.40 | = base | — | = base |
| noise2f | 220 | 2953 / 12.22 | 2946 / 12.24 | 2644 / 11.62 | 4346 / 12.20 | 2645 / 11.62 |
| noise2f | 255 | 54 / 10.76 | 52 / 10.76 | 46 / 10.76 | 54 / 10.76 | 52 / 10.76 |

Reading: `AV2_SB128=1` is the single best lever — it wins the headline gen512 qp220
row on both axes (-8.6% bits at +0.35 dB, key 445 B / 33.35 dB) and the noise2f
rows, at small losses on gen512 qp64/100 (+0.3-0.8% bits) and qp255 (-0.7 dB).
`AV2_RECT_PART=1` (SB64) buys a lot of high-qp PSNR (gen512 qp255 915 B / 29.65 dB,
key 736 B / 34.28 dB — AVM-level) but costs bits on gen512 qp220 and noise2f qp220,
and is ~5-8x slower. The trellis cuts coefficient volume hard (tex256 qp220: 77 B /
26.03 dB at HQ=0.01, vs AVM 60 B / 27.15) but trades PSNR at a global lambda, so no
single setting is Pareto-better on every row; `AV2_CDF_ADAPT` is neutral-to-negative
on top of it (+44 B on gen512 qp220). Rejected: `AV2_MRL=1` (gen512 qp220 back to
1184 B / 31.79), `AV2_SEG_QMIN=128` (noise2f qp220/255 explode to lossless ~32 KB),
`AV2_TX_SELECT_QMAX=200`, `AV2_UV13=1`, `AV2_INTER_SPLIT=0/32`, `AV2_RD_MODEL=1` on
inter frames (gen512 qp220 324-712 B at 19-27 dB), `AV2_SB128=1 + AV2_RECT_PART=1`
(desyncs on multi-SB frames; works only when the frame is a single superblock).

So no variant is a uniform win on all 12 gate rows vs 6b76736, and the defaults stay
unchanged (byte-identical streams); everything stays env-gated, with `AV2_SB128=1`
the recommended opt-in. Key-frame symbol counts at qp220 (ours base vs SB128 vs AVM,
gen512 key q196 / tex256 key q220 / noise2f key q186): 4483/4583/916 syms (gen512),
2304/2316/250 (tex256), 16719/16721/32 (noise2f) — AVM codes ~5-500x fewer symbols
with big blocks and near-skip residuals, which is the remaining prediction/RD gap.

## Chooser-wired prediction tools and per-qp trellis lambda (wt-enc22, all env-gated)

CfL, the intra edge filter and palette are now wired into the actual chooser/RD (the
decoder already supported all three), and the trellis lambda is per-qp/per-content
instead of one global AV2_HQ_SCALE. All default-off: with no env var set the streams
are byte-identical to 6b76736 (all 12 gate rows re-run, sizes/PSNR equal, SHA-256
parity av2dec == avmdec OK on every row).

- AV2_EDGE=1: sequence nable_intra_edge_filter; the prediction passes the flag to
  the DSP exactly as the decoder does (bit-exact by construction).
- AV2_CFL=1: sequence nable_cfl_intra; the leaf search adds a CfL candidate per
  chroma plane (derived alpha + a least-squares explicit alpha, both predicted from
  the chosen luma reconstruction through the DSP's cfl::predict, so the recon matches
  the decoder sample-exactly), emitting is_cfl + cfl_index/cfl_sign/cfl_alpha
  instead of the uv mode. Rate model prices them (is_cfl_bits, cfl_alpha_bits).
- AV2_PALETTE=1|2: palette candidates in the leaf RD (sizes 2..=8 of the block's most
  frequent colors, nearest-color map, symbol bits priced exactly as emitted). The
  frame-header flag follows AVM: =1 only on frames the screen-content detector
  (intra::looks_like_screen_content) flags, =2 on every frame (avmenc enables the
  tools by a trial encode even when the detector does not fire - on the gate clips it
  does not: gen512 1/1024, tex256 4/256 16x16 blocks have 2..=4 colors).
- Trellis lambda: AV2_TRELLIS_QSTART/AV2_TRELLIS_QMAX ramp a per-qindex multiplier
  (default 192..255, max 1.0 = off), AV2_TRELLIS_SC_MAX a screen-content one,
  AV2_TRELLIS_VAR=1 an optional per-block variance factor in 	rellis_levels;
  AV2_HQ_SCALE still multiplies on top.

Gate numbers (total size / avg PSNR, "base" = 6b76736 default; AVM = avmenc
--end-usage=q --qp --lag-in-frames=0):

| clip | qp | base | CFL=1 | PALETTE=2 | CFL+PAL+EDGE | AVM |
| --- | --- | --- | --- | --- | --- | --- |
| gen512 | 220 | 1184 / 31.70 | 1232 / 31.96 | = base | 1216 / 31.78 | 723 / 34.16 |
| gen512 | 255 | 931 / 28.87 | 1087 / 28.17 | = base | - | - |
| tex256 | 220 | 152 / 25.78 | 162 / 25.78 | = base | 162 / 25.76 | 60 / 27.15 |
| tex256 | 64 | 6423 / 33.13 | 6433 / 33.13 | = base | 7100 / 32.57 | 11022 / 57.15 |
| noise2f | 220 | 2953 / 12.22 | 2962 / 12.22 | = base | 3008 / 12.24 | - |

Key-frame rows: gen512 qp220 key 435 B / 33.19 dB base -> 508 B / 34.45 dB with CFL=1
(AVM's key uses is_cfl on 32/45 blocks; ours with CFL=1 on 48/226). Palette never wins
the RD on the gate clips with the current lambda (at qp220 one bit costs ~7e5 SSE, so
the ~100-bit color maps lose to the zero-residual DC candidate); it does fire and stays
bit-exact on synthetic screen content (av2dec == avmdec SHA-256 at qp 64/100/220/255 on
128x128 and 256x256 screenshots with all tools on). The trellis still over-prunes at
its default (gen512 qp255 key 86 B / 14.77 dB vs base 339 B / 28.36); the per-qp ramp
defaults to off. Rejected for default-on: none of the variants is Pareto-better on all
12 rows (CFL=1 regresses gen512 qp255 size+PSNR and tex256 qp220), so everything stays
env-gated. Remaining gap vs AVM is prediction/RD depth: AVM's low-qp PSNR is far higher
(tex256 qp64 57.15 dB at 11022 B vs our 33.13 dB at 6423 B) and its high-qp frames are
smaller AND better - better inter ME on the 9 gen512 inter frames, MHCCP/BAWP and a
calibrated RD lambda are the next levers.
