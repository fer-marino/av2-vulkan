# Encoder

`av2enc` encodes a Y4M file with 4:2:0 chroma and 8 or 10 bits, of any size:

    cargo run --release --bin av2enc -- in.y4m out.obu <q> [frames] [key frame interval] [group] [fast]

`q` is base_q_idx of the inter frames: 1 to 255, or 303 with 10 bits. 24 more double the
distance between levels. Without an interval, only the first frame is a key frame. With one of more than 8, a key frame also
comes where `cuts.rs` finds a new scene, which ends the group before. At the same quality, a 1080p
clip of 40 pictures with a cut took 8% less data with it.
`group` is the number of pictures that are coded together, 1 to 16. With 1 there is no delay;
more take less data. With `fast`, the GPU alone decides how pictures are divided into blocks:
about 60% less work for the CPU, and 4% more data. The library has the same as `Encoder` in `crates/av2-encoder`.

## How it works

The stages are made for a device that works on many blocks at the same time. Most of them
still run on the CPU.

0. `schedule.rs` orders the pictures. In a group, the last picture is coded first, then the middle
   of each part. Pictures that others refer to have a lower quantizer index, and are hidden until
   it is their turn (`implicit_output_frame`). The last
   picture of a group has up to 5 references, and the others have the 4 nearest and best ones.
   The device gets each picture once, and keeps it as long as it is needed.
   The stream has the last picture of a group before the other pictures of the group before it.
   Each frame starts as soon as the frames that it can refer to are done: for the last picture of a
   group those before the other pictures of the group before, and for the others the steps before
   theirs. Up to 5 frames are coded at the same time, in any order. The headers list the
   references, because a decoder would else also use frames that were not known. This does not
   depend on how long each frame takes, so the stream is the same on every run.
   The next group is prepared in the meantime. An encoder
   with groups returns pictures up to three groups later.
   For groups, `importance.rs` first searches where each 16x16 block comes from, and adds up
   how much later pictures save because of it. The quantizer of each frame follows from the
   average (the device compares the blocks with what predicts them): if errors count twice as much, its index is 13 lower.
   Pictures between others have an index that is 10 higher than that, which saves 5%. Doing the same for each
   superblock took 3 to 4% more data, so all blocks of a frame have the same quantizer.
   `denoise.rs` averages the key frame, the last and the middle picture of a group with
   up to 8 pictures around or after them, along their motion (`DenoisePass` does this on the device). Pictures
   that differ much more than by noise are left out, so nothing of another scene gets in. At high quality this saves about
   10% of the data. A frame that no other needs is replaced by
   the interpolation of its neighbors (a TIP frame of about 5 bytes) if that costs less.
1. `motion.rs` interpolates each reference between its samples, and finds two
   vectors for each superblock: the best of a dense search within 16 samples, and that of a
   wider search in pictures with a quarter of the width and height. With `AV2_ENC_GPU=1` the
   dense search runs on the GPU (`PlanPass`). The interpolation of the
   whole frame (TIP) is searched like another reference. Vectors have 1/8 sample up to a
   quantizer index of 130, and 1/4 sample above it.
   `warp.rs` fits warps to blocks: from the gradients of the prediction and what is left of the
   source, it solves for the movement and either zoom and rotation, or four free parameters. It
   starts from the vector and from the warp of a neighbor. A difference of brightness is left out
   of the model, since it takes few bits as a coefficient.
2. `analysis.rs` divides each superblock into blocks of 64x64 to 8x8 samples, by halves (and where these
   help, by three or four parts) in
   both directions, and chooses intra modes, one motion vector, the average of two
   references, or the interpolation along the motion field (TIP). Costs are squared errors plus an estimate of the bits. All decisions use decoded
   neighbors and the candidate vectors that the decoder will have, so a superblock needs those to
   the left, above, and above to the right, and starts as soon as these are done. With
   source samples instead, which would need no order, key frames took about 25% more data.
   With a GPU, `plan.rs` first lets it look at all blocks that a frame can have at once
   (`PlanPass` in `crates/av2-gpu`): each of the 434 areas that a superblock can be divided into
   gets the best vector in each reference and in the interpolation, the best pair of vectors, warps
   in the two best references, and an estimate of what each of these costs, from the number and size
   of the coefficients. The estimate is within 5% of the exact cost of the same prediction. The search compares a half or
   a quarter of the samples of areas with 512 or more, which finds nearly the same vectors. 13 intra
   modes are compared by their transformed differences to the samples around each area, and the
   costs of the best 3 for luma and 2 for chroma are estimated. No area waits for
   its neighbors, only parts for the vector of the whole. The device does this for up to
   four groups of superblock rows one after the other, and the CPU begins with the first ones in the
   meantime. Where the squared error of the whole is
   worth less than 160 bits, its parts are skipped, which are 70% of the samples of all areas in
   small film clips. With `fast`, these are 300 bits, and references that cost twice as much as
   the best one around an area are not tried in it. The CPU then adds up the best way to divide
   each area, and the analysis only tries the ways within 20% of the best, up to two
   divisions, and the kinds of motion within 50% of the best. With `fast`, these are ways within 10%
   for areas of up to 256 samples, only the best way for others, and kinds within 15%. In frames that no other frame uses, which are
   half of all, it is only the best way, and the device skips intra modes where they cost more than motion. Of all vectors
   and warps that these lead to for a block, only the four with the least transformed luma differences
   are coded to compare them. This takes about 4 to 6% more data in
   groups of 16 pictures. The ways to divide a whole superblock are
   tried at the same time. Trying only the best way takes about 10% more, for a small part of
   the work. The streams therefore differ from those without a GPU.

   Key frames depend on decoded neighbors more than inter frames do, so the GPU also decodes them
   (`TrialPass`, planned by `trial.rs`). In each step it takes the blocks that have all their
   neighbors, compares all 61 luma modes and 10 ways to predict chroma for each, and
   decodes the block with the best. Squares of 16, 32 and 64 samples can be divided in up to 4, 8
   and 8 ways at the same time, each in memory of its own, and the best one is copied to the
   picture. Which ways these are follows from the estimates of `PlanPass`. For
   these, blocks of 32x32 samples that are coded without prediction stand for the decoded ones around
   each area, because they have about the same noise. Estimates next to source samples led to up to
   10% more data at low quality. The CPU gets the best four modes and three ways and compares only these, with the
   exact costs. It begins as soon as the first superblocks are decoded.
   The device does not wait for the superblock above and to the right, which takes a quarter less time
   and 0.2% more data. Without that last comparison key frames take 10% more luma data than those of the
   CPU, and with it about 4%.
3. `recon.rs` transforms and quantizes. Each level is the one with the least cost, by a table of
   bits that was measured with streams of this encoder. The squared errors of chroma count more,
   because its quantizer is finer.
   Luma uses trellis coded quantization: two sets of levels, half a step apart, and whether the levels
   so far are even or odd says which one is next. `trellis.rs` finds the cheapest path through all
   levels, with the bits that they take by the probabilities at the start of the frame
   (`LevelBits`). This is done for each trial in key frames, but only for the blocks that are kept
   in other frames. Two 1080p clips took 1 to 2% less data for no measurable time. With bits from the fixed
   table, it took more data than without it.
   Frames have whole superblocks, so up to 63 rows and columns are never shown. The residual is 0
   there, on the device too. Before, up to a tenth of the coefficients of inter frames went there
   with 544 rows, for about 3% of the data.
   Hiding the parity of the first level, which AV2 has instead, gained nothing in five variants.
4. `coder.rs` and `TileSymbols` in the bitstream crate turn the decisions into symbols. The tile parser of
   the decoder runs on these to find their contexts, while an arithmetic encoder writes them
   (`tile_writer.rs`, `symbol_writer.rs`).
5. `filters.rs` tries parameters of the deblocking filter, CDEF and the guided detail filter for the
   whole frame, and keeps the best ones. With a GPU, these trials run on it. Only samples that are
   shown count: frames are padded to whole superblocks, and the padding can have large errors.
6. The next frames refer to the filtered samples. The CPU decoder only follows the headers and the
   motion of the frame.

Used of AV2: all angles and smooth modes of intra prediction with edge filters and IBP, chroma
from luma of all kinds, a quantizer of its own for chroma, CDFs from the last frame, up
to 5 reference frames, compound prediction by averages, TIP frames and blocks, warps (those of
neighbors, or with two or four new parameters), vectors of 1/4 or 1/8 sample with candidates from
the motion of the references, transforms with 4 to 64 samples (DCT
and both directions of the ADST, with a secondary transform for intra blocks), deblocking, CDEF
and the guided detail filter with one strength per frame. The sequence turns all other tools off.

`ForwardPass` in `crates/av2-gpu`, the forward DCT and quantization on the GPU, has the scale
that the decoder expects, but the encoder does not use it yet.

## Quality

Measured on 2026-12-31 with three parts of the film Tears of Steel (`q` 80 to 200, no
frames ahead of time for both). The numbers say how much more data than AVM v1.0.0
(`avmenc --cpu-used=9 --end-usage=q --lag-in-frames=0`) is needed for the same PSNR, over the
range that both reach. The clips are small and short, because this build of AVM has no SIMD.

| 320x192, 6 frames | luma | chroma |
| --- | --- | --- |
| a | -15% | -34% |
| b | -18% | -4% |
| c | -20% | -12% |

With `--cpu-used=5` AVM itself needs about 1% less luma data than with 9, and with 2 about 12%
less for luma and 14% less for chroma.

With pictures ahead of time both are about the same: with `--lag-in-frames=19` against groups of 16,
25 frames of the parts b and c of the film take 3% more luma data, part d 4% less (0.3% more on
average), and all of them on average 5% less chroma data than AVM with `--cpu-used=9`. Before
the blocks with more than two parts, single key frames (5 pictures of the film) took 4% more for
luma and 22% less for chroma.

Larger pictures are further behind. On 2027-01-01, four film scenes with 960x544 samples, 10 bits
and 33 pictures took this much more data than AVM with `--cpu-used=9 --lag-in-frames=19`, at the
same (3 * luma PSNR + chroma PSNR) / 4, with `q` 150 to 210 and groups of 16:

| | normal | `fast` |
| --- | --- | --- |
| people on a crosswalk | 10% | 22% |
| dance | 12% | 21% |
| dark dinner | 7% | 16% |
| driving | 24% | 32% |

Scores that are closer to what people see agree with this. With normal quality, the mean of the four
scenes is 14% for luma PSNR, 10% for SSIMULACRA2, 9% for Butteraugli and 18% for CVVDP.

AVM itself needs 7 to 10% more data without the tools that this encoder does not use, such as
refined motion, masks for two references, loop restoration and CCSO. Without a GPU, the files of this encoder are about 6% smaller.

Earlier versions of this encoder had a wrong scale of the forward transform, which limited
luma to about 34 dB on key frames of the same film.

## Speed

With `AV2_ENC_GPU=1` on a Radeon 7900 XT and a Ryzen 5 5600X (6 cores), on 2027-01-01, with groups
of 16 and `fast`, 129 pictures each:

| `q` 150 | 8 bits | 10 bits |
| --- | --- | --- |
| film, 1920x856 | 31 per second | 33 per second |
| camera pan over a town, 1920x1080 | 24 | 25 |

Pictures with 8 bits take 5 to 7% less luma data and 9 to 11% less chroma data if they are coded with
10 bits (`10bit`), at the same PSNR after rounding to 8 bits again.

This takes about 1.6 GB of memory. Groups of 8 take 8 to 11% more data for about the same time. Before the last
change `fast` took 11% more data than without for the film, and a third of the time; the change saves
3 to 4% of it.

## What is missing

- transforms with an identity, and transform partitions
- blocks with sides of 4 samples, and separate blocks for chroma
- warps that are fitted to neighbors or continue them, and compound types other than averages
- no gain in the comparison with AVM: brightness of blocks from their neighbors (BAWP), and data
  driven transforms (DDT)
- on the GPU: the reconstruction of inter frames
- not tried here yet: superblocks of 128x128 samples (with AVM at 320x192 they made one of three
  clips better, one worse, and one the same), and palettes for screen recordings
- speed: without a GPU, a 320x192 picture takes about a second of CPU time

## Tests

`cargo test --release -p av2-encoder` compares the reconstruction of the encoder with that of
the decoder, sample by sample, for sizes that are no multiple of a superblock, 8 and 10 bits,
and the whole range of quantizers. To compare with AVM, build it with
`-DENABLE_EXAMPLES=1 -DAVM_TARGET_CPU=generic -DCONFIG_TENSORFLOW_LITE=0
-DCONFIG_ML_PART_SPLIT=0 -DCONFIG_DIP_EXT_PRUNING=0`, and decode the stream with
`avmdec --rawvideo -o out.yuv out.obu`.
