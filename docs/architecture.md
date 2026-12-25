# Architecture

## Decision

The CPU parses the bitstream. Vulkan compute does the sample work: inverse
transforms, prediction and the in-loop filters.

## Why parsing stays on the CPU

Each symbol changes the range decoder state, and by default also the
probabilities used for later symbols (section 8.2.6). Symbols within a tile are
therefore strictly sequential, and a frame often has only a few tiles. A GPU
needs thousands of independent work items. A CPU core with a short dependency
chain is the better fit. Tiles are parsed on separate threads.

This is reasoning from the specification, not a measurement. Profile it once
whole frames decode.

## Parsing does not wait for the GPU

Two properties of AV2 matter here:

1. The contexts for reading symbols use the modes and reference frames of
   neighbouring blocks, not their motion vector values or samples (sections 7.11
   and 8.3). Whole frames can therefore be parsed ahead of reconstruction.
2. Motion vectors do depend on samples. With `enable_ref_frame_mvs`, refined
   motion vectors, which are derived from reference samples, are stored with the
   frame (section 7.22) and become candidates for later frames.

So motion vectors are not derived while parsing. The stages of a frame are:

| Stage | Where | Waits for |
| --- | --- | --- |
| 1. Parse symbols into block records and coefficients | CPU, one thread per tile | end-of-frame probabilities of the reference frame |
| 2. Derive motion vectors | CPU | refined motion vectors of the reference frames |
| 3. Predict, inverse transform, reconstruct | GPU | reference samples |
| 4. Deblock, CDEF, CCSO, loop restoration | GPU | stage 3 |

Stage 2 on the CPU means reading refined vectors back from the GPU for each
reference frame, which costs a round trip. On the GPU it would avoid that, but its
candidate scan depends on neighbouring blocks.

Intra blocks need reconstructed neighbours, so stage 3 runs them as a wavefront.
Inter blocks can run all at once. Key frames are the hard case for the GPU.

The CPU gives each transform block a level: one more than the highest level among
the blocks whose samples it reads. Blocks of a level run in one dispatch, with a
barrier between levels. All residuals are computed before that, in parallel.
Test streams have about 40 levels for each step along the diagonal of 64x64
blocks in detailed pictures, and fewer in smooth ones. If that also holds at
3840x2160, a detailed key frame needs a few thousand small dispatches, so the cost
of a level decides its speed.

Measured on a Radeon RX 7900 XT with one synthetic 10-bit 3840x2160 key frame:
1708 levels take 60 ms, or 35 microseconds per level. A 1920x1088 frame has the
same cost per level with a quarter of the blocks, so most of the GPU is idle.
Transforms and all filters together take about 5.5 ms. Preparing and uploading the
input takes 52 ms on one CPU thread. These two are the parts to improve.

There is no AV2 profile in Vulkan Video at the time of writing, so there is no
fixed-function path to use instead.

## Portability

The primary target is the Radeon RX 7900 XT (RDNA 3). The baseline is core
Vulkan 1.3 compute, 64 invocations per workgroup and 32-bit storage. Faster paths
(8- and 16-bit storage, chosen subgroup sizes, integer dot product) are to be
detected at run time and must have a fallback.

## Transform stage

- One pipeline per transform size, through specialization constants. Blocks of a
  size go into one dispatch.
- Transforms are matrix multiplications, as in the specification. The CPU counts
  the columns and rows that hold non-zero coefficients, and the shader skips the rest.
- Samples are 16 bit, packed two per word. Blocks are at least 4 samples wide and
  aligned, so two blocks never write the same word.
- Residuals are stored first and added by the prediction shader.
- The secondary and cross component transforms run on the CPU for now, because
  they touch few coefficients. So do the transforms of lossless blocks.

## Prediction stage

- One shader for all modes; a workgroup handles one transform block. A shader per
  mode is an option if the branches cost too much.
- The CPU finds the blocks that each block reads and sorts all blocks by level. There
  are two ways to run them:
  - All blocks in one dispatch. Workgroups take blocks in order, wait in a loop for the
    ones they read, and set a flag when they are done. A block only waits for earlier
    ones, so this ends if the device keeps running every workgroup it has started.
    Vulkan does not promise that, but current AMD, Nvidia and Intel devices do it.
  - One dispatch per level with a barrier in between, on all other devices.
- The CPU makes all decisions that do not depend on samples, with the same code as
  the CPU decoder (`av2_decoder::recon`, `DirectionalSetup`).

## Inter prediction

- The CPU lists independent parts of up to 16x16 luma samples with their chroma
  (`av2_decoder::plan`). A workgroup handles one part: it refines the motion vectors,
  then predicts luma and chroma. Nothing passes between workgroups, so all parts of a
  frame run in one dispatch.
- Reference pictures stay in device memory. Shaders read them through buffer device
  addresses, which every Vulkan 1.3 device has.
- Blocks that adapt their prediction to their neighbours (BAWP, interintra) and
  residuals follow in the dispatches of the prediction stage above. Most residuals of
  inter blocks have level 1.

## Threads and frames in flight

`av2_gpu::Decoder` runs these at the same time, on different frames:

1. The parser thread turns OBUs into parsed frames. It never waits for samples.
2. The reconstruction thread derives motion vectors, prepares the input of the shaders
   on several cores, and submits the frame.
3. The GPU works on up to four submitted frames, one after the other. Each has its own
   buffers for its input, and holds on to its reference pictures until it is done.

A frame that stores refined motion vectors is submitted in two parts. The first is inter
prediction, which only needs the reference pictures. The CPU can then read the vectors
and prepare the next frame while the GPU does the rest.

## Filter stage

- The planes go through three buffers: reconstructed and deblocked in place, then
  after CDEF and CCSO, then after loop restoration.
- The CPU gives the shaders one word per 4x4 unit of each plane (transform edges
  and size, quantizer index, skip) and one record per 64x64 luma area (tile
  limits, CDEF index, on/off flags). They derive the rest.
- All edges of one deblocking pass run in parallel. This is safe because a filter
  never reads samples that another edge of the same pass changes.
- Samples are fetched one at a time from 32-bit words. Reading each neighborhood
  once per workgroup is the first thing to try if loop restoration is too slow.

## Testing

AVM v1.0.0 is the reference. Each stage has a scalar model checked against AVM,
and the shader is checked against the model. There are no free official
conformance streams known to this project, so test streams come from AVM's
encoder. Software Vulkan drivers show correctness only; never quote their timings
as GPU performance.
