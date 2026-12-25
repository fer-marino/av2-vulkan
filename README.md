# av2-vulkan

An AV2 video codec in Rust, with reconstruction in Vulkan compute shaders.
It targets the [AV2 v1.0.0 specification](https://av2.aomedia.org/). The decoder
comes first. The encoder will reuse its reconstruction stages.

**Status: early work. It decodes key frames and inter frames, on the CPU or with all
sample work on the GPU. There is no player yet, and speed is still to be worked on.**

| Part | State |
| --- | --- |
| Headers, symbol decoding, block parsing | done, except for intra block copy, user-defined quantizer matrices and the frame types listed below |
| Motion vectors | done, on the CPU |
| Prediction, transforms and in-loop filters on the CPU | done, bit-exact with the reference decoder |
| Prediction, transforms and in-loop filters on the GPU | done, bit-exact with the CPU decoder |
| Bridge frames, switch and random access frames, headers for several frames, backward reference updates | not started |
| Film grain | not started |
| Encoder | not started |

"Bit-exact" means that every sample matches AVM v1.0.0 on the test streams.
These cover 8 and 10 bit, 4:0:0 to 4:4:4, lossless, screen content, tiles,
scaled references, and all prediction tools for inter blocks.

## Layout

- `crates/av2-bitstream`: parses headers and tile data. No unsafe code.
- `crates/av2-dsp`: scalar kernels that follow the specification literally. They
  are the model that the shaders are tested against.
- `crates/av2-decoder`: the CPU decoder, which is the model for the GPU decoder.
  It is written for clarity, not speed.
- `crates/av2-gpu`: Vulkan device handling and compute stages.
- `docs/architecture.md`: what runs where, and why.
- `tools`: generators for tables and reference test data.

## Build and test

Needs Rust and, for the GPU tests, a Vulkan 1.3 driver. A software driver such as
lavapipe (`mesa-vulkan-drivers`) is enough to check correctness.

    cargo test --workspace

To decode a stream to raw planar video:

    cargo run --release --bin av2dec -- input.obu output.yuv

- `AV2_GPU=<text>` selects the device whose name contains the text.
- `AV2_WAIT=0` or `1` selects how blocks wait for their neighbours, see the prediction
  stage in docs/architecture.md.
- `AV2_VALIDATION=1` enables the Khronos validation layer.

`glslangValidator` is used if installed; otherwise the build uses the checked-in
SPIR-V. After a shader change, update those files too:

    cd crates/av2-gpu/shaders
    for s in *.comp; do glslangValidator -V --target-env vulkan1.3 $s -o ${s%.comp}.spv; done

To time the decoding of a stream, encode a large clip and run the benchmark:

    cargo run --release -p av2-decoder --example test_clip -- 3840 2160 10 clip.y4m 4
    avmenc --obu --cpu-used=9 --enable-intrabc=0 --end-usage=q --qp=120 clip.y4m -o clip.obu
    cargo run --release -p av2-gpu --example bench_decode -- clip.obu

## License

BSD 2-Clause, see `LICENSE`, except for the third-party material below.

## Third-party material

The transform kernels come from the tables attached to the AV2 specification.
`tools/avm-v1.0.0-dump.patch` contains lines of the AVM reference software,
which is under the BSD 3-Clause Clear License (`third_party/avm/LICENSE`). That
license grants no patent rights; the Alliance for Open Media Patent License 1.0
is in `PATENTS`.
