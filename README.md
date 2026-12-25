# av2-vulkan

An AV2 video codec in Rust, with reconstruction in Vulkan compute shaders.
It targets the [AV2 v1.0.0 specification](https://av2.aomedia.org/). The decoder
comes first. The encoder will reuse its reconstruction stages.

**Status: early work. It cannot decode video yet.**

| Part | State |
| --- | --- |
| OBU framing, sequence header | done, compared with the reference decoder on 7 streams |
| Inverse primary transforms, including lossless | done on CPU and GPU, bit-exact with the reference decoder |
| Frame headers, symbol decoding, block parsing | not started |
| Secondary transform, dequantization | not started |
| Intra and inter prediction | not started |
| Deblocking, CDEF, CCSO, loop restoration, film grain | not started |
| Encoder | not started |

## Layout

- `crates/av2-bitstream`: header parsing. No unsafe code, no dependencies.
- `crates/av2-dsp`: scalar kernels that follow the specification literally. They
  are the model that the shaders are tested against.
- `crates/av2-gpu`: Vulkan device handling and compute stages.
- `docs/architecture.md`: what runs where, and why.
- `tools`: generators for tables and reference test data.

## Build and test

Needs Rust and, for the GPU tests, a Vulkan 1.3 driver. A software driver such as
lavapipe (`mesa-vulkan-drivers`) is enough to check correctness.

    cargo test --workspace

- `AV2_GPU=<text>` selects the device whose name contains the text.
- `AV2_VALIDATION=1` enables the Khronos validation layer.

`glslangValidator` is used if installed; otherwise the build uses the checked-in
SPIR-V. After a shader change, update that file too:

    glslangValidator -V --target-env vulkan1.3 \
      crates/av2-gpu/shaders/inverse_transform.comp \
      -o crates/av2-gpu/shaders/inverse_transform.spv

## License

BSD 2-Clause, see `LICENSE`, except for the third-party material below.

## Third-party material

The transform kernels come from the tables attached to the AV2 specification.
`tools/avm-v1.0.0-dump-seq.patch` contains lines of the AVM reference software,
which is under the BSD 3-Clause Clear License (`third_party/avm/LICENSE`). That
license grants no patent rights; the Alliance for Open Media Patent License 1.0
is in `PATENTS`.
