# Reference data

Everything here uses AVM at tag `v1.0.0` (<https://github.com/AOMediaCodec/avm>),
configured in `$BUILD` from the sources in `$AVM`.

`avm-v1.0.0-dump.patch` adds the dumps below to `avmdec`.

Sequence header dumps (`crates/av2-bitstream/tests/data/*.seq`):

    git -C $AVM apply $PWD/tools/avm-v1.0.0-dump.patch   # then rebuild avmdec
    AV2_DUMP_SEQ=1 $BUILD/avmdec --rawvideo -o /dev/null stream.obu 2>&1 \
      | grep -E '^[][a-z_0-9]+=-?[0-9]+$' | grep -v '^bits=' | awk -F= '!s[$1]++'

The streams are synthetic patterns encoded with `avmenc --obu`.

Key frames (`crates/av2-decoder/tests/data/*.obu`) are synthetic pictures, encoded
with `avmenc --obu --limit=1 --end-usage=q --qp=<0..255>` and
`--cpu-used=1`; faster settings leave out many coding tools. `reference.txt` has
the 64-bit FNV-1a hash of each output of `avmdec --rawvideo`.

Inter frames (`crates/av2-decoder/tests/data/inter/*.obu`) are short synthetic clips
that move, zoom or change scene, encoded with `--cpu-used=1` to `--cpu-used=4`. Each
stream turns on tools that others leave out, such as `--sb-size=256`,
`--resize-mode=3`, `--enable-opfl-refine=2`, `--film-grain-test=2` or `--qp=200` for frames that are only
interpolated. Check the line coverage of the decoder to see what is missing.

Streams in `crates/av2-decoder/tests/data/others` are from other encoders, which use what
`avmenc` does not: `cdef_without_skips` is from <https://github.com/mizuyoukanao/anygpuav1>
(`solo_av2 <in.yuv> <out.obu> 192 128 4 --q 130`) and turns CDEF off for blocks without
residuals. The hashes are those of `avmdec` too.

To find the first difference in a stream, compare the samples after each stage,
then the decoded symbols:

    AV2_DUMP_PLANES=ref AV2_TRACE=ref.trace $BUILD/avmdec --rawvideo -o ref.yuv stream.obu
    AV2_DUMP_PLANES=own cargo run --release --bin av2dec -- stream.obu own.yuv
    cmp ref.recon own.recon      # also .deblock, .cdef, .ccso
    cargo run -p av2-bitstream --example parse --features trace -- stream.obu > own.trace

The first two columns of the traces are equal if all symbols are. AVM does not
write the later stages if it skips these filters.

## Public AV2 sample streams

<https://ewouth.github.io/AV2/samples/> has AV2 streams (IVF) of real clips, for
checking a decoder against AVM. Convert to the OBU stream format and run the GPU
decoder tests on them:

    cargo run --release -p av2-bitstream --example ivf2obu -- stream.ivf stream.obu
    AV2_STREAMS=<dir with .obu files> cargo test --release -p av2-gpu --test frames

    # decode speed:
    cargo run --release -p av2-gpu --example bench_decode -- stream.obu

The MD5 on that page is what `avmdec --md5 stream.ivf` prints, which is the MD5 of
Y4M output (a `YUV4MPEG2` header and a `FRAME` line per picture around the samples).
It is not the MD5 of the raw planes, so it does not match a hash of the output of
`avmdec --rawvideo` or `av2dec`, even for a decoder that is bit-exact. To compare
with raw output, use `avmdec --rawvideo --md5 stream.ivf`, or decode with both
decoders and `cmp` the files. The streams of October 2026 decode bit-exact with
AVM v1.0.0.

`crates/av2-gpu/tests/data/intrabc_inter.obu` is the first 20 frames of
`Wikipedia_1920x1080p30_screen_qp135_130f`, cut before a temporal delimiter. Its
inter frames use intra block copy, which the other test streams only use in key
frames.

Inverse transform hashes (`crates/av2-dsp/tests/golden_txfm.txt`):

    clang -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections -I$BUILD -I$AVM \
      -o golden_txfm tools/golden_txfm.c \
      $AVM/av2/common/{idct,av2_inv_txfm2d,txb_common}.c

Kernel tables: see `gen_tables.py`.
