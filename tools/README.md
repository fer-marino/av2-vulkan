# Reference data

Everything here uses AVM at tag `v1.0.0` (<https://github.com/AOMediaCodec/avm>),
configured in `$BUILD` from the sources in `$AVM`.

Sequence header dumps (`crates/av2-bitstream/tests/data/*.seq`):

    git -C $AVM apply $PWD/tools/avm-v1.0.0-dump-seq.patch   # then rebuild avmdec
    AV2_DUMP_SEQ=1 $BUILD/avmdec --rawvideo -o /dev/null stream.obu 2>&1 \
      | grep -E '^[][a-z_0-9]+=-?[0-9]+$' | grep -v '^bits=' | awk -F= '!s[$1]++'

The streams are synthetic patterns encoded with `avmenc --obu`.

Inverse transform hashes (`crates/av2-dsp/tests/golden_txfm.txt`):

    clang -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections -I$BUILD -I$AVM \
      -o golden_txfm tools/golden_txfm.c \
      $AVM/av2/common/{idct,av2_inv_txfm2d,txb_common}.c

Kernel tables: see `gen_tables.py`.
