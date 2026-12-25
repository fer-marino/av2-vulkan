// Prints a hash of the reference decoder's output for every inverse transform.
// Build against AVM v1.0.0; see tools/README.md. The test data must match
// crates/av2-dsp/src/testing.rs.
#include <stdio.h>
#include <string.h>
#include "config/av2_rtcd.h"
#include "av2/common/av2_txfm.h"
#include "av2/common/blockd.h"

static uint32_t state;
static uint32_t next(void) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

static int run(int size, int type, int bd, int ddt, int lossless) {
  const int w = tx_size_wide[size], h = tx_size_high[size];
  const int cw = w < 32 ? w : 32, ch = h < 32 ? h : 32;
  uint32_t hash = 0x811c9dc5u;
  state = 1 + size + 32 * type + 512 * ddt + 1024 * bd;
  for (int fill = 0; fill < 3; fill++) {
    int32_t coefs[4096] __attribute__((aligned(32))) = { 0 };
    uint16_t dst[4096] __attribute__((aligned(32)));
    const int32_t limit = 1 << (bd + 7);
    for (int i = 0; i < cw * ch; i++) {
      const uint32_t r = next();
      if (fill == 0) coefs[i] = (int32_t)(r % (2 * limit)) - limit;
      if (fill == 1 && i % cw < 4 && i / cw < 4) coefs[i] = (int32_t)(r % 2048) - 1024;
      if (fill == 2 && i == 0) coefs[i] = (int32_t)(r % 8192) - 4096;
    }
    for (int i = 0; i < w * h; i++) dst[i] = next() & ((1 << bd) - 1);
    if (lossless) {
      av2_highbd_iwht4x4_16_add_c(coefs, dst, w, bd);
    } else {
      TxfmParam p;
      memset(&p, 0, sizeof(p));
      p.tx_size = size;
      p.tx_type = type;
      p.bd = bd;
      p.use_ddt = ddt;
      p.eob = cw * ch;
      inv_txfm_c(coefs, dst, w, &p);
    }
    for (int i = 0; i < w * h; i++) {
      hash = (hash ^ (dst[i] & 255)) * 0x01000193u;
      hash = (hash ^ (dst[i] >> 8)) * 0x01000193u;
    }
  }
  return printf("%d %d %d %d %08x\n", size, lossless ? -1 : type, bd, ddt, hash);
}

// ADST and flipped ADST exist up to 16 samples.
static int exists(int t, int n) { return n <= 16 || t == DCT2 || t == IDT; }

int main(void) {
  for (int bd = 8; bd <= 10; bd += 2) {
    for (int size = 0; size < TX_SIZES_ALL; size++)
      for (int type = 0; type < 16; type++)
        for (int ddt = 0; ddt < 2; ddt++)
          if (exists(g_hor_tx_type[type], tx_size_wide[size]) &&
              exists(g_ver_tx_type[type], tx_size_high[size]))
            run(size, type, bd, ddt, 0);
    run(0, 0, bd, 0, 1);
  }
  return 0;
}
