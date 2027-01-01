#!/usr/bin/env bash
set -euo pipefail

CC="${CC:-gcc}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# 1. Syntax-check VLC plugin against minimal stub headers.
mkdir -p "$tmp/vlc"
cat > "$tmp/vlc/vlc_common.h" <<'EOF'
#ifndef VLC_COMMON_H
#define VLC_COMMON_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t vlc_fourcc_t;
typedef int64_t vlc_tick_t;
typedef struct vlc_object_t { int unused; } vlc_object_t;
#define VLC_TICK_INVALID INT64_MIN
#define VLC_FOURCC(a,b,c,d) ((vlc_fourcc_t)(a) | ((vlc_fourcc_t)(b)<<8) | ((vlc_fourcc_t)(c)<<16) | ((vlc_fourcc_t)(d)<<24))
#define VLC_CODEC_GREY VLC_FOURCC('G','R','E','Y')
#define VLC_CODEC_GREY_10L VLC_FOURCC('G','0','L','1')
#define VLC_CODEC_GREY_12L VLC_FOURCC('G','2','L','1')
#define VLC_CODEC_I420 VLC_FOURCC('I','4','2','0')
#define VLC_CODEC_I420_10L VLC_FOURCC('I','0','L','1')
#define VLC_CODEC_I420_12L VLC_FOURCC('I','2','L','2')
#define VLC_CODEC_I422 VLC_FOURCC('I','4','2','2')
#define VLC_CODEC_I422_10L VLC_FOURCC('I','2','L','1')
#define VLC_CODEC_I422_12L VLC_FOURCC('I','2','L','3')
#define VLC_CODEC_I444 VLC_FOURCC('I','4','4','4')
#define VLC_CODEC_I444_10L VLC_FOURCC('I','4','L','1')
#define VLC_CODEC_I444_12L VLC_FOURCC('I','4','L','2')
#define VLC_SUCCESS 0
#define VLC_EGENERIC -1
#define VLC_ENOMEM -2
#define unlikely(x) (x)
#define N_(x) (x)
static inline void msg_Warn(void *o, const char *fmt, ...) { (void)o; (void)fmt; }
static inline void msg_Err(void *o, const char *fmt, ...) { (void)o; (void)fmt; }
static inline void *vlc_obj_malloc(vlc_object_t *o, size_t n) { (void)o; (void)n; return NULL; }
static inline bool var_InheritBool(vlc_object_t *o, const char *name) { (void)o; (void)name; return false; }
#endif
EOF
cat > "$tmp/vlc/vlc_plugin.h" <<'EOF'
#ifndef VLC_PLUGIN_H
#define VLC_PLUGIN_H
#define SUBCAT_INPUT_VCODEC 1
#define vlc_module_begin() static void vlc_stub_mod(void) {
#define set_shortname(x) (void)(x);
#define set_description(x) (void)(x);
#define set_capability(x, y) (void)(x); (void)(y);
#define set_callbacks(a, b) (void)(a); (void)(b);
#define set_subcategory(x) (void)(x);
#define add_bool(a, b, c, d) (void)(a); (void)(b); (void)(c); (void)(d);
#define vlc_module_end() (void)vlc_stub_mod; }
#endif
EOF
cat > "$tmp/vlc/vlc_codec.h" <<'EOF'
#ifndef VLC_CODEC_H
#define VLC_CODEC_H
#include <vlc_common.h>
#define VLCDEC_SUCCESS 0
#define VLCDEC_EGENERIC -1
#define VLCDEC_ECRITICAL -2
#define BLOCK_FLAG_CORRUPTED 1
#define BLOCK_FLAG_END_OF_SEQUENCE 2
enum { COLOR_PRIMARIES_UNDEF, COLOR_PRIMARIES_BT601_525, COLOR_PRIMARIES_BT601_625, COLOR_PRIMARIES_BT709, COLOR_PRIMARIES_BT2020 };
enum { TRANSFER_FUNC_UNDEF, TRANSFER_FUNC_SRGB, TRANSFER_FUNC_BT709, TRANSFER_FUNC_SMPTE_ST2084, TRANSFER_FUNC_HLG };
enum { COLOR_SPACE_UNDEF, COLOR_SPACE_BT601, COLOR_SPACE_BT709, COLOR_SPACE_BT2020 };
enum { COLOR_RANGE_UNDEF, COLOR_RANGE_LIMITED, COLOR_RANGE_FULL };
typedef struct {
    vlc_fourcc_t i_chroma;
    unsigned i_width, i_height;
    unsigned i_visible_width, i_visible_height;
    unsigned i_sar_num, i_sar_den;
    unsigned i_frame_rate, i_frame_rate_base;
    int primaries, transfer, space, color_range;
} video_format_t;
typedef struct { vlc_fourcc_t i_codec; video_format_t video; } es_format_t;
typedef struct { uint8_t *p_pixels; ptrdiff_t i_pitch; } plane_t;
typedef struct { plane_t p[3]; bool b_progressive; vlc_tick_t date; } picture_t;
typedef struct { const uint8_t *p_buffer; size_t i_buffer; uint32_t i_flags; vlc_tick_t i_pts; vlc_tick_t i_dts; } block_t;
typedef struct decoder_t {
    const es_format_t *fmt_in;
    es_format_t fmt_out;
    void *p_sys;
    int (*pf_decode)(struct decoder_t *, block_t *);
    void (*pf_flush)(struct decoder_t *);
} decoder_t;
static inline void block_Release(block_t *b) { (void)b; }
static inline int decoder_UpdateVideoFormat(decoder_t *d) { (void)d; return 0; }
static inline picture_t *decoder_NewPicture(decoder_t *d) { (void)d; return NULL; }
static inline void decoder_QueueVideo(decoder_t *d, picture_t *p) { (void)d; (void)p; }
#endif
EOF
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only -I crates/av2-ffi/include -I "$tmp/vlc" contrib/vlc-av2/av2.c
echo "vlc plugin syntax check: OK"

# 2. Syntax-check FFmpeg decoder and encoder plugins against minimal stub headers.
mkdir -p "$tmp/ff/libavutil"
cat > "$tmp/ff/libavutil/buffer.h" <<'EOF'
#ifndef STUB_AVUTIL_BUFFER_H
#define STUB_AVUTIL_BUFFER_H
#include <stddef.h>
#include <stdint.h>
typedef struct AVBufferRef AVBufferRef;
#define AV_BUFFER_FLAG_READONLY (1 << 0)
static inline AVBufferRef *av_buffer_create(uint8_t *data, size_t size,
                                            void (*free)(void *opaque, uint8_t *data),
                                            void *opaque, int flags) {
    (void)data; (void)size; (void)free; (void)opaque; (void)flags;
    return NULL;
}
#endif
EOF
cat > "$tmp/ff/libavutil/fifo.h" <<'EOF'
#include <stddef.h>
#define AV_FIFO_FLAG_AUTO_GROW 1
typedef struct AVFifo AVFifo;
static inline AVFifo *av_fifo_alloc2(size_t count, size_t size, unsigned flags) {
    (void)count; (void)size; (void)flags;
    return NULL;
}
static inline int av_fifo_write(AVFifo *f, const void *buf, size_t n) { (void)f; (void)buf; (void)n; return 0; }
static inline int av_fifo_read(AVFifo *f, void *buf, size_t n) { (void)f; (void)buf; (void)n; return 0; }
static inline void av_fifo_reset2(AVFifo *f) { (void)f; }
static inline void av_fifo_freep2(AVFifo **f) { (void)f; }
EOF
cat > "$tmp/ff/libavutil/frame.h" <<'EOF'
/* AVFrame is in the stub of avcodec.h. */
EOF
cat > "$tmp/ff/libavutil/macros.h" <<'EOF'
#define FFMIN(a, b) ((a) > (b) ? (b) : (a))
#define FFMAX(a, b) ((a) > (b) ? (a) : (b))
EOF
cat > "$tmp/ff/libavutil/mem.h" <<'EOF'
#include <stddef.h>
#include <stdint.h>
#define LIBAVUTIL_VERSION_INT 1
#define AV_NOPTS_VALUE INT64_MIN
#define AVERROR(e) (-(e))
#define AVERROR_EOF (-1)
#define AVERROR_EXTERNAL (-2)
#define AVERROR_INVALIDDATA (-3)
#define ENOMEM 12
#define AV_LOG_ERROR 1
#define AV_LOG_WARNING 2
#define AV_LOG_INFO 3
#define av_cold
static inline void *av_malloc(size_t size) { (void)size; return NULL; }
static inline void av_free(void *ptr) { (void)ptr; }
static inline void av_log(void *ctx, int level, const char *fmt, ...) { (void)ctx; (void)level; (void)fmt; }
static inline const char *av_default_item_name(void *ctx) { (void)ctx; return ""; }
EOF
cat > "$tmp/ff/libavutil/opt.h" <<'EOF'
#include <stdint.h>
#define AV_OPT_FLAG_VIDEO_PARAM 1
#define AV_OPT_FLAG_DECODING_PARAM 2
#define AV_OPT_FLAG_ENCODING_PARAM 4
enum AVOptionType { AV_OPT_TYPE_INT, AV_OPT_TYPE_STRING, AV_OPT_TYPE_INT64, AV_OPT_TYPE_BOOL };
typedef struct AVOption {
    const char *name; const char *help; int offset; enum AVOptionType type;
    union { int64_t i64; const char *str; } default_val;
    double min; double max; int flags;
} AVOption;
typedef struct AVClass {
    const char *class_name; const char *(*item_name)(void *); const AVOption *option; int version;
} AVClass;
EOF
cat > "$tmp/ff/libavutil/pixfmt.h" <<'EOF'
enum AVPixelFormat {
    AV_PIX_FMT_NONE = -1,
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10LE, AV_PIX_FMT_GRAY12LE,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P12LE,
    AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P12LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P12LE,
};
#define AV_PIX_FMT_YUV420P10 AV_PIX_FMT_YUV420P10LE
enum AVColorPrimaries { AVCOL_PRI_UNSPECIFIED = 2 };
enum AVColorTransferCharacteristic { AVCOL_TRC_UNSPECIFIED = 2 };
enum AVColorSpace { AVCOL_SPC_UNSPECIFIED = 2 };
enum AVColorRange { AVCOL_RANGE_UNSPECIFIED = 0, AVCOL_RANGE_MPEG = 1, AVCOL_RANGE_JPEG = 2 };
enum AVPictureType { AV_PICTURE_TYPE_NONE = 0, AV_PICTURE_TYPE_I = 1 };
EOF
cat > "$tmp/ff/avcodec.h" <<'EOF'
#include <stdint.h>
#include "libavutil/buffer.h"
#define AVMEDIA_TYPE_VIDEO 0
#define AV_CODEC_ID_AV2 999
#define AV_CODEC_CAP_DR1 2
#define AV_CODEC_CAP_DELAY 1
#define AV_FRAME_FLAG_KEY (1 << 1)
#define AV_PKT_FLAG_KEY 1
typedef struct AVRational { int num; int den; } AVRational;
typedef struct AVFrame {
    uint8_t *data[4]; int linesize[4]; int width, height, format; int64_t pts;
    int flags; enum AVPictureType pict_type;
    AVBufferRef *buf[8];
    enum AVColorPrimaries color_primaries;
    enum AVColorTransferCharacteristic color_trc;
    enum AVColorSpace colorspace;
    enum AVColorRange color_range;
    AVRational sample_aspect_ratio;
} AVFrame;
typedef struct AVPacket { uint8_t *data; int size; int64_t pts; int64_t dts; int flags; } AVPacket;
typedef struct AVCodecContext {
    void *priv_data; enum AVPixelFormat pix_fmt; int width, height, coded_width, coded_height;
    int gop_size, has_b_frames;
    AVRational sample_aspect_ratio;
} AVCodecContext;
typedef struct AVCodec {
    const char *name; const char *long_name; int type; int id; int capabilities;
    const enum AVPixelFormat *pix_fmts; const AVClass *priv_class;
} AVCodec;
static inline AVPacket *av_packet_alloc(void) { return NULL; }
static inline void av_packet_free(AVPacket **pkt) { (void)pkt; }
static inline void av_frame_unref(AVFrame *f) { (void)f; }
static inline AVFrame *av_frame_alloc(void) { return NULL; }
static inline void av_frame_free(AVFrame **f) { (void)f; }
EOF
cat > "$tmp/ff/codec_internal.h" <<'EOF'
#define CODEC_LONG_NAME(x) .p.long_name = (x)
#define FF_CODEC_RECEIVE_FRAME_CB(fn) .cb.receive_frame = (fn)
#define FF_CODEC_RECEIVE_PACKET_CB(fn) .cb.receive_packet = (fn)
#define FF_CODEC_CAP_INIT_CLEANUP 1
typedef struct FFCodecDefault { const char *key; const char *value; } FFCodecDefault;
typedef struct FFCodec {
    AVCodec p; int priv_data_size; int caps_internal; const FFCodecDefault *defaults;
    int (*init)(AVCodecContext *); int (*close)(AVCodecContext *); void (*flush)(AVCodecContext *);
    union {
        int (*receive_frame)(AVCodecContext *, AVFrame *);
        int (*receive_packet)(AVCodecContext *, AVPacket *);
    } cb;
} FFCodec;
EOF
cat > "$tmp/ff/decode.h" <<'EOF'
static inline int ff_decode_frame_props(AVCodecContext *ctx, AVFrame *f) { (void)ctx; (void)f; return 0; }
static inline int ff_decode_get_packet(AVCodecContext *ctx, AVPacket *p) { (void)ctx; (void)p; return 0; }
EOF
cat > "$tmp/ff/encode.h" <<'EOF'
static inline int ff_encode_get_frame(AVCodecContext *ctx, AVFrame *f) { (void)ctx; (void)f; return 0; }
static inline int ff_get_encode_buffer(AVCodecContext *ctx, AVPacket *pkt, int64_t size, int flags) {
    (void)ctx; (void)pkt; (void)size; (void)flags;
    return 0;
}
EOF
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only -I crates/av2-ffi/include -I "$tmp/ff" contrib/ffmpeg-av2/libav2dec.c
echo "ffmpeg decoder plugin syntax check: OK"
"$CC" -std=c11 -Wall -Wextra -Werror -Wno-missing-field-initializers -fsyntax-only -I crates/av2-ffi/include -I "$tmp/ff" contrib/ffmpeg-av2/libav2enc.c
echo "ffmpeg encoder plugin syntax check: OK"

# 3. Real C linkage smoke test when libav2 is built in target/release.
if [ -f target/release/libav2.so ] || [ -f target/release/av2.dll ]; then
    cat > "$tmp/smoke.c" <<'EOF'
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <av2.h>

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    assert(f != NULL);
    assert(fseek(f, 0, SEEK_END) == 0);
    long sz = ftell(f);
    assert(sz > 0);
    rewind(f);
    uint8_t *buf = malloc((size_t)sz);
    assert(buf != NULL);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

int main(void) {
    assert(strncmp(av2_version(), "av2-vulkan ", 11) == 0);

    size_t len = 0;
    uint8_t *data = read_file("crates/av2-decoder/tests/data/coarse.obu", &len);

    Av2Settings settings;
    av2_default_settings(&settings);
    settings.use_gpu = 0;
    settings.pack_8bit = 1;

    Av2Decoder *dec = NULL;
    assert(av2_decoder_open(&dec, &settings) == AV2_OK && dec != NULL);

    int tag = 42;
    assert(av2_send_data_with_pts(dec, data, len, 12345, &tag) == AV2_OK);
    assert(av2_send_data(dec, NULL, 0) == AV2_OK);

    Av2Picture pic;
    assert(av2_get_picture(dec, &pic) == AV2_OK);
    assert(pic.width > 0 && pic.height > 0 && pic.bpc == 8 && pic.sample_bytes == 1);
    assert(pic.pts == 12345 && pic.user_data == &tag);
    av2_picture_unref(&pic);

    av2_decoder_flush(dec);
    assert(av2_get_picture(dec, &pic) == AV2_EAGAIN);

    /* Encoder -> decoder 2-frame round-trip. */
    Av2EncoderSettings eset;
    av2_default_encoder_settings(&eset);
    eset.width = 128;
    eset.height = 128;
    eset.qp = 120;
    eset.keyint = 10;
    eset.use_gpu = 0;

    Av2Encoder *enc = NULL;
    assert(av2_encoder_open(&enc, &eset) == AV2_OK && enc != NULL);

    uint8_t y[128 * 128];
    uint8_t u[64 * 64];
    uint8_t v[64 * 64];
    memset(y, 128, sizeof(y));
    memset(u, 128, sizeof(u));
    memset(v, 128, sizeof(v));

    int decoded = 0;
    for (int f = 0; f < 2; f++) {
        Av2Packet pkt;
        assert(av2_encoder_encode_i420(enc, y, 128, u, 64, v, 64, f * 100, 0, &pkt) == AV2_OK);
        assert(pkt.size > 0 && pkt.pts == f * 100);
        assert(pkt.is_keyframe == (f == 0));
        assert(av2_send_data_with_pts(dec, pkt.data, pkt.size, pkt.pts, NULL) == AV2_OK);
        av2_packet_unref(&pkt);
    }
    assert(av2_send_data(dec, NULL, 0) == AV2_OK);
    while (av2_get_picture(dec, &pic) == AV2_OK) {
        assert(pic.width == 128 && pic.height == 128 && pic.sample_bytes == 1);
        av2_picture_unref(&pic);
        decoded++;
    }
    assert(decoded == 2);

    av2_encoder_close(enc);
    av2_decoder_close(dec);
    free(data);
    return 0;
}
EOF
    if [ -f target/release/libav2.so ]; then
        "$CC" -std=c11 -Wall -Wextra -Werror -I crates/av2-ffi/include "$tmp/smoke.c" \
            -L target/release -Wl,-rpath,"$(pwd)/target/release" -lav2 -o "$tmp/smoke"
        "$tmp/smoke"
    else
        "$CC" -std=c11 -Wall -Wextra -Werror -I crates/av2-ffi/include "$tmp/smoke.c" \
            target/release/av2.dll -o "$tmp/smoke.exe"
        PATH="$(pwd)/target/release:$PATH" "$tmp/smoke.exe"
    fi
    echo "C linkage smoke test: OK"
fi
