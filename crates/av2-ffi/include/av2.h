/* av2.h: C API for the av2-vulkan decoder, modeled on the dav1d API.
 *
 * Feed a length-delimited AV2 stream (OBUs with leb128 size prefixes) to
 * av2_send_data() in chunks of any size, and take decoded pictures from
 * av2_get_picture() in output order. Sending NULL (or 0 bytes) flushes the
 * decoder, as at the end of a stream.
 *
 * Pictures borrow the decoder's memory: release them with av2_picture_unref().
 * All functions must be called from the same thread; the decoder is not
 * thread-safe.
 *
 * Build with: cargo build --release -p av2-ffi
 * Produces av2.dll / libav2.so (cdylib) and libav2.a / av2.lib (staticlib).
 */
#ifndef AV2_H
#define AV2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Av2Decoder Av2Decoder;

/* Pixel layouts, with the values dav1d uses for the same layouts. */
enum {
    AV2_PIXEL_LAYOUT_I400 = 1,
    AV2_PIXEL_LAYOUT_I420 = 2,
    AV2_PIXEL_LAYOUT_I422 = 3,
    AV2_PIXEL_LAYOUT_I444 = 4,
};

/* Return codes. */
enum {
    AV2_OK = 0,     /* av2_get_picture: a picture is ready */
    AV2_EAGAIN = 1, /* av2_get_picture: no picture ready, send more data */
    AV2_ERROR = -1, /* every function: see av2_last_error() */
};

/* Sentinel timestamp value meaning "no timestamp provided". */
#define AV2_NOPTS_VALUE INT64_MIN

/* A decoded picture. When sample_bytes is 2 (default), samples are 16-bit,
 * one per array element of data[], even for 8-bit streams (the value then fits
 * in a byte), and stride[p] is in 16-bit units (bytes = 2 * stride). When
 * sample_bytes is 1 (requested via Av2Settings.pack_8bit for 8-bit streams),
 * samples are packed as bytes and stride[p] is in bytes. data[p] points into
 * read-only memory owned by the decoder until av2_picture_unref(); callers must
 * not modify it because reference frames may be shared. */
typedef struct Av2Picture {
    void *data[3];              /* read-only plane data, NULL chroma for monochrome */
    ptrdiff_t stride[3];       /* row stride in units of sample_bytes */
    int width, height;          /* visible size in luma samples */
    int coded_width, coded_height; /* coded luma size; the planes are this large.
                                    data[] start at the first visible sample. */
    int bpc;                    /* bits per sample: 8, 10, or 12 */
    int layout;                 /* AV2_PIXEL_LAYOUT_* */
    uint64_t order_hint;        /* frame order hint (sign-extended from i32) */
    void *internal;             /* owned by the library */
    int64_t pts;                /* presentation timestamp, or AV2_NOPTS_VALUE */
    void *user_data;            /* opaque pointer passed to av2_send_data_with_pts() */
    uint8_t color_primaries;    /* CICP color primaries (2 = unspecified) */
    uint8_t transfer_characteristics; /* CICP transfer characteristics (2 = unspecified) */
    uint8_t matrix_coefficients; /* CICP matrix coefficients (2 = unspecified) */
    uint8_t full_range;         /* 1 for full range, 0 for limited/video range */
    uint32_t sar_num;           /* sample aspect ratio numerator (0 = unspecified) */
    uint32_t sar_den;           /* sample aspect ratio denominator (0 = unspecified) */
    uint32_t time_scale;        /* timing clock rate (0 = unspecified) */
    uint32_t tick_units;        /* display tick units per frame (0 = unspecified) */
    int sample_bytes;           /* bytes per sample in data[]: 1 (packed 8-bit) or 2 */
} Av2Picture;

/* Settings for av2_decoder_open(). Pass NULL or initialize with av2_default_settings(). */
typedef struct Av2Settings {
    int use_gpu;                /* 0: CPU. 1 (default): GPU when a Vulkan 1.3 device
                                   is available, else CPU. 2: GPU only. */
    const char *gpu_name;       /* only use a GPU whose name contains this string;
                                   NULL accepts any device (like AV2_GPU) */
    uint64_t max_frame_pixels;  /* maximum allowed luma pixels; 0 uses default */
    int pack_8bit;              /* 0 (default): 16-bit samples for all bit depths.
                                   non-zero: pack 8-bit pictures to 1 byte/sample */
} Av2Settings;

/* Initializes *settings to default values. */
void av2_default_settings(Av2Settings *settings);

/* Opens a decoder. Returns AV2_OK and stores it in *out, or AV2_ERROR. */
int av2_decoder_open(Av2Decoder **out, const Av2Settings *settings);

/* Feeds stream bytes. data NULL or size 0 flushes (end of stream).
 * Returns AV2_OK or AV2_ERROR. */
int av2_send_data(Av2Decoder *dec, const uint8_t *data, size_t size);

/* Feeds stream bytes with a presentation timestamp and opaque user_data that
 * are returned on the corresponding Av2Picture after reordering. */
int av2_send_data_with_pts(Av2Decoder *dec, const uint8_t *data, size_t size,
                           int64_t pts, void *user_data);

/* Takes the next picture in output order into *out. Returns AV2_OK, AV2_EAGAIN
 * when more input is needed, or AV2_ERROR. */
int av2_get_picture(Av2Decoder *dec, Av2Picture *out);

/* Releases a picture from av2_get_picture(). */
void av2_picture_unref(Av2Picture *pic);

/* Discards buffered input, pending frames, and errors so decoding can restart
 * (for example after a seek) without tearing down the Vulkan context. */
void av2_decoder_flush(Av2Decoder *dec);

/* Closes and frees a decoder. Taken pictures stay valid until unref'd. */
void av2_decoder_close(Av2Decoder *dec);

/* The error of the last failed call, or NULL. Valid until the next call. */
const char *av2_last_error(Av2Decoder *dec);

/* The library version string. */
const char *av2_version(void);

/* --------------------------------------------------------------------------
 * Encoder API (available when built with the "encoder" Cargo feature).
 * -------------------------------------------------------------------------- */

typedef struct Av2Encoder Av2Encoder;

/* Settings for av2_encoder_open(). Initialize with av2_default_encoder_settings(). */
typedef struct Av2EncoderSettings {
    int width;                  /* visible luma width (must be positive) */
    int height;                 /* visible luma height (must be positive) */
    int qp;                     /* quantizer index in [1, 255] (default 120) */
    int keyint;                 /* most frames from one keyframe to the next (default 30), or 0 for
                                   only one at the start. If more than 8, there is also one where a
                                   scene begins. */
    int use_gpu;                /* 0: CPU. 1 (default): GPU if available, else CPU. 2: GPU only. */
    const char *gpu_name;       /* optional Vulkan device name substring, or NULL */
    int group;                  /* how many pictures are coded together, [1, 16] (default 1). More
                                   take less data and less time with a GPU, but the encoder has to
                                   wait for the pictures: use av2_encoder_send_i420(). */
    int fast;                   /* 1: let a GPU decide more, which takes less than half of the time
                                   and a few percent more data (default 0) */
    int bit_depth;              /* 8 (default) or 10. Samples of 10 bits take two bytes each, in the
                                   order of the host. qp means about the same quality for both. */
    int coded_bit_depth;        /* with how many bits the stream has the samples: 0 (default) for
                                   bit_depth, or 10. Pictures with 8 bits take less data with 10,
                                   but decoders then give pictures with 10. */
} Av2EncoderSettings;

/* An encoded Temporal Unit (leb128 length-delimited OBUs).
 * Owned by the library until av2_packet_unref(). */
typedef struct Av2Packet {
    uint8_t *data;              /* encoded bytes */
    size_t size;                /* number of bytes in data */
    int64_t pts;                /* presentation timestamp copied from input */
    int64_t dts;                /* decoding timestamp: increases, and is never above pts */
    int is_keyframe;            /* 1 for keyframe Temporal Units, 0 for inter */
    void *internal;             /* owned by the library */
} Av2Packet;

/* Initializes *settings to default encoder values. */
void av2_default_encoder_settings(Av2EncoderSettings *settings);

/* Opens an encoder. Returns AV2_OK and stores it in *out, or AV2_ERROR. */
int av2_encoder_open(Av2Encoder **out, const Av2EncoderSettings *settings);

/* Encodes one YUV 4:2:0 frame (planes with arbitrary positive byte strides).
 * Needs groups of one picture.
 * Chroma planes of odd sizes are rounded up. Decoders show pictures of the given size.
 * Returns AV2_OK and fills *out (release with av2_packet_unref()), or AV2_ERROR. */
int av2_encoder_encode_i420(Av2Encoder *enc,
                            const uint8_t *y, ptrdiff_t y_stride,
                            const uint8_t *u, ptrdiff_t u_stride,
                            const uint8_t *v, ptrdiff_t v_stride,
                            int64_t pts, int force_keyframe, Av2Packet *out);

/* For groups of any size: gives the encoder the next frame, which it copies. Then call
 * av2_encoder_receive_packet() until it returns AV2_EAGAIN. Returns AV2_OK or AV2_ERROR. */
int av2_encoder_send_i420(Av2Encoder *enc,
                          const uint8_t *y, ptrdiff_t y_stride,
                          const uint8_t *u, ptrdiff_t u_stride,
                          const uint8_t *v, ptrdiff_t v_stride,
                          int64_t pts, int force_keyframe);

/* Encodes the frames that still wait for others, at the end of the stream. Then call
 * av2_encoder_receive_packet() until it returns AV2_EAGAIN. Returns AV2_OK or AV2_ERROR. */
int av2_encoder_finish(Av2Encoder *enc);

/* Takes the next packet in decoding order into *out. Returns AV2_OK (release with
 * av2_packet_unref()), AV2_EAGAIN if none is ready, or AV2_ERROR. */
int av2_encoder_receive_packet(Av2Encoder *enc, Av2Packet *out);

/* Releases a packet returned by the encoder. */
void av2_packet_unref(Av2Packet *pkt);

/* Closes and frees an encoder. Outstanding packets stay valid until unref'd. */
void av2_encoder_close(Av2Encoder *enc);

/* The error of the last failed call on this encoder, or NULL. */
const char *av2_encoder_last_error(Av2Encoder *enc);

#ifdef __cplusplus
}
#endif

#endif /* AV2_H */
