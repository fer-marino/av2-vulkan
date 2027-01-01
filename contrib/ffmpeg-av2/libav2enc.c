/*
 * AV2 encoder wrapper using the av2-vulkan C library (libav2).
 *
 * This file is intended to be dropped into FFmpeg's libavcodec/ as libav2enc.c.
 *
 * LGPL-2.1-or-later (compatible with FFmpeg's LGPL license).
 */

#include <stdint.h>
#include <string.h>

#include <av2.h>

#include "libavutil/frame.h"
#include "libavutil/macros.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"

typedef struct Libav2EncContext {
    AVClass *class;
    Av2Encoder *enc;
    AVFrame *frame;
    int finished;
    int qp;
    int group;
    int fast;
    int bits;
    int gpu;
    char *gpu_name;
} Libav2EncContext;

static av_cold int libav2_enc_init(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    Av2EncoderSettings settings;

    av2_default_encoder_settings(&settings);
    settings.width = avctx->width;
    settings.height = avctx->height;
    settings.qp = ctx->qp;
    settings.bit_depth = avctx->pix_fmt == AV_PIX_FMT_YUV420P10 ? 10 : 8;
    settings.coded_bit_depth = FFMAX(ctx->bits, settings.bit_depth);
    settings.keyint = avctx->gop_size > 0 ? avctx->gop_size : 1;
    settings.group = ctx->group;
    settings.fast = ctx->fast;
    settings.use_gpu = ctx->gpu;
    settings.gpu_name = ctx->gpu_name;

    if (av2_encoder_open(&ctx->enc, &settings) != AV2_OK) {
        av_log(avctx, AV_LOG_ERROR, "Failed to open av2-vulkan encoder\n");
        return AVERROR_EXTERNAL;
    }
    ctx->frame = av_frame_alloc();
    if (!ctx->frame)
        return AVERROR(ENOMEM);
    avctx->has_b_frames = ctx->group > 1;
    return 0;
}

static int libav2_enc_error(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    const char *err = av2_encoder_last_error(ctx->enc);

    av_log(avctx, AV_LOG_ERROR, "av2 encode error: %s\n", err ? err : "unknown error");
    return AVERROR_EXTERNAL;
}

/* Gives the encoder the next frame, or tells it that there are no more. */
static int libav2_enc_send(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    AVFrame *frame = ctx->frame;
    int ret = ff_encode_get_frame(avctx, frame);

    if (ret == AVERROR_EOF) {
        ctx->finished = 1;
        ret = av2_encoder_finish(ctx->enc);
    } else if (ret < 0) {
        return ret;
    } else {
        /* Not AV_FRAME_FLAG_KEY, which decoders of intra-only sources set on every frame. */
        int force_key = frame->pict_type == AV_PICTURE_TYPE_I;
        ret = av2_encoder_send_i420(ctx->enc,
                                    frame->data[0], (ptrdiff_t)frame->linesize[0],
                                    frame->data[1], (ptrdiff_t)frame->linesize[1],
                                    frame->data[2], (ptrdiff_t)frame->linesize[2],
                                    frame->pts, force_key);
        av_frame_unref(frame);
    }
    return ret == AV2_OK ? 0 : libav2_enc_error(avctx);
}

static int libav2_receive_packet(AVCodecContext *avctx, AVPacket *pkt)
{
    Libav2EncContext *ctx = avctx->priv_data;
    Av2Packet out;
    int ret;

    memset(&out, 0, sizeof(out));
    while ((ret = av2_encoder_receive_packet(ctx->enc, &out)) == AV2_EAGAIN) {
        if (ctx->finished)
            return AVERROR_EOF;
        ret = libav2_enc_send(avctx);
        if (ret < 0)
            return ret;
    }
    if (ret != AV2_OK)
        return libav2_enc_error(avctx);

    ret = ff_get_encode_buffer(avctx, pkt, (int64_t)out.size, 0);
    if (ret >= 0) {
        memcpy(pkt->data, out.data, out.size);
        pkt->pts = out.pts;
        pkt->dts = out.dts;
        if (out.is_keyframe)
            pkt->flags |= AV_PKT_FLAG_KEY;
    }
    av2_packet_unref(&out);
    return ret;
}

static av_cold int libav2_enc_close(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    av_frame_free(&ctx->frame);
    if (ctx->enc) {
        av2_encoder_close(ctx->enc);
        ctx->enc = NULL;
    }
    return 0;
}

#define OFFSET(x) offsetof(Libav2EncContext, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption libav2_enc_options[] = {
    { "qp", "Quantizer index (1..255)",
      OFFSET(qp), AV_OPT_TYPE_INT, { .i64 = 120 }, 1, 255, VE },
    { "group", "Pictures coded together (1: no delay)",
      OFFSET(group), AV_OPT_TYPE_INT, { .i64 = 16 }, 1, 16, VE },
    { "fast", "Let the GPU decide more: less than half of the time, a few percent more data",
      OFFSET(fast), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, VE },
    { "bits", "Bits of each sample in the stream (8 or 10); 10 take less data",
      OFFSET(bits), AV_OPT_TYPE_INT, { .i64 = 10 }, 8, 10, VE },
    { "gpu", "GPU encode mode (0: CPU, 1: auto, 2: GPU only)",
      OFFSET(gpu), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, VE },
    { "gpu_name", "Select Vulkan device whose name contains this substring",
      OFFSET(gpu_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VE },
    { NULL }
};

static const AVClass libav2_enc_class = {
    .class_name = "libav2 encoder",
    .item_name  = av_default_item_name,
    .option     = libav2_enc_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

/* FFmpeg's own default is a key frame for every 12 pictures, which takes much more data. */
static const FFCodecDefault libav2_enc_defaults[] = {
    { "g", "240" },
    { NULL }
};

const FFCodec ff_libav2_encoder = {
    .p.name         = "libav2",
    CODEC_LONG_NAME("av2-vulkan AV2 encoder"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_AV2,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    .p.pix_fmts     = (const enum AVPixelFormat[]){
        AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_NONE
    },
    .p.priv_class   = &libav2_enc_class,
    .defaults       = libav2_enc_defaults,
    .priv_data_size = sizeof(Libav2EncContext),
    .init           = libav2_enc_init,
    .close          = libav2_enc_close,
    FF_CODEC_RECEIVE_PACKET_CB(libav2_receive_packet),
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
