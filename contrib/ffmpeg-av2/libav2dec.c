/*
 * AV2 decoder wrapper using the av2-vulkan C library (libav2).
 *
 * Modeled on FFmpeg's libavcodec/libdav1d.c. Supports GPU (Vulkan compute) and
 * CPU backends via AVOptions, preserves presentation timestamps across frame
 * reordering, and reuses the Vulkan context across seeks via av2_decoder_flush().
 *
 * Copyright (c) 2026 av2-vulkan contributors
 *
 * This file is intended to be dropped into FFmpeg's libavcodec/ as libav2dec.c.
 *
 * LGPL-2.1-or-later (compatible with FFmpeg's LGPL license).
 */

#include <stdint.h>
#include <string.h>

#include <av2.h>

#include "libavutil/buffer.h"
#include "libavutil/fifo.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"

typedef struct Libav2Context {
    AVClass *class;
    Av2Decoder *dec;
    int gpu;
    char *gpu_name;
    int64_t max_frame_pixels;
    int draining;
    /* Timestamps of packets without a picture yet, as long as they only increase */
    AVFifo *times;
    int64_t last_time;
    int is_reordered;
} Libav2Context;

/* Matroska and raw files have no timestamps for presentation: FFmpeg numbers the packets in
 * decoding order. Each picture then takes the earliest time that is left. */
static int libav2_add_time(Libav2Context *ctx, int64_t pts)
{
    if (pts == AV_NOPTS_VALUE || (ctx->last_time != AV_NOPTS_VALUE && pts <= ctx->last_time))
        ctx->is_reordered = 1;
    ctx->last_time = pts;
    /* With a GPU there can be many packets before the first picture. */
    return ctx->is_reordered ? 0 : av_fifo_write(ctx->times, &pts, 1);
}

static int64_t libav2_take_time(Libav2Context *ctx, int64_t pts)
{
    if (!ctx->is_reordered)
        av_fifo_read(ctx->times, &pts, 1);
    return pts;
}

static void libav2_reset_times(Libav2Context *ctx)
{
    av_fifo_reset2(ctx->times);
    ctx->last_time = AV_NOPTS_VALUE;
    ctx->is_reordered = 0;
}

static enum AVPixelFormat map_pix_fmt(const Av2Picture *pic)
{
    if (pic->bpc == 8) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY8;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P;
        default: return AV_PIX_FMT_NONE;
        }
    } else if (pic->bpc == 10) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY10LE;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P10LE;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P10LE;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P10LE;
        default: return AV_PIX_FMT_NONE;
        }
    } else if (pic->bpc == 12) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY12LE;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P12LE;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P12LE;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P12LE;
        default: return AV_PIX_FMT_NONE;
        }
    }
    return AV_PIX_FMT_NONE;
}

static void libav2_picture_unref_cb(void *opaque, uint8_t *data)
{
    Av2Picture *pic = opaque;
    (void)data;
    av2_picture_unref(pic);
    av_free(pic);
}

static av_cold int libav2_init(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    Av2Settings settings;

    av2_default_settings(&settings);
    settings.use_gpu = ctx->gpu;
    settings.gpu_name = ctx->gpu_name;
    settings.max_frame_pixels = ctx->max_frame_pixels > 0 ? (uint64_t)ctx->max_frame_pixels : 0;
    settings.pack_8bit = 1;

    if (av2_decoder_open(&ctx->dec, &settings) != AV2_OK) {
        av_log(avctx, AV_LOG_ERROR, "Failed to open av2-vulkan decoder\n");
        return AVERROR_EXTERNAL;
    }
    ctx->times = av_fifo_alloc2(64, sizeof(int64_t), AV_FIFO_FLAG_AUTO_GROW);
    if (!ctx->times)
        return AVERROR(ENOMEM);
    libav2_reset_times(ctx);
    ctx->draining = 0;
    return 0;
}

static int libav2_receive_frame(AVCodecContext *avctx, AVFrame *frame)
{
    Libav2Context *ctx = avctx->priv_data;

    for (;;) {
        Av2Picture pic;
        AVPacket *pkt;
        int64_t pts;
        int ret = av2_get_picture(ctx->dec, &pic);
        if (ret == AV2_OK) {
            Av2Picture *pic_ref;
            size_t buf_size;
            int p;
            enum AVPixelFormat pix_fmt = map_pix_fmt(&pic);
            if (pix_fmt == AV_PIX_FMT_NONE || (pic.sample_bytes != 1 && pic.sample_bytes != 2)) {
                av2_picture_unref(&pic);
                return AVERROR_INVALIDDATA;
            }
            pic_ref = av_malloc(sizeof(*pic_ref));
            if (!pic_ref) {
                av2_picture_unref(&pic);
                return AVERROR(ENOMEM);
            }
            *pic_ref = pic;

            buf_size = (size_t)pic_ref->height * (size_t)pic_ref->stride[0] * (size_t)pic_ref->sample_bytes;
            frame->buf[0] = av_buffer_create((uint8_t *)pic_ref->data[0], buf_size,
                                             libav2_picture_unref_cb, pic_ref,
                                             AV_BUFFER_FLAG_READONLY);
            if (!frame->buf[0]) {
                av2_picture_unref(pic_ref);
                av_free(pic_ref);
                return AVERROR(ENOMEM);
            }

            avctx->pix_fmt = pix_fmt;
            avctx->width = pic_ref->width;
            avctx->height = pic_ref->height;
            avctx->coded_width = pic_ref->coded_width;
            avctx->coded_height = pic_ref->coded_height;

            for (p = 0; p < 3; p++) {
                if (pic_ref->data[p]) {
                    frame->data[p] = (uint8_t *)pic_ref->data[p];
                    frame->linesize[p] = (int)(pic_ref->stride[p] * pic_ref->sample_bytes);
                } else {
                    frame->data[p] = NULL;
                    frame->linesize[p] = 0;
                }
            }
            frame->data[3] = NULL;
            frame->linesize[3] = 0;

            frame->width = pic_ref->width;
            frame->height = pic_ref->height;
            frame->format = pix_fmt;
            ret = ff_decode_frame_props(avctx, frame);
            if (ret < 0) {
                av_frame_unref(frame);
                return ret;
            }

            frame->pts = (pic_ref->pts != AV2_NOPTS_VALUE) ? pic_ref->pts : AV_NOPTS_VALUE;
            frame->pts = libav2_take_time(ctx, frame->pts);
            frame->color_primaries = (enum AVColorPrimaries)pic_ref->color_primaries;
            frame->color_trc = (enum AVColorTransferCharacteristic)pic_ref->transfer_characteristics;
            frame->colorspace = (enum AVColorSpace)pic_ref->matrix_coefficients;
            frame->color_range = pic_ref->full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            if (pic_ref->sar_num > 0 && pic_ref->sar_den > 0) {
                AVRational sar = { (int)pic_ref->sar_num, (int)pic_ref->sar_den };
                frame->sample_aspect_ratio = sar;
                avctx->sample_aspect_ratio = sar;
            }
            return 0;
        }
        if (ret == AV2_ERROR) {
            const char *err = av2_last_error(ctx->dec);
            av_log(avctx, AV_LOG_WARNING, "av2 decode error: %s\n", err ? err : "unknown error");
            return AVERROR_INVALIDDATA;
        }

        if (ctx->draining)
            return AVERROR_EOF;

        pkt = av_packet_alloc();
        if (!pkt)
            return AVERROR(ENOMEM);
        ret = ff_decode_get_packet(avctx, pkt);
        if (ret == AVERROR_EOF) {
            av_packet_free(&pkt);
            ctx->draining = 1;
            if (av2_send_data(ctx->dec, NULL, 0) == AV2_ERROR) {
                const char *err = av2_last_error(ctx->dec);
                av_log(avctx, AV_LOG_WARNING, "av2 flush error: %s\n", err ? err : "unknown error");
                return AVERROR_INVALIDDATA;
            }
            continue;
        }
        if (ret < 0) {
            av_packet_free(&pkt);
            return ret;
        }

        ret = libav2_add_time(ctx, pkt->pts);
        if (ret < 0) {
            av_packet_free(&pkt);
            return ret;
        }
        pts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : AV2_NOPTS_VALUE;
        ret = av2_send_data_with_pts(ctx->dec, pkt->data, (size_t)pkt->size, pts, NULL);
        av_packet_free(&pkt);
        if (ret == AV2_ERROR) {
            const char *err = av2_last_error(ctx->dec);
            av_log(avctx, AV_LOG_WARNING, "av2 feed error: %s\n", err ? err : "unknown error");
            return AVERROR_INVALIDDATA;
        }
    }
}

static av_cold void libav2_flush(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    if (ctx->dec)
        av2_decoder_flush(ctx->dec);
    libav2_reset_times(ctx);
    ctx->draining = 0;
}

static av_cold int libav2_close(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    if (ctx->dec) {
        av2_decoder_close(ctx->dec);
        ctx->dec = NULL;
    }
    av_fifo_freep2(&ctx->times);
    return 0;
}

#define OFFSET(x) offsetof(Libav2Context, x)
#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption libav2_options[] = {
    { "gpu", "GPU decode mode (0: CPU, 1: auto, 2: GPU only)",
      OFFSET(gpu), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, VD },
    { "gpu_name", "Select Vulkan device whose name contains this substring",
      OFFSET(gpu_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VD },
    { "max_frame_pixels", "Maximum allowed luma pixels per frame (0 = default)",
      OFFSET(max_frame_pixels), AV_OPT_TYPE_INT64, { .i64 = 0 }, 0, INT64_MAX, VD },
    { NULL }
};

static const AVClass libav2_class = {
    .class_name = "libav2 decoder",
    .item_name  = av_default_item_name,
    .option     = libav2_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libav2_decoder = {
    .p.name         = "libav2",
    CODEC_LONG_NAME("av2-vulkan AV2 decoder"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_AV2,
    .priv_data_size = sizeof(Libav2Context),
    .init           = libav2_init,
    .close          = libav2_close,
    .flush          = libav2_flush,
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
    FF_CODEC_RECEIVE_FRAME_CB(libav2_receive_frame),
    .p.capabilities = AV_CODEC_CAP_DELAY,
    .p.priv_class   = &libav2_class,
};
