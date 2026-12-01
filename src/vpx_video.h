// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "math_utils.h"
#include "video_io.h"

#include <vpx/vp8cx.h>

#include <vpx/vpx_encoder.h>

#include "scoped_ptr.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace magi2
{
inline void fill_vpx_image(vpx_image_t& img, const uint8_t* rgb, int width, int height, bool lossless)
{
    for (int y = 0; y < height; ++y)
    {
        const uint8_t* row = rgb + static_cast<size_t>(y) * width * 3;
        uint8_t* plane_y = img.planes[0] + y * img.stride[0];
        if (lossless)
        {
            uint8_t* plane_u = img.planes[1] + y * img.stride[1];
            uint8_t* plane_v = img.planes[2] + y * img.stride[2];
            for (int x = 0; x < width; x++)
            {
                plane_y[x] = row[3 * x + 1];
                plane_u[x] = row[3 * x + 2];
                plane_v[x] = row[3 * x];
            }
        }
        else
            for (int x = 0; x < width; x++)
                plane_y[x] = static_cast<uint8_t>(clamp_value(
                    (47 * row[3 * x] + 157 * row[3 * x + 1] + 16 * row[3 * x + 2] + 128) / 256 + 16, 16, 235));
    }
    if (lossless)
        return;
    for (int y = 0; y < height; y += 2)
        for (int x = 0; x < width; x += 2)
        {
            int r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++)
                {
                    const size_t pos = (static_cast<size_t>(y + dy) * width + x + dx) * 3;
                    r += rgb[pos];
                    g += rgb[pos + 1];
                    b += rgb[pos + 2];
                }
            img.planes[1][(y / 2) * img.stride[1] + x / 2]
                = static_cast<uint8_t>(clamp_value((128 * 1024 - 26 * r - 87 * g + 112 * b + 512) / 1024, 16, 240));
            img.planes[2][(y / 2) * img.stride[2] + x / 2]
                = static_cast<uint8_t>(clamp_value((128 * 1024 + 112 * r - 102 * g - 10 * b + 512) / 1024, 16, 240));
        }
}

class VpxVideoEncoder
{
public:
    VpxVideoEncoder()
        : codec_()
        , image_(0)
        , initialized_(false)
        , lossless_(false)
    {
    }

    ~VpxVideoEncoder()
    {
        if (initialized_)
            vpx_codec_destroy(&codec_);
        if (image_)
            vpx_img_free(image_);
    }

    int open(int width, int height, bool lossless, int fps_divisor)
    {
        const vpx_codec_iface* iface = vpx_codec_vp9_cx();
        vpx_codec_enc_cfg_t config = { };
        if (vpx_codec_enc_config_default(iface, &config, 0) != VPX_CODEC_OK)
            return VideoEncodingFailed;
        config.g_w = width;
        config.g_h = height;
        config.g_profile = lossless ? 1 : 0;
        config.g_timebase.num = fps_divisor;
        config.g_timebase.den = 25;
        config.g_threads = 4;
        config.g_lag_in_frames = 0;
        config.kf_min_dist = 0;
        config.kf_max_dist = 48;
        config.rc_end_usage = VPX_Q;
        if (lossless)
            config.rc_min_quantizer = config.rc_max_quantizer = 0;
        if (vpx_codec_enc_init(&codec_, iface, &config, 0) != VPX_CODEC_OK)
            return VideoEncodingFailed;
        initialized_ = true;
        if (vpx_codec_control(&codec_, VP8E_SET_CPUUSED, 5) != VPX_CODEC_OK
            || vpx_codec_control(&codec_, VP9E_SET_ROW_MT, 1u) != VPX_CODEC_OK
            || vpx_codec_control(&codec_, VP8E_SET_ENABLEAUTOALTREF, 0u) != VPX_CODEC_OK
            || vpx_codec_control(&codec_, VP9E_SET_COLOR_SPACE, lossless ? VPX_CS_SRGB : VPX_CS_BT_709) != VPX_CODEC_OK
            || vpx_codec_control(&codec_, VP9E_SET_COLOR_RANGE, lossless ? 1 : 0) != VPX_CODEC_OK)
            return VideoEncodingFailed;
        const vpx_codec_err_t quality = lossless ? vpx_codec_control(&codec_, VP9E_SET_LOSSLESS, 1u)
                                                 : vpx_codec_control(&codec_, VP8E_SET_CQ_LEVEL, 30u);
        if (quality != VPX_CODEC_OK)
            return VideoEncodingFailed;
        image_ = vpx_img_alloc(0, lossless ? VPX_IMG_FMT_I444 : VPX_IMG_FMT_I420, width, height, 32);
        if (!image_)
            return VideoAllocationFailed;
        lossless_ = lossless;
        return VideoOk;
    }

    int encode(const ncnn::Mat& rgb, int pts, void* context, int (*write)(void*, const uint8_t*, size_t, bool))
    {
        if (rgb.dims != 2 || rgb.w != static_cast<int>(image_->d_w) || rgb.h != static_cast<int>(image_->d_h)
            || rgb.elemsize != 3 || rgb.elempack != 3 || rgb.empty())
            return VideoInvalidFrame;
        fill_vpx_image(*image_, static_cast<const uint8_t*>(rgb.data), rgb.w, rgb.h, lossless_);
        if (vpx_codec_encode(&codec_, image_, pts, 1, 0, VPX_DL_GOOD_QUALITY) != VPX_CODEC_OK)
            return VideoEncodingFailed;

        vpx_codec_iter_t it = 0;
        int emitted = 0;
        while (const vpx_codec_cx_pkt_t* packet = vpx_codec_get_cx_data(&codec_, &it))
        {
            if (packet->kind != VPX_CODEC_CX_FRAME_PKT)
                continue;
            if (packet->data.frame.pts != pts)
                return VideoEncodingFailed;
            const int status = write(context, static_cast<const uint8_t*>(packet->data.frame.buf),
                packet->data.frame.sz, (packet->data.frame.flags & VPX_FRAME_IS_KEY) != 0);
            if (status != VideoOk)
                return status;
            emitted++;
        }
        return emitted == 1 ? VideoOk : VideoEncodingFailed;
    }

private:
    VpxVideoEncoder(const VpxVideoEncoder&);
    VpxVideoEncoder& operator=(const VpxVideoEncoder&);
    vpx_codec_ctx_t codec_;
    vpx_image_t* image_;
    bool initialized_;
    bool lossless_;
};
}
