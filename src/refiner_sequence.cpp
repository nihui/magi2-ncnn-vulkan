// SPDX-License-Identifier: Apache-2.0
#include "refiner_sequence.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdint.h>

namespace magi2
{
static void append_range(std::vector<RowRange>& visible, int first_range, int first, int last)
{
    if (int(visible.size()) > first_range && visible.back().end == first)
        visible.back().end = last;
    else
    {
        RowRange range = { first, last };
        visible.push_back(range);
    }
}

int RefinerSequence::build(int t, int h, int w, int text_rows)
{
    if (t < 1 || h < 1 || w < 1 || text_rows < 1 || int64_t(h) * w > (INT_MAX - text_rows) / t)
        return -1;
    frames = t;
    height = h;
    width = w;
    video_rows = t * h * w;
    rows = video_rows + text_rows;
    const int nt = (t - 1) / 8 + 1, nh = (h - 1) / 4 + 1, nw = (w - 1) / 4 + 1;
    order.clear();
    order.reserve(rows);
    blocks.clear();
    range_offsets.clear();
    visible.clear();
    for (int bt = 0; bt < nt; bt++)
        for (int by = 0; by < nh; by++)
            for (int bx = 0; bx < nw; bx++)
            {
                int begin = int(order.size());
                for (int it = bt * 8; it < std::min(bt * 8 + 8, t); it++)
                    for (int iy = by * 4; iy < std::min(by * 4 + 4, h); iy++)
                        for (int ix = bx * 4; ix < std::min(bx * 4 + 4, w); ix++)
                            order.push_back((it * h + iy) * w + ix);
                {
                    RowRange range = { begin, int(order.size()) };
                    blocks.push_back(range);
                }
            }
    for (int i = video_rows; i < rows; i++)
        order.push_back(i);
    for (int bt = 0; bt < nt; bt++)
        for (int by = 0; by < nh; by++)
            for (int bx = 0; bx < nw; bx++)
            {
                const int first_range = int(visible.size());
                range_offsets.push_back(first_range);
                for (int kt = std::max(0, bt - 2); kt < std::min(nt, bt + 3); kt++)
                    for (int ky = std::max(0, by - 2); ky < std::min(nh, by + 3); ky++)
                    {
                        int row = (kt * nh + ky) * nw;
                        int left = row + std::max(0, bx - 2), right = row + std::min(nw - 1, bx + 2);
                        append_range(visible, first_range, blocks[left].begin, blocks[right].end);
                    }
                append_range(visible, first_range, video_rows, rows);
            }
    {
        RowRange range = { video_rows, rows };
        blocks.push_back(range);
    }
    range_offsets.push_back(int(visible.size()));
    {
        RowRange range = { 0, rows };
        visible.push_back(range);
    }
    range_offsets.push_back(int(visible.size()));
    return 0;
}

static float interpolate(float a, float b, float f)
{
    return a * (1.f - f) + b * f;
}

int prepare_refiner_latent(const std::vector<float>& input, int t, int h, int w, int target_h, int target_w,
    float signal, std::vector<float>& noise)
{
    if (t < 1 || h < 1 || w < 1 || target_h < 1 || target_w < 1 || t > INT_MAX / 2 || !(signal >= 0.f && signal <= 1.f))
        return -1;
    const int nt = 2 * t - 1;
    if (int64_t(h) * w > INT_MAX / t || int64_t(target_h) * target_w > INT_MAX / nt)
        return -1;
    const size_t volume = size_t(t) * h * w, output_volume = size_t(nt) * target_h * target_w;
    if (input.size() != 48 * volume || noise.size() != 48 * output_volume)
        return -1;
    const float noise_scale = std::sqrt(1.f - signal * signal);
    const float sy = target_h > 1 ? float(h - 1) / (target_h - 1) : 0.f,
                sx = target_w > 1 ? float(w - 1) / (target_w - 1) : 0.f;
    for (int c = 0; c < 48; c++)
    {
        const float* plane = input.data() + size_t(c) * volume;
        float* out = noise.data() + size_t(c) * output_volume;
        for (int i = 0; i < nt; i++)
            for (int y = 0; y < target_h; y++)
            {
                float fy = std::min(float(h - 1), sy * y);
                int y0 = int(fy), y1 = std::min(h - 1, y0 + 1);
                const float* a = plane + (size_t(i / 2) * h + y0) * w;
                const float* b = plane + (size_t(i / 2) * h + y1) * w;
                int next = std::min(t - 1, i / 2 + 1);
                const float* d = plane + (size_t(next) * h + y0) * w;
                const float* e = plane + (size_t(next) * h + y1) * w;
                for (int x = 0; x < target_w; x++, out++)
                {
                    float fx = std::min(float(w - 1), sx * x);
                    int x0 = int(fx), x1 = std::min(w - 1, x0 + 1);
                    float v0
                        = interpolate(interpolate(a[x0], a[x1], fx - x0), interpolate(b[x0], b[x1], fx - x0), fy - y0);
                    float v1
                        = interpolate(interpolate(d[x0], d[x1], fx - x0), interpolate(e[x0], e[x1], fx - x0), fy - y0);
                    *out = signal * interpolate(v0, v1, (i % 2) * .5f) + noise_scale * (*out);
                }
            }
    }
    return 0;
}
}
