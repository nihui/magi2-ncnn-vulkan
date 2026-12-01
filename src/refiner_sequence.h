// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

namespace magi2
{
struct RowRange
{
    int begin, end;
};
struct RefinerSequence
{
    int frames, height, width, video_rows, rows;
    std::vector<int> order;
    std::vector<RowRange> blocks;
    std::vector<int> range_offsets;
    std::vector<RowRange> visible;
    int build(int t, int h, int w, int text_rows);
};

int prepare_refiner_latent(const std::vector<float>& input, int t, int h, int w, int target_h, int target_w,
    float signal, std::vector<float>& noise);
}
