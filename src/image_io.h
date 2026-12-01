// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>
#include <stdint.h>
#include <string>

namespace magi2
{
ncnn::Mat resize_video_height(const ncnn::Mat& image, int height);
int load_reference_image(
    const std::string& path, int video_width, int video_height, uint64_t ram_budget, ncnn::Mat& rgb);
}
