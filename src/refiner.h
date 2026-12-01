// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "refiner_memory.h"
#include <mat.h>
#include <stdint.h>
#include <string>
#include <vector>

namespace magi2
{
int refine_video(const std::string& model_dir, const ncnn::VulkanDevice* gpu, std::vector<float>& video, int frames,
    int h, int w, const Array<ncnn::Mat, 2>& text, int target_h, int target_w, std::vector<float>& noise,
    const Array<RefinerPlacement, 2>& placements);
}
