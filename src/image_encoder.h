// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <net.h>
#include <string>

namespace magi2
{
int estimate_first_frame_memory(
    const std::string& model_dir, const ncnn::VulkanDevice* gpu, int w, int h, uint64_t& ram, uint64_t& vram);
int encode_first_frame(const std::string& model_dir, int gpu_index, const ncnn::Mat& rgb, ncnn::Mat& latent);
}
