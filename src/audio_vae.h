// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "resample.h"
#include <net.h>
#include <string>

namespace magi2
{
int estimate_audio_decoder_memory(
    const std::string& model_dir, const ncnn::VulkanDevice* gpu, int frames, uint64_t& ram, uint64_t& vram);
int decode_audio(const std::string& model_dir, int gpu_index, const ncnn::Mat& latent, Array<ncnn::Mat, 2>& pcm);
}
