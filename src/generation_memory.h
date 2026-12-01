// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pipeline.h"
#include "preview_memory.h"
#include "refiner_memory.h"

namespace magi2
{
struct GenerationMemory
{
    GenerationMemory()
        : video_ram(0)
        , device_limit(0)
    {
    }

    PreviewPlacement preview;
    Array<RefinerPlacement, 2> refiner;
    uint64_t video_ram, device_limit;
};
int plan_generation_memory(const RuntimeConfig& config, const GenerateRequest& params, const ncnn::VulkanDevice* gpu,
    const Array<int, 2>& tokens, int image_w, int image_h, GenerationMemory& plan);
}
