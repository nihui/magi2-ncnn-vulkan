// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "memory_pool.h"

namespace magi2
{
struct TextMemory
{
    TextMemory()
        : activations(0)
        , weights(0)
        , staging(0)
        , ram(0)
        , vram(0)
    {
    }

    uint64_t activations, weights, staging, ram, vram;
};
int estimate_text_memory(const ncnn::VulkanDevice* gpu, const Array<int, 2>& lengths, int layers, TextMemory& plan);
}
