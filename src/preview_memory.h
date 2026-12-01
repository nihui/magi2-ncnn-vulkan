// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "memory_pool.h"
namespace magi2
{
// Returns the allocation representing the layer output. The caller still owns the input.
int plan_layer_activations(
    MemoryPool& pool, const Array<int, 3>& modality_rows, bool moe, bool compact, int batch_rows);

struct PreviewShape
{
    int video, audio, positive, negative, reference, steps;
};
struct PreviewPlacement
{
    PreviewPlacement()
        : resident_layers(0)
        , streamed_heads(12)
        , split_cfg(false)
        , core_batch_rows(1024)
        , ram(0)
        , vram(0)
        , activation_block(0)
        , use_state_blocks(false)
    {
    }

    int resident_layers;
    int streamed_heads;
    bool split_cfg;
    int core_batch_rows;
    uint64_t ram, vram;
    uint64_t activation_block;
    bool use_state_blocks;
};
int estimate_preview(const ncnn::VulkanDevice* device, const PreviewShape& shape, PreviewPlacement& placement);
int choose_preview(const ncnn::VulkanDevice* device, const PreviewShape& shape, uint64_t ram, uint64_t vram,
    PreviewPlacement& placement);
}
