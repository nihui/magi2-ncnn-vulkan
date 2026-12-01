// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_graph.h"

namespace magi2
{
struct UploadMemory
{
    UploadMemory()
        : ram(0)
        , vram(0)
    {
    }

    uint64_t ram, vram;
};
class SpatialMemory : public VaeGraph
{
public:
    int estimate(const ncnn::VulkanDevice* gpu, int width, int height, int channels, TileMemory& memory,
        uint64_t& weight_bytes, UploadMemory* upload = 0) const;
    int working_set(const ncnn::VulkanDevice* gpu, int w, int h, int channels, uint64_t host_inputs,
        uint64_t host_outputs, uint64_t& ram, uint64_t& vram) const;

private:
    struct Replay;
};
}
