// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_graph.h"

namespace magi2
{
class VideoMemory : public VaeGraph
{
public:
    int load(const std::string& path)
    {
        return VaeGraph::load(path, "latent", "rgb", "first_chunk");
    }
    int weights(const ncnn::VulkanDevice* gpu, uint64_t& bytes) const;
    int estimate(const ncnn::VulkanDevice* gpu, int width, int height, int depth, bool first, TileMemory& memory) const;

private:
    struct Replay;
};
}
