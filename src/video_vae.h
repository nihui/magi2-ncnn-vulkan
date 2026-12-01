// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "video_memory.h"
#include <net.h>
#include <stdint.h>
#include <string>

namespace magi2
{
class VideoFrameSink
{
public:
    virtual ~VideoFrameSink() { }
    virtual int write(const ncnn::Mat& frame) = 0;
};

class VideoVAE
{
public:
    VideoVAE()
        : weight_bytes(0)
    {
    }

    static int plan(const std::string& model_dir, const ncnn::VulkanDevice* gpu, int w, int h, int frames,
        uint64_t ram_budget, uint64_t vram_budget, uint64_t& ram, uint64_t& vram);
    int load(const std::string& model_dir, int gpu);
    // Each callback receives a planar float RGB frame with the original decoder range.
    int decode(const ncnn::Mat& latent, VideoFrameSink& frame, uint64_t ram_budget = 0, uint64_t vram_budget = 0) const;

private:
    ncnn::Net decoder;
    VideoMemory memory;
    uint64_t weight_bytes;
    Array<float, 96> scales;
};
}
