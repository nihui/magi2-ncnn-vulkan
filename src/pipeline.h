// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>
#include <string>

namespace magi2
{
struct RuntimeConfig
{
    RuntimeConfig()
        : model_dir("models/magi2-preview")
        , gpu_index(-1)
        , ram_budget(0)
        , vram_budget(0)
    {
    }
    std::string model_dir;
    int gpu_index;
    uint64_t ram_budget, vram_budget;
};

struct GenerateRequest
{
    GenerateRequest()
        : width(448)
        , height(256)
        , steps(100)
        , seed(42)
    {
    }
    std::string prompt, first_frame, output;
    int width, height, steps;
    uint32_t seed;
};

int generate(const RuntimeConfig& config, const GenerateRequest& request);
}
