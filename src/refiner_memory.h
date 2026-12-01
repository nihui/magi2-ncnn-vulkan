// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "memory_pool.h"
#include "refiner_sequence.h"

namespace magi2
{
struct RefinerPlacement
{
    RefinerPlacement()
        : mode(Resident)
        , chunk_rows(2048)
        , ram(0)
        , vram(0)
    {
    }

    enum Mode
    {
        Resident,
        RecomputeQuery,
        HostResidual
    };
    Mode mode;
    int chunk_rows;
    uint64_t ram, vram;
};
int estimate_refiner(
    const ncnn::VulkanDevice* gpu, const RefinerSequence& seq, RefinerPlacement& plan, int layers = 30);
int choose_refiner(
    const ncnn::VulkanDevice* gpu, const RefinerSequence& seq, uint64_t ram, uint64_t vram, RefinerPlacement& plan);
}
