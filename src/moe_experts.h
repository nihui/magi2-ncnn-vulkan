// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <command.h>
#include <pipeline.h>

#include "scoped_ptr.h"

namespace magi2
{
struct ExpertWorkspace
{
    ncnn::VkMat metadata;
    ncnn::VkMat routes;
    ncnn::VkMat hidden;
    ncnn::VkMat slots;

    int create(int rows, int experts, ncnn::VkAllocator* allocator);
};

class MoeExperts
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
    // The three matrices store contiguous BF16 expert slices in input-major order.
    int record_group(ncnn::VkCompute& cmd, const ncnn::VkMat& tokens, const ncnn::VkMat& ids, const ncnn::VkMat& probs,
        const ncnn::VkMat& gate, const ncnn::VkMat& up, const ncnn::VkMat& down, int head, int row, int rows, int first,
        int count, ExpertWorkspace& workspace) const;
    void record_combine(ncnn::VkCompute& cmd, const ncnn::VkMat& slots, const ncnn::VkMat& ids, ncnn::VkMat& output,
        int head, int row, int rows) const;

private:
    ScopedPtr<ncnn::Pipeline> bin;
    ScopedPtr<ncnn::Pipeline> gate_up;
    ScopedPtr<ncnn::Pipeline> project;
    ScopedPtr<ncnn::Pipeline> combine;
};
}
