// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <pipeline.h>

namespace magi2
{
class TextOps
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
    int delta(ncnn::VkCompute& cmd, const ncnn::VkMat& qkv, const ncnn::VkMat& a, const ncnn::VkMat& b,
        const ncnn::VkMat& z, const ncnn::VkMat& conv, const ncnn::VkMat& log_a, const ncnn::VkMat& dt,
        const ncnn::VkMat& norm, ncnn::VkMat& output, ncnn::VkAllocator* allocator) const;

    int attention(ncnn::VkCompute& cmd, const ncnn::VkMat& query_gate, const ncnn::VkMat& key, const ncnn::VkMat& value,
        const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm, ncnn::VkMat& output, ncnn::VkAllocator* allocator) const;
    int mlp(ncnn::VkCompute& cmd, const ncnn::VkMat& gate, const ncnn::VkMat& up, ncnn::VkMat& output,
        ncnn::VkAllocator* allocator) const;

private:
    ScopedPtr<ncnn::Pipeline> causal, unit, recurrent, gated, qk_norm, attn, silu_mul;
};
}
