// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <layer.h>

namespace magi2
{
class Linear
{
public:
    Linear()
        : packed_bf16(false)
    {
    }

    ~Linear();
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, bool bfloat16);
    // Weights have shape [out,in]. BF16 inputs and outputs pack two adjacent features in one word.
    int record(ncnn::VkCompute& cmd, const ncnn::VkMat& input, const ncnn::VkMat& weight, ncnn::VkMat& output) const;

private:
    ScopedPtr<ncnn::Layer> gemm;
    ncnn::Option options;
    bool packed_bf16;
};
}
