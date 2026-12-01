// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <pipeline.h>

namespace magi2
{
class Router
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
    int record(ncnn::VkCompute& cmd, const ncnn::VkMat& tokens, const ncnn::VkMat& gate, const ncnn::VkMat& bias,
        ncnn::VkMat& ids, ncnn::VkMat& probs, ncnn::VkAllocator* allocator) const;

private:
    ScopedPtr<ncnn::Pipeline> pipeline;
};
}
