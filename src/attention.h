// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <pipeline.h>

namespace magi2
{
class Attention
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, bool window = false);
    // Rows are in attention order. Each branch attends to its own complete sequence.
    int record(ncnn::VkCompute& cmd, const ncnn::VkMat& query, const ncnn::VkMat& key, const ncnn::VkMat& value,
        const ncnn::VkMat& sinks, int conditional_rows, ncnn::VkMat& output, ncnn::VkAllocator* allocator) const;

    int record_window(ncnn::VkCompute& cmd, const ncnn::VkMat& query, const ncnn::VkMat& key, const ncnn::VkMat& value,
        const ncnn::VkMat& gate, const ncnn::VkMat& tiles, const ncnn::VkMat& ranges, ncnn::VkMat& output,
        ncnn::VkAllocator* allocator) const;

private:
    ScopedPtr<ncnn::Pipeline> pipeline;
};
}
