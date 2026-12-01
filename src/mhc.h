// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <command.h>
#include <pipeline.h>

#include "scoped_ptr.h"

namespace magi2
{
// Preview keeps four BF16 residual streams per row, packed two values per word.
class MHC
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);

    int record_pre(ncnn::VkCompute& cmd, const ncnn::VkMat& residual, const ncnn::VkMat& norm, const ncnn::VkMat& phi,
        const ncnn::VkMat& params, int video_rows, int audio_rows, ncnn::VkMat& coefficients, ncnn::VkMat& input,
        ncnn::VkAllocator* allocator) const;
    int record_post(ncnn::VkCompute& cmd, const ncnn::VkMat& residual, const ncnn::VkMat& output,
        const ncnn::VkMat& coefficients, ncnn::VkMat& next, ncnn::VkAllocator* allocator) const;

private:
    ScopedPtr<ncnn::Pipeline> prepare;
    ScopedPtr<ncnn::Pipeline> pre;
    ScopedPtr<ncnn::Pipeline> post;
};
}
