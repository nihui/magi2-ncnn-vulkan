// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <pipeline.h>

namespace magi2
{
class PreviewOps
{
public:
    enum Operation
    {
        Copy,
        Add,
        SwiGLU,
        ToFloat,
        ToBfloat,
        Gate
    };
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
    int rows(ncnn::VkCompute& cmd, Operation op, const ncnn::VkMat& a, const ncnn::VkMat& b,
        const ncnn::VkMat& permutation, int source_row, int dest_row, int count, ncnn::VkMat& out) const;
    int normalize(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& norm, int video_rows, int audio_rows,
        ncnn::VkMat& out, ncnn::VkAllocator* allocator) const;
    int qkv(ncnn::VkCompute& cmd, const ncnn::VkMat& projection, const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm,
        const ncnn::VkMat& rope, const ncnn::VkMat& permutation, int video_rows, int audio_rows, ncnn::VkMat& q,
        ncnn::VkMat& k, ncnn::VkMat& v, ncnn::VkAllocator* allocator) const;

private:
    ScopedPtr<ncnn::Pipeline> row_ops;
    ScopedPtr<ncnn::Pipeline> rms;
    ScopedPtr<ncnn::Pipeline> rot;
};
}
