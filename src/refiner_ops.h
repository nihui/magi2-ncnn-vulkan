// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scoped_ptr.h"
#include <command.h>
#include <pipeline.h>

namespace magi2
{
class RefinerOps
{
public:
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
    enum Mix
    {
        InputBias,
        AddRounded,
        Add
    };
    int mix(ncnn::VkCompute& cmd, Mix mode, const ncnn::VkMat& x, const ncnn::VkMat& other, ncnn::VkMat& out,
        ncnn::VkAllocator* alloc) const;
    int normalize(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& norm, bool fp32, ncnn::VkMat& out,
        ncnn::VkAllocator* alloc) const;
    enum Projection
    {
        All,
        Keys,
        Queries
    };
    int qkv(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm,
        const ncnn::VkMat& rope, int row, ncnn::VkMat& query, ncnn::VkMat& keys, ncnn::VkMat& values,
        ncnn::VkAllocator* alloc, Projection mode = All) const;

private:
    ScopedPtr<ncnn::Pipeline> point, rms, rotate;
};
}
