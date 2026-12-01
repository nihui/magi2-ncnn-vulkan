// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.h"
#include "linear.h"
#include "preview_ops.h"
#include "refiner_ops.h"
#include <net.h>

namespace magi2
{
struct RefinerInput
{
    const char* name;
    const ncnn::VkMat& value;
};

class RefinerCore
{
public:
    RefinerCore()
        : linear_(0)
        , attention_(0)
        , ops_(0)
        , point_(0)
        , first_(false)
    {
    }

    int load(const std::string& directory, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, const Linear& linear,
        const Attention& attention, const RefinerOps& ops, const PreviewOps& point);
    int record(ncnn::VkCompute& cmd, int layer, const RefinerInput (&inputs)[11], ncnn::VkMat& output);

private:
    enum Operation
    {
        WindowAttention,
        LinearBf16,
        Residual,
        RMSNorm,
        SwiGLU7
    };
    class Op;
    template <Operation op> static ncnn::Layer* create(void*);
    const Linear* linear_;
    const Attention* attention_;
    const RefinerOps* ops_;
    const PreviewOps* point_;
    bool first_;
    ncnn::Net net_;
};
}
