// SPDX-License-Identifier: Apache-2.0
#include "linear.h"
#include <gpu.h>
#include <paramdict.h>
#include <vector>

namespace magi2
{
namespace
{
ncnn::VkMat scalar_bf16(const ncnn::VkMat& words)
{
    ncnn::VkMat m = words;
    m.w *= 2;
    m.cstep *= 2;
#if NCNN_BATCH
    m.nstep *= 2;
#endif
    m.elemsize = 2u;
    return m;
}
}
Linear::~Linear()
{
    if (gemm)
        gemm->destroy_pipeline(options);
}

int Linear::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, bool bfloat16)
{
    packed_bf16 = bfloat16;
    options = opt;
    options.use_fp16_storage = options.use_fp16_packed = options.use_fp16_arithmetic = false;
    options.use_bf16_storage = bfloat16 && gpu->info.support_bf16_storage();
    options.use_bf16_packed = bfloat16 && !options.use_bf16_storage;
    gemm.reset(ncnn::create_layer_vulkan("Gemm"));
    if (!gemm)
        return -1;
    gemm->vkdev = gpu;
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(6, 1);
    pd.set(10, -1);
    pd.set(12, 1);
    if (gemm->load_param(pd))
        return -1;
    return gemm->create_pipeline(options);
}

int Linear::record(ncnn::VkCompute& cmd, const ncnn::VkMat& input, const ncnn::VkMat& weight, ncnn::VkMat& output) const
{
    if (!gemm || input.empty() || weight.empty() || input.dims != 2 || weight.dims != 2 || input.w != weight.w
        || (packed_bf16 && (weight.h % 2)) || input.elemsize != 4u || weight.elemsize != 4u || input.elempack != 1
        || weight.elempack != 1)
        return -1;
    std::vector<ncnn::VkMat> args(2);
    args[0] = packed_bf16 ? scalar_bf16(input) : input;
    args[1] = packed_bf16 ? scalar_bf16(weight) : weight;

    std::vector<ncnn::VkMat> result(1);
    int ret = gemm->forward(args, result, cmd, options);
    if (ret)
        return ret;
    output = result[0];
    if (packed_bf16)
    {
        output.w /= 2;
        output.cstep /= 2;
#if NCNN_BATCH
        output.nstep /= 2;
#endif
        output.elemsize = 4u;
    }
    return 0;
}
}
