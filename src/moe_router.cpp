// SPDX-License-Identifier: Apache-2.0
#include "moe_router.h"

#include <command.h>
#include <gpu.h>
#include <pipeline.h>

#include <algorithm>
#include <vector>

namespace magi2
{
namespace
{
#include "moe_router.comp.h"

}

int Router::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(moe_router, opt, spirv))
        return -1;
    pipeline.reset(new ncnn::Pipeline(gpu));
    pipeline->set_local_size_xyz(64, 1, 1);
    return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int Router::record(ncnn::VkCompute& cmd, const ncnn::VkMat& tokens, const ncnn::VkMat& gate, const ncnn::VkMat& bias,
    ncnn::VkMat& ids, ncnn::VkMat& probs, ncnn::VkAllocator* allocator) const
{
    if (tokens.dims != 2 || tokens.w != 3072 || tokens.h < 1 || tokens.elempack != 1 || tokens.elembits() != 32)
        return -1;
    ids.create(72, tokens.h, 4u, 1, allocator);
    probs.create(72, tokens.h, 4u, 1, allocator);
    if (ids.empty() || probs.empty())
        return -100;
    const int columns = std::min(tokens.h, 1024);
    ncnn::VkMat grid;
    grid.dims = 3;
    grid.w = columns * 64;
    grid.h = (tokens.h + columns - 1) / columns;
    grid.c = 12;
    std::vector<ncnn::vk_constant_type> constants(1);
    constants[0].i = tokens.h;
    {
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = tokens;
        bindings[1] = gate;
        bindings[2] = bias;
        bindings[3] = ids;
        bindings[4] = probs;
        cmd.record_pipeline(pipeline.get(), bindings, constants, grid);
    }
    return 0;
}
}
