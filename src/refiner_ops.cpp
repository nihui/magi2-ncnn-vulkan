// SPDX-License-Identifier: Apache-2.0
#include "refiner_ops.h"

#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "refiner_common.comp.h"
#include "refiner_mix.comp.h"
#include "refiner_rms.comp.h"
#include "refiner_rotate.comp.h"

ncnn::Pipeline* compile(const char* shader, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module((std::string(refiner_common) + shader).c_str(), opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> pipe(new ncnn::Pipeline(gpu));
    pipe->set_local_size_xyz(64, 1, 1);
    if (pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return pipe.release();
}
ncnn::VkMat grid(int width, int rows)
{
    ncnn::VkMat g;
    g.dims = 2;
    g.w = width;
    g.h = rows;
    g.c = 1;
    return g;
}
}
int RefinerOps::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    point.reset(compile(refiner_mix, gpu, opt));
    rms.reset(compile(refiner_rms, gpu, opt));
    rotate.reset(compile(refiner_rotate, gpu, opt));
    return point && rms && rotate ? 0 : -1;
}
int RefinerOps::mix(ncnn::VkCompute& cmd, Mix mode, const ncnn::VkMat& x, const ncnn::VkMat& other, ncnn::VkMat& out,
    ncnn::VkAllocator* alloc) const
{
    if (x.w != 4096 || (mode == InputBias ? other.w * other.h != 4096 : (other.w != 2048 || other.h != x.h)))
        return -1;
    out.create_like(x, alloc);
    if (out.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(1);
    p[0].i = mode;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = x;
        bindings[1] = other;
        bindings[2] = out;
        cmd.record_pipeline(point.get(), bindings, p, grid(4096, x.h));
    }
    return 0;
}
int RefinerOps::normalize(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& norm, bool fp32,
    ncnn::VkMat& out, ncnn::VkAllocator* alloc) const
{
    if (x.w != 4096 || norm.w * norm.h != 4096)
        return -1;
    out.create(fp32 ? 4096 : 2048, x.h, 4u, alloc);
    if (out.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(1);
    p[0].i = fp32;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = x;
        bindings[1] = norm;
        bindings[2] = out;
        cmd.record_pipeline(rms.get(), bindings, p, grid(64, x.h));
    }
    return 0;
}
int RefinerOps::qkv(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm,
    const ncnn::VkMat& rope, int row, ncnn::VkMat& query, ncnn::VkMat& keys, ncnn::VkMat& values,
    ncnn::VkAllocator* alloc, Projection mode) const
{
    if (x.w != 3072 || qnorm.w * qnorm.h != 128 || knorm.w * knorm.h != 128 || rope.w != 96 || rope.h != x.h
        || keys.w != 512 || values.w != 512 || keys.h != values.h || row < 0 || row > keys.h - x.h)
        return -1;
    if (mode != Keys)
    {
        query.create(2048, x.h, 4u, alloc);
        if (query.empty())
            return -100;
    }
    std::vector<ncnn::vk_constant_type> p(2);
    p[0].i = row;
    p[1].i = mode == Keys ? 32 : 0;
    int heads = mode == All ? 40 : (mode == Keys ? 8 : 32);
    {
        std::vector<ncnn::VkMat> bindings(7);
        bindings[0] = x;
        bindings[1] = qnorm;
        bindings[2] = knorm;
        bindings[3] = rope;
        bindings[4] = mode == Keys ? keys : query;
        bindings[5] = keys;
        bindings[6] = values;
        cmd.record_pipeline(rotate.get(), bindings, p, grid(heads * 64, x.h));
    }
    return 0;
}
}
