// SPDX-License-Identifier: Apache-2.0
#include "mhc.h"

#include <algorithm>
#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "mhc_common.comp.h"

#include "mhc_coeff.comp.h"

#include "mhc_apply.comp.h"

ncnn::Pipeline* compile(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, const char* shader, bool post)
{
    std::string code = post ? "#version 450\n#define POST 1\n" : "#version 450\n#define POST 0\n";
    code += mhc_common;
    code += shader;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(code.c_str(), opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> pipe(new ncnn::Pipeline(gpu));
    pipe->set_local_size_xyz(64, 1, 1);
    if (pipe->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return pipe.release();
}

ncnn::VkMat dispatch_shape(int rows)
{
    ncnn::VkMat shape;
    int groups = std::min(rows, 8192);
    shape.dims = 2;
    shape.w = 64 * groups;
    shape.h = (rows + groups - 1) / groups;
    shape.c = 1;
    return shape;
}
}

int MHC::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    prepare.reset(compile(gpu, opt, mhc_coeff, false));
    pre.reset(compile(gpu, opt, mhc_apply, false));
    post.reset(compile(gpu, opt, mhc_apply, true));
    return prepare && pre && post ? 0 : -1;
}

int MHC::record_pre(ncnn::VkCompute& cmd, const ncnn::VkMat& residual, const ncnn::VkMat& norm, const ncnn::VkMat& phi,
    const ncnn::VkMat& params, int video_rows, int audio_rows, ncnn::VkMat& coefficients, ncnn::VkMat& input,
    ncnn::VkAllocator* allocator) const
{
    int rows = residual.h;
    if (rows <= 0 || residual.dims != 2 || residual.w % 4 != 0 || residual.elemsize != 4u || video_rows < 0
        || audio_rows < 0 || video_rows > rows - audio_rows)
        return -1;
    int width = residual.w * 2;
    const size_t norm_values = size_t(norm.w) * norm.h;
    if ((norm_values != (size_t)width && norm_values != (size_t)width * 3)
        || size_t(phi.w) * phi.h != (size_t)width * 24 || params.w * params.h != 27)
        return -1;
    coefficients.create(24, rows, 4u, allocator);
    input.create(residual.w / 4, rows, 4u, allocator);
    if (coefficients.empty() || input.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(5);
    p[0].i = rows;
    p[1].i = input.w;
    p[2].i = video_rows;
    p[3].i = audio_rows;
    p[4].i = norm_values != (size_t)width;
    const ncnn::VkMat grid = dispatch_shape(rows);
    {
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = residual;
        bindings[1] = norm;
        bindings[2] = phi;
        bindings[3] = params;
        bindings[4] = coefficients;
        cmd.record_pipeline(prepare.get(), bindings, p, grid);
    }
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = residual;
        bindings[1] = coefficients;
        bindings[2] = input;
        cmd.record_pipeline(pre.get(), bindings, p, grid);
    }
    return 0;
}

int MHC::record_post(ncnn::VkCompute& cmd, const ncnn::VkMat& residual, const ncnn::VkMat& output,
    const ncnn::VkMat& coefficients, ncnn::VkMat& next, ncnn::VkAllocator* allocator) const
{
    if (output.h <= 0 || residual.h != output.h || residual.w != 4 * output.w || coefficients.h != output.h
        || coefficients.w != 24)
        return -1;
    next.create_like(residual, allocator);
    if (next.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(5);
    p[0].i = output.h;
    p[1].i = output.w;
    {
        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = residual;
        bindings[1] = coefficients;
        bindings[2] = next;
        bindings[3] = output;
        cmd.record_pipeline(post.get(), bindings, p, dispatch_shape(output.h));
    }
    return 0;
}
}
