// SPDX-License-Identifier: Apache-2.0
#include "preview_ops.h"

#include <algorithm>
#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "preview_common.comp.h"
#include "preview_norm.comp.h"
#include "preview_rotary.comp.h"
#include "preview_row.comp.h"
ncnn::Pipeline* compile(const char* body, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module((std::string(preview_common) + body).c_str(), opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> pipe(new ncnn::Pipeline(gpu));
    pipe->set_local_size_xyz(64, 1, 1);
    if (pipe->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return pipe.release();
}
ncnn::VkMat grid(int width, int rows)
{
    ncnn::VkMat shape;
    shape.dims = 3;
    shape.w = width;
    shape.h = std::min(rows, 32768);
    shape.c = (rows + shape.h - 1) / shape.h;
    return shape;
}
}
int PreviewOps::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    row_ops.reset(compile(preview_row, gpu, opt));
    rms.reset(compile(preview_norm, gpu, opt));
    rot.reset(compile(preview_rotary, gpu, opt));
    return row_ops && rms && rot ? 0 : -1;
}
int PreviewOps::rows(ncnn::VkCompute& cmd, Operation op, const ncnn::VkMat& a, const ncnn::VkMat& b,
    const ncnn::VkMat& permutation, int source_row, int dest_row, int count, ncnn::VkMat& out) const
{
    if (source_row < 0 || dest_row < 0 || count <= 0 || source_row > a.h - count || dest_row > out.h - count)
        return -1;
    int width = op == SwiGLU || op == ToBfloat ? a.w / 2 : op == ToFloat ? a.w * 2 : a.w;
    if (width != out.w || (op == Add && (b.w != a.w || b.h != a.h))
        || (op == Gate && (a.w != b.w * 128 || b.h != a.h || permutation.w != a.h)))
        return -1;
    std::vector<ncnn::vk_constant_type> p(7);
    p[0].i = op;
    p[1].i = source_row;
    p[2].i = dest_row;
    p[3].i = count;
    p[4].i = a.w;
    p[5].i = b.w;
    p[6].i = out.w;
    {
        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = a;
        bindings[1] = b.empty() ? a : b;
        bindings[2] = permutation.empty() ? a : permutation;
        bindings[3] = out;
        cmd.record_pipeline(row_ops.get(), bindings, p, grid(out.w, count));
    }
    return 0;
}
int PreviewOps::normalize(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& norm, int video_rows,
    int audio_rows, ncnn::VkMat& out, ncnn::VkAllocator* allocator) const
{
    int n = norm.w * norm.h;
    if (x.h <= 0 || (n != 2 * x.w && n != 6 * x.w))
        return -1;
    out.create_like(x, allocator);
    if (out.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(5);
    p[0].i = x.w;
    p[1].i = x.h;
    p[2].i = video_rows;
    p[3].i = audio_rows;
    p[4].i = n == 6 * x.w;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = x;
        bindings[1] = norm;
        bindings[2] = out;
        cmd.record_pipeline(rms.get(), bindings, p, grid(64, x.h));
    }
    return 0;
}
int PreviewOps::qkv(ncnn::VkCompute& cmd, const ncnn::VkMat& proj, const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm,
    const ncnn::VkMat& rope, const ncnn::VkMat& permutation, int video_rows, int audio_rows, ncnn::VkMat& q,
    ncnn::VkMat& k, ncnn::VkMat& v, ncnn::VkAllocator* allocator) const
{
    int n = qnorm.w * qnorm.h;
    if (proj.h <= 0 || proj.w % 192 || (n != 128 && n != 384) || knorm.w * knorm.h != n || permutation.w != proj.h
        || rope.h != proj.h || rope.w <= 0 || rope.w > 128 || rope.w % 2)
        return -1;
    {
        ncnn::VkMat* t_values[] = { &q, &k, &v };
        for (size_t t_index = 0; t_index < sizeof(t_values) / sizeof(t_values[0]); ++t_index)
        {
            ncnn::VkMat* t = t_values[t_index];

            t->create(proj.w / 3, proj.h, 4u, allocator);
            if (t->empty())
                return -100;
        }
    }
    std::vector<ncnn::vk_constant_type> p(6);
    p[0].i = proj.h;
    p[1].i = proj.w / 192;
    p[2].i = rope.w;
    p[3].i = video_rows;
    p[4].i = audio_rows;
    p[5].i = n == 384;
    {
        std::vector<ncnn::VkMat> bindings(8);
        bindings[0] = proj;
        bindings[1] = qnorm;
        bindings[2] = knorm;
        bindings[3] = rope;
        bindings[4] = permutation;
        bindings[5] = q;
        bindings[6] = k;
        bindings[7] = v;
        cmd.record_pipeline(rot.get(), bindings, p, grid(64 * p[1].i, proj.h));
    }
    return 0;
}
}
