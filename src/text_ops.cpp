// SPDX-License-Identifier: Apache-2.0
#include "text_ops.h"

#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "text_causal.comp.h"
#include "text_common.comp.h"
#include "text_gated.comp.h"
#include "text_recurrent.comp.h"
#include "text_unit.comp.h"

#include "text_attn.comp.h"
#include "text_mlp.comp.h"
#include "text_qk.comp.h"

ncnn::Pipeline* compile(const char* shader, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module((std::string(text_common) + shader).c_str(), opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> pipeline(new ncnn::Pipeline(gpu));
    pipeline->set_local_size_xyz(64, 1, 1);
    if (pipeline->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return pipeline.release();
}
ncnn::VkMat grid(int w, int rows)
{
    ncnn::VkMat shape;
    shape.dims = 2;
    shape.w = w;
    shape.h = rows;
    shape.c = 1;
    return shape;
}
}

int TextOps::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    causal.reset(compile(text_causal, gpu, opt));
    unit.reset(compile(text_unit, gpu, opt));
    recurrent.reset(compile(text_recurrent, gpu, opt));
    gated.reset(compile(text_gated, gpu, opt));
    qk_norm.reset(compile(text_qk, gpu, opt));
    attn.reset(compile(text_attn, gpu, opt));
    silu_mul.reset(compile(text_mlp, gpu, opt));
    return causal && unit && recurrent && gated && qk_norm && attn && silu_mul ? 0 : -1;
}

int TextOps::delta(ncnn::VkCompute& cmd, const ncnn::VkMat& qkv, const ncnn::VkMat& a, const ncnn::VkMat& b,
    const ncnn::VkMat& z, const ncnn::VkMat& conv, const ncnn::VkMat& log_a, const ncnn::VkMat& dt,
    const ncnn::VkMat& norm, ncnn::VkMat& output, ncnn::VkAllocator* allocator) const
{
    const int rows = qkv.h;
    if (rows < 1 || qkv.w != 5120 || a.w != 24 || b.w != 24 || z.w != 3072 || a.h != rows || b.h != rows || z.h != rows
        || conv.w * conv.h != 40960 || log_a.w * log_a.h != 48 || dt.w * dt.h != 48 || norm.w * norm.h != 128)
        return -1;
    ncnn::VkMat convolved(5120, rows, 4u, allocator), normalized(2048, rows, 4u, allocator),
        core(3072, rows, 4u, allocator);
    output.create(3072, rows, 4u, allocator);
    if (convolved.empty() || normalized.empty() || core.empty() || output.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(1);
    p[0].i = rows;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = qkv;
        bindings[1] = conv;
        bindings[2] = convolved;
        cmd.record_pipeline(causal.get(), bindings, p, grid(5120, rows));
    }
    {
        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = convolved;
        bindings[1] = normalized;
        cmd.record_pipeline(unit.get(), bindings, p, grid(32 * 64, rows));
    }
    {
        std::vector<ncnn::VkMat> bindings(7);
        bindings[0] = normalized;
        bindings[1] = convolved;
        bindings[2] = a;
        bindings[3] = b;
        bindings[4] = log_a;
        bindings[5] = dt;
        bindings[6] = core;
        cmd.record_pipeline(recurrent.get(), bindings, p, grid(2 * 64, 48));
    }
    {
        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = core;
        bindings[1] = z;
        bindings[2] = norm;
        bindings[3] = output;
        cmd.record_pipeline(gated.get(), bindings, p, grid(48 * 64, rows));
    }
    return 0;
}

int TextOps::attention(ncnn::VkCompute& cmd, const ncnn::VkMat& query_gate, const ncnn::VkMat& key,
    const ncnn::VkMat& value, const ncnn::VkMat& qnorm, const ncnn::VkMat& knorm, ncnn::VkMat& output,
    ncnn::VkAllocator* allocator) const
{
    const int rows = query_gate.h;
    if (rows < 1 || query_gate.w != 6144 || key.w != 512 || value.w != 512 || key.h != rows || value.h != rows
        || qnorm.w * qnorm.h != 256 || knorm.w * knorm.h != 256)
        return -1;
    ncnn::VkMat q(3072, rows, 4u, allocator), k(512, rows, 4u, allocator);
    output.create(3072, rows, 4u, allocator);
    if (q.empty() || k.empty() || output.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(2);
    p[0].i = 24;
    p[1].i = 1;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = query_gate;
        bindings[1] = qnorm;
        bindings[2] = q;
        cmd.record_pipeline(qk_norm.get(), bindings, p, grid(24 * 64, rows));
    }
    p[0].i = 4;
    p[1].i = 0;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = key;
        bindings[1] = knorm;
        bindings[2] = k;
        cmd.record_pipeline(qk_norm.get(), bindings, p, grid(4 * 64, rows));
    }
    p.resize(1);
    p[0].i = rows;
    {
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = q;
        bindings[1] = k;
        bindings[2] = value;
        bindings[3] = query_gate;
        bindings[4] = output;
        cmd.record_pipeline(attn.get(), bindings, p, grid(24 * 64, rows));
    }
    return 0;
}

int TextOps::mlp(ncnn::VkCompute& cmd, const ncnn::VkMat& gate, const ncnn::VkMat& up, ncnn::VkMat& output,
    ncnn::VkAllocator* allocator) const
{
    if (gate.empty() || gate.w != up.w || gate.h != up.h)
        return -1;
    output.create_like(gate, allocator);
    if (output.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(1);
    p[0].i = gate.w;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = gate;
        bindings[1] = up;
        bindings[2] = output;
        cmd.record_pipeline(silu_mul.get(), bindings, p, grid(gate.w, gate.h));
    }
    return 0;
}
}
