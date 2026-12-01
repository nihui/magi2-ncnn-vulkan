// SPDX-License-Identifier: Apache-2.0
#include "moe_experts.h"

#include <algorithm>
#include <string>
#include <vector>

namespace magi2
{
namespace
{
// Bins are local to the contiguous expert range supplied in the current weight shard.
#include "moe_bin.comp.h"

// A workgroup multiplies 16 routed rows by 32 output channels from the same expert.
#include "moe_expert.comp.h"

#include "moe_combine.comp.h"

ncnn::Pipeline* make_pipeline(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, const char* source, int x, int y)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(source, opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> pipeline(new ncnn::Pipeline(gpu));
    pipeline->set_local_size_xyz(x, y, 1);
    if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return pipeline.release();
}

ncnn::VkMat grid(int w, int h)
{
    ncnn::VkMat grid;
    grid.dims = 2;
    grid.w = w;
    grid.h = h;
    grid.c = 1;
    return grid;
}
}

int ExpertWorkspace::create(int rows, int experts, ncnn::VkAllocator* allocator)
{
    if (rows < 1 || rows > 8192 || experts < 1 || experts > 256)
        return -1;
    metadata.create(4 * (experts + 1), 4u, allocator);
    routes.create(rows * 6, 4u, allocator);
    hidden.create(640, rows * 6, 4u, allocator);
    slots.create(256, rows * 6, 4u, allocator);
    return metadata.empty() || routes.empty() || hidden.empty() || slots.empty() ? -100 : 0;
}

int MoeExperts::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    const std::string header = "#version 450\n#define GATE ";
    bin.reset(make_pipeline(gpu, opt, moe_bin, 64, 1));
    gate_up.reset(make_pipeline(gpu, opt, (header + "1\n" + moe_expert).c_str(), 8, 8));
    project.reset(make_pipeline(gpu, opt, (header + "0\n" + moe_expert).c_str(), 8, 8));
    combine.reset(make_pipeline(gpu, opt, moe_combine, 64, 1));
    return bin && gate_up && project && combine ? 0 : -1;
}

int MoeExperts::record_group(ncnn::VkCompute& cmd, const ncnn::VkMat& tokens, const ncnn::VkMat& ids,
    const ncnn::VkMat& probs, const ncnn::VkMat& gate, const ncnn::VkMat& up, const ncnn::VkMat& down, int head,
    int row, int rows, int first, int count, ExpertWorkspace& ws) const
{
    if (tokens.dims != 2 || tokens.w != 3072 || ids.w != 72 || probs.w != 72 || ids.h != tokens.h || probs.h != tokens.h
        || tokens.elempack != 1 || tokens.elembits() != 32 || row < 0 || rows < 1 || rows > tokens.h
        || row > tokens.h - rows || head < 0 || head >= 12 || count < 1 || count > 256 || first < 0
        || first > 256 - count || ws.routes.w / 6 < rows || ws.metadata.w / 4 <= count)
        return -1;

    std::vector<ncnn::vk_constant_type> p(6);
    p[0].i = head;
    p[1].i = row;
    p[2].i = rows;
    p[3].i = first;
    p[4].i = count;
    const int jobs[] = { 4 * (count + 1), rows * 6, 1, rows * 6 };
    for (int pass = 0; pass < 4; pass++)
    {
        p[5].i = pass;
        {
            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = ws.metadata;
            bindings[1] = ids;
            bindings[2] = ws.routes;
            cmd.record_pipeline(bin.get(), bindings, p, grid(jobs[pass], 1));
        }
    }

    p.resize(3);
    p[2].i = count;
    const int tiles = (rows * 6 + 15) / 16 + count;
    {
        std::vector<ncnn::VkMat> bindings(6);
        bindings[0] = ws.metadata;
        bindings[1] = ws.routes;
        bindings[2] = tokens;
        bindings[3] = gate;
        bindings[4] = up;
        bindings[5] = ws.hidden;
        cmd.record_pipeline(gate_up.get(), bindings, p, grid(1280 / 4, tiles * 8));
    }
    {
        std::vector<ncnn::VkMat> bindings(6);
        bindings[0] = ws.metadata;
        bindings[1] = ws.routes;
        bindings[2] = ws.hidden;
        bindings[3] = down;
        bindings[4] = probs;
        bindings[5] = ws.slots;
        cmd.record_pipeline(project.get(), bindings, p, grid(256 / 4, tiles * 8));
    }
    return 0;
}

void MoeExperts::record_combine(ncnn::VkCompute& cmd, const ncnn::VkMat& slots, const ncnn::VkMat& ids,
    ncnn::VkMat& output, int head, int row, int rows) const
{
    std::vector<ncnn::vk_constant_type> p(2);
    p[0].i = head;
    p[1].i = row;
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = slots;
        bindings[1] = ids;
        bindings[2] = output;
        cmd.record_pipeline(combine.get(), bindings, p, grid(64, rows));
    }
}
}
