// SPDX-License-Identifier: Apache-2.0
#include "attention.h"

#include <algorithm>
#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "attention.comp.h"
}
int Attention::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, bool window)
{
    std::vector<uint32_t> spirv;
    std::string source = "#version 450\n";
    if (window)
        source += "#define WINDOW 1\n";
    if (ncnn::compile_spirv_module((source + attention).c_str(), opt, spirv))
        return -1;
    pipeline.reset(new ncnn::Pipeline(gpu));
    pipeline->set_local_size_xyz(8, 8, 1);
    return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>());
}

int Attention::record(ncnn::VkCompute& cmd, const ncnn::VkMat& query, const ncnn::VkMat& key, const ncnn::VkMat& value,
    const ncnn::VkMat& sinks, int conditional_rows, ncnn::VkMat& output, ncnn::VkAllocator* allocator) const
{
    if (query.dims != 2 || query.w <= 0 || query.w % 64 || query.elemsize != 4u || key.w != query.w
        || value.w != query.w || key.h != query.h || value.h != query.h || sinks.w != query.w / 64 || query.h <= 0
        || conditional_rows < 0 || conditional_rows > query.h)
        return -1;
    output.create_like(query, allocator);
    if (output.empty())
        return -100;
    const int heads = query.w / 64;
    for (int branch = 0; branch < 2; branch++)
    {
        int base = branch ? conditional_rows : 0;
        int rows = branch ? query.h - base : conditional_rows;
        if (!rows)
            continue;
        // Limit the work submitted to a fence. Every query still visits all keys of its CFG branch.
        const int query_batch = std::max(16, (32 * 1024 * 1024 / rows / 16) * 16);
        std::vector<ncnn::vk_constant_type> p(4);
        p[0].i = base;
        p[1].i = rows;
        p[2].i = heads;
        for (int first = 0; first < rows;)
        {
            const int count = std::min(query_batch, rows - first);
            p[3].i = first;
            ncnn::VkMat grid;
            grid.dims = 2;
            grid.w = ((count + 15) / 16) * 8;
            grid.h = heads * 8;
            grid.c = 1;
            {
                std::vector<ncnn::VkMat> bindings(5);
                bindings[0] = query;
                bindings[1] = key;
                bindings[2] = value;
                bindings[3] = sinks;
                bindings[4] = output;
                cmd.record_pipeline(pipeline.get(), bindings, p, grid);
            }
            first += count;
            if (first < rows && (cmd.submit_and_wait() || cmd.reset()))
                return -1;
        }
    }
    return 0;
}

int Attention::record_window(ncnn::VkCompute& cmd, const ncnn::VkMat& query, const ncnn::VkMat& key,
    const ncnn::VkMat& value, const ncnn::VkMat& gate, const ncnn::VkMat& tiles, const ncnn::VkMat& ranges,
    ncnn::VkMat& output, ncnn::VkAllocator* allocator) const
{
    if (query.w != 2048 || key.w != 512 || value.w != 512 || key.h != value.h || gate.w != 16 || gate.h != query.h
        || tiles.w != 4 || ranges.w != 2 || tiles.empty() || ranges.empty())
        return -1;
    output.create_like(query, allocator);
    if (output.empty())
        return -100;
    std::vector<ncnn::vk_constant_type> p(4);
    p[0].i = 0;
    p[1].i = query.h;
    p[2].i = 32;
    p[3].i = 0;
    ncnn::VkMat grid;
    grid.dims = 2;
    grid.w = tiles.h * 8;
    grid.h = 32 * 8;
    grid.c = 1;
    {
        std::vector<ncnn::VkMat> bindings(7);
        bindings[0] = query;
        bindings[1] = key;
        bindings[2] = value;
        bindings[3] = gate;
        bindings[4] = output;
        bindings[5] = tiles;
        bindings[6] = ranges;
        cmd.record_pipeline(pipeline.get(), bindings, p, grid);
    }
    return 0;
}
}
