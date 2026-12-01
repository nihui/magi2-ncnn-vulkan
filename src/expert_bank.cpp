// SPDX-License-Identifier: Apache-2.0
#include "expert_bank.h"
#include "weights.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdint.h>

namespace magi2
{
namespace
{
const int64_t matrix_bytes = 256 * 1280 * sizeof(uint16_t);
const int64_t header_bytes = 32;
const int64_t file_size = header_bytes + 12 * 3 * 256 * matrix_bytes;

uint32_t le32(const unsigned char* p)
{
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
}

int ExpertBank::open(const std::string& path, int layer)
{
    if (layer < 2 || layer > 37)
        return -1;
    char section[16];
    snprintf(section, sizeof(section), "experts-%02d", layer);
    uint64_t size;
    if (open_weight_section(stream, path, section, section_offset, size) || size != file_size)
        return -1;
    unsigned char header[header_bytes];
    if (!stream.read(reinterpret_cast<char*>(header), sizeof(header)) || memcmp(header, "MAGI2EXP", 8))
        return -1;
    const uint32_t expected[] = { 1u, static_cast<uint32_t>(layer), 12u, 256u, 256u, 1280u };
    for (int i = 0; i < 6; i++)
        if (le32(header + 8 + i * 4) != expected[i])
            return -1;
    return 0;
}

int ExpertBank::max_group_size(const ncnn::VulkanDevice* gpu)
{
    return static_cast<int>(
        std::min<int64_t>(256, gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange / matrix_bytes));
}

int ExpertBank::upload_head(
    int head, int group_size, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, ExpertHead& out)
{
    if (head < 0 || head >= 12 || group_size < 1 || group_size > max_group_size(gpu))
        return -1;
    ExpertHead result;
    result.group_size = group_size;
    result.groups.resize((256 + group_size - 1) / group_size);
    ncnn::Option raw = opt;
    raw.use_fp16_storage = raw.use_fp16_packed = raw.use_bf16_storage = raw.use_bf16_packed = false;
    ncnn::VkTransfer upload(gpu);
    for (int kind = 0; kind < 3; kind++)
    {
        stream.seekg(section_offset + header_bytes + (head * 3 + kind) * 256 * matrix_bytes);
        for (int first = 0; first < 256; first += group_size)
        {
            const int n = std::min(group_size, 256 - first);
            const int64_t bytes = n * matrix_bytes;
            ncnn::Mat cpu(static_cast<int>(bytes / 4));
            if (cpu.empty())
                return -100;
            if (!stream.read(static_cast<char*>(cpu.data), bytes))
                return -1;
            ncnn::VkMat& dst = result.groups[first / group_size][kind];
            upload.record_upload(cpu, dst, raw);
            if (dst.empty())
                return -100;
        }
    }
    if (upload.submit_and_wait())
        return -1;
    out.groups.swap(result.groups);
    out.group_size = group_size;
    return 0;
}

int predict_expert_head(const MoeExperts& ops, ncnn::VkCompute& cmd, const ExpertHead& bank, int head,
    const ncnn::VkMat& x, const ncnn::VkMat& ids, const ncnn::VkMat& probs, ncnn::VkMat& output,
    ExpertWorkspace& workspace, int batch_rows, int* pending_dispatches)
{
    if (batch_rows <= 0 || bank.group_size <= 0 || output.w != x.w || output.h != x.h)
        return -1;
    int local_dispatches = 0;
    int& queued = pending_dispatches ? *pending_dispatches : local_dispatches;
    // Each expert group records four routing dispatches and two projections. Then the results are combined.
    const int dispatches = int(bank.groups.size()) * 6 + 1;
    for (int row = 0; row < x.h; row += batch_rows)
    {
        if (queued + dispatches > 512)
        {
            if (cmd.submit_and_wait() || cmd.reset())
                return -1;
            queued = 0;
        }
        const int n = std::min(batch_rows, x.h - row);
        for (int first = 0; first < 256; first += bank.group_size)
        {
            const Array<ncnn::VkMat, 3>& w = bank.groups[first / bank.group_size];
            int ret = ops.record_group(cmd, x, ids, probs, w[0], w[1], w[2], head, row, n, first,
                std::min(bank.group_size, 256 - first), workspace);
            if (ret)
                return ret;
        }
        ops.record_combine(cmd, workspace.slots, ids, output, head, row, n);
        queued += dispatches;
    }
    return 0;
}
}
