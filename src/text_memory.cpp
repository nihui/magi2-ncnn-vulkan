// SPDX-License-Identifier: Apache-2.0
#include "text_memory.h"

#include <algorithm>

namespace magi2
{
namespace
{
int text_layer(MemoryPool& pool, int rows, bool attention, int previous)
{

    int norm = pool.matrix(2560, rows);
    std::vector<int> projection;
    int mixed;
    if (attention)
    {
        {
            int width_values[] = { 6144, 512, 512 };
            for (size_t width_index = 0; width_index < sizeof(width_values) / sizeof(width_values[0]); ++width_index)
            {
                int width = width_values[width_index];
                projection.push_back(pool.matrix(width, rows));
            }
        }
        int query = pool.matrix(3072, rows), key = pool.matrix(512, rows);
        mixed = pool.matrix(3072, rows);
        pool.release(key);
        pool.release(query);
    }
    else
    {
        {
            int width_values[] = { 5120, 3072, 24, 24 };
            for (size_t width_index = 0; width_index < sizeof(width_values) / sizeof(width_values[0]); ++width_index)
            {
                int width = width_values[width_index];
                projection.push_back(pool.matrix(width, rows));
            }
        }
        int convolution = pool.matrix(5120, rows), unit = pool.matrix(2048, rows), delta = pool.matrix(3072, rows);
        mixed = pool.matrix(3072, rows);
        pool.release(delta);
        pool.release(unit);
        pool.release(convolution);
    }
    int output = pool.matrix(2560, rows), residual = pool.matrix(2560, rows), next = pool.matrix(2560, rows);
    int normalized = pool.matrix(2560, rows), gate = pool.matrix(8704, rows), up = pool.matrix(8704, rows);
    int product = pool.matrix(8704, rows), down = pool.matrix(2560, rows);
    pool.release(previous);
    pool.release(down);
    pool.release(product);
    pool.release(up);
    pool.release(gate);
    pool.release(normalized);
    pool.release(residual);
    pool.release(output);
    pool.release(mixed);
    for (std::vector<int>::reverse_iterator it = projection.rbegin(); it != projection.rend(); ++it)
        pool.release(*it);
    pool.release(norm);
    return next;
}

void upload_text_layer(MemoryPool& weights, MemoryPool& staging, bool attention, uint64_t& largest)
{
    const uint64_t common[] = { 5120 * 4, 5120 * 4, 5120 * 17408 * 2, 5120 * 17408 * 2, 17408 * 5120 * 2 };
    const uint64_t attn[] = { 5120 * 12288 * 2, 5120 * 1024 * 2, 5120 * 1024 * 2, 6144 * 5120 * 2, 256 * 4, 256 * 4 };
    const uint64_t delta[] = { 5120 * 10240 * 2, 5120 * 6144 * 2, 5120 * 48 * 2, 5120 * 48 * 2, 6144 * 5120 * 2,
        40960 * 4, 48 * 4, 48 * 4, 128 * 4 };
    const uint64_t* sizes[] = { common, attention ? attn : delta };
    const size_t counts[] = { sizeof(common) / sizeof(common[0]),
        attention ? sizeof(attn) / sizeof(attn[0]) : sizeof(delta) / sizeof(delta[0]) };
    std::vector<int> w, s;
    for (int group = 0; group < 2; group++)
    {
        for (size_t i = 0; i < counts[group]; i++)
        {
            const uint64_t bytes = sizes[group][i];
            largest = std::max(largest, bytes);
            w.push_back(weights.allocate(bytes));
            s.push_back(staging.allocate(bytes));
        }
    }

    for (size_t id_index = 0; id_index < s.size(); ++id_index)
    {
        int id = s[id_index];
        staging.release(id);
    }

    for (size_t id_index = 0; id_index < w.size(); ++id_index)
    {
        int id = w[id_index];
        weights.release(id);
    }
}
}

int estimate_text_memory(const ncnn::VulkanDevice* gpu, const Array<int, 2>& n, int layers, TextMemory& plan)
{
    if (!gpu || layers < 1 || layers > 62 || n[0] < 1 || n[1] < 1 || n[0] > 7000 || n[1] > 7000)
        return -1;
    MemoryPool blobs(gpu), weights(gpu), staging(gpu, true);
    Array<int, 2> state;
    for (int i = 0; i < 2; i++)
    {
        state[i] = blobs.matrix(2560, n[i]);
        int transfer = staging.matrix(2560, n[i]);
        staging.release(transfer);
    }
    uint64_t largest_read = 0;
    for (int i = 0; i < layers; i++)
    {
        const bool attention = i % 4 == 3;
        upload_text_layer(weights, staging, attention, largest_read);
        for (int branch = 0; branch < 2; branch++)
            state[branch] = text_layer(blobs, n[branch], attention, state[branch]);
    }
    if (!blobs.mappable())
    {
        for (size_t rows_index = 0; rows_index < n.size(); ++rows_index)
        {
            int rows = n[rows_index];

            int transfer = staging.matrix(2560, rows);
            staging.release(transfer);
        }
    }
    const uint64_t binding = gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    if (!blobs.valid() || !weights.valid() || !staging.valid()
        || std::max(blobs.largest(), weights.largest()) > binding)
        return -1;
    plan.activations = blobs.reserved();
    plan.weights = weights.reserved();
    plan.staging = staging.reserved();
    plan.vram = plan.activations + plan.weights + (staging.device_local() ? plan.staging : 0);
    const uint64_t output = uint64_t(n[0] + n[1]) * 5120 * 4, readback = uint64_t(std::max(n[0], n[1])) * 5120 * 2;
    plan.ram = std::max(largest_read, output + readback)
        + (!staging.device_local() || gpu->info.type() == 1 ? plan.staging : 0)
        + (gpu->info.type() == 1 ? plan.activations + plan.weights : 0);
    return 0;
}
}
