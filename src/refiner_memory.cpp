// SPDX-License-Identifier: Apache-2.0
#include "refiner_memory.h"

#include <algorithm>
#include <limits>

namespace magi2
{
namespace
{
struct Segment
{
    int rows, hidden, query, gate;
    bool text;
};
struct Upload
{
    MemoryPool& weight;
    MemoryPool& staging;
    std::vector<int> storage, transfers;
    uint64_t largest_read;
    void add(int width, int rows)
    {
        largest_read = std::max(largest_read, uint64_t(width) * rows * 4);
        storage.push_back(weight.matrix(width, rows));
        transfers.push_back(staging.matrix(width, rows));
    }
    void modality()
    {
        add(4096, 1);
        add(2048, 6144);
        add(2048, 32);
        add(128, 1);
        add(128, 1);
        add(2048, 4096);
        add(4096, 1);
        add(2048, 21840);
        add(5460, 4096);
    }
    void submit()
    {

        for (size_t id_index = 0; id_index < transfers.size(); ++id_index)
        {
            int id = transfers[id_index];
            staging.release(id);
        }

        transfers.clear();
    }
    ~Upload()
    {

        for (size_t id_index = 0; id_index < storage.size(); ++id_index)
        {
            int id = storage[id_index];
            weight.release(id);
        }
    }
};
}
static void plan_projection(MemoryPool& blobs, Segment& p, bool query)
{
    int norm = blobs.matrix(2048, p.rows), qkv = blobs.matrix(3072, p.rows);
    if (query)
    {
        p.gate = blobs.matrix(16, p.rows);
        p.query = blobs.matrix(2048, p.rows);
    }
    blobs.release(qkv);
    blobs.release(norm);
}

int estimate_refiner(const ncnn::VulkanDevice* gpu, const RefinerSequence& seq, RefinerPlacement& plan, int layers)
{
    if (!gpu || seq.video_rows <= 0 || seq.rows <= seq.video_rows || seq.blocks.empty() || seq.visible.empty()
        || plan.chunk_rows < 1 || plan.chunk_rows > 2048 || layers < 1 || layers > 30)
        return -1;
    MemoryPool blobs(gpu), weights(gpu), staging(gpu, true);
    std::vector<Segment> parts;
    const bool host = plan.mode == RefinerPlacement::HostResidual, resident = plan.mode == RefinerPlacement::Resident;
    uint64_t largest = 0;
    {
        Upload upload = { weights, staging };
        upload.add(48, 4096);
        upload.add(5120, 4096);
        upload.add(4096, 1);
        upload.add(4096, 1);
        blobs.matrix(2, int(seq.visible.size()));
        upload.transfers.push_back(staging.matrix(2, int(seq.visible.size())));
        upload.submit();
        largest = upload.largest_read;
        size_t block = 0;
        for (int first = 0; first < seq.rows;)
        {
            Segment p = { 0, -1, -1, -1, false };
            p.text = first >= seq.video_rows;
            p.rows = std::min(plan.chunk_rows, (p.text ? seq.rows : seq.video_rows) - first);
            int tiles = 0;
            for (int i = first; i < first + p.rows; tiles++)
            {
                while (seq.blocks[block].end <= i)
                    block++;
                i += std::min(std::min(16, seq.blocks[block].end - i), first + p.rows - i);
            }
            int src = blobs.matrix(p.text ? 5120 : 48, p.rows);
            blobs.matrix(96, p.rows);
            blobs.matrix(4, tiles);
            int t1 = staging.matrix(p.text ? 5120 : 48, p.rows), t2 = staging.matrix(96, p.rows),
                t3 = staging.matrix(4, tiles);
            int proj = blobs.matrix(4096, p.rows);
            p.hidden = blobs.matrix(4096, p.rows);
            int collect = -1;
            if (host && !blobs.mappable())
                collect = staging.matrix(4096, p.rows);
            staging.release(t1);
            staging.release(t2);
            staging.release(t3);
            if (collect >= 0)
                staging.release(collect);
            if (host)
            {
                blobs.release(p.hidden);
                p.hidden = -1;
            }
            blobs.release(proj);
            blobs.release(src);
            parts.push_back(p);
            first += p.rows;
        }
    }
    for (int i = 0; i < layers; i++)
    {
        Upload upload = { weights, staging };
        upload.modality();
        if (i < 2 || i >= 28)
            upload.modality();
        upload.submit();
        largest = std::max(largest, upload.largest_read);
        int k = blobs.matrix(512, seq.rows), v = blobs.matrix(512, seq.rows);

        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Segment& p = parts[p_index];

            int x = -1;
            if (host)
            {
                x = blobs.matrix(4096, p.rows);
                staging.release(staging.matrix(4096, p.rows));
            }
            plan_projection(blobs, p, resident);
            if (host)
                blobs.release(x);
        }

        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Segment& p = parts[p_index];

            int x = -1, upstage = -1;
            if (host)
            {
                x = blobs.matrix(4096, p.rows);
                upstage = staging.matrix(4096, p.rows);
            }
            if (!resident)
                plan_projection(blobs, p, true);
            int att = blobs.matrix(2048, p.rows);
            int branch = blobs.matrix(2048, p.rows);
            blobs.release(att);
            int residual = blobs.matrix(4096, p.rows);
            blobs.release(branch);
            int norm = blobs.matrix(2048, p.rows);
            int up = blobs.matrix(10920, p.rows);
            blobs.release(norm);
            int act = blobs.matrix(5460, p.rows);
            blobs.release(up);
            int down = blobs.matrix(2048, p.rows);
            blobs.release(act);
            int next = blobs.matrix(4096, p.rows);
            blobs.release(residual);
            blobs.release(down);
            if (host)
            {
                int get = blobs.mappable() ? -1 : staging.matrix(4096, p.rows);
                staging.release(upstage);
                if (get >= 0)
                    staging.release(get);
            }
            blobs.release(p.query);
            blobs.release(p.gate);
            if (host)
                blobs.release(next);
            blobs.release(host ? x : p.hidden);
            p.hidden = host ? -1 : next;
        }

        blobs.release(v);
        blobs.release(k);
    }
    {
        Upload upload = { weights, staging };
        upload.add(4096, 1);
        upload.add(4096, 48);
        upload.submit();

        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Segment& p = parts[p_index];

            if (p.text)
                continue;
            int x = -1, upstage = -1;
            if (host)
            {
                x = blobs.matrix(4096, p.rows);
                upstage = staging.matrix(4096, p.rows);
            }
            int norm = blobs.matrix(4096, p.rows), y = blobs.matrix(48, p.rows);
            if (!blobs.mappable())
                staging.release(staging.matrix(48, p.rows));
            if (host)
                staging.release(upstage);
            blobs.release(y);
            blobs.release(norm);
            if (host)
                blobs.release(x);
        }
    }
    const uint64_t binding = gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    if (!blobs.valid() || !weights.valid() || !staging.valid()
        || std::max(blobs.largest(), weights.largest()) > binding)
        return -1;
    const uint64_t lat = uint64_t(seq.video_rows) * 48 * 4;
    const uint64_t context = uint64_t(seq.rows - seq.video_rows) * 5120 * 4;
    const uint64_t layout = seq.order.capacity() * sizeof(int) + seq.blocks.capacity() * sizeof(RowRange)
        + seq.range_offsets.capacity() * sizeof(int) + seq.visible.capacity() * sizeof(RowRange);
    plan.vram = blobs.reserved() + weights.reserved() + (staging.device_local() ? staging.reserved() : 0);
    plan.ram = std::max(7 * lat, 4 * lat + largest) + context + layout + (host ? uint64_t(seq.rows) * 4096 * 4 : 0)
        + (!staging.device_local() || gpu->info.type() == 1 ? staging.reserved() : 0)
        + (gpu->info.type() == 1 ? blobs.reserved() + weights.reserved() : 0);
    return 0;
}

int choose_refiner(
    const ncnn::VulkanDevice* gpu, const RefinerSequence& seq, uint64_t ram, uint64_t vram, RefinerPlacement& plan)
{
    if (!ram)
        ram = std::numeric_limits<uint64_t>::max();
    const RefinerPlacement::Mode modes[]
        = { RefinerPlacement::Resident, RefinerPlacement::RecomputeQuery, RefinerPlacement::HostResidual };
    const int chunks[] = { 2048, 512, 128 };
    for (int m = 0; m < 3; m++)
        for (int c = 0; c < 3; c++)
        {
            RefinerPlacement p;
            p.mode = modes[m];
            p.chunk_rows = chunks[c];
            if (!estimate_refiner(gpu, seq, p) && p.ram <= ram && p.vram <= vram)
            {
                plan = p;
                return 0;
            }
        }
    return -100;
}
}
