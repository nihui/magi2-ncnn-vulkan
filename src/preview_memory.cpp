// SPDX-License-Identifier: Apache-2.0
#include "preview_memory.h"
#include "expert_bank.h"
#include "magi2_config.h"

#include <algorithm>
#include <limits>
#include <set>
#include <utility>

namespace magi2
{
static int plan_projection(
    MemoryPool& pool, const Array<int, 3>& groups, int rows, int tile_rows, int in, int out, bool shared)
{
    int y = pool.matrix(out, rows);
    if (shared)
        return y;

    for (size_t n_index = 0; n_index < groups.size(); ++n_index)
    {
        int n = groups[n_index];
        for (int begin = 0; begin < n;)
        {
            int count = tile_rows ? std::min(tile_rows, n - begin) : n;
            int x = pool.matrix(in, count), tmp = pool.matrix(out, count);
            pool.release(tmp);
            pool.release(x);
            begin += count;
        }
    }

    return y;
}

static int plan_mlp(
    MemoryPool& pool, const Array<int, 3>& groups, int rows, int tile_rows, int half_hidden, bool shared)
{
    if (!tile_rows)
    {
        int up = plan_projection(pool, groups, rows, tile_rows, 1536, half_hidden * 2, shared);
        int act = pool.matrix(half_hidden, rows);
        int y = plan_projection(pool, groups, rows, tile_rows, half_hidden, 1536, shared);
        pool.release(act);
        pool.release(up);
        return y;
    }
    int output = pool.matrix(1536, rows);
    for (int g = 0; g < (shared ? 1 : 3); g++)
    {
        int n = shared ? rows : groups[g];
        for (int first = 0; first < n; first += tile_rows)
        {
            int batch = std::min(n - first, tile_rows);
            int x = pool.matrix(1536, batch), act = pool.matrix(half_hidden, batch);
            int wide = pool.matrix(2 * half_hidden, batch), y = pool.matrix(1536, batch);
            pool.release(y);
            pool.release(act);
            pool.release(wide);
            pool.release(x);
        }
    }
    return output;
}

int plan_layer_activations(MemoryPool& pool, const Array<int, 3>& groups, bool moe, bool compact, int batch_rows)
{
    const int rows = groups[0] + groups[1] + groups[2];
    if (rows <= 0 || batch_rows <= 0)
        return -1;
    const int tile_rows = compact ? batch_rows : 0;
    const int ca = pool.matrix(24, rows), pre = pool.matrix(1536, rows), norm = pool.matrix(1536, rows);
    int gate = plan_projection(pool, groups, rows, tile_rows, 1536, 12, moe),
        prj = plan_projection(pool, groups, rows, tile_rows, 1536, 4608, moe);
    if (compact)
    {
        pool.release(norm);
        pool.release(pre);
    }
    int q = pool.matrix(1536, rows), k = pool.matrix(1536, rows), v = pool.matrix(1536, rows),
        att = pool.matrix(1536, rows);
    if (compact)
    {
        pool.release(v);
        pool.release(k);
        pool.release(q);
        pool.release(prj);
    }
    int gated = pool.matrix(1536, rows);
    int branch = plan_projection(pool, groups, rows, tile_rows, 1536, 1536, moe), res = pool.matrix(6144, rows);
    if (compact)
    {
        pool.release(branch);
        pool.release(gated);
        pool.release(att);
        pool.release(gate);
        pool.release(ca);
    }
    else
    {
        pool.release(branch);
        pool.release(gated);
        pool.release(att);
        pool.release(v);
        pool.release(k);
        pool.release(q);
        pool.release(gate);
        pool.release(prj);
        pool.release(norm);
        pool.release(pre);
        pool.release(ca);
    }
    int cm = pool.matrix(24, rows), mpre = pool.matrix(1536, rows), mn = pool.matrix(1536, rows), out;
    if (moe)
    {
        int combined = pool.matrix(3072, rows), split = pool.matrix(1536, rows), tokens = pool.matrix(3072, rows),
            ids = pool.matrix(72, rows), prob = pool.matrix(72, rows);
        if (compact)
        {
            pool.release(prob);
            pool.release(ids);
            pool.release(tokens);
            pool.release(split);
            pool.release(mpre);
        }
        int packed = pool.matrix(1536, rows), merged = pool.matrix(1536, rows);
        if (compact)
        {
            pool.release(packed);
            pool.release(combined);
        }
        int shared = plan_mlp(pool, groups, rows, tile_rows, 640, true),
            specific = plan_mlp(pool, groups, rows, tile_rows, 640, false);
        int both = pool.matrix(1536, rows);
        out = pool.matrix(1536, rows);
        if (compact)
        {
            pool.release(both);
            pool.release(specific);
            pool.release(shared);
            pool.release(merged);
        }
        else
        {
            pool.release(both);
            pool.release(specific);
            pool.release(shared);
            pool.release(merged);
            pool.release(packed);
            pool.release(combined);
            pool.release(prob);
            pool.release(ids);
            pool.release(tokens);
            pool.release(split);
        }
    }
    else
        out = plan_mlp(pool, groups, rows, tile_rows, 4096, false);
    const int next = pool.matrix(6144, rows);
    if (compact && moe)
    {
        pool.release(out);
        pool.release(mn);
        pool.release(cm);
        pool.release(res);
    }
    else
    {
        pool.release(out);
        pool.release(mn);
        pool.release(mpre);
        pool.release(cm);
        pool.release(res);
    }
    return next;
}

namespace
{
void free_ids(MemoryPool& pool, std::vector<int>& ids)
{
    for (size_t i = 0; i < ids.size(); i++)
        pool.release(ids[i]);
    ids.clear();
}

struct WeightPlan
{
    MemoryPool& device;
    MemoryPool& staging;
    std::vector<int> data, transfers;
    uint64_t largest_read;
    void add(int w, int h, int count = 1)
    {
        for (int i = 0; i < count; i++)
        {
            data.push_back(device.matrix(w, h));
            transfers.push_back(staging.matrix(w, h));
        }
        largest_read = std::max(largest_read, uint64_t(w) * h * 4);
    }
    void adapters()
    {
        {
            int n_values[] = { 48, 64, 5120 };
            for (size_t n_index = 0; n_index < sizeof(n_values) / sizeof(n_values[0]); ++n_index)
            {
                int n = n_values[n_index];

                add(n, 12288);
                add(12288, 1);
            }
        }
        {
            int n_values[] = { 48, 64 };
            for (size_t n_index = 0; n_index < sizeof(n_values) / sizeof(n_values[0]); ++n_index)
            {
                int n = n_values[n_index];

                add(12288, n);
                add(12288, 1);
            }
        }
        free_ids(staging, transfers);
    }
    void head(int group)
    {
        std::vector<int> copies;
        for (int kind = 0; kind < 3; kind++)
            for (int first = 0; first < 256; first += group)
            {
                const int n = std::min(group, 256 - first);
                uint64_t bytes = uint64_t(n) * 256 * 1280 * 2;
                data.push_back(device.allocate(bytes));
                if (!device.mappable())
                    copies.push_back(staging.allocate(bytes));
                largest_read = std::max(largest_read, bytes);
            }
        free_ids(staging, copies);
    }
    void layer(bool moe, int slots, int group)
    {
        int g = moe ? 1 : 3;
        add(12288 * g, 1);
        add(24, 12288, 2);
        add(27, 1, 2);
        add(3072 * g, 1);
        add(128 * g, 1, 2);
        add(24, 1);
        add(1536, 9216, g);
        add(1536, 24, g);
        add(1536, 3072, g);
        add(9216, 1);
        if (moe)
        {
            add(1536, 3072, 2);
            add(1536, 2560);
            add(640, 3072);
            add(1536, 2560, 3);
            add(640, 3072, 3);
            add(256, 12 * 256);
            add(256, 12);
            if (slots == 12)
                for (int h = 0; h < 12; h++)
                    head(group);
        }
        else
        {
            add(1536, 16384, 3);
            add(4096, 3072, 3);
        }
        free_ids(staging, transfers);
    }
};

struct Pass
{
    Pass()
        : rows()
        , total(0)
        , state(-1)
    {
    }
    Array<int, 3> rows;
    int total, state;
};
int encode_io(MemoryPool& pool, MemoryPool& stage, const Pass& p, int batch, uint64_t& host)
{
    int state = pool.matrix(6144, p.total);
    const int time = pool.matrix(128, 1);
    int tmp = stage.matrix(128, 1);
    stage.release(tmp);
    const int width[] = { 48, 64, 5120 };
    for (int g = 0; g < 3; g++)
    {
        host = std::max(host, uint64_t(width[g]) * p.rows[g] * 4 + uint64_t(batch) * 4);
        for (int i = 0; i < p.rows[g]; i += batch)
        {
            int n = std::min(batch, p.rows[g] - i);
            int f = pool.matrix(width[g], n), flags = pool.matrix(n, 1), y = pool.matrix(12288, n);
            int sf = stage.matrix(width[g], n), st = stage.matrix(n, 1);
            stage.release(sf);
            stage.release(st);
            pool.release(y);
            pool.release(flags);
            pool.release(f);
        }
    }
    pool.release(time);
    return state;
}
void decode_io(MemoryPool& pool, MemoryPool& stage, const Pass& p, int batch)
{
    for (int g = 0; g < 2; g++)
        for (int first = 0; first < p.rows[g]; first += batch)
        {
            const int n = std::min(batch, p.rows[g] - first), w = g ? 64 : 48;
            int x = pool.matrix(12288, n), y = pool.matrix(w, n);
            if (!pool.mappable())
            {
                int s = stage.matrix(w, n);
                stage.release(s);
            }
            pool.release(y);
            pool.release(x);
        }
}
}
struct PreviewPools
{
    PreviewPools(const ncnn::VulkanDevice* gpu, uint64_t activation_block)
        : blob(gpu, false, false, activation_block)
        , weights(gpu)
        , staging(gpu, true)
        , slot_weights(gpu)
        , slot_stage(gpu, true)
    {
    }
    MemoryPool blob, weights, staging, slot_weights, slot_stage;

    void update_peak(
        PreviewPlacement& plan, uint64_t common_host, uint64_t lat, uint64_t host_tmp, bool unified, bool routed) const
    {
        const uint64_t staged = staging.reserved();
        uint64_t local = weights.reserved() + blob.reserved() + (staging.device_local() ? staged : 0);
        uint64_t transfer = staging.device_local() ? 0 : staged;
        if (routed && plan.streamed_heads < 12 && plan.resident_layers < 36)
        {
            local += slot_weights.reserved() * plan.streamed_heads;
            if (slot_stage.device_local())
                local += slot_stage.reserved() * plan.streamed_heads;
            else
                transfer += slot_stage.reserved() * plan.streamed_heads;
        }
        plan.vram = std::max(plan.vram, local);
        plan.ram = std::max(
            plan.ram, common_host + std::max(4 * lat + host_tmp, 7 * lat) + transfer + (unified ? local : 0));
    }
};

int estimate_preview(const ncnn::VulkanDevice* gpu, const PreviewShape& s, PreviewPlacement& plan)
{
    if (!gpu || s.video < 1 || s.audio < 1 || s.positive < 1 || s.negative < 1 || s.reference < 0 || s.steps < 1
        || s.steps > 1000 || plan.core_batch_rows < 1 || plan.core_batch_rows > 1024 || plan.resident_layers < 0
        || plan.resident_layers > 36
        || (plan.streamed_heads != 12 && plan.streamed_heads != 1 && plan.streamed_heads != 2))
        return -1;
    if (uint64_t(2) * (uint64_t(s.video) + s.audio + s.reference + 1) + s.positive + s.negative
        > std::numeric_limits<int>::max())
        return -1;
    Pass passes[2];
    const int count = plan.split_cfg ? 2 : 1;
    int largest = 0, total = 0;
    for (int b = 0; b < count; b++)
    {
        Pass& p = passes[b];
        int branches = 3 - count;
        int text = count == 1 ? s.positive + s.negative : (b ? s.negative : s.positive);
        p.rows[0] = branches * (s.video + s.reference);
        p.rows[1] = branches * s.audio;
        p.rows[2] = text + branches * int(s.reference != 0);
        p.total = p.rows[0] + p.rows[1] + p.rows[2];
        total += p.total;
        largest = std::max(largest, p.total);
    }
    const int group = std::min(128, ExpertBank::max_group_size(gpu)), batch = std::min(plan.core_batch_rows, largest);
    if (group < 1)
        return -1;
    plan.activation_block = plan.use_state_blocks ? uint64_t(largest) * 6144 * 4 : 0;
    if (plan.activation_block > SIZE_MAX)
        return -1;
    PreviewPools pools(gpu, plan.activation_block);
    WeightPlan adapter = { pools.blob, pools.staging };
    adapter.adapters();
    uint64_t host_tmp = adapter.largest_read;
    for (int i = 0; i < plan.resident_layers; i++)
    {
        WeightPlan layer = { pools.weights, pools.staging };
        layer.layer(true, 12, group);
        host_tmp = std::max(host_tmp, layer.largest_read);
    }
    for (int b = 0; b < count; b++)
    {
        int n = passes[b].total;
        pools.blob.matrix(n, 1);
        pools.blob.matrix(96, n);
        int perm = pools.staging.matrix(n, 1), rope = pools.staging.matrix(96, n);
        pools.staging.release(perm);
        pools.staging.release(rope);
    }
    pools.blob.matrix(4 * (group + 1), 1);
    pools.blob.matrix(6 * batch, 1);
    pools.blob.matrix(640, batch * 6);
    pools.blob.matrix(256, batch * 6);
    if (plan.streamed_heads < 12 && plan.resident_layers < 36)
    {
        WeightPlan lane = { pools.slot_weights, pools.slot_stage };
        lane.head(group);
        host_tmp = std::max(host_tmp, uint64_t(plan.streamed_heads) * lane.largest_read);
    }
    plan.ram = plan.vram = 0;
    const uint64_t lat = (uint64_t(s.video) * 48 + uint64_t(s.audio) * 64) * 4;
    const uint64_t feature_bytes
        = uint64_t(s.positive + s.negative + (s.reference != 0)) * 5120 * 4 + uint64_t(s.reference) * 48 * 4;
    const uint64_t layouts = uint64_t(total) * (sizeof(int) * 4 + 96 * 4);
    const uint64_t common_host = feature_bytes + layouts;
    std::set<Array<uint64_t, 3> > seen;
    for (int step = 0; step < s.steps; step++)
    {
        for (int b = 0; b < count; b++)
            passes[b].state = encode_io(pools.blob, pools.staging, passes[b], kProjectionBatchRows, host_tmp);
        for (int layer = 0; layer < 40; layer++)
        {
            bool moe = layer >= 2 && layer < 38, loaded = moe && layer < 2 + plan.resident_layers;
            WeightPlan weight = { pools.weights, pools.staging };
            if (!loaded)
            {
                weight.layer(moe, plan.streamed_heads, group);
                host_tmp = std::max(host_tmp, weight.largest_read);
            }
            for (int b = 0; b < count; b++)
            {
                int n = plan_layer_activations(pools.blob, passes[b].rows, moe, plan.split_cfg, batch);
                pools.blob.release(passes[b].state);
                passes[b].state = n;
            }
            pools.update_peak(plan, common_host, lat, host_tmp, gpu->info.type() == 1, moe && !loaded);
            free_ids(pools.weights, weight.data);
        }
        for (int b = 0; b < count; b++)
            decode_io(pools.blob, pools.staging, passes[b], kProjectionBatchRows);
        for (int b = count - 1; b >= 0; b--)
            pools.blob.release(passes[b].state);
        pools.update_peak(plan, common_host, lat, host_tmp, gpu->info.type() == 1, false);
        Array<uint64_t, 3> state = { { pools.blob.state(), pools.weights.state(), pools.staging.state() } };
        if (!seen.insert(state).second)
            break;
    }
    const uint64_t max_binding = gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    return pools.blob.valid() && pools.weights.valid() && pools.staging.valid() && pools.slot_weights.valid()
            && pools.slot_stage.valid() && pools.blob.largest() <= max_binding && pools.weights.largest() <= max_binding
            && pools.slot_weights.largest() <= max_binding
        ? 0
        : -1;
}

static std::pair<bool, std::pair<uint64_t, uint64_t> > required_memory(uint64_t ram, const PreviewPlacement& p)
{
    return p.ram <= ram ? std::make_pair(false, std::make_pair(p.vram, p.ram))
                        : std::make_pair(true, std::make_pair(p.ram, p.vram));
}

int choose_preview(
    const ncnn::VulkanDevice* device, const PreviewShape& s, uint64_t ram, uint64_t vram, PreviewPlacement& chosen)
{
    chosen = PreviewPlacement();
    if (!device || !vram)
        return -1;
    if (!ram)
        ram = std::numeric_limits<uint64_t>::max();
    // When no placement fits, report the lowest VRAM compatible with the host budget.
    const int head_counts[] = { 12, 2, 1 };
    const int batch_sizes[] = { 1024, 512, 256, 128 };
    for (int branch = 0; branch < 2; branch++)
        for (int hi = 0; hi < 3; hi++)
            for (int bi = 0; bi < 4; bi++)
            {
                const int heads = head_counts[hi], batch = batch_sizes[bi];
                const bool split = branch != 0;
                for (int pool = 0; pool < 1 + int(split); pool++)
                {
                    PreviewPlacement p;
                    p.streamed_heads = heads;
                    p.split_cfg = split;
                    p.core_batch_rows = batch;
                    // A full hidden-state-sized slab can also serve smaller layer intermediates across both branches.
                    p.use_state_blocks = pool != 0;
                    if (estimate_preview(device, s, p))
                        continue;
                    if (!chosen.vram || required_memory(ram, p) < required_memory(ram, chosen))
                        chosen = p;
                    if (p.vram > vram || p.ram > ram)
                        continue;
                    chosen = p;
                    int low = 1, high = 36;
                    while (low <= high)
                    {
                        int mid = low + (high - low) / 2;
                        p.resident_layers = mid;
                        if (!estimate_preview(device, s, p) && p.vram <= vram && p.ram <= ram)
                        {
                            chosen = p;
                            low = mid + 1;
                        }
                        else
                            high = mid - 1;
                    }
                    return 0;
                }
            }
    return -100;
}
}
