// SPDX-License-Identifier: Apache-2.0
#include "spatial_memory.h"
#include <algorithm>

#include "shared_ptr.h"

namespace magi2
{
namespace
{
struct Shape
{
    Shape(int x = 0, int y = 0, int z = 0, int p = 1)
        : w(x)
        , h(y)
        , c(z)
        , pack(p)
    {
    }
    int w, h, c, pack;
    uint64_t bytes() const
    {
        return (uint64_t(w) * h * pack * 4 + 15) / 16 * 16 * (c / pack);
    }
};
struct Buffer
{
    Buffer(MemoryPool& pool, int id)
        : pool(pool)
        , id(id)
    {
    }
    ~Buffer()
    {
        pool.release(id);
    }
    MemoryPool& pool;
    int id;
};
struct Value
{
    Shape shape;
    SharedPtr<Buffer> storage;
};
Value allocate_value(MemoryPool& pool, Shape s)
{
    Value result = { s, SharedPtr<Buffer>(new Buffer(pool, pool.allocate(s.bytes()))) };
    return result;
}

}
struct SpatialMemory::Replay
{
    const SpatialMemory& graph;
    std::vector<Value>& values;
    std::vector<bool>& done;
    MemoryPool& pool;
    MemoryPool& stage;
    int w, h, channels;
    bool visit(int i)
    {
        if (done[i])
            return true;
        const Op& op = graph.ops[i];
        const int dest = op.top[0];
        if (op.kind == Input)
        {
            if (dest != graph.latent)
                return false;
            stage.allocate(Shape(w, h, channels, 1).bytes());
            values[dest] = allocate_value(pool, Shape(w, h, channels, 4));
        }
        else
        {
            std::vector<Value> inputs;

            for (size_t b_index = 0; b_index < op.bottom.size(); ++b_index)
            {
                int b = op.bottom[b_index];

                if (!visit(graph.producer[b]) || !values[b].storage)
                    return false;
                inputs.push_back(values[b]);
                values[b].storage.reset();
            }

            Value& a = inputs[0];
            Shape s = a.shape;
            if (op.kind == Split)
            {

                for (size_t id_index = 0; id_index < op.top.size(); ++id_index)
                {
                    int id = op.top[id_index];
                    values[id] = a;
                }
            }
            else if (op.kind == Swish || op.kind == Scale || op.kind == Snake || op.kind == Normalize)
            {
                if (a.storage.use_count() > 1)
                    a = allocate_value(pool, s);
                if (op.kind == Normalize)
                {
                    if (op.args[0] || !op.args[4])
                        return false;
                    int c = (s.c / s.pack + 3) / 4;
                    Value workspace = allocate_value(pool, Shape(s.w * s.h, 1, c * s.pack, s.pack));
                    while (c > 1)
                    {
                        c = (c + 3) / 4;
                        workspace = allocate_value(pool, Shape(s.w * s.h, 1, c * s.pack, s.pack));
                    }
                    Value coeff = allocate_value(pool, Shape(s.w * s.h, 1, s.pack, s.pack));
                }
                values[dest] = a;
            }
            else if (op.kind == Attention)
            {
                if (s.c != 1920)
                    return false;
                s.c = 640;
                values[dest] = allocate_value(pool, s);
            }
            else if (op.kind == Add)
            {
                const Shape other = inputs[1].shape;
                if (s.w != other.w || s.h != other.h || s.c != other.c)
                    return false;
                values[dest] = allocate_value(pool, s);
            }
            else if (op.kind == Conv2 || op.kind == Depthwise || op.kind == Deconv)
            {
                const int k = op.args[1], kh = op.param(11, k), dx = op.param(2, 1), dy = op.param(12, dx);
                const int sx = op.param(3, 1), sy = op.param(13, sx), pl = op.param(4, 0), pt = op.param(14, pl);
                const int pr = op.param(15, pl), pb = op.param(16, pt), n = op.args[0];
                if (k <= 0 || kh <= 0 || sx <= 0 || sy <= 0 || n <= 0 || dx <= 0 || dy <= 0
                    || std::min(std::min(std::min(pl, pr), pt), pb) < 0)
                    return false;
                int kw = dx * (k - 1) + 1, ky = dy * (kh - 1) + 1;
                if (op.kind == Deconv)
                {
                    const int ow = (s.w - 1) * sx + kw + op.args[18], oh = (s.h - 1) * sy + ky + op.args[19];
                    Shape bordered(ow, oh, n, n % 4 ? 1 : 4);
                    Value temp;
                    if (s.c >= 8 && k * kh * n >= 8)
                        temp = allocate_value(pool, Shape(s.w * s.h, 1, k * kh * n, bordered.pack));
                    Value padded = allocate_value(pool, bordered);
                    temp.storage.reset();
                    bordered.w -= pl + pr;
                    bordered.h -= pt + pb;
                    if (bordered.w < 1 || bordered.h < 1)
                        return false;
                    values[dest] = (pl || pr || pt || pb) ? allocate_value(pool, bordered) : padded;
                }
                else
                {
                    Shape in(s.w + pl + pr, s.h + pt + pb, s.c, s.pack);
                    Value padded;
                    if (pl || pr || pt || pb)
                        padded = allocate_value(pool, in);
                    Shape out((in.w - kw) / sx + 1, (in.h - ky) / sy + 1, n, n % 4 ? 1 : 4);
                    if (out.w < 1 || out.h < 1)
                        return false;
                    values[dest] = allocate_value(pool, out);
                    if (op.kind == Depthwise && (s.c != op.args[7] || n != op.args[7]))
                    {
                        int g = op.args[7];
                        if (g < 1 || s.c % g || n % g)
                            return false;
                        Value unp, unq;
                        if ((s.c / g) % 4 && s.pack == 4)
                        {
                            in.pack = 1;
                            unp = allocate_value(pool, in);
                        }
                        if ((n / g) % 4 && out.pack == 4)
                        {
                            out.pack = 1;
                            unq = allocate_value(pool, out);
                        }
                    }
                }
            }
            else
                return false;
        }
        done[i] = true;
        return pool.valid();
    }
};

int SpatialMemory::estimate(const ncnn::VulkanDevice* gpu, int w, int h, int channels, TileMemory& m,
    uint64_t& weight_bytes, UploadMemory* upload) const
{
    if (!gpu || output < 0 || marker >= 0 || w <= 0 || h <= 0 || channels <= 0 || channels % 4)
        return -1;
    MemoryPool pool(gpu), stage(gpu, true), weights(gpu, false, true);
    std::vector<Value> values(producer.size());
    std::vector<bool> done(ops.size());
    // Net uploads weights per layer and commits once a batch exceeds 256 MiB.
    // Model loading can overlap unpacked coefficients, repacked coefficients and the transfer.
    MemoryPool transfers(gpu, true);
    uint64_t pending = 0, batch = 0;
    if (upload)
        *upload = UploadMemory();
    for (size_t op_index = 0; op_index < ops.size(); ++op_index)
    {
        const Op& op = ops[op_index];

        uint64_t sizes[2];
        int count = 0;
        uint64_t packed = 0;
        uint64_t unpacked = 0;
        if (op.kind == Conv2 || op.kind == Depthwise || op.kind == Deconv)
        {
            const int n = op.args[0], k = op.args[1] * op.param(11, op.args[1]);
            if (n <= 0 || k <= 0 || op.args[6] <= 0)
                return -1;
            uint64_t elements = op.args[6];
            unpacked = (elements + (op.args[5] ? n : 0)) * 4;
            if (op.kind == Conv2 && n % 4)
                elements = elements / n * ((n + 3) / 4 * 4);
            sizes[count++] = elements;
            if (op.args[5])
                sizes[count++] = n;
        }
        else if (op.kind == Snake)
            sizes[count++] = 2 * op.args[0];
        else if (op.kind == Normalize)
            sizes[count++] = op.args[3];
        else if (op.kind == Scale)
        {
            sizes[count++] = op.args[0];
            if (op.args[1])
                sizes[count++] = op.args[0];
        }
        for (int i = 0; i < count; i++)
        {
            const uint64_t bytes = (sizes[i] * 4 + 15) / 16 * 16;
            weights.allocate(bytes);
            if (upload)
            {
                packed += bytes;
                if (!weights.mappable())
                    batch += transfers.allocation_size(bytes);
                pending += bytes;
            }
        }
        if (upload && packed)
        {
            const bool shared = gpu->info.type() == 1;
            upload->ram = std::max(upload->ram,
                unpacked + packed + (shared || !transfers.device_local() ? batch : 0)
                    + (shared ? weights.reserved() : 0));
            upload->vram = std::max(upload->vram, weights.reserved() + (transfers.device_local() ? batch : 0));
            if (pending > (uint64_t(256) << 20))
            {
                batch = 0;
                pending = 0;
            }
        }
    }

    Replay replay = { *this, values, done, pool, stage, w, h, channels };
    if (!replay.visit(producer[output]))
        return -1;
    Shape out = values[output].shape;
    if (!pool.mappable() || !pool.cached())
        stage.allocate(out.bytes());
    if (!pool.valid() || !stage.valid() || !weights.valid())
        return -1;
    weight_bytes = weights.reserved();
    m.activations = pool.reserved();
    m.staging = stage.reserved();
    m.live = pool.peak_live();
    m.largest = pool.largest();
    m.staging_local = stage.device_local();
    return 0;
}

int SpatialMemory::working_set(const ncnn::VulkanDevice* gpu, int w, int h, int channels, uint64_t host_inputs,
    uint64_t host_outputs, uint64_t& ram, uint64_t& vram) const
{
    TileMemory m;
    UploadMemory load;
    uint64_t weights = 0;
    if (estimate(gpu, w, h, channels, m, weights, &load)
        || m.largest > gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange)
        return -1;
    const bool shared = gpu->info.type() == 1;
    const uint64_t device = weights + m.activations;
    ram = host_inputs
        + std::max(load.ram, host_outputs + (shared || !m.staging_local ? m.staging : 0) + (shared ? device : 0));
    vram = std::max(load.vram, device + (m.staging_local ? m.staging : 0));
    return 0;
}
}
