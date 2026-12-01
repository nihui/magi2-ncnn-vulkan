// SPDX-License-Identifier: Apache-2.0
#include "video_memory.h"

#include "file_path.h"
#include "parse_number.h"
#include <algorithm>
#include <fstream>

#include "shared_ptr.h"
#include <map>
#include <sstream>

namespace magi2
{
namespace
{
struct Shape
{
    int w, h, d, c;
    bool rgb;
    uint64_t bytes() const
    {
        int pack = rgb ? 1 : 4;
        uint64_t plane = uint64_t(w) * h * d * (rgb ? 4 : 2) * pack;
        return (plane + 15) / 16 * 16 * (c / pack);
    }
};
struct Buffer
{
    Buffer(MemoryPool& p, int n)
        : pool(p)
        , id(n)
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
int VideoMemory::weights(const ncnn::VulkanDevice* gpu, uint64_t& bytes) const
{
    if (!gpu || output < 0)
        return -1;
    MemoryPool pool(gpu, false, true);

    for (size_t op_index = 0; op_index < ops.size(); ++op_index)
    {
        const Op& op = ops[op_index];

        if (op.kind != Conv)
            continue;
        // Every convolution in the released decoder has pack4 channels on both sides.
        int channels = op.args[0], coefficients = op.args[6];
        if (channels <= 0 || channels % 4 || coefficients <= 0 || coefficients % 4)
            return -1;
        pool.allocate((uint64_t(coefficients) * 2 + 15) / 16 * 16);
        if (op.args[5])
            pool.allocate((uint64_t(channels) * 2 + 15) / 16 * 16);
    }

    bytes = pool.reserved();
    return pool.valid() ? 0 : -1;
}

struct VideoMemory::Replay
{
    const VideoMemory& graph;
    std::vector<Value>& values;
    std::vector<bool>& done;
    MemoryPool& pool;
    MemoryPool& transfer;
    const ncnn::VulkanDevice* gpu;
    int width, height, depth;
    bool first;
    bool visit(int i)
    {
        if (done[i])
            return true;
        const Op& op = graph.ops[i];
        if (op.kind == Input)
        {
            int id = op.top[0];
            if (id == graph.latent)
            {
                Shape s = { width, height, depth, 48 };
                values[id] = allocate_value(pool, s);
                uint64_t plane = uint64_t(width) * height * depth * (gpu->info.type() == 0 ? 2 : 4);
                transfer.allocate((plane + 15) / 16 * 16 * 48);
            }
            else if (id == graph.marker)
            {
                Value marker_value = { { 1, 1, 1, 1, false }, SharedPtr<Buffer>(new Buffer(pool, pool.allocate(16))) };
                values[id] = marker_value;
                transfer.allocate(16);
            }
            else
                return false;
        }
        else
        {
            std::vector<Value> inputs;

            for (size_t j_index = 0; j_index < op.bottom.size(); ++j_index)
            {
                int j = op.bottom[j_index];

                if (!visit(graph.producer[j]) || !values[j].storage)
                    return false;
                inputs.push_back(values[j]);
                values[j].storage.reset();
            }

            Shape s = inputs[0].shape;
            if (op.kind == Split)
            {
                for (size_t j_index = 0; j_index < op.top.size(); ++j_index)
                {
                    int j = op.top[j_index];
                    values[j] = inputs[0];
                }
            }
            else
            {
                SharedPtr<Buffer> padding;
                if (op.kind == Conv)
                {
                    Shape padded = s;
                    padded.w += 2 * op.args[4];
                    padded.h += 2 * op.args[14];
                    padded.d += 2 * op.args[24];
                    if (padded.w != s.w || padded.h != s.h || padded.d != s.d)
                        padding = allocate_value(pool, padded).storage;
                    Shape conv_shape = { padded.w - op.args[1] + 1, padded.h - op.args[11] + 1,
                        padded.d - op.args[21] + 1, op.args[0], false };
                    s = conv_shape;
                }
                if (op.kind == Pad)
                    s.d += op.args[7] + op.args[8];
                if (op.kind == Rearrange)
                {
                    int mode = op.args[0];
                    if (mode == 0)
                    {
                        s.d = 2 * s.d - int(first);
                        s.c /= 2;
                    }
                    else
                    {
                        s.w *= 2;
                        s.h *= 2;
                        if (mode == 2)
                        {
                            s.c = 3;
                            s.rgb = true;
                        }
                    }
                }
                if (s.w < 1 || s.h < 1 || s.d < 1 || s.c < 1 || (!s.rgb && s.c % 4))
                    return false;
                values[op.top[0]] = allocate_value(pool, s);
            }
        }
        done[i] = true;
        return pool.valid() && transfer.valid();
    }
};

int VideoMemory::estimate(
    const ncnn::VulkanDevice* gpu, int width, int height, int depth, bool first, TileMemory& memory) const
{
    if (!gpu || output < 0 || width < 1 || height < 1 || depth < 1 || width > 8192 || height > 8192 || depth > 1024)
        return -1;
    MemoryPool pool(gpu), transfer(gpu, true);
    std::vector<Value> values(producer.size());
    std::vector<bool> done(ops.size());
    Replay replay = { *this, values, done, pool, transfer, gpu, width, height, depth, first };
    if (!replay.visit(producer[output]))
        return -1;
    const Shape& rgb = values[output].shape;
    if (!rgb.rgb || rgb.w != 16 * width || rgb.h != 16 * height || rgb.d != 4 * depth - 3 * int(first))
        return -1;
    if (!pool.mappable() || !pool.cached())
        transfer.allocate(rgb.bytes());
    memory.activations = pool.reserved();
    memory.staging = transfer.reserved();
    memory.live = pool.peak_live();
    memory.largest = pool.largest();
    memory.staging_local = transfer.device_local();
    return 0;
}
}
