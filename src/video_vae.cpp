// SPDX-License-Identifier: Apache-2.0
#include "video_vae.h"
#include "math_utils.h"
#include "video_layers.h"

#include "file_path.h"
#include <algorithm>
#include <climits>
#include <command.h>
#include <cstring>
#include <fstream>
#include <gpu.h>
#include <layer.h>
#include <limits>
#include <map>
#include <stdint.h>
#include <utility>
#include <vector>

namespace magi2
{
namespace
{
struct Tile
{
    int x, y, w, h;
};

const int halo = 16;

Tile support(const Tile& tile, int w, int h)
{
    // Propagating the decoder's 3x3 convolutions through its four 2x
    // expansions gives a spatial dependency within 16 latent pixels.
    const int x = std::max(0, tile.x - halo);
    const int y = std::max(0, tile.y - halo);
    Tile result = { x, y, std::min(w, tile.x + tile.w + halo) - x, std::min(h, tile.y + tile.h + halo) - y };
    return result;
}

typedef std::pair<std::pair<int, int>, std::pair<int, bool> > TileKey;
typedef std::pair<std::pair<uint64_t, int>, std::pair<int, int> > TileGrid;
struct TilePlan
{
    const VideoMemory& memory;
    const ncnn::VulkanDevice* gpu;
    uint64_t ram, vram, frame_bytes;
    int w, h;
    std::map<TileKey, TileMemory> sizes;
    uint64_t peak_ram, peak_vram;

    bool fits(const Tile& tile, int frames, bool first, int count, bool record = true)
    {
        const Tile area = support(tile, w, h);
        // A padded convolution binding already exceeds the limit at this size.
        const int depth = 4 * frames - 3 * int(first);
        const uint64_t padded = (uint64_t(8) * area.w + 2) * (uint64_t(8) * area.h + 2) * (depth + 2) * 128 * 2;
        const uint64_t limit = gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange;
        if (padded > limit)
            return false;
        const TileKey key(std::make_pair(area.w, area.h), std::make_pair(frames, first));
        std::map<TileKey, TileMemory>::iterator cached = sizes.find(key);
        if (cached == sizes.end())
        {
            TileMemory m;
            if (memory.estimate(gpu, area.w, area.h, frames, first, m))
                return false;
            cached = sizes.insert(std::make_pair(key, m)).first;
        }
        const TileMemory& m = cached->second;
        uint64_t input = (uint64_t(area.w) * area.h * frames * 4 + 15) / 16 * 16 * 48;
        uint64_t rgb = uint64_t(area.w) * area.h * 256 * depth * 12;
        uint64_t assembled = frame_bytes * ((tile.w == w && tile.h == h) ? 1 : count);
        const bool unified = gpu->info.type() == 1;
        const uint64_t device = m.activations + (m.staging_local ? m.staging : 0);
        const uint64_t host
            = input + rgb + assembled + (unified || !m.staging_local ? m.staging : 0) + (unified ? m.activations : 0);
        if (m.largest > limit || device > vram || host > ram)
            return false;
        if (record)
        {
            peak_vram = std::max(peak_vram, device);
            peak_ram = std::max(peak_ram, host);
        }
        return true;
    }
};

int split_tile(TilePlan& plan, Tile tile, int frames, bool first, int count, std::vector<Tile>& tiles)
{
    if (plan.fits(tile, frames, first, count))
    {
        tiles.push_back(tile);
        return 0;
    }
    if (tile.w == 1 && tile.h == 1)
        return -100;
    Tile next = tile;
    if (tile.w >= tile.h)
    {
        tile.w /= 2;
        next.x += tile.w;
        next.w -= tile.w;
    }
    else
    {
        tile.h /= 2;
        next.y += tile.h;
        next.h -= tile.h;
    }
    if (split_tile(plan, tile, frames, first, count, tiles))
        return -100;
    return split_tile(plan, next, frames, first, count, tiles);
}

int grid_edge(int i, int n, int length)
{
    if (i == 0)
        return 0;
    if (i == n)
        return length;
    return halo + int((int64_t(i) * (length - 2 * halo) + n / 2) / n);
}

int plan_tiles(TilePlan& plan, int frames, bool first, int count, std::vector<Tile>& tiles)
{
    const uint64_t previous_ram = plan.peak_ram, previous_vram = plan.peak_vram;
    const int w = plan.w, h = plan.h;
    const Tile full = { 0, 0, w, h };
    if (split_tile(plan, full, frames, first, count, tiles))
        return -100;
    if (tiles.size() == 1)
        return 0;
    uint64_t work = 0;

    for (size_t t_index = 0; t_index < tiles.size(); ++t_index)
    {
        const Tile& t = tiles[t_index];

        const Tile area = support(t, w, h);
        work += uint64_t(area.w) * area.h;
    }

    // Interior tiles read two halos. Edge tiles can emit more pixels for the same input size.
    std::vector<TileGrid> grids;
    for (int nx = 1; nx <= std::max(1, w - 2 * halo); nx++)
    {
        const uint64_t span = w + uint64_t(2 * halo) * (nx - 1);
        if (span * h >= work)
            break;
        for (int ny = 1; ny <= std::max(1, h - 2 * halo); ny++)
        {
            const uint64_t area = span * (h + uint64_t(2 * halo) * (ny - 1));
            if (area >= work)
                break;
            grids.push_back(TileGrid(std::make_pair(area, nx * ny), std::make_pair(nx, ny)));
        }
    }
    std::sort(grids.begin(), grids.end());

    for (size_t grid_index = 0; grid_index < grids.size(); ++grid_index)
    {
        TileGrid const& grid = grids[grid_index];

        const int nx = grid.second.first, ny = grid.second.second;
        std::vector<Tile> candidate;
        for (int iy = 0; iy < ny; iy++)
        {
            const int y = grid_edge(iy, ny, h), bottom = grid_edge(iy + 1, ny, h);
            for (int ix = 0; ix < nx; ix++)
            {
                const int x = grid_edge(ix, nx, w), right = grid_edge(ix + 1, nx, w);
                const Tile t = { x, y, right - x, bottom - y };
                if (!plan.fits(t, frames, first, count, false))
                    break;
                candidate.push_back(t);
            }
            if (candidate.size() != size_t(iy + 1) * nx)
                break;
        }
        if (candidate.size() != size_t(nx) * ny)
            continue;
        tiles.swap(candidate);
        plan.peak_ram = previous_ram;
        plan.peak_vram = previous_vram;

        for (size_t t_index = 0; t_index < tiles.size(); ++t_index)
        {
            const Tile& t = tiles[t_index];
            plan.fits(t, frames, first, count);
        }

        break;
    }

    return 0;
}

struct VideoChunk
{
    int begin, end, depth, left, count;
    bool first;
    std::vector<Tile> tiles;
};

int plan_chunks(const VideoMemory& memory, const ncnn::VulkanDevice* gpu, uint64_t weight_bytes, int w, int h,
    int frames, uint64_t ram, uint64_t vram, std::vector<VideoChunk>& chunks, uint64_t& ram_used, uint64_t& vram_used,
    bool measure_unit_tiles = false)
{
    if (!gpu || !weight_bytes || w <= 0 || h <= 0 || w > 8192 || h > 8192 || frames <= 0 || frames > INT_MAX / 4 - 7)
        return -1;
    const uint64_t latent_bytes = (uint64_t(w) * h * frames * 4 + 15) / 16 * 16 * 48;
    const uint64_t host = latent_bytes + (gpu->info.type() == 1 ? weight_bytes : 0);
    if ((ram && ram <= host) || vram <= weight_bytes)
        return -100;
    TilePlan plan = { memory, gpu, ram ? ram - host : std::numeric_limits<uint64_t>::max(), vram - weight_bytes,
        uint64_t(w) * h * 16 * 16 * 12, w, h, std::map<TileKey, TileMemory>(), 0, 0 };
    const int padded = (frames + 6) / 7 * 7;
    int emitted = 0;
    for (int base = 0; base < padded; base += 7)
    {
        VideoChunk c = { };
        c.first = base == 0;
        c.begin = c.first ? 0 : base - 1;
        c.end = std::min(padded, base + 8);
        c.depth = 4 * (c.end - c.begin) - (c.first ? 3 : 0);
        c.left = c.first ? 0 : 4;
        c.count = std::min(c.depth - c.left - (base + 7 < padded ? 4 : 0), 4 * (frames - 1) + 1 - emitted);
        if (measure_unit_tiles)
        {
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    const Tile pixel = { x, y, 1, 1 };
                    if (!plan.fits(pixel, c.end - c.begin, c.first, c.count))
                        return -100;
                }
        }
        else if (plan_tiles(plan, c.end - c.begin, c.first, c.count, c.tiles))
            return -100;
        emitted += c.count;
        chunks.push_back(c);
    }
    ram_used = plan.peak_ram + host;
    vram_used = plan.peak_vram + weight_bytes;
    return emitted == 4 * (frames - 1) + 1 ? 0 : -1;
}

float round_bfloat(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
}
int VideoVAE::plan(const std::string& model_dir, const ncnn::VulkanDevice* gpu, int w, int h, int frames,
    uint64_t ram_budget, uint64_t vram_budget, uint64_t& ram, uint64_t& vram)
{
    VideoMemory graph;
    uint64_t weights = 0;
    if (graph.load(model_dir + "/vae/decoder.ncnn.param") || graph.weights(gpu, weights))
        return -1;
    std::vector<VideoChunk> chunks;
    ram = vram = 0;
    const int ret = plan_chunks(graph, gpu, weights, w, h, frames, ram_budget, vram_budget, chunks, ram, vram);
    if (ret == -100)
    {
        chunks.clear();
        plan_chunks(
            graph, gpu, weights, w, h, frames, 0, std::numeric_limits<uint64_t>::max(), chunks, ram, vram, true);
    }
    return ret;
}

int VideoVAE::load(const std::string& model_dir, int gpu)
{
    const std::string dir = model_dir + "/vae/";
    std::ifstream file(native_path(dir + "decoder.ncnn.bin").c_str(), std::ios::binary);
    char tag[8];
    if (!file)
        return -1;
    file.seekg(-std::streamoff(sizeof(scales) + sizeof(tag)), std::ios::end);
    if (!file.read(tag, sizeof(tag)) || memcmp(tag, "MAGI2SCL", sizeof(tag)))
    {
        file.close();
        file.clear();
        file.open(native_path(dir + "decoder-scale.bin").c_str(), std::ios::binary);
    }
    if (!file.read(reinterpret_cast<char*>(scales.data()), sizeof(scales))
        || file.peek() != std::ifstream::traits_type::eof())
        return -1;
    for (int i = 0; i < 48; i++)
        if (!finite_value(scales[i]) || !finite_value(scales[48 + i]) || scales[48 + i] <= 0.f)
            return -1;
    decoder.opt.use_local_pool_allocator = false;
    decoder.opt.use_vulkan_compute = true;
    // Large video volumes exceed the Winograd transform buffer range.
    decoder.opt.use_winograd_convolution = false;
    if (gpu < 0 || gpu >= ncnn::get_gpu_count())
        return -1;
    decoder.set_vulkan_device(gpu);
    ncnn::VulkanDevice* const dev = ncnn::get_gpu_device(gpu);
    decoder.opt.use_fp16_storage = decoder.opt.use_fp16_packed = decoder.opt.use_fp16_arithmetic = false;
    decoder.opt.use_bf16_storage = dev->info.support_bf16_storage();
    decoder.opt.use_bf16_packed = dev->info.support_bf16_packed();
    if ((!decoder.opt.use_bf16_storage && !decoder.opt.use_bf16_packed) || memory.load(dir + "decoder.ncnn.param")
        || memory.weights(dev, weight_bytes))
        return -1;
    if (register_video_layers(decoder) || decoder.load_param((dir + "decoder.ncnn.param").c_str())
        || decoder.load_model((dir + "decoder.ncnn.bin").c_str()))
        return -1;
    return 0;
}

int VideoVAE::decode(const ncnn::Mat& z, VideoFrameSink& frame, uint64_t ram_budget, uint64_t vram_budget) const
{
    if (z.dims != 4 || z.c != 48 || z.elemsize != 4u || z.elempack != 1 || z.d <= 0)
        return -1;
    if (!weight_bytes || z.w <= 0 || z.h <= 0 || z.w > 8192 || z.h > 8192 || z.d > INT_MAX / 4)
        return -1;
    const int width = z.w * 16, height = z.h * 16;
    const size_t plane = size_t(z.w) * z.h;
    const ncnn::VulkanDevice* const gpu = decoder.vulkan_device();
    const uint64_t available = available_device_memory(gpu) + weight_bytes;
    uint64_t host = 0, device = 0;
    std::vector<VideoChunk> chunks;
    if (plan_chunks(memory, gpu, weight_bytes, z.w, z.h, z.d, ram_budget,
            vram_budget ? std::min(available, vram_budget) : available, chunks, host, device))
        return -100;
    int emitted = 0;

    for (size_t chunk_index = 0; chunk_index < chunks.size(); ++chunk_index)
    {
        const VideoChunk& chunk = chunks[chunk_index];

        const std::vector<Tile>& tiles = chunk.tiles;
        const int begin = chunk.begin, end = chunk.end, depth = chunk.depth, left = chunk.left, count = chunk.count;
        const bool first = chunk.first;
        std::vector<ncnn::Mat> assembled;
        if (tiles.size() > 1)
        {
            assembled.resize(count);

            for (size_t picture_index = 0; picture_index < assembled.size(); ++picture_index)
            {
                ncnn::Mat& picture = assembled[picture_index];

                picture.create(width, height, 3);
                if (picture.empty())
                    return -100;
            }
        }

        for (size_t tile_index = 0; tile_index < tiles.size(); ++tile_index)
        {
            const Tile& tile = tiles[tile_index];

            const Tile area = support(tile, z.w, z.h);
            ncnn::Mat input(area.w, area.h, end - begin, 48);
            ncnn::Mat marker(first ? 1 : 2);
            if (input.empty() || marker.empty())
                return -100;
            marker.fill(0.f);
            for (int c = 0; c < 48; c++)
            {
                const float* src = z.channel(c);
                float* dst = input.channel(c);
                for (int t = begin; t < end; t++)
                {
                    const float* img = src + size_t(std::min(t, z.d - 1)) * plane;
                    for (int y = area.y; y < area.y + area.h; y++)
                    {
                        const float* row = img + size_t(y) * z.w + area.x;
                        for (int x = 0; x < area.w; x++)
                            *dst++ = round_bfloat(round_bfloat(row[x]) / scales[c + 48] + scales[c]);
                    }
                }
            }
            ncnn::VkBlobAllocator blobs(gpu);
            ncnn::VkStagingAllocator staging(gpu);
            ncnn::Extractor ex = decoder.create_extractor();
            ex.set_blob_vkallocator(&blobs);
            ex.set_workspace_vkallocator(&blobs);
            ex.set_staging_vkallocator(&staging);
            ncnn::Mat rgb;
            if (ex.input("latent", input) || ex.input("first_chunk", marker))
                return -1;
            // Submit each 3D convolution separately to bound GPU command duration.
            ncnn::VkCompute cmd(gpu);

            for (size_t layer_index = 0; layer_index < decoder.layers().size(); ++layer_index)
            {
                const ncnn::Layer* layer = decoder.layers()[layer_index];

                if (layer->type != "Convolution3D")
                    continue;
                ncnn::VkMat sum;
                if (ex.extract(layer->tops[0], sum, cmd) || cmd.submit_and_wait())
                    return -1;
                if (cmd.reset())
                    return -1;
            }

            if (ex.extract("rgb", rgb))
                return -1;
            if (rgb.dims != 4 || rgb.c != 3 || rgb.w != area.w * 16 || rgb.h != area.h * 16 || rgb.d != depth
                || rgb.elemsize != 4u)
                return -1;
            for (int t = 0; t < count; t++)
            {
                ncnn::Mat picture = assembled.empty() ? ncnn::Mat(width, height, 3) : assembled[t];
                if (picture.empty())
                    return -100;
                for (int c = 0; c < 3; c++)
                {
                    const float* src = (const float*)rgb.channel(c) + size_t(t + left) * rgb.h * rgb.w;
                    for (int y = 0; y < tile.h * 16; y++)
                    {
                        const float* row = src + size_t((tile.y - area.y) * 16 + y) * rgb.w + (tile.x - area.x) * 16;
                        float* output = picture.channel(c).row(tile.y * 16 + y);
                        memcpy(output + tile.x * 16, row, size_t(tile.w) * 16 * sizeof(float));
                    }
                }
                if (assembled.empty())
                {
                    int ret = frame.write(picture);
                    if (ret)
                        return ret;
                }
            }
        }

        for (size_t picture_index = 0; picture_index < assembled.size(); ++picture_index)
        {
            const ncnn::Mat& picture = assembled[picture_index];

            int ret = frame.write(picture);
            if (ret)
                return ret;
        }

        emitted += count;
    }

    return emitted == 4 * (z.d - 1) + 1 ? 0 : -1;
}
}
