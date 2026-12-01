// SPDX-License-Identifier: Apache-2.0
#include "refiner.h"
#include "attention.h"
#include "linear.h"
#include "preview_ops.h"
#include "refiner_core.h"
#include "refiner_memory.h"
#include "refiner_ops.h"
#include "refiner_sequence.h"
#include "scheduler.h"
#include "weights.h"

#include "timer.h"
#include <algorithm>
#include <allocator.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace magi2
{
namespace
{
struct Part
{
    int first, rows, modality;
    ncnn::VkMat hidden, rope, tiles, query, gate;
    ncnn::Mat host_hidden;
};

int upload(WeightFile& file, const char* name, int in, int out, int bytes, int group, ncnn::VkMat& result,
    ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    const WeightInfo* info = file.find(name);
    if (!info || bytes != info->element_bytes || (in > 1 && (info->dimensions != 2 || info->shape[1] != in))
        || info->length < size_t(group + 1) * in * out * bytes)
        return -1;
    if (in == 1)
        return file.upload(name, out, group, 1, result, cmd, opt);
    return file.upload(name, in * bytes / 4, out * group, out, result, cmd, opt);
}

struct ModalityWeights
{
    ncnn::VkMat pre, qkv, gate, qnorm, knorm, out, mlp_norm, up, down;
    int load(WeightFile& f, int group, ncnn::VkCompute& cmd, const ncnn::Option& opt)
    {
        return upload(f, "attention.pre_norm.weight", 1, 4096, 4, group, pre, cmd, opt)
                || upload(f, "attention.linear_qkv.weight", 4096, 6144, 2, group, qkv, cmd, opt)
                || upload(f, "attention.linear_g.weight", 4096, 32, 2, group, gate, cmd, opt)
                || upload(f, "attention.q_norm.weight", 1, 128, 4, group, qnorm, cmd, opt)
                || upload(f, "attention.k_norm.weight", 1, 128, 4, group, knorm, cmd, opt)
                || upload(f, "attention.linear_proj.weight", 4096, 4096, 2, group, out, cmd, opt)
                || upload(f, "mlp.pre_norm.weight", 1, 4096, 4, group, mlp_norm, cmd, opt)
                || upload(f, "mlp.up_gate_proj.weight", 4096, 21840, 2, group, up, cmd, opt)
                || upload(f, "mlp.down_proj.weight", 10920, 4096, 2, group, down, cmd, opt)
            ? -1
            : 0;
    }
};

struct Runtime
{
    explicit Runtime(const ncnn::VulkanDevice* device, RefinerPlacement placement = RefinerPlacement())
        : gpu(device)
        , placement(placement)
        , blobs(device)
        , weights(device)
        , staging(device)
    {
        opt.use_vulkan_compute = true;
        opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
        opt.use_bf16_storage = opt.use_bf16_packed = false;
        opt.blob_vkallocator = opt.workspace_vkallocator = &blobs;
        opt.staging_vkallocator = &staging;
        upload_opt = opt;
        upload_opt.blob_vkallocator = upload_opt.workspace_vkallocator = &weights;
    }
    const ncnn::VulkanDevice* gpu;
    RefinerPlacement placement;
    ncnn::VkBlobAllocator blobs, weights;
    ncnn::VkStagingAllocator staging;
    ncnn::Option opt, upload_opt;
    Linear bf, fp;
    Attention attention;
    PreviewOps point;
    RefinerOps ops;
    RefinerCore core;
    ncnn::VkMat ranges;
    RefinerSequence seq;
    std::vector<Part> parts;

    int initialize(
        const std::string& directory, const std::vector<float>& latent, int t, int h, int w, const ncnn::Mat& text)
    {
        if (text.dims != 2 || text.w != 5120 || text.elemsize != 4u || text.elempack != 1 || seq.build(t, h, w, text.h)
            || latent.size() != size_t(seq.video_rows) * 48)
            return -1;
        if (uint64_t(seq.rows) * 512 * 4 > gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange)
            return -100;
        if (bf.create(gpu, opt, true) || fp.create(gpu, opt, false) || attention.create(gpu, opt, true)
            || point.create(gpu, opt) || ops.create(gpu, opt))
            return -1;
        if (core.load(directory, gpu, opt, bf, attention, ops, point))
            return -1;
        WeightFile input;
        if (input.open(directory + "/refiner-core.ncnn.bin", "input"))
            return -1;
        ncnn::VkMat projection[2], bias[2];
        ncnn::Mat bands;
        {
            ncnn::VkCompute cmd(gpu);
            if (input.read("rope.bands", 16, 0, 1, bands)
                || upload(input, "video_embedder.weight", 48, 4096, 4, 0, projection[0], cmd, upload_opt)
                || upload(input, "text_embedder.weight", 5120, 4096, 4, 0, projection[1], cmd, upload_opt)
                || upload(input, "video_embedder.bias", 1, 4096, 4, 0, bias[0], cmd, upload_opt)
                || upload(input, "text_embedder.bias", 1, 4096, 4, 0, bias[1], cmd, upload_opt))
                return -1;
            ncnn::Mat rr(2, int(seq.visible.size()));
            if (rr.empty())
                return -100;
            for (int i = 0; i < rr.h; i++)
            {
                int* p = rr.row<int>(i);
                p[0] = seq.visible[i].begin;
                p[1] = seq.visible[i].end;
            }
            cmd.record_clone(rr, ranges, opt);
            if (cmd.submit_and_wait())
                return -1;
        }
        size_t block = 0;
        for (int first = 0; first < seq.rows;)
        {
            Part part;
            part.first = first;
            part.modality = first >= seq.video_rows;
            part.rows = std::min(placement.chunk_rows, (part.modality ? seq.rows : seq.video_rows) - first);
            ncnn::Mat src(part.modality ? 5120 : 48, part.rows), rope(96, part.rows);
            if (src.empty() || rope.empty())
                return -100;
            for (int i = 0; i < part.rows; i++)
            {
                const int r = seq.order[first + i];
                float coords[3] = { text.h == 1 ? -1.f : 0.f, 0.f, 0.f };
                float* row = src.row(i);
                if (part.modality)
                    memcpy(row, text.row(r - seq.video_rows), 5120 * sizeof(float));
                else
                {
                    for (int c = 0; c < 48; c++)
                        row[c] = latent[size_t(c) * seq.video_rows + r];
                    coords[0] = float(r / (w * h));
                    coords[1] = (r / w) % h - (h - 1) * .5f;
                    coords[2] = r % w - (w - 1) * .5f;
                }
                float* table = rope.row(i);
                for (int d = 0; d < 3; d++)
                    for (int j = 0; j < 16; j++)
                    {
                        float v = coords[d] * ((const float*)bands)[j];
                        table[16 * d + j] = std::sin(v);
                        table[48 + 16 * d + j] = std::cos(v);
                    }
            }
            std::vector<Array<int, 4> > tiles;
            for (int i = first; i < first + part.rows;)
            {
                while (seq.blocks[block].end <= i)
                    block++;
                int n = std::min(std::min(16, seq.blocks[block].end - i), first + part.rows - i);
                Array<int, 4> tile = { { i - first, n, seq.range_offsets[block], seq.range_offsets[block + 1] } };
                tiles.push_back(tile);
                i += n;
            }
            ncnn::Mat tiles_cpu(4, int(tiles.size()));
            if (tiles_cpu.empty())
                return -100;
            memcpy(tiles_cpu.data, tiles.data(), tiles.size() * 4 * sizeof(int));
            ncnn::VkCompute cmd(gpu);
            ncnn::VkMat features, projected;
            cmd.record_clone(src, features, opt);
            cmd.record_clone(rope, part.rope, opt);
            cmd.record_clone(tiles_cpu, part.tiles, opt);
            if (fp.record(cmd, features, projection[part.modality], projected)
                || ops.mix(cmd, RefinerOps::InputBias, projected, bias[part.modality], part.hidden, &blobs))
                return -1;
            if (placement.mode == RefinerPlacement::HostResidual)
                cmd.record_clone(part.hidden, part.host_hidden, opt);
            if (cmd.submit_and_wait())
                return -1;
            if (placement.mode == RefinerPlacement::HostResidual)
                part.hidden.release();
            first += part.rows;
            parts.push_back(part);
        }
        return 0;
    }

    int project(Part& p, const ModalityWeights& weight, ncnn::VkCompute& cmd, const ncnn::VkMat& hidden,
        ncnn::VkMat& keys, ncnn::VkMat& values, RefinerOps::Projection mode)
    {
        ncnn::VkMat norm, projected;
        if (ops.normalize(cmd, hidden, weight.pre, false, norm, &blobs) || bf.record(cmd, norm, weight.qkv, projected)
            || (mode != RefinerOps::Keys && bf.record(cmd, norm, weight.gate, p.gate)))
            return -1;
        return ops.qkv(
            cmd, projected, weight.qnorm, weight.knorm, p.rope, p.first, p.query, keys, values, &blobs, mode);
    }

    int layer(const std::string& directory, int index)
    {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "layer-%02d", index);
        WeightFile f;
        if (f.open(directory + "/refiner-core.ncnn.bin", suffix))
            return -1;
        const bool mm = index < 2 || index >= 28;
        ModalityWeights group[2];
        {
            ncnn::VkCompute cmd(gpu);
            if (group[0].load(f, 0, cmd, upload_opt) || (mm && group[1].load(f, 2, cmd, upload_opt))
                || cmd.submit_and_wait())
                return -1;
        }
        ncnn::VkMat keys(512, seq.rows, 4u, &blobs), values(512, seq.rows, 4u, &blobs);
        if (keys.empty() || values.empty())
            return -100;
        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Part& p = parts[p_index];

            ncnn::VkCompute cmd(gpu);
            ncnn::VkMat hidden = p.hidden;
            if (placement.mode == RefinerPlacement::HostResidual)
                cmd.record_clone(p.host_hidden, hidden, opt);
            if (project(p, group[mm ? p.modality : 0], cmd, hidden, keys, values,
                    placement.mode == RefinerPlacement::Resident ? RefinerOps::All : RefinerOps::Keys)
                || cmd.submit_and_wait())
                return -1;
        }

        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Part& p = parts[p_index];

            const ModalityWeights& weight = group[mm ? p.modality : 0];
            ncnn::VkCompute cmd(gpu);
            ncnn::VkMat hidden = p.hidden;
            if (placement.mode == RefinerPlacement::HostResidual)
                cmd.record_clone(p.host_hidden, hidden, opt);
            if (placement.mode != RefinerPlacement::Resident
                && project(p, weight, cmd, hidden, keys, values, RefinerOps::Queries))
                return -1;
            ncnn::VkMat next;
            const RefinerInput inputs[]
                = { { "hidden", hidden }, { "query", p.query }, { "key", keys }, { "value", values },
                      { "gate", p.gate }, { "tiles", p.tiles }, { "ranges", ranges }, { "projection", weight.out },
                      { "norm", weight.mlp_norm }, { "up", weight.up }, { "down", weight.down } };
            if (core.record(cmd, index, inputs, next))
                return -1;
            if (placement.mode == RefinerPlacement::HostResidual)
                cmd.record_clone(next, p.host_hidden, opt);
            if (cmd.submit_and_wait())
                return -1;
            p.query.release();
            p.gate.release();
            if (placement.mode != RefinerPlacement::HostResidual)
                p.hidden = next;
        }

        return 0;
    }
    int decode(const std::string& directory, std::vector<float>& velocity)
    {
        WeightFile f;
        if (f.open(directory + "/refiner-core.ncnn.bin", "output"))
            return -1;
        ncnn::VkMat norm, linear;
        {
            ncnn::VkCompute cmd(gpu);
            if (upload(f, "final_norm_video.weight", 1, 4096, 4, 0, norm, cmd, upload_opt)
                || upload(f, "final_linear_video.weight", 4096, 48, 4, 0, linear, cmd, upload_opt)
                || cmd.submit_and_wait())
                return -1;
        }
        velocity.resize(size_t(seq.video_rows) * 48);

        for (size_t p_index = 0; p_index < parts.size(); ++p_index)
        {
            Part& p = parts[p_index];

            if (p.modality)
                continue;
            ncnn::VkCompute cmd(gpu);
            ncnn::VkMat normalized, output, hidden = p.hidden;
            if (placement.mode == RefinerPlacement::HostResidual)
                cmd.record_clone(p.host_hidden, hidden, opt);
            if (ops.normalize(cmd, hidden, norm, true, normalized, &blobs)
                || fp.record(cmd, normalized, linear, output))
                return -1;
            ncnn::Mat host;
            cmd.record_clone(output, host, opt);
            if (cmd.submit_and_wait())
                return -1;
            for (int i = 0; i < p.rows; i++)
            {
                int row = seq.order[p.first + i];
                for (int c = 0; c < 48; c++)
                    velocity[size_t(c) * seq.video_rows + row] = host.row(i)[c];
            }
        }

        return 0;
    }
};

int predict_refiner(const std::string& directory, const ncnn::VulkanDevice* gpu, const RefinerPlacement& placement,
    const std::vector<float>& latent, int frames, int h, int w, const ncnn::Mat& text, std::vector<float>& velocity)
{
    Runtime run(gpu, placement);
    if (run.initialize(directory, latent, frames, h, w, text))
        return -1;
    for (int i = 0; i < 30; i++)
        if (run.layer(directory, i))
        {
            fprintf(stderr, "Refiner layer %d failed\n", i);
            return -1;
        }
    return run.decode(directory, velocity);
}
}

int refine_video(const std::string& model_dir, const ncnn::VulkanDevice* gpu, std::vector<float>& video, int frames,
    int h, int w, const Array<ncnn::Mat, 2>& text, int target_h, int target_w, std::vector<float>& noise,
    const Array<RefinerPlacement, 2>& placements)
{
    const std::string directory = model_dir + "/refiner";
    WeightFile f;
    ncnn::Mat val;
    if (f.open(directory + "/refiner-core.ncnn.bin", "input") || f.read("signal", 1, 0, 1, val))
        return -1;
    const float signal = val[0];
    if (!(signal > 0.f && signal < 1.f))
        return -1;

    if (prepare_refiner_latent(video, frames, h, w, target_h, target_w, signal, noise))
        return -1;
    noise.swap(video);
    std::vector<float>().swap(noise);
    FlowUniPC scheduler;
    if (scheduler.init(5, 5.f))
        return -1;
    for (int step = 0; step < 5; step++)
    {
        const double start = monotonic_ms();
        std::vector<float> conditional, unconditional;
        if (predict_refiner(
                directory, gpu, placements[0], video, 2 * frames - 1, target_h, target_w, text[0], conditional)
            || predict_refiner(
                directory, gpu, placements[1], video, 2 * frames - 1, target_h, target_w, text[1], unconditional)
            || scheduler.advance(video, conditional, unconditional, 2.f))
            return -1;
        fprintf(stderr, "Refiner step %d/5 %.2f s\n", step + 1, ((monotonic_ms() - start) / 1000.));
    }
    return 0;
}
}
