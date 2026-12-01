// SPDX-License-Identifier: Apache-2.0
#include "preview_projection.h"
#include "preview_layer.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace magi2
{
namespace
{
#include "preview_pack.comp.h"
#include "preview_unpack.comp.h"
ncnn::Pipeline* compile(const char* source, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(source, opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> p(new ncnn::Pipeline(gpu));
    p->set_local_size_xyz(64, 1, 1);
    if (p->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return p.release();
}
ncnn::VkMat grid(int width, int rows)
{
    ncnn::VkMat shape;
    shape.dims = 2;
    shape.w = width;
    shape.h = rows;
    shape.c = 1;
    return shape;
}
}
int PreviewProjection::load(const std::string& dir, const ncnn::VulkanDevice* device, const ncnn::Option& opt)
{
    gpu_ = device;
    options_ = opt;
    if (linear_.create(gpu_, opt, false))
        return -1;
    pack_.reset(compile(preview_pack, gpu_, opt));
    unpack_.reset(compile(preview_unpack, gpu_, opt));
    if (!pack_ || !unpack_)
        return -1;
    WeightFile file;
    ncnn::VkCompute cmd(gpu_);
    if (file.open(dir + "/transformer-core.ncnn.bin", "input"))
        return -1;
    ncnn::Mat freq;
    if (file.read("rope.bands", 16, 0, 1, freq))
        return -1;
    memcpy(bands.data(), freq.data, 16 * sizeof(float));
    const char* names[] = { "video", "audio", "text" };
    const int channels[] = { 48, 64, 5120 };
    for (int i = 0; i < 3; i++)
    {
        std::string layer = std::string(names[i]) + "_embedder.";
        if (file.upload(layer + "weight", channels[i], 0, 12288, weights_[i], cmd, opt)
            || file.upload(layer + "bias", 12288, 0, 1, bias_[i], cmd, opt))
            return -1;
    }
    if (file.open(dir + "/transformer-core.ncnn.bin", "output"))
        return -1;
    for (int i = 0; i < 2; i++)
        if (file.upload(
                std::string("final_linear_") + names[i] + ".weight", 12288, 0, channels[i], final_weight_[i], cmd, opt)
            || file.upload(std::string("final_norm_") + names[i] + ".weight", 12288, 0, 1, final_norm_[i], cmd, opt))
            return -1;
    return cmd.submit_and_wait();
}

int PreviewProjection::upload_layout(const PreviewSequence& seq, PreviewLayout& l) const
{
    l.modality_rows = seq.rows;
    l.conditional_rows = seq.conditional_rows;
    ncnn::Mat perm(int(seq.permutation.size()));
    if (perm.empty() || seq.rope.empty())
        return -1;
    memcpy(perm.data, seq.permutation.data(), seq.permutation.size() * sizeof(int));
    ncnn::VkCompute cmd(gpu_);
    cmd.record_clone(perm, l.permutation, options_);
    cmd.record_clone(seq.rope, l.rope, options_);
    return cmd.submit_and_wait();
}

int PreviewProjection::project_inputs(const PreviewSequence& seq, const std::vector<float>& video,
    const std::vector<float>& audio, const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure, const ncnn::Mat& image,
    int timestep, ncnn::VkMat& x, int batch_rows) const
{
    if (seq.tokens.empty() || batch_rows < 1 || batch_rows > 65535)
        return -1;
    x.create(6144, int(seq.tokens.size()), 4u, options_.blob_vkallocator);
    if (x.empty())
        return -100;
    ncnn::Mat time(128);
    if (time.empty())
        return -100;
    float* times = time;
    for (int j = 0; j < 32; j++)
    {
        float freq = std::exp(-std::log(10000.f) * j / 32.f);
        float phase = (float(timestep) / 1000.f * 1000.f) * freq;
        times[j] = 1.f;
        times[j + 32] = 0.f;
        times[64 + j] = std::cos(phase);
        times[96 + j] = std::sin(phase);
    }
    ncnn::VkMat device_time;
    ncnn::VkCompute up(gpu_);
    up.record_clone(time, device_time, options_);
    if (up.submit_and_wait())
        return -1;
    int base = 0;
    for (int g = 0; g < 3; g++)
    {
        ncnn::Mat features;
        if (seq.gather(g, video, audio, text, figure, image, features))
            return -1;
        for (int begin = 0; begin < features.h; begin += batch_rows)
        {
            int rows = std::min(batch_rows, features.h - begin);
            ncnn::Mat timed(rows);
            if (timed.empty())
                return -100;
            for (int r = 0; r < rows; r++)
                ((int*)timed.data)[r] = seq.tokens[seq.permutation[base + begin + r]].source <= PreviewSequence::Audio;
            ncnn::VkCompute cmd(gpu_);
            ncnn::VkMat f, flags, y;
            cmd.record_clone(features.row_range(begin, rows), f, options_);
            cmd.record_clone(timed, flags, options_);
            if (linear_.record(cmd, f, weights_[g], y))
                return -1;
            std::vector<ncnn::vk_constant_type> p(2);
            p[0].i = base + begin;
            p[1].i = rows;
            {
                std::vector<ncnn::VkMat> bindings(5);
                bindings[0] = y;
                bindings[1] = bias_[g];
                bindings[2] = flags;
                bindings[3] = device_time;
                bindings[4] = x;
                cmd.record_pipeline(pack_.get(), bindings, p, grid(6144, rows));
            }
            if (cmd.submit_and_wait())
                return -1;
        }
        base += features.h;
    }
    return 0;
}

int PreviewProjection::project_outputs(
    const PreviewSequence& seq, const ncnn::VkMat& x, Velocities& pred, int batch_rows) const
{
    if (x.h != int(seq.tokens.size()) || x.w != 6144 || batch_rows < 1 || batch_rows > 65535)
        return -1;
    for (int b = 0; b < 2; b++)
    {
        pred.video[b].resize(size_t(seq.video_rows) * 48);
        pred.audio[b].resize(size_t(seq.audio_rows) * 64);
    }
    int base = 0;
    for (int g = 0; g < 2; g++)
    {
        for (int first = 0; first < seq.rows[g]; first += batch_rows)
        {
            int n = std::min(batch_rows, seq.rows[g] - first);
            ncnn::VkCompute cmd(gpu_);
            ncnn::VkMat normalized(12288, n, 4u, options_.blob_vkallocator), v;
            if (normalized.empty())
                return -100;
            std::vector<ncnn::vk_constant_type> p(2);
            p[0].i = base + first;
            p[1].i = n;
            {
                std::vector<ncnn::VkMat> bindings(3);
                bindings[0] = x;
                bindings[1] = final_norm_[g];
                bindings[2] = normalized;
                cmd.record_pipeline(unpack_.get(), bindings, p, grid(64, n));
            }
            if (linear_.record(cmd, normalized, final_weight_[g], v))
                return -1;
            ncnn::Mat y;
            cmd.record_clone(v, y, options_);
            if (cmd.submit_and_wait())
                return -1;
            for (int r = 0; r < n; r++)
            {
                const PreviewSequence::Token& t = seq.tokens[seq.permutation[base + first + r]];
                const float* data = y.row(r);
                if (t.source == PreviewSequence::Video)
                    for (int c = 0; c < 48; c++)
                        pred.video[t.branch][size_t(c) * seq.video_rows + t.index] = data[c];
                if (t.source == PreviewSequence::Audio)
                    memcpy(pred.audio[t.branch].data() + size_t(t.index) * 64, data, 64 * sizeof(float));
            }
        }
        base += seq.rows[g];
    }
    return 0;
}
}
