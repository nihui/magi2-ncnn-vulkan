// SPDX-License-Identifier: Apache-2.0
#include "transformer.h"
#include "preview_memory.h"

#include "scheduler.h"
#include "timer.h"
#include <algorithm>
#include <climits>
#include <cstdio>

namespace magi2
{
int Transformer::load(const std::string& model_dir, const ncnn::VulkanDevice* device, const PreviewPlacement& plan)
{
    if (gpu_ || !device || plan.resident_layers < 0 || plan.resident_layers > 36
        || (plan.streamed_heads != 1 && plan.streamed_heads != 2 && plan.streamed_heads != 12)
        || plan.core_batch_rows < 1 || plan.core_batch_rows > 1024)
        return -1;
    gpu_ = device;
    core_batch_rows_ = plan.core_batch_rows;
    split_cfg_ = plan.split_cfg;
    const std::string directory = model_dir + "/transformer";
    const uint64_t activation_block = plan.activation_block;
    if (activation_block > SIZE_MAX)
        return -1;
    activations_.reset(
        activation_block ? new ncnn::VkBlobAllocator(gpu_, size_t(activation_block)) : new ncnn::VkBlobAllocator(gpu_));
    weights_.reset(new ncnn::VkBlobAllocator(gpu_));
    staging_.reset(new ncnn::VkStagingAllocator(gpu_));
    ncnn::Option options;
    options.use_vulkan_compute = true;
    options.use_fp16_packed = options.use_fp16_storage = options.use_fp16_arithmetic = false;
    options.use_bf16_packed = options.use_bf16_storage = false;
    options.blob_vkallocator = options.workspace_vkallocator = activations_.get();
    options.staging_vkallocator = staging_.get();
    ncnn::Option weight_options = options;
    weight_options.blob_vkallocator = weight_options.workspace_vkallocator = weights_.get();
    if (projection_.load(directory, gpu_, options))
        return -1;
    return core_.load(directory, gpu_, options, weight_options, plan.resident_layers, plan.streamed_heads);
}

int Transformer::generate(std::vector<float>& video, std::vector<float>& audio, int frames, int height, int width,
    const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure, const ncnn::Mat& image, int steps)
{
    if (!gpu_ || steps <= 0 || audio.size() % 64 || audio.size() / 64 > INT_MAX || image.empty() != figure.empty())
        return -1;
    const int passes = split_cfg_ ? 2 : 1;
    Array<PreviewSequence, 2> sequence;
    Array<PreviewLayout, 2> layout;
    int max_rows = 0;
    for (int b = 0; b < passes; b++)
    {
        if (sequence[b].build(frames, height, width, int(audio.size() / 64), text[0].h, text[1].h, image.h, image.w,
                projection_.bands.data(), b, split_cfg_ ? 1 : 2)
            || projection_.upload_layout(sequence[b], layout[b]))
            return -1;
        max_rows = std::max(max_rows, int(sequence[b].tokens.size()));
    }
    FlowUniPC video_scheduler, audio_scheduler;
    if (video_scheduler.init(steps, 7.f) || audio_scheduler.init(steps, 7.f))
        return -1;
    const int batch = std::min(max_rows, core_batch_rows_);
    const int group = std::min(128, ExpertBank::max_group_size(gpu_));
    ExpertWorkspace workspace;
    if (workspace.create(batch, group, activations_.get()))
        return -1;
    for (int step = 0; step < steps; step++)
    {
        double start = monotonic_ms();
        Array<ncnn::VkMat, 2> state;
        for (int b = 0; b < passes; b++)
            if (projection_.project_inputs(
                    sequence[b], video, audio, text, figure, image, video_scheduler.timestep(step), state[b]))
                return -1;
        if (core_.predict(state, layout, workspace, batch, split_cfg_))
            return -1;
        Velocities velocity;
        for (int b = 0; b < passes; b++)
            if (projection_.project_outputs(sequence[b], state[b], velocity))
                return -1;
        if (video_scheduler.advance(video, velocity.video[0], velocity.video[1], 5.f)
            || audio_scheduler.advance(audio, velocity.audio[0], velocity.audio[1], 7.f))
            return -1;
        double elapsed = ((monotonic_ms() - start) / 1000.);
        fprintf(stderr, "DiT step %d/%d %.2f s\n", step + 1, steps, elapsed);
    }
    return 0;
}
}
