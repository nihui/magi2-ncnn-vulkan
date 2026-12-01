// SPDX-License-Identifier: Apache-2.0
#include "generation_memory.h"
#include "audio_vae.h"
#include "image_encoder.h"
#include "magi2_config.h"
#include "text_memory.h"
#include "video_io.h"
#include "video_vae.h"
#include <algorithm>
#include <cstdio>
#include <inttypes.h>
#include <limits>

namespace magi2
{
namespace
{
uint64_t mib(uint64_t n)
{
    return (n >> 20) + bool(n % 1048576);
}
int too_large(const char* stage, uint64_t ram, uint64_t vram)
{
    fprintf(stderr, "%s requires %" PRIu64 " MiB RAM and %" PRIu64 " MiB VRAM with this placement\n", stage, mib(ram),
        mib(vram));
    return -100;
}
struct MemoryBudget
{
    uint64_t ram, vram;
    uint64_t peak_ram, peak_vram;
    int check(const char* stage, uint64_t host, uint64_t device)
    {
        peak_ram = std::max(peak_ram, host);
        peak_vram = std::max(peak_vram, device);
        return host > ram || device > vram ? too_large(stage, host, device) : 0;
    }
};

}
int plan_generation_memory(const RuntimeConfig& config, const GenerateRequest& p, const ncnn::VulkanDevice* gpu,
    const Array<int, 2>& tokens, int iw, int ih, GenerationMemory& plan)
{
    const bool refine = p.width == 1920;
    const int w = (refine ? kRefinerInputWidth : p.width) / kSpatialScale,
              h = (refine ? kRefinerInputHeight : p.height) / kSpatialScale;
    const int dw = refine ? kRefinerLatentWidth : w, dh = refine ? kRefinerLatentHeight : h,
              frames = refine ? 2 * kPreviewLatentFrames - 1 : kPreviewLatentFrames;
    const uint64_t ram = config.ram_budget ? config.ram_budget : std::numeric_limits<uint64_t>::max();
    const uint64_t available = available_device_memory(gpu);
    const uint64_t vram = config.vram_budget ? std::min(config.vram_budget, available) : available;
    if (config.ram_budget)
        fprintf(stderr, "RAM budget = %" PRIu64 " MiB, VRAM budget = %" PRIu64 " MiB\n", mib(ram), mib(vram));
    plan.device_limit = vram;
    uint64_t host = 0, device = 0;
    MemoryBudget budget = { ram, vram, 0, 0 };
    if (iw
        && (estimate_first_frame_memory(config.model_dir, gpu, iw, ih, host, device)
            || budget.check("First frame encoder", host, device)))
        return -100;
    const int reference = (iw / kSpatialScale) * (ih / kSpatialScale);
    TextMemory text;
    if (estimate_text_memory(gpu, tokens, 62, text)
        || budget.check("Text encoder", text.ram + uint64_t(reference) * kVideoLatentChannels * 4, text.vram))
        return -100;

    PreviewShape shape = { w * h * kPreviewLatentFrames, kAudioLatentRows, tokens[0], tokens[1], reference, p.steps };
    if (choose_preview(gpu, shape, ram, vram, plan.preview))
    {
        if (plan.preview.vram)
            return too_large("Preview", plan.preview.ram, plan.preview.vram);
        fprintf(stderr, "Preview exceeds the Vulkan storage buffer limit\n");
        return -100;
    }
    budget.check("Preview", plan.preview.ram, plan.preview.vram);
    const uint64_t audio_bytes = kAudioLatentRows * kAudioLatentChannels * 4,
                   video_bytes = uint64_t(dw) * dh * frames * kVideoLatentChannels * 4;
    if (refine)
    {
        for (int i = 0; i < 2; i++)
        {
            const uint64_t other = audio_bytes + uint64_t(tokens[1 - i]) * 5120 * 4;
            RefinerSequence seq;
            if (seq.build(frames, dh, dw, tokens[i]))
                return -1;
            RefinerPlacement& placement = plan.refiner[i];
            if (ram <= other || choose_refiner(gpu, seq, ram - other, vram, placement))
            {
                placement.mode = RefinerPlacement::HostResidual;
                placement.chunk_rows = 128;
                if (!estimate_refiner(gpu, seq, placement))
                    return too_large("Refiner (host residual)", placement.ram + other, placement.vram);
                fprintf(stderr, "Refiner exceeds the Vulkan storage buffer limit\n");
                return -100;
            }
            budget.check("Refiner", other + placement.ram, placement.vram);
        }
    }
    if (estimate_audio_decoder_memory(config.model_dir, gpu, kAudioLatentRows, host, device)
        || budget.check("Audio decoder", host + video_bytes, device))
        return -100;

    uint64_t media_setup = 0, media_frames = 0;
    if (media_memory(p.width, p.height, video_output_format(p.output), media_setup, media_frames)
        || budget.check("Media encoder", media_setup + video_bytes, 0))
        return -100;
    if (ram <= media_frames)
        return too_large("Media encoder", media_frames, 0);
    plan.video_ram = config.ram_budget ? ram - media_frames : 0;
    const int video_plan = VideoVAE::plan(config.model_dir, gpu, dw, dh, frames, plan.video_ram, vram, host, device);
    if (video_plan)
    {
        if (video_plan == -100 && host && device)
            return too_large(
                "Video decoder (one latent pixel per tile plus convolution context)", host + media_frames, device);
        fprintf(stderr, "Video VAE could not plan its convolution graph within this device's storage buffer limit\n");
        return -100;
    }
    budget.check("Video decoder", host + media_frames, device);
    fprintf(stderr, "estimated peak RAM = %" PRIu64 " MiB, VRAM = %" PRIu64 " MiB\n", mib(budget.peak_ram),
        mib(budget.peak_vram));
    return 0;
}
}
