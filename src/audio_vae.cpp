// SPDX-License-Identifier: Apache-2.0
#include "audio_vae.h"
#include "snake.h"
#include "spatial_memory.h"

#include <algorithm>
#include <limits>
#include <stdint.h>

namespace magi2
{
int estimate_audio_decoder_memory(
    const std::string& model_dir, const ncnn::VulkanDevice* gpu, int frames, uint64_t& ram, uint64_t& vram)
{
    if (frames <= 0 || frames > std::numeric_limits<int>::max() / 2048)
        return -1;
    SpatialMemory graph;
    if (graph.load(model_dir + "/audio_vae/decoder.ncnn.param", "latent", "pcm"))
        return -1;
    const int samples = frames * 2048, output = int(int64_t(samples) * 441 / 512);
    const uint64_t input_bytes = uint64_t(frames) * 64 * 4, wave_bytes = uint64_t(samples) * 2 * 4;
    if (graph.working_set(gpu, frames, 1, 64, input_bytes, input_bytes + wave_bytes, ram, vram))
        return -1;
    const uint64_t fft = resample_workspace(samples, output);
    if (!fft)
        return -1;
    // Weights remain resident until the second channel has been resampled.
    TileMemory m;
    uint64_t weights = 0;
    if (gpu->info.type() == 1 && graph.estimate(gpu, frames, 1, 64, m, weights))
        return -1;
    ram = std::max(ram, input_bytes + wave_bytes + uint64_t(output) * 2 * 4 + fft + weights);
    return 0;
}

int decode_audio(const std::string& model_dir, int gpu_index, const ncnn::Mat& latent, Array<ncnn::Mat, 2>& pcm)
{
    ncnn::Net net;
    net.opt.use_local_pool_allocator = false;
    net.opt.use_vulkan_compute = true;
    net.opt.use_fp16_arithmetic = net.opt.use_fp16_storage = net.opt.use_fp16_packed = false;
    net.opt.use_bf16_storage = net.opt.use_bf16_packed = false;
    net.set_vulkan_device(gpu_index);
    if (!register_snake_layer(net))
        return -1;
    const std::string prefix = model_dir + "/audio_vae/decoder.ncnn.";
    int ret = net.load_param((prefix + "param").c_str());
    if (!ret)
        ret = net.load_model((prefix + "bin").c_str());
    if (ret)
        return ret;

    if (latent.dims != 2 || latent.w != 64 || latent.h <= 0 || latent.elembits() != 32 || latent.elempack != 1
        || latent.h > std::numeric_limits<int>::max() / 2048)
        return -1;
    ncnn::Mat wave;
    {
        ncnn::Mat channels(latent.h, 1, latent.w);
        if (channels.empty())
            return -100;
        for (int c = 0; c < latent.w; c++)
        {
            float* dst = channels.channel(c);
            for (int t = 0; t < latent.h; t++)
                dst[t] = latent.row(t)[c];
        }
        ncnn::VkBlobAllocator blobs(net.vulkan_device());
        ncnn::VkStagingAllocator staging(net.vulkan_device());
        ncnn::Extractor ex = net.create_extractor();
        ex.set_blob_vkallocator(&blobs);
        ex.set_workspace_vkallocator(&blobs);
        ex.set_staging_vkallocator(&staging);
        int status = ex.input("latent", channels);
        if (status)
            return status;
        status = ex.extract("pcm", wave);
        if (status)
            return status;
    }
    if (wave.dims != 3 || wave.c != 2 || wave.h != 1 || wave.w != latent.h * 2048 || wave.elempack != 1
        || wave.elembits() != 32)
        return -1;
    const int count = (int)((int64_t)wave.w * 441 / 512);
    Array<ncnn::Mat, 2> out;
    for (int c = 0; c < 2; c++)
    {
        const ncnn::Mat channel(wave.w, wave.channel(c).data);
        const int status = resample_audio(channel, count, out[c]);
        if (status)
            return status;
    }
    pcm = out;
    return 0;
}
}
