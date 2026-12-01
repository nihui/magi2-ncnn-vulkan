// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "audio_vae.h"
#include "generation_memory.h"
#include "host_memory.h"
#include "image_encoder.h"
#include "image_io.h"
#include "magi2_config.h"
#include "math_utils.h"
#include "preview_memory.h"
#include "refiner.h"
#include "scheduler.h"
#include "text_encoder.h"
#include "transformer.h"
#include "video_io.h"
#include "video_vae.h"
#include <inttypes.h>

#include "file_path.h"
#include "random.h"
#include "timer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace magi2
{
namespace
{

double seconds(double start)
{
    return ((monotonic_ms() - start) / 1000.);
}
struct FrameWriter : VideoFrameSink
{
    FrameWriter(MediaWriter& writer, int width, int height)
        : writer(writer)
        , width(width)
        , height(height)
        , elapsed(0.)
    {
    }

    int write(const ncnn::Mat& pixels)
    {
        const double start = monotonic_ms();
        if (pixels.w != width)
            return -1;
        ncnn::Mat bytes(pixels.w, pixels.h, size_t(3), 3);
        if (bytes.empty())
            return -100;
        const size_t area = size_t(pixels.w) * pixels.h;
        for (int c = 0; c < 3; c++)
        {
            const float* src = pixels.channel(c);
            unsigned char* out = (unsigned char*)bytes.data + c;
            for (size_t i = 0; i < area; i++)
            {
                if (!finite_value(src[i]))
                    return -1;
                out[3 * i] = static_cast<unsigned char>(clamp_value(src[i] * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
            }
        }
        if (bytes.h != height)
            bytes = resize_video_height(bytes, height);
        if (bytes.empty())
            return -100;
        const int ret = writer.write_video(bytes);
        elapsed += seconds(start);
        return ret;
    }

    MediaWriter& writer;
    int width, height;
    double elapsed;
};

int prepare_conditioning(const RuntimeConfig& config, const GenerateRequest& p, const ncnn::VulkanDevice* gpu,
    int preview_width, int preview_height, double start, GenerationMemory& memory, Array<ncnn::Mat, 2>& text,
    ncnn::Mat& figure, ncnn::Mat& image)
{
    Array<std::string, 2> prompts;
    prompts[0] = p.prompt;
    if (!p.first_frame.empty())
        prompts[0] += "reference_layer:The first frame refers to <Figure 1>";
    std::ifstream neg(native_path(config.model_dir + "/processor/negative.txt").c_str(), std::ios::binary);
    if (!neg)
    {
        fprintf(stderr, "cannot read default negative prompt\n");
        return -1;
    }
    prompts[1].assign(std::istreambuf_iterator<char>(neg), std::istreambuf_iterator<char>());
    if (neg.bad() || prompts[1].empty())
        return -1;
    ncnn::Mat rgb;
    if (!p.first_frame.empty()
        && load_reference_image(p.first_frame, preview_width, preview_height, config.ram_budget, rgb))
    {
        fprintf(stderr, "cannot read first frame within the selected budget\n");
        return -1;
    }
    Tokenizer tokenizer;
    Array<std::vector<Token>, 2> tokens;
    if (tokenizer.load(config.model_dir))
        return -1;
    for (int i = 0; i < 2; i++)
        if (tokenizer.encode(prompts[i], tokens[i]) || tokens[i].empty())
            return -1;
    const Array<int, 2> lengths = { { int(tokens[0].size()), int(tokens[1].size()) } };
    if (plan_generation_memory(config, p, gpu, lengths, rgb.w, rgb.h, memory))
        return -100;
    fprintf(stderr, "preparation %.2f s\n", seconds(start));
    if (!rgb.empty())
    {
        double begin = monotonic_ms();
        if (encode_first_frame(config.model_dir, config.gpu_index, rgb, image))
        {
            fprintf(stderr, "first frame encoding failed\n");
            return -1;
        }
        rgb.release();
        fprintf(stderr, "first frame encoder %.2f s\n", seconds(begin));
    }
    double begin = monotonic_ms();
    if (encode_text(config.model_dir, gpu, config.ram_budget, config.vram_budget, prompts[0], tokens, text,
            p.first_frame.empty() ? 0 : &figure))
    {
        fprintf(stderr, "text encoding failed\n");
        return -1;
    }
    fprintf(stderr, "text encoder %.2f s\n", seconds(begin));
    return 0;
}

int decode_output(const std::string& model_dir, int gpu_index, const GenerateRequest& p, bool refine, int w, int h,
    int frames, const GenerationMemory& memory, std::vector<float>& video, std::vector<float>& audio)
{
    Array<ncnn::Mat, 2> pcm;
    {
        double begin = monotonic_ms();
        ncnn::Mat latent(kAudioLatentChannels, kAudioLatentRows, audio.data());
        if (decode_audio(model_dir, gpu_index, latent, pcm))
        {
            fprintf(stderr, "audio decode failed\n");
            return -1;
        }
        fprintf(stderr, "audio decoder %.2f s\n", seconds(begin));
    }
    std::vector<float>().swap(audio);
    MediaWriter writer;
    double media_begin = monotonic_ms();
    int status = writer.open(p.output, p.width, p.height, 4 * (frames - 1) + 1, refine ? 1 : 2);
    if (!status)
        status = writer.set_audio(pcm);
    double media_seconds = seconds(media_begin);
    pcm[0].release();
    pcm[1].release();
    if (status)
    {
        fprintf(stderr, "%s\n", video_error_message(status));
        return -1;
    }
    {
        double begin = monotonic_ms();
        VideoVAE decoder;
        // All supported latent volumes are channel-aligned. The vector owns the input until decode returns.
        ncnn::Mat z(w, h, frames, kVideoLatentChannels, video.data());
        if (z.cstep != size_t(frames) * h * w || video.size() != z.cstep * kVideoLatentChannels)
            return -1;
        FrameWriter emit(writer, p.width, p.height);
        if (decoder.load(model_dir, gpu_index) || decoder.decode(z, emit, memory.video_ram, memory.device_limit))
        {
            fprintf(stderr, "video decode or encoding failed\n");
            return -1;
        }
        fprintf(stderr, "video decoder %.2f s\n", seconds(begin) - emit.elapsed);
        media_begin = monotonic_ms();
        status = writer.finish();
        if (status)
        {
            fprintf(stderr, "%s\n", video_error_message(status));
            return -1;
        }
        fprintf(stderr, "media output %.2f s\n", media_seconds + emit.elapsed + seconds(media_begin));
    }
    return 0;
}
}

int generate(const RuntimeConfig& requested_config, const GenerateRequest& p)
{
    const double start = monotonic_ms();
    RuntimeConfig config = requested_config;
    if (host_memory_budget(requested_config.ram_budget, config.ram_budget))
    {
        fprintf(stderr, "could not determine an available RAM budget\n");
        return -100;
    }
    const int device = config.gpu_index < 0 ? ncnn::get_default_gpu_index() : config.gpu_index;
    if (device < 0 || device >= ncnn::get_gpu_count())
    {
        fprintf(stderr, "Vulkan device unavailable\n");
        return -1;
    }
    config.gpu_index = device;
    const bool refine = p.width == 1920 && p.height == 1080;
    const int preview_width = refine ? kRefinerInputWidth : p.width,
              preview_height = refine ? kRefinerInputHeight : p.height;
    if (p.prompt.empty() || p.steps < 1 || p.steps > 1000 || video_output_format(p.output) == VideoUnknown
        || !(refine || (p.width == 448 && p.height == 256) || (p.width == 896 && p.height == 512)))
        return -1;
    ncnn::VulkanDevice* const gpu = ncnn::get_gpu_device(device);
    fprintf(stderr, "prompt = %s\ngpu = %d (%s)\nsize = %d x %d\nsteps = %d\nseed = %u\n", p.prompt.c_str(), device,
        gpu->info.device_name(), p.width, p.height, p.steps, p.seed);
    Array<ncnn::Mat, 2> text;
    ncnn::Mat figure, image;
    GenerationMemory memory;
    int ret = prepare_conditioning(config, p, gpu, preview_width, preview_height, start, memory, text, figure, image);
    if (ret)
        return ret;

    int h = preview_height / kSpatialScale, w = preview_width / kSpatialScale, frames = kPreviewLatentFrames;
    std::vector<float> video(size_t(kVideoLatentChannels) * frames * h * w),
        audio(kAudioLatentRows * kAudioLatentChannels);
    Random engine(p.seed);
    sample_noise(video, engine);
    sample_noise(audio, engine);
    {
        const PreviewPlacement& plan = memory.preview;
        fprintf(stderr,
            "Preview memory plan = %" PRIu64 " MiB RAM, %" PRIu64
            " MiB VRAM, %d resident MoE layers, %d heads, %d rows per batch, %s CFG\n",
            (uint64_t)((plan.ram + 1048575) >> 20), (uint64_t)((plan.vram + 1048575) >> 20), plan.resident_layers,
            plan.streamed_heads, plan.core_batch_rows, plan.split_cfg ? "separate" : "packed");
        Transformer transformer;
        double begin = monotonic_ms();
        if (transformer.load(config.model_dir, gpu, plan))
        {
            fprintf(stderr, "Preview transformer load failed\n");
            return -1;
        }
        fprintf(stderr, "Preview load %.2f s\n", seconds(begin));
        if (transformer.generate(video, audio, frames, h, w, text, figure, image, p.steps))
        {
            fprintf(stderr, "Preview transformer failed\n");
            return -1;
        }
    }
    image.release();
    figure.release();
    if (refine)
    {
        const int target_h = kRefinerLatentHeight, target_w = kRefinerLatentWidth;
        std::vector<float> noise(size_t(kVideoLatentChannels) * (2 * frames - 1) * target_h * target_w);
        sample_noise(noise, engine);
        if (refine_video(config.model_dir, gpu, video, frames, h, w, text, target_h, target_w, noise, memory.refiner))
        {
            fprintf(stderr, "Refiner failed\n");
            return -1;
        }
        frames = 2 * frames - 1;
        h = target_h;
        w = target_w;
    }
    text[0].release();
    text[1].release();
    ret = decode_output(config.model_dir, device, p, refine, w, h, frames, memory, video, audio);
    if (ret)
        return ret;
    fprintf(stderr, "total %.2f s\n", seconds(start));
    return 0;
}
}
