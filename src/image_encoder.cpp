// SPDX-License-Identifier: Apache-2.0
#include "image_encoder.h"
#include "spatial_memory.h"

#include "scoped_ptr.h"
#include <command.h>
#include <gpu.h>
#include <pipeline.h>

namespace magi2
{
namespace
{
// Wan's middle block uses one spatial attention head with 640 channels.
#include "image_encoder.comp.h"
class ImageAttention : public ncnn::Layer
{
public:
    ImageAttention()
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }
    int create_pipeline(const ncnn::Option& opt)
    {
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(image_encoder, opt, spirv))
            return -1;
        pipe.reset(new ncnn::Pipeline(vkdev));
        pipe->set_local_size_xyz(64, 1, 1);
        return pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>());
    }
    int forward(const ncnn::VkMat& x, ncnn::VkMat& y, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
    {
        if (x.dims != 3 || x.c != 480 || x.elempack != 4 || x.elemsize != 16u)
            return -1;
        y.create(x.w, x.h, 160, 16u, 4, opt.blob_vkallocator);
        if (y.empty())
            return -100;
        std::vector<ncnn::vk_constant_type> p(3);
        p[0].i = x.w * x.h;
        p[1].i = int(x.cstep);
        p[2].i = int(y.cstep);
        ncnn::VkMat grid;
        grid.dims = 2;
        grid.w = 64;
        grid.h = p[0].i;
        grid.c = 1;
        {
            std::vector<ncnn::VkMat> bindings(2);
            bindings[0] = x;
            bindings[1] = y;
            cmd.record_pipeline(pipe.get(), bindings, p, grid);
        }
        return 0;
    }

private:
    ScopedPtr<ncnn::Pipeline> pipe;
};
ncnn::Layer* create_attention(void*)
{
    return new ImageAttention;
}
}
int estimate_first_frame_memory(
    const std::string& model_dir, const ncnn::VulkanDevice* gpu, int w, int h, uint64_t& ram, uint64_t& vram)
{
    if (w < 16 || h < 16 || w % 16 || h % 16)
        return -1;
    SpatialMemory graph;
    if (graph.load(model_dir + "/vae/encoder.ncnn.param", "patches", "latent"))
        return -1;
    const uint64_t pixels = uint64_t(w) * h;
    return graph.working_set(
        gpu, w / 2, h / 2, 12, pixels * 3 * 4, pixels * 3 * 4 + pixels / 256 * 48 * 4 * 2, ram, vram);
}

int encode_first_frame(const std::string& model_dir, int gpu_index, const ncnn::Mat& rgb, ncnn::Mat& latent)
{
    ncnn::Net encoder;
    if (gpu_index < 0 || gpu_index >= ncnn::get_gpu_count())
        return -1;
    encoder.opt.use_local_pool_allocator = false;
    encoder.opt.use_vulkan_compute = true;
    encoder.opt.use_fp16_storage = encoder.opt.use_fp16_packed = encoder.opt.use_fp16_arithmetic = false;
    encoder.opt.use_bf16_storage = encoder.opt.use_bf16_packed = false;
    encoder.opt.use_winograd_convolution = false;
    encoder.set_vulkan_device(gpu_index);
    const std::string prefix = model_dir + "/vae/encoder.ncnn";
    if (encoder.register_custom_layer("MagiImageAttention", create_attention)
        || encoder.load_param((prefix + ".param").c_str()) || encoder.load_model((prefix + ".bin").c_str()))
        return -1;

    if (rgb.dims != 3 || rgb.c != 3 || rgb.elempack != 1 || rgb.elemsize != 4u || rgb.w % 16 || rgb.h % 16)
        return -1;
    ncnn::Mat patches(rgb.w / 2, rgb.h / 2, 12);
    if (patches.empty())
        return -100;
    for (int c = 0; c < 3; c++)
        for (int dx = 0; dx < 2; dx++)
            for (int dy = 0; dy < 2; dy++)
            {
                float* out = patches.channel(c * 4 + dx * 2 + dy);
                for (int y = 0; y < patches.h; y++)
                {
                    const float* row = rgb.channel(c).row(2 * y + dy);
                    for (int x = 0; x < patches.w; x++)
                        *out++ = row[2 * x + dx];
                }
            }
    ncnn::VkBlobAllocator blobs(encoder.vulkan_device());
    ncnn::VkStagingAllocator staging(encoder.vulkan_device());
    ncnn::Extractor ex = encoder.create_extractor();
    ex.set_blob_vkallocator(&blobs);
    ex.set_workspace_vkallocator(&blobs);
    ex.set_staging_vkallocator(&staging);
    if (ex.input("patches", patches) || ex.extract("latent", latent))
        return -1;
    return latent.dims == 3 && latent.c == 48 && latent.w == rgb.w / 16 && latent.h == rgb.h / 16 ? 0 : -1;
}
}
