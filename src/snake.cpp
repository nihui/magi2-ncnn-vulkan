// SPDX-License-Identifier: Apache-2.0
#include "snake.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <modelbin.h>
#include <net.h>
#include <pipeline.h>

#include "scoped_ptr.h"
#include <limits>
#include <string>
#include <vector>

namespace magi2
{
namespace
{
#include "snake_body.comp.h"
std::vector<uint32_t> compile_snake_shader(bool pack4)
{
    const std::string source
        = std::string("#version 450\n#define sample_type ") + (pack4 ? "vec4\n" : "float\n") + snake_body;
    ncnn::Option opt;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = opt.use_bf16_storage = false;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(source.c_str(), opt, spirv))
        return std::vector<uint32_t>();
    return spirv;
}

ncnn::Pipeline* create_snake_pipeline(const ncnn::VulkanDevice* device, bool pack4)
{
    static const std::vector<uint32_t> scalar = compile_snake_shader(false);
    static const std::vector<uint32_t> packed = compile_snake_shader(true);
    const std::vector<uint32_t>& spirv = pack4 ? packed : scalar;
    if (spirv.empty())
        return 0;

    ScopedPtr<ncnn::Pipeline> pipeline(new ncnn::Pipeline(device));
    pipeline->set_local_size_xyz(128, 1, 1);
    if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>())
        || pipeline->shader_info().push_constant_count != 4 || pipeline->shader_info().binding_count != 2)
        return 0;
    return pipeline.release();
}

class Snake : public ncnn::Layer
{
public:
    Snake()
        : channels_(0)
    {
        one_blob_only = true;
        support_inplace = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& params)
    {
        channels_ = params.get(0, 0);
        return channels_ > 0 && channels_ <= std::numeric_limits<int>::max() / 2 ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& weights)
    {
        // The exporter stores the frequency and amplitude vectors in FP32.
        coefficients_ = weights.load(2 * channels_, 1);
        return coefficients_.empty() ? -100 : 0;
    }

    int create_pipeline(const ncnn::Option&)
    {
        pack1_.reset(create_snake_pipeline(vkdev, false));
        if (!pack1_)
            return -1;
        if (channels_ % 4 == 0)
        {
            pack4_.reset(create_snake_pipeline(vkdev, true));
            if (!pack4_)
                return -1;
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&)
    {
        pack4_.reset();
        pack1_.reset();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
    {
        cmd.record_upload(coefficients_, coefficients_gpu_, opt);
        if (coefficients_gpu_.empty())
            return -100;
        if (coefficients_gpu_.elembits() != 32)
            return -1;
        if (opt.lightmode)
            coefficients_.release();
        return 0;
    }

    int forward_inplace(ncnn::VkMat& audio, ncnn::VkCompute& cmd, const ncnn::Option&) const
    {
        if (audio.dims != 3 || audio.elembits() != 32 || audio.c * audio.elempack != channels_
            || (audio.elempack != 1 && audio.elempack != 4))
            return -1;

        const ncnn::Pipeline* pipeline = audio.elempack == 4 ? pack4_.get() : pack1_.get();
        if (!pipeline)
            return -1;

        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = audio;
        bindings[1] = coefficients_gpu_;

        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = audio.w;
        constants[1].i = audio.h;
        constants[2].i = audio.c;
        constants[3].i = static_cast<int>(audio.cstep);
        cmd.record_pipeline(pipeline, bindings, constants, audio);
        return 0;
    }

private:
    int channels_;
    ncnn::Mat coefficients_;
    ncnn::VkMat coefficients_gpu_;
    ScopedPtr<ncnn::Pipeline> pack1_;
    ScopedPtr<ncnn::Pipeline> pack4_;
};

ncnn::Layer* create_snake(void*)
{
    return new Snake;
}
}

bool register_snake_layer(ncnn::Net& net)
{
    return net.register_custom_layer("Snake", create_snake) == 0;
}
}
