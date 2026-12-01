// SPDX-License-Identifier: Apache-2.0
#include "video_layers.h"
#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include "scoped_ptr.h"
#include <algorithm>
#include <vector>

namespace magi2
{
namespace
{
#include "video_common.comp.h"
#include "video_norm.comp.h"
#include "video_rearrange.comp.h"

ncnn::Pipeline* compile(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, const char* body)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module((std::string(video_common) + body).c_str(), opt, spirv))
        return 0;
    ScopedPtr<ncnn::Pipeline> p(new ncnn::Pipeline(gpu));
    p->set_local_size_xyz(64, 1, 1);
    if (p->create(spirv.data(), spirv.size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()))
        return 0;
    return p.release();
}

ncnn::VkMat grid(int voxels, int groups)
{
    int blocks = (voxels + 63) / 64;
    int x = std::min(8192, blocks);
    ncnn::VkMat shape;
    shape.dims = 3;
    shape.w = x * 64;
    shape.h = (blocks + x - 1) / x;
    shape.c = groups;
    return shape;
}

class VideoNorm : public ncnn::Layer
{
public:
    VideoNorm()
        : activation(0)
        , eps(1e-8f)
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }
    int load_param(const ncnn::ParamDict& pd)
    {
        activation = pd.get(0, 1);
        eps = pd.get(1, 1e-8f);
        return activation >= 0 && activation <= 2 && eps > 0 ? 0 : -1;
    }
    int create_pipeline(const ncnn::Option& opt)
    {
        pipe.reset(compile(vkdev, opt, video_norm));
        return pipe ? 0 : -1;
    }
    int forward(const ncnn::VkMat& x, ncnn::VkMat& y, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
    {
        if (x.dims != 4 || x.elempack != 4 || x.elemsize != 8u)
            return -1;
        y.create_like(x, opt.blob_vkallocator);
        if (y.empty())
            return -100;
        std::vector<ncnn::vk_constant_type> p(5);
        p[0].i = x.w * x.h * x.d;
        p[1].i = x.c;
        p[2].i = int(x.cstep);
        p[3].i = activation;
        p[4].f = eps;
        {
            std::vector<ncnn::VkMat> bindings(2);
            bindings[0] = x;
            bindings[1] = y;
            cmd.record_pipeline(pipe.get(), bindings, p, grid(p[0].i, 1));
        }
        return 0;
    }

private:
    ScopedPtr<ncnn::Pipeline> pipe;
    int activation;
    float eps;
};

class VideoRearrange : public ncnn::Layer
{
public:
    VideoRearrange()
        : mode(-1)
    {
        support_vulkan = true;
        support_vulkan_packing = true;
    }
    int load_param(const ncnn::ParamDict& pd)
    {
        mode = pd.get(0, -1);
        return mode >= 0 && mode <= 2 ? 0 : -1;
    }
    int create_pipeline(const ncnn::Option& opt)
    {
        pipe.reset(compile(vkdev, opt, video_rearrange));
        return pipe ? 0 : -1;
    }
    int forward(const std::vector<ncnn::VkMat>& inputs, std::vector<ncnn::VkMat>& outputs, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const
    {
        if (inputs.size() != (mode == 0 ? 2u : 1u) || outputs.size() != 1)
            return -1;
        const ncnn::VkMat& x = inputs[0];
        if (x.dims != 4 || x.elempack != 4 || x.elemsize != 8u || (mode == 0 && x.c % 2) || (mode == 2 && x.c != 3))
            return -1;
        const int skip = mode == 0 && inputs[1].w == 1;
        ncnn::VkMat& y = outputs[0];
        if (mode == 0)
            y.create(x.w, x.h, 2 * x.d - skip, x.c / 2, 8u, 4, opt.blob_vkallocator);
        if (mode == 1)
            y.create(2 * x.w, 2 * x.h, x.d, x.c, 8u, 4, opt.blob_vkallocator);
        if (mode == 2)
            y.create(2 * x.w, 2 * x.h, x.d, 3, 4u, 1, opt.blob_vkallocator);
        if (y.empty())
            return -100;
        std::vector<ncnn::vk_constant_type> p(11);
        p[0].i = x.w;
        p[1].i = x.h;
        p[2].i = x.d;
        p[3].i = int(x.cstep);
        p[4].i = y.w;
        p[5].i = y.h;
        p[6].i = y.d;
        p[7].i = int(y.cstep);
        p[8].i = y.c;
        p[9].i = mode;
        p[10].i = skip;
        {
            std::vector<ncnn::VkMat> bindings(2);
            bindings[0] = x;
            bindings[1] = y;
            cmd.record_pipeline(pipe.get(), bindings, p, grid(y.w * y.h * y.d, y.c));
        }
        return 0;
    }

private:
    ScopedPtr<ncnn::Pipeline> pipe;
    int mode;
};
ncnn::Layer* create_norm(void*)
{
    return new VideoNorm;
}
ncnn::Layer* create_rearrange(void*)
{
    return new VideoRearrange;
}
}
int register_video_layers(ncnn::Net& net)
{
    if (net.register_custom_layer("MagiVideoNorm", create_norm))
        return -1;
    return net.register_custom_layer("MagiVideoRearrange", create_rearrange);
}
}
