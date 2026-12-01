// SPDX-License-Identifier: Apache-2.0
#include "refiner_core.h"
#include <datareader.h>
#include <layer.h>

namespace magi2
{
class RefinerCore::Op : public ncnn::Layer
{
public:
    Op(RefinerCore& core, Operation op)
        : owner(core)
        , operation(op)
        , round_first(false)
    {
        support_vulkan = true;
    }
    int load_param(const ncnn::ParamDict& pd)
    {
        round_first = pd.get(0, 0) != 0;
        return round_first && operation != Residual ? -1 : 0;
    }
    int forward(const std::vector<ncnn::VkMat>& x, std::vector<ncnn::VkMat>& y, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const
    {
        const size_t n = operation == WindowAttention ? 6 : operation == SwiGLU7 ? 1 : 2;
        if (x.size() != n || y.size() != 1)
            return -1;

        for (size_t a_index = 0; a_index < x.size(); ++a_index)
        {
            ncnn::VkMat const& a = x[a_index];
            if (a.empty() || a.elempack != 1 || a.elemsize != 4u)
                return -1;
        }

        ncnn::VkAllocator* alloc = opt.blob_vkallocator;
        switch (operation)
        {
        case WindowAttention:
            return owner.attention_->record_window(cmd, x[0], x[1], x[2], x[3], x[4], x[5], y[0], alloc);
        case LinearBf16:
            return owner.linear_->record(cmd, x[0], x[1], y[0]);
        case Residual:
            return owner.ops_->mix(
                cmd, round_first && owner.first_ ? RefinerOps::AddRounded : RefinerOps::Add, x[0], x[1], y[0], alloc);
        case RMSNorm:
            return owner.ops_->normalize(cmd, x[0], x[1], false, y[0], alloc);
        case SwiGLU7:
            if (x[0].dims != 2 || x[0].w != 10920)
                return -1;
            y[0].create(x[0].w / 2, x[0].h, 4u, alloc);
            if (y[0].empty())
                return -100;
            return owner.point_->rows(cmd, PreviewOps::SwiGLU, x[0], ncnn::VkMat(), ncnn::VkMat(), 0, 0, x[0].h, y[0]);
        }
        return -1;
    }

private:
    RefinerCore& owner;
    Operation operation;
    bool round_first;
};
template <RefinerCore::Operation op> ncnn::Layer* RefinerCore::create(void* owner)
{
    return new Op(*static_cast<RefinerCore*>(owner), op);
}
int RefinerCore::load(const std::string& directory, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt,
    const Linear& linear, const Attention& attention, const RefinerOps& ops, const PreviewOps& point)
{
    linear_ = &linear;
    attention_ = &attention;
    ops_ = &ops;
    point_ = &point;
    net_.opt = opt;
    net_.opt.use_packing_layout = false;
    net_.set_vulkan_device(gpu);
    if (net_.register_custom_layer("Magi2WindowAttention", create<WindowAttention>, 0, this)
        || net_.register_custom_layer("Magi2BFloatLinear", create<LinearBf16>, 0, this)
        || net_.register_custom_layer("Magi2RefinerResidual", create<Residual>, 0, this)
        || net_.register_custom_layer("Magi2RefinerRMSNorm", create<RMSNorm>, 0, this)
        || net_.register_custom_layer("Magi2SwiGLU7", create<SwiGLU7>, 0, this)
        || net_.load_param((directory + "/refiner-core.ncnn.param").c_str()))
        return -1;
    ncnn::DataReader empty;
    return net_.load_model(empty);
}
int RefinerCore::record(ncnn::VkCompute& cmd, int layer, const RefinerInput (&inputs)[11], ncnn::VkMat& y)
{
    ncnn::Extractor ex = net_.create_extractor();
    ex.set_blob_vkallocator(net_.opt.blob_vkallocator);
    ex.set_workspace_vkallocator(net_.opt.workspace_vkallocator);
    ex.set_staging_vkallocator(net_.opt.staging_vkallocator);
    for (int i = 0; i < 11; i++)
        if (ex.input(inputs[i].name, inputs[i].value))
            return -1;
    first_ = layer == 0;
    return ex.extract("hidden_out", y, cmd);
}
}
