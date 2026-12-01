// SPDX-License-Identifier: Apache-2.0
#include "preview_core.h"
#include <datareader.h>
#include <layer.h>

namespace magi2
{
class PreviewCore::Block : public ncnn::Layer
{
public:
    explicit Block(const PreviewCore& owner)
        : core(owner)
        , index(-1)
    {
        one_blob_only = true;
        support_vulkan = true;
    }
    int load_param(const ncnn::ParamDict& pd)
    {
        index = pd.get(0, -1);
        return index >= 0 && index < 40 ? 0 : -1;
    }
    int forward(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
    {
        const Pass* pass = core.active_;
        if (!pass || input.dims != 2 || input.w != 6144 || input.elempack != 1 || input.elemsize != 4u)
            return -1;
        PreviewLayer temporary;
        const PreviewLayer* weights = pass->shared;
        if (weights && pass->shared_index != index)
            return -1;
        if (!weights && core.prepare(index, temporary, weights))
            return -1;
        int ret = weights->record(core.kernels_, cmd, input, pass->layout, output, pass->workspace, pass->batch,
            opt.blob_vkallocator, pass->compact);
        if (ret)
            return ret;
        // Fence the streamed weights before their per-layer allocation is released.
        ret = cmd.submit_and_wait();
        return ret ? ret : cmd.reset();
    }
    int index;

private:
    const PreviewCore& core;
};
ncnn::Layer* PreviewCore::create_block(void* owner)
{
    return new Block(*static_cast<const PreviewCore*>(owner));
}
int PreviewCore::prepare(int index, PreviewLayer& temporary, const PreviewLayer*& out) const
{
    out = resident_[index].get();
    if (out)
        return 0;
    int ret = temporary.load(directory_, index, gpu_, weight_options_, streamed_heads_);
    if (ret)
        return ret;
    out = &temporary;
    return 0;
}
int PreviewCore::load(const std::string& dir, const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    const ncnn::Option& weight_opt, int resident_layers, int heads)
{
    if (!device || gpu_ || resident_layers < 0 || resident_layers > 36 || (heads != 1 && heads != 2 && heads != 12))
        return -1;
    directory_ = dir;
    gpu_ = device;
    options_ = opt;
    weight_options_ = weight_opt;
    streamed_heads_ = heads;
    net_.opt = opt;
    net_.opt.use_vulkan_compute = true;
    // The state stores two BF16 channels in each uint32.
    net_.opt.use_packing_layout = false;
    net_.set_vulkan_device(gpu_);
    if (net_.register_custom_layer("Magi2PreviewBlock", create_block, 0, this)
        || net_.load_param((directory_ + "/transformer-core.ncnn.param").c_str()))
        return -1;
    const std::vector<ncnn::Layer*>& layers = net_.layers();
    if (layers.size() != 41 || net_.blobs().size() != 41 || !layers[0] || layers[0]->type != "Input"
        || layers[0]->tops.size() != 1 || layers[0]->tops[0] != 0)
        return -1;
    for (int i = 0; i < 40; i++)
    {
        const ncnn::Layer* node = layers[i + 1];
        if (!node || node->type != "Magi2PreviewBlock" || node->bottoms.size() != 1 || node->tops.size() != 1
            || node->bottoms[0] != i || node->tops[0] != i + 1 || static_cast<const Block*>(node)->index != i)
            return -1;
    }
    ncnn::DataReader empty;
    if (net_.load_model(empty) || kernels_.create(gpu_, opt))
        return -1;
    for (int i = 2; i < 2 + resident_layers; i++)
    {
        resident_[i].reset(new PreviewLayer);
        if (resident_[i]->load(directory_, i, gpu_, weight_options_))
            return -1;
    }
    return 0;
}
int PreviewCore::extract(int first, int last, ncnn::VkMat& state, const Pass& pass)
{
    ncnn::Extractor ex = net_.create_extractor();
    ex.set_blob_vkallocator(options_.blob_vkallocator);
    ex.set_workspace_vkallocator(options_.workspace_vkallocator);
    ex.set_staging_vkallocator(options_.staging_vkallocator);
    if (ex.input(first, state))
        return -1;
    state.release();
    ncnn::VkCompute cmd(gpu_);
    active_ = &pass;
    int ret = ex.extract(last, state, cmd);
    active_ = 0;
    return ret;
}
int PreviewCore::predict(Array<ncnn::VkMat, 2>& state, const Array<PreviewLayout, 2>& layout,
    ExpertWorkspace& workspace, int batch, bool split_cfg)
{
    if (active_ || !gpu_)
        return -1;
    if (!split_cfg)
    {
        Pass pass = { layout[0], workspace, batch, false, 0, -1 };
        return extract(0, 40, state[0], pass);
    }
    for (int i = 0; i < 40; i++)
    {
        PreviewLayer streamed;
        const PreviewLayer* weights;
        if (prepare(i, streamed, weights))
            return -1;
        // Both CFG branches consume the same bank before advancing to the next layer.
        for (int b = 0; b < 2; b++)
        {
            Pass pass = { layout[b], workspace, batch, true, weights, i };
            if (extract(i, i + 1, state[b], pass))
                return -1;
        }
    }
    return 0;
}
}
