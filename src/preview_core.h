// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "preview_layer.h"
#include <net.h>

namespace magi2
{
class PreviewCore
{
public:
    PreviewCore()
        : gpu_(0)
        , streamed_heads_(12)
        , active_(0)
    {
    }

    int load(const std::string& directory, const ncnn::VulkanDevice* gpu, const ncnn::Option& options,
        const ncnn::Option& weight_options, int resident_layers, int streamed_heads);
    int predict(Array<ncnn::VkMat, 2>& state, const Array<PreviewLayout, 2>& layout, ExpertWorkspace& workspace,
        int batch, bool split_cfg);

private:
    class Block;
    struct Pass
    {
        const PreviewLayout& layout;
        ExpertWorkspace& workspace;
        int batch;
        bool compact;
        const PreviewLayer* shared;
        int shared_index;
    };
    static ncnn::Layer* create_block(void*);
    int extract(int first, int last, ncnn::VkMat& state, const Pass& pass);
    int prepare(int index, PreviewLayer& temporary, const PreviewLayer*& layer) const;

    std::string directory_;
    const ncnn::VulkanDevice* gpu_;
    ncnn::Option options_, weight_options_;
    int streamed_heads_;
    Array<ScopedPtr<PreviewLayer>, 40> resident_;
    PreviewKernels kernels_;
    const Pass* active_;
    ncnn::Net net_;
};
}
