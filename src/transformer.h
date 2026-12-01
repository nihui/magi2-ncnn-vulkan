// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "preview_core.h"
#include "preview_projection.h"
#include <allocator.h>

namespace magi2
{
struct PreviewPlacement;

class Transformer
{
public:
    Transformer()
        : core_batch_rows_(1024)
        , split_cfg_(false)
        , gpu_(0)
    {
    }

    int load(const std::string& model_dir, const ncnn::VulkanDevice* device, const PreviewPlacement& plan);
    int generate(std::vector<float>& video, std::vector<float>& audio, int frames, int height, int width,
        const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure, const ncnn::Mat& image, int steps);

private:
    int core_batch_rows_;
    bool split_cfg_;
    const ncnn::VulkanDevice* gpu_;
    ScopedPtr<ncnn::VkBlobAllocator> activations_, weights_;
    ScopedPtr<ncnn::VkStagingAllocator> staging_;
    PreviewProjection projection_;
    PreviewCore core_;
};
}
