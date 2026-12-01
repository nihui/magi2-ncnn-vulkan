// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "linear.h"
#include "magi2_config.h"
#include "preview_sequence.h"

namespace magi2
{
struct PreviewLayout;

struct Velocities
{
    Array<std::vector<float>, 2> video;
    Array<std::vector<float>, 2> audio;
};

class PreviewProjection
{
public:
    PreviewProjection()
        : gpu_(0)
    {
    }

    int load(const std::string& dir, const ncnn::VulkanDevice* device, const ncnn::Option& opt);
    int upload_layout(const PreviewSequence& sequence, PreviewLayout& layout) const;
    int project_inputs(const PreviewSequence& sequence, const std::vector<float>& video,
        const std::vector<float>& audio, const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure,
        const ncnn::Mat& image, int timestep, ncnn::VkMat& x, int batch_rows = kProjectionBatchRows) const;
    int project_outputs(const PreviewSequence& sequence, const ncnn::VkMat& x, Velocities& output,
        int batch_rows = kProjectionBatchRows) const;
    Array<float, 16> bands;

private:
    const ncnn::VulkanDevice* gpu_;
    ncnn::Option options_;
    Linear linear_;
    Array<ncnn::VkMat, 3> weights_, bias_;
    Array<ncnn::VkMat, 2> final_norm_, final_weight_;
    ScopedPtr<ncnn::Pipeline> pack_, unpack_;
};
}
