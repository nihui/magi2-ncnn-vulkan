// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "moe_experts.h"
#include <fstream>
#include <stdint.h>
#include <string>
#include <vector>

namespace magi2
{
struct ExpertHead
{
    ExpertHead()
        : group_size(0)
    {
    }

    std::vector<Array<ncnn::VkMat, 3> > groups;
    int group_size;
};

class ExpertBank
{
public:
    ExpertBank()
        : section_offset(0)
    {
    }

    int open(const std::string& path, int layer);
    int upload_head(int head, int group_size, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, ExpertHead& out);
    static int max_group_size(const ncnn::VulkanDevice* gpu);

private:
    std::ifstream stream;
    uint64_t section_offset;
};

int predict_expert_head(const MoeExperts& ops, ncnn::VkCompute& cmd, const ExpertHead& bank, int head,
    const ncnn::VkMat& x, const ncnn::VkMat& ids, const ncnn::VkMat& probs, ncnn::VkMat& output,
    ExpertWorkspace& workspace, int batch_rows, int* pending_dispatches = 0);
}
