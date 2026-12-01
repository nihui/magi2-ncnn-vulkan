// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "attention.h"
#include "expert_bank.h"
#include "linear.h"
#include "mhc.h"
#include "moe_router.h"
#include "preview_ops.h"

#include "array.h"
#include <map>
#include <string>

namespace magi2
{
struct PreviewKernels
{
    MHC mhc;
    Linear linear;
    PreviewOps ops;
    Attention attention;
    Router router;
    MoeExperts experts;
    int create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt);
};

struct PreviewLayout
{
    Array<int, 3> modality_rows;
    int conditional_rows;
    ncnn::VkMat permutation;
    ncnn::VkMat rope;
};

class PreviewLayer
{
public:
    PreviewLayer()
        : bank_layer(-1)
        , slots(12)
        , device(0)
    {
    }

    int load(
        const std::string& dir, int index, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, int head_slots = 12);
    int record(const PreviewKernels& kernels, ncnn::VkCompute& cmd, const ncnn::VkMat& x, const PreviewLayout& layout,
        ncnn::VkMat& output, ExpertWorkspace& workspace, int batch_rows, ncnn::VkAllocator* allocator,
        bool compact = false) const;

private:
    typedef std::vector<ncnn::VkMat> Weights;
    std::map<std::string, Weights> weight;
    std::vector<ExpertHead> routed;
    std::string bank_path;
    int bank_layer;
    int slots;
    const ncnn::VulkanDevice* device;
    int apply_experts(const MoeExperts& experts, ncnn::VkCompute& cmd, const ncnn::VkMat& tokens,
        const ncnn::VkMat& ids, const ncnn::VkMat& probabilities, ncnn::VkMat& output, ExpertWorkspace& workspace,
        int batch_rows) const;
    const ncnn::VkMat& get(const char* key) const;
    int project(const char* name, const ncnn::VkMat& x, const PreviewLayout& layout, const PreviewKernels& kernels,
        ncnn::VkCompute& cmd, ncnn::VkMat& y, ncnn::VkAllocator* allocator, int row_batch = 0) const;
    int mlp(const char* up, const char* down, const ncnn::VkMat& input, const PreviewLayout& layout,
        const PreviewKernels& kernels, ncnn::VkCompute& cmd, ncnn::VkMat& output, ncnn::VkAllocator* alloc,
        int batch_rows) const;
    int tiled_mlp(const char* up, const char* down, const ncnn::VkMat& input, const PreviewLayout& layout,
        const PreviewKernels& kernels, ncnn::VkCompute& cmd, ncnn::VkMat& output, ncnn::VkAllocator* allocator,
        int batch_rows) const;
};
}
