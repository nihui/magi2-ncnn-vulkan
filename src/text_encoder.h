// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include "tokenizer.h"
#include <mat.h>

namespace ncnn
{
class VulkanDevice;
}

namespace magi2
{
int encode_text(const std::string& model_dir, const ncnn::VulkanDevice* gpu, uint64_t ram_budget, uint64_t vram_budget,
    const std::string& prompt, const Array<std::vector<Token>, 2>& ids, Array<ncnn::Mat, 2>& embeddings,
    ncnn::Mat* figure);
}
