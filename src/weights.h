// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include <command.h>
#include <fstream>
#include <map>
#include <stdint.h>
#include <string>

namespace magi2
{
struct WeightInfo
{
    int element_bytes;
    int dimensions;
    Array<int, 4> shape;
    uint64_t offset;
    uint64_t length;
};

int open_weight_section(
    std::ifstream& file, const std::string& path, const std::string& section, uint64_t& offset, uint64_t& size);

class WeightFile
{
public:
    int open(const std::string& path, const std::string& section);
    const WeightInfo* find(const std::string& name) const;
    int read(const std::string& name, int word_width, int first_row, int rows, ncnn::Mat& data);
    int upload(const std::string& name, int word_width, int first_row, int rows, ncnn::VkMat& output,
        ncnn::VkCompute& cmd, const ncnn::Option& opt);

private:
    std::ifstream file;
    std::map<std::string, WeightInfo> entries;
};
}
