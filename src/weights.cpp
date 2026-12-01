// SPDX-License-Identifier: Apache-2.0
#include "weights.h"

#include "file_path.h"
#include <climits>
#include <cstring>

namespace magi2
{
namespace
{
uint32_t u32(const unsigned char* p)
{
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
uint64_t u64(const unsigned char* p)
{
    return uint64_t(u32(p)) | (uint64_t(u32(p + 4)) << 32);
}
}

int open_weight_section(
    std::ifstream& file, const std::string& path, const std::string& section, uint64_t& offset, uint64_t& size)
{
    file.close();
    file.clear();

    file.open(native_path(path).c_str(), std::ios::binary | std::ios::ate);
    if (!file)
    {
        // Older models store each section in its own file.
        bool ec;
        if (file_exists(path, ec) || ec)
            return -1;
        file.clear();
        const std::string dir = parent_path(path);
        file.open(
            native_path((dir.empty() ? dir : dir + "/") + section + ".bin").c_str(), std::ios::binary | std::ios::ate);
        const std::streamoff end = file.tellg();
        if (end <= 0)
            return -1;
        offset = 0;
        size = static_cast<uint64_t>(end);
        return file.seekg(0) ? 0 : -1;
    }

    const std::streamoff end = file.tellg();
    file.seekg(0);
    unsigned char head[16];
    if (end <= 0 || !file.read(reinterpret_cast<char*>(head), sizeof(head)) || memcmp(head, "MAGI2BIN", 8)
        || u32(head + 8) != 1)
        return -1;
    const uint32_t count = u32(head + 12);
    uint64_t previous_end = sizeof(head) + uint64_t(count) * 64;
    if (!count || count > 1024 || previous_end > uint64_t(end))
        return -1;
    size = 0;
    for (uint32_t i = 0; i < count; i++)
    {
        unsigned char entry[64];
        if (!file.read(reinterpret_cast<char*>(entry), sizeof(entry)) || !entry[0] || !memchr(entry, 0, 48))
            return -1;
        const uint64_t begin = u64(entry + 48), length = u64(entry + 56);
        if (!length || begin < previous_end || begin > uint64_t(end) || length > uint64_t(end) - begin)
            return -1;
        previous_end = begin + length;
        if (section == reinterpret_cast<const char*>(entry))
        {
            if (size)
                return -1;
            offset = begin;
            size = length;
        }
    }
    if (!size || previous_end != uint64_t(end))
        return -1;
    return file.seekg(offset) ? 0 : -1;
}

int WeightFile::open(const std::string& path, const std::string& section)
{
    entries.clear();
    uint64_t base, size;
    if (open_weight_section(file, path, section, base, size))
        return -1;
    unsigned char head[16];
    if (!file.read(reinterpret_cast<char*>(head), sizeof(head)) || memcmp(head, "MAGI2WGT", 8) || u32(head + 8) != 1)
        return -1;
    uint32_t count = u32(head + 12);
    if (count == 0 || count > 65536 || size < 16 + uint64_t(count) * 128)
        return -1;
    uint64_t end = 16 + uint64_t(count) * 128;
    std::map<std::string, WeightInfo> checked;
    for (uint32_t i = 0; i < count; i++)
    {
        unsigned char raw[128];
        if (!file.read(reinterpret_cast<char*>(raw), sizeof(raw)) || !raw[0] || !memchr(raw, 0, 80))
            return -1;
        uint32_t type = u32(raw + 80), dims = u32(raw + 84);
        if ((type != 1 && type != 2) || dims > 4)
            return -1;
        WeightInfo info;
        info.element_bytes = type == 1 ? 2 : 4;
        info.dimensions = int(dims);
        uint64_t bytes = info.element_bytes;
        for (int j = 0; j < 4; j++)
        {
            uint32_t d = u32(raw + 88 + 4 * j);
            if (!d || d > INT_MAX || (j >= info.dimensions && d != 1) || bytes > UINT64_MAX / d)
                return -1;
            bytes *= d;
            info.shape[j] = int(d);
        }
        info.offset = u64(raw + 104);
        info.length = u64(raw + 112);
        if (info.offset % 64 || info.offset < end || info.length != bytes || info.offset > size
            || info.length > size - info.offset)
            return -1;
        end = info.offset + info.length;
        info.offset += base;
        if (!checked.insert(std::make_pair(std::string(reinterpret_cast<char*>(raw)), info)).second)
            return -1;
    }
    if (end != size)
        return -1;
    entries.swap(checked);
    return 0;
}

const WeightInfo* WeightFile::find(const std::string& name) const
{
    std::map<std::string, WeightInfo>::const_iterator it = entries.find(name);
    return it == entries.end() ? 0 : &it->second;
}

int WeightFile::read(const std::string& name, int word_width, int first_row, int rows, ncnn::Mat& data)
{
    const WeightInfo* info = find(name);
    if (!info || word_width < 1 || first_row < 0 || rows < 1)
        return -1;
    uint64_t stride = uint64_t(word_width) * 4;
    if (info->length % stride || uint64_t(first_row) + rows > info->length / stride)
        return -1;
    file.seekg(info->offset + stride * first_row);
    data.create(word_width, rows);
    if (data.empty())
        return -100;
    return file.read(static_cast<char*>(data.data), stride * rows) ? 0 : -1;
}

int WeightFile::upload(const std::string& name, int word_width, int first_row, int rows, ncnn::VkMat& output,
    ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    ncnn::Mat host;
    int ret = read(name, word_width, first_row, rows, host);
    if (ret)
        return ret;
    cmd.record_clone(host, output, opt);
    return output.empty() ? -100 : 0;
}
}
