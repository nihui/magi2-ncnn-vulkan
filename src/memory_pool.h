// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gpu.h>
#include <map>
#include <stdint.h>
#include <vector>

namespace magi2
{
uint64_t available_device_memory(const ncnn::VulkanDevice* gpu);

// The same first-fit suballocations as ncnn::VkBlobAllocator, without allocating GPU memory.
class MemoryPool
{
public:
    explicit MemoryPool(
        const ncnn::VulkanDevice* gpu, bool staging = false, bool net_weights = false, uint64_t preferred_block = 0);
    int allocate(uint64_t bytes);
    int matrix(int words, int rows);
    uint64_t allocation_size(uint64_t bytes)
    {
        return requirement(bytes);
    }
    void release(int id);
    uint64_t reserved() const
    {
        return reserved_bytes;
    }
    uint64_t peak_live() const
    {
        return peak_bytes;
    }
    uint64_t largest() const
    {
        return largest_bytes;
    }
    bool valid() const
    {
        return ok;
    }
    bool device_local() const
    {
        return local;
    }
    bool mappable() const
    {
        return mapped;
    }
    bool cached() const
    {
        return host_cached;
    }
    uint64_t state() const;

private:
    struct Range
    {
        Range(uint64_t begin = 0, uint64_t length = 0)
            : start(begin)
            , bytes(length)
        {
        }
        uint64_t start, bytes;
    };
    struct Item
    {
        size_t block;
        Range range;
        bool live;
    };
    const ncnn::VulkanDevice* device;
    uint64_t block_bytes;
    uint64_t alignment, reserved_bytes, live_bytes, peak_bytes, largest_bytes;
    std::vector<std::vector<Range> > free_ranges;
    std::vector<Item> items;
    std::map<uint64_t, uint64_t> requirements;
    uint64_t requirement(uint64_t capacity);
    int keep(size_t block, Range range);
    std::vector<int> reusable;
    std::vector<size_t> staging_free;
    std::vector<uint64_t> staging_capacity;
    std::map<uint64_t, bool> dedicated;
    bool net_weights;
    bool transfer, local, mapped, host_cached;
    bool ok;
};
}
