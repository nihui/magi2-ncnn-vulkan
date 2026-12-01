// SPDX-License-Identifier: Apache-2.0
#include "memory_pool.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace magi2
{
uint64_t available_device_memory(const ncnn::VulkanDevice* gpu)
{
    if (!gpu)
        return 0;
    if (!gpu->info.support_VK_EXT_memory_budget() || !ncnn::vkGetPhysicalDeviceMemoryProperties2KHR)
        return uint64_t(gpu->get_heap_budget()) << 20;
    const ncnn::VkMat dummy = gpu->get_dummy_buffer();
    if (dummy.empty())
        return 0;
    const VkPhysicalDeviceMemoryProperties& memory = gpu->info.physicalDeviceMemoryProperties();
    const uint32_t heap = memory.memoryTypes[dummy.data->memory_type_index].heapIndex;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = { };
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2KHR props = { };
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
    props.pNext = &budget;
    ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(gpu->info.physicalDevice(), &props);
    return budget.heapBudget[heap] > budget.heapUsage[heap] ? budget.heapBudget[heap] - budget.heapUsage[heap] : 0;
}

static uint64_t alignment_lcm(uint64_t a, uint64_t b)
{
    uint64_t m = a, n = b;
    while (n)
    {
        uint64_t r = m % n;
        m = n;
        n = r;
    }
    return m ? (a / m) * b : 0;
}

MemoryPool::MemoryPool(const ncnn::VulkanDevice* gpu, bool staging, bool weights, uint64_t preferred_block)
    : device(gpu)
    , net_weights(weights)
    , transfer(staging)
    , block_bytes(0)
    , alignment(1)
    , reserved_bytes(0)
    , live_bytes(0)
    , peak_bytes(0)
    , largest_bytes(0)
    , local(false)
    , mapped(false)
    , host_cached(false)
    , ok(true)
{
    const ncnn::GpuInfo& info = gpu->info;
    alignment = std::max<uint64_t>(1, info.buffer_offset_alignment());
    if (info.type() == 1)
    {
        alignment = alignment_lcm(alignment, uint64_t(info.memory_map_alignment()));
        alignment = alignment_lcm(alignment, uint64_t(info.non_coherent_atom_size()));
    }
    if (info.support_VK_KHR_robustness2() || info.support_VK_EXT_robustness2())
        alignment = alignment_lcm(
            alignment, uint64_t(info.queryRobustness2Properties().robustStorageBufferAccessSizeAlignment));
    const uint64_t requested = preferred_block ? preferred_block : (uint64_t(weights ? 8 : 16) << 20);
    block_bytes = (requested + alignment - 1) / alignment * alignment;
}
int MemoryPool::matrix(int words, int rows)
{
    if (words <= 0 || rows <= 0)
    {
        ok = false;
        return -1;
    }
    // VkMat::create(w,h) aligns cstep to 16 bytes.
    const uint64_t bytes = (uint64_t(words) * rows * 4 + 15) / 16 * 16;
    return allocate(bytes);
}
int MemoryPool::keep(size_t block, Range range)
{
    live_bytes += range.bytes;
    peak_bytes = std::max(peak_bytes, live_bytes);
    if (reusable.empty())
    {
        {
            Item item = { block, range, true };
            items.push_back(item);
        }
        return int(items.size() - 1);
    }
    int id = reusable.back();
    reusable.pop_back();
    {
        Item item = { block, range, true };
        items[id] = item;
    }
    return id;
}
uint64_t MemoryPool::requirement(uint64_t capacity)
{
    std::map<uint64_t, uint64_t>::iterator known = requirements.find(capacity);
    if (known != requirements.end())
        return known->second;
    VkBufferCreateInfo desc = { };
    desc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    desc.size = capacity;
    desc.usage
        = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    desc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (ncnn::vkCreateBuffer(device->vkdevice(), &desc, 0, &buffer) != VK_SUCCESS)
    {
        ok = false;
        return 0;
    }
    VkMemoryRequirements req = { };
    ncnn::vkGetBufferMemoryRequirements(device->vkdevice(), buffer, &req);
    if (net_weights && device->info.support_VK_KHR_dedicated_allocation()
        && device->info.support_VK_KHR_get_memory_requirements2())
    {
        VkMemoryDedicatedRequirementsKHR use = { };
        use.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR;
        VkMemoryRequirements2KHR requirements2 = { };
        requirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2_KHR;
        requirements2.pNext = &use;
        VkBufferMemoryRequirementsInfo2KHR info = { };
        info.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2_KHR;
        info.buffer = buffer;
        device->vkGetBufferMemoryRequirements2KHR(device->vkdevice(), &info, &requirements2);
        dedicated[capacity] = use.requiresDedicatedAllocation || use.prefersDedicatedAllocation;
    }
    ncnn::vkDestroyBuffer(device->vkdevice(), buffer, 0);
    if (requirements.empty())
    {
        uint32_t type = transfer ? device->find_memory_index(req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                                 : device->find_memory_index(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (!transfer && device->info.type() == 1)
        {
            uint32_t unified = device->find_memory_index(
                req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            const VkPhysicalDeviceMemoryProperties& mem = device->info.physicalDeviceMemoryProperties();
            const uint32_t a = mem.memoryTypes[type].heapIndex, b = mem.memoryTypes[unified].heapIndex;
            if (!(a < b && mem.memoryHeaps[a].size > mem.memoryHeaps[b].size))
                type = unified;
        }
        local = device->is_device_local(type);
        mapped = device->is_mappable(type);
        host_cached = device->is_cached(type);
    }
    requirements[capacity] = req.size;
    return req.size;
}
static void mix_hash(uint64_t& hash, uint64_t value)
{
    const uint64_t fnv_prime = (uint64_t(1) << 40) + 435;
    hash = (hash ^ value) * fnv_prime;
}

uint64_t MemoryPool::state() const
{
    uint64_t hash = reserved_bytes;

    for (size_t h_index = 0; h_index < free_ranges.size(); ++h_index)
    {
        std::vector<MemoryPool::Range> const& h = free_ranges[h_index];

        mix_hash(hash, h.size());

        for (size_t r_index = 0; r_index < h.size(); ++r_index)
        {
            MemoryPool::Range const& r = h[r_index];

            mix_hash(hash, r.start);
            mix_hash(hash, r.bytes);
        }
    }

    for (size_t i_index = 0; i_index < staging_free.size(); ++i_index)
    {
        size_t i = staging_free[i_index];
        mix_hash(hash, staging_capacity[i]);
    }

    return hash;
}
int MemoryPool::allocate(uint64_t bytes)
{
    if (!ok || !bytes || bytes > std::numeric_limits<uint64_t>::max() - alignment)
    {
        ok = false;
        return -1;
    }
    largest_bytes = std::max(largest_bytes, bytes);
    if (transfer)
    {
        for (std::vector<size_t>::iterator it = staging_free.begin(); it != staging_free.end(); ++it)
        {
            size_t id = *it;
            if (staging_capacity[id] >= bytes && staging_capacity[id] * 192 / 256 <= bytes)
            {
                staging_free.erase(it);
                return keep(id, Range(0, staging_capacity[id]));
            }
        }
        reserved_bytes += requirement(bytes);
        if (!ok)
            return -1;
        size_t id = staging_capacity.size();
        staging_capacity.push_back(bytes);
        return keep(id, Range(0, bytes));
    }
    const uint64_t n = (bytes + alignment - 1) / alignment * alignment;
    size_t block = 0;

    for (size_t holes_index = 0; holes_index < free_ranges.size(); ++holes_index)
    {
        std::vector<MemoryPool::Range>& holes = free_ranges[holes_index];

        for (std::vector<MemoryPool::Range>::iterator it = holes.begin(); it != holes.end(); ++it)
        {
            if (it->bytes < n)
                continue;
            const Range part(it->start, n);
            it->start += n;
            it->bytes -= n;
            if (!it->bytes)
                holes.erase(it);
            return keep(block, part);
        }
        block++;
    }

    const uint64_t capacity = std::max(block_bytes, n);
    reserved_bytes += requirement(capacity);
    if (!ok)
        return -1;
    free_ranges.push_back(std::vector<Range>());
    if (n < capacity && (!net_weights || !dedicated[capacity]))
        free_ranges.back().push_back(Range(n, capacity - n));
    return keep(block, Range(0, n));
}
void MemoryPool::release(int id)
{
    if (id < 0 || size_t(id) >= items.size() || !items[id].live)
    {
        ok = false;
        return;
    }
    Item& a = items[id];
    a.live = false;
    live_bytes -= a.range.bytes;
    reusable.push_back(id);
    if (transfer)
    {
        staging_free.push_back(a.block);
        return;
    }
    std::vector<MemoryPool::Range>& holes = free_ranges[a.block];
    size_t left = holes.size(), right = holes.size();
    for (size_t i = 0; i < holes.size(); i++)
    {
        if (holes[i].start + holes[i].bytes == a.range.start)
            left = i;
        if (holes[i].start == a.range.start + a.range.bytes)
            right = i;
    }
    if (left < holes.size())
    {
        holes[left].bytes += a.range.bytes;
        if (right < holes.size())
        {
            holes[left].bytes += holes[right].bytes;
            holes.erase(holes.begin() + right);
        }
    }
    else if (right < holes.size())
    {
        holes[right].start = a.range.start;
        holes[right].bytes += a.range.bytes;
    }
    else if (!a.range.start)
        holes.insert(holes.begin(), a.range);
    else
        holes.push_back(a.range);
}
}
