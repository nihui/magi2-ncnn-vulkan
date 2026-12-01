// SPDX-License-Identifier: Apache-2.0
#include "host_memory.h"
#include <algorithm>
#include <limits>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include "file_path.h"
#include "parse_number.h"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#else
#include <unistd.h>
#endif

namespace magi2
{
namespace
{
#if defined(__linux__)
bool read_number(const std::string& path, uint64_t& n)
{
    std::ifstream file(path.c_str());
    std::string value;
    if (!(file >> value))
        return false;
    return parse_number(value.data(), value.data() + value.size(), n);
}

struct Group
{
    std::string path;
    bool v2;
};

void apply_cgroup_limits(uint64_t& available)
{
    std::vector<Group> groups;
    std::ifstream membership("/proc/self/cgroup");
    std::string line;
    while (std::getline(membership, line))
    {
        size_t first = line.find(':'), last = line.find(':', first + 1);
        if (first == std::string::npos || last == std::string::npos)
            continue;
        std::string controllers = "," + line.substr(first + 1, last - first - 1) + ",";
        if (controllers == ",," || controllers.find(",memory,") != std::string::npos)
        {
            Group group = { line.substr(last + 1), controllers == ",," };
            groups.push_back(group);
        }
    }
    std::ifstream mounts("/proc/self/mountinfo");
    while (std::getline(mounts, line))
    {
        const size_t split = line.find(" - ");
        if (split == std::string::npos)
            continue;
        std::istringstream before(line.substr(0, split)), after(line.substr(split + 3));
        std::string id, parent, device, root, mount, type, source, options;
        before >> id >> parent >> device >> root >> mount;
        after >> type >> source >> options;

        for (size_t group_index = 0; group_index < groups.size(); ++group_index)
        {
            const Group& group = groups[group_index];

            if (group.v2 ? type != "cgroup2"
                         : (type != "cgroup" || ("," + options + ",").find(",memory,") == std::string::npos))
                continue;
            if (root != "/" && group.path != root && group.path.find(root + "/") != 0)
                continue;
            std::string current = mount;
            std::istringstream parts(group.path.substr(root == "/" ? 0 : root.size()));
            std::string part;
            while (std::getline(parts, part, '/'))
            {
                if (part.empty() || part == ".")
                    continue;
                if (part == "..")
                {
                    if (current != mount)
                        current = parent_path(current);
                }
                else
                    current += "/" + part;
            }
            for (;; current = parent_path(current))
            {
                uint64_t limit = 0, used = 0, reclaimable = 0;
                if (read_number(current + "/" + (group.v2 ? "memory.max" : "memory.limit_in_bytes"), limit)
                    && limit < (uint64_t(1) << 62)
                    && read_number(current + "/" + (group.v2 ? "memory.current" : "memory.usage_in_bytes"), used))
                {
                    std::ifstream stats((current + "/memory.stat").c_str());
                    std::string key;
                    uint64_t value;
                    while (stats >> key >> value)
                        if (key == "inactive_file" || (!group.v2 && key == "total_inactive_file"))
                            reclaimable = std::max(reclaimable, value);
                    const uint64_t working = used - std::min(used, reclaimable);
                    available = std::min(available, limit > working ? limit - working : uint64_t(0));
                }
                if (current == mount || current.empty() || current == "/")
                    break;
            }
        }
    }
}
#endif
bool available_host_memory(uint64_t& bytes)
{
#if defined(_WIN32)
    MEMORYSTATUSEX info = { };
    info.dwLength = sizeof(info);
    if (GlobalMemoryStatusEx(&info))
    {
        bytes = info.ullAvailPhys;
        return true;
    }
#elif defined(__APPLE__)
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t stats = { };
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    bool ok = host_page_size(host, &page) == KERN_SUCCESS
        && host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (ok)
    {
        bytes = (uint64_t(stats.free_count) + stats.inactive_count / 2) * page;
        return true;
    }
#elif defined(__linux__)
    std::ifstream info("/proc/meminfo");
    std::string line;
    while (std::getline(info, line))
    {
        if (line.compare(0, 13, "MemAvailable:") != 0)
            continue;
        std::istringstream field(line.substr(13));
        uint64_t kib = 0;
        if (!(field >> kib))
            break;
        bytes = kib * 1024;
        apply_cgroup_limits(bytes);
        return true;
    }
#elif defined(_SC_AVPHYS_PAGES)
    long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages >= 0 && page > 0)
    {
        bytes = uint64_t(pages) * page;
        return true;
    }
#endif
    return false;
}
}
int host_memory_budget(uint64_t requested, uint64_t& budget)
{
    uint64_t available = 0;
    if (!available_host_memory(available))
    {
        budget = requested;
        return budget ? 0 : -1;
    }
    budget = requested ? std::min(requested, available) : available;
    return budget ? 0 : -1;
}
}
