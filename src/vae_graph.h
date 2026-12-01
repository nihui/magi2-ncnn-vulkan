// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "array.h"
#include "memory_pool.h"
#include <string>
#include <vector>

namespace magi2
{
struct TileMemory
{
    TileMemory()
        : activations(0)
        , staging(0)
        , live(0)
        , largest(0)
        , staging_local(false)
    {
    }

    uint64_t activations, staging, live, largest;
    bool staging_local;
};
class VaeGraph
{
public:
    VaeGraph()
        : latent(-1)
        , marker(-1)
        , output(-1)
    {
    }

    int load(const std::string& path, const std::string& input, const std::string& result,
        const std::string& flag = std::string());

protected:
    enum Kind
    {
        Input,
        Split,
        Pad,
        Conv,
        Norm,
        Add,
        Rearrange,
        Conv2,
        Deconv,
        Depthwise,
        Normalize,
        Swish,
        Attention,
        Scale,
        Snake
    };
    struct Op
    {
        Op()
            : args()
            , present(0)
        {
        }

        Kind kind;
        std::vector<int> bottom, top;
        Array<int, 25> args;
        uint32_t present;
        int param(int k, int fallback) const
        {
            return present & (1u << k) ? args[k] : fallback;
        }
    };
    std::vector<Op> ops;
    std::vector<int> producer;
    int latent, marker, output;
};
}
