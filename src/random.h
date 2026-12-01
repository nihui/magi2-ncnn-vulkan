// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace magi2
{
// MT19937 with the standard single-word seed used by the sampler.
class Random
{
public:
    explicit Random(uint32_t seed)
        : index(624)
    {
        state[0] = seed;
        for (unsigned i = 1; i < 624; ++i)
            state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
    }
    uint32_t operator()()
    {
        if (index == 624)
        {
            for (unsigned i = 0; i < 624; ++i)
            {
                uint32_t y = (state[i] & 0x80000000u) | (state[(i + 1) % 624] & 0x7fffffffu);
                state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
            }
            index = 0;
        }
        uint32_t y = state[index++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }

private:
    uint32_t state[624];
    unsigned index;
};
}
