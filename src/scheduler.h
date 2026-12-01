// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "random.h"
#include <vector>

namespace magi2
{
void sample_noise(std::vector<float>& values, Random& engine);

class FlowUniPC
{
public:
    FlowUniPC()
        : index(0)
    {
    }

    int init(int steps, float shift);
    int timestep(int step) const
    {
        return timesteps[step];
    }
    float sigma(int step) const
    {
        return sigmas[step];
    }
    int advance(std::vector<float>& sample, const std::vector<float>& conditional,
        const std::vector<float>& unconditional, float guidance);

private:
    int index;
    std::vector<float> sigmas;
    std::vector<int> timesteps;
    std::vector<float> last_sample;
    std::vector<float> previous;
    std::vector<float> older;
};
}
