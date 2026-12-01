// SPDX-License-Identifier: Apache-2.0
#include "scheduler.h"
#include "math_utils.h"

#include <cmath>
#include <limits>

namespace magi2
{
void sample_noise(std::vector<float>& values, Random& engine)
{
    for (size_t i = 0; i < values.size(); i += 2)
    {
        const double u = (engine() + 0.5) / 4294967296.;
        const double angle = (engine() + 0.5) * (6.2831853071795864769 / 4294967296.);
        const double scale = std::sqrt(-2. * std::log(u));
        values[i] = float(scale * std::cos(angle));
        if (i + 1 < values.size())
            values[i + 1] = float(scale * std::sin(angle));
    }
}

namespace
{
float lambda(float s)
{
    return std::log(1.f - s) - std::log(s);
}

struct Update
{
    float ratio;
    float model;
    float rk;
    float history;
    float current;
};

Update coefficients(const std::vector<float>& sigmas, int from, bool second_order, bool corrector)
{
    float a = sigmas[from], b = sigmas[from + 1];
    float h = lambda(b) - lambda(a);
    float phi = expm1f(-h);
    Update u = { b / a, -(1.f - b) * phi, 1.f, 0.f, corrector ? 0.5f : 0.f };
    if (!second_order)
        return u;
    u.rk = (lambda(sigmas[from - 1]) - lambda(a)) / h;
    if (!corrector)
    {
        u.history = 0.5f;
        return u;
    }
    // Order-two UniC solves [1,1; rk,1] * rho = [b1,b2].
    float phi2 = phi / (-h) - 1.f;
    float b1 = phi2 / phi;
    float b2 = (phi2 / (-h) - 0.5f) * 2.f / phi;
    u.history = (b1 - b2) / (1.f - u.rk);
    u.current = b1 - u.history;
    return u;
}
}

int FlowUniPC::init(int steps, float shift)
{
    if (steps < 1 || !finite_value(shift) || shift <= 0.f)
        return -1;
    sigmas.resize(size_t(steps) + 1);
    timesteps.resize(steps);
    const double initial = double(0.999f);
    const double stride = -initial / steps;
    for (int i = 0; i < steps; i++)
    {
        double s = initial + stride * i;
        s = shift * s / (1. + (shift - 1.) * s);
        sigmas[i] = float(s);
        timesteps[i] = int(s * 1000.);
    }
    sigmas[steps] = 0.f;
    index = 0;
    previous.clear();
    older.clear();
    last_sample.clear();
    return 0;
}

int FlowUniPC::advance(std::vector<float>& sample, const std::vector<float>& conditional,
    const std::vector<float>& unconditional, float guidance)
{
    int steps = int(timesteps.size());
    size_t n = sample.size();
    if (n == 0 || index >= steps || conditional.size() != n || unconditional.size() != n
        || (index > 0 && previous.size() != n))
        return -1;
    std::vector<float> current(n);
    if (index == 0)
        last_sample.resize(n);
    bool correct = index > 0;
    Update c = { };
    if (correct)
        c = coefficients(sigmas, index - 1, index >= 2, true);
    // The last predictor is first order, so it never evaluates a history ratio at sigma zero.
    bool history = index > 0 && index + 1 < steps;
    Update p = coefficients(sigmas, index, history, false);
    for (size_t i = 0; i < n; i++)
    {
        float velocity = unconditional[i] + guidance * (conditional[i] - unconditional[i]);
        float m = sample[i] - sigmas[index] * velocity;
        current[i] = m;
        float x = sample[i];
        if (correct)
        {
            float extra = c.current * (m - previous[i]);
            if (index >= 2)
                extra += c.history * ((older[i] - previous[i]) / c.rk);
            x = (c.ratio * last_sample[i] + c.model * previous[i]) + c.model * extra;
        }
        last_sample[i] = x;
        float next = p.ratio * x + p.model * m;
        if (history)
            next += p.model * (p.history * ((previous[i] - m) / p.rk));
        sample[i] = next;
    }
    older.swap(previous);
    previous.swap(current);
    index++;
    return 0;
}
}
