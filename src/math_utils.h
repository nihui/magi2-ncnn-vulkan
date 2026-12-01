// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cfloat>
namespace magi2
{
inline bool finite_value(float x)
{
    return x >= -FLT_MAX && x <= FLT_MAX;
}
template <class T> T clamp_value(T x, T low, T high)
{
    return x < low ? low : x > high ? high : x;
}
}
