// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <limits.h>
#include <limits>
#include <stdint.h>
namespace magi2
{
template <class T> bool parse_number(const char* begin, const char* end, T& value)
{
    if (begin == end)
        return false;
    const bool negative = *begin == '-';
    if (negative && (!std::numeric_limits<T>::is_signed || ++begin == end))
        return false;
    const uint64_t limit = uint64_t((std::numeric_limits<T>::max)()) + (negative ? 1u : 0u);
    uint64_t result = 0;
    for (; begin != end; ++begin)
    {
        if (*begin < '0' || *begin > '9')
            return false;
        const unsigned digit = *begin - '0';
        if (result > (limit - digit) / 10)
            return false;
        result = result * 10 + digit;
    }
    value = negative && result == limit ? (std::numeric_limits<T>::min)()
        : negative                      ? T(-static_cast<int64_t>(result))
                                        : T(result);
    return true;
}
}
