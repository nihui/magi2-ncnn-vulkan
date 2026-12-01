// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <stddef.h>

namespace magi2
{
template <class T, size_t N> struct Array
{
    T elements[N];
    bool operator<(const Array& other) const
    {
        return std::lexicographical_compare(begin(), end(), other.begin(), other.end());
    }
    T& operator[](size_t i)
    {
        return elements[i];
    }
    const T& operator[](size_t i) const
    {
        return elements[i];
    }
    size_t size() const
    {
        return N;
    }
    T* data()
    {
        return elements;
    }
    const T* data() const
    {
        return elements;
    }
    T* begin()
    {
        return elements;
    }
    const T* begin() const
    {
        return elements;
    }
    T* end()
    {
        return elements + N;
    }
    const T* end() const
    {
        return elements + N;
    }
};
}
