// SPDX-License-Identifier: Apache-2.0
#include "unicode.h"
#include <algorithm>

namespace magi2
{
namespace unicode
{
namespace
{
struct PropertyRange
{
    int last;
    unsigned char category, combining;
};
struct Decomposition
{
    int code;
    unsigned short offset;
    unsigned char length;
};
struct Composition
{
    int first, second, result;
};
#include "unicode/data.h"

struct BeforeCode
{
    bool operator()(const PropertyRange& p, int cp) const
    {
        return p.last < cp;
    }
    bool operator()(const Decomposition& d, int cp) const
    {
        return d.code < cp;
    }
};
struct BeforePair
{
    bool operator()(const Composition& a, const Composition& b) const
    {
        return a.first < b.first || (a.first == b.first && a.second < b.second);
    }
};
template <class T, size_t N> const T* array_end(const T (&a)[N])
{
    return a + N;
}

const int hangul = 0xac00, leading = 0x1100, vowel = 0x1161, trailing = 0x11a7;
const int vowels = 21, tails = 28, syllables = 19 * vowels * tails;
}

int decode(const char* text, size_t size, int& cp)
{
    if (!size)
        return -1;
    const unsigned char* s = reinterpret_cast<const unsigned char*>(text);
    const int first = s[0];
    if (first < 0x80)
    {
        cp = first;
        return 1;
    }
    if (first < 0xc2 || first > 0xf4)
        return -1;
    int length = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    if (size < size_t(length))
        return -1;
    cp = first & (0x7f >> length);
    for (int i = 1; i < length; i++)
    {
        if ((s[i] & 0xc0) != 0x80)
            return -1;
        cp = (cp << 6) | (s[i] & 0x3f);
    }
    if ((length == 3 && cp < 0x800) || (length == 4 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
        return -1;
    return length;
}

int encode(int cp, uint8_t out[4])
{
    if (cp < 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
        return 0;
    if (cp < 0x80)
    {
        out[0] = uint8_t(cp);
        return 1;
    }
    const int n = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    for (int i = n - 1; i > 0; i--)
    {
        out[i] = uint8_t(0x80 | (cp & 0x3f));
        cp >>= 6;
    }
    out[0] = uint8_t((n == 2 ? 0xc0 : n == 3 ? 0xe0 : 0xf0) | cp);
    return n;
}

Category category(int cp)
{
    return Category(std::lower_bound(properties, array_end(properties), cp, BeforeCode())->category);
}

int combining_class(int cp)
{
    return std::lower_bound(properties, array_end(properties), cp, BeforeCode())->combining;
}

int decompose(int cp, int out[4])
{
    const int i = cp - hangul;
    if (i >= 0 && i < syllables)
    {
        out[0] = leading + i / (vowels * tails);
        out[1] = vowel + i / tails % vowels;
        if (!(i % tails))
            return 2;
        out[2] = trailing + i % tails;
        return 3;
    }
    const Decomposition* end = array_end(decompositions);
    const Decomposition* d = std::lower_bound(decompositions, end, cp, BeforeCode());
    if (d == end || d->code != cp)
    {
        out[0] = cp;
        return 1;
    }
    std::copy(scalars + d->offset, scalars + d->offset + d->length, out);
    return d->length;
}

int compose(int first, int second)
{
    if (first >= leading && first < leading + 19 && second >= vowel && second < vowel + vowels)
        return hangul + ((first - leading) * vowels + second - vowel) * tails;
    const int i = first - hangul;
    if (i >= 0 && i < syllables && i % tails == 0 && second > trailing && second < trailing + tails)
        return first + second - trailing;
    const Composition key = { first, second, 0 };
    const Composition* end = array_end(compositions);
    const Composition* p = std::lower_bound(compositions, end, key, BeforePair());
    return p != end && p->first == first && p->second == second ? p->result : -1;
}
}
}
