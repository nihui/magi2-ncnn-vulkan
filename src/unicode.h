// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace magi2
{
namespace unicode
{
enum Category
{
    Other,
    Letter,
    Mark,
    Number,
    Separator
};
int decode(const char* text, size_t size, int& cp);
int encode(int cp, uint8_t out[4]);
Category category(int cp);
int combining_class(int cp);
int decompose(int cp, int out[4]);
int compose(int first, int second);
}
}
