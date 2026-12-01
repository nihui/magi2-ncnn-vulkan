// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace magi2
{
int host_memory_budget(uint64_t requested, uint64_t& budget);
}
