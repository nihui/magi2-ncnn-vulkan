// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach_time.h>
#else
#include <time.h>
#endif
namespace magi2
{
inline double monotonic_ms()
{
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return double(counter.QuadPart) * 1000. / double(frequency.QuadPart);
#elif defined(__APPLE__)
    mach_timebase_info_data_t timebase;
    mach_timebase_info(&timebase);
    return double(mach_absolute_time()) * timebase.numer / timebase.denom / 1000000.;
#else
    timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return double(now.tv_sec) * 1000. + double(now.tv_nsec) / 1000000.;
#endif
}
}
