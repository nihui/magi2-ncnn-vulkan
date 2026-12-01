// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <mat.h>
#include <stdint.h>

namespace magi2
{
uint64_t resample_workspace(int input_samples, int output_samples);
int resample_audio(const ncnn::Mat& input, int output_samples, ncnn::Mat& output);
}
