// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "array.h"
#include <mat.h>
#include <vector>

namespace magi2
{
struct PreviewSequence
{
    PreviewSequence()
        : conditional_rows(0)
        , video_rows(0)
        , audio_rows(0)
        , reference_rows(0)
    {
    }

    enum Source
    {
        Video,
        Audio,
        Text,
        Figure,
        Reference
    };
    struct Token
    {
        Source source;
        int branch;
        int index;
    };
    std::vector<Token> tokens;
    std::vector<int> permutation;
    Array<int, 3> rows;
    Array<int, 2> text_rows;
    int conditional_rows;
    int video_rows;
    int audio_rows;
    int reference_rows;
    ncnn::Mat rope;

    int build(int frames, int height, int width, int audio_length, int positive_length, int negative_length,
        int reference_height, int reference_width, const float* bands, int first_branch = 0, int branch_count = 2);
    int gather(int modality, const std::vector<float>& video, const std::vector<float>& audio,
        const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure, const ncnn::Mat& image, ncnn::Mat& features) const;

private:
    void append_token(Array<std::vector<int>, 3>& order, const float* bands, Source kind, int branch, int index,
        float t, float y, float x);
};
}
