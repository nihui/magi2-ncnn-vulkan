// SPDX-License-Identifier: Apache-2.0
#include "preview_sequence.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace magi2
{
void PreviewSequence::append_token(Array<std::vector<int>, 3>& order, const float* bands, Source kind, int branch,
    int index, float t, float y, float x)
{
    int r = int(tokens.size());
    Token token = { kind, branch, index };
    tokens.push_back(token);
    int mod = kind == Reference ? 0 : kind == Figure ? 2 : int(kind);
    order[mod].push_back(r);
    float* dst = rope.row(r);
    const float coords[3] = { t, y, x };
    for (int axis = 0; axis < 3; axis++)
        for (int b = 0; b < 16; b++)
        {
            float a = coords[axis] * bands[b];
            dst[axis * 16 + b] = std::sin(a);
            dst[48 + axis * 16 + b] = std::cos(a);
        }
}

int PreviewSequence::build(int frames, int height, int width, int audio_length, int positive_length,
    int negative_length, int reference_height, int reference_width, const float* bands, int first_branch,
    int branch_count)
{
    if (first_branch < 0 || first_branch > 1 || branch_count < 1 || branch_count > 2 - first_branch)
        return -1;
    if (!bands || frames < 1 || width < 1 || height < 1 || audio_length < 1 || positive_length < 1
        || negative_length < 1 || reference_height < 0 || reference_width < 0
        || (reference_height == 0) != (reference_width == 0))
        return -1;
    int64_t spatial = int64_t(height) * width;
    if (spatial > INT_MAX / frames)
        return -1;
    int64_t refs = int64_t(reference_height) * reference_width;
    text_rows[0] = positive_length;
    text_rows[1] = negative_length;
    int64_t texts = 0;
    for (int b = first_branch; b < first_branch + branch_count; b++)
        texts += text_rows[b];
    const int64_t common = spatial * frames + audio_length + refs + (refs != 0);
    int64_t total = common * branch_count + texts;
    if (total > INT_MAX || total <= 0)
        return -1;
    video_rows = int(spatial * frames);
    reference_rows = int(refs);
    audio_rows = audio_length;
    conditional_rows = first_branch == 0 ? int(common + positive_length) : 0;
    tokens.clear();
    tokens.reserve(total);
    permutation.clear();
    permutation.reserve(total);
    rows[0] = branch_count * (video_rows + reference_rows);
    rows[1] = branch_count * audio_rows;
    rows[2] = int(texts) + branch_count * (refs != 0);
    rope.create(96, int(total));
    if (rope.empty())
        return -100;
    Array<std::vector<int>, 3> order;
    for (int g = 0; g < 3; g++)
        order[g].reserve(rows[g]);
    for (int branch = first_branch; branch < first_branch + branch_count; branch++)
    {
        for (int t = 0; t < frames; t++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    append_token(order, bands, Video, branch, (t * height + y) * width + x, float(t),
                        y - (height - 1) * .5f, x - (width - 1) * .5f);
        int ref_time = (audio_rows - 1) / 8 + 1;
        float scale = audio_rows == 1 ? 1.f : float(ref_time - 1) / float(audio_rows - 1);
        for (int t = 0; t < audio_rows; t++)
            append_token(order, bands, Audio, branch, t, t * scale, 0.f, 0.f);
        for (int t = 0; t < text_rows[branch]; t++)
            append_token(order, bands, Text, branch, t, text_rows[branch] == 1 ? -1.f : 0.f, 0.f, 0.f);
        if (reference_rows)
        {
            float ht = (reference_height - 1) * .5f, wt = (reference_width - 1) * .5f;
            append_token(order, bands, Figure, branch, 0, float(frames + 2), -1.f - ht, -1.f - wt);
            for (int y = 0; y < reference_height; y++)
                for (int x = 0; x < reference_width; x++)
                    append_token(
                        order, bands, Reference, branch, y * reference_width + x, float(frames + 2), y - ht, x - wt);
        }
    }

    for (size_t group_index = 0; group_index < order.size(); ++group_index)
    {
        const std::vector<int>& group = order[group_index];
        permutation.insert(permutation.end(), group.begin(), group.end());
    }

    return 0;
}

int PreviewSequence::gather(int modality, const std::vector<float>& video, const std::vector<float>& audio,
    const Array<ncnn::Mat, 2>& text, const ncnn::Mat& figure, const ncnn::Mat& image, ncnn::Mat& features) const
{
    if (modality < 0 || modality >= 3 || video.size() != size_t(48) * video_rows
        || audio.size() != size_t(audio_rows) * 64 || text[0].w != 5120 || text[1].w != 5120
        || text[0].h != text_rows[0] || text[1].h != text_rows[1]
        || (reference_rows && (figure.w != 5120 || image.c != 48 || image.w * image.h != reference_rows)))
        return -1;
    int channels = modality == 0 ? 48 : modality == 1 ? 64 : 5120;
    int base = modality == 0 ? 0 : modality == 1 ? rows[0] : rows[0] + rows[1];
    features.create(channels, rows[modality]);
    if (features.empty())
        return -100;
    for (int r = 0; r < features.h; r++)
    {
        const Token& t = tokens[permutation[base + r]];
        float* out = features.row(r);
        if (t.source == Video)
            for (int c = 0; c < 48; c++)
                out[c] = video[size_t(c) * video_rows + t.index];
        else if (t.source == Reference)
            for (int c = 0; c < 48; c++)
                out[c] = ((const float*)image.channel(c))[t.index];
        else if (t.source == Audio)
            memcpy(out, audio.data() + size_t(t.index) * 64, 64 * sizeof(float));
        else if (t.source == Text)
            memcpy(out, text[t.branch].row(t.index), 5120 * sizeof(float));
        else
            memcpy(out, figure.data, 5120 * sizeof(float));
    }
    return 0;
}
}
