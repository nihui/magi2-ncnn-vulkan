// SPDX-License-Identifier: Apache-2.0
#include "image_io.h"
#include "jpeg_image.h"
#include "math_utils.h"
#include "png_image.h"
#include "webp_image.h"

#include "file_path.h"
#include "scoped_ptr.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace magi2
{
namespace
{
uint16_t read_u16(const unsigned char* p, bool little)
{
    return little ? uint16_t(p[0] | p[1] << 8) : uint16_t(p[0] << 8 | p[1]);
}

uint32_t read_u32(const unsigned char* p, bool little)
{
    const uint32_t a = read_u16(p, little);
    const uint32_t b = read_u16(p + 2, little);
    return little ? (a | b << 16) : (a << 16 | b);
}

int exif_orientation(const unsigned char* data, size_t size)
{
    if (size >= 6 && memcmp(data, "Exif\0\0", 6) == 0)
    {
        data += 6;
        size -= 6;
    }
    if (size < 8 || (memcmp(data, "II", 2) && memcmp(data, "MM", 2)))
        return 1;
    const bool little = data[0] == 'I';
    if (read_u16(data + 2, little) != 42)
        return 1;
    const size_t ifd = read_u32(data + 4, little);
    if (ifd < 8 || ifd > size - 2)
        return 1;
    const unsigned count = read_u16(data + ifd, little);
    if (count > (size - ifd - 2) / 12)
        return 1;
    const unsigned char* entry = data + ifd + 2;
    for (unsigned i = 0; i < count; i++, entry += 12)
    {
        if (read_u16(entry, little) == 0x0112 && read_u16(entry + 2, little) == 3 && read_u32(entry + 4, little) == 1)
        {
            const int orientation = read_u16(entry + 8, little);
            return orientation >= 1 && orientation <= 8 ? orientation : 1;
        }
    }
    return 1;
}

int image_orientation(const unsigned char* bytes, size_t size)
{
    if (size >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8)
    {
        size_t offset = 2;
        while (size - offset >= 4 && bytes[offset++] == 0xff)
        {
            while (offset < size && bytes[offset] == 0xff)
                offset++;
            if (size - offset < 3)
                break;
            const unsigned marker = bytes[offset++];
            if (marker == 0xda || marker == 0xd9)
                break;
            if (marker == 1 || (marker >= 0xd0 && marker <= 0xd7))
                continue;
            const size_t length = read_u16(bytes + offset, false);
            if (length < 2 || length > size - offset)
                break;
            if (marker == 0xe1 && length >= 8 && !memcmp(bytes + offset + 2, "Exif\0\0", 6))
                return exif_orientation(bytes + offset + 2, length - 2);
            offset += length;
        }
        return 1;
    }

    const bool png = size >= 8 && png_sig_cmp(bytes, 0, 8) == 0;
    if (!png && (size < 12 || memcmp(bytes, "RIFF", 4) || memcmp(bytes + 8, "WEBP", 4)))
        return 1;
    size_t offset = png ? 8 : 12;
    while (size - offset >= 8)
    {
        const unsigned char* chunk = bytes + offset;
        const size_t length = read_u32(chunk + (png ? 0 : 4), !png);
        const size_t padding = png ? 4 : length % 2;
        offset += 8;
        if (length > size - offset || padding > size - offset - length)
            break;
        if (!memcmp(chunk + (png ? 4 : 0), png ? "eXIf" : "EXIF", 4))
            return exif_orientation(bytes + offset, length);
        offset += length + padding;
    }
    return 1;
}

bool image_size(const uint8_t* bytes, size_t size, int& width, int& height)
{
    if (size >= 24 && !png_sig_cmp(bytes, 0, 8))
    {
        width = static_cast<int>(png_get_uint_32(bytes + 16));
        height = static_cast<int>(png_get_uint_32(bytes + 20));
        return width > 0 && height > 0;
    }
    if (size >= 12 && WebPGetInfo(bytes, size, &width, &height))
        return width > 0 && height > 0;
    if (size < 2 || bytes[0] != 0xff || bytes[1] != 0xd8)
        return false;

    jpeg_decompress_struct decoder = { };
    safe_jpeg_error_mgr error = { };
    decoder.err = jpeg_std_error(&error.pub);
    decoder.err->error_exit = safe_jpeg_error_exit;
    decoder.err->emit_message = safe_jpeg_emit_message;
    decoder.err->output_message = safe_jpeg_output_message;
    volatile bool created = false;
    if (setjmp(error.setjmp_buffer))
    {
        if (created)
            jpeg_destroy_decompress(&decoder);
        return false;
    }
    jpeg_create_decompress(&decoder);
    created = true;
    jpeg_mem_src(&decoder, bytes, static_cast<unsigned long>(size));
    const bool ok = jpeg_read_header(&decoder, TRUE) == JPEG_HEADER_OK;
    width = static_cast<int>(decoder.image_width);
    height = static_cast<int>(decoder.image_height);
    jpeg_destroy_decompress(&decoder);
    return ok && width > 0 && height > 0;
}

double sinc(double x)
{
    const double angle = 3.14159265358979323846 * x;
    return x == 0.0 ? 1.0 : std::sin(angle) / angle;
}

double lanczos(double x)
{
    return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

const int kResizePrecision = 22;

struct Weights
{
    int start;
    std::vector<int> coefficients;
};

std::vector<Weights> make_weights(int source, int target, int radius, double (*filter)(double))
{
    const double scale = (double)source / target;
    const double filter_scale = std::max(1.0, scale);
    const double support = radius * filter_scale;
    std::vector<Weights> result(target);
    for (int i = 0; i < target; i++)
    {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, (int)(center - support + 0.5));
        const int last = std::min(source, (int)(center + support + 0.5));
        std::vector<double> values(last - first);
        double sum = 0;
        for (int j = first; j < last; j++)
        {
            const double value = filter(std::abs((j - center + 0.5) / filter_scale));
            values[j - first] = value;
            sum += value;
        }
        result[i].start = first;

        for (size_t value_index = 0; value_index < values.size(); ++value_index)
        {
            double value = values[value_index];
            result[i].coefficients.push_back((int)lround(value / sum * (1 << kResizePrecision)));
        }
    }
    return result;
}

// One coefficient vector per destination pixel, and one temporary double array.
uint64_t resize_workspace(int source, int target)
{
    if (source == target)
        return 0;
    const uint64_t taps = std::min<uint64_t>(source, 6 * ((uint64_t(source) + target - 1) / target) + 1);
    uint64_t capacity = 1;
    while (capacity < taps)
        capacity *= 2;
    return uint64_t(target) * (sizeof(Weights) + capacity * sizeof(int)) + taps * sizeof(double);
}

uint64_t resize_peak(int w, int h, int out_w, int out_h)
{
    const uint64_t input = uint64_t(w) * h * 3;
    const uint64_t horizontal = w == out_w ? 0 : uint64_t(out_w) * h * 3;
    const uint64_t vertical = h == out_h ? 0 : uint64_t(out_w) * out_h * 3;
    return input + horizontal + std::max(resize_workspace(w, out_w), vertical + resize_workspace(h, out_h));
}

ncnn::Mat resize_axis(const ncnn::Mat& image, int length, bool horizontal, int radius, double (*filter)(double))
{
    const int source = horizontal ? image.w : image.h;
    if (source == length)
        return image;
    const std::vector<Weights> weights = make_weights(source, length, radius, filter);
    ncnn::Mat out(horizontal ? length : image.w, horizontal ? image.h : length, (size_t)3, 3);
    if (out.empty())
    {
        return ncnn::Mat();
    }
    const unsigned char* src = static_cast<const unsigned char*>(image.data);
    unsigned char* dst = static_cast<unsigned char*>(out.data);
    for (int y = 0; y < out.h; y++)
        for (int x = 0; x < out.w; x++)
        {
            const Weights& w = weights[horizontal ? x : y];
            const int step = horizontal ? 3 : 3 * image.w;
            const size_t offset = ((size_t)(horizontal ? y : w.start) * image.w + (horizontal ? w.start : x)) * 3;
            for (int c = 0; c < 3; c++)
            {
                int sum = 1 << (kResizePrecision - 1);
                for (size_t i = 0; i < w.coefficients.size(); i++)
                    sum += src[offset + i * step + c] * w.coefficients[i];
                dst[((size_t)y * out.w + x) * 3 + c] = (unsigned char)clamp_value(sum >> kResizePrecision, 0, 255);
            }
        }
    return out;
}

ncnn::Mat resize(const ncnn::Mat& image, int width, int height, int radius, double (*filter)(double))
{
    if (image.empty() || image.elemsize != 3 || image.elempack != 3 || width < 1 || height < 1 || width > 32768
        || height > 32768)
    {
        return ncnn::Mat();
    }
    ncnn::Mat horizontal = resize_axis(image, width, true, radius, filter);
    if (horizontal.empty())
        return ncnn::Mat();
    return resize_axis(horizontal, height, false, radius, filter);
}
}

static ncnn::Mat load_rgb_image(const std::string& path, uint64_t ram_budget)
{
    std::ifstream file(native_path(path).c_str(), std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size < 8 || size > std::numeric_limits<int>::max())
    {
        return ncnn::Mat();
    }
    if (ram_budget && uint64_t(size) > ram_budget)
        return ncnn::Mat();
    file.seekg(0);
    std::vector<uint8_t> data((size_t)size);
    if (!file.read(reinterpret_cast<char*>(data.data()), size))
    {
        return ncnn::Mat();
    }
    int expected_w = 0, expected_h = 0;
    if (!image_size(data.data(), data.size(), expected_w, expected_h) || expected_w > 32768 || expected_h > 32768)
    {
        return ncnn::Mat();
    }
    // Decoder planes, decoded RGBA and the packed RGB destination can overlap.
    const uint64_t pixels = uint64_t(expected_w) * expected_h;
    if (ram_budget && uint64_t(size) + pixels * 11 > ram_budget)
        return ncnn::Mat();
    int w = 0, h = 0, channels = 0;
    unsigned char* image = 0;
    const uint8_t* bytes = data.data();
    if (png_sig_cmp(bytes, 0, 8) == 0)
        image = png_load(bytes, (int)size, &w, &h, &channels);
    else if (bytes[0] == 0xff && bytes[1] == 0xd8)
        image = jpeg_load(bytes, (int)size, &w, &h, &channels);
    else if (size >= 12 && std::memcmp(bytes, "RIFF", 4) == 0 && std::memcmp(bytes + 8, "WEBP", 4) == 0)
        image = webp_load(bytes, (int)size, &w, &h, &channels);
    struct FreeImage
    {
        unsigned char* data;
        ~FreeImage()
        {
            std::free(data);
        }
    } decoded = { image };
    if (!decoded.data || w <= 0 || h <= 0 || w > 32768 || h > 32768 || (channels != 3 && channels != 4))
    {
        return ncnn::Mat();
    }
    const int orientation = image_orientation(bytes, data.size());
    const bool transpose = orientation >= 5;
    ncnn::Mat result(transpose ? h : w, transpose ? w : h, (size_t)3, 3);
    if (result.empty())
        return ncnn::Mat();
    if (orientation == 1 && channels == 3)
    {
        std::memcpy(result.data, decoded.data, (size_t)w * h * 3);
        return result;
    }

    // Apply the EXIF display orientation while copying to the encoder's packed RGB input.
    const bool flip_x = orientation == 2 || orientation == 3 || orientation == 6 || orientation == 7;
    const bool flip_y = orientation == 3 || orientation == 4 || orientation == 7 || orientation == 8;
    for (int y = 0; y < result.h; y++)
    {
        unsigned char* row = result.row<unsigned char>(y);
        const int sy = flip_y ? result.h - 1 - y : y;
        for (int x = 0; x < result.w; x++)
        {
            const int sx = flip_x ? result.w - 1 - x : x;
            const size_t pixel = transpose ? (size_t)sx * w + sy : (size_t)sy * w + sx;
            std::memcpy(row + 3 * x, decoded.data + pixel * channels, 3);
        }
    }
    return result;
}

ncnn::Mat resize_video_height(const ncnn::Mat& image, int height)
{
    if (image.empty() || image.dims != 2 || image.elemsize != 3u || height <= 0)
        return ncnn::Mat();
    if (image.h == height)
        return image;
    ncnn::Mat out(image.w, height, size_t(3), 3);
    if (out.empty())
        return ncnn::Mat();
    // MAGI resizes the quantized RGB frames in [0,1] using half-pixel bilinear coordinates.
    const float scale = float(image.h) / height;
    for (int y = 0; y < height; y++)
    {
        const float pos = std::max(0.f, float(double(scale) * (y + .5) - .5));
        const int top = std::min(int(pos), image.h - 1);
        const float t = pos - top;
        const unsigned char* a = image.row<const unsigned char>(top);
        const unsigned char* b = image.row<const unsigned char>(std::min(top + 1, image.h - 1));
        unsigned char* row = out.row<unsigned char>(y);
        for (int x = 0; x < image.w * 3; x++)
        {
            const float bottom = t * (b[x] / 255.f);
            // Round the blend once to FP32 on all targets.
            const float value = float(double(1.f - t) * (a[x] / 255.f) + bottom);
            row[x] = static_cast<unsigned char>(clamp_value(value, 0.f, 1.f) * 255.f);
        }
    }
    return out;
}

int load_reference_image(
    const std::string& path, int video_width, int video_height, uint64_t ram_budget, ncnn::Mat& rgb)
{
    ncnn::Mat image = load_rgb_image(path, ram_budget);
    if (image.empty() || video_width < 32 || video_height < 32)
        return -1;
    const int edge = std::max(video_width, video_height);
    const int w = image.w >= image.h ? edge : int(int64_t(image.w) * edge / image.h);
    const int h = image.h >= image.w ? edge : int(int64_t(image.h) * edge / image.w);
    if (w < 32 || h < 32)
        return -1;
    const double scale = std::min(double(w) / image.w, double(h) / image.h);
    const int sw = std::max(1, int(nearbyint(image.w * scale)));
    const int sh = std::max(1, int(nearbyint(image.h * scale)));
    const int aw = w / 32 * 32, ah = h / 32 * 32;
    if (ram_budget)
    {
        const uint64_t canvas_bytes = uint64_t(w) * h * 3;
        const uint64_t pad = (sw == w && sh == h) ? canvas_bytes : canvas_bytes + uint64_t(sw) * sh * 3;
        const uint64_t peak = std::max(std::max(resize_peak(image.w, image.h, sw, sh), pad),
            std::max(resize_peak(w, h, aw, ah), uint64_t(aw) * ah * 15));
        if (peak > ram_budget)
            return -100;
    }
    ncnn::Mat resized = resize(image, sw, sh, 3, lanczos);
    image.release();
    if (resized.empty())
        return -1;
    ncnn::Mat canvas = resized;
    if (sw != w || sh != h)
    {
        canvas.create(w, h, (size_t)3, 3);
        if (canvas.empty())
            return -100;
        memset(canvas.data, 255, size_t(w) * h * 3);
        for (int y = 0; y < sh; y++)
            memcpy(canvas.row<unsigned char>((h - sh) / 2 + y) + (w - sw) / 2 * 3, resized.row<unsigned char>(y),
                size_t(sw) * 3);
    }
    resized.release();
    ncnn::Mat aligned = resize(canvas, aw, ah, 3, lanczos);
    canvas.release();
    if (aligned.empty())
        return -1;
    rgb.create(aligned.w, aligned.h, 3);
    if (rgb.empty())
        return -100;
    for (int c = 0; c < 3; c++)
    {
        float* out = rgb.channel(c);
        for (int y = 0; y < rgb.h; y++)
        {
            unsigned char const* row = aligned.row<unsigned char>(y);
            for (int x = 0; x < rgb.w; x++)
            {
                // The upstream image processor casts normalized RGB to BF16
                // before Wan receives it as an FP32 tensor.
                float v = (row[3 * x + c] / 255.f) * 2.f - 1.f;
                uint32_t u;
                memcpy(&u, &v, 4);
                u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                memcpy(out++, &u, 4);
            }
        }
    }
    return 0;
}
}
