// SPDX-License-Identifier: Apache-2.0
#include "resample.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <new>

namespace magi2
{
namespace
{
typedef std::complex<float> Complex;
const double pi = 3.14159265358979323846;

Complex rotation(double angle)
{
    return Complex(float(std::cos(angle)), float(std::sin(angle)));
}

int first_factor(int n)
{
    if (n % 2 == 0)
        return 2;
    for (int p = 3; p <= n / p; p += 2)
        if (n % p == 0)
            return p;
    return n;
}

int largest_factor(int n)
{
    int last = 1;
    while (n > 1)
    {
        last = first_factor(n);
        n /= last;
    }
    return last;
}

Complex sample(const float* input, size_t i)
{
    return Complex(input[2 * i], input[2 * i + 1]);
}

Complex sample(const Complex* input, size_t i)
{
    return input[i];
}

// Decimate by the smallest factor, then combine the interleaved transforms.
// Each stage shares one table of roots and a scratch row of at most one radix.
template <class T>
void transform(const T* input, size_t start, int stride, int count, Complex* out, const Complex* roots, Complex* row)
{
    if (count == 1)
    {
        *out = sample(input, start);
        return;
    }
    const int radix = first_factor(count), block = count / radix;
    const int total = stride * count;
    for (int r = 0; r < radix; r++)
        transform(input, start + r * stride, stride * radix, block, out + r * block, roots, row);

    for (int j = 0; j < block; j++)
    {
        if (radix == 2)
        {
            const Complex a = out[j], b = out[j + block] * roots[j * stride];
            out[j] = a + b;
            out[j + block] = a - b;
            continue;
        }
        for (int r = 0; r < radix; r++)
            row[r] = out[j + r * block];
        for (int k = j; k < count; k += block)
        {
            const int step = k * stride;
            int phase = 0;
            Complex sum = row[0];
            for (int r = 1; r < radix; r++)
            {
                phase += step;
                if (phase >= total)
                    phase -= total;
                sum += row[r] * roots[phase];
            }
            out[k] = sum;
        }
    }
}

void set_roots(Complex* roots, int n, int sign)
{
    for (int i = 0; i < n; i++)
        roots[i] = rotation(sign * (2 * pi / n) * i);
}

// Convert the FFT of interleaved even/odd samples to a one-sided real
// spectrum, or undo that conversion before the inverse FFT.
void real_spectrum(Complex* bins, int half, bool inverse)
{
    if (inverse)
        bins[0] = .5f * Complex(bins[0].real() + bins[half].real(), bins[0].real() - bins[half].real());
    else
    {
        const Complex z = bins[0];
        bins[0] = z.real() + z.imag();
        bins[half] = z.real() - z.imag();
    }
    for (int k = 1; k <= half / 2; k++)
    {
        const Complex a = bins[k], b = std::conj(bins[half - k]);
        const Complex even = .5f * (a + b);
        const Complex turn = rotation((inverse ? 1 : -1) * (pi / half) * k);
        const Complex odd = Complex(0, inverse ? .5f : -.5f) * turn * (a - b);
        bins[k] = even + odd;
        bins[half - k] = std::conj(even - odd);
    }
}
}

uint64_t resample_workspace(int input, int output)
{
    if (input <= 0 || output <= 0 || (input & 1) || (output & 1))
        return 0;
    const int a = input / 2, b = output / 2, n = std::max(a, b);
    // One-sided spectrum, roots, inverse transform output and butterfly scratch.
    return (uint64_t(n) * 2 + 1 + b + std::max(largest_factor(a), largest_factor(b))) * sizeof(Complex);
}

int resample_audio(const ncnn::Mat& input, int output_samples, ncnn::Mat& output)
{
    if (input.dims != 1 || input.elembits() != 32 || input.elempack != 1)
        return -1;
    const uint64_t bytes = resample_workspace(input.w, output_samples);
    if (!bytes)
        return -1;
    if (bytes > (std::numeric_limits<size_t>::max)())
        return -100;
    ncnn::Mat result(output_samples);
    if (result.empty())
        return -100;
    Complex* bins = new (std::nothrow) Complex[size_t(bytes / sizeof(Complex))];
    if (!bins)
        return -100;
    const int a = input.w / 2, b = output_samples / 2, n = std::max(a, b);
    Complex* roots = bins + n + 1;
    Complex* time = roots + n;
    Complex* row = time + b;
    set_roots(roots, a, -1);
    transform(static_cast<const float*>(input.data), 0, 1, a, bins, roots, row);
    real_spectrum(bins, a, false);

    // The Nyquist bin represents both frequency signs at the shorter length.
    if (b < a)
        bins[b] = 2.f * bins[b].real();
    if (b > a)
    {
        bins[a] = .5f * bins[a].real();
        std::fill(bins + a + 1, bins + b + 1, Complex());
    }
    real_spectrum(bins, b, true);
    set_roots(roots, b, 1);
    transform(bins, 0, 1, b, time, roots, row);
    float* dst = result;
    const float scale = 1.f / a;
    for (int k = 0; k < b; k++)
    {
        dst[2 * k] = time[k].real() * scale;
        dst[2 * k + 1] = time[k].imag() * scale;
    }
    delete[] bins;
    output = result;
    return 0;
}
}
