// src/speech/ear/ear_kernels.cu - see ear_kernels.cuh.
#include "ear_kernels.cuh"

#include "../launch.cuh"
#include "shape.hpp"

namespace basalt::speech {
namespace {

using ear::kBands, ear::kChannels, ear::kReach, ear::kWidth;

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// one channel's 3 x 3 taps over [times][bands] around (2 t, 2 b), zero outside; cell(t, b) reads one value
template <class Cell>
__device__ __forceinline__ float convolve(const float* taps, int t, int b, int times, int bands, Cell&& cell) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int st = 2 * t + i - 1;
        if (st < 0 || st >= times) continue;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int sb = 2 * b + j - 1;
            if (sb >= 0 && sb < bands) sum += taps[i * 3 + j] * cell(st, sb);
        }
    }
    return sum;
}

// a block an output cell, a thread a channel
__global__ void subsample_mel_k(const float* mel, int frames, const float* conv, const float* conv_bias, const float* depth,
                                const float* depth_bias, float* out) {
    const int t = blockIdx.y, b = blockIdx.x, c = threadIdx.x;
    float taps[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) taps[i] = conv[c * 9 + i];
    const float bias = conv_bias[c];
    const auto read = [&](int st, int sb) { return mel[(size_t) st * kBands + sb]; };
    const auto first = [&](int st, int sb) { return silu(bias + convolve(taps, st, sb, frames, kBands, read)); };
    out[((size_t) t * (kBands / 4) + b) * kChannels + c] =
        depth_bias[c] + convolve(depth + c * 9, t, b, (frames + 1) / 2, kBands / 2, first);
}

__global__ void subsample_depth_k(const float* x, int times, int bands, const float* in_bias, const float* depth,
                                  const float* depth_bias, float* out) {
    const int t = blockIdx.y, b = blockIdx.x, c = threadIdx.x;
    const float bias = in_bias[c];
    const auto read = [&](int st, int sb) { return silu(bias + x[((size_t) st * bands + sb) * kChannels + c]); };
    out[((size_t) t * (bands / 2) + b) * kChannels + c] = depth_bias[c] + convolve(depth + c * 9, t, b, times, bands, read);
}

}  // namespace

void subsample_mel(const float* mel, int frames, const float* conv, const float* conv_bias, const float* depth, const float* depth_bias,
                   float* out, void* stream) {
    subsample_mel_k<<<dim3(kBands / 4, (unsigned) (frames + 3) / 4), kChannels, 0, on(stream)>>>(mel, frames, conv, conv_bias, depth, depth_bias, out);
    check_launch("subsample_mel");
}
void subsample_depth(const float* x, int times, int bands, const float* in_bias, const float* depth, const float* depth_bias, float* out,
                     void* stream) {
    subsample_depth_k<<<dim3((unsigned) bands / 2, (unsigned) (times + 1) / 2), kChannels, 0, on(stream)>>>(x, times, bands, in_bias, depth, depth_bias, out);
    check_launch("subsample_depth");
}
void bias_silu(float* x, const float* bias, int T, void* stream) {
    each("bias_silu", (int64_t) T * kChannels, stream, [=] __device__(int64_t i) { x[i] = silu(x[i] + bias[i % kChannels]); });
}
void silu_gate(const float* gu, const float* bias, float* h, int T, int width, void* stream) {
    each("silu_gate", (int64_t) T * width, stream, [=] __device__(int64_t i) {
        const int64_t c = i % width, g = i / width * 2 * width + c;
        h[i] = silu(gu[g] + (bias ? bias[c] : 0.f)) * (gu[g + width] + (bias ? bias[width + c] : 0.f));
    });
}
void gated_reach(const float* g, const float* g_bias, const float* taps, const float* bias, float* out, int T, void* stream) {
    each("gated_reach", (int64_t) T * kWidth, stream, [=] __device__(int64_t i) {
        const int t = (int) (i / kWidth), c = (int) (i % kWidth);
        const float a_bias = g_bias[c], b_bias = g_bias[kWidth + c];
        float sum = bias[c];
#pragma unroll
        for (int k = 0; k < kReach; ++k) {
            const int s = t + k - kReach / 2;
            if (s < 0 || s >= T) continue;
            const float* row = g + (size_t) s * 2 * kWidth + c;
            sum += taps[c * kReach + k] * (row[0] + a_bias) / (1.f + expf(-(row[kWidth] + b_bias)));
        }
        out[i] = silu(sum);
    });
}

}  // namespace basalt::speech
