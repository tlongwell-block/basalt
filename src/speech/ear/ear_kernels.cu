// src/speech/ear/ear_kernels.cu - see ear_kernels.cuh.
#include "ear_kernels.cuh"

#include <cuda_runtime.h>

#include "basalt/throw.hpp"
#include "shape.hpp"

namespace basalt::speech {
namespace {

using ear::kBands, ear::kChannels, ear::kReach;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw_runtime("speech: %s: %s", what, cudaGetErrorString(e));
}
unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }
cudaStream_t on(void* s) { return (cudaStream_t) s; }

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

__global__ void bias_silu_k(float* x, const float* bias, int64_t n, int cols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] + bias[i % cols]);
}

__global__ void silu_gate_k(const float* gu, const float* bias, float* h, int64_t n, int width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i % width, g = i / width * 2 * width + c;
    h[i] = silu(gu[g] + (bias ? bias[c] : 0.f)) * (gu[g + width] + (bias ? bias[width + c] : 0.f));
}

__global__ void gated_reach_k(const float* g, const float* g_bias, const float* taps, const float* bias, float* out, int T, int width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * width) return;
    const int t = (int) (i / width), c = (int) (i % width);
    const float a_bias = g_bias[c], b_bias = g_bias[width + c];
    float sum = bias[c];
#pragma unroll
    for (int k = 0; k < kReach; ++k) {
        const int s = t + k - kReach / 2;
        if (s < 0 || s >= T) continue;
        const float* row = g + (size_t) s * 2 * width + c;
        sum += taps[c * kReach + k] * (row[0] + a_bias) / (1.f + expf(-(row[width] + b_bias)));
    }
    out[i] = silu(sum);
}

// one block: each thread's best of its share, then each warp's, then the block's
__global__ void __launch_bounds__(256) best_token_k(const float* logits, int n, int* token) {
    __shared__ float top[8];
    __shared__ int where[8];
    float best = -INFINITY;
    int at = n;
    const auto take = [&](float v, int c) {
        if (v > best || (v == best && c < at)) { best = v; at = c; }
    };
    for (int c = threadIdx.x; c < n; c += 256) take(logits[c], c);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, best, o);
        const int c = __shfl_xor_sync(0xffffffffu, at, o);
        take(v, c);
    }
    if ((threadIdx.x & 31) == 0) { top[threadIdx.x >> 5] = best; where[threadIdx.x >> 5] = at; }
    __syncthreads();
    if (threadIdx.x) return;
#pragma unroll
    for (int w = 1; w < 8; ++w) take(top[w], where[w]);
    *token = at;
}

}  // namespace

void subsample_mel(const float* mel, int frames, const float* conv, const float* conv_bias, const float* depth, const float* depth_bias,
                   float* out, void* stream) {
    subsample_mel_k<<<dim3(kBands / 4, (unsigned) (frames + 3) / 4), kChannels, 0, on(stream)>>>(mel, frames, conv, conv_bias, depth, depth_bias, out);
    check("subsample_mel");
}
void subsample_depth(const float* x, int times, int bands, const float* in_bias, const float* depth, const float* depth_bias, float* out,
                     void* stream) {
    subsample_depth_k<<<dim3((unsigned) bands / 2, (unsigned) (times + 1) / 2), kChannels, 0, on(stream)>>>(x, times, bands, in_bias, depth, depth_bias, out);
    check("subsample_depth");
}
void bias_silu(float* x, const float* bias, int T, int cols, void* stream) {
    const int64_t n = (int64_t) T * cols;
    bias_silu_k<<<blocks(n), 256, 0, on(stream)>>>(x, bias, n, cols);
    check("bias_silu");
}
void silu_gate(const float* gu, const float* bias, float* h, int T, int width, void* stream) {
    const int64_t n = (int64_t) T * width;
    silu_gate_k<<<blocks(n), 256, 0, on(stream)>>>(gu, bias, h, n, width);
    check("silu_gate");
}
void gated_reach(const float* g, const float* g_bias, const float* taps, const float* bias, float* out, int T, int width, void* stream) {
    gated_reach_k<<<blocks((int64_t) T * width), 256, 0, on(stream)>>>(g, g_bias, taps, bias, out, T, width);
    check("gated_reach");
}
void best_token(const float* logits, int n, int* token, void* stream) {
    best_token_k<<<1, 256, 0, on(stream)>>>(logits, n, token);
    check("best_token");
}

}  // namespace basalt::speech
