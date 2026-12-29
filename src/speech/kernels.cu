// src/speech/kernels.cu - see kernels.cuh.
#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

#include "basalt/throw.hpp"

namespace basalt::speech {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw_runtime("speech: %s: %s", what, cudaGetErrorString(e));
}
unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

__device__ __forceinline__ int at(Position p) { return p.base + (p.dev ? *p.dev : 0); }
__device__ __forceinline__ float value(uint16_t bits) { return __uint_as_float((uint32_t) bits << 16); }
__device__ __forceinline__ float value(float v) { return v; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// the sum of every thread's v, over at most 32 warps
__device__ __forceinline__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    v = warp_sum(lane < warps ? part[lane] : 0.f);
    __syncthreads();
    return v;
}

template <class W>
__global__ void sum_rows_k(const W* table, const int* ids, int groups, int stride, int cols, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.f;
    for (int g = 0; g < groups; ++g) sum += value(table[((size_t) g * stride + ids[g]) * cols + c]);
    out[c] = sum;
}

// a block a row, a warp a head: the queries' heads, then the keys', then the values'
template <int D>
__global__ void __launch_bounds__(1024) prepare_heads_k(float* qkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                                HeadShape s, Position pos, __half* kc, __half* vc) {
    constexpr int V = D / 32;
    const int t = blockIdx.x, lane = threadIdx.x & 31, p = at(pos) + t;
    const int units = s.heads + 2 * s.kv_heads;
    float* row = qkv + (size_t) t * units * D;
    const size_t cell = (size_t) (p % s.cells) * s.kv_heads * D;
    for (int u = threadIdx.x >> 5; u < units; u += blockDim.x >> 5) {
        float x[V];
#pragma unroll
        for (int j = 0; j < V; ++j) x[j] = row[u * D + j * 32 + lane];
        if (u >= s.heads + s.kv_heads) {
            __half* dst = vc + cell + (u - s.heads - s.kv_heads) * D;
#pragma unroll
            for (int j = 0; j < V; ++j) dst[j * 32 + lane] = __float2half_rn(x[j]);
            continue;
        }
        const float* w = u < s.heads ? q_norm : k_norm;
        if (w) {
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < V; ++j) sq += x[j] * x[j];
            const float inv = rsqrtf(warp_sum(sq) / D + eps);
#pragma unroll
            for (int j = 0; j < V; ++j) x[j] *= inv * w[j * 32 + lane];
        }
        float r[V];
#pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            float sn, cs;
            sincosf((float) p * inv_freq[j * 32 + lane], &sn, &cs);
            const float a = x[j], b = x[j + V / 2];
            r[j] = a * cs - b * sn;
            r[j + V / 2] = a * sn + b * cs;
        }
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const int c = j * 32 + lane;
            if (u < s.heads) row[u * D + c] = r[j];
            else kc[cell + (size_t) (u - s.heads) * D + c] = __float2half_rn(r[j]);
        }
    }
}

// a block a row and head: each of W warps takes every W-th position, its own running softmax, and the first D threads merge them
template <int D, int W>
__global__ void __launch_bounds__(32 * W) attend_k(const float* qkv, const __half* kc, const __half* vc, HeadShape s,
                                                Position pos, int T, float* out) {
    constexpr int V = D / 32;
    static_assert(32 * W >= D);
    __shared__ float top[W], mass[W], part[W][D];
    const int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p = at(pos) + t;
    const int first = s.window ? max(0, p + 1 - s.window) : 0, end = s.window ? p + 1 : T;
    const int kv = h / (s.heads / s.kv_heads), stride = s.kv_heads * D;
    const float* qr = qkv + ((size_t) t * (s.heads + 2 * s.kv_heads) + h) * D;
    const float scale = rsqrtf((float) D);
    float q[V], acc[V];
#pragma unroll
    for (int j = 0; j < V; ++j) { q[j] = qr[j * 32 + lane] * scale; acc[j] = 0.f; }
    float m = -INFINITY, l = 0.f;
    int cell = (first + warp) % s.cells;
    for (int c = first + warp; c < end; c += W) {
        const __half* kr = kc + (size_t) cell * stride + kv * D + lane;
        const __half* vr = vc + (size_t) cell * stride + kv * D + lane;
        cell += W;
        while (cell >= s.cells) cell -= s.cells;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < V; ++j) dot += q[j] * __half2float(kr[j * 32]);
        dot = warp_sum(dot);
        const float n = fmaxf(m, dot), keep = expf(m - n), e = expf(dot - n);
        m = n;
        l = l * keep + e;
#pragma unroll
        for (int j = 0; j < V; ++j) acc[j] = acc[j] * keep + e * __half2float(vr[j * 32]);
    }
    if (lane == 0) { top[warp] = m; mass[warp] = l; }
#pragma unroll
    for (int j = 0; j < V; ++j) part[warp][j * 32 + lane] = acc[j];
    __syncthreads();
    float best = -INFINITY, total = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) best = fmaxf(best, top[w]);
    const int c = threadIdx.x;
    if (c >= D) return;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) {
        const float f = expf(top[w] - best);
        total += f * mass[w];
        v += f * part[w][c];
    }
    out[((size_t) t * s.heads + h) * D + c] = v / total;
}

__global__ void __launch_bounds__(1024) residual_norm_k(float* x, const float* y, const float* bias, const float* post,
                                                       const float* w, float* out, int cols, float eps) {
    __shared__ float part[32];
    x += (size_t) blockIdx.x * cols;
    y += (size_t) blockIdx.x * cols;
    out += (size_t) blockIdx.x * cols;
    float in = 1.f, sq = 0.f;
    if (post) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) sq += y[c] * y[c];
        in = rsqrtf(block_sum(sq, part) / cols + eps);
        sq = 0.f;
    }
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = x[c] + (post ? y[c] * in * post[c] : y[c]) + (bias ? bias[c] : 0.f);
        x[c] = v;
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, part) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[c] = x[c] * inv * w[c];
}

__global__ void gelu_gate_k(const float* gu, float* h, int64_t n, int width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / width, c = i % width;
    const float g = gu[t * 2 * width + c], u = gu[t * 2 * width + width + c];
    h[i] = 0.5f * g * (1.f + tanhf(0.79788456080286535588f * g * (1.f + 0.044715f * g * g))) * u;
}

__device__ __forceinline__ float snake_of(float v, const float* alpha, const float* inv_beta, int c) {
    if (!alpha) return v;
    const float s = sinf(alpha[c] * v);
    return v + inv_beta[c] * s * s;
}

__global__ void snake_k(const float* x, const float* bias, const float* alpha, const float* inv_beta, float* out, int rows,
                        const int* step, int T, int cols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * cols) return;
    const int c = (int) (i % cols);
    const int64_t first = step ? (int64_t) *step * T % rows : 0;
    out[first * cols + i] = snake_of(x[i] + (bias ? bias[c] : 0.f), alpha, inv_beta, c);
}

__global__ void unfold_k(Ring ring, const int* step, int T, int taps, int dilation, float4* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int width = ring.cols / 4;
    if (i >= (int64_t) T * taps * width) return;
    const int c = (int) (i % width), k = (int) (i / width % taps), t = (int) (i / width / taps);
    const int first = (int) ((int64_t) *step * T % ring.rows);
    int r = first + t - (taps - 1 - k) * dilation;
    if (r < 0) r += ring.rows;
    out[i] = reinterpret_cast<const float4*>(ring.data)[(int64_t) r * width + c];
}

__global__ void __launch_bounds__(128) depthwise_norm_k(Ring ring, const int* step, const float* w, const float* bias,
                                                        const float* norm_w, const float* norm_b, float eps, int T, float* out) {
    __shared__ float part[4];
    const int t = blockIdx.x, cols = ring.cols;
    const int first = (int) ((int64_t) *step * T % ring.rows);
    out += (size_t) t * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += 128) {
        float v = bias[c];
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            int r = first + t - 6 + k;
            if (r < 0) r += ring.rows;
            v += ring.data[(size_t) r * cols + c] * w[c * 7 + k];
        }
        out[c] = v;
        sum += v;
    }
    const float mean = block_sum(sum, part) / cols;
    float sq = 0.f;
    for (int c = threadIdx.x; c < cols; c += 128) { const float d = out[c] - mean; sq += d * d; }
    const float inv = rsqrtf(block_sum(sq, part) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += 128) out[c] = (out[c] - mean) * inv * norm_w[c] + norm_b[c];
}

__global__ void bias_gelu_k(float* x, const float* bias, int64_t n, int cols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] + bias[i % cols];
    x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
}
__global__ void bias_residual_k(float* x, const float* y, const float* bias, int64_t n, int cols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += (y ? y[i] : 0.f) + bias[i % cols];
}
__global__ void finish_pcm_k(const float* x, const float* bias, float* pcm, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pcm[i] = fminf(1.f, fmaxf(-1.f, x[i] + *bias));
}

// calls f with the head width as a constant
template <class F>
void with_width(int d, F&& f) {
    if (d == 64) f(std::integral_constant<int, 64>{});
    else if (d == 128) f(std::integral_constant<int, 128>{});
    else if (d == 256) f(std::integral_constant<int, 256>{});
    else throw_runtime("speech: a head width of %d", d);
}
cudaStream_t on(void* s) { return (cudaStream_t) s; }

}  // namespace

void sum_rows(const uint16_t* table, const int* ids, int groups, int stride, int cols, float* out, void* stream) {
    sum_rows_k<<<blocks(cols, 128), 128, 0, on(stream)>>>(table, ids, groups, stride, cols, out);
    check("sum_rows");
}
void sum_rows(const float* table, const int* ids, int groups, int stride, int cols, float* out, void* stream) {
    sum_rows_k<<<blocks(cols, 128), 128, 0, on(stream)>>>(table, ids, groups, stride, cols, out);
    check("sum_rows");
}
void prepare_heads(float* qkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq, HeadShape s,
                   Position pos, int T, uint16_t* k, uint16_t* v, void* stream) {
    with_width(s.head_dim, [&](auto d) {
        prepare_heads_k<d()><<<(unsigned) T, 32 * std::min(32, s.heads + 2 * s.kv_heads), 0, on(stream)>>>(qkv, q_norm, k_norm, eps, inv_freq, s, pos, (__half*) k, (__half*) v);
    });
    check("prepare_heads");
}
void attend(const float* qkv, const uint16_t* k, const uint16_t* v, HeadShape s, Position pos, int T, float* out, void* stream) {
    with_width(s.head_dim, [&](auto d) {
        const dim3 grid((unsigned) s.heads, (unsigned) T);
        const auto launch = [&](auto warps) {
            attend_k<d(), warps()><<<grid, 32 * warps(), 0, on(stream)>>>(qkv, (const __half*) k, (const __half*) v, s, pos, T, out);
        };
        // a windowed model mostly runs a row at a time, which leaves the card to a few wide blocks; without a window every
        // row runs at once, and narrow blocks fill the card better
        if (s.window) launch(std::integral_constant<int, 32>{});
        else launch(std::integral_constant<int, 8>{});
    });
    check("attend");
}
void residual_norm(float* x, const float* y, const float* bias, const float* post, const float* w, float* out, int T, int cols,
                   float eps, void* stream) {
    residual_norm_k<<<(unsigned) T, std::min(1024, cols), 0, on(stream)>>>(x, y, bias, post, w, out, cols, eps);
    check("residual_norm");
}
void gelu_gate(const float* gu, float* h, int T, int width, void* stream) {
    const int64_t n = (int64_t) T * width;
    gelu_gate_k<<<blocks(n, 256), 256, 0, on(stream)>>>(gu, h, n, width);
    check("gelu_gate");
}
void snake_to_ring(const float* x, const float* alpha, const float* inv_beta, Ring ring, const int* step, int T, void* stream) {
    snake_k<<<blocks((int64_t) T * ring.cols, 256), 256, 0, on(stream)>>>(x, nullptr, alpha, inv_beta, ring.data, ring.rows, step, T, ring.cols);
    check("snake_to_ring");
}
void snake(float* x, const float* bias, const float* alpha, const float* inv_beta, int T, int cols, void* stream) {
    snake_k<<<blocks((int64_t) T * cols, 256), 256, 0, on(stream)>>>(x, bias, alpha, inv_beta, x, T, nullptr, T, cols);
    check("snake");
}
void unfold(Ring ring, const int* step, int T, int taps, int dilation, float* out, void* stream) {
    unfold_k<<<blocks((int64_t) T * taps * (ring.cols / 4), 256), 256, 0, on(stream)>>>(ring, step, T, taps, dilation, (float4*) out);
    check("unfold");
}
void depthwise_norm(Ring ring, const int* step, const float* w, const float* bias, const float* norm_w, const float* norm_b,
                    float eps, int T, float* out, void* stream) {
    depthwise_norm_k<<<(unsigned) T, 128, 0, on(stream)>>>(ring, step, w, bias, norm_w, norm_b, eps, T, out);
    check("depthwise_norm");
}
void bias_gelu(float* x, const float* bias, int T, int cols, void* stream) {
    const int64_t n = (int64_t) T * cols;
    bias_gelu_k<<<blocks(n, 256), 256, 0, on(stream)>>>(x, bias, n, cols);
    check("bias_gelu");
}
void bias_residual(float* x, const float* y, const float* bias, int T, int cols, void* stream) {
    const int64_t n = (int64_t) T * cols;
    bias_residual_k<<<blocks(n, 256), 256, 0, on(stream)>>>(x, y, bias, n, cols);
    check("bias_residual");
}
void finish_pcm(const float* x, const float* bias, float* pcm, int T, void* stream) {
    finish_pcm_k<<<blocks(T, 256), 256, 0, on(stream)>>>(x, bias, pcm, T);
    check("finish_pcm");
}

}  // namespace basalt::speech
