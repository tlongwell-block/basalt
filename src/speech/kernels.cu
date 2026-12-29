// src/speech/kernels.cu - see kernels.cuh.
#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

#include "launch.cuh"

namespace basalt::speech {
namespace {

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
        if (inv_freq) {
#pragma unroll
            for (int j = 0; j < V / 2; ++j) {
                float sn, cs;
                sincosf((float) p * inv_freq[j * 32 + lane], &sn, &cs);
                const float a = x[j], b = x[j + V / 2];
                x[j] = a * cs - b * sn;
                x[j + V / 2] = a * sn + b * cs;
            }
        }
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const int c = j * 32 + lane;
            if (u < s.heads) row[u * D + c] = x[j];
            else kc[cell + (size_t) (u - s.heads) * D + c] = __float2half_rn(x[j]);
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

__device__ __forceinline__ float snaked(float v, float alpha, float inv_beta) {
    const float s = sinf(alpha * v);
    return v + inv_beta * s * s;
}

// the ring row that the step's first row goes to
__device__ __forceinline__ int first_row(Ring ring, const int* step, int T) { return (int) ((int64_t) *step * T % ring.rows); }

__global__ void __launch_bounds__(128) depthwise_norm_k(Ring ring, const int* step, const float* w, const float* bias,
                                                        const float* norm_w, const float* norm_b, float eps, int T, float* out) {
    __shared__ float part[4];
    const int t = blockIdx.x, cols = ring.cols;
    const int first = first_row(ring, step, T);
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

// calls f with the head width as a constant
template <class F>
void with_width(int d, F&& f) {
    if (d == 64) f(std::integral_constant<int, 64>{});
    else if (d == 128) f(std::integral_constant<int, 128>{});
    else if (d == 256) f(std::integral_constant<int, 256>{});
    else throw_runtime("speech: a head width of %d", d);
}

}  // namespace

template <class W>
void sum_rows(const W* table, const int* ids, int groups, int stride, int cols, float* out, void* stream) {
    each("sum_rows", cols, stream, [=] __device__(int64_t c) {
        float sum = 0.f;
        for (int g = 0; g < groups; ++g) sum += value(table[((size_t) g * stride + ids[g]) * cols + c]);
        out[c] = sum;
    });
}
template void sum_rows(const uint16_t*, const int*, int, int, int, float*, void*);
template void sum_rows(const float*, const int*, int, int, int, float*, void*);

void prepare_heads(float* qkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq, HeadShape s,
                   Position pos, int T, uint16_t* k, uint16_t* v, void* stream) {
    with_width(s.head_dim, [&](auto d) {
        const int warps = std::min(32, s.heads + 2 * s.kv_heads);
        prepare_heads_k<d()><<<(unsigned) T, 32 * warps, 0, on(stream)>>>(qkv, q_norm, k_norm, eps, inv_freq, s, pos,
                                                                         (__half*) k, (__half*) v);
    });
    check_launch("prepare_heads");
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
    check_launch("attend");
}
void residual_norm(float* x, const float* y, const float* bias, const float* post, const float* w, float* out, int T, int cols,
                   float eps, void* stream) {
    residual_norm_k<<<(unsigned) T, std::min(1024, cols), 0, on(stream)>>>(x, y, bias, post, w, out, cols, eps);
    check_launch("residual_norm");
}
void gelu_gate(const float* gu, float* h, int T, int width, void* stream) {
    each("gelu_gate", (int64_t) T * width, stream, [=] __device__(int64_t i) {
        const float *at = gu + i / width * 2 * width + i % width, g = at[0], u = at[width];
        h[i] = 0.5f * g * (1.f + tanhf(0.79788456080286535588f * g * (1.f + 0.044715f * g * g))) * u;
    });
}
void snake_to_ring(const float* x, const float* alpha, const float* inv_beta, Ring ring, const int* step, int T, void* stream) {
    each("snake_to_ring", (int64_t) T * ring.cols, stream, [=] __device__(int64_t i) {
        const int64_t c = i % ring.cols;
        ring.data[(int64_t) first_row(ring, step, T) * ring.cols + i] = alpha ? snaked(x[i], alpha[c], inv_beta[c]) : x[i];
    });
}
void snake(float* x, const float* bias, const float* alpha, const float* inv_beta, int T, int cols, void* stream) {
    each("snake", (int64_t) T * cols, stream, [=] __device__(int64_t i) {
        const int64_t c = i % cols;
        x[i] = snaked(x[i] + bias[c], alpha[c], inv_beta[c]);
    });
}
void unfold(Ring ring, const int* step, int T, int taps, int dilation, float* out, void* stream) {
    const int width = ring.cols / 4;   // four values at a time
    each("unfold", (int64_t) T * taps * width, stream, [=] __device__(int64_t i) {
        const int c = (int) (i % width), k = (int) (i / width % taps), t = (int) (i / width / taps);
        int row = first_row(ring, step, T) + t - (taps - 1 - k) * dilation;
        if (row < 0) row += ring.rows;
        ((float4*) out)[i] = ((const float4*) ring.data)[(int64_t) row * width + c];
    });
}
void depthwise_norm(Ring ring, const int* step, const float* w, const float* bias, const float* norm_w, const float* norm_b,
                    float eps, int T, float* out, void* stream) {
    depthwise_norm_k<<<(unsigned) T, 128, 0, on(stream)>>>(ring, step, w, bias, norm_w, norm_b, eps, T, out);
    check_launch("depthwise_norm");
}
void bias_gelu(float* x, const float* bias, int T, int cols, void* stream) {
    each("bias_gelu", (int64_t) T * cols, stream, [=] __device__(int64_t i) {
        const float v = x[i] + bias[i % cols];
        x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
    });
}
void bias_residual(float* x, const float* y, const float* bias, int T, int cols, void* stream) {
    each("bias_residual", (int64_t) T * cols, stream, [=] __device__(int64_t i) { x[i] += (y ? y[i] : 0.f) + bias[i % cols]; });
}
void finish_pcm(const float* x, const float* bias, float* pcm, int T, void* stream) {
    each("finish_pcm", T, stream, [=] __device__(int64_t i) { pcm[i] = fminf(1.f, fmaxf(-1.f, x[i] + *bias)); });
}

}  // namespace basalt::speech
