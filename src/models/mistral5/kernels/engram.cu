#include "engram.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {
namespace bk = basalt::kernels;

constexpr int kWarp = 32;
constexpr int kProjectWarps = 8;
constexpr int kProjectBlocks = kEngramWidth / kProjectWarps;
constexpr int kProjectTile = 4;
constexpr int kGateThreads = 256;
constexpr int kTrunk = 2;
constexpr float kAlpha = 0.8f;
constexpr float kThreshold = 0.05f;

__device__ void dequant_stage(int block, const uint8_t* raw, float* memory) {
    const int64_t index = int64_t(block) * kProjectWarps + threadIdx.x / kWarp;
    const uint8_t* q8 = raw + index * 34;
    const int lane = threadIdx.x % kWarp;
    const auto scale = static_cast<uint16_t>(q8[0] | (q8[1] << 8));
    memory[index * kWarp + lane] = __half2float(__ushort_as_half(scale)) * static_cast<int8_t>(q8[2 + lane]);
}

__global__ void dequant_kernel(const uint8_t* raw, float* memory) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    dequant_stage(blockIdx.x, raw, memory);
}

__device__ __forceinline__ float sum_to_lane_zero(float v) {
#pragma unroll
    for (int delta = kWarp / 2; delta > 0; delta /= 2) v += __shfl_down_sync(0xffffffffu, v, delta);
    return v;
}

template <bool Value, int Tile, int Cols = 1>
__device__ void project_stage(unsigned block, float* streams, const float* memory, const __half2* projection,
                              const float* keep, float* projected, int rows) {
    const int token = (block / kProjectBlocks) * Tile;
    float* scratch = projected + int64_t(token) * kEngramScratch;
    float gain[Tile];
    bool any = false;
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
        gain[r] = token + r < rows ? (Value ? scratch[r * kEngramScratch + kEngramWidth] : keep[token + r]) : 0.f;
        any |= gain[r] != 0.f;
    }
    if (!any) return;

    const int col = (block % kProjectBlocks) * kProjectWarps + threadIdx.x / kWarp * Cols;
    const int lane = threadIdx.x % kWarp;
    const int neuron = col + (Value ? kEngramWidth : 0);
    const auto* input = reinterpret_cast<const float2*>(memory + int64_t(token) * kEngramInput);
    const auto* weights = projection + int64_t(neuron) * (kEngramInput / 2);
    float dot_lo[Tile][Cols]{}, dot_hi[Tile][Cols]{};
    // Each warp reuses its inputs across columns and its weights across rows with the same per-token reduction order.
    for (int i = lane; i < kEngramInput / 2; i += kWarp) {
        float2 w[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) w[c] = __half22float2(weights[c * (kEngramInput / 2) + i]);
#pragma unroll
        for (int r = 0; r < Tile; ++r) {
            if (gain[r] == 0.f) continue;
            const float2 in = input[r * (kEngramInput / 2) + i];
#pragma unroll
            for (int c = 0; c < Cols; ++c) {
                dot_lo[r][c] = fmaf(in.x, w[c].x, dot_lo[r][c]);
                dot_hi[r][c] = fmaf(in.y, w[c].y, dot_hi[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
        if (gain[r] == 0.f) continue;
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const float dot = sum_to_lane_zero(dot_lo[r][c] + dot_hi[r][c]);
            if (lane != 0) continue;
            if constexpr (Value) {
                float& x = streams[(int64_t(token + r) * kStreams + kTrunk) * kEngramWidth + col + c];
                x = fmaf(gain[r], dot, x);
            } else {
                scratch[r * kEngramScratch + col + c] = dot;
            }
        }
    }
}

template <bool Value, int Tile, int Cols = 1>
__global__ void project_kernel(float* streams, const float* memory, const __half2* projection,
                               const float* keep, float* projected, int rows) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    project_stage<Value, Tile, Cols>(blockIdx.x, streams, memory, projection, keep, projected, rows);
}

__device__ void gate_stage(int token, const float* streams, const float* gate, const float* keep,
                           float* projected, float eps, float alpha) {
    const int tid = threadIdx.x;
    float* scratch = projected + int64_t(token) * kEngramScratch;
    if (keep[token] == 0.f) {
        if (tid == 0) scratch[kEngramWidth] = 0.f;
        return;
    }

    const float* trunk = streams + (int64_t(token) * kStreams + kTrunk) * kEngramWidth;
    float xx = 0.f, kk = 0.f, xkg = 0.f;
    for (int col = tid; col < kEngramWidth; col += kGateThreads) {
        const float x = trunk[col], k = scratch[col];
        xx = fmaf(x, x, xx);
        kk = fmaf(k, k, kk);
        xkg = fmaf(x * k, gate[col], xkg);
    }

    constexpr int warps = kGateThreads / kWarp;
    __shared__ float3 sums[warps];
    const float3 local = make_float3(sum_to_lane_zero(xx), sum_to_lane_zero(kk), sum_to_lane_zero(xkg));
    if (tid % kWarp == 0) sums[tid / kWarp] = local;
    __syncthreads();
    if (tid < kWarp) {
        const float3 part = tid < warps ? sums[tid] : make_float3(0.f, 0.f, 0.f);
        const float sq_x = sum_to_lane_zero(part.x);
        const float sq_k = sum_to_lane_zero(part.y);
        const float xy = sum_to_lane_zero(part.z);
        if (tid == 0) {
            const float dot = xy * rsqrtf(sq_x / kEngramWidth + eps) * rsqrtf(sq_k / kEngramWidth + eps) *
                              rsqrtf(float(kEngramWidth));
            const float magnitude = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float signed_root = dot < 0.f ? -magnitude : magnitude;
            const float sigmoid = 1.f / (1.f + expf(-signed_root));
            scratch[kEngramWidth] = alpha * fmaxf(0.f, sigmoid - kThreshold);
        }
    }
}

__global__ void gate_kernel(const float* streams, const float* gate, const float* keep, float* projected,
                            float eps, float alpha) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    gate_stage(blockIdx.x, streams, gate, keep, projected, eps, alpha);
}

}  // namespace

void engram_dequant(const uint8_t* raw, float* memory, int rows, void* stream) {
    if (rows == 0) return;
    constexpr int threads = kProjectWarps * kWarp;
    bk::launch_pdl(dequant_kernel, dim3(unsigned(rows) * (kEngramInput / threads)), dim3(threads), 0,
                   static_cast<cudaStream_t>(stream), raw, memory);
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess)
        basalt::throw_runtime("mistral5 engram_dequant: %s", cudaGetErrorString(error));
}

void engram_apply(float* streams, const float* memory, const uint16_t* projection, const float* gate,
                  const float* keep, float* projected, int rows, float eps, float strength, void* stream) {
    if (rows == 0 || strength == 0.f) return;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto* weights = reinterpret_cast<const __half2*>(projection);
    const bool tiled = rows >= kProjectTile;
    const unsigned groups = tiled ? (unsigned(rows) + kProjectTile - 1) / kProjectTile : unsigned(rows);
    const bool wide = rows >= 32;
    const dim3 grid(groups * kProjectBlocks), block(kProjectWarps / (wide ? 2 : 1) * kWarp);
    const auto key_kernel = wide ? project_kernel<false, kProjectTile, 2> : tiled ? project_kernel<false, kProjectTile> : project_kernel<false, 1>;
    const auto value_kernel = wide ? project_kernel<true, kProjectTile, 2> : tiled ? project_kernel<true, kProjectTile> : project_kernel<true, 1>;
    bk::launch_pdl(key_kernel, grid, block, 0, cuda_stream, streams, memory, weights, keep, projected, rows);
    bk::launch_pdl(gate_kernel, dim3(unsigned(rows)), dim3(kGateThreads), 0, cuda_stream, streams, gate, keep, projected,
                   eps, kAlpha * strength);
    bk::launch_pdl(value_kernel, grid, block, 0, cuda_stream, streams, memory, weights, keep, projected, rows);
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess)
        basalt::throw_runtime("mistral5 engram_apply: %s", cudaGetErrorString(error));
}

}  // namespace basalt::models::mistral5
