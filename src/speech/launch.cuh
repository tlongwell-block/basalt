// src/speech/launch.cuh - what the launchers of the speech kernels share.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/throw.hpp"

namespace basalt::speech {

inline cudaStream_t on(void* stream) { return (cudaStream_t) stream; }

/// Throws when the launch of `what` failed.
inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw_runtime("speech: %s: %s", what, cudaGetErrorString(e));
}

template <class F>
__global__ void each_k(int64_t n, F f) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}
/// Runs f(i) on the card for each i below n.
template <class F>
void each(const char* what, int64_t n, void* stream, F f) {
    each_k<<<(unsigned) ((n + 255) / 256), 256, 0, on(stream)>>>(n, f);
    check_launch(what);
}

}  // namespace basalt::speech
