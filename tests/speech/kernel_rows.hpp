// tests/speech/kernel_rows.hpp - what the parity programs of the speech kernels share: random rows, their copies on the card,
// the comparison with plain loops, and a launch's time.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "weights.hpp"

namespace kernel_rows {

using Rows = std::vector<float>;

inline std::mt19937 rng(11);
inline int bad = 0;   // the comparisons that failed

inline Rows random_rows(size_t n, float spread) {
    std::normal_distribution<float> d(0.f, spread);
    Rows x(n);
    for (float& v : x) v = d(rng);
    return x;
}

template <class T>
basalt::speech::DeviceArray<T> up(const std::vector<T>& x) {
    auto d = basalt::speech::device_array<T>(std::max<size_t>(x.size(), 1));
    basalt::speech::check_cuda(cudaMemcpy(d.get(), x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    basalt::speech::check_cuda(cudaStreamSynchronize(nullptr), "copy");   // a small copy is only staged when the call returns
    return d;
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> x(n);
    basalt::speech::check_cuda(cudaMemcpy(x.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return x;
}

/// Prints the largest error of `got`, which fails past `gate` times the largest value of `want`.
inline void compare(const char* what, int T, const Rows& got, const Rows& want, double gate = 2e-6) {
    double worst = got.size() == want.size() ? 0 : std::numeric_limits<double>::infinity(), scale = 0;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        const double off = std::fabs((double) got[i] - want[i]);
        worst = std::max(worst, std::isfinite(off) ? off : std::numeric_limits<double>::infinity());
        scale = std::max(scale, (double) std::fabs(want[i]));
    }
    const bool ok = worst <= gate * scale;
    bad += !ok;
    std::printf("%-28s T=%-5d max abs %.2e  rel %.2e%s\n", what, T, worst, scale > 0 ? worst / scale : worst, ok ? "" : "   <-- WRONG");
}

/// Fails unless a launch's last row, computed alone, has the bits it has among T rows. `among` ends with that row.
inline void same_alone(const char* what, int T, const Rows& alone, const Rows& among) {
    if (alone.size() <= among.size() && std::equal(alone.begin(), alone.end(), among.end() - (std::ptrdiff_t) alone.size())) return;
    std::printf("%s: a row alone differs from the same row among %d   <-- WRONG\n", what, T);
    ++bad;
}

/// Prints the time of a launch in `stream` and the rate at which it moves `bytes`, those of the buffers it reads and writes.
inline void time(const char* what, int T, size_t bytes, const std::function<void()>& launch, cudaStream_t stream = nullptr) {
    using basalt::speech::check_cuda;
    constexpr int kTimes = 50;
    cudaEvent_t from, to;
    check_cuda(cudaEventCreate(&from), "event");
    check_cuda(cudaEventCreate(&to), "event");
    for (int i = -5; i < kTimes; ++i) {
        if (i == 0) check_cuda(cudaEventRecord(from, stream), "event");
        launch();
    }
    check_cuda(cudaEventRecord(to, stream), "event");
    check_cuda(cudaEventSynchronize(to), "event");
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, from, to), "event");
    const double us = 1e3 * ms / kTimes;
    std::printf("  bench %-28s T=%-5d %8.2f us  %7.1f GB/s  (%.3f MiB)\n", what, T, us, us > 0 ? (double) bytes / us * 1e-3 : 0.,
                (double) bytes / (1 << 20));
    (void) cudaEventDestroy(from);
    (void) cudaEventDestroy(to);
}

}  // namespace kernel_rows
