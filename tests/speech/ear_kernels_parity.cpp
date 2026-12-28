// tests/speech/ear_kernels_parity.cpp - the speech-to-text network's own kernels against plain loops, on random rows of the
// network's widths and clips from the shortest to the longest. A row's result must not depend on how many rows a launch has.
// Prints each kernel's largest absolute and relative error and its time a launch. Exits 77 without a GPU.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "ear_kernels.cuh"
#include "shape.hpp"
#include "weights.hpp"

namespace {

using namespace basalt::speech;
using namespace basalt::speech::ear;
using Rows = std::vector<float>;

std::mt19937 rng(11);
Rows random_rows(size_t n, float spread) {
    std::normal_distribution<float> d(0.f, spread);
    Rows x(n);
    for (float& v : x) v = d(rng);
    return x;
}

DeviceArray<float> up(const Rows& x) {
    auto d = device_array<float>(x.size());
    check_cuda(cudaMemcpy(d.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    return d;
}
Rows down(const DeviceArray<float>& d, size_t n) {
    Rows x(n);
    check_cuda(cudaMemcpy(x.data(), d.get(), n * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    return x;
}

int bad = 0;
void compare(const char* what, int T, const Rows& got, const Rows& want) {
    double worst = 0, scale = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        // a NaN fails too
        worst = std::fabs((double) got[i] - want[i]) <= worst ? worst : std::fabs((double) got[i] - want[i]);
        scale = std::max(scale, (double) std::fabs(want[i]));
    }
    const bool ok = worst <= 2e-6 * scale;
    bad += !ok;
    std::printf("%-16s T=%-5d max abs %.2e  rel %.2e%s\n", what, T, worst, worst / scale, ok ? "" : "   <-- WRONG");
}
void time(const char* what, int T, const std::function<void()>& launch) {
    constexpr int kTimes = 50;
    cudaEvent_t from, to;
    check_cuda(cudaEventCreate(&from), "event");
    check_cuda(cudaEventCreate(&to), "event");
    for (int i = -5; i < kTimes; ++i) {
        if (i == 0) check_cuda(cudaEventRecord(from), "event");
        launch();
    }
    check_cuda(cudaEventRecord(to), "event");
    check_cuda(cudaEventSynchronize(to), "event");
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, from, to), "event");
    std::printf("  bench %-16s T=%-5d %.2f us\n", what, T, 1e3 * ms / kTimes);
    (void) cudaEventDestroy(from);
    (void) cudaEventDestroy(to);
}

double silu(double x) { return x / (1. + std::exp(-x)); }

// [times][bands][channels] -> halved with a 3 x 3 depthwise convolution
Rows halve(const Rows& x, int times, int bands, const Rows& taps, const Rows& bias) {
    Rows y((size_t) ((times + 1) / 2) * (bands / 2) * kChannels);
    for (int t = 0; t < (times + 1) / 2; ++t)
        for (int b = 0; b < bands / 2; ++b)
            for (int c = 0; c < kChannels; ++c) {
                double sum = bias[c];
                for (int i = 0; i < 9; ++i) {
                    const int st = 2 * t + i / 3 - 1, sb = 2 * b + i % 3 - 1;
                    if (st >= 0 && st < times && sb >= 0 && sb < bands)
                        sum += (double) taps[c * 9 + i] * x[((size_t) st * bands + sb) * kChannels + c];
                }
                y[((size_t) t * (bands / 2) + b) * kChannels + c] = (float) sum;
            }
    return y;
}
Rows activated(Rows x, const Rows& bias) {
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) silu((double) x[i] + bias[i % bias.size()]);
    return x;
}

void subsampler(int frames, bool timed) {
    const Rows mel = random_rows((size_t) frames * kBands, 1.f), conv = random_rows(kChannels * 9, 0.3f), conv_bias = random_rows(kChannels, 0.3f);
    const Rows depth = random_rows(kChannels * 9, 0.3f), depth_bias = random_rows(kChannels, 0.3f);
    Rows spread((size_t) frames * kBands * kChannels);   // the one channel, repeated
    for (size_t i = 0; i < spread.size(); ++i) spread[i] = mel[i / kChannels];
    const Rows want = halve(activated(halve(spread, frames, kBands, conv, conv_bias), Rows(1, 0.f)), (frames + 1) / 2, kBands / 2, depth, depth_bias);
    const auto dm = up(mel), dc = up(conv), dcb = up(conv_bias), dd = up(depth), ddb = up(depth_bias);
    const auto out = device_array<float>(want.size());
    const auto launch = [&] { subsample_mel(dm.get(), frames, dc.get(), dcb.get(), dd.get(), ddb.get(), out.get(), nullptr); };
    launch();
    compare("subsample_mel", frames, down(out, want.size()), want);
    if (timed) time("subsample_mel", frames, launch);

    const int times = (frames + 3) / 4, bands = kBands / 4;
    const Rows x = random_rows((size_t) times * bands * kChannels, 1.f);
    const Rows want2 = halve(activated(x, conv_bias), times, bands, depth, depth_bias);
    const auto dx = up(x);
    const auto launch2 = [&] { subsample_depth(dx.get(), times, bands, dcb.get(), dd.get(), ddb.get(), out.get(), nullptr); };
    launch2();
    compare("subsample_depth", times, down(out, want2.size()), want2);
    if (timed) time("subsample_depth", times, launch2);
}

void rows_alone(int T, bool timed) {
    const Rows x = random_rows((size_t) T * kChannels, 2.f), x_bias = random_rows(kChannels, 0.5f);
    auto dx = up(x);
    const auto dxb = up(x_bias);
    bias_silu(dx.get(), dxb.get(), T, kChannels, nullptr);
    compare("bias_silu", T, down(dx, x.size()), activated(x, x_bias));
    if (timed) time("bias_silu", T, [&] { bias_silu(dx.get(), dxb.get(), T, kChannels, nullptr); });

    for (const int width : {kFfn, kTextFfn})
        for (const bool with_bias : {true, false}) {
            const Rows gu = random_rows((size_t) T * 2 * width, 2.f), bias = random_rows(2 * (size_t) width, 0.5f);
            Rows want((size_t) T * width);
            for (size_t i = 0; i < want.size(); ++i) {
                const size_t c = i % width, g = i / width * 2 * width + c;
                want[i] = (float) (silu((double) gu[g] + (with_bias ? bias[c] : 0.f)) * ((double) gu[g + width] + (with_bias ? bias[width + c] : 0.f)));
            }
            const auto dg = up(gu), db = up(bias), out = device_array<float>(want.size());
            const auto launch = [&] { silu_gate(dg.get(), with_bias ? db.get() : nullptr, out.get(), T, width, nullptr); };
            launch();
            const Rows all = down(out, want.size());
            compare("silu_gate", T, all, want);
            if (timed && with_bias) time("silu_gate", T, launch);
            silu_gate(dg.get() + (size_t) (T - 1) * 2 * width, with_bias ? db.get() : nullptr, out.get(), 1, width, nullptr);
            if (down(out, width) != Rows(all.end() - width, all.end())) {
                std::printf("silu_gate: a row alone differs from the same row among %d   <-- WRONG\n", T);
                ++bad;
            }
        }
}

void reach(int T, bool timed) {
    const Rows g = random_rows((size_t) T * 2 * kWidth, 2.f), g_bias = random_rows(2 * kWidth, 0.5f);
    const Rows taps = random_rows(kWidth * kReach, 0.3f), bias = random_rows(kWidth, 0.3f);
    Rows want((size_t) T * kWidth);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kWidth; ++c) {
            double sum = bias[c];
            for (int s = std::max(0, t - kReach / 2); s <= std::min(T - 1, t + kReach / 2); ++s) {
                const float* row = &g[(size_t) s * 2 * kWidth];
                sum += taps[c * kReach + s - t + kReach / 2] * ((double) row[c] + g_bias[c]) / (1. + std::exp(-((double) row[kWidth + c] + g_bias[kWidth + c])));
            }
            want[(size_t) t * kWidth + c] = (float) silu(sum);
        }
    const auto dg = up(g), dgb = up(g_bias), dt = up(taps), db = up(bias), out = device_array<float>(want.size());
    const auto launch = [&] { gated_reach(dg.get(), dgb.get(), dt.get(), db.get(), out.get(), T, kWidth, nullptr); };
    launch();
    compare("gated_reach", T, down(out, want.size()), want);
    if (timed) time("gated_reach", T, launch);
}

void best() {
    const auto token = device_array<int>(1);
    const auto pick = [&](const Rows& logits, int want, const char* what) {
        const auto d = up(logits);
        best_token(d.get(), kVocab, token.get(), nullptr);
        int got = -1;
        check_cuda(cudaMemcpy(&got, token.get(), sizeof got, cudaMemcpyDeviceToHost), "copy");
        bad += got != want;
        std::printf("%-16s %s: %d%s\n", "best_token", what, got, got == want ? "" : "   <-- WRONG");
    };
    const Rows x = random_rows(kVocab, 5.f);
    pick(x, (int) (std::max_element(x.begin(), x.end()) - x.begin()), "random logits");
    for (const int at : {0, 255, 256, 9000, kVocab - 1}) {
        Rows y = x;
        y[at] = 100.f;
        pick(y, at, "one large");
        y[kVocab - 1] = 100.f;
        pick(y, at, "two equal ones");
    }
    pick(Rows(kVocab, std::numeric_limits<float>::quiet_NaN()), kVocab, "no number");
    const auto d = up(x);
    time("best_token", 1, [&] { best_token(d.get(), kVocab, token.get(), nullptr); });
}

}  // namespace

int main() try {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    for (const int frames : {1, 2, 3, 4, 5, 8, 9, 100, 503}) subsampler(frames, frames == 503);
    for (const int T : {1, 2, 13, 63, 438}) {
        rows_alone(T, T == 1 || T == 63);
        reach(T, T == 63);
    }
    best();
    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
