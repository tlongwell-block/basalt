// src/speech/ear/log_mel.cpp - see log_mel.hpp.
#include "log_mel.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

namespace basalt::speech {

namespace {

constexpr double kPi = std::numbers::pi;
constexpr float kPreemphasis = 0.97f, kDither = 1e-5f, kLogGuard = 0x1p-24f, kDeviationGuard = 1e-5f;

// Slaney's mel scale: linear to 1 kHz, logarithmic above.
constexpr double kLinearHz = 200.0 / 3.0, kBreakHz = 1000.0, kBreakMel = kBreakHz / kLinearHz;
const double kLogStep = std::log(6.4) / 27.0;

double hz_to_mel(double hz) { return hz < kBreakHz ? hz / kLinearHz : kBreakMel + std::log(hz / kBreakHz) / kLogStep; }
double mel_to_hz(double mel) { return mel < kBreakMel ? mel * kLinearHz : kBreakHz * std::exp((mel - kBreakMel) * kLogStep); }

// In-place complex transform of kFft / 2 points; root k of the kFft-point circle is (cos[k], -sin[k]).
void transform(double* re, double* im, const double* cosines, const double* sines) {
    constexpr int n = LogMel::kFft / 2;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len *= 2) {
        const int half = len / 2, stride = LogMel::kFft / len;
        for (int start = 0; start < n; start += len)
            for (int k = 0; k < half; ++k) {
                const double c = cosines[k * stride], s = -sines[k * stride];
                const int a = start + k, b = a + half;
                const double tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
    }
}

}  // namespace

void seeded_normal(unsigned seed, size_t count, std::vector<float>& out) {
    std::mt19937 bits(seed);
    auto uniform = [&] { return (float) (bits() & 0xffffffu) * 0x1p-24f; };
    // sixteen uniforms make sixteen normals: eight radii, eight angles
    auto turn = [](float* x) {
        for (int j = 0; j < 8; ++j) {
            const float radius = std::sqrt(-2.f * std::log(1.f - x[j])), angle = 2.f * (float) kPi * x[j + 8];
            x[j] = radius * std::cos(angle);
            x[j + 8] = radius * std::sin(angle);
        }
    };
    out.resize(count);
    for (float& x : out) x = uniform();
    for (size_t i = 0; i + 16 <= count; i += 16) turn(&out[i]);
    if (count % 16) {   // the last sixteen are drawn again, over the end of the last whole group
        float* tail = &out[count - 16];
        for (int j = 0; j < 16; ++j) tail[j] = uniform();
        turn(tail);
    }
}

LogMel::LogMel() : bands_(kBands), window_(kWindow), turn_cos_(kFft / 2), turn_sin_(kFft / 2) {
    for (int i = 0; i < kWindow; ++i) window_[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (kWindow - 1));
    for (int k = 0; k < kFft / 2; ++k) {
        turn_cos_[k] = std::cos(2.0 * kPi * k / kFft);
        turn_sin_[k] = std::sin(2.0 * kPi * k / kFft);
    }
    const double top = hz_to_mel(kRate / 2.0), bin_hz = (double) kRate / kFft;
    auto edge = [&](int i) { return mel_to_hz(top * i / (kBands + 1)); };
    for (int b = 0; b < kBands; ++b) {
        const double low = edge(b), mid = edge(b + 1), high = edge(b + 2);
        Band& band = bands_[b];
        for (int k = 0; k < kBins; ++k) {
            const double hz = k * bin_hz, w = std::min((hz - low) / (mid - low), (high - hz) / (high - mid));
            if (w <= 0) continue;
            if (band.weights.empty()) band.first = k;
            band.weights.push_back((float) (w * 2.0 / (high - low)));
        }
    }
}

void LogMel::run(const float* pcm, size_t samples, std::vector<float>& out) const {
    const int n = rows(samples);
    std::vector<float> x;
    seeded_normal((unsigned) samples, samples, x);
    for (size_t i = 0; i < samples; ++i) x[i] = pcm[i] + kDither * x[i];
    for (size_t i = samples - 1; i > 0; --i) x[i] -= kPreemphasis * x[i - 1];

    out.resize((size_t) n * kBands);
    double re[kFft / 2 + 1], im[kFft / 2 + 1];
    float power[kBins];
    for (int t = 0; t < n; ++t) {
        // the window sits centred on sample t * kHop; samples outside the clip are zero
        const ptrdiff_t first = (ptrdiff_t) t * kHop - kWindow / 2;
        constexpr int offset = (kFft - kWindow) / 2;
        std::fill(re, re + kFft / 2, 0.0);
        std::fill(im, im + kFft / 2, 0.0);
        for (int i = 0; i < kWindow; ++i) {
            const ptrdiff_t s = first + i;
            if (s < 0 || s >= (ptrdiff_t) samples) continue;
            const int p = i + offset;
            (p & 1 ? im : re)[p / 2] = window_[i] * x[(size_t) s];
        }
        // even samples as the real part, odd ones as the imaginary part, then unravelled into the real transform
        transform(re, im, turn_cos_.data(), turn_sin_.data());
        re[kFft / 2] = re[0];
        im[kFft / 2] = im[0];
        for (int k = 0; k < kBins; ++k) {
            const int m = kFft / 2 - k;
            const double er = 0.5 * (re[k] + re[m]), ei = 0.5 * (im[k] - im[m]);
            const double odd_r = 0.5 * (im[k] + im[m]), odd_i = -0.5 * (re[k] - re[m]);
            const double c = k < kFft / 2 ? turn_cos_[k] : -1.0, s = k < kFft / 2 ? -turn_sin_[k] : 0.0;
            const double r = er + odd_r * c - odd_i * s, i = ei + odd_r * s + odd_i * c;
            power[k] = (float) (r * r + i * i);
        }
        for (int b = 0; b < kBands; ++b) {
            const Band& band = bands_[b];
            float sum = 0.f;
            for (size_t k = 0; k < band.weights.size(); ++k) sum += band.weights[k] * power[band.first + k];
            out[(size_t) t * kBands + b] = std::log(sum + kLogGuard);
        }
    }
    for (int b = 0; b < kBands; ++b) {
        double mean = 0, variance = 0;
        for (int t = 0; t < n; ++t) mean += out[(size_t) t * kBands + b];
        mean /= n;
        for (int t = 0; t < n; ++t) {
            const double d = out[(size_t) t * kBands + b] - mean;
            variance += d * d;
        }
        const double scale = 1.0 / (std::sqrt(variance / (n - 1)) + kDeviationGuard);
        for (int t = 0; t < n; ++t) {
            float& v = out[(size_t) t * kBands + b];
            v = (float) ((v - mean) * scale);
        }
    }
}

}  // namespace basalt::speech
