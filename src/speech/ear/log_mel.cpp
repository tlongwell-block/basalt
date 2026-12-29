// src/speech/ear/log_mel.cpp - see log_mel.hpp.
#include "log_mel.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

#include "basalt/speech/ear.hpp"

namespace basalt::speech {

namespace {

using Complex = std::complex<double>;

constexpr int kWindow = 400, kFft = 512, kHalf = kFft / 2;
constexpr double kPi = std::numbers::pi;
constexpr float kPreemphasis = 0.97f, kDither = 1e-5f, kLogGuard = 0x1p-24f, kDeviationGuard = 1e-5f;

// Slaney's mel scale: linear to 1 kHz, logarithmic above.
constexpr double kLinearHz = 200.0 / 3.0, kBreakHz = 1000.0, kBreakMel = kBreakHz / kLinearHz;
const double kLogStep = std::log(6.4) / 27.0;

double hz_to_mel(double hz) { return hz < kBreakHz ? hz / kLinearHz : kBreakMel + std::log(hz / kBreakHz) / kLogStep; }
double mel_to_hz(double mel) { return mel < kBreakMel ? mel * kLinearHz : kBreakHz * std::exp((mel - kBreakMel) * kLogStep); }

// In-place transform of kHalf points; `roots` are those of kFft.
void transform(Complex* x, const Complex* roots) {
    for (int i = 1, j = 0; i < kHalf; ++i) {   // j counts with its bits reversed
        int bit = kHalf / 2;
        for (; j & bit; bit /= 2) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (int len = 2; len <= kHalf; len *= 2)
        for (int start = 0; start < kHalf; start += len)
            for (int k = 0; k < len / 2; ++k) {
                Complex &a = x[start + k], &b = x[start + k + len / 2];
                const Complex turned = roots[k * (kFft / len)] * b;
                b = a - turned;
                a += turned;
            }
}

}  // namespace

std::vector<float> seeded_normal(unsigned seed, size_t count) {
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
    std::vector<float> out(count);
    for (float& x : out) x = uniform();
    for (size_t i = 0; i + 16 <= count; i += 16) turn(&out[i]);
    if (count % 16) {   // the last sixteen are drawn again, over the end of the last whole group
        float* tail = &out[count - 16];
        for (int j = 0; j < 16; ++j) tail[j] = uniform();
        turn(tail);
    }
    return out;
}

LogMel::LogMel() : bands_(ear::kBands), window_(kFft), roots_(kHalf + 1) {
    for (int i = 0; i < kWindow; ++i) window_[(kFft - kWindow) / 2 + i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (kWindow - 1));
    for (int k = 0; k <= kHalf; ++k) roots_[k] = std::polar(1.0, -2.0 * kPi * k / kFft);
    const double top = hz_to_mel(Ear::kRate / 2.0), bin_hz = (double) Ear::kRate / kFft;
    const auto edge = [&](int i) { return mel_to_hz(top * i / (ear::kBands + 1)); };
    for (int b = 0; b < ear::kBands; ++b) {
        const double low = edge(b), mid = edge(b + 1), high = edge(b + 2);
        Band& band = bands_[b];
        for (int k = 0; k <= kHalf; ++k) {
            const double hz = k * bin_hz, w = std::min((hz - low) / (mid - low), (high - hz) / (high - mid));
            if (w <= 0) continue;
            if (band.weights.empty()) band.first = k;
            band.weights.push_back((float) (w * 2.0 / (high - low)));
        }
    }
}

void LogMel::run(std::span<const int16_t> pcm, float* out) const {
    // the clip over its noise, with silence for half a transform on each side
    const std::vector<float> noise = seeded_normal((unsigned) pcm.size(), pcm.size());
    std::vector<float> sound(pcm.size() + kFft);
    float before = 0.f;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const float v = (float) pcm[i] / 32768.f + kDither * noise[i];
        sound[kHalf + i] = v - kPreemphasis * before;
        before = v;
    }

    const int n = rows(pcm.size());
    for (int t = 0; t < n; ++t) {
        // even samples as the real parts, odd ones as the imaginary parts, then unravelled into the real transform
        Complex x[kHalf + 1];
        const float* from = &sound[(size_t) t * kHop];
        for (int i = 0; i < kHalf; ++i) x[i] = {window_[2 * i] * from[2 * i], window_[2 * i + 1] * from[2 * i + 1]};
        transform(x, roots_.data());
        x[kHalf] = x[0];
        float power[kHalf + 1];
        for (int k = 0; k <= kHalf; ++k) {
            const Complex a = x[k], b = std::conj(x[kHalf - k]), even = 0.5 * (a + b), odd = Complex(0, -0.5) * (a - b);
            power[k] = (float) std::norm(even + roots_[k] * odd);
        }
        for (int b = 0; b < ear::kBands; ++b) {
            const Band& band = bands_[b];
            float sum = 0.f;
            for (size_t k = 0; k < band.weights.size(); ++k) sum += band.weights[k] * power[band.first + k];
            out[(size_t) t * ear::kBands + b] = std::log(sum + kLogGuard);
        }
    }
    for (int b = 0; b < ear::kBands; ++b) {
        double mean = 0, variance = 0;
        for (int t = 0; t < n; ++t) mean += out[(size_t) t * ear::kBands + b];
        mean /= n;
        for (int t = 0; t < n; ++t) {
            const double d = out[(size_t) t * ear::kBands + b] - mean;
            variance += d * d;
        }
        const double scale = 1.0 / (std::sqrt(variance / (n - 1)) + kDeviationGuard);
        for (int t = 0; t < n; ++t) {
            float& v = out[(size_t) t * ear::kBands + b];
            v = (float) ((v - mean) * scale);
        }
    }
}

}  // namespace basalt::speech
