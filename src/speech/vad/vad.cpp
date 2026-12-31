// src/speech/vad/vad.cpp - see vad.hpp.
//
// A short Fourier transform written as a matrix, four convolutions over its magnitudes, an LSTM cell that carries the stream's
// past, and one output. Time steps are rows, so what a convolution sees is one run of values and every step is the same
// product; the weights are stored by input, so its inner loop runs over the outputs.
#include "basalt/speech/vad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/throw.hpp"

namespace basalt::speech {
namespace {

constexpr int kContext = 64;                        // samples of the window before, in front of this one
constexpr int kFft = 256, kHop = 128, kBins = kFft / 2 + 1, kMirror = kFft / 4;
constexpr int kSteps = (kContext + Vad::kWindow + kMirror - kFft) / kHop + 1;
constexpr int kCell = 128;                          // the LSTM's width
constexpr int kTaps = 3;

struct Conv { int inputs, outputs, stride; };
constexpr std::array<Conv, 4> kConvs = {{{kBins, 128, 1}, {128, 64, 2}, {64, 64, 2}, {64, kCell, 1}}};

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Layer {
    int inputs = 0, outputs = 0;
    std::vector<float> weights, bias;   // [inputs][outputs], [outputs]

    void run(const float* x, float* y) const {
        for (int o = 0; o < outputs; ++o) y[o] = bias[o];
        for (int i = 0; i < inputs; ++i) {
            const float v = x[i], *w = &weights[(size_t) i * outputs];
            for (int o = 0; o < outputs; ++o) y[o] += v * w[o];
        }
    }
};

Layer load(const GgufFile& file, const std::string& name, int inputs, int outputs) {
    const auto read = [&](const std::string& tensor, size_t values) {
        const TensorInfo* t = file.find(tensor);
        if (!t || t->type_name() != std::string("F32") || t->elements() != values)
            throw_runtime("speech: the pack has no %s of %zu F32 values", tensor.c_str(), values);
        const auto* p = (const float*) file.tensor_data(*t);
        return std::vector<float>(p, p + values);
    };
    return {inputs, outputs, read(name, (size_t) inputs * outputs), read(name + ".bias", (size_t) outputs)};
}

}  // namespace

struct Vad::State {
    Layer transform, cell, out;
    std::array<Layer, kConvs.size()> convs;
    std::array<float, kContext> context{};
    std::array<float, 2 * kCell> seen{};   // the cell's input, then what it gave last time
    std::array<float, kCell> memory{};

    explicit State(const GgufFile& file)
        : transform(load(file, "transform", kFft, 2 * kBins)), cell(load(file, "cell", 2 * kCell, 4 * kCell)), out(load(file, "out", kCell, 1)) {
        for (size_t i = 0; i < kConvs.size(); ++i)
            convs[i] = load(file, "conv." + std::to_string(i), kTaps * kConvs[i].inputs, kConvs[i].outputs);
    }
};

Vad::Vad(const core::ModelFile& pack) {
    const core::FileRange r = pack.range("vad/gguf");
    if (r.empty()) throw_runtime("speech: the pack has no vad/gguf");
    s_ = std::make_unique<State>(GgufFile(r.path, r.offset, r.bytes));
}
Vad::~Vad() = default;

float Vad::listen(std::span<const int16_t> window) {
    if (window.size() != kWindow) throw_invalid("speech: a window of %zu samples, not %d", window.size(), kWindow);
    State& s = *s_;
    std::array<float, kContext + kWindow + kMirror> sound;
    float* const now = std::copy(s.context.begin(), s.context.end(), sound.begin());
    std::transform(window.begin(), window.end(), now, [](int16_t v) { return (float) v / 32768.f; });
    std::copy_n(now + kWindow - kContext, kContext, s.context.begin());
    for (int i = 0; i < kMirror; ++i) now[kWindow + i] = now[kWindow - 2 - i];

    // rows of values, with a row of zeros before the first and after the last
    std::vector<float> x((size_t) (kSteps + 2) * kBins), y;
    for (int t = 0; t < kSteps; ++t) {
        std::array<float, 2 * kBins> wave;
        s.transform.run(&sound[(size_t) t * kHop], wave.data());
        for (int b = 0; b < kBins; ++b) x[(size_t) (t + 1) * kBins + b] = std::sqrt(wave[b] * wave[b] + wave[kBins + b] * wave[kBins + b]);
    }
    int steps = kSteps;
    for (size_t i = 0; i < kConvs.size(); ++i) {
        const Conv& c = kConvs[i];
        const int left = (steps + c.stride - 1) / c.stride;
        y.assign((size_t) (left + 2) * c.outputs, 0.f);
        for (int t = 0; t < left; ++t) {
            float* row = &y[(size_t) (t + 1) * c.outputs];
            s.convs[i].run(&x[(size_t) t * c.stride * c.inputs], row);
            for (int o = 0; o < c.outputs; ++o) row[o] = std::max(row[o], 0.f);
        }
        x.swap(y);
        steps = left;
    }

    std::copy_n(&x[kCell], kCell, s.seen.begin());
    std::array<float, 4 * kCell> gates;   // input, forget, candidate, output
    s.cell.run(s.seen.data(), gates.data());
    std::array<float, kCell> top;
    for (int i = 0; i < kCell; ++i) {
        s.memory[i] = sigmoid(gates[kCell + i]) * s.memory[i] + sigmoid(gates[i]) * std::tanh(gates[2 * kCell + i]);
        const float h = sigmoid(gates[3 * kCell + i]) * std::tanh(s.memory[i]);
        s.seen[kCell + i] = h;
        top[i] = std::max(h, 0.f);
    }
    float p = 0.f;
    s.out.run(top.data(), &p);
    return sigmoid(p);
}

void Vad::reset() {
    s_->context.fill(0.f);
    s_->seen.fill(0.f);
    s_->memory.fill(0.f);
}

}  // namespace basalt::speech
