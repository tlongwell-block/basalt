// src/speech/mouth/codec.cpp - see codec.hpp.
#include "codec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

#include "basalt/throw.hpp"

namespace basalt::speech {
namespace {

constexpr int kWindow = 72;   // the frames the codec's transformer sees

}  // namespace

Codec::Codec(const Weights& weights) : talk_(weights, "codec.talk", {.rows = 1, .cells = kWindow, .window = kWindow}) {
    size_t most = 0, widest = 0;   // the values between two steps, and in the wide buffer
    const auto fit = [](size_t& values, int T, int cols) { values = std::max(values, (size_t) T * cols); };
    const auto linear = [&](const std::string& name) { return Linear{&weights.at(name), weights.at(name + ".bias").f32()}; };
    const auto snake = [&](const std::string& name) {
        return Snake{weights.at(name + ".alpha").f32(), weights.at(name + ".inv_beta").f32()};
    };
    const auto ring = [&](int history, int T, int cols) {
        const int kept = (history + T + T - 1) / T * T;
        const size_t n = (size_t) kept * cols;
        rings_.emplace_back(device_array<float>(n), n * sizeof(float));
        return Ring{rings_.back().first.get(), kept, cols};
    };
    const auto conv = [&](const std::string& name, int inputs, int T, int dilation) {
        const Linear l = linear(name);
        const int taps = l.w->cols / inputs;
        if (taps < 1 || l.w->cols != taps * inputs) throw_runtime("speech: %s does not take %d inputs", name.c_str(), inputs);
        fit(widest, T, l.w->cols);
        return Conv{l, ring((taps - 1) * dilation, T, inputs), T, taps, dilation};
    };

    const Matrix& table = weights.at("codec.table");
    if (table.rows != kCodebooks * kCodes) throw_runtime("speech: the codec's table has %d rows", table.rows);
    table_ = table.f32();
    table_cols_ = table.cols;
    first_ = conv("codec.first", table.cols, 1, 1);
    in_ = linear("codec.in");
    out_ = linear("codec.out");

    int T = 1, cols = out_.w->rows;
    for (int i = 0; weights.find("codec.refine." + std::to_string(i) + ".up"); ++i) {
        const std::string at = "codec.refine." + std::to_string(i) + ".";
        Refine r{linear(at + "up"), linear(at + "depthwise"), linear(at + "norm"), linear(at + "wide"), linear(at + "narrow"), {}, 0};
        T *= r.up.w->rows / cols;
        r.T = T;
        r.ring = ring(6, T, cols);
        fit(widest, T, r.wide.w->rows);
        refine_.push_back(r);
    }
    spread_ = conv("codec.spread", cols, T, 1);
    cols = spread_.w->rows;
    fit(most, T, cols);
    for (int i = 0; weights.find("codec.block." + std::to_string(i) + ".up"); ++i) {
        const std::string at = "codec.block." + std::to_string(i) + ".";
        Block b{snake(at + "act"), conv(at + "up", cols, T, 1), 0, cols / 2, {}};
        cols = b.cols;
        T *= b.up.w->rows / cols;
        b.T = T;
        int dilation = 1;
        for (int u = 0; u < 3; ++u, dilation *= 3) {
            const std::string unit = at + std::to_string(u) + ".";
            b.units.push_back({snake(unit + "act1"), snake(unit + "act2"), conv(unit + "conv", cols, T, dilation), linear(unit + "mix")});
        }
        fit(most, T, cols);
        blocks_.push_back(std::move(b));
    }
    if (T != kSamples) throw_runtime("speech: the codec gives %d samples a frame, not %d", T, kSamples);
    end_ = snake("codec.end");
    last_ = conv("codec.last", cols, T, 1);
    wide_ = device_array<float>(widest);
    a_ = device_array<float>(most);
    b_ = device_array<float>(most);
}

void Codec::reset(void* stream) {
    for (const auto& [data, bytes] : rings_)
        check_cuda(cudaMemsetAsync(data.get(), 0, bytes, (cudaStream_t) stream), "cannot clear the codec");
}

void Codec::apply(const Linear& l, const float* x, float* y, int T, int cols, void* stream) {
    product(*l.w, x, y, T * cols / l.w->rows, stream);
    bias_residual(y, nullptr, l.bias, T, cols, stream);
}

void Codec::convolve(const Conv& c, const float* x, Snake act, const int* step, float* y, void* stream) {
    snake_to_ring(x, act.alpha, act.inv_beta, c.ring, step, c.T, stream);
    unfold(c.ring, step, c.T, c.taps, c.dilation, wide_.get(), stream);
    product(*c.w, wide_.get(), y, c.T, stream);
}

void Codec::run(const int* codes, const int* step, float* pcm, void* stream) {
    float *x = a_.get(), *y = b_.get(), *wide = wide_.get();
    sum_rows(table_, codes, kCodebooks, kCodes, table_cols_, x, stream);
    convolve(first_, x, {}, step, y, stream);
    bias_residual(y, nullptr, first_.bias, 1, first_.w->rows, stream);
    apply(in_, y, x, 1, in_.w->rows, stream);
    talk_.run(x, y, 1, {0, step}, stream);
    apply(out_, y, x, 1, out_.w->rows, stream);
    for (const Refine& r : refine_) {
        const int cols = r.ring.cols;
        apply(r.up, x, y, r.T, cols, stream);
        snake_to_ring(y, nullptr, nullptr, r.ring, step, r.T, stream);
        depthwise_norm(r.ring, step, r.depthwise.w->f32(), r.depthwise.bias, r.norm.w->f32(), r.norm.bias, 1e-6f, r.T, x, stream);
        product(*r.wide.w, x, wide, r.T, stream);
        bias_gelu(wide, r.wide.bias, r.T, r.wide.w->rows, stream);
        product(*r.narrow.w, wide, x, r.T, stream);
        bias_residual(x, y, r.narrow.bias, r.T, cols, stream);
    }
    convolve(spread_, x, {}, step, y, stream);
    bias_residual(y, nullptr, spread_.bias, spread_.T, spread_.w->rows, stream);
    std::swap(x, y);
    for (const Block& b : blocks_) {
        convolve(b.up, x, b.act, step, y, stream);
        bias_residual(y, nullptr, b.up.bias, b.T, b.cols, stream);
        std::swap(x, y);
        for (const Unit& u : b.units) {
            convolve(u.conv, x, u.act1, step, y, stream);
            snake(y, u.conv.bias, u.act2.alpha, u.act2.inv_beta, b.T, b.cols, stream);
            product(*u.mix.w, y, wide, b.T, stream);
            bias_residual(x, wide, u.mix.bias, b.T, b.cols, stream);
        }
    }
    convolve(last_, x, end_, step, y, stream);
    finish_pcm(y, last_.bias, pcm, kSamples, stream);
}

}  // namespace basalt::speech
