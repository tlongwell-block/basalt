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
    const Matrix& table = weights.at("codec.table");
    table_ = table.f32();
    table_cols_ = table.cols;
    if (table.rows != kCodebooks * kCodes) throw_runtime("speech: the codec's table has %d rows", table.rows);
    first_ = conv(weights, "codec.first", table.cols, 1, 1);
    in_ = &weights.at("codec.in");
    in_bias_ = weights.at("codec.in.bias").f32();
    out_ = &weights.at("codec.out");
    out_bias_ = weights.at("codec.out.bias").f32();

    int T = 1, cols = out_->rows;
    for (int i = 0; weights.find("codec.refine." + std::to_string(i) + ".up"); ++i) {
        const std::string at = "codec.refine." + std::to_string(i) + ".";
        Refine r{};
        r.up = &weights.at(at + "up");
        r.up_bias = weights.at(at + "up.bias").f32();
        T *= r.up->rows / cols;
        r.T = T;
        r.ring = ring(6, T, cols);
        r.w = weights.at(at + "depthwise").f32();
        r.bias = weights.at(at + "depthwise.bias").f32();
        r.norm = weights.at(at + "norm").f32();
        r.norm_bias = weights.at(at + "norm.bias").f32();
        r.wide = &weights.at(at + "wide");
        r.wide_bias = weights.at(at + "wide.bias").f32();
        r.narrow = &weights.at(at + "narrow");
        r.narrow_bias = weights.at(at + "narrow.bias").f32();
        refine_.push_back(r);
    }
    spread_ = conv(weights, "codec.spread", cols, T, 1);
    cols = spread_.w->rows;
    // the most values between two steps, and in the wide buffer: a convolution's inputs or a refinement's wide rows
    size_t rows_most = (size_t) T * cols, wide_most = std::max(first_.w->cols, T * spread_.w->cols);
    for (const Refine& r : refine_) wide_most = std::max(wide_most, (size_t) r.T * r.wide->rows);
    for (int i = 0; weights.find("codec.block." + std::to_string(i) + ".up"); ++i) {
        const std::string at = "codec.block." + std::to_string(i) + ".";
        Block b{};
        b.act = snake_at(weights, at + "act");
        b.up = conv(weights, at + "up", cols, T, 1);
        b.cols = cols / 2;
        b.rate = b.up.w->rows / b.cols;
        wide_most = std::max(wide_most, (size_t) T * b.up.w->cols);
        T *= b.rate;
        cols = b.cols;
        int dilation = 1;
        for (int u = 0; u < 3; ++u, dilation *= 3) {
            const std::string unit = at + std::to_string(u) + ".";
            b.units.push_back({snake_at(weights, unit + "act1"), snake_at(weights, unit + "act2"),
                               conv(weights, unit + "conv", cols, T, dilation), &weights.at(unit + "mix"),
                               weights.at(unit + "mix.bias").f32()});
            wide_most = std::max(wide_most, (size_t) T * b.units.back().conv.w->cols);
        }
        rows_most = std::max(rows_most, (size_t) T * cols);
        blocks_.push_back(std::move(b));
    }
    if (T != kSamples) throw_runtime("speech: the codec gives %d samples a frame, not %d", T, kSamples);
    end_ = snake_at(weights, "codec.end");
    last_ = conv(weights, "codec.last", cols, T, 1);
    wide_ = device_array<float>(wide_most);
    a_ = device_array<float>(rows_most);
    b_ = device_array<float>(rows_most);
}

Codec::Snake Codec::snake_at(const Weights& weights, const std::string& name) const {
    return {weights.at(name + ".alpha").f32(), weights.at(name + ".inv_beta").f32()};
}

Ring Codec::ring(int history, int T, int cols) {
    const int rows = (history + T + T - 1) / T * T;
    ring_bytes_.push_back((size_t) rows * cols * sizeof(float));
    rings_.push_back(device_array<float>((size_t) rows * cols));
    return {rings_.back().get(), rows, cols};
}

Codec::Conv Codec::conv(const Weights& weights, const std::string& name, int inputs, int T, int dilation) {
    Conv c;
    c.w = &weights.at(name);
    c.bias = weights.at(name + ".bias").f32();
    c.T = T;
    c.taps = c.w->cols / inputs;
    c.dilation = dilation;
    if (c.taps < 1 || c.w->cols != c.taps * inputs) throw_runtime("speech: %s does not take %d inputs", name.c_str(), inputs);
    c.ring = ring((c.taps - 1) * dilation, T, inputs);
    return c;
}

void Codec::reset(void* stream) {
    for (size_t i = 0; i < rings_.size(); ++i)
        check_cuda(cudaMemsetAsync(rings_[i].get(), 0, ring_bytes_[i], (cudaStream_t) stream), "cannot clear the codec");
}

void Codec::convolve(const Conv& c, const float* x, Snake act, const int* step, float* y, void* stream) {
    snake_to_ring(x, act.alpha, act.inv_beta, c.ring, step, c.T, stream);
    unfold(c.ring, step, c.T, c.taps, c.dilation, wide_.get(), stream);
    product(*c.w, wide_.get(), y, c.T, stream);
}

void Codec::run(const int* codes, const int* step, float* pcm, void* stream) {
    float *x = a_.get(), *y = b_.get();
    sum_rows(table_, codes, kCodebooks, kCodes, table_cols_, x, stream);
    convolve(first_, x, {}, step, y, stream);
    bias_residual(y, nullptr, first_.bias, 1, first_.w->rows, stream);
    product(*in_, y, x, 1, stream);
    bias_residual(x, nullptr, in_bias_, 1, in_->rows, stream);
    talk_.run(x, y, 1, {0, step}, stream);
    product(*out_, y, x, 1, stream);
    bias_residual(x, nullptr, out_bias_, 1, out_->rows, stream);
    for (const Refine& r : refine_) {
        // one row in gives r.up->rows / cols rows out, side by side
        const int cols = r.ring.cols, before = r.T / (r.up->rows / cols);
        product(*r.up, x, y, before, stream);
        bias_residual(y, nullptr, r.up_bias, r.T, cols, stream);
        snake_to_ring(y, nullptr, nullptr, r.ring, step, r.T, stream);
        depthwise_norm(r.ring, step, r.w, r.bias, r.norm, r.norm_bias, 1e-6f, r.T, x, stream);
        product(*r.wide, x, wide_.get(), r.T, stream);
        bias_gelu(wide_.get(), r.wide_bias, r.T, r.wide->rows, stream);
        product(*r.narrow, wide_.get(), x, r.T, stream);
        bias_residual(x, y, r.narrow_bias, r.T, cols, stream);
    }
    convolve(spread_, x, {}, step, y, stream);
    std::swap(x, y);
    bias_residual(x, nullptr, spread_.bias, spread_.T, spread_.w->rows, stream);
    for (const Block& b : blocks_) {
        convolve(b.up, x, b.act, step, y, stream);
        std::swap(x, y);
        const int T = b.up.T * b.rate;
        bias_residual(x, nullptr, b.up.bias, T, b.cols, stream);
        for (const Unit& u : b.units) {
            convolve(u.conv, x, u.act1, step, y, stream);
            snake(y, u.conv.bias, u.act2.alpha, u.act2.inv_beta, T, b.cols, stream);
            product(*u.mix, y, wide_.get(), T, stream);
            bias_residual(x, wide_.get(), u.mix_bias, T, b.cols, stream);
        }
    }
    convolve(last_, x, end_, step, y, stream);
    finish_pcm(y, last_.bias, pcm, kSamples, stream);
}

}  // namespace basalt::speech
