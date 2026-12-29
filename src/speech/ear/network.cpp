// src/speech/ear/network.cpp - see network.hpp.
#include "network.hpp"

#include <cuda_runtime.h>

#include <algorithm>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/throw.hpp"
#include "ear_kernels.cuh"

namespace basalt::speech::ear {
namespace {

constexpr int kSide = kHeads * kHeadDim;          // the queries of a row
constexpr int kFlat = kBands / 8 * kChannels;     // the subsampler's last map, a row

}  // namespace

const Matrix& Network::matrix(const std::string& name, int outputs, int inputs) const {
    const Matrix& m = weights_.at(name);
    (void) m.bf16();
    if (m.rows != outputs || m.cols != inputs)
        throw_runtime("speech: %s is %d x %d, not %d x %d", name.c_str(), m.rows, m.cols, outputs, inputs);
    return m;
}

const float* Network::vector(const std::string& name, int values) const {
    const Matrix& m = weights_.at(name);
    if ((int64_t) m.rows * m.cols != values) throw_runtime("speech: %s is %d x %d, not %d values", name.c_str(), m.rows, m.cols, values);
    return m.f32();
}

Network::Network(const Weights& weights, int frames, int positions)
    : weights_(weights), max_rows_(encoder_rows(frames)), positions_(positions) {
    const auto dense = [&](const std::string& name, int outputs, int inputs, bool bias) {
        return Dense{&matrix(name, outputs, inputs), bias ? vector(name + ".bias", outputs) : nullptr};
    };
    const auto gated = [&](const std::string& at, int width, int ffn, bool bias) {
        return FeedForward{vector(at + ".norm", width), dense(at + ".gu", 2 * ffn, width, bias), dense(at + ".down", width, ffn, bias)};
    };
    const auto attention = [&](const std::string& at, const char* q, int kv_heads, int width, bool bias) {
        return Attention{vector(at + ".norm", width), vector(at + ".q_norm", kHeadDim), vector(at + ".k_norm", kHeadDim),
                         &matrix(at + q, kSide + 2 * kv_heads * kHeadDim, width), dense(at + ".o", width, kSide, bias)};
    };
    const auto cache = [](int cells, int kv_heads) {
        const size_t values = (size_t) cells * kv_heads * kHeadDim;
        return Cache{device_array<uint16_t>(values), device_array<uint16_t>(values)};
    };
    for (int i = 0; i < kLayers; ++i) {
        const std::string at = "enc." + std::to_string(i) + ".";
        encoder_.push_back({.ff1 = gated(at + "ff1", kWidth, kFfn, true),
                            .ff2 = gated(at + "ff2", kWidth, kFfn, true),
                            .att = attention(at + "att", ".qkv", kHeads, kWidth, true),
                            .norm = vector(at + "conv.norm", kWidth),
                            .expand = dense(at + "conv.expand", 2 * kWidth, kWidth, true),
                            .taps = vector(at + "conv.reach", kWidth * kReach),
                            .taps_bias = vector(at + "conv.reach.bias", kWidth),
                            .project = dense(at + "conv.project", kWidth, kWidth, true)});
    }
    for (int i = 0; i < kTextLayers; ++i) {
        const std::string at = "dec." + std::to_string(i) + ".";
        decoder_.push_back({.self = attention(at + "self", ".qkv", kTextKvHeads, kTextWidth, false),
                            .cross = attention(at + "cross", ".q", 0, kTextWidth, false),
                            .cross_kv = &matrix(at + "cross.kv", 2 * kSide, kTextWidth),
                            .ff = gated(at + "ff", kTextWidth, kTextFfn, false),
                            .said = cache(positions, kTextKvHeads),
                            .heard = cache(max_rows_, kHeads)});
    }
    clip_ = cache(max_rows_, kHeads);

    // the subsampler's first map is the largest thing the two work arrays hold in turn
    const size_t rows = (size_t) max_rows_, map = 2 * rows * (kBands / 4) * kChannels;
    mel_ = device_array<float>(8 * rows * kBands);
    x_ = device_array<float>(rows * kTextWidth);
    y_ = device_array<float>(rows * kTextWidth);
    wide_ = device_array<float>(std::max({map, rows * 2 * kFfn, (size_t) kVocab}));
    narrow_ = device_array<float>(std::max({map, rows * kFfn, (size_t) kTextFfn}));
    still_ = device_array<float>(kHeadDim / 2);
}

void Network::add(const Dense& d, const float* from, const float* next, int T, void* stream) {
    product(*d.w, from, y_.get(), T, stream);
    residual_norm(x_.get(), y_.get(), d.bias, nullptr, next, y_.get(), T, d.w->rows, kNormEps, stream);
}

void Network::feed_forward(const FeedForward& f, const float* next, int T, void* stream) {
    product(*f.gu.w, y_.get(), wide_.get(), T, stream);
    silu_gate(wide_.get(), f.gu.bias, narrow_.get(), T, f.down.w->cols, stream);
    add(f.down, narrow_.get(), next, T, stream);
}

void Network::self_attention(const Attention& a, const Cache& cache, const float* rope, const HeadShape& shape, int position,
                             const float* next, int T, void* stream) {
    product(*a.q, y_.get(), wide_.get(), T, stream);
    prepare_heads(wide_.get(), a.q_norm, a.k_norm, kNormEps, rope, shape, {position}, T, cache.k.get(), cache.v.get(), stream);
    attend(wide_.get(), cache.k.get(), cache.v.get(), shape, {position}, T, narrow_.get(), stream);
    add(a.o, narrow_.get(), next, T, stream);
}

void Network::encode_mel(const float* mel, int frames, void* stream) {
    rows_ = encoder_rows(frames);
    if (frames < 1 || rows_ > max_rows_) throw_invalid("speech: %d log-mel rows, the most is %d", frames, 8 * max_rows_);
    check_cuda(cudaMemcpyAsync(mel_.get(), mel, (size_t) frames * kBands * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t) stream),
               "cannot copy a clip");
    const int times = (frames + 3) / 4;
    float *a = wide_.get(), *b = narrow_.get();
    const auto taps = [&](const char* name) { return vector(name, kChannels * 9); };
    const auto shift = [&](const char* name) { return vector(name, kChannels); };
    subsample_mel(mel_.get(), frames, taps("sub.conv"), shift("sub.conv.bias"), taps("sub.0.depth"), shift("sub.0.depth.bias"), a, stream);
    product(matrix("sub.0.point", kChannels, kChannels), a, b, times * (kBands / 4), stream);
    subsample_depth(b, times, kBands / 4, shift("sub.0.point.bias"), taps("sub.1.depth"), shift("sub.1.depth.bias"), a, stream);
    product(matrix("sub.1.point", kChannels, kChannels), a, b, rows_ * (kBands / 8), stream);
    bias_silu(b, shift("sub.1.point.bias"), rows_ * (kBands / 8), kChannels, stream);
    product(matrix("sub.flat", kWidth, kFlat), b, x_.get(), rows_, stream);
    bias_residual(x_.get(), nullptr, vector("sub.flat.bias", kWidth), rows_, kWidth, stream);
    kernels::rms_norm_rows(x_.get(), encoder_.front().ff1.norm, y_.get(), rows_, kWidth, kNormEps, stream);
}

void Network::encode_layers(int first, int end, void* stream) {
    const HeadShape shape{.heads = kHeads, .kv_heads = kHeads, .head_dim = kHeadDim, .cells = max_rows_};
    const float* rope = vector("enc.rope", kHeadDim / 2);
    for (int i = first; i < end; ++i) {
        const EncoderLayer& l = encoder_[i];
        feed_forward(l.ff1, l.att.norm, rows_, stream);
        self_attention(l.att, clip_, rope, shape, 0, l.norm, rows_, stream);
        product(*l.expand.w, y_.get(), wide_.get(), rows_, stream);
        gated_reach(wide_.get(), l.expand.bias, l.taps, l.taps_bias, narrow_.get(), rows_, kWidth, stream);
        add(l.project, narrow_.get(), l.ff2.norm, rows_, stream);
        feed_forward(l.ff2, i + 1 < kLayers ? encoder_[i + 1].ff1.norm : vector("enc.norm", kWidth), rows_, stream);
    }
    if (end < kLayers) return;

    // the decoder's keys and values of the rows
    const HeadShape keys{.heads = 0, .kv_heads = kHeads, .head_dim = kHeadDim, .cells = max_rows_};
    product(matrix("bridge", kTextWidth, kWidth), y_.get(), x_.get(), rows_, stream);
    for (const DecoderLayer& l : decoder_) {
        product(*l.cross_kv, x_.get(), wide_.get(), rows_, stream);
        prepare_heads(wide_.get(), nullptr, l.cross.k_norm, kNormEps, still_.get(), keys, {}, rows_, l.heard.k.get(), l.heard.v.get(), stream);
    }
}

void Network::read_token(const int* token, int position, void* stream) {
    if (position < 0 || position >= positions_) throw_invalid("speech: position %d of a text of at most %d", position, positions_);
    const HeadShape own{.heads = kHeads, .kv_heads = kTextKvHeads, .head_dim = kHeadDim, .cells = positions_, .window = positions_};
    // the encoder's rows are positions a text row sees all of; its queries alone are normed, as rows without keys
    const HeadShape queries{.heads = kHeads, .kv_heads = 0, .head_dim = kHeadDim, .cells = max_rows_};
    const HeadShape heard{.heads = kHeads, .kv_heads = kHeads, .head_dim = kHeadDim, .cells = max_rows_, .window = max_rows_};
    const float* rope = vector("dec.rope", kHeadDim / 2);
    sum_rows(matrix("embedding", kVocab, kTextWidth).bf16(), token, 1, 0, kTextWidth, x_.get(), stream);
    kernels::rms_norm_rows(x_.get(), decoder_.front().self.norm, y_.get(), 1, kTextWidth, kNormEps, stream);
    for (int i = 0; i < kTextLayers; ++i) {
        const DecoderLayer& l = decoder_[i];
        self_attention(l.self, l.said, rope, own, position, l.cross.norm, 1, stream);
        product(*l.cross.q, y_.get(), wide_.get(), 1, stream);
        prepare_heads(wide_.get(), l.cross.q_norm, nullptr, kNormEps, still_.get(), queries, {}, 1, nullptr, nullptr, stream);
        attend(wide_.get(), l.heard.k.get(), l.heard.v.get(), heard, {rows_ - 1}, 1, narrow_.get(), stream);
        add(l.cross.o, narrow_.get(), l.ff.norm, 1, stream);
        feed_forward(l.ff, i + 1 < kTextLayers ? decoder_[i + 1].self.norm : vector("dec.norm", kTextWidth), 1, stream);
    }
}

void Network::pick_token(int* token, void* stream) {
    product(matrix("embedding", kVocab, kTextWidth), y_.get(), wide_.get(), 1, stream);
    kernels::SamplerParams likeliest;
    likeliest.greedy = true;
    kernels::sample_tokens(wide_.get(), 1, kVocab, nullptr, 0, likeliest, token, stream);
}

}  // namespace basalt::speech::ear
