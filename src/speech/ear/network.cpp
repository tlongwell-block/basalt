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

constexpr int kSide = kHeads * kHeadDim;                          // the queries of a row
constexpr int kTextKv = kTextKvHeads * kHeadDim;                  // the decoder's own keys of a row
constexpr int kFlat = kBands / 8 * kChannels;                     // the subsampler's last map, a row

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

Network::Dense Network::dense(const std::string& name, int outputs, int inputs) const {
    return {&matrix(name, outputs, inputs), vector(name + ".bias", outputs)};
}

Network::Network(const Weights& weights, int frames, int positions)
    : weights_(weights), max_frames_(frames), max_rows_(encoder_rows(frames)), positions_(positions),
      embedding_(matrix("embedding", kVocab, kTextWidth)), bridge_(matrix("bridge", kTextWidth, kWidth)) {
    const size_t heard = (size_t) max_rows_ * kSide, own = (size_t) positions * kTextKv;
    cache_ = device_array<uint16_t>(2 * (heard + kTextLayers * (heard + own)));
    uint16_t* free = cache_.get();
    const auto attention = [&](const std::string& at, int width) {
        Attention a{};
        a.norm = vector(at + "norm", width);
        a.q_norm = vector(at + "q_norm", kHeadDim);
        a.k_norm = vector(at + "k_norm", kHeadDim);
        return a;
    };
    const auto place = [&](Attention& a, size_t plane) {
        a.k = free;
        a.v = free + plane;
        free += 2 * plane;
    };

    uint16_t* const shared = free;
    free += 2 * heard;
    for (int i = 0; i < kLayers; ++i) {
        const std::string at = "enc." + std::to_string(i) + ".";
        EncoderLayer l{};
        for (FeedForward* f : {&l.ff1, &l.ff2}) {
            const std::string ff = at + (f == &l.ff1 ? "ff1" : "ff2");
            *f = {vector(ff + ".norm", kWidth), dense(ff + ".gu", 2 * kFfn, kWidth), dense(ff + ".down", kWidth, kFfn)};
        }
        l.att = attention(at + "att.", kWidth);
        l.att.q = &matrix(at + "att.qkv", 3 * kSide, kWidth);
        l.att.o = dense(at + "att.o", kWidth, kSide);
        l.att.k = shared;
        l.att.v = shared + heard;
        l.norm = vector(at + "conv.norm", kWidth);
        l.expand = dense(at + "conv.expand", 2 * kWidth, kWidth);
        l.taps = vector(at + "conv.reach", kWidth * kReach);
        l.taps_bias = vector(at + "conv.reach.bias", kWidth);
        l.project = dense(at + "conv.project", kWidth, kWidth);
        encoder_.push_back(l);
    }
    for (int i = 0; i < kTextLayers; ++i) {
        const std::string at = "dec." + std::to_string(i) + ".";
        DecoderLayer l{};
        l.self = attention(at + "self.", kTextWidth);
        l.self.q = &matrix(at + "self.qkv", kSide + 2 * kTextKv, kTextWidth);
        l.self.o = {&matrix(at + "self.o", kTextWidth, kSide)};
        place(l.self, own);
        l.cross = attention(at + "cross.", kTextWidth);
        l.cross.q = &matrix(at + "cross.q", kSide, kTextWidth);
        l.cross.kv = &matrix(at + "cross.kv", 2 * kSide, kTextWidth);
        l.cross.o = {&matrix(at + "cross.o", kTextWidth, kSide)};
        place(l.cross, heard);
        l.ff = {vector(at + "ff.norm", kTextWidth), {&matrix(at + "ff.gu", 2 * kTextFfn, kTextWidth)},
                {&matrix(at + "ff.down", kTextWidth, kTextFfn)}};
        decoder_.push_back(l);
    }

    // the subsampler's first map is the largest thing the two work arrays hold in turn
    const size_t map = (size_t) ((frames + 3) / 4) * (kBands / 4) * kChannels;
    mel_ = device_array<float>((size_t) frames * kBands);
    x_ = device_array<float>((size_t) max_rows_ * kTextWidth);
    y_ = device_array<float>((size_t) max_rows_ * kTextWidth);
    wide_ = device_array<float>(std::max({map, (size_t) max_rows_ * 2 * kFfn, (size_t) kVocab}));
    narrow_ = device_array<float>(std::max({map, (size_t) max_rows_ * kFfn, (size_t) kTextFfn}));
    still_ = device_array<float>(kHeadDim / 2);
}

void Network::add(const Dense& d, const float* from, const float* next, int T, int width, void* stream) {
    product(*d.w, from, y_.get(), T, stream);
    residual_norm(x_.get(), y_.get(), d.bias, nullptr, next, y_.get(), T, width, kNormEps, stream);
}

void Network::feed_forward(const FeedForward& f, const float* next, int T, int width, int ffn, void* stream) {
    product(*f.gu.w, y_.get(), wide_.get(), T, stream);
    silu_gate(wide_.get(), f.gu.bias, narrow_.get(), T, ffn, stream);
    add(f.down, narrow_.get(), next, T, width, stream);
}

void Network::encode_mel(const float* mel, int frames, void* stream) {
    if (frames < 1 || frames > max_frames_) throw_invalid("speech: %d log-mel rows, the most is %d", frames, max_frames_);
    rows_ = encoder_rows(frames);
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
    float *a = wide_.get(), *b = narrow_.get();
    for (int i = first; i < end; ++i) {
        const EncoderLayer& l = encoder_[i];
        feed_forward(l.ff1, l.att.norm, rows_, kWidth, kFfn, stream);

        product(*l.att.q, y_.get(), a, rows_, stream);
        prepare_heads(a, l.att.q_norm, l.att.k_norm, kNormEps, rope, shape, {}, rows_, l.att.k, l.att.v, stream);
        attend(a, l.att.k, l.att.v, shape, {}, rows_, b, stream);
        add(l.att.o, b, l.norm, rows_, kWidth, stream);

        product(*l.expand.w, y_.get(), a, rows_, stream);
        gated_reach(a, l.expand.bias, l.taps, l.taps_bias, b, rows_, kWidth, stream);
        add(l.project, b, l.ff2.norm, rows_, kWidth, stream);

        feed_forward(l.ff2, i + 1 < kLayers ? encoder_[i + 1].ff1.norm : vector("enc.norm", kWidth), rows_, kWidth, kFfn, stream);
    }
}

void Network::start_text(void* stream) {
    const HeadShape shape{.heads = 0, .kv_heads = kHeads, .head_dim = kHeadDim, .cells = max_rows_};
    product(bridge_, y_.get(), x_.get(), rows_, stream);
    for (const DecoderLayer& l : decoder_) {
        product(*l.cross.kv, x_.get(), wide_.get(), rows_, stream);
        prepare_heads(wide_.get(), nullptr, l.cross.k_norm, kNormEps, still_.get(), shape, {}, rows_, l.cross.k, l.cross.v, stream);
    }
}

void Network::read_token(const int* token, int position, void* stream) {
    if (position < 0 || position >= positions_) throw_invalid("speech: position %d of a text of at most %d", position, positions_);
    const HeadShape own{.heads = kHeads, .kv_heads = kTextKvHeads, .head_dim = kHeadDim, .cells = positions_, .window = positions_};
    // the encoder's rows are positions a text row sees all of; its queries alone are normed, as rows without keys
    const HeadShape heard{.heads = kHeads, .kv_heads = kHeads, .head_dim = kHeadDim, .cells = max_rows_, .window = max_rows_};
    const HeadShape queries{.heads = kHeads, .kv_heads = 0, .head_dim = kHeadDim, .cells = max_rows_};
    const float* rope = vector("dec.rope", kHeadDim / 2);
    float *a = wide_.get(), *b = narrow_.get();
    sum_rows(embedding_.bf16(), token, 1, 0, kTextWidth, x_.get(), stream);
    kernels::rms_norm_rows(x_.get(), decoder_.front().self.norm, y_.get(), 1, kTextWidth, kNormEps, stream);
    for (int i = 0; i < kTextLayers; ++i) {
        const DecoderLayer& l = decoder_[i];
        product(*l.self.q, y_.get(), a, 1, stream);
        prepare_heads(a, l.self.q_norm, l.self.k_norm, kNormEps, rope, own, {position}, 1, l.self.k, l.self.v, stream);
        attend(a, l.self.k, l.self.v, own, {position}, 1, b, stream);
        add(l.self.o, b, l.cross.norm, 1, kTextWidth, stream);

        product(*l.cross.q, y_.get(), a, 1, stream);
        prepare_heads(a, l.cross.q_norm, nullptr, kNormEps, still_.get(), queries, {}, 1, nullptr, nullptr, stream);
        attend(a, l.cross.k, l.cross.v, heard, {rows_ - 1}, 1, b, stream);
        add(l.cross.o, b, l.ff.norm, 1, kTextWidth, stream);

        feed_forward(l.ff, i + 1 < kTextLayers ? decoder_[i + 1].self.norm : vector("dec.norm", kTextWidth), 1, kTextWidth, kTextFfn, stream);
    }
}

void Network::pick_token(int* token, void* stream) {
    product(embedding_, y_.get(), wide_.get(), 1, stream);
    kernels::SamplerParams likeliest;
    likeliest.greedy = true;
    kernels::sample_tokens(wide_.get(), 1, kVocab, nullptr, 0, likeliest, token, stream);
}

}  // namespace basalt::speech::ear
