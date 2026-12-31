// src/speech/mouth/network.cpp - see network.hpp.
#include "network.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/throw.hpp"

namespace basalt::speech::mouth {
namespace {

constexpr float kTextScale = 34.f;   // the text encoder's input scale, sqrt(1152) as BF16
constexpr int kCodebooks = Codec::kCodebooks;

}  // namespace

Network::Network(const Weights& w)
    : codec(w), text_(w, "text", {.rows = kTextRows, .cells = kTextRows, .eps = 1e-6f, .gelu = true}),
      talk_(w, "talk", {.rows = kTextRows + 1, .cells = kContext, .window = kContext, .eps = 1e-6f}),
      depth_(w, "depth", {.rows = 2, .cells = kCodebooks, .window = kCodebooks}),
      text_table_(w.at("text.table")), text_out_(w.at("text.out")), audio_table_(w.at("talk.table")), head_(w.at("talk.head")),
      depth_in_(w.at("depth.in")), depth_heads_(w.at("depth.head")), entries_(audio_table_.rows / kCodebooks) {
    if (head_.rows != kEnd + 1 || depth_heads_.rows != (kCodebooks - 1) * Codec::kCodes || text_table_.cols != text_.width() ||
        text_out_.rows != width() || audio_table_.cols != width() || depth_in_.cols != width() || depth_in_.rows != depth_.width())
        throw_runtime("speech: the shapes of the pack's text-to-speech model do not fit each other");
    const size_t text = (size_t) kTextRows * text_.width();
    text_in_ = pinned_array<float>(text);
    in_ = device_array<float>(text);
    out_ = device_array<float>(text);
    near_ = device_array<float>(2 * (size_t) width());
    logits_ = device_array<float>(kEnd + 1);
    zeros_ = device_array<int>(kCodebooks);
}

void Network::read(const std::vector<int32_t>& ids, float* rows, void* stream) {
    if (ids.size() > (size_t) kTextRows) throw_invalid("speech: a phrase of %zu tokens, the most is %d", ids.size(), kTextRows);
    const uint16_t* table = text_table_.bf16();
    const size_t cols = (size_t) text_.width();
    float* to = text_in_.get();
    for (const int32_t id : ids) {
        if (id < 0 || id >= text_table_.rows) throw_invalid("speech: token %d is outside the text encoder's table", id);
        for (size_t c = 0; c < cols; ++c) *to++ = ::basalt::kernels::f32_from_bf16(table[(size_t) id * cols + c]) * kTextScale;
    }
    const int T = (int) ids.size();
    copy(in_.get(), text_in_.get(), T * cols, stream);
    text_.run(in_.get(), out_.get(), T, {}, stream);
    product(text_out_, out_.get(), rows, T, stream);
}

void Network::embed(const int* codes, float* row, void* stream) {
    sum_rows(audio_table_.bf16(), codes ? codes : zeros_.get(), kCodebooks, entries_, width(), row, stream);
}

const float* Network::first(const float* hidden, void* stream) {
    product(head_, hidden, logits_.get(), 1, stream);
    return logits_.get();
}

const float* Network::next(const float* hidden, const int* codes, int i, void* stream) {
    // the depth decoder's position 0 is the backbone's output, position i + 1 the code of codebook i
    const int T = i == 0 ? 2 : 1;
    if (i == 0) copy(near_.get(), hidden, width(), stream);
    sum_rows(audio_table_.bf16() + (size_t) i * entries_ * width(), codes + i, 1, entries_, width(),
             near_.get() + (size_t) (T - 1) * width(), stream);
    product(depth_in_, near_.get(), in_.get(), T, stream);
    depth_.run(in_.get(), out_.get(), T, {i + 2 - T}, stream);
    Matrix head = depth_heads_;
    head.rows = Codec::kCodes;
    head.data = head.bf16() + (size_t) i * head.rows * head.cols;
    product(head, out_.get() + (size_t) (T - 1) * depth_.width(), logits_.get(), 1, stream);
    return logits_.get();
}

}  // namespace basalt::speech::mouth
