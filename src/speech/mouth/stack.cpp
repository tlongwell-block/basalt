// src/speech/mouth/stack.cpp - see stack.hpp.
#include "stack.hpp"

#include <algorithm>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/throw.hpp"

namespace basalt::speech {

Stack::Stack(const Weights& weights, const std::string& name, const StackPlan& plan) : plan_(plan) {
    const Matrix& rope = weights.at(name + ".rope");   // [layers][head_dim / 2]
    const auto optional = [&](const std::string& tensor) {
        const Matrix* m = weights.find(tensor);
        return m ? m->f32() : nullptr;
    };
    norm_ = weights.at(name + ".norm").f32();
    width_ = weights.at(name + ".norm").cols;
    for (int i = 0; i < rope.rows; ++i) {
        const std::string at = name + "." + std::to_string(i) + ".";
        Layer l{};
        l.qkv = &weights.at(at + "qkv");
        l.o = &weights.at(at + "o");
        l.gu = &weights.at(at + "gu");
        l.down = &weights.at(at + "down");
        l.norm1 = weights.at(at + "norm1").f32();
        l.norm2 = weights.at(at + "norm2").f32();
        l.post1 = optional(at + "post1");
        l.post2 = optional(at + "post2");
        l.q_norm = optional(at + "q_norm");
        l.k_norm = optional(at + "k_norm");
        l.rope = rope.f32() + (size_t) i * rope.cols;
        layers_.push_back(l);
    }
    if (layers_.empty()) throw_runtime("speech: %s has no layers", name.c_str());
    const Layer& first = layers_.front();
    shape_.head_dim = 2 * rope.cols;
    shape_.heads = first.o->cols / shape_.head_dim;
    shape_.kv_heads = (first.qkv->rows / shape_.head_dim - shape_.heads) / 2;
    shape_.cells = plan.cells;
    shape_.window = plan.window;
    ffn_ = first.down->cols;
    for (const Layer& l : layers_)
        if (shape_.kv_heads < 1 || shape_.heads % shape_.kv_heads != 0 || l.qkv->cols != width_ || l.o->rows != width_ ||
            l.o->cols != shape_.heads * shape_.head_dim || l.qkv->rows != (shape_.heads + 2 * shape_.kv_heads) * shape_.head_dim ||
            l.gu->rows != 2 * ffn_ || l.gu->cols != width_ || l.down->rows != width_ || l.down->cols != ffn_)
            throw_runtime("speech: the shapes of %s do not fit each other", name.c_str());

    const size_t plane = (size_t) plan.cells * shape_.kv_heads * shape_.head_dim;
    cache_ = device_array<uint16_t>(2 * plane * layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        layers_[i].k = cache_.get() + 2 * plane * i;
        layers_[i].v = layers_[i].k + plane;
    }
    heads_ = device_array<float>((size_t) plan.rows * first.qkv->rows);
    mixed_ = device_array<float>((size_t) plan.rows * first.o->cols);
    gated_ = device_array<float>((size_t) plan.rows * 2 * ffn_);
    hidden_ = device_array<float>((size_t) plan.rows * ffn_);
    int widest = 0;
    for (const Layer& l : layers_)
        for (const Matrix* m : {l.qkv, l.o, l.gu, l.down})
            if (m->q8()) widest = std::max(widest, m->cols);
    if (widest) scratch_ = device_array<uint8_t>(product_scratch_bytes(widest, plan.rows));
}

void Stack::run(float* x, float* out, int T, Position pos, void* stream) {
    if (T < 1 || T > plan_.rows) throw_invalid("speech: %d rows for a stack of at most %d", T, plan_.rows);
    // `out` holds each step's normed input until the last one leaves the result there
    kernels::rms_norm_rows(x, layers_.front().norm1, out, T, width_, plan_.eps, stream);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        product(*l.qkv, out, heads_.get(), T, stream, scratch_.get());
        prepare_heads(heads_.get(), l.q_norm, l.k_norm, plan_.eps, l.rope, shape_, pos, T, l.k, l.v, stream);
        attend(heads_.get(), l.k, l.v, shape_, pos, T, mixed_.get(), stream);
        product(*l.o, mixed_.get(), out, T, stream, scratch_.get());
        residual_norm(x, out, nullptr, l.post1, l.norm2, out, T, width_, plan_.eps, stream);
        product(*l.gu, out, gated_.get(), T, stream, scratch_.get());
        if (plan_.gelu) gelu_gate(gated_.get(), hidden_.get(), T, ffn_, stream);
        else kernels::swiglu_scaled(gated_.get(), gated_.get() + ffn_, nullptr, nullptr, hidden_.get(), T, ffn_, 2 * ffn_, stream);
        product(*l.down, hidden_.get(), out, T, stream, scratch_.get());
        residual_norm(x, out, nullptr, l.post2, i + 1 < layers_.size() ? layers_[i + 1].norm1 : norm_, out, T, width_, plan_.eps, stream);
    }
}

}  // namespace basalt::speech
