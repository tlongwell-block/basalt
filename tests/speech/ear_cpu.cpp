// tests/speech/ear_cpu.cpp - see ear_cpu.hpp.
#include "ear_cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

#include "gemm_cpu.hpp"
#include "shape.hpp"

namespace basalt::speech {

namespace {

using namespace ear;
using Rows = std::vector<float>;

float silu(float x) { return x / (1.f + std::exp(-x)); }

void add(Rows& x, const Rows& y) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

// columns [first, first + count) of rows of `width`
Rows columns(const Rows& x, int width, int first, int count) {
    Rows y;
    y.reserve(x.size() / width * count);
    for (size_t r = 0; r < x.size(); r += width) y.insert(y.end(), x.begin() + (ptrdiff_t) r + first, x.begin() + (ptrdiff_t) r + first + count);
    return y;
}

// A 3 x 3 convolution with stride 2 and a zero border over [times][bands][channels]; `spread`: from one channel to all.
Rows halve(const Rows& x, int times, int bands, const float* taps, const float* bias, bool spread) {
    const int out_times = (times + 1) / 2, out_bands = bands / 2;
    Rows y((size_t) out_times * out_bands * kChannels);
    for (int t = 0; t < out_times; ++t)
        for (int b = 0; b < out_bands; ++b)
            for (int c = 0; c < kChannels; ++c) {
                float sum = bias[c];
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        const int st = 2 * t + i - 1, sb = 2 * b + j - 1;
                        if (st < 0 || st >= times || sb < 0 || sb >= bands) continue;
                        const size_t cell = (size_t) st * bands + sb;
                        sum += taps[(c * 3 + i) * 3 + j] * (spread ? x[cell] : x[cell * kChannels + c]);
                    }
                y[((size_t) t * out_bands + b) * kChannels + c] = sum;
            }
    return y;
}

const TensorInfo& tensor(const GgufFile& gguf, const std::string& name, const char* type) {
    const TensorInfo* t = gguf.find(name);
    if (!t || std::string(ggml_type_name(t->type)) != type) throw std::runtime_error("no " + std::string(type) + " tensor " + name);
    return *t;
}

}  // namespace

const float* EarCpu::vector(const std::string& name) const { return (const float*) gguf_.tensor_data(tensor(gguf_, name, "F32")); }

Rows EarCpu::product(const Rows& x, const std::string& name) const {
    const TensorInfo& w = tensor(gguf_, name, "BF16");
    const int inputs = (int) w.shape[0], outputs = (int) w.shape[1], rows = (int) (x.size() / inputs);
    Rows y((size_t) rows * outputs);
    vision::gemm_bf16w(x.data(), (const uint16_t*) gguf_.tensor_data(w), y.data(), rows, outputs, inputs, threads_, false);
    if (gguf_.find(name + ".bias")) {
        const float* bias = vector(name + ".bias");
        for (size_t i = 0; i < y.size(); ++i) y[i] += bias[i % outputs];
    }
    return y;
}

Rows EarCpu::normed(const Rows& x, const std::string& weight) const {
    const size_t width = tensor(gguf_, weight, "F32").shape[0];
    const float* w = vector(weight);
    Rows y(x.size());
    for (size_t r = 0; r < x.size(); r += width) {
        double sum = 0;
        for (size_t c = 0; c < width; ++c) sum += (double) x[r + c] * x[r + c];
        const float scale = (float) (1.0 / std::sqrt(sum / (double) width + kNormEps));
        for (size_t c = 0; c < width; ++c) y[r + c] = x[r + c] * scale * w[c];
    }
    return y;
}

Rows EarCpu::feed_forward(const Rows& x, const std::string& name) const {
    const Rows g = product(normed(x, name + ".norm"), name + ".gu");
    const size_t ffn = tensor(gguf_, name + ".down", "BF16").shape[0];
    Rows h(g.size() / 2);
    for (size_t i = 0; i < h.size(); ++i) {
        const float* row = &g[i / ffn * 2 * ffn];
        h[i] = silu(row[i % ffn]) * row[ffn + i % ffn];
    }
    return product(h, name + ".down");
}

Rows EarCpu::attend(const Rows& queries, const Rows& keys, const Rows& v, int kv_heads, const float* rope, bool causal,
                    const std::string& name) const {
    constexpr int D = kHeadDim;
    Rows q = normed(queries, name + ".q_norm"), k = normed(keys, name + ".k_norm");
    auto turn = [&](Rows& x, int per_row) {
        for (size_t i = 0; i < x.size() / D; ++i)
            for (int j = 0; j < D / 2; ++j) {
                const double angle = (double) (i / per_row) * rope[j];
                float &a = x[i * D + j], &b = x[i * D + j + D / 2];
                const float c = (float) std::cos(angle), s = (float) std::sin(angle), a0 = a;
                a = a0 * c - b * s;
                b = b * c + a0 * s;
            }
    };
    if (rope) {
        turn(q, kHeads);
        turn(k, kv_heads);
    }
    const int n = (int) (q.size() / (kHeads * D)), m = (int) (k.size() / (kv_heads * D));
    Rows y(q.size());
    std::vector<double> weight((size_t) m);
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < kHeads; ++h) {
            const int kv = h / (kHeads / kv_heads), seen = causal ? t + 1 : m;
            const float* qr = &q[((size_t) t * kHeads + h) * D];
            double top = -INFINITY, total = 0;
            for (int i = 0; i < seen; ++i) {
                const float* kr = &k[((size_t) i * kv_heads + kv) * D];
                double dot = 0;
                for (int c = 0; c < D; ++c) dot += (double) qr[c] * kr[c];
                weight[i] = dot / std::sqrt((double) D);
                top = std::max(top, weight[i]);
            }
            for (int i = 0; i < seen; ++i) total += weight[i] = std::exp(weight[i] - top);
            float* out = &y[((size_t) t * kHeads + h) * D];
            for (int i = 0; i < seen; ++i) {
                const float w = (float) (weight[i] / total);
                const float* vr = &v[((size_t) i * kv_heads + kv) * D];
                for (int c = 0; c < D; ++c) out[c] += w * vr[c];
            }
        }
    return y;
}

Rows EarCpu::encode(const Rows& mel, const EarTap& tap) const {
    auto report = [&](const std::string& name, const Rows& rows) {
        if (tap) tap(name, rows);
    };
    auto active = [](Rows x) {
        for (float& v : x) v = silu(v);
        return x;
    };
    int times = (int) (mel.size() / kBands), bands = kBands;
    Rows x = active(halve(mel, times, bands, vector("sub.conv"), vector("sub.conv.bias"), true));
    for (const std::string stage : {"sub.0.", "sub.1."}) {
        times = (times + 1) / 2;
        bands /= 2;
        x = active(product(halve(x, times, bands, vector(stage + "depth"), vector(stage + "depth.bias"), false), stage + "point"));
    }
    x = product(x, "sub.flat");
    report("subsample", x);

    const int n = (int) (x.size() / kWidth);
    for (int l = 0; l < kLayers; ++l) {
        const std::string at = "enc." + std::to_string(l) + ".";
        add(x, feed_forward(x, at + "ff1"));

        constexpr int kSide = kHeads * kHeadDim;
        const Rows qkv = product(normed(x, at + "att.norm"), at + "att.qkv");
        add(x, product(attend(columns(qkv, 3 * kSide, 0, kSide), columns(qkv, 3 * kSide, kSide, kSide), columns(qkv, 3 * kSide, 2 * kSide, kSide),
                              kHeads, vector("enc.rope"), false, at + "att"), at + "att.o"));

        const Rows g = product(normed(x, at + "conv.norm"), at + "conv.expand");
        const float *taps = vector(at + "conv.reach"), *bias = vector(at + "conv.reach.bias");
        Rows y(x.size());
        for (int t = 0; t < n; ++t)
            for (int c = 0; c < kWidth; ++c) {
                float sum = bias[c];
                for (int k = 0; k < kReach; ++k) {
                    const int s = t + k - kReach / 2;
                    if (s < 0 || s >= n) continue;
                    const float* row = &g[(size_t) s * 2 * kWidth];
                    sum += taps[c * kReach + k] * row[c] / (1.f + std::exp(-row[kWidth + c]));
                }
                y[(size_t) t * kWidth + c] = silu(sum);
            }
        add(x, product(y, at + "conv.project"));

        add(x, feed_forward(x, at + "ff2"));
        report("layer." + std::to_string(l), x);
    }
    x = normed(x, "enc.norm");
    report("encoder", x);
    return product(x, "bridge");
}

Rows EarCpu::decode(const Rows& heard, const std::vector<int32_t>& tokens, const EarTap& tap) const {
    constexpr int kKv = kTextKvHeads * kHeadDim, kQkv = kTextWidth + 2 * kKv;
    const auto* embedding = (const uint16_t*) gguf_.tensor_data(tensor(gguf_, "embedding", "BF16"));
    Rows x;
    for (const int32_t id : tokens)
        for (int c = 0; c < kTextWidth; ++c) x.push_back(std::bit_cast<float>((uint32_t) embedding[(size_t) id * kTextWidth + c] << 16));
    for (int l = 0; l < kTextLayers; ++l) {
        const std::string at = "dec." + std::to_string(l) + ".";
        const Rows qkv = product(normed(x, at + "self.norm"), at + "self.qkv");
        add(x, product(attend(columns(qkv, kQkv, 0, kTextWidth), columns(qkv, kQkv, kTextWidth, kKv), columns(qkv, kQkv, kTextWidth + kKv, kKv),
                              kTextKvHeads, vector("dec.rope"), true, at + "self"), at + "self.o"));
        const Rows kv = product(heard, at + "cross.kv");
        add(x, product(attend(product(normed(x, at + "cross.norm"), at + "cross.q"), columns(kv, 2 * kTextWidth, 0, kTextWidth),
                              columns(kv, 2 * kTextWidth, kTextWidth, kTextWidth), kHeads, nullptr, false, at + "cross"), at + "cross.o"));
        add(x, feed_forward(x, at + "ff"));
        if (tap) tap("text_layer." + std::to_string(l), x);
    }
    Rows logits = product(normed(x, "dec.norm"), "embedding");
    if (tap) tap("logits", logits);
    return logits;
}

}  // namespace basalt::speech
