// src/speech/kernels.cuh - the device steps of the speech models between their matrix products.
//
// Rows are time steps, row-major, FP32 unless said otherwise. Every launcher can be captured in a graph: a value that
// changes from one replay to the next is read from the device.
#pragma once

#include <cstdint>

namespace basalt::speech {

/// A position: `base`, plus the device's `*dev` when given.
struct Position {
    int base = 0;
    const int* dev = nullptr;
};

/// The last `rows` rows of a stream that grows by a fixed number of rows a step, written round and round. `rows` is a
/// multiple of the rows a step adds.
struct Ring {
    float* data = nullptr;
    int rows = 0, cols = 0;
};

/// One attention layer's shape. Keys and values are FP16 [cells][kv_heads][head_dim]; position p sits in cell p % cells.
struct HeadShape {
    int heads = 0, kv_heads = 0, head_dim = 0;   ///< head_dim 64, 128 or 256
    int cells = 0;
    int window = 0;        ///< a row sees this many positions up to and with its own; 0: every row sees every row
};

/// out[c] = sum over g of table[g * stride + ids[g]][c].
void sum_rows(const uint16_t* table, const int* ids, int groups, int stride, int cols, float* out, void* stream);
void sum_rows(const float* table, const int* ids, int groups, int stride, int cols, float* out, void* stream);

/// qkv [T][(heads + 2 kv_heads) head_dim]: q normed and rotated in place, k and v written to the cache at `pos` + t.
/// `q_norm` / `k_norm` null: no norm. The rotation pairs dims i and i + head_dim / 2 with `inv_freq[i]`.
void prepare_heads(float* qkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq, HeadShape s,
                   Position pos, int T, uint16_t* k, uint16_t* v, void* stream);
/// out [T][heads * head_dim]: scaled dot-product attention of the queries in `qkv` over the cache.
void attend(const float* qkv, const uint16_t* k, const uint16_t* v, HeadShape s, Position pos, int T, float* out, void* stream);

/// x += y + bias, y normed by `post` first (`bias` or `post` null: without it), then out = rms_norm(x) * w. cols a
/// multiple of 128; `out` may be `y`.
void residual_norm(float* x, const float* y, const float* bias, const float* post, const float* w, float* out, int T, int cols,
                   float eps, void* stream);
/// h[t][c] = gelu_tanh(gu[t][c]) * gu[t][width + c].
void gelu_gate(const float* gu, float* h, int T, int width, void* stream);

/// ring row (step T + t) = snake(x[t]), snake(v) = v + inv_beta sin(alpha v)^2; `alpha` null: x[t] itself.
void snake_to_ring(const float* x, const float* alpha, const float* inv_beta, Ring ring, const int* step, int T, void* stream);
/// x = snake(x + bias) in place.
void snake(float* x, const float* bias, const float* alpha, const float* inv_beta, int T, int cols, void* stream);
/// out[t] = the `taps` ring rows that end at the step's row t, `dilation` apart, oldest first, side by side.
void unfold(Ring ring, const int* step, int T, int taps, int dilation, float* out, void* stream);
/// out[t] = layer_norm(sum over k of ring row (t - 6 + k) * w[c][k] + bias[c]): a causal depthwise convolution of 7 taps.
void depthwise_norm(Ring ring, const int* step, const float* w, const float* bias, const float* norm_w, const float* norm_b,
                    float eps, int T, float* out, void* stream);
/// x[t][c] = gelu(x[t][c] + bias[c]), the exact form.
void bias_gelu(float* x, const float* bias, int T, int cols, void* stream);
/// x[t][c] += y[t][c] + bias[c]; `y` null: the bias alone.
void bias_residual(float* x, const float* y, const float* bias, int T, int cols, void* stream);
/// pcm[t] = clamp(x[t] + bias, -1, 1).
void finish_pcm(const float* x, const float* bias, float* pcm, int T, void* stream);

}  // namespace basalt::speech
