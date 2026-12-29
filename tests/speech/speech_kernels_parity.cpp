// tests/speech/speech_kernels_parity.cpp - the kernels the speech models share against plain loops, on random rows of the
// models' shapes, and the int8 products the voice reads its weights with. A row's result must not depend on how many rows
// a launch has. Prints each kernel's largest absolute and relative error, its time a launch and its GB/s.
// Exits 77 without a GPU.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "kernel_rows.hpp"
#include "kernels.cuh"

namespace {

using namespace basalt::speech;
using namespace kernel_rows;
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;
using Halves = std::vector<uint16_t>;

constexpr double kHalfGate = 5e-4;   // rounding to FP16 alone is 2^-11

Halves halves(const Rows& x) {
    Halves h(x.size());
    std::transform(x.begin(), x.end(), h.begin(), f16_from_f32);
    return h;
}
Rows floats(const Halves& h) {
    Rows x(h.size());
    std::transform(h.begin(), h.end(), x.begin(), f32_from_f16);
    return x;
}
template <class T>
std::vector<T> last(const std::vector<T>& x, size_t n) { return {x.end() - (std::ptrdiff_t) n, x.end()}; }
int wrapped(int64_t i, int n) { return (int) ((i % n + n) % n); }
/// 1 / rms of n values.
double inverse_rms(const float* x, int n, double eps) {
    double sq = 0;
    for (int c = 0; c < n; ++c) sq += (double) x[c] * x[c];
    return 1. / std::sqrt(sq / n + eps);
}

// ---- a transformer's layer

void heads(const std::string& who, HeadShape s, bool normed, bool turned, int T, int pos, bool timed) {
    const int D = s.head_dim, units = s.heads + 2 * s.kv_heads, plane = s.kv_heads * D;
    const float eps = 1e-6f;
    const Rows x = random_rows((size_t) T * units * D, 2.f), q_norm = random_rows(D, 1.f), k_norm = random_rows(D, 1.f);
    Rows inv_freq(D / 2);
    for (int i = 0; turned && i < D / 2; ++i) inv_freq[i] = (float) std::pow(1e4, -2. * i / D);
    Rows q = x, k((size_t) T * plane), v((size_t) T * plane);
    for (int t = 0; t < T; ++t)
        for (int u = 0; u < units; ++u) {
            const float* row = &x[((size_t) t * units + u) * D];
            if (u >= s.heads + s.kv_heads) {
                std::copy_n(row, D, &v[(size_t) t * plane + (u - s.heads - s.kv_heads) * D]);
                continue;
            }
            const Rows& w = u < s.heads ? q_norm : k_norm;
            const double inv = inverse_rms(row, D, eps);
            float* to = u < s.heads ? &q[((size_t) t * units + u) * D] : &k[(size_t) t * plane + (u - s.heads) * D];
            for (int c = 0; c < D / 2; ++c) {
                // the angle is an FP32 product in the model too
                const double angle = (float) (pos + t) * inv_freq[c], cs = std::cos(angle), sn = std::sin(angle);
                const double a = row[c] * (normed ? inv * w[c] : 1.), b = row[c + D / 2] * (normed ? inv * w[c + D / 2] : 1.);
                to[c] = (float) (a * cs - b * sn);
                to[c + D / 2] = (float) (a * sn + b * cs);
            }
        }

    const auto dq = up(q_norm), dk = up(k_norm), df = up(inv_freq);
    const float *by_q = normed ? dq.get() : nullptr, *by_k = normed ? dk.get() : nullptr, *turn = turned ? df.get() : nullptr;
    const auto kc = device_array<uint16_t>(std::max(1, s.cells * plane)), vc = device_array<uint16_t>(std::max(1, s.cells * plane));
    const auto cells = [&](const DeviceArray<uint16_t>& cache, int from, int rows) {
        const Halves all = down(cache.get(), (size_t) s.cells * plane);
        Halves out;
        for (int t = 0; t < rows; ++t) {
            const uint16_t* row = &all[(size_t) wrapped(from + t, s.cells) * plane];
            out.insert(out.end(), row, row + plane);
        }
        return out;
    };
    const std::string name = "prepare_heads " + who;
    auto dx = up(x);
    const auto offset = up(std::vector<int>{3});   // part of the position is read from the device
    const auto launch = [&] {
        prepare_heads(dx.get(), by_q, by_k, eps, turn, s, {pos - 3, offset.get()}, T, kc.get(), vc.get(), nullptr);
    };
    launch();
    const Rows got = down(dx.get(), x.size());
    if (s.heads) compare(name.c_str(), T, got, q, 5e-6);
    Halves got_k, got_v;
    if (plane) {
        got_k = cells(kc, pos, T);
        got_v = cells(vc, pos, T);
        compare((name + " k").c_str(), T, floats(got_k), k, kHalfGate);
        compare((name + " v").c_str(), T, floats(got_v), floats(halves(v)), 0);
    }

    auto one = up(last(x, (size_t) units * D));
    prepare_heads(one.get(), by_q, by_k, eps, turn, s, {pos + T - 1}, 1, kc.get(), vc.get(), nullptr);
    same_alone(name.c_str(), T, down(one.get(), (size_t) units * D), got);
    if (plane) {
        same_alone((name + " k").c_str(), T, floats(cells(kc, pos + T - 1, 1)), floats(got_k));
        same_alone((name + " v").c_str(), T, floats(cells(vc, pos + T - 1, 1)), floats(got_v));
    }
    if (timed) time(name.c_str(), T, (size_t) T * ((units + s.heads) * D * sizeof(float) + 2 * plane * sizeof(uint16_t)), launch);
}

void attention(const std::string& who, HeadShape s, int T, int pos, float spread, bool timed) {
    const int D = s.head_dim, units = s.heads + 2 * s.kv_heads, plane = s.kv_heads * D, share = s.heads / s.kv_heads;
    const Rows q = random_rows((size_t) T * units * D, spread);
    const Halves kh = halves(random_rows((size_t) s.cells * plane, spread)), vh = halves(random_rows((size_t) s.cells * plane, 1.f));
    const Rows k = floats(kh), v = floats(vh);
    Rows want((size_t) T * s.heads * D);
    size_t seen_most = 0;
    std::vector<double> score, sum(D);
    for (int t = 0; t < T; ++t) {
        const int p = pos + t, first = s.window ? std::max(0, p + 1 - s.window) : 0, end = s.window ? p + 1 : T;
        seen_most = std::max(seen_most, (size_t) (end - first));
        for (int h = 0; h < s.heads; ++h) {
            const float* qr = &q[((size_t) t * units + h) * D];
            const auto row = [&](const Rows& cache, int c) { return &cache[(size_t) (c % s.cells) * plane + h / share * D]; };
            score.assign(end - first, 0.);
            for (int c = first; c < end; ++c) {
                const float* kr = row(k, c);
                for (int i = 0; i < D; ++i) score[c - first] += (double) qr[i] * kr[i];
                score[c - first] /= std::sqrt((double) D);
            }
            const double best = *std::max_element(score.begin(), score.end());
            double mass = 0;
            std::fill(sum.begin(), sum.end(), 0.);
            for (int c = first; c < end; ++c) {
                const double w = std::exp(score[c - first] - best);
                const float* vr = row(v, c);
                mass += w;
                for (int i = 0; i < D; ++i) sum[i] += w * vr[i];
            }
            for (int i = 0; i < D; ++i) want[((size_t) t * s.heads + h) * D + i] = (float) (sum[i] / mass);
        }
    }

    const auto dq = up(q), out = device_array<float>(want.size());
    const auto dk = up(kh), dv = up(vh);
    const std::string name = "attend " + who + " at " + std::to_string(pos);
    const auto launch = [&] { attend(dq.get(), dk.get(), dv.get(), s, {pos}, T, out.get(), nullptr); };
    launch();
    const Rows got = down(out.get(), want.size());
    compare(name.c_str(), T, got, want, 1e-5);
    // without a window a row's result is over the launch's rows, so there is no such row alone
    if (s.window) {
        const auto one = up(last(q, (size_t) units * D));
        attend(one.get(), dk.get(), dv.get(), s, {pos + T - 1}, 1, out.get(), nullptr);
        same_alone(name.c_str(), T, down(out.get(), (size_t) s.heads * D), got);
    }
    const size_t cached = std::min<size_t>(s.cells, s.window ? seen_most + T - 1 : T);
    if (timed) time(name.c_str(), T, 2 * want.size() * sizeof(float) + cached * 2 * plane * sizeof(uint16_t), launch);
}

void residual(int T, int cols, bool with_bias, bool with_post, float eps, bool timed) {
    const size_t n = (size_t) T * cols;
    const Rows x = random_rows(n, 3.f), y = random_rows(n, 0.7f), bias = random_rows(cols, 0.3f);
    const Rows post = random_rows(cols, 0.5f), w = random_rows(cols, 1.f);
    Rows sum(n), want(n);
    for (int t = 0; t < T; ++t) {
        const size_t at = (size_t) t * cols;
        const double in = inverse_rms(&y[at], cols, eps);
        double sq = 0;
        std::vector<double> row(cols);
        for (int c = 0; c < cols; ++c) {
            row[c] = (double) x[at + c] + (with_post ? y[at + c] * in * post[c] : y[at + c]) + (with_bias ? bias[c] : 0.);
            sq += row[c] * row[c];
        }
        const double inv = 1. / std::sqrt(sq / cols + eps);
        for (int c = 0; c < cols; ++c) {
            sum[at + c] = (float) row[c];
            want[at + c] = (float) (row[c] * inv * w[c]);
        }
    }
    const auto db = up(bias), dp = up(post), dw = up(w);
    // the models write the norm over `y`
    const auto run = [&](float* to_x, float* to_y, int rows) {
        residual_norm(to_x, to_y, with_bias ? db.get() : nullptr, with_post ? dp.get() : nullptr, dw.get(), to_y, rows, cols, eps, nullptr);
    };
    auto dx = up(x), dy = up(y);
    run(dx.get(), dy.get(), T);
    const std::string name = "residual_norm " + std::to_string(cols) + (with_bias ? " bias" : "") + (with_post ? " post" : "");
    const Rows got_x = down(dx.get(), n), got = down(dy.get(), n);
    compare((name + " x").c_str(), T, got_x, sum);
    compare(name.c_str(), T, got, want);
    auto one_x = up(last(x, cols)), one_y = up(last(y, cols));
    run(one_x.get(), one_y.get(), 1);
    same_alone((name + " x").c_str(), T, down(one_x.get(), cols), got_x);
    same_alone(name.c_str(), T, down(one_y.get(), cols), got);
    if (timed) time(name.c_str(), T, 4 * n * sizeof(float), [&] { run(dx.get(), dy.get(), T); });
}

void gate(int T, int width, bool timed) {
    const Rows gu = random_rows((size_t) T * 2 * width, 1.5f);
    Rows want((size_t) T * width);
    for (size_t i = 0; i < want.size(); ++i) {
        const size_t at = i / width * 2 * width + i % width;
        const double g = gu[at];
        want[i] = (float) (0.5 * g * (1. + std::tanh(std::sqrt(2. / M_PI) * g * (1. + 0.044715 * g * g))) * gu[at + width]);
    }
    const auto dg = up(gu), out = device_array<float>(want.size());
    const auto launch = [&] { gelu_gate(dg.get(), out.get(), T, width, nullptr); };
    launch();
    const Rows got = down(out.get(), want.size());
    compare("gelu_gate", T, got, want);
    gelu_gate(dg.get() + (size_t) (T - 1) * 2 * width, out.get(), 1, width, nullptr);
    same_alone("gelu_gate", T, down(out.get(), width), got);
    if (timed) time("gelu_gate", T, (gu.size() + want.size()) * sizeof(float), launch);
}

template <class W>
void rows_of_tables(const char* what, int groups, int codes, int cols, bool timed) {
    Rows table = random_rows((size_t) groups * codes * cols, 1.f);
    std::vector<W> stored(table.size());
    for (size_t i = 0; i < table.size(); ++i) {
        if constexpr (std::is_same_v<W, float>) stored[i] = table[i];
        else {
            uint32_t bits;
            std::memcpy(&bits, &table[i], sizeof bits);
            stored[i] = (uint16_t) (bits >> 16);
            table[i] = basalt::kernels::f32_from_bf16(stored[i]);
        }
    }
    std::vector<int> ids(groups);
    for (int& id : ids) id = (int) (rng() % codes);
    ids.back() = codes - 1;
    Rows want(cols);
    for (int c = 0; c < cols; ++c) {
        double sum = 0;
        for (int g = 0; g < groups; ++g) sum += table[((size_t) g * codes + ids[g]) * cols + c];
        want[c] = (float) sum;
    }
    const auto dt = up(stored);
    const auto di = up(ids);
    const auto out = device_array<float>(cols);
    const auto launch = [&] { sum_rows(dt.get(), di.get(), groups, codes, cols, out.get(), nullptr); };
    launch();
    compare(what, groups, down(out.get(), cols), want);
    if (timed) time(what, groups, (size_t) cols * (groups * sizeof(W) + sizeof(float)), launch);
}

// ---- the codec's convolutions. A ring's row for the step's row t is counted from the stream's start.

double snaked(double v, const Rows& alpha, const Rows& inv_beta, int c) {
    const double s = std::sin(alpha[c] * v);
    return v + inv_beta[c] * s * s;
}

void into_ring(int T, int cols, int history, int step, bool with_snake, bool timed) {
    const int rows = (history + T + T - 1) / T * T;
    const Rows x = random_rows((size_t) T * cols, 1.5f), alpha = random_rows(cols, 1.f), inv_beta = random_rows(cols, 1.f);
    Rows want = random_rows((size_t) rows * cols, 1.f);
    const auto dr = up(want), before = up(want), dx = up(x), da = up(alpha), db = up(inv_beta);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c) {
            const float v = x[(size_t) t * cols + c];
            want[(size_t) wrapped((int64_t) step * T + t, rows) * cols + c] = with_snake ? (float) snaked(v, alpha, inv_beta, c) : v;
        }
    const auto ds = up(std::vector<int>{step}), last_step = up(std::vector<int>{step * T + T - 1});
    const float *a = with_snake ? da.get() : nullptr, *b = with_snake ? db.get() : nullptr;
    const std::string name = "snake_to_ring " + std::to_string(cols) + (with_snake ? "" : " copy");
    const auto launch = [&] { snake_to_ring(dx.get(), a, b, {dr.get(), rows, cols}, ds.get(), T, nullptr); };
    launch();
    const Rows got = down(dr.get(), want.size());
    compare(name.c_str(), T, got, want, with_snake ? 2e-6 : 0);
    snake_to_ring(dx.get() + (size_t) (T - 1) * cols, a, b, {before.get(), rows, cols}, last_step.get(), 1, nullptr);
    const size_t at = (size_t) wrapped((int64_t) step * T + T - 1, rows) * cols;
    same_alone(name.c_str(), T, down(before.get() + at, cols), Rows(&got[at], &got[at] + cols));
    if (timed) time(name.c_str(), T, 2 * x.size() * sizeof(float), launch);
}

void in_place_snake(int T, int cols, bool timed) {
    const Rows x = random_rows((size_t) T * cols, 1.5f), bias = random_rows(cols, 0.3f);
    const Rows alpha = random_rows(cols, 1.f), inv_beta = random_rows(cols, 1.f);
    Rows want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = (float) snaked((double) x[i] + bias[i % cols], alpha, inv_beta, (int) (i % cols));
    auto dx = up(x), one = up(last(x, cols));
    const auto db = up(bias), da = up(alpha), di = up(inv_beta);
    snake(dx.get(), db.get(), da.get(), di.get(), T, cols, nullptr);
    const Rows got = down(dx.get(), x.size());
    const std::string name = "snake " + std::to_string(cols);
    compare(name.c_str(), T, got, want);
    snake(one.get(), db.get(), da.get(), di.get(), 1, cols, nullptr);
    same_alone(name.c_str(), T, down(one.get(), cols), got);
    if (timed) time(name.c_str(), T, 2 * x.size() * sizeof(float), [&] { snake(dx.get(), db.get(), da.get(), di.get(), T, cols, nullptr); });
}

void unfolded(int T, int cols, int taps, int dilation, int step, bool timed) {
    const int history = (taps - 1) * dilation, rows = (history + T + T - 1) / T * T, wide = taps * cols;
    const Rows ring = random_rows((size_t) rows * cols, 1.f);
    Rows want((size_t) T * wide);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < taps; ++k) {
            const int row = wrapped((int64_t) step * T + t - (int64_t) (taps - 1 - k) * dilation, rows);
            std::copy_n(&ring[(size_t) row * cols], cols, &want[(size_t) t * wide + k * cols]);
        }
    const auto dr = up(ring), out = device_array<float>(want.size());
    const auto ds = up(std::vector<int>{step}), last_step = up(std::vector<int>{step * T + T - 1});
    const Ring r{dr.get(), rows, cols};
    const std::string name = "unfold " + std::to_string(cols) + "x" + std::to_string(taps) + " by " + std::to_string(dilation);
    const auto launch = [&] { unfold(r, ds.get(), T, taps, dilation, out.get(), nullptr); };
    launch();
    const Rows got = down(out.get(), want.size());
    compare(name.c_str(), T, got, want, 0);
    unfold(r, last_step.get(), 1, taps, dilation, out.get(), nullptr);
    same_alone(name.c_str(), T, down(out.get(), wide), got);
    // the rows read overlap: the ring once
    if (timed) time(name.c_str(), T, (ring.size() + want.size()) * sizeof(float), launch);
}

void depthwise(int T, int cols, int step, bool timed) {
    const int rows = (6 + T + T - 1) / T * T;
    const float eps = 1e-6f;
    const Rows ring = random_rows((size_t) rows * cols, 1.f), w = random_rows((size_t) cols * 7, 0.4f), bias = random_rows(cols, 0.3f);
    const Rows norm_w = random_rows(cols, 1.f), norm_b = random_rows(cols, 0.3f);
    Rows want((size_t) T * cols);
    for (int t = 0; t < T; ++t) {
        std::vector<double> row(cols);
        double mean = 0, sq = 0;
        for (int c = 0; c < cols; ++c) {
            row[c] = bias[c];
            for (int k = 0; k < 7; ++k)
                row[c] += (double) ring[(size_t) wrapped((int64_t) step * T + t - 6 + k, rows) * cols + c] * w[(size_t) c * 7 + k];
            mean += row[c] / cols;
        }
        for (const double v : row) sq += (v - mean) * (v - mean);
        for (int c = 0; c < cols; ++c)
            want[(size_t) t * cols + c] = (float) ((row[c] - mean) / std::sqrt(sq / cols + eps) * norm_w[c] + norm_b[c]);
    }
    const auto dr = up(ring), dw = up(w), db = up(bias), dn = up(norm_w), dnb = up(norm_b), out = device_array<float>(want.size());
    const auto ds = up(std::vector<int>{step}), last_step = up(std::vector<int>{step * T + T - 1});
    const Ring r{dr.get(), rows, cols};
    const auto launch = [&] { depthwise_norm(r, ds.get(), dw.get(), db.get(), dn.get(), dnb.get(), eps, T, out.get(), nullptr); };
    launch();
    const Rows got = down(out.get(), want.size());
    compare("depthwise_norm", T, got, want);
    depthwise_norm(r, last_step.get(), dw.get(), db.get(), dn.get(), dnb.get(), eps, 1, out.get(), nullptr);
    same_alone("depthwise_norm", T, down(out.get(), cols), got);
    if (timed) time("depthwise_norm", T, (ring.size() + w.size() + want.size()) * sizeof(float), launch);
}

void biases(int T, int cols, bool timed) {
    const size_t n = (size_t) T * cols;
    const Rows x = random_rows(n, 1.5f), y = random_rows(n, 1.f), bias = random_rows(cols, 0.3f);
    const auto db = up(bias), dy = up(y);
    const auto check = [&](const char* what, const Rows& want, size_t bytes, const auto& run) {
        auto dx = up(x), one = up(last(x, cols));
        run(dx.get(), dy.get(), T);
        const Rows got = down(dx.get(), n);
        compare(what, T, got, want);
        run(one.get(), dy.get() + n - cols, 1);
        same_alone(what, T, down(one.get(), cols), got);
        if (timed) time(what, T, bytes, [&] { run(dx.get(), dy.get(), T); });
    };
    Rows activated(n), added(n), plain(n);
    for (size_t i = 0; i < n; ++i) {
        const double v = (double) x[i] + bias[i % cols];
        activated[i] = (float) (0.5 * v * std::erfc(-v * std::sqrt(0.5)));
        added[i] = (float) (v + y[i]);
        plain[i] = (float) v;
    }
    check("bias_gelu", activated, 2 * n * sizeof(float),
          [&](float* to, const float*, int rows) { bias_gelu(to, db.get(), rows, cols, nullptr); });
    check("bias_residual", added, 3 * n * sizeof(float),
          [&](float* to, const float* from, int rows) { bias_residual(to, from, db.get(), rows, cols, nullptr); });
    check("bias_residual alone", plain, 2 * n * sizeof(float),
          [&](float* to, const float*, int rows) { bias_residual(to, nullptr, db.get(), rows, cols, nullptr); });
}

void samples(int T) {
    const Rows x = random_rows(T, 0.8f), bias{0.05f};
    Rows want(T);
    for (int t = 0; t < T; ++t) want[t] = (float) std::clamp((double) x[t] + bias[0], -1., 1.);
    const auto dx = up(x), db = up(bias), out = device_array<float>(T);
    const auto launch = [&] { finish_pcm(dx.get(), db.get(), out.get(), T, nullptr); };
    launch();
    const Rows got = down(out.get(), T);
    compare("finish_pcm", T, got, want);
    finish_pcm(dx.get() + T - 1, db.get(), out.get(), 1, nullptr);
    same_alone("finish_pcm", T, down(out.get(), 1), got);
    time("finish_pcm", T, 2 * (size_t) T * sizeof(float), launch);
}

// ---- the int8 products: a Q8_0 weight split into planes as the loader does it, times rows rounded to int8

struct Q80 { uint16_t scale; int8_t codes[32]; };
struct Q81 { uint16_t scale, sum; int8_t codes[32]; };
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36);

/// `stream` is one of its own, as the product demands; the plain copies wait for it.
void int8_product(const std::string& who, int rows, int cols, std::initializer_list<int> widths, cudaStream_t stream) {
    const int per_row = cols / 32;
    std::vector<Q80> blocks((size_t) rows * per_row);
    std::uniform_real_distribution<float> scale(1e-4f, 2e-3f);
    for (Q80& b : blocks) {
        b.scale = f16_from_f32(scale(rng));
        for (int8_t& c : b.codes) c = (int8_t) ((int) (rng() % 255) - 127);
    }
    const size_t codes = (size_t) rows * cols, bytes = blocks.size() * sizeof(Q80);
    const auto stored = up(blocks);
    const auto planes = device_array<uint8_t>(bytes);
    basalt::kernels::wgemm::q8_planes(stored.get(), rows, cols, planes.get(), nullptr);
    const std::vector<uint8_t> split = down(planes.get(), bytes);
    size_t wrong = 0;
    for (size_t b = 0; b < blocks.size(); ++b)
        wrong += std::memcmp(&split[b * 32], blocks[b].codes, 32) != 0 || std::memcmp(&split[codes + b * 2], &blocks[b].scale, 2) != 0;
    bad += wrong != 0;
    std::printf("%-28s %zu of %zu blocks differ%s\n", ("q8_planes " + who).c_str(), wrong, blocks.size(), wrong ? "   <-- WRONG" : "");

    const Matrix w{planes.get(), rows, cols, 8};
    const std::string name = "product " + who;
    for (const int T : widths) {
        const Rows x = random_rows((size_t) T * cols, 1.f);
        const auto dx = up(x), y = device_array<float>((size_t) T * rows);
        const size_t scratch_bytes = product_scratch_bytes(cols, T);
        const auto scratch = device_array<uint8_t>(scratch_bytes);
        const auto launch = [&] { product(w, dx.get(), y.get(), T, stream, scratch.get()); };
        launch();
        const Rows got = down(y.get(), (size_t) T * rows);
        // the rows as the kernel rounded them: every value within the rounding of its block's scale
        const std::vector<Q81> q = down((const Q81*) scratch.get(), (size_t) T * per_row);
        size_t off = scratch_bytes == q.size() * sizeof(Q81) ? 0 : q.size();
        for (size_t b = 0; b < q.size(); ++b) {
            const double d = f32_from_f16(q[b].scale);
            double most = 0;
            for (int i = 0; i < 32; ++i) most = std::max(most, (double) std::fabs(x[b * 32 + i]));
            bool ok = std::fabs(d * 127 - most) <= 1e-3 * most;
            for (int i = 0; i < 32; ++i) ok = ok && std::fabs(d * q[b].codes[i] - x[b * 32 + i]) <= 0.6 * d;
            off += !ok;
        }
        bad += off != 0;
        if (off) std::printf("%s: %zu of %zu blocks of the rows rounded wrongly   <-- WRONG\n", name.c_str(), off, q.size());

        Rows want((size_t) T * rows);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < rows; ++r) {
                double sum = 0;
                for (int b = 0; b < per_row; ++b) {
                    const Q81& a = q[(size_t) t * per_row + b];
                    const Q80& m = blocks[(size_t) r * per_row + b];
                    int dot = 0;
                    for (int i = 0; i < 32; ++i) dot += a.codes[i] * m.codes[i];
                    sum += (double) dot * f32_from_f16(a.scale) * f32_from_f16(m.scale);
                }
                want[(size_t) t * rows + r] = (float) sum;
            }
        compare(name.c_str(), T, got, want);
        product(w, dx.get() + (size_t) (T - 1) * cols, y.get(), 1, stream, scratch.get());
        same_alone(name.c_str(), T, down(y.get(), rows), got);
        time(name.c_str(), T, bytes + (x.size() + want.size()) * sizeof(float) + scratch_bytes, launch, stream);
    }
}

}  // namespace

int main() try {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;

    const HeadShape talk{16, 8, 128, 2048, 2048}, depth{8, 2, 128, 16, 16}, text{4, 1, 256, 256, 0}, codec{16, 16, 64, 72, 72};
    const HeadShape encoder{8, 8, 128, 438, 0}, decoder{8, 4, 128, 1024, 1024}, heard{8, 8, 128, 438, 438};
    for (const int T : {1, 2, 40, 257}) {
        heads("talk", talk, true, true, T, 2047, T == 1 || T == 257);
        heads("encoder", encoder, true, true, T, 3, T == 257);
    }
    for (const int T : {1, 2}) heads("depth", depth, true, true, T, 15, true);
    for (const int T : {1, 256}) heads("text", text, true, true, T, 3, T == 256);
    heads("codec", codec, false, true, 1, 500, true);
    heads("queries only", {8, 0, 128, 438, 0}, true, false, 1, 3, true);
    heads("keys only", {0, 8, 128, 438, 0}, true, false, 438, 3, true);

    for (const float spread : {1.f, 2.f}) {   // even weights, then ones that few positions take
        const bool timed = spread == 1.f;
        for (const int pos : {0, 30, 31, 32, 300, 2047, 5000}) attention("talk", talk, 1, pos, spread, timed && (pos == 300 || pos == 2047));
        attention("talk", talk, 257, 0, spread, timed);
        attention("talk", talk, 40, 1000, spread, false);
        for (const int pos : {0, 1, 14}) attention("depth", depth, 2, pos, spread, timed && pos == 14);
        attention("depth", depth, 1, 15, spread, timed);
        for (const int T : {1, 31, 256}) attention("text", text, T, 0, spread, timed && T == 256);
        for (const int pos : {0, 71, 500}) attention("codec", codec, 1, pos, spread, timed && pos == 500);
        for (const int T : {13, 438}) attention("encoder", encoder, T, 0, spread, timed && T == 438);
        attention("decoder", decoder, 1, 200, spread, timed);
        for (const int pos : {12, 437}) attention("heard", heard, 1, pos, spread, timed && pos == 437);
    }

    for (const int T : {1, 2, 257}) {
        residual(T, 2048, false, false, 1e-6f, T != 2);        // talk
        residual(T, 1024, false, false, 1e-6f, T == 2);        // depth
        residual(T, 1152, false, true, 1e-6f, T == 257);       // text
        residual(T, 768, true, false, 2.44140625e-10f, T == 257);   // encoder
        residual(T, 512, false, false, 1e-5f, T == 1);         // codec
    }
    for (const int T : {1, 2, 256}) gate(T, 6912, T == 256);

    rows_of_tables<uint16_t>("sum_rows BF16", 16, 2051, 2048, true);
    rows_of_tables<uint16_t>("sum_rows BF16", 1, 2051, 2048, true);
    rows_of_tables<float>("sum_rows F32", 16, 2048, 512, true);

    struct Layer { int T, cols, taps; };
    for (const int step : {0, 1, 7, 90001}) {
        const bool timed = step == 7;
        for (const Layer l : {Layer{1, 512, 3}, {4, 1024, 7}, {32, 768, 7}, {160, 384, 7}, {640, 192, 7}, {1920, 96, 7}})
            for (const int dilation : {1, 3, 9}) {
                if (dilation > 1 && l.cols > 768) continue;
                into_ring(l.T, l.cols, (l.taps - 1) * dilation, step, l.taps == 7, timed && dilation == 1);
                unfolded(l.T, l.cols, l.taps, dilation, step, timed);
            }
        for (const int T : {2, 4}) {
            into_ring(T, 1024, 6, step, false, timed);
            depthwise(T, 1024, step, timed);
        }
    }
    for (const Layer l : {Layer{1, 96, 7}, {32, 768, 7}, {160, 384, 7}, {640, 192, 7}, {1920, 96, 7}}) {
        in_place_snake(l.T, l.cols, l.T > 1);
        biases(l.T, l.cols, l.T > 1);
    }
    biases(4, 4096, true);
    for (const int T : {1, 1920}) samples(T);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "cannot make a stream");
    int8_product("talk qkv", 4096, 2048, {1, 257}, stream);
    int8_product("talk o", 2048, 2048, {1}, stream);
    int8_product("talk gu", 12288, 2048, {1}, stream);
    int8_product("talk down", 2048, 6144, {1, 33}, stream);
    int8_product("depth qkv", 1536, 1024, {1, 2}, stream);
    int8_product("depth gu", 16384, 1024, {1, 2}, stream);
    int8_product("depth down", 1024, 8192, {1, 2}, stream);
    (void) cudaStreamDestroy(stream);

    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
