#include "engram.hpp"
#include "kernel_test.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace kt = basalt::models::mistral5::kernel_test;

constexpr int kRows = 5;
constexpr int kStreamRow = kStreams * kEngramWidth;
constexpr int kTrunkOff = 2 * kEngramWidth;
constexpr float kEps = 1e-5f;

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(cudaError_t status) { expect(status == cudaSuccess, cudaGetErrorString(status)); }

template <class T>
struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    explicit Device(const std::vector<T>& src) : Device(src.size()) { upload(src); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(ptr); }
    void upload(const std::vector<T>& src) const {
        check(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> dst(n);
        check(cudaMemcpy(dst.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
};

double project(const uint16_t* weights, const float* memory) {
    double sum = 0.0;
    for (int i = 0; i < kEngramInput; ++i) sum += double(bk::f32_from_f16(weights[i])) * memory[i];
    return sum;
}

double reference_gain(const float* x, const double* k, const float* gate) {
    double x_sq = 0.0, k_sq = 0.0;
    for (int i = 0; i < kEngramWidth; ++i) {
        x_sq += double(x[i]) * x[i];
        k_sq += k[i] * k[i];
    }
    const double x_rms = std::sqrt(x_sq / kEngramWidth + kEps);
    const double k_rms = std::sqrt(k_sq / kEngramWidth + kEps);
    double sum = 0.0;
    for (int i = 0; i < kEngramWidth; ++i) sum += (x[i] / x_rms) * (k[i] / k_rms) * gate[i];
    const double dot = sum / std::sqrt(double(kEngramWidth));
    const double root = std::sqrt(std::max(std::abs(dot), 1e-6));
    return 0.8 * std::max(0.0, kt::sig(dot < 0.0 ? -root : root) - 0.05);
}

void parity(bool bench) {
    kt::Rng codes(5916);
    std::vector<uint8_t> raw(kRows * kEngramRawBytes);
    std::vector<float> memory(kRows * kEngramInput);
    for (size_t b = 0; b < raw.size() / 34; ++b) {
        const uint16_t bits = b % 97 == 0 ? 0x8001 : bk::f16_from_f32(std::ldexp(1.f, -int(7 + codes.next() % 5)));
        raw[b * 34] = uint8_t(bits);
        raw[b * 34 + 1] = uint8_t(bits >> 8);
        for (int i = 0; i < 32; ++i) {
            const int8_t code = int8_t(codes.next());
            raw[b * 34 + 2 + i] = uint8_t(code);
            memory[b * 32 + i] = bk::f32_from_f16(bits) * code;
        }
    }
    const auto gate = kt::seeded_uniform(kEngramWidth, 0.75f, 1.25f, 5527);
    const std::vector<float> keep{1.f, 0.f, 1.f, 1.f, 1.f};
    auto initial = kt::seeded_uniform(kRows * kStreamRow, -1.f, 1.f, 1663);
    std::fill_n(initial.data() + 3 * kStreamRow + kTrunkOff, kEngramWidth, 0.f);

    std::vector<uint16_t> weights(size_t(kEngramProjection) * kEngramInput);
    kt::Rng rng(2087);
    for (uint16_t& w : weights) w = bk::f16_from_f32((rng.unit() - 0.5f) * 0.04f);

    std::vector<double> keys(kRows * kEngramWidth), gain(kRows);
    for (int r = 0; r < kRows; ++r) {
        if (keep[r] == 0.f) continue;
        auto* key = keys.data() + r * kEngramWidth;
        for (int i = 0; i < kEngramWidth; ++i)
            key[i] = project(weights.data() + size_t(i) * kEngramInput, memory.data() + r * kEngramInput);
        auto* x = initial.data() + r * kStreamRow + kTrunkOff;
        if (r == 2) for (int i = 0; i < kEngramWidth; ++i) x[i] = -float(key[i]);
        gain[r] = reference_gain(x, key, gate.data());
    }
    expect(gain[0] > 0.0 && gain[2] == 0.0 && gain[3] > 0.0, "gate fixture coverage");
    std::vector<double> reference(initial.begin(), initial.end());
    for (int r = 0; r < kRows; ++r) {
        if (gain[r] == 0.0) continue;
        for (int i = 0; i < kEngramWidth; ++i) {
            const double v = project(weights.data() + size_t(i + kEngramWidth) * kEngramInput,
                                     memory.data() + r * kEngramInput);
            reference[r * kStreamRow + kTrunkOff + i] += gain[r] * v;
        }
    }

    Device<float> d_streams(initial), d_gate(gate), d_keep(keep);
    Device<float> d_memory(memory.size()), scratch(kRows * kEngramScratch);
    const Device<uint8_t> d_raw(raw);
    const Device<uint16_t> d_weights(weights);
    const auto run = [&](int offset, int rows, float strength = 1.f) {
        engram_apply(d_streams.ptr + offset * kStreamRow, d_memory.ptr + offset * kEngramInput, d_weights.ptr,
                     d_gate.ptr, d_keep.ptr + offset, scratch.ptr + offset * kEngramScratch, rows, kEps, strength, nullptr);
    };
    {
        const bk::PdlScope pdl(true, true);
        engram_dequant(d_raw.ptr, d_memory.ptr, kRows, nullptr);
        run(0, kRows);
    }
    const auto dequantized = d_memory.read(memory.size());
    expect(std::memcmp(dequantized.data(), memory.data(), memory.size() * sizeof(float)) == 0, "Q8_0 dequantization");
    const auto got = d_streams.read(initial.size());
    const auto intermediates = scratch.read(kRows * kEngramScratch);
    std::vector<float> got_keys;
    std::vector<double> ref_keys;
    for (int r = 0; r < kRows; ++r) {
        const auto* slot = intermediates.data() + r * kEngramScratch;
        if (keep[r] != 0.f) {
            got_keys.insert(got_keys.end(), slot, slot + kEngramWidth);
            const auto* key = keys.data() + r * kEngramWidth;
            ref_keys.insert(ref_keys.end(), key, key + kEngramWidth);
        }
        const auto* before = initial.data() + r * kStreamRow;
        const auto* after = got.data() + r * kStreamRow;
        const int unchanged = gain[r] == 0.0 ? kStreamRow : kTrunkOff;
        expect(std::memcmp(before, after, unchanged * sizeof(float)) == 0, "masked residual changed");
        const float got_gain = slot[kEngramWidth];
        expect(gain[r] == 0.0 ? got_gain == 0.f : std::abs(got_gain - gain[r]) <= 2e-5, "gate gain differs");
    }
    kt::report_error("Engram key", got_keys, ref_keys);
    kt::report_error("Engram residual", got, reference);
    for (size_t i = 0; i < got_keys.size(); ++i)
        expect(std::abs(got_keys[i] - ref_keys[i]) <= 2e-5, "key exceeds parity tolerance");
    for (size_t i = 0; i < got.size(); ++i)
        expect(std::abs(got[i] - reference[i]) <= 2e-5, "residual exceeds parity tolerance");

    d_streams.upload(initial);
    for (int r = 0; r < kRows; ++r) run(r, 1);
    const auto singles = d_streams.read(initial.size());
    expect(std::memcmp(singles.data(), got.data(), got.size() * sizeof(float)) == 0, "window/row dependence");

    // Compare both column counts against single rows, including partial tiles and sparse inputs.
    constexpr int kWideRows = 300;
    std::vector<float> wide_init(kWideRows * kStreamRow), wide_mem(kWideRows * kEngramInput), wide_keep(kWideRows);
    for (int r = 0; r < kWideRows; ++r) {
        const int src = r % kRows;
        std::copy_n(initial.data() + src * kStreamRow, kStreamRow, wide_init.data() + r * kStreamRow);
        std::copy_n(memory.data() + src * kEngramInput, kEngramInput, wide_mem.data() + r * kEngramInput);
        wide_keep[r] = (r % 7 == 0) ? 0.f : keep[src];
    }
    Device<float> dw_streams(wide_init), dw_mem(wide_mem), dw_keep(wide_keep);
    Device<float> dw_scratch(kWideRows * kEngramScratch);
    for (int r = 0; r < kWideRows; ++r) {
        engram_apply(dw_streams.ptr + r * kStreamRow, dw_mem.ptr + r * kEngramInput, d_weights.ptr,
                     d_gate.ptr, dw_keep.ptr + r, dw_scratch.ptr + r * kEngramScratch, 1, kEps, 1.f, nullptr);
    }
    const auto wide_ref = dw_streams.read(wide_init.size());
    const auto wide_ref_scr = dw_scratch.read(kWideRows * kEngramScratch);
    for (int n : {1, 2, 4, 5, 8, 9, 12, 16, 17, 31, 32, 33, 60, 65, kWideRows}) {
        dw_streams.upload(wide_init);
        check(cudaMemset(dw_scratch.ptr, 0, size_t(n) * kEngramScratch * sizeof(float)));
        engram_apply(dw_streams.ptr, dw_mem.ptr, d_weights.ptr, d_gate.ptr, dw_keep.ptr, dw_scratch.ptr,
                     n, kEps, 1.f, nullptr);
        const auto wide_got = dw_streams.read(size_t(n) * kStreamRow);
        expect(std::memcmp(wide_got.data(), wide_ref.data(), size_t(n) * kStreamRow * sizeof(float)) == 0,
               "column-count bit parity");
        const auto wide_got_scr = dw_scratch.read(size_t(n) * kEngramScratch);
        for (int r = 0; r < n; ++r) {
            const auto* gslot = wide_got_scr.data() + r * kEngramScratch;
            const auto* rslot = wide_ref_scr.data() + r * kEngramScratch;
            if (wide_keep[r] != 0.f) {
                expect(std::memcmp(gslot, rslot, kEngramWidth * sizeof(float)) == 0, "column-count key bit parity");
            }
            expect(std::memcmp(gslot + kEngramWidth, rslot + kEngramWidth, sizeof(float)) == 0,
                   "column-count gain bit parity");
        }
    }

    d_streams.upload(initial);
    run(0, kRows, 0.f);
    const auto disabled = d_streams.read(initial.size());
    expect(std::memcmp(disabled.data(), initial.data(), initial.size() * sizeof(float)) == 0, "zero-strength residual changed");

    if (bench) {
        const double key_bytes = double(kEngramWidth) * kEngramInput * sizeof(uint16_t);
        d_streams.upload(initial);
        const double gated_us = kt::time_us([&] { run(2, 1); });
        constexpr int prefill_rows = 256;
        std::vector<float> prompt(prefill_rows * kStreamRow), prompt_memory(prefill_rows * kEngramInput);
        for (int r = 0; r < prefill_rows; ++r) {
            auto* row = prompt.data() + r * kStreamRow;
            std::copy_n(initial.data() + 2 * kStreamRow, kStreamRow, row);
            if (r % 16 == 0) for (int i = kTrunkOff; i < kStreamRow; ++i) row[i] = -row[i];
            std::copy_n(memory.data() + 2 * kEngramInput, kEngramInput, prompt_memory.data() + r * kEngramInput);
        }
        Device<float> p_streams(prompt), p_memory(prompt_memory), p_keep(std::vector<float>(prefill_rows, 1.f));
        Device<float> p_scratch(prefill_rows * kEngramScratch);
        const double prefill_us = kt::time_us([&] {
            engram_apply(p_streams.ptr, p_memory.ptr, d_weights.ptr, d_gate.ptr, p_keep.ptr, p_scratch.ptr,
                         prefill_rows, kEps, 1.f, nullptr);
        });
        const auto gains = p_scratch.read(prefill_rows * kEngramScratch);
        int active = 0;
        for (int r = 0; r < prefill_rows; ++r) active += gains[r * kEngramScratch + kEngramWidth] != 0.f;
        d_gate.upload(std::vector<float>(kEngramWidth, 0.f));
        const double active_us = kt::time_us([&] { run(3, 1); });
        check(cudaDeviceSynchronize());
        std::printf("Engram decode thresholded %.2f us, %.1f GB/s of weights\n", gated_us, key_bytes / (gated_us * 1e3));
        std::printf("Engram decode active %.2f us, %.1f GB/s of weights\n", active_us, 2 * key_bytes / (active_us * 1e3));
        std::printf("Engram prefill %d rows (%d active) %.2f us\n", prefill_rows, active, prefill_us);
        for (int n : {4, 5, 12, 31, 32, 33, 40, 50, 60, 1024}) {
            std::vector<float> bp(size_t(n) * kStreamRow), bm(size_t(n) * kEngramInput);
            for (int r = 0; r < n; ++r) {
                auto* row = bp.data() + size_t(r) * kStreamRow;
                std::copy_n(initial.data() + 2 * kStreamRow, kStreamRow, row);
                if (r % 16 == 0) for (int i = kTrunkOff; i < kStreamRow; ++i) row[i] = -row[i];
                std::copy_n(memory.data() + 2 * kEngramInput, kEngramInput, bm.data() + size_t(r) * kEngramInput);
            }
            Device<float> bs(bp), bmem(bm), bk_dev(std::vector<float>(size_t(n), 1.f));
            Device<float> bscr(size_t(n) * kEngramScratch);
            const double us = kt::time_us([&] {
                engram_apply(bs.ptr, bmem.ptr, d_weights.ptr, d_gate.ptr, bk_dev.ptr, bscr.ptr,
                             n, kEps, 1.f, nullptr);
            });
            std::printf("Engram batch/slice %d rows %.2f us\n", n, us);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("mistral5_engram_parity: no CUDA device");
        return 77;
    }
    try {
        parity(argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    } catch (const std::exception& e) {
        std::printf("mistral5_engram_parity: %s\n", e.what());
        return 1;
    }
    return 0;
}
