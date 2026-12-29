// src/speech/weights.hpp - a speech model's weights on the card, and the products that read them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

namespace basalt::speech {

/// Throws with `what` and CUDA's text when `status` (a cudaError_t) is an error.
void check_cuda(int status, const char* what);

/// Device memory, zeroed, freed with its owner.
struct DeviceFree { void operator()(void* p) const; };
template <class T>
using DeviceArray = std::unique_ptr<T[], DeviceFree>;
void* device_zeros(size_t bytes);
template <class T>
DeviceArray<T> device_array(size_t n) { return DeviceArray<T>((T*) device_zeros(n * sizeof(T))); }

/// A weight [rows][cols], row-major; the dimensions past the last count as rows.
struct Matrix {
    const void* data = nullptr;
    int rows = 0, cols = 0;
    uint32_t type = 0;   ///< the GGUF type: F32, BF16 or Q8_0

    const float* f32() const;       ///< throws when the weight is not F32
    const uint16_t* bf16() const;   ///< throws when the weight is not BF16
    /// Whether it is Q8_0: int8 with an FP16 scale for every 32 values of a row, on the card all codes, then all scales.
    bool q8() const;
};

/// The text-to-speech tensors that stay in the mapped file.
inline constexpr std::initializer_list<std::string_view> kMouthOnHost = {"text.table", "voice.codes"};

/// The tensors of a GGUF stored in a speech pack, copied to the current card in one block. The names in `on_host` stay
/// in the mapped file.
class Weights {
public:
    explicit Weights(const core::FileRange& gguf, std::initializer_list<std::string_view> on_host = {});
    /// The size of that block, from the file alone.
    static size_t card_bytes(const core::FileRange& gguf, std::initializer_list<std::string_view> on_host = {});

    /// The tensor; throws when the pack has none of that name.
    const Matrix& at(const std::string& name) const;
    /// The tensor, or null.
    const Matrix* find(const std::string& name) const;
    const GgufFile& file() const { return file_; }

private:
    GgufFile file_;
    DeviceArray<uint8_t> block_;
    std::map<std::string, Matrix> tensors_;
};

/// The device bytes `product` works in for a Q8_0 weight and T rows of `cols` values.
size_t product_scratch_bytes(int cols, int T);
/// y[t][r] = x[t] . w[r] for T rows of w.cols FP32 values. A Q8_0 weight takes at most 320
/// rows and reads them rounded to int8 in blocks of 32, which `scratch` holds.
void product(const Matrix& w, const float* x, float* y, int T, void* stream, void* scratch = nullptr);

}  // namespace basalt::speech
