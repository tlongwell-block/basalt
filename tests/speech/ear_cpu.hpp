// tests/speech/ear_cpu.hpp - the speech-to-text network written plainly for the CPU: what the GPU's is measured against.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "basalt/artifact/gguf_reader.hpp"

namespace basalt::speech {

/// Receives named stages: "subsample", "layer.N" and "encoder" from encode(), "text_layer.N" and "logits" from decode().
using EarTap = std::function<void(const std::string& name, const std::vector<float>& rows)>;

class EarCpu {
public:
    /// The weights as tools/convert/speech_ear.py names them; `gguf` must outlive the network.
    EarCpu(const GgufFile& gguf, int threads) : gguf_(gguf), threads_(threads) {}

    /// The encoder's rows of `mel` [frames][kBands], as the decoder reads them: [encoder_rows(frames)][kTextWidth].
    std::vector<float> encode(const std::vector<float>& mel, const EarTap& tap = {}) const;

    /// The logits after each of `tokens`, [tokens][kVocab], over what encode() gave.
    std::vector<float> decode(const std::vector<float>& heard, const std::vector<int32_t>& tokens, const EarTap& tap = {}) const;

private:
    const float* vector(const std::string& name) const;
    /// x times the matrix `name`, plus `<name>.bias` where the file has one.
    std::vector<float> product(const std::vector<float>& x, const std::string& name) const;
    std::vector<float> normed(const std::vector<float>& x, const std::string& weight) const;
    /// norm, gate and up, down: the tensors `<name>.norm`, `.gu` and `.down`.
    std::vector<float> feed_forward(const std::vector<float>& x, const std::string& name) const;
    /// Attention of q [n][kHeads][kHeadDim] over k and v [m][kv_heads][kHeadDim], normed by `<name>.q_norm` and `.k_norm`;
    /// `rope`: the rotation's frequencies, or null; `causal`: a row sees the rows up to its own.
    std::vector<float> attend(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int kv_heads,
                              const float* rope, bool causal, const std::string& name) const;

    const GgufFile& gguf_;
    int threads_;
};

}  // namespace basalt::speech
