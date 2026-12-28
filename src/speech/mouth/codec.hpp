// src/speech/mouth/codec.hpp - the audio codec's decoder: a frame of 16 codes to 80 ms of sound at 24 kHz.
//
// Each frame runs the whole decoder on that frame's rows alone. What a convolution still needs of earlier frames is in
// its ring, what the transformer needs in its keys and values, so nothing is computed twice and the sound has no seams.
#pragma once

#include <string>
#include <vector>

#include "stack.hpp"

namespace basalt::speech {

class Codec {
public:
    static constexpr int kCodebooks = 16, kCodes = 2048, kSamples = 1920;

    /// The tensors `codec.*` of `weights`, which must outlive the codec.
    explicit Codec(const Weights& weights);

    /// Decodes frame `*step` (0 for the first after a reset): codes [16] to pcm [1920]. Can be captured in a graph.
    void run(const int* codes, const int* step, float* pcm, void* stream);
    /// Forgets the sound so far.
    void reset(void* stream);

private:
    struct Snake { const float *alpha = nullptr, *inv_beta = nullptr; };
    /// A causal convolution over T new rows a frame.
    struct Conv {
        const Matrix* w = nullptr;      ///< [outputs][taps][inputs]
        const float* bias = nullptr;    ///< added by the step that follows
        Ring ring;
        int T = 0, taps = 0, dilation = 1;
    };
    struct Unit { Snake act1, act2; Conv conv; const Matrix* mix; const float* mix_bias; };
    struct Block { Snake act; Conv up; int rate, cols; std::vector<Unit> units; };
    struct Refine { const Matrix* up; const float* up_bias; Ring ring; const float *w, *bias, *norm, *norm_bias;
                    const Matrix *wide, *narrow; const float *wide_bias, *narrow_bias; int T; };

    Snake snake_at(const Weights& weights, const std::string& name) const;
    Ring ring(int history, int T, int cols);
    Conv conv(const Weights& weights, const std::string& name, int inputs, int T, int dilation);
    /// y = the convolution of act(x), without its bias.
    void convolve(const Conv& c, const float* x, Snake act, const int* step, float* y, void* stream);

    Stack talk_;
    const float* table_ = nullptr;      ///< [codebooks][codes][cols]
    int table_cols_ = 0;
    Conv first_, spread_, last_;
    const Matrix *in_ = nullptr, *out_ = nullptr;
    const float *in_bias_ = nullptr, *out_bias_ = nullptr;
    std::vector<Refine> refine_;
    std::vector<Block> blocks_;
    Snake end_;
    std::vector<DeviceArray<float>> rings_;
    std::vector<size_t> ring_bytes_;
    DeviceArray<float> wide_, a_, b_;
};

}  // namespace basalt::speech
