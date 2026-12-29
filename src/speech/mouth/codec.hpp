// src/speech/mouth/codec.hpp - the audio codec's decoder: a frame of 16 codes to 80 ms of sound at 24 kHz.
//
// Each frame runs the whole decoder on that frame's rows alone. What a convolution still needs of earlier frames is in
// its ring, what the transformer needs in its keys and values, so nothing is computed twice and the sound has no seams.
#pragma once

#include <utility>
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
    struct Linear { const Matrix* w = nullptr; const float* bias = nullptr; };
    /// A causal convolution over T new rows a frame, w [outputs][taps][inputs].
    struct Conv : Linear { Ring ring; int T = 0, taps = 0, dilation = 1; };
    struct Refine { Linear up, depthwise, norm, wide, narrow; Ring ring; int T; };
    struct Unit { Snake act1, act2; Conv conv; Linear mix; };
    struct Block { Snake act; Conv up; int T, cols; std::vector<Unit> units; };   ///< T rows of `cols` values out

    /// y [T][cols] = x . w + bias; w may give several rows for one.
    void apply(const Linear& l, const float* x, float* y, int T, int cols, void* stream);
    /// y = the convolution of act(x), without its bias.
    void convolve(const Conv& c, const float* x, Snake act, const int* step, float* y, void* stream);

    Stack talk_;
    const float* table_ = nullptr;      ///< [codebooks][codes][cols]
    int table_cols_ = 0;
    Conv first_, spread_, last_;
    Linear in_, out_;
    std::vector<Refine> refine_;
    std::vector<Block> blocks_;
    Snake end_;
    std::vector<std::pair<DeviceArray<float>, size_t>> rings_;   ///< and their bytes
    DeviceArray<float> wide_, a_, b_;   ///< a convolution's inputs or a refinement's wide rows; the rows between two steps
};

}  // namespace basalt::speech
