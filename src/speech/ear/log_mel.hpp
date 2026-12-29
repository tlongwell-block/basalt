// src/speech/ear/log_mel.hpp - the speech-to-text front end: 16 kHz samples to normalised log-mel rows.
//
// A row covers 10 ms: a 25 ms window in a 512-point transform, 128 mel bands, the logarithm, then each band brought to
// zero mean and unit deviation over the clip. The model was trained with a faint noise under every clip, drawn from the
// clip's own length, so the same clip always gives the same rows.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "shape.hpp"

namespace basalt::speech {

class LogMel {
public:
    static constexpr int kHop = 160;

    LogMel();

    /// The rows of a clip of `samples` samples.
    static int rows(size_t samples) { return (int) (samples / kHop); }

    /// Fills out [rows(pcm.size())][ear::kBands]. A clip has at least two rows.
    void run(std::span<const int16_t> pcm, float* out) const;

private:
    struct Band {
        int first = 0;               ///< the first bin with weight
        std::vector<float> weights;  ///< from `first` on
    };
    std::vector<Band> bands_;
    std::vector<double> window_;                ///< of a whole transform, zero at both ends
    std::vector<std::complex<double>> roots_;   ///< the transform's roots of unity, clockwise from 1 to -1
};

/// What torch.randn gives for `count` >= 16 floats from a generator seeded with `seed`.
std::vector<float> seeded_normal(unsigned seed, size_t count);

}  // namespace basalt::speech
