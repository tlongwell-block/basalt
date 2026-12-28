// src/speech/ear/log_mel.hpp - the speech-to-text front end: 16 kHz samples to normalised log-mel rows.
//
// A row covers 10 ms: a 25 ms window in a 512-point transform, 128 mel bands, the logarithm, then each band brought to
// zero mean and unit deviation over the clip. The model was trained with a faint noise under every clip, drawn from the
// clip's own length, so the same clip always gives the same rows.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::speech {

class LogMel {
public:
    static constexpr int kRate = 16000, kHop = 160, kWindow = 400, kFft = 512, kBins = kFft / 2 + 1, kBands = 128;

    LogMel();

    /// The rows of a clip of `samples` samples.
    static int rows(size_t samples) { return (int) (samples / kHop); }

    /// `out` becomes [rows(samples)][kBands]. A clip has at least two rows.
    void run(const float* pcm, size_t samples, std::vector<float>& out) const;

private:
    struct Band {
        int first = 0;               ///< the first bin with weight
        std::vector<float> weights;  ///< from `first` on
    };
    std::vector<Band> bands_;
    std::vector<double> window_;     ///< [kWindow]
    std::vector<double> turn_cos_, turn_sin_;   ///< the transform's roots of unity, [kFft / 2]
};

/// `out` becomes what torch.randn gives for `count` >= 16 floats from a generator seeded with `seed`.
void seeded_normal(unsigned seed, size_t count, std::vector<float>& out);

}  // namespace basalt::speech
