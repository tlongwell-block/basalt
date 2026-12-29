// src/speech/ear/clip.cpp - see clip.hpp.
#include "clip.hpp"

#include <algorithm>
#include <limits>

namespace basalt::speech {

std::vector<ClipRange> split_recording(const float* pcm, size_t samples) {
    constexpr size_t kSearch = 5 * 16000, kWindow = 1600;
    std::vector<ClipRange> clips;
    size_t begin = 0;
    while (samples - begin > kLongestClip) {
        const size_t limit = begin + kLongestClip;
        size_t cut = limit - kSearch;
        double quietest = std::numeric_limits<double>::infinity();
        for (size_t w = limit - kSearch; w + kWindow < limit; w += kWindow) {
            double energy = 0;
            for (size_t i = w; i < w + kWindow; ++i) energy += (double) pcm[i] * pcm[i];
            if (energy < quietest) {
                quietest = energy;
                cut = w;
            }
        }
        clips.push_back({begin, cut});
        begin = cut;
    }
    if (begin < samples) clips.push_back({begin, samples});
    return clips;
}

}  // namespace basalt::speech
