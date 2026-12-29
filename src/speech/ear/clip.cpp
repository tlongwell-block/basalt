// src/speech/ear/clip.cpp - see clip.hpp.
#include "clip.hpp"

#include <limits>

namespace basalt::speech {

std::vector<std::span<const int16_t>> split_recording(std::span<const int16_t> pcm) {
    constexpr size_t kSearch = 5 * Ear::kRate, kWindow = Ear::kRate / 10;
    std::vector<std::span<const int16_t>> clips;
    while (pcm.size() > kLongestClip) {
        size_t cut = 0;
        int64_t quietest = std::numeric_limits<int64_t>::max();
        for (size_t at = kLongestClip - kSearch; at + kWindow < kLongestClip; at += kWindow) {
            int64_t energy = 0;
            for (const int64_t v : pcm.subspan(at, kWindow)) energy += v * v;
            if (energy < quietest) {
                quietest = energy;
                cut = at;
            }
        }
        clips.push_back(pcm.first(cut));
        pcm = pcm.subspan(cut);
    }
    if (!pcm.empty()) clips.push_back(pcm);
    return clips;
}

}  // namespace basalt::speech
