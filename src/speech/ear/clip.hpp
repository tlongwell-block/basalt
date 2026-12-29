// src/speech/ear/clip.hpp - how a recording is cut into the clips the speech-to-text model takes.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::speech {

/// The model hears at most kLongestClip samples at once. Below kShortestClip it invents words, so a shorter recording is
/// followed by silence up to there.
inline constexpr size_t kLongestClip = 35 * 16000, kShortestClip = 16000;

/// The samples [begin, end) of one clip.
struct ClipRange {
    size_t begin = 0, end = 0;
};

/// Cuts a recording of `samples` samples into clips of at most kLongestClip, each cut at the quietest tenth of a second
/// of the five seconds before the limit. An empty one has none.
std::vector<ClipRange> split_recording(const float* pcm, size_t samples);

/// The most tokens a clip of `samples` samples may give: more than anyone says, few enough to end a repetition.
constexpr int token_limit(size_t samples) { return 25 + (int) (samples * 25 / 16000); }

}  // namespace basalt::speech
