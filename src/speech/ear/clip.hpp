// src/speech/ear/clip.hpp - how a recording is cut into the clips the speech-to-text model takes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "basalt/speech/ear.hpp"

namespace basalt::speech {

/// The model hears at most kLongestClip samples at once. Below kShortestClip it invents words, so a shorter recording is
/// followed by silence up to there.
inline constexpr size_t kLongestClip = 35 * Ear::kRate, kShortestClip = Ear::kRate;

/// Cuts a recording into clips of at most kLongestClip, each cut at the quietest tenth of a second of the five seconds
/// before the limit. An empty one has none.
std::vector<std::span<const int16_t>> split_recording(std::span<const int16_t> pcm);

/// The most tokens a clip of `samples` samples may give: more than anyone says, few enough to end a repetition.
constexpr int token_limit(size_t samples) { return 25 + (int) (samples * 25 / Ear::kRate); }

}  // namespace basalt::speech
