// include/basalt/speech/mouth.hpp - text to speech: phrases in, 24 kHz sound out, 80 ms at a time.
//
// The voice is a recorded reference in the pack. Phrases spoken one after the other share their context, so the voice
// carries on from one to the next; it goes back to the reference when the context is full or on reset().
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

namespace basalt::core { class ModelFile; }

namespace basalt::speech {

class Mouth {
public:
    static constexpr int kRate = 24000, kFrame = 1920;   ///< 80 ms
    using Pcm = std::array<int16_t, kFrame>;

    /// Loads the pack's `mouth/*` sections onto the current card and reserves everything a phrase needs. Throws
    /// std::runtime_error, as every call does when the card fails.
    explicit Mouth(const core::ModelFile& pack, uint64_t seed = 0);
    ~Mouth();

    /// Starts a phrase of UTF-8 text, in place of one still being spoken. Throws std::invalid_argument when it is empty
    /// or too long.
    void begin(std::string_view phrase);
    /// The phrase's next 80 ms; false when it is over.
    bool next(Pcm& pcm);
    /// Ends the phrase and goes back to the reference voice.
    void reset();

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace basalt::speech
