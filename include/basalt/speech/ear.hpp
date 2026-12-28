// include/basalt/speech/ear.hpp - speech to text: a 16 kHz recording in, its words out, a slice of the work at a time.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace basalt::core { class ModelFile; }

namespace basalt::speech {

class Ear {
public:
    static constexpr int kRate = 16000;

    /// Loads the pack's `ear/*` sections onto the current card and reserves everything a recording needs. Throws
    /// std::runtime_error, as every call does when the card fails.
    explicit Ear(const core::ModelFile& pack);
    ~Ear();

    /// Starts a recording, in place of one still being heard. `language`: a two-letter code, or "" to let the model tell;
    /// throws std::invalid_argument for one it does not know. `cut_off`: the recording stops in the middle of a sentence,
    /// so its text ends without the full stop the model would add.
    void begin(std::span<const int16_t> pcm, std::string_view language = {}, bool cut_off = false);
    /// Does the next slice of the work and waits for it; false when the text is complete.
    bool next();
    /// What has been heard, once next() has returned false.
    const std::string& text() const;
    /// Drops the recording.
    void reset();

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace basalt::speech
