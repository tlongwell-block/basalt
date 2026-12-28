// include/basalt/speech/vad.hpp - whether someone is speaking, window by window, on the CPU.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace basalt::core { class ModelFile; }

namespace basalt::speech {

/// The detector for one microphone. Streams that share a pack each have their own.
class Vad {
public:
    static constexpr int kRate = 16000, kWindow = 512;   ///< 32 ms

    /// Reads the pack's `vad/gguf` section. Throws std::runtime_error when it does not hold the detector.
    explicit Vad(const core::ModelFile& pack);
    ~Vad();

    /// The probability that the stream's next kWindow samples hold speech, given what came before them. Throws
    /// std::invalid_argument for a window of another size.
    float listen(std::span<const int16_t> window);
    /// Forgets the stream so far.
    void reset();

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace basalt::speech
