// include/basalt/speech/worker.hpp - hearing and speaking beside the text model, over the engine's line protocol.
//
//   LISTEN <id> <PCM>           one VOICE <id> <probability> for each 32 ms of a microphone's sound
//   HEAR <id> <PCM>[ partial=1] HEARD <id> <JSON string>: what a recording says; partial: it stops within a sentence
//   SAY <id> <UTF-8>            AUDIO <id> <n> <PCM> for each 80 ms, n from 0, then SAID <id>
//   HUSH <id>                   ends a HEAR or a SAY, whose last line then comes at once; forgets a LISTEN's past; after
//                               the last SAY, the next one starts afresh instead of carrying on its tone
//
// Payloads are base64. PCM is 16 bits, little-endian: 16 kHz in, 24 kHz out. An id is one word, used once, except a LISTEN's.
// SPEECH_ERROR <id> <JSON string> takes the place of an operation's last line.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core { class ModelFile; }

namespace basalt::speech {

class Worker {
public:
    static bool present(const core::ModelFile& pack);
    /// Loads the speech sections of `pack` onto `device` and runs each model once, so nothing is reserved on the card later.
    /// Throws std::runtime_error.
    Worker(const core::ModelFile& pack, int device);
    /// About what that takes of the card's memory, from the pack alone. Throws std::runtime_error.
    static uint64_t card_bytes(const core::ModelFile& pack);
    /// Drops the work that is left.
    ~Worker();

    /// Takes `line` if it is one of the above. For one thread; never waits for the card.
    bool take(const std::string& line);

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace basalt::speech
