// src/speech/mouth/phrase.hpp - a phrase's text as the text encoder's tokens.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "basalt/program/tokenizer.hpp"

namespace basalt::core { class ModelFile; }

namespace basalt::speech {

class PhraseTokenizer {
public:
    /// The pack's `mouth/tokenizer/*` tables.
    explicit PhraseTokenizer(const core::ModelFile& pack);
    /// `before` with its control tokens, then `text`, in which they are only words. Throws std::invalid_argument for text
    /// that has no tokens.
    std::vector<int32_t> operator()(std::string_view before, std::string_view text);

private:
    program::Tokenizer tokenizer_;
};

}  // namespace basalt::speech
