// src/speech/ear/transcript.hpp - the speech-to-text decoder's prompt, and its tokens as text.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/tokenizer.hpp"

namespace basalt::speech {

/// Loads the model's vocabulary, spelled as a pack spells one (Tokenizer::load), for the calls below: they read tokens and
/// look up single ones, so it comes without its merges.
bool load_transcript_vocabulary(program::Tokenizer& tokenizer, std::string_view vocab_json, std::string_view types_json, std::string& err);

/// The tokens the decoder starts from, for a two-letter language code or "unklang" (the model tells the language itself).
/// False with `err` when the vocabulary has no such language.
bool transcript_prompt(program::Tokenizer& tokenizer, std::string_view language, std::vector<int32_t>& out, std::string& err);

/// The text of a clip's tokens: valid UTF-8, without special tokens or outer spaces.
std::string transcript_text(const program::Tokenizer& tokenizer, const std::vector<int32_t>& tokens);

/// Adds a later clip's text to `text`: with a space between them, unless they meet in Chinese or Japanese script.
void append_transcript(std::string& text, std::string_view next);

/// Drops the full stop the model puts at the end of a recording that stops in the middle of a sentence.
void drop_final_stop(std::string& text);

}  // namespace basalt::speech
