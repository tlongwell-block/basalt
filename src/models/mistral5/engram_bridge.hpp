// src/models/mistral5/engram_bridge.hpp - the rows a donor model's Engram table holds for this model's text. The donor
// hashes its own token ids, so each position's last few tokens are spelled out and tokenized again by the donor's BPE.
#pragma once

#include "basalt/ngram/engram_hash.hpp"
#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::mistral5 {

class EngramBridge {
public:
    /// The row of a position without a lookup: past any table, so ngram::PleReader answers zeros and reads nothing.
    static constexpr uint32_t kNoRow = UINT32_MAX;

    /// The texts of a pack's tokenizer/vocab.json, merges.txt and token_type.json; read only during load().
    struct TokenizerFiles {
        std::string_view vocab, merges, types;
    };

    /// `hash` holds the constants of one Engram layer. A lookup sees at most `window` tokens, its own included.
    bool load(const TokenizerFiles& model, const TokenizerFiles& donor, ngram::EngramHashParams hash, int window,
              std::string& err);

    int n_cols() const { return hash_.n_cols(); }
    int window() const { return window_; }

    /// The table rows of tokens[0..n), which follow history[0..n_history): `rows` is [n][n_cols], and keep[i] is 1, or 0
    /// (rows kNoRow) for a special token, an id outside the vocabulary, and a token that ends inside a character. A
    /// position's rows depend on its last `window` tokens alone, wherever the call starts. Any thread.
    bool rows(const int32_t* history, size_t n_history, const int32_t* tokens, int n, uint32_t* rows, float* keep,
              std::string& err);

private:
    /// A token's bytes; empty for a special token and an id outside the vocabulary.
    std::string_view piece(int32_t id) const {
        if (id < 0 || (size_t) id + 1 >= begin_.size()) return {};
        return std::string_view(bytes_).substr(begin_[(size_t) id], begin_[(size_t) id + 1] - begin_[(size_t) id]);
    }

    std::string bytes_;              // the model's text tokens, end to end
    std::vector<uint32_t> begin_;    // [vocabulary + 1] where each starts
    ngram::EngramHashParams hash_;
    int window_ = 0;
    std::mutex mu_;                  // guards what follows: a Tokenizer encodes for one thread at a time
    program::Tokenizer donor_;
    std::string text_;
    std::vector<int32_t> ids_, cols_;
};

}  // namespace basalt::models::mistral5
