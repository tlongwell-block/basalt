// src/models/mistral5/engram_bridge.cpp - the Engram bridge: a position's text, the donor's tokens of it, their rows.
#include "models/mistral5/engram_bridge.hpp"

#include "unicode_flags.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxGram = 16;

bool continues(char c) { return ((uint8_t) c & 0xC0) == 0x80; }

// The donor's pre-tokenizer.
void split_donor(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

// Whether `s` ends with a whole, valid UTF-8 character.
bool ends_whole(std::string_view s) {
    size_t tail = 0;
    while (tail < 3 && tail < s.size() && continues(s[s.size() - 1 - tail])) ++tail;
    if (tail == s.size()) return false;
    const uint8_t lead = (uint8_t) s[s.size() - 1 - tail];
    if (tail == 0) return lead < 0x80;
    const uint8_t next = (uint8_t) s[s.size() - tail];
    switch (tail) {
        case 1: return lead >= 0xC2 && lead <= 0xDF;
        case 2: return (lead & 0xF0) == 0xE0 && (lead != 0xE0 || next >= 0xA0) && (lead != 0xED || next < 0xA0);
        default: return lead >= 0xF0 && lead <= 0xF4 && (lead != 0xF0 || next >= 0x90) && (lead != 0xF4 || next < 0x90);
    }
}

}  // namespace

bool EngramBridge::load(const TokenizerFiles& model, const TokenizerFiles& donor, ngram::EngramHashParams hash, int window,
                        std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (window < 1) { err = "the Engram bridge's window is empty"; return false; }
    if (hash.n_gram < 2 || hash.n_gram > kMaxGram || hash.n_head < 1 || hash.mult.size() != (size_t) hash.n_gram ||
        hash.primes.size() != (size_t) hash.n_cols() || hash.offsets.size() != hash.primes.size()) {
        err = "the Engram hash constants are not one layer's";
        return false;
    }
    for (size_t i = 0; i < hash.primes.size(); ++i)
        if (hash.primes[i] == 0 || hash.primes[i] > INT32_MAX || hash.offsets[i] > INT32_MAX - hash.primes[i]) {
            err = "an Engram head's rows are out of range";
            return false;
        }
    if (hash.pad_token_id < 0 || (size_t) hash.pad_token_id >= hash.token_map.size() ||
        hash.token_map[(size_t) hash.pad_token_id] < 0) {
        err = "the Engram token map has no padding token";
        return false;
    }
    program::Tokenizer own;
    if (!own.load(model.vocab, model.merges, model.types, err)) { err = "the model's tokenizer: " + err; return false; }
    donor_ = program::Tokenizer();
    donor_.set_pretokenize(split_donor);
    if (!donor_.load(donor.vocab, donor.merges, donor.types, err)) { err = "the donor's tokenizer: " + err; return false; }
    bytes_.clear();
    begin_.assign(1, 0);
    begin_.reserve(own.vocab_size() + 1);
    for (size_t id = 0; id < own.vocab_size(); ++id) {
        if (!own.is_special((int32_t) id)) bytes_ += own.token_bytes((int32_t) id);
        begin_.push_back((uint32_t) bytes_.size());
    }
    hash_ = std::move(hash);
    cols_.resize((size_t) hash_.n_cols());
    window_ = window;
    return true;
}

bool EngramBridge::rows(const int32_t* history, size_t n_history, const int32_t* tokens, int n, uint32_t* rows, float* keep,
                        std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (window_ == 0) { err = "the Engram bridge is not loaded"; return false; }
    const int cols = hash_.n_cols(), n_prev = hash_.n_gram - 1;
    const auto text_of = [&](int64_t at) { return piece(at < 0 ? history[(int64_t) n_history + at] : tokens[at]); };
    for (int i = 0; i < n; ++i) {
        uint32_t* out = rows + (size_t) i * (size_t) cols;
        std::fill(out, out + cols, kNoRow);
        keep[i] = 0.f;
        int64_t from = i + 1;
        while (from > -(int64_t) n_history && from > (int64_t) i + 1 - window_ && !text_of(from - 1).empty()) --from;
        text_.clear();
        for (int64_t at = from; at <= i; ++at) text_ += text_of(at);
        size_t cut = 0;   // the window may start inside a character
        while (cut < text_.size() && continues(text_[cut])) ++cut;
        const std::string_view text = std::string_view(text_).substr(cut);
        if (!ends_whole(text)) continue;
        if (!donor_.encode(text, false, {}, {}, ids_, err)) { err = "the donor's tokenizer: " + err; return false; }
        if (ids_.empty()) continue;
        const int32_t last = ids_.back();
        if (last < 0 || (size_t) last >= hash_.token_map.size() || hash_.token_map[(size_t) last] < 0) continue;
        int32_t prev[kMaxGram];   // oldest first; -1 before the text's start, which the hash pads
        for (int s = 1; s <= n_prev; ++s)
            prev[n_prev - s] = (size_t) s < ids_.size() ? ids_[ids_.size() - 1 - (size_t) s] : -1;
        ngram::engram_hash(hash_, 0, &last, 1, n_prev, prev, cols_.data());
        std::copy(cols_.begin(), cols_.end(), out);
        keep[i] = 1.f;
    }
    return true;
}

}  // namespace basalt::models::mistral5
