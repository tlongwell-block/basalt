// src/speech/ear/transcript.cpp - see transcript.hpp.
#include "transcript.hpp"

#include <algorithm>

namespace basalt::speech {

namespace {

constexpr uint32_t kInvalid = 0xffffffffu;

// The character at `i`, which moves past it; kInvalid, past one byte, where the bytes are not UTF-8.
uint32_t next_character(std::string_view s, size_t& i) {
    const uint8_t lead = (uint8_t) s[i];
    const size_t start = i++;
    if (lead < 0x80) return lead;
    const int more = lead >= 0xf0 ? 3 : lead >= 0xe0 ? 2 : 1;
    if (lead < 0xc2 || lead > 0xf4 || start + more >= s.size()) return kInvalid;
    uint32_t c = lead & (0x3fu >> more);
    for (int k = 1; k <= more; ++k) {
        const uint8_t b = (uint8_t) s[start + k];
        if ((b & 0xc0) != 0x80) return kInvalid;
        c = c << 6 | (b & 0x3fu);
    }
    if ((more == 2 && c < 0x800) || (more == 3 && (c < 0x10000 || c > 0x10ffff)) || (c >= 0xd800 && c < 0xe000)) return kInvalid;
    i = start + 1 + (size_t) more;
    return c;
}

// Chinese characters, kana and their punctuation, which are written without spaces.
bool spaceless(uint32_t c) {
    return (c >= 0x3000 && c < 0x3100) || (c >= 0x31f0 && c < 0x3200) || (c >= 0x3400 && c < 0xa000) ||
           (c >= 0xf900 && c < 0xfb00) || (c >= 0xff00 && c < 0xfff0) || (c >= 0x20000 && c < 0x30000);
}

uint32_t last_character(std::string_view s) {
    size_t i = s.size();
    while (i > 0 && ((uint8_t) s[--i] & 0xc0) == 0x80) {}
    return i < s.size() ? next_character(s, i) : kInvalid;
}

}  // namespace

bool load_transcript_vocabulary(program::Tokenizer& tokenizer, std::string_view vocab_json, std::string_view types_json, std::string& err) {
    tokenizer.set_sentencepiece(true);
    tokenizer.set_pretokenize([](const char*, size_t size, std::vector<size_t>& ends) { ends.assign(1, size); });
    return tokenizer.load(vocab_json, {}, types_json, err);
}

bool transcript_prompt(program::Tokenizer& tokenizer, std::string_view language, std::vector<int32_t>& out, std::string& err) {
    const std::string marks[] = {"<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>",
                                 "<|" + std::string(language) + "|>"};
    // the word-start mark on its own opens the sequence
    if (!tokenizer.encode(" ", false, {}, {}, out, err)) return false;
    for (const std::string& mark : marks) {
        std::vector<int32_t> id;
        if (!tokenizer.encode(mark, true, {}, {}, id, err)) return false;
        if (id.size() != 1 || !tokenizer.is_special(id[0])) {
            err = "the speech-to-text vocabulary has no " + mark;
            return false;
        }
        out.push_back(id[0]);
    }
    return true;
}

std::string transcript_text(const program::Tokenizer& tokenizer, const std::vector<int32_t>& tokens) {
    std::string bytes, text;
    for (const int32_t id : tokens)
        if (!tokenizer.is_special(id)) bytes += tokenizer.token_bytes(id);
    const size_t begin = bytes.find_first_not_of(' ');
    if (begin == std::string::npos) return text;
    bytes = bytes.substr(begin, bytes.find_last_not_of(' ') + 1 - begin);
    for (size_t i = 0; i < bytes.size();) {
        const size_t at = i;
        if (next_character(bytes, i) == kInvalid) text += "\xef\xbf\xbd";
        else text.append(bytes, at, i - at);
    }
    return text;
}

void append_transcript(std::string& text, std::string_view next) {
    if (next.empty()) return;
    size_t i = 0;
    if (!text.empty() && !(spaceless(last_character(text)) && spaceless(next_character(next, i)))) text += ' ';
    text += next;
}

void drop_final_stop(std::string& text) {
    if (text.ends_with("\xe3\x80\x82")) text.resize(text.size() - 3);
    else if (text.ends_with('.') && !text.ends_with("..")) text.pop_back();
}

}  // namespace basalt::speech
