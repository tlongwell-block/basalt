// src/speech/mouth/phrase.cpp - see phrase.hpp.
#include "phrase.hpp"

#include <string>

#include "basalt/core/model_file.hpp"
#include "basalt/throw.hpp"

namespace basalt::speech {

PhraseTokenizer::PhraseTokenizer(const core::ModelFile& pack) {
    std::vector<uint8_t> vocab, merges, types;
    std::string err;
    const auto view = [](const std::vector<uint8_t>& v) { return std::string_view((const char*) v.data(), v.size()); };
    tokenizer_.set_sentencepiece(true);
    // the checkpoint splits nothing: the text between two control tokens is one piece
    tokenizer_.set_pretokenize([](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    });
    if (!pack.read("mouth/tokenizer/vocab.json", vocab, err) || !pack.read("mouth/tokenizer/merges.txt", merges, err) ||
        !pack.read("mouth/tokenizer/token_type.json", types, err) ||
        !tokenizer_.load(view(vocab), view(merges), view(types), err))
        throw_runtime("speech: %s", err.c_str());
}

std::vector<int32_t> PhraseTokenizer::operator()(std::string_view before, std::string_view text) {
    std::string all(before), err;
    all += text;
    std::vector<int32_t> ids;
    if (!tokenizer_.encode(all, true, {{before.size(), all.size()}}, {before.size()}, ids, err)) throw_invalid("speech: %s", err.c_str());
    return ids;
}

}  // namespace basalt::speech
