// src/speech/ear/ear.cpp - see ear.hpp.
//
// A recording is heard clip by clip: its log-mel rows are made on the host, the encoder runs over all of them, a few layers a
// slice, then the decoder gives a token a slice, each read on the host before the next one starts.
#include "basalt/speech/ear.hpp"

#include <algorithm>
#include <vector>

#include "../stream.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/throw.hpp"
#include "clip.hpp"
#include "log_mel.hpp"
#include "network.hpp"
#include "transcript.hpp"

namespace basalt::speech {
namespace {

constexpr int kFrames = (int) (kLongestClip / LogMel::kHop);
constexpr int kSlice = 6;   // the encoder layers of a slice

program::Tokenizer load_tokenizer(const core::ModelFile& pack) {
    std::vector<uint8_t> vocab, types;
    std::string err;
    const auto view = [](const std::vector<uint8_t>& v) { return std::string_view((const char*) v.data(), v.size()); };
    program::Tokenizer tokenizer;
    if (!pack.read("ear/tokenizer/vocab.json", vocab, err) || !pack.read("ear/tokenizer/token_type.json", types, err) ||
        !load_transcript_vocabulary(tokenizer, view(vocab), view(types), err))
        throw_runtime("speech: %s", err.c_str());
    return tokenizer;
}

}  // namespace

struct Ear::State {
    program::Tokenizer tokenizer;
    std::vector<int32_t> prompt;
    Weights weights;
    ear::Network network;
    LogMel log_mel;
    PinnedArray<float> mel;
    PinnedArray<int> tokens;        // the prompt, then the clip's
    Stream stream;                  // after the memory its work uses, so it drains before that is freed

    std::vector<float> pcm, rows;
    std::vector<ClipRange> clips;
    size_t clip = 0;
    // of the clip: the encoder layers done, the tokens the decoder has read, the tokens there are, and their limit
    int layer = 0, read = 0, known = 0, limit = 0;
    bool cut_off = false;
    std::string text;

    explicit State(const core::ModelFile& pack);
    void start_clip();
    void encode();
    bool decode();
    void end_clip();
};

Ear::State::State(const core::ModelFile& pack)
    : tokenizer(load_tokenizer(pack)), prompt(transcript_prompt(tokenizer)), weights(pack.range("ear/gguf")),
      network(weights, kFrames, (int) prompt.size() + token_limit(kLongestClip)),
      mel(pinned_array<float>((size_t) kFrames * ear::kBands)), tokens(pinned_array<int>(prompt.size() + token_limit(kLongestClip))) {
    std::copy(prompt.begin(), prompt.end(), tokens.get());
}

/// Makes the clip's log-mel rows and starts them through the subsampler.
void Ear::State::start_clip() {
    const ClipRange at = clips[clip];
    std::vector<float> samples(pcm.begin() + (ptrdiff_t) at.begin, pcm.begin() + (ptrdiff_t) at.end);
    limit = token_limit(samples.size());
    samples.resize(std::max(samples.size(), kShortestClip));
    log_mel.run(samples.data(), samples.size(), rows);
    std::copy(rows.begin(), rows.end(), mel.get());
    network.encode_mel(mel.get(), (int) (rows.size() / ear::kBands), stream.s);
    read = 0;
    known = (int) prompt.size();
}

/// Runs the encoder's next layers.
void Ear::State::encode() {
    if (layer == 0) start_clip();
    const int end = std::min(layer + kSlice, ear::kLayers);
    network.encode_layers(layer, end, stream.s);
    if (end == ear::kLayers) network.start_text(stream.s);
    stream.wait();
    layer = end;
}

/// Reads the tokens the decoder has not seen and picks one more; false when it was the clip's last.
bool Ear::State::decode() {
    for (; read < known; ++read) network.read_token(&tokens[read], read, stream.s);
    network.pick_token(&tokens[known], stream.s);
    stream.wait();
    const int token = tokens[known++];
    // the vocabulary spells every byte, so this is no answer: it is what the pick falls back to when no logit is a number
    if (token == ear::kUnknownToken) throw_runtime("speech: the speech-to-text model gave no numbers");
    return token != ear::kEndToken && known - (int) prompt.size() < limit;
}

void Ear::State::end_clip() {
    append_transcript(text, transcript_text(tokenizer, {tokens.get() + prompt.size(), tokens.get() + known}));
    layer = 0;
    if (++clip == clips.size() && cut_off) drop_final_stop(text);
}

Ear::Ear(const core::ModelFile& pack) : s_(std::make_unique<State>(pack)) {}
Ear::~Ear() = default;

void Ear::begin(std::span<const int16_t> pcm, bool cut_off) {
    State& s = *s_;
    s.pcm.resize(pcm.size());
    std::transform(pcm.begin(), pcm.end(), s.pcm.begin(), [](int16_t v) { return (float) v / 32768.f; });
    s.clips = split_recording(s.pcm.data(), s.pcm.size());
    s.clip = 0;
    s.layer = 0;
    s.cut_off = cut_off;
    s.text.clear();
}

bool Ear::next() {
    State& s = *s_;
    if (s.clip == s.clips.size()) return false;
    if (s.layer < ear::kLayers) s.encode();
    else if (!s.decode()) s.end_clip();
    return s.clip < s.clips.size();
}

const std::string& Ear::text() const { return s_->text; }

}  // namespace basalt::speech
