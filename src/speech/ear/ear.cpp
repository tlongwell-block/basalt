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
constexpr int kPositions = ear::Network::kPrompt + token_limit(kLongestClip);
constexpr int kSlice = 6;   // the encoder layers of a slice

}  // namespace

struct Ear::State {
    Weights weights;
    ear::Network network;
    program::Tokenizer tokenizer;
    LogMel log_mel;
    PinnedArray<float> mel;
    PinnedArray<int> prompt, token;
    Stream stream;                  // after the memory its work uses, so it drains before that is freed

    std::vector<float> pcm, rows;
    std::vector<ClipRange> clips;
    std::vector<int32_t> start, said;   // the prompt, and the clip's tokens after it
    std::string text;
    size_t clip = 0;
    int layer = 0, limit = 0;
    bool hearing = false, cut_off = false;

    explicit State(const core::ModelFile& pack);
    void start_clip();
    void decode_prompt();
    void read_token();
    void end_clip();
};

Ear::State::State(const core::ModelFile& pack)
    : weights(pack.range("ear/gguf")), network(weights, kFrames, kPositions), mel(pinned_array<float>((size_t) kFrames * ear::kBands)),
      prompt(pinned_array<int>(ear::Network::kPrompt)), token(pinned_array<int>(1)) {
    std::vector<uint8_t> vocab, types;
    std::string err;
    const auto view = [](const std::vector<uint8_t>& v) { return std::string_view((const char*) v.data(), v.size()); };
    if (!pack.read("ear/tokenizer/vocab.json", vocab, err) || !pack.read("ear/tokenizer/token_type.json", types, err) ||
        !load_transcript_vocabulary(tokenizer, view(vocab), view(types), err))
        throw_runtime("speech: %s", err.c_str());
}

/// The current clip through the subsampler, and the first layers of the encoder.
void Ear::State::start_clip() {
    const ClipRange at = clips[clip];
    std::vector<float> samples(pcm.begin() + (ptrdiff_t) at.begin, pcm.begin() + (ptrdiff_t) at.end);
    limit = token_limit(samples.size());
    samples.resize(std::max(samples.size(), kShortestClip));
    log_mel.run(samples.data(), samples.size(), rows);
    std::copy(rows.begin(), rows.end(), mel.get());
    network.encode_mel(mel.get(), (int) (rows.size() / ear::kBands), stream.s);
    said.clear();
    layer = 0;
}

void Ear::State::decode_prompt() {
    network.start_text(stream.s);
    std::copy(start.begin(), start.end(), prompt.get());
    check_cuda(cudaMemcpyAsync(network.prompt(), prompt.get(), start.size() * sizeof(int), cudaMemcpyHostToDevice, stream.s),
               "cannot copy a prompt");
    for (size_t i = 0; i < start.size(); ++i) network.decode(network.prompt() + i, (int) i, stream.s);
}

void Ear::State::read_token() {
    check_cuda(cudaMemcpyAsync(token.get(), network.token(), sizeof(int), cudaMemcpyDeviceToHost, stream.s), "cannot copy a token");
    stream.wait();
    if (token[0] < 0 || token[0] >= ear::kVocab) throw_runtime("speech: the speech-to-text model gave no numbers");
    said.push_back(token[0]);
}

void Ear::State::end_clip() {
    append_transcript(text, transcript_text(tokenizer, said));
    hearing = ++clip < clips.size();
    if (!hearing && cut_off) drop_final_stop(text);
}

Ear::Ear(const core::ModelFile& pack) : s_(std::make_unique<State>(pack)) {}
Ear::~Ear() = default;

void Ear::begin(std::span<const int16_t> pcm, std::string_view language, bool cut_off) {
    reset();
    std::string err;
    if (!transcript_prompt(s_->tokenizer, language.empty() ? "unklang" : language, s_->start, err)) throw_invalid("speech: %s", err.c_str());
    if (s_->start.size() > (size_t) ear::Network::kPrompt) throw_runtime("speech: a prompt of %zu tokens", s_->start.size());
    if (pcm.empty()) return;
    s_->pcm.resize(pcm.size());
    std::transform(pcm.begin(), pcm.end(), s_->pcm.begin(), [](int16_t v) { return (float) v / 32768.f; });
    s_->clips = split_recording(s_->pcm.data(), s_->pcm.size());
    s_->cut_off = cut_off;
    s_->hearing = true;
    s_->layer = -1;
}

bool Ear::next() {
    State& s = *s_;
    if (!s.hearing) return false;
    if (s.layer < 0) s.start_clip();
    if (s.layer < ear::kLayers) {
        const int end = std::min(s.layer + kSlice, ear::kLayers);
        s.network.encode_layers(s.layer, end, s.stream.s);
        s.stream.wait();
        s.layer = end;
        return true;
    }
    if (s.said.empty()) s.decode_prompt();
    else s.network.decode(s.network.token(), (int) (s.start.size() + s.said.size()) - 1, s.stream.s);
    s.read_token();
    if (s.said.back() != ear::kEndToken && (int) s.said.size() < s.limit) return true;
    s.end_clip();
    s.layer = -1;
    return s.hearing;
}

const std::string& Ear::text() const { return s_->text; }

void Ear::reset() {
    s_->hearing = false;
    s_->text.clear();
    s_->clip = 0;
}

}  // namespace basalt::speech
