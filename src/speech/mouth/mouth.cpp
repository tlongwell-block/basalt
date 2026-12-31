// src/speech/mouth/mouth.cpp - see mouth.hpp.
//
// A phrase goes through the text encoder once; its rows follow the voice's in the backbone's context. Each frame then
// samples the first of its 16 codes from the backbone's last output, the other 15 one by one from the depth decoder,
// decodes them to sound, and feeds the frame back to the backbone. A frame is one captured graph: the values that change
// from frame to frame are read on the card.
#include "basalt/speech/mouth.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "basalt/core/graph.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/throw.hpp"
#include "network.hpp"
#include "phrase.hpp"

namespace basalt::speech {
namespace {

using mouth::Network;

constexpr int kCodebooks = Codec::kCodebooks;
constexpr int kContextWords = 100;         // spoken words after which the voice returns to the reference: it drifts
constexpr float kTemperature = 0.9f;
constexpr int kTopK = 50;
constexpr float kPeak = 0.9f, kLouder = 1.4125f;   // the loudest sample; the most a phrase may exceed the voice (3 dB)

int words_in(std::string_view text) {
    std::istringstream words{std::string(text)};
    return (int) std::distance(std::istream_iterator<std::string>(words), {});
}

/// What a frame's graph reads: the backbone's next position, the phrase's frame, the sampler's draws so far.
struct Clock { int pos = 0, frame = 0, draws = 0; };
struct Output { int codes[kCodebooks]; float pcm[Mouth::kFrame]; };

}  // namespace

struct Mouth::State {
    Weights weights;
    Network network;
    PhraseTokenizer tokenize;
    std::string prompt;         // what stands before every phrase
    float loudest = 0.f;        // the most a phrase's level may be
    uint64_t seed;

    DeviceArray<float> rows, out, hidden, pcm;   // the backbone's rows in and out, its last output; the sound
    DeviceArray<int> codes;
    DeviceArray<Clock> clock;
    PinnedArray<Clock> clock_in;
    PinnedArray<Output> output;
    Stream stream;              // after the memory its work uses, so it drains before that is freed
    core::CapturedGraph frame;

    int voice_rows = 0, words = 0, limit = 0;
    std::string phrase;
    bool speaking = false;
    float gain = 1.f;
    double energy = 0;

    State(const core::ModelFile& pack, uint64_t seed_);
    void feed_voice();
    void feed_text(const std::vector<int32_t>& ids, bool continues);
    void feed(int n);
    void capture();
    void sample(const float* logits, int n, int codebook);
    void start();
    bool step();
};

Mouth::State::State(const core::ModelFile& pack, uint64_t seed_)
    : weights(pack.range("mouth/gguf"), kMouthOnHost), network(weights), tokenize(pack), seed(seed_),
      rows(device_array<float>((size_t) (Network::kTextRows + 1) * network.width())),
      out(device_array<float>((size_t) (Network::kTextRows + 1) * network.width())),
      hidden(device_array<float>(network.width())), pcm(device_array<float>(kFrame)), codes(device_array<int>(kCodebooks)),
      clock(device_array<Clock>(1)), clock_in(pinned_array<Clock>(1)), output(pinned_array<Output>(1)) {
    feed_voice();
    capture();
}

/// The reference voice: its words, then its sound, which ends as a phrase does.
void Mouth::State::feed_voice() {
    const auto meta = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = weights.file().get(key);
        if (!v) throw_runtime("speech: the pack has no %s", key);
        return *v;
    };
    prompt = meta("speech.prompt").s;
    loudest = (float) meta("speech.voice.rms").num() * kLouder;
    feed_text(tokenize(meta("speech.voice.prompt").s, meta("speech.voice.text").s), false);

    const Matrix& voice = weights.at("voice.codes");
    if (voice.cols != kCodebooks) throw_runtime("speech: the voice has %d codes a frame", voice.cols);
    for (int f = 0; f < voice.rows; ++f) {
        int* row = output[0].codes;
        for (int g = 0; g < kCodebooks; ++g) {
            row[g] = (int) voice.f32()[(size_t) f * kCodebooks + g];
            if (row[g] < 0 || row[g] >= Codec::kCodes) throw_runtime("speech: the voice has a code %d", row[g]);
        }
        copy(codes.get(), row, kCodebooks, stream.s);
        network.embed(codes.get(), rows.get(), stream.s);
        feed(1);
    }
    network.embed(nullptr, rows.get(), stream.s);
    feed(1);
    voice_rows = clock_in[0].pos;
    if (voice_rows > Network::kContext / 2) throw_runtime("speech: the voice takes %d rows", voice_rows);
}

/// Runs a text through its encoder and the backbone; `continues`: after the end of the phrase before it.
void Mouth::State::feed_text(const std::vector<int32_t>& ids, bool continues) {
    if (continues) network.embed(nullptr, rows.get(), stream.s);
    network.read(ids, rows.get() + (continues ? network.width() : 0), stream.s);
    feed((int) ids.size() + continues);
}

/// Runs the first n of `rows` through the backbone and waits for it.
void Mouth::State::feed(int n) {
    int& pos = clock_in[0].pos;
    const size_t width = (size_t) network.width();
    network.talk(rows.get(), out.get(), n, {pos}, stream.s);
    copy(hidden.get(), out.get() + (n - 1) * width, width, stream.s);
    stream.wait();
    pos += n;
}

/// codes[codebook] = a draw from n logits.
void Mouth::State::sample(const float* logits, int n, int codebook) {
    kernels::SamplerParams p;
    p.top_k = kTopK;
    p.top_p = 1.f;
    p.temperature = kTemperature;
    p.seed = seed;
    p.counter = (uint64_t) codebook;
    p.row_offsets = &clock.get()->draws;
    kernels::sample_tokens(logits, 1, n, nullptr, 0, p, codes.get() + codebook, stream.s);
}

/// Records one frame's work.
void Mouth::State::capture() {
    const cudaStream_t s = stream.s;
    const Clock* now = clock.get();
    std::string err;
    if (!frame.begin(s, err)) throw_runtime("speech: %s", err.c_str());
    copy(clock.get(), clock_in.get(), 1, s);
    sample(network.first(hidden.get(), s), Network::kEnd + 1, 0);
    for (int i = 0; i + 1 < kCodebooks; ++i) sample(network.next(hidden.get(), codes.get(), i, s), Codec::kCodes, i + 1);
    network.codec.run(codes.get(), &now->frame, pcm.get(), s);
    copy(output[0].codes, codes.get(), kCodebooks, s);
    copy(output[0].pcm, pcm.get(), kFrame, s);
    network.embed(codes.get(), rows.get(), s);
    network.talk(rows.get(), out.get(), 1, {0, &now->pos}, s);
    copy(hidden.get(), out.get(), network.width(), s);
    if (!frame.end(s, err)) throw_runtime("speech: %s", err.c_str());
}

/// Feeds the phrase, after the ones before it when they leave it room.
void Mouth::State::start() {
    const std::vector<int32_t> ids = tokenize(prompt, phrase);
    Clock& now = clock_in[0];
    const int n = (int) ids.size(), count = words_in(phrase);
    limit = std::clamp(12 * n, 75, 384);
    const bool continues = now.pos > voice_rows && words + count <= kContextWords && now.pos + 1 + n + limit <= Network::kContext;
    if (!continues) {
        now.pos = voice_rows;
        words = 0;
    }
    words += count;
    now.frame = 0;
    network.codec.reset(stream.s);
    feed_text(ids, continues);
}

/// Runs a frame, whose sound is then in `output`; false when the phrase ends instead.
bool Mouth::State::step() {
    std::string err;
    if (!frame.launch(stream.s, err)) throw_runtime("speech: %s", err.c_str());
    stream.wait();
    Clock& now = clock_in[0];
    now.draws += kCodebooks;
    if (output[0].codes[0] == Network::kEnd) return false;
    ++now.pos;
    ++now.frame;
    return true;
}

Mouth::Mouth(const core::ModelFile& pack, uint64_t seed) : s_(std::make_unique<State>(pack, seed)) {}
Mouth::~Mouth() = default;

void Mouth::begin(std::string_view phrase) {
    if (words_in(phrase) == 0) throw_invalid("speech: an empty phrase");
    if (s_->speaking) reset();
    s_->phrase = phrase;
    s_->gain = 1.f;
    s_->energy = 0;
    s_->start();
    s_->speaking = true;
}

void Mouth::reset() {
    s_->clock_in[0].pos = s_->voice_rows;
    s_->words = 0;
    s_->speaking = false;
}

bool Mouth::next(Pcm& pcm) {
    State& s = *s_;
    const Clock& now = s.clock_in[0];
    if (!s.speaking) return false;
    if (now.frame == s.limit) {   // the phrase ran on: nothing should follow from it
        reset();
        return false;
    }
    if (!s.step()) {
        s.speaking = false;
        if (now.frame > 0) return false;
        // the model said nothing: once more, from the reference voice
        reset();
        s.start();
        if (!s.step()) {
            reset();
            throw_runtime("speech: no sound for a phrase");
        }
        s.speaking = true;
    }
    const auto& sound = s.output[0].pcm;
    float peak = 1e-9f;
    for (const float v : sound) {
        peak = std::max(peak, std::fabs(v));
        s.energy += (double) v * v;
    }
    const float level = (float) std::sqrt(s.energy / ((double) now.frame * kFrame));
    s.gain = std::min({s.gain, kPeak / peak, s.loudest / std::max(level, 1e-9f)});
    for (int i = 0; i < kFrame; ++i) pcm[i] = (int16_t) std::lrint(sound[i] * s.gain * 32767.f);
    return true;
}

}  // namespace basalt::speech
