// src/speech/mouth/mouth.cpp - see mouth.hpp.
//
// A phrase goes through the text encoder once; its rows follow the voice's in the backbone's context. Each frame then
// samples the first of its 16 codes from the backbone's last output, the other 15 one by one from the depth decoder,
// decodes them to sound, and feeds the frame back to the backbone. A frame is one captured graph: the values that change
// from frame to frame are read on the card.
#include "basalt/speech/mouth.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "basalt/core/graph.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/throw.hpp"
#include "codec.hpp"
#include "stack.hpp"

namespace basalt::speech {
namespace {

constexpr int kCodebooks = Codec::kCodebooks;
constexpr int kEnd = Codec::kCodes;        // the first codebook's code that ends the phrase
constexpr int kTextRows = 256;             // the most tokens a phrase has
constexpr int kContext = 2048;             // the backbone's positions
constexpr int kContextWords = 100;         // spoken words after which the voice returns to the reference: it drifts
constexpr float kTextScale = 34.f;         // the text encoder's input scale, sqrt(1152) as BF16
constexpr float kTemperature = 0.9f;
constexpr int kTopK = 50;
constexpr float kPeak = 0.9f, kLouder = 1.4125f;   // the loudest sample; the most a phrase may exceed the voice (3 dB)

int words_in(std::string_view text) {
    int words = 0;
    bool inside = false;
    for (const char c : text) {
        const bool space = c == ' ' || c == '\n' || c == '\t' || c == '\r';
        words += !space && !inside;
        inside = !space;
    }
    return words;
}

struct PinnedFree { void operator()(void* p) const { (void) cudaFreeHost(p); } };
template <class T>
std::unique_ptr<T[], PinnedFree> pinned_array(size_t n) {
    void* p = nullptr;
    check_cuda(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault), "cannot pin host memory");
    std::memset(p, 0, n * sizeof(T));
    return std::unique_ptr<T[], PinnedFree>((T*) p);
}

struct Stream {
    cudaStream_t s = nullptr;
    cudaEvent_t done = nullptr;
    Stream() {
        int least = 0, greatest = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cannot read the stream priorities");
        check_cuda(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest), "cannot create a stream");
        // a thread that waits for a frame sleeps: the text engine's threads need the cores
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming), "cannot create an event");
    }
    ~Stream() {
        if (s) { (void) cudaStreamSynchronize(s); (void) cudaStreamDestroy(s); }
        if (done) (void) cudaEventDestroy(done);
    }
    void wait() const {
        check_cuda(cudaEventRecord(done, s), "cannot mark the end of a frame");
        check_cuda(cudaEventSynchronize(done), "a frame failed");
    }
};

/// What a frame's graph reads: the backbone's next position, the phrase's frame, the sampler's draws so far.
struct Clock { int pos = 0, frame = 0, draws = 0; };
struct Output { int codes[kCodebooks]; float pcm[Mouth::kFrame]; };

}  // namespace

struct Mouth::State {
    Weights w;
    program::Tokenizer tokenizer;
    Stack text, talk, depth;
    Codec codec;
    const Matrix &text_table, &text_out, &audio_table, &head, &depth_in, &depth_heads;
    int audio_codes;            // the entries a codebook has in audio_table
    std::string prompt;         // what stands before every phrase
    float loudest = 0.f;        // the most a phrase's level may be
    uint64_t seed;

    DeviceArray<float> rows, out, hidden, near, logits, pcm;
    DeviceArray<int> codes, zeros;
    DeviceArray<Clock> clock;
    std::unique_ptr<float[], PinnedFree> text_in;
    std::unique_ptr<Clock[], PinnedFree> clock_in;
    std::unique_ptr<Output[], PinnedFree> output;
    Stream stream;              // after the memory its work uses, so it drains before that is freed
    core::CapturedGraph frame;

    int voice_rows = 0, words = 0, limit = 0;
    std::string phrase;
    bool speaking = false, retried = false;
    float gain = 1.f;
    double energy = 0;

    State(const core::ModelFile& pack, uint64_t seed_);
    void load_tokenizer(const core::ModelFile& pack);
    std::vector<int32_t> tokens(std::string_view before, std::string_view text);
    void feed(int n);
    void feed_text(const std::vector<int32_t>& ids, bool continues);
    void capture();
    void sample(const Matrix& m, const float* x, int codebook);
    void start();
};

Mouth::State::State(const core::ModelFile& pack, uint64_t seed_)
    : w(pack.range("mouth/gguf"), {"text.table"}),
      text(w, "text", {.rows = kTextRows, .cells = kTextRows, .eps = 1e-6f, .gelu = true}),
      talk(w, "talk", {.rows = kTextRows + 1, .cells = kContext, .window = kContext}),
      depth(w, "depth", {.rows = 2, .cells = kCodebooks, .window = kCodebooks}),
      codec(w),
      text_table(w.at("text.table")), text_out(w.at("text.out")), audio_table(w.at("talk.table")), head(w.at("talk.head")),
      depth_in(w.at("depth.in")), depth_heads(w.at("depth.head")), audio_codes(audio_table.rows / kCodebooks), seed(seed_) {
    if (head.rows != kEnd + 1 || depth_heads.rows != (kCodebooks - 1) * Codec::kCodes || text_table.cols != text.width() ||
        text_out.rows != talk.width() || audio_table.cols != talk.width() || depth_in.cols != talk.width() ||
        depth_in.rows != depth.width())
        throw_runtime("speech: the shapes of the pack's text-to-speech model do not fit each other");
    load_tokenizer(pack);
    const int width = talk.width();
    rows = device_array<float>((size_t) (kTextRows + 1) * width);
    out = device_array<float>((size_t) (kTextRows + 1) * width);
    hidden = device_array<float>(width);
    near = device_array<float>(2 * (size_t) width);
    logits = device_array<float>(kEnd + 1);
    pcm = device_array<float>(kFrame);
    codes = device_array<int>(kCodebooks);
    zeros = device_array<int>(kCodebooks);
    clock = device_array<Clock>(1);
    text_in = pinned_array<float>((size_t) kTextRows * text.width());
    clock_in = pinned_array<Clock>(1);
    output = pinned_array<Output>(1);

    const auto meta = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = w.file().get(key);
        if (!v) throw_runtime("speech: the pack has no %s", key);
        return *v;
    };
    prompt = meta("speech.prompt").s;
    loudest = (float) meta("speech.voice.rms").num() * kLouder;

    // the voice: the reference's words, then its sound, which ends as a phrase does
    feed_text(tokens(meta("speech.voice.prompt").s, meta("speech.voice.text").s), false);
    const std::vector<MetaValue>& voice = meta("speech.voice.codes").items;   // [frames][codebooks]
    const size_t frames = voice.size() / kCodebooks;
    if (frames == 0 || voice.size() % kCodebooks != 0) throw_runtime("speech: a voice of %zu codes", voice.size());
    for (size_t f = 0; f <= frames; ++f) {
        if (f < frames) {
            int row[kCodebooks];
            for (int g = 0; g < kCodebooks; ++g) {
                row[g] = (int) voice[f * kCodebooks + g].num();
                if (row[g] < 0 || row[g] >= Codec::kCodes) throw_runtime("speech: the voice has a code %d", row[g]);
            }
            check_cuda(cudaMemcpy(codes.get(), row, sizeof row, cudaMemcpyHostToDevice), "cannot copy the voice");
        }
        sum_rows(audio_table.bf16(), f < frames ? codes.get() : zeros.get(), kCodebooks, audio_codes, width, rows.get(), stream.s);
        feed(1);
        stream.wait();
    }
    voice_rows = clock_in[0].pos;
    if (voice_rows > kContext / 2) throw_runtime("speech: the voice takes %d rows", voice_rows);
    capture();
}

void Mouth::State::load_tokenizer(const core::ModelFile& pack) {
    std::vector<uint8_t> vocab, merges, types;
    std::string err;
    const auto view = [](const std::vector<uint8_t>& v) { return std::string_view((const char*) v.data(), v.size()); };
    tokenizer.set_sentencepiece(true);
    // the checkpoint splits nothing: the text between two control tokens is one piece
    tokenizer.set_pretokenize([](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    });
    if (!pack.read("mouth/tokenizer/vocab.json", vocab, err) || !pack.read("mouth/tokenizer/merges.txt", merges, err) ||
        !pack.read("mouth/tokenizer/token_type.json", types, err) ||
        !tokenizer.load(view(vocab), view(merges), view(types), err))
        throw_runtime("speech: %s", err.c_str());
}

/// `before` with its control tokens, then `text` as plain text.
std::vector<int32_t> Mouth::State::tokens(std::string_view before, std::string_view text) {
    std::string all(before), err;
    all += text;
    std::vector<int32_t> ids;
    if (!tokenizer.encode(all, true, {{before.size(), all.size()}}, {before.size()}, ids, err)) throw_invalid("speech: %s", err.c_str());
    if (ids.size() > (size_t) kTextRows) throw_invalid("speech: a phrase of %zu tokens, the most is %d", ids.size(), kTextRows);
    return ids;
}

/// Runs the first n of `rows` through the backbone.
void Mouth::State::feed(int n) {
    const size_t bytes = (size_t) talk.width() * sizeof(float);
    talk.run(rows.get(), out.get(), n, {clock_in[0].pos, nullptr}, stream.s);
    check_cuda(cudaMemcpyAsync(hidden.get(), out.get() + (size_t) (n - 1) * talk.width(), bytes, cudaMemcpyDeviceToDevice, stream.s),
               "cannot copy a row");
    clock_in[0].pos += n;
}

/// Runs a text through its encoder and the backbone; `continues`: after the end of the phrase before it.
void Mouth::State::feed_text(const std::vector<int32_t>& ids, bool continues) {
    const int n = (int) ids.size(), width = text.width();
    const uint16_t* table = text_table.bf16();
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= text_table.rows) throw_invalid("speech: token %d is outside the text encoder's table", ids[i]);
        for (int c = 0; c < width; ++c)
            text_in[(size_t) i * width + c] = ::basalt::kernels::f32_from_bf16(table[(size_t) ids[i] * width + c]) * kTextScale;
    }
    // `rows` is free until the encoder is done with its input
    check_cuda(cudaMemcpyAsync(rows.get(), text_in.get(), (size_t) n * width * sizeof(float), cudaMemcpyHostToDevice, stream.s),
               "cannot copy a phrase");
    text.run(rows.get(), out.get(), n, {}, stream.s);
    if (continues) sum_rows(audio_table.bf16(), zeros.get(), kCodebooks, audio_codes, talk.width(), rows.get(), stream.s);
    product(text_out, out.get(), rows.get() + (continues ? talk.width() : 0), n, stream.s);
    feed(n + continues);
    stream.wait();
}

/// codes[codebook] = a draw from the logits m . x.
void Mouth::State::sample(const Matrix& m, const float* x, int codebook) {
    product(m, x, logits.get(), 1, stream.s);
    kernels::SamplerParams p;
    p.top_k = kTopK;
    p.top_p = 1.f;
    p.temperature = kTemperature;
    p.seed = seed;
    p.counter = (uint64_t) codebook;
    p.row_offsets = &clock.get()->draws;
    kernels::sample_tokens(logits.get(), 1, m.rows, nullptr, 0, p, codes.get() + codebook, stream.s);
}

/// Records one frame's work.
void Mouth::State::capture() {
    const cudaStream_t s = stream.s;
    const int width = talk.width();
    const size_t row = (size_t) width * sizeof(float);
    Clock* now = clock.get();
    const auto copy = [&](void* to, const void* from, size_t bytes, cudaMemcpyKind kind) {
        check_cuda(cudaMemcpyAsync(to, from, bytes, kind, s), "cannot copy within a frame");
    };
    std::string err;
    if (!frame.begin(s, err)) throw_runtime("speech: %s", err.c_str());
    copy(now, clock_in.get(), sizeof(Clock), cudaMemcpyHostToDevice);
    sample(head, hidden.get(), 0);
    copy(near.get(), hidden.get(), row, cudaMemcpyDeviceToDevice);
    // the depth decoder's position 0 is the backbone's output, position i + 1 the code of codebook i
    for (int i = 0; i + 1 < kCodebooks; ++i) {
        const int T = i == 0 ? 2 : 1;
        sum_rows(audio_table.bf16() + (size_t) i * audio_codes * width, codes.get() + i, 1, audio_codes, width,
                 near.get() + (size_t) (T - 1) * width, s);
        product(depth_in, near.get(), rows.get(), T, s);
        depth.run(rows.get(), out.get(), T, {i + 2 - T, nullptr}, s);
        Matrix m = depth_heads;
        m.rows = Codec::kCodes;
        m.data = m.bf16() + (size_t) i * m.rows * m.cols;
        sample(m, out.get() + (size_t) (T - 1) * depth.width(), i + 1);
    }
    codec.run(codes.get(), &now->frame, pcm.get(), s);
    copy(output[0].codes, codes.get(), sizeof(Output::codes), cudaMemcpyDeviceToHost);
    copy(output[0].pcm, pcm.get(), sizeof(Output::pcm), cudaMemcpyDeviceToHost);
    sum_rows(audio_table.bf16(), codes.get(), kCodebooks, audio_codes, width, rows.get(), s);
    talk.run(rows.get(), out.get(), 1, {0, &now->pos}, s);
    copy(hidden.get(), out.get(), row, cudaMemcpyDeviceToDevice);
    if (!frame.end(s, err)) throw_runtime("speech: %s", err.c_str());
}

/// Feeds the phrase, after the ones before it when they leave it room.
void Mouth::State::start() {
    const std::vector<int32_t> ids = tokens(prompt, phrase);
    Clock& now = clock_in[0];
    const int n = (int) ids.size(), count = words_in(phrase);
    limit = std::clamp(12 * n, 75, 384);
    const bool continues = now.pos > voice_rows && words + count <= kContextWords && now.pos + 1 + n + limit <= kContext;
    if (!continues) {
        now.pos = voice_rows;
        words = 0;
    }
    words += count;
    now.frame = 0;
    codec.reset(stream.s);
    feed_text(ids, continues);
}

Mouth::Mouth(const core::ModelFile& pack, uint64_t seed) : s_(std::make_unique<State>(pack, seed)) {}
Mouth::~Mouth() = default;

void Mouth::begin(std::string_view phrase) {
    if (words_in(phrase) == 0) throw_invalid("speech: an empty phrase");
    if (s_->speaking) reset();
    s_->phrase = phrase;
    s_->retried = false;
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
    Clock& now = s.clock_in[0];
    const Output& o = s.output[0];
    if (!s.speaking) return false;
    for (;;) {
        if (now.frame == s.limit) {   // the phrase ran on: nothing should follow from it
            reset();
            return false;
        }
        std::string err;
        if (!s.frame.launch(s.stream.s, err)) throw_runtime("speech: %s", err.c_str());
        s.stream.wait();
        now.draws += kCodebooks;
        if (o.codes[0] != kEnd) break;
        if (now.frame > 0) {
            s.speaking = false;
            return false;
        }
        // the model said nothing: once more, from the reference voice
        reset();
        if (s.retried) throw_runtime("speech: no sound for a phrase");
        s.retried = true;
        s.start();
        s.speaking = true;
    }
    ++now.pos;
    ++now.frame;
    float peak = 1e-9f;
    for (const float v : o.pcm) {
        peak = std::max(peak, std::fabs(v));
        s.energy += (double) v * v;
    }
    const float level = (float) std::sqrt(s.energy / ((double) now.frame * kFrame));
    s.gain = std::min({s.gain, kPeak / peak, s.loudest / std::max(level, 1e-9f)});
    for (int i = 0; i < kFrame; ++i) pcm[i] = (int16_t) std::lrint(o.pcm[i] * s.gain * 32767.f);
    return true;
}

}  // namespace basalt::speech
