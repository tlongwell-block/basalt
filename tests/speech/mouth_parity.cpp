// tests/speech/mouth_parity.cpp - the text-to-speech model's stages against its original code, then its speed.
//
//   mouth_parity <speech.basalt> <reference dir> [--wav OUT.wav]
//
// The directory is tests/speech/mouth_reference.py's. Prints each stage's relative L2 error and exits 1 when one is above
// its gate, a token differs or a phrase makes no sound; then speaks phrase 0 and prints the time of a frame of 80 ms.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

#include "../../src/speech/mouth/codec.hpp"
#include "../../src/speech/mouth/phrase.hpp"
#include "../../src/speech/mouth/stack.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/speech/mouth.hpp"
#include "reference_files.hpp"

using namespace basalt;
using namespace basalt::speech;

namespace {

int g_bad = 0;
std::string g_dir;

void compare(const char* name, const std::vector<float>& got, double gate) {
    const double error = relative_error(got, read_raw<float>(g_dir + name + ".f32"));
    g_bad += !(error < gate);
    std::printf("  %-6s relative L2 error %.2e, the most is %.0e%s\n", name, error, gate, error < gate ? "" : "   <-- WRONG");
}

void check(bool ok, const char* what) {
    g_bad += !ok;
    if (!ok) std::printf("  %s   <-- WRONG\n", what);
}

DeviceArray<float> on_card(const float* x, size_t n) {
    DeviceArray<float> d = device_array<float>(n);
    check_cuda(cudaMemcpy(d.get(), x, n * sizeof(float), cudaMemcpyHostToDevice), "cannot copy an input");
    return d;
}

std::vector<float> on_host(const float* x, size_t n) {
    std::vector<float> h(n);
    check_cuda(cudaMemcpy(h.data(), x, n * sizeof(float), cudaMemcpyDeviceToHost), "cannot copy a result");
    return h;
}

/// The row of largest value in each of `rows` rows.
std::vector<int> best(const std::vector<float>& x, size_t rows) {
    std::vector<int> b(rows);
    const size_t cols = x.size() / rows;
    for (size_t r = 0; r < rows; ++r)
        b[r] = (int) (std::max_element(x.begin() + (ptrdiff_t) (r * cols), x.begin() + (ptrdiff_t) ((r + 1) * cols)) - x.begin()) - (int) (r * cols);
    return b;
}

void write_wav(const std::string& path, const std::vector<int16_t>& pcm) {
    std::ofstream f(path, std::ios::binary);
    const auto word = [&](uint32_t v, int bytes) { f.write((const char*) &v, bytes); };
    const uint32_t bytes = (uint32_t) (pcm.size() * 2);
    f << "RIFF"; word(36 + bytes, 4); f << "WAVEfmt "; word(16, 4); word(1, 2); word(1, 2);
    word(Mouth::kRate, 4); word(Mouth::kRate * 2, 4); word(2, 2); word(16, 2); f << "data"; word(bytes, 4);
    f.write((const char*) pcm.data(), bytes);
}

/// Each part of the model alone, on the reference's inputs.
void check_stages(const core::ModelFile& pack, const std::string& phrase) {
    const Weights w(pack.range("mouth/gguf"), kMouthOnHost);
    cudaStream_t s = nullptr;   // the plain copies below wait for it
    check_cuda(cudaStreamCreate(&s), "cannot make a stream");
    const Matrix &table = w.at("text.table"), &audio = w.at("talk.table"), &head = w.at("talk.head"), &text_out = w.at("text.out");
    PhraseTokenizer tokenize(pack);
    const std::string& prompt = w.file().get("speech.prompt")->s;
    const std::vector<int32_t> ids = tokenize(prompt, phrase);

    Stack text(w, "text", {.rows = 256, .cells = 256, .eps = 1e-6f, .gelu = true});
    const int width = audio.cols, n = (int) ids.size();
    std::vector<float> x((size_t) n * text.width());
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = kernels::f32_from_bf16(table.bf16()[(size_t) ids[i / text.width()] * text.width() + i % text.width()]) * 34.f;
    DeviceArray<float> in = on_card(x.data(), x.size()), out = device_array<float>(x.size()), rows = device_array<float>((size_t) n * width);
    text.run(in.get(), out.get(), n, {}, s);
    product(text_out, out.get(), rows.get(), n, s);
    compare("text", on_host(rows.get(), (size_t) n * width), 1e-2);

    // the backbone in two reads, so the second finds the first's keys and values
    const std::vector<float> talk_in = read_raw<float>(g_dir + "in.f32"), talk_out = read_raw<float>(g_dir + "talk.f32");
    const int T = (int) (talk_in.size() / width), first = std::min(T / 2, 256);
    Stack talk(w, "talk", {.rows = 257, .cells = 2048, .window = 2048, .eps = 1e-6f});
    std::vector<float> got;
    for (int at = 0; at < T; at += first) {
        const int t = std::min(first, T - at);
        DeviceArray<float> part = on_card(talk_in.data() + (size_t) at * width, (size_t) t * width), y = device_array<float>((size_t) t * width);
        talk.run(part.get(), y.get(), t, {at, nullptr}, s);
        const std::vector<float> h = on_host(y.get(), (size_t) t * width);
        got.insert(got.end(), h.begin(), h.end());
    }
    compare("talk", got, 2e-2);   // int8 weights

    // from the reference's own rows, so each stage's error is its own
    const DeviceArray<float> hidden = on_card(talk_out.data() + (size_t) (T - 1) * width, width);
    DeviceArray<float> logits = device_array<float>(head.rows);
    product(head, hidden.get(), logits.get(), 1, s);
    std::vector<float> want = read_raw<float>(g_dir + "head.f32");
    const float end = want.at(2051);
    want.resize(2048);
    want.push_back(end);
    const std::vector<float> first_logits = on_host(logits.get(), head.rows);
    const double head_error = relative_error(first_logits, want);
    std::printf("  head   relative L2 error %.2e\n", head_error);
    check(head_error < 1e-3 && best(first_logits, 1) == best(want, 1), "the first codebook's logits");

    const Matrix& voice = w.at("voice.codes");
    const size_t frames = (size_t) voice.rows;
    const std::vector<int> codes(voice.f32(), voice.f32() + frames * Codec::kCodebooks);
    DeviceArray<int> on = device_array<int>(codes.size());
    check_cuda(cudaMemcpy(on.get(), codes.data(), codes.size() * sizeof(int), cudaMemcpyHostToDevice), "cannot copy the codes");

    const Matrix &depth_in = w.at("depth.in"), &depth_head = w.at("depth.head");
    Stack depth(w, "depth", {.rows = 2, .cells = Codec::kCodebooks, .window = Codec::kCodebooks});
    const int entries = audio.rows / Codec::kCodebooks;
    std::vector<float> depth_got, depth_want, depth_all = read_raw<float>(g_dir + "depth.f32");
    DeviceArray<float> near = device_array<float>(2 * (size_t) width), a = device_array<float>(2 * (size_t) depth.width()),
                       b = device_array<float>(2 * (size_t) depth.width()), row = device_array<float>(Codec::kCodes);
    check_cuda(cudaMemcpy(near.get(), hidden.get(), (size_t) width * sizeof(float), cudaMemcpyDeviceToDevice), "cannot copy a row");
    for (int i = 0; i + 1 < Codec::kCodebooks; ++i) {
        const int t = i == 0 ? 2 : 1;
        sum_rows(audio.bf16() + (size_t) i * entries * width, on.get() + i, 1, entries, width, near.get() + (size_t) (t - 1) * width, s);
        product(depth_in, near.get(), a.get(), t, s);
        depth.run(a.get(), b.get(), t, {i + 2 - t, nullptr}, s);
        Matrix m = depth_head;
        m.rows = Codec::kCodes;
        m.data = m.bf16() + (size_t) i * m.rows * m.cols;
        product(m, b.get() + (size_t) (t - 1) * depth.width(), row.get(), 1, s);
        const std::vector<float> h = on_host(row.get(), Codec::kCodes);
        depth_got.insert(depth_got.end(), h.begin(), h.end());
        const auto at = depth_all.begin() + (ptrdiff_t) ((size_t) i * (depth_all.size() / 15));
        depth_want.insert(depth_want.end(), at, at + Codec::kCodes);
    }
    const double depth_error = relative_error(depth_got, depth_want);
    float lost = 0.f;   // where int8 weights pick another code, what it falls short of the reference's by the reference's logits
    const std::vector<int> picked = best(depth_got, 15), right = best(depth_want, 15);
    for (size_t i = 0; i < 15; ++i)
        lost = std::max(lost, depth_want[i * Codec::kCodes + right[i]] - depth_want[i * Codec::kCodes + picked[i]]);
    std::printf("  depth  relative L2 error %.2e, the most is 3e-02; best codes at most %.2f below the reference's\n", depth_error, lost);
    check(depth_error < 3e-2 && lost < 0.25f, "the other codebooks' logits");

    Codec codec(w);
    DeviceArray<int> step = device_array<int>(1);
    DeviceArray<float> pcm = device_array<float>(Codec::kSamples);
    std::vector<float> sound;
    for (size_t f = 0; f < frames; ++f) {
        const int now = (int) f;
        check_cuda(cudaMemcpy(step.get(), &now, sizeof now, cudaMemcpyHostToDevice), "cannot copy a step");
        codec.run(on.get() + f * Codec::kCodebooks, step.get(), pcm.get(), s);
        const std::vector<float> h = on_host(pcm.get(), Codec::kSamples);
        sound.insert(sound.end(), h.begin(), h.end());
    }
    compare("codec", sound, 1e-2);
    (void) cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) try {
    std::string wav;
    if (argc == 5 && std::strcmp(argv[3], "--wav") == 0) wav = argv[4];
    else if (argc != 3) {
        std::fprintf(stderr, "usage: mouth_parity <speech.basalt> <reference dir> [--wav OUT.wav]\n");
        return 2;
    }
    g_dir = std::string(argv[2]) + "/";
    core::ModelFile pack;
    std::string err;
    if (!pack.open(argv[1], err)) throw std::runtime_error(err);
    std::string phrases[2];
    PhraseTokenizer tokenize(pack);
    const std::string prompt = GgufFile(pack.range("mouth/gguf").path, pack.range("mouth/gguf").offset, pack.range("mouth/gguf").bytes)
                                   .get("speech.prompt")->s;
    for (int i = 0; i < 2; ++i) {
        const std::vector<char> text = read_raw<char>(g_dir + std::to_string(i) + ".txt");
        phrases[i].assign(text.begin(), text.end());
        check(tokenize(prompt, phrases[i]) == read_raw<int32_t>(g_dir + std::to_string(i) + ".i32"), "a phrase's tokens");
    }
    check_stages(pack, phrases[0]);

    Mouth mouth(pack);
    std::vector<int16_t> spoken;
    std::vector<double> ms;
    size_t free_before = 0, free_after = 0, total = 0;
    for (int round = 0; round < 4; ++round) {   // the first loads the kernels
        if (round == 1) (void) cudaMemGetInfo(&free_before, &total);
        mouth.begin(phrases[0]);
        Mouth::Pcm pcm;
        size_t frames = 0;
        for (;; ++frames) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!mouth.next(pcm)) break;
            if (round > 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            spoken.insert(spoken.end(), pcm.begin(), pcm.end());
        }
        check(frames > 12, "a phrase of less than a second");
    }
    (void) cudaMemGetInfo(&free_after, &total);
    check(free_before == free_after, "speaking reserved memory on the card");
    std::sort(ms.begin(), ms.end());
    if (!ms.empty())
        std::printf("  %zu frames of 80 ms: median %.2f ms, 99th percentile %.2f ms, most %.2f ms\n", ms.size(), ms[ms.size() / 2],
                    ms[ms.size() * 99 / 100], ms.back());
    if (!wav.empty()) write_wav(wav, spoken);
    std::printf(g_bad ? "%d WRONG\n" : "all ok\n", g_bad);
    return g_bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
