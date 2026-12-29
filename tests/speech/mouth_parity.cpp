// tests/speech/mouth_parity.cpp - the text-to-speech model's stages against its original code, then its speed.
//
//   mouth_parity <speech.basalt> <reference dir>
//
// The directory is tests/speech/mouth_reference.py's. Prints each stage's relative L2 error and exits 1 when one is above
// its gate, a token differs, a code falls short of the reference's, the voice does not end where the reference ends it or a
// phrase makes no sound; then speaks phrase 0 and prints the time of a frame of 80 ms.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../../src/speech/mouth/network.hpp"
#include "../../src/speech/mouth/phrase.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/speech/mouth.hpp"
#include "kernel_rows.hpp"
#include "reference_files.hpp"

using namespace basalt;
using namespace basalt::speech;
using kernel_rows::down, kernel_rows::up;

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

/// The column of the largest value in each of `rows` rows.
std::vector<int> best(const std::vector<float>& x, size_t rows) {
    std::vector<int> b(rows);
    const size_t cols = x.size() / rows;
    for (size_t r = 0; r < rows; ++r) {
        const auto row = x.begin() + (ptrdiff_t) (r * cols);
        b[r] = (int) (std::max_element(row, row + (ptrdiff_t) cols) - row);
    }
    return b;
}

/// Holds the codes that `got` picks in each of `rows` rows against `want`'s. They may differ where `want` nearly ties: a
/// picked code falls short of the best by less than `gate`, by `want`'s logits.
void compare_picks(const char* name, const std::vector<float>& got, const std::vector<float>& want, size_t rows, float gate) {
    if (got.size() != want.size()) return check(false, "the number of logits");
    check(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }), "a logit is not a number");
    const std::vector<int> picked = best(got, rows), right = best(want, rows);
    const size_t cols = want.size() / rows;
    size_t differ = 0, worst = 0;
    float most = 0.f;
    for (size_t r = 0; r < rows; ++r) {
        const float lost = want[r * cols + (size_t) right[r]] - want[r * cols + (size_t) picked[r]];
        differ += picked[r] != right[r];
        if (lost > most) most = lost, worst = r;
    }
    const bool ok = most < gate;
    g_bad += !ok;
    std::printf("  %-6s %zu of %zu codes differ, at most %.3f below the reference's (row %zu), the most is %.1f%s\n", name, differ,
                rows, most, worst, gate, ok ? "" : "   <-- WRONG");
}

void append(std::vector<float>& to, const float* from, size_t n) {
    const std::vector<float> x = down(from, n);
    to.insert(to.end(), x.begin(), x.end());
}

/// Each part of the model alone, on the reference's inputs.
void check_stages(const Weights& w, const std::vector<int32_t>& ids) {
    const Stream stream;   // the plain copies wait for it
    const cudaStream_t s = stream.s;
    mouth::Network network(w);
    const size_t width = (size_t) network.width(), n = ids.size();

    const DeviceArray<float> text = device_array<float>(n * width);
    network.read(ids, text.get(), s);
    stream.wait();
    compare("text", down(text.get(), n * width), 1e-2);

    // the backbone in two reads, so the second finds the first's keys and values
    const std::vector<float> talk_in = read_raw<float>(g_dir + "in.f32"), talk_out = read_raw<float>(g_dir + "talk.f32");
    const int T = (int) (talk_in.size() / width), part = std::min(T / 2, mouth::Network::kTextRows);
    const DeviceArray<float> rows = up(talk_in), out = device_array<float>(talk_in.size());
    for (int at = 0; at < T; at += part)
        network.talk(rows.get() + at * width, out.get() + at * width, std::min(part, T - at), {at}, s);
    stream.wait();
    compare("talk", down(out.get(), talk_in.size()), 2e-2);   // int8 weights

    const Matrix& voice = w.at("voice.codes");
    const int frames = voice.rows;
    const DeviceArray<int> codes = up(std::vector<int>(voice.f32(), voice.f32() + (size_t) frames * Codec::kCodebooks));

    // the voice's frames stand between its words and the empty frame before phrase 0: each is drawn from the row before
    // it, and its last row is where the voice ends
    const int from = T - (int) n - 1 - frames - 1;
    if (from < 0) throw std::runtime_error("the reference is not of the pack's voice");
    std::vector<int> drawn_from;
    for (int r = from; r <= from + frames; ++r) drawn_from.push_back(r);
    drawn_from.push_back(T - 1);
    const auto first_logits = [&](const float* hidden) {
        std::vector<float> logits;
        for (const int r : drawn_from) {
            const float* row = network.first(hidden + r * width, s);
            stream.wait();
            append(logits, row, mouth::Network::kEnd + 1);
        }
        return logits;
    };
    // from the reference's own rows, so each stage's error is its own; then from the int8 backbone's, as a frame is drawn
    const DeviceArray<float> hidden = up(talk_out);
    const std::vector<float> want = read_raw<float>(g_dir + "head.f32");
    compare("head", first_logits(hidden.get()), 1e-3);
    const std::vector<float> got = first_logits(out.get());
    const size_t picks = drawn_from.size();
    compare_picks("first", got, want, picks, 0.1f);
    const std::vector<int> picked = best(got, picks), right = best(want, picks);
    size_t missed = 0, early = 0;
    for (size_t r = 0; r < picks; ++r) {
        missed += right[r] == mouth::Network::kEnd && picked[r] != right[r];
        early += right[r] != mouth::Network::kEnd && picked[r] == mouth::Network::kEnd;
    }
    std::printf("  end    missed %zu, early %zu\n", missed, early);
    check(missed == 0 && early == 0, "where a phrase ends");
    check(right[(size_t) frames] == mouth::Network::kEnd, "the reference does not end this voice, so a missed end would not show");

    std::vector<float> others, sound;
    const DeviceArray<float> pcm = device_array<float>(Codec::kSamples);
    for (int f = 0; f < frames; ++f) {
        const int* frame = codes.get() + (size_t) f * Codec::kCodebooks;
        for (int i = 0; i + 1 < Codec::kCodebooks; ++i) {
            const float* row = network.next(hidden.get() + (from + f) * width, frame, i, s);
            stream.wait();
            append(others, row, Codec::kCodes);
        }
        const DeviceArray<int> step = up(std::vector<int>{f});
        network.codec.run(frame, step.get(), pcm.get(), s);
        stream.wait();
        append(sound, pcm.get(), Codec::kSamples);
    }
    compare("depth", others, 3e-2);   // int8 weights
    compare_picks("others", others, read_raw<float>(g_dir + "depth.f32"), (size_t) frames * (Codec::kCodebooks - 1), 0.2f);
    compare("codec", sound, 1e-2);
}

/// Speaks a phrase a few times over and prints the time of a frame.
void check_speed(const core::ModelFile& pack, const std::string& phrase) {
    using Time = std::chrono::steady_clock;
    Mouth mouth(pack);
    Mouth::Pcm pcm;
    std::vector<double> ms;
    size_t free_before = 0, free_after = 0, total = 0;
    for (int round = 0; round < 4; ++round) {   // the first loads the kernels
        if (round == 1) (void) cudaMemGetInfo(&free_before, &total);
        mouth.begin(phrase);
        size_t frames = 0;
        for (auto start = Time::now(); mouth.next(pcm); start = Time::now(), ++frames)
            if (round > 0) ms.push_back(std::chrono::duration<double, std::milli>(Time::now() - start).count());
        check(frames > 12, "a phrase of less than a second");
    }
    (void) cudaMemGetInfo(&free_after, &total);
    check(free_before == free_after, "speaking reserved memory on the card");
    std::sort(ms.begin(), ms.end());
    if (!ms.empty())
        std::printf("  %zu frames of 80 ms: median %.2f ms, 99th percentile %.2f ms, most %.2f ms\n", ms.size(), ms[ms.size() / 2],
                    ms[ms.size() * 99 / 100], ms.back());
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::fprintf(stderr, "usage: mouth_parity <speech.basalt> <reference dir>\n");
        return 2;
    }
    g_dir = std::string(argv[2]) + "/";
    core::ModelFile pack;
    std::string err;
    if (!pack.open(argv[1], err)) throw std::runtime_error(err);
    const Weights weights(pack.range("mouth/gguf"), kMouthOnHost);
    PhraseTokenizer tokenize(pack);
    std::string phrases[2];
    std::vector<int32_t> ids[2];
    for (int i = 0; i < 2; ++i) {
        const std::vector<char> text = read_raw<char>(g_dir + std::to_string(i) + ".txt");
        phrases[i].assign(text.begin(), text.end());
        ids[i] = tokenize(weights.file().get("speech.prompt")->s, phrases[i]);
        check(ids[i] == read_raw<int32_t>(g_dir + std::to_string(i) + ".i32"), "a phrase's tokens");
    }
    check_stages(weights, ids[0]);
    check_speed(pack, phrases[0]);
    std::printf(g_bad ? "%d WRONG\n" : "all ok\n", g_bad);
    return g_bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
