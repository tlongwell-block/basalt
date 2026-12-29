// tests/speech/ear_cuda_parity.cpp - speech to text on the card against the model's reference implementation.
//
//   ear_cuda_parity <speech pack> <reference dir>...
//
// Each directory is one clip's from tests/speech/ear_reference.py. First the log-mel rows and the network stage by stage, on
// the reference's tokens: the relative L2 error of each, and that the likeliest token is the reference's. Then the clip as a
// recording through Ear: its text must be the reference's; the time from begin() to the text is printed.
// Exits 1 when an error is above the gate, or a token or a text differs.
#include <cstdio>
#include <string>

#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/speech/ear.hpp"
#include "clip.hpp"
#include "log_mel.hpp"
#include "network.hpp"
#include "reference_files.hpp"
#include "stream.hpp"

using namespace basalt::speech;

namespace {

constexpr double kGate = 2e-3;       // keys and values are kept in half precision
constexpr size_t kPrompt = 6;        // the tokens before the first one picked

int bad = 0;
void report(const std::string& stage, double error) {
    bad += !(error < kGate);
    std::printf("  %-10s relative L2 error %.2e%s\n", stage.c_str(), error, error < kGate ? "" : "   <-- WRONG");
}

std::vector<float> down(const float* p, size_t n) {
    std::vector<float> x(n);
    check_cuda(cudaMemcpy(x.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    return x;
}

void network_stages(ear::Network& network, const Stream& stream, const std::vector<int16_t>& pcm, const std::string& dir) {
    const int frames = LogMel::rows(pcm.size());
    const size_t values = (size_t) frames * ear::kBands;
    const auto mel = pinned_array<float>(values);
    LogMel().run(pcm, mel.get());
    report("mel", relative_error({mel.get(), mel.get() + values}, read_raw<float>(dir + "mel.f32")));
    network.encode_mel(mel.get(), frames, stream.s);
    stream.wait();
    const size_t cells = (size_t) network.rows() * ear::kWidth;
    report("subsample", relative_error(down(network.stream_rows(), cells), read_raw<float>(dir + "subsample.f32")));
    for (int i = 0; i < ear::kLayers; ++i) {
        network.encode_layers(i, i + 1, stream.s);
        stream.wait();
        const bool last = i + 1 == ear::kLayers;
        const std::string name = last ? "encoder" : "layer." + std::to_string(i);
        report(name, relative_error(down(last ? network.normed_rows() : network.stream_rows(), cells), read_raw<float>(dir + name + ".f32")));
    }

    const std::vector<int32_t> tokens = read_raw<int32_t>(dir + "tokens.i32");
    const auto token = pinned_array<int>(2);   // the one read, the one picked
    std::vector<float> logits;
    for (size_t i = 0; i < tokens.size(); ++i) {
        token[0] = tokens[i];
        network.read_token(&token[0], (int) i, stream.s);
        network.pick_token(&token[1], stream.s);
        stream.wait();
        const std::vector<float> row = down(network.logits(), ear::kVocab);
        logits.insert(logits.end(), row.begin(), row.end());
        if (i + 1 < kPrompt || i + 1 == tokens.size() || token[1] == tokens[i + 1]) continue;
        std::printf("  token %zu is %d, not %d   <-- WRONG\n", i + 1 - kPrompt, token[1], tokens[i + 1]);
        ++bad;
    }
    report("logits", relative_error(logits, read_raw<float>(dir + "logits.f32")));
}

void recording(Ear& ear, const std::vector<int16_t>& pcm, const std::string& dir) {
    const std::vector<char> bytes = read_raw<char>(dir + "text.txt");
    const std::string text(bytes.begin(), bytes.end());
    for (int pass = 0; pass < 2; ++pass) {   // the second is the one to time
        const auto from = std::chrono::steady_clock::now();
        ear.begin(pcm);
        int slices = 1;
        while (ear.next()) ++slices;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        if (pass) std::printf("  %.2f s of sound in %.1f ms, %d slices\n", (double) pcm.size() / Ear::kRate, ms, slices);
    }
    if (ear.text() == text) return;
    ++bad;
    std::printf("  text [%s]   <-- WRONG\n  want [%s]\n", ear.text().c_str(), text.c_str());
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ear_cuda_parity <speech pack> <reference dir>...\n");
        return 2;
    }
    basalt::core::ModelFile pack;
    if (std::string err; !pack.open(argv[1], err)) throw std::runtime_error(err);
    const Weights weights(pack.range("ear/gguf"));
    ear::Network network(weights, (int) (kLongestClip / LogMel::kHop), (int) kPrompt + token_limit(kLongestClip));
    const Stream stream;
    Ear ear(pack);
    for (int a = 2; a < argc; ++a) {
        const std::string dir = std::string(argv[a]) + "/";
        std::printf("%s\n", argv[a]);
        const std::vector<int16_t> pcm = read_raw<int16_t>(dir + "pcm.i16");
        network_stages(network, stream, pcm, dir);
        recording(ear, pcm, dir);
    }
    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
