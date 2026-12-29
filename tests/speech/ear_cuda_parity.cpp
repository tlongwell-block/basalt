// tests/speech/ear_cuda_parity.cpp - speech to text on the card against the model's reference implementation.
//
//   ear_cuda_parity <speech pack> <reference dir>...
//
// Each directory is one clip's from tests/speech/ear_reference.py. First the network alone, stage by
// stage on the reference's tokens: the relative L2 error of each stage, and that the likeliest token is the reference's. Then
// the clip as a recording through Ear: its text must be the reference's; the time from begin() to the text is printed.
// Exits 1 when an error is above the gate, or a token or a text differs.
#include <cmath>
#include <cstdio>
#include <string>

#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/speech/ear.hpp"
#include "log_mel.hpp"
#include "network.hpp"
#include "reference_files.hpp"
#include "stream.hpp"

using namespace basalt::speech;

namespace {

constexpr double kGate = 2e-3;       // keys and values are kept in half precision
constexpr size_t kPrompt = 6;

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

void network_stages(ear::Network& network, const Stream& stream, const std::string& dir) {
    const std::vector<float> pcm = read_raw<float>(dir + "pcm.f32");
    std::vector<float> rows;
    LogMel().run(pcm.data(), pcm.size(), rows);
    report("mel", relative_error(rows, read_raw<float>(dir + "mel.f32")));
    const auto mel = pinned_array<float>(rows.size());
    std::copy(rows.begin(), rows.end(), mel.get());
    network.encode_mel(mel.get(), (int) (rows.size() / ear::kBands), stream.s);
    stream.wait();
    const size_t cells = (size_t) network.rows() * ear::kWidth;
    report("subsample", relative_error(down(network.stream_rows(), cells), read_raw<float>(dir + "subsample.f32")));
    for (int i = 0; i < ear::kLayers; ++i) {
        network.encode_layers(i, i + 1, stream.s);
        stream.wait();
        const std::string name = "layer." + std::to_string(i);
        report(name, relative_error(down(network.stream_rows(), cells), read_raw<float>(dir + name + ".f32")));
    }
    report("encoder", relative_error(down(network.normed_rows(), cells), read_raw<float>(dir + "encoder.f32")));

    network.start_text(stream.s);
    const std::vector<int32_t> tokens = read_raw<int32_t>(dir + "tokens.i32");
    std::vector<float> logits;
    for (size_t i = 0; i < tokens.size(); ++i) {
        check_cuda(cudaMemcpy(network.prompt(), &tokens[i], sizeof(int), cudaMemcpyHostToDevice), "copy");
        network.decode(network.prompt(), (int) i, stream.s);
        stream.wait();
        const std::vector<float> row = down(network.logits(), ear::kVocab);
        logits.insert(logits.end(), row.begin(), row.end());
        int said = -1;
        check_cuda(cudaMemcpy(&said, network.token(), sizeof said, cudaMemcpyDeviceToHost), "copy");
        if (i + 1 < kPrompt || i + 1 == tokens.size() || said == tokens[i + 1]) continue;
        std::printf("  token %zu is %d, not %d   <-- WRONG\n", i + 1 - kPrompt, said, tokens[i + 1]);
        ++bad;
    }
    report("logits", relative_error(logits, read_raw<float>(dir + "logits.f32")));
}

void recording(Ear& ear, const std::string& dir) {
    std::vector<int16_t> pcm;
    for (const float v : read_raw<float>(dir + "pcm.f32")) pcm.push_back((int16_t) std::lrint(v * 32768.f));
    const auto line = [&](const char* file) {
        const std::vector<char> bytes = read_raw<char>(dir + file);
        std::string s(bytes.begin(), bytes.end());
        while (s.ends_with('\n')) s.pop_back();
        return s;
    };
    const std::string text = line("text.txt"), language = line("language.txt");
    for (int pass = 0; pass < 2; ++pass) {   // the second is the one to time
        const auto from = std::chrono::steady_clock::now();
        ear.begin(pcm, language);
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
    ear::Network network(weights, 3500, 64 + 900);
    const Stream stream;
    Ear ear(pack);
    for (int a = 2; a < argc; ++a) {
        const std::string dir = std::string(argv[a]) + "/";
        std::printf("%s\n", argv[a]);
        network_stages(network, stream, dir);
        recording(ear, dir);
    }
    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
