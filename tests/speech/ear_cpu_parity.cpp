// tests/speech/ear_cpu_parity.cpp - the plain CPU network against the model's reference implementation.
//
//   ear_cpu_parity <weights.gguf> <reference dir>...
//
// The weights are tools/convert/speech_ear.py's, each directory one clip's from tests/speech/ear_reference.py. Prints the relative
// L2 error of each stage; exits 1 when one is above the gate or a greedy token differs.
#include <algorithm>
#include <cstdio>
#include <thread>

#include "ear_cpu.hpp"
#include "log_mel.hpp"
#include "reference_files.hpp"
#include "shape.hpp"

using namespace basalt::speech;

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ear_cpu_parity <weights.gguf> <reference dir>...\n");
        return 2;
    }
    constexpr double kGate = 2e-4;
    const basalt::GgufFile gguf(argv[1]);
    const EarCpu ear(gguf, (int) std::max(1u, std::thread::hardware_concurrency()));
    int bad = 0;
    for (int a = 2; a < argc; ++a) {
        const std::string dir = std::string(argv[a]) + "/";
        std::printf("%s\n", argv[a]);
        auto compare = [&](const std::string& name, const std::vector<float>& got) {
            if (name.starts_with("text_layer.")) return;
            const double error = relative_error(got, read_raw<float>(dir + name + ".f32"));
            bad += !(error < kGate);
            std::printf("  %-10s relative L2 error %.2e%s\n", name.c_str(), error, error < kGate ? "" : "   <-- WRONG");
        };
        const std::vector<float> pcm = read_raw<float>(dir + "pcm.f32");
        std::vector<float> mel;
        LogMel().run(pcm.data(), pcm.size(), mel);
        compare("mel", mel);
        const std::vector<int32_t> tokens = read_raw<int32_t>(dir + "tokens.i32");
        const std::vector<float> logits = ear.decode(ear.encode(mel, compare), tokens, compare);
        constexpr size_t kPrompt = 6;
        for (size_t t = kPrompt - 1; t + 1 < tokens.size(); ++t) {
            const auto row = logits.begin() + (ptrdiff_t) (t * ear::kVocab);
            const int32_t said = (int32_t) (std::max_element(row, row + ear::kVocab) - row);
            if (said == tokens[t + 1]) continue;
            std::printf("  token %zu is %d, not %d   <-- WRONG\n", t + 1 - kPrompt, said, tokens[t + 1]);
            ++bad;
        }
    }
    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
