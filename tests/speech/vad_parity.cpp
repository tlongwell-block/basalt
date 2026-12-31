// tests/speech/vad_parity.cpp - the speech detector against the original's probabilities.
//
//   vad_parity <speech pack> <reference dir>...
//
// Each directory is one clip's from tests/speech/vad_reference.py. Prints the largest difference of a clip's windows and the
// time of a window; the second pass over a clip, after reset(), must repeat the first. Exits 1 when one is above the gate.
#include <cmath>
#include <cstdio>

#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/speech/vad.hpp"
#include "reference_files.hpp"

using namespace basalt::speech;

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "usage: vad_parity <speech pack> <reference dir>...\n");
        return 2;
    }
    constexpr double kGate = 1e-4;
    basalt::core::ModelFile pack;
    if (std::string err; !pack.open(argv[1], err)) throw std::runtime_error(err);
    Vad vad(pack);
    int bad = 0;
    for (int a = 2; a < argc; ++a) {
        const std::string dir = std::string(argv[a]) + "/";
        const std::vector<int16_t> pcm = read_raw<int16_t>(dir + "pcm.i16");
        const std::vector<float> want = read_raw<float>(dir + "voice.f32");
        std::vector<float> first;
        for (int pass = 0; pass < 2; ++pass) {
            vad.reset();
            std::vector<float> got;
            const auto from = std::chrono::steady_clock::now();
            for (size_t i = 0; i + Vad::kWindow <= pcm.size(); i += Vad::kWindow) got.push_back(vad.listen({&pcm[i], Vad::kWindow}));
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
            if (got.empty() || got.size() != want.size() || (pass && got != first)) throw std::runtime_error(dir + ": the windows do not match");
            if (pass) {
                double worst = 0;
                int voiced = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
                    voiced += got[i] > 0.5f;
                }
                bad += !(worst < kGate);
                std::printf("%s: %zu windows, %d with speech, largest difference %.1e, %.0f us a window%s\n", argv[a], got.size(), voiced, worst,
                            us / (double) got.size(), worst < kGate ? "" : "   <-- WRONG");
            }
            first = got;
        }
    }
    std::printf(bad ? "%d WRONG\n" : "all ok\n", bad);
    return bad != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
