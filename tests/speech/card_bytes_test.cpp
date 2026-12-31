// tests/speech/card_bytes_test.cpp - Worker::card_bytes, what --gpu-plan counts for speech on the card, over made-up
// packs. CPU only.
#include "basalt/speech/worker.hpp"
#include "gguf_fixture.hpp"
#include "model_file_fixture.hpp"

#include <cstdio>
#include <iterator>
#include <stdexcept>

namespace {

namespace core = basalt::core;
using fixture::Tensor;

constexpr uint32_t kF32 = 0;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("card_bytes %-60s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    failures += !ok;
}

struct Packs {
    core::fixture::TempDir dir;

    std::string gguf(const std::vector<Tensor>& tensors) const {
        const auto path = dir.path / "part.gguf";
        fixture::write(path, {}, tensors);
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), {}};
    }
    core::ModelFile open(const std::vector<core::fixture::Sec>& sections) const {
        core::ModelFile pack;
        std::string error;
        if (!pack.open(core::fixture::write_model(dir.path / "model.basalt", sections), error)) throw std::runtime_error(error);
        return pack;
    }
    uint64_t bytes(const std::vector<Tensor>& ear, const std::vector<Tensor>& mouth) const {
        auto pack = open({{"gguf", "text"}, {"ear/gguf", gguf(ear)}, {"mouth/gguf", gguf(mouth)}});
        check(basalt::speech::Worker::present(pack), "speech found beside text");
        return basalt::speech::Worker::card_bytes(pack);
    }
};

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    const Packs packs;
    const Tensor small{"a", {64}, kF32}, odd{"b", {65}, kF32};   // 256 bytes; 260, which take 512
    const uint64_t least = packs.bytes({small}, {small});
    check(least > 2 * 256, "more than the weights: the models keep work beside them");
    check(packs.bytes({small, odd}, {small}) == least + 512, "a speech-to-text weight counts, to its alignment");
    check(packs.bytes({small}, {small, odd}) == least + 512, "a text-to-speech weight counts, to its alignment");
    check(packs.bytes({small}, {small, {"text.table", {4096}, kF32}, {"voice.codes", {4096}, kF32}}) == least,
          "a weight that stays in the file does not");
    check(packs.bytes({small, {"text.table", {64}, kF32}}, {small}) == least + 256, "and only the text-to-speech model has those");
    check(!basalt::speech::Worker::present(packs.open({{"gguf", "text"}})), "text alone");
    check(throws([&] {
              (void) basalt::speech::Worker::card_bytes(packs.open({{"ear/gguf", packs.gguf({small})}}));
          }),
          "a pack without one of the models throws");
    return failures ? 1 : 0;
}
