// Expert layers that repeat an earlier layer's bytes (expert_dedup.hpp): what the detector takes for an alias and what
// it does not, the profile over canonical layers and back, and the file source reading an alias from its canonical
// layer.  Synthetic experts; the residency part needs a CUDA device and is left out without one.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_dedup.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"
#include "tier_profile.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;
using basalt::kernels::cpu::ExpertLayout;
using Pair = std::pair<int32_t, int32_t>;
using Map = std::vector<int32_t>;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-dedup-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    std::string file(const char* name) const { return (path / name).string(); }
};

constexpr int64_t kExperts = 8;

// The bytes of the layer whose content is `id`; layers of one id are equal.
std::vector<char> layer_bytes(int id, uint64_t bytes) {
    std::vector<char> b((size_t) bytes);
    uint32_t x = 2463534242u + (uint32_t) id * 7919u;
    for (char& c : b) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        c = (char) x;
    }
    return b;
}

// Writes one layer per id behind `lead` other bytes, and loads the layout of those layers.
uint64_t write_model(const std::string& path, const std::vector<int>& ids, uint64_t lead) {
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer = blob * (uint64_t) kExperts;
    std::ostringstream text;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << std::string((size_t) lead, 'x');
    for (size_t l = 0; l < ids.size(); ++l) {
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << l * layer << ' ' << blob << '\n';
        const std::vector<char> b = layer_bytes(ids[l], layer);
        out.write(b.data(), (std::streamsize) b.size());
    }
    require((bool) out, "could not write the synthetic experts");
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), (int64_t) ids.size(), kExperts, err, 2560, 640), err);
    return blob;
}

void flip_byte(const std::string& path, uint64_t at) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg((std::streamoff) at);
    const char c = (char) f.get();
    f.seekp((std::streamoff) at);
    f.put((char) (c ^ 1));
    require((bool) f, "could not change the synthetic experts");
}

ExpertDedup detect(const FileRange& experts, const ExpertLayout& lay, const std::string& verdict = "") {
    ExpertDedup d;
    std::string err;
    require(find_duplicate_expert_layers(experts, lay, verdict, d, err), err);
    return d;
}

void test_detector() {
    TempDirectory dir;
    const std::string path = dir.file("model.bin");
    constexpr uint64_t lead = 12345;
    const uint64_t blob = write_model(path, {0, 1, 2, 1, 2, 1}, lead), layer = blob * (uint64_t) kExperts;
    const ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    const FileRange experts(path, lead, 6 * layer);

    const ExpertDedup d = detect(experts, lay);
    require(d.phys == Map({0, 1, 2, 1, 2, 1}), "duplicates: wrong map");
    require(d.layers == 3 && d.saved == 3 * layer && d.read == 5 * layer && !d.remembered, "duplicates: wrong counts");
    require(alias_text(d.phys) == "3->1, 4->2, 5->1", "duplicates: wrong text");

    // the verdict file: the second start reads no layer in full and finds the same
    const std::string verdict = dir.file("learned.prof.dedup");
    require(!detect(experts, lay, verdict).remembered && fs::exists(verdict), "no verdict file written");
    const ExpertDedup again = detect(experts, lay, verdict);
    require(again.remembered && again.read == 0 && again.phys == d.phys && again.saved == d.saved, "verdict not used");
    // a damaged one is compared again
    std::ofstream(verdict, std::ios::trunc) << "basalt-expert-dedup-1\n1\n0 0 0 0 0 0";
    require(!detect(experts, lay, verdict).remembered, "a verdict of another key was used");

    // one byte that no sample covers: the first bytes after layer 5's first sample, then its last sample's edge
    flip_byte(path, lead + 5 * layer + 4096);
    fs::last_write_time(path, fs::last_write_time(path) + std::chrono::seconds(5));
    const ExpertDedup one = detect(experts, lay, verdict);
    require(!one.remembered && one.read > 0, "a changed pack kept its verdict");
    require(one.phys == Map({0, 1, 2, 1, 2, 5}) && one.layers == 2, "a layer one byte off became an alias");
    // the last byte of the section
    flip_byte(path, lead + 5 * layer + 4096);
    flip_byte(path, lead + 6 * layer - 1);
    require(detect(experts, lay).phys == Map({0, 1, 2, 1, 2, 5}), "a layer whose last byte differs became an alias");
    // every byte position's chunk is compared: one flip in each layer that was a duplicate
    flip_byte(path, lead + 3 * layer + layer / 2 + 777);
    flip_byte(path, lead + 4 * layer + layer / 3);
    require(detect(experts, lay).layers == 0, "layers with a differing middle byte became aliases");

    // same bytes, other formats: never a candidate
    write_model(path, {1, 1}, 0);
    ExpertLayout other = lay;
    other.fmt[1].d_type += 1;
    require(detect(FileRange(path, 0, 2 * layer), other).layers == 0, "layers of different formats became aliases");

    // two layers at one file offset: aliases without a read (the file is not even there)
    ExpertLayout shared = lay;
    shared.offset[1] = shared.offset[0];
    const ExpertDedup s = detect(FileRange(dir.file("missing.bin"), 0, layer), shared);
    require(s.phys == Map({0, 0}) && s.read == 0 && s.layers == 1, "layers at one offset were not aliased unread");

    // a file that cannot be read is an error, and no layer an alias
    ExpertDedup bad;
    std::string err;
    require(!find_duplicate_expert_layers(FileRange(dir.file("missing.bin"), 0, 2 * layer), lay, "", bad, err) &&
                !err.empty() && bad.phys == Map({0, 1}),
            "an unreadable pack gave a verdict");
}

void test_profile() {
    const std::vector<Pair> ranked = {{0, 0}, {1, 1}, {2, 1}, {3, 1}, {2, 0}, {0, 1}};
    require(canonical_profile(ranked, {}, 2) == ranked && canonical_profile(ranked, {0, 1, 2, 3}, 2) == ranked,
            "without aliases the profile's order changed");
    // (1,1) + (2,1) + (3,1) = 1/2 + 1/3 + 1/4 passes (0,0)'s 1: three layers' use outranks one hotter expert
    const Map phys = {0, 1, 1, 1};
    require(canonical_profile(ranked, phys, 2) == std::vector<Pair>({{1, 1}, {0, 0}, {1, 0}, {0, 1}}),
            "aliases' ranks were not added up on the canonical layer");

    std::vector<uint64_t> counts = {5, 0, 1, 2, 10, 20, 100, 200};
    fold_alias_rows(phys, counts);
    require(counts == std::vector<uint64_t>({5, 0, 111, 222, 0, 0, 0, 0}), "counts not folded onto the canonical layer");
    std::vector<double> heat = {5, 0, 111, 222, 0, 0, 0, 0};
    share_heat_with_aliases(phys, heat);
    require(heat == std::vector<double>({5, 0, 37, 74, 37, 74, 37, 74}), "heat not shared between a group's layers");

    // the save keeps every logical layer, and reading it back gives the same canonical placement
    std::vector<uint8_t> resident = {1, 0, 0, 1, 0, 0, 0, 0};
    copy_to_alias_rows(phys, resident);
    require(resident == std::vector<uint8_t>({1, 0, 0, 1, 0, 1, 0, 1}), "an alias is not resident with its canonical layer");
    const std::vector<Pair> learned = rank_learned_profile(4, 2, resident, heat, ranked);
    TempDirectory dir;
    std::string err;
    std::vector<Pair> back;
    int64_t slots = 0;
    std::ofstream(dir.file("model")) << "model";  // the writer refuses to save beside a model that is not there
    require(write_expert_profile(dir.file("p.prof"), dir.file("model"), 4, 2, learned, err), err);
    require(read_expert_profile(FileRange(dir.file("p.prof")), 4, 2, back, slots, err), err);
    require(back.size() == 8, "the saved profile lost an alias layer's pairs");
    require(canonical_profile(back, phys, 2) == std::vector<Pair>({{1, 1}, {1, 0}, {0, 0}, {0, 1}}),
            "the saved profile gives another canonical order");
}

void test_source() {
    TempDirectory dir;
    const std::string path = dir.file("experts.bin");
    const uint64_t blob = write_model(path, {0, 1, 0}, 0), layer = blob * (uint64_t) kExperts;
    const ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    require(lay.phys.empty() && lay.phys_layer(2) == 2 && lay.unique_layers(0, 3) == 3, "a fresh layout has aliases");
    basalt::kernels::cpu::expert_layout_set_phys(detect(FileRange(path), lay).phys);
    require(lay.is_alias(2) && lay.phys_layer(2) == 0 && lay.unique_layers(0, 3) == 2, "the map did not reach the layout");

    FileExpertSource src;
    std::string err;
    require(src.open(FileRange(path), 3, kExperts, err), err);
    require(src.expert_bytes() == 2 * layer, "the source counts an alias layer's bytes");
    for (int64_t e = 0; e < kExperts; ++e)
        require(src.blob(2, e) == src.blob(0, e) && src.blob(1, e) != src.blob(0, e), "an alias is read from its own place");
    int fd = -1;
    uint64_t at = 0;
    require(src.file_extent(2, 3, fd, at) && at == 3 * blob, "an alias's file extent is not its canonical layer's");
    std::vector<uint8_t> copy((size_t) blob);
    const std::vector<char> want = layer_bytes(0, layer);
    require(src.copy_blob(2, 5, copy.data()) && std::equal(copy.begin(), copy.end(), want.begin() + (ptrdiff_t) (5 * blob),
                [](uint8_t a, char b) { return a == (uint8_t) b; }), "an alias's copy has other bytes");

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        std::puts("expert_dedup_test: no CUDA device, the RAM copy is not tested");
    } else {
        // one expert on the GPU; the RAM copy holds the canonical layers' other experts and nothing of the alias
        ExpertCache cache;
        require(cache.open(1, 3, kExperts, (int64_t) blob, err), err);
        require(cache.admit(0, 0) == 0 && cache.fill_slot(0, src.blob(0, 0), nullptr, err, (int64_t) blob), err);
        require(src.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, 0), err);
        for (int64_t e = 0; e < kExperts; ++e) {
            require(src.has_resident(0, e) == (e != 0) && src.has_resident(1, e) && !src.has_resident(2, e),
                    "the RAM copy holds an alias layer's experts");
            require(src.resident_blob(2, e) == src.resident_blob(0, e), "an alias does not read its canonical RAM copy");
        }
        src.close();
        cache.close();
    }
    // the next layout starts without aliases
    write_model(dir.file("next.bin"), {0, 1}, 0);
    require(lay.phys.empty(), "a new layout kept the last one's aliases");
}

}  // namespace

int main() {
    try {
        test_detector();
        test_profile();
        test_source();
        std::puts("expert_dedup_test: PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_dedup_test: %s\n", error.what());
        return 1;
    }
}
