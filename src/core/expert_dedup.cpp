// src/core/expert_dedup.cpp - finds the expert layers that repeat an earlier layer's bytes.  See the header.
#include "basalt/core/expert_dedup.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <thread>

namespace basalt::core {
namespace {

constexpr int kThreads = 8;
constexpr uint64_t kSample = 4096, kSamples = 8;   // per layer, spread over it
constexpr uint64_t kChunk = 8ull << 20;            // of the full comparison

// `fn(i, err)` for i in [0, n) on a few threads; false with the first error
template <class Fn>
bool parallel(size_t n, std::string& err, Fn&& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::mutex mu;
    auto work = [&] {
        std::string e;
        for (size_t i; ok.load() && (i = next.fetch_add(1)) < n;)
            if (!fn(i, e)) {
                std::lock_guard<std::mutex> g(mu);
                if (ok.exchange(false)) err = e;
            }
    };
    std::vector<std::thread> pool;
    for (size_t t = 0; t < std::min<size_t>(kThreads, n); ++t) pool.emplace_back(work);
    for (std::thread& t : pool) t.join();
    return ok.load();
}

bool same_formats(const kernels::cpu::ExpertLayout& lay, int64_t a, int64_t b) {
    if (lay.layer_total_bytes(a) != lay.layer_total_bytes(b) || lay.blob_bytes(a) != lay.blob_bytes(b)) return false;
    for (int64_t e = 0; e < lay.n_expert; ++e)
        if (lay.gu_type(a, e) != lay.gu_type(b, e) || lay.d_type(a, e) != lay.d_type(b, e) ||
            lay.up_type(a, e) != lay.up_type(b, e) || lay.blob_size(a, e) != lay.blob_size(b, e))
            return false;
    return true;
}

// What a verdict was reached for: the pack's file, the section, the layout and every sample.
uint64_t verdict_key(const FileRange& experts, const kernels::cpu::ExpertLayout& lay,
                     const std::vector<std::vector<uint8_t>>& samples) {
    std::error_code ec;
    const std::filesystem::path p(std::u8string(experts.path.begin(), experts.path.end()));
    const int64_t written = (int64_t) std::filesystem::last_write_time(p, ec).time_since_epoch().count();
    uint64_t size = 0;
    if (ec || !platform::file_size(experts.path, size)) return 0;
    std::ostringstream s;
    s << experts.path << '\n' << size << ' ' << written << ' ' << experts.offset << ' ' << lay.n_expert;
    for (int64_t l = 0; l < lay.n_layers; ++l)
        s << '\n' << lay.layer_offset(l) << ' ' << lay.blob_bytes(l) << ' ' << lay.layer_total_bytes(l) << ' '
          << lay.gu_type(l, 0) << ' ' << lay.d_type(l, 0) << ' ' << lay.up_type(l, 0);
    const std::string text = s.str();
    uint64_t h = fnv1a64((const uint8_t*) text.data(), text.size());
    for (const auto& b : samples) h = fnv1a64(b.data(), b.size(), h);
    return h == 0 ? 1 : h;
}

constexpr char kVerdictHeader[] = "basalt-expert-dedup-1";

bool read_verdict(const std::string& file, uint64_t key, std::vector<int32_t>& phys) {
    std::vector<uint8_t> raw;
    std::string err, header;
    uint64_t bytes = 0, k = 0;
    if (file.empty() || key == 0 || !platform::file_size(file, bytes) || bytes == 0 ||
        !read_range(FileRange(file), raw, err))
        return false;
    std::istringstream in(std::string(raw.begin(), raw.end()));
    if (!(in >> header >> k) || header != kVerdictHeader || k != key) return false;
    for (int32_t& p : phys)
        if (!(in >> p)) return false;
    return true;
}

void write_verdict(const std::string& file, uint64_t key, const std::vector<int32_t>& phys) {
    if (file.empty() || key == 0) return;
    std::ostringstream s;
    s << kVerdictHeader << '\n' << key << '\n';
    for (const int32_t p : phys) s << p << ' ';
    const std::string text = s.str(), tmp = file + ".tmp";
    std::FILE* f = platform::open_file_utf8(tmp, "wb");
    if (f == nullptr) return;   // the next start compares again
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) != 0 || !ok || !platform::rename_replace(tmp, file)) (void) platform::remove_file(tmp);
}

}  // namespace

bool find_duplicate_expert_layers(const FileRange& experts, const kernels::cpu::ExpertLayout& lay,
                                  const std::string& verdict_file, ExpertDedup& out, std::string& err) {
    const size_t n = (size_t) lay.n_layers;
    out = {};
    out.phys.resize(n);
    for (size_t l = 0; l < n; ++l) out.phys[l] = (int32_t) l;
    if (lay.n_expert <= 0) return true;
    const std::vector<int32_t> self = out.phys;

    // the samples of every layer that has a partner of its formats at another offset
    std::vector<std::vector<uint8_t>> samples(n);
    std::vector<size_t> sampled;
    for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b)
            if (a != b && lay.offset[a] != lay.offset[b] && same_formats(lay, (int64_t) a, (int64_t) b)) {
                sampled.push_back(a);
                samples[a].resize((size_t) (kSamples * std::min(kSample, lay.layer_total_bytes((int64_t) a))));
                break;
            }
    if (!parallel(sampled.size() * kSamples, err, [&](size_t i, std::string& e) {
            const size_t l = sampled[i / kSamples];
            const uint64_t k = i % kSamples, bytes = lay.layer_total_bytes((int64_t) l), one = std::min(kSample, bytes);
            const uint64_t at = lay.layer_offset((int64_t) l) + (bytes - one) / (kSamples - 1) * k;
            return read_range_at(experts, at, samples[l].data() + k * one, one, e);
        }))
        return false;

    // each layer's candidate: the first canonical layer of its formats at its offset, or with its samples
    std::vector<int32_t> cand = self;
    for (size_t l = 1; l < n; ++l)
        for (size_t c = 0; c < l; ++c)
            if ((size_t) cand[c] == c && same_formats(lay, (int64_t) c, (int64_t) l) &&
                (lay.offset[c] == lay.offset[l] || samples[c] == samples[l])) {
                cand[l] = (int32_t) c;
                break;
            }

    struct Part { int32_t canon; uint64_t at; };
    std::vector<Part> parts;
    std::vector<std::vector<int32_t>> members(n);   // by canonical layer: the candidates still to compare
    for (size_t l = 0; l < n; ++l)
        if ((size_t) cand[l] != l && lay.offset[l] != lay.offset[(size_t) cand[l]]) members[(size_t) cand[l]].push_back((int32_t) l);
    for (size_t c = 0; c < n; ++c)
        for (uint64_t at = 0; !members[c].empty() && at < lay.layer_total_bytes((int64_t) c); at += kChunk)
            parts.push_back({(int32_t) c, at});

    if (!parts.empty()) {
        const uint64_t key = verdict_key(experts, lay, samples);
        std::vector<int32_t> kept = self;
        out.remembered = read_verdict(verdict_file, key, kept);
        for (size_t l = 0; out.remembered && l < n; ++l) out.remembered = (size_t) kept[l] == l || kept[l] == cand[l];
        if (out.remembered) {
            cand = kept;
        } else {
            uint64_t to_read = 0;
            for (size_t c = 0; c < n; ++c)
                if (!members[c].empty()) to_read += (members[c].size() + 1) * lay.layer_total_bytes((int64_t) c);
            log::info("basalt", "expert layers: comparing the ones that look alike byte for byte (%.1f GiB)",
                      (double) to_read / 1073741824.0);
            std::vector<std::atomic<bool>> differs(n);
            std::atomic<uint64_t> read{0};
            const bool ok = parallel(parts.size(), err, [&](size_t i, std::string& e) {
                const auto [c, at] = parts[i];
                const uint64_t bytes = std::min(kChunk, lay.layer_total_bytes(c) - at);
                thread_local std::vector<uint8_t> a, b;
                a.resize((size_t) kChunk);
                b.resize((size_t) kChunk);
                bool have = false;
                for (const int32_t l : members[(size_t) c]) {
                    if (differs[(size_t) l].load()) continue;
                    if (!have && !read_range_at(experts, lay.layer_offset(c) + at, a.data(), bytes, e)) return false;
                    if (!read_range_at(experts, lay.layer_offset(l) + at, b.data(), bytes, e)) return false;
                    read.fetch_add(have ? bytes : 2 * bytes);
                    have = true;
                    if (std::memcmp(a.data(), b.data(), (size_t) bytes) != 0) differs[(size_t) l].store(true);
                }
                return true;
            });
            if (!ok) return false;
            // shortcut: a layer that differs from its candidate stays its own, even when it equals another such layer
            for (size_t l = 0; l < n; ++l)
                if (differs[l].load()) cand[l] = (int32_t) l;
            out.read = read.load();
            write_verdict(verdict_file, key, cand);
        }
    }
    out.phys = cand;
    for (size_t l = 0; l < n; ++l)
        if ((size_t) cand[l] != l) {
            ++out.layers;
            out.saved += lay.layer_total_bytes((int64_t) l);
        }
    return true;
}

std::string alias_text(const std::vector<int32_t>& phys) {
    std::string s;
    for (size_t l = 0; l < phys.size(); ++l)
        if ((size_t) phys[l] != l) s += (s.empty() ? "" : ", ") + std::to_string(l) + "->" + std::to_string(phys[l]);
    return s;
}

std::vector<std::pair<int32_t, int32_t>> canonical_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                           const std::vector<int32_t>& phys, int64_t n_expert) {
    if (phys.empty()) return ranked;
    std::vector<double> share(phys.size() * (size_t) n_expert, 0.0);
    std::vector<std::pair<int32_t, int32_t>> out;
    auto at = [&](const std::pair<int32_t, int32_t>& p) { return (size_t) p.first * (size_t) n_expert + (size_t) p.second; };
    for (size_t r = 0; r < ranked.size(); ++r) {
        const std::pair<int32_t, int32_t> p{phys[(size_t) ranked[r].first], ranked[r].second};
        if (share[at(p)] == 0.0) out.push_back(p);
        share[at(p)] += 1.0 / (double) (r + 1);
    }
    std::stable_sort(out.begin(), out.end(), [&](const auto& a, const auto& b) { return share[at(a)] > share[at(b)]; });
    return out;
}

void share_heat_with_aliases(const std::vector<int32_t>& phys, std::vector<double>& heat) {
    if (phys.empty()) return;
    const size_t ne = heat.size() / phys.size();
    std::vector<int> layers(phys.size(), 0);
    for (const int32_t p : phys) ++layers[(size_t) p];
    for (size_t l = 0; l < phys.size(); ++l)
        for (size_t e = 0; layers[l] > 1 && e < ne; ++e) heat[l * ne + e] /= layers[l];
    copy_to_alias_rows(phys, heat);
}

}  // namespace basalt::core
