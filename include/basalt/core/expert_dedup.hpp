// include/basalt/core/expert_dedup.hpp - expert layers whose bytes repeat an earlier layer's.
//
// A merged or grown model can carry the same experts in several layers.  Such a layer is an alias: its experts are read
// from the canonical (first) layer's places, so the VRAM and RAM tiers, the routing counts and the placement hold each
// distinct expert once.  Only the experts are shared: the layer keeps its own router, norms, attention K/V and
// recurrent state.
//
// The invariants every (layer, expert) table keeps while a layer is an alias (ExpertLayout::phys_layer maps it):
//   - its rows of the residency table are kNotResident, its rows of the usage counts 0, and it has no place in RAM;
//   - what places, evicts or refills experts therefore sees canonical layers only;
//   - what computes a layer translates the layer first and reads the canonical rows.
#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::kernels::cpu {
struct ExpertLayout;
}

namespace basalt::core {

struct ExpertDedup {
    std::vector<int32_t> phys;   ///< per layer: the first layer with the same experts (itself when it is that one)
    int64_t layers = 0;          ///< the layers that are aliases
    uint64_t saved = 0;          ///< their expert bytes
    uint64_t read = 0;           ///< bytes read to compare candidates in full
    bool remembered = false;     ///< the full comparison came from the verdict file
};

/// Finds the layers of the `experts` section whose blobs all equal an earlier layer's.  Layers of the same formats and
/// sizes are sampled; a layer whose samples match an earlier one's is then compared with it byte for byte, and only a
/// layer equal in full is an alias.  Two layers at one file offset are the same bytes and are not read.
///
/// `verdict_file` (empty: none) keeps the full comparison's result, so a later start only samples: it is used while the
/// pack's path, size, write time, layout and samples are those it was written for.
/// False with `err` when the file cannot be read; `out.phys` then maps every layer to itself.
bool find_duplicate_expert_layers(const FileRange& experts, const kernels::cpu::ExpertLayout& lay,
                                  const std::string& verdict_file, ExpertDedup& out, std::string& err);

/// "24->20, 25->21": the aliases of a map.
std::string alias_text(const std::vector<int32_t>& phys);

/// A ranked profile of every layer as one of the canonical layers.  A profile keeps an order and no counts, so a pair's
/// share of the routing is taken as 1 / its place (Zipf), and an expert's aliases add to it.  Without aliases the order
/// is unchanged.
std::vector<std::pair<int32_t, int32_t>> canonical_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                           const std::vector<int32_t>& phys, int64_t n_expert);

/// Per-(layer, expert) counts: each alias layer's row is added to its canonical row and cleared.
template <class T>
void fold_alias_rows(const std::vector<int32_t>& phys, std::vector<T>& rows) {
    if (phys.empty()) return;
    const size_t ne = rows.size() / phys.size();
    for (size_t l = 0; l < phys.size(); ++l) {
        if ((size_t) phys[l] == l) continue;
        for (size_t e = 0; e < ne; ++e) {
            rows[(size_t) phys[l] * ne + e] += rows[l * ne + e];
            rows[l * ne + e] = T{};
        }
    }
}

/// The way back, for a table kept per logical layer: every alias row takes its canonical row's value.
template <class T>
void copy_to_alias_rows(const std::vector<int32_t>& phys, std::vector<T>& rows) {
    if (phys.empty()) return;
    const size_t ne = rows.size() / phys.size();
    for (size_t l = 0; l < phys.size(); ++l)
        if ((size_t) phys[l] != l)
            std::copy_n(rows.begin() + (ptrdiff_t) ((size_t) phys[l] * ne), ne, rows.begin() + (ptrdiff_t) (l * ne));
}

/// The routed heat per logical layer: a canonical row's heat is the sum of its layers', so each gets an equal share.
void share_heat_with_aliases(const std::vector<int32_t>& phys, std::vector<double>& heat);

}  // namespace basalt::core
