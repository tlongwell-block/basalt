// include/basalt/ngram/engram_hash.hpp - the Engram row lookup's n-gram hash (host only).
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::ngram {

/// Hash constants of the Engram row lookup.
struct EngramHashParams {
    int n_gram = 4;                       ///< longest n-gram
    int n_head = 8;                       ///< hash heads per n
    int pad_token_id = 2;
    std::vector<int32_t> token_map;       ///< token id -> compressed id (negative: dead)
    std::vector<uint64_t> mult;           ///< [engram layer][n_gram]
    std::vector<uint64_t> primes;         ///< [engram layer][n_cols]
    std::vector<uint64_t> offsets;        ///< [engram layer][n_cols]
    int n_cols() const { return (n_gram - 1) * n_head; }
};

/// Table row ids for engram layer slot `e` (host). tokens[n] sit at positions pos0..pos0+n-1; `prev` holds the
/// n_gram-1 tokens before tokens[0], oldest first (null when pos0 == 0). out is [n][n_cols].
void engram_hash(const EngramHashParams& p, int e, const int32_t* tokens, int n, int64_t pos0, const int32_t* prev,
                 int32_t* out);

}  // namespace basalt::ngram
