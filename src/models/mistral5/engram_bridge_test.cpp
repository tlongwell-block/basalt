// src/models/mistral5/engram_bridge_test.cpp - the Engram bridge on small made-up tokenizers: the donor's tokens of a
// window, where a window stops, characters split between tokens, and the same rows wherever a call starts.
#include "models/mistral5/engram_bridge.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using basalt::models::mistral5::EngramBridge;
using basalt::ngram::EngramHashParams;

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

// `raw` spelled in the byte alphabet of BPE vocabularies, as UTF-8.
std::string spell(const std::string& raw) {
    std::string out;
    for (const char ch : raw) {
        const auto plain = [](int b) { return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174; };
        const int b = (uint8_t) ch;
        int cp = b;
        if (!plain(b)) {
            cp = 256;
            for (int k = 0; k < b; ++k) cp += !plain(k);
        }
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

// A tokenizer whose ids 0..255 are the bytes, then `more` (raw text, type).
struct Files {
    std::string vocab = "{", merges, types = "[";
    Files(const std::vector<std::pair<std::string, int>>& more, const std::string& merge_lines) : merges(merge_lines) {
        for (int id = 0; id < 256 + (int) more.size(); ++id) {
            const std::string raw = id < 256 ? std::string(1, (char) id) : more[(size_t) id - 256].first;
            const int type = id < 256 ? 1 : more[(size_t) id - 256].second;
            std::string key;
            for (const char c : type == 1 ? spell(raw) : raw) {
                if (c == '"' || c == '\\') key += '\\';
                key += c;
            }
            vocab += (id ? ",\"" : "\"") + key + "\":" + std::to_string(id);
            types += (id ? "," : "") + std::to_string(type);
        }
        vocab += "}";
        types += "]";
    }
    EngramBridge::TokenizerFiles view() const { return {vocab, merges, types}; }
};

constexpr int kThe = 256, kCat = 257, kEnd = 258;        // the model's: "the", " cat", a control token
constexpr int kTh = 256, kTheD = 257, kAa = 258, kAaaa = 259, kDead = 'z';   // the donor's

EngramHashParams constants() {
    EngramHashParams h;
    h.token_map.resize(260);
    for (int i = 0; i < 260; ++i) h.token_map[(size_t) i] = i;
    h.token_map[kDead] = -1;
    h.mult = {76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull};
    uint64_t at = 0;
    for (int c = 0; c < h.n_cols(); ++c) {
        h.primes.push_back(1009 + 2 * (uint64_t) c);
        h.offsets.push_back(at);
        at += h.primes.back();
    }
    return h;
}

// The rows the donor itself looks up at the last of its tokens `ids`.
std::vector<uint32_t> donor_rows(const std::vector<int32_t>& ids) {
    const EngramHashParams h = constants();
    std::vector<int32_t> all(ids.size() * (size_t) h.n_cols());
    basalt::ngram::engram_hash(h, 0, ids.data(), (int) ids.size(), 0, nullptr, all.data());
    return {all.end() - h.n_cols(), all.end()};
}

struct Rows {
    std::vector<uint32_t> ids;
    std::vector<float> keep;
    bool operator==(const Rows& o) const { return ids == o.ids && keep == o.keep; }
    std::vector<uint32_t> at(size_t i) const {
        const size_t cols = ids.size() / keep.size();
        return {ids.begin() + (std::ptrdiff_t) (i * cols), ids.begin() + (std::ptrdiff_t) ((i + 1) * cols)};
    }
};

// The rows of tokens[from..), the ones before it given as history.
Rows run(EngramBridge& b, const std::vector<int32_t>& tokens, size_t from = 0) {
    Rows r;
    const size_t n = tokens.size() - from;
    r.ids.resize(n * (size_t) b.n_cols());
    r.keep.resize(n, -1.f);
    std::string err;
    CHECK(b.rows(tokens.data(), from, tokens.data() + from, (int) n, r.ids.data(), r.keep.data(), err));
    return r;
}

}  // namespace

int main() {
    const Files model({{"the", 1}, {" cat", 1}, {"[END]", 3}}, "");
    const Files donor({{"th", 1}, {"the", 1}, {"aa", 1}, {"aaaa", 1}}, "t h\nth e\na a\naa aa");
    std::string err;
    EngramBridge b;
    CHECK(!b.rows(nullptr, 0, nullptr, 0, nullptr, nullptr, err));   // not loaded
    CHECK(b.load(model.view(), donor.view(), constants(), 8, err));
    const std::vector<uint32_t> none((size_t) b.n_cols(), EngramBridge::kNoRow);

    // one token of the model is several of the donor's, and several are one
    CHECK(run(b, {kCat}).at(0) == donor_rows({' ', 'c', 'a', 't'}));
    CHECK(run(b, {'t', 'h', 'e'}).at(1) == donor_rows({kTh}));
    CHECK(run(b, {'t', 'h', 'e'}).at(2) == donor_rows({kTheD}));
    CHECK(run(b, {kThe, kCat}).at(1) == donor_rows({kTheD, ' ', 'c', 'a', 't'}));

    // a window holds 8 tokens, or as many as it was loaded with
    const std::vector<int32_t> run_of_a(12, 'a');
    CHECK(run(b, run_of_a).at(6) == donor_rows({kAaaa, kAa, 'a'}));
    CHECK(run(b, run_of_a).at(7) == donor_rows({kAaaa, kAaaa}));
    CHECK(run(b, run_of_a).at(11) == donor_rows({kAaaa, kAaaa}));
    EngramBridge narrow;
    CHECK(narrow.load(model.view(), donor.view(), constants(), 2, err));
    CHECK(run(narrow, run_of_a).at(11) == donor_rows({kAa}));

    // a special token and an id outside the vocabulary have no rows, and no window reaches past them
    for (const int32_t stop : {(int32_t) kEnd, (int32_t) -1, (int32_t) 5000}) {
        const Rows r = run(b, {'t', stop, 'h', 'e'});
        CHECK((r.keep == std::vector<float>{1, 0, 1, 1}));
        CHECK(r.at(1) == none);
        CHECK(r.at(3) == donor_rows({'h', 'e'}));
    }
    // a donor token its map drops: no rows as the last token, padding from there back as an earlier one
    const Rows dead = run(b, {'x', kDead, 'y'});
    CHECK((dead.keep == std::vector<float>{1, 0, 1}));
    CHECK(dead.at(1) == none && dead.at(2) == donor_rows({'y'}));

    // a character split between tokens has rows from its last byte on; invalid ones never do
    const Rows split = run(b, {'a', 0xE2, 0x82, 0xAC, 'b'});
    CHECK((split.keep == std::vector<float>{1, 0, 0, 1, 1}));
    CHECK(split.at(3) == donor_rows({'a', 0xE2, 0x82, 0xAC}));
    CHECK(run(narrow, {'a', 0xE2, 0x82, 0xAC, 'b'}).at(4) == donor_rows({'b'}));   // the window starts inside it
    for (const std::vector<int32_t>& bad : std::vector<std::vector<int32_t>>{
             {0x80}, {0xC0, 0x80}, {0xE0, 0x80, 0x80}, {0xED, 0xA0, 0x80}, {0xF0, 0x80, 0x80, 0x80},
             {0xF4, 0x90, 0x80, 0x80}, {0xF5, 0x80, 0x80, 0x80}, {'a', 0x80}, {0xC3, 0xA9, 0xA9}})
        CHECK(run(b, bad).keep.back() == 0.f);
    CHECK(run(b, {0xC3, 0xA9}).keep.back() == 1.f && run(b, {0xF0, 0x9F, 0x98, 0x80}).keep.back() == 1.f);

    // wherever a call starts, and whatever other text was read between: the rows of the whole sequence read at once
    const std::vector<int32_t> seq = {kThe, kCat, 'a', 'a', 0xC3, 0xA9, kEnd, 't', 'h', 'e', 'a', 'a', 'a', kDead, ' ', kThe,
                                      0xE2, 0x82, 0xAC, kCat, '1', '2', '3', '4', '\n', 'b'};
    for (EngramBridge* e : {&b, &narrow}) {
        const Rows whole = run(*e, seq);
        for (size_t from = 0; from < seq.size(); ++from) {
            const Rows part = run(*e, seq, from);
            run(*e, {'q', kThe, 'q'});
            for (size_t i = 0; i < part.keep.size(); ++i)
                CHECK(part.keep[i] == whole.keep[from + i] && part.at(i) == whole.at(from + i));
        }
    }

    // constants load() refuses
    const auto refused = [&](auto change, int window = 8) {
        EngramHashParams h = constants();
        change(h);
        EngramBridge x;
        err.clear();
        return !x.load(model.view(), donor.view(), std::move(h), window, err) && !err.empty();
    };
    CHECK(refused([](EngramHashParams&) {}, 0));
    CHECK(refused([](EngramHashParams& h) { h.mult.push_back(1); }));
    CHECK(refused([](EngramHashParams& h) { h.primes[3] = 0; }));
    CHECK(refused([](EngramHashParams& h) { h.offsets[3] = 1ull << 31; }));
    CHECK(refused([](EngramHashParams& h) { h.token_map.resize(2); }));
    CHECK(!EngramBridge().load({"{", "", "[]"}, donor.view(), constants(), 8, err));

    if (failures == 0) std::printf("mistral5_engram_bridge_test: ok\n");
    return failures != 0;
}
