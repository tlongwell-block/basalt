// tests/speech/ear_text_test.cpp - what stands around the speech-to-text network: the log-mel rows, the cutting of long
// recordings, the prompt and the tokens as text. The expected figures come from the model's reference implementation.
// CPU only.
#include "../base64.hpp"
#include "clip.hpp"
#include "log_mel.hpp"
#include "transcript.hpp"

#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace basalt::speech;

int failures = 0;
void check(bool ok, const char* what, const std::string& got = "") {
    std::printf("ear_text %-62s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok && !got.empty()) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

struct At {
    int row, band;
    float want;
};
void check_rows(const std::vector<float>& rows, const std::vector<At>& want, float tolerance, const char* what) {
    float worst = 0;
    for (const At& a : want) worst = std::max(worst, std::fabs(rows[(size_t) a.row * LogMel::kBands + a.band] - a.want));
    check(worst < tolerance, what, std::to_string(worst));
}

void noise() {
    auto near = [](const std::vector<float>& x, const float (&want)[9]) {
        const size_t n = x.size(), at[9] = {0, 1, 2, n - 18, n - 17, n - 16, n - 3, n - 2, n - 1};
        for (int i = 0; i < 9; ++i)
            if (std::fabs(x[at[i]] - want[i]) > 1e-5f) return false;
        return true;
    };
    std::vector<float> x;
    seeded_normal(16000, 16000, x);
    check(near(x, {0.6630229f, 1.336663f, -1.313852f, 0.2371106f, -0.2864738f, -0.4448027f, -0.8373846f, 1.612522f, -0.2091819f}),
          "the noise under a clip is torch.randn's");
    seeded_normal(16007, 16007, x);
    check(near(x, {-0.2193056f, 0.1879367f, -1.643833f, 2.327964f, 0.9627174f, 0.3524255f, 1.390261f, 0.9244007f, -1.986101f}),
          "and at a length that is no multiple of sixteen");
}

void rows() {
    const LogMel mel;
    std::vector<float> pcm(20007), out;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const double t = (double) i / LogMel::kRate;
        pcm[i] = (float) (0.3 * std::sin(2 * std::numbers::pi * (200 * t + 900 * t * t)));
    }
    mel.run(pcm.data(), pcm.size(), out);
    check(out.size() == 125u * LogMel::kBands, "a row for each whole hop");
    check_rows(out, {{0, 0, 8.161880f}, {0, 127, 9.385309f}, {1, 5, 4.952231f}, {40, 20, -0.173610f}, {62, 64, -0.340872f},
                     {90, 90, -0.172369f}, {124, 3, 3.119843f}, {124, 127, 5.714225f}}, 2e-4f, "the rows of a rising tone");
    mel.run(std::vector<float>(16000).data(), 16000, out);
    // only the faint noise is left, a few thousandths around the logarithm's guard: fp32 leaves three digits of it
    check_rows(out, {{50, 64, 1.557222f}, {99, 127, -0.198703f}}, 2e-3f, "the rows of digital silence");
}

void clips() {
    std::vector<float> pcm(80 * 16000);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = (i / 1600 % 37 == 11 ? 0.01f : 0.2f) * std::sin((float) i * 0.05f);
    const std::vector<ClipRange> cut = split_recording(pcm.data(), pcm.size());
    check(cut.size() == 3 && cut[0].begin == 0 && cut[0].end == 491200 && cut[1].begin == 491200 && cut[1].end == 1024000 &&
              cut[2].begin == 1024000 && cut[2].end == pcm.size(), "a long recording is cut where it is quiet");
    const std::vector<ClipRange> whole = split_recording(pcm.data(), kLongestClip);
    check(whole.size() == 1 && whole[0].end == kLongestClip, "a recording of the longest clip stays whole");
    check(split_recording(nullptr, 0).empty(), "an empty recording has no clips");
    check(token_limit(0) == 25 && token_limit(16000) == 50 && token_limit(kLongestClip) == 900, "the token limit grows with the clip");
}

// A vocabulary with the marks (0..5), every byte's fallback token from 6 on, then a few words.
bool load(basalt::program::Tokenizer& t, const char* last_mark, std::string& err) {
    const char* marks[] = {"<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|verbatim|>", last_mark};
    std::string vocab = "{", types = "[";
    int id = 0;
    auto add = [&](const std::string& token, int type) {
        vocab += (id ? ",\"" : "\"") + token + "\":" + std::to_string(id);
        types += (id ? "," : "") + std::to_string(type);
        ++id;
    };
    for (const char* m : marks) add(m, 3);
    for (int b = 0; b < 256; ++b) {
        char s[8];
        std::snprintf(s, sizeof s, "<0x%02X>", b);
        add(s, 6);
    }
    for (const char* w : {"\\u0120", "\\u0120Hello", ",", "\\u0120world", "."}) add(w, 1);   // U+0120 spells a space
    return load_transcript_vocabulary(t, vocab + "}", types + "]", err);
}

void text() {
    basalt::program::Tokenizer t, other;
    std::string err;
    check(load(t, "<|unklang|>", err) && load(other, "<|en|>", err), "the vocabulary loads", err);
    constexpr int kByte = 6, kSpace = kByte + 256, kHello = kSpace + 1, kComma = kSpace + 2, kWorld = kSpace + 3, kStop = kSpace + 4;
    check(transcript_prompt(t) == std::vector<int32_t>{kSpace, 3, 1, 2, 4, 5}, "the prompt is a space and its marks");
    try {
        (void) transcript_prompt(other);
        check(false, "a vocabulary without one of them is refused");
    } catch (const std::runtime_error&) {
    }

    check(transcript_text(t, {kHello, kComma, kWorld, kStop, 0}) == "Hello, world.", "tokens become text without marks and outer spaces");
    check(transcript_text(t, {0}).empty() && transcript_text(t, {kSpace}).empty(), "nothing said is empty text");
    check(transcript_text(t, {kByte + 0xc3, kByte + 0xa9}) == "\xc3\xa9", "byte tokens join into a character");
    check(transcript_text(t, {kHello, kByte + 0xe3, kByte + 0x81}) == "Hello\xef\xbf\xbd\xef\xbf\xbd", "bytes that are no character are marked");
    check(transcript_text(t, {kByte + 0xed, kByte + 0xa0, kByte + 0x80}) == "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd", "so is half a surrogate pair");

    std::string s;
    append_transcript(s, "One.");
    append_transcript(s, "");
    append_transcript(s, "Two.");
    check(s == "One. Two.", "clips join with a space", s);
    s = "\xe6\x98\x9f\xe3\x80\x82";
    append_transcript(s, "\xe7\xa3\x81");
    check(s == "\xe6\x98\x9f\xe3\x80\x82\xe7\xa3\x81", "but not in Chinese or Japanese", s);
    for (const auto& [from, to] : {std::pair<std::string, std::string>{"I was.", "I was"}, {"I was...", "I was..."}, {"I was?", "I was?"},
                                   {"\xe6\x98\x9f\xe3\x80\x82", "\xe6\x98\x9f"}, {"", ""}}) {
        s = from;
        drop_final_stop(s);
        check(s == to, "a cut-off recording loses only a full stop", s);
    }
}

void base64() {
    for (const auto& [bytes, text] : {std::pair<std::string, std::string>{"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"},
                                      {"foob", "Zm9vYg=="}, {std::string("\0\xff\xfe", 3), "AP/+"}}) {
        std::string there, back;
        to_base64(bytes.data(), bytes.size(), there);
        check(there == text, "bytes become base64", there);
        check(from_base64(text, back) && back == bytes, "and base64 bytes", back);
    }
    std::string out;
    for (const char* text : {"Zg=", "Z", "====", "Z===", "Zg==Zg==", "Zm 9", "Zm9-"}) check(!from_base64(text, out), "what is not base64 is refused", text);
}

}  // namespace

int main() {
    noise();
    rows();
    clips();
    text();
    base64();
    return failures;
}
