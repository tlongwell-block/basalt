// src/speech/base64.hpp - the bytes of the protocol's speech lines as text (RFC 4648, padded).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::speech {

constexpr std::string_view kBase64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Appends the text of `n` bytes.
inline void to_base64(const void* data, size_t n, std::string& out) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t) p[i] << 16 | (i + 1 < n ? (uint32_t) p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        out += kBase64[v >> 18];
        out += kBase64[v >> 12 & 63];
        out += i + 1 < n ? kBase64[v >> 6 & 63] : '=';
        out += i + 2 < n ? kBase64[v & 63] : '=';
    }
}

/// The bytes of `text`; false when it is not base64.
inline bool from_base64(std::string_view text, std::string& out) {
    static constexpr auto values = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (size_t i = 0; i < kBase64.size(); ++i) t[(uint8_t) kBase64[i]] = (int8_t) i;
        return t;
    }();
    out.clear();
    if (text.size() % 4 != 0) return false;
    const size_t pad = text.ends_with("==") ? 2 : text.ends_with("=") ? 1 : 0;
    out.reserve(text.size() / 4 * 3);
    uint32_t v = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const int d = i < text.size() - pad ? values[(uint8_t) text[i]] : 0;
        if (d < 0) return false;
        v = v << 6 | (uint32_t) d;
        if (i % 4 == 3) {
            out += (char) (v >> 16);
            out += (char) (v >> 8);
            out += (char) v;
        }
    }
    out.resize(out.size() - pad);
    return true;
}

}  // namespace basalt::speech
