// tests/speech/reference_files.hpp - the raw files the reference scripts write, and how far apart two results are.
#pragma once

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::speech {

template <class T>
std::vector<T> read_raw(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<T> v(bytes.size() / sizeof(T));
    std::memcpy(v.data(), bytes.data(), v.size() * sizeof(T));
    return v;
}

/// |got - want| / |want|; infinite when the sizes differ.
inline double relative_error(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return INFINITY;
    double off = 0, all = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        off += ((double) got[i] - want[i]) * ((double) got[i] - want[i]);
        all += (double) want[i] * want[i];
    }
    return std::sqrt(off / all);
}

}  // namespace basalt::speech
