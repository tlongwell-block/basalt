// src/speech/mouth/network.hpp - the text-to-speech networks on the card: a phrase's tokens to rows, rows to a frame's 16
// codes, the codes to sound.
//
// The calls only launch work on the stream they are given, and all but read() can be captured in a graph.
#pragma once

#include <cstdint>
#include <vector>

#include "../stream.hpp"
#include "codec.hpp"
#include "stack.hpp"

namespace basalt::speech::mouth {

class Network {
public:
    static constexpr int kTextRows = 256;         ///< the most tokens a phrase has
    static constexpr int kContext = 2048;         ///< the backbone's positions
    static constexpr int kEnd = Codec::kCodes;    ///< a frame's first code when the phrase is over instead

    /// Reserves everything a phrase needs. `weights` must outlive it.
    explicit Network(const Weights& weights);

    int width() const { return talk_.width(); }

    /// A phrase through the text encoder; rows [ids.size()][width]. The work must be done before the next call.
    void read(const std::vector<int32_t>& ids, float* rows, void* stream);
    /// A frame's codes as the backbone's next row; null: the row that stands between two phrases.
    void embed(const int* codes, float* row, void* stream);
    /// T rows, which it overwrites, through the backbone from `pos` on; out [T][width].
    void talk(float* rows, float* out, int T, Position pos, void* stream) { talk_.run(rows, out, T, pos, stream); }

    /// The logits [kEnd + 1] of a frame's first code, from the backbone's last output.
    const float* first(const float* hidden, void* stream);
    /// The logits [kCodes] of code i + 1 from code i, for i from 0 on; `hidden` as above.
    const float* next(const float* hidden, const int* codes, int i, void* stream);

    Codec codec;

private:
    Stack text_, talk_, depth_;
    const Matrix &text_table_, &text_out_, &audio_table_, &head_, &depth_in_, &depth_heads_;
    int entries_;                     // the rows a codebook has in audio_table_
    PinnedArray<float> text_in_;
    DeviceArray<float> in_, out_;     // the text encoder's and the depth decoder's rows
    DeviceArray<float> near_, logits_;
    DeviceArray<int> zeros_;
};

}  // namespace basalt::speech::mouth
