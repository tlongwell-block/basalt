// src/speech/ear/network.hpp - the speech-to-text network on the card (shape.hpp): a clip's log-mel rows through the
// encoder, then the decoder a token at a time.
//
// The calls only launch work on the stream they are given. A clip is encode_mel(), encode_layers() for all kLayers in order,
// then read_token() for each position from 0 on and pick_token() where the next one is wanted.
#pragma once

#include <string>
#include <vector>

#include "../kernels.cuh"
#include "../weights.hpp"
#include "shape.hpp"

namespace basalt::speech::ear {

class Network {
public:
    /// Reserves what a clip of `frames` log-mel rows and a text of `positions` tokens need. `weights` must outlive it.
    Network(const Weights& weights, int frames, int positions);

    /// The subsampler over `mel` [frames][kBands], pinned host memory that stays as it is until the work is done.
    void encode_mel(const float* mel, int frames, void* stream);
    /// The encoder's layers [first, end). After the last one the decoder can start.
    void encode_layers(int first, int end, void* stream);
    /// Reads `*token` as position `position` of the text. This and pick_token() take pinned host memory.
    void read_token(const int* token, int position, void* stream);
    /// `*token` = the likeliest token after the last one read, kUnknownToken when the card gives no numbers.
    void pick_token(int* token, void* stream);

    int rows() const { return rows_; }                       ///< the clip's encoder rows
    const float* stream_rows() const { return x_.get(); }    ///< [rows()][kWidth] after a layer but the last; its input before the first
    const float* normed_rows() const { return y_.get(); }    ///< the same as the next step reads it; after the last layer too
    const float* logits() const { return wide_.get(); }      ///< [kVocab] after pick_token()

private:
    struct Dense {
        const Matrix* w;
        const float* bias;   ///< added to the product, or null
    };
    struct FeedForward {
        const float* norm;
        Dense gu, down;
    };
    struct Attention {
        const float *norm, *q_norm, *k_norm;
        const Matrix* q;     ///< the queries; in self-attention the keys and values after them
        Dense o;
    };
    struct EncoderLayer {
        FeedForward ff1, ff2;
        Attention att;
        const float* norm;
        Dense expand;
        const float *taps, *taps_bias;
        Dense project;
    };
    struct Cache {
        DeviceArray<uint16_t> k, v;
    };
    struct DecoderLayer {
        Attention self, cross;
        const Matrix* cross_kv;
        FeedForward ff;
        Cache said, heard;   ///< of the text so far, and of the encoder's rows
    };

    const Matrix& matrix(const std::string& name, int outputs, int inputs) const;
    const float* vector(const std::string& name, int values) const;
    // A step reads y_, adds its result to x_, and leaves x_ normed by `next` in y_.
    void add(const Dense& d, const float* from, const float* next, int T, void* stream);
    void feed_forward(const FeedForward& f, const float* next, int T, void* stream);
    void self_attention(const Attention& a, const Cache& cache, const float* rope, const HeadShape& shape, int position,
                        const float* next, int T, void* stream);

    const Weights& weights_;
    int max_rows_, positions_, rows_ = 0;
    std::vector<EncoderLayer> encoder_;
    std::vector<DecoderLayer> decoder_;
    Cache clip_;                         // the encoder's layers use it in turn
    DeviceArray<float> mel_, x_, y_;
    DeviceArray<float> wide_, narrow_;   // products on their way
    DeviceArray<float> still_;           // a rotation by nothing
};

}  // namespace basalt::speech::ear
