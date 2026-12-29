// src/speech/ear/network.hpp - the speech-to-text network on the card (shape.hpp): a clip's log-mel rows through the
// encoder, then the decoder a token at a time.
//
// The calls only launch work on the stream they are given. A clip is encode_mel(), encode_layers() for all kLayers in order,
// start_text(), then read_token() for each position from 0 on and pick_token() where the next one is wanted.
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
    /// The encoder's layers [first, end).
    void encode_layers(int first, int end, void* stream);
    /// Prepares the encoder's rows for the decoder.
    void start_text(void* stream);
    /// Reads `*token` as position `position` of the text. This and pick_token() take pinned host memory.
    void read_token(const int* token, int position, void* stream);
    /// `*token` = the likeliest token after the last one read, kUnknownToken when the card gives no numbers.
    void pick_token(int* token, void* stream);

    int rows() const { return rows_; }                       ///< the clip's encoder rows
    const float* stream_rows() const { return x_.get(); }    ///< [rows()][kWidth] after a layer; its input before the first
    const float* normed_rows() const { return y_.get(); }    ///< the same as the next step reads it
    const float* logits() const { return wide_.get(); }      ///< [kVocab] after pick_token()

private:
    struct Dense {
        const Matrix* w = nullptr;
        const float* bias = nullptr;   ///< added to the product, or null
    };
    struct FeedForward {
        const float* norm;
        Dense gu, down;
    };
    struct Attention {
        const float *norm, *q_norm, *k_norm;
        const Matrix *q, *kv;          ///< kv null: q's product has the keys and values too
        Dense o;
        uint16_t *k, *v;
    };
    struct EncoderLayer {
        FeedForward ff1, ff2;
        Attention att;
        const float *norm, *taps, *taps_bias;
        Dense expand, project;
    };
    struct DecoderLayer {
        Attention self, cross;
        FeedForward ff;
    };

    const Matrix& matrix(const std::string& name, int outputs, int inputs) const;
    const float* vector(const std::string& name, int values) const;
    Dense dense(const std::string& name, int outputs, int inputs) const;
    /// x += the product of `d` and `from`; y = x normed by `next`.
    void add(const Dense& d, const float* from, const float* next, int T, int width, void* stream);
    void feed_forward(const FeedForward& f, const float* next, int T, int width, int ffn, void* stream);

    const Weights& weights_;
    int max_frames_, max_rows_, positions_, rows_ = 0;
    std::vector<EncoderLayer> encoder_;
    std::vector<DecoderLayer> decoder_;
    const Matrix &embedding_, &bridge_;
    DeviceArray<uint16_t> cache_;        // every attention's keys and values; the encoder's layers share theirs
    DeviceArray<float> mel_, x_, y_;     // y_: the residual rows x_ as the next step reads them
    DeviceArray<float> wide_, narrow_;   // products on their way
    DeviceArray<float> still_;           // a rotation by nothing
};

}  // namespace basalt::speech::ear
