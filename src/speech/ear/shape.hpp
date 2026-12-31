// src/speech/ear/shape.hpp - the speech-to-text network's fixed sizes.
//
// The encoder: a subsampler that turns eight log-mel rows into one row of 768, then conformer layers, each half a gated MLP,
// attention over the whole clip with rotary positions, a convolution over nine rows and the other half MLP, all behind RMS
// norms. The decoder: transformer layers of 1024 with grouped causal attention, attention over the encoder's rows and a
// gated MLP; its output head is the embedding.
#pragma once

namespace basalt::speech::ear {

inline constexpr int kBands = 128, kChannels = 256;   // log-mel bands, the subsampler's channels
inline constexpr int kWidth = 768, kFfn = 2304, kLayers = 24, kReach = 9;
inline constexpr int kTextWidth = 1024, kTextFfn = 3072, kTextKvHeads = 4, kTextLayers = 4;
inline constexpr int kHeads = 8, kHeadDim = 128;      // of every attention; the encoder's heads are padded to it
inline constexpr int kVocab = 16384, kUnknownToken = 0, kEndToken = 3;
inline constexpr float kNormEps = 2.44140625e-10f;

/// The encoder's rows for `frames` log-mel rows: three halvings, each rounded up.
constexpr int encoder_rows(int frames) { return (frames + 7) / 8; }

}  // namespace basalt::speech::ear
