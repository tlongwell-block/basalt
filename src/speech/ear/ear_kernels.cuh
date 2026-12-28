// src/speech/ear/ear_kernels.cuh - the device steps only the speech-to-text network has; the others are ../kernels.cuh.
//
// Rows are time steps, row-major, FP32.
#pragma once

#include <cstdint>

namespace basalt::speech {

/// The subsampler's first two convolutions, 3 x 3 with stride 2 and a zero border, over log-mel rows [frames][kBands]: one
/// channel to all of them, the bias, SiLU, then a depthwise one with its bias. `conv` and `depth` are [kChannels][9], times
/// first. out [(frames + 3) / 4][kBands / 4][kChannels].
void subsample_mel(const float* mel, int frames, const float* conv, const float* conv_bias, const float* depth, const float* depth_bias,
                   float* out, void* stream);
/// SiLU of x + `in_bias`, x [times][bands][kChannels], then the depthwise convolution with its bias.
/// out [(times + 1) / 2][bands / 2][kChannels].
void subsample_depth(const float* x, int times, int bands, const float* in_bias, const float* depth, const float* depth_bias, float* out,
                     void* stream);
/// x = silu(x + bias) in place.
void bias_silu(float* x, const float* bias, int T, int cols, void* stream);
/// h[t][c] = silu(g) * u, where g and u are the halves of gu[t] [2 width] plus those of `bias` (null: none).
void silu_gate(const float* gu, const float* bias, float* h, int T, int width, void* stream);
/// The middle of the encoder's convolution: g + g_bias [T][2 width] gated to a * sigmoid(b), a depthwise convolution over
/// kReach rows around each with `taps` [width][kReach] and a zero border, then SiLU of it plus `bias`. out [T][width].
void gated_reach(const float* g, const float* g_bias, const float* taps, const float* bias, float* out, int T, int width, void* stream);
/// *token = the index of the largest of n logits, the lowest of equal ones; n when none is a number. n a multiple of 256.
void best_token(const float* logits, int n, int* token, void* stream);

}  // namespace basalt::speech
