#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

constexpr int kEngramWidth = 3072;
constexpr int kEngramInput = 6144;
constexpr int kEngramRawBytes = kEngramInput / 32 * 34;
constexpr int kEngramProjection = 2 * kEngramWidth;
constexpr int kEngramScratch = kEngramWidth + 1;

// Expands raw [rows][24][272] of Q8_0 donor bytes into memory [rows][6144].
void engram_dequant(const uint8_t* raw, float* memory, int rows, void* stream);

// memory [rows][6144] is the concatenated donor rows, projection [6144][6144] the adapter's FP16 trunk key and value,
// and gate [3072] its FP32 trunk gate. keep [rows] is 0 or 1. projected is scratch of rows * kEngramScratch floats.
// Updates the third stream of streams [rows][3][3072] in place. A strength of 1 applies the stock gain.
void engram_apply(float* streams, const float* memory, const uint16_t* projection, const float* gate,
                  const float* keep, float* projected, int rows, float eps, float strength, void* stream);

}  // namespace basalt::models::mistral5
