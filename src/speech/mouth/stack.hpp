// src/speech/mouth/stack.hpp - the transformer the four parts of the text-to-speech model share.
//
// A layer is norm, attention, residual, norm, gated feed-forward, residual; a layer with `post1` and `post2` also norms
// what it adds. The pack holds each layer's queries, keys and values as one matrix, its gate and up projections as
// another, so a layer is nine launches, and one more before each Q8_0 matrix. All of them can be captured in a graph.
#pragma once

#include <string>
#include <vector>

#include "../kernels.cuh"
#include "../weights.hpp"

namespace basalt::speech {

struct StackPlan {
    int rows = 1;        ///< the most rows one call takes
    int cells = 0;       ///< the positions its keys and values are kept for
    int window = 0;      ///< the positions a row sees up to its own; 0: every row sees every row of its call
    float eps = 1e-5f;
    bool gelu = false;   ///< the feed-forward gate's function; else SiLU
};

class Stack {
public:
    /// The tensors `<name>.<layer>.*`, `<name>.norm` and `<name>.rope` of `weights`, which must outlive the stack.
    Stack(const Weights& weights, const std::string& name, const StackPlan& plan);

    int width() const { return width_; }
    /// Runs T rows x [T][width], which it overwrites, from `pos` on; out [T][width] is the last layer's output, normed.
    void run(float* x, float* out, int T, Position pos, void* stream);

private:
    struct Layer {
        const Matrix *qkv, *o, *gu, *down;
        const float *norm1, *post1, *norm2, *post2, *q_norm, *k_norm, *rope;
        uint16_t *k, *v;
    };
    StackPlan plan_;
    HeadShape shape_;
    int width_ = 0, ffn_ = 0;
    std::vector<Layer> layers_;
    const float* norm_ = nullptr;
    DeviceArray<uint16_t> cache_;
    DeviceArray<float> heads_, mixed_, gated_, hidden_;
    DeviceArray<uint8_t> scratch_;   // the Q8_0 products'; null without any
};

}  // namespace basalt::speech
