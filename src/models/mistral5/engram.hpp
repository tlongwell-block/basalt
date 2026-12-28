#pragma once

#include "basalt/core/model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

std::string& engram_directory();

// The model's sessions share one execution stream. Only the caller owns token history.
class Engram {
public:
    static uint64_t cache_data_bytes();
    static constexpr int window_capacity = 128;
    static constexpr int chunk_capacity = 16384;
    static constexpr int slice_rows = 1024;
    static constexpr int tile_rows = 4096;

    struct Anchor {
        const int32_t* history = nullptr;
        size_t n_history = 0;
        int32_t token = 0;
    };

    Engram();
    ~Engram();
    bool load(const std::string& dir, const core::ModelFile& file, std::string& err);

    // Decode windows (solo and batch): issue SSD reads early and hide them behind embed + block 0 + block 1
    // through mapped host staging and a graph-capturable wait before mixer 1.
    bool begin_window(std::string& err);
    bool append(const std::vector<int32_t>& history, const int32_t* tokens, int first, int n, std::string& err);
    bool issue_window(int n, std::string& err);
    void apply_window(float* streams, int n, float eps, void* stream);
    bool finish_window(std::string& err);
    void cancel_window();
    bool check_window(std::string& err) const;

    // Advisory cache warm-up for MTP draft anchors while the drafter runs on the GPU.
    void prefetch_anchors(const Anchor* anchors, int n);

    // Streaming prefill across a prompt request: a background worker hashes and queues tile_rows-wide
    // tiles into an 8-slot pinned ring from prefill_chunk entry (overlapping prompt setup, blocks 0..1,
    // earlier tiles' GPU apply, and cross-pass blocks 3..71).
    void start_prompt(const std::vector<int32_t>& history, const int32_t* tokens, int n_tokens);
    void set_prefill_chunk(int64_t pos, int n);
    bool apply_prefill(float* streams, int n, float eps, void* stream, std::string& err);
    void end_prompt();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace basalt::models::mistral5
