#include "models/mistral5/engram.hpp"
#include "models/mistral5/engram_bridge.hpp"
#include "models/mistral5/kernels/engram.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace {
namespace bk = basalt::kernels;

constexpr int heads = 24, bytes = 272, row_bytes = heads * bytes;
constexpr uint64_t table_rows = 768022850, header = 192;
constexpr size_t projection_bytes = size_t(kEngramProjection) * kEngramInput * 2;
constexpr size_t gate_bytes = kEngramWidth * sizeof(float);
constexpr int kTileSlots = 4;
constexpr uint32_t kMaxInflight = 512;
constexpr uint64_t kCacheRows = 4194304;
constexpr double kKeepaliveMs = 40.0;
constexpr double kKeepaliveWindowS = 60.0;

static_assert(Engram::window_capacity == kBatchCap, "window_capacity must match kBatchCap");
static_assert(row_bytes % 16 == 0, "Engram row_bytes must be 16-byte aligned for mapped copies");
static_assert(Engram::slice_rows >= Engram::window_capacity && Engram::slice_rows % 8 == 0,
              "slice_rows must cover a decode window and align with the projection tile");
static_assert(Engram::tile_rows % Engram::slice_rows == 0 && Engram::chunk_capacity % Engram::tile_rows == 0,
              "tile_rows must align with slice_rows and chunk_capacity");
static_assert((kTileSlots & (kTileSlots - 1)) == 0, "kTileSlots must be a power of two");

bool read_tail(const std::string& name, size_t size, void* out, size_t n, std::string& err) {
    std::ifstream in(name, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != std::streamoff(size) || !in.seekg(size - n) || !in.read(static_cast<char*>(out), n)) {
        err = "missing, truncated or unexpected size: " + name;
        return false;
    }
    return true;
}

bool metadata(const std::string& dir, ngram::EngramHashParams& h, std::string& err) {
    std::vector<uint8_t> buf;
    core::Json meta;
    if (!core::read_range(core::FileRange{dir + "ds41_engram_meta.json", 0, 0}, buf, err) ||
        !core::parse_json(reinterpret_cast<const char*>(buf.data()), buf.size(), meta, err)) return false;
    const auto array = [&](const char* key, size_t n, std::vector<uint64_t>& dst) {
        const auto* a = meta.get(key);
        if (!a || a->items.size() < n) return false;
        for (size_t i = 0; i < n; ++i) {
            const auto& x = a->items[i];
            if (x.type != core::Json::Type::Int || x.neg) return false;
            dst.push_back(x.u64());
        }
        return true;
    };
    err = "invalid DeepSeek layer-one hash parameters";
    if (!array("layer_multipliers_u64", 4, h.mult) || !array("head_vocab_sizes", heads, h.primes) ||
        !array("head_offsets", heads, h.offsets)) return false;
    uint64_t next = 0;
    for (int i = 0; i < heads; ++i) {
        if (h.offsets[i] != next || h.primes[i] < 2 || h.primes[i] > table_rows - next) return false;
        next += h.primes[i];
    }
    if (next != 384006168) return false;
    std::vector<int64_t> ids(129280);
    const size_t size = ids.size() * sizeof(int64_t);
    if (!read_tail(dir + "ds41_token_map.bin", size, ids.data(), size, err)) return false;
    for (auto id : ids) {
        if (id < -1 || id >= int64_t(ids.size())) return false;
        h.token_map.push_back(int32_t(id));
    }
    err.clear();
    return true;
}

bool checked(cudaError_t result, std::string& err) {
    if (result == cudaSuccess) return true;
    err = cudaGetErrorString(result);
    return false;
}

void publish_flag(uint32_t* flag, uint32_t value) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    platform::store_fence();
    *reinterpret_cast<volatile uint32_t*>(flag) = value;
}

void permute_rows(uint32_t* row_ids, int n, bool shuffle, const std::vector<uint64_t>& offsets,
                  const std::vector<uint64_t>& primes) {
    if (!shuffle) return;
    for (int i = 0; i < n * heads; ++i) {
        auto& id = row_ids[i];
        if (id == EngramBridge::kNoRow) continue;
        const auto base = offsets[size_t(i % heads)], size = primes[size_t(i % heads)];
        id = uint32_t(base + (uint64_t(id - base) * 1000003 + 7919) % size);
    }
}
}  // namespace

std::string& engram_directory() {
    static std::string dir;
    return dir;
}

struct Engram::State {
    EngramBridge bridge;
    ngram::PleReader reader;
    std::vector<uint32_t> ids = std::vector<uint32_t>(size_t(window_capacity) * heads);
    std::vector<uint32_t> anchor_ids = std::vector<uint32_t>(size_t(window_capacity) * heads);
    std::vector<uint8_t> anchor_buf = std::vector<uint8_t>(size_t(window_capacity) * row_bytes);
    std::vector<uint64_t> offsets, primes;
    bool shuffle = false;
    float strength = 1;
    int device = -1;

    // Device buffers (one contiguous allocation, sized to slice_rows).
    uint16_t* weights = nullptr;
    float *gate = nullptr, *keep = nullptr, *memory = nullptr, *scratch = nullptr;
    uint8_t* raw = nullptr;

    // Decode window mapped pinned host buffer (one cudaHostAllocMapped block).
    uint8_t* win_host = nullptr;
    uint8_t* win_raw_d = nullptr;
    float* win_keep_h = nullptr;
    float* win_keep_d = nullptr;
    uint32_t* win_ready_h = nullptr;
    uint32_t* win_ready_d = nullptr;
    cudaEvent_t win_copied = nullptr;

    // Advisory anchor prefetch ticket (warms PleReader's LRU cache during MTP drafting).
    ngram::PleReader::Ticket prefetch_ticket{};

    // Persistent single-thread collector for async decode window reads.
    struct Collector {
        std::mutex mu;
        std::condition_variable cv_go;
        std::condition_variable cv_done;
        bool stop = false;
        bool busy = false;
        ngram::PleReader::Ticket ticket{};
        ngram::PleReader::Ticket drain_ticket{};
        int rows = 0;
        bool ok = true;
        std::string err;
        std::thread thr;

        void start(ngram::PleReader* rd, float* keep_h, uint32_t* ready_h) {
            thr = std::thread([this, rd, keep_h, ready_h] {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv_go.wait(lk, [&] { return stop || busy; });
                    if (stop && !busy) return;
                    const auto tk = ticket;
                    const auto ptk = drain_ticket;
                    const int n = rows;
                    lk.unlock();
                    std::string e;
                    const bool res = rd->collect(tk, e, /*spin=*/true);
                    if (!res) std::fill_n(keep_h, n, 0.f);
                    // Always raise the mapped flag so the in-flight CUDA graph never hangs;
                    // finish_window sees ok == false and discards the window.
                    publish_flag(ready_h, 1u);
                    if (ptk.id) {
                        std::string pe;
                        (void) rd->collect(ptk, pe, /*spin=*/false);
                    }
                    lk.lock();
                    ok = res;
                    err = std::move(e);
                    ticket = {};
                    drain_ticket = {};
                    busy = false;
                    cv_done.notify_one();
                }
            });
        }

        void submit(ngram::PleReader::Ticket tk, ngram::PleReader::Ticket ptk, int n) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ticket = tk;
                drain_ticket = ptk;
                rows = n;
                ok = true;
                err.clear();
                busy = true;
            }
            cv_go.notify_one();
        }

        bool join(std::string& out_err) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return !busy; });
            if (!ok) {
                if (out_err.empty()) out_err = err;
                ok = true;
                err.clear();
                return false;
            }
            return true;
        }

        void shutdown() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_one();
            if (thr.joinable()) thr.join();
        }
    } collector;

    // Background prefill tile streamer: hashes and issues tile_rows-wide tiles across the prompt into an
    // 8-slot pinned ring, overlapping prompt setup, blocks 0..1, GPU apply of earlier tiles, and later passes.
    struct PrefillStream {
        enum class TileState { Free, Issued };
        struct Tile {
            TileState state = TileState::Free;
            int begin = 0, end = 0;
            bool ok = true;
            std::string err;
            ngram::PleReader::Ticket ticket{};
            uint8_t* host = nullptr;
            cudaEvent_t copied = nullptr;
            float* mask() const { return reinterpret_cast<float*>(host + size_t(tile_rows) * row_bytes); }
        };

        Tile tiles[kTileSlots];
        std::vector<uint32_t> tile_ids = std::vector<uint32_t>(size_t(tile_rows) * heads);
        std::vector<int32_t> prefix;
        const int32_t* tokens = nullptr;
        int total = 0;
        int total_tiles = 0;
        int next_tile = 0;
        int64_t prompt_start = 0, chunk_offset = 0;
        int chunk_rows = 0;

        std::mutex mu;
        std::condition_variable cv_worker;
        std::condition_variable cv_consumer;
        std::condition_variable cv_idle;
        bool stop = false;
        bool active = false;
        bool cancel = false;
        bool worker_busy = false;
        std::thread thr;

        void start(State* st) {
            thr = std::thread([this, st] {
                if (st->device >= 0) (void) cudaSetDevice(st->device);
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv_worker.wait(lk, [&] {
                        if (stop) return true;
                        return active && !cancel && next_tile < total_tiles &&
                               tiles[next_tile & (kTileSlots - 1)].state == TileState::Free;
                    });
                    if (stop) return;
                    const int k = next_tile;
                    const int slot = k & (kTileSlots - 1);
                    const int begin = k * tile_rows;
                    const int end = std::min(begin + tile_rows, total);
                    const int n = end - begin;
                    const int32_t* toks = tokens;
                    worker_busy = true;
                    lk.unlock();

                    Tile& t = tiles[slot];
                    std::string e;
                    bool ok = checked(cudaEventSynchronize(t.copied), e);
                    ngram::PleReader::Ticket tk{};
                    if (ok) {
                        const int w = st->bridge.window();
                        const int32_t* hist_ptr = prefix.data();
                        size_t hist_len = prefix.size();
                        if (begin >= w) {
                            hist_ptr = toks + (begin - w);
                            hist_len = size_t(w);
                        }
                        ok = st->bridge.rows(hist_ptr, hist_len, toks + begin, n, tile_ids.data(), t.mask(), e);
                        if (ok) {
                            permute_rows(tile_ids.data(), n, st->shuffle, st->offsets, st->primes);
                            tk = st->reader.issue(tile_ids.data(), size_t(n) * heads, t.host);
                        }
                    }

                    lk.lock();
                    if (cancel || stop) {
                        lk.unlock();
                        if (tk.id) {
                            std::string ignored;
                            (void) st->reader.collect(tk, ignored, /*spin=*/false);
                        }
                        lk.lock();
                    } else {
                        t.begin = begin;
                        t.end = end;
                        t.ok = ok;
                        t.err = std::move(e);
                        t.ticket = tk;
                        t.state = TileState::Issued;
                        next_tile = ok ? next_tile + 1 : total_tiles;
                        cv_consumer.notify_one();
                    }
                    worker_busy = false;
                    if (cancel || stop) cv_idle.notify_all();
                }
            });
        }

        void begin_prompt(const std::vector<int32_t>& history, const int32_t* toks, int n_tokens, int window) {
            std::lock_guard<std::mutex> lk(mu);
            const size_t keep_n = std::min(history.size(), size_t(window));
            prefix.assign(history.end() - ptrdiff_t(keep_n), history.end());
            prompt_start = int64_t(history.size());
            tokens = toks;
            total = n_tokens;
            total_tiles = (n_tokens + tile_rows - 1) / tile_rows;
            next_tile = 0;
            chunk_offset = 0;
            chunk_rows = 0;
            cancel = false;
            active = true;
            cv_worker.notify_one();
        }

        void finish_prompt(ngram::PleReader& rd) {
            ngram::PleReader::Ticket to_drain[kTileSlots];
            int nd = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (!active) return;
                cancel = true;
                cv_worker.notify_one();
                cv_consumer.notify_one();
                cv_idle.wait(lk, [&] { return !worker_busy; });
                for (int i = 0; i < kTileSlots; ++i) {
                    if (tiles[i].ticket.id) {
                        to_drain[nd++] = tiles[i].ticket;
                        tiles[i].ticket = {};
                    }
                    tiles[i].state = TileState::Free;
                    tiles[i].begin = tiles[i].end = 0;
                    tiles[i].ok = true;
                    tiles[i].err.clear();
                }
                active = false;
                cancel = false;
                tokens = nullptr;
                total = 0;
                total_tiles = 0;
                next_tile = 0;
                chunk_offset = 0;
                chunk_rows = 0;
            }
            for (int i = 0; i < nd; ++i) {
                std::string ignored;
                (void) rd.collect(to_drain[i], ignored, /*spin=*/false);
            }
        }

        void shutdown(ngram::PleReader& rd) {
            finish_prompt(rd);
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_worker.notify_one();
            cv_consumer.notify_one();
            if (thr.joinable()) thr.join();
        }
    } prefill;

    void drain_ticket(ngram::PleReader::Ticket& tk) {
        if (!tk.id) return;
        std::string ignored;
        (void) reader.collect(tk, ignored, /*spin=*/false);
        tk = {};
    }

    ~State() {
        prefill.shutdown(reader);
        collector.shutdown();
        drain_ticket(prefetch_ticket);
        if (win_copied) {
            cudaEventSynchronize(win_copied);
            cudaEventDestroy(win_copied);
        }
        for (int i = 0; i < kTileSlots; ++i) {
            if (prefill.tiles[i].copied) {
                cudaEventSynchronize(prefill.tiles[i].copied);
                cudaEventDestroy(prefill.tiles[i].copied);
            }
        }
        if (win_host) cudaFreeHost(win_host);
        for (int i = 0; i < kTileSlots; ++i)
            if (prefill.tiles[i].host) cudaFreeHost(prefill.tiles[i].host);
        if (weights) cudaFree(weights);
        if (reader.is_open()) {
            const auto& s = reader.stats();
            log::info("engram", "%llu requests, %llu hits, %llu reads, %.1f ms wait",
                      (unsigned long long) s.requests, (unsigned long long) s.cache_hits,
                      (unsigned long long) s.reads, s.wait_us / 1000);
        }
    }
};

uint64_t Engram::cache_data_bytes() { return kCacheRows * bytes; }

Engram::Engram() : state_(std::make_unique<State>()) {}
Engram::~Engram() = default;

bool Engram::load(const std::string& path, const core::ModelFile& file, std::string& err) {
    State& s = *state_;
    const std::string dir = path + "/";
    ngram::EngramHashParams h;
    if (!metadata(dir, h, err)) return false;
    s.offsets = h.offsets;
    s.primes = h.primes;
    std::vector<uint8_t> parts[6];
    std::string_view data[6];
    const char* names[] = {"vocab.json", "merges.txt", "token_type.json"};
    for (int i = 0; i < 6; ++i) {
        const std::string key = std::string("tokenizer/") + names[i % 3];
        auto range = i < 3 ? file.range(key) : core::FileRange{dir + "donor/" + key, 0, 0};
        if (!core::read_range(range, parts[i], err)) return false;
        data[i] = {reinterpret_cast<const char*>(parts[i].data()), parts[i].size()};
    }
    constexpr int window = 8;
    static_assert(window <= tile_rows);
    if (!s.bridge.load({data[0], data[1], data[2]}, {data[3], data[4], data[5]}, std::move(h), window, err)) return false;
    std::ifstream mode(dir + "control.txt");
    std::string control;
    if (mode) {
        mode >> control;
        if (control == "shuffled") s.shuffle = true;
        else if (control == "zero") s.strength = 0;
        else { err = "control.txt must contain shuffled or zero"; return false; }
    }
    const auto donor = dir + "donor.gguf";
    try {
        GgufFile gguf(donor);
        const auto* t = gguf.find("per_layer_token_embd.weight");
        if (!t || t->type != 8 || t->shape != std::vector<uint64_t>{256, table_rows} || t->offset ||
            gguf.data_start() != header || gguf.file_size() != header + bytes * table_rows) {
            err = "expected DeepSeek-V4.1-Flash-1214 Q8_0 donor.gguf";
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!s.reader.open(donor, header, table_rows, kMaxInflight, kCacheRows, err, bytes)) return false;
    s.reader.set_keepalive(kKeepaliveMs, kKeepaliveWindowS);
    std::vector<uint8_t> weights(projection_bytes + gate_bytes);
    if (!read_tail(dir + "adapter_m4mx_slot0_kv_f16.bin", 2 * projection_bytes, weights.data(), projection_bytes, err) ||
        !read_tail(dir + "adapter_m4mx_slot0_gate_f32.bin", 3 * gate_bytes, weights.data() + projection_bytes, gate_bytes, err))
        return false;
    if (!bk::wait_abort_try_init()) {
        err = "cannot initialize device wait abort word";
        return false;
    }
    if (cudaGetDevice(&s.device) != cudaSuccess) s.device = -1;
    constexpr size_t slice_staging = size_t(slice_rows) * (row_bytes + sizeof(float));
    const size_t total = weights.size() + slice_staging +
                         size_t(slice_rows) * (kEngramInput + kEngramScratch) * sizeof(float);
    constexpr size_t win_bytes = size_t(window_capacity) * (row_bytes + sizeof(float)) + 64;
    constexpr size_t tile_slot_bytes = size_t(tile_rows) * (row_bytes + sizeof(float));
    void* win_ptr = nullptr;
    void* win_dev = nullptr;
    if (!checked(cudaEventCreateWithFlags(&s.win_copied, cudaEventDisableTiming), err) ||
        !checked(cudaHostAlloc(&win_ptr, win_bytes, cudaHostAllocMapped), err) ||
        !checked(cudaHostGetDevicePointer(&win_dev, win_ptr, 0), err) ||
        !checked(cudaMalloc(&s.weights, total), err) ||
        !checked(cudaMemcpy(s.weights, weights.data(), weights.size(), cudaMemcpyHostToDevice), err)) {
        if (win_ptr) cudaFreeHost(win_ptr);
        return false;
    }
    s.win_host = static_cast<uint8_t*>(win_ptr);
    s.win_raw_d = static_cast<uint8_t*>(win_dev);
    s.win_keep_h = reinterpret_cast<float*>(s.win_host + size_t(window_capacity) * row_bytes);
    s.win_keep_d = reinterpret_cast<float*>(s.win_raw_d + size_t(window_capacity) * row_bytes);
    s.win_ready_h = reinterpret_cast<uint32_t*>(s.win_keep_h + window_capacity);
    s.win_ready_d = reinterpret_cast<uint32_t*>(s.win_keep_d + window_capacity);
    std::memset(s.win_keep_h, 0, size_t(window_capacity) * sizeof(float));
    *s.win_ready_h = 0u;
    for (int i = 0; i < kTileSlots; ++i) {
        if (!checked(cudaEventCreateWithFlags(&s.prefill.tiles[i].copied, cudaEventDisableTiming), err) ||
            !checked(cudaMallocHost(&s.prefill.tiles[i].host, tile_slot_bytes), err))
            return false;
    }
    s.gate = reinterpret_cast<float*>(s.weights + projection_bytes / 2);
    s.raw = reinterpret_cast<uint8_t*>(s.gate + kEngramWidth);
    s.keep = reinterpret_cast<float*>(s.raw + size_t(slice_rows) * row_bytes);
    s.memory = s.keep + slice_rows;
    s.scratch = s.memory + size_t(slice_rows) * kEngramInput;
    s.collector.start(&s.reader, s.win_keep_h, s.win_ready_h);
    s.prefill.start(&s);
    log::info("engram", "M4 layer 1, %s, %zu MiB device", control.empty() ? "real" : control.c_str(), total >> 20);
    return true;
}

bool Engram::begin_window(std::string& err) {
    State& s = *state_;
    s.prefill.finish_prompt(s.reader);
    std::string ignored;
    (void) s.collector.join(ignored);
    if (!checked(cudaEventSynchronize(s.win_copied), err)) return false;
    if (bk::wait_abort_code() != 0) {
        err = "Engram device wait timed out";
        return false;
    }
    publish_flag(s.win_ready_h, 0u);
    if (s.prefetch_ticket.id && s.reader.ready(s.prefetch_ticket)) s.drain_ticket(s.prefetch_ticket);
    return true;
}

bool Engram::append(const std::vector<int32_t>& history, const int32_t* tokens, int first, int n, std::string& err) {
    State& s = *state_;
    if (!tokens || first < 0 || n < 1 || first > window_capacity - n) { err = "invalid Engram window"; return false; }
    return s.bridge.rows(history.data(), history.size(), tokens, n,
                         s.ids.data() + size_t(first) * heads, s.win_keep_h + first, err);
}

bool Engram::issue_window(int n, std::string& err) {
    State& s = *state_;
    if (n < 1 || n > window_capacity) { err = "invalid Engram row count"; return false; }
    const int padded = (n + 3) & ~3;
    for (int i = n; i < padded; ++i) s.win_keep_h[i] = 0.f;
    permute_rows(s.ids.data(), n, s.shuffle, s.offsets, s.primes);
    auto ticket = s.reader.issue(s.ids.data(), size_t(n) * heads, s.win_host);
    if (s.reader.ready(ticket)) {
        if (!s.reader.collect(ticket, err, /*spin=*/false)) return false;
        publish_flag(s.win_ready_h, 1u);
        if (s.prefetch_ticket.id && s.reader.ready(s.prefetch_ticket)) s.drain_ticket(s.prefetch_ticket);
        return true;
    }
    const auto ptk = s.prefetch_ticket;
    s.prefetch_ticket = {};
    s.collector.submit(ticket, ptk, n);
    return true;
}

void Engram::apply_window(float* streams, int n, float eps, void* stream) {
    State& s = *state_;
    auto st = static_cast<cudaStream_t>(stream);
    bk::wait_flag_ge(s.win_ready_d, 1u, st, bk::wait_abort_device_word());
    bk::copy_from_mapped(reinterpret_cast<float*>(s.raw), reinterpret_cast<const float*>(s.win_raw_d),
                         int64_t(n) * (row_bytes / int(sizeof(float))), st);
    bk::copy_from_mapped(s.keep, s.win_keep_d, int64_t((n + 3) & ~3), st);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cs);
    const cudaError_t ev_err = cudaEventRecordWithFlags(
        s.win_copied, st, cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
    if (ev_err != cudaSuccess)
        basalt::throw_runtime("mistral5 engram win_copied: %s", cudaGetErrorString(ev_err));
    engram_dequant(s.raw, s.memory, n, st);
    engram_apply(streams, s.memory, s.weights, s.gate, s.keep, s.scratch, n, eps, s.strength, st);
}

bool Engram::finish_window(std::string& err) {
    State& s = *state_;
    if (!s.collector.join(err)) return false;
    return check_window(err);
}

void Engram::cancel_window() {
    State& s = *state_;
    std::string ignored;
    (void) s.collector.join(ignored);
}

bool Engram::check_window(std::string& err) const {
    if (bk::wait_abort_code() != 0) {
        err = "Engram device wait timed out";
        return false;
    }
    return true;
}

void Engram::prefetch_anchors(const Anchor* anchors, int n) {
    State& s = *state_;
    if (!anchors || n < 1) return;
    if (s.prefetch_ticket.id) {
        if (!s.reader.ready(s.prefetch_ticket)) return;
        s.drain_ticket(s.prefetch_ticket);
    }
    const int count = std::min(n, window_capacity);
    std::string ignored;
    float keep_tmp = 0.f;
    for (int i = 0; i < count; ++i) {
        uint32_t* dst = s.anchor_ids.data() + size_t(i) * heads;
        if (!s.bridge.rows(anchors[i].history, anchors[i].n_history, &anchors[i].token, 1, dst, &keep_tmp, ignored))
            std::fill_n(dst, heads, EngramBridge::kNoRow);
    }
    permute_rows(s.anchor_ids.data(), count, s.shuffle, s.offsets, s.primes);
    s.prefetch_ticket = s.reader.issue(s.anchor_ids.data(), size_t(count) * heads, s.anchor_buf.data());
    if (s.reader.ready(s.prefetch_ticket)) s.drain_ticket(s.prefetch_ticket);
}

void Engram::start_prompt(const std::vector<int32_t>& history, const int32_t* tokens, int n_tokens) {
    State& s = *state_;
    if (s.prefill.active) return;
    s.drain_ticket(s.prefetch_ticket);
    if (!tokens || n_tokens < 1) return;
    s.prefill.begin_prompt(history, tokens, n_tokens, s.bridge.window());
}

void Engram::set_prefill_chunk(int64_t pos, int n) {
    State& s = *state_;
    s.prefill.chunk_offset = s.prefill.active ? pos - s.prefill.prompt_start : -1;
    s.prefill.chunk_rows = n;
}

bool Engram::apply_prefill(float* streams, int n, float eps, void* stream, std::string& err) {
    State& s = *state_;
    auto& pf = s.prefill;
    if (n < 1 || n > chunk_capacity || n != pf.chunk_rows || pf.chunk_offset < 0 ||
        pf.chunk_offset > pf.total - n) {
        err = "invalid Engram prefill chunk";
        return false;
    }
    auto st = static_cast<cudaStream_t>(stream);
    const int chunk_off = int(pf.chunk_offset);
    int done = 0;
    while (done < n) {
        const int pos = chunk_off + done;
        const int k = pos / tile_rows;
        const int slot = k & (kTileSlots - 1);
        {
            std::unique_lock<std::mutex> lk(pf.mu);
            const auto ready = [&] {
                return pf.tiles[slot].state != State::PrefillStream::TileState::Free &&
                       pf.tiles[slot].begin == k * tile_rows;
            };
            if (!ready()) {
                lk.unlock();
                (void) cudaStreamQuery(st);
                lk.lock();
                pf.cv_consumer.wait(lk, [&] { return !pf.active || pf.cancel || ready(); });
            }
            if (!pf.active || pf.cancel || !ready()) {
                err = "Engram prefill stream cancelled";
                return false;
            }
        }
        auto& t = pf.tiles[slot];
        if (!t.ok) {
            err = t.err;
            return false;
        }
        if (t.ticket.id) {
            if (!s.reader.ready(t.ticket)) (void) cudaStreamQuery(st);
            const auto tk = t.ticket;
            t.ticket = {};
            if (!s.reader.collect(tk, err, /*spin=*/false)) return false;
        }

        const int take = std::min(n - done, t.end - pos);
        const int in_tile = pos - t.begin;
        struct CopyMark {
            cudaEvent_t ev;
            cudaStream_t st;
            ~CopyMark() { if (ev) (void) cudaEventRecord(ev, st); }
        } mark{t.copied, st};
        for (int off = 0; off < take; off += slice_rows) {
            const int m = std::min(slice_rows, take - off);
            if (!checked(cudaMemcpyAsync(s.raw, t.host + size_t(in_tile + off) * row_bytes,
                                         size_t(m) * row_bytes, cudaMemcpyHostToDevice, st), err) ||
                !checked(cudaMemcpyAsync(s.keep, t.mask() + (in_tile + off),
                                         size_t(m) * sizeof(float), cudaMemcpyHostToDevice, st), err))
                return false;
            engram_dequant(s.raw, s.memory, m, st);
            engram_apply(streams + int64_t(done + off) * kStreams * kEngramWidth,
                         s.memory, s.weights, s.gate, s.keep, s.scratch, m, eps, s.strength, st);
        }
        mark.ev = nullptr;
        if (!checked(cudaEventRecord(t.copied, st), err)) return false;
        done += take;
        if (pos + take == t.end) {
            {
                std::lock_guard<std::mutex> lk(pf.mu);
                t.state = State::PrefillStream::TileState::Free;
            }
            pf.cv_worker.notify_one();
        }
    }
    return true;
}

void Engram::end_prompt() {
    State& s = *state_;
    s.prefill.finish_prompt(s.reader);
}
}  // namespace basalt::models::mistral5
