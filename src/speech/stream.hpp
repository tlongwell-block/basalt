// src/speech/stream.hpp - the stream a speech model works in, and the pinned host memory it shares with the card.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <memory>

#include "weights.hpp"

namespace basalt::speech {

struct PinnedFree { void operator()(void* p) const { (void) cudaFreeHost(p); } };
template <class T>
using PinnedArray = std::unique_ptr<T[], PinnedFree>;
/// Zeroed.
template <class T>
PinnedArray<T> pinned_array(size_t n) {
    void* p = nullptr;
    check_cuda(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault), "cannot pin host memory");
    std::memset(p, 0, n * sizeof(T));
    return PinnedArray<T>((T*) p);
}

/// Copies n values, each side on the card or pinned, in the stream's order.
template <class T>
void copy(T* to, const T* from, size_t n, void* stream) {
    check_cuda(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDefault, (cudaStream_t) stream), "cannot copy");
}

struct Stream {
    cudaStream_t s = nullptr;
    cudaEvent_t done = nullptr;
    Stream() {
        int least = 0, greatest = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cannot read the stream priorities");
        check_cuda(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest), "cannot create a stream");
        // a thread that waits for the card sleeps: the text engine's threads need the cores
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming), "cannot create an event");
    }
    ~Stream() {
        if (s) { (void) cudaStreamSynchronize(s); (void) cudaStreamDestroy(s); }
        if (done) (void) cudaEventDestroy(done);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    /// Until the work given so far is done.
    void wait() const {
        check_cuda(cudaEventRecord(done, s), "cannot mark the end of a step");
        check_cuda(cudaEventSynchronize(done), "a step failed");
    }
};

}  // namespace basalt::speech
