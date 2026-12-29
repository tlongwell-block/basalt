// src/speech/weights.cpp - see weights.hpp.
#include "weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>

#include "basalt/core/cuda_error.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/throw.hpp"

namespace basalt::speech {
namespace {

constexpr uint32_t kF32 = 0, kQ8 = 8, kBf16 = 30;   // GGUF type ids

size_t aligned(size_t n) { return (n + 255) & ~(size_t) 255; }

bool stays(const TensorInfo& t, std::initializer_list<std::string_view> on_host) {
    return std::find(on_host.begin(), on_host.end(), t.name) != on_host.end();
}

/// The bytes the tensors of `file` take on the card; throws when one lies outside its section of `section` bytes.
size_t block_bytes(const GgufFile& file, uint64_t section, std::initializer_list<std::string_view> on_host) {
    size_t bytes = 0;
    for (const TensorInfo& t : file.tensors()) {
        const uint64_t n = tensor_payload_bytes(t);
        if (n == 0 || n > section || t.offset > section - n || file.data_start() + t.offset > section - n)
            throw_runtime("speech: tensor %s lies outside its section", t.name.c_str());
        if (!stays(t, on_host)) bytes += aligned(n);
    }
    return bytes;
}

}  // namespace

void check_cuda(int status, const char* what) {
    if (status != cudaSuccess) throw_runtime("speech: %s: %s", what, core::cuda_error_text((cudaError_t) status).c_str());
}

void DeviceFree::operator()(void* p) const { (void) cudaFree(p); }

void* device_zeros(size_t bytes) {
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, bytes), "cannot reserve memory on the card");
    cudaError_t e = cudaMemset(p, 0, bytes);
    if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);   // it is used in other streams
    if (e != cudaSuccess) {
        (void) cudaFree(p);
        check_cuda(e, "cannot clear memory on the card");
    }
    return p;
}

const float* Matrix::f32() const {
    if (type != kF32) throw_runtime("speech: a weight is %s where the model wants F32", ggml_type_name(type));
    return (const float*) data;
}

const uint16_t* Matrix::bf16() const {
    if (type != kBf16) throw_runtime("speech: a weight is %s where the model wants BF16", ggml_type_name(type));
    return (const uint16_t*) data;
}

bool Matrix::q8() const { return type == kQ8; }

Weights::Weights(const core::FileRange& gguf, std::initializer_list<std::string_view> on_host)
    : file_(gguf.path, gguf.offset, gguf.bytes) {
    size_t q8_bytes = 1;
    for (const TensorInfo& t : file_.tensors())
        if (t.type == kQ8) q8_bytes = std::max<size_t>(q8_bytes, tensor_payload_bytes(t));
    block_ = device_array<uint8_t>(std::max<size_t>(block_bytes(file_, gguf.bytes, on_host), 1));
    const DeviceArray<uint8_t> blocks = device_array<uint8_t>(q8_bytes);   // a Q8_0 weight as stored
    uint8_t* next = block_.get();
    for (const TensorInfo& t : file_.tensors()) {
        Matrix m{file_.tensor_data(t), 0, (int) t.shape.at(0), t.type};
        m.rows = (int) (t.elements() / t.shape[0]);
        if (!stays(t, on_host)) {
            const size_t n = tensor_payload_bytes(t);
            check_cuda(cudaMemcpy(m.q8() ? blocks.get() : next, m.data, n, cudaMemcpyHostToDevice), "cannot copy weights to the card");
            if (m.q8()) kernels::wgemm::q8_planes(blocks.get(), m.rows, m.cols, next, nullptr);
            m.data = next;
            next += aligned(n);
        }
        tensors_[t.name] = m;
    }
    // the models read them in streams of their own
    check_cuda(cudaStreamSynchronize(nullptr), "cannot lay the weights out on the card");
}

size_t Weights::card_bytes(const core::FileRange& gguf, std::initializer_list<std::string_view> on_host) {
    return block_bytes(GgufFile(gguf.path, gguf.offset, gguf.bytes), gguf.bytes, on_host);
}

const Matrix* Weights::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const Matrix& Weights::at(const std::string& name) const {
    const Matrix* m = find(name);
    if (!m) throw_runtime("speech: the pack has no tensor %s", name.c_str());
    return *m;
}

size_t product_scratch_bytes(int cols, int T) { return kernels::native_q8_1_bytes(cols, T); }

void product(const Matrix& w, const float* x, float* y, int T, void* stream, void* scratch) {
    if (w.q8()) {
        kernels::native_quantize_q8_1(x, scratch, w.cols, T, stream);
        kernels::native_q8_planes_mmvq(w.data, scratch, y, w.cols, w.rows, T, stream);
    } else if (w.type == kF32) kernels::f32_rows_dot(x, w.f32(), y, T, w.rows, w.cols, stream);
    else if (T == 1) kernels::bf16_gemv_fp32_mmvf(x, w.bf16(), y, w.cols, w.rows, stream);
    else kernels::bf16_gemv_fp32_mmvf_multi(x, w.cols, w.bf16(), y, w.rows, w.cols, w.rows, T, stream);
}

}  // namespace basalt::speech
