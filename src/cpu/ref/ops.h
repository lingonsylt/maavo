#pragma once
// CPU reference ops (docs/spec/engine_architecture.md section 6): F32 activations
// and accumulation, weights dequantized per row on the fly, std::thread over output
// rows. Simplicity over speed, but a batched matmul so that prefill is practical.
// Platform-independent, no HIP.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "core/quant/dequant.h"

namespace maavo::cpu::ref {

// ---------------------------------------------------------------- thread pool

// Persistent worker threads; the calling thread takes part in every job.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads);  // n_threads <= 0: hardware_concurrency()
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_threads_; }

    // Runs fn(begin, end, thread_index) over [0, n) in dynamically claimed chunks of
    // `grain` items. Returns when all chunks are done; rethrows the first exception.
    void parallel_for(std::int64_t n, std::int64_t grain,
                      const std::function<void(std::int64_t, std::int64_t, int)>& fn);

private:
    void worker_loop(int idx);
    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_job_, cv_done_;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
    // current job
    const std::function<void(std::int64_t, std::int64_t, int)>* fn_ = nullptr;
    std::int64_t n_ = 0, grain_ = 1;
    std::atomic<std::int64_t> next_{0};
    int active_ = 0;
    std::exception_ptr error_;
};

// ---------------------------------------------------------------- weight matrix

// A [n_in -> n_out] weight: n_out rows of n_in elements, each row quantized along
// n_in (ggml layout; expert planes of a 3D tensor are consecutive 2D matrices).
struct Mat {
    const std::uint8_t* data = nullptr;
    std::uint32_t type = 0;
    std::int64_t n_in = 0;
    std::int64_t n_out = 0;
    std::size_t row_bytes = 0;
    quant::DequantFn deq = nullptr;

    // Throws std::runtime_error ("unsupported: ...") for an unsupported type or when
    // n_in is not a multiple of the type's block size.
    static Mat make(const void* data, std::uint32_t type, std::int64_t n_in, std::int64_t n_out);
    // Unquantized F32 matrix (n_out rows of n_in floats); used by tests and small tensors.
    static Mat from_f32(const float* data, std::int64_t n_in, std::int64_t n_out) {
        return make(data, 0 /*F32*/, n_in, n_out);
    }
    // Plane `e` of a 3D expert tensor (n_out rows per plane).
    Mat plane(std::int64_t e) const {
        Mat m = *this;
        m.data = data + static_cast<std::size_t>(e) * static_cast<std::size_t>(n_out) * row_bytes;
        return m;
    }
    bool valid() const { return data != nullptr && deq != nullptr; }
};

// Diagnostic only (off by default; the reference is F32): when enabled, matmul() round-trips its input
// activations through the format llama.cpp's CPU backend converts them to before the dot product
// (ggml type_traits_cpu vec_dot_type): Q8_K (256-blocks) for Q4_K/Q5_K/Q6_K/IQ*_XXS/IQ4_XS weights, Q8_0
// (32-blocks, fp16 scale) for Q8_0 and IQ4_NL, F16 for F16, BF16 for BF16, none for F32. Lets the parity
// test separate "different activation numerics" from a real error. Process-wide, set before evaluating.
// mode 0 off, 1 llama.cpp CPU formats, 2 the maavo GPU engine's scheme (int8 per 32, fp32 scale; F32/BF16/F16 weights untouched)
void set_act_quant_emulation(int mode);
int act_quant_emulation();

// Y[t*ldy + o] = sum_i W[o][i] * X_t[i] for t < n_tok, with X_t = X + (xidx ? xidx[t] : t) * ldx.
// Per (row, token) the accumulation order is fixed (16 lanes, then a fixed tree), so
// the result does not depend on the thread count, the batch size or token position.
void matmul(ThreadPool& pool, const Mat& w, const float* x, std::int64_t ldx,
            const std::int32_t* xidx, int n_tok, float* y, std::int64_t ldy);

// Same dot product as matmul uses for one pair (lane/tree order), for tests and small ops.
float dot_f32(const float* a, const float* b, std::int64_t n);

// ---------------------------------------------------------------- elementwise ops

float sigmoid(float x);
float silu(float x);
float softplus(float x);  // x > 20 ? x : log1p(exp(x)) (ggml unary-ops.cpp:80)
float sgn(float x);       // sgn(0) = 0

// y = x * (1/sqrtf(mean(x^2) + eps)) * w   (sum of squares in double, as ggml_compute_forward_rms_norm_f32)
// w may be nullptr (no gamma). y may alias x.
void rmsnorm(const float* x, const float* w, float* y, int n, float eps);

// Partial NeoX RoPE on the first n_rot dims of x (pairs (i, i + n_rot/2)). Angles are
// built iteratively in float32 exactly as ggml (theta = pos; theta *= powf(base, -2/n_rot)).
void rope_neox(float* x, int n_rot, int pos, float freq_base);

// softmax in place (max-subtracted, double sum, scaled by the float reciprocal as ggml).
void softmax_inplace(float* x, int n);

// y[i] = a[i] -> bf16 -> float (round to nearest even); used for optional diagnostics.
float round_f16(float x);

} // namespace maavo::cpu::ref
