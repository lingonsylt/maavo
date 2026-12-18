#include "cpu/ref/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/quant/types.h"

namespace maavo::cpu::ref {

// ---------------------------------------------------------------- thread pool

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads <= 0) n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 1;
    n_threads_ = n_threads;
    for (int i = 1; i < n_threads_; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_job_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::worker_loop(int idx) {
    std::uint64_t seen = 0;
    for (;;) {
        const std::function<void(std::int64_t, std::int64_t, int)>* fn;
        std::int64_t n, grain;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_job_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            fn = fn_;
            n = n_;
            grain = grain_;
        }
        try {
            for (;;) {
                const std::int64_t b = next_.fetch_add(grain, std::memory_order_relaxed);
                if (b >= n) break;
                (*fn)(b, std::min(b + grain, n), idx);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!error_) error_ = std::current_exception();
            next_.store(n, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_ == 0) cv_done_.notify_all();
        }
    }
}

void ThreadPool::parallel_for(std::int64_t n, std::int64_t grain,
                              const std::function<void(std::int64_t, std::int64_t, int)>& fn) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (n_threads_ == 1 || n <= grain) {
        for (std::int64_t b = 0; b < n; b += grain) fn(b, std::min(b + grain, n), 0);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        n_ = n;
        grain_ = grain;
        next_.store(0, std::memory_order_relaxed);
        error_ = nullptr;
        active_ = n_threads_ - 1;  // every worker acknowledges every job exactly once
        ++generation_;
    }
    cv_job_.notify_all();
    try {
        for (;;) {
            const std::int64_t b = next_.fetch_add(grain, std::memory_order_relaxed);
            if (b >= n) break;
            fn(b, std::min(b + grain, n), 0);
        }
    } catch (...) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!error_) error_ = std::current_exception();
        next_.store(n, std::memory_order_relaxed);
    }
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return active_ == 0; });
        err = error_;
        error_ = nullptr;
        fn_ = nullptr;
    }
    if (err) std::rethrow_exception(err);
}

// ---------------------------------------------------------------- Mat

Mat Mat::make(const void* data, std::uint32_t type, std::int64_t n_in, std::int64_t n_out) {
    Mat m;
    const quant::TypeInfo* ti = quant::type_info(type);
    m.deq = quant::dequant_fn(type);
    if (!ti || !m.deq)
        throw std::runtime_error("unsupported: no CPU dequantizer for ggml type " + quant::type_name(type));
    if (n_in <= 0 || n_out <= 0 || n_in % ti->block_elems != 0)
        throw std::runtime_error("Mat: n_in " + std::to_string(n_in) + " is not a multiple of the block size of " + ti->name);
    m.data = static_cast<const std::uint8_t*>(data);
    m.type = type;
    m.n_in = n_in;
    m.n_out = n_out;
    m.row_bytes = static_cast<std::size_t>(n_in / ti->block_elems) * ti->block_bytes;
    return m;
}

// ---------------------------------------------------------------- dot kernels

namespace {

constexpr int LANES = 16;

// 16-lane vector. With GCC/Clang a native vector type keeps the 4x4 tile of accumulators in
// registers; elsewhere a plain array (same lane arithmetic, left to the compiler).
// Passing a 64-byte native vector by value requires the AVX-512 ABI.
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__))
typedef float V16 __attribute__((vector_size(64)));
inline V16 v16_zero() { return V16{}; }
inline V16 v16_load(const float* p) { V16 v; std::memcpy(&v, p, sizeof(v)); return v; }
inline float v16_get(const V16& v, int l) { return v[l]; }
inline void v16_set(V16& v, int l, float x) { v[l] = x; }
#else
struct V16 {
    float v[LANES];
    V16 operator*(const V16& o) const { V16 r; for (int l = 0; l < LANES; ++l) r.v[l] = v[l] * o.v[l]; return r; }
    V16& operator+=(const V16& o) { for (int l = 0; l < LANES; ++l) v[l] += o.v[l]; return *this; }
};
inline V16 v16_zero() { V16 r; for (int l = 0; l < LANES; ++l) r.v[l] = 0.0f; return r; }
inline V16 v16_load(const float* p) { V16 r; std::memcpy(r.v, p, sizeof(r.v)); return r; }
inline float v16_get(const V16& v, int l) { return v.v[l]; }
inline void v16_set(V16& v, int l, float x) { v.v[l] = x; }
#endif

// Fixed pairwise tree over the 16 lanes.
inline float v16_reduce(V16 a) {
    for (int s = LANES / 2; s > 0; s /= 2)
        for (int l = 0; l < s; ++l) v16_set(a, l, v16_get(a, l) + v16_get(a, l + s));
    return v16_get(a, 0);
}

// Four weight rows x four tokens. Per (row, token): 16 independent lane accumulators
// over i, then a fixed pairwise tree. Same arithmetic for every (row, token) pair.
inline void tile_dot(const float* w0, const float* w1, const float* w2, const float* w3,
                     const float* x0, const float* x1, const float* x2, const float* x3,
                     std::int64_t n, float out[4][4]) {
    const float* w[4] = {w0, w1, w2, w3};
    const float* x[4] = {x0, x1, x2, x3};
    V16 a00 = v16_zero(), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00, a13 = a00,
        a20 = a00, a21 = a00, a22 = a00, a23 = a00, a30 = a00, a31 = a00, a32 = a00, a33 = a00;
    for (std::int64_t i = 0; i < n; i += LANES) {
        const V16 x0v = v16_load(x[0] + i), x1v = v16_load(x[1] + i), x2v = v16_load(x[2] + i), x3v = v16_load(x[3] + i);
        V16 wv = v16_load(w[0] + i);
        a00 += wv * x0v; a01 += wv * x1v; a02 += wv * x2v; a03 += wv * x3v;
        wv = v16_load(w[1] + i);
        a10 += wv * x0v; a11 += wv * x1v; a12 += wv * x2v; a13 += wv * x3v;
        wv = v16_load(w[2] + i);
        a20 += wv * x0v; a21 += wv * x1v; a22 += wv * x2v; a23 += wv * x3v;
        wv = v16_load(w[3] + i);
        a30 += wv * x0v; a31 += wv * x1v; a32 += wv * x2v; a33 += wv * x3v;
    }
    out[0][0] = v16_reduce(a00); out[0][1] = v16_reduce(a01); out[0][2] = v16_reduce(a02); out[0][3] = v16_reduce(a03);
    out[1][0] = v16_reduce(a10); out[1][1] = v16_reduce(a11); out[1][2] = v16_reduce(a12); out[1][3] = v16_reduce(a13);
    out[2][0] = v16_reduce(a20); out[2][1] = v16_reduce(a21); out[2][2] = v16_reduce(a22); out[2][3] = v16_reduce(a23);
    out[3][0] = v16_reduce(a30); out[3][1] = v16_reduce(a31); out[3][2] = v16_reduce(a32); out[3][3] = v16_reduce(a33);
}

} // namespace

float dot_f32(const float* a, const float* b, std::int64_t n) {
    // same lane / tree order as the matmul tile; the tail (n % 16) is not used by the model
    // (all dims are multiples of 16) and is added scalar-wise after the tree.
    V16 acc = v16_zero();
    std::int64_t i = 0;
    for (; i + LANES <= n; i += LANES) acc += v16_load(a + i) * v16_load(b + i);
    float r = v16_reduce(acc);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

namespace {
std::atomic<int> g_act_quant{0};  // 0 off, 1 llama.cpp CPU formats, 2 maavo GPU engine scheme
thread_local bool t_in_act_quant = false;  // recursion guard

// ggml quantize_row_q8_K_ref / quantize_row_q8_0_ref followed by dequantisation.
void roundtrip_q8_k(const float* x, float* out, std::int64_t n) {
    for (std::int64_t b = 0; b < n; b += 256) {
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(x[b + j]);
            if (ax > amax) { amax = ax; max = x[b + j]; }
        }
        if (amax == 0.0f) { for (int j = 0; j < 256; ++j) out[b + j] = 0.0f; continue; }
        const float iscale = -127.0f / max;
        for (int j = 0; j < 256; ++j) {
            int v = static_cast<int>(std::nearbyint(iscale * x[b + j]));
            v = std::min(127, v);
            out[b + j] = static_cast<float>(v) * (1.0f / iscale);
        }
    }
}
void roundtrip_q8_0(const float* x, float* out, std::int64_t n) {
    for (std::int64_t b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float dh = quant::half_to_float(quant::float_to_half(d));  // the scale is stored as fp16
        for (int j = 0; j < 32; ++j) out[b + j] = static_cast<float>(std::round(x[b + j] * id)) * dh;
    }
}
// The GPU engine's quantize_x (src/kernels/hip): int8 per 32 elements, fp32 scale amax/127, round-to-nearest-even.
void roundtrip_maavo(const float* x, float* out, std::int64_t n) {
    for (std::int64_t b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 32; ++j) out[b + j] = static_cast<float>(std::nearbyint(x[b + j] * id)) * d;
    }
}
// DIAGNOSTIC (mode 3): two int8 terms per 32 block, x ~ q1*d1 + q2*d2 with q2 = quantised residual (about 15 bits).
void roundtrip_maavo2(const float* x, float* out, std::int64_t n) {
    for (std::int64_t b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        float r[32], rmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            out[b + j] = static_cast<float>(std::nearbyint(x[b + j] * id)) * d;
            r[j] = x[b + j] - out[b + j];
            rmax = std::max(rmax, std::fabs(r[j]));
        }
        const float d2 = rmax / 127.0f;
        const float id2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        for (int j = 0; j < 32; ++j) out[b + j] += static_cast<float>(std::nearbyint(r[j] * id2)) * d2;
    }
}
} // namespace

void set_act_quant_emulation(int mode) { g_act_quant.store(mode); }
int act_quant_emulation() { return g_act_quant.load(); }

void matmul(ThreadPool& pool, const Mat& w, const float* x, std::int64_t ldx,
            const std::int32_t* xidx, int n_tok, float* y, std::int64_t ldy) {
    if (g_act_quant.load() >= 2 && !t_in_act_quant && n_tok > 0 && w.valid() && w.type != 0 && w.type != 30 && w.type != 1 &&
        w.n_in % 32 == 0) {
        std::vector<float> xq(static_cast<std::size_t>(n_tok) * w.n_in);
        for (int t = 0; t < n_tok; ++t)
            (g_act_quant.load() == 3 ? roundtrip_maavo2 : roundtrip_maavo)(x + static_cast<std::int64_t>(xidx ? xidx[t] : t) * ldx, xq.data() + static_cast<std::size_t>(t) * w.n_in, w.n_in);
        t_in_act_quant = true;
        try { matmul(pool, w, xq.data(), w.n_in, nullptr, n_tok, y, ldy); } catch (...) { t_in_act_quant = false; throw; }
        t_in_act_quant = false;
        return;
    }
    if (g_act_quant.load() == 1 && !t_in_act_quant && n_tok > 0 && w.valid() && w.type != 0) {
        // 1 F16, 8 Q8_0, 20 IQ4_NL, 30 BF16, everything else supported here is a Q8_K-vec_dot type
        std::vector<float> xq(static_cast<std::size_t>(n_tok) * w.n_in);
        for (int t = 0; t < n_tok; ++t) {
            const float* src = x + static_cast<std::int64_t>(xidx ? xidx[t] : t) * ldx;
            float* dst = xq.data() + static_cast<std::size_t>(t) * w.n_in;
            if (w.type == 8 || w.type == 20) roundtrip_q8_0(src, dst, w.n_in);
            else if (w.type == 1) for (std::int64_t i = 0; i < w.n_in; ++i) dst[i] = quant::half_to_float(quant::float_to_half(src[i]));
            else if (w.type == 30) for (std::int64_t i = 0; i < w.n_in; ++i) dst[i] = quant::bf16_to_float(quant::float_to_bf16(src[i]));
            else {
                if (w.n_in % 256 != 0) std::memcpy(dst, src, sizeof(float) * static_cast<std::size_t>(w.n_in));
                else roundtrip_q8_k(src, dst, w.n_in);
            }
        }
        t_in_act_quant = true;
        try { matmul(pool, w, xq.data(), w.n_in, nullptr, n_tok, y, ldy); } catch (...) { t_in_act_quant = false; throw; }
        t_in_act_quant = false;
        return;
    }
    if (!w.valid()) throw std::runtime_error("matmul: invalid weight");
    if (n_tok <= 0) return;
    if (w.n_in % LANES != 0) throw std::runtime_error("matmul: n_in must be a multiple of 16");
    const std::int64_t n_in = w.n_in;
    const std::int64_t nrb = (w.n_out + 3) / 4;
    const std::int64_t grain = std::max<std::int64_t>(1, nrb / (static_cast<std::int64_t>(pool.size()) * 8));
    pool.parallel_for(nrb, grain, [&](std::int64_t b, std::int64_t e, int) {
        thread_local std::vector<float> wbuf;
        wbuf.resize(static_cast<std::size_t>(4 * n_in));
        float* wb = wbuf.data();
        for (std::int64_t rb = b; rb < e; ++rb) {
            const std::int64_t r0 = rb * 4;
            const int nr = static_cast<int>(std::min<std::int64_t>(4, w.n_out - r0));
            for (int i = 0; i < nr; ++i)
                w.deq(w.data + static_cast<std::size_t>(r0 + i) * w.row_bytes, wb + i * n_in,
                      static_cast<std::uint64_t>(n_in));
            const float* wp[4];
            for (int i = 0; i < 4; ++i) wp[i] = wb + (i < nr ? i : 0) * n_in;
            for (int t0 = 0; t0 < n_tok; t0 += 4) {
                const int nt = std::min(4, n_tok - t0);
                const float* xp[4];
                for (int t = 0; t < 4; ++t) {
                    const int tt = t0 + (t < nt ? t : 0);
                    xp[t] = x + static_cast<std::int64_t>(xidx ? xidx[tt] : tt) * ldx;
                }
                float out[4][4];
                tile_dot(wp[0], wp[1], wp[2], wp[3], xp[0], xp[1], xp[2], xp[3], n_in, out);
                for (int t = 0; t < nt; ++t)
                    for (int i = 0; i < nr; ++i)
                        y[static_cast<std::int64_t>(t0 + t) * ldy + r0 + i] = out[i][t];
            }
        }
    });
}

// ---------------------------------------------------------------- elementwise

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
float sgn(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }

void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float mean = static_cast<float>(sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * scale;
    }
}

void rope_neox(float* x, int n_rot, int pos, float freq_base) {
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float theta = static_cast<float>(pos);
    const int half = n_rot / 2;
    for (int i0 = 0; i0 < n_rot; i0 += 2) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const int i = i0 / 2;
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

float round_f16(float x) { return quant::half_to_float(quant::float_to_half(x)); }

} // namespace maavo::cpu::ref
