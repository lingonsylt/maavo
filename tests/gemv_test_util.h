#pragma once
// Shared helpers of the GPU GEMV / MoE tests (M3.1): random quantized weights, the F64 reference,
// and an emulation of llama.cpp's CPU activation quantization (Q8_K / Q8_0) as an error yardstick.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/quant/dequant.h"
#include "core/quant/types.h"
#include "gpu/gemv.h"

namespace gt {

using maavo::gpu::WType;
using maavo::gpu::wtype_info;

// Offsets of the F16 scale fields inside one block of each type (the rest of the block may hold any bytes).
inline std::vector<int> scale_offsets(WType t) {
    switch (t) {
        case WType::Q8_0: return {0};
        case WType::Q5_K: case WType::Q4_K: return {0, 2};
        case WType::Q6_K: return {208};
        case WType::IQ4_XS: case WType::IQ3_XXS: case WType::IQ3_S: case WType::IQ2_XXS: case WType::IQ2_XS: case WType::IQ2_S: return {0};
    }
    return {};
}

// Random blocks: random bytes, with the F16 scale fields set to small positive halves so that
// the dequantized values have a sane magnitude (any other byte pattern is a valid block).
inline std::vector<std::uint8_t> random_weights(WType t, int rows, int cols, unsigned seed) {
    const auto& ti = wtype_info(t);
    const std::size_t row_bytes = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    std::vector<std::uint8_t> w(row_bytes * rows);
    std::mt19937_64 g(seed);
    for (std::size_t i = 0; i < w.size(); i += 8) {
        std::uint64_t v = g();
        std::memcpy(&w[i], &v, std::min<std::size_t>(8, w.size() - i));
    }
    std::uniform_real_distribution<float> sd(0.002f, 0.03f);
    const auto offs = scale_offsets(t);
    for (std::size_t b = 0; b < w.size() / ti.block_bytes; ++b)
        for (int o : offs) {
            const std::uint16_t h = maavo::quant::float_to_half(sd(g));
            std::memcpy(&w[b * ti.block_bytes + o], &h, 2);
        }
    return w;
}

// Heavy-tailed activations (LLM hidden states have outliers): N(0,1) * exp(0.7 N(0,1)).
inline std::vector<float> random_x(int ntok, int cols, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(std::size_t(ntok) * cols);
    for (auto& v : x) v = nd(g) * std::exp(0.7f * nd(g));
    return x;
}

// CPU emulation of the two-term activation format (the arithmetic of quantize_x.hip and of
// roundtrip_maavo2 in src/cpu/ref/ops.cpp). Returns the dequantized activation d1*q1 + d2*q2
// (terms == 2) or d1*q1 (terms == 1), and optionally the int8 / scale / sums of the terms.
struct XTerms {
    std::vector<std::int8_t> q[2];       // [cols] per token concatenated: token n at n*cols
    std::vector<float> d[2];             // per 32-block
    std::vector<int> s0[2], s1[2];
};
inline std::vector<float> two_term_x(const std::vector<float>& x, int ntok, int cols, int terms, XTerms* out = nullptr) {
    std::vector<float> y(x.size());
    if (out)
        for (int t = 0; t < 2; ++t) {
            out->q[t].assign(x.size(), 0);
            out->d[t].assign(x.size() / 32, 0.f);
            out->s0[t].assign(x.size() / 32, 0);
            out->s1[t].assign(x.size() / 32, 0);
        }
    for (std::size_t b = 0; b < x.size() / 32; ++b) {
        const float* v = &x[b * 32];
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[j]));
        const float d = amax / 127.f, id = amax > 0.f ? 127.f / amax : 0.f;
        float r[32], rmax = 0.f;
        int q1[32], q2[32] = {};
        volatile float prod;   // forbid contraction of q*d into the subtraction
        for (int j = 0; j < 32; ++j) {
            q1[j] = (int)std::nearbyint(v[j] * id);
            prod = (float)q1[j] * d;
            r[j] = v[j] - prod;
            rmax = std::max(rmax, std::fabs(r[j]));
            y[b * 32 + j] = (float)q1[j] * d;
        }
        const float d2 = rmax / 127.f, id2 = rmax > 0.f ? 127.f / rmax : 0.f;
        if (terms > 1)
            for (int j = 0; j < 32; ++j) {
                q2[j] = (int)std::nearbyint(r[j] * id2);
                y[b * 32 + j] += (float)q2[j] * d2;
            }
        if (out) {
            out->d[0][b] = d;
            out->d[1][b] = d2;
            for (int j = 0; j < 32; ++j) {
                out->q[0][b * 32 + j] = (std::int8_t)q1[j];
                out->q[1][b * 32 + j] = (std::int8_t)q2[j];
                (j < 16 ? out->s0[0][b] : out->s1[0][b]) += q1[j];
                (j < 16 ? out->s0[1][b] : out->s1[1][b]) += q2[j];
            }
        }
    }
    (void)ntok; (void)cols;
    return y;
}

// Dequantizes rows [r0, r0+n) (F32 values of the exact block decode).
inline std::vector<float> dequant_rows(WType t, const std::uint8_t* w, int cols, int r0, int n) {
    const auto& ti = wtype_info(t);
    const std::size_t row_bytes = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    std::vector<float> f(std::size_t(n) * cols);
    for (int r = 0; r < n; ++r)
        maavo::quant::dequantize(ti.ggml_id, w + row_bytes * (r0 + r), &f[std::size_t(r) * cols], cols);
    return f;
}

// F64 reference y[n][row] = sum_c wf[row][c] * x[n][c]
inline std::vector<double> ref_gemv(const std::vector<float>& wf, int rows, int cols, const std::vector<float>& x,
                                    int ntok) {
    std::vector<double> y(std::size_t(ntok) * rows);
    for (int n = 0; n < ntok; ++n)
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            const float* a = &wf[std::size_t(r) * cols];
            const float* b = &x[std::size_t(n) * cols];
            for (int c = 0; c < cols; ++c) s += double(a[c]) * double(b[c]);
            y[std::size_t(n) * rows + r] = s;
        }
    return y;
}

// llama.cpp CPU activation quantization, emulated: returns the dequantized x (what its integer dot
// products effectively multiply with). q8k = true: Q8_K (256 elements, F32 scale, signed-max scaling),
// false: Q8_0 (32 elements, F16 scale, amax/127).
inline std::vector<float> llama_quantized_x(const std::vector<float>& x, bool q8k) {
    std::vector<float> o(x.size());
    const int bs = q8k ? 256 : 32;
    for (std::size_t b = 0; b < x.size() / bs; ++b) {
        const float* v = &x[b * bs];
        float* out = &o[b * bs];
        if (q8k) {
            float amax = 0, mx = 0;
            for (int i = 0; i < bs; ++i)
                if (std::fabs(v[i]) > amax) { amax = std::fabs(v[i]); mx = v[i]; }
            if (amax == 0) { for (int i = 0; i < bs; ++i) out[i] = 0; continue; }
            const float iscale = -127.f / mx;
            for (int i = 0; i < bs; ++i) {
                int q = (int)std::nearbyint(iscale * v[i]);
                q = std::min(127, q);
                out[i] = q / iscale;
            }
        } else {
            float amax = 0;
            for (int i = 0; i < bs; ++i) amax = std::max(amax, std::fabs(v[i]));
            const float d = amax / 127.f;
            const float dh = maavo::quant::half_to_float(maavo::quant::float_to_half(d));
            const float id = d ? 1.f / d : 0.f;
            for (int i = 0; i < bs; ++i) out[i] = std::roundf(v[i] * id) * dh;
        }
    }
    return o;
}

struct ErrStats {
    double rel_l2 = 0;      // ||y - ref|| / ||ref||
    double max_over_rms = 0;  // max |y - ref| / rms(ref)
};
inline ErrStats compare(const std::vector<float>& y, const std::vector<double>& ref) {
    double num = 0, den = 0, mx = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double e = double(y[i]) - ref[i];
        num += e * e;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(e));
    }
    ErrStats s;
    s.rel_l2 = den > 0 ? std::sqrt(num / den) : 0;
    s.max_over_rms = den > 0 ? mx / std::sqrt(den / ref.size()) : 0;
    return s;
}

} // namespace gt
