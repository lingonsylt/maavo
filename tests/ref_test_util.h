#pragma once
// Helpers for the CPU reference tests: a tiny qwen4exp-shaped ModelConfig and random
// F32 weights. All n_in dimensions are multiples of 16 (matmul requirement).
#include <cmath>
#include <deque>
#include <random>
#include <vector>

#include "models/qwen4/config.h"
#include "models/qwen4/ref/layers.h"
#include "test_framework.h"

namespace reftest {

using namespace maavo::cpu::ref;
using maavo::model::ModelConfig;

inline ModelConfig tiny_cfg() {
    ModelConfig c;
    c.arch = "qwen4exp";
    c.n_layer_all = 5; c.n_nextn = 1; c.n_layer = 4;
    c.n_embd = 16; c.n_vocab = 32; c.rms_eps = 1e-6f;
    c.n_head = 2; c.n_head_kv = 1; c.head_dim = 16; c.n_rot = 8;
    c.rope_freq_base = 10000.0f;
    c.idx_n_head = 2; c.idx_head_dim = 16; c.idx_top_k = 64;
    c.compress_ratios = {0, 0, 0, 4, 4};
    c.recurrent = {1, 1, 1, 0, 0};
    c.n_expert = 6; c.n_expert_used = 2; c.n_ff_exp = 16; c.n_ff_shexp = 16;
    c.ssm_conv_kernel = 4; c.ssm_d_state = 16; c.ssm_n_group = 2; c.ssm_dt_rank = 4; c.ssm_d_inner = 64;
    c.hc = 4; c.hc_lr = 16;
    c.ple_layers = {1}; c.ple_ngram = 3; c.ple_heads_per_ngram = 2; c.ple_conv_kernel = 4;
    c.ple_eos_token = 9; c.ple_image_token = 10; c.ple_head_dim = 4;
    c.ple_multipliers = {3, 5, 7};
    c.ple_head_offsets = {0, 100, 200, 300};
    c.ple_head_vocab = {11, 13, 17, 19};
    return c;
}

struct Rng {
    std::mt19937 g;
    explicit Rng(unsigned seed) : g(seed) {}
    float normal() { return std::normal_distribution<float>(0.0f, 1.0f)(g); }
    float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g); }
};

// Owns F32 storage for weights.
struct Store {
    std::deque<std::vector<float>> bufs;
    Rng rng;
    explicit Store(unsigned seed) : rng(seed) {}
    const std::vector<float>& vec(std::size_t n, float scale) {
        bufs.emplace_back(n);
        for (float& x : bufs.back()) x = rng.normal() * scale;
        return bufs.back();
    }
    Mat mat(std::int64_t n_in, std::int64_t n_out, float scale = -1.0f) {
        if (scale < 0) scale = 1.0f / std::sqrt(static_cast<float>(n_in));
        const auto& v = vec(static_cast<std::size_t>(n_in * n_out), scale);
        return Mat::from_f32(v.data(), n_in, n_out);
    }
    // 3D expert tensor: n_exp planes of (n_out rows x n_in)
    Mat experts(std::int64_t n_in, std::int64_t n_out, std::int64_t n_exp) {
        const auto& v = vec(static_cast<std::size_t>(n_in * n_out * n_exp), 1.0f / std::sqrt(static_cast<float>(n_in)));
        return Mat::from_f32(v.data(), n_in, n_out);  // plane(e) steps n_out rows
    }
    std::vector<float> gamma(std::size_t n) {  // near 1
        std::vector<float> g(n);
        for (float& x : g) x = 1.0f + 0.2f * rng.normal();
        return g;
    }
};

inline const float* fdata(const Mat& m) { return reinterpret_cast<const float*>(m.data); }

inline std::vector<double> naive_mm(const Mat& W, const double* x) {
    std::vector<double> y(static_cast<std::size_t>(W.n_out), 0.0);
    const float* w = fdata(W);
    for (std::int64_t o = 0; o < W.n_out; ++o) {
        double s = 0;
        for (std::int64_t i = 0; i < W.n_in; ++i) s += static_cast<double>(w[o * W.n_in + i]) * x[i];
        y[static_cast<std::size_t>(o)] = s;
    }
    return y;
}
inline std::vector<double> naive_mm(const Mat& W, const std::vector<double>& x) { return naive_mm(W, x.data()); }

inline std::vector<double> naive_rms(const double* x, const float* w, int n, double eps) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const double sc = 1.0 / std::sqrt(s / n + eps);
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(i)] = x[i] * sc * (w ? w[i] : 1.0);
    return y;
}
inline double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double slu(double x) { return x * sig(x); }

inline void naive_rope(std::vector<double>& x, int off, int n_rot, int pos, double base) {
    for (int i = 0; i < n_rot / 2; ++i) {
        const double th = pos * std::pow(base, -2.0 * i / n_rot);
        const double c = std::cos(th), s = std::sin(th);
        const double a = x[static_cast<std::size_t>(off + i)], b = x[static_cast<std::size_t>(off + i + n_rot / 2)];
        x[static_cast<std::size_t>(off + i)] = a * c - b * s;
        x[static_cast<std::size_t>(off + i + n_rot / 2)] = a * s + b * c;
    }
}

inline double max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}
inline double max_abs(const std::vector<double>& b) {
    double m = 0;
    for (double v : b) m = std::max(m, std::fabs(v));
    return m;
}
inline bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace reftest
