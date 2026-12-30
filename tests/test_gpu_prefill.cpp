// Batched prefill kernels (M6.1): per-op GPU tests against the CPU reference (docs/spec/prefill_design.md section 8).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/model/config.h"
#include "core/quant/dequant.h"
#include "cpu/ref/layers.h"
#include "cpu/ref/ops.h"
#include "gpu/device.h"
#include "gpu/gemv.h"
#include "gpu/prefill_launch.h"
#include "core/gguf/gguf.h"
#include "engine/engine.h"
#include "gpu_pool.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::gpu;
namespace ref = maavo::cpu::ref;

namespace {

model::ModelConfig small_cfg() {
    model::ModelConfig c;
    c.n_embd = 2048; c.hc = 4; c.hc_lr = 256; c.rms_eps = 1e-6f;
    c.ple_conv_kernel = 4; c.ple_ngram = 3; c.ple_heads_per_ngram = 8;
    c.ssm_d_state = 128; c.ssm_n_group = 16; c.ssm_dt_rank = 32; c.ssm_d_inner = 4096; c.ssm_conv_kernel = 4;
    c.n_head = 16; c.n_head_kv = 2; c.head_dim = 256; c.n_rot = 64; c.rope_freq_base = 1.0e7f;
    c.idx_n_head = 4; c.idx_head_dim = 128; c.idx_top_k = 2048;
    c.compress_ratios = {0, 0, 0, 4};
    c.recurrent = {1, 1, 1, 0};
    c.n_expert = 256; c.n_expert_used = 8; c.n_ff_exp = 512; c.n_ff_shexp = 512;
    return c;
}
std::vector<float> rnd(std::size_t n, unsigned seed, float scale = 1.f, float shift = 0.f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(g) * scale + shift;
    return v;
}
std::vector<float> pos_rnd(std::size_t n, unsigned seed, float lo, float hi) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> ud(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = ud(g);
    return v;
}
double rms_rel_f(const float* a, const float* b, std::size_t n) {
    double d2 = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { const double d = double(a[i]) - b[i]; d2 += d * d; r2 += double(b[i]) * b[i]; }
    return std::sqrt(d2 / (r2 + 1e-30));
}

template <class T>
DeviceBuffer up(const std::vector<T>& v) {
    DeviceBuffer d(v.size() * sizeof(T));
    d.upload(v.data(), v.size() * sizeof(T));
    return d;
}
template <class T>
std::vector<T> down(const DeviceBuffer& d, std::size_t n, std::size_t off = 0) {
    std::vector<T> v(n);
    d.download(v.data(), n * sizeof(T), off * sizeof(T));
    return v;
}
void gpu_sync() { MAAVO_HIP(hipDeviceSynchronize()); }

double rms_rel(const float* a, const double* b, std::size_t n) {
    double d2 = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { const double d = double(a[i]) - b[i]; d2 += d * d; r2 += b[i] * b[i]; }
    return std::sqrt(d2 / (r2 + 1e-30));
}

std::uint16_t f2h(float x) { return quant::float_to_half(x); }
float h2f(std::uint16_t h) { return quant::half_to_float(h); }
float bf2f_h(std::uint16_t b) { std::uint32_t u = std::uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

// random blocks with small positive F16 scale fields (any other bytes are a valid block of every type used here)
std::vector<std::uint8_t> rand_weights(WType t, int rows, int cols, unsigned seed, float scale = 1.f) {
    const auto& ti = wtype_info(t);
    const std::size_t rb = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    std::vector<std::uint8_t> w(rb * rows);
    std::mt19937_64 g(seed);
    for (std::size_t i = 0; i < w.size(); i += 8) { std::uint64_t v = g(); std::memcpy(&w[i], &v, std::min<std::size_t>(8, w.size() - i)); }
    std::uniform_real_distribution<float> sd(0.002f * scale, 0.03f * scale);
    std::vector<int> offs = {0};
    if (t == WType::Q5_K || t == WType::Q4_K) offs = {0, 2};
    if (t == WType::Q6_K) offs = {208};
    for (std::size_t b = 0; b < w.size() / ti.block_bytes; ++b)
        for (int o : offs) { const std::uint16_t h = f2h(sd(g)); std::memcpy(&w[b * ti.block_bytes + o], &h, 2); }
    return w;
}

const char* kname(WType t) {
    switch (t) {
        case WType::Q8_0: return "pf_gemm_q8_0";
        case WType::Q5_K: return "pf_gemm_q5_k";
        case WType::Q6_K: return "pf_gemm_q6_k";
        case WType::Q4_K: return "pf_gemm_q4_k";
        case WType::IQ4_XS: return "pf_gemm_iq4_xs";
        case WType::IQ3_XXS: return "pf_gemm_iq3_xxs";
        case WType::IQ3_S: return "pf_gemm_iq3_s";
        case WType::IQ2_XXS: return "pf_gemm_iq2_xxs";
        case WType::IQ2_XS: return "pf_gemm_iq2_xs";
        case WType::IQ2_S: return "pf_gemm_iq2_s";
    }
    return "";
}

} // namespace

// Dense WMMA GEMM for every weight type against an F64 product of the CPU dequantisation (A rounded to F16 like the kernel input).
MAAVO_TEST(prefill_gemm_dense_types) {
    PfLauncher L("prefill_gemm");
    const WType types[] = {WType::Q8_0, WType::Q5_K, WType::Q6_K, WType::Q4_K, WType::IQ4_XS, WType::IQ3_XXS, WType::IQ3_S, WType::IQ2_XXS, WType::IQ2_XS, WType::IQ2_S};
    const int M = 200, N = 260, K = 1024;   // ragged M and N on purpose
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::uint16_t> A16(std::size_t(M) * K);
    std::vector<float> Af(A16.size());
    for (std::size_t i = 0; i < A16.size(); ++i) { A16[i] = f2h(nd(g)); Af[i] = h2f(A16[i]); }
    auto dA = up(A16);
    for (WType t : types) {
        const auto& ti = wtype_info(t);
        auto w = rand_weights(t, N, K, 100 + int(t));
        auto dW = up(w);
        DeviceBuffer dC(std::size_t(M) * N * 4);
        L.launch(kname(t), dim3((M + 127) / 128, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC.as<float>(), N);
        gpu_sync();
        auto C = down<float>(dC, std::size_t(M) * N);
        const std::size_t rb = std::size_t(K / ti.block_elems) * ti.block_bytes;
        std::vector<float> wrow(K);
        std::vector<double> ref(std::size_t(M) * N);
        for (int n = 0; n < N; ++n) {
            quant::dequantize(ti.ggml_id, w.data() + n * rb, wrow.data(), K);
            for (int m = 0; m < M; ++m) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += double(Af[std::size_t(m) * K + k]) * wrow[k];
                ref[std::size_t(m) * N + n] = s;
            }
        }
        const double e = rms_rel(C.data(), ref.data(), ref.size());
        std::printf("  %-8s rms relative error %.3e\n", ti.name, e);
        CHECK(e < 1e-3);
        // M6.2: the 64-row tile variant must agree bit for bit (same k order per element)
        DeviceBuffer dC2(std::size_t(M) * N * 4);
        L.launch((std::string(kname(t)) + "_s").c_str(), dim3((M + 63) / 64, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC2.as<float>(), N);
        gpu_sync();
        auto C2 = down<float>(dC2, std::size_t(M) * N);
        CHECK(std::memcmp(C.data(), C2.data(), C.size() * 4) == 0);
        {   // M6.7: the mainloop2 kernels (pf_gemm_<type>2, 2_s) must agree bit for bit
            DeviceBuffer dC5(std::size_t(M) * N * 4), dC6(std::size_t(M) * N * 4);
            const std::string k2 = std::string(kname(t)) + "2";
            L.launch(k2.c_str(), dim3((M + 127) / 128, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC5.as<float>(), N);
            L.launch((k2 + "_s").c_str(), dim3((M + 63) / 64, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC6.as<float>(), N);
            gpu_sync();
            auto C5 = down<float>(dC5, std::size_t(M) * N), C6 = down<float>(dC6, std::size_t(M) * N);
            const bool same2 = std::memcmp(C.data(), C5.data(), C.size() * 4) == 0 && std::memcmp(C.data(), C6.data(), C.size() * 4) == 0;
            std::printf("  %-8s M6.7 mainloop2 variants (2, 2_s) bit-identical: %s\n", ti.name, same2 ? "yes" : "NO");
            CHECK(same2);
        }
        // M6.4: the deferred dequantisation variants (pf_gemm_<type>d, _s, and _sk for Q8_0 / Q5_K) must agree bit for bit
        if (t == WType::Q8_0 || t == WType::Q5_K || t == WType::Q6_K || t == WType::Q4_K || t == WType::IQ4_XS) {
            const std::string kd = std::string(kname(t)) + "d";
            DeviceBuffer dC3(std::size_t(M) * N * 4), dC4(std::size_t(M) * N * 4);
            L.launch(kd.c_str(), dim3((M + 127) / 128, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC3.as<float>(), N);
            L.launch((kd + "_s").c_str(), dim3((M + 63) / 64, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC4.as<float>(), N);
            gpu_sync();
            auto C3 = down<float>(dC3, std::size_t(M) * N), C4 = down<float>(dC4, std::size_t(M) * N);
            const bool same = std::memcmp(C.data(), C3.data(), C.size() * 4) == 0 && std::memcmp(C.data(), C4.data(), C.size() * 4) == 0;
            std::printf("  %-8s deferred dequantisation variants bit-identical: %s\n", ti.name, same ? "yes" : "NO");
            CHECK(same);
            if (t == WType::Q8_0 || t == WType::Q5_K) {   // split-K: the partial sums of 4 slices must match
                const unsigned long long ps = (unsigned long long)M * N;
                DeviceBuffer dP1(ps * 4 * 4), dP2(ps * 4 * 4), dP3(ps * 4 * 4), dP4(ps * 4 * 4), dP5(ps * 4 * 4);
                L.launch((std::string(kname(t)) + "_sk").c_str(), dim3((M + 63) / 64, (N + 127) / 128, 4), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dP1.as<float>(), N, K / 4, ps);
                L.launch((kd + "_sk").c_str(), dim3((M + 63) / 64, (N + 127) / 128, 4), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dP2.as<float>(), N, K / 4, ps);
                gpu_sync();
                L.launch((std::string(kname(t)) + "n_sk").c_str(), dim3((M + 63) / 64, (N + 127) / 128, 4), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dP3.as<float>(), N, K / 4, ps);
                L.launch((std::string(kname(t)) + "n_skx").c_str(), dim3((N + 127) / 128, (M + 63) / 64, 4), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dP4.as<float>(), N, K / 4, ps);
                L.launch((std::string(kname(t)) + "n_skx2").c_str(), dim3((N + 127) / 128, (M + 63) / 64, 4), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dP5.as<float>(), N, K / 4, ps);
                gpu_sync();
                auto P1 = down<float>(dP1, ps * 4), P2 = down<float>(dP2, ps * 4), P3 = down<float>(dP3, ps * 4), P4 = down<float>(dP4, ps * 4), P5 = down<float>(dP5, ps * 4);
                bool same = true;   // only the N valid columns of each slice are written
                for (std::size_t i = 0; i < P1.size(); ++i) same = same && std::memcmp(&P1[i], &P2[i], 4) == 0 && std::memcmp(&P1[i], &P3[i], 4) == 0 && std::memcmp(&P1[i], &P4[i], 4) == 0 && std::memcmp(&P1[i], &P5[i], 4) == 0;
                std::printf("  %-8s split-K _sk / d_sk / n_sk / n_skx (M6.5) / n_skx2 (M6.7) bit-identical: %s\n", ti.name, same ? "yes" : "NO");
                CHECK(same);
            }
        }
    }
}

namespace {
std::uint16_t f2bf(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return std::uint16_t(u >> 16);
}
float bf2f(std::uint16_t b) {
    const std::uint32_t u = std::uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
} // namespace

// F32 x F32 SGEMM (router) must match an F64 product to F32 accuracy.
MAAVO_TEST(prefill_sgemm_f32) {
    PfLauncher L("prefill_gemm");
    const int M = 150, N = 70, K = 96;
    std::mt19937 g(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> A(std::size_t(M) * K), W(std::size_t(N) * K);
    for (auto& v : A) v = nd(g);
    for (auto& v : W) v = nd(g);
    auto dA = up(A), dW = up(W);
    DeviceBuffer dC(std::size_t(M) * N * 4);
    L.launch("pf_sgemm_f32", dim3((M + 63) / 64, (N + 63) / 64), 256, nullptr, dA.as<float>(), dW.as<float>(), M, N, K, dC.as<float>(), N);
    gpu_sync();
    auto C = down<float>(dC, std::size_t(M) * N);
    std::vector<double> ref(C.size());
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(A[std::size_t(m) * K + k]) * W[std::size_t(n) * K + k];
            ref[std::size_t(m) * N + n] = s;
        }
    const double e = rms_rel(C.data(), ref.data(), ref.size());
    std::printf("  sgemm_f32 rms relative error %.3e\n", e);
    CHECK(e < 1e-5);
    {   // M6.4: pf_sgemm_f32v must be bit-identical (same fmaf chain per output)
        DeviceBuffer dC2(std::size_t(M) * N * 4);
        L.launch("pf_sgemm_f32v", dim3((M + 63) / 64, (N + 63) / 64), 256, nullptr, dA.as<float>(), dW.as<float>(), M, N, K, dC2.as<float>(), N);
        gpu_sync();
        auto C2 = down<float>(dC2, std::size_t(M) * N);
        std::size_t ndiff = 0;
        for (std::size_t i = 0; i < C.size(); ++i) ndiff += std::memcmp(&C[i], &C2[i], 4) != 0;
        std::printf("  sgemm_f32v vs sgemm_f32: %zu / %zu values differ\n", ndiff, C.size());
        CHECK(ndiff == 0);
    }
    if (std::getenv("MAAVO_PF_PERF")) {   // router shape at one 4096-token chunk
        const int Mr = 4096, Nr = 256, Kr = 2048;
        std::vector<float> Ar(std::size_t(Mr) * Kr), Wr(std::size_t(Nr) * Kr);
        for (auto& v : Ar) v = nd(g);
        for (auto& v : Wr) v = nd(g);
        auto dAr = up(Ar), dWr = up(Wr);
        DeviceBuffer dCr(std::size_t(Mr) * Nr * 4), dCr2(std::size_t(Mr) * Nr * 4);
        hipEvent_t e0, e1;
        MAAVO_HIP(hipEventCreate(&e0));
        MAAVO_HIP(hipEventCreate(&e1));
        for (int which = 0; which < 2; ++which) {
            float best = 1e9f;
            for (int r = 0; r < 10; ++r) {
                MAAVO_HIP(hipEventRecord(e0, nullptr));
                L.launch(which ? "pf_sgemm_f32v" : "pf_sgemm_f32", dim3(Mr / 64, Nr / 64), 256, nullptr, dAr.as<float>(), dWr.as<float>(), Mr, Nr, Kr, (which ? dCr2 : dCr).as<float>(), Nr);
                MAAVO_HIP(hipEventRecord(e1, nullptr));
                MAAVO_HIP(hipEventSynchronize(e1));
                float ms = 0;
                MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms);
            }
            std::printf("  perf router %dx%dx%d %s: %.3f ms (%.1f TFLOP/s)\n", Mr, Nr, Kr, which ? "pf_sgemm_f32v" : "pf_sgemm_f32", best, 2.0 * Mr * Nr * Kr / best / 1e9);
        }
        auto x = down<float>(dCr, std::size_t(Mr) * Nr), y = down<float>(dCr2, std::size_t(Mr) * Nr);
        CHECK(std::memcmp(x.data(), y.data(), x.size() * 4) == 0);
    }
}

// BF16 x BF16 WMMA GEMM (indexer / PLE key and value projections).
MAAVO_TEST(prefill_gemm_bf16) {
    PfLauncher L("prefill_gemm");
    const int M = 130, N = 200, K = 512;
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::uint16_t> A(std::size_t(M) * K), W(std::size_t(N) * K);
    for (auto& v : A) v = f2bf(nd(g));
    for (auto& v : W) v = f2bf(nd(g) * 0.05f);
    auto dA = up(A), dW = up(W);
    DeviceBuffer dC(std::size_t(M) * N * 4);
    L.launch("pf_gemm_bf16", dim3((M + 127) / 128, (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC.as<float>(), N);
    gpu_sync();
    auto C = down<float>(dC, std::size_t(M) * N);
    std::vector<double> ref(C.size());
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(bf2f(A[std::size_t(m) * K + k])) * bf2f(W[std::size_t(n) * K + k]);
            ref[std::size_t(m) * N + n] = s;
        }
    const double e = rms_rel(C.data(), ref.data(), ref.size());
    std::printf("  gemm_bf16 rms relative error %.3e\n", e);
    CHECK(e < 1e-4);
    for (const char* k2 : {"pf_gemm_bf162", "pf_gemm_bf162_s"}) {   // M6.7: mainloop2 variants, bit-identical
        const bool s64 = k2[13] == '_';
        DeviceBuffer dC2(std::size_t(M) * N * 4);
        L.launch(k2, dim3((M + (s64 ? 63 : 127)) / (s64 ? 64 : 128), (N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), K, dW.as<std::uint8_t>(), M, N, K, dC2.as<float>(), N);
        gpu_sync();
        auto C2 = down<float>(dC2, std::size_t(M) * N);
        const bool same = std::memcmp(C.data(), C2.data(), C.size() * 4) == 0;
        std::printf("  %s bit-identical to pf_gemm_bf16: %s\n", k2, same ? "yes" : "NO");
        CHECK(same);
    }
}

// Counting sort + tile table + grouped expert GEMMs (gate/up/SwiGLU and down) against an F64 reference, for several expert weight types.
MAAVO_TEST(prefill_moe_grouped) {
    PfLauncher G("prefill_gemm"), O("prefill_ops");
    const int T = 48, NE = 12, NP = T * 8;
    std::mt19937 g(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    // routing: 8 distinct experts per token among NE (skewed so some experts get many pairs, some few)
    std::vector<int> ids(NP);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pool(NE);
        for (int i = 0; i < NE; ++i) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), g);
        for (int k = 0; k < 8; ++k) ids[t * 8 + k] = pool[k];
    }
    std::vector<std::uint16_t> A16(std::size_t(T) * 2048);
    std::vector<float> Af(A16.size());
    for (std::size_t i = 0; i < A16.size(); ++i) { A16[i] = f2h(nd(g)); Af[i] = h2f(A16[i]); }
    auto dA = up(A16), dIds = up(ids);

    // --- sort
    const int maxTiles = NP / 128 + 256;
    DeviceBuffer dCnt(256 * 4), dOff(257 * 4), dTE(maxTiles * 4), dTR(maxTiles * 4), dTC(maxTiles * 4), dNT(4), dPT(NP * 4), dSP(NP * 4);
    std::vector<int> zero(256, 0);
    dCnt.upload(zero.data(), 256 * 4);
    O.launch("pf_sort_count", dim3((NP + 255) / 256), 256, nullptr, dIds.as<int>(), NP, dCnt.as<int>());
    O.launch("pf_sort_prefix", dim3(1), 256, nullptr, dCnt.as<int>(), dOff.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>());
    O.launch("pf_sort_scatter", dim3(256), 256, nullptr, dIds.as<int>(), NP, dOff.as<int>(), dPT.as<int>(), dSP.as<int>());
    gpu_sync();
    auto off = down<int>(dOff, 257);
    auto pt = down<int>(dPT, NP);
    auto sp = down<int>(dSP, NP);
    const int nt = down<int>(dNT, 1)[0];
    auto te = down<int>(dTE, nt), tr = down<int>(dTR, nt), tc = down<int>(dTC, nt);
    CHECK(off[256] == NP);
    int tiles_expected = 0;
    for (int e = 0; e < 256; ++e) tiles_expected += (off[e + 1] - off[e] + 127) / 128;
    CHECK(nt == tiles_expected);
    int rows_in_tiles = 0;
    for (int i = 0; i < nt; ++i) rows_in_tiles += tc[i];
    CHECK(rows_in_tiles == NP);
    std::vector<int> cursor(off.begin(), off.begin() + 256);   // stable order: the pair order within an expert is the original order
    for (int p = 0; p < NP; ++p) {
        const int pos = cursor[ids[p]]++;
        CHECK(sp[p] == pos);
        CHECK(pt[pos] == p / 8);
    }

    const WType types[] = {WType::IQ4_XS, WType::Q4_K, WType::Q5_K, WType::IQ3_XXS, WType::IQ3_S, WType::IQ2_XXS, WType::IQ2_XS, WType::IQ2_S};
    const char* gsuf[] = {"iq4_xs", "q4_k", "q5_k", "iq3_xxs", "iq3_s", "iq2_xxs", "iq2_xs", "iq2_s"};
    for (int ti_ = 0; ti_ < 8; ++ti_) {
        const WType t = types[ti_];
        const auto& ti = wtype_info(t);
        std::vector<std::vector<std::uint8_t>> wg(NE), wu(NE), wd(NE);
        std::vector<DeviceBuffer> dbufs;
        std::vector<unsigned long long> eptr(256 * 3, 0);
        dbufs.reserve(NE * 3);
        for (int e = 0; e < NE; ++e) {
            wg[e] = rand_weights(t, 512, 2048, 1000 + 7 * e + int(t), 0.03f);
            wu[e] = rand_weights(t, 512, 2048, 2000 + 7 * e + int(t), 0.03f);
            wd[e] = rand_weights(t, 2048, 512, 3000 + 7 * e + int(t), 0.1f);
            dbufs.push_back(up(wg[e]));
            dbufs.push_back(up(wu[e]));
            dbufs.push_back(up(wd[e]));
            for (int k = 0; k < 3; ++k) eptr[e * 3 + k] = reinterpret_cast<unsigned long long>(dbufs[e * 3 + k].as<std::uint8_t>());
        }
        auto dEp = up(eptr);
        DeviceBuffer dH(std::size_t(NP) * 512 * 2), dY(std::size_t(NP) * 2048 * 2);   // F16, y / 8
        const std::string kgu = std::string("pf_moe_gu_") + gsuf[ti_], kdn = std::string("pf_moe_dn_") + gsuf[ti_];
        G.launch(kgu.c_str(), dim3(maxTiles, 8), 256, nullptr, dA.as<std::uint16_t>(), dPT.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                 dEp.as<unsigned long long>(), dH.as<std::uint16_t>());
        G.launch(kdn.c_str(), dim3(maxTiles, 16), 256, nullptr, dH.as<std::uint16_t>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                 dEp.as<unsigned long long>(), dY.as<std::uint16_t>(), 0, 2048);
        gpu_sync();
        auto H = down<std::uint16_t>(dH, std::size_t(NP) * 512);
        std::vector<float> Y(std::size_t(NP) * 2048);
        {
            auto Y16 = down<std::uint16_t>(dY, Y.size());
            for (std::size_t i = 0; i < Y.size(); ++i) Y[i] = h2f(Y16[i]) * 8.0f;
        }

        // CPU reference (dequantised experts, F64 accumulation)
        const std::size_t rbg = std::size_t(2048 / ti.block_elems) * ti.block_bytes, rbd = std::size_t(512 / ti.block_elems) * ti.block_bytes;
        std::vector<std::vector<float>> dg(NE), du(NE), dd(NE);
        for (int e = 0; e < NE; ++e) {
            dg[e].resize(512 * 2048); du[e].resize(512 * 2048); dd[e].resize(2048 * 512);
            for (int r = 0; r < 512; ++r) {
                quant::dequantize(ti.ggml_id, wg[e].data() + r * rbg, &dg[e][r * 2048], 2048);
                quant::dequantize(ti.ggml_id, wu[e].data() + r * rbg, &du[e][r * 2048], 2048);
            }
            for (int r = 0; r < 2048; ++r) quant::dequantize(ti.ggml_id, wd[e].data() + r * rbd, &dd[e][r * 512], 512);
        }
        std::vector<float> Hg(std::size_t(NP) * 512);
        std::vector<double> Hr(Hg.size()), Yr(std::size_t(NP) * 2048);
        for (int p = 0; p < NP; ++p) {
            const int e = ids[p], tk = p / 8, row = sp[p];
            for (int n = 0; n < 512; ++n) {
                double gs = 0, us = 0;
                for (int k = 0; k < 2048; ++k) { gs += double(Af[std::size_t(tk) * 2048 + k]) * dg[e][n * 2048 + k]; us += double(Af[std::size_t(tk) * 2048 + k]) * du[e][n * 2048 + k]; }
                Hr[std::size_t(row) * 512 + n] = gs / (1.0 + std::exp(-gs)) * us;
                Hg[std::size_t(row) * 512 + n] = h2f(H[std::size_t(row) * 512 + n]);
            }
            for (int n = 0; n < 2048; ++n) {
                double s = 0;
                for (int k = 0; k < 512; ++k) s += double(Hg[std::size_t(row) * 512 + k]) * dd[e][n * 512 + k];
                Yr[std::size_t(row) * 2048 + n] = s;
            }
        }
        for (const char* var : {"d", "2"}) {   // M6.4: deferred dequantisation (<type>d), M6.7: mainloop2 (<type>2) kernels must be bit-identical
            if (var[0] == 'd' && t != WType::IQ4_XS && t != WType::Q4_K && t != WType::Q5_K) continue;
            DeviceBuffer dH2(std::size_t(NP) * 512 * 2), dY2(std::size_t(NP) * 2048 * 2);
            const std::string kgu2 = kgu + var, kdn2 = kdn + var;
            G.launch(kgu2.c_str(), dim3(maxTiles, 8), 256, nullptr, dA.as<std::uint16_t>(), dPT.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                     dEp.as<unsigned long long>(), dH2.as<std::uint16_t>());
            G.launch(kdn2.c_str(), dim3(maxTiles, 16), 256, nullptr, dH.as<std::uint16_t>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                     dEp.as<unsigned long long>(), dY2.as<std::uint16_t>(), 0, 2048);
            gpu_sync();
            auto H2 = down<std::uint16_t>(dH2, std::size_t(NP) * 512), Y1 = down<std::uint16_t>(dY, std::size_t(NP) * 2048), Y2 = down<std::uint16_t>(dY2, std::size_t(NP) * 2048);
            std::size_t dh = 0, dy = 0;
            for (std::size_t i = 0; i < H2.size(); ++i) dh += H2[i] != H[i];
            for (std::size_t i = 0; i < Y2.size(); ++i) dy += Y2[i] != Y1[i];
            std::printf("  moe %s%s vs %s: %zu / %zu h and %zu / %zu y values differ\n", gsuf[ti_], var, gsuf[ti_], dh, H2.size(), dy, Y2.size());
            CHECK(dh == 0);
            CHECK(dy == 0);
        }
        const double eh = rms_rel(Hg.data(), Hr.data(), Hr.size()), ey = rms_rel(Y.data(), Yr.data(), Yr.size());
        std::printf("  moe %-8s h rms rel %.3e  y rms rel %.3e\n", ti.name, eh, ey);
        CHECK(eh < 2e-3);
        CHECK(ey < 1e-3);
    }
}

// WMMA attention vs the FMA attention kernel (same inputs): sparse selection (512 blocks) + tail at a late position, and an all-cells case at an early one.
MAAVO_TEST(prefill_qsa_attn_wmma_vs_fma) {
    PfLauncher O("prefill_ops");
    for (int pos0 : {3, 5001, 5002, 5003}) {
        const int T = pos0 == 5002 ? 7 : 6, ctx = pos0 + T + 8, nblk_total = (pos0 + T) / 4;
        std::mt19937 g(77 + pos0);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> Qn(std::size_t(T) * 4096), Qf(std::size_t(T) * 8192);
        for (auto& v : Qn) v = nd(g) * 0.5f;
        for (auto& v : Qf) v = nd(g);
        std::vector<std::uint16_t> Kc(std::size_t(ctx) * 512), Vc(Kc.size());
        for (auto& v : Kc) v = f2h(nd(g) * 0.5f);
        for (auto& v : Vc) v = f2h(nd(g));
        const int top = 512, stride = 528;
        std::vector<int> sel(std::size_t(T) * stride, 0), nsel(T);
        for (int t = 0; t < T; ++t) {
            const int nv = (pos0 + t + 1) / 4;
            std::vector<int> all(nv);
            for (int i = 0; i < nv; ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), g);
            const int n = std::min(nv, top);
            all.resize(n);
            std::sort(all.begin(), all.end());
            for (int i = 0; i < n; ++i) sel[std::size_t(t) * stride + i] = all[i];
            nsel[t] = n;
        }
        (void)nblk_total;
        auto dQn = up(Qn), dQf = up(Qf), dK = up(Kc), dV = up(Vc), dSel = up(sel), dN = up(nsel);
        DeviceBuffer o1(std::size_t(T) * 4096 * 2), o2(std::size_t(T) * 4096 * 2);
        for (int w = 0; w < 2; ++w)
            O.launch(w ? "pf_qsa_attn_w" : "pf_qsa_attn", dim3(T, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dSel.as<int>(), stride,
                     dN.as<int>(), (w ? o2 : o1).as<std::uint16_t>(), pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
        gpu_sync();
        auto a = down<std::uint16_t>(o1, std::size_t(T) * 4096), b = down<std::uint16_t>(o2, std::size_t(T) * 4096);
        std::vector<float> af(a.size());
        std::vector<double> bd(b.size());
        for (std::size_t i = 0; i < a.size(); ++i) { af[i] = h2f(a[i]); bd[i] = h2f(b[i]); }
        const double e = rms_rel(af.data(), bd.data(), af.size());
        std::printf("  pos0 %d: wmma vs fma rms relative %.3e\n", pos0, e);
        CHECK(e < 5e-3);
        // M6.3: multi-token kernels (union of the selections of QT tokens) against the same FMA reference
        for (int qt : {2, 4}) {
            const int ntile = (T + qt - 1) / qt, ubs = qt * 513;
            DeviceBuffer dub(std::size_t(ntile) * ubs * 4), dnub(std::size_t(ntile) * 4), o3(std::size_t(T) * 4096 * 2);
            O.launch(qt == 2 ? "pf_qsa_union_q2" : "pf_qsa_union_q4", dim3(ntile), 256, nullptr, dSel.as<int>(), stride, dN.as<int>(), T, pos0, dub.as<unsigned>(), ubs, dnub.as<int>());
            O.launch(qt == 2 ? "pf_qsa_attn_q2" : "pf_qsa_attn_q4", dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs,
                     dnub.as<int>(), o3.as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
            gpu_sync();
            auto c = down<std::uint16_t>(o3, std::size_t(T) * 4096);
            std::vector<double> cd(c.size());
            for (std::size_t i = 0; i < c.size(); ++i) cd[i] = h2f(c[i]);
            const double e3 = rms_rel(af.data(), cd.data(), af.size());
            std::printf("  pos0 %d T %d: QT=%d union kernel vs fma rms relative %.3e\n", pos0, T, qt, e3);
            CHECK(e3 < 5e-3);
            if (qt == 2) {   // M6.5: wave-split pair kernel on the same union lists
                DeviceBuffer o4(std::size_t(T) * 4096 * 2), o5(std::size_t(T) * 4096 * 2);
                for (int rep = 0; rep < 2; ++rep)
                    O.launch("pf_qsa_attn_q2s", dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs,
                             dnub.as<int>(), (rep ? o5 : o4).as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
                gpu_sync();
                auto d4 = down<std::uint16_t>(o4, std::size_t(T) * 4096), d5 = down<std::uint16_t>(o5, std::size_t(T) * 4096);
                std::vector<double> dd(d4.size());
                for (std::size_t i = 0; i < d4.size(); ++i) dd[i] = h2f(d4[i]);
                const double e4 = rms_rel(af.data(), dd.data(), af.size());
                std::printf("  pos0 %d T %d: q2s wave-split kernel vs fma rms relative %.3e, repeat identical %d\n", pos0, T, e4, int(d4 == d5));
                CHECK(e4 < 5e-3);
                CHECK(d4 == d5);
                for (const char* kn : {"pf_qsa_attn_q2p"}) {   // M6.8: the pipelined LDS-lean kernel (F16 cache fixed at compile time) must equal q2s bit for bit
                    DeviceBuffer o8(std::size_t(T) * 4096 * 2);
                    O.launch(kn, dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs,
                             dnub.as<int>(), o8.as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
                    gpu_sync();
                    const bool same = down<std::uint16_t>(o8, std::size_t(T) * 4096) == d4;
                    std::printf("  pos0 %d T %d: %s identical to q2s %d\n", pos0, T, kn, int(same));
                    CHECK(same);
                }
                // int8 KV cache (M7.1 layout: int8 rows, one F16 scale per row and KV head): q2s against q2 on the same int8 cache
                std::vector<std::int8_t> K8(Kc.size()), V8(Vc.size());
                std::vector<std::uint16_t> Ksc(std::size_t(ctx) * 2), Vsc(Ksc.size());
                for (int rr = 0; rr < ctx; ++rr)
                    for (int gg = 0; gg < 2; ++gg)
                        for (int kvv = 0; kvv < 2; ++kvv) {
                            const auto& src = kvv ? Vc : Kc;
                            float mx = 0.f;
                            for (int d = 0; d < 256; ++d) mx = std::max(mx, std::fabs(h2f(src[std::size_t(rr) * 512 + gg * 256 + d])));
                            const std::uint16_t sc16 = f2h(mx > 0.f ? mx / 127.f : 1.f);
                            const float sc = h2f(sc16);
                            (kvv ? Vsc : Ksc)[std::size_t(rr) * 2 + gg] = sc16;
                            for (int d = 0; d < 256; ++d)
                                (kvv ? V8 : K8)[std::size_t(rr) * 512 + gg * 256 + d] = static_cast<std::int8_t>(std::lround(std::clamp(h2f(src[std::size_t(rr) * 512 + gg * 256 + d]) / sc, -127.f, 127.f)));
                        }
                auto dK8 = up(K8), dV8 = up(V8), dKs = up(Ksc), dVs = up(Vsc);
                DeviceBuffer o6(std::size_t(T) * 4096 * 2), o7(std::size_t(T) * 4096 * 2);
                for (int kq = 0; kq < 2; ++kq)
                    O.launch(kq ? "pf_qsa_attn_q2s" : "pf_qsa_attn_q2", dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), static_cast<const void*>(dK8.as<std::int8_t>()),
                             static_cast<const void*>(dV8.as<std::int8_t>()), dub.as<unsigned>(), ubs, dnub.as<int>(), (kq ? o7 : o6).as<std::uint16_t>(), T, pos0, 1.0f / 16.0f,
                             static_cast<const void*>(dKs.as<std::uint16_t>()), static_cast<const void*>(dVs.as<std::uint16_t>()), 1);
                gpu_sync();
                auto d6 = down<std::uint16_t>(o6, std::size_t(T) * 4096), d7 = down<std::uint16_t>(o7, std::size_t(T) * 4096);
                std::vector<float> f6(d6.size());
                std::vector<double> f7(d7.size());
                for (std::size_t i = 0; i < d6.size(); ++i) { f6[i] = h2f(d6[i]); f7[i] = h2f(d7[i]); }
                const double e7 = rms_rel(f6.data(), f7.data(), f6.size());
                std::printf("  pos0 %d T %d: int8 KV q2s vs q2 rms relative %.3e\n", pos0, T, e7);
                CHECK(e7 < 5e-3);
                for (const char* kn : {"pf_qsa_attn_q2p8"}) {   // M6.8: the int8 pipelined kernel must equal int8 q2s bit for bit
                    DeviceBuffer o9(std::size_t(T) * 4096 * 2);
                    O.launch(kn, dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), static_cast<const void*>(dK8.as<std::int8_t>()),
                             static_cast<const void*>(dV8.as<std::int8_t>()), dub.as<unsigned>(), ubs, dnub.as<int>(), o9.as<std::uint16_t>(), T, pos0, 1.0f / 16.0f,
                             static_cast<const void*>(dKs.as<std::uint16_t>()), static_cast<const void*>(dVs.as<std::uint16_t>()), 1);
                    gpu_sync();
                    const bool same = down<std::uint16_t>(o9, std::size_t(T) * 4096) == d7;
                    std::printf("  pos0 %d T %d: int8 %s identical to q2s %d\n", pos0, T, kn, int(same));
                    CHECK(same);
                }
            }
        }
    }
}

// GDN scan against the CPU recurrence (one head's worth of columns checked), including the state out.
MAAVO_TEST(prefill_gdn_scan) {
    PfLauncher O("prefill_ops");
    const int T = 37, D = 128;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> u(std::size_t(T) * 8192), beta(T * 32), gdec(T * 32), S(std::size_t(32) * D * D);
    for (auto& v : u) v = nd(g) * 0.3f;
    for (int t = 0; t < T; ++t) {   // q and k rows are L2-normalised in the real pipeline
        for (int h = 0; h < 32; ++h) {
            float* x = &u[std::size_t(t) * 8192 + (h < 16 ? h * D : 2048 + (h - 16) * D)];
            double s = 0;
            for (int i = 0; i < D; ++i) s += x[i] * x[i];
            for (int i = 0; i < D; ++i) x[i] = float(x[i] / std::sqrt(s));
        }
    }
    for (auto& v : beta) v = ud(g);
    for (auto& v : gdec) v = -ud(g) * 0.5f;
    for (auto& v : S) v = nd(g) * 0.05f;
    auto dU = up(u), dB = up(beta), dG = up(gdec), dS = up(S);
    DeviceBuffer dSo(S.size() * 4), dO(std::size_t(T) * 4096 * 4);
    O.launch("pf_gdn_scan", dim3(64), 128, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T);
    gpu_sync();
    auto So = down<float>(dSo, S.size());
    auto Oo = down<float>(dO, std::size_t(T) * 4096);
    {   // M6.4: pf_gdn_scan2 (pipelined loads) must be bit-identical, for every T up to 37 (partial batches)
        DeviceBuffer dSo2(S.size() * 4), dO2(std::size_t(T) * 4096 * 4), dSo1(S.size() * 4), dO1(std::size_t(T) * 4096 * 4);
        long diff = 0;
        for (int Tn : {1, 15, 16, 17, 33, 37}) {
            O.launch("pf_gdn_scan", dim3(64), 128, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo1.as<float>(), dO1.as<float>(), Tn);
            O.launch("pf_gdn_scan2", dim3(64), 128, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo2.as<float>(), dO2.as<float>(), Tn);
            gpu_sync();
            auto a1 = down<float>(dSo1, S.size()), a2 = down<float>(dSo2, S.size());
            auto b1 = down<float>(dO1, std::size_t(Tn) * 4096), b2 = down<float>(dO2, std::size_t(Tn) * 4096);
            diff += std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0;
            diff += std::memcmp(b1.data(), b2.data(), b1.size() * 4) != 0;
        }
        std::printf("  pf_gdn_scan2 vs pf_gdn_scan: %ld of 12 buffers differ (bitwise)\n", diff);
        CHECK(diff == 0);
        // M6.5: pf_gdn_scan3_k<KS>: k2 bit-identical to pf_gdn_scan, k4 (other summation order) within rounding
        for (int ks : {2, 4}) {
            const std::string kn = "pf_gdn_scan3_k" + std::to_string(ks);
            long d3 = 0;
            double worst = 0;
            for (int Tn : {1, 15, 16, 17, 33, 37}) {
                O.launch("pf_gdn_scan", dim3(64), 128, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo1.as<float>(), dO1.as<float>(), Tn);
                O.launch(kn.c_str(), dim3(64), 64 * ks, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo2.as<float>(), dO2.as<float>(), Tn);
                gpu_sync();
                auto a1 = down<float>(dSo1, S.size()), a2 = down<float>(dSo2, S.size());
                auto b1 = down<float>(dO1, std::size_t(Tn) * 4096), b2 = down<float>(dO2, std::size_t(Tn) * 4096);
                d3 += std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0;
                d3 += std::memcmp(b1.data(), b2.data(), b1.size() * 4) != 0;
                worst = std::max({worst, rms_rel_f(a1.data(), a2.data(), a1.size()), rms_rel_f(b1.data(), b2.data(), b1.size())});
            }
            std::printf("  %s vs pf_gdn_scan: %ld of 12 buffers differ (bitwise), worst rms relative %.3e\n", kn.c_str(), d3, worst);
            if (ks == 2) CHECK(d3 == 0);
            CHECK(worst < 1e-5);
        }
    }
    std::vector<double> refS, refO;
    std::vector<float> gotS, gotO;
    for (int j : {0, 7, 31}) {
        const int kh = j & 15;
        for (int c : {0, 63, 64, 127}) {
            std::vector<double> r(D);
            for (int i = 0; i < D; ++i) r[i] = S[(std::size_t(j) * D + c) * D + i];
            for (int t = 0; t < T; ++t) {
                const float* q = &u[std::size_t(t) * 8192 + kh * D];
                const float* k = &u[std::size_t(t) * 8192 + 2048 + kh * D];
                const double vc = u[std::size_t(t) * 8192 + 4096 + j * D + c], dec = std::exp(double(gdec[t * 32 + j]));
                double dot = 0;
                for (int i = 0; i < D; ++i) { r[i] *= dec; dot += r[i] * k[i]; }
                const double delta = (vc - dot) * beta[t * 32 + j];
                double o = 0;
                for (int i = 0; i < D; ++i) { r[i] += k[i] * delta; o += r[i] * q[i]; }
                refO.push_back(o / std::sqrt(double(D)));
                gotO.push_back(Oo[std::size_t(t) * 4096 + j * D + c]);
            }
            for (int i = 0; i < D; ++i) { refS.push_back(r[i]); gotS.push_back(So[(std::size_t(j) * D + c) * D + i]); }
        }
    }
    const double eo = rms_rel(gotO.data(), refO.data(), refO.size()), es = rms_rel(gotS.data(), refS.data(), refS.size());
    std::printf("  gdn scan: output rms relative %.3e, state rms relative %.3e\n", eo, es);
    CHECK(eo < 1e-5);
    CHECK(es < 1e-5);
}

// M6.6b: chunked GDN (pf_gdn_c1 + pf_gdn_c2) against the F64 recurrence (all columns of 4 heads, state and output), against pf_gdn_scan3_k4 (all heads),
// determinism, in-place state, and the alignment rule: a run cut at a multiple of 64 positions gives the same bits as one uninterrupted run.
namespace {
struct GdnChunked {
    PfLauncher& O;
    DeviceBuffer kh, kt, qh, tm, pm, gs;
    explicit GdnChunked(PfLauncher& o, int Tmax) : O(o) {
        const std::size_t nch = (Tmax + 126) / 64;
        kh = DeviceBuffer(nch * 16 * 64 * 128 * 2);
        kt = DeviceBuffer(nch * 16 * 64 * 128 * 2);
        qh = DeviceBuffer(nch * 16 * 64 * 128 * 2);
        tm = DeviceBuffer(nch * 32 * 10 * 256 * 2);
        pm = DeviceBuffer(nch * 32 * 10 * 256 * 2);
        gs = DeviceBuffer(nch * 32 * 192 * 4);
    }
    // u, beta, gdec point at the first token of the call; pos0 = absolute position of that token
    void run(const float* u, const float* beta, const float* gdec, const float* Sin, float* Sout, float* o, int T, int pos0, float* Smid = nullptr, int mid_rows = 0) {
        const int a0 = pos0 & 63, nch = (a0 + T + 63) >> 6;
        O.launch("pf_gdn_c1", dim3(16, nch), 256, nullptr, u, beta, gdec, T, a0, kh.as<std::uint16_t>(), kt.as<std::uint16_t>(), qh.as<std::uint16_t>(), tm.as<std::uint16_t>(), pm.as<std::uint16_t>(), gs.as<float>());
        O.launch("pf_gdn_c2", dim3(128), 128, nullptr, u, static_cast<const std::uint16_t*>(kh.as<std::uint16_t>()), static_cast<const std::uint16_t*>(kt.as<std::uint16_t>()), static_cast<const std::uint16_t*>(qh.as<std::uint16_t>()),
                 static_cast<const std::uint16_t*>(tm.as<std::uint16_t>()), static_cast<const std::uint16_t*>(pm.as<std::uint16_t>()), static_cast<const float*>(gs.as<float>()), Sin, Sout, o, T, a0, nch, Smid, Smid ? (a0 + mid_rows - 1) >> 6 : -1);
    }
};
}

MAAVO_TEST(prefill_gdn_chunked) {
    PfLauncher O("prefill_ops");
    const int D = 128, TM = 300;
    for (int strong = 0; strong < 2; ++strong) {   // decay exponents in [-0.5, 0] and in [-5, 0] (most of a sub-chunk's gammas underflow in the second)
        std::mt19937 g(7 + strong);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> ud(0.f, 1.f);
        std::vector<float> u(std::size_t(TM) * 8192), beta(TM * 32), gdec(TM * 32), S(std::size_t(32) * D * D);
        for (auto& v : u) v = nd(g) * 0.3f;
        for (int t = 0; t < TM; ++t)
            for (int h = 0; h < 32; ++h) {
                float* x = &u[std::size_t(t) * 8192 + (h < 16 ? h * D : 2048 + (h - 16) * D)];
                double s = 0;
                for (int i = 0; i < D; ++i) s += x[i] * x[i];
                for (int i = 0; i < D; ++i) x[i] = float(x[i] / std::sqrt(s));
            }
        for (auto& v : beta) v = ud(g);
        for (auto& v : gdec) v = -ud(g) * (strong ? 5.f : 0.5f);
        for (auto& v : S) v = nd(g) * 0.05f;
        auto dU = up(u), dB = up(beta), dG = up(gdec), dS = up(S);
        DeviceBuffer dSo(S.size() * 4), dO(std::size_t(TM) * 4096 * 4), dSo2(S.size() * 4), dO2(std::size_t(TM) * 4096 * 4);
        GdnChunked C(O, TM);
        double worst_ref_o = 0, worst_ref_s = 0, worst_k4 = 0;
        for (auto [T, pos0] : std::vector<std::pair<int, int>>{{1, 0}, {1, 77}, {37, 0}, {64, 64}, {100, 13}, {200, 63}, {300, 5}}) {
            C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T, pos0);
            O.launch("pf_gdn_scan3_k4", dim3(64), 256, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo2.as<float>(), dO2.as<float>(), T);
            gpu_sync();
            auto So = down<float>(dSo, S.size()), Oo = down<float>(dO, std::size_t(T) * 4096);
            auto Sk = down<float>(dSo2, S.size()), Ok = down<float>(dO2, std::size_t(T) * 4096);
            worst_k4 = std::max({worst_k4, rms_rel_f(So.data(), Sk.data(), S.size()), rms_rel_f(Oo.data(), Ok.data(), Oo.size())});
            std::vector<double> refS, refO;
            std::vector<float> gotS, gotO;
            for (int j : {0, 5, 16, 31}) {
                const int kh = j & 15;
                for (int c = 0; c < D; ++c) {
                    std::vector<double> r(D);
                    for (int i = 0; i < D; ++i) r[i] = S[(std::size_t(j) * D + c) * D + i];
                    for (int t = 0; t < T; ++t) {
                        const float* q = &u[std::size_t(t) * 8192 + kh * D];
                        const float* k = &u[std::size_t(t) * 8192 + 2048 + kh * D];
                        const double vc = u[std::size_t(t) * 8192 + 4096 + j * D + c], dec = std::exp(double(gdec[t * 32 + j]));
                        double dot = 0;
                        for (int i = 0; i < D; ++i) { r[i] *= dec; dot += r[i] * k[i]; }
                        const double delta = (vc - dot) * beta[t * 32 + j];
                        double ov = 0;
                        for (int i = 0; i < D; ++i) { r[i] += k[i] * delta; ov += r[i] * q[i]; }
                        refO.push_back(ov / std::sqrt(double(D)));
                        gotO.push_back(Oo[std::size_t(t) * 4096 + j * D + c]);
                    }
                    for (int i = 0; i < D; ++i) { refS.push_back(r[i]); gotS.push_back(So[(std::size_t(j) * D + c) * D + i]); }
                }
            }
            const double eo = rms_rel(gotO.data(), refO.data(), refO.size()), es = rms_rel(gotS.data(), refS.data(), refS.size());
            std::printf("  %s decay, T %d at pos0 %d: output rms relative %.3e, state %.3e (F64 reference)\n", strong ? "strong" : "weak", T, pos0, eo, es);
            worst_ref_o = std::max(worst_ref_o, eo);
            worst_ref_s = std::max(worst_ref_s, es);
        }
        std::printf("  %s decay: worst against F64 output %.3e, state %.3e; worst against pf_gdn_scan3_k4 %.3e\n", strong ? "strong" : "weak", worst_ref_o, worst_ref_s, worst_k4);
        CHECK(worst_ref_o < 2e-3);
        CHECK(worst_ref_s < 2e-3);
        // determinism, in place, aligned and unaligned cuts (T = 300 from pos0 = 0)
        const int T = 300;
        C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T, 0);
        gpu_sync();
        const auto S1 = down<float>(dSo, S.size()), O1 = down<float>(dO, std::size_t(T) * 4096);
        C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T, 0);
        gpu_sync();
        const bool det = down<float>(dSo, S.size()) == S1 && down<float>(dO, std::size_t(T) * 4096) == O1;
        DeviceBuffer dSi(S.size() * 4);
        dSi.upload(S.data(), S.size() * 4);
        C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dSi.as<float>(), dSi.as<float>(), dO.as<float>(), T, 0);
        gpu_sync();
        const bool inpl = down<float>(dSi, S.size()) == S1 && down<float>(dO, std::size_t(T) * 4096) == O1;
        auto cut = [&](int c1) {   // [0, c1) then [c1, T): state, outputs
            DeviceBuffer dm(S.size() * 4);
            C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dm.as<float>(), dO.as<float>(), c1, 0);
            C.run(dU.as<float>() + std::size_t(c1) * 8192, dB.as<float>() + c1 * 32, dG.as<float>() + c1 * 32, dm.as<float>(), dSo.as<float>(), dO.as<float>() + std::size_t(c1) * 4096, T - c1, c1);
            gpu_sync();
            const auto s2 = down<float>(dSo, S.size()), o2 = down<float>(dO, std::size_t(T) * 4096);
            std::size_t ds = 0, dout = 0;
            for (std::size_t i = 0; i < s2.size(); ++i) ds += std::memcmp(&s2[i], &S1[i], 4) != 0;
            for (std::size_t i = 0; i < o2.size(); ++i) dout += std::memcmp(&o2[i], &O1[i], 4) != 0;
            std::printf("  cut at %d: %zu state and %zu output values differ from one run (bitwise; rms relative %.3e / %.3e)\n", c1, ds, dout, rms_rel_f(s2.data(), S1.data(), s2.size()),
                        rms_rel_f(o2.data(), O1.data(), o2.size()));
            return ds + dout;
        };
        // M6.6c: the state recorded inside a call after sub-chunk c is bitwise the state of a call that ends there
        std::size_t dmid = 0;
        for (int mr : {128, 192}) {
            DeviceBuffer dmid_buf(S.size() * 4), dend(S.size() * 4);
            C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T, 0, dmid_buf.as<float>(), mr);
            C.run(dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dend.as<float>(), dO.as<float>(), mr, 0);
            gpu_sync();
            const auto sm = down<float>(dmid_buf, S.size()), se = down<float>(dend, S.size());
            for (std::size_t i = 0; i < sm.size(); ++i) dmid += std::memcmp(&sm[i], &se[i], 4) != 0;
        }
        std::printf("  mid-call state record: %zu values differ from a call ending there\n", dmid);
        CHECK(dmid == 0);
        const std::size_t d128 = cut(128), d192 = cut(192);
        cut(138);
        std::printf("  deterministic %d, in place %d\n", int(det), int(inpl));
        CHECK(det);
        CHECK(inpl);
        CHECK(d128 == 0);
        CHECK(d192 == 0);
    }
}

// M6.3 micro benchmark (MAAVO_PF_PERF=1): GDN scan of one 2048-token chunk.
MAAVO_TEST(prefill_perf_scan) {
    if (!std::getenv("MAAVO_PF_PERF")) { std::printf("  skipped (MAAVO_PF_PERF not set)\n"); return; }
    PfLauncher O("prefill_ops");
    const int T = 4096, D = 128;   // M6.4: the production chunk (u is 128 MB, larger than the MALL)
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> u(std::size_t(T) * 8192), beta(T * 32), gdec(T * 32), S(std::size_t(32) * D * D);
    for (auto& v : u) v = nd(g) * 0.3f;
    for (auto& v : beta) v = ud(g);
    for (auto& v : gdec) v = -ud(g) * 0.5f;
    for (auto& v : S) v = nd(g) * 0.05f;
    auto dU = up(u), dB = up(beta), dG = up(gdec), dS = up(S);
    DeviceBuffer dSo(S.size() * 4), dO(std::size_t(T) * 4096 * 4);
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    for (int variant = 0; variant < 4; ++variant) {
        const char* names[] = {"pf_gdn_scan", "pf_gdn_scan2", "pf_gdn_scan3_k2", "pf_gdn_scan3_k4"};
        const int nthr[] = {128, 128, 128, 256};
        float best = 1e9f;
        for (int rep = 0; rep < 20; ++rep) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            O.launch(names[variant], dim3(64), nthr[variant], nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<float>(), T);
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        std::printf("  scan variant %d (%s): best of 20 = %.3f ms per %d-token chunk\n", variant, names[variant], best, T);
    }
    {   // M6.6b: chunked scan, the two kernels separately and together (pos0 = 0 and pos0 = 13)
        GdnChunked Cg(O, T);
        for (int pos0 : {0, 13}) {
            const int a0 = pos0 & 63, nch = (a0 + T + 63) >> 6;
            float b1 = 1e9f, b2 = 1e9f, b12 = 1e9f;
            hipEvent_t e2;
            MAAVO_HIP(hipEventCreate(&e2));
            for (int rep = 0; rep < 20; ++rep) {
                MAAVO_HIP(hipEventRecord(e0, nullptr));
                O.launch("pf_gdn_c1", dim3(16, nch), 256, nullptr, dU.as<float>(), dB.as<float>(), dG.as<float>(), T, a0, Cg.kh.as<std::uint16_t>(), Cg.kt.as<std::uint16_t>(), Cg.qh.as<std::uint16_t>(), Cg.tm.as<std::uint16_t>(),
                         Cg.pm.as<std::uint16_t>(), Cg.gs.as<float>());
                MAAVO_HIP(hipEventRecord(e1, nullptr));
                O.launch("pf_gdn_c2", dim3(128), 128, nullptr, dU.as<float>(), static_cast<const std::uint16_t*>(Cg.kh.as<std::uint16_t>()), static_cast<const std::uint16_t*>(Cg.kt.as<std::uint16_t>()), static_cast<const std::uint16_t*>(Cg.qh.as<std::uint16_t>()),
                         static_cast<const std::uint16_t*>(Cg.tm.as<std::uint16_t>()), static_cast<const std::uint16_t*>(Cg.pm.as<std::uint16_t>()), static_cast<const float*>(Cg.gs.as<float>()),
                         static_cast<const float*>(dS.as<float>()), dSo.as<float>(), dO.as<float>(), T, a0, nch, static_cast<float*>(nullptr), -1);
                MAAVO_HIP(hipEventRecord(e2, nullptr));
                MAAVO_HIP(hipEventSynchronize(e2));
                float m1 = 0, m2 = 0, m12 = 0;
                MAAVO_HIP(hipEventElapsedTime(&m1, e0, e1));
                MAAVO_HIP(hipEventElapsedTime(&m2, e1, e2));
                MAAVO_HIP(hipEventElapsedTime(&m12, e0, e2));
                b1 = std::min(b1, m1);
                b2 = std::min(b2, m2);
                b12 = std::min(b12, m12);
            }
            MAAVO_HIP(hipEventDestroy(e2));
            std::printf("  chunked (pf_gdn_c1 + pf_gdn_c2), pos0 %d: best of 20: c1 %.3f ms, c2 %.3f ms, both %.3f ms per %d-token chunk\n", pos0, b1, b2, b12, T);
        }
    }
}


// ---- M6.2: the parts M6.1 covered only end to end ---------------------------------------------------------------------------------------------------------
namespace {
std::vector<float> from_h(const std::vector<std::uint16_t>& v) { std::vector<float> o(v.size()); for (std::size_t i = 0; i < v.size(); ++i) o[i] = h2f(v[i]); return o; }
std::vector<float> from_bf(const std::vector<std::uint16_t>& v) { std::vector<float> o(v.size()); for (std::size_t i = 0; i < v.size(); ++i) o[i] = bf2f(v[i]); return o; }
}

// hc norm / low-rank activation / mix / combine (spec 3.4) against the formulas of cpu::ref::hc_mix / hc_combine.
MAAVO_TEST(prefill_hc_ops) {
    PfLauncher O("prefill_ops");
    const int T = 37, E = 2048, HD = 8192;
    const float eps = 1e-6f;
    auto H = rnd(std::size_t(T) * HD, 1, 2.f, 0.1f), gamma = pos_rnd(HD, 2, 0.5f, 1.5f), z = rnd(std::size_t(T) * 260, 3, 2.f), gate = rnd(std::size_t(T) * HD, 4, 2.f), y = rnd(std::size_t(T) * E, 5);
    auto dH = up(H), dg = up(gamma), dz = up(z), dgate = up(gate), dy = up(y);
    DeviceBuffer dxn(std::size_t(T) * HD * 2), dlo(std::size_t(T) * 256 * 2), dinj(std::size_t(T) * 4 * 4), da32(std::size_t(T) * E * 4), da16(std::size_t(T) * E * 2), dabf(std::size_t(T) * E * 2);
    O.launch("pf_hc_norm", dim3((T * 4 + 7) / 8), 256, nullptr, dH.as<float>(), dg.as<float>(), dxn.as<std::uint16_t>(), eps, T * 4, static_cast<float*>(nullptr));
    O.launch("pf_hc_lo", dim3(T), 256, nullptr, dz.as<float>(), 260, 260, dlo.as<std::uint16_t>(), dinj.as<float>(), 1, 0ull);
    O.launch("pf_hc_mix", dim3(T), 256, nullptr, dH.as<float>(), dg.as<float>(), dgate.as<float>(), eps, da32.as<float>(), da16.as<std::uint16_t>(), dabf.as<std::uint16_t>());
    DeviceBuffer dHc(std::size_t(T) * HD * 4);
    dHc.upload(H.data(), H.size() * 4);
    O.launch("pf_combine", dim3(T), 256, nullptr, dHc.as<float>(), dy.as<float>(), dinj.as<float>());
    gpu_sync();
    auto xn = from_h(down<std::uint16_t>(dxn, std::size_t(T) * HD)), lo = from_h(down<std::uint16_t>(dlo, std::size_t(T) * 256));
    auto inj = down<float>(dinj, std::size_t(T) * 4), a32 = down<float>(da32, std::size_t(T) * E);
    auto a16 = from_h(down<std::uint16_t>(da16, std::size_t(T) * E)), abf = from_bf(down<std::uint16_t>(dabf, std::size_t(T) * E)), Hc = down<float>(dHc, std::size_t(T) * HD);
    std::vector<float> rxn(std::size_t(T) * HD), rlo(std::size_t(T) * 256), rinj(std::size_t(T) * 4), ra(std::size_t(T) * E), rH = H;
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 4; ++s) ref::rmsnorm(&H[std::size_t(t) * HD + s * E], &gamma[s * E], &rxn[std::size_t(t) * HD + s * E], E, eps);
        for (int i = 0; i < 260; ++i) {
            const float v = z[std::size_t(t) * 260 + i] * 0.25f;
            if (i < 256) rlo[std::size_t(t) * 256 + i] = ref::silu(v); else rinj[std::size_t(t) * 4 + i - 256] = v;
        }
        for (int i = 0; i < E; ++i) {
            float sum = 0.f;
            for (int s = 0; s < 4; ++s) sum += rxn[std::size_t(t) * HD + s * E + i] * ref::sigmoid(gate[std::size_t(t) * HD + s * E + i]);
            ra[std::size_t(t) * E + i] = 0.25f * sum;
        }
        for (int s = 0; s < 4; ++s)
            for (int i = 0; i < E; ++i) rH[std::size_t(t) * HD + s * E + i] = y[std::size_t(t) * E + i] * (ref::sigmoid(rinj[std::size_t(t) * 4 + s]) * 2.0f) + rH[std::size_t(t) * HD + s * E + i];
    }
    const double e_xn = rms_rel_f(xn.data(), rxn.data(), rxn.size()), e_lo = rms_rel_f(lo.data(), rlo.data(), rlo.size()), e_inj = rms_rel_f(inj.data(), rinj.data(), rinj.size());
    const double e_a32 = rms_rel_f(a32.data(), ra.data(), ra.size()), e_a16 = rms_rel_f(a16.data(), ra.data(), ra.size()), e_abf = rms_rel_f(abf.data(), ra.data(), ra.size()), e_H = rms_rel_f(Hc.data(), rH.data(), rH.size());
    std::printf("  hc: xn(f16) %.2e lo(f16) %.2e inj %.2e a(f32) %.2e a(f16) %.2e a(bf16) %.2e combine %.2e\n", e_xn, e_lo, e_inj, e_a32, e_a16, e_abf, e_H);
    CHECK(e_xn < 4e-4);
    CHECK(e_lo < 4e-4);
    CHECK(e_inj < 1e-6);
    CHECK(e_a32 < 2e-6);
    CHECK(e_a16 < 4e-4);
    CHECK(e_abf < 3e-3);
    CHECK(e_H < 1e-6);
}

// PLE (spec 3.3) in two chunks (13 + 7 tokens: the second is shorter than the 9-vector history) against cpu::ref::ple_forward over all 20 tokens.
MAAVO_TEST(prefill_ple_vs_ref) {
    PfLauncher O("prefill_ops");
    auto cfg = small_cfg();
    const int E = 2048, HD = 8192, T = 20, T1 = 13;
    ref::ThreadPool pool(4);
    ref::Ctx ctx{pool, cfg, nullptr, false};
    auto key_w = rnd(std::size_t(HD) * E, 31, 1.f / std::sqrt(2048.f)), val_w = rnd(std::size_t(E) * E, 32, 1.f / std::sqrt(2048.f));
    ref::PleWeights w;
    w.key = ref::Mat::from_f32(key_w.data(), E, HD);
    w.value = ref::Mat::from_f32(val_w.data(), E, E);
    w.norm_key = pos_rnd(HD, 33, 0.5f, 1.5f);
    w.norm_query = pos_rnd(HD, 34, 0.5f, 1.5f);
    w.norm_conv = pos_rnd(HD, 35, 0.5f, 1.5f);
    w.conv1d = rnd(std::size_t(HD) * 4, 36, 0.4f);
    ref::PleState st;
    st.reset(cfg);
    auto Ein = rnd(std::size_t(T) * E, 37), H0 = rnd(std::size_t(T) * HD, 38);
    auto Href = H0;
    ref::ple_forward(ctx, w, st, Ein.data(), Href.data(), T);
    std::vector<float> key(std::size_t(T) * HD), value(std::size_t(T) * E);
    ref::matmul(pool, w.key, Ein.data(), E, nullptr, T, key.data(), HD);
    ref::matmul(pool, w.value, Ein.data(), E, nullptr, T, value.data(), E);
    auto dnk = up(w.norm_key), dnq = up(w.norm_query), dnc = up(w.norm_conv), dcv = up(w.conv1d);
    DeviceBuffer hist[2] = {DeviceBuffer(std::size_t(9) * HD * 4), DeviceBuffer(std::size_t(9) * HD * 4)};
    hist[0].zero();
    hist[1].zero();
    std::vector<float> Hgpu(std::size_t(T) * HD);
    int cur = 0;
    for (int c = 0; c < 2; ++c) {
        const int t0 = c ? T1 : 0, n = c ? T - T1 : T1;
        auto dkey = up(std::vector<float>(key.begin() + std::size_t(t0) * HD, key.begin() + std::size_t(t0 + n) * HD));
        auto dval = up(std::vector<float>(value.begin() + std::size_t(t0) * E, value.begin() + std::size_t(t0 + n) * E));
        auto dH = up(std::vector<float>(H0.begin() + std::size_t(t0) * HD, H0.begin() + std::size_t(t0 + n) * HD));
        DeviceBuffer dG(std::size_t(n) * HD * 4), dNn(std::size_t(n) * HD * 4);
        O.launch("pf_ple_gate", dim3(n * 4), 256, nullptr, dkey.as<float>(), dval.as<float>(), dH.as<float>(), dnk.as<float>(), dnq.as<float>(), dnc.as<float>(), cfg.rms_eps, dG.as<float>(), dNn.as<float>());
        O.launch("pf_ple_conv", dim3(HD / 256, n), 256, nullptr, dH.as<float>(), dG.as<float>(), dNn.as<float>(), hist[cur].as<float>(), dcv.as<float>());
        O.launch("pf_ple_hist", dim3(HD / 256, 9), 256, nullptr, dNn.as<float>(), hist[cur].as<float>(), hist[1 - cur].as<float>(), n);
        gpu_sync();
        dH.download(&Hgpu[std::size_t(t0) * HD], std::size_t(n) * HD * 4);
        cur = 1 - cur;
    }
    auto hgpu = down<float>(hist[cur], std::size_t(9) * HD);
    const double eH = rms_rel_f(Hgpu.data(), Href.data(), Hgpu.size()), eh = rms_rel_f(hgpu.data(), st.hist.data(), hgpu.size());
    std::printf("  ple: residual rms relative %.3e, history %.3e\n", eH, eh);
    CHECK(eH < 2e-5);
    CHECK(eh < 2e-5);
}

// Router tail: softmax, top-8 (ties to the lower id), normalised weights, shared-expert gate, and the weighted combine of the pair outputs (spec 3.7).
MAAVO_TEST(prefill_router_tail) {
    PfLauncher O("prefill_ops");
    const int T = 300, E = 2048;
    std::mt19937 g(61);
    std::vector<float> logits(std::size_t(T) * 256);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < 256; ++e) logits[std::size_t(t) * 256 + e] = (t % 2) ? float(int(g() % 30)) * 0.25f : std::normal_distribution<float>(0.f, 2.f)(g);   // odd tokens: many exact ties
    auto a = rnd(std::size_t(T) * E, 62), gw = rnd(E, 63, 0.05f);
    auto dl = up(logits), da = up(a), dgw = up(gw);
    DeviceBuffer dids(std::size_t(T) * 8 * 4), dw(std::size_t(T) * 8 * 4), dsg(T * 4);
    O.launch("pf_route", dim3(T), 256, nullptr, dl.as<float>(), dgw.as<float>(), da.as<float>(), dids.as<int>(), dw.as<float>(), dsg.as<float>());
    gpu_sync();
    auto ids = down<int>(dids, std::size_t(T) * 8);
    auto wts = down<float>(dw, std::size_t(T) * 8), sg = down<float>(dsg, T);
    int bad_id = 0;
    double worst_w = 0, worst_sg = 0;
    for (int t = 0; t < T; ++t) {
        std::int32_t rid[8];
        float rw[8];
        ref::moe_route(&logits[std::size_t(t) * 256], 256, 8, rid, rw);
        for (int k = 0; k < 8; ++k) {
            bad_id += ids[std::size_t(t) * 8 + k] != rid[k];
            worst_w = std::max(worst_w, double(std::fabs(wts[std::size_t(t) * 8 + k] - rw[k])) / std::max(1e-3f, std::fabs(rw[k])));
        }
        double d = 0;
        for (int i = 0; i < E; ++i) d += double(gw[i]) * a[std::size_t(t) * E + i];
        worst_sg = std::max(worst_sg, std::fabs(sg[t] - 1.0 / (1.0 + std::exp(-d))));
    }
    std::printf("  router tail: %d expert ids differ, worst relative weight error %.2e, worst shared-gate error %.2e\n", bad_id, worst_w, worst_sg);
    CHECK(bad_id == 0);
    CHECK(worst_w < 1e-5);
    CHECK(worst_sg < 1e-6);
    // combine: y[t] = (((ypair[p0] w0 + ypair[p1] w1) + ...) + shout * sgate), pairs addressed through slot_pos
    const int NP = T * 8;
    std::vector<int> perm(NP);
    for (int i = 0; i < NP; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), g);
    auto yp = rnd(std::size_t(NP) * E, 64), sh = rnd(std::size_t(T) * E, 65);
    std::vector<std::uint16_t> yp16(yp.size());
    for (std::size_t i = 0; i < yp.size(); ++i) { yp16[i] = f2h(yp[i] * 0.125f); yp[i] = h2f(yp16[i]) * 8.0f; }   // the kernel input is F16 y / 8
    auto dyp = up(yp16), dsh = up(sh), dperm = up(perm);
    DeviceBuffer dy(std::size_t(T) * E * 4);
    O.launch("pf_moe_combine", dim3(T), 256, nullptr, dyp.as<std::uint16_t>(), dperm.as<int>(), dw.as<float>(), dsh.as<float>(), dsg.as<float>(), dy.as<float>(), 0, 2048);
    gpu_sync();
    auto y = down<float>(dy, std::size_t(T) * E);
    std::vector<float> ry(y.size());
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i) {
            float o = yp[std::size_t(perm[t * 8]) * E + i] * wts[t * 8];
            for (int k = 1; k < 8; ++k) o = o + yp[std::size_t(perm[t * 8 + k]) * E + i] * wts[t * 8 + k];
            ry[std::size_t(t) * E + i] = o + sh[std::size_t(t) * E + i] * sg[t];
        }
    const double ec = rms_rel_f(y.data(), ry.data(), y.size());
    std::printf("  moe combine: rms relative %.2e\n", ec);
    CHECK(ec < 1e-6);
}

// QSA front half (prep, pool, scores, top-k) and the sparse attention in two chunks (1400 + 900 tokens) against cpu::ref::qsa_forward (K, V and indexer keys rounded through F16),
// plus: the WMMA score kernel against the FMA one, and the histogram top-k against the bit-select top-k on identical scores (exactly equal selections).
MAAVO_TEST(prefill_qsa_vs_ref) {
    PfLauncher O("prefill_ops");
    auto cfg = small_cfg();
    const int E = 2048, T = 2300, TC1 = 1400, QT = 4096, KVT = 512, top = 512, SS = 528;
    ref::ThreadPool pool(8);
    ref::Ctx ctx{pool, cfg, nullptr, true};
    const float sc = 1.f / std::sqrt(2048.f);
    auto wq = rnd(std::size_t(8192) * E, 71, sc), wk = rnd(std::size_t(KVT) * E, 72, sc), wv = rnd(std::size_t(KVT) * E, 73, sc), wo = rnd(std::size_t(E) * QT, 74, 1.f / 64.f),
         wiq = rnd(std::size_t(512) * E, 75, sc), wik = rnd(std::size_t(128) * E, 76, sc);
    ref::QsaWeights w;
    w.q = ref::Mat::from_f32(wq.data(), E, 8192);
    w.k = ref::Mat::from_f32(wk.data(), E, KVT);
    w.v = ref::Mat::from_f32(wv.data(), E, KVT);
    w.o = ref::Mat::from_f32(wo.data(), QT, E);
    w.idx_q = ref::Mat::from_f32(wiq.data(), E, 512);
    w.idx_k = ref::Mat::from_f32(wik.data(), E, 128);
    w.q_norm = pos_rnd(256, 77, 0.5f, 1.5f);
    w.k_norm = pos_rnd(256, 78, 0.5f, 1.5f);
    w.idx_q_norm = pos_rnd(128, 79, 0.5f, 1.5f);
    w.idx_k_norm = pos_rnd(128, 80, 0.5f, 1.5f);
    ref::QsaState st;
    auto a = rnd(std::size_t(T) * E, 81);
    std::vector<float> yref(std::size_t(T) * E);
    ref::qsa_forward(ctx, w, st, 3, a.data(), 0, T, yref.data());
    std::vector<float> Qf(std::size_t(T) * 8192), Kp(std::size_t(T) * KVT), Vp(Kp.size()), Ik(std::size_t(T) * 128), Iq(std::size_t(T) * 512);
    ref::matmul(pool, w.q, a.data(), E, nullptr, T, Qf.data(), 8192);
    ref::matmul(pool, w.k, a.data(), E, nullptr, T, Kp.data(), KVT);
    ref::matmul(pool, w.v, a.data(), E, nullptr, T, Vp.data(), KVT);
    ref::matmul(pool, w.idx_k, a.data(), E, nullptr, T, Ik.data(), 128);
    ref::matmul(pool, w.idx_q, a.data(), E, nullptr, T, Iq.data(), 512);
    const float theta_scale = std::pow(cfg.rope_freq_base, -2.0f / float(cfg.n_rot));
    auto dqn = up(w.q_norm), dkn = up(w.k_norm), diqn = up(w.idx_q_norm), dikn = up(w.idx_k_norm);
    const int stride = T / 4 + 16;
    DeviceBuffer dKc(std::size_t(T) * KVT * 2), dVc(std::size_t(T) * KVT * 2), dir(std::size_t(T) * 128 * 2), dpool(std::size_t(T / 4 + 4) * 128 * 2);
    std::vector<float> Oall(std::size_t(T) * QT);
    double worst_score = 0;
    long sel_mismatch = 0;
    for (int c = 0; c < 2; ++c) {
        const int t0 = c ? TC1 : 0, n = c ? T - TC1 : TC1;
        auto sub = [&](const std::vector<float>& v, int width) { return up(std::vector<float>(v.begin() + std::size_t(t0) * width, v.begin() + std::size_t(t0 + n) * width)); };
        auto dQf = sub(Qf, 8192), dKp = sub(Kp, KVT), dVp = sub(Vp, KVT), dIk = sub(Ik, 128), dIq = sub(Iq, 512);
        DeviceBuffer dQn(std::size_t(n) * QT * 4), dIQn(std::size_t(n) * 512 * 4), dscA(std::size_t(n) * stride * 4), dscB(std::size_t(n) * stride * 4);
        DeviceBuffer dselA(std::size_t(n) * SS * 4), dselB(std::size_t(n) * SS * 4), dnA(n * 4), dnB(n * 4), dO(std::size_t(n) * QT * 2);
        dscA.zero();
        dscB.zero();
        O.launch("pf_qsa_prep", dim3(23, n), 256, nullptr, dQf.as<float>(), dKp.as<float>(), dVp.as<float>(), dIk.as<float>(), dIq.as<float>(), dqn.as<float>(), dkn.as<float>(), diqn.as<float>(),
                 dQn.as<float>(), dIQn.as<float>(), dKc.as<std::uint16_t>(), dVc.as<std::uint16_t>(), dir.as<std::uint16_t>(), t0, theta_scale, 64, cfg.rms_eps, 0, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
        const int bl0 = t0 / 4, bl1 = (t0 + n) / 4;
        O.launch("pf_qsa_pool", dim3(bl1 - bl0), 128, nullptr, static_cast<const std::uint16_t*>(dir.as<std::uint16_t>()), dpool.as<std::uint16_t>(), dikn.as<float>(), bl0, theta_scale, 64, cfg.rms_eps);
        const int nbmax = (t0 + n) / 4;
        O.launch("pf_qsa_score", dim3((nbmax + 7) / 8, n), 256, nullptr, dIQn.as<float>(), static_cast<const std::uint16_t*>(dpool.as<std::uint16_t>()), dscA.as<float>(), stride, t0, top);
        O.launch("pf_qsa_score_w", dim3((nbmax + 127) / 128, (n + 15) / 16), 256, nullptr, dIQn.as<float>(), static_cast<const std::uint16_t*>(dpool.as<std::uint16_t>()), dscB.as<float>(), stride, t0, top, n);
        O.launch("pf_qsa_topk", dim3(n), 1024, nullptr, dscA.as<float>(), stride, t0, top, dselA.as<int>(), SS, dnA.as<int>());
        O.launch("pf_qsa_topk2", dim3(n), 1024, nullptr, dscA.as<float>(), stride, t0, top, dselB.as<int>(), SS, dnB.as<int>());
        O.launch("pf_qsa_attn_w", dim3(n, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), static_cast<const std::uint16_t*>(dKc.as<std::uint16_t>()), static_cast<const std::uint16_t*>(dVc.as<std::uint16_t>()),
                 static_cast<const int*>(dselA.as<int>()), SS, static_cast<const int*>(dnA.as<int>()), dO.as<std::uint16_t>(), t0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
        gpu_sync();
        auto sA = down<float>(dscA, std::size_t(n) * stride), sB = down<float>(dscB, std::size_t(n) * stride);
        auto selA = down<int>(dselA, std::size_t(n) * SS), selB = down<int>(dselB, std::size_t(n) * SS), nA = down<int>(dnA, n), nB = down<int>(dnB, n);
        for (int t = 0; t < n; ++t) {
            const int nv = (t0 + t + 1) / 4;
            if (nv > top) worst_score = std::max(worst_score, rms_rel_f(&sB[std::size_t(t) * stride], &sA[std::size_t(t) * stride], nv));
            if (nA[t] != nB[t]) ++sel_mismatch;
            else for (int i = 0; i < nA[t]; ++i) sel_mismatch += selA[std::size_t(t) * SS + i] != selB[std::size_t(t) * SS + i];
        }
        auto o16 = down<std::uint16_t>(dO, std::size_t(n) * QT);
        for (std::size_t i = 0; i < o16.size(); ++i) Oall[std::size_t(t0) * QT + i] = h2f(o16[i]);
    }
    std::vector<float> ygpu(std::size_t(T) * E);
    ref::matmul(pool, w.o, Oall.data(), QT, nullptr, T, ygpu.data(), E);
    int bad = 0, bad_sparse = 0;
    double worst_dense = 0;
    for (int pos = 0; pos < T; ++pos) {
        const double r = rms_rel_f(&ygpu[std::size_t(pos) * E], &yref[std::size_t(pos) * E], E);
        if (pos <= 2050) worst_dense = std::max(worst_dense, r);
        if (r > 5e-3) { ++bad; if (pos > 2050) ++bad_sparse; }
    }
    std::printf("  qsa: WMMA scores vs FMA worst row rms-rel %.2e; histogram top-k vs bit-select: %ld differing entries; y vs reference: worst dense rms-rel %.3g, positions above 5e-3: %d (sparse %d of %d)\n",
                worst_score, sel_mismatch, worst_dense, bad, bad_sparse, T - 2051);
    CHECK(worst_score < 1e-5);
    CHECK(sel_mismatch == 0);
    CHECK(worst_dense < 5e-3);
    CHECK(bad_sparse <= 3);
}

// ---- M6.3: fused hyper-connection kernels (combine + next norm, split-K down GEMM) against the unfused ones, plus a timing mode (MAAVO_PF_PERF=1) ----------------------------------------------------
MAAVO_TEST(prefill_hc_fused) {
    PfLauncher OP("prefill_ops"), LG("prefill_gemm");
    const bool perf = std::getenv("MAAVO_PF_PERF") != nullptr;
    const int T = perf ? 2048 : 197, HDm = 8192, Em = 2048;
    const float eps = 1e-6f;
    auto H0 = rnd(std::size_t(T) * HDm, 1), gam = pos_rnd(HDm, 2, 0.5f, 1.5f), y = rnd(std::size_t(T) * Em, 3), injv = rnd(std::size_t(T) * 4, 4);
    auto dH = up(H0), dgam = up(gam), dy = up(y), dinj = up(injv);
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    auto timeit = [&](const char* what, int reps, auto&& fn) {
        float best = 1e9f;
        for (int r = 0; r < reps; ++r) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            fn();
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        std::printf("  perf %-34s %.3f ms\n", what, best);
    };
    // 1. combine + norm fused vs pf_combine then pf_hc_norm
    {
        DeviceBuffer dHa(std::size_t(T) * HDm * 4), dHb(std::size_t(T) * HDm * 4), xa(std::size_t(T) * HDm * 2), xb(std::size_t(T) * HDm * 2), rsa(std::size_t(T) * 16), rsb(std::size_t(T) * 16);
        auto run_ref = [&] {
            MAAVO_HIP(hipMemcpy(dHa.as<float>(), dH.as<float>(), std::size_t(T) * HDm * 4, hipMemcpyDeviceToDevice));
            OP.launch("pf_combine", dim3(T), 256, nullptr, dHa.as<float>(), dy.as<float>(), dinj.as<float>());
            OP.launch("pf_hc_norm", dim3((T * 4 + 7) / 8), 256, nullptr, dHa.as<float>(), dgam.as<float>(), xa.as<std::uint16_t>(), eps, T * 4, rsa.as<float>());
        };
        auto run_new = [&] {
            MAAVO_HIP(hipMemcpy(dHb.as<float>(), dH.as<float>(), std::size_t(T) * HDm * 4, hipMemcpyDeviceToDevice));
            OP.launch("pf_combine_norm", dim3(T), 256, nullptr, dHb.as<float>(), dy.as<float>(), dinj.as<float>(), dgam.as<float>(), xb.as<std::uint16_t>(), rsb.as<float>(), eps);
        };
        run_ref();
        run_new();
        gpu_sync();
        auto Ha = down<float>(dHa, std::size_t(T) * HDm), Hb = down<float>(dHb, std::size_t(T) * HDm), ra = down<float>(rsa, T * 4), rb2 = down<float>(rsb, T * 4);
        auto xa_h = down<std::uint16_t>(xa, std::size_t(T) * HDm), xb_h = down<std::uint16_t>(xb, std::size_t(T) * HDm);
        std::vector<float> xaf(xa_h.size()), xbf(xb_h.size());
        for (std::size_t i = 0; i < xa_h.size(); ++i) { xaf[i] = h2f(xa_h[i]); xbf[i] = h2f(xb_h[i]); }
        const double eh = rms_rel_f(Hb.data(), Ha.data(), Ha.size()), ex = rms_rel_f(xbf.data(), xaf.data(), xaf.size()), er = rms_rel_f(rb2.data(), ra.data(), ra.size());
        std::printf("  combine_norm vs combine + hc_norm: H %.3e xn %.3e rs %.3e\n", eh, ex, er);
        CHECK(eh < 1e-6);
        CHECK(ex < 2e-3);
        CHECK(er < 1e-5);
        if (perf) {
            timeit("combine + hc_norm", 5, run_ref);
            timeit("combine_norm", 5, run_new);
        }
    }
    // 2. split-K down GEMM (Q8_0, N = 260, K = 8192) vs the plain GEMM
    {
        auto w = rand_weights(WType::Q8_0, 260, HDm, 11);
        auto dW = up(w);
        std::vector<std::uint16_t> A16(std::size_t(T) * HDm);
        auto Af = rnd(A16.size(), 12);
        for (std::size_t i = 0; i < A16.size(); ++i) A16[i] = f2h(Af[i]);
        auto dA = up(A16);
        DeviceBuffer dC(std::size_t(T) * 272 * 4), dP(std::size_t(4) * T * 272 * 4), dLo1(std::size_t(T) * 256 * 2), dLo2(std::size_t(T) * 256 * 2), dI1(std::size_t(T) * 16), dI2(std::size_t(T) * 16);
        const unsigned long long ps = (unsigned long long)T * 272;
        auto ref = [&] {
            const bool small = true;
            LG.launch(small ? "pf_gemm_q8_0_s" : "pf_gemm_q8_0", dim3((T + 63) / 64, 3), 256, nullptr, dA.as<std::uint16_t>(), HDm, dW.as<std::uint8_t>(), T, 260, HDm, dC.as<float>(), 272);
        };
        auto skn = [&] {
            LG.launch("pf_gemm_q8_0_sk", dim3((T + 63) / 64, 3, 4), 256, nullptr, dA.as<std::uint16_t>(), HDm, dW.as<std::uint8_t>(), T, 260, HDm, dP.as<float>(), 272, HDm / 4, ps);
        };
        ref();
        skn();
        OP.launch("pf_hc_lo", dim3(T), 256, nullptr, dC.as<float>(), 272, 260, dLo1.as<std::uint16_t>(), dI1.as<float>(), 1, 0ull);
        OP.launch("pf_hc_lo", dim3(T), 256, nullptr, dP.as<float>(), 272, 260, dLo2.as<std::uint16_t>(), dI2.as<float>(), 4, ps);
        gpu_sync();
        auto l1 = down<std::uint16_t>(dLo1, std::size_t(T) * 256), l2 = down<std::uint16_t>(dLo2, std::size_t(T) * 256);
        auto i1 = down<float>(dI1, T * 4), i2 = down<float>(dI2, T * 4);
        std::vector<float> l1f(l1.size()), l2f(l2.size());
        for (std::size_t i = 0; i < l1.size(); ++i) { l1f[i] = h2f(l1[i]); l2f[i] = h2f(l2[i]); }
        const double el = rms_rel_f(l2f.data(), l1f.data(), l1f.size()), ei = rms_rel_f(i2.data(), i1.data(), i1.size());
        std::printf("  split-K hc down + hc_lo vs plain: lo %.3e inj %.3e\n", el, ei);
        CHECK(el < 1e-3);
        CHECK(ei < 2e-4);
        if (perf) {
            timeit("down GEMM q8_0 64-row tiles", 8, ref);
            timeit("down GEMM q8_0 split-K x4", 8, skn);
        }
    }
}

// ---- M6.4: the hyper-connection up GEMM with the mix epilogue (pf_hc_upmix_<type>) against the M6.3 up GEMM + pf_hc_mix (MAAVO_PF_PERF=1: per-kernel timing at T = 4096)
MAAVO_TEST(prefill_hc_upmix) {
    PfLauncher OP("prefill_ops"), LG("prefill_gemm");
    const bool perf = std::getenv("MAAVO_PF_PERF") != nullptr;
    const float eps = 1e-6f;
    for (int T : perf ? std::vector<int>{4096} : std::vector<int>{1, 45, 197}) {
        auto H0 = rnd(std::size_t(T) * 8192, 21), gam = pos_rnd(8192, 22, 0.5f, 1.5f);
        auto wd = rand_weights(WType::Q8_0, 260, 8192, 23), wu = rand_weights(WType::Q6_K, 8192, 256, 24, 8.f);
        auto dH = up(H0), dgam = up(gam), dWd = up(wd), dWu = up(wu);
        DeviceBuffer xn(std::size_t(T) * 8192 * 2), rs(std::size_t(T) * 16), z(std::size_t(4) * T * 272 * 4), lo(std::size_t(T) * 256 * 2), inj(std::size_t(T) * 16),
            gate(std::size_t(T) * 8192 * 4), a32A(std::size_t(T) * 2048 * 4), a16A(std::size_t(T) * 2048 * 2), abA(std::size_t(T) * 2048 * 2), a32C(std::size_t(T) * 2048 * 4),
            a16C(std::size_t(T) * 2048 * 2), abC(std::size_t(T) * 2048 * 2), a32D(std::size_t(T) * 2048 * 4);
        OP.launch("pf_hc_norm", dim3((T * 4 + 7) / 8), 256, nullptr, dH.as<float>(), dgam.as<float>(), xn.as<std::uint16_t>(), eps, T * 4, rs.as<float>());
        const unsigned long long ps = (unsigned long long)T * 272;
        auto k_down = [&](const char* k) { LG.launch(k, dim3((T + 63) / 64, 3, 4), 256, nullptr, static_cast<const void*>(xn.as<std::uint16_t>()), 8192, dWd.as<std::uint8_t>(), T, 260, 8192, z.as<float>(), 272, 2048, ps); };
        auto k_lo = [&] { OP.launch("pf_hc_lo", dim3(T), 256, nullptr, static_cast<const float*>(z.as<float>()), 272, 260, lo.as<std::uint16_t>(), inj.as<float>(), 4, ps); };
        auto k_up = [&] {
            const bool small = ((T + 127) / 128) * (8192 / 128) < 200;
            LG.launch(small ? "pf_gemm_q6_k_s" : "pf_gemm_q6_k", dim3((T + (small ? 63 : 127)) / (small ? 64 : 128), 8192 / 128), 256, nullptr, static_cast<const void*>(lo.as<std::uint16_t>()), 256,
                      dWu.as<std::uint8_t>(), T, 8192, 256, gate.as<float>(), 8192);
        };
        auto k_mix = [&] { OP.launch("pf_hc_mix", dim3(T), 256, nullptr, dH.as<float>(), dgam.as<float>(), static_cast<const float*>(gate.as<float>()), eps, a32A.as<float>(), a16A.as<std::uint16_t>(), abA.as<std::uint16_t>()); };
        auto k_upmix = [&](const char* k, DeviceBuffer& a32, std::uint16_t* a16, std::uint16_t* abf) {
            LG.launch(k, dim3(2048 / 32, (T + 127) / 128), 256, nullptr, static_cast<const void*>(lo.as<std::uint16_t>()), static_cast<const void*>(dWu.as<std::uint8_t>()), T,
                      static_cast<const float*>(dH.as<float>()), static_cast<const float*>(dgam.as<float>()), static_cast<const float*>(rs.as<float>()), a32.as<float>(), a16, abf);
        };
        k_down("pf_gemm_q8_0_sk");
        k_lo();
        k_up();
        k_mix();
        k_upmix("pf_hc_upmix_q6_k", a32C, a16C.as<std::uint16_t>(), abC.as<std::uint16_t>());
        k_upmix("pf_hc_upmix_q6_kd", a32D, nullptr, nullptr);
        DeviceBuffer a32E(std::size_t(T) * 2048 * 4);
        k_upmix("pf_hc_upmix_q6_k2", a32E, nullptr, nullptr);   // M6.7: mainloop2
        gpu_sync();
        // same gate values as the up GEMM; only the stream scale differs (rs of pf_hc_norm vs the scale pf_hc_mix recomputes from H)
        auto aA = down<float>(a32A, std::size_t(T) * 2048), aC = down<float>(a32C, std::size_t(T) * 2048), aD = down<float>(a32D, std::size_t(T) * 2048);
        auto hA = down<std::uint16_t>(a16A, std::size_t(T) * 2048), hC = down<std::uint16_t>(a16C, std::size_t(T) * 2048);
        auto bA = down<std::uint16_t>(abA, std::size_t(T) * 2048), bC = down<std::uint16_t>(abC, std::size_t(T) * 2048);
        std::vector<float> x(hA.size()), y(hA.size()), xb(hA.size()), yb(hA.size());
        for (std::size_t i = 0; i < hA.size(); ++i) { x[i] = h2f(hA[i]); y[i] = h2f(hC[i]); xb[i] = bf2f_h(bA[i]); yb[i] = bf2f_h(bC[i]); }
        const double ea = rms_rel_f(aC.data(), aA.data(), aA.size()), eh = rms_rel_f(y.data(), x.data(), x.size()), eb = rms_rel_f(yb.data(), xb.data(), xb.size());
        std::printf("  T=%d upmix vs up GEMM + mix: rms rel a32 %.3e a16 %.3e abf %.3e\n", T, ea, eh, eb);
        CHECK(ea < 1e-6);
        CHECK(eh < 1e-3);
        CHECK(eb < 4e-3);
        CHECK(std::memcmp(aD.data(), aC.data(), aD.size() * 4) == 0);   // deferred dequantisation variant: bit-identical
        {
            auto aE = down<float>(a32E, std::size_t(T) * 2048);
            const bool same = std::memcmp(aE.data(), aC.data(), aE.size() * 4) == 0;
            std::printf("  T=%d upmix M6.7 mainloop2 (pf_hc_upmix_q6_k2) bit-identical: %s\n", T, same ? "yes" : "NO");
            CHECK(same);
        }
        if (perf) {
            hipEvent_t e0, e1;
            MAAVO_HIP(hipEventCreate(&e0));
            MAAVO_HIP(hipEventCreate(&e1));
            const char* names[] = {"down split-K gemm (pf_gemm_q8_0_sk)", "down split-K gemm (pf_gemm_q8_0n_sk)", "hc_lo", "up gemm", "hc_mix", "upmix (up gemm + mix)", "upmix deferred",
                                   "upmix M6.7 (pf_hc_upmix_q6_k2)", "down split-K gemm (pf_gemm_q8_0n_skx2, grid order of n_skx)", "down split-K gemm (pf_gemm_q8_0n_skx, M6.5)"};
            for (int k = 0; k < 10; ++k) {
                float best = 1e9f;
                for (int r = 0; r < 10; ++r) {
                    MAAVO_HIP(hipEventRecord(e0, nullptr));
                    switch (k) {
                        case 0: k_down("pf_gemm_q8_0_sk"); break;
                        case 1: k_down("pf_gemm_q8_0n_sk"); break;
                        case 2: k_lo(); break;
                        case 3: k_up(); break;
                        case 4: k_mix(); break;
                        case 5: k_upmix("pf_hc_upmix_q6_k", a32C, a16C.as<std::uint16_t>(), abC.as<std::uint16_t>()); break;
                        case 6: k_upmix("pf_hc_upmix_q6_kd", a32D, a16C.as<std::uint16_t>(), abC.as<std::uint16_t>()); break;
                        case 7: k_upmix("pf_hc_upmix_q6_k2", a32E, a16C.as<std::uint16_t>(), abC.as<std::uint16_t>()); break;
                        default:
                            LG.launch(k == 8 ? "pf_gemm_q8_0n_skx2" : "pf_gemm_q8_0n_skx", dim3(3, (T + 63) / 64, 4), 256, nullptr, static_cast<const void*>(xn.as<std::uint16_t>()), 8192, dWd.as<std::uint8_t>(), T, 260,
                                      8192, z.as<float>(), 272, 2048, ps);
                            break;
                    }
                    MAAVO_HIP(hipEventRecord(e1, nullptr));
                    MAAVO_HIP(hipEventSynchronize(e1));
                    float ms = 0;
                    MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, ms);
                }
                std::printf("  perf T=%d %s: %.3f ms\n", T, names[k], best);
            }
        }
    }
}

// M6.3 micro benchmark (MAAVO_PF_PERF=1): grouped expert GEMMs at T = 2048 with a skewed synthetic routing (IQ4_XS experts).
MAAVO_TEST(prefill_perf_moe) {
    if (!std::getenv("MAAVO_PF_PERF")) { std::printf("  skipped (MAAVO_PF_PERF not set)\n"); return; }
    PfLauncher G("prefill_gemm"), O("prefill_ops");
    const int T = 2048, NP = T * 8, NE = 256;
    std::mt19937 g(31);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<double> pe(NE);
    for (auto& p : pe) p = std::exp(0.9 * nd(g));
    std::vector<int> ids(NP);
    for (int t = 0; t < T; ++t) {
        std::vector<double> w = pe;
        for (int k = 0; k < 8; ++k) {   // 8 distinct experts, sampled without replacement by weight
            std::discrete_distribution<int> d(w.begin(), w.end());
            const int e = d(g);
            ids[t * 8 + k] = e;
            w[e] = 0.0;
        }
    }
    std::vector<std::uint16_t> A16(std::size_t(T) * 2048);
    for (auto& v : A16) v = f2h(nd(g));
    auto dA = up(A16), dIds = up(ids);
    const int maxTiles = NP / 128 + 256;
    DeviceBuffer dCnt(256 * 4), dOff(257 * 4), dTE(maxTiles * 4), dTR(maxTiles * 4), dTC(maxTiles * 4), dNT(4), dPT(NP * 4), dSP(NP * 4);
    std::vector<int> zero(256, 0);
    dCnt.upload(zero.data(), 256 * 4);
    O.launch("pf_sort_count", dim3((NP + 255) / 256), 256, nullptr, dIds.as<int>(), NP, dCnt.as<int>());
    O.launch("pf_sort_prefix", dim3(1), 256, nullptr, dCnt.as<int>(), dOff.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>());
    O.launch("pf_sort_scatter", dim3(256), 256, nullptr, dIds.as<int>(), NP, dOff.as<int>(), dPT.as<int>(), dSP.as<int>());
    gpu_sync();
    const int nt = down<int>(dNT, 1)[0];
    std::printf("  routing: %d tiles for %d pairs\n", nt, NP);
    std::vector<DeviceBuffer> dbufs;
    std::vector<unsigned long long> eptr(256 * 3, 0);
    dbufs.reserve(NE * 3);
    for (int e = 0; e < NE; ++e) {
        dbufs.push_back(up(rand_weights(WType::IQ4_XS, 512, 2048, 1000 + e, 0.03f)));
        dbufs.push_back(up(rand_weights(WType::IQ4_XS, 512, 2048, 2000 + e, 0.03f)));
        dbufs.push_back(up(rand_weights(WType::Q4_K, 2048, 512, 3000 + e, 0.1f)));   // M6.4: Q4_K down, as in UD-IQ4_XS (was IQ4_XS)
        for (int k = 0; k < 3; ++k) eptr[e * 3 + k] = reinterpret_cast<unsigned long long>(dbufs[e * 3 + k].as<std::uint8_t>());
    }
    auto dEp = up(eptr);
    DeviceBuffer dH(std::size_t(NP) * 512 * 2), dY(std::size_t(NP) * 2048 * 2);
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    for (int which = 0; which < 8; ++which) {   // M6.4: 4, 5 = deferred dequantisation; M6.7: 6, 7 = mainloop2
        float best = 1e9f;
        if (which == 2 || which == 3) continue;
        const char* sfx = which % 2 == 0 ? (which >= 6 ? "iq4_xs2" : which >= 4 ? "iq4_xsd" : "iq4_xs") : (which >= 6 ? "q4_k2" : which >= 4 ? "q4_kd" : "q4_k");
        const std::string kgu = std::string("pf_moe_gu_") + sfx, kdn = std::string("pf_moe_dn_") + sfx;
        for (int rep = 0; rep < 20; ++rep) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            if (which % 2 == 0)
                G.launch(kgu.c_str(), dim3(maxTiles, 8), 256, nullptr, dA.as<std::uint16_t>(), dPT.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(), dEp.as<unsigned long long>(),
                         dH.as<std::uint16_t>());
            else
                G.launch(kdn.c_str(), dim3(maxTiles, 16), 256, nullptr, dH.as<std::uint16_t>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(), dEp.as<unsigned long long>(), dY.as<std::uint16_t>(), 0, 2048);
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        const double flop = (which % 2 == 0 ? 2.0 : 1.0) * 2.0 * NP * 2048.0 * 512.0;
        std::printf("  %s %s: best of 20 = %.3f ms (%.1f TFLOP/s useful)\n", which % 2 == 0 ? "moe gate/up" : "moe down", sfx, best, flop / best / 1e9);
    }
}

// M6.4 micro benchmark (MAAVO_PF_PERF=1): dense GEMMs at T = 4096 with the M6.3 main loop and the deferred dequantisation variant (gdn qkvz Q5_K, gdn out Q8_0, hc up Q6_K).
MAAVO_TEST(prefill_perf_dense) {
    if (!std::getenv("MAAVO_PF_PERF")) { std::printf("  skipped (MAAVO_PF_PERF not set)\n"); return; }
    PfLauncher L("prefill_gemm");
    struct Shape { WType t; int N, K; const char* what; };
    const Shape shapes[] = {{WType::Q5_K, 12288, 2048, "gdn qkvz"}, {WType::Q8_0, 2048, 4096, "gdn out"}, {WType::Q6_K, 8192, 256, "hc up"}};
    const int M = 4096;
    std::mt19937 g(77);
    std::normal_distribution<float> nd(0.f, 1.f);
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    for (const Shape& sh : shapes) {
        std::vector<std::uint16_t> A16(std::size_t(M) * sh.K);
        for (auto& v : A16) v = f2h(nd(g));
        auto dA = up(A16), dW = up(rand_weights(sh.t, sh.N, sh.K, 500 + int(sh.t)));
        DeviceBuffer dC(std::size_t(M) * sh.N * 4);
        for (int v = 0; v < 3; ++v) {   // plain, M6.4 deferred, M6.7 mainloop2
            const std::string k = std::string(kname(sh.t)) + (v == 2 ? "2" : v ? "d" : "");
            float best = 1e9f;
            for (int r = 0; r < 10; ++r) {
                MAAVO_HIP(hipEventRecord(e0, nullptr));
                L.launch(k.c_str(), dim3(M / 128, (sh.N + 127) / 128), 256, nullptr, dA.as<std::uint16_t>(), sh.K, dW.as<std::uint8_t>(), M, sh.N, sh.K, dC.as<float>(), sh.N);
                MAAVO_HIP(hipEventRecord(e1, nullptr));
                MAAVO_HIP(hipEventSynchronize(e1));
                float ms = 0;
                MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms);
            }
            std::printf("  perf %-8s %s %dx%dx%d %-14s best of 10 = %.3f ms (%.1f TFLOP/s)\n", sh.what, wtype_info(sh.t).name, M, sh.N, sh.K, k.c_str(), best, 2.0 * M * sh.N * sh.K / best / 1e9);
        }
    }
}

// M6.3: the logits of a prefill must not depend on how the prompt is cut into prefill() calls and chunks as long as every cut is at an even position (the attention kernels
// evaluate token pairs (2k, 2k + 1) together), and a prefix-cache resume from the checkpoint of an odd-length run must equal one uninterrupted run (the M7.2 replay compares
// that bit for bit). UD-IQ2_XXS, 340 tokens.
MAAVO_TEST(prefill_split_identity) {
    gputest::pool_close();
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    const int N = 340;
    std::vector<std::int32_t> ids(N);
    std::mt19937 g(11);
    for (auto& v : ids) v = std::int32_t(1000 + g() % 20000);
    // mode 0: one call; 1: calls of split and N - split; 2: a call of `split` tokens, prefix_restore, the rest (prefix cache on)
    auto run = [&](int chunk, int mode, int split) {
        engine::EngineOptions eo;
        eo.verbose = false;
        eo.exec = engine::ExecMode::Window;
        eo.kv_int8 = 0;
        eo.max_ctx = 1024;
        eo.prefill_chunk = chunk;
        if (mode >= 1) eo.prefix_cache_mib = 256;   // M6.6c: the rollback of an unaligned prefill tail needs the checkpoint at the last multiple of 64
        auto e = gputest::open_engine(*file, eo, err);
        CHECK(e != nullptr);
        std::vector<float> out;
        if (!e) return out;
        engine::Engine::PrefillLogits w;
        w.lo = N - 1;
        w.hi = N;
        w.fn = [&](int, const float* l) { out.assign(l, l + e->config().n_vocab); };
        if (mode == 0) {
            CHECK(e->prefill(ids.data(), N, nullptr, &w) == N);
        } else if (mode == 1) {
            CHECK(e->prefill(ids.data(), split) == split);
            CHECK(e->prefill(ids.data() + split, N - split, nullptr, &w) == N - split);
        } else {
            CHECK(e->prefill(ids.data(), split) == split);
            const int kept = e->prefix_restore(ids.data(), N);
            std::printf("  prefix_restore kept %d of %d\n", kept, split);
            const int grid = e->prefill_cut_grid();
            // M6.6c: only multiples of 64 are checkpointed with the chunked GDN scan; a continue at an even end is allowed (the next prefill() rolls back itself)
            if (grid > 0) CHECK(kept == (split & ~63) || kept == (split & ~1));
            else CHECK(kept == (split & ~1));
            CHECK(e->prefill(ids.data() + kept, N - kept, nullptr, &w) == N - kept);
        }
        return out;
    };
    const auto a = run(2048, 0, 0), b = run(2048, 1, 138), c = run(64, 0, 0), d = run(2048, 2, 201);
    CHECK(!a.empty() && a.size() == b.size() && a.size() == c.size() && a.size() == d.size());
    std::size_t db = 0, dc = 0, dd = 0;
    for (std::size_t i = 0; i < a.size() && i < b.size() && i < c.size() && i < d.size(); ++i) {
        db += std::memcmp(&a[i], &b[i], 4) != 0;
        dc += std::memcmp(&a[i], &c[i], 4) != 0;
        dd += std::memcmp(&a[i], &d[i], 4) != 0;
    }
    std::printf("  logits differing from the single call: split 138 + 202 %zu, chunks of 64 %zu, odd run of 201 + prefix resume %zu (of %zu)\n", db, dc, dd, a.size());
    CHECK(db == 0);
    CHECK(dc == 0);
    CHECK(dd == 0);
    // M6.6c: cuts at arbitrary positions through the real checkpoint / restore path (and direct continues): same logits as the single call, bitwise
    std::size_t bad = 0;
    for (int sp : {1, 37, 63, 64, 65, 129, 200, 255, 300, 339}) {
        const auto r2 = run(2048, 2, sp), r1 = run(2048, 1, sp);
        std::size_t d2 = 0, d1 = 0;
        for (std::size_t i = 0; i < a.size(); ++i) { d2 += std::memcmp(&a[i], &r2[i], 4) != 0; d1 += std::memcmp(&a[i], &r1[i], 4) != 0; }
        std::printf("  cut %3d: restore path %zu, direct continue %zu differing logits\n", sp, d2, d1);
        bad += d2 + d1;
    }
    // chunks of 128: the checkpoint at the last multiple of 64 of the cut falls on a chunk end (260: 256) or inside the last chunk (201: 192)
    for (int sp : {201, 260}) {
        const auto r2 = run(128, 2, sp), r1 = run(128, 1, sp);
        std::size_t d2 = 0, d1 = 0;
        for (std::size_t i = 0; i < a.size(); ++i) { d2 += std::memcmp(&a[i], &r2[i], 4) != 0; d1 += std::memcmp(&a[i], &r1[i], 4) != 0; }
        std::printf("  chunk 128, cut %3d: restore path %zu, direct continue %zu differing logits\n", sp, d2, d1);
        bad += d2 + d1;
    }
    CHECK(bad == 0);
}

// M6.5: QSA attention kernels at one production-sized chunk (T = 4096 at pos0 12288). Synthetic selection: 384 blocks shared by every token plus 128 random
// ones, so neighbouring tokens overlap partly (the real union statistics differ; this is a relative timing of the kernels only).
MAAVO_TEST(prefill_perf_qsa) {
    if (!std::getenv("MAAVO_PF_PERF")) { std::printf("  skipped (MAAVO_PF_PERF not set)\n"); return; }
    PfLauncher O("prefill_ops");
    const int T = 4096, pos0 = 12288, ctx = pos0 + T + 8, top = 512, stride = 528;
    std::mt19937 g(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> Qn(std::size_t(T) * 4096), Qf(std::size_t(T) * 8192);
    for (auto& v : Qn) v = nd(g) * 0.5f;
    for (auto& v : Qf) v = nd(g);
    std::vector<std::uint16_t> Kc(std::size_t(ctx) * 512), Vc(Kc.size());
    for (auto& v : Kc) v = f2h(nd(g) * 0.5f);
    for (auto& v : Vc) v = f2h(nd(g));
    std::vector<int> sel(std::size_t(T) * stride, 0), nsel(T);
    std::vector<int> common;
    {
        std::vector<int> all(pos0 / 4);
        for (int i = 0; i < pos0 / 4; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), g);
        common.assign(all.begin(), all.begin() + 384);
    }
    for (int t = 0; t < T; ++t) {
        const int nv = (pos0 + t + 1) / 4;
        std::vector<int> s = common;
        std::vector<char> used(nv, 0);
        for (int b : s) used[b] = 1;
        std::uniform_int_distribution<int> ui(0, nv - 1);
        while (int(s.size()) < top) { const int b = ui(g); if (!used[b]) { used[b] = 1; s.push_back(b); } }
        std::sort(s.begin(), s.end());
        for (int i = 0; i < top; ++i) sel[std::size_t(t) * stride + i] = s[i];
        nsel[t] = top;
    }
    auto dQn = up(Qn), dQf = up(Qf), dK = up(Kc), dV = up(Vc), dSel = up(sel), dN = up(nsel);
    const int ntile = T / 2, ubs = 2 * 513;
    DeviceBuffer dub(std::size_t(ntile) * ubs * 4), dnub(std::size_t(ntile) * 4), o(std::size_t(T) * 4096 * 2);
    O.launch("pf_qsa_union_q2", dim3(ntile), 256, nullptr, dSel.as<int>(), stride, dN.as<int>(), T, pos0, dub.as<unsigned>(), ubs, dnub.as<int>());
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    for (const char* k : {"pf_qsa_attn_q2", "pf_qsa_attn_q2s", "pf_qsa_attn_q2p", "pf_qsa_attn_q2s", "pf_qsa_attn_q2p"}) {
        float best = 1e9f;
        for (int rep = 0; rep < 10; ++rep) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            O.launch(k, dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs, dnub.as<int>(),
                     o.as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        std::printf("  %s: best of 10 = %.3f ms per %d-token chunk at pos0 %d\n", k, best, T, pos0);
    }
    {   // M6.8: q2p must equal q2s bit for bit at this size too
        DeviceBuffer o2(std::size_t(T) * 4096 * 2);
        for (int kq = 0; kq < 2; ++kq)
            O.launch(kq ? "pf_qsa_attn_q2p" : "pf_qsa_attn_q2s", dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs,
                     dnub.as<int>(), (kq ? o2 : o).as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(nullptr), static_cast<const void*>(nullptr), 0);
        gpu_sync();
        const bool same = down<std::uint16_t>(o, std::size_t(T) * 4096) == down<std::uint16_t>(o2, std::size_t(T) * 4096);
        std::printf("  T %d pos0 %d: q2p identical to q2s %d\n", T, pos0, int(same));
        CHECK(same);
    }
    // int8 KV cache timing (M6.8): the F16 K / V buffers read as int8 rows; the scales are F16 values from the same buffers (the output is not checked here)
    for (const char* k : {"pf_qsa_attn_q2s", "pf_qsa_attn_q2p8", "pf_qsa_attn_q2s", "pf_qsa_attn_q2p8"}) {
        float best = 1e9f;
        for (int rep = 0; rep < 10; ++rep) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            O.launch(k, dim3(ntile, 2), 256, nullptr, dQn.as<float>(), dQf.as<float>(), dK.as<std::uint16_t>(), dV.as<std::uint16_t>(), dub.as<unsigned>(), ubs, dnub.as<int>(),
                     o.as<std::uint16_t>(), T, pos0, 1.0f / 16.0f, static_cast<const void*>(dK.as<std::uint16_t>()), static_cast<const void*>(dV.as<std::uint16_t>()), 1);
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        std::printf("  int8 KV %s: best of 10 = %.3f ms per %d-token chunk at pos0 %d\n", k, best, T, pos0);
    }
}

// M6.8: the fused kernels must reproduce the kernels they replace bit for bit: router GEMM + tail (pf_sgemm_f32v + pf_route -> pf_router_topk<8|16|32>),
// the bucketed sort (count + prefix + scatter -> hist + prefix2 + scatter2), and the GDN conv with the q / k norm (pf_gdn_conv + pf_gdn_norm -> pf_gdn_convn).
MAAVO_TEST(prefill_m68_identity) {
    PfLauncher G("prefill_gemm"), O("prefill_ops");
    const bool perf = std::getenv("MAAVO_PF_PERF") != nullptr;
    hipEvent_t e0, e1;
    MAAVO_HIP(hipEventCreate(&e0));
    MAAVO_HIP(hipEventCreate(&e1));
    auto timed = [&](auto&& fn) {
        float best = 1e9f;
        for (int r = 0; r < 10; ++r) {
            MAAVO_HIP(hipEventRecord(e0, nullptr));
            fn();
            MAAVO_HIP(hipEventRecord(e1, nullptr));
            MAAVO_HIP(hipEventSynchronize(e1));
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        return best;
    };
    {   // router
        const int K = 2048, NE = 256;
        auto W = rnd(std::size_t(NE) * K, 81, 0.02f);
        for (int e = 0; e < 40; ++e) std::copy(W.begin() + std::size_t(2 * e) * K, W.begin() + std::size_t(2 * e + 1) * K, W.begin() + std::size_t(2 * e + 1) * K);   // duplicated rows: exact logit ties
        auto gw = rnd(K, 82, 0.05f);
        std::vector<std::uint16_t> Wh(W.size());   // the new kernels read it as BF16
        for (std::size_t i = 0; i < W.size(); ++i) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(W[i]) & 0xFFFF0000u;
            W[i] = std::bit_cast<float>(bits);
            Wh[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        auto dW = up(W), dgw = up(gw);
        auto dWh = up(Wh);
        for (int T : {37, 300, 600, 1100, 2000, 4096}) {
            auto A = rnd(std::size_t(T) * K, 83 + T);
            auto dA = up(A);
            DeviceBuffer dl(std::size_t(T) * NE * 4), di0(std::size_t(T) * 32), dw0(std::size_t(T) * 32), ds0(std::size_t(T) * 4);
            auto old_path = [&] {
                G.launch("pf_sgemm_f32v", dim3((T + 63) / 64, NE / 64), 256, nullptr, dA.as<float>(), dW.as<float>(), T, NE, K, dl.as<float>(), NE);
                O.launch("pf_route", dim3(T), 256, nullptr, dl.as<float>(), dgw.as<float>(), dA.as<float>(), di0.as<int>(), dw0.as<float>(), ds0.as<float>());
            };
            old_path();
            gpu_sync();
            auto i0 = down<int>(di0, std::size_t(T) * 8);
            auto w0 = down<std::uint32_t>(dw0, std::size_t(T) * 8), s0 = down<std::uint32_t>(ds0, T), l0 = down<std::uint32_t>(dl, std::size_t(T) * NE);
            int ties = 0;
            {
                auto lf = down<float>(dl, std::size_t(T) * NE);
                for (int t = 0; t < T; ++t)
                    for (int k = 0; k < 8; ++k) {
                        const int e = i0[std::size_t(t) * 8 + k];
                        ties += e < 80 && lf[std::size_t(t) * NE + (e ^ 1)] == lf[std::size_t(t) * NE + e];
                    }
            }
            for (int v : {32, 16, 1}) {
                DeviceBuffer di(std::size_t(T) * 32), dw(std::size_t(T) * 32), ds(std::size_t(T) * 4), dl2(std::size_t(T) * NE * 4);
                auto new_path = [&] {
                    if (v == 1) {
                        O.launch("pf_router_lg16", dim3((T + 15) / 16, 4), 256, nullptr, dA.as<float>(), dWh.as<std::uint16_t>(), T, dl2.as<float>());
                        O.launch("pf_route_w", dim3((T + 7) / 8), 256, nullptr, dl2.as<float>(), dgw.as<float>(), dA.as<float>(), T, di.as<int>(), dw.as<float>(), ds.as<float>());
                    } else {
                        O.launch(v == 32 ? "pf_router_topk32" : "pf_router_topk16", dim3((T + v - 1) / v), 256, nullptr, dA.as<float>(), dWh.as<std::uint16_t>(), dgw.as<float>(), T, di.as<int>(), dw.as<float>(),
                                 ds.as<float>(), dl2.as<float>());
                    }
                };
                new_path();
                gpu_sync();
                const bool same = down<int>(di, std::size_t(T) * 8) == i0 && down<std::uint32_t>(dw, std::size_t(T) * 8) == w0 && down<std::uint32_t>(ds, T) == s0 &&
                                  down<std::uint32_t>(dl2, std::size_t(T) * NE) == l0;
                std::printf("  router T=%d %s: %s (tied picks in the reference: %d)", T, v == 1 ? "lg16 + route_w" : v == 32 ? "topk32" : "topk16", same ? "bit-identical" : "DIFFERENT", ties);
                if (perf && T >= 300) std::printf(", old %.3f ms, new %.3f ms", timed(old_path), timed(new_path));
                std::printf("\n");
                CHECK(same);
            }
        }
    }
    if (perf && std::getenv("MAAVO_PF_EXP_HC")) {   // experiment: hc down GEMM, 260 columns (3 column tiles) against 256 (2 tiles); upmix
        const int T = 4096;
        auto wd = rand_weights(WType::Q8_0, 260, 8192, 23), wu = rand_weights(WType::Q6_K, 8192, 256, 24, 8.f);
        auto H0 = rnd(std::size_t(T) * 8192, 21), gam = pos_rnd(8192, 22, 0.5f, 1.5f);
        auto dWd = up(wd), dWu = up(wu), dH = up(H0), dgam = up(gam);
        DeviceBuffer xn(std::size_t(T) * 8192 * 2), rs(std::size_t(T) * 16), z(std::size_t(4) * T * 272 * 4), lo(std::size_t(T) * 256 * 2), a32(std::size_t(T) * 2048 * 4), a16(std::size_t(T) * 2048 * 2);
        MAAVO_HIP(hipMemset(xn.as<std::uint8_t>(), 0x11, std::size_t(T) * 8192 * 2));
        MAAVO_HIP(hipMemset(lo.as<std::uint8_t>(), 0x11, std::size_t(T) * 256 * 2));
        MAAVO_HIP(hipMemset(rs.as<std::uint8_t>(), 0x3c, std::size_t(T) * 16));
        const unsigned long long ps = (unsigned long long)T * 272;
        for (int N : {260, 256, 128}) {
            const float ms = timed([&] { G.launch("pf_gemm_q8_0n_skx", dim3((N + 127) / 128, (T + 63) / 64, 4), 256, nullptr, static_cast<const void*>(xn.as<std::uint16_t>()), 8192, dWd.as<std::uint8_t>(), T, N, 8192, z.as<float>(), 272, 2048, ps); });
            std::printf("  hc experiment: down skx N=%d: %.3f ms\n", N, ms);
        }
        const float mu = timed([&] { G.launch("pf_hc_upmix_q6_k", dim3(2048 / 32, (T + 127) / 128), 256, nullptr, static_cast<const void*>(lo.as<std::uint16_t>()), static_cast<const void*>(dWu.as<std::uint8_t>()), T,
                                              static_cast<const float*>(dH.as<float>()), static_cast<const float*>(dgam.as<float>()), static_cast<const float*>(rs.as<float>()), a32.as<float>(), a16.as<std::uint16_t>(), static_cast<std::uint16_t*>(nullptr)); });
        std::printf("  hc experiment: upmix q6_k: %.3f ms\n", mu);
    }
    {   // sort
        for (int T : {37, 300, 4096}) {
            const int NP = T * 8, nb = (NP + 1023) / 1024, maxTiles = NP / 128 + 256;
            std::mt19937 g(91 + T);
            std::vector<int> ids(NP);
            for (int t = 0; t < T; ++t) {   // 8 distinct experts per token, skewed (a few hot experts)
                int k = 0;
                while (k < 8) {
                    const int e = (g() % 4 == 0) ? int(g() % 12) : int(g() % 256);
                    bool dup = false;
                    for (int j = 0; j < k; ++j) dup |= ids[t * 8 + j] == e;
                    if (!dup) ids[t * 8 + k++] = e;
                }
            }
            auto dIds = up(ids);
            DeviceBuffer c0(256 * 4), o0(257 * 4), te0(maxTiles * 4), tr0(maxTiles * 4), tc0(maxTiles * 4), nt0(4), pt0(NP * 4), sp0(NP * 4);
            DeviceBuffer c1(256 * 4), o1(257 * 4), te1(maxTiles * 4), tr1(maxTiles * 4), tc1(maxTiles * 4), nt1(4), pt1(NP * 4), sp1(NP * 4), bh(nb * 1024), bo(nb * 1024);
            auto old_path = [&] {
                MAAVO_HIP(hipMemsetAsync(c0.as<int>(), 0, 1024, nullptr));
                O.launch("pf_sort_count", dim3((NP + 255) / 256), 256, nullptr, dIds.as<int>(), NP, c0.as<int>());
                O.launch("pf_sort_prefix", dim3(1), 256, nullptr, c0.as<int>(), o0.as<int>(), te0.as<int>(), tr0.as<int>(), tc0.as<int>(), nt0.as<int>());
                O.launch("pf_sort_scatter", dim3(256), 256, nullptr, dIds.as<int>(), NP, o0.as<int>(), pt0.as<int>(), sp0.as<int>());
            };
            auto new_path = [&] {
                O.launch("pf_sort_hist", dim3(nb), 256, nullptr, dIds.as<int>(), NP, bh.as<int>());
                O.launch("pf_sort_prefix2", dim3(1), 256, nullptr, bh.as<int>(), nb, c1.as<int>(), bo.as<int>(), o1.as<int>(), te1.as<int>(), tr1.as<int>(), tc1.as<int>(), nt1.as<int>());
                O.launch("pf_sort_scatter2", dim3(nb), 256, nullptr, dIds.as<int>(), NP, o1.as<int>(), bo.as<int>(), pt1.as<int>(), sp1.as<int>());
            };
            old_path();
            new_path();
            gpu_sync();
            const int n0 = down<int>(nt0, 1)[0], n1 = down<int>(nt1, 1)[0];
            bool same = n0 == n1 && down<int>(c0, 256) == down<int>(c1, 256) && down<int>(o0, 257) == down<int>(o1, 257) && down<int>(te0, n0) == down<int>(te1, n0) &&
                        down<int>(tr0, n0) == down<int>(tr1, n0) && down<int>(tc0, n0) == down<int>(tc1, n0) && down<int>(pt0, NP) == down<int>(pt1, NP) && down<int>(sp0, NP) == down<int>(sp1, NP);
            std::printf("  sort T=%d: %s", T, same ? "identical" : "DIFFERENT");
            if (perf) std::printf(", old %.3f ms, bucketed %.3f ms", timed(old_path), timed(new_path));
            std::printf("\n");
            CHECK(same);
        }
    }
    {   // GDN conv + norm
        for (int T : {3, 300, 4096}) {
            auto qkvz = rnd(std::size_t(T) * 12288, 101 + T), cw = rnd(8192 * 4, 102, 0.5f), cin = rnd(8192 * 3, 103), ba = rnd(std::size_t(T) * 64, 104), dt = rnd(32, 105), Av = rnd(32, 106);
            auto dq = up(qkvz), dcw = up(cw), dcin = up(cin), dba = up(ba), ddt = up(dt), dAv = up(Av);
            const float eps = 1e-6f;
            DeviceBuffer u0(std::size_t(T) * 8192 * 4), co0(8192 * 12), b0(std::size_t(T) * 128), g0(std::size_t(T) * 128);
            DeviceBuffer u1(std::size_t(T) * 8192 * 4), co1(8192 * 12), b1(std::size_t(T) * 128), g1(std::size_t(T) * 128);
            auto old_path = [&] {
                O.launch("pf_gdn_conv", dim3(32, T), 256, nullptr, dq.as<float>(), dcw.as<float>(), dcin.as<float>(), co0.as<float>(), u0.as<float>(), dba.as<float>(), ddt.as<float>(), dAv.as<float>(), b0.as<float>(), g0.as<float>(), T);
                O.launch("pf_gdn_norm", dim3(T * 32), 128, nullptr, u0.as<float>(), eps);
            };
            auto new_path = [&] {
                O.launch("pf_gdn_convn", dim3(32, T), 256, nullptr, dq.as<float>(), dcw.as<float>(), dcin.as<float>(), co1.as<float>(), u1.as<float>(), dba.as<float>(), ddt.as<float>(), dAv.as<float>(), b1.as<float>(), g1.as<float>(), T, eps);
            };
            old_path();
            new_path();
            gpu_sync();
            auto bytes_eq = [&](const DeviceBuffer& a, const DeviceBuffer& b, std::size_t n) { return down<std::uint32_t>(a, n) == down<std::uint32_t>(b, n); };
            const bool same = bytes_eq(u0, u1, std::size_t(T) * 8192) && bytes_eq(co0, co1, 8192 * 3) && bytes_eq(b0, b1, std::size_t(T) * 32) && bytes_eq(g0, g1, std::size_t(T) * 32);
            std::printf("  gdn conv+norm T=%d: %s", T, same ? "bit-identical" : "DIFFERENT");
            if (perf && T == 4096) std::printf(", old %.3f ms, fused %.3f ms", timed(old_path), timed(new_path));
            std::printf("\n");
            CHECK(same);
        }
    }
}

MAAVO_TEST(prefill_topk_packed) {
    PfLauncher ops("prefill_ops");
    constexpr int top = 512, stride = 32768, rows = 8;
    auto scores = rnd(rows * stride, 69);
    for (int i = 0; i < stride; ++i) {
        scores[i] = 1.f;
        scores[stride + i] = float(i % 7);
        scores[2 * stride + i] = i % 17 ? 0.f : 1.f;
        scores[3 * stride + i] = float(i);
        scores[4 * stride + i] = float(-i);
        // A tie spans tiles, with strictly better scores after the tie cutoff.
        scores[5 * stride + i] = i >= 30000 && i < 30100 ? 2.f : i % 5 == 0 ? 1.f : 0.f;
    }
    auto input = up(scores);
    DeviceBuffer ids(rows * top * sizeof(int)), counts(rows * sizeof(int));
    for (int n : {511, 513, 1023, 1025, 12288, 32766}) {
        for (auto kernel : {"pf_qsa_topk2", "pf_qsa_topk3"}) {
            ops.launch(kernel, dim3(rows), 1024, nullptr, input.as<float>(), stride, n * 4, top, ids.as<int>(), top, counts.as<int>());
            gpu_sync();
            const auto selected = down<int>(ids, rows * top), sizes = down<int>(counts, rows);
            for (int r = 0; r < rows; ++r) {
                const int nv = n + (r + 1) / 4;
                std::vector<int> expected(nv);
                for (int i = 0; i < nv; ++i) expected[i] = i;
                const auto* row = scores.data() + r * stride;
                std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return row[a] > row[b]; });
                expected.resize(std::min(nv, top));
                std::sort(expected.begin(), expected.end());
                CHECK(sizes[r] == static_cast<int>(expected.size()));
                CHECK(std::equal(expected.begin(), expected.end(), selected.begin() + r * top));
            }
        }
    }
}

MAAVO_TEST(prefill_score_tiles) {
    PfLauncher ops("prefill_ops");
    constexpr int top = 512;
    for (auto [pos, rows] : {std::pair{2044, 17}, {2051, 1}, {3023, 32}, {4092, 19}, {49152, 33}, {131040, 32}}) {
        const int blocks = (pos + rows) / 4, stride = blocks + 7;
        auto q = up(rnd(rows * 512, 610));
        auto keys = rnd(blocks * 128, 611);
        std::vector<std::uint16_t> half(keys.size());
        std::transform(keys.begin(), keys.end(), half.begin(), f2h);
        auto k = up(half);
        std::vector<float> expected;
        for (int tile : {128, 256}) {
            // Compare untouched columns and skipped rows as well as visible scores.
            auto scores = up(std::vector<float>(rows * stride, -1.f));
            ops.launch(tile == 128 ? "pf_qsa_score_w" : "pf_qsa_score_w2", dim3((blocks + tile - 1) / tile, (rows + 15) / 16),
                       256, nullptr, q.as<float>(), k.as<std::uint16_t>(), scores.as<float>(), stride, pos, top, rows);
            gpu_sync();
            auto actual = down<float>(scores, rows * stride);
            if (tile == 128) expected = std::move(actual);
            else CHECK(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)) == 0);
        }
    }
}

// A whole run of one chunk of at most 1024 tokens borrows fewer cache slots, with a smaller scratch layout. Memory placement and expert residency change, the
// results must not: last-row logits, window passes, and MTP drafts are compared bit for bit with the feature off. One UD-IQ4_XS cache-mode engine, chunk 4096. The calls alternate between full
// and short loans without waiting for the restores of the loan before, start at aligned and unaligned positions, include a run cancelled after its first chunk, and grow the KV over the
// slot rows that the lendable block used before. cache_audit compares the device tables with the policy's view after every window pass and MTP draft.
MAAVO_TEST(prefill_short_lend_exact) {
    gputest::pool_close();
    const std::string path = gputest::find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    engine::EngineOptions eo;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.experts = engine::ExpertMode::Cache;
    eo.cache_audit = true;
    eo.max_ctx = 16384;
    eo.kv_initial_positions = 2048;   // automatic slot count: every growth beyond this retires slot rows and moves the lendable block
    eo.prefill_chunk = 4096;
    eo.prefix_cache_mib = 512;        // checkpoints inside the last chunk and the re-run of an unaligned tail
    eo.mtp = true;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    auto e = gputest::open_engine(*file, eo, err);
    if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    const std::size_t V = e->config().n_vocab;
    struct Step { int n; bool cancel, decode; };
    const std::vector<Step> steps = {
        {4544, false, false},   // two chunks, ends on a multiple of 64
        {700, false, false},    // short, right after a full loan
        {300, false, true},     // short after short, from an unaligned tail
        {5000, true, false},    // cancelled after one chunk of 4096; the rest is a short run
        {976, false, false},    // with the re-run tail up to 1024 tokens
        {1025, false, false},   // one chunk, one token too long
        {1, false, false},
        {62, false, true},
        {37, false, true},
    };
    int total = 0;
    for (const Step& s : steps) total += s.n;
    std::vector<std::int32_t> ids(total);
    std::mt19937 g(23);
    for (auto& v : ids) v = std::int32_t(1000 + g() % 20000);
    struct Out {
        std::vector<std::vector<float>> logits;
        std::vector<std::int32_t> tokens;
        std::vector<int> cuts;
        int small = 0, full = 0, retired = 0;
        std::uint64_t staged = 0;
    };
    std::size_t full_bytes = 0;
    auto run = [&](bool on) {
        e->debug_set_short_lend(on);
        e->reset();
        Out o;
        int pos = 0;
        std::int32_t next = -1;
        for (const Step& s : steps) {
            const int end = pos + s.n;
            bool cancel = s.cancel;
            while (pos < end) {
                engine::Engine::PrefillLogits w;
                w.lo = end - 1;
                w.hi = end;
                w.fn = [&](int, const float* l) { o.logits.emplace_back(l, l + V); };
                int asked = 0;
                if (cancel) e->set_prefill_cancel([&] { return ++asked == 2; });   // asked before the call, then between its chunks
                const int done = e->prefill(ids.data() + pos, end - pos, &next, &w);
                e->set_prefill_cancel(nullptr);
                const auto& pi = e->prefill_info();
                CHECK(pi.cancelled == cancel);
                CHECK(done > 0 && (cancel ? done < end - pos : done == end - pos));
                if (full_bytes == 0) full_bytes = pi.scratch_bytes;   // the first call has two chunks
                const bool expect = on && !cancel && pi.chunks == 1 && done + pi.rerun_tokens <= 1024;
                CHECK(expect ? pi.scratch_bytes < full_bytes : pi.scratch_bytes == full_bytes);
                ++(expect ? o.small : o.full);
                o.staged += pi.staged_experts;
                o.cuts.push_back(pi.chunks);
                o.cuts.push_back(done);
                o.cuts.push_back(pi.rerun_tokens);
                pos += done;
                cancel = false;
            }
            CHECK(e->n_past() == pos);
            o.tokens.push_back(next);
            if (s.decode) {   // a window pass reads the KV and the experts the loans left behind; then back to the end of the prefill
                const std::int32_t win[4] = {next, 13, 198, 2000};
                std::int32_t am[4] = {-1, -1, -1, -1};
                std::vector<float> l(4 * V);
                e->eval_window(win, 4, pos, am, l.data());
                o.tokens.insert(o.tokens.end(), am, am + 4);
                o.logits.push_back(std::move(l));
                e->rollback(pos);
            }
        }
        // The prefill also filled the MTP cache and left the hidden state of the last position
        std::int32_t drafts[3] = {-1, -1, -1};
        const int hs = -1;
        CHECK(e->mtp_past() == pos);
        e->mtp_draft(pos, &next, &hs, 1, 3, drafts);
        o.tokens.insert(o.tokens.end(), drafts, drafts + 3);
        o.retired = e->stats().cache_slots_retired;
        e->cache_sync();
        CHECK(e->cache_stats().audit_bad == 0 && e->cache_stats().device_bad_ptr == 0);
        return o;
    };
    const Out off = run(false);
    CHECK(off.small == 0 && off.full == 10);
    CHECK(off.staged > 0);
    CHECK(off.retired > 0);   // the KV really took slot rows, so the lendable block moved
    CHECK(off.logits.size() == steps.size() + 3);
    for (int r = 0; r < 2; ++r) {   // twice: the second time from the cache state that short loans left
        const Out on = run(true);
        std::size_t bad = 0;
        CHECK(on.logits.size() == off.logits.size());
        for (std::size_t i = 0; i < on.logits.size(); ++i) {
            CHECK(on.logits[i].size() == off.logits[i].size());
            bad += std::memcmp(on.logits[i].data(), off.logits[i].data(), off.logits[i].size() * sizeof(float)) != 0;
        }
        std::printf("  round %d: %d short and %d full loans (off: %d full), scratch of a full loan %zu bytes, %d slot rows retired, staged %llu (off %llu); %zu of %zu logit blocks differ, tokens %s\n", r, on.small,
                    on.full, off.full, full_bytes, on.retired, (unsigned long long)on.staged, (unsigned long long)off.staged, bad, on.logits.size(), on.tokens == off.tokens ? "equal" : "DIFFERENT");
        CHECK(on.small == 7 && on.full == 3);
        CHECK(on.cuts == off.cuts);
        CHECK(on.tokens == off.tokens);
        CHECK(bad == 0);
    }
}
