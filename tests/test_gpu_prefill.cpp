// Batched prefill kernels (M6.1): per-op GPU tests against the CPU reference (docs/spec/prefill_design.md section 8).
#include <algorithm>
#include <cmath>
#include <cstdio>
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
void sync() { MAAVO_HIP(hipDeviceSynchronize()); }

double rms_rel(const float* a, const double* b, std::size_t n) {
    double d2 = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { const double d = double(a[i]) - b[i]; d2 += d * d; r2 += b[i] * b[i]; }
    return std::sqrt(d2 / (r2 + 1e-30));
}

std::uint16_t f2h(float x) { return quant::float_to_half(x); }
float h2f(std::uint16_t h) { return quant::half_to_float(h); }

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
        sync();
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
        sync();
        auto C2 = down<float>(dC2, std::size_t(M) * N);
        CHECK(std::memcmp(C.data(), C2.data(), C.size() * 4) == 0);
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
    sync();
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
    sync();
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
    const int maxTiles = NP / 64 + 256;
    DeviceBuffer dCnt(256 * 4), dOff(257 * 4), dTE(maxTiles * 4), dTR(maxTiles * 4), dTC(maxTiles * 4), dNT(4), dPT(NP * 4), dSP(NP * 4);
    std::vector<int> zero(256, 0);
    dCnt.upload(zero.data(), 256 * 4);
    O.launch("pf_sort_count", dim3((NP + 255) / 256), 256, nullptr, dIds.as<int>(), NP, dCnt.as<int>());
    O.launch("pf_sort_prefix", dim3(1), 256, nullptr, dCnt.as<int>(), dOff.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>());
    O.launch("pf_sort_scatter", dim3(256), 256, nullptr, dIds.as<int>(), NP, dOff.as<int>(), dPT.as<int>(), dSP.as<int>());
    sync();
    auto off = down<int>(dOff, 257);
    auto pt = down<int>(dPT, NP);
    auto sp = down<int>(dSP, NP);
    const int nt = down<int>(dNT, 1)[0];
    auto te = down<int>(dTE, nt), tr = down<int>(dTR, nt), tc = down<int>(dTC, nt);
    CHECK(off[256] == NP);
    int tiles_expected = 0;
    for (int e = 0; e < 256; ++e) tiles_expected += (off[e + 1] - off[e] + 63) / 64;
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
        DeviceBuffer dH(std::size_t(NP) * 512 * 2), dY(std::size_t(NP) * 2048 * 4);
        const std::string kgu = std::string("pf_moe_gu_") + gsuf[ti_], kdn = std::string("pf_moe_dn_") + gsuf[ti_];
        G.launch(kgu.c_str(), dim3(maxTiles, 8), 256, nullptr, dA.as<std::uint16_t>(), dPT.as<int>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                 dEp.as<unsigned long long>(), dH.as<std::uint16_t>());
        G.launch(kdn.c_str(), dim3(maxTiles, 16), 256, nullptr, dH.as<std::uint16_t>(), dTE.as<int>(), dTR.as<int>(), dTC.as<int>(), dNT.as<int>(),
                 dEp.as<unsigned long long>(), dY.as<float>());
        sync();
        auto H = down<std::uint16_t>(dH, std::size_t(NP) * 512);
        auto Y = down<float>(dY, std::size_t(NP) * 2048);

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
        const double eh = rms_rel(Hg.data(), Hr.data(), Hr.size()), ey = rms_rel(Y.data(), Yr.data(), Yr.size());
        std::printf("  moe %-8s h rms rel %.3e  y rms rel %.3e\n", ti.name, eh, ey);
        CHECK(eh < 2e-3);
        CHECK(ey < 1e-3);
    }
}

// WMMA attention vs the FMA attention kernel (same inputs): sparse selection (512 blocks) + tail at a late position, and an all-cells case at an early one.
MAAVO_TEST(prefill_qsa_attn_wmma_vs_fma) {
    PfLauncher O("prefill_ops");
    for (int pos0 : {3, 5001}) {
        const int T = 6, ctx = pos0 + T + 8, nblk_total = (pos0 + T) / 4;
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
        sync();
        auto a = down<std::uint16_t>(o1, std::size_t(T) * 4096), b = down<std::uint16_t>(o2, std::size_t(T) * 4096);
        std::vector<float> af(a.size());
        std::vector<double> bd(b.size());
        for (std::size_t i = 0; i < a.size(); ++i) { af[i] = h2f(a[i]); bd[i] = h2f(b[i]); }
        const double e = rms_rel(af.data(), bd.data(), af.size());
        std::printf("  pos0 %d: wmma vs fma rms relative %.3e\n", pos0, e);
        CHECK(e < 5e-3);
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
    sync();
    auto So = down<float>(dSo, S.size());
    auto Oo = down<float>(dO, std::size_t(T) * 4096);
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
    O.launch("pf_hc_norm", dim3((T * 4 + 7) / 8), 256, nullptr, dH.as<float>(), dg.as<float>(), dxn.as<std::uint16_t>(), eps, T * 4);
    O.launch("pf_hc_lo", dim3(T), 256, nullptr, dz.as<float>(), 260, 260, dlo.as<std::uint16_t>(), dinj.as<float>());
    O.launch("pf_hc_mix", dim3(T), 256, nullptr, dH.as<float>(), dg.as<float>(), dgate.as<float>(), eps, da32.as<float>(), da16.as<std::uint16_t>(), dabf.as<std::uint16_t>());
    DeviceBuffer dHc(std::size_t(T) * HD * 4);
    dHc.upload(H.data(), H.size() * 4);
    O.launch("pf_combine", dim3(T), 256, nullptr, dHc.as<float>(), dy.as<float>(), dinj.as<float>());
    sync();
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
        sync();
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
    sync();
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
    auto dyp = up(yp), dsh = up(sh), dperm = up(perm);
    DeviceBuffer dy(std::size_t(T) * E * 4);
    O.launch("pf_moe_combine", dim3(T), 256, nullptr, dyp.as<float>(), dperm.as<int>(), dw.as<float>(), dsh.as<float>(), dsg.as<float>(), dy.as<float>());
    sync();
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
        sync();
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
