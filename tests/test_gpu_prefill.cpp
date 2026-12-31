// The batched prefill: its kernels against the CPU reference (src/cpu/ref), and what must not change a bit of its results: where a run is cut, and from where the experts are read.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/config.h"
#include "core/quant/dequant.h"
#include "models/qwen4/ref/layers.h"
#include "cpu/ref/ops.h"
#include "models/qwen4/engine/engine.h"
#include "gpu/device.h"
#include "gpu/gemv.h"
#include "gpu/module.h"
#include "gpu_pool.h"
#include "models/qwen4/kernels/decode_params.h"
#include "models/qwen4/kernels/prefill_params.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::gpu;
using maavo_pf::kStream;
using maavo_pf::kToken;
using maavo_pf::row16;
using maavo_pf::row32;
namespace ref = maavo::cpu::ref;

namespace gputest { extern DeviceInfo g_device; }   // test_main_gpu.cpp

namespace {

using half = std::uint16_t;
using bytes = std::vector<std::uint8_t>;
constexpr int E = 2048, HD = 8192;
constexpr unsigned kBF16 = 30;   // ggml type id

int div_up(int a, int b) { return (a + b - 1) / b; }

model::ModelConfig small_cfg() {
    model::ModelConfig c;
    c.n_embd = E; c.hc = 4; c.hc_lr = 256; c.rms_eps = 1e-6f;
    c.ple_conv_kernel = 4; c.ple_ngram = 3; c.ple_heads_per_ngram = 8;
    c.ssm_d_state = 128; c.ssm_n_group = 16; c.ssm_dt_rank = 32; c.ssm_d_inner = 4096; c.ssm_conv_kernel = 4;
    c.n_head = 16; c.n_head_kv = 2; c.head_dim = 256; c.n_rot = 64; c.rope_freq_base = 1.0e7f;
    c.idx_n_head = 4; c.idx_head_dim = 128; c.idx_top_k = 2048;
    c.compress_ratios = {0, 0, 0, 4};
    c.recurrent = {1, 1, 1, 0};
    c.n_expert = 256; c.n_expert_used = 8; c.n_ff_exp = 512; c.n_ff_shexp = 512;
    return c;
}

ref::ThreadPool& pool() { static ref::ThreadPool p(6); return p; }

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

half f2h(float x) { return quant::float_to_half(x); }
float h2f(half h) { return quant::half_to_float(h); }
float bf2f(half b) { const std::uint32_t u = std::uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
half f2bf(float x) {   // to nearest, ties to even
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<half>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
std::vector<half> halves(const std::vector<float>& v) { std::vector<half> o(v.size()); std::transform(v.begin(), v.end(), o.begin(), f2h); return o; }
std::vector<float> floats(const std::vector<half>& v) { std::vector<float> o(v.size()); std::transform(v.begin(), v.end(), o.begin(), h2f); return o; }

template <class T>
DeviceBuffer up(const std::vector<T>& v) {
    DeviceBuffer d(v.size() * sizeof(T));
    d.upload(v.data(), v.size() * sizeof(T));
    return d;
}
void gpu_sync() { MAAVO_HIP(hipDeviceSynchronize()); }
template <class T>
std::vector<T> down(const DeviceBuffer& d, std::size_t n) {
    gpu_sync();
    std::vector<T> v(n);
    d.download(v.data(), n * sizeof(T), 0);
    return v;
}

// Matrices [..][n] and the residual [T][4][E] in the format of the scratch memory, with a gap behind every row. NaN fills the gaps
template <class T> constexpr int row(int n) { return sizeof(T) == 2 ? row16(n) : row32(n); }
template <class T> constexpr T gap() { if constexpr (sizeof(T) == 2) return 0x7fff; else return std::numeric_limits<float>::quiet_NaN(); }
template <class T>
DeviceBuffer up_rows(const std::vector<T>& v, int n) {
    const std::size_t rows = v.size() / n;
    std::vector<T> x(rows * row<T>(n), gap<T>());
    for (std::size_t r = 0; r < rows; ++r) std::copy_n(&v[r * n], n, &x[r * row<T>(n)]);
    return up(x);
}
template <class T>
std::vector<T> down_rows(const DeviceBuffer& d, std::size_t rows, int n) {
    const auto x = down<T>(d, rows * row<T>(n));
    std::vector<T> v(rows * n);
    for (std::size_t r = 0; r < rows; ++r) std::copy_n(&x[r * row<T>(n)], n, &v[r * n]);
    return v;
}
template <class T> DeviceBuffer room(std::size_t rows, int n) { return DeviceBuffer(rows * row<T>(n) * sizeof(T)); }
DeviceBuffer up_residual(const std::vector<float>& H) {
    std::vector<float> x(H.size() / HD * kToken, std::numeric_limits<float>::quiet_NaN());
    for (std::size_t i = 0; i < H.size() / E; ++i) std::copy_n(&H[i * E], E, &x[i / 4 * kToken + i % 4 * kStream]);
    return up(x);
}
std::vector<float> down_residual(const DeviceBuffer& d, int T) {
    const auto x = down<float>(d, std::size_t(T) * kToken);
    std::vector<float> H(std::size_t(T) * HD);
    for (std::size_t i = 0; i < H.size() / E; ++i) std::copy_n(&x[i / 4 * kToken + i % 4 * kStream], E, &H[i * E]);
    return H;
}

template <class A, class B>
double rms_rel(const A* a, const B* want, std::size_t n) {
    double d2 = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { const double d = double(a[i]) - want[i]; d2 += d * d; r2 += double(want[i]) * want[i]; }
    return std::sqrt(d2 / (r2 + 1e-30));
}
template <class A, class B>
double rms_rel(const std::vector<A>& a, const std::vector<B>& want) {
    CHECK(a.size() == want.size());
    return rms_rel(a.data(), want.data(), a.size());
}
std::size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

// Random blocks (any bytes are a valid block of every type used here) with positive scales, chosen so that the values have about the given rms
bytes rand_weights(WType t, int rows, int cols, unsigned seed, float rms) {
    const auto& ti = wtype_info(t);
    const std::size_t row = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    bytes w(row * rows);
    std::mt19937_64 g(seed);
    for (std::size_t i = 0; i < w.size(); i += 8) { const std::uint64_t v = g(); std::memcpy(&w[i], &v, std::min<std::size_t>(8, w.size() - i)); }
    std::vector<int> offs = {0};
    if (t == WType::Q5_K || t == WType::Q4_K) offs = {0, 2};
    if (t == WType::Q6_K) offs = {208};
    const auto set_scales = [&](float scale) {
        std::mt19937_64 gs(seed + 1);
        std::uniform_real_distribution<float> sd(0.002f * scale, 0.03f * scale);
        for (std::size_t b = 0; b < w.size() / ti.block_bytes; ++b)
            for (int o : offs) { const half h = f2h(sd(gs)); std::memcpy(&w[b * ti.block_bytes + o], &h, 2); }
    };
    set_scales(1.f);
    std::vector<float> x(std::size_t(std::min(rows, 32)) * cols);
    for (std::size_t r = 0; r < x.size() / cols; ++r) quant::dequantize(ti.ggml_id, &w[r * row], &x[r * cols], cols);
    set_scales(rms / float(std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0) / x.size())));
    return w;
}
ref::Mat mat(WType t, const std::uint8_t* w, int in, int out) { return ref::Mat::make(w, wtype_info(t).ggml_id, in, out); }
std::vector<float> times(const ref::Mat& w, const std::vector<float>& x, int T) {   // [T][n_out]
    std::vector<float> y(static_cast<std::size_t>(T) * w.n_out);
    ref::matmul(pool(), w, x.data(), w.n_in, nullptr, T, y.data(), w.n_out);
    return y;
}

} // namespace

// ---- matrix products ---------------------------------------------------------------------------------------------------------------------------------------------

// The strides are longer than the rows. What lies between the rows must be neither read nor written.
MAAVO_TEST(prefill_products) {
    Launcher G("prefill_gemm");
    constexpr int M = 200, N = 260, K = 1024, LDA = K + 16, LDC = N + 12;   // neither M nor N fills the last tile
    const auto x = rnd(std::size_t(M) * LDA, 5);
    const auto run = [&](const std::string& type, bool bf16, const ref::Mat& w, double limit) {
        std::vector<half> A(x.size());
        std::vector<float> Af(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (i % LDA >= K) { A[i] = 0x7fff; continue; }   // NaN in both formats
            A[i] = bf16 ? f2bf(x[i]) : f2h(x[i]);
            Af[i] = bf16 ? bf2f(A[i]) : h2f(A[i]);
        }
        std::vector<float> want(std::size_t(M) * N);
        ref::matmul(pool(), w, Af.data(), LDA, nullptr, M, want.data(), N);
        const auto dA = up(A), dW = up(bytes(w.data, w.data + w.row_bytes * N));
        std::vector<float> C;
        for (const bool small : {false, true}) {
            const auto dC = up(std::vector<float>(std::size_t(M) * LDC, -7.f));
            if (type == "router" && !small) continue;
            G.launch(("pf_gemm_" + type + (small && type != "router" ? "_s" : "")).c_str(), dim3(div_up(N, 128), div_up(M, small ? 64 : 128)), 256, nullptr, dA.as<half>(), LDA, dW.as<std::uint8_t>(), M,
                     N, K, dC.as<float>(), LDC, 0);
            const auto got = down<float>(dC, std::size_t(M) * LDC);
            if (!C.empty()) CHECK(got == C);   // the size of the tiles does not change the sums
            C = got;
            const auto dH = up(halves(std::vector<float>(C.size(), -7.f)));
            G.launch(("pf_gemm_" + type + (small && type != "router" ? "_s" : "")).c_str(), dim3(div_up(N, 128), div_up(M, small ? 64 : 128)), 256, nullptr, dA.as<half>(), LDA, dW.as<std::uint8_t>(), M,
                     N, K, dH.as<half>(), LDC, 1);
            CHECK(down<half>(dH, C.size()) == halves(C));
        }
        std::vector<float> rows;
        for (int m = 0; m < M; ++m) {
            rows.insert(rows.end(), &C[std::size_t(m) * LDC], &C[std::size_t(m) * LDC] + N);
            for (int n = N; n < LDC; ++n) CHECK(C[std::size_t(m) * LDC + n] == -7.f);
        }
        const double e = rms_rel(rows, want);
        std::printf("  %-8s rms relative error %.2e\n", type.c_str(), e);
        CHECK(e < limit);
    };
    for (const WType t : {WType::Q8_0, WType::Q6_K, WType::Q5_K, WType::Q4_K, WType::IQ4_XS, WType::IQ3_XXS, WType::IQ3_S, WType::IQ2_XXS, WType::IQ2_XS, WType::IQ2_S}) {
        const bytes w = rand_weights(t, N, K, 100 + int(t), 0.05f);
        run(wtype_info(t).name, false, mat(t, w.data(), K, N), 1e-3);
    }
    const auto wf = rnd(std::size_t(N) * K, 11, 0.05f);
    std::vector<half> wb(wf.size());
    std::transform(wf.begin(), wf.end(), wb.begin(), f2bf);
    run("bf16", true, ref::Mat::make(wb.data(), kBF16, K, N), 1e-5);
    run("router", false, ref::Mat::make(wb.data(), kBF16, K, N), 1e-5);
}

// ---- hyper-connections -------------------------------------------------------------------------------------------------------------------------------------------

// Into a block, out of it and into the next one. What the block adds to the residual is added on the way into the next one, or in a step of its own. The order in which the workgroups do the parts, and how many
// they are, does not change a bit.
MAAVO_TEST(prefill_hyper_connections) {
    Launcher G("prefill_gemm"), O("prefill_ops");
    const auto cfg = small_cfg();
    constexpr int T = 150, cap = 192, R = 260;   // the kernels want room for a multiple of 64 tokens
    ref::Ctx ctx{pool(), cfg, nullptr, false};
    const auto H = rnd(std::size_t(T) * HD, 1, 2.f, 0.1f), y = rnd(std::size_t(T) * E, 5);
    const auto grown = [&](std::vector<float> v, std::size_t width) { v.resize(cap * width); return v; };
    const auto dy = up_rows(grown(y, E), E), work = up(std::vector<int>(maavo_pf::kHcWork));
    struct Order { int workers, lead, unit; };
    constexpr std::pair<WType, WType> kTypes[] = {{WType::Q8_0, WType::Q6_K}, {WType::Q8_0, WType::Q8_0}, {WType::Q8_0, WType::Q4_K}, {WType::Q5_K, WType::Q5_K}, {WType::Q4_K, WType::Q4_K}};
    for (const auto& [down_type, up_type] : kTypes) {
        const std::string type = std::string(wtype_info(down_type).name) + "_" + wtype_info(up_type).name;
        std::printf("  %-9s", type.c_str());
        const bytes wd[] = {rand_weights(down_type, R, HD, 11, 0.03f), rand_weights(down_type, R, HD, 21, 0.03f)}, wu[] = {rand_weights(up_type, HD, 256, 12, 0.04f), rand_weights(up_type, HD, 256, 22, 0.04f)};
        std::vector<half> first;
        for (const Order o : {Order{90, 88, 4}, Order{1, 8, 1}, Order{7, 8, 2}}) {
            const auto a16 = room<half>(cap, E), abf = room<half>(cap, E);
            DeviceBuffer scale(cap * 16), new_scale(cap * 16), z(4 * cap * maavo_pf::kZ * 4), lo(cap * 512), inj(cap * 16);
            const auto dH = up_residual(grown(H, HD)), alone = up_residual(grown(H, HD));
            std::vector<float> Hw = H, gates;   // the residual, and the gates of the block before
            std::vector<half> got;
            for (unsigned i = 0; i < 2; ++i) {
                const ref::HcWeights w{pos_rnd(HD, 2 + 10 * i, 0.5f, 1.5f), mat(down_type, wd[i].data(), HD, R), mat(up_type, wu[i].data(), 256, HD)};
                const auto dnorm = up(w.norm), dwd = up(wd[i]), dwu = up(wu[i]), dg = up(grown(gates, 4));
                if (i == 0) O.launch("pf_hc_scale", dim3(div_up(4 * T, 8)), 256, nullptr, dH.as<float>(), cfg.rms_eps, 4 * T, scale.as<float>());
                maavo_pf::Hyper h{};
                h.H = dH.as<float>();
                h.y = i > 0 ? dy.as<float>() : h.H;
                h.gates = i > 0 ? dg.as<float>() : nullptr;
                h.norm = dnorm.as<float>();
                h.down = dwd.as<std::uint8_t>();
                h.up = dwu.as<std::uint8_t>();
                h.scale = (i > 0 ? new_scale : scale).as<float>();
                h.new_scale = (i > 0 ? scale : new_scale).as<float>();
                h.new_gates = inj.as<float>();
                h.z = z.as<float>();
                h.lo = lo.as<half>();
                h.a16 = a16.as<half>();
                h.abf = abf.as<half>();
                h.work = work.as<int>();
                h.pitch = cap * maavo_pf::kZ;
                h.T = T;
                h.N = R;
                h.workers = o.workers;
                h.lead = o.lead;
                h.unit = o.unit;
                h.eps = cfg.rms_eps;
                G.launch(("pf_hc_" + type).c_str(), dim3(o.workers), 256, nullptr, h);
                CHECK(down<int>(work, maavo_pf::kHcWork) == std::vector<int>(maavo_pf::kHcWork));
                const auto residual = down_residual(dH, T), next = down<float>(inj, T * 4);
                const auto f16 = down_rows<half>(a16, T, E), bf16 = down_rows<half>(abf, T, E);
                for (const auto* v : {&f16, &bf16}) got.insert(got.end(), v->begin(), v->end());
                if (first.empty()) {
                    if (i > 0) {
                        ref::hc_combine(ctx, Hw.data(), y.data(), gates.data(), T);
                        O.launch("pf_combine", dim3(T), 256, nullptr, alone.as<float>(), dy.as<float>(), dg.as<float>());
                    }
                    const double er = rms_rel(residual, Hw);
                    CHECK(er < 1e-6 && residual == down_residual(alone, T));
                    std::vector<float> a(std::size_t(T) * E), gb;
                    std::vector<float> want(T * 4);
                    ref::hc_mix(ctx, w, Hw.data(), T, a.data(), want.data());
                    for (const half b : bf16) gb.push_back(bf2f(b));
                    const double e[] = {rms_rel(floats(f16), a), rms_rel(gb, a), rms_rel(next, want)};
                    std::printf("; residual %.2e, input %.2e, in BF16 %.2e, gates %.2e", er, e[0], e[1], e[2]);
                    CHECK(e[0] < 1e-3 && e[1] < 5e-3 && e[2] < 1e-3);
                }
                gates = next;
            }
            if (first.empty()) first = got;
            else CHECK(got == first);
        }
        std::printf("\n");
    }
}

// ---- engram injection --------------------------------------------------------------------------------------------------------------------------------------------

// 20 tokens in two chunks. The second one is shorter than the history of 9 vectors.
MAAVO_TEST(prefill_ple) {
    Launcher O("prefill_ops");
    const auto cfg = small_cfg();
    constexpr int T = 20, T1 = 13;
    ref::Ctx ctx{pool(), cfg, nullptr, false};
    const auto key_w = rnd(std::size_t(HD) * E, 31, 1.f / std::sqrt(2048.f)), val_w = rnd(std::size_t(E) * E, 32, 1.f / std::sqrt(2048.f));
    ref::PleWeights w;
    w.key = ref::Mat::from_f32(key_w.data(), E, HD);
    w.value = ref::Mat::from_f32(val_w.data(), E, E);
    w.norm_key = pos_rnd(HD, 33, 0.5f, 1.5f);
    w.norm_query = pos_rnd(HD, 34, 0.5f, 1.5f);
    w.norm_conv = pos_rnd(HD, 35, 0.5f, 1.5f);
    w.conv1d = rnd(std::size_t(HD) * 4, 36, 0.4f);
    ref::PleState st;
    st.reset(cfg);
    const auto in = rnd(std::size_t(T) * E, 37);
    auto Hw = rnd(std::size_t(T) * HD, 38);
    const auto dH = up_residual(Hw), key = up_rows(times(w.key, in, T), HD), value = up_rows(times(w.value, in, T), E);
    ref::ple_forward(ctx, w, st, in.data(), Hw.data(), T);
    const auto dnk = up(w.norm_key), dnq = up(w.norm_query), dnc = up(w.norm_conv), dcv = up(w.conv1d);
    const DeviceBuffer hist[2] = {up(std::vector<float>(9 * HD)), DeviceBuffer(std::size_t(9) * HD * 4)};
    const auto g = room<float>(T, HD), n = room<float>(T, HD);
    for (int c = 0; c < 2; ++c) {
        const int t0 = c ? T1 : 0, len = c ? T - T1 : T1;
        float* const h = dH.as<float>() + std::size_t(t0) * kToken;
        O.launch("pf_ple_gate", dim3(len * 4), 256, nullptr, key.as<float>() + std::size_t(t0) * row32(HD), value.as<float>() + std::size_t(t0) * row32(E), h, dnk.as<float>(), dnq.as<float>(), dnc.as<float>(), cfg.rms_eps,
                 g.as<float>(), n.as<float>());
        O.launch("pf_ple_conv", dim3(HD / 256, len), 256, nullptr, h, g.as<float>(), n.as<float>(), hist[c].as<float>(), dcv.as<float>());
        O.launch("pf_ple_hist", dim3(HD / 256, 9), 256, nullptr, n.as<float>(), hist[c].as<float>(), hist[1 - c].as<float>(), len);
    }
    const double eH = rms_rel(down_residual(dH, T), Hw), eh = rms_rel(down<float>(hist[0], st.hist.size()), st.hist);
    std::printf("  residual %.2e, history %.2e\n", eH, eh);
    CHECK(eH < 2e-5 && eh < 2e-5);
}

// ---- Gated DeltaNet ---------------------------------------------------------------------------------------------------------------------------------------------

namespace {
struct Scan {   // pf_gdn_prep and pf_gdn_scan
    const Launcher& O;
    DeviceBuffer kt, m, p, gs, taken, home;
    Scan(const Launcher& o, int Tmax) : O(o) {
        const std::size_t n = (Tmax + 126) / 64;
        kt = DeviceBuffer(n * 16 * 64 * 128 * 2);
        for (DeviceBuffer* b : {&m, &p}) *b = DeviceBuffer(n * 32 * 10 * 256 * 2);
        gs = DeviceBuffer(n * 32 * 128 * 4);
        taken = DeviceBuffer(8);
        home = up(std::vector<int>{-1});
    }
    // T tokens from position pos0 on. mid: the state behind the first `rows` tokens
    void run(const half* u, const float* beta, const float* gdec, const float* Sin, float* Sout, half* o, int T, int pos0, float* mid = nullptr, int rows = 0) const {
        const int lead = pos0 & 63, groups = div_up(lead + T, 64);
        O.launch("pf_gdn_prep", dim3(16, groups), 256, nullptr, u, beta, gdec, T, lead, kt.as<half>(), m.as<half>(), p.as<half>(), gs.as<float>(), taken.as<int>());
        O.launch("pf_gdn_scan", dim3(maavo_pf::kScanBlocks), 128, nullptr, u, kt.as<half>(), m.as<half>(), p.as<half>(), gs.as<float>(), Sin, Sout, o, T, lead, groups, mid,
                 mid ? (lead + rows - 1) >> 6 : -1, taken.as<int>(), home.as<int>());
    }
};
} // namespace

// The whole block but for its matrix products: 200 tokens in two chunks
MAAVO_TEST(prefill_gdn) {
    Launcher O("prefill_ops");
    const auto cfg = small_cfg();
    constexpr int T = 200, T1 = 128;
    const float eps = cfg.rms_eps, sc = 1.f / std::sqrt(2048.f);
    ref::Ctx ctx{pool(), cfg, nullptr, false};
    const auto wq = rnd(std::size_t(12288) * E, 41, sc), wb = rnd(std::size_t(64) * E, 42, sc), wo = rnd(std::size_t(E) * 4096, 43, 1.f / 64.f);
    ref::GdnWeights w;
    w.qkvz = ref::Mat::from_f32(wq.data(), E, 12288);
    w.beta_alpha = ref::Mat::from_f32(wb.data(), E, 64);
    w.out = ref::Mat::from_f32(wo.data(), 4096, E);
    w.conv1d = rnd(std::size_t(HD) * 4, 44, 0.5f);
    w.dt = rnd(32, 45);
    w.a = pos_rnd(32, 46, -1.f, -0.01f);
    w.norm = pos_rnd(128, 47, 0.5f, 1.5f);
    ref::GdnState st;
    st.reset(cfg);
    st.S = rnd(st.S.size(), 49, 0.05f);
    const auto a = rnd(std::size_t(T) * E, 48);
    const auto qkvz = up_rows(halves(times(w.qkvz, a, T)), 12288), ba = up(times(w.beta_alpha, a, T));
    const auto S = up(st.S), conv = up(st.conv), dcw = up(w.conv1d), ddt = up(w.dt), da = up(w.a), dn = up(w.norm);
    std::vector<float> y(std::size_t(T) * E);
    ref::gdn_forward(ctx, w, st, a.data(), T, y.data());
    const Scan scan(O, T);
    const auto u = room<half>(T, HD), o = room<half>(T, 4096), o16 = room<half>(T, 4096);
    DeviceBuffer beta(T * 32 * 4), gdec(T * 32 * 4), conv_mid(HD * 3 * 4), conv_end(HD * 3 * 4), conv_part(HD * 3 * 4);
    for (int c = 0; c < 2; ++c) {
        const int t0 = c ? T1 : 0, n = c ? T - T1 : T1;
        const half* const x = qkvz.as<half>() + std::size_t(t0) * row16(12288);
        const float* const from = (c ? conv_mid : conv).as<float>();
        O.launch("pf_gdn_conv", dim3(8, div_up(n, 8)), 256, nullptr, x, dcw.as<float>(), from, (c ? conv_end : conv_mid).as<float>(), u.as<half>(), ba.as<float>() + t0 * 64, ddt.as<float>(), da.as<float>(),
                 beta.as<float>(), gdec.as<float>(), n, eps);
        if (c) O.launch("pf_gdn_convstate", dim3(HD / 256), 256, nullptr, x, from, conv_part.as<float>(), n);
        scan.run(u.as<half>(), beta.as<float>(), gdec.as<float>(), S.as<float>(), S.as<float>(), o.as<half>(), n, t0);
        O.launch("pf_gdn_out", dim3(4, div_up(n, 4)), 256, nullptr, o.as<half>(), x, dn.as<float>(), eps, n, o16.as<half>() + std::size_t(t0) * row16(4096));
    }
    const auto end = down<float>(conv_end, HD * 3);
    const double e[] = {rms_rel(times(w.out, floats(down_rows<half>(o16, T, 4096)), T), y), rms_rel(down<float>(S, st.S.size()), st.S), rms_rel(end, st.conv)};
    std::printf("  output %.2e, state %.2e, state of the convolution %.2e\n", e[0], e[1], e[2]);
    CHECK(e[0] < 3e-3 && e[1] < 2e-3 && e[2] < 3e-4);   // the state of the convolution holds inputs that went through F16
    CHECK(down<float>(conv_part, HD * 3) == end);
}

// The scan against the recurrence in F64, and its rule: a run that is cut at a multiple of 64 positions gives the same bits as one in a piece
MAAVO_TEST(prefill_gdn_scan) {
    Launcher O("prefill_ops");
    constexpr int D = 128, TM = 300;
    for (const bool strong : {false, true}) {   // exponents of the decay in [-0.5, 0] and in [-5, 0], where most factors of a sub-chunk underflow
        auto u = rnd(std::size_t(TM) * HD, 7 + strong, 0.3f);
        for (int i = 0; i < TM * 32; ++i) {   // q and k come normalised
            float* const x = &u[std::size_t(i / 32) * HD + (i % 32) * D];
            const double s = std::sqrt(std::inner_product(x, x + D, x, 0.0));
            for (int d = 0; d < D; ++d) x[d] = float(x[d] / s);
        }
        const auto hu = halves(u);
        u = floats(hu);
        const auto beta = pos_rnd(TM * 32, 9, 0.f, 1.f), gdec = pos_rnd(TM * 32, 10, strong ? -5.f : -0.5f, 0.f), S = rnd(std::size_t(32) * D * D, 12, 0.05f);
        const auto du = up_rows(hu, HD), db = up(beta), dg = up(gdec), dS = up(S), dO = room<half>(TM, 4096);
        DeviceBuffer dSo(S.size() * 4), mid(S.size() * 4);
        Scan scan(O, TM);
        double worst_o = 0, worst_s = 0;
        for (const auto& [T, pos0] : {std::pair{1, 0}, {1, 77}, {37, 0}, {64, 64}, {100, 13}, {200, 63}, {300, 5}}) {
            scan.run(du.as<half>(), db.as<float>(), dg.as<float>(), dS.as<float>(), dSo.as<float>(), dO.as<half>(), T, pos0);
            const auto So = down<float>(dSo, S.size()), Oo = floats(down_rows<half>(dO, T, 4096));
            std::vector<double> wantS, wantO;
            std::vector<float> gotS, gotO;
            for (const int j : {0, 5, 16, 31})
                for (int c = 0; c < D; ++c) {
                    const std::size_t row = (std::size_t(j) * D + c) * D;
                    std::vector<double> r(S.begin() + row, S.begin() + row + D);
                    for (int t = 0; t < T; ++t) {
                        const float *q = &u[std::size_t(t) * HD + (j & 15) * D], *k = q + 2048;
                        const double decay = std::exp(double(gdec[t * 32 + j]));
                        for (double& v : r) v *= decay;
                        const double delta = (u[std::size_t(t) * HD + 4096 + j * D + c] - std::inner_product(r.begin(), r.end(), k, 0.0)) * beta[t * 32 + j];
                        for (int i = 0; i < D; ++i) r[i] += k[i] * delta;
                        wantO.push_back(std::inner_product(r.begin(), r.end(), q, 0.0) / std::sqrt(double(D)));
                        gotO.push_back(Oo[std::size_t(t) * 4096 + j * D + c]);
                    }
                    wantS.insert(wantS.end(), r.begin(), r.end());
                    gotS.insert(gotS.end(), So.begin() + row, So.begin() + row + D);
                }
            worst_o = std::max(worst_o, rms_rel(gotO, wantO));
            worst_s = std::max(worst_s, rms_rel(gotS, wantS));
        }
        std::printf("  %s decay: worst output %.2e, state %.2e\n", strong ? "strong" : "weak", worst_o, worst_s);
        CHECK(worst_o < 2e-3 && worst_s < 2e-3);

        const auto one = [&](const float* in, float* out, float* half_way = nullptr, int rows = 0) {
            scan.run(du.as<half>(), db.as<float>(), dg.as<float>(), in, out, dO.as<half>(), TM, 0, half_way, rows);
            return floats(down_rows<half>(dO, TM, 4096));
        };
        const auto O1 = one(dS.as<float>(), dSo.as<float>()), S1 = down<float>(dSo, S.size());
        const int here = 0;   // the workgroups on the WGP with this number leave their part to others
        scan.home.upload(&here, 4);
        CHECK(differing(one(dS.as<float>(), dSo.as<float>()), O1) == 0 && differing(down<float>(dSo, S.size()), S1) == 0);
        CHECK(down<int>(scan.taken, 2)[1] > 0);
        const auto place = up(S);   // the state is written where it was read
        CHECK(differing(one(place.as<float>(), place.as<float>()), O1) == 0 && differing(down<float>(place, S.size()), S1) == 0);
        for (const int c : {128, 192}) {
            CHECK(differing(one(dS.as<float>(), dSo.as<float>(), mid.as<float>(), c), O1) == 0);
            DeviceBuffer Sc(S.size() * 4);
            scan.run(du.as<half>(), db.as<float>(), dg.as<float>(), dS.as<float>(), Sc.as<float>(), dO.as<half>(), c, 0);
            CHECK(differing(down<float>(Sc, S.size()), down<float>(mid, S.size())) == 0);
            scan.run(du.as<half>() + std::size_t(c) * row16(HD), db.as<float>() + c * 32, dg.as<float>() + c * 32, Sc.as<float>(), dSo.as<float>(), dO.as<half>() + std::size_t(c) * row16(4096), TM - c, c);
            CHECK(differing(floats(down_rows<half>(dO, TM, 4096)), O1) == 0 && differing(down<float>(dSo, S.size()), S1) == 0);
        }
    }
}

// ---- sparse attention -------------------------------------------------------------------------------------------------------------------------------------------

namespace {
struct Int8Rows {   // the int8 layout of the KV cache: a scale for every row and KV head
    std::vector<std::int8_t> q;
    std::vector<half> scale;
    std::vector<float> value;
    explicit Int8Rows(const std::vector<float>& x) : q(x.size()), scale(x.size() / 256), value(x.size()) {
        for (std::size_t r = 0; r < scale.size(); ++r) {
            float most = 0.f;
            for (int d = 0; d < 256; ++d) most = std::max(most, std::fabs(x[r * 256 + d]));
            scale[r] = f2h(most / 127.f);
            for (int d = 0; d < 256; ++d) {
                q[r * 256 + d] = std::int8_t(std::clamp(std::lround(x[r * 256 + d] / h2f(scale[r])), -127l, 127l));
                value[r * 256 + d] = q[r * 256 + d] * h2f(scale[r]);
            }
        }
    }
};
} // namespace

// Random selections, which neighbouring tokens share only in part, at the first positions and far behind the limit of 512 blocks; odd and even first positions and numbers of tokens
MAAVO_TEST(prefill_attention) {
    Launcher O("prefill_ops");
    constexpr int top = 512, stride = 528, unions = 2 * 513;
    for (const int pos0 : {3, 5001, 5002, 5003}) {
        const int T = pos0 == 5002 ? 7 : 6, cells = pos0 + T;
        std::mt19937 g(77 + pos0);
        const auto q = rnd(std::size_t(T) * 4096, 90 + pos0, 0.5f), raw = rnd(std::size_t(T) * HD, 91 + pos0), K = rnd(std::size_t(cells) * 512, 92 + pos0, 0.5f), V = rnd(std::size_t(cells) * 512, 93 + pos0);
        std::vector<int> sel(std::size_t(T) * stride), nsel(T);
        std::vector<std::vector<int>> seen(T);
        for (int t = 0; t < T; ++t) {
            std::vector<int> all((pos0 + t + 1) / 4);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), g);
            all.resize(std::min<std::size_t>(all.size(), top));
            std::sort(all.begin(), all.end());
            nsel[t] = int(all.size());
            std::copy(all.begin(), all.end(), &sel[std::size_t(t) * stride]);
            for (const int b : all) for (int i = 0; i < 4; ++i) seen[t].push_back(4 * b + i);
            for (int c = (pos0 + t + 1) / 4 * 4; c <= pos0 + t; ++c) seen[t].push_back(c);   // and the block that is not complete yet
        }
        const auto dq = up_rows(q, 4096), draw = up_rows(raw, HD), dsel = up(sel), dn = up(nsel), out = room<half>(T, 4096);
        const int pairs = div_up(pos0 + T, 2) - pos0 / 2;
        DeviceBuffer ub(std::size_t(pairs) * unions * 4), nub(pairs * 4);
        O.launch("pf_qsa_union", dim3(pairs), 256, nullptr, dsel.as<int>(), stride, dn.as<int>(), T, pos0, ub.as<unsigned>(), unions, nub.as<int>());
        for (const bool i8 : {false, true}) {
            const Int8Rows K8(K), V8(V);
            const auto Kv = i8 ? K8.value : floats(halves(K)), Vv = i8 ? V8.value : floats(halves(V));
            const auto dK = i8 ? up(K8.q) : up(halves(K)), dV = i8 ? up(V8.q) : up(halves(V)), dKs = up(K8.scale), dVs = up(V8.scale);
            O.launch(i8 ? "pf_qsa_attn_i8" : "pf_qsa_attn_f16", dim3(pairs, 2), 256, nullptr, dq.as<float>(), draw.as<float>(), dK.as<half>(), dV.as<half>(), ub.as<unsigned>(), unions, nub.as<int>(),
                     out.as<half>(), T, pos0, 1.0f / 16.0f, dKs.as<half>(), dVs.as<half>());
            std::vector<double> want(std::size_t(T) * 4096);
            pool().parallel_for(T * 16, 1, [&](std::int64_t i, std::int64_t to, int) {
                for (; i < to; ++i) {
                    const std::size_t t = i / 16, h = i % 16, kv = h / 8;
                    std::vector<double> s, o(256);
                    for (const int c : seen[t]) s.push_back(std::inner_product(&q[(t * 16 + h) * 256], &q[(t * 16 + h) * 256] + 256, &Kv[(std::size_t(c) * 2 + kv) * 256], 0.0) / 16);
                    const double most = *std::max_element(s.begin(), s.end());
                    double sum = 0;
                    for (std::size_t n = 0; n < s.size(); ++n) {
                        const double p = std::exp(s[n] - most);
                        sum += p;
                        for (int d = 0; d < 256; ++d) o[d] += p * Vv[(std::size_t(seen[t][n]) * 2 + kv) * 256 + d];
                    }
                    for (int d = 0; d < 256; ++d) want[(t * 16 + h) * 256 + d] = o[d] / sum / (1 + std::exp(-double(raw[(t * 32 + h * 2 + 1) * 256 + d])));
                }
            });
            const double e = rms_rel(floats(down_rows<half>(out, T, 4096)), want);
            std::printf("  %d tokens from position %d, %s: %.2e\n", T, pos0, i8 ? "int8" : "F16", e);
            CHECK(e < 5e-3);
        }
    }
}

MAAVO_TEST(prefill_scores) {
    Launcher O("prefill_ops");
    constexpr int top = 512;
    double worst = 0;
    for (const auto& [pos, T] : {std::pair{2044, 17}, {2051, 1}, {3023, 32}, {4092, 19}, {49152, 33}}) {
        const int blocks = (pos + T) / 4, stride = blocks + 7;
        const auto q = rnd(std::size_t(T) * 512, 610), keys = floats(halves(rnd(std::size_t(blocks) * 128, 611)));
        const auto dq = up_rows(q, 512), dk = up(halves(keys)), dS = up(std::vector<float>(std::size_t(T) * stride, -1.f));
        O.launch("pf_qsa_score", dim3(div_up(blocks, 256), div_up(T, 16)), 256, nullptr, dq.as<float>(), dk.as<half>(), dS.as<float>(), stride, pos, top, T);
        const auto S = down<float>(dS, std::size_t(T) * stride);
        for (int t = 0; t < T; ++t) {
            const int visible = (pos + t + 1) / 4, n = visible > top ? visible : 0;   // up to 512 blocks: nothing has to be chosen
            std::vector<double> want(n);
            for (int b = 0; b < n; ++b)
                for (int h = 0; h < 4; ++h) want[b] += std::max(0.0, std::inner_product(&q[(std::size_t(t) * 4 + h) * 128], &q[(std::size_t(t) * 4 + h) * 128] + 128, &keys[std::size_t(b) * 128], 0.0)) / std::sqrt(128.0);
            if (n) worst = std::max(worst, rms_rel(&S[std::size_t(t) * stride], want.data(), n));
            for (int b = n; b < stride; ++b) CHECK(S[std::size_t(t) * stride + b] == -1.f);
        }
    }
    std::printf("  worst row %.2e\n", worst);
    CHECK(worst < 1e-5);
}

// The best 512 blocks, the lower one of equals
MAAVO_TEST(prefill_topk) {
    Launcher O("prefill_ops");
    constexpr int top = 512, stride = 32768, rows = 8;
    auto scores = rnd(rows * stride, 69);
    for (int i = 0; i < stride; ++i) {
        scores[i] = 1.f;
        scores[stride + i] = float(i % 7);
        scores[2 * stride + i] = i % 17 ? 0.f : 1.f;
        scores[3 * stride + i] = float(i);
        scores[4 * stride + i] = float(-i);
        scores[5 * stride + i] = i >= 30000 && i < 30100 ? 2.f : i % 5 == 0 ? 1.f : 0.f;   // better ones behind the last of the equals that is taken
    }
    const auto in = up(scores);
    DeviceBuffer ids(rows * top * 4), counts(rows * 4);
    for (const int n : {511, 513, 1023, 1025, 12288, 32766}) {
        O.launch("pf_qsa_topk", dim3(rows), 1024, nullptr, in.as<float>(), stride, n * 4, top, ids.as<int>(), top, counts.as<int>());
        const auto got = down<int>(ids, rows * top), sizes = down<int>(counts, rows);
        for (int r = 0; r < rows; ++r) {
            std::vector<int> want(n + (r + 1) / 4);
            std::iota(want.begin(), want.end(), 0);
            const float* const s = &scores[r * stride];
            std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return s[a] > s[b]; });
            want.resize(std::min<std::size_t>(want.size(), top));
            std::sort(want.begin(), want.end());
            CHECK(sizes[r] == int(want.size()) && std::equal(want.begin(), want.end(), &got[r * top]));
        }
    }
}

// The whole block but for its matrix products: 2300 tokens in two chunks, the second one from an odd position on. Behind position 2050 the blocks are chosen by their scores, and rounding may choose
// another one of nearly equals.
MAAVO_TEST(prefill_qsa) {
    Launcher O("prefill_ops");
    const auto cfg = small_cfg();
    constexpr int T = 2300, T1 = 1401, top = 512, stride = T / 4 + 16, SEL = 528, UB = 2 * 513;
    ref::Ctx ctx{pool(), cfg, nullptr, true};
    const float sc = 1.f / std::sqrt(2048.f), theta = std::pow(cfg.rope_freq_base, -2.0f / float(cfg.n_rot));
    const auto wq = rnd(std::size_t(HD) * E, 71, sc), wk = rnd(std::size_t(512) * E, 72, sc), wv = rnd(std::size_t(512) * E, 73, sc), wo = rnd(std::size_t(E) * 4096, 74, 1.f / 64.f),
               wiq = rnd(std::size_t(512) * E, 75, sc), wik = rnd(std::size_t(128) * E, 76, sc);
    ref::QsaWeights w;
    w.q = ref::Mat::from_f32(wq.data(), E, HD);
    w.k = ref::Mat::from_f32(wk.data(), E, 512);
    w.v = ref::Mat::from_f32(wv.data(), E, 512);
    w.o = ref::Mat::from_f32(wo.data(), 4096, E);
    w.idx_q = ref::Mat::from_f32(wiq.data(), E, 512);
    w.idx_k = ref::Mat::from_f32(wik.data(), E, 128);
    w.q_norm = pos_rnd(256, 77, 0.5f, 1.5f);
    w.k_norm = pos_rnd(256, 78, 0.5f, 1.5f);
    w.idx_q_norm = pos_rnd(128, 79, 0.5f, 1.5f);
    w.idx_k_norm = pos_rnd(128, 80, 0.5f, 1.5f);
    ref::QsaState st;
    const auto a = rnd(std::size_t(T) * E, 81);
    std::vector<float> y(std::size_t(T) * E);
    ref::qsa_forward(ctx, w, st, 3, a.data(), 0, T, y.data());
    const auto Q = up_rows(times(w.q, a, T), HD), K = up_rows(times(w.k, a, T), 512), V = up_rows(times(w.v, a, T), 512), Ik = up_rows(times(w.idx_k, a, T), 128), Iq = up_rows(times(w.idx_q, a, T), 512);
    const auto dqn = up(w.q_norm), dkn = up(w.k_norm), diqn = up(w.idx_q_norm), dikn = up(w.idx_k_norm);
    for (const bool i8 : {false, true}) {
        DeviceBuffer Kc(std::size_t(T) * 1024), Vc(std::size_t(T) * 1024), Ks(T * 4), Vs(T * 4), rawk(std::size_t(T) * 256), pooled(std::size_t(T / 4) * 256);
        const auto Qn = room<float>(T, 4096), IQn = room<float>(T, 512), o = room<half>(T, 4096);
        DeviceBuffer scores(std::size_t(T) * stride * 4), sel(std::size_t(T) * SEL * 4), nsel(T * 4), ub(std::size_t(T / 2 + 1) * UB * 4), nub((T / 2 + 1) * 4);
        for (int c = 0; c < 2; ++c) {
            const int p = c ? T1 : 0, n = c ? T - T1 : T1, first = p / 4, blocks = (p + n) / 4, pairs = div_up(p + n, 2) - p / 2;
            const auto from = [&](const DeviceBuffer& b, int width) { return b.as<float>() + std::size_t(p) * row32(width); };
            O.launch("pf_qsa_prep", dim3(23, n), 256, nullptr, from(Q, HD), from(K, 512), from(V, 512), from(Ik, 128), from(Iq, 512), dqn.as<float>(), dkn.as<float>(), diqn.as<float>(), Qn.as<float>(), IQn.as<float>(),
                     Kc.as<half>(), Vc.as<half>(), rawk.as<half>(), p, theta, 64, cfg.rms_eps, 0, Ks.as<half>(), Vs.as<half>(), i8 ? 1 : 0);
            O.launch("pf_qsa_pool", dim3(blocks - first), 128, nullptr, rawk.as<half>(), pooled.as<half>(), dikn.as<float>(), first, theta, 64, cfg.rms_eps);
            O.launch("pf_qsa_score", dim3(div_up(blocks, 256), div_up(n, 16)), 256, nullptr, IQn.as<float>(), pooled.as<half>(), scores.as<float>(), stride, p, top, n);
            O.launch("pf_qsa_topk", dim3(n), 1024, nullptr, scores.as<float>(), stride, p, top, sel.as<int>(), SEL, nsel.as<int>());
            O.launch("pf_qsa_union", dim3(pairs), 256, nullptr, sel.as<int>(), SEL, nsel.as<int>(), n, p, ub.as<unsigned>(), UB, nub.as<int>());
            O.launch(i8 ? "pf_qsa_attn_i8" : "pf_qsa_attn_f16", dim3(pairs, 2), 256, nullptr, Qn.as<float>(), from(Q, HD), Kc.as<half>(), Vc.as<half>(), ub.as<unsigned>(), UB, nub.as<int>(),
                     o.as<half>() + std::size_t(p) * row16(4096), n, p, 1.0f / 16.0f, Ks.as<half>(), Vs.as<half>());
        }
        const auto got = times(w.o, floats(down_rows<half>(o, T, 4096)), T);
        const double limit = i8 ? 3e-2 : 5e-3;   // the reference keeps F16
        double worst = 0;
        int far = 0;
        for (int t = 0; t < T; ++t) {
            const double r = rms_rel(&got[std::size_t(t) * E], &y[std::size_t(t) * E], E);
            if (t <= 2050) worst = std::max(worst, r);
            else far += r > limit;
        }
        std::printf("  %s: worst token up to position 2050 %.2e; %d of the %d behind it above %.0e\n", i8 ? "int8" : "F16", worst, far, T - 2051, limit);
        CHECK(worst < limit && far <= 3);
    }
}

// ---- experts ---------------------------------------------------------------------------------------------------------------------------------------------------

// Among equal scores the lower expert comes first
MAAVO_TEST(prefill_router) {
    Launcher G("prefill_gemm"), O("prefill_ops");
    constexpr int T = 300;
    const auto a16 = halves(rnd(std::size_t(T) * E, 62));
    const auto a = floats(a16), gate = rnd(E, 63, 0.05f), wf = rnd(std::size_t(256) * E, 64, 0.05f);
    std::vector<half> W(wf.size());
    std::transform(wf.begin(), wf.end(), W.begin(), f2bf);
    std::mt19937 g(61);
    std::vector<float> ties(T * 256);
    for (float& v : ties) v = float(g() % 30) * 0.25f;
    const auto dW = up(W), da = up_rows(a16, E), dg = up(gate), dt = up(ties);
    DeviceBuffer ids(T * 32), wts(T * 32), sg(T * 4), logits(T * 1024);
    G.launch("pf_gemm_router", dim3(2, div_up(T, 64)), 256, nullptr, da.as<half>(), row16(E), dW.as<std::uint8_t>(), T, 256, E, logits.as<float>(), 256, 0);
    const auto compare = [&](const char* what, const DeviceBuffer& scores, const std::vector<float>& z) {
        O.launch("pf_route", dim3(div_up(T, 8)), 256, nullptr, scores.as<float>(), dg.as<float>(), da.as<half>(), T, ids.as<int>(), wts.as<float>(), sg.as<float>());
        std::vector<int> id(T * 8);
        std::vector<float> wt(T * 8), sh(T);
        for (int t = 0; t < T; ++t) {
            ref::moe_route(&z[t * 256], 256, 8, &id[t * 8], &wt[t * 8]);
            sh[t] = ref::sigmoid(float(std::inner_product(gate.begin(), gate.end(), &a[std::size_t(t) * E], 0.0)));
        }
        const double e = rms_rel(down<float>(wts, T * 8), wt), eg = rms_rel(down<float>(sg, T), sh);
        std::printf("  %-12s weights %.2e, gate %.2e\n", what, e, eg);
        CHECK(down<int>(ids, T * 8) == id);
        CHECK(e < 1e-5 && eg < 1e-6);
    };
    compare("router", logits, times(ref::Mat::make(W.data(), kBF16, E, 256), a, T));
    compare("equal scores", dt, ties);
}

namespace {
// The pairs (token, choice) of a layer, sorted by expert and cut into tiles
struct Plan {
    int T, pairs, blocks, most;
    DeviceBuffer ids, hist, first, count, pair_tok, slot, tiles, ranges, where, bad, known;
    Plan(const Launcher& O, const std::vector<int>& id, const maavo_pf::Away& away, const std::vector<unsigned long long>& table, const maavo_pk::PCacheRng* range, int layer = 0)
        : T(int(id.size()) / 8), pairs(8 * T), blocks(div_up(pairs, 1024)), most(std::min(pairs, pairs / 128 + 256)), ids(up(id)), hist(blocks * 1024), first(blocks * 1024), count(1024), pair_tok(pairs * 4),
          slot(pairs * 4), tiles(most * sizeof(maavo_pf::Tile)), ranges(sizeof(maavo_pf::TileRanges)), where(up(std::vector<unsigned long long>(768))), bad(up(std::vector<unsigned>(4))), known(up(std::vector<unsigned>(1))) {
        const auto dt = up(table);
        DeviceBuffer dr(sizeof(maavo_pk::PCacheRng));
        if (range) dr.upload(range, sizeof *range);
        O.launch("pf_sort_count", dim3(blocks), 256, nullptr, ids.as<int>(), pairs, hist.as<int>());
        O.launch("pf_moe_plan", dim3(1), 256, nullptr, hist.as<int>(), blocks, away, dt.as<maavo_pk::PExpert>(), range ? dr.as<maavo_pk::PCacheRng>() : nullptr, layer, count.as<int>(), first.as<int>(),
                 tiles.as<maavo_pf::Tile>(), ranges.as<maavo_pf::TileRanges>(), where.as<unsigned long long>(), bad.as<unsigned>(), known.as<unsigned>(), 7u);
        O.launch("pf_sort_scatter", dim3(blocks), 256, nullptr, ids.as<int>(), pairs, first.as<int>(), pair_tok.as<int>(), slot.as<int>());
        CHECK(down<unsigned>(known, 1)[0] == 7u);
    }
};
std::vector<int> random_routes(int T, int experts, int seed) {   // expert 1 is popular
    std::mt19937 g(seed);
    std::vector<int> ids, all(experts);
    std::iota(all.begin(), all.end(), 0);
    for (int t = 0; t < T; ++t) {
        std::shuffle(all.begin(), all.end(), g);
        if (std::find(all.begin(), all.begin() + 8, 1) == all.begin() + 8) all[0] = 1;
        ids.insert(ids.end(), all.begin(), all.begin() + 8);
        std::iota(all.begin(), all.end(), 0);
    }
    return ids;
}
} // namespace

MAAVO_TEST(prefill_moe_plan) {
    Launcher O("prefill_ops");
    constexpr int T = 300;   // 2400 pairs: three workgroups, the last one not full
    const auto ids = random_routes(T, 200, 21);
    maavo_pk::PCacheRng range{};
    range.host_lo = 0x100000000ull; range.host_hi = 0x110000000ull;
    range.arena_lo = 0x200000000ull; range.arena_hi = 0x210000000ull;
    range.stride = 0x1000;
    for (int k = 0; k < 3; ++k) range.off[k] = 0x400 * k;
    maavo_pf::Away away{};
    std::vector<unsigned long long> table(768);
    const auto gone = [](int e) { return e % 3 == 1; };
    for (int e = 0; e < 256; ++e) {
        if (gone(e)) away.bits[e >> 5] |= 1u << (e & 31);
        for (int k = 0; k < 3; ++k) table[e * 3 + k] = (gone(e) ? range.host_lo : range.arena_lo) + e * range.stride + range.off[k];
    }
    {
        const Plan p(O, ids, away, table, &range);
        const auto count = down<int>(p.count, 256), pair_tok = down<int>(p.pair_tok, p.pairs), slot = down<int>(p.slot, p.pairs);
        const auto r = down<maavo_pf::TileRanges>(p.ranges, 1)[0];
        const auto tiles = down<maavo_pf::Tile>(p.tiles, r.all.end);
        const auto where = down<unsigned long long>(p.where, 768);
        std::vector<int> order(p.pairs);   // the pairs of an expert keep their order
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
        for (int i = 0; i < p.pairs; ++i) CHECK(pair_tok[i] == order[i] / 8 && slot[order[i]] == i);
        std::vector<maavo_pf::Tile> want[2];
        for (int e = 0, at = 0; e < 256; at += count[e++]) {
            CHECK(count[e] == int(std::count(ids.begin(), ids.end(), e)));
            for (int i = 0; i < count[e]; i += 128) want[gone(e)].push_back({e, at + i, std::min(128, count[e] - i), 0});
            for (int k = 0; k < 3; ++k) CHECK(where[e * 3 + k] == (gone(e) ? 0 : table[e * 3 + k]));   // the feed names the others
        }
        const int here = int(want[0].size()), all = here + int(want[1].size());
        want[0].insert(want[0].end(), want[1].begin(), want[1].end());
        CHECK(r.here.first == 0 && r.here.end == here && r.away.first == here && r.away.end == all && r.all.first == 0 && r.all.end == all);
        CHECK(std::memcmp(tiles.data(), want[0].data(), tiles.size() * sizeof tiles[0]) == 0);
        CHECK(down<unsigned>(p.bad, 1)[0] == 0);
    }
    // Pointers that lead nowhere or contradict the host are counted, and the last one is named
    const auto bad = [&](int e, int k, unsigned long long value) {
        auto t = table;
        t[e * 3 + k] = value;
        const Plan p(O, ids, away, t, &range, 17);
        CHECK(down<unsigned long long>(p.where, 768)[e * 3 + k] == (gone(e) ? 0 : value >= range.host_lo && value < range.host_hi ? value : range.host_lo + e * range.stride + range.off[k]));
        return down<unsigned>(p.bad, 4);
    };
    CHECK((bad(5, 1, 0x300000000ull) == std::vector<unsigned>{1, 17, 5, 1}));
    CHECK((bad(4, 2, 0) == std::vector<unsigned>{1, 17, 4, 2}));
    CHECK((bad(3, 0, range.host_lo) == std::vector<unsigned>{1, 17, 3, 3}));
    CHECK((bad(4, 0, range.arena_lo) == std::vector<unsigned>{1, 17, 4, 3}));
}

// The products of the routed experts and the sum over the choices of a token. The experts lie in VRAM or in host memory; the down projection takes the columns in one pass or in two.
MAAVO_TEST(prefill_experts) {
    Launcher G("prefill_gemm"), O("prefill_ops");
    constexpr int T = 40, NE = 12;
    const auto ids = random_routes(T, NE, 22);
    const auto a = rnd(std::size_t(T) * E, 23), shared = rnd(std::size_t(T) * E, 24), wts = pos_rnd(T * 8, 25, 0.f, 0.3f), gate = pos_rnd(T, 26, 0.f, 1.f);
    const auto da = up_rows(halves(a), E), dshared = up_rows(shared, E), dwts = up(wts), dgate = up(gate);
    const auto af = floats(halves(a));
    for (const WType t : {WType::IQ4_XS, WType::Q4_K, WType::Q5_K, WType::IQ3_XXS, WType::IQ3_S, WType::IQ2_XXS, WType::IQ2_XS, WType::IQ2_S}) {
        const std::string type = wtype_info(t).name;
        const bytes gu = rand_weights(t, 2 * 512 * NE, E, 1000 + int(t), 0.03f), dn = rand_weights(t, E * NE, 512, 3000 + int(t), 0.05f);
        const std::size_t sg = gu.size() / NE / 2, sd = dn.size() / NE;
        const auto dgu = up(gu), ddn = up(dn);
        PinnedBuffer hgu(gu.size()), hdn(dn.size());
        std::memcpy(hgu.host(), gu.data(), gu.size());
        std::memcpy(hdn.host(), dn.data(), dn.size());
        maavo_pf::Away away{};
        std::vector<unsigned long long> table(768);
        const auto address = [&](int e, int k, bool host) {
            return reinterpret_cast<unsigned long long>(k < 2 ? (host ? hgu.dev() : dgu.as<std::uint8_t>()) + (2 * e + k) * sg : (host ? hdn.dev() : ddn.as<std::uint8_t>()) + e * sd);
        };
        for (int e = 0; e < NE; ++e) {
            if (e % 3 == 1) away.bits[0] |= 1u << e;
            for (int k = 0; k < 3; ++k) table[e * 3 + k] = address(e, k, false);
        }
        Plan p(O, ids, away, table, nullptr);
        auto where = down<unsigned long long>(p.where, 768);
        for (int e = 0; e < NE; ++e)
            for (int k = 0; k < 3 && e % 3 == 1; ++k) where[e * 3 + k] = address(e, k, true);   // in place of the feed
        p.where.upload(where.data(), where.size() * 8);

        const auto h = room<half>(p.pairs, 512), y = room<half>(p.pairs, E), sum = room<float>(T, E);
        const auto* const r = p.ranges.as<maavo_pf::TileRanges>();
        for (const auto* part : {&r->here, &r->away})
            G.launch(("pf_moe_gu_" + type).c_str(), dim3(p.most, 8), 256, nullptr, da.as<half>(), p.pair_tok.as<int>(), p.tiles.as<maavo_pf::Tile>(), part, p.where.as<unsigned long long>(), h.as<half>());
        std::vector<float> got;
        for (const int nc : {E, E / 2}) {
            for (int c0 = 0; c0 < E; c0 += nc) {
                G.launch(("pf_moe_dn_" + type).c_str(), dim3(p.most, nc / 128), 256, nullptr, h.as<half>(), p.tiles.as<maavo_pf::Tile>(), &r->all, p.where.as<unsigned long long>(), y.as<half>(), c0, nc);
                O.launch("pf_moe_combine", dim3(T), 256, nullptr, y.as<half>(), p.slot.as<int>(), dwts.as<float>(), dshared.as<float>(), dgate.as<float>(), sum.as<float>(), c0, nc);
            }
            const auto s = down_rows<float>(sum, T, E);
            if (nc < E) CHECK(differing(s, got) == 0);
            got = s;
        }
        std::vector<float> want(std::size_t(T) * E), hw(std::size_t(p.pairs) * 512);
        for (int i = 0; i < T * E; ++i) want[i] = shared[i] * gate[i / E];
        const auto slot = down<int>(p.slot, p.pairs);
        for (int e = 0; e < NE; ++e) {
            const auto g = times(mat(t, &gu[2 * e * sg], E, 512), af, T), u = times(mat(t, &gu[(2 * e + 1) * sg], E, 512), af, T);
            std::vector<float> act(g.size());
            for (std::size_t i = 0; i < act.size(); ++i) act[i] = ref::silu(g[i]) * u[i];
            const auto out = times(mat(t, &dn[e * sd], 512, E), act, T);
            for (int i = 0; i < p.pairs; ++i) {
                if (ids[i] != e) continue;
                std::copy_n(&act[i / 8 * 512], 512, &hw[std::size_t(slot[i]) * 512]);
                for (int c = 0; c < E; ++c) want[std::size_t(i / 8) * E + c] += out[std::size_t(i / 8) * E + c] * wts[i];
            }
        }
        const double eh = rms_rel(floats(down_rows<half>(h, p.pairs, 512)), hw), ey = rms_rel(got, want);
        std::printf("  %-8s gate and up %.2e, output %.2e\n", type.c_str(), eh, ey);
        CHECK(eh < 2e-3 && ey < 2e-3);
    }
}

MAAVO_TEST(prefill_shared_expert) {
    Launcher G("prefill_gemm");
    constexpr int T = 150;
    const auto a = halves(rnd(std::size_t(T) * E, 27));
    const auto da = up_rows(a, E), h = room<half>(T, 512);
    for (const WType t : {WType::Q8_0, WType::Q6_K, WType::Q5_K, WType::Q4_K}) {
        const std::string type = wtype_info(t).name;
        const bytes g = rand_weights(t, 512, E, 28, 0.03f), u = rand_weights(t, 512, E, 29, 0.03f);
        const auto dg = up(g), du = up(u);
        G.launch(("pf_shared_gu_" + type).c_str(), dim3(div_up(T, 128), 8), 256, nullptr, da.as<half>(), dg.as<std::uint8_t>(), du.as<std::uint8_t>(), T, h.as<half>());
        auto want = times(mat(t, g.data(), E, 512), floats(a), T);
        const auto uw = times(mat(t, u.data(), E, 512), floats(a), T);
        for (std::size_t i = 0; i < want.size(); ++i) want[i] = ref::silu(want[i]) * uw[i];
        const double e = rms_rel(floats(down_rows<half>(h, T, 512)), want);
        std::printf("  %-5s %.2e\n", type.c_str(), e);
        CHECK(e < 2e-3);
    }
}

// The feed: every expert it was asked for gets an address with the right bytes, in the staging memory while there is room, otherwise in host memory
MAAVO_TEST(prefill_feed) {
    Launcher O("prefill_ops");
    constexpr int stride = 71680, len = 70128, n = 90, guard = 4096;   // the last pieces are copied by several waves
    PinnedBuffer store(256 * std::size_t(stride)), order(256);
    std::mt19937_64 g(31);
    for (std::size_t i = 0; i < store.size() / 8; ++i) store.host<std::uint64_t>()[i] = g();
    std::vector<std::uint8_t> ids(256);
    std::iota(ids.begin(), ids.end(), std::uint8_t(0));
    std::shuffle(ids.begin(), ids.end(), g);
    std::copy(ids.begin(), ids.end(), order.host());
    std::vector<int> pairs(256);
    for (int& v : pairs) v = g() % 2 ? int(g() % 100) : 0;
    const auto dpairs = up(pairs);
    const auto known = up(std::vector<unsigned>{5u});
    const auto home = up(std::vector<int>{0});
    const bool one_by_one = gputest::g_device.name.rfind("emulated", 0) == 0;   // the wave that watches for the routes comes last there
    for (const unsigned epoch : {5u, 6u})   // the routes are known at once; they do not become known
        for (const int cap : {0, 1, 20, n, 200}) {
            const auto stage = up(bytes(std::size_t(cap) * stride + guard, 0xa5));
            const auto where = up(std::vector<unsigned long long>(768)), place = up(std::vector<int>(256, -7));
            maavo_pf::Feed f{};
            f.store = store.dev();
            f.stage = stage.as<std::uint8_t>();
            f.order = order.dev();
            f.known = known.as<unsigned>();
            f.pairs = dpairs.as<int>();
            f.where = where.as<unsigned long long>();
            f.place = place.as<int>();
            f.home = home.as<int>();
            f.stride = stride;
            f.off[1] = 1024; f.off[2] = 40000;
            f.bytes = len;
            f.epoch = epoch;
            f.n = n;
            f.cap = cap;
            O.launch("pf_feed", dim3(1), 288, nullptr, f);
            CHECK(down<int>(home, 1)[0] == -1);
            const auto at = down<int>(place, 256);
            const auto addr = down<unsigned long long>(where, 768);
            const auto mem = down<std::uint8_t>(stage, std::size_t(cap) * stride + guard);
            std::vector<bool> taken(256);
            int copied = 0, needless = 0, direct = 0;
            for (int i = 0; i < 256; ++i) {
                const int e = ids[i], s = at[e];
                if (i >= n) { CHECK(s == -7 && addr[e * 3] == 0); continue; }
                CHECK(s >= -1 && s < cap);
                const auto base = reinterpret_cast<unsigned long long>(s < 0 ? store.dev() + std::size_t(e) * stride : stage.as<std::uint8_t>() + std::size_t(s) * stride);
                for (int k = 0; k < 3; ++k) CHECK(addr[e * 3 + k] == base + f.off[k]);
                if (s < 0) { direct += pairs[e] > 0; continue; }
                CHECK(!taken[s]);
                taken[s] = true;
                ++copied;
                needless += pairs[e] == 0;
                CHECK(std::memcmp(&mem[std::size_t(s) * stride], store.host() + std::size_t(e) * stride, len) == 0);
                if (epoch == 6u) CHECK(s == i);
            }
            for (int s = 0; s < copied; ++s) CHECK(taken[s]);
            for (int s = 0; s < cap; ++s)
                if (s >= copied) CHECK(mem[std::size_t(s) * stride] == 0xa5);
            for (int i = 0; i < guard; ++i) CHECK(mem[std::size_t(cap) * stride + i] == 0xa5);
            std::printf("  routes %s, room for %3d of %d: %d copied, %d of them needless, %d read from host memory\n", epoch == 5u ? "known" : "unknown", cap, n, copied, needless, direct);
            if (epoch == 6u) CHECK(copied == std::min(cap, n));
            else CHECK(cap < n ? direct == 0 || copied == cap : direct == 0 && (copied < n || one_by_one));   // it brings needless ones only until it has seen the routes
        }
}

// ---- whole runs -----------------------------------------------------------------------------------------------------------------------------------------------

// Where a run is cut must not change a bit of the logits: one call, two calls, chunks of 64 or 128, and a call that goes on behind the restored prefix of an earlier one. UD-IQ2_XXS.
MAAVO_TEST(prefill_split_identity) {
    gputest::pool_close();
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    constexpr int N = 340;
    std::vector<std::int32_t> ids(N);
    std::mt19937 g(11);
    for (auto& v : ids) v = std::int32_t(1000 + g() % 20000);
    std::vector<float> want;
    for (const int chunk : {2048, 128, 64}) {
        engine::EngineOptions eo;
        eo.verbose = false;
        eo.exec = engine::ExecMode::Window;
        eo.kv_int8 = 0;
        eo.max_ctx = 1024;
        eo.prefill_chunk = chunk;
        eo.prefix_cache_mib = 256;
        auto e = gputest::open_engine(*file, eo, err);
        CHECK(e != nullptr);
        std::vector<float> out;
        const engine::PrefillLogits last{N - 1, N, [&](int, const float* l) { out.assign(l, l + e->config().n_vocab); }};
        const auto run = [&](int split, bool restore) {
            e->reset();
            out.clear();
            int kept = split;
            if (split > 0) CHECK(e->prefill(ids.data(), split) == split);
            if (restore) {
                kept = e->prefix_restore(ids.data(), N);
                CHECK(kept == (split & ~63) || kept == (split & ~1));   // the state is saved behind multiples of 64; behind an even number of tokens it may also simply go on
            }
            CHECK(e->prefill(ids.data() + kept, N - kept, nullptr, &last) == N - kept);
            return out;
        };
        if (chunk == 2048) want = run(0, false);
        else CHECK(differing(run(0, false), want) == 0);
        std::size_t bad = 0;
        for (const int split : chunk == 2048 ? std::vector<int>{1, 37, 63, 64, 65, 129, 138, 200, 255, 300, 339} : std::vector<int>{201, 260})
            for (const bool restore : {false, true}) bad += differing(run(split, restore), want);
        std::printf("  chunks of up to %d tokens: %zu values differ\n", chunk, bad);
        CHECK(bad == 0);
    }
}

// From where the experts come must not change a bit either: all that miss from the staging memory, only some, none. One engine with UD-IQ4_XS and the expert cache takes the same runs each time: with
// one chunk and with several, from aligned and unaligned positions on, one that is cancelled behind its first chunk; the KV cache grows over rows that earlier runs borrowed, and decoding goes on
// between them with what they left in the cache. The audit compares the tables on the card with the policy's view behind every pass.
MAAVO_TEST(prefill_staging_identity) {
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
    eo.kv_initial_positions = 2048;
    eo.prefill_chunk = 4096;
    eo.prefix_cache_mib = 512;
    eo.mtp = true;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    auto e = gputest::open_engine(*file, eo, err);
    if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    const std::size_t V = e->config().n_vocab;
    struct Step { int n; bool cancel, decode; };
    const std::vector<Step> steps = {{4544, false, false}, {700, false, false}, {300, false, true}, {5000, true, false}, {976, false, false}, {1025, false, false}, {1, false, false}, {62, false, true}, {37, false, true}};
    std::vector<std::int32_t> ids(std::accumulate(steps.begin(), steps.end(), 0, [](int n, const Step& s) { return n + s.n; }));
    std::mt19937 g(23);
    for (auto& v : ids) v = std::int32_t(1000 + g() % 20000);
    struct Out {
        std::vector<std::vector<float>> logits;
        std::vector<std::int32_t> tokens;
        std::uint64_t missing = 0, copied = 0, direct = 0;
        int retired = 0;
    };
    const auto run = [&](int limit) {
        e->debug_limit_prefill_staging(limit);
        e->reset();
        Out o;
        int pos = 0;
        std::int32_t next = -1;
        for (const Step& s : steps) {
            const int end = pos + s.n;
            for (bool cancel = s.cancel; pos < end; cancel = false) {
                const engine::PrefillLogits last{end - 1, end, [&](int, const float* l) { o.logits.emplace_back(l, l + V); }};
                int asked = 0;
                if (cancel) e->set_prefill_cancel([&] { return ++asked == 2; });   // asked in front of the call, then between its chunks
                const int done = e->prefill(ids.data() + pos, end - pos, &next, &last);
                e->set_prefill_cancel(nullptr);
                const auto& i = e->prefill_info();
                CHECK(i.cancelled == cancel && done > 0 && (done < end - pos) == cancel);
                o.missing += i.experts_missing;
                o.copied += i.experts_copied;
                o.direct += i.experts_direct;
                pos += done;
            }
            CHECK(e->n_past() == pos);
            o.tokens.push_back(next);
            if (!s.decode) continue;
            const std::int32_t win[4] = {next, 13, 198, 2000};
            std::int32_t am[4];
            std::vector<float> l(4 * V);
            e->eval_window(win, 4, pos, am, l.data());
            o.tokens.insert(o.tokens.end(), am, am + 4);
            o.logits.push_back(std::move(l));
            e->rollback(pos);
        }
        std::int32_t drafts[3];
        const int hs = -1;
        CHECK(e->mtp_past() == pos);
        e->mtp_draft(pos, &next, &hs, 1, 3, drafts);
        o.tokens.insert(o.tokens.end(), drafts, drafts + 3);
        o.retired = e->stats().cache_slots_retired;
        e->cache_sync();
        CHECK(e->cache_stats().audit_bad == 0 && e->cache_stats().device_bad_ptr == 0);
        return o;
    };
    Out want;
    for (const int limit : {0, 16, -1}) {   // -1: as many as there is room for
        Out o = run(limit);
        if (limit == 0) want = o;
        CHECK(o.logits.size() == want.logits.size());
        std::size_t bad = 0;
        for (std::size_t i = 0; i < o.logits.size(); ++i) bad += differing(o.logits[i], want.logits[i]) != 0;
        std::printf("  staging memory for %d: %llu experts missing, %llu copied, %llu read from host memory; %zu of %zu blocks of logits differ\n", limit, (unsigned long long)o.missing, (unsigned long long)o.copied,
                    (unsigned long long)o.direct, bad, o.logits.size());
        CHECK(bad == 0 && o.tokens == want.tokens);
        CHECK(o.retired > 0 && o.missing > 0);
        CHECK(limit == 0 ? o.copied == 0 && o.direct == o.missing : o.copied > 0 && o.direct < o.missing);
    }
    // A failure in the middle of a run: nothing that the feed may still write to is given back, and the engine refuses to go on
    e->reset();
    e->debug_fail_prefill_feed();
    std::string first, second;
    try { e->prefill(ids.data(), 100); } catch (const std::exception& x) { first = x.what(); }
    try { e->reset(); e->prefill(ids.data(), 100); } catch (const std::exception& x) { second = x.what(); }
    std::printf("  after a failure: \"%s\", then \"%s\"\n", first.c_str(), second.c_str());
    CHECK(first.find("injected failure") != std::string::npos && second.find("expert cache") != std::string::npos);
}
