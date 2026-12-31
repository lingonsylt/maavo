// GPU op tests (M2.2): every device op of src/models/qwen4/kernels/ops.hip against the matching src/cpu/ref op.
// Inputs are random but realistic (unit-scale activations, N(0,1/sqrt(n_in)) weights); F32 weights where the op
// takes F32, so the tolerances are tight (float rounding only). The real-weight forward pass is test_gpu_forward.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4/config.h"
#include "core/quant/dequant.h"
#include "models/qwen4/ref/layers.h"
#include "cpu/ref/ops.h"
#include "gpu/device.h"
#include "gpu/module.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::gpu;
namespace ref = maavo::cpu::ref;

namespace {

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

// max |a-b| / (rms(b) + tiny)
double rel_err(const float* a, const float* b, std::size_t n) {
    double mx = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { mx = std::max(mx, std::fabs(double(a[i]) - b[i])); r2 += double(b[i]) * b[i]; }
    return mx / (std::sqrt(r2 / n) + 1e-30);
}
double rms_rel(const float* a, const float* b, std::size_t n) {
    double d2 = 0, r2 = 0;
    for (std::size_t i = 0; i < n; ++i) { const double d = double(a[i]) - b[i]; d2 += d * d; r2 += double(b[i]) * b[i]; }
    return std::sqrt(d2 / (r2 + 1e-30));
}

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

} // namespace

// The driver takes a list of addresses and cannot tell that one is missing; Kernel can
MAAVO_TEST(ops_launch_checks_arguments) {
    Launcher ops("cache_ops");
    DeviceBuffer d(4096);
    void* const p = d.data();
    const auto refused = [&](auto... args) {   // cache_zero(void*, unsigned long long)
        try { ops.launch("cache_zero", 1, 256, nullptr, args...); } catch (const std::logic_error& e) { return std::string(e.what()).find("'cache_zero'") != std::string::npos; }
        return false;
    };
    CHECK(refused(p));
    CHECK(refused(p, 256));
    CHECK(refused(p, 256ull, 0));
    CHECK(!refused(p, 256ull));
    gpu_sync();
}

MAAVO_TEST(ops_rmsnorm) {
    Launcher ops("ops");
    const int n = 2048, rows = 4;
    auto x = rnd(rows * n, 1, 2.f, 0.3f), w = rnd(rows * n, 2, 0.5f, 1.f);
    auto dx = up(x), dw = up(w);
    DeviceBuffer dy(x.size() * 4);
    ops.launch("rmsnorm_rows", rows, 256, nullptr, dx.as<float>(), dw.as<float>(), dy.as<float>(), n, n, 1e-6f);
    gpu_sync();
    auto y = down<float>(dy, x.size());
    std::vector<float> r(x.size());
    for (int s = 0; s < rows; ++s) ref::rmsnorm(&x[s * n], &w[s * n], &r[s * n], n, 1e-6f);
    CHECK(rel_err(y.data(), r.data(), r.size()) < 2e-6);
    // shared gamma (wstride 0), 16 rows of 256 (the q-norm shape), in place
    auto x2 = rnd(16 * 256, 3), g2 = rnd(256, 4, 0.3f, 1.f);
    auto dx2 = up(x2), dg2 = up(g2);
    ops.launch("rmsnorm_rows", 16, 256, nullptr, dx2.as<float>(), dg2.as<float>(), dx2.as<float>(), 256, 0, 1e-6f);
    gpu_sync();
    auto y2 = down<float>(dx2, x2.size());
    std::vector<float> r2(x2.size());
    for (int h = 0; h < 16; ++h) ref::rmsnorm(&x2[h * 256], g2.data(), &r2[h * 256], 256, 1e-6f);
    CHECK(rel_err(y2.data(), r2.data(), r2.size()) < 2e-6);
}

MAAVO_TEST(ops_hc_algebra) {
    // hc_lo, hc_mix_out, hc_combine against the formulas of cpu::ref::hc_mix / hc_combine (spec 3.4)
    Launcher ops("ops");
    const int E = 2048, hc = 4, lr = 256;
    auto z = rnd(260, 5, 2.f), xn = rnd(8192, 6), gate = rnd(8192, 7, 2.f), Hh = rnd(8192, 8), yv = rnd(2048, 9);
    auto dz = up(z), dxn = up(xn), dgate = up(gate), dH = up(Hh), dy = up(yv);
    DeviceBuffer dlo(lr * 4), dinj(8 * 4), da(E * 4);
    ops.launch("hc_lo", 1, 256, nullptr, dz.as<float>(), dlo.as<float>(), dinj.as<float>(), lr, 260, 0.25f);
    ops.launch("hc_mix_out", E / 256, 256, nullptr, dxn.as<float>(), dgate.as<float>(), da.as<float>(), E, hc, 0.25f);
    ops.launch("hc_combine", E / 256, 256, nullptr, dH.as<float>(), dy.as<float>(), dinj.as<float>(), E, hc);
    gpu_sync();
    auto lo = down<float>(dlo, lr), inj = down<float>(dinj, 4), a = down<float>(da, E), H = down<float>(dH, 8192);
    std::vector<float> rlo(lr), rinj(4), ra(E), rH = Hh;
    for (int i = 0; i < 260; ++i) {
        const float v = z[i] * 0.25f;
        if (i < lr) rlo[i] = ref::silu(v); else rinj[i - lr] = v;
    }
    for (int i = 0; i < E; ++i) {
        float s = 0.f;
        for (int k = 0; k < hc; ++k) s += xn[k * E + i] * ref::sigmoid(gate[k * E + i]);
        ra[i] = 0.25f * s;
    }
    for (int k = 0; k < hc; ++k)
        for (int i = 0; i < E; ++i) rH[k * E + i] = yv[i] * (ref::sigmoid(rinj[k]) * 2.0f) + rH[k * E + i];
    CHECK(rel_err(lo.data(), rlo.data(), lr) < 1e-6);
    CHECK(rel_err(inj.data(), rinj.data(), 4) < 1e-6);
    CHECK(rel_err(a.data(), ra.data(), E) < 1e-6);
    CHECK(rel_err(H.data(), rH.data(), 8192) < 1e-6);
}

MAAVO_TEST(ops_gemv_f32_bf16) {
    Launcher ops("ops");
    const int rows = 512, cols = 2048;
    auto w = rnd(std::size_t(rows) * cols, 11, 1.f / std::sqrt(2048.f)), x = rnd(cols, 12);
    // bf16 weights (round to nearest even), reference uses the rounded values
    std::vector<std::uint16_t> wb(w.size());
    std::vector<float> wr(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
        std::uint32_t u;
        std::memcpy(&u, &w[i], 4);
        u += 0x7FFF + ((u >> 16) & 1);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
        const std::uint32_t f = std::uint32_t(wb[i]) << 16;
        std::memcpy(&wr[i], &f, 4);
    }
    std::vector<double> rf(rows), rb(rows);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) { rf[r] += double(w[std::size_t(r) * cols + c]) * x[c]; rb[r] += double(wr[std::size_t(r) * cols + c]) * x[c]; }
    auto dw = up(w), dwb = up(wb), dx = up(x);
    DeviceBuffer y1(rows * 4), y2(rows * 4);
    ops.launch("gemv_f32x", rows / 8, 256, nullptr, dw.as<float>(), dx.as<float>(), y1.as<float>(), rows, cols);
    ops.launch("gemv_bf16x", rows / 8, 256, nullptr, dwb.as<std::uint16_t>(), dx.as<float>(), y2.as<float>(), rows, cols);
    gpu_sync();
    auto a = down<float>(y1, rows), b = down<float>(y2, rows);
    double e1 = 0, e2 = 0, s = 0;
    for (int r = 0; r < rows; ++r) { e1 = std::max(e1, std::fabs(a[r] - rf[r])); e2 = std::max(e2, std::fabs(b[r] - rb[r])); s += rf[r] * rf[r]; }
    s = std::sqrt(s / rows);
    CHECK(e1 / s < 1e-5);
    CHECK(e2 / s < 1e-5);
}

MAAVO_TEST(ops_engram_dequant) {
    Launcher ops("ops");
    std::mt19937 g(21);
    std::vector<std::uint8_t> raw(16 * 72);
    for (auto& b : raw) b = static_cast<std::uint8_t>(g());
    for (int h = 0; h < 16; ++h)
        for (int b = 0; b < 4; ++b) {
            const std::uint16_t d = quant::float_to_half(0.001f * (1 + (g() % 40)));
            std::memcpy(&raw[h * 72 + b * 18], &d, 2);
        }
    auto draw = up(raw);
    DeviceBuffer dE(2048 * 4);
    ops.launch("engram_dequant", 8, 256, nullptr, draw.as<std::uint8_t>(), dE.as<float>(), 72);
    gpu_sync();
    auto E = down<float>(dE, 2048);
    quant::DequantFn fn = quant::dequant_fn(20);   // IQ4_NL
    CHECK(fn != nullptr);
    std::vector<float> r(2048);
    for (int h = 0; h < 16; ++h) fn(&raw[h * 72], &r[h * 128], 128);
    CHECK(rel_err(E.data(), r.data(), 2048) < 1e-6);
}

MAAVO_TEST(ops_ple_inject) {
    Launcher ops("ops");
    auto cfg = small_cfg();
    const int E = 2048, HD = 8192, T = 6;
    ref::ThreadPool pool(4);
    ref::Hooks hooks;
    ref::Ctx ctx{pool, cfg, &hooks, false};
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
    // GPU, one token at a time
    auto dkw = up(key_w), dvw = up(val_w), dnk = up(w.norm_key), dnq = up(w.norm_query), dnc = up(w.norm_conv), dcv = up(w.conv1d);
    DeviceBuffer dE(E * 4), dkey(HD * 4), dval(E * 4), dH(HD * 4), dhist(std::size_t(9) * HD * 4);
    dhist.zero();
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        dE.upload(&Ein[std::size_t(t) * E], E * 4);
        dH.upload(&H0[std::size_t(t) * HD], HD * 4);
        ops.launch("gemv_f32x", HD / 8, 256, nullptr, dkw.as<float>(), dE.as<float>(), dkey.as<float>(), HD, E);
        ops.launch("gemv_f32x", E / 8, 256, nullptr, dvw.as<float>(), dE.as<float>(), dval.as<float>(), E, E);
        ops.launch("ple_inject", 4, 256, nullptr, dkey.as<float>(), dval.as<float>(), dH.as<float>(), dhist.as<float>(), dnk.as<float>(),
                   dnq.as<float>(), dnc.as<float>(), dcv.as<float>(), 1e-6f);
        gpu_sync();
        auto H = down<float>(dH, HD);
        worst = std::max(worst, rel_err(H.data(), &Href[std::size_t(t) * HD], HD));
    }
    std::printf("       ple_inject worst max-rel %.3g over %d tokens\n", worst, T);
    CHECK(worst < 2e-4);
}

MAAVO_TEST(ops_gdn_step) {
    Launcher ops("ops");
    auto cfg = small_cfg();
    const int E = 2048, T = 8, LD = 12288, CD = 8192;
    ref::ThreadPool pool(4);
    std::vector<float> ref_o;
    ref::Hooks hooks;
    hooks.tensor = [&](const char* name, int, int, int n, int width, const float* data) {
        if (std::strcmp(name, "final_output") == 0) ref_o.assign(data, data + std::size_t(n) * width);
    };
    ref::Ctx ctx{pool, cfg, &hooks, false};
    auto wq = rnd(std::size_t(LD) * E, 41, 1.f / std::sqrt(2048.f)), wba = rnd(std::size_t(64) * E, 42, 1.f / std::sqrt(2048.f)),
         wo = rnd(std::size_t(E) * 4096, 43, 1.f / 64.f);
    ref::GdnWeights w;
    w.qkvz = ref::Mat::from_f32(wq.data(), E, LD);
    w.beta_alpha = ref::Mat::from_f32(wba.data(), E, 64);
    w.out = ref::Mat::from_f32(wo.data(), 4096, E);
    w.conv1d = rnd(std::size_t(CD) * 4, 44, 0.5f);
    w.dt = rnd(32, 45, 0.5f, 0.3f);
    w.a = pos_rnd(32, 46, -3.f, -0.05f);
    w.norm = pos_rnd(128, 47, 0.5f, 1.5f);
    ref::GdnState st;
    st.reset(cfg);
    auto a = rnd(std::size_t(T) * E, 48);
    std::vector<float> yref(std::size_t(T) * E);
    ref::gdn_forward(ctx, w, st, a.data(), T, yref.data());
    // GPU
    auto dwq = up(wq), dwba = up(wba), dconv = up(w.conv1d), ddt = up(w.dt), dA = up(w.a), dnorm = up(w.norm);
    DeviceBuffer da(E * 4), dqkvz(LD * 4), dba(64 * 4), dcs(std::size_t(CD) * 3 * 4), du(CD * 4), dbeta(32 * 4), dg(32 * 4),
        dS(std::size_t(32) * 128 * 128 * 4), dog(4096 * 4);
    dcs.zero();
    dS.zero();
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        da.upload(&a[std::size_t(t) * E], E * 4);
        ops.launch("gemv_f32x", LD / 8, 256, nullptr, dwq.as<float>(), da.as<float>(), dqkvz.as<float>(), LD, E);
        ops.launch("gemv_f32x", 64 / 8, 256, nullptr, dwba.as<float>(), da.as<float>(), dba.as<float>(), 64, E);
        ops.launch("gdn_conv", CD / 256, 256, nullptr, dqkvz.as<float>(), dconv.as<float>(), dcs.as<float>(), du.as<float>(), dba.as<float>(),
                   ddt.as<float>(), dA.as<float>(), dbeta.as<float>(), dg.as<float>(), CD, 32);
        ops.launch("gdn_step", 32, 128, nullptr, du.as<float>(), dqkvz.as<float>(), dbeta.as<float>(), dg.as<float>(), dnorm.as<float>(),
                   dS.as<float>(), dog.as<float>(), 1e-6f);
        gpu_sync();
        auto o = down<float>(dog, 4096);
        worst = std::max(worst, rel_err(o.data(), &ref_o[std::size_t(t) * 4096], 4096));
    }
    // recurrent state equals the reference state
    auto S = down<float>(dS, st.S.size());
    const double es = rel_err(S.data(), st.S.data(), st.S.size());
    std::printf("       gdn_step worst max-rel %.3g (output), %.3g (state) over %d tokens\n", worst, es, T);
    CHECK(worst < 5e-4);
    CHECK(es < 5e-4);
}

MAAVO_TEST(ops_qsa_topk) {
    Launcher ops("ops");
    std::mt19937 g(51);
    for (int nv : {100, 512, 513, 700, 2048, 7777}) {
        for (int quant : {0, 1}) {   // quant = 1: heavy ties
            std::vector<float> sc(nv);
            for (auto& s : sc) s = quant ? float(g() % 40) * 0.05f : std::fabs(std::normal_distribution<float>()(g));
            auto dsc = up(sc);
            DeviceBuffer dsel(600 * 4), dn(4);
            ops.launch("qsa_topk", 1, 1024, nullptr, dsc.as<float>(), nv, 512, dsel.as<int>(), dn.as<int>());
            gpu_sync();
            const int n = down<int>(dn, 1)[0];
            auto sel = down<int>(dsel, n);
            std::vector<int> cells, picked;
            ref::qsa_select_cells(sc.data(), nv * 4 - 1, 4, 512, cells, &picked);   // the token whose rank completes block nv-1: nv visible blocks, no tail
            CHECK(n == static_cast<int>(picked.size()));
            CHECK(sel == picked);
        }
    }
}

MAAVO_TEST(ops_moe_route_argmax) {
    Launcher ops("ops");
    std::mt19937 g(61);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<float> l(256);
        for (auto& v : l) v = trial % 2 ? float(int(g() % 30)) * 0.25f : std::normal_distribution<float>(0.f, 2.f)(g);   // odd trials: ties
        auto dl = up(l);
        DeviceBuffer di(8 * 4), dw(8 * 4);
        ops.launch("moe_route_k", 1, 256, nullptr, dl.as<float>(), di.as<int>(), dw.as<float>());
        gpu_sync();
        auto ids = down<int>(di, 8);
        auto wt = down<float>(dw, 8);
        std::int32_t rid[8];
        float rw[8];
        ref::moe_route(l.data(), 256, 8, rid, rw);
        for (int k = 0; k < 8; ++k) {
            CHECK(ids[k] == rid[k]);
            CHECK(std::fabs(wt[k] - rw[k]) < 1e-5f * std::max(1.f, std::fabs(rw[k])));
        }
    }
    // argmax over a 248320-vector with ties: lowest index wins
    std::vector<float> lg(248320);
    for (auto& v : lg) v = std::normal_distribution<float>()(g);
    lg[1000] = 50.f;
    lg[200000] = 50.f;
    auto dlg = up(lg);
    DeviceBuffer dout(4);
    ops.launch("argmax_k", 1, 1024, nullptr, dlg.as<float>(), 248320, dout.as<int>());
    gpu_sync();
    CHECK(down<int>(dout, 1)[0] == 1000);
}

MAAVO_TEST(ops_qsa_attention) {
    // prep -> pool -> score -> topk -> attn over 2200 tokens (the last 150 use the sparse selection) against qsa_forward
    Launcher ops("ops");
    auto cfg = small_cfg();
    const int E = 2048, T = 2200, QT = 4096, KVT = 512;
    ref::ThreadPool pool(8);
    ref::Ctx ctx{pool, cfg, nullptr, true};   // kv_f16: K, V and indexer keys rounded through F16, as the GPU stores them
    const float sc = 1.f / std::sqrt(2048.f);
    auto wq = rnd(std::size_t(8192) * E, 71, sc), wk = rnd(std::size_t(KVT) * E, 72, sc), wv = rnd(std::size_t(KVT) * E, 73, sc),
         wo = rnd(std::size_t(E) * QT, 74, 1.f / 64.f), wiq = rnd(std::size_t(512) * E, 75, sc), wik = rnd(std::size_t(128) * E, 76, sc);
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
    // GPU
    const float theta_scale = std::pow(cfg.rope_freq_base, -2.0f / float(cfg.n_rot));
    auto dwq = up(wq), dwk = up(wk), dwv = up(wv), dwiq = up(wiq), dwik = up(wik), dqn = up(w.q_norm), dkn = up(w.k_norm), diqn = up(w.idx_q_norm),
         dikn = up(w.idx_k_norm);
    DeviceBuffer da(E * 4), dQf(8192 * 4), dKp(KVT * 4), dVp(KVT * 4), dIk(128 * 4), dIq(512 * 4), dQn(QT * 4), dIQn(512 * 4),
        dKc(std::size_t(T) * KVT * 2), dVc(std::size_t(T) * KVT * 2), dir(std::size_t(T) * 128 * 2), dpool(std::size_t(T / 4 + 4) * 128 * 2),
        dscores(std::size_t(T / 4 + 8) * 4), dsel(600 * 4), dnsel(4), dO(QT * 4);
    std::vector<float> Oall(std::size_t(T) * QT);
    for (int pos = 0; pos < T; ++pos) {
        da.upload(&a[std::size_t(pos) * E], E * 4);
        ops.launch("gemv_f32x", 8192 / 8, 256, nullptr, dwq.as<float>(), da.as<float>(), dQf.as<float>(), 8192, E);
        ops.launch("gemv_f32x", KVT / 8, 256, nullptr, dwk.as<float>(), da.as<float>(), dKp.as<float>(), KVT, E);
        ops.launch("gemv_f32x", KVT / 8, 256, nullptr, dwv.as<float>(), da.as<float>(), dVp.as<float>(), KVT, E);
        ops.launch("gemv_f32x", 128 / 8, 256, nullptr, dwik.as<float>(), da.as<float>(), dIk.as<float>(), 128, E);
        ops.launch("gemv_f32x", 512 / 8, 256, nullptr, dwiq.as<float>(), da.as<float>(), dIq.as<float>(), 512, E);
        ops.launch("qsa_prep", 23, 256, nullptr, dQf.as<float>(), dKp.as<float>(), dVp.as<float>(), dIk.as<float>(), dIq.as<float>(), dqn.as<float>(),
                   dkn.as<float>(), diqn.as<float>(), dQn.as<float>(), dIQn.as<float>(), dKc.as<_Float16>(), dVc.as<_Float16>(), dir.as<_Float16>(), pos,
                   theta_scale, 64, 1e-6f);
        if ((pos + 1) % 4 == 0)
            ops.launch("qsa_pool", 1, 128, nullptr, static_cast<const _Float16*>(dir.as<_Float16>()), dpool.as<_Float16>(), dikn.as<float>(), pos,
                       theta_scale, 64, 1e-6f);
        const int nv = (pos + 1) / 4;
        if (nv > 0) ops.launch("qsa_score", (nv + 7) / 8, 256, nullptr, dIQn.as<float>(), static_cast<const _Float16*>(dpool.as<_Float16>()), dscores.as<float>(), nv);
        ops.launch("qsa_topk", 1, 1024, nullptr, dscores.as<float>(), nv, 512, dsel.as<int>(), dnsel.as<int>());
        ops.launch("qsa_attn", 16, 256, nullptr, dQn.as<float>(), dQf.as<float>(), static_cast<const _Float16*>(dKc.as<_Float16>()),
                   static_cast<const _Float16*>(dVc.as<_Float16>()), static_cast<const int*>(dsel.as<int>()), static_cast<const int*>(dnsel.as<int>()),
                   dO.as<float>(), pos, 1.0f / 16.0f);
        dO.download(&Oall[std::size_t(pos) * QT], QT * 4);
    }
    std::vector<float> ygpu(std::size_t(T) * E);
    ref::matmul(pool, w.o, Oall.data(), QT, nullptr, T, ygpu.data(), E);
    int bad = 0, bad_sparse = 0;
    double worst_dense = 0;
    for (int pos = 0; pos < T; ++pos) {
        const double r = rms_rel(&ygpu[std::size_t(pos) * E], &yref[std::size_t(pos) * E], E);
        if (pos <= 2050) worst_dense = std::max(worst_dense, r);
        if (r > 2e-3) { ++bad; if (pos > 2050) ++bad_sparse; }
    }
    std::printf("       qsa: worst rms-rel over the dense positions (<= 2050) %.3g; positions above 2e-3: %d (sparse: %d of %d)\n", worst_dense, bad,
                bad_sparse, T - 2051);
    CHECK(worst_dense < 2e-3);
    CHECK(bad_sparse <= 3);
}
