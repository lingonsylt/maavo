// CPU reference: per-op unit tests against tiny hand-computed cases (task M2.1 item 7).
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "ref_test_util.h"

using namespace reftest;

MAAVO_TEST(ref_rmsnorm_hand_computed) {
    // x = [3, 4]: mean(x^2) = 12.5, scale = 1/sqrt(12.5)
    float x[2] = {3.0f, 4.0f}, y[2];
    rmsnorm(x, nullptr, y, 2, 0.0f);
    CHECK(std::fabs(y[0] - 3.0f / std::sqrt(12.5f)) < 1e-6f);
    CHECK(std::fabs(y[1] - 4.0f / std::sqrt(12.5f)) < 1e-6f);
    CHECK(std::fabs(y[0] - 0.8485281f) < 1e-6f);
    // gamma and epsilon: x = [1, 1, 1, 1], eps = 3 -> scale = 1/sqrt(1 + 3) = 0.5; gamma = [1, 2, 3, 4]
    float x2[4] = {1, 1, 1, 1}, w[4] = {1, 2, 3, 4}, y2[4];
    rmsnorm(x2, w, y2, 4, 3.0f);
    for (int i = 0; i < 4; ++i) CHECK(std::fabs(y2[i] - 0.5f * w[i]) < 1e-7f);
    // in place
    rmsnorm(x2, w, x2, 4, 3.0f);
    for (int i = 0; i < 4; ++i) CHECK(std::fabs(x2[i] - y2[i]) < 1e-7f);
    // scale invariance: rmsnorm(c*x) == rmsnorm(x) for eps = 0
    float a[3] = {1, -2, 3}, b[3] = {10, -20, 30}, ya[3], yb[3];
    rmsnorm(a, nullptr, ya, 3, 0.0f);
    rmsnorm(b, nullptr, yb, 3, 0.0f);
    for (int i = 0; i < 3; ++i) CHECK(std::fabs(ya[i] - yb[i]) < 1e-6f);
}

MAAVO_TEST(ref_partial_rope_rotates_only_n_rot_dims_in_neox_pairs) {
    // n_rot = 4 of 6 dims, pos = 1, base = 10000: pairs (0,2) with theta 1 rad and (1,3) with theta 0.01 rad
    float x[6] = {1, 2, 3, 4, 5, 6};
    rope_neox(x, 4, 1, 10000.0f);
    const double c0 = std::cos(1.0), s0 = std::sin(1.0), c1 = std::cos(0.01), s1 = std::sin(0.01);
    CHECK(std::fabs(x[0] - (1 * c0 - 3 * s0)) < 1e-6);
    CHECK(std::fabs(x[2] - (1 * s0 + 3 * c0)) < 1e-6);
    CHECK(std::fabs(x[1] - (2 * c1 - 4 * s1)) < 1e-6);
    CHECK(std::fabs(x[3] - (2 * s1 + 4 * c1)) < 1e-6);
    CHECK_EQ(x[4], 5.0f);  // pass-through dims untouched
    CHECK_EQ(x[5], 6.0f);
    // position 0 is the identity, and rotation preserves the norm of each pair
    float z[6] = {1, 2, 3, 4, 5, 6};
    rope_neox(z, 4, 0, 10000.0f);
    for (int i = 0; i < 6; ++i) CHECK_EQ(z[i], static_cast<float>(i + 1));
    float q[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    rope_neox(q, 8, 37, 1e7f);
    for (int i = 0; i < 4; ++i) {
        const double before = (i + 1.0) * (i + 1.0) + (i + 5.0) * (i + 5.0);
        CHECK(std::fabs(q[i] * q[i] + q[i + 4] * q[i + 4] - before) < 1e-3);
    }
    // relative-position property: <rope(q,p), rope(k,p')> depends only on p - p'
    auto dotp = [](int pq, int pk) {
        float qq[8] = {1, 2, 3, 4, 5, 6, 7, 8}, kk[8] = {-1, 0.5f, 2, 1, 0, -2, 1, 3};
        rope_neox(qq, 8, pq, 10000.0f);
        rope_neox(kk, 8, pk, 10000.0f);
        double d = 0;
        for (int i = 0; i < 8; ++i) d += qq[i] * kk[i];
        return d;
    };
    CHECK(std::fabs(dotp(5, 2) - dotp(13, 10)) < 1e-4);
}

MAAVO_TEST(ref_activation_functions) {
    CHECK(std::fabs(sigmoid(0.0f) - 0.5f) < 1e-7f);
    CHECK(std::fabs(silu(0.0f)) < 1e-7f);
    CHECK(std::fabs(silu(2.0f) - 2.0f / (1.0f + std::exp(-2.0f))) < 1e-6f);
    CHECK(std::fabs(softplus(0.0f) - std::log(2.0f)) < 1e-6f);
    CHECK_EQ(softplus(25.0f), 25.0f);  // x > 20: identity
    CHECK(std::fabs(softplus(-30.0f)) < 1e-12f);
    CHECK_EQ(sgn(0.0f), 0.0f);
    CHECK_EQ(sgn(-3.0f), -1.0f);
    CHECK_EQ(sgn(2.0f), 1.0f);
}

MAAVO_TEST(ref_matmul_matches_naive_and_is_independent_of_threads_batch_and_gather) {
    Store st(1);
    const int n_in = 48, n_out = 21, T = 7;  // odd sizes: row-block and token-tile tails
    Mat W = st.mat(n_in, n_out);
    std::vector<float> X(static_cast<std::size_t>(T) * n_in);
    for (float& v : X) v = st.rng.normal();
    ThreadPool p1(1), p5(5);
    std::vector<float> y1(static_cast<std::size_t>(T) * n_out), y5(y1.size());
    matmul(p1, W, X.data(), n_in, nullptr, T, y1.data(), n_out);
    matmul(p5, W, X.data(), n_in, nullptr, T, y5.data(), n_out);
    CHECK(bit_equal(y1, y5));
    for (int t = 0; t < T; ++t) {
        std::vector<double> xd(X.begin() + t * n_in, X.begin() + (t + 1) * n_in);
        std::vector<double> want = naive_mm(W, xd);
        for (int o = 0; o < n_out; ++o) CHECK(std::fabs(y1[static_cast<std::size_t>(t) * n_out + o] - want[static_cast<std::size_t>(o)]) < 1e-4);
    }
    // one token at a time gives bit-identical rows
    for (int t = 0; t < T; ++t) {
        std::vector<float> one(n_out);
        matmul(p5, W, X.data() + t * n_in, n_in, nullptr, 1, one.data(), n_out);
        CHECK(std::memcmp(one.data(), y1.data() + static_cast<std::size_t>(t) * n_out, sizeof(float) * n_out) == 0);
    }
    // gather: rows 5, 2, 2 of X
    const std::int32_t idx[3] = {5, 2, 2};
    std::vector<float> yg(3 * n_out);
    matmul(p5, W, X.data(), n_in, idx, 3, yg.data(), n_out);
    for (int i = 0; i < 3; ++i)
        CHECK(std::memcmp(yg.data() + i * n_out, y1.data() + static_cast<std::size_t>(idx[i]) * n_out, sizeof(float) * n_out) == 0);
    // dot_f32 uses the same lane order as the matmul tile
    CHECK_EQ(dot_f32(fdata(W), X.data(), n_in), y1[0]);
}

MAAVO_TEST(ref_matmul_dequantizes_quantized_rows_on_the_fly) {
    // Q8_0 rows: 2 blocks of 32 elements per row (n_in = 64), d = 0.5, qs = row-dependent ramp
    struct Blk { std::uint16_t d; std::int8_t qs[32]; };
    const int n_in = 64, n_out = 3;
    std::vector<Blk> blocks(static_cast<std::size_t>(n_out) * 2);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < 2; ++b) {
            Blk& k = blocks[static_cast<std::size_t>(r * 2 + b)];
            k.d = maavo::quant::float_to_half(0.5f);
            for (int j = 0; j < 32; ++j) k.qs[j] = static_cast<std::int8_t>((j - 16) * (r + 1));
        }
    static_assert(sizeof(Blk) == 34, "q8_0 block");
    Mat W = Mat::make(blocks.data(), 8 /*Q8_0*/, n_in, n_out);
    CHECK_EQ(W.row_bytes, 68u);
    std::vector<float> x(n_in, 1.0f), y(n_out);
    ThreadPool pool(2);
    matmul(pool, W, x.data(), n_in, nullptr, 1, y.data(), n_out);
    // sum of (j-16) over j=0..31 is -16; two blocks: 2 * 0.5 * (r+1) * (-16)
    for (int r = 0; r < n_out; ++r) CHECK(std::fabs(y[r] - 2 * 0.5f * (r + 1) * -16.0f) < 1e-4f);
    // unsupported type fails loudly
    bool threw = false;
    try { Mat::make(blocks.data(), 10 /*Q2_K*/, 256, 1); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

MAAVO_TEST(ref_thread_pool_covers_every_item_once_and_propagates_exceptions) {
    ThreadPool pool(4);
    std::vector<int> hits(1000, 0);
    pool.parallel_for(1000, 7, [&](std::int64_t b, std::int64_t e, int) { for (auto i = b; i < e; ++i) hits[static_cast<std::size_t>(i)]++; });
    for (int h : hits) CHECK_EQ(h, 1);
    bool threw = false;
    try {
        pool.parallel_for(100, 1, [&](std::int64_t b, std::int64_t, int) { if (b == 37) throw std::runtime_error("boom"); });
    } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // still usable afterwards, many back-to-back jobs
    for (int rep = 0; rep < 200; ++rep) {
        std::atomic<int> n{0};
        pool.parallel_for(64, 1, [&](std::int64_t b, std::int64_t e, int) { n += static_cast<int>(e - b); });
        CHECK_EQ(n.load(), 64);
    }
}

MAAVO_TEST(ref_moe_route_hand_computed_normalisation_and_ties) {
    // P = softmax([0, ln2, 0, ln3]) = [1, 2, 1, 3] / 7; top-2 = experts 3, 1; weights 3/5, 2/5
    const float l[4] = {0.0f, std::log(2.0f), 0.0f, std::log(3.0f)};
    std::int32_t ids[2];
    float w[2];
    moe_route(l, 4, 2, ids, w);
    CHECK_EQ(ids[0], 3);
    CHECK_EQ(ids[1], 1);
    CHECK(std::fabs(w[0] - 0.6f) < 1e-6f);
    CHECK(std::fabs(w[1] - 0.4f) < 1e-6f);
    CHECK(std::fabs(w[0] + w[1] - 1.0f) < 1e-6f);
    // ties resolve to the lower expert id
    const float t[5] = {1, 1, 1, 0, 1};
    std::int32_t ti[3];
    float tw[3];
    moe_route(t, 5, 3, ti, tw);
    CHECK_EQ(ti[0], 0);
    CHECK_EQ(ti[1], 1);
    CHECK_EQ(ti[2], 2);
    CHECK(std::fabs(tw[0] - 1.0f / 3.0f) < 1e-6f);
    // the weights are normalised among the selected experts only (not softmax over the selection)
    const float u[3] = {10.0f, 9.0f, -50.0f};
    std::int32_t ui[2];
    float uw[2];
    moe_route(u, 3, 2, ui, uw);
    const double e1 = std::exp(-1.0);
    CHECK(std::fabs(uw[0] - 1.0 / (1.0 + e1)) < 1e-6);
    CHECK(std::fabs(uw[1] - e1 / (1.0 + e1)) < 1e-6);
}

// ---------------------------------------------------------------- hyper-connections

MAAVO_TEST(ref_hc_mix_matches_naive_algebra_and_combine_is_a_residual_add) {
    ModelConfig cfg = tiny_cfg();
    Store st(2);
    const int E = 16, hc = 4, hd = 64, lr = 16, T = 3;
    HcWeights w;
    w.norm = st.gamma(hd);
    w.down = st.mat(hd, lr + hc);
    w.up = st.mat(lr, hd);
    std::vector<float> H(static_cast<std::size_t>(T) * hd);
    for (float& v : H) v = st.rng.normal() * 2.0f;
    ThreadPool pool(3);
    Ctx c{pool, cfg, nullptr, false};
    std::vector<float> a(static_cast<std::size_t>(T) * E), inj(static_cast<std::size_t>(T) * hc);
    hc_mix(c, w, H.data(), T, a.data(), inj.data());
    for (int t = 0; t < T; ++t) {
        // naive: grouped rmsnorm over 16 per stream, z = (W xn)/4, lo = silu(z[:16]), inj = z[16:], gate = Wup lo, a = mean_s n*sigmoid(gate)
        std::vector<double> xn(hd);
        for (int s = 0; s < hc; ++s) {
            std::vector<double> xs(H.begin() + t * hd + s * E, H.begin() + t * hd + (s + 1) * E);
            std::vector<double> n = naive_rms(xs.data(), w.norm.data() + s * E, E, cfg.rms_eps);
            for (int i = 0; i < E; ++i) xn[static_cast<std::size_t>(s * E + i)] = n[static_cast<std::size_t>(i)];
        }
        std::vector<double> z = naive_mm(w.down, xn);
        for (double& v : z) v /= hc;
        std::vector<double> lo(lr);
        for (int i = 0; i < lr; ++i) lo[static_cast<std::size_t>(i)] = slu(z[static_cast<std::size_t>(i)]);
        std::vector<double> gate = naive_mm(w.up, lo);
        for (int i = 0; i < E; ++i) {
            double sum = 0;
            for (int s = 0; s < hc; ++s) sum += xn[static_cast<std::size_t>(s * E + i)] * sig(gate[static_cast<std::size_t>(s * E + i)]);
            CHECK(std::fabs(a[static_cast<std::size_t>(t) * E + i] - sum / hc) < 1e-4);
        }
        for (int s = 0; s < hc; ++s)
            CHECK(std::fabs(inj[static_cast<std::size_t>(t) * hc + s] - z[static_cast<std::size_t>(lr + s)]) < 1e-4);
    }
    // combine: H[s] += 2*sigmoid(inj[s]) * y. inj = 0 is a plain add (2 * 0.5 = 1); a huge negative inj leaves H unchanged
    std::vector<float> y(static_cast<std::size_t>(T) * E);
    for (float& v : y) v = st.rng.normal();
    std::vector<float> H0 = H, zero(static_cast<std::size_t>(T) * hc, 0.0f);
    hc_combine(c, H0.data(), y.data(), zero.data(), T);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < E; ++i)
                CHECK(std::fabs(H0[static_cast<std::size_t>((t * hc + s) * E + i)] -
                                (H[static_cast<std::size_t>((t * hc + s) * E + i)] + y[static_cast<std::size_t>(t * E + i)])) < 1e-6f);
    std::vector<float> H1 = H, neg(static_cast<std::size_t>(T) * hc, -1000.0f);
    hc_combine(c, H1.data(), y.data(), neg.data(), T);
    CHECK(bit_equal(H1, H));
    // per-stream weights: inj = [0, ln3-ish...]: stream s gets 2*sigmoid(inj_s)
    std::vector<float> H2 = H, mix(static_cast<std::size_t>(T) * hc);
    for (int t = 0; t < T; ++t) for (int s = 0; s < hc; ++s) mix[static_cast<std::size_t>(t * hc + s)] = static_cast<float>(s) - 1.5f;
    hc_combine(c, H2.data(), y.data(), mix.data(), T);
    for (int s = 0; s < hc; ++s) {
        const double wgt = 2.0 * sig(s - 1.5);
        CHECK(std::fabs(H2[static_cast<std::size_t>(s * E + 3)] - (H[static_cast<std::size_t>(s * E + 3)] + wgt * y[3])) < 1e-5);
    }
    // the final head has no inject rows: down is [hd -> lr], inj must be nullptr
    HcWeights hw;
    hw.norm = w.norm;
    hw.down = st.mat(hd, lr);
    hw.up = w.up;
    std::vector<float> o(static_cast<std::size_t>(T) * E);
    hc_mix(c, hw, H.data(), T, o.data(), nullptr);
    bool threw = false;
    try { hc_mix(c, hw, H.data(), T, o.data(), inj.data()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

MAAVO_TEST(ref_act_quant_emulation_matches_ggml_q8_0_rounding_and_leaves_f32_weights_alone) {
    struct Blk { std::uint16_t d; std::int8_t qs[32]; };
    const int n_in = 64;
    std::vector<Blk> rows(2);  // two blocks = one row; all weights are exactly 1.0 (d = 1, q = 1)
    for (Blk& b : rows) { b.d = maavo::quant::float_to_half(1.0f); for (auto& q : b.qs) q = 1; }
    Mat W = Mat::make(rows.data(), 8 /*Q8_0*/, n_in, 1);
    std::vector<float> x(n_in);
    for (int i = 0; i < n_in; ++i) x[i] = 0.37f * static_cast<float>(i) - 5.0f;
    ThreadPool pool(2);
    float exact = 0, y_off = 0, y_on = 0;
    for (float v : x) exact += v;
    matmul(pool, W, x.data(), n_in, nullptr, 1, &y_off, 1);
    CHECK(std::fabs(y_off - exact) < 1e-4f);
    set_act_quant_emulation(true);
    matmul(pool, W, x.data(), n_in, nullptr, 1, &y_on, 1);
    // hand-computed ggml Q8_0 round trip: d = fp16(amax/127), q = round(x / d_fp32) -> q * d_fp16
    double want = 0;
    for (int b = 0; b < 2; ++b) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = 1.0f / d;
        const float dh = maavo::quant::half_to_float(maavo::quant::float_to_half(d));
        for (int j = 0; j < 32; ++j) want += std::round(x[b * 32 + j] * id) * dh;
    }
    CHECK(std::fabs(y_on - want) < 1e-3);
    CHECK(y_on != y_off);  // the emulation really changes the numbers
    // an F32 weight matrix is not touched (llama.cpp multiplies F32 weights with F32 activations)
    std::vector<float> wf(n_in, 1.0f);
    Mat Wf = Mat::from_f32(wf.data(), n_in, 1);
    float yf = 0;
    matmul(pool, Wf, x.data(), n_in, nullptr, 1, &yf, 1);
    set_act_quant_emulation(false);
    float yf_off = 0;
    matmul(pool, Wf, x.data(), n_in, nullptr, 1, &yf_off, 1);
    CHECK_EQ(yf, yf_off);
}
