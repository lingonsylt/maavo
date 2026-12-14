// CPU reference: module tests (GDN, QSA, MoE, PLE) at tiny dimensions against independent
// double-precision naive implementations written straight from docs/spec/qwen4exp_model.md,
// plus chunk-invariance checks (whole sequence vs split vs one token at a time).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "ref_test_util.h"

using namespace reftest;

namespace {

std::vector<float> rand_vec(Rng& r, std::size_t n, float scale = 1.0f) {
    std::vector<float> v(n);
    for (float& x : v) x = r.normal() * scale;
    return v;
}

// ---------------------------------------------------------------- GDN
struct GdnFix {
    ModelConfig cfg = tiny_cfg();
    Store st{11};
    GdnWeights w;
    GdnFix() {
        const int E = 16, CD = static_cast<int>(cfg.gdn_conv_dim()), INNER = 64, NV = 4, D = 16;
        w.qkvz = st.mat(E, CD + INNER);
        w.beta_alpha = st.mat(E, 2 * NV);
        w.out = st.mat(INNER, E);
        w.conv1d = st.vec(static_cast<std::size_t>(CD) * 4, 0.5f);
        w.dt = st.vec(NV, 0.5f);
        w.a.resize(NV);
        for (int j = 0; j < NV; ++j) w.a[j] = -std::exp(st.rng.uniform(-1.0f, 1.0f));
        w.norm = st.gamma(D);
    }
};

// naive: standard S[i][c] state, double precision
std::vector<double> gdn_naive(const GdnFix& f, const std::vector<float>& a, int T) {
    const ModelConfig& cfg = f.cfg;
    const int E = 16, D = 16, NQK = 2, NV = 4, KD = NQK * D, CD = static_cast<int>(cfg.gdn_conv_dim()), INNER = 64, KS = 4;
    std::vector<std::vector<double>> proj(static_cast<std::size_t>(T));  // qkvz rows
    std::vector<std::vector<double>> ba(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(a.begin() + t * E, a.begin() + (t + 1) * E);
        proj[static_cast<std::size_t>(t)] = naive_mm(f.w.qkvz, x);
        ba[static_cast<std::size_t>(t)] = naive_mm(f.w.beta_alpha, x);
    }
    std::vector<std::vector<std::vector<double>>> S(NV, std::vector<std::vector<double>>(D, std::vector<double>(D, 0.0)));  // S[j][i][c]
    std::vector<double> out(static_cast<std::size_t>(T) * E);
    for (int t = 0; t < T; ++t) {
        std::vector<double> u(CD);
        for (int ch = 0; ch < CD; ++ch) {
            double s = 0;
            for (int k = 0; k < KS; ++k) {
                const int tt = t + k - (KS - 1);
                if (tt >= 0) s += f.w.conv1d[static_cast<std::size_t>(ch) * KS + k] * proj[static_cast<std::size_t>(tt)][static_cast<std::size_t>(ch)];
            }
            u[static_cast<std::size_t>(ch)] = slu(s);
        }
        // l2-ish norm of q and k heads: x / sqrt(mean(x^2) + eps/D) / sqrt(D)
        for (int h = 0; h < 2 * NQK; ++h) {
            double ss = 0;
            for (int d = 0; d < D; ++d) ss += u[static_cast<std::size_t>(h * D + d)] * u[static_cast<std::size_t>(h * D + d)];
            const double sc = 1.0 / std::sqrt(ss / D + cfg.rms_eps / D) / std::sqrt(static_cast<double>(D));
            for (int d = 0; d < D; ++d) u[static_cast<std::size_t>(h * D + d)] *= sc;
        }
        std::vector<double> o(INNER);
        for (int j = 0; j < NV; ++j) {
            const int kh = j % NQK;
            const double beta = sig(ba[static_cast<std::size_t>(t)][static_cast<std::size_t>(j)]);
            const double alpha = ba[static_cast<std::size_t>(t)][static_cast<std::size_t>(NV + j)] + f.w.dt[j];
            const double g = (alpha > 20 ? alpha : std::log1p(std::exp(alpha))) * f.w.a[j];
            auto& Sj = S[static_cast<std::size_t>(j)];
            for (auto& row : Sj) for (double& v : row) v *= std::exp(g);
            std::vector<double> d(D);
            for (int c = 0; c < D; ++c) {
                double sk = 0;
                for (int i = 0; i < D; ++i) sk += Sj[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)] * u[static_cast<std::size_t>(KD + kh * D + i)];
                d[static_cast<std::size_t>(c)] = beta * (u[static_cast<std::size_t>(2 * KD + j * D + c)] - sk);
            }
            for (int i = 0; i < D; ++i) for (int c = 0; c < D; ++c) Sj[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)] += u[static_cast<std::size_t>(KD + kh * D + i)] * d[static_cast<std::size_t>(c)];
            std::vector<double> oc(D);
            for (int c = 0; c < D; ++c) {
                double s = 0;
                for (int i = 0; i < D; ++i) s += Sj[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)] * u[static_cast<std::size_t>(kh * D + i)];
                oc[static_cast<std::size_t>(c)] = s / std::sqrt(static_cast<double>(D));
            }
            std::vector<double> nrm = naive_rms(oc.data(), f.w.norm.data(), D, cfg.rms_eps);
            for (int c = 0; c < D; ++c) o[static_cast<std::size_t>(j * D + c)] = nrm[static_cast<std::size_t>(c)] * sig(proj[static_cast<std::size_t>(t)][static_cast<std::size_t>(CD + j * D + c)]);
        }
        std::vector<double> y = naive_mm(f.w.out, o);
        for (int e = 0; e < E; ++e) out[static_cast<std::size_t>(t) * E + e] = y[static_cast<std::size_t>(e)];
    }
    return out;
}

} // namespace

MAAVO_TEST(ref_gdn_head_step_matches_the_naive_delta_rule) {
    const int D = 8;
    Rng r(5);
    std::vector<float> S = rand_vec(r, D * D), q = rand_vec(r, D), k = rand_vec(r, D), v = rand_vec(r, D);
    const float g = -0.7f, beta = 0.35f;
    // naive in double on S[i][c] = M[c*D+i]
    std::vector<double> Sd(D * D);
    for (int i = 0; i < D; ++i) for (int c = 0; c < D; ++c) Sd[i * D + c] = S[c * D + i] * std::exp(static_cast<double>(g));
    std::vector<double> d(D);
    for (int c = 0; c < D; ++c) {
        double sk = 0;
        for (int i = 0; i < D; ++i) sk += Sd[i * D + c] * k[i];
        d[c] = beta * (v[c] - sk);
    }
    for (int i = 0; i < D; ++i) for (int c = 0; c < D; ++c) Sd[i * D + c] += k[i] * d[c];
    std::vector<float> out(D);
    gdn_head_step(S.data(), q.data(), k.data(), v.data(), g, beta, out.data(), D);
    for (int c = 0; c < D; ++c) {
        double s = 0;
        for (int i = 0; i < D; ++i) s += Sd[i * D + c] * q[i];
        CHECK(std::fabs(out[c] - s / std::sqrt(static_cast<double>(D))) < 1e-5);
        for (int i = 0; i < D; ++i) CHECK(std::fabs(S[c * D + i] - Sd[i * D + c]) < 1e-5);
    }
    // beta = 1 and unit key on a zero state: the state becomes k v^T exactly (delta rule writes v)
    std::vector<float> Z(D * D, 0.0f), kk(D, 0.0f), vv = v, o2(D);
    kk[3] = 1.0f;
    gdn_head_step(Z.data(), q.data(), kk.data(), vv.data(), 0.0f, 1.0f, o2.data(), D);
    for (int c = 0; c < D; ++c) CHECK(std::fabs(Z[c * D + 3] - v[c]) < 1e-7f);
    // g = -inf-ish decays the old state to nothing
    std::vector<float> S2 = rand_vec(r, D * D), o3(D);
    std::vector<float> zero(D, 0.0f);
    gdn_head_step(S2.data(), q.data(), zero.data(), zero.data(), -100.0f, 0.5f, o3.data(), D);
    for (int i = 0; i < D * D; ++i) CHECK(std::fabs(S2[i]) < 1e-30f);
}

MAAVO_TEST(ref_gdn_forward_matches_naive_and_is_chunk_invariant) {
    GdnFix f;
    ThreadPool pool(3);
    Ctx c{pool, f.cfg, nullptr, false};
    const int E = 16, T = 9;
    Rng r(21);
    std::vector<float> a = rand_vec(r, static_cast<std::size_t>(T) * E);
    GdnState s1;
    s1.reset(f.cfg);
    std::vector<float> y(static_cast<std::size_t>(T) * E);
    gdn_forward(c, f.w, s1, a.data(), T, y.data());
    std::vector<double> want = gdn_naive(f, a, T);
    CHECK(max_abs(want) > 1e-3);  // not a vacuous comparison
    CHECK(max_abs_diff(y, want) < 2e-4 * std::max(1.0, max_abs(want)));
    // split 4+5 and 1-by-1 must be bit-identical to the whole sequence (state carried over)
    GdnState s2;
    s2.reset(f.cfg);
    std::vector<float> y2(y.size());
    gdn_forward(c, f.w, s2, a.data(), 4, y2.data());
    gdn_forward(c, f.w, s2, a.data() + 4 * E, 5, y2.data() + 4 * E);
    CHECK(bit_equal(y, y2));
    CHECK(bit_equal(s1.S, s2.S));
    CHECK(bit_equal(s1.conv, s2.conv));
    GdnState s3;
    s3.reset(f.cfg);
    std::vector<float> y3(y.size());
    for (int t = 0; t < T; ++t) gdn_forward(c, f.w, s3, a.data() + t * E, 1, y3.data() + t * E);
    CHECK(bit_equal(y, y3));
    // thread count does not change the result
    ThreadPool p1(1);
    Ctx c1{p1, f.cfg, nullptr, false};
    GdnState s4;
    s4.reset(f.cfg);
    std::vector<float> y4(y.size());
    gdn_forward(c1, f.w, s4, a.data(), T, y4.data());
    CHECK(bit_equal(y, y4));
}

// ---------------------------------------------------------------- MoE

MAAVO_TEST(ref_moe_forward_matches_naive_and_reports_routing) {
    ModelConfig cfg = tiny_cfg();
    Store st(31);
    const int E = 16, NE = 6, K = 2, FF = 16, T = 5;
    MoeWeights w;
    w.router = st.mat(E, NE, 1.0f);  // large logits: a decisive routing
    w.shexp_gate = st.vec(E, 0.5f);
    w.gate_exps = st.experts(E, FF, NE);
    w.up_exps = st.experts(E, FF, NE);
    w.down_exps = st.experts(FF, E, NE);
    w.sh_gate = st.mat(E, 16);
    w.sh_up = st.mat(E, 16);
    w.sh_down = st.mat(16, E);
    Rng r(32);
    std::vector<float> a = rand_vec(r, static_cast<std::size_t>(T) * E);
    ThreadPool pool(3);
    std::vector<std::int32_t> got_ids;
    std::vector<float> got_w, got_logits;
    Hooks hooks;
    hooks.routing = [&](const RoutingTap& tap) {
        CHECK_EQ(tap.n, T);
        CHECK_EQ(tap.il, 7);
        CHECK_EQ(tap.pos0, 40);
        CHECK_EQ(tap.k, K);
        got_ids.assign(tap.ids, tap.ids + tap.n * tap.k);
        got_w.assign(tap.weights, tap.weights + tap.n * tap.k);
        got_logits.assign(tap.logits, tap.logits + tap.n * tap.n_expert);
    };
    Ctx c{pool, cfg, &hooks, false};
    std::vector<float> y(static_cast<std::size_t>(T) * E);
    moe_forward(c, w, 7, 40, a.data(), T, y.data());
    CHECK_EQ(got_ids.size(), static_cast<std::size_t>(T * K));
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(a.begin() + t * E, a.begin() + (t + 1) * E);
        std::vector<double> lg = naive_mm(w.router, x);
        double mx = *std::max_element(lg.begin(), lg.end()), sum = 0;
        std::vector<double> p(NE);
        for (int e = 0; e < NE; ++e) { p[e] = std::exp(lg[e] - mx); sum += p[e]; }
        for (double& v : p) v /= sum;
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return p[i] > p[j]; });
        const double wsum = p[order[0]] + p[order[1]];
        std::vector<double> want(E, 0.0);
        for (int s = 0; s < K; ++s) {
            const int e = order[s];
            CHECK_EQ(got_ids[static_cast<std::size_t>(t * K + s)], e);
            CHECK(std::fabs(got_w[static_cast<std::size_t>(t * K + s)] - p[e] / wsum) < 1e-5);
            CHECK(std::fabs(got_logits[static_cast<std::size_t>(t * NE + e)] - lg[e]) < 1e-4);
            const Mat g = w.gate_exps.plane(e), u = w.up_exps.plane(e), d = w.down_exps.plane(e);
            std::vector<double> gg = naive_mm(g, x), uu = naive_mm(u, x), hh(FF);
            for (int i = 0; i < FF; ++i) hh[i] = slu(gg[i]) * uu[i];
            std::vector<double> dd = naive_mm(d, hh);
            for (int i = 0; i < E; ++i) want[i] += p[e] / wsum * dd[i];
        }
        std::vector<double> sg = naive_mm(w.sh_gate, x), su = naive_mm(w.sh_up, x), sh(16);
        for (int i = 0; i < 16; ++i) sh[i] = slu(sg[i]) * su[i];
        std::vector<double> sd = naive_mm(w.sh_down, sh);
        double gate = 0;
        for (int i = 0; i < E; ++i) gate += w.shexp_gate[i] * x[i];
        gate = sig(gate);
        for (int i = 0; i < E; ++i) want[i] += gate * sd[i];
        for (int i = 0; i < E; ++i) CHECK(std::fabs(y[static_cast<std::size_t>(t) * E + i] - want[i]) < 2e-4 * std::max(1.0, std::fabs(want[i])));
    }
    // batch invariance: token alone gives the same bits
    std::vector<float> y1(E);
    Ctx cq{pool, cfg, nullptr, false};
    moe_forward(cq, w, 7, 40, a.data() + 2 * E, 1, y1.data());
    CHECK(std::memcmp(y1.data(), y.data() + 2 * E, sizeof(float) * E) == 0);
}

// ---------------------------------------------------------------- QSA selection

MAAVO_TEST(ref_qsa_select_cells_edge_cases) {
    std::vector<int> cells, picked;
    const int kp = 4;
    // rank 2: no complete block -> tail only, ranks 0..2
    float none[1] = {0};
    qsa_select_cells(none, 2, kp, 2, cells, &picked);
    CHECK(picked.empty());
    CHECK_EQ(cells.size(), 3u);
    for (int i = 0; i < 3; ++i) CHECK_EQ(cells[i], i);
    // rank 3: (3+1)/4 = 1 complete block (cells 0..3 inclusive of self), no tail
    float s1[1] = {5};
    qsa_select_cells(s1, 3, kp, 2, cells, &picked);
    CHECK_EQ(picked.size(), 1u);
    CHECK_EQ(cells.size(), 4u);
    // rank 9: nv = 2, tail = rank 8, 9; budget >= nv: dense causal
    float s2[2] = {1, 2};
    qsa_select_cells(s2, 9, kp, 5, cells, &picked);
    CHECK_EQ(cells.size(), 10u);
    for (int i = 0; i < 10; ++i) CHECK_EQ(cells[i], i);
    // rank 22: nv = 5 > top 2: pick the 2 best blocks (scores 3 and 9 at blocks 1, 3), output ascending
    // by block, then tail cells 20..22
    float s3[5] = {1, 3, 2, 9, 0};
    qsa_select_cells(s3, 22, kp, 2, cells, &picked);
    CHECK_EQ(picked.size(), 2u);
    CHECK_EQ(picked[0], 1);
    CHECK_EQ(picked[1], 3);
    const int want3[] = {4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22};
    CHECK_EQ(cells.size(), 11u);
    for (int i = 0; i < 11; ++i) CHECK_EQ(cells[i], want3[i]);
    // ties: equal scores keep the lower block index
    float s4[4] = {7, 7, 7, 7};
    qsa_select_cells(s4, 16, kp, 2, cells, &picked);  // nv = 4 (17/4), tail rank 16
    CHECK_EQ(picked.size(), 2u);
    CHECK_EQ(picked[0], 0);
    CHECK_EQ(picked[1], 1);
    CHECK_EQ(cells.back(), 16);
    // self-exclusion edge: rank+1 = 4*nv, nv > top: the token's own block (the newest, index nv-1)
    // is complete and visible, yet ranks lowest -> it is excluded from the selection, so the
    // token itself is NOT attended (spec 3.6.2). rank 15: nv = 4, top 2.
    float s5[4] = {9, 8, 1, 0};
    qsa_select_cells(s5, 15, kp, 2, cells, &picked);
    CHECK_EQ(picked.size(), 2u);
    CHECK_EQ(picked[0], 0);
    CHECK_EQ(picked[1], 1);
    CHECK_EQ(cells.size(), 8u);
    for (int i = 0; i < 8; ++i) CHECK_EQ(cells[i], i);
    for (int cell : cells) CHECK(cell != 15);
    // a token with nv <= top never loses its own block
    float s6[4] = {0, 0, 0, 0};
    qsa_select_cells(s6, 15, kp, 4, cells, &picked);
    CHECK_EQ(cells.size(), 16u);
}

// ---------------------------------------------------------------- QSA forward

namespace {
struct QsaFix {
    ModelConfig cfg = tiny_cfg();
    Store st{41};
    QsaWeights w;
    explicit QsaFix(std::uint32_t top_k) {
        cfg.idx_top_k = top_k;
        const int E = 16, HD = 16, NH = 2, IH = 2, ID = 16;
        w.q = st.mat(E, NH * HD * 2);
        w.k = st.mat(E, HD);
        w.v = st.mat(E, HD);
        w.o = st.mat(NH * HD, E);
        w.q_norm = st.gamma(HD);
        w.k_norm = st.gamma(HD);
        w.idx_q = st.mat(E, IH * ID);
        w.idx_k = st.mat(E, ID);
        w.idx_q_norm = st.gamma(ID);
        w.idx_k_norm = st.gamma(ID);
    }
};

std::vector<double> qsa_naive(const QsaFix& f, const std::vector<float>& a, int T, int KP, int TOPB) {
    const ModelConfig& cfg = f.cfg;
    const int E = 16, HD = 16, NH = 2, IH = 2, ID = 16, NROT = static_cast<int>(cfg.n_rot);
    const double base = cfg.rope_freq_base;
    std::vector<std::vector<double>> K(T), V(T), raw(T);
    std::vector<std::vector<double>> Q(T), G(T), IQ(T);
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(a.begin() + t * E, a.begin() + (t + 1) * E);
        std::vector<double> qf = naive_mm(f.w.q, x), kf = naive_mm(f.w.k, x), vf = naive_mm(f.w.v, x);
        std::vector<double> iq = naive_mm(f.w.idx_q, x);
        raw[t] = naive_mm(f.w.idx_k, x);
        Q[t].resize(NH * HD);
        G[t].resize(NH * HD);
        for (int h = 0; h < NH; ++h) {
            std::vector<double> qh(qf.begin() + h * 2 * HD, qf.begin() + h * 2 * HD + HD);
            std::vector<double> n = naive_rms(qh.data(), f.w.q_norm.data(), HD, cfg.rms_eps);
            naive_rope(n, 0, NROT, t, base);
            for (int d = 0; d < HD; ++d) { Q[t][h * HD + d] = n[d]; G[t][h * HD + d] = qf[h * 2 * HD + HD + d]; }
        }
        K[t] = naive_rms(kf.data(), f.w.k_norm.data(), HD, cfg.rms_eps);
        naive_rope(K[t], 0, NROT, t, base);
        V[t] = vf;
        IQ[t].resize(IH * ID);
        for (int h = 0; h < IH; ++h) {
            std::vector<double> n = naive_rms(iq.data() + h * ID, f.w.idx_q_norm.data(), ID, cfg.rms_eps);
            naive_rope(n, 0, NROT, t, base);
            for (int d = 0; d < ID; ++d) IQ[t][h * ID + d] = n[d];
        }
    }
    const int NB = T / KP;
    std::vector<std::vector<double>> pooled(NB);
    for (int b = 0; b < NB; ++b) {
        std::vector<double> m(ID, 0.0);
        for (int i = 0; i < KP; ++i) for (int d = 0; d < ID; ++d) m[d] += raw[b * KP + i][d] / KP;
        pooled[b] = naive_rms(m.data(), f.w.idx_k_norm.data(), ID, cfg.rms_eps);
        naive_rope(pooled[b], 0, NROT, b * KP, base);
    }
    std::vector<double> out(static_cast<std::size_t>(T) * E);
    for (int t = 0; t < T; ++t) {
        const int nv = (t + 1) / KP;
        std::vector<std::pair<double, int>> sc;
        for (int b = 0; b < nv; ++b) {
            double s = 0;
            for (int h = 0; h < IH; ++h) {
                double d = 0;
                for (int i = 0; i < ID; ++i) d += IQ[t][h * ID + i] * pooled[b][i];
                s += std::max(d, 0.0) / std::sqrt(static_cast<double>(ID));
            }
            sc.emplace_back(-s, b);  // sort ascending on -score then block index
        }
        std::sort(sc.begin(), sc.end());
        std::vector<int> blocks;
        for (int i = 0; i < std::min(nv, TOPB); ++i) blocks.push_back(sc[static_cast<std::size_t>(i)].second);
        std::sort(blocks.begin(), blocks.end());
        std::vector<int> cells;
        for (int b : blocks) for (int m = 0; m < KP; ++m) cells.push_back(b * KP + m);
        for (int r = nv * KP; r <= t; ++r) cells.push_back(r);
        std::vector<double> o(NH * HD, 0.0);
        for (int h = 0; h < NH; ++h) {
            std::vector<double> s(cells.size());
            double mx = -1e300;
            for (std::size_t n = 0; n < cells.size(); ++n) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += Q[t][h * HD + i] * K[static_cast<std::size_t>(cells[n])][i];
                s[n] = d / std::sqrt(static_cast<double>(HD));
                mx = std::max(mx, s[n]);
            }
            double sum = 0;
            for (double& v : s) { v = std::exp(v - mx); sum += v; }
            for (std::size_t n = 0; n < cells.size(); ++n)
                for (int d = 0; d < HD; ++d) o[h * HD + d] += s[n] / sum * V[static_cast<std::size_t>(cells[n])][d];
            for (int d = 0; d < HD; ++d) o[h * HD + d] *= sig(G[t][h * HD + d]);
        }
        std::vector<double> y = naive_mm(f.w.o, o);
        for (int e = 0; e < E; ++e) out[static_cast<std::size_t>(t) * E + e] = y[e];
    }
    return out;
}
} // namespace

MAAVO_TEST(ref_qsa_forward_matches_naive_with_sparse_selection_and_is_chunk_invariant) {
    // idx_top_k = 8 -> 2 blocks: with 27 tokens (nv up to 6) the selection is genuinely sparse
    QsaFix f(8);
    ThreadPool pool(3);
    Ctx c{pool, f.cfg, nullptr, false};
    const int T = 27, E = 16;
    Rng r(42);
    std::vector<float> a = rand_vec(r, static_cast<std::size_t>(T) * E);
    QsaState s1;
    std::vector<float> y(static_cast<std::size_t>(T) * E);
    qsa_forward(c, f.w, s1, 3, a.data(), 0, T, y.data());
    CHECK_EQ(s1.n, T);
    CHECK_EQ(s1.pooled.size(), static_cast<std::size_t>(T / 4) * 16);
    std::vector<double> want = qsa_naive(f, a, T, 4, 2);
    CHECK(max_abs(want) > 1e-3);
    CHECK(max_abs_diff(y, want) < 5e-4 * std::max(1.0, max_abs(want)));
    // chunked 10 + 3 + 14 (block boundaries fall inside chunks) is bit-identical, and so is 1-by-1
    QsaState s2;
    std::vector<float> y2(y.size());
    qsa_forward(c, f.w, s2, 3, a.data(), 0, 10, y2.data());
    qsa_forward(c, f.w, s2, 3, a.data() + 10 * E, 10, 3, y2.data() + 10 * E);
    qsa_forward(c, f.w, s2, 3, a.data() + 13 * E, 13, 14, y2.data() + 13 * E);
    CHECK(bit_equal(y, y2));
    CHECK(bit_equal(s1.pooled, s2.pooled));
    QsaState s3;
    std::vector<float> y3(y.size());
    for (int t = 0; t < T; ++t) qsa_forward(c, f.w, s3, 3, a.data() + t * E, t, 1, y3.data() + t * E);
    CHECK(bit_equal(y, y3));
    // pos0 must continue the sequence
    bool threw = false;
    try { qsa_forward(c, f.w, s3, 3, a.data(), 5, 1, y3.data()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // a non-QSA layer is refused
    threw = false;
    QsaState s4;
    try { qsa_forward(c, f.w, s4, 0, a.data(), 0, 1, y3.data()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

MAAVO_TEST(ref_qsa_forward_with_budget_above_visible_is_dense_causal_attention) {
    QsaFix f(64);  // 16 blocks >= every nv for 27 tokens -> no sparsity
    ThreadPool pool(2);
    Ctx c{pool, f.cfg, nullptr, false};
    const int T = 27, E = 16;
    Rng r(43);
    std::vector<float> a = rand_vec(r, static_cast<std::size_t>(T) * E);
    QsaState s;
    std::vector<float> y(static_cast<std::size_t>(T) * E);
    qsa_forward(c, f.w, s, 3, a.data(), 0, T, y.data());
    std::vector<double> want = qsa_naive(f, a, T, 4, 16);
    CHECK(max_abs_diff(y, want) < 5e-4 * std::max(1.0, max_abs(want)));
}

MAAVO_TEST(ref_qsa_kv_f16_rounds_the_cache_only_when_asked) {
    QsaFix f(8);
    ThreadPool pool(2);
    const int T = 9, E = 16;
    Rng r(44);
    std::vector<float> a = rand_vec(r, static_cast<std::size_t>(T) * E);
    Ctx c0{pool, f.cfg, nullptr, false}, c1{pool, f.cfg, nullptr, true};
    QsaState s0, s1;
    std::vector<float> y0(static_cast<std::size_t>(T) * E), y1(y0.size());
    qsa_forward(c0, f.w, s0, 3, a.data(), 0, T, y0.data());
    qsa_forward(c1, f.w, s1, 3, a.data(), 0, T, y1.data());
    // f16 cache: every stored K is exactly representable in half precision; the F32 cache is not
    bool all_f16 = true, all_f16_ref = true;
    for (float v : s1.K) all_f16 = all_f16 && (round_f16(v) == v);
    for (float v : s0.K) all_f16_ref = all_f16_ref && (round_f16(v) == v);
    CHECK(all_f16);
    CHECK(!all_f16_ref);
    CHECK(max_abs_diff(y0, std::vector<double>(y1.begin(), y1.end())) < 1e-2);
}

// ---------------------------------------------------------------- PLE

MAAVO_TEST(ref_ple_rows_hash_and_sequence_cuts) {
    ModelConfig cfg = tiny_cfg();  // multipliers 3,5,7; vocab 11,13,17,19; offsets 0,100,200,300; eos 9
    std::int64_t rows[4];
    // tok 4, prev 2, 1: bigram 4*3 ^ 2*5 = 12 ^ 10 = 6; trigram 6 ^ 1*7 = 1
    ple_rows(cfg, 4, 2, 1, rows);
    CHECK_EQ(rows[0], 6 % 11 + 0);
    CHECK_EQ(rows[1], 6 % 13 + 100);
    CHECK_EQ(rows[2], 1 % 17 + 200);
    CHECK_EQ(rows[3], 1 % 19 + 300);
    // sequence start: the missing previous tokens read as EOS (9): bigram 12 ^ 45 = 33, trigram 33 ^ 63 = 30
    ple_rows(cfg, 4, -1, -1, rows);
    CHECK_EQ(rows[0], 33 % 11);
    CHECK_EQ(rows[1], 33 % 13 + 100);
    CHECK_EQ(rows[2], 30 % 17 + 200);
    CHECK_EQ(rows[3], 30 % 19 + 300);
    // an explicit EOS as previous token cuts the same way, and it also hides what is behind it
    std::int64_t r2[4];
    ple_rows(cfg, 4, 9, 5, r2);
    for (int i = 0; i < 4; ++i) CHECK_EQ(r2[i], rows[i]);
    // only the second previous token missing: bigram unchanged, trigram 6 ^ 9*7 = 57
    ple_rows(cfg, 4, 2, -1, rows);
    CHECK_EQ(rows[0], 6 % 11);
    CHECK_EQ(rows[2], 57 % 17 + 200);
    CHECK_EQ(rows[3], 57 % 19 + 300);
    // every row lies inside its head's slice of the table
    for (std::int32_t tok = 0; tok < 32; ++tok) {
        ple_rows(cfg, tok, tok % 7, tok % 5, rows);
        for (int h = 0; h < 4; ++h) {
            CHECK(rows[h] >= static_cast<std::int64_t>(cfg.ple_head_offsets[h]));
            CHECK(rows[h] < static_cast<std::int64_t>(cfg.ple_head_offsets[h] + cfg.ple_head_vocab[h]));
        }
    }
}

namespace {
struct PleFix {
    ModelConfig cfg = tiny_cfg();
    Store st{51};
    PleWeights w;
    PleFix() {
        const int E = 16, hd = 64;
        w.key = st.mat(E, hd);
        w.value = st.mat(E, E);
        w.norm_key = st.gamma(hd);
        w.norm_query = st.gamma(hd);
        w.norm_conv = st.gamma(hd);
        w.conv1d = st.vec(static_cast<std::size_t>(hd) * 4, 0.5f);
    }
};
} // namespace

MAAVO_TEST(ref_ple_forward_matches_naive_dilated_conv_and_is_chunk_invariant) {
    PleFix f;
    ThreadPool pool(3);
    Ctx c{pool, f.cfg, nullptr, false};
    const int E = 16, hc = 4, hd = 64, T = 14, K = 4, D = 3;
    Rng r(52);
    std::vector<float> Ein = rand_vec(r, static_cast<std::size_t>(T) * E), H0 = rand_vec(r, static_cast<std::size_t>(T) * hd);
    PleState s1;
    s1.reset(f.cfg);
    CHECK_EQ(s1.hist.size(), static_cast<std::size_t>((K - 1) * D) * hd);
    std::vector<float> H = H0;
    ple_forward(c, f.w, s1, Ein.data(), H.data(), T);
    // naive over the whole sequence (history before position 0 is zero)
    std::vector<std::vector<double>> N(T, std::vector<double>(hd)), Gt(T, std::vector<double>(hd));
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(Ein.begin() + t * E, Ein.begin() + (t + 1) * E);
        std::vector<double> key = naive_mm(f.w.key, x), val = naive_mm(f.w.value, x);
        for (int s = 0; s < hc; ++s) {
            std::vector<double> kn = naive_rms(key.data() + s * E, f.w.norm_key.data() + s * E, E, f.cfg.rms_eps);
            std::vector<double> hs(H0.begin() + t * hd + s * E, H0.begin() + t * hd + (s + 1) * E);
            std::vector<double> qn = naive_rms(hs.data(), f.w.norm_query.data() + s * E, E, f.cfg.rms_eps);
            double dot = 0;
            for (int i = 0; i < E; ++i) dot += kn[i] * qn[i];
            dot /= std::sqrt(static_cast<double>(E));
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            const double gate = sig((dot > 0 ? 1.0 : dot < 0 ? -1.0 : 0.0) * mag);
            std::vector<double> g(E);
            for (int i = 0; i < E; ++i) g[i] = val[i] * gate;
            std::vector<double> nn = naive_rms(g.data(), f.w.norm_conv.data() + s * E, E, f.cfg.rms_eps);
            for (int i = 0; i < E; ++i) { Gt[t][s * E + i] = g[i]; N[t][s * E + i] = nn[i]; }
        }
    }
    std::vector<double> want(static_cast<std::size_t>(T) * hd);
    for (int t = 0; t < T; ++t)
        for (int ch = 0; ch < hd; ++ch) {
            double cv = 0;
            for (int k = 0; k < K; ++k) {
                const int tt = t - (K - 1 - k) * D;  // dilated causal taps: t-9, t-6, t-3, t
                if (tt >= 0) cv += f.w.conv1d[static_cast<std::size_t>(ch) * K + k] * N[tt][ch];
            }
            want[static_cast<std::size_t>(t) * hd + ch] = H0[static_cast<std::size_t>(t) * hd + ch] + Gt[t][ch] + slu(cv);
        }
    CHECK(max_abs_diff(H, want) < 2e-4 * std::max(1.0, max_abs(want)));
    // split 5 + 1 + 8 and one at a time: bit-identical
    PleState s2;
    s2.reset(f.cfg);
    std::vector<float> H2 = H0;
    ple_forward(c, f.w, s2, Ein.data(), H2.data(), 5);
    ple_forward(c, f.w, s2, Ein.data() + 5 * E, H2.data() + 5 * hd, 1);
    ple_forward(c, f.w, s2, Ein.data() + 6 * E, H2.data() + 6 * hd, 8);
    CHECK(bit_equal(H, H2));
    PleState s3;
    s3.reset(f.cfg);
    std::vector<float> H3 = H0;
    for (int t = 0; t < T; ++t) ple_forward(c, f.w, s3, Ein.data() + t * E, H3.data() + t * hd, 1);
    CHECK(bit_equal(H, H3));
    // an uninitialised state is refused
    PleState bad;
    bool threw = false;
    try { ple_forward(c, f.w, bad, Ein.data(), H3.data(), 1); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}
