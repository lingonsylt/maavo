#include <string>
#include "models/qwen4/ref/layers.h"

#include "core/image_ids.h"
#include "models/qwen4/ref/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace maavo::cpu::ref {

namespace {
inline float maybe_f16(const Ctx& c, float x) { return c.kv_f16 ? round_f16(x) : x; }

std::int64_t grain_for(const Ctx& c, std::int64_t n) {
    return std::max<std::int64_t>(1, n / (static_cast<std::int64_t>(c.pool.size()) * 4));
}
} // namespace

// ================================================================ hyper-connections

void hc_mix(Ctx& c, const HcWeights& w, const float* H, int T, float* a, float* inj, int il, int pos0, const char* tag) {
    auto tap = [&](const char* base, int width, const float* data) {
        if (tag && c.hooks && c.hooks->tensor) c.hooks->tensor((std::string(base) + "_" + tag).c_str(), il, pos0, T, width, data);
    };
    const ModelConfig& cfg = c.cfg;
    const int E = static_cast<int>(cfg.n_embd);
    const int hc = static_cast<int>(cfg.hc);
    const int hd = E * hc;
    const int lr = static_cast<int>(cfg.hc_lr);
    const int nz = static_cast<int>(w.down.n_out);
    const bool has_inject = nz == lr + hc;
    if (!(nz == lr || has_inject)) throw std::runtime_error("hc_mix: down projection has an unexpected row count");
    if (inj && !has_inject) throw std::runtime_error("hc_mix: inject requested but the weight has no inject rows");
    if (w.norm.size() != static_cast<std::size_t>(hd)) throw std::runtime_error("hc_mix: norm size mismatch");

    std::vector<float> xn(static_cast<std::size_t>(T) * hd);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t)
            for (int s = 0; s < hc; ++s)
                rmsnorm(H + t * hd + s * E, w.norm.data() + s * E, xn.data() + t * hd + s * E, E, cfg.rms_eps);
    });
    tap("hc_norm", hd, xn.data());
    std::vector<float> z(static_cast<std::size_t>(T) * nz);
    matmul(c.pool, w.down, xn.data(), hd, nullptr, T, z.data(), nz);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> lo(static_cast<std::size_t>(T) * lr);
    for (int t = 0; t < T; ++t) {
        const float* zt = z.data() + static_cast<std::size_t>(t) * nz;
        for (int i = 0; i < nz; ++i) {
            const float v = zt[i] * inv_hc;  // scaled before the split
            if (i < lr) lo[static_cast<std::size_t>(t) * lr + i] = silu(v);
            else if (inj) inj[static_cast<std::size_t>(t) * hc + (i - lr)] = v;
        }
    }
    std::vector<float> gate(static_cast<std::size_t>(T) * hd);
    matmul(c.pool, w.up, lo.data(), lr, nullptr, T, gate.data(), hd);
    tap("hc_gate", hd, gate.data());
    if (inj) tap("hc_inject", hc, inj);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            const float* x = xn.data() + t * hd;
            const float* g = gate.data() + t * hd;
            float* o = a + t * E;
            for (int i = 0; i < E; ++i) {
                float sum = 0.0f;
                for (int s = 0; s < hc; ++s) sum += x[s * E + i] * sigmoid(g[s * E + i]);
                o[i] = inv_hc * sum;
            }
        }
    });
}

void hc_combine(Ctx& c, float* H, const float* y, const float* inj, int T) {
    const int E = static_cast<int>(c.cfg.n_embd);
    const int hc = static_cast<int>(c.cfg.hc);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t)
            for (int s = 0; s < hc; ++s) {
                const float wgt = sigmoid(inj[t * hc + s]) * 2.0f;
                float* h = H + (t * hc + s) * E;
                const float* yt = y + t * E;
                for (int i = 0; i < E; ++i) h[i] = yt[i] * wgt + h[i];
            }
    });
}

// ================================================================ PLE

void ple_rows(const ModelConfig& cfg, std::int32_t tok, std::int32_t prev1, std::int32_t prev2,
              std::int64_t* rows) {
    const std::int64_t eos = cfg.ple_eos_token;
    const int n_gram = static_cast<int>(cfg.ple_ngram);
    const int per_gram = static_cast<int>(cfg.ple_heads_per_ngram);
    std::int64_t ctx[8];  // ngram <= 8 (checked by validate: 3)
    ctx[0] = engram_token(tok);
    bool cut = false;
    const std::int32_t prev[2] = {engram_token(prev1), engram_token(prev2)};
    for (int s = 1; s < n_gram; ++s) {
        const std::int64_t t = cut ? -1 : (s <= 2 ? prev[s - 1] : -1);
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= n_gram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<std::uint64_t>(ctx[j]) * cfg.ple_multipliers[j];
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h = base + g;
            rows[h] = static_cast<std::int32_t>(mixed % cfg.ple_head_vocab[h] + cfg.ple_head_offsets[h]);
        }
    }
}

void PleState::reset(const ModelConfig& cfg) {
    const std::size_t hist_len = static_cast<std::size_t>(cfg.ple_conv_kernel - 1) * cfg.ple_ngram;
    hist.assign(hist_len * cfg.hc_dim(), 0.0f);
}

void ple_forward(Ctx& c, const PleWeights& w, PleState& st, const float* E_in, float* H, int T) {
    const ModelConfig& cfg = c.cfg;
    const int E = static_cast<int>(cfg.n_embd);
    const int hc = static_cast<int>(cfg.hc);
    const int hd = E * hc;
    const int K = static_cast<int>(cfg.ple_conv_kernel);
    const int D = static_cast<int>(cfg.ple_ngram);  // dilation = n-gram size
    const int hist = (K - 1) * D;
    if (st.hist.size() != static_cast<std::size_t>(hist) * hd) throw std::runtime_error("ple_forward: state not initialised");

    std::vector<float> key(static_cast<std::size_t>(T) * hd), value(static_cast<std::size_t>(T) * E);
    matmul(c.pool, w.key, E_in, E, nullptr, T, key.data(), hd);
    matmul(c.pool, w.value, E_in, E, nullptr, T, value.data(), E);

    // padded conv input: history rows then the T new normalised rows
    std::vector<float> padded(static_cast<std::size_t>(hist + T) * hd);
    std::memcpy(padded.data(), st.hist.data(), sizeof(float) * static_cast<std::size_t>(hist) * hd);
    std::vector<float> G(static_cast<std::size_t>(T) * hd);
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> Kn(E), Qn(E);
        for (std::int64_t t = b; t < e; ++t) {
            for (int s = 0; s < hc; ++s) {
                rmsnorm(key.data() + t * hd + s * E, w.norm_key.data() + s * E, Kn.data(), E, cfg.rms_eps);
                rmsnorm(H + t * hd + s * E, w.norm_query.data() + s * E, Qn.data(), E, cfg.rms_eps);
                double sum = 0.0;
                for (int i = 0; i < E; ++i) {
                    const float p = Kn[i] * Qn[i];
                    sum += static_cast<double>(p);
                }
                const float sc = static_cast<float>(sum) * inv_sqrt_e;
                const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
                const float gate = sigmoid(sgn(sc) * mag);
                float* g = G.data() + t * hd + s * E;
                const float* v = value.data() + t * E;
                for (int i = 0; i < E; ++i) g[i] = v[i] * gate;
                rmsnorm(g, w.norm_conv.data() + s * E, padded.data() + (hist + t) * hd + s * E, E, cfg.rms_eps);
            }
        }
    });
    // depthwise dilated causal conv: C[t][c] = sum_k w[c][k] * padded[t + k*D][c]
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* h = H + t * hd;
            const float* g = G.data() + t * hd;
            for (int ch = 0; ch < hd; ++ch) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += w.conv1d[static_cast<std::size_t>(ch) * K + k] *
                                                   padded[static_cast<std::size_t>(t + k * D) * hd + ch];
                h[ch] = h[ch] + (g[ch] + silu(sum));
            }
        }
    });
    std::memcpy(st.hist.data(), padded.data() + static_cast<std::size_t>(T) * hd,
                sizeof(float) * static_cast<std::size_t>(hist) * hd);
}

// ================================================================ Gated DeltaNet

void GdnState::reset(const ModelConfig& cfg) {
    S.assign(static_cast<std::size_t>(cfg.ssm_dt_rank) * cfg.ssm_d_state * cfg.ssm_d_state, 0.0f);
    conv.assign(static_cast<std::size_t>(cfg.gdn_conv_dim()) * (cfg.ssm_conv_kernel - 1), 0.0f);
}

void gdn_head_step(float* M, const float* q, const float* k, const float* v, float g, float beta,
                   float* out, int D) {
    const float decay = std::exp(g);
    for (int i = 0; i < D * D; ++i) M[i] *= decay;
    std::vector<float> delta(D);
    for (int cc = 0; cc < D; ++cc) {
        const float sum = dot_f32(M + cc * D, k, D);
        delta[cc] = (v[cc] - sum) * beta;
    }
    for (int cc = 0; cc < D; ++cc) {
        float* row = M + cc * D;
        const float d = delta[cc];
        for (int i = 0; i < D; ++i) row[i] += k[i] * d;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int cc = 0; cc < D; ++cc) out[cc] = dot_f32(M + cc * D, q, D) * scale;
}

void gdn_forward(Ctx& c, const GdnWeights& w, GdnState& st, const float* a, int T, float* y, int il, int pos0) {
    auto tap = [&](const char* name, int width, const float* data) {
        if (c.hooks && c.hooks->tensor) c.hooks->tensor(name, il, pos0, T, width, data);
    };
    const ModelConfig& cfg = c.cfg;
    const int D = static_cast<int>(cfg.ssm_d_state);
    const int NQK = static_cast<int>(cfg.ssm_n_group);
    const int NV = static_cast<int>(cfg.ssm_dt_rank);
    const int CD = static_cast<int>(cfg.gdn_conv_dim());
    const int INNER = static_cast<int>(cfg.ssm_d_inner);
    const int KS = static_cast<int>(cfg.ssm_conv_kernel);
    const int E = static_cast<int>(cfg.n_embd);
    const int KD = NQK * D;
    const std::size_t LD = static_cast<std::size_t>(CD + INNER);

    std::vector<float> qkvz(static_cast<std::size_t>(T) * LD);
    matmul(c.pool, w.qkvz, a, E, nullptr, T, qkvz.data(), static_cast<std::int64_t>(LD));
    std::vector<float> ba(static_cast<std::size_t>(T) * 2 * NV);
    matmul(c.pool, w.beta_alpha, a, E, nullptr, T, ba.data(), 2 * NV);

    tap("linear_attn_qkvz", static_cast<int>(LD), qkvz.data());
    // beta = sigmoid(ba[0:NV]); g = softplus(alpha + dt) * A
    std::vector<float> beta(static_cast<std::size_t>(T) * NV), gt(static_cast<std::size_t>(T) * NV);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < NV; ++j) {
            beta[static_cast<std::size_t>(t) * NV + j] = sigmoid(ba[static_cast<std::size_t>(t) * 2 * NV + j]);
            const float alpha = ba[static_cast<std::size_t>(t) * 2 * NV + NV + j];
            gt[static_cast<std::size_t>(t) * NV + j] = softplus(alpha + w.dt[j]) * w.a[j];
        }

    tap("beta_sigmoid", NV, beta.data());
    tap("gate", NV, gt.data());
    // causal depthwise conv over the CD qkv channels, then silu
    std::vector<float> u(static_cast<std::size_t>(T) * CD);
    c.pool.parallel_for(CD, std::max<std::int64_t>(16, CD / (c.pool.size() * 4)), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t ch = b; ch < e; ++ch) {
            const float* wc = w.conv1d.data() + static_cast<std::size_t>(ch) * KS;
            const float* sc = st.conv.data() + static_cast<std::size_t>(ch) * (KS - 1);
            auto sample = [&](int tt) -> float {  // tt in [-(KS-1), T)
                return tt < 0 ? sc[KS - 1 + tt] : qkvz[static_cast<std::size_t>(tt) * LD + ch];
            };
            for (int t = 0; t < T; ++t) {
                float sum = 0.0f;
                for (int k = 0; k < KS; ++k) sum += wc[k] * sample(t + k - (KS - 1));
                u[static_cast<std::size_t>(t) * CD + ch] = silu(sum);
            }
        }
    });
    tap("conv_output_silu", CD, u.data());
    // update conv state: last KS-1 inputs
    {
        std::vector<float> ns(st.conv.size());
        for (int ch = 0; ch < CD; ++ch) {
            const float* sc = st.conv.data() + static_cast<std::size_t>(ch) * (KS - 1);
            for (int j = 0; j < KS - 1; ++j) {
                const int tt = T - (KS - 1) + j;
                ns[static_cast<std::size_t>(ch) * (KS - 1) + j] =
                    tt < 0 ? sc[KS - 1 + tt] : qkvz[static_cast<std::size_t>(tt) * LD + ch];
            }
        }
        st.conv.swap(ns);
    }
    // L2 norm of q and k per head: rms_norm(x, eps/D) * (1/sqrt(D))  (models.h build_gdn_l2_norm)
    {
        const float eps = cfg.rms_eps / static_cast<float>(D);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        c.pool.parallel_for(static_cast<std::int64_t>(T) * 2 * NQK, 8, [&](std::int64_t b, std::int64_t e, int) {
            for (std::int64_t i = b; i < e; ++i) {
                const std::int64_t t = i / (2 * NQK);
                const int h = static_cast<int>(i % (2 * NQK));  // 0..NQK-1: q heads, NQK..: k heads
                float* x = u.data() + t * CD + h * D;
                rmsnorm(x, nullptr, x, D, eps);
                for (int d = 0; d < D; ++d) x[d] *= sc;
            }
        });
    }
    // recurrence, per V head (tiled: QK head = j mod NQK)
    std::vector<float> o(static_cast<std::size_t>(T) * INNER);
    c.pool.parallel_for(NV, 1, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t j = b; j < e; ++j) {
            float* M = st.S.data() + static_cast<std::size_t>(j) * D * D;
            const int kh = static_cast<int>(j % NQK);
            for (int t = 0; t < T; ++t) {
                const float* q = u.data() + static_cast<std::size_t>(t) * CD + kh * D;
                const float* k = u.data() + static_cast<std::size_t>(t) * CD + KD + kh * D;
                const float* v = u.data() + static_cast<std::size_t>(t) * CD + 2 * KD + j * D;
                gdn_head_step(M, q, k, v, gt[static_cast<std::size_t>(t) * NV + j],
                              beta[static_cast<std::size_t>(t) * NV + j],
                              o.data() + static_cast<std::size_t>(t) * INNER + j * D, D);
            }
        }
    });
    // gated norm: rmsnorm(o_j) * ssm_norm * sigmoid(z_j)
    c.pool.parallel_for(static_cast<std::int64_t>(T) * NV, 8, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t i = b; i < e; ++i) {
            const std::int64_t t = i / NV;
            const int j = static_cast<int>(i % NV);
            float* x = o.data() + t * INNER + j * D;
            const float* z = qkvz.data() + static_cast<std::size_t>(t) * LD + CD + j * D;
            rmsnorm(x, w.norm.data(), x, D, cfg.rms_eps);
            for (int d = 0; d < D; ++d) x[d] = x[d] * sigmoid(z[d]);
        }
    });
    tap("final_output", INNER, o.data());
    matmul(c.pool, w.out, o.data(), INNER, nullptr, T, y, E);
}

// ================================================================ QSA

void qsa_select_cells(const float* scores, int rank, int kpool, int top_blocks,
                      std::vector<int>& cells, std::vector<int>* picked) {
    cells.clear();
    const int nv = (rank + 1) / kpool;
    std::vector<int> idx(static_cast<std::size_t>(nv));
    std::iota(idx.begin(), idx.end(), 0);
    int n_pick = std::min(nv, top_blocks);
    if (n_pick < nv) {
        auto better = [&](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); };
        std::nth_element(idx.begin(), idx.begin() + n_pick, idx.end(), better);
        idx.resize(static_cast<std::size_t>(n_pick));
    }
    std::sort(idx.begin(), idx.end());
    for (int b : idx)
        for (int m = 0; m < kpool; ++m) cells.push_back(b * kpool + m);
    for (int r = kpool * nv; r <= rank; ++r) cells.push_back(r);
    if (picked) *picked = idx;
}

void qsa_forward(Ctx& c, const QsaWeights& w, QsaState& st, int il, const float* a, int pos0, int T, float* y, const RopePos* rope) {
    const ModelConfig& cfg = c.cfg;
    const int E = static_cast<int>(cfg.n_embd);
    const int NH = static_cast<int>(cfg.n_head);
    const int NKV = static_cast<int>(cfg.n_head_kv);
    const int HD = static_cast<int>(cfg.head_dim);
    const int NROT = static_cast<int>(cfg.n_rot);
    const int KVT = NKV * HD;
    const int QT = NH * HD;
    const int IH = static_cast<int>(cfg.idx_n_head);
    const int ID = static_cast<int>(cfg.idx_head_dim);
    const int KP = cfg.kpool(static_cast<std::uint32_t>(il));
    if (KP <= 0) throw std::runtime_error("qsa_forward: layer is not a QSA layer");
    const int TOPB = static_cast<int>(cfg.idx_top_k) / KP;
    if (pos0 != st.n) throw std::runtime_error("qsa_forward: positions must continue the sequence (pos0 != cached tokens)");
    const int n_total = pos0 + T;
    st.K.resize(static_cast<std::size_t>(n_total) * KVT);
    st.V.resize(static_cast<std::size_t>(n_total) * KVT);
    st.idx_raw.resize(static_cast<std::size_t>(n_total) * ID);
    st.pooled.resize(static_cast<std::size_t>(n_total / KP) * ID);
    st.rope.resize(static_cast<std::size_t>(n_total));
    for (int t = 0; t < T; ++t) st.rope[static_cast<std::size_t>(pos0 + t)] = rope ? rope[t] : RopePos{pos0 + t, pos0 + t, pos0 + t};

    std::vector<float> Qf(static_cast<std::size_t>(T) * 2 * QT), Kp(static_cast<std::size_t>(T) * KVT),
        Vp(static_cast<std::size_t>(T) * KVT), Ik(static_cast<std::size_t>(T) * ID),
        Iq(static_cast<std::size_t>(T) * IH * ID);
    matmul(c.pool, w.q, a, E, nullptr, T, Qf.data(), 2 * QT);
    matmul(c.pool, w.k, a, E, nullptr, T, Kp.data(), KVT);
    matmul(c.pool, w.v, a, E, nullptr, T, Vp.data(), KVT);
    matmul(c.pool, w.idx_k, a, E, nullptr, T, Ik.data(), ID);
    matmul(c.pool, w.idx_q, a, E, nullptr, T, Iq.data(), IH * ID);

    std::vector<float> Qn(static_cast<std::size_t>(T) * QT), Gt(static_cast<std::size_t>(T) * QT),
        IQn(static_cast<std::size_t>(T) * IH * ID);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            const int pos = pos0 + static_cast<int>(t);
            const RopePos& rp = st.rope[static_cast<std::size_t>(pos)];
            for (int h = 0; h < NH; ++h) {
                const float* src = Qf.data() + t * 2 * QT + h * 2 * HD;
                float* qd = Qn.data() + t * QT + h * HD;
                rmsnorm(src, w.q_norm.data(), qd, HD, cfg.rms_eps);
                rope_mrope(qd, NROT, rp, cfg.rope_freq_base);
                std::memcpy(Gt.data() + t * QT + h * HD, src + HD, sizeof(float) * HD);
            }
            for (int g = 0; g < NKV; ++g) {
                float* kd = st.K.data() + static_cast<std::size_t>(pos) * KVT + g * HD;
                rmsnorm(Kp.data() + t * KVT + g * HD, w.k_norm.data(), kd, HD, cfg.rms_eps);
                rope_mrope(kd, NROT, rp, cfg.rope_freq_base);
                float* vd = st.V.data() + static_cast<std::size_t>(pos) * KVT + g * HD;
                for (int d = 0; d < HD; ++d) {
                    kd[d] = maybe_f16(c, kd[d]);
                    vd[d] = maybe_f16(c, Vp[t * KVT + g * HD + d]);
                }
            }
            float* rk = st.idx_raw.data() + static_cast<std::size_t>(pos) * ID;
            for (int d = 0; d < ID; ++d) rk[d] = maybe_f16(c, Ik[t * ID + d]);
            for (int h = 0; h < IH; ++h) {
                float* qd = IQn.data() + (t * IH + h) * ID;
                rmsnorm(Iq.data() + (t * IH + h) * ID, w.idx_q_norm.data(), qd, ID, cfg.rms_eps);
                rope_mrope(qd, NROT, rp, cfg.rope_freq_base);
            }
        }
    });
    st.n = n_total;
    // pooled keys of the blocks this call completes: block b is complete when rank 4b+3 is cached
    {
        const int b0 = pos0 / KP;            // first block whose last member is >= pos0 ... see below
        const int b1 = n_total / KP;         // blocks 0..b1-1 are complete
        // only blocks whose last member (b*KP + KP-1) lies in [pos0, n_total) are new
        for (int b = b0; b < b1; ++b) {
            if (b * KP + KP - 1 < pos0) continue;
            float m[512];  // idx_dim <= 512 checked below
            if (ID > 512) throw std::runtime_error("qsa_forward: idx head dim too large");
            const float* r0 = st.idx_raw.data() + static_cast<std::size_t>(b * KP) * ID;
            for (int d = 0; d < ID; ++d) {
                float s = r0[d];
                for (int mbr = 1; mbr < KP; ++mbr) s = s + r0[static_cast<std::size_t>(mbr) * ID + d];
                m[d] = s * (1.0f / static_cast<float>(KP));
            }
            float* kp = st.pooled.data() + static_cast<std::size_t>(b) * ID;
            rmsnorm(m, w.idx_k_norm.data(), kp, ID, cfg.rms_eps);
            rope_mrope(kp, NROT, st.rope[static_cast<std::size_t>(b * KP)], cfg.rope_freq_base);  // position of the block's first member
            for (int d = 0; d < ID; ++d) kp[d] = maybe_f16(c, kp[d]);
        }
    }
    // selection per token
    std::vector<std::vector<int>> cells(static_cast<std::size_t>(T));
    const float idx_w = 1.0f / std::sqrt(static_cast<float>(ID));
    c.pool.parallel_for(T, 1, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> scores;
        for (std::int64_t t = b; t < e; ++t) {
            const int rank = pos0 + static_cast<int>(t);
            const int nv = (rank + 1) / KP;
            scores.assign(static_cast<std::size_t>(std::max(nv, 1)), 0.0f);
            for (int blk = 0; blk < nv; ++blk) {
                const float* kp = st.pooled.data() + static_cast<std::size_t>(blk) * ID;
                float score = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    const float qk = dot_f32(IQn.data() + (t * IH + h) * ID, kp, ID);
                    score += std::max(qk, 0.0f) * idx_w;
                }
                scores[blk] = score;
            }
            qsa_select_cells(scores.data(), rank, KP, TOPB, cells[t]);
        }
    });
    // attention per (token, head)
    std::vector<float> O(static_cast<std::size_t>(T) * QT);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int group = NH / NKV;
    c.pool.parallel_for(static_cast<std::int64_t>(T) * NH, 1, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> s;
        for (std::int64_t i = b; i < e; ++i) {
            const std::int64_t t = i / NH;
            const int h = static_cast<int>(i % NH);
            const int g = h / group;
            const std::vector<int>& cl = cells[t];
            const float* q = Qn.data() + t * QT + h * HD;
            s.resize(cl.size());
            float mx = -INFINITY;
            for (std::size_t n = 0; n < cl.size(); ++n) {
                const float* k = st.K.data() + static_cast<std::size_t>(cl[n]) * KVT + g * HD;
                s[n] = dot_f32(q, k, HD) * kq_scale;
                mx = std::max(mx, s[n]);
            }
            float sum = 0.0f;
            for (std::size_t n = 0; n < cl.size(); ++n) {
                s[n] = std::exp(s[n] - mx);
                sum += s[n];
            }
            float* o = O.data() + t * QT + h * HD;
            for (int d = 0; d < HD; ++d) o[d] = 0.0f;
            for (std::size_t n = 0; n < cl.size(); ++n) {
                const float* v = st.V.data() + static_cast<std::size_t>(cl[n]) * KVT + g * HD;
                const float p = s[n];
                for (int d = 0; d < HD; ++d) o[d] += p * v[d];
            }
            const float inv = 1.0f / sum;
            const float* gate = Gt.data() + t * QT + h * HD;
            for (int d = 0; d < HD; ++d) o[d] = (o[d] * inv) * sigmoid(gate[d]);
        }
    });
    matmul(c.pool, w.o, O.data(), QT, nullptr, T, y, E);
}

// ================================================================ MoE

void moe_route(const float* logits, int n_expert, int k, std::int32_t* ids, float* weights) {
    std::vector<float> p(logits, logits + n_expert);
    softmax_inplace(p.data(), n_expert);
    std::vector<std::int32_t> idx(static_cast<std::size_t>(n_expert));
    std::iota(idx.begin(), idx.end(), 0);
    auto better = [&](std::int32_t a, std::int32_t b) { return p[a] > p[b] || (p[a] == p[b] && a < b); };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    double dsum = 0.0;  // ggml_sum_rows accumulates in double
    for (int i = 0; i < k; ++i) {
        ids[i] = idx[i];
        weights[i] = p[idx[i]];
        dsum += static_cast<double>(weights[i]);
    }
    const float sum = std::max(static_cast<float>(dsum), 6.103515625e-5f);
    for (int i = 0; i < k; ++i) weights[i] = weights[i] / sum;
}

void moe_forward(Ctx& c, const MoeWeights& w, int il, int pos0, const float* a, int T, float* y) {
    const ModelConfig& cfg = c.cfg;
    const int E = static_cast<int>(cfg.n_embd);
    const int NE = static_cast<int>(cfg.n_expert);
    const int K = static_cast<int>(cfg.n_expert_used);
    const int FF = static_cast<int>(cfg.n_ff_exp);
    const int FS = static_cast<int>(cfg.n_ff_shexp);

    std::vector<float> logits(static_cast<std::size_t>(T) * NE);
    matmul(c.pool, w.router, a, E, nullptr, T, logits.data(), NE);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(T) * K);
    std::vector<float> wts(static_cast<std::size_t>(T) * K);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t)
            moe_route(logits.data() + t * NE, NE, K, ids.data() + t * K, wts.data() + t * K);
    });
    if (c.hooks && c.hooks->tensor) c.hooks->tensor("ffn_moe_logits", il, pos0, T, NE, logits.data());
    if (c.hooks && c.hooks->routing) {
        RoutingTap tap;
        tap.il = il; tap.pos0 = pos0; tap.n = T; tap.n_expert = NE; tap.k = K;
        tap.logits = logits.data(); tap.ids = ids.data(); tap.weights = wts.data();
        c.hooks->routing(tap);
    }
    // group (token, slot) pairs by expert
    std::vector<std::vector<std::pair<int, int>>> by_expert(static_cast<std::size_t>(NE));
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < K; ++s) by_expert[ids[static_cast<std::size_t>(t) * K + s]].emplace_back(t, s);
    std::vector<float> ybuf(static_cast<std::size_t>(T) * K * E);
    std::vector<float> g, u, h, d;
    std::vector<std::int32_t> tok;
    for (int ex = 0; ex < NE; ++ex) {
        const auto& lst = by_expert[ex];
        if (lst.empty()) continue;
        const int n = static_cast<int>(lst.size());
        tok.resize(n);
        for (int i = 0; i < n; ++i) tok[i] = lst[i].first;
        g.resize(static_cast<std::size_t>(n) * FF);
        u.resize(static_cast<std::size_t>(n) * FF);
        h.resize(static_cast<std::size_t>(n) * FF);
        d.resize(static_cast<std::size_t>(n) * E);
        matmul(c.pool, w.gate_exps.plane(ex), a, E, tok.data(), n, g.data(), FF);
        matmul(c.pool, w.up_exps.plane(ex), a, E, tok.data(), n, u.data(), FF);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = silu(g[i]) * u[i];
        matmul(c.pool, w.down_exps.plane(ex), h.data(), FF, nullptr, n, d.data(), E);
        for (int i = 0; i < n; ++i)
            std::memcpy(ybuf.data() + (static_cast<std::size_t>(lst[i].first) * K + lst[i].second) * E,
                        d.data() + static_cast<std::size_t>(i) * E, sizeof(float) * E);
    }
    // shared expert
    std::vector<float> sg(static_cast<std::size_t>(T) * FS), su(static_cast<std::size_t>(T) * FS), sh(static_cast<std::size_t>(T) * E);
    matmul(c.pool, w.sh_gate, a, E, nullptr, T, sg.data(), FS);
    matmul(c.pool, w.sh_up, a, E, nullptr, T, su.data(), FS);
    for (std::size_t i = 0; i < sg.size(); ++i) sg[i] = silu(sg[i]) * su[i];
    matmul(c.pool, w.sh_down, sg.data(), FS, nullptr, T, sh.data(), E);
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* o = y + t * E;
            const float* y0 = ybuf.data() + (t * K + 0) * E;
            for (int i = 0; i < E; ++i) o[i] = y0[i] * wts[t * K + 0];
            for (int s = 1; s < K; ++s) {
                const float* ys = ybuf.data() + (t * K + s) * E;
                const float ws = wts[t * K + s];
                for (int i = 0; i < E; ++i) o[i] = o[i] + ys[i] * ws;
            }
        }
    });
    if (c.hooks && c.hooks->tensor) c.hooks->tensor("ffn_moe_out", il, pos0, T, E, y);  // routed experts only
    c.pool.parallel_for(T, grain_for(c, T), [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* o = y + t * E;
            const float gate = sigmoid(dot_f32(w.shexp_gate.data(), a + t * E, E));
            const float* st_ = sh.data() + t * E;
            for (int i = 0; i < E; ++i) o[i] = o[i] + st_[i] * gate;
        }
    });
}

} // namespace maavo::cpu::ref
