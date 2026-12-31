#include "dflash_study.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

using maavo::cpu::ref::DflashDrafter;
using maavo::cpu::ref::DflashDraft;
using maavo::cpu::ref::Hooks;
using maavo::cpu::ref::RefModel;

namespace maavo::study {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class T>
bool read_vec(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0 || sz % static_cast<std::streamsize>(sizeof(T))) return false;
    v.resize(static_cast<std::size_t>(sz) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return static_cast<bool>(f);
}
template <class T>
bool write_vec(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return static_cast<bool>(f);
}

int argmax_row(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}

struct Seq {
    std::vector<std::int32_t> ids, amax;
    int n_prompt = 0;
    int n_eval = 0;  // positions with a computed trunk argmax form the evaluated prefix: 0 .. n_eval-1
};

// Feature capture variants: 0 = the attention input of the target layer, after its hyper-connection mix and norm: what the drafter was trained on.
// 1 = mean over the hc streams before the mix (llama.cpp's hc_stream_mean; wrong for this drafter, used by M8.1), 2 = stream 0, 3 = stream hc-1.
constexpr int kVariants = 4;

// Teacher-forced trunk pass over ids[0..n) with the target layer inputs captured. out[v] is [n][NT*E].
void capture_features(RefModel& model, const std::vector<int>& target_layers, const std::vector<std::int32_t>& ids, int n, int batch,
                      int n_variants, std::vector<float> out[kVariants]) {
    const auto& cfg = model.config();
    const int E = static_cast<int>(cfg.n_embd), hc = static_cast<int>(cfg.hc), hd = E * hc;
    const int NT = static_cast<int>(target_layers.size());
    for (int v = 0; v < n_variants; ++v) out[v].assign(static_cast<std::size_t>(n) * NT * E, 0.0f);
    long n_mixed = 0;
    Hooks h;
    h.tensor = [&](const char* name, int il, int pos0, int cnt, int width, const float* data) {
        if (std::strcmp(name, "hc_mixed_attn") == 0) {
            for (int k = 0; k < NT; ++k) {
                if (target_layers[static_cast<std::size_t>(k)] != il) continue;
                if (width != E) throw std::runtime_error("capture: unexpected hc_mixed_attn width");
                for (int t = 0; t < cnt; ++t)
                    std::memcpy(out[0].data() + (static_cast<std::size_t>(pos0 + t) * NT + k) * E, data + static_cast<std::size_t>(t) * E, sizeof(float) * E);
                ++n_mixed;
            }
            return;
        }
        if (std::strcmp(name, "l_last") != 0 || n_variants == 1) return;
        for (int k = 0; k < NT; ++k) {
            if (target_layers[static_cast<std::size_t>(k)] != il + 1) continue;  // layer input il+1 = output of layer il
            if (width != hd) throw std::runtime_error("capture: unexpected l_last width");
            for (int t = 0; t < cnt; ++t) {
                const float* row = data + static_cast<std::size_t>(t) * hd;
                for (int v = 1; v < n_variants; ++v) {
                    float* dst = out[v].data() + (static_cast<std::size_t>(pos0 + t) * NT + k) * E;
                    if (v == 1) {
                        for (int i = 0; i < E; ++i) {
                            float s = 0;
                            for (int st = 0; st < hc; ++st) s += row[static_cast<std::size_t>(st) * E + i];
                            dst[i] = s * (1.0f / static_cast<float>(hc));  // ggml_scale(acc, 1/hc) after the adds
                        }
                    } else {
                        const int st = v == 2 ? 0 : hc - 1;
                        std::memcpy(dst, row + static_cast<std::size_t>(st) * E, sizeof(float) * E);
                    }
                }
            }
        }
    };
    model.reset();
    model.set_hooks(h);
    const double t0 = now_s();
    for (int s = 0; s < n; s += batch) {
        const int m = std::min(batch, n - s);
        std::vector<std::int32_t> pos(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) pos[static_cast<std::size_t>(i)] = s + i;
        model.eval(ids.data() + s, pos.data(), m, nullptr, nullptr, nullptr);
        std::fprintf(stderr, "\r  trunk features %d/%d (%.1f s)", s + m, n, now_s() - t0);
    }
    std::fprintf(stderr, "\n");
    model.set_hooks(Hooks{});
    if (n_mixed == 0) throw std::runtime_error("capture: the trunk reported no hc_mixed_attn tensor");
}

} // namespace

int run_dflash_study(RefModel& model, DflashDrafter& dr, const std::vector<std::int32_t>& tokens, const DflashStudyOptions& opt, mj::Value& report) {
    const auto& cfg = model.config();
    const auto& dc = dr.config();
    const int NV = static_cast<int>(cfg.n_vocab);
    const int E = dc.n_embd;
    const int NT = static_cast<int>(dc.target_layers.size());
    const int B = opt.block > 0 ? opt.block : dc.block_size;
    const int K = B - 1;
    if (K < 1) { std::fprintf(stderr, "block must be >= 2\n"); return 1; }
    if (opt.mode != "gen" && opt.mode != "tf") { std::fprintf(stderr, "--dflash-study mode must be gen or tf\n"); return 1; }
    if (B != dc.block_size)
        std::printf("NOTE: block %d differs from the trained block size %d (llama.cpp clamps drafts to block_size-1); results for N > %d are an extrapolation\n", B, dc.block_size, dc.block_size);

    // ------------------------------------------------------------------ the sequence and the trunk argmax
    Seq S;
    std::vector<std::int32_t> meta;
    const std::string cp = opt.cache_prefix;
    if (cp.empty()) { std::fprintf(stderr, "--study-cache PREFIX is required\n"); return 1; }
    if (!read_vec(cp + ".ids", S.ids) || !read_vec(cp + ".amax", S.amax) || !read_vec(cp + ".meta", meta) || meta.size() != 1) {
        S.ids.clear(); S.amax.clear(); meta.clear();
        if (!opt.import_prefix.empty()) {
            if (!read_vec(opt.import_prefix + ".ids", S.ids) || !read_vec(opt.import_prefix + ".amax", S.amax) ||
                !read_vec(opt.import_prefix + ".meta", meta) || meta.size() != 1 || S.amax.size() != S.ids.size()) {
                std::fprintf(stderr, "unavailable: cannot read the M5.1 cache %s.{ids,amax,meta}\n", opt.import_prefix.c_str());
                return 1;
            }
            std::printf("phase A: imported %zu tokens from the M5.1 cache %s\n", S.ids.size(), opt.import_prefix.c_str());
        } else {
            // generate: greedy from the prompt with the trunk (slow: about 0.7 s/token with 6 threads on IQ2_XXS)
            const double t0 = now_s();
            model.reset();
            S.ids = tokens;
            const int P = static_cast<int>(tokens.size());
            S.amax.assign(tokens.size(), -1);
            std::vector<float> logits;
            for (int s = 0; s < P; s += opt.batch) {
                const int n = std::min(opt.batch, P - s);
                std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
                std::vector<std::uint8_t> want(static_cast<std::size_t>(n), 0);
                for (int i = 0; i < n; ++i) { pos[static_cast<std::size_t>(i)] = s + i; want[static_cast<std::size_t>(i)] = (opt.mode == "tf" || s + i == P - 1) ? 1 : 0; }
                model.eval(S.ids.data() + s, pos.data(), n, want.data(), &logits, nullptr);
                int row = 0;
                for (int i = 0; i < n; ++i)
                    if (want[static_cast<std::size_t>(i)]) S.amax[static_cast<std::size_t>(s + i)] = argmax_row(logits.data() + static_cast<std::size_t>(row++) * NV, NV);
            }
            if (opt.mode == "gen") {
                for (int i = 0; i < opt.n_gen; ++i) {
                    const int q = static_cast<int>(S.ids.size()) - 1;
                    const std::int32_t nxt = S.amax[static_cast<std::size_t>(q)];
                    S.ids.push_back(nxt);
                    S.amax.push_back(-1);
                    if (std::find(opt.eog.begin(), opt.eog.end(), nxt) != opt.eog.end()) break;
                    const std::int32_t pos = q + 1;
                    const std::uint8_t want = 1;
                    model.eval(&nxt, &pos, 1, &want, &logits, nullptr);
                    S.amax[static_cast<std::size_t>(pos)] = argmax_row(logits.data(), NV);
                    if ((i + 1) % 25 == 0) std::fprintf(stderr, "\r  trunk generated %d/%d (%.1f s)", i + 1, opt.n_gen, now_s() - t0);
                }
                std::fprintf(stderr, "\n");
            }
            meta = {P};
            std::printf("phase A: generated %zu tokens (%d prompt) in %.1f s\n", S.ids.size(), P, now_s() - t0);
        }
        if (!write_vec(cp + ".ids", S.ids) || !write_vec(cp + ".amax", S.amax) || !write_vec(cp + ".meta", meta)) {
            std::fprintf(stderr, "cannot write the cache %s.*\n", cp.c_str());
            return 1;
        }
    } else {
        std::printf("phase A: loaded %zu tokens from the cache %s\n", S.ids.size(), cp.c_str());
    }
    S.n_prompt = meta[0];
    const int N = static_cast<int>(S.ids.size());
    if (static_cast<int>(S.amax.size()) != N) { std::fprintf(stderr, "cache ids/amax size mismatch\n"); return 1; }
    for (int q = N - 1; q >= 0; --q)
        if (S.amax[static_cast<std::size_t>(q)] >= 0) { S.n_eval = q + 1; break; }
    const int NE = S.n_eval;
    const int P = S.n_prompt;
    const int p_first = opt.mode == "gen" ? P : std::max(opt.skip_first, 1);
    int p_last = std::min(N - 1 - K, NE);
    while (p_last >= p_first && S.amax[static_cast<std::size_t>(p_last + K - 1)] < 0) --p_last;
    if (p_last < p_first) { std::fprintf(stderr, "no scorable positions (tokens %d, evaluated %d, K %d)\n", N, NE, K); return 1; }

    // ------------------------------------------------------------------ ablation of the feature convention
    if (opt.ablate_features) {
        std::vector<float> feat[kVariants];
        capture_features(model, dc.target_layers, S.ids, NE, opt.batch, kVariants, feat);
        const int n_ab = std::min(opt.ablate_positions, p_last - p_first + 1);
        struct Var { const char* name; int src; int shift; bool zero; };
        const Var vars[] = {
            {"correct: attention input after the hc mix and norm", 0, 0, false},
            {"mean over the 4 hc streams of the layer inputs (llama.cpp hc_stream_mean, M8.1)", 1, 0, false},
            {"stream 0 only", 2, 0, false},
            {"stream 3 only", 3, 0, false},
            {"features shifted by one position (position q gets q-1)", 0, 1, false},
            {"zero features (no target context)", 0, 0, true},
        };
        mj::Value arr = mj::Value::array();
        std::vector<float> hidden, logits, gate, f2;
        for (const Var& v : vars) {
            const double t0 = now_s();
            dr.reset();
            f2.assign(feat[v.src].begin(), feat[v.src].end());
            const std::size_t W = static_cast<std::size_t>(NT) * E;
            if (v.zero) std::fill(f2.begin(), f2.end(), 0.0f);
            if (v.shift) {
                for (int q = NE - 1; q >= 1; --q) std::memcpy(f2.data() + q * W, f2.data() + (q - 1) * W, W * sizeof(float));
                std::fill(f2.begin(), f2.begin() + W, 0.0f);
            }
            dr.inject(f2.data(), NE);
            long long sumL = 0, d1 = 0;
            std::vector<long long> hist(static_cast<std::size_t>(K) + 1, 0);
            for (int i = 0; i < n_ab; ++i) {
                const int p = p_first + i;
                dr.block_forward(S.ids[static_cast<std::size_t>(p)], p, B, hidden);
                dr.head_logits(hidden, B, logits);
                dr.gates(hidden, B, gate);
                const DflashDraft d = dr.walk(S.ids[static_cast<std::size_t>(p)], B, logits, gate, nullptr, NV);
                int L = 0;
                for (int j = 1; j <= K && d.tokens[static_cast<std::size_t>(j) - 1] == S.amax[static_cast<std::size_t>(p + j - 1)]; ++j) ++L;
                ++hist[static_cast<std::size_t>(L)];
                sumL += L;
                d1 += L >= 1;
            }
            std::printf("ablation %-84s d1 accepted %5.1f %%  mean accepted %.3f  E[acc+1|N=%d] %.3f  (%d positions, %.1f s)\n", v.name, 100.0 * d1 / n_ab,
                        static_cast<double>(sumL) / n_ab, B, 1.0 + static_cast<double>(sumL) / n_ab, n_ab, now_s() - t0);
            mj::Value e = mj::Value::object();
            e.set("variant", mj::Value::string(v.name));
            e.set("positions", mj::Value::integer(n_ab));
            mj::Value h = mj::Value::array();
            for (auto c : hist) h.push_back(mj::Value::integer(c));
            e.set("hist_accepted_leading", h);
            arr.push_back(e);
        }
        report.set("ablation", arr);
        return 0;
    }

    // ------------------------------------------------------------------ target features for every evaluated position
    std::vector<float> feat;
    {
        std::vector<float> tmp;
        if (!read_vec(cp + ".dffmix", tmp) || tmp.size() != static_cast<std::size_t>(NE) * NT * E) {
            std::vector<float> v[kVariants];
            capture_features(model, dc.target_layers, S.ids, NE, opt.batch, 1, v);
            feat = std::move(v[0]);
            if (!write_vec(cp + ".dffmix", feat)) { std::fprintf(stderr, "cannot write %s.dffmix\n", cp.c_str()); return 1; }
        } else {
            feat = std::move(tmp);
            std::printf("features: loaded %d positions from %s.dffmix\n", NE, cp.c_str());
        }
    }
    dr.reset();
    {
        const double t0 = now_s();
        const int step = 256;
        for (int s = 0; s < NE; s += step) dr.inject(feat.data() + static_cast<std::size_t>(s) * NT * E, std::min(step, NE - s));
        std::printf("context injected: %d positions in %.1f s (%.1f ms per position)\n", NE, now_s() - t0, (now_s() - t0) * 1000.0 / NE);
    }

    // ------------------------------------------------------------------ heads
    std::vector<std::int32_t> order;
    if (opt.rank_file.empty()) { order.resize(static_cast<std::size_t>(NV)); std::iota(order.begin(), order.end(), 0); }
    else if (!read_vec(opt.rank_file, order)) { std::fprintf(stderr, "cannot read --study-rank %s\n", opt.rank_file.c_str()); return 1; }
    if (static_cast<int>(order.size()) != NV) { std::fprintf(stderr, "rank file has %zu ids, expected %d\n", order.size(), NV); return 1; }
    {
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(NV), 0);
        for (auto t : order) {
            if (t < 0 || t >= NV || seen[static_cast<std::size_t>(t)]) { std::fprintf(stderr, "rank file is not a permutation of the vocabulary\n"); return 1; }
            seen[static_cast<std::size_t>(t)] = 1;
        }
    }
    std::vector<int> vs = opt.vsizes;
    std::sort(vs.begin(), vs.end());
    vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
    while (!vs.empty() && vs.back() >= NV) vs.pop_back();
    for (int v : vs) if (v < dc.sel_topk) { std::fprintf(stderr, "head size %d is below the selector top-k %d\n", v, dc.sel_topk); return 1; }
    vs.push_back(NV);
    const int nV = static_cast<int>(vs.size());

    int n_pos = 0;
    for (int p = p_first; p <= p_last; p += std::max(1, opt.stride)) ++n_pos;
    if (opt.max_positions > 0 && n_pos > opt.max_positions) n_pos = opt.max_positions;
    std::printf("phase B: %d scored positions (p = %d .. , stride %d), B = %d (K = %d drafts), heads:", n_pos, p_first, opt.stride, B, K);
    for (int v : vs) std::printf(" %d", v);
    std::printf("\n");

    std::vector<std::vector<long long>> hist(static_cast<std::size_t>(nV), std::vector<long long>(static_cast<std::size_t>(K) + 1, 0));
    std::vector<std::vector<long long>> hist_plain(hist);
    std::vector<std::vector<long long>> hist_corpus(hist);  // leading drafts equal to the corpus token (tf diagnostics)
    std::vector<long long> n_trunc(static_cast<std::size_t>(nV), 0);
    std::ofstream lat;
    std::vector<std::int32_t> lat_ids;
    std::vector<float> lat_scores;
    if (!opt.lattice_out.empty()) {
        lat.open(opt.lattice_out, std::ios::binary);
        if (!lat) { std::fprintf(stderr, "cannot write --study-lattice %s\n", opt.lattice_out.c_str()); return 1; }
    }
    std::ofstream tsv;
    if (!opt.tsv_out.empty()) {
        tsv.open(opt.tsv_out);
        tsv << "p\ttoken";
        for (int v : vs) tsv << "\tL_" << v;
        for (int v : vs) tsv << "\tLplain_" << v;
        tsv << "\tLcorp_full";
        for (int j = 1; j <= K; ++j) tsv << "\tconf" << j;
        tsv << "\n";
    }
    std::vector<float> hidden, logits, gate;
    double t_block = 0, t_head = 0, t_walk = 0;
    const double t_b0 = now_s();
    int done = 0;
    for (int p = p_first; p <= p_last && done < n_pos; p += std::max(1, opt.stride), ++done) {
        const std::int32_t anchor = S.ids[static_cast<std::size_t>(p)];
        double t = now_s();
        dr.block_forward(anchor, p, B, hidden);
        t_block += now_s() - t; t = now_s();
        dr.head_logits(hidden, B, logits);
        dr.gates(hidden, B, gate);
        t_head += now_s() - t; t = now_s();
        std::vector<DflashDraft> drafts;
        for (int v = 0; v < nV; ++v) drafts.push_back(dr.walk(anchor, B, logits, gate, v == nV - 1 ? nullptr : order.data(), vs[static_cast<std::size_t>(v)]));
        t_walk += now_s() - t;
        if (lat.is_open()) {
            const bool full = vs.front() == NV;
            dr.lattice(anchor, B, logits, gate, full ? nullptr : order.data(), vs.front(), lat_ids, lat_scores);
            const std::int32_t p32 = p;
            lat.write(reinterpret_cast<const char*>(&p32), sizeof p32);
            lat.write(reinterpret_cast<const char*>(lat_ids.data()), static_cast<std::streamsize>(lat_ids.size() * sizeof(std::int32_t)));
            lat.write(reinterpret_cast<const char*>(lat_scores.data()), static_cast<std::streamsize>(lat_scores.size() * sizeof(float)));
        }
        if (tsv.is_open()) tsv << p << "\t" << anchor;
        std::vector<int> Ls(static_cast<std::size_t>(nV)), Lp(static_cast<std::size_t>(nV));
        int Lc_full = 0;
        for (int v = 0; v < nV; ++v) {
            const DflashDraft& d = drafts[static_cast<std::size_t>(v)];
            auto lead = [&](const std::vector<std::int32_t>& toks, bool& trunc) {
                int L = 0;
                trunc = false;
                for (int j = 1; j <= K; ++j) {
                    const std::int32_t truth = S.amax[static_cast<std::size_t>(p + j - 1)];
                    if (toks[static_cast<std::size_t>(j) - 1] != truth) break;
                    ++L;
                    if (j < K && truth != S.ids[static_cast<std::size_t>(p + j)]) { trunc = true; break; }  // tf: the corpus left the greedy path
                }
                return L;
            };
            bool tr = false, tr2 = false;
            Ls[static_cast<std::size_t>(v)] = lead(d.tokens, tr);
            Lp[static_cast<std::size_t>(v)] = lead(d.argmax, tr2);
            ++hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(Ls[static_cast<std::size_t>(v)])];
            ++hist_plain[static_cast<std::size_t>(v)][static_cast<std::size_t>(Lp[static_cast<std::size_t>(v)])];
            int Lc = 0;
            for (int j = 1; j <= K && d.tokens[static_cast<std::size_t>(j) - 1] == S.ids[static_cast<std::size_t>(p + j)]; ++j) ++Lc;
            ++hist_corpus[static_cast<std::size_t>(v)][static_cast<std::size_t>(Lc)];
            if (v == nV - 1) Lc_full = Lc;
            if (tr) ++n_trunc[static_cast<std::size_t>(v)];
        }
        if (tsv.is_open()) {
            for (int v = 0; v < nV; ++v) tsv << "\t" << Ls[static_cast<std::size_t>(v)];
            for (int v = 0; v < nV; ++v) tsv << "\t" << Lp[static_cast<std::size_t>(v)];
            tsv << "\t" << Lc_full;
            for (int j = 0; j < K; ++j) tsv << "\t" << drafts[static_cast<std::size_t>(nV) - 1].conf[static_cast<std::size_t>(j)];
            tsv << "\n";
        }
        if ((done + 1) % 20 == 0 || done + 1 == n_pos) {
            const double el = now_s() - t_b0;
            double m = 0;
            for (int L = 0; L <= K; ++L) m += static_cast<double>(L) * static_cast<double>(hist[static_cast<std::size_t>(nV) - 1][static_cast<std::size_t>(L)]);
            std::fprintf(stderr, "\r  %d/%d positions, %.1f s (%.2f s/pos, ETA %.0f s), mean accepted (full head, K=%d) %.3f   ", done + 1, n_pos, el, el / (done + 1),
                         el / (done + 1) * (n_pos - done - 1), K, m / (done + 1));
        }
    }
    std::fprintf(stderr, "\n");
    n_pos = done;
    const double t_b = now_s() - t_b0;

    // ------------------------------------------------------------------ results
    report.set("mode", mj::Value::string(opt.mode));
    report.set("drafter", mj::Value::string(dc.describe()));
    report.set("block_tokens", mj::Value::integer(B));
    report.set("trained_block_size", mj::Value::integer(dc.block_size));
    report.set("tokens_total", mj::Value::integer(N));
    report.set("tokens_prompt", mj::Value::integer(P));
    report.set("positions_evaluated_by_trunk", mj::Value::integer(NE));
    report.set("positions", mj::Value::integer(n_pos));
    report.set("first_position", mj::Value::integer(p_first));
    report.set("stride", mj::Value::integer(opt.stride));
    report.set("phase_b_seconds", mj::Value::number(t_b));
    report.set("seconds_block_forward", mj::Value::number(t_block));
    report.set("seconds_head_and_gates", mj::Value::number(t_head));
    report.set("seconds_selector_walks_all_heads", mj::Value::number(t_walk));
    report.set("output_head_type", mj::Value::string(model.output_type_name()));
    report.set("output_head_row_bytes", mj::Value::integer(static_cast<long long>(model.output_row_bytes())));
    report.set("rank_file", mj::Value::string(opt.rank_file.empty() ? "(identity: token id order)" : opt.rank_file));
    mj::Value heads = mj::Value::array();
    std::printf("\nheads (K = %d, %d positions); accepted = leading drafts equal to the trunk's greedy continuation\n", K, n_pos);
    for (int v = 0; v < nV; ++v) {
        mj::Value e = mj::Value::object();
        e.set("V", mj::Value::integer(vs[static_cast<std::size_t>(v)]));
        e.set("head_bytes_per_block", mj::Value::integer(static_cast<long long>(model.output_row_bytes()) * vs[static_cast<std::size_t>(v)]));
        mj::Value h = mj::Value::array(), hp = mj::Value::array(), hc = mj::Value::array();
        for (int L = 0; L <= K; ++L) h.push_back(mj::Value::integer(hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]));
        for (int L = 0; L <= K; ++L) hp.push_back(mj::Value::integer(hist_plain[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]));
        for (int L = 0; L <= K; ++L) hc.push_back(mj::Value::integer(hist_corpus[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]));
        e.set("hist_accepted_leading_selector", h);
        e.set("hist_accepted_leading_plain_argmax", hp);
        e.set("hist_leading_equal_to_corpus_token", hc);
        e.set("chains_cut_by_corpus_divergence", mj::Value::integer(n_trunc[static_cast<std::size_t>(v)]));
        heads.push_back(e);
        std::printf("  V=%-7d selector:", vs[static_cast<std::size_t>(v)]);
        for (int N2 = 2; N2 <= B; ++N2) {
            double acc = 0;
            for (int L = 0; L <= K; ++L) acc += static_cast<double>(std::min(L, N2 - 1)) * static_cast<double>(hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]);
            std::printf(" %.3f", 1.0 + acc / n_pos);
        }
        std::printf("   plain argmax:");
        for (int N2 = 2; N2 <= B; ++N2) {
            double acc = 0;
            for (int L = 0; L <= K; ++L) acc += static_cast<double>(std::min(L, N2 - 1)) * static_cast<double>(hist_plain[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]);
            std::printf(" %.3f", 1.0 + acc / n_pos);
        }
        std::printf("   (E[acc+1] for N = 2..%d)\n", B);
    }
    report.set("heads", heads);
    std::printf("time per scored position: block forward %.3f s, head+gates %.3f s, selector walks (%d heads) %.3f s\n", t_block / n_pos, t_head / n_pos, nV, t_walk / n_pos);
    return 0;
}

} // namespace maavo::study
