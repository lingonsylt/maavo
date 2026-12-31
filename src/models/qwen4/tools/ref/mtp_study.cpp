#include "mtp_study.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>

using maavo::cpu::ref::RefModel;

namespace maavo::study {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int argmax_row(const float* x, int n) {  // lowest index on ties, as the trunk argmax everywhere else
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}

struct SeqData {
    std::vector<std::int32_t> ids;    // all tokens: prompt then generated (or the teacher-forced text)
    std::vector<float> h;             // [n_eval][hd]: trunk h_nextn of positions 0..n_eval-1
    std::vector<std::int32_t> amax;   // [n]: trunk argmax after position q, -1 where not computed
    int n_prompt = 0;
    int n_eval() const { return static_cast<int>(h.size()); }
};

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

bool load_cache(const std::string& prefix, int hd, SeqData& d) {
    std::vector<float> h;
    std::vector<std::int32_t> meta;
    if (!read_vec(prefix + ".ids", d.ids) || !read_vec(prefix + ".h", h) || !read_vec(prefix + ".amax", d.amax) ||
        !read_vec(prefix + ".meta", meta) || meta.size() != 1)
        return false;
    if (h.size() % static_cast<std::size_t>(hd)) return false;
    d.h = std::move(h);
    d.n_prompt = meta[0];
    return d.amax.size() == d.ids.size();
}
// h is stored as one flat float vector of n_eval*hd; SeqData::n_eval() is therefore h.size()/hd, see helper below.

} // namespace

int run_mtp_study(RefModel& model, const std::vector<std::int32_t>& tokens, const StudyOptions& opt, mj::Value& report) {
    const auto& cfg = model.config();
    const int NV = static_cast<int>(cfg.n_vocab);
    const int hd = static_cast<int>(cfg.hc_dim());
    const int K = opt.k_max;
    if (cfg.n_nextn == 0) { std::fprintf(stderr, "the model has no MTP block\n"); return 1; }
    if (K < 1 || K > 8) { std::fprintf(stderr, "--study-k must be in 1..8\n"); return 1; }
    if (opt.mode != "gen" && opt.mode != "tf") { std::fprintf(stderr, "--mtp-study mode must be gen or tf\n"); return 1; }
    auto n_eval = [&](const SeqData& d) { return static_cast<int>(d.h.size() / static_cast<std::size_t>(hd)); };

    // ------------------------------------------------------------------ phase A: trunk
    SeqData D;
    double t_trunk = 0;
    bool from_cache = false;
    if (!opt.cache_prefix.empty() && load_cache(opt.cache_prefix, hd, D)) {
        from_cache = true;
        std::printf("phase A: loaded %zu tokens (%d evaluated) from cache %s\n", D.ids.size(), n_eval(D), opt.cache_prefix.c_str());
    } else {
        const double t0 = now_s();
        model.reset();
        D.ids = tokens;
        D.n_prompt = static_cast<int>(tokens.size());
        D.amax.assign(tokens.size(), -1);
        const int P = D.n_prompt;
        const int B = std::max(1, opt.batch);
        std::vector<float> logits, hb;
        for (int s = 0; s < P; s += B) {
            const int n = std::min(B, P - s);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
            std::vector<std::uint8_t> want(static_cast<std::size_t>(n), 0);
            for (int i = 0; i < n; ++i) {
                pos[static_cast<std::size_t>(i)] = s + i;
                want[static_cast<std::size_t>(i)] = (opt.mode == "tf" || s + i == P - 1) ? 1 : 0;
            }
            model.eval(D.ids.data() + s, pos.data(), n, want.data(), &logits, &hb);
            D.h.insert(D.h.end(), hb.begin(), hb.end());
            int row = 0;
            for (int i = 0; i < n; ++i)
                if (want[static_cast<std::size_t>(i)]) D.amax[static_cast<std::size_t>(s + i)] = argmax_row(logits.data() + static_cast<std::size_t>(row++) * NV, NV);
            std::fprintf(stderr, "\r  trunk prefill %d/%d (%.1f s)", s + n, P, now_s() - t0);
        }
        std::fprintf(stderr, "\n");
        if (opt.mode == "gen") {
            for (int i = 0; i < opt.n_gen; ++i) {
                const int q = static_cast<int>(D.ids.size()) - 1;  // last token; its argmax is the next one
                const std::int32_t nxt = D.amax[static_cast<std::size_t>(q)];
                D.ids.push_back(nxt);
                D.amax.push_back(-1);
                if (std::find(opt.eog.begin(), opt.eog.end(), nxt) != opt.eog.end()) break;
                const std::int32_t pos = q + 1;
                const std::uint8_t want = 1;
                model.eval(&nxt, &pos, 1, &want, &logits, &hb);
                D.h.insert(D.h.end(), hb.begin(), hb.end());
                D.amax[static_cast<std::size_t>(pos)] = argmax_row(logits.data(), NV);
                if ((i + 1) % 25 == 0) std::fprintf(stderr, "\r  trunk generated %d/%d (%.1f s)", i + 1, opt.n_gen, now_s() - t0);
            }
            std::fprintf(stderr, "\n");
        }
        t_trunk = now_s() - t0;
        std::printf("phase A: %zu tokens (%d prompt), %d evaluated, %.1f s\n", D.ids.size(), D.n_prompt, n_eval(D), t_trunk);
        if (!opt.cache_prefix.empty()) {
            const std::vector<std::int32_t> meta{D.n_prompt};
            if (!write_vec(opt.cache_prefix + ".ids", D.ids) || !write_vec(opt.cache_prefix + ".h", D.h) ||
                !write_vec(opt.cache_prefix + ".amax", D.amax) || !write_vec(opt.cache_prefix + ".meta", meta)) {
                std::fprintf(stderr, "cannot write the phase A cache %s.*\n", opt.cache_prefix.c_str());
                return 1;
            }
        }
    }
    const int N = static_cast<int>(D.ids.size());
    const int NE = n_eval(D);
    const int P = D.n_prompt;
    // A round at position p needs h_{p-1} (p-1 < NE), the truth a[p..p+K-1] and the tokens s[p+1..p+K].
    const int p_first = opt.mode == "gen" ? P : std::max(opt.skip_first, 1);
    int p_last = std::min(N - 1 - K, NE);  // p <= NE as h_{p-1} must exist; also a[p+K-1] must be computed
    while (p_last >= p_first && D.amax[static_cast<std::size_t>(p_last + K - 1)] < 0) --p_last;
    if (p_last < p_first) { std::fprintf(stderr, "no scorable positions (tokens %d, evaluated %d, K %d)\n", N, NE, K); return 1; }
    int n_pos = p_last - p_first + 1;
    if (opt.max_positions > 0 && n_pos > opt.max_positions) { n_pos = opt.max_positions; p_last = p_first + n_pos - 1; }
    for (int q = p_first; q <= p_last + K - 1; ++q)
        if (D.amax[static_cast<std::size_t>(q)] < 0) { std::fprintf(stderr, "internal: trunk argmax missing at %d\n", q); return 1; }

    // ------------------------------------------------------------------ draft head sets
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
    for (int v : vs) if (v < 1) { std::fprintf(stderr, "bad head size %d\n", v); return 1; }
    vs.push_back(NV);  // the full head is the last entry
    const int nV = static_cast<int>(vs.size());

    auto argmax_heads = [&](const float* logits, std::int32_t* out) {
        int vi = 0, best = -1;
        float bv = 0;
        for (int i = 0; i < NV && vi < nV - 1; ++i) {
            const std::int32_t t = order[static_cast<std::size_t>(i)];
            const float x = logits[t];
            if (best < 0 || x > bv) { best = t; bv = x; }
            while (vi < nV - 1 && i + 1 == vs[static_cast<std::size_t>(vi)]) out[vi++] = best;
        }
        out[nV - 1] = argmax_row(logits, NV);
    };

    // ------------------------------------------------------------------ MTP helpers
    std::vector<float> zero_h(static_cast<std::size_t>(hd), 0.0f);
    auto h_before = [&](int p) -> const float* { return p == 0 ? zero_h.data() : D.h.data() + static_cast<std::size_t>(p - 1) * hd; };
    // catch-up: MTP cache cells 0..n-1 from the trunk's own h (token x_t paired with h_{t-1})
    auto catch_up = [&](int n_cells, const std::function<void(int, float*)>& hprev_of) {
        model.reset_mtp();
        const int B = std::max(1, opt.batch);
        std::vector<float> hp;
        for (int s = 0; s < n_cells; s += B) {
            const int n = std::min(B, n_cells - s);
            hp.assign(static_cast<std::size_t>(n) * hd, 0.0f);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) { pos[static_cast<std::size_t>(i)] = s + i; hprev_of(s + i, hp.data() + static_cast<std::size_t>(i) * hd); }
            model.eval_mtp(D.ids.data() + s, pos.data(), n, hp.data(), nullptr, nullptr, nullptr);
            std::fprintf(stderr, "\r  MTP catch-up %d/%d", s + n, n_cells);
        }
        std::fprintf(stderr, "\r%40s\r", "");
    };
    auto plain_h = [&](int t, float* out) { std::memcpy(out, h_before(t), sizeof(float) * static_cast<std::size_t>(hd)); };

    report.set("mode", mj::Value::string(opt.mode));
    report.set("phase_a_from_cache", mj::Value::boolean(from_cache));
    report.set("phase_a_seconds", mj::Value::number(t_trunk));
    report.set("tokens_total", mj::Value::integer(N));
    report.set("tokens_prompt", mj::Value::integer(P));
    report.set("k_max", mj::Value::integer(K));

    // ------------------------------------------------------------------ truncate_mtp exactness
    if (opt.selfcheck) {
        // A: cells 0..m-1, then the real step at m. B: the same, but after the catch-up a speculative chain of 5 steps
        // (positions m..m+4, crossing a pooled block boundary) is run and rolled back to m with truncate_mtp first.
        // The logits must be bit-identical.
        int bad = 0, total = 0;
        for (int m : {p_first + 1, p_first + 2, p_first + 3, p_first + 4, p_first + 7}) {
            if (m + 8 >= NE) continue;
            std::vector<float> la, lb, hh;
            std::uint8_t w = 1;
            catch_up(m, plain_h);
            std::int32_t pos = m;
            model.eval_mtp(&D.ids[static_cast<std::size_t>(m)], &pos, 1, h_before(m), &w, &la, nullptr);
            catch_up(m, plain_h);
            hh.assign(h_before(m), h_before(m) + hd);
            for (int i = 0; i < 5; ++i) {
                pos = m + i;
                std::vector<float> lj, ho;
                model.eval_mtp(&D.ids[static_cast<std::size_t>(m + 3 * i + 1)], &pos, 1, hh.data(), &w, &lj, &ho);
                hh = ho;
            }
            model.truncate_mtp(m);
            pos = m;
            model.eval_mtp(&D.ids[static_cast<std::size_t>(m)], &pos, 1, h_before(m), &w, &lb, nullptr);
            ++total;
            const bool same = la.size() == lb.size() && std::memcmp(la.data(), lb.data(), la.size() * sizeof(float)) == 0;
            bad += !same;
            std::printf("selfcheck m=%d (MTP cells before the real step): %s\n", m, same ? "bit-identical" : "DIFFERENT");
        }
        report.set("selfcheck_cases", mj::Value::integer(total));
        report.set("selfcheck_different", mj::Value::integer(bad));
        return bad ? 1 : 0;
    }

    // ------------------------------------------------------------------ ablation of the h pairing convention
    if (opt.ablate_positions > 0) {
        const int n_ab = std::min(opt.ablate_positions, p_last - p_first + 1);
        struct Var { const char* name; std::function<void(int, float*)> f; };
        std::vector<Var> vars = {
            {"correct: h_{t-1} (trunk residual before the final mixer, all 4 streams)", plain_h},
            {"offset 0: h_t (the token's own position)", [&](int t, float* o) { std::memcpy(o, D.h.data() + static_cast<std::size_t>(t) * hd, sizeof(float) * static_cast<std::size_t>(hd)); }},
            {"offset 2: h_{t-2}", [&](int t, float* o) { if (t >= 2) std::memcpy(o, D.h.data() + static_cast<std::size_t>(t - 2) * hd, sizeof(float) * static_cast<std::size_t>(hd)); else std::memset(o, 0, sizeof(float) * static_cast<std::size_t>(hd)); }},
            {"zero h", [&](int, float* o) { std::memset(o, 0, sizeof(float) * static_cast<std::size_t>(hd)); }},
            {"stream 0 of h_{t-1} copied to all 4 streams", [&](int t, float* o) {
                 const float* src = h_before(t);
                 for (int s = 0; s < 4; ++s) std::memcpy(o + static_cast<std::size_t>(s) * cfg.n_embd, src, sizeof(float) * cfg.n_embd);
             }},
        };
        mj::Value arr = mj::Value::array();
        for (auto& v : vars) {
            const double t0 = now_s();
            catch_up(p_first, v.f);
            int hit = 0, hit_tok = 0;
            const int B = 32;
            std::vector<float> logits, hp;
            for (int s = p_first; s < p_first + n_ab; s += B) {
                const int n = std::min(B, p_first + n_ab - s);
                hp.assign(static_cast<std::size_t>(n) * hd, 0.0f);
                std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
                std::vector<std::uint8_t> want(static_cast<std::size_t>(n), 1);
                for (int i = 0; i < n; ++i) { pos[static_cast<std::size_t>(i)] = s + i; v.f(s + i, hp.data() + static_cast<std::size_t>(i) * hd); }
                model.eval_mtp(D.ids.data() + s, pos.data(), n, hp.data(), want.data(), &logits, nullptr);
                for (int i = 0; i < n; ++i) {
                    const int d = argmax_row(logits.data() + static_cast<std::size_t>(i) * NV, NV);
                    hit += d == D.amax[static_cast<std::size_t>(s + i)];
                    hit_tok += d == D.ids[static_cast<std::size_t>(s + i + 1)];
                }
            }
            std::printf("ablation %-72s d1 == trunk argmax: %d/%d = %.2f %%   d1 == next token: %d/%d = %.2f %%   (%.1f s)\n", v.name, hit, n_ab,
                        100.0 * hit / n_ab, hit_tok, n_ab, 100.0 * hit_tok / n_ab, now_s() - t0);
            mj::Value e = mj::Value::object();
            e.set("variant", mj::Value::string(v.name));
            e.set("positions", mj::Value::integer(n_ab));
            e.set("d1_equals_trunk_argmax", mj::Value::integer(hit));
            e.set("d1_equals_next_token", mj::Value::integer(hit_tok));
            arr.push_back(e);
        }
        report.set("ablation", arr);
        return 0;
    }

    // ------------------------------------------------------------------ phase B: drafting
    std::printf("phase B: %d scored positions (p = %d .. %d), K = %d, heads:", n_pos, p_first, p_last, K);
    for (int v : vs) std::printf(" %d", v);
    std::printf("\n");
    catch_up(p_first, plain_h);

    struct Node { std::vector<std::int32_t> am; std::vector<float> pr, h; };   // pr: softmax probability (full vocabulary, T = 1) of every head's argmax
    using Key = std::vector<std::int32_t>;
    std::vector<std::vector<long long>> hist(static_cast<std::size_t>(nV), std::vector<long long>(static_cast<std::size_t>(K) + 1, 0));
    std::vector<std::vector<long long>> hist_corpus(static_cast<std::size_t>(nV), std::vector<long long>(static_cast<std::size_t>(K) + 1, 0));
    std::vector<long long> n_trunc(static_cast<std::size_t>(nV), 0);
    std::vector<std::vector<long long>> n_eq_full(static_cast<std::size_t>(nV), std::vector<long long>(static_cast<std::size_t>(K), 0));
    long long gen_inconsistent = 0, mtp_steps = 0, mtp_steps_naive = 0;
    std::ofstream tsv;
    if (!opt.tsv_out.empty()) {
        tsv.open(opt.tsv_out);
        tsv << "p\ttoken";
        for (int v : vs) tsv << "\tL_" << v;
        for (int v : vs)
            for (int j = 1; j <= K; ++j) tsv << "\tq" << j << "_" << v;
        tsv << "\n";
    }

    std::vector<float> logits, hout;
    std::vector<std::int32_t> am(static_cast<std::size_t>(nV));
    auto probs = [&](Node& nd) {
        const float top = *std::max_element(logits.begin(), logits.begin() + NV);
        double z = 0;
        for (int i = 0; i < NV; ++i) z += std::exp(static_cast<double>(logits[static_cast<std::size_t>(i)] - top));
        nd.pr.clear();
        for (std::int32_t a : nd.am) nd.pr.push_back(static_cast<float>(std::exp(static_cast<double>(logits[static_cast<std::size_t>(a)] - top)) / z));
    };
    const double t_b0 = now_s();
    for (int p = p_first; p <= p_last; ++p) {
        std::map<Key, Node> memo;
        std::vector<std::int32_t> kv_chain;  // drafted tokens whose cells (p+1, ...) are in the MTP cache
        auto run = [&](const Key& P_, bool want, Node* out) {
            // evaluate step s = P_.size(): token P_[s-1] at position p+s
            const int s = static_cast<int>(P_.size());
            const std::int32_t pos = p + s;
            const float* hin = memo.at(Key(P_.begin(), P_.end() - 1)).h.data();
            const std::uint8_t w = 1;
            model.eval_mtp(&P_[static_cast<std::size_t>(s) - 1], &pos, 1, hin, want ? &w : nullptr, want ? &logits : nullptr, &hout);
            ++mtp_steps;
            if (want && out) {
                out->am.assign(static_cast<std::size_t>(nV), 0);
                argmax_heads(logits.data(), out->am.data());
                probs(*out);
                out->h = hout;
            }
        };
        // step 0: the real step, also the catch-up of cell p
        {
            const std::int32_t pos = p;
            const std::uint8_t w = 1;
            model.eval_mtp(&D.ids[static_cast<std::size_t>(p)], &pos, 1, h_before(p), &w, &logits, &hout);
            ++mtp_steps;
            Node root;
            root.am.assign(static_cast<std::size_t>(nV), 0);
            argmax_heads(logits.data(), root.am.data());
            probs(root);
            root.h = hout;
            memo.emplace(Key{}, std::move(root));
        }
        auto node_for = [&](const Key& P_) -> const Node& {
            auto it = memo.find(P_);
            if (it != memo.end()) return it->second;
            const int s = static_cast<int>(P_.size());
            // the cache must hold the cells of P_[0..s-1) (steps 1..s-1)
            std::size_t m = 0;
            while (m < kv_chain.size() && m + 1 < static_cast<std::size_t>(s) && kv_chain[m] == P_[m]) ++m;
            if (kv_chain.size() > m) { model.truncate_mtp(p + 1 + static_cast<int>(m)); kv_chain.resize(m); }
            while (kv_chain.size() + 1 < static_cast<std::size_t>(s)) {
                const int i = static_cast<int>(kv_chain.size()) + 1;  // rebuild step i
                run(Key(P_.begin(), P_.begin() + i), false, nullptr);
                kv_chain.push_back(P_[static_cast<std::size_t>(i) - 1]);
            }
            Node nd;
            run(P_, true, &nd);
            kv_chain.push_back(P_[static_cast<std::size_t>(s) - 1]);
            return memo.emplace(P_, std::move(nd)).first->second;
        };

        std::vector<std::vector<std::int32_t>> drafts(static_cast<std::size_t>(nV), std::vector<std::int32_t>(static_cast<std::size_t>(K)));
        std::vector<std::vector<float>> draft_pr(static_cast<std::size_t>(nV), std::vector<float>(static_cast<std::size_t>(K)));
        for (int v = 0; v < nV; ++v) {
            Key pre;
            std::int32_t d = memo.at(Key{}).am[static_cast<std::size_t>(v)];
            drafts[static_cast<std::size_t>(v)][0] = d;
            draft_pr[static_cast<std::size_t>(v)][0] = memo.at(Key{}).pr[static_cast<std::size_t>(v)];
            for (int s = 1; s < K; ++s) {
                pre.push_back(d);
                const Node& nd = node_for(pre);
                d = nd.am[static_cast<std::size_t>(v)];
                draft_pr[static_cast<std::size_t>(v)][static_cast<std::size_t>(s)] = nd.pr[static_cast<std::size_t>(v)];
                drafts[static_cast<std::size_t>(v)][static_cast<std::size_t>(s)] = d;
            }
        }
        mtp_steps_naive += static_cast<long long>(nV) * K;
        model.truncate_mtp(p + 1);
        kv_chain.clear();

        if (tsv.is_open()) tsv << p << "\t" << D.ids[static_cast<std::size_t>(p)];
        for (int v = 0; v < nV; ++v) {
            const auto& d = drafts[static_cast<std::size_t>(v)];
            int L = 0;
            bool trunc = false;
            for (int j = 1; j <= K; ++j) {
                const std::int32_t truth = D.amax[static_cast<std::size_t>(p + j - 1)];
                if (d[static_cast<std::size_t>(j) - 1] != truth) break;
                ++L;
                if (j < K && truth != D.ids[static_cast<std::size_t>(p + j)]) { trunc = true; break; }
            }
            // gen sanity: the sequence is the trunk's own greedy output, so truth == next token always
            if (opt.mode == "gen")
                for (int j = 1; j <= K; ++j)
                    if (D.amax[static_cast<std::size_t>(p + j - 1)] != D.ids[static_cast<std::size_t>(p + j)]) { ++gen_inconsistent; break; }
            int Lc = 0;
            for (int j = 1; j <= K && d[static_cast<std::size_t>(j) - 1] == D.ids[static_cast<std::size_t>(p + j)]; ++j) ++Lc;
            ++hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)];
            ++hist_corpus[static_cast<std::size_t>(v)][static_cast<std::size_t>(Lc)];
            if (trunc) ++n_trunc[static_cast<std::size_t>(v)];
            for (int j = 0; j < K; ++j) n_eq_full[static_cast<std::size_t>(v)][static_cast<std::size_t>(j)] += d[static_cast<std::size_t>(j)] == drafts[static_cast<std::size_t>(nV) - 1][static_cast<std::size_t>(j)];
            if (tsv.is_open()) tsv << "\t" << L;
        }
        if (tsv.is_open()) {
            for (const auto& row : draft_pr)
                for (float q : row) tsv << "\t" << q;
            tsv << "\n";
        }

        const int done = p - p_first + 1;
        if (done % 20 == 0 || p == p_last) {
            const double el = now_s() - t_b0;
            double m_full = 0;
            for (int L = 0; L <= K; ++L) m_full += static_cast<double>(L) * static_cast<double>(hist[static_cast<std::size_t>(nV) - 1][static_cast<std::size_t>(L)]);
            std::fprintf(stderr, "\r  %d/%d positions, %.1f s (%.2f s/pos, ETA %.0f s), mean accepted (full head, K=%d) %.3f   ", done, n_pos, el, el / done,
                         el / done * (n_pos - done), K, m_full / done);
        }
    }
    std::fprintf(stderr, "\n");
    const double t_b = now_s() - t_b0;

    // ------------------------------------------------------------------ results
    const std::size_t row_bytes = model.output_row_bytes();
    report.set("positions", mj::Value::integer(n_pos));
    report.set("first_position", mj::Value::integer(p_first));
    report.set("phase_b_seconds", mj::Value::number(t_b));
    report.set("mtp_steps_run", mj::Value::integer(mtp_steps));
    report.set("mtp_steps_if_every_head_ran_its_own_chain", mj::Value::integer(mtp_steps_naive + n_pos));
    report.set("gen_truth_inconsistent_positions", mj::Value::integer(gen_inconsistent));
    report.set("output_head_type", mj::Value::string(model.output_type_name()));
    report.set("output_head_row_bytes", mj::Value::integer(static_cast<long long>(row_bytes)));
    report.set("rank_file", mj::Value::string(opt.rank_file.empty() ? "(identity: token id order)" : opt.rank_file));
    mj::Value heads = mj::Value::array();
    std::printf("\nheads (K = %d, %d positions); accepted = leading drafts equal to the trunk's greedy continuation\n", K, n_pos);
    for (int v = 0; v < nV; ++v) {
        mj::Value e = mj::Value::object();
        e.set("V", mj::Value::integer(vs[static_cast<std::size_t>(v)]));
        e.set("head_bytes_per_draft_step", mj::Value::integer(static_cast<long long>(row_bytes) * vs[static_cast<std::size_t>(v)]));
        mj::Value h = mj::Value::array(), hc = mj::Value::array(), eq = mj::Value::array();
        for (int L = 0; L <= K; ++L) h.push_back(mj::Value::integer(hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]));
        for (int L = 0; L <= K; ++L) hc.push_back(mj::Value::integer(hist_corpus[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]));
        for (int j = 0; j < K; ++j) eq.push_back(mj::Value::integer(n_eq_full[static_cast<std::size_t>(v)][static_cast<std::size_t>(j)]));
        e.set("hist_accepted_leading", h);
        e.set("hist_leading_equal_to_corpus_token", hc);
        e.set("draft_j_equals_full_head_draft_j", eq);
        e.set("chains_cut_by_corpus_divergence", mj::Value::integer(n_trunc[static_cast<std::size_t>(v)]));
        heads.push_back(e);
        std::printf("  V=%-7d head %.1f MB/step  hist(L=0..%d):", vs[static_cast<std::size_t>(v)], static_cast<double>(row_bytes) * vs[static_cast<std::size_t>(v)] / 1e6, K);
        for (int L = 0; L <= K; ++L) std::printf(" %lld", hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]);
        for (int k = 1; k <= K; ++k) {
            double acc = 0;
            for (int L = 0; L <= K; ++L) acc += static_cast<double>(std::min(L, k)) * static_cast<double>(hist[static_cast<std::size_t>(v)][static_cast<std::size_t>(L)]);
            std::printf("  E[acc+1|k=%d]=%.4f", k, 1.0 + acc / n_pos);
        }
        std::printf("\n");
    }
    report.set("heads", heads);
    std::printf("MTP steps run %lld (%.2f per position), %.1f s phase B\n", mtp_steps, static_cast<double>(mtp_steps) / n_pos, t_b);
    return 0;
}

} // namespace maavo::study
