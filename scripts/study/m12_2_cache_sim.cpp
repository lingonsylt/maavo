// M12.2: replay of recorded expert routing through a model of the decode expert cache (src/models/qwen4/engine/expert_cache.cpp: LFU with decay, half-life 125 records,
// admission only above the weakest resident, at most 64 refills in flight, 24 lent slot rows refilled after a prefill). CPU only.
// New here: experts may have different sizes, so a layer has a byte budget instead of a slot count (perfect packing assumed, which favours mixed sizes).
// build: g++ -O2 -std=c++20 -o m12_2_cache_sim scripts/study/m12_2_cache_sim.cpp
// usage: m12_2_cache_sim ROUTES.u8 N_TOKENS PARTS.txt  (ROUTES: [token][40][8] uint8; PARTS: "begin end" per line, one domain each)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
constexpr int NL = 40, NE = 256, K = 8;
std::vector<std::uint8_t> R; long T; std::vector<std::pair<long, long>> P;
const std::uint8_t* at(long t, int l) { return &R[(t * NL + l) * K]; }

struct Cfg {
    std::string name; double budget = 119;          // per layer, in units of one UD-IQ4_XS expert
    int mode = 0; double small = 1; int nbig = 0;   // 0: every expert has size `small`; 1: the nbig hottest have size 1, the others `small`; 2: the nbig hottest `small`, others 1
    bool heldout = false;                           // hotness from the other domains only (honest) instead of the whole corpus
    int delay = 1, cap = 64; bool requests = true; double lend = 24;
};
struct Res { double sel = 0, miss = 0, umiss = 0, ubytes = 0, evals = 0, passes = 0, drops = 0, resident = 0, avgsize = 0; };

Res run(const Cfg& c, const std::vector<std::vector<std::vector<int>>>& rank /* [part or all][layer] hot to cold */) {
    std::vector<std::vector<double>> size(NL, std::vector<double>(NE, 1));
    auto set_sizes = [&](int part) {
        for (int l = 0; l < NL; ++l) for (int i = 0; i < NE; ++i) {
            const int e = rank[part][l][i];
            size[l][e] = c.mode == 0 ? c.small : (c.mode == 1) == (i < c.nbig) ? 1.0 : c.small;
        }
    };
    struct Layer { std::vector<double> score = std::vector<double>(NE, 0); std::vector<char> in = std::vector<char>(NE, 0), pend = std::vector<char>(NE, 0); double w = 1, used = 0; };
    struct Op { long ready; int l, e; };
    const int all = static_cast<int>(rank.size()) - 1;
    Res r; std::vector<std::pair<int, std::pair<long, std::pair<int, int>>>> reqs;   // part, (start, (prompt, gen))
    std::mt19937 g(7);
    if (c.requests) for (int i = 0; i < 72; ++i) {   // the domain changes with every request, as in the measured prompt sets
        const int p = i % static_cast<int>(P.size()); const long len = P[p].second - P[p].first;
        reqs.push_back({p, {P[p].first + static_cast<long>(g() % (len - 700)), {60, 256}}});
    } else for (std::size_t p = 0; p < P.size(); ++p) reqs.push_back({static_cast<int>(p), {P[p].first, {0, static_cast<int>(P[p].second - P[p].first - 4)}}});
    set_sizes(all);
    std::vector<Layer> L(NL); std::deque<Op> ops; std::deque<std::pair<int, int>> restore; long pass = 0;
    for (int l = 0; l < NL; ++l) for (int e : rank[all][l]) if (L[l].used + size[l][e] <= c.budget) { L[l].in[e] = 1; L[l].used += size[l][e]; }
    int part_now = -1;
    auto feed = [&](long a, long b, double budget) {      // one policy batch: records of tokens [a, b)
        for (int l = 0; l < NL; ++l) {
            Layer& S = L[l]; std::vector<int> cand;
            for (long t = a; t < b; ++t) {
                for (int k = 0; k < K; ++k) { const int e = at(t, l)[k]; S.score[e] += S.w; if (!S.in[e] && !S.pend[e] && std::find(cand.begin(), cand.end(), e) == cand.end()) cand.push_back(e); }
                S.w *= std::exp2(1 / 125.0);
                if (S.w > 1e30) { for (double& v : S.score) v *= 1e-30; S.w *= 1e-30; }
            }
            std::sort(cand.begin(), cand.end(), [&](int x, int y) { return S.score[x] > S.score[y]; });
            for (int x : cand) {
                double need = S.used + size[l][x] - budget, sum = 0; std::vector<int> vic;
                if (need > 1e-9) {
                    std::vector<int> res; for (int e = 0; e < NE; ++e) if (S.in[e]) res.push_back(e);
                    std::sort(res.begin(), res.end(), [&](int p, int q) { return S.score[p] / size[l][p] < S.score[q] / size[l][q]; });   // value per byte; equals the engine's rule at equal sizes
                    for (int e : res) { if (need <= 1e-9) break; vic.push_back(e); need -= size[l][e]; sum += S.score[e]; }
                    if (need > 1e-9 || !(S.score[x] > sum)) continue;
                }
                if (static_cast<int>(ops.size()) >= c.cap) { ++r.drops; continue; }
                for (int e : vic) { S.in[e] = 0; S.used -= size[l][e]; }
                S.pend[x] = 1; S.used += size[l][x]; ops.push_back({pass + c.delay, l, x});
            }
        }
    };
    auto land = [&] {
        while (!ops.empty() && ops.front().ready <= pass) { Op o = ops.front(); ops.pop_front(); L[o.l].pend[o.e] = 0; L[o.l].in[o.e] = 1; }
        while (!restore.empty() && static_cast<int>(ops.size()) < c.cap) {
            auto [l, e] = restore.front(); restore.pop_front(); Layer& S = L[l];
            if (S.in[e] || S.pend[e] || S.used + size[l][e] > c.budget + 1e-9) continue;
            S.pend[e] = 1; S.used += size[l][e]; ops.push_back({pass + c.delay - 1, l, e});
        }
    };
    const int skip = c.requests ? 12 : 0; int ri = 0; double acc = 0;
    for (auto& q : reqs) {
        const bool count = ri++ >= skip;
        if (c.heldout && q.first != part_now) {   // another file: sizes change, contents restart from that profile
            part_now = q.first; set_sizes(part_now); ops.clear(); restore.clear();
            for (int l = 0; l < NL; ++l) { L[l] = Layer(); for (int e : rank[part_now][l]) if (L[l].used + size[l][e] <= c.budget) { L[l].in[e] = 1; L[l].used += size[l][e]; } }
        }
        long t = q.second.first; const int np = q.second.second.first, ng = q.second.second.second;
        if (np) {   // prefill: `lend` rows are taken away, the policy sees the prompt, then the rows are refilled with their old contents
            pass += 4; land(); restore.clear(); std::vector<std::pair<int, int>> sv;
            for (int l = 0; l < NL; ++l) {
                Layer& S = L[l]; std::vector<int> res; for (int e = 0; e < NE; ++e) if (S.in[e]) res.push_back(e);
                std::shuffle(res.begin(), res.end(), g);                      // a slot row holds arbitrary experts
                for (int e : res) { if (S.used <= c.budget - c.lend) break; S.in[e] = 0; S.used -= size[l][e]; sv.push_back({l, e}); }
            }
            feed(t, t + np, c.budget - c.lend); pass += 4; land();
            restore.assign(sv.begin(), sv.end()); t += np;
        }
        const long end = t + ng;
        while (t + 3 <= end) {
            ++pass; land();
            if (count) {
                ++r.passes; r.evals += 3;
                for (int l = 0; l < NL; ++l) {
                    bool seen[NE] = {};
                    for (int n = 0; n < 3; ++n) for (int k = 0; k < K; ++k) {
                        const int e = at(t + n, l)[k]; ++r.sel;
                        if (!L[l].in[e]) { ++r.miss; if (!seen[e]) { ++r.umiss; r.ubytes += size[l][e]; } }
                        seen[e] = true;
                    }
                    double n = 0; for (int e = 0; e < NE; ++e) n += L[l].in[e]; r.resident += n / NL;
                }
            }
            feed(t, t + 3, c.budget);
            acc += 2.16; const int adv = static_cast<int>(acc); acc -= adv; t += adv;   // 2.160 tokens per round, measured (m12_2_fit.py)
        }
    }
    double s = 0; for (int l = 0; l < NL; ++l) for (int e = 0; e < NE; ++e) s += size[l][e]; r.avgsize = s / NL / NE;
    return r;
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    T = atol(argv[2]); R.resize(static_cast<std::size_t>(T) * NL * K);
    std::ifstream f(argv[1], std::ios::binary); if (!f.read(reinterpret_cast<char*>(R.data()), static_cast<std::streamsize>(R.size()))) return 3;
    std::ifstream pf(argv[3]); long a, b; while (pf >> a >> b) P.push_back({a, b});
    std::vector<std::vector<std::vector<int>>> rank;      // held-out per part, then the whole corpus
    for (std::size_t p = 0; p <= P.size(); ++p) {
        std::vector<std::vector<int>> rl(NL);
        for (int l = 0; l < NL; ++l) {
            std::vector<double> n(NE, 0);
            for (std::size_t q = 0; q < P.size(); ++q) if (q != p) for (long t = P[q].first; t < P[q].second; ++t) for (int k = 0; k < K; ++k) ++n[at(t, l)[k]];
            for (int e = 0; e < NE; ++e) rl[l].push_back(e);
            std::stable_sort(rl[l].begin(), rl[l].end(), [&](int x, int y) { return n[x] > n[y]; });
        }
        rank.push_back(rl);
    }
    std::vector<Cfg> C;
    auto add = [&](std::string n, double bud, int mode, double sm, int nbig, bool held = false) { Cfg c; c.name = n; c.budget = bud; c.mode = mode; c.small = sm; c.nbig = nbig; c.heldout = held; C.push_back(c); };
    for (int d : {0, 1, 2, 3}) for (double s : {119., 143., 160., 188.}) { Cfg c; c.name = "check delay " + std::to_string(d); c.budget = s; c.delay = d; C.push_back(c); }
    for (double s : {119., 160., 188.}) { Cfg c; c.name = "check stream"; c.budget = s; c.requests = false; c.delay = 1; C.push_back(c); }
    for (double bud : {119., 188.}) {
        for (double r : {1.0, 0.95, 0.924, 0.9, 0.85, 0.827, 0.8125, 0.75, 0.65, 0.5337}) add("a uniform", bud, 0, r, 0);
        for (bool h : {false, true}) for (double r : {0.8125, 0.5337}) for (int n : {64, 128, 192}) { add(h ? "c1 cold small, held-out" : "c1 cold small, oracle", bud, 1, r, n, h); add(h ? "c2 hot small, held-out" : "c2 hot small, oracle", bud, 2, r, n, h); }
        add("a uniform, held-out seeding", bud, 0, 1, 0, true);
        for (double r : {1.0, 0.8125, 0.5337}) { add("a uniform, delay 2", bud, 0, r, 0); C.back().delay = 2; }
    }
    std::vector<Res> out(C.size()); std::vector<std::thread> th;
    for (int w = 0; w < 4; ++w) th.emplace_back([&, w] { for (std::size_t i = w; i < C.size(); i += 4) out[i] = run(C[i], rank); });
    for (auto& t : th) t.join();
    printf("name\tbudget\tsmall\tnbig\tdelay\tavg_size\tresident\thit\tmiss_per_eval\tdistinct_per_pass\tmissed_bytes_per_pass\tdrops_per_pass\n");
    for (std::size_t i = 0; i < C.size(); ++i) { const Cfg& c = C[i]; const Res& r = out[i];
        printf("%s\t%.0f\t%.4f\t%d\t%d\t%.4f\t%.1f\t%.4f\t%.2f\t%.2f\t%.2f\t%.2f\n", c.name.c_str(), c.budget, c.small, c.nbig, c.delay, r.avgsize, r.resident / r.passes, 1 - r.miss / r.sel, r.miss / r.evals, r.umiss / r.passes, r.ubytes / r.passes, r.drops / r.passes); }
}
