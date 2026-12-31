// Task V3: replays MAAVO_V3_TRACE files (recorded routing, tokens and pass times) through a model of ExpertCache (src/models/qwen4/engine/expert_cache.cpp): the policy thread, the in-order copy stream,
// the epoch rule, lending and restoring. Prints misses, refills and overlapping copies per verify window; `--check` compares with the recorded run.
//   g++ -O2 -std=c++20 -o v3_cache_sim scripts/study/v3_cache_sim.cpp && ./v3_cache_sim [key=value ...] trace.v3 ...
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
constexpr int NL = 41, NE = 256;
struct Ev { char ty; double t; vector<int32_t> w; };
static vector<Ev> load(const string& p) {
    ifstream f(p, ios::binary);
    vector<Ev> v;
    char ty; double t; int32_t n;
    while (f.read(&ty, 1) && f.read((char*)&t, 8) && f.read((char*)&n, 4)) {
        Ev e{ty, t, vector<int32_t>(n)};
        if (!f.read((char*)e.w.data(), 4ll * n)) break;
        v.push_back(std::move(e));
    }
    return v;
}
struct Cfg {
    int slots = 119, lend = 24, inflight = 64, noreject = 0, holddraft = 0, scan = 0, budget = 1 << 30, oracle = 0, maxfill = 1 << 30, holdall = 0;
    double hl = 125, tl = 0.006, tw = 0.004, tc = 0.062, tcw = 0.070, poll = 0.15, margin = 1.0, add = 0;
    double hl2 = 0, mix = 0;   // second, slower average: value = score + mix * score2
    double price = 0.04, kw = 0, kd = 0, base[5] = {0, 0, 0, 0, 0};
} C;
struct Layer { double score[NE] = {}, w = 1, score2[NE] = {}, w2 = 1; double val(int x) const { return C.mix ? score[x] / w + C.mix * score2[x] / w2 : score[x] / w; } int slot_of[NE]; vector<int> ex; vector<char> busy; bool pend[NE] = {}; };
struct Op { int l, x, s, v, stage; double done; long retire; };   // stage 0 demote write, 1 epoch, 2 fill, 3 promote write
struct Out { double win = 0, sel = 0, misssel = 0, miss = 0, eff = 0, fills = 0, inw = 0, ind = 0, draftp = 0, dmiss = 0; double n[5] = {}; };
struct Sim {
    vector<Layer> L{NL};
    vector<Op> ops;
    struct R { int l, s, x; };
    vector<R> restore, carry;
    vector<vector<pair<int, int>>> saved{NL};
    vector<pair<int, int>> reserved;
    int active, lent = 0;
    double sf = 0, pt = 0;
    long launch = 0, done = 0;
    char inpass = 0;
    double p0 = 0, p1 = 0;
    long fills = 0, inw = 0, ind = 0;
    vector<vector<double>> prom;     // time of the last promote per (layer, expert)
    // future knowledge for the oracle: next use time index
    Sim() : active(C.slots), prom(NL, vector<double>(NE, 1e300)) {
        for (auto& l : L) { fill(l.slot_of, l.slot_of + NE, -1); l.ex.assign(C.slots, -1); l.busy.assign(C.slots, 0); }
        ifstream f("config/expert_profile_iq4xs.bin", ios::binary);
        char m[8]; uint32_t h[4]; uint64_t nt;
        f.read(m, 8); f.read((char*)h, 16); f.read((char*)&nt, 8);
        vector<uint32_t> c(h[1] * NE); vector<uint16_t> r(h[1] * NE);
        f.read((char*)c.data(), c.size() * 4); f.read((char*)r.data(), r.size() * 2);
        if (!f) { fprintf(stderr, "no profile\n"); exit(1); }
        for (int l = 0; l < 40; ++l) {
            for (int x = 0; x < NE; ++x) { L[l].score[x] = double(c[l * NE + x]) / nt * C.hl / log(2.0); L[l].score2[x] = double(c[l * NE + x]) / nt * C.hl2 / log(2.0); }
            for (int s = 0; s < C.slots; ++s) { int x = r[l * NE + s]; L[l].slot_of[x] = s; L[l].ex[s] = x; prom[l][x] = 0; }
        }
    }
    double push(double t, double d) { sf = max(sf, t) + d; return sf; }
    void fillop(Op& o, double& t) {
        bool w = inpass == 'W', d = inpass == 'D';
        t += C.tl; o.done = push(t, w ? C.tcw : C.tc); o.stage = 2; ++fills;
        (void)w; (void)d;
        flog.push_back(o.done);
    }
    vector<double> flog;   // completion times of the copies
    void start(int l, int x, int s, int v, double& t) {
        Layer& Y = L[l];
        Op o{l, x, s, v, 0, 0, 0};
        Y.pend[x] = 1; Y.busy[s] = 1;
        if (v >= 0) { t += C.tl; o.done = push(t, C.tw); Y.slot_of[v] = -1; Y.ex[s] = -1; prom[l][v] = 1e300; }
        else fillop(o, t);
        ops.push_back(o);
    }
    void advance(double& t) {
        for (size_t i = 0; i < ops.size();) {
            Op& o = ops[i];
            bool er = false;
            for (bool again = true; again;) {
                again = false;
                if (o.stage != 1 && o.done > t) break;
                if (o.stage == 0) { o.retire = launch; o.stage = 1; again = true; }
                else if (o.stage == 1) {
                    if (done < o.retire) break;
                    if (C.holddraft && (inpass == 'D' || gapdraft)) break;
                    if (C.holdall && (inpass || gapdraft)) break;
                    fillop(o, t);
                } else if (o.stage == 2) { t += C.tl; o.done = push(t, C.tw); o.stage = 3; }
                else {
                    Layer& Y = L[o.l];
                    Y.slot_of[o.x] = o.s; Y.ex[o.s] = o.x; Y.busy[o.s] = 0; Y.pend[o.x] = 0; prom[o.l][o.x] = o.done; er = true;
                }
            }
            if (er) ops.erase(ops.begin() + i); else ++i;
        }
    }
    bool gapdraft = false;   // between a verify window and the draft that follows it
    void pump(double& t) {
        size_t i = 0;
        for (; i < restore.size(); ++i) {
            if ((int)ops.size() >= C.inflight) break;
            R r = restore[i]; Layer& Y = L[r.l];
            if (Y.slot_of[r.x] >= 0 || Y.pend[r.x]) continue;
            int s = r.s;
            if (Y.busy[s] || Y.ex[s] >= 0) { s = -1; for (int k = 0; k < C.slots; ++k) if (!Y.busy[k] && Y.ex[k] < 0) { s = k; break; } if (s < 0) continue; }
            start(r.l, r.x, s, -1, t);
        }
        restore.erase(restore.begin(), restore.begin() + i);
    }
    void until(double T) {   // the policy thread up to time T
        while (pt <= T) {
            if (ops.empty() && restore.empty()) { pt = T; break; }
            double t = pt;
            pump(t); advance(t);
            pt = t + C.poll;
        }
    }
    double drain(double t) { gapdraft = false; pt = max(pt, t); while (!ops.empty() || !restore.empty()) until(pt); return pt; }
    void batch(const vector<int32_t>& w, double& t, int keep) {   // keep: number of trunk positions that count (records of rejected drafts are left out with noreject)
        vector<vector<int>> cand(NL);
        int cnt[NL] = {};
        for (size_t r = 0; r + 2 < w.size(); r += 3) {
            int l = w[r];
            if (cnt[l]++ >= keep) continue;
            Layer& Y = L[l];
            const uint8_t* id = (const uint8_t*)&w[r + 1];
            for (int k = 0; k < 8; ++k) {
                int x = id[k];
                Y.score[x] += Y.w; Y.score2[x] += Y.w2;
                if (Y.slot_of[x] < 0 && !Y.pend[x] && find(cand[l].begin(), cand[l].end(), x) == cand[l].end()) cand[l].push_back(x);
            }
            if (C.mix) { Y.w2 *= exp2(1.0 / C.hl2); if (Y.w2 > 1e30) { for (double& v : Y.score2) v *= 1e-30; Y.w2 *= 1e-30; } }
            Y.w *= exp2(1.0 / C.hl);
            if (Y.w > 1e30) { for (double& v : Y.score) v *= 1e-30; Y.w *= 1e-30; }
        }
        if (C.scan || C.oracle) { scanall(t); return; }
        int nf = 0;
        for (int l = 0; l < NL; ++l) {
            Layer& Y = L[l]; auto& c = cand[l];
            sort(c.begin(), c.end(), [&](int a, int b) { return Y.val(a) > Y.val(b) || (Y.val(a) == Y.val(b) && a < b); });
            for (int x : c) {
                int s = -1, v = -1;
                for (int k = 0; k < C.slots; ++k) if (!Y.busy[k] && Y.ex[k] < 0) { s = k; break; }
                if (s < 0) {
                    double best = 1e300;
                    for (int k = 0; k < C.slots; ++k) { if (Y.busy[k]) continue; double q = Y.val(Y.ex[k]); if (q < best) { best = q; s = k; } }
                    if (s < 0 || !(Y.val(x) > best * C.margin + C.add)) continue;
                    v = Y.ex[s];
                }
                if ((int)ops.size() >= C.inflight || nf >= C.maxfill) continue;
                start(l, x, s, v, t); ++nf;
            }
        }
    }
    // value of an expert: the policy's score, or (oracle) minus the time of its next use
    const vector<vector<vector<int>>>* fut = nullptr;   // [layer][expert] -> indices of the passes that use it
    int cur = 0;
    double value(int l, int x) {
        if (!C.oracle) return L[l].val(x);
        auto& f = (*fut)[l][x];
        auto it = upper_bound(f.begin(), f.end(), cur + (C.oracle > 1 ? 1 : 0));
        return it == f.end() ? -1e9 : -double(*it - cur);
    }
    void scanall(double& t) {   // every non-resident expert against the weakest residents of its layer; the best gains first, at most `budget` operations in flight
        struct G { double g; int l, x, s, v; };
        vector<G> all;
        for (int l = 0; l < NL; ++l) {
            Layer& Y = L[l];
            vector<pair<double, int>> in, out; vector<int> fr;
            for (int k = 0; k < C.slots; ++k) { if (Y.busy[k]) continue; if (Y.ex[k] < 0) fr.push_back(k); else in.push_back({value(l, Y.ex[k]), k}); }
            for (int x = 0; x < NE; ++x) if (Y.slot_of[x] < 0 && !Y.pend[x]) { double v = value(l, x); if (v > (C.oracle ? -1e8 : 0)) out.push_back({v, x}); }
            sort(in.begin(), in.end()); sort(out.rbegin(), out.rend());
            size_t a = 0, b = 0;
            for (int k : fr) { if (b >= out.size()) break; all.push_back({out[b].first + 1e6, l, out[b].second, k, -1}); ++b; }
            for (; b < out.size() && a < in.size(); ++a, ++b) { double g = out[b].first - in[a].first; if (g <= C.add) break; all.push_back({g, l, out[b].second, in[a].second, Y.ex[in[a].second]}); }
        }
        sort(all.begin(), all.end(), [](const G& a, const G& b) { return a.g > b.g; });
        for (auto& g : all) { if ((int)ops.size() >= min(C.budget, C.inflight)) break; start(g.l, g.x, g.s, g.v, t); }
    }
    void dolend(int rows, double t) {
        if (rows == 0) rows = C.lend;
        carry.insert(carry.end(), restore.begin(), restore.end()); restore.clear();
        drain(t);
        int first = active - rows, last = active;
        for (auto& s : saved) s.clear();
        reserved.clear();
        for (R r : carry) {
            Layer& Y = L[r.l];
            if (Y.slot_of[r.x] >= 0) continue;
            saved[r.l].push_back({r.s, r.x});
            if (rows < C.lend && r.s < first && !Y.busy[r.s] && Y.ex[r.s] < 0) { Y.busy[r.s] = 1; reserved.push_back({r.l, r.s}); }
        }
        carry.clear();
        for (int l = 0; l < NL; ++l) for (int s = first; s < last; ++s) {
            int x = L[l].ex[s];
            if (x >= 0) { L[l].slot_of[x] = -1; L[l].ex[s] = -1; prom[l][x] = 1e300; saved[l].push_back({s, x}); }
            L[l].busy[s] = 1;
        }
        lent = rows;
    }
    double unlend(double t) {
        t = drain(t);
        for (auto& r : reserved) L[r.first].busy[r.second] = 0;
        reserved.clear();
        for (int l = 0; l < NL; ++l) { for (int s = active - lent; s < active; ++s) L[l].busy[s] = 0; for (auto& p : saved[l]) restore.push_back({l, p.first, p.second}); saved[l].clear(); }
        lent = 0;
        return t;
    }
    void retire(int n, double t) {
        restore.clear(); drain(t); carry.clear();
        for (int l = 0; l < NL; ++l) for (int s = active - n; s < active; ++s) { int x = L[l].ex[s]; if (x >= 0) { L[l].slot_of[x] = -1; L[l].ex[s] = -1; prom[l][x] = 1e300; } L[l].busy[s] = 1; }
        active -= n;
    }
    void unretire(int n, double t) { carry.insert(carry.end(), restore.begin(), restore.end()); restore.clear(); drain(t); for (int l = 0; l < NL; ++l) for (int s = active; s < active + n; ++s) L[l].busy[s] = 0; active += n; }
};
static vector<Out> run(const vector<Ev>& ev) {
    Sim S;
    vector<Out> R;
    double t = 0, lastE = 0, tb = 0;
    char kind = 0; int n = 0;
    vector<vector<char>> snap(NL, vector<char>(NE));
    vector<vector<vector<int>>> fut(NL, vector<vector<int>>(NE));
    if (C.oracle) {
        int c = 0; char k = 0;
        for (auto& e : ev) { if (e.ty == 'W' || e.ty == 'D' || e.ty == 'G') k = e.ty; if (e.ty == 'E') { ++c; if (k != 'G') for (size_t r = 0; r + 2 < e.w.size(); r += 3) for (int q = 0; q < 8; ++q) { auto& f = fut[e.w[r]][((const uint8_t*)&e.w[r + 1])[q]]; if (f.empty() || f.back() != c) f.push_back(c); } } }
        S.fut = &fut;
    }
    for (size_t i = 0; i < ev.size(); ++i) {
        const Ev& e = ev[i];
        if (e.ty == 'E') ++S.cur;
        if (e.ty == 'X') R.push_back({});
        else if (e.ty == 'R' || e.ty == 'r') { if (C.slots >= 119) (e.ty == 'R') ? S.retire(e.w[0], t) : S.unretire(e.w[0], t); t = max(t, S.pt); }
        else if (e.ty == 'L') { S.dolend(e.w[0], t); t = max(t, S.pt); }
        else if (e.ty == 'U') { t = S.unlend(t); S.pt = t; }
        else if (e.ty == 'D' || e.ty == 'G') { kind = e.ty; n = e.ty == 'D' ? e.w[2] : 0; }
        else if (e.ty == 'W') { kind = 'W'; n = e.w[1]; }
        else if (e.ty == 'B') {
            double gap = kind == 'G' ? 0.1 : (lastE ? min(20.0, e.t - lastE) : 1.0);
            S.gapdraft = kind == 'D';
            S.until(t + gap); t += gap; tb = t;
            S.gapdraft = false;
            S.inpass = kind; ++S.launch;
            for (int l = 0; l < NL; ++l) for (int x = 0; x < NE; ++x) snap[l][x] = S.L[l].slot_of[x] >= 0;
        } else if (e.ty == 'E') {
            double dur = 0;
            for (size_t j = i; j-- > 0;) if (ev[j].ty == 'B') { dur = e.t - ev[j].t; break; }
            if (kind == 'G') dur = min(dur, 5.0);
            S.until(tb + dur);
            t = tb + dur;
            if (!R.empty() && (kind == 'W' || kind == 'D')) {
                Out& o = R.back();
                bool seen[NL][NE] = {};
                for (size_t r = 0; r + 2 < e.w.size(); r += 3) {
                    int l = e.w[r]; const uint8_t* id = (const uint8_t*)&e.w[r + 1];
                    for (int k = 0; k < 8; ++k) {
                        int x = id[k];
                        if (kind == 'W') { ++o.sel; if (!snap[l][x]) ++o.misssel; }
                        if (seen[l][x]) continue;
                        seen[l][x] = 1;
                        if (kind == 'D') { if (!snap[l][x]) ++o.dmiss; continue; }
                        if (!snap[l][x]) ++o.miss;
                        if (S.prom[l][x] > tb + dur * (l + 0.5) / 40) ++o.eff;
                    }
                }
                long ov = 0;
                for (double d : S.flog) if (d > tb && d <= t) ++ov;
                if (kind == 'W') { ++o.win; o.n[n] += 1; o.inw += ov; } else { ++o.draftp; o.ind += ov; }
                o.fills += S.fills; S.fills = 0;
            }
            S.flog.erase(remove_if(S.flog.begin(), S.flog.end(), [&](double d) { return d <= t; }), S.flog.end());
            S.inpass = 0; S.done = S.launch; lastE = e.t;
            int keep = 1 << 30;
            if (C.noreject && kind == 'W') { int pos0 = 0; for (size_t j = i; j-- > 0;) if (ev[j].ty == 'W') { pos0 = ev[j].w[0]; break; }
                for (size_t j = i + 1; j < ev.size() && ev[j].ty != 'B'; ++j) if (ev[j].ty == 'K') keep = max(1, ev[j].w[0] - pos0); }
            S.gapdraft = kind == 'W';
            double tt = max(S.pt, t + 0.03);
            if (S.ops.empty() && S.restore.empty()) tt = t + 0.03;
            S.batch(e.w, tt, keep);
            S.pt = tt;
        }
    }
    return R;
}
int main(int argc, char** argv) {
    vector<string> files;
    bool per = false, check = false;
    map<string, int*> I{{"slots", &C.slots}, {"inflight", &C.inflight}, {"noreject", &C.noreject}, {"holddraft", &C.holddraft}, {"holdall", &C.holdall}, {"scan", &C.scan}, {"budget", &C.budget}, {"oracle", &C.oracle}, {"maxfill", &C.maxfill}};
    map<string, double*> D{{"hl", &C.hl}, {"tl", &C.tl}, {"tw", &C.tw}, {"tc", &C.tc}, {"tcw", &C.tcw}, {"margin", &C.margin}, {"add", &C.add}, {"hl2", &C.hl2}, {"mix", &C.mix}};
    for (int i = 1; i < argc; ++i) {
        string a = argv[i]; size_t q = a.find('=');
        if (a == "--per") per = true;
        else if (a == "--check") check = true;
        else if (q != string::npos && I.count(a.substr(0, q))) *I[a.substr(0, q)] = atoi(a.c_str() + q + 1);
        else if (q != string::npos && D.count(a.substr(0, q))) *D[a.substr(0, q)] = atof(a.c_str() + q + 1);
        else files.push_back(a);
    }
    for (auto& f : files) {
        auto ev = load(f);
        auto R = run(ev);
        vector<Out> T(R.size());
        if (check) {   // the same counters from the recorded S / F / P / B / E records
            vector<vector<char>> snap(NL, vector<char>(NE));
            char kind = 0; int rq = -1;
            for (auto& e : ev) {
                if (e.ty == 'X') ++rq;
                else if (e.ty == 'D' || e.ty == 'G' || e.ty == 'W') kind = e.ty;
                else if (e.ty == 'B') for (int l = 0; l < NL; ++l) for (int x = 0; x < NE; ++x) snap[l][x] = (((const uint64_t*)e.w.data())[l * 4 + (x >> 6)] >> (x & 63)) & 1;
                else if (rq >= 0 && (e.ty == 'F' || (e.ty == 'S' && e.w[3] < 0))) ++T[rq].fills;
                else if (e.ty == 'E' && (kind == 'W' || kind == 'D')) {
                    set<int> u;
                    for (size_t r = 0; r + 2 < e.w.size(); r += 3) for (int k = 0; k < 8; ++k) { int l = e.w[r], x = ((const uint8_t*)&e.w[r + 1])[k]; if (!snap[l][x]) { if (kind == 'W') ++T[rq].misssel; u.insert(l * NE + x); } }
                    if (kind == 'W') { T[rq].miss += u.size(); ++T[rq].win; } else { T[rq].dmiss += u.size(); ++T[rq].draftp; }
                }
            }
        }
        auto pr = [&](const char* n, const Out& o, const Out* c) {
            double w = max(1.0, o.win), d = max(1.0, o.draftp);
            printf("%-10s win %4.0f | miss sel %6.1f", n, o.win, o.misssel / w);
            if (c) printf(" (%6.1f)", c->misssel / w);
            printf(" distinct %6.1f", o.miss / w);
            if (c) printf(" (%6.1f)", c->miss / w);
            printf(" at read time %6.1f | fills %5.1f", o.eff / w, o.fills / w);
            if (c) printf(" (%5.1f)", c->fills / w);
            printf(" in verify %5.1f in draft %4.1f | draft miss %4.1f", o.inw / w, o.ind / w, o.dmiss / d);
            if (c) printf(" (%4.1f)", c->dmiss / d);
            printf("\n");
        };
        auto addo = [](Out& a, const Out& b) { a.win += b.win; a.misssel += b.misssel; a.miss += b.miss; a.eff += b.eff; a.fills += b.fills; a.inw += b.inw; a.ind += b.ind; a.draftp += b.draftp; a.dmiss += b.dmiss; };
        Out s, sc;
        string nm = f.substr(f.rfind('/') + 1);
        for (size_t i = 0; i < R.size(); ++i) {
            if (per) pr(("req " + to_string(i + 1)).c_str(), R[i], check ? &T[i] : nullptr);
            addo(s, R[i]); addo(sc, T[i]);
        }
        pr(nm.c_str(), s, check ? &sc : nullptr);
    }
}
