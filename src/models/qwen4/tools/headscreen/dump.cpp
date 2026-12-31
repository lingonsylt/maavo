// maavo-headscreen-dump (task M7.15, CPU only): runs the CPU reference forward pass and saves the input of
// the output head ("result_norm", n_embd floats per position) for a head-screening study, and evaluates
// router screening inline on the router inputs ("hc_mixed_ffn").
//
//   maavo-headscreen-dump --model <gguf shard1> --out PREFIX --tokens FILE [--gen N] [--threads 4] [--batch 256]
//                         [--first N] [--max N]
//
//   --tokens FILE  token ids (whitespace separated integers)
//   --gen N        greedy generation (argmax, lowest index on ties) of N tokens after the prompt; the head inputs
//                  of the last prompt position and of every generated position are saved (stops at an EOG id
//                  given with --eog, repeatable)
//   without --gen  teacher forcing over the ids: the head inputs of positions [--first, --max) are saved
//
// Output: PREFIX.x     float32 [n][n_embd]
//         PREFIX.tsv   per saved position: index, position, token at that position, the next token (tf) or the
//                      generated token (gen), argmax of the reference logits
//         PREFIX.rt.tsv router screening, one line per (position, layer), see the header line
//
// Router screening: every router row w (F32, n_embd) gets a sketch w' (bf16 round-to-nearest-even of w, or a
// per-row symmetric int8 with scale max|w|/127). The exact logit is l = w.x (double here); the sketch gives
// l' = w'.x and a bound |l - l'| <= R: bf16: R = u/(1-u) * sum |w'_i||x_i|, u = 2^-8 (|w_i - w'_i| <= u|w_i|
// and |w_i| <= |w'_i|/(1-u)); int8: R = (s/2) * sum |x_i|. Candidates: rows whose upper bound l'+R reaches the
// 8th largest lower bound l'-R. They contain the exact top-8 by construction; the tool checks that anyway.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/ref/model.h"

using namespace maavo;
using namespace maavo::cpu::ref;

namespace {

float bf16_rne(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

struct Router {
    int NE = 0, E = 0;
    std::vector<float> w;      // [NE][E] exact F32
    std::vector<float> wb;     // bf16 sketch
    std::vector<float> wi;     // int8 sketch, dequantized (q * s)
    std::vector<double> si;    // int8 scale per row
};

struct Stats {
    std::FILE* f = nullptr;
    int K = 8;
};

// candidates for an exact top-K given per-row sketch logits and radii
int candidates(const std::vector<double>& ls, const std::vector<double>& r, int K, const std::vector<double>& exact,
               int& violations) {
    const int n = static_cast<int>(ls.size());
    std::vector<double> lo(n);
    for (int i = 0; i < n; ++i) lo[i] = ls[i] - r[i];
    std::vector<double> s(lo);
    std::nth_element(s.begin(), s.begin() + (K - 1), s.end(), std::greater<double>());
    const double T = s[K - 1];
    int c = 0;
    std::vector<double> ex(exact);
    std::nth_element(ex.begin(), ex.begin() + (K - 1), ex.end(), std::greater<double>());
    const double TK = ex[K - 1];
    for (int i = 0; i < n; ++i) {
        const bool cand = ls[i] + r[i] >= T;
        c += cand;
        if (exact[i] > ls[i] + r[i] || exact[i] < lo[i]) ++violations;   // bound does not contain the exact logit
        if (exact[i] >= TK && !cand) ++violations;                        // a true top-K row was screened out
    }
    return c;
}

bool read_ids(const std::string& path, std::vector<std::int32_t>& out) {
    std::ifstream in(path);
    if (!in) return false;
    long long v;
    while (in >> v) out.push_back(static_cast<std::int32_t>(v));
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path, out, tokens;
    int gen = 0, threads = 4, batch = 256, first = 0, maxp = 1 << 30;
    std::vector<std::int32_t> eog;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
            return argv[++i];
        };
        if (s == "--model") model_path = next();
        else if (s == "--out") out = next();
        else if (s == "--tokens") tokens = next();
        else if (s == "--gen") gen = std::stoi(next());
        else if (s == "--threads") threads = std::stoi(next());
        else if (s == "--batch") batch = std::stoi(next());
        else if (s == "--first") first = std::stoi(next());
        else if (s == "--max") maxp = std::stoi(next());
        else if (s == "--eog") eog.push_back(std::stoi(next()));
        else { std::fprintf(stderr, "unknown argument %s\n", s.c_str()); return 2; }
    }
    if (model_path.empty() || out.empty() || tokens.empty()) {
        std::fprintf(stderr, "usage: maavo-headscreen-dump --model M --out PREFIX --tokens FILE [--gen N] [--threads 4] [--batch 256] [--first N] [--max N] [--eog ID]...\n");
        return 2;
    }
    std::vector<std::int32_t> ids;
    if (!read_ids(tokens, ids) || ids.empty()) { std::fprintf(stderr, "cannot read tokens %s\n", tokens.c_str()); return 1; }
    std::string err;
    auto gf = gguf::GgufFile::open(model_path, err);
    if (!gf) { std::fprintf(stderr, "cannot open model: %s\n", err.c_str()); return 1; }
    RefOptions ro;
    ro.n_threads = threads;
    auto model = RefModel::open(*gf, ro, err);
    if (!model) { std::fprintf(stderr, "cannot load model: %s\n", err.c_str()); return 1; }
    const auto& cfg = model->config();
    const int E = static_cast<int>(cfg.n_embd);
    const int NV = static_cast<int>(cfg.n_vocab);
    const int NL = static_cast<int>(cfg.n_layer);   // trunk layers
    const int NE = static_cast<int>(cfg.n_expert);
    const int K = static_cast<int>(cfg.n_expert_used);

    // routers
    std::vector<Router> routers(static_cast<std::size_t>(NL));
    for (int il = 0; il < NL; ++il) {
        const auto* t = gf->find_tensor("blk." + std::to_string(il) + ".ffn_gate_inp.weight");
        if (!t || t->type_id != 0 || t->ne[0] != static_cast<std::uint64_t>(E) || t->ne[1] != static_cast<std::uint64_t>(NE)) {
            std::fprintf(stderr, "router of layer %d: missing or not F32 [%d x %d]\n", il, E, NE);
            return 1;
        }
        Router& R = routers[static_cast<std::size_t>(il)];
        R.NE = NE; R.E = E;
        R.w.assign(reinterpret_cast<const float*>(t->data), reinterpret_cast<const float*>(t->data) + static_cast<std::size_t>(NE) * E);
        R.wb.resize(R.w.size()); R.wi.resize(R.w.size()); R.si.resize(NE);
        for (int e = 0; e < NE; ++e) {
            const float* w = R.w.data() + static_cast<std::size_t>(e) * E;
            float amax = 0.f;
            for (int i = 0; i < E; ++i) amax = std::max(amax, std::fabs(w[i]));
            const double s = amax / 127.0;
            R.si[e] = s;
            for (int i = 0; i < E; ++i) {
                R.wb[static_cast<std::size_t>(e) * E + i] = bf16_rne(w[i]);
                R.wi[static_cast<std::size_t>(e) * E + i] = s > 0 ? static_cast<float>(std::nearbyint(w[i] / s) * s) : 0.f;
            }
        }
    }

    std::FILE* fx = std::fopen((out + ".x").c_str(), "wb");
    std::FILE* ft = std::fopen((out + ".tsv").c_str(), "w");
    std::FILE* fr = std::fopen((out + ".rt.tsv").c_str(), "w");
    if (!fx || !ft || !fr) { std::fprintf(stderr, "cannot write %s.*\n", out.c_str()); return 1; }
    std::fprintf(ft, "idx\tpos\ttoken\tnext\tref_argmax\n");
    std::fprintf(fr, "pos\tlayer\tcand_bf16\tcand_int8\tviol_bf16\tviol_int8\tgap8_9\n");

    // the generated / teacher-forced token sequence (grows in gen mode)
    std::vector<std::int32_t> seq = ids;
    const int prompt_n = static_cast<int>(ids.size());
    std::vector<float> pending_x;   // result_norm rows of the current eval call
    Hooks hooks;
    hooks.tensor = [&](const char* name, int il, int pos0, int n, int width, const float* data) {
        if (std::strcmp(name, "result_norm") == 0) {
            pending_x.assign(data, data + static_cast<std::size_t>(n) * width);
            return;
        }
        if (std::strcmp(name, "hc_mixed_ffn") != 0 || il < 0 || il >= NL) return;
        const Router& R = routers[static_cast<std::size_t>(il)];
        std::vector<double> ex(NE), lb(NE), rb(NE), li(NE), ri(NE);
        for (int t = 0; t < n; ++t) {
            const float* x = data + static_cast<std::size_t>(t) * width;
            double l1 = 0;
            for (int i = 0; i < E; ++i) l1 += std::fabs(static_cast<double>(x[i]));
            for (int e = 0; e < NE; ++e) {
                const float* w = R.w.data() + static_cast<std::size_t>(e) * E;
                const float* b = R.wb.data() + static_cast<std::size_t>(e) * E;
                const float* q = R.wi.data() + static_cast<std::size_t>(e) * E;
                double a = 0, sb = 0, ab = 0, sq = 0;
                for (int i = 0; i < E; ++i) {
                    const double xi = x[i];
                    a += static_cast<double>(w[i]) * xi;
                    sb += static_cast<double>(b[i]) * xi;
                    ab += std::fabs(static_cast<double>(b[i]) * xi);
                    sq += static_cast<double>(q[i]) * xi;
                }
                const double u = 1.0 / 256.0;
                ex[e] = a; lb[e] = sb; rb[e] = u / (1 - u) * ab; li[e] = sq; ri[e] = 0.5 * R.si[e] * l1;
            }
            int vb = 0, vi = 0;
            const int cb = candidates(lb, rb, K, ex, vb);
            const int ci = candidates(li, ri, K, ex, vi);
            std::vector<double> s(ex);
            std::partial_sort(s.begin(), s.begin() + K + 1, s.end(), std::greater<double>());
            std::fprintf(fr, "%d\t%d\t%d\t%d\t%d\t%d\t%.6g\n", pos0 + t, il, cb, ci, vb, vi, s[K - 1] - s[K]);
        }
    };
    model->set_hooks(hooks);

    int saved = 0;
    auto save = [&](int pos, std::int32_t tok, std::int32_t nxt, const float* x, const float* logits) {
        std::fwrite(x, sizeof(float), static_cast<std::size_t>(E), fx);
        int am = 0;
        for (int v = 1; v < NV; ++v) if (logits[v] > logits[am]) am = v;
        std::fprintf(ft, "%d\t%d\t%d\t%d\t%d\n", saved, pos, tok, nxt, am);
        ++saved;
    };

    std::vector<float> logits;
    if (gen == 0) {
        const int n = std::min<int>(static_cast<int>(seq.size()), maxp);
        for (int p0 = 0; p0 < n; p0 += batch) {
            const int m = std::min(batch, n - p0);
            std::vector<std::int32_t> pos(m);
            std::iota(pos.begin(), pos.end(), p0);
            std::vector<std::uint8_t> want(m);
            for (int i = 0; i < m; ++i) want[i] = (p0 + i >= first) ? 1 : 0;
            pending_x.clear();
            model->eval(seq.data() + p0, pos.data(), m, want.data(), &logits);
            int k = 0;
            for (int i = 0; i < m; ++i) {
                if (!want[i]) continue;
                const int p = p0 + i;
                save(p, seq[p], p + 1 < static_cast<int>(seq.size()) ? seq[p + 1] : -1,
                     pending_x.data() + static_cast<std::size_t>(k) * E, logits.data() + static_cast<std::size_t>(k) * NV);
                ++k;
            }
            std::fprintf(stderr, "tf %d / %d\n", p0 + m, n);
        }
    } else {
        // prefill the prompt in batches, logits for the last position only
        for (int p0 = 0; p0 < prompt_n; p0 += batch) {
            const int m = std::min(batch, prompt_n - p0);
            std::vector<std::int32_t> pos(m);
            std::iota(pos.begin(), pos.end(), p0);
            std::vector<std::uint8_t> want(m, 0);
            if (p0 + m == prompt_n) want[m - 1] = 1;
            pending_x.clear();
            model->eval(seq.data() + p0, pos.data(), m, want.data(), &logits);
        }
        for (int g = 0; g < gen; ++g) {
            int am = 0;
            for (int v = 1; v < NV; ++v) if (logits[v] > logits[am]) am = v;
            const int p = static_cast<int>(seq.size()) - 1;
            save(p, seq.back(), am, pending_x.data(), logits.data());
            seq.push_back(am);
            if (std::find(eog.begin(), eog.end(), am) != eog.end()) break;
            std::int32_t pp = p + 1;
            std::uint8_t w1 = 1;
            pending_x.clear();
            model->eval(&seq.back(), &pp, 1, &w1, &logits);
            if ((g + 1) % 16 == 0) std::fprintf(stderr, "gen %d / %d\n", g + 1, gen);
        }
    }
    std::fclose(fx); std::fclose(ft); std::fclose(fr);
    std::fprintf(stderr, "saved %d positions to %s.x\n", saved, out.c_str());
    return 0;
}
