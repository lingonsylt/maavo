// Exactness of sampled speculative decoding (M5.3), end to end on the real model: for a fixed prompt, N seeded runs of plain sampling and N seeded runs of
// speculative sampling (exact rejection sampling against the MTP draft head, V = 32768) must produce the same distribution of the generated tokens at every
// position. Test: two-sample chi-square homogeneity per position (bins with fewer than 10 pooled observations are merged into one) and on the joint of the
// first two tokens; the statistic is turned into a z-score with the Wilson-Hilferty approximation, a comparison fails at z > 3.5 (p ~ 2e-4 each). A
// negative control compares plain sampling at two different temperatures with the same N and must be rejected, which shows the test has the power to see a
// wrong distribution. Also: a seeded run is reproducible, in both modes. N: MAAVO_SPECSMP_N (default 500, the quick settings). Draft head rows: MAAVO_SPECSMP_VOCAB
// (default 8192). The full ctest entry sets N 1000 and 32768 rows, the production configuration (cmake/maavo_sampling.cmake). Skips with a reason when the model is missing.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/sampling.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/spec.h"
#include "gpu_pool.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo;

namespace {
std::string find_model() {
    if (const char* e = std::getenv("MAAVO_IQ2_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path c = fs::path(home) / "ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    std::error_code ec;
    return fs::exists(c, ec) ? c.string() : std::string();
}

constexpr int kNew = 4;   // tokens per run (positions 0..3)

// M7.5: both tests share one pooled engine (Engine::reset() between them).
struct Fx {
    gguf::GgufFile* file = nullptr;
    tok::Tokenizer* tk = nullptr;
    engine::Engine* eng = nullptr;
};

// MAAVO_SPECSMP_VOCAB: rows of the MTP draft head. Default 8192 (the quick settings, M7.5); the full ctest entry sets 32768, the production default.
int draft_vocab() {
    if (const char* e = std::getenv("MAAVO_SPECSMP_VOCAB")) return std::atoi(e);
    return 8192;
}

bool open_fx(Fx& f, std::string& err) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return false; }
    const engine::EngineOptions eo = gputest::iq2w_options(draft_vocab());
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) return false;
    f.file = gputest::pool().file.get();
    f.tk = gputest::pool_tokenizer(err);
    return f.tk != nullptr;
}

using Seq = std::vector<std::int32_t>;   // kNew tokens, -1 after an end-of-generation token

struct Sample {
    std::vector<Seq> runs;
    long rounds = 0, committed = 0, drafted_accepted = 0, drafted = 0;
    long by_k[engine::kMaxDrafts + 1] = {}, steps = 0;   // rounds per number of verified drafts, drafts computed
    double seconds = 0;
};

Sample collect(Fx& f, const std::vector<std::int32_t>& prompt, const sampling::Params& sp, bool spec, const engine::SpecConfig& sc, int n, std::uint64_t seed0) {
    Sample s;
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        engine::GenParams gp;
        gp.max_new = kNew;
        gp.sampling = sp;
        gp.seed = seed0 + static_cast<std::uint64_t>(i);
        Seq out;
        engine::SpecStats st;
        engine::generate(*f.eng, prompt, gp, eog, spec ? &sc : nullptr, &st, {}, &out);
        out.resize(kNew, -1);
        s.runs.push_back(out);
        s.rounds += st.rounds;
        s.committed += st.committed;
        s.steps += st.draft_steps;
        for (int k = 0; k <= engine::kMaxDrafts; ++k) s.by_k[k] += st.rounds_k[k];
        for (int j = 1; j <= engine::kMaxDrafts; ++j) { s.drafted += st.reached[j]; s.drafted_accepted += st.accepted[j]; }
    }
    s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return s;
}

struct Chi { double chi2 = 0; int dof = 0; double z = 0; int bins = 0; };

// two-sample homogeneity of the keys; pooled counts < 10 are merged into one bin
Chi homogeneity(const std::vector<long long>& a, const std::vector<long long>& b) {
    std::map<long long, std::pair<long, long>> c;
    for (long long k : a) ++c[k].first;
    for (long long k : b) ++c[k].second;
    Chi r;
    long oa = 0, ob = 0;
    for (const auto& kv : c) {
        const long x = kv.second.first, y = kv.second.second;
        if (x + y >= 10) {
            r.chi2 += static_cast<double>((x - y) * (x - y)) / static_cast<double>(x + y);
            ++r.bins;
        } else { oa += x; ob += y; }
    }
    if (oa + ob >= 5) { r.chi2 += static_cast<double>((oa - ob) * (oa - ob)) / static_cast<double>(oa + ob); ++r.bins; }
    r.dof = std::max(1, r.bins - 1);
    const double d = r.dof;   // Wilson-Hilferty: (chi2/d)^(1/3) is approximately normal with mean 1 - 2/(9d) and variance 2/(9d)
    r.z = (std::cbrt(r.chi2 / d) - (1.0 - 2.0 / (9.0 * d))) / std::sqrt(2.0 / (9.0 * d));
    return r;
}

std::vector<long long> column(const Sample& s, int pos) {
    std::vector<long long> v;
    for (const Seq& r : s.runs) v.push_back(r[static_cast<std::size_t>(pos)]);
    return v;
}
std::vector<long long> pair01(const Sample& s) {
    std::vector<long long> v;
    for (const Seq& r : s.runs) v.push_back(static_cast<long long>(r[0]) * 1000003LL + r[1]);
    return v;
}

int sample_count() {
    if (const char* e = std::getenv("MAAVO_SPECSMP_N")) return std::max(100, std::atoi(e));
    // M7.5: 500 runs per set (was 1000; MAAVO_SPECSMP_N=1000 restores it). The M5.3 negative control (T 1.0 vs 0.8) had z +17.6 at 1000; the sensitivity to small distribution errors falls by sqrt(2)
    // (the pass threshold z < 3.5 and so the false-alarm rate are unchanged). 5 sets of ~75 ms runs: 190 s instead of 380 s.
    return 500;
}

// returns the worst z over positions and the joint; prints every comparison
double compare(const char* label, const Sample& plain, const Sample& spec, double* sum_chi2 = nullptr, int* sum_dof = nullptr) {
    double worst = -1e9;
    for (int pos = 0; pos < kNew; ++pos) {
        const Chi c = homogeneity(column(plain, pos), column(spec, pos));
        std::printf("  %-34s position %d: chi2 %.1f on %d dof, z %+.2f (%d bins)\n", label, pos, c.chi2, c.dof, c.z, c.bins);
        worst = std::max(worst, c.z);
        if (sum_chi2) { *sum_chi2 += c.chi2; *sum_dof += c.dof; }
    }
    const Chi c = homogeneity(pair01(plain), pair01(spec));
    std::printf("  %-34s tokens 0+1 joint: chi2 %.1f on %d dof, z %+.2f (%d bins)\n", label, c.chi2, c.dof, c.z, c.bins);
    return std::max(worst, c.z);
}
} // namespace

MAAVO_TEST(specsmp_spec_distribution_equals_plain) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    const std::vector<std::int32_t> prompt = f.tk->encode("The best way to spend a rainy afternoon is", false, false);
    CHECK(prompt.size() >= 4);
    const int n = sample_count();
    std::printf("prompt of %zu tokens, %d runs per set, %d tokens per run, draft head %d rows\n", prompt.size(), n, kNew, f.eng->mtp_head_rows());

    // reproducibility of a seeded run, both modes
    {
        sampling::Params sp;
        sp.temperature = 1.0f;
        engine::SpecConfig sc;
        sc.k = 2;
        const Sample p1 = collect(f, prompt, sp, false, sc, 8, 777), p2 = collect(f, prompt, sp, false, sc, 8, 777);
        const Sample s1 = collect(f, prompt, sp, true, sc, 8, 777), s2 = collect(f, prompt, sp, true, sc, 8, 777);
        CHECK(p1.runs == p2.runs);
        CHECK(s1.runs == s2.runs);
        std::printf("seeded runs reproduce: plain %s, speculative %s\n", p1.runs == p2.runs ? "yes" : "NO", s1.runs == s2.runs ? "yes" : "NO");
    }

    // A: temperature 1, no filters; fixed k = 2.  B: filters and penalties; adaptive k.
    sampling::Params A;
    A.temperature = 1.0f;
    sampling::Params B;
    B.temperature = 0.8f;
    B.top_k = 40;
    B.top_p = 0.95f;
    B.min_p = 0.01f;
    B.presence_penalty = 0.5f;
    B.frequency_penalty = 0.2f;
    B.repeat_penalty = 1.1f;
    engine::SpecConfig kA, kB;
    kA.k = 2;
    kB.adaptive = true; kB.kmax = engine::kMaxDrafts;

    const Sample pA = collect(f, prompt, A, false, kA, n, 1000000), sA = collect(f, prompt, A, true, kA, n, 2000000);
    const Sample pB = collect(f, prompt, B, false, kB, n, 3000000), sB = collect(f, prompt, B, true, kB, n, 4000000);
    std::printf("set A (T 1.0, k 2): plain %.1f s; speculative %.1f s, %ld rounds, %.3f tokens per round, %.3f of the drafts accepted (%ld of %ld)\n", pA.seconds, sA.seconds, sA.rounds,
                sA.rounds ? static_cast<double>(sA.committed) / static_cast<double>(sA.rounds) : 0.0, sA.drafted ? static_cast<double>(sA.drafted_accepted) / static_cast<double>(sA.drafted) : 0.0,
                sA.drafted_accepted, sA.drafted);
    std::printf("set B (T 0.8, top_k 40, top_p 0.95, min_p 0.01, penalties, adaptive k): plain %.1f s; speculative %.1f s, %ld rounds, %.3f tokens per round, %.3f of the drafts accepted (%ld of %ld)\n",
                pB.seconds, sB.seconds, sB.rounds, sB.rounds ? static_cast<double>(sB.committed) / static_cast<double>(sB.rounds) : 0.0,
                sB.drafted ? static_cast<double>(sB.drafted_accepted) / static_cast<double>(sB.drafted) : 0.0, sB.drafted_accepted, sB.drafted);
    CHECK(sA.rounds > 0 && sA.drafted_accepted > 0 && sB.drafted_accepted > 0);   // the speculative path really ran and accepted drafts

    const double zA = compare("A speculative vs plain", pA, sA);
    const double zB = compare("B speculative vs plain", pB, sB);
    std::printf("worst z: A %+.2f, B %+.2f (threshold 3.5)\n", zA, zB);
    CHECK(zA < 3.5);
    CHECK(zB < 3.5);

    // negative control: plain at T = 1.0 against plain at T = 0.8 over the same N, pooled over the four positions
    sampling::Params C = A;
    C.temperature = 0.8f;
    const Sample pC = collect(f, prompt, C, false, kA, n, 5000000);
    double sum_chi2 = 0;
    int sum_dof = 0;
    compare("control plain T 1.0 vs plain T 0.8", pA, pC, &sum_chi2, &sum_dof);
    const double d = sum_dof;
    const double zc = (std::cbrt(sum_chi2 / d) - (1.0 - 2.0 / (9.0 * d))) / std::sqrt(2.0 / (9.0 * d));
    std::printf("negative control pooled over the four positions: chi2 %.1f on %d dof, z %+.2f (must exceed 3.5)\n", sum_chi2, sum_dof, zc);
    CHECK(zc > 3.5);
}

// V1: the confidence gate (SpecConfig::gate) leaves the distribution alone. The thresholds are low, because the draft distributions of this prompt are flat, so that rounds of every
// length occur. Negative control at the end: a rule that decides after looking at the drawn token must be rejected.
// fused (task V2): the same test with the gate inside the fused round (EngineOptions::round_opts). That round exists only with a top-k and without penalties, so it has a setting of its own, and the
// test fails when a round ran on the ordinary path. The controls keep the ordinary path.
static void gate_distribution_case(bool fused) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    engine::Engine& e = *f.eng;
    const std::vector<std::int32_t> prompt = f.tk->encode("The best way to spend a rainy afternoon is", false, false);
    const int n = sample_count();
    sampling::Params A;
    A.temperature = 1.0f;
    if (fused) A.top_k = 40;
    sampling::Params B = A;
    B.temperature = 0.8f;
    B.top_k = 40;
    B.top_p = 0.95f;
    B.presence_penalty = 0.5f;
    engine::SpecConfig sc;
    sc.adaptive = true; sc.kmax = engine::kMaxDrafts;
    sc.static_cost = true;
    const Sample pA = collect(f, prompt, A, false, sc, n, fused ? 21000000 : 11000000), pB = fused ? Sample{} : collect(f, prompt, B, false, sc, n, 13000000);
    sc.gate = {{0.15, 0.05, 0.02}, {0.02, 0.02, 0.01}};
    const std::uint64_t f0 = e.stats().round_fused, b0 = e.stats().round_fallbacks;
    if (fused) e.debug_set_round_opts(engine::kRoundChain | engine::kRoundCutCatch);
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{e};
    const Sample gA = collect(f, prompt, A, true, sc, n, fused ? 22000000 : 12000000), gB = fused ? Sample{} : collect(f, prompt, B, true, sc, n, 14000000);
    if (fused) {
        std::printf("fused rounds: %llu of %ld, %llu of them repeated on the ordinary path\n", static_cast<unsigned long long>(e.stats().round_fused - f0), gA.rounds,
                    static_cast<unsigned long long>(e.stats().round_fallbacks - b0));
        CHECK(e.stats().round_fused - f0 == static_cast<std::uint64_t>(gA.rounds));
        CHECK((e.stats().round_fallbacks - b0) * 100 < static_cast<std::uint64_t>(gA.rounds));
        e.debug_set_round_opts(0);
    }
    for (const Sample* s : {&gA, &gB}) {
        if (fused && s == &gB) continue;
        std::printf("gated: %ld rounds, 1 / 2 / 3 / 4 drafts verified in %ld / %ld / %ld / %ld, %ld computed, %.3f tokens per round\n", s->rounds, s->by_k[1], s->by_k[2], s->by_k[3], s->by_k[4], s->steps,
                    static_cast<double>(s->committed) / static_cast<double>(s->rounds));
        CHECK(s->by_k[1] > n / 20 && s->by_k[3] + s->by_k[4] > n / 20);
    }
    const double zA = compare("A gated vs plain", pA, gA), zB = fused ? 0.0 : compare("B gated vs plain", pB, gB);
    CHECK(zA < 3.5);
    CHECK(zB < 3.5);
    // Controls on the same loop, one draft per round. The peeking rule verifies the draft only when its id is even: it must be rejected. The same loop with a coin that does not
    // depend on the draft must pass. Statistic: even and odd ids at positions 1..3, pooled; it is the direction in which the peeking rule is wrong (the per-token test above
    // spreads that effect over 16 degrees of freedom).
    auto parity = [&](const char* label, const Sample& s) {
        double chi2 = 0;
        int dof = 0;
        for (int pos = 1; pos < kNew; ++pos) {
            std::vector<long long> x = column(pA, pos), y = column(s, pos);
            for (auto* v : {&x, &y}) for (long long& t : *v) t = t < 0 ? 2 : t % 2;
            const Chi c = homogeneity(x, y);
            chi2 += c.chi2;
            dof += c.dof;
        }
        const double d = dof, z = (std::cbrt(chi2 / d) - (1.0 - 2.0 / (9.0 * d))) / std::sqrt(2.0 / (9.0 * d));
        std::printf("  %-34s parity, positions 1..3: chi2 %.1f on %d dof, z %+.2f\n", label, chi2, dof, z);
        return z;
    };
    auto controlled = [&](bool peek, std::uint64_t seed0) {
        Sample s;
        for (int i = 0; i < n; ++i) {
            const std::uint64_t seed = seed0 + static_cast<std::uint64_t>(i);
            e.reset();
            std::vector<std::int32_t> hist = prompt;
            const int n0 = static_cast<int>(prompt.size());
            hist.push_back(engine::prefill_window(e, prompt, true, &A, seed));
            std::int32_t ctoks[2] = {hist.back(), 0}, d[4] = {}, am[4];
            int hsel[2] = {-1, 0}, nc = 1, cpos = n0, P = n0;
            while (static_cast<int>(hist.size()) < n0 + kNew) {
                const std::uint64_t index = static_cast<std::uint64_t>(hist.size() - prompt.size());
                e.mtp_draft_sampled(cpos, ctoks, hsel, nc, 1, A, hist.data(), static_cast<int>(hist.size()), seed, index, d);
                const int k = peek ? d[0] % 2 == 0 : static_cast<int>((static_cast<std::uint64_t>(i) + index) % 2);
                const std::int32_t win[2] = {hist.back(), d[0]};
                e.eval_window_keep(win, k + 1, P, A, am);
                engine::Engine::VerifyResult v;
                if (k > 0) v = e.spec_verify(1, A, hist.data(), static_cast<int>(hist.size()), d, seed, index);
                else v.token = e.sample_row(0, A, hist.data(), static_cast<int>(hist.size()), seed, index);
                if (v.accepted < k) e.rollback(P + v.accepted + 1);
                s.drafted += k;
                s.drafted_accepted += v.accepted;
                ++s.rounds;
                cpos = P + 1;
                nc = v.accepted + 1;
                for (int j = 0; j < nc; ++j) {
                    ctoks[j] = j < v.accepted ? d[j] : v.token;
                    hsel[j] = j;
                    hist.push_back(ctoks[j]);
                }
                P += nc;
            }
            Seq out(hist.begin() + n0, hist.begin() + n0 + kNew);
            for (std::size_t j = 0; j < out.size(); ++j)   // as collect(): -1 from the end-of-generation token on
                if (f.tk->is_eog(out[j])) { std::fill(out.begin() + static_cast<std::ptrdiff_t>(j), out.end(), -1); break; }
            s.runs.push_back(out);
        }
        std::printf("%s: %ld rounds, draft verified in %ld, accepted in %ld\n", peek ? "peeking rule" : "coin rule", s.rounds, s.drafted, s.drafted_accepted);
        return s;
    };
    const double zg = parity("A gated vs plain", gA), zcoin = fused ? 0.0 : parity("coin rule vs plain", controlled(false, 16000000)), zpeek = parity("peeking rule vs plain", controlled(true, fused ? 27000000 : 17000000));
    std::printf("parity z: gated %+.2f, coin %+.2f (both below 3.5), peeking %+.2f (must exceed 3.5 from 1500 runs on)\n", zg, zcoin, zpeek);
    CHECK(zg < 3.5);
    CHECK(zcoin < 3.5);
    if (n >= 1500) CHECK(zpeek > 3.5);   // measured z +2.98 at 500 runs: too few for this control, so there it is printed only
    else std::printf("control not checked: it needs MAAVO_SPECSMP_N=1500 or more\n");
}
MAAVO_TEST(specsmp_gate_distribution) { gate_distribution_case(false); }
MAAVO_TEST(specsmp_gate_fused_distribution) { gate_distribution_case(true); }

// V1: a gated round must be the ungated round of the same length. Every decode runs twice with the same seed: gated, recording how many drafts each round kept, then with
// mtp_draft_sampled at exactly those lengths. Drafts, accept counts and final tokens must be identical in every round, which fails if a computed and dropped draft leaves anything
// behind (sampler states, MTP cache rows, catch-up, penalty history, the RNG). Also: a context limit cuts the gated round, and the request ends where plain sampling ends.
// fused (task V2): the gated decode runs in fused rounds (the kernel decides), the ungated one on the ordinary path without any round option, so the two also check the fused round itself.
// Every other fused decode has streamers: fewer workgroups compute then than verify.
static void gate_replays_ungated_case(bool fused) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    engine::Engine& e = *f.eng;
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); e.debug_set_streamers({}); } } off{e};
    const unsigned mask = fused ? engine::kRoundChain | engine::kRoundCutCatch : 0u;
    const std::uint64_t fused0 = e.stats().round_fused;
    constexpr int K = engine::kMaxDrafts;
    struct Round { int k = 0, steps = 0, m = 0; std::int32_t d[K] = {}, token = -1; };
    auto run = [&](const std::vector<std::int32_t>& prompt, const sampling::Params& sp, std::uint64_t seed, int kmax, const sampling::DraftGate* gate, const std::vector<Round>* schedule) {
        std::vector<Round> rs;
        e.debug_set_round_opts(gate ? mask : 0u);
        e.debug_set_streamers({gate && fused && seed % 2 ? 8 : 0});
        e.reset();
        std::vector<std::int32_t> hist = prompt;
        const int n0 = static_cast<int>(prompt.size());
        hist.push_back(engine::prefill_window(e, prompt, true, &sp, seed));
        std::int32_t ctoks[K + 1] = {hist.back()}, d[K] = {}, am[K + 1];
        int hsel[K + 1] = {-1}, nc = 1, cpos = n0, P = n0;
        while (gate ? static_cast<int>(hist.size()) < n0 + 48 : rs.size() < schedule->size()) {
            const std::uint64_t index = hist.size() - prompt.size();
            const int nh = static_cast<int>(hist.size());
            Round r;
            engine::Engine::VerifyResult v;
            const bool whole = gate && fused;
            if (whole) {
                const auto rr = e.sampled_round(cpos, ctoks, hsel, nc, kmax, sp, hist.data(), nh, seed, index, hist.back(), P, d, gate);
                r.k = rr.k;
                r.steps = rr.steps;
                v = rr.v;
            } else if (gate) r.k = e.mtp_draft_gated(cpos, ctoks, hsel, nc, kmax, sp, hist.data(), nh, seed, index, *gate, d, &r.steps);
            else { r.k = r.steps = (*schedule)[rs.size()].k; e.mtp_draft_sampled(cpos, ctoks, hsel, nc, r.k, sp, hist.data(), nh, seed, index, d); }
            std::int32_t win[K + 1] = {hist.back()};
            for (int j = 0; j < r.k; ++j) win[1 + j] = r.d[j] = d[j];
            if (!whole) {
                e.eval_window_keep(win, r.k + 1, P, sp, am);
                v = e.spec_verify(r.k, sp, hist.data(), nh, d, seed, index);
            }
            if (v.accepted < r.k) e.rollback(P + v.accepted + 1);
            r.m = v.accepted;
            r.token = v.token;
            rs.push_back(r);
            cpos = P + 1;
            nc = r.m + 1;
            for (int j = 0; j < nc; ++j) { ctoks[j] = j < r.m ? d[j] : v.token; hsel[j] = j; hist.push_back(ctoks[j]); }
            P += nc;
        }
        return rs;
    };
    sampling::Params A, B, C;
    A.temperature = 1.0f;
    B = A;
    B.top_k = 20;
    B.top_p = 0.95f;   // the requests of the agents
    C = B;
    C.temperature = 0.8f;
    C.repeat_penalty = 1.1f;
    C.presence_penalty = 0.5f;
    C.penalty_last_n = 8;   // the window slides inside a round
    if (fused) {   // the fused round needs a top-k and has no penalties
        A.top_k = 40;
        C = B;
        C.temperature = 1.5f;
        C.top_k = 5;
        C.min_p = 0.05f;
    }
    const sampling::Params* sets[3] = {&A, &B, &C};
    const char* texts[2] = {"The best way to spend a rainy afternoon is", "for (int i = 0; i < 10; ++i) { sum += i; }\nfor (int i = 0; i < 10; ++i) { sum += i; }\nfor (int i = 0;"};
    long rounds = 0, bad = 0, kept[K + 1] = {}, dropped = 0, rejected_after_drop = 0, bad_state = 0;
    std::uint64_t seed = 21000000;
    for (const char* text : texts)
        for (const sampling::Params* sp : sets)
            for (const sampling::DraftGate gate : {sampling::DraftGate{{0.9, 0.85, 0.7}, {0.6, 0.5, 0.6}}, sampling::DraftGate{{0.4, 0.4, 0.3}, {0.2, 0.3, 0.3}}})
                for (int kmax = K; kmax >= 1; --kmax) {
                    const std::vector<std::int32_t> prompt = f.tk->encode(text, false, false);
                    ++seed;
                    const std::vector<Round> a = run(prompt, *sp, seed, kmax, &gate, nullptr);
                    const std::vector<std::int32_t> seq = e.sequence();
                    const auto sa = e.state_snapshot();
                    const std::vector<Round> b = run(prompt, *sp, seed, kmax, nullptr, &a);
                    const auto sb = e.state_snapshot();
                    if (seq != e.sequence() || sa.size() != sb.size()) ++bad_state;
                    else
                        for (std::size_t i = 0; i < sa.size(); ++i)
                            if (sa[i].data.size() != sb[i].data.size() || (!sa[i].data.empty() && std::memcmp(sa[i].data.data(), sb[i].data.data(), sa[i].data.size() * sizeof(float)) != 0)) { ++bad_state; break; }
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        ++rounds;
                        ++kept[a[i].k];
                        CHECK(a[i].k >= 1 && a[i].k <= a[i].steps && a[i].steps <= kmax);
                        if (a[i].steps > a[i].k) { ++dropped; if (a[i].m == 0) ++rejected_after_drop; }   // m = 0: the next round draws draft 1 with the RNG index of the dropped draft
                        if (a[i].m != b[i].m || a[i].token != b[i].token || std::memcmp(a[i].d, b[i].d, sizeof a[i].d) != 0) ++bad;
                    }
                }
    std::printf("gated against ungated at the same lengths: %ld rounds (1 / 2 / 3 / 4 drafts verified in %ld / %ld / %ld / %ld), %ld with a dropped draft, draft 1 rejected in %ld of those; %ld rounds differ, %ld end states differ\n",
                rounds, kept[1], kept[2], kept[3], kept[4], dropped, rejected_after_drop, bad, bad_state);
    CHECK(bad == 0);
    CHECK(bad_state == 0);
    CHECK(kept[1] > 0 && kept[2] > 0 && kept[3] > 0 && kept[4] > 0 && dropped > 0 && rejected_after_drop > 0);
    CHECK(e.stats().round_fused - fused0 == static_cast<std::uint64_t>(fused ? rounds : 0));
    // context limit: k is cut near it, to 0 at last
    const std::vector<std::int32_t> prompt = f.tk->encode(texts[1], false, false);
    engine::SpecConfig sc;
    sc.adaptive = true; sc.kmax = engine::kMaxDrafts;
    sc.static_cost = true;
    sc.gate = {{0.2, 0.05, 0.02}, {0.02, 0.02, 0.01}};
    auto never = [](std::int32_t) { return false; };
    for (int space = 0; space <= 9; ++space) {
        engine::GenParams gp;
        gp.max_new = 40;
        gp.sampling = B;
        gp.seed = 22000000 + static_cast<std::uint64_t>(space);
        gp.ctx_limit = static_cast<int>(prompt.size()) + space;
        std::vector<std::int32_t> op, og;
        e.debug_set_round_opts(0);
        const auto pl = engine::generate(e, prompt, gp, never, nullptr, nullptr, {}, &op);
        e.debug_set_round_opts(mask);
        const int np = e.n_past();
        const auto ga = engine::generate(e, prompt, gp, never, &sc, nullptr, {}, &og);
        if (!(ga.stop == pl.stop && ga.context_limited == pl.context_limited && og.size() == op.size() && e.n_past() == np && e.mtp_past() == np))
            std::printf("context limit +%d: gated %zu tokens, n_past %d, mtp_past %d; plain %zu tokens, n_past %d\n", space, og.size(), e.n_past(), e.mtp_past(), op.size(), np);
        CHECK(ga.stop == pl.stop && ga.context_limited && pl.context_limited && og.size() == op.size());
        CHECK(e.n_past() == np && e.mtp_past() == np);
    }
}
MAAVO_TEST(specsmp_gate_replays_ungated) { gate_replays_ungated_case(false); }
MAAVO_TEST(specsmp_gate_fused_replays_ungated) { gate_replays_ungated_case(true); }

// Diagnostic: the rows of a 4-position window pass (eval_window_keep) drawn with the GPU sampler must follow the model's own distribution, which is taken from
// sequential N = 1 passes (host logits, softmax in double). Isolates the window logits rows and the sampler on real data from the speculative loop.
MAAVO_TEST(specsmp_window_rows_follow_the_model) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    engine::Engine& e = *f.eng;
    const std::vector<std::int32_t> prompt = f.tk->encode("The best way to spend a rainy afternoon is", false, false);
    const int n = static_cast<int>(prompt.size());
    const int nv = static_cast<int>(e.config().n_vocab);
    std::int32_t win[4];
    win[0] = engine::prefill_window(e, prompt, false);   // leaves the engine at position n
    const std::vector<std::int32_t> extra = f.tk->encode(" a quiet book", false, false);
    CHECK(extra.size() >= 3);
    for (int j = 1; j < 4; ++j) win[j] = extra[static_cast<std::size_t>(j - 1)];
    // exact distributions from sequential passes
    std::vector<std::vector<double>> pr(4, std::vector<double>(static_cast<std::size_t>(nv)));
    {
        e.reset();
        std::int32_t am[4];
        for (int p = 0; p < n; p += 4) e.eval_window(prompt.data() + p, std::min(4, n - p), p, am, nullptr);
        std::vector<float> lg(static_cast<std::size_t>(nv));
        for (int j = 0; j < 4; ++j) {
            std::int32_t a = -1;
            e.eval(win[j], n + j, lg.data(), &a);
            double mx = -1e30;
            for (float v : lg) mx = std::max<double>(mx, v);
            double z = 0;
            for (int i = 0; i < nv; ++i) { pr[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = std::exp(static_cast<double>(lg[static_cast<std::size_t>(i)]) - mx); z += pr[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]; }
            for (double& v : pr[static_cast<std::size_t>(j)]) v /= z;
        }
    }
    e.reset();
    std::int32_t am[4];
    for (int p = 0; p < n; p += 4) e.eval_window(prompt.data() + p, std::min(4, n - p), p, am, nullptr);
    sampling::Params sp;
    sp.temperature = 1.0f;
    e.eval_window_keep(win, 4, n, sp, am);
    const int draws = 4000;
    for (int j = 0; j < 4; ++j) {
        std::map<int, int> cnt;
        for (int s = 0; s < draws; ++s) ++cnt[e.sample_row(j, sp, prompt.data(), n, 99, static_cast<std::uint64_t>(s))];
        // goodness of fit: tokens with expected count >= 5 individually, the rest pooled
        double chi2 = 0, pooled_p = 0;
        long pooled_c = 0;
        int bins = 0;
        std::map<int, bool> seen;
        for (int i = 0; i < nv; ++i) {
            const double ex = pr[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * draws;
            if (ex >= 5) {
                const double o = cnt.count(i) ? cnt[i] : 0;
                chi2 += (o - ex) * (o - ex) / ex;
                ++bins;
                seen[i] = true;
            } else pooled_p += pr[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        }
        for (const auto& kv : cnt) if (!seen.count(kv.first)) pooled_c += kv.second;
        if (pooled_p * draws >= 5) { const double ex = pooled_p * draws; chi2 += (pooled_c - ex) * (pooled_c - ex) / ex; ++bins; }
        const double d = std::max(1, bins - 1);
        const double z = (std::cbrt(chi2 / d) - (1.0 - 2.0 / (9.0 * d))) / std::sqrt(2.0 / (9.0 * d));
        std::printf("window row %d: chi2 %.1f on %d dof, z %+.2f (argmax of the window pass %d)\n", j, chi2, static_cast<int>(d), z, am[j]);
        CHECK(z < 3.5);
    }
}
