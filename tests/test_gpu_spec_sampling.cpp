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
#include <filesystem>
#include <map>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/sampling.h"
#include "core/tokenizer/tokenizer.h"
#include "engine/engine.h"
#include "engine/spec.h"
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
        for (int j = 1; j <= 3; ++j) { s.drafted += st.reached[j]; s.drafted_accepted += st.accepted[j]; }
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

    // A: temperature 1, no filters; fixed k = 2.  B: filters and penalties; adaptive k up to 3.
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
    kB.adaptive = true;
    kB.kmax = 3;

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
    e.eval_window_keep(win, 4, n, am);
    sampling::Params sp;
    sp.temperature = 1.0f;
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
