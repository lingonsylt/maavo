// The window kernel over several sessions (Engine::eval_ms, decode_window_ms1..ms4). One pass evaluates tokens of up to four sessions: the live sequence (session 0, flat KV) and
// secondaries (paged KV, own recurrent-state rings). Acceptance (a) of docs/design/m10_concurrency.md section 7: every token's logits and argmax equal those of the same
// session's own eval_window passes, bit for bit, for C = 1..4 sessions per pass at different depths, with per-session rollback in between.
//   window_ms_exact_quick   UD-IQ2_XXS, the canonical pooled engine (F16 KV, max_ctx 2304): depths 2044 / 1021 / 300 / 39, so passes cross a KV page boundary and
//                           the 2048-position start of the indexer top-k path while other sessions of the same pass stay below it (quick tier)
//   window_ms_exact_depths  UD-IQ4_XS in the production configuration (expert cache, int8 KV, MTP, batched prefill): two sessions near 32K and two near 4K; passes
//                           with only the 4K sessions, only the 32K sessions and mixed ones
// Skips with a reason when the model file is missing.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/sampling.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_pool.h"
#include "test_framework.h"

using namespace maavo;

namespace {

// deterministic token of session s at position p (step 0: the fill; later steps change it, so a rolled-back position is re-evaluated with another token)
std::int32_t mtok(int s, int p, int step) {
    const std::uint64_t h = (std::uint64_t(p) * 7919u + std::uint64_t(s) * 104729u + std::uint64_t(step) * 1299709u + 13u) % 200000u;
    return static_cast<std::int32_t>(h + 100);
}

struct Run { int s, n, keep; };   // session (0: the live sequence), tokens, tokens kept afterwards (rollback when keep < n)
using Pass = std::vector<Run>;

struct Row { int s, step, i; std::int32_t am; std::vector<float> lg; };

std::size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
    return d;
}

// Runs the pass schedule twice from the same session states: once per session with eval_window / rollback (the reference), once with eval_ms / ms_rollback.
// load(s) puts session s's start state into the live sequence (reference); start_ms() puts session 0's start state live (the secondaries stay in their slots).
template <class Load, class StartMs>
void compare(engine::Engine& e, const std::vector<Pass>& passes, int nsess, Load load, StartMs start_ms, std::size_t& rows, std::size_t& bad, const char* tag) {
    const std::size_t V = e.n_vocab();
    std::vector<Row> ref, got;
    // reference: each session alone
    for (int s = 0; s < nsess; ++s) {
        load(s);
        int step = 0;
        for (const Pass& P : passes)
            for (const Run& r : P) {
                if (r.s != s) continue;
                ++step;
                const int np = e.n_past();
                std::vector<std::int32_t> t(r.n), am(r.n);
                for (int i = 0; i < r.n; ++i) t[i] = mtok(s, np + i, step);
                std::vector<float> lg(std::size_t(r.n) * V);
                e.eval_window(t.data(), r.n, np, am.data(), lg.data());
                for (int i = 0; i < r.n; ++i) ref.push_back({s, step, i, am[i], std::vector<float>(lg.begin() + std::ptrdiff_t(i * V), lg.begin() + std::ptrdiff_t((i + 1) * V))});
                if (r.keep < r.n) e.rollback(np + r.keep);
            }
    }
    // multi-session passes
    start_ms();
    std::vector<int> step(nsess, 0);
    double ms_sum = 0;
    for (const Pass& P : passes) {
        std::vector<std::vector<std::int32_t>> toks(P.size());
        std::vector<engine::Engine::MsRun> mr(P.size());
        int N = 0;
        for (std::size_t k = 0; k < P.size(); ++k) {
            const Run& r = P[k];
            const int np = e.ms_n_past(r.s);
            ++step[r.s];
            toks[k].resize(r.n);
            for (int i = 0; i < r.n; ++i) toks[k][i] = mtok(r.s, np + i, step[r.s]);
            mr[k].sid = r.s;
            mr[k].tokens = toks[k].data();
            mr[k].n = r.n;
            N += r.n;
        }
        std::vector<std::int32_t> am(N);
        std::vector<float> lg(std::size_t(N) * V);
        const auto t0 = std::chrono::steady_clock::now();
        e.eval_ms(mr.data(), static_cast<int>(mr.size()), am.data(), lg.data());
        ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int row = 0;
        for (const Run& r : P) {
            for (int i = 0; i < r.n; ++i, ++row)
                got.push_back({r.s, step[r.s], i, am[row], std::vector<float>(lg.begin() + std::ptrdiff_t(row * V), lg.begin() + std::ptrdiff_t((row + 1) * V))});
            if (r.keep < r.n) e.ms_rollback(r.s, e.ms_n_past(r.s) - (r.n - r.keep));
        }
    }
    std::size_t nb = 0, n = 0;
    for (const Row& g : got) {
        const Row* f = nullptr;
        for (const Row& x : ref) if (x.s == g.s && x.step == g.step && x.i == g.i) { f = &x; break; }
        ++n;
        if (!f) { ++nb; continue; }
        const std::size_t d = bit_diff(f->lg, g.lg);
        if (d != 0 || f->am != g.am) {
            ++nb;
            if (nb <= 5) std::printf("       %s: session %d step %d token %d: %zu logits differ, argmax %d / %d\n", tag, g.s, g.step, g.i, d, f->am, g.am);
        }
    }
    std::printf("       %s: %zu of %zu rows bit-identical to the per-session window passes (%zu passes, %.2f ms per eval_ms with host copies of the logits)\n", tag, n - nb, n, passes.size(),
                ms_sum / double(passes.size()));
    rows += n;
    bad += nb + (ref.size() != got.size() ? 1 : 0);
}

// The pass schedule: C = 1..4 sessions per pass, the live sequence present or absent, 1 or 2 tokens per secondary run (ring 3), up to 4 for the live sequence, rollbacks
const std::vector<Pass> kPasses = {
    {{0, 2, 2}, {1, 1, 1}, {2, 1, 1}},           // C=3
    {{0, 1, 1}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}}, // C=4, k=0
    {{1, 2, 1}, {2, 2, 2}},                      // C=2, k=1, no live sequence; session 1 keeps one
    {{0, 2, 1}, {3, 2, 2}},                      // C=2, k=1 with the live sequence; it keeps one
    {{0, 1, 1}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}}, // C=4
    {{3, 2, 0}},                                 // one secondary alone, both tokens rolled back
    {{0, 1, 1}, {1, 2, 2}, {3, 1, 1}},           // C=3
    {{2, 2, 2}, {0, 1, 1}, {1, 1, 1}},           // C=3, a secondary first in the pass
    {{0, 1, 1}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}}, // C=4
    {{0, 4, 3}},                                 // the live sequence alone, N=4
    {{3, 2, 2}, {2, 2, 2}},                      // C=2, k=1, no live sequence
    {{0, 1, 1}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}}, // C=4
};

} // namespace

MAAVO_TEST(window_ms_exact_quick) {
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    engine::Engine* e = gputest::pool_engine(path, gputest::iq2w_options(), err);
    if (!e) { std::printf("engine open failed: %s\n", err.c_str()); CHECK(false); return; }
    const auto t0 = std::chrono::steady_clock::now();
    // secondaries 1..3 are sessions 1..3, secondary 4 keeps the start state of session 0 (the live sequence)
    if (!e->ms_configure(4, 3, std::size_t(80) * 2424832, err)) { std::printf("ms_configure: %s\n", err.c_str()); CHECK(false); return; }
    const engine::Engine::MsInfo mi = e->ms_info();
    std::printf("       ms: %d secondaries, ring %d, %d pages of %zu B (%s)\n", mi.sessions, mi.ring, mi.pages, mi.page_bytes, mi.int8 ? "int8" : "F16");
    const int depth[4] = {2044, 1021, 300, 39};
    auto fill = [&](int s) {
        e->reset();
        for (int p = 0; p < depth[s]; p += 4) {
            const int n = std::min(4, depth[s] - p);
            std::int32_t t[4];
            for (int i = 0; i < n; ++i) t[i] = mtok(s, p + i, 0);
            e->eval_window(t, n, p, nullptr, nullptr);
        }
    };
    const std::size_t V = e->n_vocab();
    for (int s = 3; s >= 0; --s) {
        fill(s);
        CHECK(e->ms_store(s == 0 ? 4 : s, err));
        CHECK(e->ms_n_past(s == 0 ? 4 : s) == depth[s]);
    }
    // ms_store / ms_load round trip: the next token's logits after ms_load equal those of the live sequence it was stored from
    {
        const std::int32_t t = mtok(0, depth[0], 77);
        std::vector<float> a(V), b(V);
        std::int32_t am = 0, bm = 0;
        e->eval_window(&t, 1, depth[0], &am, a.data());
        e->rollback(depth[0]);
        CHECK(e->ms_load(4, err));
        CHECK(e->sequence() == e->ms_sequence(4));
        e->eval_window(&t, 1, depth[0], &bm, b.data());
        const std::size_t d = bit_diff(a, b);
        std::printf("       ms_store / ms_load round trip at %d: %zu of %zu logits differ\n", depth[0], d, V);
        CHECK(d == 0 && am == bm);
    }
    auto load = [&](int s) {
        CHECK(e->ms_load(s == 0 ? 4 : s, err));
        CHECK(e->n_past() == depth[s]);
    };
    auto start_ms = [&]() { CHECK(e->ms_load(4, err)); };
    std::size_t rows = 0, bad = 0;
    compare(*e, kPasses, 4, load, start_ms, rows, bad, "F16, depths 2044 / 1021 / 300 / 39");
    CHECK(rows > 0);
    CHECK(bad == 0);
    // sampling of pass rows (eval_ms_keep + sample_row): a C=4 pass, 8 draws per row at T=0.8 / top_k 40 / top_p 0.95 / repeat penalty 1.1 or none with the session's own history,
    // equal to the draws from that session's own eval_window_keep row. The penalty needs all logits; without it the pass computes the best 40 only.
    for (const float penalty : {1.1f, 1.f}) {
        sampling::Params sp;
        sp.temperature = 0.8f;
        sp.top_k = 40;
        sp.top_p = 0.95f;
        sp.repeat_penalty = penalty;
        std::int32_t t[4];
        engine::Engine::MsRun mr[4];
        std::vector<int> np(4);
        for (int s = 0; s < 4; ++s) {
            np[s] = e->ms_n_past(s);
            t[s] = mtok(s, np[s], 31);
            mr[s] = {s, &t[s], 1, &sp};
        }
        std::int32_t am[4];
        e->eval_ms_keep(mr, 4, am);
        std::vector<std::int32_t> got;
        for (int s = 0; s < 4; ++s) {
            const std::vector<std::int32_t> h = e->ms_sequence(s);
            for (int k = 0; k < 8; ++k) got.push_back(e->sample_row(s, sp, h.data(), static_cast<int>(h.size()), 1234 + s, static_cast<std::uint64_t>(k)));
        }
        bool verify_refused = false;
        try { (void)e->spec_verify(3, sp, t, 4, t + 1, 1, 0); } catch (const std::exception& x) { verify_refused = std::string(x.what()).find("multi-session") != std::string::npos; }
        CHECK(verify_refused);
        for (int s = 0; s < 4; ++s) e->ms_rollback(s, np[s]);
        std::size_t same = 0;
        for (int s = 0; s < 4; ++s) {
            if (s > 0) CHECK(e->ms_load(s, err));
            CHECK(e->n_past() == np[s]);
            std::int32_t a1 = 0;
            e->eval_window_keep(&t[s], 1, np[s], sp, &a1);
            CHECK(a1 == am[s]);
            const std::vector<std::int32_t> h = e->sequence();
            for (int k = 0; k < 8; ++k) same += e->sample_row(0, sp, h.data(), static_cast<int>(h.size()), 1234 + s, static_cast<std::uint64_t>(k)) == got[std::size_t(s) * 8 + k];
            e->rollback(np[s]);
        }
        std::printf("       sampled pass rows, repeat penalty %.1f: %zu of 32 draws equal to the per-session draws\n", penalty, same);
        CHECK(same == 32);
    }
    // refusals
    {
        std::vector<std::int32_t> t = {mtok(1, 0, 9), mtok(1, 1, 9), mtok(1, 2, 9)};
        engine::Engine::MsRun r3{1, t.data(), 3};   // a secondary run longer than ring - 1
        bool threw = false;
        try { e->eval_ms(&r3, 1, nullptr, nullptr); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        engine::Engine::MsRun twice[2] = {{1, t.data(), 1}, {1, t.data() + 1, 1}};
        threw = false;
        try { e->eval_ms(twice, 2, nullptr, nullptr); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    for (int s = 1; s <= 4; ++s) e->ms_drop(s);
    CHECK(e->ms_info().pages_free == e->ms_info().pages);
    e->ms_release();
    e->reset();
    std::printf("       window_ms_exact_quick: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

MAAVO_TEST(window_ms_exact_depths) {
    const std::string path = gputest::find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    engine::EngineOptions eo;
    eo.exec = engine::ExecMode::Window;
    eo.experts = engine::ExpertMode::Cache;
    eo.cache_profile = "config/expert_profile_iq4xs.bin";
    eo.max_ctx = 36864;
    eo.kv_int8 = 1;                 // the production format (max_ctx above 64K selects it)
    eo.cache_reserve_mib = 3000;    // room for the secondaries' rings (4 x 3 x 63.1 MiB) and pages (1000 x 1.31 MiB)
    eo.mtp = true;
    eo.mtp_vocab = 32768;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    eo.verbose = false;
    std::string err;
    engine::Engine* e = gputest::pool_engine(path, eo, err);
    if (!e) { std::printf("engine open failed: %s\n", err.c_str()); CHECK(false); return; }
    const auto t0 = std::chrono::steady_clock::now();
    // secondaries 1..3: one near 32K (33 pages per QSA layer) and two near 4K (5 each); secondary 4 keeps the start state of session 0 (near 32K)
    if (!e->ms_configure(4, 3, std::size_t(1000) * 1376256, err)) { std::printf("ms_configure: %s\n", err.c_str()); CHECK(false); return; }
    const engine::Engine::MsInfo mi = e->ms_info();
    std::printf("       ms: %d secondaries, ring %d, %d pages of %zu B (%s)\n", mi.sessions, mi.ring, mi.pages, mi.page_bytes, mi.int8 ? "int8" : "F16");
    const int depth[4] = {32768 + 1, 4096 + 3, 32768 + 702, 4096 + 510};
    for (int s = 3; s >= 0; --s) {
        e->reset();
        std::vector<std::int32_t> t(depth[s]);
        for (int p = 0; p < depth[s]; ++p) t[p] = mtok(s, p, 0);
        CHECK(e->prefill(t.data(), depth[s]) == depth[s]);
        CHECK(e->ms_store(s == 0 ? 4 : s, err));
    }
    std::printf("       filled 4 sessions (%d / %d / %d / %d positions) in %.1f s, %d of %d pages free\n", depth[0], depth[1], depth[2], depth[3],
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), e->ms_info().pages_free, mi.pages);
    auto load = [&](int s) {
        CHECK(e->ms_load(s == 0 ? 4 : s, err));
        CHECK(e->n_past() == depth[s]);
    };
    auto start_ms = [&]() { CHECK(e->ms_load(4, err)); };
    // the mixed schedule, then passes with only the two 4K sessions (1, 3) and only the two 32K sessions (0, 2)
    std::vector<Pass> passes = kPasses;
    const std::vector<Pass> more = {{{1, 2, 2}, {3, 2, 1}}, {{3, 1, 1}, {1, 1, 1}}, {{1, 2, 2}, {3, 2, 2}},
                                    {{0, 2, 2}, {2, 2, 1}}, {{2, 1, 1}, {0, 1, 1}}, {{0, 2, 2}, {2, 2, 2}}, {{0, 1, 1}, {2, 2, 2}}};
    passes.insert(passes.end(), more.begin(), more.end());
    std::size_t rows = 0, bad = 0;
    compare(*e, passes, 4, load, start_ms, rows, bad, "int8, depths 32769 / 4099 / 33470 / 4606");
    CHECK(rows > 0);
    CHECK(bad == 0);
    for (int s = 1; s <= 4; ++s) e->ms_drop(s);
    e->ms_release();
    e->reset();
    std::printf("       window_ms_exact_depths: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}
