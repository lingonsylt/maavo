// The expert cache (engine/expert_cache.h) on the real UD-IQ2_XXS model, which also fits all-resident in VRAM:
//  * cache_miss_lane_bit_exact: a deliberately tiny cache (6 slots per layer, no profile: the slots start empty and churn on every token) must produce logits that are bit-identical to those of
//    the all-resident engine, over single-token passes (misses are read from host memory and copied by refills) and window passes of 2 to 4 tokens (misses land in free cells).
//  * cache_spec_exact: speculative decoding on the tiny cache equals plain greedy decoding on the same cache.
// Skips with a reason when the model file is missing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "engine/engine.h"
#include "engine/spec.h"
#include "gpu_pool.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo;

namespace {
std::string find_iq2_model() {
    if (const char* e = std::getenv("MAAVO_IQ2_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path c = fs::path(home) / "ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    std::error_code ec;
    return fs::exists(c, ec) ? c.string() : std::string();
}

const std::vector<std::int32_t> kPrompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264,
                                           5010, 1898, 13325, 264, 869, 11, 2583, 45776, 321, 799, 2526, 3010, 13, 248046, 198, 248045, 74455, 198, 248068};
constexpr int kSteps = 24;
constexpr int kWindows[] = {4, 2, 3, 4, 3, 2, 4, 4};   // tokens of the window passes
constexpr int kWinTokens = 26;                         // their sum

struct Trace {
    std::vector<std::int32_t> ids;   // greedy ids of the single-token passes, then the argmax of every token of the window passes
    std::vector<float> logits;       // (kSteps + kWinTokens) x n_vocab
};

// teacher-forced prompt, kSteps greedy single-token passes with logits, then window passes over fixed tokens with logits
void run_trace(engine::Engine& e, Trace& t, bool sync_each) {
    const std::size_t V = e.config().n_vocab;
    e.reset();
    t.ids.clear();
    t.logits.assign((kSteps + kWinTokens) * V, 0.f);
    auto sync = [&] { if (sync_each) e.cache_sync(); };
    int pos = 0;
    for (std::size_t i = 0; i + 1 < kPrompt.size(); ++i, ++pos) { e.eval(kPrompt[i], pos, nullptr, nullptr); sync(); }
    std::int32_t tok = kPrompt.back();
    for (int s = 0; s < kSteps; ++s, ++pos) {
        std::int32_t am = -1;
        e.eval(tok, pos, t.logits.data() + std::size_t(s) * V, &am);
        sync();
        t.ids.push_back(am);
        tok = am;
    }
    int done = 0;
    for (const int n : kWindows) {
        std::int32_t win[4], am[4] = {-1, -1, -1, -1};
        for (int i = 0; i < n; ++i) win[i] = done + i == 0 ? tok : kPrompt[(std::size_t(done + i) * 7) % kPrompt.size()];
        e.eval_window(win, n, pos, am, t.logits.data() + std::size_t(kSteps + done) * V);
        sync();
        for (int i = 0; i < n; ++i) t.ids.push_back(am[i]);
        done += n;
        pos += n;
    }
    CHECK(done == kWinTokens);
}

std::unique_ptr<engine::Engine> open_engine(const gguf::GgufFile& f, engine::ExpertMode m, int slots, bool mtp, std::string& err, double margin = 1.0, int lanes = 8) {
    engine::EngineOptions eo;
    eo.miss_lanes = lanes;
    eo.cache_admit_margin = margin;
    eo.prefill_chunk = 0;   // M6.2: batched prefill (default) is not under test here
    eo.max_ctx = 1024;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.experts = m;
    eo.cache_slots = slots;
    eo.cache_audit = std::getenv("MAAVO_CACHE_AUDIT") != nullptr;   // table audit after every pass
    eo.mtp = mtp;
    eo.mtp_vocab = 8192;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    return gputest::open_engine(f, eo, err);
}

std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string t = ss.str();
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    return t;
}
} // namespace

MAAVO_TEST(cache_miss_lane_bit_exact) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    Trace ref;
    {
        auto e = open_engine(*file, engine::ExpertMode::Vram, 0, false, err);
        if (!e) { std::printf("SKIPPED or failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        CHECK(e->expert_mode() == engine::ExpertMode::Vram);
        run_trace(*e, ref, false);
    }
    struct Variant { const char* what; int slots; bool sync, mtp; double margin; int lanes; };
    for (const Variant& v : {Variant{"6 slots", 6, false, false, 1, 8}, Variant{"6 slots, no lanes, every refill admitted", 6, false, false, 0, 0},
                             Variant{"the same, cache_sync() after every pass", 6, true, false, 0, 0}, Variant{"6 slots, MTP block loaded", 6, false, true, 1, 8},
                             Variant{"64 slots: room for most routed experts", 64, false, false, 1, 8}}) {
        auto e = open_engine(*file, engine::ExpertMode::Cache, v.slots, v.mtp, err, v.margin, v.lanes);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        CHECK(e->expert_mode() == engine::ExpertMode::Cache);
        CHECK(e->stats().cache_slots == v.slots);
        e->cache_reset_stats();
        Trace t;
        run_trace(*e, t, v.sync);
        e->cache_sync();
        const engine::ExpertCacheStats cs = e->cache_stats();
        std::size_t diff = 0, ids_diff = 0;
        for (std::size_t i = 0; i < t.logits.size(); ++i) diff += std::memcmp(&t.logits[i], &ref.logits[i], 4) != 0;
        for (std::size_t i = 0; i < t.ids.size(); ++i) ids_diff += t.ids[i] != ref.ids[i];
        std::printf("%s: %llu selections, hit %.1f%%, %llu distinct misses, %llu landed, %llu refill copies, %llu evictions, %llu table writes; %zu of %zu logits differ, %zu ids differ\n", v.what,
                    (unsigned long long)cs.selections, cs.selections ? 100.0 * double(cs.hits) / double(cs.selections) : 0.0, (unsigned long long)cs.union_misses, (unsigned long long)cs.landed,
                    (unsigned long long)cs.refills, (unsigned long long)cs.evictions, (unsigned long long)cs.table_writes, diff, t.logits.size(), ids_diff);
        CHECK(cs.misses > 1000);
        CHECK(e->miss_lanes() == v.lanes);
        CHECK(v.lanes > 0 ? cs.landed > 100 : cs.refills > 10);   // cells churned while the kernels ran
        CHECK(cs.evictions > 10);
        CHECK(cs.union_misses >= cs.landed);
        CHECK(e->cache_verify() == 0);
        CHECK(diff == 0);
        CHECK(ids_diff == 0);
    }
}

MAAVO_TEST(cache_spec_exact) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr);
    auto e = open_engine(*file, engine::ExpertMode::Cache, 8, true, err);
    if (!e) { std::printf("SKIPPED or failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    CHECK(e->mtp_enabled());
    auto eog = [&](std::int32_t t) { return tk->is_eog(t); };
    int bad = 0;
    long rounds = 0;
    for (const char* pf : {"bench/prompts/chat_1.txt", "bench/prompts/code_1.txt", "bench/prompts/math_1.txt"}) {
        tok::ChatRequest req;
        tok::ChatMessage m;
        m.role = "user";
        m.content = slurp(pf);
        CHECK(!m.content.empty());
        req.messages.push_back(m);
        req.add_generation_prompt = true;
        std::string text;
        CHECK(tok::render_chat(req, text, err));
        const std::vector<std::int32_t> ids = tk->encode(text, true, false);
        const std::vector<std::int32_t> ref = engine::generate_plain(*e, ids, 96, eog);
        CHECK(ref.size() >= 16);
        for (int k : {2, 3, 0}) {
            engine::SpecConfig sc;
            if (k) sc.k = k; else sc.adaptive = true;
            engine::SpecStats st;
            const std::vector<std::int32_t> out = engine::generate_spec(*e, ids, 96, eog, sc, st);
            rounds += st.rounds;
            if (out != ref) { ++bad; std::printf("MISMATCH %s k=%d\n", pf, k); }
        }
    }
    e->cache_sync();
    const engine::ExpertCacheStats cs = e->cache_stats();
    std::printf("cache + speculation: %ld rounds, %d mismatching runs; %llu selections, %llu misses, %llu refills\n", rounds, bad, (unsigned long long)cs.selections,
                (unsigned long long)cs.misses, (unsigned long long)cs.refills);
    CHECK(rounds > 50);
    CHECK(bad == 0);

    // At zero temperature, three sampler launches must agree with one chained
    // greedy launch. Compare the routing feedback too: the final token readback
    // must not overwrite the routes saved after each sampled step.
    e->reset();
    const auto next = engine::prefill_window(*e, kPrompt, true);
    auto history = kPrompt;
    history.push_back(next);
    const int pos = e->mtp_past(), hs = -1;
    std::int32_t sampled[3], greedy[3];
    e->cache_sync();
    e->cache_reset_stats();
    e->mtp_draft_sampled(pos, &next, &hs, 1, 3, sampling::Params{}, history.data(), static_cast<int>(history.size()), 42, 0, sampled);
    e->cache_sync();
    const auto a = e->cache_stats();
    e->cache_reset_stats();
    e->mtp_draft(pos, &next, &hs, 1, 3, greedy);
    e->cache_sync();
    const auto b = e->cache_stats();
    for (int i = 0; i < 3; ++i) CHECK(sampled[i] == greedy[i]);
    CHECK(a.records == 3 && a.selections == 24);
    CHECK(a.union_hits + a.union_misses == b.union_hits + b.union_misses);
}

// M9.3: batched prefill stages the non-resident experts of a chunk into VRAM when the chunk has at least prefill_stage_min tokens (default lowered from 128 to 48);
// smaller chunks read them zero-copy. Both read the same expert bytes with the same kernels, so the logits must not depend on the threshold: a 100-token prompt and a
// 60-token continuation, all staged (threshold 1) vs none staged (threshold 100000). UD-IQ4_XS, cache mode with 64 slots per layer so that most experts are misses.
MAAVO_TEST(cache_prefill_stage_threshold_exact) {
    gputest::pool_close();
    const std::string path = gputest::find_iq4xs_model();   // staging needs one expert record size per layer (UD-IQ2_XXS mixes types)
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    std::vector<std::int32_t> ids(160);
    std::uint32_t r = 7;
    for (auto& v : ids) { r = r * 1664525u + 1013904223u; v = std::int32_t(1000 + (r >> 8) % 20000); }
    struct Out { std::vector<float> a, b; std::uint64_t staged = 0, zc = 0; };
    auto run = [&](int stage_min) {
        engine::EngineOptions eo;
        eo.max_ctx = 1024;
        eo.verbose = false;
        eo.exec = engine::ExecMode::Window;
        eo.experts = engine::ExpertMode::Cache;
        eo.cache_slots = 64;
        eo.prefill_chunk = 2048;
        eo.prefill_stage_min = stage_min;
        Out o;
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return o; }
        const std::size_t V = e->config().n_vocab;
        engine::Engine::PrefillLogits w;
        w.lo = 99;
        w.hi = 100;
        w.fn = [&](int, const float* l) { o.a.assign(l, l + V); };
        CHECK(e->prefill(ids.data(), 100, nullptr, &w) == 100);
        o.staged += e->prefill_info().staged_experts;
        o.zc += e->prefill_info().zero_copy_experts;
        engine::Engine::PrefillLogits w2;
        w2.lo = 159;
        w2.hi = 160;
        w2.fn = [&](int, const float* l) { o.b.assign(l, l + V); };
        CHECK(e->prefill(ids.data() + 100, 60, nullptr, &w2) == 60);
        o.staged += e->prefill_info().staged_experts;
        o.zc += e->prefill_info().zero_copy_experts;
        return o;
    };
    const Out s = run(1), z = run(100000);
    CHECK(!s.a.empty() && s.a.size() == z.a.size() && !s.b.empty() && s.b.size() == z.b.size());
    std::size_t da = 0, db = 0;
    for (std::size_t i = 0; i < s.a.size() && i < z.a.size(); ++i) da += std::memcmp(&s.a[i], &z.a[i], 4) != 0;
    for (std::size_t i = 0; i < s.b.size() && i < z.b.size(); ++i) db += std::memcmp(&s.b[i], &z.b[i], 4) != 0;
    std::printf("  staged run: %llu staged, %llu zero-copy expert records; zero-copy run: %llu staged, %llu zero-copy; logits differing: prompt %zu, continuation %zu (of %zu)\n",
                (unsigned long long)s.staged, (unsigned long long)s.zc, (unsigned long long)z.staged, (unsigned long long)z.zc, da, db, s.a.size());
    CHECK(s.staged > 0);
    CHECK(z.staged == 0);   // (the zero-copy counter is only kept by the staging path, so it reads 0 when nothing is staged)
    CHECK(da == 0);
    CHECK(db == 0);
}

// M6.6a: route-aware staging (MAAVO_PF_RSTAGE 1: only the routed non-resident experts, copied after the router, gate/up split into a non-staged and a staged launch;
// 2: the same without the split) must give the logits of the old path (0: every non-resident expert staged one layer ahead) bit for bit. 64 slots per layer, so that
// the routed non-resident experts of a 100-token chunk exceed the 96-record staging buffer and the zero-copy overflow is exercised too; chunks of 2048 and of 48.
MAAVO_TEST(cache_prefill_route_stage_exact) {
    gputest::pool_close();
    const std::string path = gputest::find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    std::vector<std::int32_t> ids(160);
    std::uint32_t r = 11;
    for (auto& v : ids) { r = r * 1664525u + 1013904223u; v = std::int32_t(1000 + (r >> 8) % 20000); }
    struct Out { std::vector<float> a, b; std::uint64_t staged = 0, zc = 0; };
    auto run = [&](const char* mode, int chunk, int stage = 96) {
        setenv("MAAVO_PF_RSTAGE", mode, 1);
        engine::EngineOptions eo;
        eo.max_ctx = 1024;
        eo.verbose = false;
        eo.exec = engine::ExecMode::Window;
        eo.experts = engine::ExpertMode::Cache;
        eo.cache_slots = 64;
        eo.prefill_chunk = chunk;
        eo.prefill_stage_min = 1;
        eo.prefill_stage_experts = stage;
        Out o;
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); unsetenv("MAAVO_PF_RSTAGE"); return o; }
        const std::size_t V = e->config().n_vocab;
        engine::Engine::PrefillLogits w;
        w.lo = 99;
        w.hi = 100;
        w.fn = [&](int, const float* l) { o.a.assign(l, l + V); };
        CHECK(e->prefill(ids.data(), 100, nullptr, &w) == 100);
        o.staged += e->prefill_info().staged_experts;
        o.zc += e->prefill_info().zero_copy_experts;
        engine::Engine::PrefillLogits w2;
        w2.lo = 159;
        w2.hi = 160;
        w2.fn = [&](int, const float* l) { o.b.assign(l, l + V); };
        CHECK(e->prefill(ids.data() + 100, 60, nullptr, &w2) == 60);
        o.staged += e->prefill_info().staged_experts;
        o.zc += e->prefill_info().zero_copy_experts;
        if (chunk == 2048 && stage == 96 && std::string(mode) == "1") {
            e->reset();
            e->debug_fail_prefill_gather();
            std::string failure;
            try { e->prefill(ids.data(), 100); } catch (const std::exception& ex) { failure = ex.what(); }
            CHECK(failure.find("injected failure after prefill gather") != std::string::npos);
            CHECK(failure.find("scratch recovery failed") != std::string::npos);
            bool poisoned = false;
            try { e->reset(); e->prefill(ids.data(), 100); }
            catch (const std::exception& ex) { poisoned = std::string(ex.what()).find("expert cache") != std::string::npos; }
            CHECK(poisoned);
        }
        unsetenv("MAAVO_PF_RSTAGE");
        return o;
    };
    for (int chunk : {2048, 48}) {
        const Out o = run("0", chunk), s = run("1", chunk), n = run("2", chunk);
        CHECK(!o.a.empty() && o.a.size() == s.a.size() && o.a.size() == n.a.size() && !o.b.empty() && o.b.size() == s.b.size() && o.b.size() == n.b.size());
        std::size_t d[4] = {0, 0, 0, 0};
        for (std::size_t i = 0; i < o.a.size() && i < s.a.size() && i < n.a.size(); ++i) {
            d[0] += std::memcmp(&o.a[i], &s.a[i], 4) != 0;
            d[1] += std::memcmp(&o.a[i], &n.a[i], 4) != 0;
        }
        for (std::size_t i = 0; i < o.b.size() && i < s.b.size() && i < n.b.size(); ++i) {
            d[2] += std::memcmp(&o.b[i], &s.b[i], 4) != 0;
            d[3] += std::memcmp(&o.b[i], &n.b[i], 4) != 0;
        }
        std::printf("  chunk %d: staged / zero-copy records: old %llu / %llu, route split %llu / %llu, route no split %llu / %llu; logits differing from old: split %zu + %zu, no split %zu + %zu (of %zu)\n",
                    chunk, (unsigned long long)o.staged, (unsigned long long)o.zc, (unsigned long long)s.staged, (unsigned long long)s.zc, (unsigned long long)n.staged,
                    (unsigned long long)n.zc, d[0], d[2], d[1], d[3], o.a.size());
        CHECK(s.staged > 0 && s.staged + s.zc < o.staged + o.zc);
        CHECK(s.zc <= o.zc);
        CHECK(n.staged > 0);
        CHECK(d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 0);
        // M6.13b: a staging area far smaller than the need (2 x 16 experts as one buffer): the rest is read zero-copy, same bits
        const Out few = run("1", chunk, 16);
        std::size_t f[2] = {0, 0};
        for (std::size_t i = 0; i < o.a.size() && i < few.a.size(); ++i) f[0] += std::memcmp(&o.a[i], &few.a[i], 4) != 0;
        for (std::size_t i = 0; i < o.b.size() && i < few.b.size(); ++i) f[1] += std::memcmp(&o.b[i], &few.b[i], 4) != 0;
        std::printf("  chunk %d, staging area of 32: staged / zero-copy %llu / %llu; logits differing %zu + %zu\n", chunk, (unsigned long long)few.staged, (unsigned long long)few.zc, f[0], f[1]);
        CHECK(few.a.size() == o.a.size() && few.b.size() == o.b.size() && few.staged > 0 && few.zc > 0 && f[0] == 0 && f[1] == 0);
    }
    // The DMA experiments (M6.6a item 2): the old path with MAAVO_PF_STAGE_SDMA=1 and the route-aware path with host-issued DMA copies (MAAVO_PF_RSTAGE=3) write the
    // staging buffers (lent cache slots) with the DMA engine. Same bytes, same kernels: the logits must still match the shader-copy path bit for bit.
    // Opt-in (MAAVO_TEST_STAGE_DMA=1): DMA writes into cache slot memory are what failed in M4.1, so the default suite does not exercise them.
    const char* dma = std::getenv("MAAVO_TEST_STAGE_DMA");
    if (!dma || std::string(dma) != "1") { std::printf("  DMA staging variants skipped (set MAAVO_TEST_STAGE_DMA=1)\n"); return; }
    for (int chunk : {2048, 48}) {
        const Out o = run("0", chunk);
        setenv("MAAVO_PF_STAGE_SDMA", "1", 1);
        const Out s = run("0", chunk);
        unsetenv("MAAVO_PF_STAGE_SDMA");
        const Out r = run("3", chunk);
        std::size_t d[4] = {0, 0, 0, 0};
        CHECK(!o.a.empty() && o.a.size() == s.a.size() && o.a.size() == r.a.size() && o.b.size() == s.b.size() && o.b.size() == r.b.size());
        for (std::size_t i = 0; i < o.a.size() && i < s.a.size() && i < r.a.size(); ++i) { d[0] += std::memcmp(&o.a[i], &s.a[i], 4) != 0; d[1] += std::memcmp(&o.a[i], &r.a[i], 4) != 0; }
        for (std::size_t i = 0; i < o.b.size() && i < s.b.size() && i < r.b.size(); ++i) { d[2] += std::memcmp(&o.b[i], &s.b[i], 4) != 0; d[3] += std::memcmp(&o.b[i], &r.b[i], 4) != 0; }
        std::printf("  chunk %d, DMA copies: staged records old+SDMA %llu, route+DMA %llu; logits differing from the shader-copy old path: old+SDMA %zu + %zu, route+DMA %zu + %zu (of %zu)\n",
                    chunk, (unsigned long long)s.staged, (unsigned long long)r.staged, d[0], d[2], d[1], d[3], o.a.size());
        CHECK(s.staged > 0 && r.staged > 0);
        CHECK(d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 0);
    }
}
