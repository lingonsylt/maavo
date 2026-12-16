// Expert cache and miss lane (M4.1) on the real UD-IQ2_XXS model, which also fits all-resident in VRAM:
//  * cache_miss_lane_bit_exact: a deliberately tiny cache (6 slots per layer, no profile: the slots start empty and churn on every token, so most
//    selections are zero-copy misses and the policy thread keeps promoting / demoting / reusing slots while the kernel runs) must produce logits that are
//    bit-identical to the all-resident engine: 24 greedy single-token passes and one 4-token window pass, in policy-thread mode and in manual mode.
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

struct Trace {
    std::vector<std::int32_t> ids;   // greedy ids of the single-token passes, then the 4 argmax of the window pass
    std::vector<float> logits;       // (kSteps + 4) x n_vocab
};

// teacher-forced prompt, kSteps greedy single-token passes with logits, one 4-token window pass with logits
void run_trace(engine::Engine& e, Trace& t, bool manual) {
    const std::size_t V = e.config().n_vocab;
    e.reset();
    t.ids.clear();
    t.logits.assign((kSteps + 4) * V, 0.f);
    auto sync = [&] { if (manual) e.cache_sync(); };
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
    const std::int32_t win[4] = {tok, 13, 198, 248046};
    std::int32_t am4[4] = {-1, -1, -1, -1};
    e.eval_window(win, 4, pos, am4, t.logits.data() + std::size_t(kSteps) * V);
    sync();
    for (int i = 0; i < 4; ++i) t.ids.push_back(am4[i]);
}

std::unique_ptr<engine::Engine> open_engine(const gguf::GgufFile& f, engine::ExpertMode m, int slots, bool thread, bool mtp, std::string& err) {
    engine::EngineOptions eo;
    eo.prefill_chunk = 0;   // M6.2: batched prefill (default) is not under test here
    eo.max_ctx = 1024;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.persistent_coop = true;
    eo.experts = m;
    eo.cache_slots = slots;
    eo.cache_thread = thread;
    eo.cache_dma = std::getenv("MAAVO_CACHE_DMA") != nullptr;   // A/B of the DMA-engine refills (known to be incoherent with the kernels' L2, see the report)
    eo.cache_dma_quiesce = std::getenv("MAAVO_CACHE_DMA_QUIESCE") != nullptr;   // with MAAVO_CACHE_DMA: table writes only while no pass runs
    eo.cache_audit = std::getenv("MAAVO_CACHE_AUDIT") != nullptr;               // table audit after every pass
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
        auto e = open_engine(*file, engine::ExpertMode::Vram, 0, true, false, err);
        if (!e) { std::printf("SKIPPED or failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        CHECK(e->expert_mode() == engine::ExpertMode::Vram);
        run_trace(*e, ref, false);
    }
    for (const int variant : {0, 1, 2}) {   // 0: policy thread, 1: manual policy, 2: policy thread with the MTP block loaded
        const bool thread = variant != 1;
        auto e = open_engine(*file, engine::ExpertMode::Cache, 6, thread, variant == 2, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        CHECK(e->expert_mode() == engine::ExpertMode::Cache);
        CHECK(e->stats().cache_slots == 6);
        e->cache_reset_stats();
        Trace t;
        run_trace(*e, t, !thread);
        e->cache_sync();
        const engine::ExpertCacheStats cs = e->cache_stats();
        std::size_t diff = 0, ids_diff = 0;
        for (std::size_t i = 0; i < t.logits.size(); ++i) diff += std::memcmp(&t.logits[i], &ref.logits[i], 4) != 0;
        for (std::size_t i = 0; i < t.ids.size(); ++i) ids_diff += t.ids[i] != ref.ids[i];
        std::printf("tiny cache (6 slots/layer, policy %s%s): %llu selections, hit %.1f%%, %llu misses, %llu refills, %llu evictions, %llu table writes; %zu of %zu logits differ, %zu ids differ\n",
                    thread ? "thread" : "manual", variant == 2 ? ", MTP loaded" : "", (unsigned long long)cs.selections, cs.selections ? 100.0 * double(cs.hits) / double(cs.selections) : 0.0, (unsigned long long)cs.misses,
                    (unsigned long long)cs.refills, (unsigned long long)cs.evictions, (unsigned long long)cs.table_writes, diff, t.logits.size(), ids_diff);
        CHECK(cs.misses > 1000);        // the miss lane really ran
        CHECK(cs.zero_copy_bytes > 0);
        CHECK(cs.refills > 10);         // slots churned while the kernels ran
        CHECK(cs.table_writes > 10);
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
    auto e = open_engine(*file, engine::ExpertMode::Cache, 8, true, true, err);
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
        eo.persistent_coop = true;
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
