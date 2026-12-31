// The expert cache (engine/expert_cache.h) on the real UD-IQ2_XXS model, which also fits all-resident in VRAM:
//  * cache_miss_lane_bit_exact: a deliberately tiny cache (6 slots per layer, no profile: the slots start empty and churn on every token) must produce logits that are bit-identical to those of
//    the all-resident engine, over single-token passes (misses are read from host memory and copied by refills) and window passes of 2 to 4 tokens (misses land in free cells).
//  * cache_spec_exact: speculative decoding on the tiny cache equals plain greedy decoding on the same cache.
//  * cache_follows_the_free_vram: rows go and come while a prompt is read and a reply is written, and both stay the same.
// Skips with a reason when the model file is missing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "core/gguf/gguf.h"
#include "gpu/device.h"
#include "models/qwen4/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/spec.h"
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
        CHECK(qwen4::render_chat(req, text, err));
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

MAAVO_TEST(cache_follows_the_free_vram) {
    gputest::pool_close();
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr);
    constexpr std::size_t kMiB = std::size_t(1) << 20, kRoom = 1024, kStart = 2600;   // MiB: free for others, and for the cache at open
    const std::size_t keep = std::max<std::size_t>(kRoom, static_cast<std::size_t>(gputest::reserve_mib())) - kRoom;   // the rule of gpu_room.h holds here too
    std::size_t others = 0;   // what a program that does not exist takes, MiB
    const auto free_vram = [&] {
        std::size_t f = 0, t = 0;
        gpu::vram_info(f, t);
        return f - std::min(f, (keep + others) * kMiB);
    };
    engine::EngineOptions eo;
    eo.max_ctx = 4096;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.experts = engine::ExpertMode::Cache;
    eo.cache_audit = true;
    eo.prefill_chunk = 256;
    eo.mtp = true;
    eo.mtp_vocab = 8192;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    eo.vram_room_mib = kRoom;
    bool open = false;
    eo.free_vram = [&] {
        if (!open) others += std::max(free_vram() / kMiB, kRoom + kStart) - (kRoom + kStart);
        return free_vram();
    };
    auto e = gputest::open_engine(*file, eo, err);
    if (!e) { std::printf("SKIPPED or failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    open = true;
    const std::size_t base = others;
    const int fixed = e->stats().cache_slots_initial, full = e->stats().cache_slots;
    std::printf("%d slots per layer, %d of them follow the free VRAM\n", full, full - fixed);
    CHECK(full - fixed > 10);

    std::vector<std::int32_t> prompt = tk->encode(slurp("bench/prompts/code_1.txt") + slurp("bench/prompts/chat_1.txt") + slurp("docs/STATUS.md"), true, false);
    prompt.resize(640);
    const std::size_t plan[] = {900, 0, 9000, 300, 1500, 0, 200, 9000, 0, 1000};   // MiB more than at open
    struct Run { std::vector<std::int32_t> out; std::vector<engine::Engine::StateTensor> state; int least = 1 << 20, most = 0; };
    const auto run = [&](bool move) {
        Run r;
        std::size_t step = 0;
        const auto next = [&] {
            if (move) others = base + plan[step++ % std::size(plan)];
        };
        const auto look = [&] {
            r.least = std::min(r.least, e->stats().cache_slots);
            r.most = std::max(r.most, e->stats().cache_slots);
        };
        e->reset();
        e->set_prefill_progress([&](int) { look(); next(); });
        next();
        std::int32_t first = -1;
        CHECK(e->prefill(prompt.data(), static_cast<int>(prompt.size()), &first) == static_cast<int>(prompt.size()));
        e->set_prefill_progress(nullptr);
        CHECK(e->cache_verify() == 0);
        engine::GenParams gp;
        gp.max_new = 48;
        gp.sampling.temperature = 1.f;
        gp.sampling.top_k = 20;
        gp.sampling.top_p = 0.95f;
        gp.seed = 7;
        engine::SpecConfig sc;
        sc.adaptive = sc.static_cost = true;   // the reply does not depend on the clock
        engine::SpecStats st;
        engine::GenHooks hooks;
        hooks.on_token = [&](std::int32_t) { look(); next(); return true; };
        (void)engine::decode(*e, prompt, first, gp, [](std::int32_t) { return false; }, &sc, &st, hooks, &r.out);
        e->cache_sync();
        CHECK(e->cache_verify() == 0);
        r.state = e->state_snapshot();
        return r;
    };
    const Run still = run(false), moved = run(true);
    const engine::EngineStats& st = e->stats();
    std::printf("slots per layer %d to %d and %d to %d, %d rows given back, %d taken, %llu experts moved out of the way\n", still.least, still.most, moved.least, moved.most, st.cache_rows_given,
                st.cache_rows_taken, static_cast<unsigned long long>(e->cache_stats().moved));
    CHECK(e->cache_stats().moved > 0);
    CHECK(still.least == full && still.most == full);
    CHECK(moved.least == fixed && moved.most > fixed + 10);
    CHECK(st.cache_rows_given > 20 && st.cache_rows_taken > 20);
    CHECK(moved.out == still.out);
    CHECK(gputest::state_diff(still.state, moved.state, "a cache that moves") == 0);

    // A program that asks for much gets it at once, except for the rows that the engine cannot do without
    others = base + 600;
    e->follow_vram();
    CHECK(free_vram() + 64 * kMiB >= kRoom * kMiB);
    others = base;
    for (int i = 0; i < 20; ++i) e->follow_vram();   // a few rows at a time
    CHECK(e->stats().cache_slots >= full - 4);
}
