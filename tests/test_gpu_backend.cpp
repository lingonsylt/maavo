// EngineBackend (M5.5): a cancel (client disconnect) aborts a long batched prefill between chunks; the next request is exact. Skips with a reason when the model is missing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "engine/engine.h"
#include "engine/spec.h"
#include "server/engine_backend.h"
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
} // namespace

MAAVO_TEST(backend_prefill_cancel) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    if (!file) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr);
    engine::EngineOptions eo;
    eo.verbose = false;
    eo.max_ctx = 2048;
    eo.prefill_chunk = 256;
    eo.exec = engine::ExecMode::Window;
    eo.persistent_coop = true;
    auto eng = gputest::open_engine(*file, eo, err);
    if (!eng) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    server::EngineBackendOptions bo;
    bo.ctx = 2048;
    auto be = server::EngineBackend::create(*eng, *tk, bo, err);
    CHECK(be != nullptr);
    std::string text;
    for (int i = 0; i < 90; ++i) text += "The quick brown fox jumps over the lazy dog number " + std::to_string(i) + ". ";
    const std::vector<std::int32_t> prompt = be->tokenize(text, false);
    CHECK(prompt.size() > 1000 && prompt.size() < 1800);
    server::GenOptions go;
    go.max_tokens = 8;
    auto run = [&](const server::CancelFn& cancel, std::vector<std::int32_t>& out) {
        out.clear();
        return be->generate(prompt, go, [&](std::int32_t t) { out.push_back(t); return true; }, cancel);
    };
    std::vector<std::int32_t> a, b, c;
    const server::GenResult ra = run(nullptr, a);
    CHECK(ra.stop == server::StopReason::MaxTokens && a.size() == 8);
    // cancel: the first poll (before chunk 0) says go on, every later one stops
    int polls = 0;
    const server::GenResult rb = run([&] { return ++polls > 1; }, b);
    std::printf("cancelled prefill: stop %d, polls %d, prefill %.1f ms (full run %.1f ms), generated %zu\n", int(rb.stop), polls, rb.prefill_ms, ra.prefill_ms, b.size());
    CHECK(rb.stop == server::StopReason::Cancelled);
    CHECK(b.empty());
    CHECK(polls == 2);
    CHECK(rb.prefill_ms < ra.prefill_ms);
    // an already-set cancel stops before the first chunk
    const server::GenResult rd = run([] { return true; }, b);
    CHECK(rd.stop == server::StopReason::Cancelled && b.empty());
    // the engine and the backend recover: same tokens as the uncancelled run, and the cancel hook is no longer installed
    const server::GenResult rc = run(nullptr, c);
    CHECK(rc.stop == server::StopReason::MaxTokens);
    CHECK(a == c);
}

// DraftController (M5.5): synthetic rounds with the measured per-pass costs of M5.4 (draft 0.7/1.2/1.8 ms for k = 1/2/3, verify 12.4/15.4/18.0 ms for N = 2/3/4)
// and a fixed per-position acceptance: the controller must settle on the best length (counts of the last 300 of 400 rounds).
namespace {
void run_controller(double a1, double a2, double a3, int counts[4]) {
    engine::SpecConfig sc;
    sc.adaptive = true;
    engine::DraftController ctl(sc);
    unsigned long long rng = 12345;
    auto u = [&] { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return double((rng >> 33) & 0xFFFFFF) / double(0x1000000); };
    const double td[4] = {0, 0.7, 1.2, 1.8}, tv[5] = {0, 0, 12.4, 15.4, 18.0};
    const double a[4] = {0, a1, a2, a3};
    for (int i = 0; i < 4; ++i) counts[i] = 0;
    for (int r = 0; r < 400; ++r) {
        const int k = ctl.choose();
        CHECK(k >= 1 && k <= 3);
        int m = 0;
        while (m < k && u() < a[m + 1]) ++m;
        ctl.update(k, m, td[k], tv[k + 1]);
        if (r >= 100) ++counts[k];
    }
}
} // namespace

MAAVO_TEST(backend_draft_controller_settles) {
    int c[4];
    run_controller(0.95, 0.92, 0.9, c);   // math-like: k = 3 pays (E3 = 3.6 tokens for 20.3 ms against 2.8 for 17 and 1.95 for 13.4)
    std::printf("high acceptance: rounds per k 1/2/3 = %d/%d/%d\n", c[1], c[2], c[3]);
    CHECK(c[3] > 200);
    run_controller(0.55, 0.6, 0.6, c);    // low acceptance (ml_zh-like): k = 1 pays
    std::printf("low acceptance: rounds per k 1/2/3 = %d/%d/%d\n", c[1], c[2], c[3]);
    CHECK(c[1] > 200);
    engine::SpecConfig fixed;
    fixed.k = 2;
    engine::DraftController f(fixed);
    CHECK(f.choose() == 2);
}

// M10.2 sessions: park -> unpark -> continue is bit-identical to running without the park.
//  (1) engine level: the state after unpark (KV / indexer / pooled rows, GDN and conv state, PLE history, checkpoint positions) equals the state before the park, after another
//      sequence ran in between;
//  (2) backend level: two agents (sharing a 600-token "system prompt") interleaved through one session-enabled backend give the same tokens per turn as each agent run without
//      parks (agent A alone; agent B after A's first turn, so that its first turn forks from the same state), greedy with adaptive speculation and sampled (fixed seed, k = 2).
MAAVO_TEST(backend_session_park_exact) {
    gputest::pool_close();
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    if (!file) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr);
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.prefix_cache_mib = 640;
    eo.prefix_interval = 512;
    auto eng = gputest::open_engine(*file, eo, err);
    if (!eng) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    auto toks = [&](const std::string& s) { return tk->encode(s, false, false); };
    std::string sys, ta, tb;
    for (int i = 0; i < 48; ++i) sys += "Rule " + std::to_string(i) + ": the assistant answers briefly and never invents numbers. ";
    for (int i = 0; i < 40; ++i) ta += "The quick brown fox jumps over the lazy dog number " + std::to_string(i) + ". ";
    for (int i = 0; i < 36; ++i) tb += "Lorem ipsum dolor sit amet, item " + std::to_string(i * 7) + " of the inventory list. ";
    std::vector<std::int32_t> pa = toks(sys + "\nAgent A context:\n" + ta), pb = toks(sys + "\nAgent B context:\n" + tb);
    std::printf("prompts: A %zu, B %zu tokens\n", pa.size(), pb.size());
    CHECK(pa.size() > 1000 && pb.size() > 1000 && pa.size() < 2000 && pb.size() < 2000);

    // (1) engine level
    {
        server::EngineBackendOptions bo;
        bo.ctx = eo.max_ctx;
        bo.speculative = true;
        bo.spec_k = 3;
        bo.spec_adaptive = true;
        bo.prefix_reuse = true;
        auto be = server::EngineBackend::create(*eng, *tk, bo, err);
        CHECK(be != nullptr);
        server::GenOptions go;
        go.max_tokens = 20;
        eng->reset();
        const server::GenResult ra = be->generate(pa, go, [](std::int32_t) { return true; }, nullptr);
        CHECK(ra.stop == server::StopReason::MaxTokens);
        CHECK(eng->park_configure(std::size_t(512) << 20, false, err));
        const auto s1 = eng->state_snapshot();
        const auto c1 = eng->prefix_info().positions;
        const auto h1 = eng->sequence();
        const int mtp1 = eng->mtp_past();
        engine::Engine::ParkIo io;
        auto img = eng->park(false, 8, io, err);
        CHECK(img != nullptr);
        std::printf("park: %d tokens, %.1f MiB, %.2f ms (copy %.2f, alloc %.2f), %d checkpoints\n", io.n_past, io.bytes / 1048576.0, io.ms, io.copy_ms, io.alloc_ms, io.n_ckpt);
        CHECK(eng->n_past() == 0);
        std::int32_t am = -1;
        CHECK(eng->prefill(pb.data(), static_cast<int>(pb.size()), &am) == static_cast<int>(pb.size()));   // another sequence overwrites KV and state
        CHECK(eng->unpark(*img, false, io, err));
        std::printf("unpark: %.2f ms (kv %.2f, copy %.2f)\n", io.ms, io.kv_ms, io.copy_ms);
        img.reset();
        CHECK(eng->park_pool_info().images == 0);
        CHECK(eng->sequence() == h1);
        CHECK(eng->mtp_past() == mtp1);
        CHECK(eng->prefix_info().positions == c1);
        const auto s2 = eng->state_snapshot();
        CHECK(s1.size() == s2.size());
        int diff = 0;
        for (std::size_t i = 0; i < s1.size() && i < s2.size(); ++i)
            if (s1[i].name != s2[i].name || s1[i].layer != s2[i].layer || s1[i].data.size() != s2[i].data.size() ||
                std::memcmp(s1[i].data.data(), s2[i].data.data(), s1[i].data.size() * 4) != 0) { if (diff++ < 5) std::printf("state differs: %s layer %d\n", s1[i].name.c_str(), s1[i].layer); }
        CHECK(diff == 0);
    }

    // (2) backend level
    for (int sampled = 0; sampled < 2; ++sampled) {
        server::EngineBackendOptions bo;
        bo.ctx = eo.max_ctx;
        bo.speculative = true;
        bo.spec_k = sampled ? 2 : 3;
        bo.spec_adaptive = !sampled;   // sampled: a fixed k, so that the RNG draws line up (the token distribution, not the tokens, is independent of k)
        bo.prefix_reuse = true;
        server::GenOptions go;
        go.max_tokens = 24;
        if (sampled) { go.sampling.temperature = 1.0f; go.sampling.top_k = 20; go.sampling.top_p = 0.95f; }
        struct Turn { char agent; std::vector<std::int32_t> out; std::string route; };
        // runs the turns in order on one backend; agent X's prompt of turn t = its previous prompt + its previous output + a new line
        auto run = [&](int sessions, const std::string& order, std::vector<Turn>& turns) {
            server::EngineBackendOptions b2 = bo;
            b2.max_sessions = sessions;
            b2.park_mib = 512;
            eng->reset();
            auto be = server::EngineBackend::create(*eng, *tk, b2, err);
            CHECK(be != nullptr);
            if (!be) return;
            std::vector<std::int32_t> prompt[2] = {pa, pb};
            int n[2] = {0, 0};
            for (char c : order) {
                const int a = c == 'A' ? 0 : 1;
                if (n[a] > 0) {
                    const std::vector<std::int32_t> more = toks(std::string("\nFollow-up ") + std::to_string(n[a]) + " for agent " + c + ": continue the list.\n");
                    prompt[a].insert(prompt[a].end(), more.begin(), more.end());
                }
                Turn t;
                t.agent = c;
                go.seed = 1000 + 17 * a + n[a];
                const server::GenResult r = be->generate(prompt[a], go, [&](std::int32_t x) { t.out.push_back(x); return true; }, nullptr);
                CHECK(r.stop == server::StopReason::MaxTokens || r.stop == server::StopReason::Eog);
                for (const auto& kv : r.tags) if (kv.first == "route") t.route = kv.second;
                double park = -1, unpark = -1;
                for (const auto& kv : r.timing) { if (kv.first == "park_ms") park = kv.second; if (kv.first == "unpark_ms") unpark = kv.second; }
                std::printf("  %s turn %c%d: prompt %zu reused %d restore %s route %s park %.2f unpark %.2f ms\n", sessions > 1 ? "sessions" : "reference", c, n[a] + 1, prompt[a].size(),
                            r.n_prompt_reused, r.restore.c_str(), t.route.c_str(), park, unpark);
                prompt[a].insert(prompt[a].end(), t.out.begin(), t.out.end());
                ++n[a];
                turns.push_back(std::move(t));
            }
        };
        std::vector<Turn> ref_a, ref_b, par;
        run(1, "AAA", ref_a);
        run(1, "ABBB", ref_b);
        run(4, "ABABAB", par);
        CHECK(ref_a.size() == 3 && ref_b.size() == 4 && par.size() == 6);
        if (ref_a.size() != 3 || ref_b.size() != 4 || par.size() != 6) continue;
        int ia = 0, ib = 1;
        for (const Turn& t : par) {
            const Turn& want = t.agent == 'A' ? ref_a[ia++] : ref_b[ib++];
            CHECK(t.out == want.out);
            if (t.out != want.out) std::printf("%s: agent %c turn differs\n", sampled ? "sampled" : "greedy", t.agent);
        }
        CHECK(ref_b[0].out == ref_a[0].out);
        CHECK(par[0].route == "new" && par[1].route == "fork-live" && par[2].route == "unpark" && par[3].route == "unpark" && par[4].route == "unpark" && par[5].route == "unpark");
    }

    // (3) X-Maavo-Session routing: a named session is created for a prompt that the first session would own (a fork), the name is routed to it (live), an unnamed prompt that
    // both own equally goes to the most recent one, and the first session's name unparks it.
    {
        server::EngineBackendOptions bo;
        bo.ctx = eo.max_ctx;
        bo.prefix_reuse = true;
        bo.max_sessions = 4;
        bo.park_mib = 512;
        eng->reset();
        auto be = server::EngineBackend::create(*eng, *tk, bo, err);
        CHECK(be != nullptr);
        if (be) {
            server::GenOptions go;
            go.max_tokens = 4;
            auto route_of = [&](const std::string& hint, std::string& session) {
                go.session = hint;
                const server::GenResult r = be->generate(pa, go, [](std::int32_t) { return true; }, nullptr);
                CHECK(r.stop == server::StopReason::MaxTokens || r.stop == server::StopReason::Eog);
                std::string route;
                for (const auto& kv : r.tags) { if (kv.first == "route") route = kv.second; if (kv.first == "session") session = kv.second; }
                return route;
            };
            std::string s1, s2, s3, s4, s5;
            CHECK(route_of("", s1) == "new");
            CHECK(route_of("x", s2) == "fork-live" && s2 == "x");
            CHECK(route_of("x", s3) == "live" && s3 == "x");
            CHECK(route_of("", s4) == "live" && s4 == "x");     // both sessions own the prompt equally: the most recently used one wins
            CHECK(route_of(s1, s5) == "unpark" && s5 == s1);   // the header picks the parked one
            std::printf("header routing: %s -> x -> x -> %s -> %s\n", s1.c_str(), s4.c_str(), s5.c_str());
        }
    }
}
