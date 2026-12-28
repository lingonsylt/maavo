// EngineBackend (M5.5): a cancel (client disconnect) aborts a long batched prefill between chunks; the next request is exact. Skips with a reason when the model is missing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/spec.h"
#include "platform/platform.h"
#include "platform/platform_spill.h"
#include "models/qwen4/server/engine_backend.h"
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
void run_controller(double a1, double a2, double a3, int counts[4], bool table = false) {
    engine::SpecConfig sc;
    sc.adaptive = true;
    sc.static_cost = table;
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
        const double slow = table && r < 25 ? 5 : 1;   // M7.21b: the rounds after a prefill are slow; the table must not care
        ctl.update(k, m, slow * td[k], slow * tv[k + 1]);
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
    // M7.21b: the server's default, the fixed cost table
    run_controller(0.95, 0.92, 0.9, c, true);
    std::printf("cost table, high acceptance: rounds per k 1/2/3 = %d/%d/%d\n", c[1], c[2], c[3]);
    CHECK(c[3] > 200);
    run_controller(0.55, 0.6, 0.6, c, true);
    std::printf("cost table, low acceptance: rounds per k 1/2/3 = %d/%d/%d\n", c[1], c[2], c[3]);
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

        // (1b) M10.2b incremental park: unpark with link, extend the sequence (and, second round, roll it back to an earlier checkpoint and rewrite the tail), park into the same image
        // (only the new rows + the fixed state are copied), run another sequence, unpark: the state is byte-identical to the one before the incremental park.
        auto same_state = [&](const auto& a, const auto& b) {
            int d = 0;
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() ||
                    std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4) != 0) { if (d++ < 5) std::printf("state differs: %s layer %d\n", a[i].name.c_str(), a[i].layer); }
            return d == 0;
        };
        std::string tx;
        for (int i = 0; i < 24; ++i) tx += "Follow-up question number " + std::to_string(i) + ": continue the list of rules.\n";
        const std::vector<std::int32_t> more = toks(tx);
        std::string ty;
        for (int i = 0; i < 24; ++i) ty += "A different tail, line " + std::to_string(i * 13) + " of the replacement text.\n";
        const std::vector<std::int32_t> other = toks(ty);
        CHECK(more.size() > 250 && other.size() > 250);
        engine::Engine::ParkIo io2;
        auto im = eng->park(false, 8, io2, err);   // no previous image: a full park
        CHECK(im != nullptr && !io2.incremental);
        const double full_mib = io2.bytes / 1048576.0, full_ms = io2.ms;
        for (int round = 0; round < 2; ++round) {
            CHECK(eng->prefill(pb.data(), static_cast<int>(pb.size()), &am) == static_cast<int>(pb.size()));
            CHECK(eng->unpark(*im, false, io2, err, true));
            CHECK(eng->park_is_incremental(im.get()));
            std::vector<std::int32_t> seq = eng->sequence();
            int kept = static_cast<int>(seq.size());
            // round 0 appends to the sequence, round 1 rewrites its last 200 tokens; both go through prefix_restore (after a decode the MTP cache lags n_past, so a plain prefill is refused)
            if (round == 1) { seq.resize(seq.size() - 200); seq.insert(seq.end(), other.begin(), other.end()); }
            else seq.insert(seq.end(), more.begin(), more.end());
            kept = eng->prefix_restore(seq.data(), static_cast<int>(seq.size()));
            CHECK(kept > 0 && kept < static_cast<int>(seq.size()));
            CHECK(eng->park_is_incremental(im.get()));   // the link survives a restore that keeps a prefix
            CHECK(eng->prefill(seq.data() + kept, static_cast<int>(seq.size()) - kept, &am) == static_cast<int>(seq.size()) - kept);
            const auto sa = eng->state_snapshot();
            const auto ha = eng->sequence();
            const int mtpa = eng->mtp_past();
            const auto ca = eng->prefix_info().positions;
            auto im_before = im.get();
            engine::Engine::ParkedPtr im3 = eng->park(false, 8, io2, err, im);
            im.reset();
            CHECK(im3 != nullptr && im3.get() == im_before && io2.incremental);
            std::printf("incremental park (%s): %d tokens, copied %.1f MiB (full park %.1f MiB, %.2f ms), %.2f ms (copy %.2f)\n", round ? "rewritten tail" : "appended", io2.n_past,
                        io2.bytes / 1048576.0, full_mib, full_ms, io2.ms, io2.copy_ms);
            CHECK(io2.bytes < std::size_t(full_mib * 1048576.0));   // less than the full image of the shorter sequence
            im = im3;
            CHECK(eng->prefill(pb.data(), static_cast<int>(pb.size()), &am) == static_cast<int>(pb.size()));
            CHECK(eng->unpark(*im, false, io2, err, false));   // not linked: the next round's full-park check below starts from this image anyway
            CHECK(eng->sequence() == ha);
            CHECK(eng->mtp_past() == mtpa);
            CHECK(eng->prefix_info().positions == ca);
            const auto sb = eng->state_snapshot();
            CHECK(same_state(sa, sb));
            // back to a parked image of this state for the next round: park (full: the engine is not linked), keeping nothing else
            im = eng->park(false, 8, io2, err);
            CHECK(im != nullptr && !io2.incremental);
        }
        im.reset();
        CHECK(eng->park_pool_info().images == 0);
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

// M10.6a NVMe tier: spill -> restore -> continue is bit-identical to never evicting, and every failure falls back cleanly.
//  (1) engine level: the live sequence written from VRAM, and a parked image written from the pool, are restored after another sequence ran in between: the state snapshot, the
//      history, mtp_past and the checkpoint positions are byte-identical; a restore into the pool returns an image linked for an incremental park.
//  (2) failures: a write that fails (as a full disk) removes its file; a read error, a corrupted chunk, a file of another build and a file of another session (tag) are refused and
//      leave the engine reset.
//  (3) backend level: three agents ABCABC through a 256 MiB pool (room for two images, so sessions are spilled) give the same tokens per turn as the same order through a pool
//      large enough that nothing is evicted; the routes show spills and restores. Then the server counts injected failures and re-prefills.
// Spill files go to $MAAVO_SPILL_TEST_DIR, else <user cache dir>/maavo/park-test; they are removed at the end.
MAAVO_TEST(backend_session_spill_exact) {
    gputest::pool_close();
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    std::string dir;
    if (const char* d = std::getenv("MAAVO_SPILL_TEST_DIR")) dir = d;
    else {
        const std::string c = platform::user_cache_dir(err);
        if (c.empty()) { std::printf("SKIPPED: %s\n", err.c_str()); return; }
        dir = c + "/maavo/park-test";
    }
    std::string note;
    if (!platform::spill_prepare_dir(dir, note, err)) { std::printf("SKIPPED: spill directory %s: %s\n", dir.c_str(), err.c_str()); return; }
    std::printf("spill test directory %s (%s)\n", dir.c_str(), note.c_str());
    auto file = gguf::GgufFile::open(path, err);
    if (!file) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr);
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.max_ctx = 12288;
    eo.prefill_chunk = 256;
    eo.prefix_cache_mib = 640;
    eo.prefix_interval = 512;
    auto eng = gputest::open_engine(*file, eo, err);
    if (!eng) { std::printf("SKIPPED or failed: %s\n", err.c_str()); return; }
    auto toks = [&](const std::string& s) { return tk->encode(s, false, false); };
    std::string sys, ta, tb, tc;
    for (int i = 0; i < 48; ++i) sys += "Rule " + std::to_string(i) + ": the assistant answers briefly and never invents numbers. ";
    for (int i = 0; i < 40; ++i) ta += "The quick brown fox jumps over the lazy dog number " + std::to_string(i) + ". ";
    for (int i = 0; i < 36; ++i) tb += "Lorem ipsum dolor sit amet, item " + std::to_string(i * 7) + " of the inventory list. ";
    for (int i = 0; i < 30; ++i) tc += "Weather report " + std::to_string(i) + ": light wind from the west, " + std::to_string(i % 9 + 3) + " degrees. ";
    const std::vector<std::int32_t> pa = toks(sys + "\nAgent A context:\n" + ta), pb = toks(sys + "\nAgent B context:\n" + tb), pc = toks(sys + "\nAgent C context:\n" + tc);
    auto same_state = [&](const std::vector<engine::Engine::StateTensor>& a, const std::vector<engine::Engine::StateTensor>& b) {
        int d = 0;
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() ||
                std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4) != 0) { if (d++ < 5) std::printf("state differs: %s layer %d\n", a[i].name.c_str(), a[i].layer); }
        return d == 0;
    };
    const std::string f1 = dir + "/test-live.park", f2 = dir + "/test-image.park";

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
        CHECK(eng->park_configure(std::size_t(512) << 20, false, err));
        CHECK(eng->spill_configure(4, err));
        {
            // No checkpoint yet. Taking the first one on another timeline must not change the layout fingerprint.
            engine::Engine::SpillIo small;
            engine::Engine::ParkedPtr image;
            CHECK(eng->prefill(pa.data(), 30) == 30);
            CHECK(eng->spill_write(nullptr, f1, 10, 3, small, err) && small.n_ckpt == 0);
            eng->reset();
            CHECK(eng->prefill(pb.data(), 128) == 128 && eng->prefix_info().n_ckpt > 0);
            auto job = eng->spill_restore_begin(f1, 10, false, err);
            CHECK(job && eng->spill_restore_finish(std::move(job), image, small, err));
            CHECK(eng->prefill(pa.data() + 30, 2) == 2 && eng->prefill_info().rerun_tokens == 30);
            CHECK(platform::spill_remove(f1, err));
            eng->reset();
        }
        const server::GenResult ra = be->generate(pa, go, [](std::int32_t) { return true; }, nullptr);
        CHECK(ra.stop == server::StopReason::MaxTokens);
        const auto s1 = eng->state_snapshot();
        const auto c1 = eng->prefix_info().positions;
        const auto h1 = eng->sequence();
        const int mtp1 = eng->mtp_past();
        std::int32_t am = -1;
        // (1a) the live sequence, from VRAM, all checkpoints
        engine::Engine::SpillIo io;
        CHECK(eng->spill_write(nullptr, f1, 11, 8, io, err));
        std::printf("spill from VRAM: %d tokens, %.1f MiB file (image %.1f MiB), %d checkpoints, %.2f ms (io %.2f)\n", io.n_past, io.bytes / 1048576.0, io.image_bytes / 1048576.0,
                    io.n_ckpt, io.ms, io.io_ms);
        CHECK(io.from_device && io.n_ckpt == static_cast<int>(c1.size()));
        CHECK(eng->sequence() == h1);   // the engine keeps the sequence
        CHECK(eng->prefill(pb.data(), static_cast<int>(pb.size()), &am) == static_cast<int>(pb.size()));
        engine::Engine::ParkedPtr img;
        {
            auto job = eng->spill_restore_begin(f1, 11, false, err);
            CHECK(job != nullptr);
            CHECK(eng->spill_restore_finish(std::move(job), img, io, err));
        }
        std::printf("restore (staging): %.2f ms (kv %.2f, io %.2f, wait %.2f), into pool %d\n", io.ms, io.kv_ms, io.io_ms, io.wait_ms, int(io.into_pool));
        CHECK(img == nullptr && !io.into_pool);
        CHECK(eng->sequence() == h1);
        CHECK(eng->mtp_past() == mtp1);
        CHECK(eng->prefix_info().positions == c1);
        CHECK(same_state(s1, eng->state_snapshot()));
        // (1b) a parked image, from the pool, including the settled checkpoint; restored into the pool
        engine::Engine::ParkIo pio;
        auto im = eng->park(false, 8, pio, err);
        CHECK(im != nullptr);
        CHECK(c1.size() >= 2 && c1.back() == static_cast<int>(h1.size()));
        CHECK(eng->spill_write(im.get(), f2, 22, 8, io, err));
        std::printf("spill from pool: %.1f MiB, %d checkpoints, %.2f ms (io %.2f)\n", io.bytes / 1048576.0, io.n_ckpt, io.ms, io.io_ms);
        CHECK(!io.from_device && io.n_ckpt == static_cast<int>(c1.size()));
        im.reset();
        CHECK(eng->park_pool_info().images == 0);
        CHECK(eng->prefill(pb.data(), static_cast<int>(pb.size()), &am) == static_cast<int>(pb.size()));
        {
            auto job = eng->spill_restore_begin(f2, 22, true, err);
            CHECK(job != nullptr);
            CHECK(eng->spill_restore_finish(std::move(job), img, io, err));
        }
        std::printf("restore (into pool): %.2f ms (kv %.2f, io %.2f, wait %.2f), into pool %d\n", io.ms, io.kv_ms, io.io_ms, io.wait_ms, int(io.into_pool));
        CHECK(img != nullptr && io.into_pool);
        CHECK(eng->sequence() == h1);
        CHECK(eng->mtp_past() == mtp1);
        CHECK(eng->prefix_info().positions == c1);
        CHECK(same_state(s1, eng->state_snapshot()));
        CHECK(img && eng->park_is_incremental(img.get()));   // linked like unpark(.., link = true)
        CHECK(eng->park_pool_info().images == 1);
        img.reset();

        // Measure the actual file and successful read/write volumes with one vs three checkpoints.
        for (int count : {1, 3}) {
            const auto path = dir + "/volume.park";
            CHECK(eng->spill_write(nullptr, path, 44, count, io, err));
            const auto bytes = fs::file_size(path);
            CHECK(bytes == io.bytes && io.n_ckpt == count);
            auto job = eng->spill_restore_begin(path, 44, false, err);
            CHECK(job != nullptr);
            // Restore the original image between arms so the second arm has the full set.
            CHECK(eng->spill_restore_finish(std::move(job), img, io, err));
            CHECK(io.bytes == bytes);
            std::printf("volume checkpoints=%d file/write=%zu read=%zu\n", count, std::size_t(bytes), io.bytes);
            CHECK(platform::spill_remove(path, err));
            job = eng->spill_restore_begin(f1, 11, false, err);
            CHECK(job && eng->spill_restore_finish(std::move(job), img, io, err));
        }

        // (2) failures
        eng->debug_spill_fault(4);
        CHECK(!eng->spill_write(nullptr, dir + "/test-fail.park", 33, 1, io, err));
        CHECK(err.find("producer failure") != std::string::npos);
        CHECK(!platform::path_exists(dir + "/test-fail.park"));
        eng->debug_spill_fault(1);
        CHECK(!eng->spill_write(nullptr, dir + "/test-fail.park", 33, 1, io, err));
        std::printf("injected write failure: %s\n", err.c_str());
        CHECK(err.find("No space left") != std::string::npos);
        CHECK(!platform::path_exists(dir + "/test-fail.park"));
        for (int kind = 2; kind <= 3; ++kind) {
            eng->debug_spill_fault(kind);
            auto job = eng->spill_restore_begin(f1, 11, false, err);
            CHECK(job != nullptr);
            CHECK(!eng->spill_restore_finish(std::move(job), img, io, err));
            std::printf("injected %s: %s\n", kind == 2 ? "read error" : "corruption", err.c_str());
            CHECK(err.find(kind == 2 ? "Input/output error" : "checksum mismatch") != std::string::npos);
            CHECK(eng->n_past() == 0);
        }
        CHECK(eng->spill_restore_begin(f1, 12, false, err) == nullptr);   // another session's file
        std::printf("wrong tag: %s\n", err.c_str());
        CHECK(err.find("stale") != std::string::npos);
        {   // another build: the build id (bytes 40..47 of the header) differs
            std::fstream fs(f1, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekp(40);
            const char junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            fs.write(junk, 8);
        }
        CHECK(eng->spill_restore_begin(f1, 11, false, err) == nullptr);
        std::printf("other build: %s\n", err.c_str());
        CHECK(err.find("another build") != std::string::npos);
        CHECK(eng->park_pool_info().images == 0);
        platform::spill_remove(f1, err);
        platform::spill_remove(f2, err);

        // Independent source turns. The live arm supplies the exact continuation oracle.
        CHECK(eng->prefill_cut_grid() > 0);
        for (bool pf_only : {false, true}) for (int odd : {0, 1}) for (bool edit : {false, true}) {
            const int prompt_n = pf_only ? 130 + odd : 128;
            const int end = (pf_only ? 130 : 132) + odd;
            std::vector<std::int32_t> base(pa.begin(), pa.begin() + prompt_n), ref_ids, ref_history;
            std::uint64_t ref_hash = 0;
            int ref_kept = -1;
            for (int route = 0; route < 4; ++route) {
                eng->reset();
                go.max_tokens = end - prompt_n + 1;
                auto result = be->generate(base, go, [](std::int32_t) { return true; }, nullptr);
                CHECK(result.stop == server::StopReason::MaxTokens && eng->n_past() == end);
                auto next = eng->sequence();
                if (!route) ref_history = next;
                CHECK(next == ref_history);
                if (edit) next.back() = (next.back() + 1) % eng->n_vocab();
                next.insert(next.end(), pb.begin(), pb.begin() + 7);
                const auto checkpoints = eng->prefix_info().positions;
                CHECK(!checkpoints.empty() && checkpoints.back() == (pf_only ? 128 : end));
                engine::Engine::ParkedPtr parked;
                if (route == 1 || route == 3) {
                    parked = eng->park(false, 3, pio, err);
                    CHECK(parked != nullptr);
                }
                if (route >= 2) {
                    CHECK(eng->spill_write(parked.get(), f2, 55, 3, io, err));
                    parked.reset();
                }
                if (route) {
                    eng->reset();
                    CHECK(eng->prefill(pb.data(), 71) == 71);
                    if (route == 1) {
                        CHECK(eng->unpark(*parked, false, pio, err));
                    } else {
                        auto job = eng->spill_restore_begin(f2, 55, route == 3, err);
                        CHECK(job && eng->spill_restore_finish(std::move(job), parked, io, err));
                        CHECK(io.into_pool == (route == 3));
                        CHECK(platform::spill_remove(f2, err));
                    }
                }
                CHECK(eng->prefix_info().positions == checkpoints);
                const int n = static_cast<int>(next.size());
                const int kept = eng->prefix_restore(next.data(), n);
                CHECK(kept == (edit || (pf_only && odd) ? 128 : end));
                if (pf_only && !odd && !edit) {
                    eng->set_prefill_cancel([] { return true; });
                    CHECK(eng->prefill(next.data() + kept, n - kept) == 0);
                    CHECK(eng->prefill_info().cancelled && eng->n_past() == end && eng->sequence() == ref_history);
                    eng->set_prefill_cancel(nullptr);
                }
                std::uint64_t hash = 14695981039346656037ull;
                int rows = 0;
                engine::Engine::PrefillLogits want{n - 1, n, [&](int pos, const float* logits) {
                    CHECK(pos == n - 1);
                    ++rows;
                    const auto* bytes = reinterpret_cast<const unsigned char*>(logits);
                    for (std::size_t i = 0; i < eng->n_vocab() * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
                }};
                CHECK(eng->prefill(next.data() + kept, n - kept, &am, &want) == n - kept);
                CHECK(rows == 1 && !eng->prefill_info().resume_inexact);
                if (pf_only && !odd && !edit) CHECK(eng->prefill_info().rerun_tokens == 2);
                std::vector<std::int32_t> ids{am};
                for (int i = 0; i < 3; ++i) {
                    eng->eval_window(&ids.back(), 1, n + i, &am);
                    ids.push_back(am);
                }
                if (!route) { ref_kept = kept; ref_hash = hash; ref_ids = ids; }
                CHECK(kept == ref_kept && hash == ref_hash && ids == ref_ids);
                std::printf("matrix pf=%d end=%d edit=%d route=%d kept=%d hash=%llu ids=%d,%d,%d,%d\n",
                            int(pf_only), end, int(edit), route, kept, (unsigned long long)hash, ids[0], ids[1], ids[2], ids[3]);
            }
        }
    }

    // Oversized live fork: preserve the old session on disk without resetting the new fork.
    {
        server::EngineBackendOptions bo;
        bo.ctx = eo.max_ctx;
        bo.speculative = bo.prefix_reuse = bo.spill_required = true;
        bo.max_sessions = 4;
        bo.park_mib = 256;
        bo.spill_gib = 4;
        bo.spill_dir = dir;
        eng->reset();
        auto be = server::EngineBackend::create(*eng, *tk, bo, err);
        CHECK(be != nullptr);
        auto has = [](const server::GenResult& r, const std::string& k, const std::string& value) {
            for (const auto& t : r.tags) if (t.first == k && t.second.find(value) != std::string::npos) return true;
            return false;
        };
        std::vector<std::int32_t> big;
        while (big.size() < 8704) big.insert(big.end(), pa.begin(), pa.end());
        big.resize(8704);
        server::GenOptions go;
        go.session = "large";
        go.max_tokens = 6;
        auto accept = [](std::int32_t) { return true; };
        CHECK(be->generate(big, go, accept, nullptr).stop == server::StopReason::MaxTokens);
        CHECK(eng->park_need(nullptr) > eng->park_pool_info().budget);
        auto next = eng->sequence();
        next.insert(next.end(), pb.begin(), pb.begin() + 8);
        std::vector<std::int32_t> ref, out;
        const auto live = be->generate(next, go, [&](auto id) { ref.push_back(id); return true; }, nullptr);
        // Recreate the same source, then fork through a shared prefix.
        eng->reset();
        CHECK(be->generate(big, go, accept, nullptr).stop == server::StopReason::MaxTokens);
        go.session = "fork";
        const auto fork = be->generate(big, go, accept, nullptr);
        CHECK(has(fork, "route", "fork-live") && has(fork, "spilled", ",vram)") && !has(fork, "dropped", ""));
        go.session = "large";
        be->debug_spill_fault(1);
        const auto restored = be->generate(next, go, [&](auto id) { out.push_back(id); return true; }, nullptr);
        CHECK(has(restored, "park_error", "pool budget") && has(restored, "spill_error", "No space left") && has(restored, "dropped", "fork"));
        CHECK(has(restored, "route", "spill-restore") && !has(restored, "spill_restore_error", ""));
        CHECK(!ref.empty() && out == ref && live.stop == restored.stop && live.n_prompt_reused == restored.n_prompt_reused);
    }

    // (3) backend level: ABCABC with spills against the same order without evictions
    struct Turn { char agent; std::vector<std::int32_t> out; std::string route; int kept = -1; };
    auto run = [&](std::size_t park_mib, std::size_t spill_gib, const std::string& order, std::vector<Turn>& turns, std::map<std::string, double>* last_timing) {
        server::EngineBackendOptions bo;
        bo.ctx = eo.max_ctx;
        bo.speculative = true;
        bo.spec_k = 3;
        bo.spec_adaptive = true;
        bo.prefix_reuse = true;
        bo.max_sessions = 4;
        bo.park_mib = park_mib;
        bo.spill_gib = spill_gib;
        bo.spill_dir = dir;
        if (order.find('P') != std::string::npos) bo.park_incremental = false;
        bo.spill_required = spill_gib > 0;
        eng->reset();
        auto be = server::EngineBackend::create(*eng, *tk, bo, err);
        CHECK(be != nullptr);
        if (!be) return;
        server::GenOptions go;
        go.max_tokens = 16;
        engine::Engine::ParkedPtr pressure_image;
        std::vector<std::int32_t> prompt[3] = {pa, pb, pc};
        int n[3] = {0, 0, 0};
        for (std::size_t i = 0; i < order.size(); ++i) {
            const char c = order[i];
            if (c == 'P') {
                // Hold a second pool image outside the victim set while B's file fills the disk budget.
                engine::Engine::ParkIo io;
                pressure_image = eng->park(true, 0, io, err);
                CHECK(pressure_image != nullptr);
                be->debug_freeze_spill_budget();
                continue;
            }
            if (c == 'F') { be->debug_spill_fault(2); continue; }   // the next restore fails with a read error
            if (c == 'W') { be->debug_spill_fault(1); continue; }   // the next spill write fails as a full disk
            const int a = c - 'A';
            if (n[a] > 0) {
                const std::vector<std::int32_t> more = toks(std::string("\nFollow-up ") + std::to_string(n[a]) + " for agent " + c + ": continue the list.\n");
                prompt[a].insert(prompt[a].end(), more.begin(), more.end());
            }
            Turn t;
            t.agent = c;
            const server::GenResult r = be->generate(prompt[a], go, [&](std::int32_t x) { t.out.push_back(x); return true; }, nullptr);
            CHECK(r.stop == server::StopReason::MaxTokens || r.stop == server::StopReason::Eog);
            std::string tags;
            for (const auto& kv : r.tags) {
                if (kv.first == "route") t.route = kv.second;
                if (kv.first == "spilled" || kv.first == "evicted" || kv.first == "dropped" || kv.first == "spill_error" || kv.first == "spill_restore_error") tags += " " + kv.first + "=" + kv.second;
            }
            t.kept = r.n_prompt_reused;
            double restore = -1;
            if (last_timing) last_timing->clear();
            for (const auto& kv : r.timing) { if (kv.first == "spill_restore_ms") restore = kv.second; if (last_timing) (*last_timing)[kv.first] = kv.second; }
            std::printf("  pool %zu MiB spill %zu GiB, turn %c%d: prompt %zu reused %d restore %s route %s spill_restore_ms %.2f%s; engine n_past %d history %zu, stop %d gen %zu\n", park_mib, spill_gib, c, n[a] + 1, prompt[a].size(),
                        r.n_prompt_reused, r.restore.c_str(), t.route.c_str(), restore, tags.c_str(), eng->n_past(), eng->sequence().size(), int(r.stop), t.out.size());
            prompt[a].insert(prompt[a].end(), t.out.begin(), t.out.end());
            ++n[a];
            turns.push_back(std::move(t));
        }
        CHECK(be->spill_dir().empty() == (spill_gib == 0));
    };
    std::vector<Turn> ref, spl;
    run(1024, 0, "ABCABC", ref, nullptr);
    run(256, 4, "ABCABC", spl, nullptr);
    CHECK(ref.size() == 6 && spl.size() == 6);
    int restores = 0;
    for (std::size_t i = 0; i < ref.size() && i < spl.size(); ++i) {
        CHECK(ref[i].out == spl[i].out && ref[i].kept == spl[i].kept);
        if (ref[i].out != spl[i].out) std::printf("turn %zu (agent %c) differs: route %s vs %s\n", i, ref[i].agent, ref[i].route.c_str(), spl[i].route.c_str());
        restores += spl[i].route == "spill-restore";
    }
    std::printf("restores in the spill run: %d\n", restores);
    CHECK(restores >= 1);
    std::vector<Turn> pressure;
    std::map<std::string, double> counts;
    run(256, 4, "ABCAPB", pressure, &counts);
    CHECK(pressure.size() == 5 && pressure.back().route == "spill-restore");
    CHECK(pressure.back().kept == ref[4].kept && pressure.back().out == ref[4].out);
    CHECK(counts["spill_fail_n"] == 1 && counts["spill_evict_n"] == 0);
    // injected failures through the server: a failed spill write drops the session (counted), a failed restore re-prefills (counted); the outputs stay those of the reference
    // run 1: A2 spills s2 (B), then the restore of B2 fails with a read error and B re-prefills; run 2: A2's spill write fails as a full disk and B is dropped
    for (const char* order : {"ABCAFBC", "ABCWABC"}) {
        std::vector<Turn> flt;
        std::map<std::string, double> tm;
        run(256, 4, order, flt, &tm);
        CHECK(flt.size() == 6);
        // a dropped or re-prefilled session is not required to give the reference tokens (its earlier replies are re-prefilled instead of coming from the decode windows, M10.2 report)
        int same = 0;
        for (std::size_t i = 0; i < flt.size() && i < ref.size(); ++i) same += flt[i].out == ref[i].out;
        std::printf("fault run %s: %d of %zu turns equal the reference\n", order, same, flt.size());
        std::printf("fault run %s counters: spill_n %.0f spill_fail_n %.0f spill_restore_n %.0f spill_restore_fail_n %.0f\n", order, tm["spill_n"], tm["spill_fail_n"], tm["spill_restore_n"],
                    tm["spill_restore_fail_n"]);
        if (order[3] == 'A') CHECK(tm["spill_restore_fail_n"] == 1 && flt[4].route == "spill-restore-failed");
        else CHECK(tm["spill_fail_n"] == 1);
    }
    eng->debug_spill_fault(0);
    std::vector<std::string> left;
    platform::spill_list_dir(dir, left, err);
    for (const auto& n : left) if (n.rfind("run-", 0) == 0) std::printf("left behind: %s\n", n.c_str());
    for (const auto& n : left) CHECK(n.rfind("run-", 0) != 0);   // each backend removed its run directory
}
