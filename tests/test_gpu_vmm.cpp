// M7.4: growable KV (HIP virtual memory) (no settle wait):
//  * cache_vmm_multi_engine: engines opened and destroyed one after the other in ONE process (the M7.2 "Page not present" fault showed up in the second to fourth engine of
//    maavo_gpu_tests spec_, whose third engine is UD-IQ4_XS; that engine is left out here because with the IQ2 file still mapped it swaps on this 32 GB machine), alternating all-resident and cache mode; every engine must give bit-identical logits and ids for the same short greedy trace.
//  * cache_vmm_reset_returns_slots: the KV grows past what the free VRAM holds (auto slot count, so every growth retires cache slot rows), then reset() gives the retired slot rows
//    and the KV memory back, and the outputs after the reset are bit-identical to a fresh engine's (and to the same engine's before the growth).
// cache_vmm_multi_engine uses UD-IQ2_XXS (and UD-IQ4_XS when present), cache_vmm_reset_returns_slots UD-IQ4_XS. Skips with a reason when a model file is missing.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/engine/engine.h"
#include "gpu/vmm.h"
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

std::string find_iq4xs_model() {
    if (const char* e = std::getenv("MAAVO_IQ4XS_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    std::error_code ec;
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    if (!fs::is_directory(snaps, ec)) return {};
    for (const auto& d : fs::directory_iterator(snaps, ec)) {
        const fs::path c = d.path() / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(c, ec)) return c.string();
    }
    return {};
}

const std::vector<std::int32_t> kPrompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264,
                                           5010, 1898, 13325, 264, 869, 11, 2583, 45776, 321, 799, 2526, 3010, 13, 248046, 198, 248045, 74455, 198, 248068};
constexpr int kSteps = 16;

struct Trace {
    std::vector<std::int32_t> ids;
    std::vector<float> logits;   // kSteps x n_vocab
};

void run_trace(engine::Engine& e, Trace& t) {
    const std::size_t V = e.config().n_vocab;
    e.reset();
    t.ids.clear();
    t.logits.assign(kSteps * V, 0.f);
    int pos = 0;
    for (std::size_t i = 0; i + 1 < kPrompt.size(); ++i, ++pos) e.eval(kPrompt[i], pos, nullptr, nullptr);
    std::int32_t tok = kPrompt.back();
    for (int s = 0; s < kSteps; ++s, ++pos) {
        std::int32_t am = -1;
        e.eval(tok, pos, t.logits.data() + std::size_t(s) * V, &am);
        t.ids.push_back(am);
        tok = am;
    }
}

std::size_t differ(const Trace& a, const Trace& b) {
    std::size_t d = a.ids != b.ids ? 1 : 0;
    if (a.logits.size() != b.logits.size()) return d + 1;
    for (std::size_t i = 0; i < a.logits.size(); ++i) d += std::memcmp(&a.logits[i], &b.logits[i], 4) != 0;
    return d;
}

// batched prefill of the short prompt; returns the logits of the last position (the lent scratch is the block that moved when slot rows came back)
std::vector<float> prefill_logits(engine::Engine& e) {
    const int n = static_cast<int>(kPrompt.size());
    std::vector<float> out;
    engine::Engine::PrefillLogits w;
    w.lo = n - 1;
    w.hi = n;
    w.fn = [&](int, const float* l) { out.assign(l, l + e.config().n_vocab); };
    e.reset();
    CHECK(e.prefill(kPrompt.data(), n, nullptr, &w) == n);
    return out;
}

engine::EngineOptions base_opts(engine::ExpertMode m) {
    engine::EngineOptions eo;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.experts = m;
    eo.kv_int8 = 0;
    eo.mtp = true;
    eo.mtp_vocab = 8192;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    return eo;
}
} // namespace

MAAVO_TEST(cache_vmm_multi_engine) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    Trace ref;
    bool have_ref = false;
    const int n_engines = std::getenv("MAAVO_VMM_ENGINES") ? std::atoi(std::getenv("MAAVO_VMM_ENGINES")) : 12;
    std::size_t total_diff = 0;
    for (int i = 0; i < n_engines; ++i) {
        const bool cache = (i % 2) == 1;
        engine::EngineOptions eo = base_opts(cache ? engine::ExpertMode::Cache : engine::ExpertMode::Vram);
        eo.prefill_chunk = 0;
        eo.max_ctx = 1024;
        if (cache) eo.cache_slots = 8;
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        Trace t;
        run_trace(*e, t);
        if (!have_ref) { ref = t; have_ref = true; }
        const std::size_t d = differ(ref, t);
        std::printf("engine %d (%s): %zu logits/ids differ from engine 0\n", i, cache ? "cache" : "vram", d);
        total_diff += d;
    }
    CHECK(total_diff == 0);
}

MAAVO_TEST(cache_vmm_reset_returns_slots) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq4xs_model();   // the batched prefill needs uniform expert record sizes (not the IQ2 model)
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    engine::EngineOptions eo = base_opts(engine::ExpertMode::Cache);
    eo.max_ctx = 40960;
    eo.kv_initial_positions = 2048;   // auto slot count: the cache takes all free VRAM above the reserve, so every growth beyond this retires slot rows
    Trace t_fresh, t_after, t_new;
    std::vector<float> p_fresh, p_after, p_new;
    int slots0 = 0, slots_grown = 0, slots_reset = 0;
    std::size_t kv0 = 0, kv_grown = 0, kv_reset = 0;
    {
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        slots0 = e->stats().cache_slots;
        kv0 = e->stats().kv_mapped_bytes;
        run_trace(*e, t_fresh);
        p_fresh = prefill_logits(*e);
        // a long synthetic context (cyclic prompt tokens) through the batched prefill: the KV grows to 36K positions
        std::vector<std::int32_t> long_ids;
        for (int i = 0; i < 36000; ++i) long_ids.push_back(kPrompt[std::size_t(i) % (kPrompt.size() - 1)]);
        // A pass that computes all logits has the output matrix copied into rows of the cache. The growing KV cache wants them, and so does the reset
        std::vector<float> all(e->config().n_vocab);
        const auto borrow = [&] {
            const int copies = e->stats().head_copies;
            e->eval(kPrompt[0], e->n_past(), all.data(), nullptr);
            return e->stats().head_copies - copies;
        };
        e->reset();
        CHECK(borrow() == 1 && borrow() == 0);
        e->reset();
        const int done = e->prefill(long_ids.data(), static_cast<int>(long_ids.size()));
        CHECK(done == static_cast<int>(long_ids.size()));
        slots_grown = e->stats().cache_slots;
        kv_grown = e->stats().kv_mapped_bytes;
        CHECK(borrow() == 1);
        e->reset();
        slots_reset = e->stats().cache_slots;
        kv_reset = e->stats().kv_mapped_bytes;
        std::printf("slots per layer: open %d, grown (36000 positions) %d, after reset %d; KV mapped %.0f MiB -> %.0f MiB -> %.0f MiB\n", slots0, slots_grown, slots_reset, kv0 / 1048576.0,
                    kv_grown / 1048576.0, kv_reset / 1048576.0);
        run_trace(*e, t_after);
        p_after = prefill_logits(*e);   // first batched prefill after the rows came back
    }
    {
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
        run_trace(*e, t_new);
        p_new = prefill_logits(*e);
    }
    const std::size_t d_before = differ(t_fresh, t_after), d_new = differ(t_new, t_after);
    auto pdiff = [](const std::vector<float>& a, const std::vector<float>& b) { std::size_t d = a.size() != b.size() || a.empty(); for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0; return d; };
    const std::size_t pd_before = pdiff(p_fresh, p_after), pd_new = pdiff(p_new, p_after);
    std::printf("after reset vs the same engine before the growth: %zu differ; vs a fresh engine: %zu differ; batched prefill logits: %zu / %zu differ\n", d_before, d_new, pd_before, pd_new);
    CHECK(slots_grown < slots0);          // the growth really retired slot rows
    CHECK(slots_reset >= slots0 - 1);     // reset gave the rows back as far as the free VRAM above the reserve allows; memory the engine took since open (kernel modules loaded by the first prefill) can cost one row
    CHECK(kv_reset <= kv0);               // and the KV is back at its initial size
    CHECK(d_before == 0);
    CHECK(d_new == 0);
    CHECK(pd_before == 0);
    CHECK(pd_new == 0);
}

// M7.4b / M7.4c regression test: reset -> unretire -> grow (retire) -> grow (retire) -> prefill, several cycles with the 128K-capable configuration (the path on which M7.3 saw the batched
// prefill return the invalid argmax 0x7fffffff, "token id outside the vocabulary", in 13 of 30 runs; M7.4c made retire / unretire logical so that the driver is never called). Every prefill
// must return a valid token, and the first token of the same prompt must be the same after every reset.
MAAVO_TEST(cache_vmm_regrow_cycles) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    engine::EngineOptions eo = base_opts(engine::ExpertMode::Cache);
    eo.max_ctx = 131344;
    eo.cache_reserve_mib = std::getenv("MAAVO_VMM_RESERVE") ? std::atoi(std::getenv("MAAVO_VMM_RESERVE")) : 524;
    const auto t_open = std::chrono::steady_clock::now();
    auto e = gputest::open_engine(*file, eo, err);
    if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    auto secs = [](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); };
    std::printf("open: %.1f s\n", secs(t_open));
    const int V = static_cast<int>(e->config().n_vocab);
    std::vector<std::int32_t> ids;
    const int plen = std::getenv("MAAVO_VMM_PROMPT") ? std::atoi(std::getenv("MAAVO_VMM_PROMPT")) : 10240;   // past kv_initial_positions (8192): every cycle grows the KV and retires slot rows
    for (int i = 0; i < plen; ++i) ids.push_back(kPrompt[std::size_t(i) % (kPrompt.size() - 1)]);
    const int cycles = std::getenv("MAAVO_VMM_CYCLES") ? std::atoi(std::getenv("MAAVO_VMM_CYCLES")) : 3;
    std::int32_t first = -2;
    int bad = 0;
    for (int c = 0; c < cycles; ++c) {
        const auto t_cycle = std::chrono::steady_clock::now();
        e->reset();
        const int before = e->stats().cache_slots;
        std::int32_t am = -1;
        CHECK(e->prefill(ids.data(), static_cast<int>(ids.size()), &am) == static_cast<int>(ids.size()));
        std::int32_t tok = am;
        bool ok = am >= 0 && am < V;
        const int dsteps = std::getenv("MAAVO_VMM_DECODE") ? std::atoi(std::getenv("MAAVO_VMM_DECODE")) : 40;
        for (int s = 0; s < dsteps && ok; ++s) {   // decode passes: the first one maps the KV beyond the prompt (a second grow, which can retire one more cache row)
            std::int32_t nx = -1;
            e->eval(tok, e->n_past(), nullptr, &nx);
            ok = nx >= 0 && nx < V;
            tok = nx;
        }
        std::printf("cycle %d: slots after reset %d, after prefill %d, first token %d%s (%.1f s)\n", c, before, e->stats().cache_slots, am, ok ? "" : "  INVALID", secs(t_cycle));
        if (!ok) ++bad;
        if (first == -2) first = am;
        else if (am != first) { ++bad; std::printf("  first token differs from cycle 0 (%d)\n", first); }
    }
    CHECK(bad == 0);
}

// M7.11 KV overrun guard. The KV ranges alias the top slot rows of the expert cache arena (M7.4c), so a KV position beyond the grown range would corrupt expert slots silently. This test provokes
// overruns on the real UD-IQ4_XS cache-mode engine and expects the guard to fire:
//  1. host: debug_kv_check on a position beyond the addressable range throws "KV overrun guard";
//  2. host, launch paths: with kv_ensure disabled (debug_skip_kv_ensure: a path that forgot its range check) the batched prefill past the initial positions and a window pass at the end of the
//     addressable range both throw before any kernel runs, and the engine works again afterwards;
//  3. device (only in a build with -DMAAVO_HIP_DEFS=-DMAAVO_KV_GUARD=1): a valid run reports no violation, and with the device limit forced below the used positions the window pass and the prefill
//     throw "KV overrun guard (device)". Without the device checks this part prints that it was not run.
MAAVO_TEST(cache_vmm_kvguard) {
    gputest::pool_close();
    const std::string path = find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    engine::EngineOptions eo = base_opts(engine::ExpertMode::Cache);
    eo.max_ctx = 40960;
    eo.kv_initial_positions = 2048;   // the KV starts at 2048 positions: everything beyond needs a growth (retired slot rows)
    auto e = gputest::open_engine(*file, eo, err);
    if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    auto throws_guard = [&](const char* what, const char* needle, auto&& fn) {
        bool fired = false;
        std::string msg;
        try { fn(); } catch (const std::logic_error& ex) { fired = true; msg = ex.what(); } catch (const std::exception& ex) { msg = std::string("other exception: ") + ex.what(); }
        const bool ok = fired && msg.find(needle) != std::string::npos;
        std::printf("  %-52s %s%s%s\n", what, ok ? "guard fired: " : "NOT FIRED ", msg.substr(0, 150).c_str(), msg.size() > 150 ? " ..." : "");
        CHECK(ok);
    };
    std::printf("KV guard test: device checks %s\n", e->kv_guard_device() ? "compiled in" : "NOT compiled in (host checks only)");
    // 1. the check function
    const int kvp = static_cast<int>(e->stats().kv_positions);
    CHECK(kvp >= 2048);
    e->debug_kv_check(0, kvp);   // the whole addressable range is fine
    throws_guard("debug_kv_check(addressable end, 1)", "KV overrun guard", [&] { e->debug_kv_check(kvp, 1); });
    throws_guard("debug_kv_check(-1, 1)", "KV overrun guard", [&] { e->debug_kv_check(-1, 1); });
    // 2. launch paths without kv_ensure
    std::vector<std::int32_t> ids;
    for (int i = 0; i < 3000; ++i) ids.push_back(kPrompt[std::size_t(i) % (kPrompt.size() - 1)]);
    e->reset();
    e->debug_skip_kv_ensure(true);
    throws_guard("prefill of 3000 tokens past 2048 addressable", "KV overrun guard: prefill", [&] { e->prefill(ids.data(), 3000); });
    e->reset();
    CHECK(e->prefill(ids.data(), kvp) == kvp);   // exactly the addressable range: allowed
    std::int32_t tok = kPrompt.back(), am = -1;
    throws_guard("window pass at the first position beyond the range", "KV overrun guard: eval_window", [&] { e->eval_window(&tok, 1, kvp, &am, nullptr); });
    e->debug_skip_kv_ensure(false);
    e->reset();
    {   // the engine is intact: the same window pass after a normal growth works
        CHECK(e->prefill(ids.data(), 3000) == 3000);
        e->eval_window(&tok, 1, 3000, &am, nullptr);
        CHECK(am >= 0);
    }
    // 3. device checks
    if (e->kv_guard_device()) {
        // the valid runs above (prefill past the growth, window pass) raised nothing. Now the limit is forced below the positions in use.
        CHECK(e->debug_kv_guard_limit(100));
        e->reset();
        throws_guard("device: prefill with the limit at 100 positions", "KV overrun guard (device): prefill", [&] { e->prefill(ids.data(), 300); });
        e->reset();
        e->debug_kv_guard_limit(-1);
        CHECK(e->prefill(ids.data(), 300) == 300);
        CHECK(e->debug_kv_guard_limit(100));
        throws_guard("device: window pass at position 300, limit 100", "KV overrun guard (device): eval_window", [&] { e->eval_window(&tok, 1, 300, &am, nullptr); });
        e->debug_kv_guard_limit(-1);
        e->reset();
        CHECK(e->prefill(ids.data(), 300) == 300);   // limit restored: a clean run again, the record was cleared by the throw
        e->eval_window(&tok, 1, 300, &am, nullptr);
        CHECK(am >= 0);
    } else {
        std::printf("  device checks not run (this build has no -DMAAVO_KV_GUARD=1 code objects)\n");
    }
}

// The raw keys of the indexer lie in a ring of 8192 positions (Engine::Impl::kRawKeys). A checkpoint or a parked session whose last block of four positions is incomplete still needs up to three of
// them, and brings them back after the ring has gone round: the tokens behind it get the same logits and leave the same state.
MAAVO_TEST(cache_vmm_raw_key_ring) {
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::EngineOptions eo = base_opts(engine::ExpertMode::Cache);
    eo.kv_int8 = 1;
    eo.mtp = false;   // its cache would lag behind the single tokens, and a checkpoint needs it
    eo.max_ctx = 20480;
    eo.prefill_chunk = 1024;
    eo.prefix_cache_mib = 1024;
    std::string err;
    engine::Engine* e = gputest::pool_engine(path, eo, err);
    if (!e) { std::printf("failed: %s\n", err.c_str()); CHECK(err.empty()); return; }
    CHECK(e->park_configure(std::size_t(1) << 30, false, err));
    const std::size_t V = e->config().n_vocab;
    std::vector<std::int32_t> text;
    for (std::size_t i = 0; i < 17000; ++i) text.push_back(kPrompt[i % 97 % (kPrompt.size() - 1)]);
    constexpr int kFrom = 8192 + 64, kGo = 6;
    struct After { std::vector<float> logits; std::vector<engine::Engine::StateTensor> state; };
    const auto go_on = [&](int at) {   // kGo tokens from position `at` on
        After a;
        a.logits.resize(kGo * V);
        for (int i = 0; i < kGo; ++i) e->eval(text[std::size_t(at + i)], at + i, a.logits.data() + std::size_t(i) * V, nullptr);
        a.state = e->state_snapshot();
        return a;
    };
    const auto same = [&](const After& a, const After& b, const char* what) {
        std::size_t d = 0;
        for (std::size_t i = 0; i < a.logits.size(); ++i) d += std::memcmp(&a.logits[i], &b.logits[i], 4) != 0;
        std::printf("%s: %zu logits differ\n", what, d);
        CHECK(d == 0);
        CHECK(gputest::state_diff(a.state, b.state, what) == 0);
    };
    e->reset();
    CHECK(e->prefill(text.data(), kFrom, nullptr) == kFrom);
    std::vector<After> want;
    for (int r = 1; r <= 3; ++r) {
        const int at = kFrom + 16 * r + r;
        while (e->n_past() < at) e->eval(text[std::size_t(e->n_past())], e->n_past(), nullptr, nullptr);
        CHECK(e->prefix_checkpoint());
        want.push_back(go_on(at));
    }
    const auto round = [&] {   // the ring goes round once
        const int n = 8192 + 100;
        CHECK(e->prefill(text.data() + e->n_past(), n, nullptr) == n);
    };
    round();
    for (int r = 3; r >= 1; --r) {
        const int at = kFrom + 16 * r + r;
        CHECK(e->prefix_restore(text.data(), at + 1) == at);
        same(want[std::size_t(r - 1)], go_on(at), "from a checkpoint");
        CHECK(e->prefix_restore(text.data(), at + 1) == at);
        engine::Engine::ParkIo io;
        engine::Engine::ParkedPtr img = e->park(false, 8, io, err);
        CHECK(img != nullptr);
        round();
        CHECK(e->unpark(*img, false, io, err));
        same(want[std::size_t(r - 1)], go_on(at), "from a parked session");
    }
    gputest::pool_close();   // its engine has a park pool now
}
