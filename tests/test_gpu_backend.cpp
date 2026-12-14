// EngineBackend (M5.5): a cancel (client disconnect) aborts a long batched prefill between chunks; the next request is exact. Skips with a reason when the model is missing.
#include <cstdio>
#include <cstdlib>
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
