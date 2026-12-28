// Persistent decode kernel (M3.2) vs the per-op engine on the real UD-IQ2_XXS model: greedy decoding of the same 39-token
// chat prompt (bench/prompts/chat_1.txt after the chat template) must give the same 24 token ids, the persistent path must
// launch exactly one kernel per token, and its grid barriers must all have been passed. The final logits of both paths
// are compared and reported (they need not be bit-identical, see docs/reports/task_m3.2_report.md).
// Skips with a reason when the model file is missing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/engine/engine.h"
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

struct Run {
    std::vector<std::int32_t> ids;
    std::vector<float> last_logits;
    std::uint64_t launches = 0;
    unsigned barriers = 0;
};

// Greedy decode: prefill the prompt (argmax on the last token), then n_gen tokens; logits of the last evaluated token kept.
bool run_greedy(const gguf::GgufFile& file, engine::ExecMode mode, const std::vector<std::int32_t>& prompt, int n_gen, Run& out, std::string& err) {
    engine::EngineOptions eo;
    eo.prefill_chunk = 0;   // M6.2: batched prefill (default) is not under test here
    eo.max_ctx = 128;
    eo.verbose = false;
    eo.exec = mode;
    eo.persistent_coop = mode == engine::ExecMode::Persistent;
    auto eng = gputest::open_engine(file, eo, err);
    if (!eng) return false;
    std::int32_t next = -1;
    for (std::size_t i = 0; i < prompt.size(); ++i) eng->eval(prompt[i], static_cast<int>(i), nullptr, i + 1 == prompt.size() ? &next : nullptr);
    out.last_logits.assign(eng->config().n_vocab, 0.f);
    int pos = static_cast<int>(prompt.size());
    for (int i = 0; i < n_gen; ++i) {
        out.ids.push_back(next);
        const bool last = i + 1 == n_gen;
        eng->eval(next, pos++, last ? out.last_logits.data() : nullptr, &next);
    }
    out.launches = eng->stats().launches_last_eval;
    out.barriers = eng->stats().barriers_last_eval;
    return true;
}
} // namespace

MAAVO_TEST(persistent_matches_ops_iq2xxs) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    const std::vector<std::int32_t> prompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264,
                                              5010, 1898, 13325, 264, 869, 11, 2583, 45776, 321, 799, 2526, 3010, 13, 248046, 198, 248045, 74455, 198, 248068};
    constexpr int kGen = 24;
    Run ops, per;
    if (!run_greedy(*file, engine::ExecMode::Ops, prompt, kGen, ops, err)) { std::printf("SKIPPED: ops engine unavailable: %s\n", err.c_str()); return; }
    if (!run_greedy(*file, engine::ExecMode::Persistent, prompt, kGen, per, err)) {
        // an explicit failure, not a fallback: the persistent path must be available on the target
        std::printf("persistent engine failed to open: %s\n", err.c_str());
        CHECK(false);
        return;
    }
    CHECK(ops.ids.size() == per.ids.size());
    int same = 0;
    for (std::size_t i = 0; i < ops.ids.size() && i < per.ids.size(); ++i) same += ops.ids[i] == per.ids[i];
    double dd = 0, rr = 0, worst = 0;
    int ia = 0, ib = 0;
    for (std::size_t k = 0; k < ops.last_logits.size(); ++k) {
        const double df = double(per.last_logits[k]) - ops.last_logits[k];
        dd += df * df;
        rr += double(ops.last_logits[k]) * ops.last_logits[k];
        worst = std::max(worst, std::fabs(df));
        if (per.last_logits[k] > per.last_logits[ia]) ia = int(k);
        if (ops.last_logits[k] > ops.last_logits[ib]) ib = int(k);
    }
    std::printf("       greedy ids equal %d/%d, final logits rel-rms %.3e, max |diff| %.3e, argmax %d vs %d; persistent: %llu launch(es)/token, %u barriers/token\n", same,
                kGen, std::sqrt(dd / rr), worst, ia, ib, static_cast<unsigned long long>(per.launches), per.barriers);
    CHECK(same == kGen);
    CHECK(per.launches == 1);
    CHECK(per.barriers > 100);
    CHECK(ops.launches > 1000);
    CHECK(std::sqrt(dd / rr) < 1e-3);
}
