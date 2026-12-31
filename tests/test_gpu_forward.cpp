// GPU forward pass vs the CPU reference on the real UD-IQ4_XS model (M2.2): per-layer residual agreement and logits for a
// short prompt. A sanity gate, not the parity gate: the parity numbers (KL, top-1) come from `maavo-run --kl-base`.
// Skips with a reason when the model file is missing.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

#include "core/gguf/gguf.h"
#include "models/qwen4/ref/model.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_pool.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo;

namespace {
std::string find_model() {
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    std::error_code ec;
    if (!fs::exists(snaps, ec)) return {};
    for (const auto& s : fs::directory_iterator(snaps, ec)) {
        const fs::path c = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(c, ec)) return c.string();
    }
    return {};
}
// M12.1: the abliterated AD-IQ4_XS file (Q4_1 engram table, Q8_0 PLE projections, Q5_K layers beside IQ4_XS ones)
std::string find_ad_model() {
    if (const char* e = std::getenv("MAAVO_AD_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path c = fs::path(home) / "ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf";
    std::error_code ec;
    return fs::exists(c, ec) ? c.string() : std::string();
}

void forward_vs_ref(const std::string& path) {
    gputest::pool_close();   // M7.5: this test opens engines of its own; the pooled engine of an earlier subtest must not hold the VRAM
    gputest::pool_release_store();   // the CPU reference model and this test's host-pinned engine need the host memory that a store of an earlier subtest holds
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    const std::vector<std::int32_t> toks = {760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 733, 220, 16, 24, 21, 24, 12313, 1118, 25286, 383, 279};
    const int T = static_cast<int>(toks.size());
    auto rm = cpu::ref::RefModel::open(*file, cpu::ref::RefOptions{}, err);
    CHECK(rm != nullptr);
    std::map<int, std::vector<float>> ref_l;   // l_last per layer [T][8192]
    cpu::ref::Hooks hooks;
    hooks.tensor = [&](const char* name, int il, int, int n, int width, const float* d) {
        if (std::string(name) == "l_last") ref_l[il].assign(d, d + std::size_t(n) * width);
    };
    rm->set_hooks(hooks);
    std::vector<std::int32_t> pos(T);
    for (int i = 0; i < T; ++i) pos[i] = i;
    std::vector<std::uint8_t> want(T, 1);
    std::vector<float> ref_logits;
    rm->eval(toks.data(), pos.data(), T, want.data(), &ref_logits);

    engine::EngineOptions eo;
    eo.prefill_chunk = 0;   // M6.2: batched prefill (default) is not under test here
    eo.max_ctx = 64;
    eo.verbose = false;
    auto eng = gputest::open_engine(*file, eo, err);
    if (!eng) { std::printf("SKIPPED: engine unavailable: %s\n", err.c_str()); return; }
    const auto& cfg = eng->config();
    std::map<int, double> d2, r2;
    int cur = 0;
    eng->set_debug_hook([&](const char* name, int il, const float* d, int n) {
        if (std::string(name) != "l_last") return;
        const float* r = ref_l[il].data() + std::size_t(cur) * n;
        for (int i = 0; i < n; ++i) { const double df = d[i] - r[i]; d2[il] += df * df; r2[il] += double(r[i]) * r[i]; }
    });
    std::vector<float> lg(cfg.n_vocab);
    int same = 0;
    double worst_logit = 0;
    for (int t = 0; t < T; ++t) {
        cur = t;
        eng->eval(toks[t], t, lg.data(), nullptr);
        const float* rl = ref_logits.data() + std::size_t(t) * cfg.n_vocab;
        double dd = 0, rr = 0;
        int ia = 0, ib = 0;
        for (std::uint32_t k = 0; k < cfg.n_vocab; ++k) {
            const double df = lg[k] - rl[k];
            dd += df * df; rr += double(rl[k]) * rl[k];
            if (lg[k] > lg[ia]) ia = int(k);
            if (rl[k] > rl[ib]) ib = int(k);
        }
        CHECK(std::isfinite(dd));
        worst_logit = std::max(worst_logit, std::sqrt(dd / rr));
        same += ia == ib;
    }
    double worst_layer = 0;
    for (int il = 0; il < int(cfg.n_layer); ++il) worst_layer = std::max(worst_layer, std::sqrt(d2[il] / r2[il]));
    std::printf("       worst layer rel-rms %.4f, worst logits rel-rms %.4f, argmax equal %d/%d, %llu launches per token\n", worst_layer, worst_logit, same, T,
                static_cast<unsigned long long>(eng->stats().launches_last_eval));
    CHECK(worst_layer < 0.12);   // two-term activations (M2.4); single-term gave 0.177
    CHECK(worst_logit < 0.25);   // single-term gave 0.243
    CHECK(same >= T - 3);
}
} // namespace

MAAVO_TEST(forward_vs_ref_iq4xs) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing\n"); return; }
    forward_vs_ref(path);
}
MAAVO_TEST(variant_forward_vs_ref_ad) {   // the per-operation path; the window kernels are checked with maavo-run (docs/reports/task_m12.1_report.md)
    const std::string path = find_ad_model();
    if (path.empty()) { std::printf("SKIPPED: AD-IQ4_XS model missing\n"); return; }
    forward_vs_ref(path);
}
