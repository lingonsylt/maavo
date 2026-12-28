// M12.1: the engram_var kernels (Q4_1 table rows, F16 copy for quantized PLE projections) against the CPU dequantizer, bit for bit,
// and the batched prefill of the abliterated file with a completely filled chunk.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/quant/dequant.h"
#include "core/quant/types.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_pool.h"
#include "gpu/device.h"
#include "gpu/ops.h"
#include "gpu/prefill_launch.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::gpu;

namespace {
constexpr int E = 2048;
// T tokens x 16 table rows of 4 blocks; the half scale fields (d, and m for Q4_1) are finite values of mixed magnitude and sign
std::vector<std::uint8_t> random_rows(int T, int block_bytes, int n_half, unsigned seed) {
    std::mt19937 g(seed);
    std::vector<std::uint8_t> raw(std::size_t(T) * 16 * 4 * block_bytes);
    for (auto& b : raw) b = static_cast<std::uint8_t>(g());
    for (std::size_t o = 0; o < raw.size(); o += block_bytes)
        for (int k = 0; k < n_half; ++k) {
            const float v = (g() & 1 ? -1.f : 1.f) * 0.0007f * static_cast<float>(1 + g() % 400);
            const std::uint16_t h = quant::float_to_half(v);
            std::memcpy(&raw[o + 2 * k], &h, 2);
        }
    return raw;
}
template <class T>
std::vector<T> down(const DeviceBuffer& b, std::size_t n) {
    std::vector<T> v(n);
    MAAVO_HIP(hipDeviceSynchronize());
    MAAVO_HIP(hipMemcpy(v.data(), b.data(), n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}
} // namespace

MAAVO_TEST(variant_engram_kernels_vs_cpu) {
    const int T = 5;
    PfLauncher ev("engram_var");
    OpsLauncher ops("engram_var");
    for (std::uint32_t type : {quant::GGML_Q4_1, quant::GGML_IQ4_NL}) {
        const bool q41 = type == quant::GGML_Q4_1;
        const int bb = q41 ? 20 : 18, rb = 4 * bb;
        const auto raw = random_rows(T, bb, q41 ? 2 : 1, 121 + type);
        std::vector<float> want(std::size_t(T) * E);
        quant::dequantize(type, raw.data(), want.data(), want.size());
        DeviceBuffer drows(raw.size()), dE(want.size() * 4), d16(want.size() * 2);
        drows.upload(raw.data(), raw.size());
        const std::uint8_t* rows = drows.as<std::uint8_t>();
        for (int half = q41 ? 0 : 1; half < 2; ++half) {
            if (q41) ev.launch("pf_engram_deq_q4_1", dim3(T * 8), 256, nullptr, rows, rb, dE.as<float>(), d16.as<std::uint16_t>(), half);
            else ev.launch("pf_engram_deq_f16", dim3(T * 8), 256, nullptr, rows, rb, dE.as<float>(), d16.as<std::uint16_t>());
            const auto got = down<float>(dE, want.size());
            const auto g16 = down<std::uint16_t>(d16, want.size());
            CHECK(std::memcmp(got.data(), want.data(), want.size() * 4) == 0);
            for (std::size_t i = 0; i < want.size(); ++i) CHECK_EQ(g16[i], half ? quant::float_to_half(want[i]) : quant::float_to_bf16(want[i]));
        }
        if (q41) {   // the one-token op, for every token
            for (int t = 0; t < T; ++t) {
                ops.launch("engram_dequant_q4_1", 8, 256, nullptr, rows + std::size_t(t) * 16 * rb, dE.as<float>(), rb);
                const auto got = down<float>(dE, E);
                CHECK(std::memcmp(got.data(), &want[std::size_t(t) * E], E * 4) == 0);
            }
        }
    }
}

// Batched prefill of the AD-IQ4_XS file, one completely filled chunk (the scratch of the engram rows was once sized for 72-byte rows: only the last tenth of a chunk
// was wrong, so a short prompt never showed it): finite logits, the three staging paths (route-aware, one layer ahead, zero-copy) bit-identical although
// the expert record size differs between layers, and agreement with the token-by-token window decode.
MAAVO_TEST(variant_prefill_full_chunk_ad) {
    std::string path;
    if (const char* e = std::getenv("MAAVO_AD_MODEL")) path = e;
    else if (const char* h = std::getenv("HOME")) path = std::string(h) + "/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf";
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) { std::printf("SKIPPED: AD-IQ4_XS model missing\n"); return; }
    gputest::pool_close();
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    constexpr int T = 2048, S = 256;   // one chunk of T tokens; the last S positions are scored (a T of 512 hides the overflow in the route log behind the rows)
    std::ifstream in("bench/corpus/parity_all.txt", std::ios::binary);   // (the GPU tests run from the repository root)
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    CHECK(tk != nullptr && !text.empty());
    std::vector<std::int32_t> ids = tk->encode(text, false, false);
    CHECK(ids.size() >= std::size_t(T));
    ids.resize(T);
    std::vector<float> first, teacher;
    std::size_t V = 0;
    for (int arm = 0; arm < 3; ++arm) {   // 0: route-aware staging, 1: staging one layer ahead, 2: zero-copy
        setenv("MAAVO_PF_RSTAGE", arm == 1 ? "0" : "1", 1);
        engine::EngineOptions eo;
        eo.max_ctx = 4096;
        eo.verbose = false;
        eo.exec = engine::ExecMode::Window;
        eo.persistent_coop = true;
        eo.experts = engine::ExpertMode::Cache;
        eo.cache_slots = 64;
        eo.prefill_chunk = T;
        eo.prefill_stage_min = arm == 2 ? 100000 : 1;
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) std::printf("failed: %s\n", err.c_str());
        CHECK(e != nullptr);
        V = e->config().n_vocab;
        std::vector<float> got(std::size_t(S) * V);
        engine::Engine::PrefillLogits w;
        w.lo = T - S;
        w.hi = T;
        w.fn = [&](int pos, const float* l) { std::memcpy(&got[std::size_t(pos - (T - S)) * V], l, V * 4); };
        CHECK(e->prefill(ids.data(), T, nullptr, &w) == T);   // reads MAAVO_PF_RSTAGE
        unsetenv("MAAVO_PF_RSTAGE");
        std::size_t bad = 0;
        for (float v : got) bad += !std::isfinite(v);
        std::printf("  arm %d: %llu staged, %llu zero-copy expert records, %zu non-finite logits of %zu\n", arm, (unsigned long long)e->prefill_info().staged_experts,
                    (unsigned long long)e->prefill_info().zero_copy_experts, bad, got.size());
        CHECK(bad == 0);
        CHECK((e->prefill_info().staged_experts > 0) == (arm != 2));
        if (arm == 0) {
            first = std::move(got);
            e->reset();
            teacher.resize(first.size());
            for (int i = 0; i < T; ++i) e->eval(ids[i], i, i >= T - S ? &teacher[std::size_t(i - (T - S)) * V] : nullptr);
        } else {
            std::size_t d = 0;
            for (std::size_t i = 0; i < got.size(); ++i) d += std::memcmp(&got[i], &first[i], 4) != 0;
            std::printf("  arm %d vs arm 0: %zu logits differ\n", arm, d);
            CHECK(d == 0);
        }
    }
    // The two paths round differently (int8 activations / F16), so they are compared as the project compares an engine path with the reference: mean KLD and top-1, with the
    // limits of the KL gate (docs/RUNBOOK_tests.md; measured there against the CPU reference).
    double kld = 0;
    int same = 0;
    std::vector<double> lp(V), lq(V);
    for (int i = 0; i < S; ++i) {
        const float *x = &first[std::size_t(i) * V], *y = &teacher[std::size_t(i) * V];
        auto log_softmax = [&](const float* l, std::vector<double>& o) {
            const double m = *std::max_element(l, l + V);
            double z = 0;
            for (std::size_t v = 0; v < V; ++v) z += std::exp(l[v] - m);
            for (std::size_t v = 0; v < V; ++v) o[v] = l[v] - m - std::log(z);
        };
        log_softmax(y, lp);
        log_softmax(x, lq);
        for (std::size_t v = 0; v < V; ++v) kld += std::exp(lp[v]) * (lp[v] - lq[v]);
        same += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y;
    }
    kld /= S;
    std::printf("  batched prefill vs token by token: mean KLD %.6f, top-1 %d/%d\n", kld, same, S);
    CHECK(kld <= 0.021615);
    CHECK(same >= 0.9659 * S);
}
