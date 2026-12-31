// GPU MoE decode kernel tests (M3.1): real experts of the UD-IQ4_XS file against an F64 CPU reference.
#include <cstdio>
#include <filesystem>
#include <random>
#include <set>

#include "core/gguf/gguf.h"
#include "gemv_test_util.h"
#include "gpu/device.h"
#include "models/qwen4/engine/moe.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo::gpu;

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

void run_moe(const maavo::gguf::GgufFile& g, int layer, MoeKind kind, WType tgu, WType td, int ntok, bool overlap,
             unsigned seed) {
    const std::string pre = "blk." + std::to_string(layer) + ".ffn_";
    const auto* tg = g.find_tensor(pre + "gate_exps.weight");
    const auto* tu = g.find_tensor(pre + "up_exps.weight");
    const auto* td_ = g.find_tensor(pre + "down_exps.weight");
    CHECK(tg && tu && td_);
    const std::size_t gb = 512 * (std::size_t(2048) / wtype_info(tgu).block_elems) * wtype_info(tgu).block_bytes;
    const std::size_t db = 2048 * (std::size_t(512) / wtype_info(td).block_elems) * wtype_info(td).block_bytes;

    std::mt19937 rng(seed);
    std::vector<int> ids(ntok * 8);
    std::vector<float> wts(ntok * 8);
    std::set<int> used;
    const int pool = overlap ? 11 : 256;   // overlap: all tokens draw from 11 experts so that windows share experts
    for (int n = 0; n < ntok; ++n) {
        std::set<int> sel;
        while ((int)sel.size() < 8) sel.insert((int)(rng() % pool) * (overlap ? 17 : 1) % 256);
        int k = 0;
        std::vector<int> v(sel.begin(), sel.end());
        std::shuffle(v.begin(), v.end(), rng);
        float sum = 0;
        for (int e : v) { ids[n * 8 + k] = e; wts[n * 8 + k] = 0.05f + (rng() % 1000) / 4000.f; sum += wts[n * 8 + k]; used.insert(e); ++k; }
        for (int j = 0; j < 8; ++j) wts[n * 8 + j] /= sum;
    }
    // device pool: only the used experts are uploaded
    std::vector<ExpertPtrsHost> table(256, ExpertPtrsHost{nullptr, nullptr, nullptr});
    std::vector<DeviceBuffer> bufs;
    for (int e : used) {
        bufs.emplace_back(gb * 2 + db);
        bufs.back().upload(tg->data + e * gb, gb, 0);
        bufs.back().upload(tu->data + e * gb, gb, gb);
        bufs.back().upload(td_->data + e * db, db, 2 * gb);
        char* b = static_cast<char*>(bufs.back().data());
        table[e] = ExpertPtrsHost{b, b + gb, b + 2 * gb};
    }
    DeviceBuffer dtab(256 * sizeof(ExpertPtrsHost)), dids(ids.size() * 4), dw(wts.size() * 4);
    dtab.upload(table.data(), 256 * sizeof(ExpertPtrsHost));
    dids.upload(ids.data(), ids.size() * 4);
    dw.upload(wts.data(), wts.size() * 4);

    const std::vector<float> x = gt::random_x(ntok, 2048, seed + 1);
    DeviceBuffer dx(x.size() * 4), dxq(xq_bytes(ntok, 2048)), dxm(xmeta_bytes(ntok, 2048)), dout(std::size_t(ntok) * 2048 * 4),
        dh(MoeKernels::h_bytes(ntok)), dpart(MoeKernels::part_bytes(ntok));
    dx.upload(x.data(), x.size() * 4);
    GemvKernels K;
    MoeKernels M;
    K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), 2048, ntok);

    // F64 reference
    std::vector<double> ref(std::size_t(ntok) * 2048, 0.0);
    for (int n = 0; n < ntok; ++n)
        for (int k = 0; k < 8; ++k) {
            const int e = ids[n * 8 + k];
            const auto wg = gt::dequant_rows(tgu, tg->data + e * gb, 2048, 0, 512);
            const auto wu = gt::dequant_rows(tgu, tu->data + e * gb, 2048, 0, 512);
            const auto wd = gt::dequant_rows(td, td_->data + e * db, 512, 0, 2048);
            std::vector<double> h(512);
            for (int r = 0; r < 512; ++r) {
                double a = 0, b = 0;
                for (int c = 0; c < 2048; ++c) { a += double(wg[std::size_t(r) * 2048 + c]) * x[std::size_t(n) * 2048 + c]; b += double(wu[std::size_t(r) * 2048 + c]) * x[std::size_t(n) * 2048 + c]; }
                h[r] = a / (1.0 + std::exp(-a)) * b;
            }
            for (int r = 0; r < 2048; ++r) {
                double s = 0;
                for (int c = 0; c < 512; ++c) s += double(wd[std::size_t(r) * 512 + c]) * h[c];
                ref[std::size_t(n) * 2048 + r] += double(wts[n * 8 + k]) * s;
            }
        }
    for (int rg : {1, 2})
        for (int rd : {1, 2}) {
            dout.zero();
            M.run(kind, reinterpret_cast<const ExpertPtrsHost*>(dtab.data()), dids.as<int>(), dw.as<float>(), dxq.data(), dxm.data(),
                  dh.as<float>(), dpart.as<float>(), dout.as<float>(), ntok, nullptr, rg, rd);
            MAAVO_HIP(hipDeviceSynchronize());
            std::vector<float> y(ref.size());
            dout.download(y.data(), y.size() * 4);
            const gt::ErrStats e = gt::compare(y, ref);
            std::printf("       moe %s blk.%d N=%d %s distinct experts=%zu cfg gu_r%d down_r%d: rel_l2 %.2e (max/rms %.2e)\n",
                        (std::string(wtype_info(tgu).name) + "+" + wtype_info(td).name).c_str(), layer, ntok, overlap ? "overlapping" : "random", used.size(), rg, rd,
                        e.rel_l2, e.max_over_rms);
            CHECK(e.rel_l2 < 5e-4);   // two-term activations (M2.4); single-term was 1e-2
        }
}

} // namespace

MAAVO_TEST(moe_real_experts) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("       SKIPPED: UD-IQ4_XS GGUF not found\n"); return; }
    std::string err;
    auto g = maavo::gguf::GgufFile::open(path, err);
    CHECK(g != nullptr);
    for (int n : {1, 2, 3, 4, 8}) {
        run_moe(*g, 0, MoeKind::IQ4XS_Q4K, WType::IQ4_XS, WType::Q4_K, n, false, 10u + n);
        run_moe(*g, 17, MoeKind::IQ4XS_Q4K, WType::IQ4_XS, WType::Q4_K, n, n > 1, 50u + n);
    }
    run_moe(*g, 40, MoeKind::Q5K_Q5K, WType::Q5_K, WType::Q5_K, 1, false, 5u);
    run_moe(*g, 40, MoeKind::Q5K_Q5K, WType::Q5_K, WType::Q5_K, 4, true, 6u);
}

// UD-IQ2_XXS trunk: three expert type combinations over the layer range (M2.2)
MAAVO_TEST(moe_real_experts_iq2_xxs) {
    const char* home = std::getenv("HOME");
    const fs::path p = fs::path(home ? home : "") / "ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    std::error_code ec;
    if (!fs::exists(p, ec)) { std::printf("       SKIPPED: UD-IQ2_XXS GGUF not found at %s\n", p.string().c_str()); return; }
    std::string err;
    auto g = maavo::gguf::GgufFile::open(p.string(), err);
    CHECK(g != nullptr);
    for (int n : {1, 4}) {
        run_moe(*g, 0, MoeKind::IQ2XXS_IQ2XS, WType::IQ2_XXS, WType::IQ2_XS, n, n > 1, 100u + n);
        run_moe(*g, 23, MoeKind::IQ2XXS_IQ2XS, WType::IQ2_XXS, WType::IQ2_XS, n, false, 110u + n);
        run_moe(*g, 24, MoeKind::IQ2XS_IQ2S, WType::IQ2_XS, WType::IQ2_S, n, n > 1, 120u + n);
        run_moe(*g, 31, MoeKind::IQ2XS_IQ2S, WType::IQ2_XS, WType::IQ2_S, n, false, 130u + n);
        run_moe(*g, 32, MoeKind::IQ2S_IQ3XXS, WType::IQ2_S, WType::IQ3_XXS, n, n > 1, 140u + n);
        run_moe(*g, 39, MoeKind::IQ2S_IQ3XXS, WType::IQ2_S, WType::IQ3_XXS, n, false, 150u + n);
    }
}

// UD-IQ3_XXS trunk (M4.1): the two new expert type combinations (layers 0..23 and 32..39); layers 24..31 are IQ4XS_Q4K
MAAVO_TEST(moe_real_experts_iq3_xxs) {
    const char* home = std::getenv("HOME");
    const fs::path p = fs::path(home ? home : "") / "ai/models/gguf/unsloth-qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    std::error_code ec;
    if (!fs::exists(p, ec)) { std::printf("       SKIPPED: UD-IQ3_XXS GGUF not found at %s\n", p.string().c_str()); return; }
    std::string err;
    auto g = maavo::gguf::GgufFile::open(p.string(), err);
    CHECK(g != nullptr);
    for (int n : {1, 4}) {
        run_moe(*g, 0, MoeKind::IQ3XXS_IQ3S, WType::IQ3_XXS, WType::IQ3_S, n, n > 1, 200u + n);
        run_moe(*g, 23, MoeKind::IQ3XXS_IQ3S, WType::IQ3_XXS, WType::IQ3_S, n, false, 210u + n);
        run_moe(*g, 24, MoeKind::IQ4XS_Q4K, WType::IQ4_XS, WType::Q4_K, n, n > 1, 220u + n);
        run_moe(*g, 32, MoeKind::IQ3S_IQ4XS, WType::IQ3_S, WType::IQ4_XS, n, n > 1, 230u + n);
        run_moe(*g, 39, MoeKind::IQ3S_IQ4XS, WType::IQ3_S, WType::IQ4_XS, n, false, 240u + n);
    }
}
