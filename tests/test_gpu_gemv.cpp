// GPU decode GEMV tests (M3.1). Every kernel is compared with an F64 reference built from the CPU
// dequantizer (src/core/quant, read-only) on random blocks and on real UD-IQ4_XS tensors.
// The error of llama.cpp's CPU path (activation quantization to Q8_K / Q8_0) is emulated beside it as a yardstick.
#include <cstdio>
#include <filesystem>
#include <memory>

#include "core/gguf/gguf.h"
#include "gemv_test_util.h"
#include "gpu/device.h"
#include "gpu/gemv.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo::gpu;
using gt::ErrStats;

namespace {

GemvKernels& kernels() {
    static GemvKernels k;
    return k;
}

struct Case {
    WType t;
    int rows, cols;
};

std::string tname(WType t) { return wtype_info(t).name; }

// Runs all instantiated configs for (weights, x) and checks them against the references.
// Prints one summary line. Returns the worst kernel rel_l2.
double check_case(const char* label, WType t, const std::uint8_t* w, int rows, int cols, int ntok, unsigned seed,
                  bool all_configs) {
    GemvKernels& K = kernels();
    const auto& ti = wtype_info(t);
    const std::size_t row_bytes = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    const std::vector<float> x = gt::random_x(ntok, cols, seed);
    const std::vector<float> wf = gt::dequant_rows(t, w, cols, 0, rows);
    const std::vector<double> ref = gt::ref_gemv(wf, rows, cols, x, ntok);
    const bool q8k = t != WType::Q8_0;
    const std::vector<float> xl = gt::llama_quantized_x(x, q8k);
    const std::vector<double> refl = gt::ref_gemv(wf, rows, cols, xl, ntok);
    std::vector<float> reflf(refl.begin(), refl.end());
    const ErrStats llama_err = gt::compare(reflf, ref);

    DeviceBuffer dw(row_bytes * rows), dx(x.size() * 4), dxq(xq_bytes(ntok, cols)), dxm(xmeta_bytes(ntok, cols)),
        dy(std::size_t(ntok) * rows * 4);
    dw.upload(w, row_bytes * rows);
    dx.upload(x.data(), x.size() * 4);
    K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), cols, ntok);
    MAAVO_HIP(hipDeviceSynchronize());

    const int ll = GemvKernels::lrow_log2(t, cols);
    double worst = 0, worst_mx = 0;
    int ncfg = 0;
    std::string worst_cfg;
    for (int rpw : {1, 2, 4})
        for (int ks : {1, 2, 4}) {
            if (!all_configs && !(rpw == 2 && ks == 1) && !(rpw == 1 && ks == 2)) continue;
            if (ks > 1 && ll < 4) continue;
            GemvConfig c{rpw, ks};
            if (!K.has_config(t, ntok, c)) continue;
            dy.zero();
            K.gemv(t, dw.data(), rows, cols, dxq.data(), dxm.data(), dy.as<float>(), ntok, nullptr, &c);
            MAAVO_HIP(hipDeviceSynchronize());
            std::vector<float> y(std::size_t(ntok) * rows);
            dy.download(y.data(), y.size() * 4);
            const ErrStats e = gt::compare(y, ref);
            ++ncfg;
            if (e.rel_l2 > worst) { worst = e.rel_l2; worst_cfg = "r" + std::to_string(rpw) + "k" + std::to_string(ks); }
            worst_mx = std::max(worst_mx, e.max_over_rms);
            // two-term activations: the error is at the level of F32 accumulation (a few 1e-5), far below
            // the llama.cpp-style single-term yardstick
            if (!(e.rel_l2 <= 0.1 * llama_err.rel_l2 + 1e-6) || !(e.rel_l2 < 1e-3) || std::isnan(e.rel_l2)) {
                std::printf("       FAIL %s %s %dx%d N=%d cfg r%d k%d: rel_l2 %.3e (llama-style %.3e)\n", label,
                            tname(t).c_str(), rows, cols, ntok, rpw, ks, e.rel_l2, llama_err.rel_l2);
                throw mft::CheckFailure("GEMV error above tolerance");
            }
        }
    CHECK(ncfg > 0);
    std::printf("       %-9s %-8s %6dx%-5d N=%d  kernel rel_l2 %.2e (max/rms %.2e, worst %s, %d cfgs) | llama.cpp-style Q8%s activations %.2e\n",
                label, tname(t).c_str(), rows, cols, ntok, worst, worst_mx, worst_cfg.c_str(), ncfg, q8k ? "_K" : "_0",
                llama_err.rel_l2);
    return worst;
}

void synthetic(WType t, const std::vector<Case>& shapes) {
    for (const Case& cs : shapes)
        for (int n : {1, 2, 3, 4, 5, 8}) {
            const auto w = gt::random_weights(cs.t, cs.rows, cs.cols, 1234u + cs.rows + cs.cols);
            check_case("random", cs.t, w.data(), cs.rows, cs.cols, n, 99u + n, n == 1 || n == 4);
        }
    (void)t;
}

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

// real tensor: all of its rows (or the first max_rows), checked at N = 1 and 4
void real_tensor(const maavo::gguf::GgufFile& g, const char* name, WType t, int max_rows, std::uint64_t expert = 0) {
    const maavo::gguf::TensorInfo* ti = g.find_tensor(name);
    CHECK(ti != nullptr);
    CHECK(ti->type_id == wtype_info(t).ggml_id);
    const int cols = (int)ti->ne[0];
    const int rows_all = (int)ti->ne[1];
    const int rows = std::min(rows_all, max_rows);
    const std::size_t row_bytes = std::size_t(cols / wtype_info(t).block_elems) * wtype_info(t).block_bytes;
    const std::uint8_t* base = ti->data + expert * std::size_t(rows_all) * row_bytes;
    // copy to an aligned-by-new buffer so that the row data starts exactly as in the file (offset 0 of a row)
    for (int n : {1, 4}) check_case(name, t, base, rows, cols, n, 777u + n, n == 1);
}

} // namespace

MAAVO_TEST(gemv_quantize_x) {
    // Two-term format: every int8, scale and sum of both terms must equal the CPU emulation exactly.
    GemvKernels& K = kernels();
    for (int ntok : {1, 3, 8}) {
        const int cols = 2048;
        std::vector<float> x = gt::random_x(ntok, cols, 5 + ntok);
        x[7] = 0.f;
        for (int i = 64; i < 96; ++i) x[i] = 0.f;   // an all-zero block
        for (int i = 96; i < 128; ++i) x[i] = 1.5f; // residual all zero (exactly representable block)
        gt::XTerms ref;
        gt::two_term_x(x, ntok, cols, 2, &ref);
        DeviceBuffer dx(x.size() * 4), dxq(xq_bytes(ntok, cols)), dxm(xmeta_bytes(ntok, cols));
        dx.upload(x.data(), x.size() * 4);
        K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), cols, ntok);
        MAAVO_HIP(hipDeviceSynchronize());
        const int nblk = cols / 32;
        std::vector<std::int8_t> q(xq_bytes(ntok, cols));
        std::vector<XMetaHost> m(xmeta_bytes(ntok, cols) / 8);
        dxq.download(q.data(), q.size());
        dxm.download(m.data(), m.size() * 8);
        int diff = 0;
        for (int n = 0; n < ntok; ++n)
            for (int t = 0; t < 2; ++t)
                for (int b = 0; b < nblk; ++b) {
                    const std::size_t rb = std::size_t(n) * nblk + b;
                    const XMetaHost& g = m[std::size_t(2 * n + t) * nblk + b];
                    if (g.d != ref.d[t][rb]) std::printf("       n=%d t=%d b=%d gpu d %.9g cpu %.9g\n", n, t, b, g.d, ref.d[t][rb]);
                    CHECK(g.d == ref.d[t][rb]);
                    CHECK(g.s0 == ref.s0[t][rb] && g.s1 == ref.s1[t][rb]);
                    for (int i = 0; i < 32; ++i)
                        if (q[std::size_t(2 * n + t) * cols + b * 32 + i] != ref.q[t][rb * 32 + i]) ++diff;
                }
        CHECK(diff == 0);
        std::printf("       quantize_x N=%d: both terms identical to the CPU two-term emulation (%d differing int8)\n", ntok, diff);
    }
}

MAAVO_TEST(gemv_single_term_flag) {
    // The runtime A/B switch: terms = 1 must reproduce the single-term (M3.1) numerics, i.e. be close to
    // llama.cpp-style quantization error and clearly worse than the two-term path.
    GemvKernels& K = kernels();
    const int rows = 512, cols = 2048;
    const WType t = WType::Q5_K;
    const auto w = gt::random_weights(t, rows, cols, 4242u);
    const std::vector<float> x = gt::random_x(1, cols, 11u);
    const std::vector<float> wf = gt::dequant_rows(t, w.data(), cols, 0, rows);
    const std::vector<double> ref = gt::ref_gemv(wf, rows, cols, x, 1);
    double err[3] = {0, 0, 0};
    for (int terms : {1, 2}) {
        K.set_act_terms(terms);
        DeviceBuffer dw(w.size()), dx(x.size() * 4), dxq(xq_bytes(1, cols)), dxm(xmeta_bytes(1, cols)), dy(rows * 4);
        dw.upload(w.data(), w.size());
        dx.upload(x.data(), x.size() * 4);
        K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), cols, 1);
        K.gemv(t, dw.data(), rows, cols, dxq.data(), dxm.data(), dy.as<float>(), 1);
        MAAVO_HIP(hipDeviceSynchronize());
        std::vector<float> y(rows);
        dy.download(y.data(), y.size() * 4);
        err[terms] = gt::compare(y, ref).rel_l2;
    }
    K.set_act_terms(2);
    std::printf("       act terms A/B Q5_K %dx%d: rel_l2 single-term %.2e, two-term %.2e\n", rows, cols, err[1], err[2]);
    CHECK(err[1] > 1e-3 && err[1] < 2e-2);
    CHECK(err[2] < err[1] / 20);
}

MAAVO_TEST(gemv_synthetic_q8_0) {
    synthetic(WType::Q8_0, {{WType::Q8_0, 512, 2048}, {WType::Q8_0, 2048, 4096}, {WType::Q8_0, 260, 8192},
                            {WType::Q8_0, 1001, 2048}, {WType::Q8_0, 512, 256}, {WType::Q8_0, 64, 2048}});
}
MAAVO_TEST(gemv_synthetic_q5_k) {
    synthetic(WType::Q5_K, {{WType::Q5_K, 1024, 2048}, {WType::Q5_K, 333, 2048}, {WType::Q5_K, 512, 512}});
}
MAAVO_TEST(gemv_synthetic_q6_k) {
    synthetic(WType::Q6_K, {{WType::Q6_K, 2048, 2048}, {WType::Q6_K, 4099, 256}, {WType::Q6_K, 333, 2048}});
}
MAAVO_TEST(gemv_synthetic_iq4_xs) {
    synthetic(WType::IQ4_XS, {{WType::IQ4_XS, 512, 2048}, {WType::IQ4_XS, 777, 2048}});
}
MAAVO_TEST(gemv_synthetic_q4_k) {
    synthetic(WType::Q4_K, {{WType::Q4_K, 2048, 512}, {WType::Q4_K, 777, 512}, {WType::Q4_K, 512, 2048}});
}
MAAVO_TEST(gemv_synthetic_iq3_xxs) {
    synthetic(WType::IQ3_XXS, {{WType::IQ3_XXS, 512, 2048}, {WType::IQ3_XXS, 777, 512}});
}
MAAVO_TEST(gemv_synthetic_iq3_s) {
    synthetic(WType::IQ3_S, {{WType::IQ3_S, 512, 2048}, {WType::IQ3_S, 777, 512}});
}
MAAVO_TEST(gemv_synthetic_iq2_xxs) {
    synthetic(WType::IQ2_XXS, {{WType::IQ2_XXS, 512, 2048}, {WType::IQ2_XXS, 777, 512}});
}
MAAVO_TEST(gemv_synthetic_iq2_xs) {
    synthetic(WType::IQ2_XS, {{WType::IQ2_XS, 512, 2048}, {WType::IQ2_XS, 777, 512}});
}
MAAVO_TEST(gemv_synthetic_iq2_s) {
    synthetic(WType::IQ2_S, {{WType::IQ2_S, 512, 2048}, {WType::IQ2_S, 777, 512}});
}

MAAVO_TEST(gemv_real_ud_iq4_xs) {
    const std::string path = find_model();
    if (path.empty()) {
        std::printf("       SKIPPED: UD-IQ4_XS GGUF not found under ~/.cache/huggingface/hub (real-weight GEMV checks not run)\n");
        return;
    }
    std::string err;
    auto g = maavo::gguf::GgufFile::open(path, err);
    CHECK(g != nullptr);
    real_tensor(*g, "blk.0.attn_qkv_gate.weight", WType::Q5_K, 12288);
    real_tensor(*g, "blk.0.ssm_out.weight", WType::Q8_0, 2048);
    real_tensor(*g, "blk.3.attn_q.weight", WType::Q8_0, 8192);
    real_tensor(*g, "blk.3.attn_k.weight", WType::Q8_0, 512);
    real_tensor(*g, "blk.0.ffn_gate_shexp.weight", WType::Q8_0, 512);
    real_tensor(*g, "blk.0.ffn_down_shexp.weight", WType::Q8_0, 2048);
    real_tensor(*g, "blk.0.hc_attn_down_inject.weight", WType::Q8_0, 260);
    real_tensor(*g, "blk.0.hc_attn_up.weight", WType::Q6_K, 8192);
    real_tensor(*g, "output.weight", WType::Q6_K, 16384);
    real_tensor(*g, "blk.0.ffn_gate_exps.weight", WType::IQ4_XS, 512, 7);
    real_tensor(*g, "blk.0.ffn_up_exps.weight", WType::IQ4_XS, 512, 200);
    real_tensor(*g, "blk.5.ffn_down_exps.weight", WType::Q4_K, 2048, 3);
}
