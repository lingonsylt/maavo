// M12.1: which kernels and code objects a model file gets, from its ggml type ids (src/models/qwen4/engine/file_variant.h). No GPU.
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/quant/dequant.h"
#include "models/qwen4/engine/file_variant.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::engine;

namespace {
std::string error_of(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error& e) { return e.what(); }
    return "";
}
bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }
} // namespace

MAAVO_TEST(variant_engram_rows) {
    CHECK_EQ(engram_row_bytes_of(quant::GGML_IQ4_NL, 128), std::size_t(72));   // UD-IQ4_XS
    CHECK_EQ(engram_row_bytes_of(quant::GGML_Q4_1, 128), std::size_t(80));     // AD-IQ4_XS
    for (std::uint32_t t : {quant::GGML_IQ4_NL, quant::GGML_Q4_1}) {           // the same numbers as the type table, and a CPU dequantizer exists
        std::uint64_t rb = 0;
        std::string err;
        CHECK(quant::row_bytes(t, 128, rb, err));
        CHECK_EQ(static_cast<std::size_t>(rb), engram_row_bytes_of(t, 128));
        CHECK(quant::dequant_fn(t) != nullptr);
    }
    CHECK(has(error_of([] { engram_row_bytes_of(quant::GGML_Q4_0, 128); }), "unsupported: per_layer_token_embd type Q4_0"));
    CHECK(has(error_of([] { engram_row_bytes_of(quant::GGML_Q8_0, 128); }), "unsupported"));
    CHECK(has(error_of([] { engram_row_bytes_of(9999, 128); }), "UNKNOWN(9999)"));
    CHECK(has(error_of([] { engram_row_bytes_of(quant::GGML_Q4_1, 256); }), "rows of 256 elements"));
}

MAAVO_TEST(variant_ple_projection_types) {
    CHECK(!ple_is_quantized(quant::GGML_BF16, quant::GGML_BF16));   // UD-IQ4_XS
    CHECK(ple_is_quantized(quant::GGML_Q8_0, quant::GGML_Q8_0));    // AD-IQ4_XS
    CHECK(ple_is_quantized(quant::GGML_Q6_K, quant::GGML_Q8_0));    // both quantized, different types
    CHECK(has(error_of([] { ple_is_quantized(quant::GGML_BF16, quant::GGML_Q8_0); }), "both must be BF16 or both quantized"));
    CHECK(has(error_of([] { ple_is_quantized(quant::GGML_F32, quant::GGML_F32); }), "ple_key type F32"));
    CHECK(has(error_of([] { ple_is_quantized(quant::GGML_Q8_0, quant::GGML_Q4_1); }), "ple_value type Q4_1"));
}

MAAVO_TEST(variant_mtp_expert_kinds) {
    const MtpKind q5 = mtp_kind_of(quant::GGML_Q5_K, quant::GGML_Q5_K, quant::GGML_Q5_K, 40);
    CHECK_EQ(q5.moe_kind, 1);
    CHECK_EQ(std::string(q5.object), std::string("decode_mtp"));
    const MtpKind q4 = mtp_kind_of(quant::GGML_Q4_K, quant::GGML_Q4_K, quant::GGML_Q4_K, 40);
    CHECK_EQ(q4.moe_kind, 5);
    CHECK_EQ(std::string(q4.object), std::string("decode_mtp"));
    const MtpKind q8 = mtp_kind_of(quant::GGML_Q8_0, quant::GGML_Q8_0, quant::GGML_Q8_0, 40);
    CHECK_EQ(q8.moe_kind, 8);
    CHECK_EQ(std::string(q8.object), std::string("decode_mtp_q8"));
    CHECK(has(error_of([] { mtp_kind_of(quant::GGML_Q8_0, quant::GGML_Q8_0, quant::GGML_Q5_K, 40); }), "block 40 (gate Q8_0, up Q8_0, down Q5_K)"));
    CHECK(has(error_of([] { mtp_kind_of(quant::GGML_Q6_K, quant::GGML_Q6_K, quant::GGML_Q6_K, 40); }), "unsupported"));
}

MAAVO_TEST(variant_window_code_objects) {
    auto same = [](const WindowObjects& o, const char* base, const char* spec, const char* ms) {
        auto eq = [](const char* a, const char* b) { return (!a && !b) || (a && b && std::string(a) == b); };
        return eq(o.base, base) && eq(o.spec, spec) && eq(o.ms, ms);
    };
    const std::vector<int> ud(40, 0);                     // UD-IQ4_XS: every trunk layer IQ4_XS / IQ4_XS / Q4_K
    std::vector<int> ad(40, 0);                           // AD-IQ4_XS: layers 0-2 and 33-39 Q5_K
    for (int il : {0, 1, 2, 33, 34, 35, 36, 37, 38, 39}) ad[il] = 1;
    CHECK(same(window_objects_of(ud, false), "decode_window", "decode_window_spec", "decode_window_ms"));   // unchanged for the files that ran before
    CHECK(same(window_objects_of({2, 3, 4}, false), "decode_window", "decode_window_spec", "decode_window_ms"));
    CHECK(same(window_objects_of({5, 0, 6}, false), "decode_window_iq3", nullptr, nullptr));
    CHECK(same(window_objects_of(ad, false), "decode_window", "decode_window_spec", "decode_window_ms"));
    CHECK(same(window_objects_of(ad, true), "decode_window_var", "decode_window_spec_var", "decode_window_ms_var"));
    CHECK(shell_object_of("decode_window_spec") && std::string(shell_object_of("decode_window_spec")) == "decode_window_spec_shell");
    CHECK(shell_object_of("decode_window_spec_var") == nullptr);   // no shell build: the engine keeps the object and says so
    CHECK(shell_object_of(nullptr) == nullptr);
    CHECK(has(error_of([] { window_objects_of({5, 1}, false); }), "combines the expert kinds"));
    CHECK(has(error_of([] { window_objects_of({0, 2}, true); }), "holds only"));
    CHECK(has(error_of([] { window_objects_of({5, 0}, true); }), "holds only"));
    CHECK(has(error_of([] { window_objects_of({7}, false); }), "expert kind 7"));
}

MAAVO_TEST(variant_hc_fused_objects) {   // all window objects change together or none does
    const std::vector<int> ud(40, 0);
    const WindowObjects plain = window_objects_of(ud, false);
    auto all = [](const char*) { return true; };
    const HcFusedObjects f = hc_fused_objects_of(plain, true, true, all);
    auto is = [](const char* a, const char* b) { return a && std::string(a) == b; };
    CHECK(is(f.base, "decode_window_hcf"));
    CHECK(is(f.spec, "decode_window_spec_shell_hcf"));
    CHECK(is(f.ms, "decode_window_ms_shell_hcf"));
    CHECK(is(f.img_base, "decode_window_img_hcf"));
    CHECK(is(f.img_spec, "decode_window_spec_shell_img_hcf"));
    CHECK(f.why.empty());
    auto refused = [](const HcFusedObjects& o, const char* w) { return !o.base && !o.spec && !o.ms && !o.img_base && !o.img_spec && has(o.why, w); };
    CHECK(refused(hc_fused_objects_of(plain, false, true, all), "MAAVO_SHELL_KERNELS=1"));
    CHECK(refused(hc_fused_objects_of(plain, true, false, all), "not Q8_0"));
    CHECK(refused(hc_fused_objects_of(window_objects_of(ud, true), true, true, all), "decode_window_var"));             // abliterated file
    CHECK(refused(hc_fused_objects_of(window_objects_of({5, 0, 6}, false), true, true, all), "decode_window_iq3"));   // UD-IQ3_XXS
    for (const char* gone : {f.base, f.spec, f.ms, f.img_base, f.img_spec}) {
        const std::string g = gone;
        CHECK(refused(hc_fused_objects_of(plain, true, true, [&](const char* n) { return g != n; }), gone));
    }
}
