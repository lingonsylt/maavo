// What the kernels need to know about a model file, from its ggml type ids (src/models/qwen4/engine/file_variant.h). No GPU.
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
    CHECK_EQ(mtp_expert_kind_of(quant::GGML_Q5_K, quant::GGML_Q5_K, quant::GGML_Q5_K, 40), 1);
    CHECK_EQ(mtp_expert_kind_of(quant::GGML_Q4_K, quant::GGML_Q4_K, quant::GGML_Q4_K, 40), 7);
    CHECK_EQ(mtp_expert_kind_of(quant::GGML_Q8_0, quant::GGML_Q8_0, quant::GGML_Q8_0, 40), 8);
    CHECK(has(error_of([] { mtp_expert_kind_of(quant::GGML_Q8_0, quant::GGML_Q8_0, quant::GGML_Q5_K, 40); }), "block 40 (gate Q8_0, up Q8_0, down Q5_K)"));
    CHECK(has(error_of([] { mtp_expert_kind_of(quant::GGML_Q6_K, quant::GGML_Q6_K, quant::GGML_Q6_K, 40); }), "unsupported"));
}
