// CPU dequantization vs gguf-py (ref/llama.cpp/gguf-py quants.py) on random blocks.
// Fixtures: tests/fixtures/quant/<TYPE>.blocks / .f32, written by
// scripts/tools/gen_quant_fixtures.py (python3 -I). Comparison is bit-exact.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "core/quant/dequant.h"
#include "core/quant/types.h"
#include "test_framework.h"

using namespace maavo::quant;

namespace {

std::vector<std::uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open fixture " + path);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void check_type(const char* name) {
    const std::string base = std::string(MAAVO_FIXTURES_DIR) + "/quant/" + name;
    const std::vector<std::uint8_t> blocks = read_bin(base + ".blocks");
    const std::vector<std::uint8_t> want_raw = read_bin(base + ".f32");
    const TypeInfo* ti = type_info_by_name(name);
    CHECK(ti != nullptr);
    const std::size_t n_elems = want_raw.size() / 4;
    CHECK_EQ(n_elems % ti->block_elems, 0u);
    CHECK_EQ(blocks.size(), n_elems / ti->block_elems * ti->block_bytes);
    std::vector<float> got(n_elems), want(n_elems);
    std::memcpy(want.data(), want_raw.data(), want_raw.size());
    dequantize(ti->id, blocks.data(), got.data(), n_elems);
    for (std::size_t i = 0; i < n_elems; ++i) {
        std::uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) {
            throw mft::CheckFailure(std::string(name) + ": element " + std::to_string(i) + " got " +
                                    std::to_string(got[i]) + " want " + std::to_string(want[i]));
        }
    }
}

} // namespace

MAAVO_TEST(dequant_q8_0_matches_gguf_py) { check_type("Q8_0"); }
MAAVO_TEST(dequant_q4_k_matches_gguf_py) { check_type("Q4_K"); }
MAAVO_TEST(dequant_q5_k_matches_gguf_py) { check_type("Q5_K"); }
MAAVO_TEST(dequant_q6_k_matches_gguf_py) { check_type("Q6_K"); }
MAAVO_TEST(dequant_q4_1_matches_gguf_py) { check_type("Q4_1"); }   // M12.1
MAAVO_TEST(dequant_iq4_nl_matches_gguf_py) { check_type("IQ4_NL"); }
MAAVO_TEST(dequant_iq4_xs_matches_gguf_py) { check_type("IQ4_XS"); }
MAAVO_TEST(dequant_iq3_xxs_matches_gguf_py) { check_type("IQ3_XXS"); }
MAAVO_TEST(dequant_iq2_xxs_matches_gguf_py) { check_type("IQ2_XXS"); }
MAAVO_TEST(dequant_iq2_xs_matches_gguf_py) { check_type("IQ2_XS"); }
MAAVO_TEST(dequant_iq2_s_matches_gguf_py) { check_type("IQ2_S"); }
MAAVO_TEST(dequant_iq3_s_matches_gguf_py) { check_type("IQ3_S"); }
MAAVO_TEST(dequant_f16_matches_gguf_py) { check_type("F16"); }
MAAVO_TEST(dequant_bf16_matches_gguf_py) { check_type("BF16"); }
MAAVO_TEST(dequant_f32_matches_gguf_py) { check_type("F32"); }

MAAVO_TEST(dequant_unsupported_type_is_an_error_not_a_guess) {
    CHECK(dequant_fn(GGML_Q2_K) == nullptr);
    CHECK(dequant_fn(GGML_IQ1_S) == nullptr);
    CHECK(dequant_fn(9999) == nullptr);
    float out[256];
    std::uint8_t blk[300] = {0};
    bool threw = false;
    try { dequantize(GGML_Q2_K, blk, out, 256); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // n not a multiple of the block size
    threw = false;
    try { dequantize(GGML_Q4_K, blk, out, 100); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

MAAVO_TEST(half_and_bf16_conversions_round_trip_exactly) {
    // every finite half converts to float and back to the same half
    for (std::uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7C00u) == 0x7C00u) continue;  // inf/nan
        const float f = half_to_float(static_cast<std::uint16_t>(h));
        CHECK_EQ(static_cast<std::uint32_t>(float_to_half(f)), h);
    }
    CHECK_EQ(static_cast<std::uint32_t>(float_to_half(1.0f)), 0x3C00u);
    CHECK_EQ(static_cast<std::uint32_t>(float_to_half(65520.0f)), 0x7C00u);  // overflows to inf
    // bf16 round to nearest even: 1 + 2^-8 is a tie between 1.0 and 1+2^-7 -> even (1.0)
    CHECK_EQ(static_cast<std::uint32_t>(float_to_bf16(1.0f + 1.0f / 256.0f)), 0x3F80u);
    CHECK_EQ(static_cast<std::uint32_t>(float_to_bf16(1.0f + 3.0f / 256.0f)), 0x3F82u);
    CHECK_EQ(bf16_to_float(0x3F80u), 1.0f);
}
