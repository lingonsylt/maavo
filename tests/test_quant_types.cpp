// Tests for the ggml type table (src/core/quant/types.*) and the plain-C block
// structs (src/core/quant/blocks.h).
#include <string>

#include "core/quant/blocks.h"
#include "core/quant/types.h"
#include "test_framework.h"

using namespace maavo::quant;

namespace {
struct Expect { std::uint32_t id; const char* name; std::uint32_t elems, bytes; std::size_t struct_size; };
}

MAAVO_TEST(quant_type_ids_and_sizes_match_ggml) {
    // Official ids from ref/llama.cpp/ggml/include/ggml.h:219-261, sizes from
    // ggml-common.h; struct_size is sizeof() of our plain-C block (0: scalar type).
    const Expect e[] = {
        {0, "F32", 1, 4, 0}, {1, "F16", 1, 2, 0}, {30, "BF16", 1, 2, 0},
        {2, "Q4_0", 32, 18, sizeof(maavo_block_q4_0)}, {3, "Q4_1", 32, 20, sizeof(maavo_block_q4_1)},
        {6, "Q5_0", 32, 22, sizeof(maavo_block_q5_0)}, {7, "Q5_1", 32, 24, sizeof(maavo_block_q5_1)},
        {8, "Q8_0", 32, 34, sizeof(maavo_block_q8_0)}, {9, "Q8_1", 32, 36, sizeof(maavo_block_q8_1)},
        {10, "Q2_K", 256, 84, sizeof(maavo_block_q2_K)}, {11, "Q3_K", 256, 110, sizeof(maavo_block_q3_K)},
        {12, "Q4_K", 256, 144, sizeof(maavo_block_q4_K)}, {13, "Q5_K", 256, 176, sizeof(maavo_block_q5_K)},
        {14, "Q6_K", 256, 210, sizeof(maavo_block_q6_K)},
        {16, "IQ2_XXS", 256, 66, sizeof(maavo_block_iq2_xxs)}, {17, "IQ2_XS", 256, 74, sizeof(maavo_block_iq2_xs)},
        {18, "IQ3_XXS", 256, 98, sizeof(maavo_block_iq3_xxs)}, {19, "IQ1_S", 256, 50, sizeof(maavo_block_iq1_s)},
        {20, "IQ4_NL", 32, 18, sizeof(maavo_block_iq4_nl)}, {21, "IQ3_S", 256, 110, sizeof(maavo_block_iq3_s)},
        {22, "IQ2_S", 256, 82, sizeof(maavo_block_iq2_s)}, {23, "IQ4_XS", 256, 136, sizeof(maavo_block_iq4_xs)},
        {29, "IQ1_M", 256, 56, sizeof(maavo_block_iq1_m)},
    };
    for (const Expect& x : e) {
        const TypeInfo* t = type_info(x.id);
        CHECK(t != nullptr);
        CHECK_EQ(std::string(t->name), std::string(x.name));
        CHECK_EQ(t->block_elems, x.elems);
        CHECK_EQ(t->block_bytes, x.bytes);
        if (x.struct_size) CHECK_EQ(static_cast<std::size_t>(t->block_bytes), x.struct_size);
        CHECK(type_info_by_name(x.name) == t);
        CHECK_EQ(type_name(x.id), std::string(x.name));
    }
    CHECK_EQ(all_types().size(), sizeof(e) / sizeof(e[0]));
}

MAAVO_TEST(quant_plan_4_4_types_are_flagged) {
    const char* must[] = {"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K",
                          "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ2_XXS"};
    for (const char* n : must) {
        const TypeInfo* t = type_info_by_name(n);
        CHECK(t != nullptr);
        CHECK(t->plan_4_4);
    }
    CHECK(!type_info_by_name("Q5_1")->plan_4_4);
}

MAAVO_TEST(quant_unknown_type_is_never_guessed) {
    CHECK(type_info(4) == nullptr);      // removed Q4_2
    CHECK(type_info(15) == nullptr);     // Q8_K (intermediate only): not in the table
    CHECK(type_info(41) == nullptr);     // newer fork-only type
    CHECK(type_info(9999) == nullptr);
    CHECK_EQ(type_name(9999), std::string("UNKNOWN(9999)"));
    std::uint64_t out = 7;
    std::string err;
    CHECK(!row_bytes(9999, 256, out, err));
    CHECK(err.find("unsupported") != std::string::npos);
    CHECK_EQ(out, 7u);  // untouched
}

MAAVO_TEST(quant_row_and_tensor_bytes) {
    std::uint64_t out = 0;
    std::string err;
    CHECK(row_bytes(23, 2048, out, err));       // IQ4_XS: 8 blocks of 136
    CHECK_EQ(out, 8u * 136u);
    CHECK(!row_bytes(23, 2000, out, err));      // not a multiple of 256
    CHECK(err.find("multiple") != std::string::npos);
    CHECK(row_bytes(0, 5, out, err));           // F32 row of 5
    CHECK_EQ(out, 20u);
    const std::uint64_t ne[4] = {2048, 512, 256, 1};   // a real expert tensor shape
    CHECK(tensor_bytes(23, ne, out, err));
    CHECK_EQ(out, 2048u / 256u * 136u * 512u * 256u);
    CHECK_EQ(out, 142606336u);                   // 8*136*512*256
    const std::uint64_t huge[4] = {256, 1ull << 62, 1ull << 62, 1};
    CHECK(!tensor_bytes(0, huge, out, err));
    CHECK(err.find("overflow") != std::string::npos);
}
