// ggml type table. See types.h for the sources. Each row cites the line of its
// block struct in ref/llama.cpp/ggml/src/ggml-common.h (MIT, llama.cpp authors).
#include "core/quant/types.h"

#include <limits>

namespace maavo::quant {
namespace {

// {id, name, block_elems, block_bytes, plan_4_4}
// QK_K = 256 (ggml-common.h:89); K_SCALE_SIZE = 12 (ggml-common.h:90).
const std::vector<TypeInfo>& table() {
    static const std::vector<TypeInfo> t = {
        {GGML_F32,     "F32",     1,   4,   true},  // ggml.c:641 type_traits[] (blck_size 1)
        {GGML_F16,     "F16",     1,   2,   true},  // ggml.c:641 type_traits[] (blck_size 1)
        {GGML_Q4_0,    "Q4_0",    32,  18,  false},  // ggml-common.h:205 block_q4_0 (2+16 B)
        {GGML_Q4_1,    "Q4_1",    32,  20,  false},  // ggml-common.h:218 block_q4_1 (2+2+16 B)
        {GGML_Q5_0,    "Q5_0",    32,  22,  false},  // ggml-common.h:249 block_q5_0 (2+4+16 B)
        {GGML_Q5_1,    "Q5_1",    32,  24,  false},  // ggml-common.h:263 block_q5_1 (2+2+4+16 B)
        {GGML_Q8_0,    "Q8_0",    32,  34,  true},  // ggml-common.h:270 block_q8_0 (2+32 B)
        {GGML_Q8_1,    "Q8_1",    32,  36,  false},  // ggml-common.h:283 block_q8_1 (2+2+32 B)
        {GGML_Q2_K,    "Q2_K",    256, 84,  false},  // ggml-common.h:323 block_q2_k (16+64+2+2 B)
        {GGML_Q3_K,    "Q3_K",    256, 110, false},  // ggml-common.h:335 block_q3_k (32+64+12+2 B)
        {GGML_Q4_K,    "Q4_K",    256, 144, true},  // ggml-common.h:352 block_q4_k (2+2+12+128 B)
        {GGML_Q5_K,    "Q5_K",    256, 176, true},  // ggml-common.h:370 block_q5_k (2+2+12+32+128 B)
        {GGML_Q6_K,    "Q6_K",    256, 210, true},  // ggml-common.h:382 block_q6_k (128+64+16+2 B)
        {GGML_IQ2_XXS, "IQ2_XXS", 256, 66,  true},  // ggml-common.h:399 block_iq2_xxs (2+64 B)
        {GGML_IQ2_XS,  "IQ2_XS",  256, 74,  false},  // ggml-common.h:407 block_iq2_xs (2+64+8 B)
        {GGML_IQ3_XXS, "IQ3_XXS", 256, 98,  true},  // ggml-common.h:425 block_iq3_xxs (2+96 B)
        {GGML_IQ1_S,   "IQ1_S",   256, 50,  false},  // ggml-common.h:444 block_iq1_s (2+32+16 B)
        {GGML_IQ4_NL,  "IQ4_NL",  32,  18,  true},  // ggml-common.h:504 block_iq4_nl (2+16 B)
        {GGML_IQ3_S,   "IQ3_S",   256, 110, false},  // ggml-common.h:436 block_iq3_s (2+64+8+32+4 B)
        {GGML_IQ2_S,   "IQ2_S",   256, 82,  false},  // ggml-common.h:416 block_iq2_s (2+64+8+8 B)
        {GGML_IQ4_XS,  "IQ4_XS",  256, 136, true},  // ggml-common.h:512 block_iq4_xs (2+2+4+128 B)
        {GGML_IQ1_M,   "IQ1_M",   256, 56,  false},  // ggml-common.h:452 block_iq1_m (32+16+8 B)
        {GGML_BF16,    "BF16",    1,   2,   true},  // ggml.c:641 type_traits[] (blck_size 1)
    };
    return t;
}

} // namespace

const std::vector<TypeInfo>& all_types() { return table(); }

const TypeInfo* type_info(std::uint32_t id) {
    for (const TypeInfo& t : table())
        if (t.id == id) return &t;
    return nullptr;
}

const TypeInfo* type_info_by_name(const std::string& name) {
    for (const TypeInfo& t : table())
        if (name == t.name) return &t;
    return nullptr;
}

std::string type_name(std::uint32_t id) {
    if (const TypeInfo* t = type_info(id)) return t->name;
    return "UNKNOWN(" + std::to_string(id) + ")";
}

bool row_bytes(std::uint32_t type_id, std::uint64_t n_elems,
               std::uint64_t& out, std::string& error) {
    const TypeInfo* t = type_info(type_id);
    if (!t) {
        error = "unsupported: ggml type id " + std::to_string(type_id) +
                " is not in the type table (its block size is unknown and is never guessed)";
        return false;
    }
    if (n_elems % t->block_elems != 0) {
        error = std::string(t->name) + ": row of " + std::to_string(n_elems) +
                " elements is not a multiple of the block size " + std::to_string(t->block_elems);
        return false;
    }
    const std::uint64_t blocks = n_elems / t->block_elems;
    if (blocks > std::numeric_limits<std::uint64_t>::max() / t->block_bytes) {
        error = "row byte size overflows 64 bits";
        return false;
    }
    out = blocks * t->block_bytes;
    return true;
}

bool tensor_bytes(std::uint32_t type_id, const std::uint64_t ne[4],
                  std::uint64_t& out, std::string& error) {
    std::uint64_t row = 0;
    if (!row_bytes(type_id, ne[0], row, error)) return false;
    std::uint64_t total = row;
    for (int d = 1; d < 4; ++d) {
        if (ne[d] != 0 && total > std::numeric_limits<std::uint64_t>::max() / ne[d]) {
            error = "tensor byte size overflows 64 bits";
            return false;
        }
        total *= ne[d];
    }
    out = total;
    return true;
}

} // namespace maavo::quant
