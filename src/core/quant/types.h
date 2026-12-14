#pragma once
// ggml tensor type table: official numeric ids, elements per block and bytes
// per block. Platform-independent, no HIP.
//
// Source of truth (MIT, https://github.com/ggml-org/llama.cpp), vendored in
// ref/llama.cpp:
//   ids:          ref/llama.cpp/ggml/include/ggml.h:219-261 (enum ggml_type)
//   block layout: ref/llama.cpp/ggml/src/ggml-common.h (struct block_* and the
//                 static_asserts on their sizes; cited per entry in types.cpp)
//   cross-check:  ref/llama.cpp/ggml/src/ggml.c:641 (type_traits[]: blck_size,
//                 type_size)
// The same sizes are re-checked against the C structs in blocks.h by static_assert.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maavo::quant {

// Official ggml type ids for the types this project knows about.
// Ids not listed here are "unknown": the reader lists them by number and flags
// them, and never guesses a block size.
enum GgmlType : std::uint32_t {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q4_0 = 2,
    GGML_Q4_1 = 3,
    GGML_Q5_0 = 6,
    GGML_Q5_1 = 7,
    GGML_Q8_0 = 8,
    GGML_Q8_1 = 9,
    GGML_Q2_K = 10,
    GGML_Q3_K = 11,
    GGML_Q4_K = 12,
    GGML_Q5_K = 13,
    GGML_Q6_K = 14,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S = 19,
    GGML_IQ4_NL = 20,
    GGML_IQ3_S = 21,
    GGML_IQ2_S = 22,
    GGML_IQ4_XS = 23,
    GGML_IQ1_M = 29,
    GGML_BF16 = 30,
};

struct TypeInfo {
    std::uint32_t id;
    const char* name;
    std::uint32_t block_elems;   // elements per block (1 for F32/F16/BF16)
    std::uint32_t block_bytes;   // bytes per block
    // true: listed in plan section 4.4, so the engine must be able to run it
    // (kernels come later). false: known only so that files can be listed and
    // their sizes validated.
    bool plan_4_4;
};

// nullptr for an id that is not in the table (an unknown type).
const TypeInfo* type_info(std::uint32_t id);
// All known types, ordered by id.
const std::vector<TypeInfo>& all_types();
// "IQ4_XS" for known ids, "UNKNOWN(<id>)" otherwise. Never throws.
std::string type_name(std::uint32_t id);
// Reverse lookup by name (case-sensitive, as printed by type_name); nullptr if none.
const TypeInfo* type_info_by_name(const std::string& name);

// Bytes of one row of `n_elems` elements. Fails (returns false, fills error)
// for an unknown type or when n_elems is not a multiple of the block size.
bool row_bytes(std::uint32_t type_id, std::uint64_t n_elems,
               std::uint64_t& out, std::string& error);
// Bytes of a whole tensor with ggml shape ne[0..3] (ne[0] is the contiguous
// dimension; trailing dims of 1 for lower ranks). Same failure rules, plus
// overflow detection.
bool tensor_bytes(std::uint32_t type_id, const std::uint64_t ne[4],
                  std::uint64_t& out, std::string& error);

} // namespace maavo::quant
