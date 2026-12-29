#pragma once
// What the kernels need to know about a model file, decided from its ggml type ids. HIP-free, so the CPU tests cover it (tests/test_file_variant.cpp).
// Every unknown type or mix throws; nothing falls back.
//
// UD-IQ4_XS stores the engram table (per_layer_token_embd) as IQ4_NL and the PLE projections as BF16. The abliterated AD-IQ4_XS file stores the table as Q4_1 and the
// projections as Q8_0, and its MTP block has Q8_0 experts. The decode kernels hold every type of both; the batched prefill and ExecMode::Ops read Q4_1 rows with engram_var.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/quant/types.h"

namespace maavo::engine {

// Bytes of one engram table row (n_elem elements). Throws for a type without an engram kernel.
inline std::size_t engram_row_bytes_of(std::uint32_t type_id, std::uint64_t n_elem) {
    if (type_id != quant::GGML_IQ4_NL && type_id != quant::GGML_Q4_1)
        throw std::runtime_error("unsupported: per_layer_token_embd type " + quant::type_name(type_id) + " (the engram kernels read IQ4_NL and Q4_1)");
    if (n_elem != 128) throw std::runtime_error("unsupported: per_layer_token_embd rows of " + std::to_string(n_elem) + " elements (the engram kernels read 128)");
    return type_id == quant::GGML_IQ4_NL ? 72 : 80;   // 4 blocks of 18 / 20 bytes
}

// true: the PLE projections are quantized, false: they are BF16. Both must be of the same class (the batched prefill makes one 16-bit copy of the engram
// values, F16 for the quantized GEMMs or BF16 for the BF16 GEMMs).
inline bool ple_is_quantized(std::uint32_t key_type, std::uint32_t value_type) {
    auto cls = [](std::uint32_t t, const char* what) {
        switch (t) {
            case quant::GGML_BF16: return 0;
            case quant::GGML_Q8_0: case quant::GGML_Q6_K: case quant::GGML_Q5_K: case quant::GGML_Q4_K: case quant::GGML_IQ4_XS: return 1;
            default: throw std::runtime_error(std::string("unsupported: ") + what + " type " + quant::type_name(t) + " has no PLE kernel path (BF16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS)");
        }
    };
    const int k = cls(key_type, "ple_key"), v = cls(value_type, "ple_value");
    if (k != v) throw std::runtime_error("unsupported: ple_key is " + quant::type_name(key_type) + " and ple_value is " + quant::type_name(value_type) + " (both must be BF16 or both quantized)");
    return k == 1;
}

// Expert kind of the MTP block (maavo_pk::PExpert::kind): one type for all three matrices
inline int mtp_expert_kind_of(std::uint32_t gate, std::uint32_t up, std::uint32_t down, int block) {
    if (gate == up && gate == down) {
        if (gate == quant::GGML_Q5_K) return 1;   // UD-IQ4_XS
        if (gate == quant::GGML_Q4_K) return 7;   // UD-IQ2_XXS, UD-IQ3_XXS and the standalone MTP file
        if (gate == quant::GGML_Q8_0) return 8;   // AD-IQ4_XS
    }
    throw std::runtime_error("unsupported: the MTP kernel has no MoE path for the expert types of block " + std::to_string(block) + " (gate " + quant::type_name(gate) + ", up " +
                             quant::type_name(up) + ", down " + quant::type_name(down) + ")");
}

} // namespace maavo::engine
