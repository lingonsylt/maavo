#pragma once
// Which kernel paths and code objects a model file needs, decided from its ggml type ids (task M12.1). HIP-free, so the CPU tests cover it
// (tests/test_file_variant.cpp). Every unknown type or mix throws; nothing falls back.
//
// Background: UD-IQ4_XS stores the engram table (per_layer_token_embd) as IQ4_NL and the PLE projections as BF16. The abliterated AD-IQ4_XS file stores the
// table as Q4_1 and the projections as Q8_0, and its own MTP block has Q8_0 experts. Its kernels live in code objects of their own (decode_window_var,
// decode_window_spec_var, decode_window_ms_var, decode_mtp_q8, engram_var), so the objects used by the other files stay as they are.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

// Expert kind of the MTP kernels (PLayer::moe_kind) and the code object that holds it.
struct MtpKind {
    int moe_kind;
    const char* object;
};
inline MtpKind mtp_kind_of(std::uint32_t gate, std::uint32_t up, std::uint32_t down, int block) {
    if (gate == up && gate == down) {
        if (gate == quant::GGML_Q5_K) return {1, "decode_mtp"};      // UD-IQ4_XS
        if (gate == quant::GGML_Q4_K) return {5, "decode_mtp"};      // UD-IQ2_XXS and the standalone MTP file (M5.4)
        if (gate == quant::GGML_Q8_0) return {8, "decode_mtp_q8"};   // AD-IQ4_XS
    }
    throw std::runtime_error("unsupported: the MTP kernel has no MoE path for the expert types of block " + std::to_string(block) + " (gate " + quant::type_name(gate) + ", up " +
                             quant::type_name(up) + ", down " + quant::type_name(down) + ")");
}

// Code objects of the window kernels. `kinds`: gpu::MoeKind of every trunk layer as int (0 IQ4XS_Q4K, 1 Q5K_Q5K, 2..4 the UD-IQ2_XXS kinds, 5 and 6 the
// UD-IQ3_XXS kinds). `ple_variant`: the engram table is not IQ4_NL or the PLE projections are not BF16. spec / ms are null when the file has no such object.
struct WindowObjects {
    const char* base;
    const char* spec;
    const char* ms;
};
inline WindowObjects window_objects_of(const std::vector<int>& kinds, bool ple_variant) {
    bool iq3 = false, other = false, beyond_q5 = false;
    for (int k : kinds) {
        if (k < 0 || k > 6) throw std::runtime_error("unsupported: expert kind " + std::to_string(k) + " has no window kernel");
        if (k >= 5) iq3 = true;
        else if (k != 0) other = true;
        if (k > 1) beyond_q5 = true;
    }
    if (iq3 && other) throw std::runtime_error("unsupported: the window kernel has no code object that combines the expert kinds of this file");
    if (ple_variant) {
        if (beyond_q5)
            throw std::runtime_error("unsupported: the window kernel for a Q4_1 engram table or quantized PLE projections holds only the IQ4_XS/IQ4_XS/Q4_K and Q5_K/Q5_K/Q5_K expert kinds");
        return {"decode_window_var", "decode_window_spec_var", "decode_window_ms_var"};
    }
    if (iq3) return {"decode_window_iq3", nullptr, nullptr};
    return {"decode_window", "decode_window_spec", "decode_window_ms"};
}
// The shell build of a spec object (one function per phase class, the same tensor types and results; decode_window_spec_shell.hip). Null: the object has none.
inline const char* shell_object_of(const char* spec) {
    return spec && std::string(spec) == "decode_window_spec" ? "decode_window_spec_shell" : nullptr;
}
// The objects with the fused hyper-connection phases (hc_fused.h, MAAVO_HC_FUSED=1). They are not bit-identical to the others, so every window kernel a session can meet changes together:
// N = 1, N = 2..4, multi-session passes and sessions with images. `shell`: the object of the N = 2..4 windows is the shell build. `down_q8`: every hc down matrix of the trunk and the head
// is Q8_0. `present(name)`: the build holds that code object. `why` says why there is none (all names null).
struct HcFusedObjects {
    const char* base = nullptr;
    const char* spec = nullptr;
    const char* ms = nullptr;
    const char* img_base = nullptr;
    const char* img_spec = nullptr;
    std::string why;
};
template <class Present>
HcFusedObjects hc_fused_objects_of(const WindowObjects& o, bool shell, bool down_q8, Present present) {
    auto refuse = [](std::string why) { HcFusedObjects r; r.why = std::move(why); return r; };
    if (std::string(o.base) != "decode_window") return refuse("this file's window kernels (" + std::string(o.base) + ") have no build with it");
    if (!shell) return refuse("it needs the shell build of the N = 2..4 windows (MAAVO_SHELL_KERNELS=1)");
    if (!down_q8) return refuse("a hyper-connection down matrix of this file is not Q8_0");
    const HcFusedObjects f{"decode_window_hcf", "decode_window_spec_shell_hcf", "decode_window_ms_shell_hcf", "decode_window_img_hcf", "decode_window_spec_shell_img_hcf", ""};
    for (const char* n : {f.base, f.spec, f.ms, f.img_base, f.img_spec})
        if (!present(n)) return refuse(std::string("this build has no code object ") + n);
    return f;
}

} // namespace maavo::engine
