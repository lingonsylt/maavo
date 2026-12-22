#pragma once
// CPU dequantization of ggml block formats to F32 (platform-independent, no HIP).
//
// Block decoding is ported from ggml/src/ggml-quants.c (llama.cpp, MIT License,
// Copyright (c) 2023-2026 The ggml authors). Block layouts: core/quant/blocks.h.
// Supported types (plan 4.4): F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS,
// IQ4_NL, IQ3_XXS, IQ2_XXS; added later: IQ3_S, IQ2_XS, IQ2_S, and Q4_1 (M12.1, the engram
// table of the abliterated file). Any other type id is "unsupported": dequant_fn()
// returns nullptr and the caller must fail loudly (plan rule 7).
#include <cstdint>
#include <string>

namespace maavo::quant {

// IEEE binary16 -> float, exact (denormals, inf, nan). Table based.
float half_to_float(std::uint16_t h);
// bfloat16 -> float (the 16 bits are the top half of an F32).
inline float bf16_to_float(std::uint16_t b) {
    union { std::uint32_t u; float f; } v;
    v.u = static_cast<std::uint32_t>(b) << 16;
    return v.f;
}
// float -> bf16, round to nearest even (ggml-impl.h ggml_compute_fp32_to_bf16).
std::uint16_t float_to_bf16(float f);
// float -> IEEE half, round to nearest even.
std::uint16_t float_to_half(float f);

// Dequantizes `n` consecutive elements starting at `src` (the first byte of a
// block). `n` must be a multiple of the type's block size (checked by callers
// through row_bytes()). Reads exactly row_bytes(type, n) bytes.
using DequantFn = void (*)(const void* src, float* dst, std::uint64_t n);

// nullptr when the type id is not one of the supported types above.
DequantFn dequant_fn(std::uint32_t type_id);

// True for the supported set.
bool dequant_supported(std::uint32_t type_id);

// One-call helper for tests: throws std::runtime_error ("unsupported: ...") on
// an unsupported type.
void dequantize(std::uint32_t type_id, const void* src, float* dst, std::uint64_t n);

} // namespace maavo::quant
