// CPU dequantization. Block decoding ported from ggml/src/ggml-quants.c in
// llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors,
// https://github.com/ggml-org/llama.cpp). The MIT notice is reproduced in
// iq_tables.cpp and in ref/llama.cpp/LICENSE; it applies to this file's ported
// block decoders and to the lookup tables.
#include "core/quant/dequant.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/quant/blocks.h"
#include "core/quant/iq_tables.h"
#include "core/quant/types.h"

namespace maavo::quant {
namespace {

const std::vector<float>& half_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(65536);
        for (std::uint32_t i = 0; i < 65536; ++i) {
            const std::uint32_t sign = (i >> 15) & 1u;
            const std::uint32_t exp = (i >> 10) & 0x1Fu;
            const std::uint32_t man = i & 0x3FFu;
            std::uint32_t bits;
            if (exp == 0) {
                if (man == 0) {
                    bits = sign << 31;
                } else {
                    // subnormal half: normalise
                    std::uint32_t m = man;
                    int e = -1;
                    do { ++e; m <<= 1; } while ((m & 0x400u) == 0);
                    bits = (sign << 31) | (static_cast<std::uint32_t>(127 - 15 - e) << 23) |
                           ((m & 0x3FFu) << 13);
                }
            } else if (exp == 31) {
                bits = (sign << 31) | (0xFFu << 23) | (man << 13);
            } else {
                bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (man << 13);
            }
            std::memcpy(&v[i], &bits, 4);
        }
        return v;
    }();
    return t;
}

inline float h2f(std::uint16_t h) { return half_table()[h]; }

// ggml-quants.c:935 get_scale_min_k4
inline void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

constexpr std::uint64_t QK_K = 256;

void deq_f32(const void* src, float* dst, std::uint64_t n) { std::memcpy(dst, src, n * 4); }

void deq_f16(const void* src, float* dst, std::uint64_t n) {
    const std::uint16_t* s = static_cast<const std::uint16_t*>(src);
    for (std::uint64_t i = 0; i < n; ++i) dst[i] = h2f(s[i]);
}

void deq_bf16(const void* src, float* dst, std::uint64_t n) {
    const std::uint16_t* s = static_cast<const std::uint16_t*>(src);
    for (std::uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_float(s[i]);
}

// ggml-quants.c:585 dequantize_row_q8_0
void deq_q8_0(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_q8_0*>(src);
    const std::uint64_t nb = n / 32;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        for (int j = 0; j < 32; ++j) y[i * 32 + j] = x[i].qs[j] * d;
    }
}

// ggml-quants.c:1585 dequantize_row_q4_K
void deq_q4_k(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_q4_K*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const std::uint8_t* q = x[i].qs;
        const float d = h2f(x[i].d);
        const float min = h2f(x[i].dmin);
        int is = 0;
        std::uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

// ggml-quants.c:1787 dequantize_row_q5_K
void deq_q5_k(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_q5_K*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const std::uint8_t* ql = x[i].qs;
        const std::uint8_t* qh = x[i].qh;
        const float d = h2f(x[i].d);
        const float min = h2f(x[i].dmin);
        int is = 0;
        std::uint8_t sc, m;
        std::uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// ggml-quants.c:1995 dequantize_row_q6_K
void deq_q6_k(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_q6_K*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const std::uint8_t* ql = x[i].ql;
        const std::uint8_t* qh = x[i].qh;
        const std::int8_t* sc = x[i].scales;
        for (int half = 0; half < 256; half += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<std::int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<std::int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// ggml-quants.c dequantize_row_q4_1
void deq_q4_1(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_q4_1*>(src);
    const std::uint64_t nb = n / 32;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const float m = h2f(x[i].m);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = static_cast<float>(x[i].qs[j] & 0xf) * d + m;
            y[j + 16] = static_cast<float>(x[i].qs[j] >> 4) * d + m;
        }
        y += 32;
    }
}

// ggml-quants.c:2871 dequantize_row_iq4_nl
void deq_iq4_nl(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq4_nl*>(src);
    const std::uint64_t nb = n / 32;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const std::uint8_t* qs = x[i].qs;
        const float d = h2f(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
    }
}

// ggml-quants.c:2889 dequantize_row_iq4_xs
void deq_iq4_xs(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq4_xs*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const std::uint8_t* qs = x[i].qs;
        const float d = h2f(x[i].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) |
                           (((x[i].scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

// ggml-quants.c:2556 dequantize_row_iq2_xxs
void deq_iq2_xxs(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq2_xxs*>(src);
    const std::uint64_t nb = n / QK_K;
    std::uint32_t aux32[2];
    const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const std::uint8_t* qs = reinterpret_cast<const std::uint8_t*>(x[i].qs);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            // C source indexes a uint16_t* here (qs + 4*ib32 u16 = 8*ib32 bytes)
            std::memcpy(aux32, qs + 8 * ib32, 2 * sizeof(std::uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2xxs_grid + aux8[l]);
                const std::uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j)
                    y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

// ggml-quants.c:2584 dequantize_row_iq2_xs
void deq_iq2_xs(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq2_xs*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        for (std::uint64_t ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2] = {d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const std::uint16_t q = x[i].qs[4 * ib32 + l];
                const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2xs_grid + (q & 511));
                const std::uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

// ggml-quants.c:2611 dequantize_row_iq2_s
void deq_iq2_s(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq2_s*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const std::uint8_t* qs = x[i].qs;
        const std::uint8_t* qh = x[i].qh;
        const std::uint8_t* signs = qs + QK_K / 8;
        for (std::uint64_t ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2] = {d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const std::uint8_t* grid = reinterpret_cast<const std::uint8_t*>(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

// ggml-quants.c:2643 dequantize_row_iq3_xxs
void deq_iq3_xxs(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq3_xxs*>(src);
    const std::uint64_t nb = n / QK_K;
    std::uint32_t aux32;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const std::uint8_t* qs = x[i].qs;
        const std::uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(std::uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
                const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

// ggml-quants.c dequantize_row_iq3_s
void deq_iq3_s(const void* src, float* y, std::uint64_t n) {
    const auto* x = static_cast<const maavo_block_iq3_s*>(src);
    const std::uint64_t nb = n / QK_K;
    for (std::uint64_t i = 0; i < nb; ++i) {
        const float d = h2f(x[i].d);
        const std::uint8_t* qs = x[i].qs;
        const std::uint8_t* qh = x[i].qh;
        const std::uint8_t* signs = x[i].signs;
        for (std::uint64_t ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t* grid1 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const std::uint8_t* grid2 = reinterpret_cast<const std::uint8_t*>(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

} // namespace

float half_to_float(std::uint16_t h) { return h2f(h); }

std::uint16_t float_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {  // nan: keep it a quiet nan
        return static_cast<std::uint16_t>((u >> 16) | 64);
    }
    // round to nearest even (ggml-impl.h:782)
    return static_cast<std::uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

std::uint16_t float_to_half(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((u >> 23) & 0xFFu);
    std::uint32_t man = u & 0x7FFFFFu;
    if (exp == 255) return static_cast<std::uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    std::int32_t e = exp - 127 + 15;
    if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<std::uint16_t>(sign);
        man |= 0x800000u;
        const int shift = 14 - e;
        std::uint32_t h = man >> shift;
        const std::uint32_t rem = man & ((1u << shift) - 1);
        const std::uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    std::uint32_t h = (static_cast<std::uint32_t>(e) << 10) | (man >> 13);
    const std::uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // may carry into the exponent: correct
    return static_cast<std::uint16_t>(sign | h);
}

DequantFn dequant_fn(std::uint32_t type_id) {
    switch (type_id) {
        case GGML_F32: return deq_f32;
        case GGML_F16: return deq_f16;
        case GGML_BF16: return deq_bf16;
        case GGML_Q8_0: return deq_q8_0;
        case GGML_Q4_1: return deq_q4_1;
        case GGML_Q4_K: return deq_q4_k;
        case GGML_Q5_K: return deq_q5_k;
        case GGML_Q6_K: return deq_q6_k;
        case GGML_IQ4_NL: return deq_iq4_nl;
        case GGML_IQ4_XS: return deq_iq4_xs;
        case GGML_IQ3_XXS: return deq_iq3_xxs;
        case GGML_IQ3_S: return deq_iq3_s;
        case GGML_IQ2_XXS: return deq_iq2_xxs;
        case GGML_IQ2_XS: return deq_iq2_xs;
        case GGML_IQ2_S: return deq_iq2_s;
        default: return nullptr;
    }
}

bool dequant_supported(std::uint32_t type_id) { return dequant_fn(type_id) != nullptr; }

void dequantize(std::uint32_t type_id, const void* src, float* dst, std::uint64_t n) {
    DequantFn f = dequant_fn(type_id);
    if (!f) throw std::runtime_error("unsupported: no CPU dequantizer for ggml type " + type_name(type_id));
    const TypeInfo* ti = type_info(type_id);
    if (n % ti->block_elems != 0)
        throw std::runtime_error("dequantize: n is not a multiple of the block size for " + type_name(type_id));
    f(src, dst, n);
}

} // namespace maavo::quant
