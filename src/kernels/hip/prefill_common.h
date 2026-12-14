// Shared device helpers of the batched prefill kernels (M6.1, docs/spec/prefill_design.md): WMMA vector types, F16 packing and the
// per-type 32-element dequantisation used by the GEMM B-tile loader. No code of the decode kernels is used or changed.
// Dequantisation follows src/core/quant/dequant.cpp (ggml reference) element for element; only the final rounding to F16 is added.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "iq_tables_dev.h"

namespace pf {

typedef _Float16 f16;
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
struct u4x2 { uint4 a, b; };   // 32 bytes

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float h2f(uint32_t h) { return (float)__builtin_bit_cast(f16, (unsigned short)h); }
__device__ __forceinline__ unsigned short f2h_bits(float x) { return __builtin_bit_cast(unsigned short, (f16)x); }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return (uint32_t)f2h_bits(a) | ((uint32_t)f2h_bits(b) << 16); }
__device__ __forceinline__ unsigned short f2bf_bits(float x) {   // round to nearest even (the CPU reference's BF16 rounding)
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float bf2f(unsigned short b) { return __uint_as_float((uint32_t)b << 16); }

__device__ __forceinline__ uint32_t ld2(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }   // alignment-agnostic 16-bit load
__device__ __forceinline__ uint32_t ld4u(const uint8_t* p) { return ld2(p) | (ld2(p + 2) << 16); }
__device__ __forceinline__ float ldh(const uint8_t* p) { return h2f(ld2(p)); }

__device__ __forceinline__ half16 ld_frag(const f16* p) {   // 16 consecutive halves, 16-byte aligned
    u4x2 v;
    v.a = *reinterpret_cast<const uint4*>(p);
    v.b = *reinterpret_cast<const uint4*>(p + 8);
    return __builtin_bit_cast(half16, v);
}
__device__ __forceinline__ short16 ld_fragb(const unsigned short* p) {
    u4x2 v;
    v.a = *reinterpret_cast<const uint4*>(p);
    v.b = *reinterpret_cast<const uint4*>(p + 8);
    return __builtin_bit_cast(short16, v);
}

__device__ __constant__ int8_t kv_iq4nl_c[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---- 32-element dequantisation. rowp: first block of the weight row; sb: 32-element sub-block index within the row; o[16] = 32 F16 values (low half first)
// Block bytes / elements are the ggml layouts (src/core/quant/blocks.h).
struct DQ_Q8_0 {
    static constexpr int BE = 32, BB = 34;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)sb * 34;
        const float d = ldh(bp);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = ld2(bp + 2 + 2 * i);
            o[i] = pack2(d * (float)(int8_t)(w & 0xff), d * (float)(int8_t)(w >> 8));
        }
    }
};

__device__ __forceinline__ void kscale_min(const uint8_t* sc, int j, int& s, int& m) {   // get_scale_min_k4
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}

template <bool Q5>
struct DQ_K45 {
    static constexpr int BE = 256, BB = Q5 ? 176 : 144;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * BB;
        const int sbi = sb & 7, c = sbi >> 1;
        const float d = ldh(bp), dmin = ldh(bp + 2);
        int sc, mn;
        kscale_min(bp + 4, sbi, sc, mn);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const uint8_t* qs = bp + (Q5 ? 48 : 16) + 32 * c;
        const uint8_t* qh = bp + 16;
        const int hi = sbi & 1;
#pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const uint32_t w = ld2(qs + l);
            int q0 = hi ? ((w >> 4) & 15) : (w & 15), q1 = hi ? ((w >> 12) & 15) : ((w >> 8) & 15);
            if (Q5) {
                const uint32_t h = ld2(qh + l);
                q0 += ((h >> sbi) & 1) << 4;
                q1 += ((h >> (8 + sbi)) & 1) << 4;
            }
            o[l >> 1] = pack2(d1 * (float)q0 - m1, d1 * (float)q1 - m1);
        }
    }
};
using DQ_Q4_K = DQ_K45<false>;
using DQ_Q5_K = DQ_K45<true>;

struct DQ_Q6_K {
    static constexpr int BE = 256, BB = 210;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 210;
        const int s8 = sb & 7, n = s8 >> 2, m = s8 & 3;
        const float d = ldh(bp + 208);
        const uint8_t* ql = bp + 64 * n + ((m & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + 32 * n;
        const int8_t* scl = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n);
        const int shl = (m >= 2) ? 4 : 0, shh = 2 * m;
#pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const uint32_t wl = ld2(ql + l), wh = ld2(qh + l);
            const int q0 = (int)(((wl >> shl) & 15) | (((wh >> shh) & 3) << 4)) - 32;
            const int q1 = (int)(((wl >> (8 + shl)) & 15) | (((wh >> (8 + shh)) & 3) << 4)) - 32;
            const float s0 = d * (float)scl[(l >> 4) + 2 * m], s1 = d * (float)scl[((l + 1) >> 4) + 2 * m];
            o[l >> 1] = pack2(s0 * (float)q0, s1 * (float)q1);
        }
    }
};

struct DQ_IQ4_XS {
    static constexpr int BE = 256, BB = 136;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 136;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint32_t sh = ld2(bp + 2);
        const int ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* q = bp + 8 + 16 * ib;
        float v[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t b = q[j];
            v[j] = dl * (float)kv_iq4nl_c[b & 15];
            v[16 + j] = dl * (float)kv_iq4nl_c[b >> 4];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = pack2(v[2 * i], v[2 * i + 1]);
    }
};

__device__ __forceinline__ float sgn_pm(uint32_t signs, int j) { return (signs >> j) & 1u ? -1.0f : 1.0f; }

struct DQ_IQ2_XXS {
    static constexpr int BE = 256, BB = 66;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 66;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint32_t a0 = ld4u(bp + 2 + 8 * ib), a1 = ld4u(bp + 2 + 8 * ib + 4);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = iq2xxs_grid_dev[(a0 >> (8 * l)) & 255];
            const uint32_t sg = ksigns_iq2xs_dev[(a1 >> (7 * l)) & 127];
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                o[4 * l + (j >> 1)] = pack2(db * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ2_XS {
    static constexpr int BE = 256, BB = 74;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 74;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint32_t scl = bp[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = d * (0.5f + (float)((l < 2) ? (scl & 15) : (scl >> 4))) * 0.25f;
            const uint32_t q = ld2(bp + 2 + 2 * (4 * ib + l));
            const unsigned long long g = iq2xs_grid_dev[q & 511];
            const uint32_t sg = ksigns_iq2xs_dev[q >> 9];
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                o[4 * l + (j >> 1)] = pack2(dl * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), dl * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ2_S {
    static constexpr int BE = 256, BB = 82;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 82;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint8_t* qs = bp + 2 + 4 * ib;
        const uint8_t* sgn = bp + 2 + 32 + 4 * ib;
        const uint32_t qh = bp[2 + 64 + ib];
        const uint32_t scl = bp[74 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = d * (0.5f + (float)((l < 2) ? (scl & 15) : (scl >> 4))) * 0.25f;
            const unsigned long long g = iq2s_grid_dev[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
            const uint32_t sg = sgn[l];
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                o[4 * l + (j >> 1)] = pack2(dl * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), dl * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ3_XXS {
    static constexpr int BE = 256, BB = 98;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 98;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint8_t* qs = bp + 2 + 8 * ib;
        const uint32_t aux = ld4u(bp + 2 + 64 + 4 * ib);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns_iq2xs_dev[(aux >> (7 * l)) & 127];
            const uint32_t g1 = iq3xxs_grid_dev[qs[2 * l]], g2 = iq3xxs_grid_dev[qs[2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                o[4 * l + (j >> 1)] = pack2(db * (float)((g1 >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g1 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
                o[4 * l + 2 + (j >> 1)] = pack2(db * (float)((g2 >> (8 * j)) & 255) * sgn_pm(sg, j + 4), db * (float)((g2 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 5));
            }
        }
    }
};

struct DQ_IQ3_S {
    static constexpr int BE = 256, BB = 110;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 110;
        const int s = sb & 7;
        const float d = ldh(bp);
        const uint8_t* qs = bp + 2 + 8 * s;
        const uint32_t qh = bp[66 + s];
        const uint8_t* sgn = bp + 74 + 4 * s;
        const float db = d * (float)(1 + 2 * ((bp[106 + (s >> 1)] >> (4 * (s & 1))) & 0xf));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid_dev[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid_dev[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            const uint32_t sg = sgn[l];
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                o[4 * l + (j >> 1)] = pack2(db * (float)((g1 >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g1 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
                o[4 * l + 2 + (j >> 1)] = pack2(db * (float)((g2 >> (8 * j)) & 255) * sgn_pm(sg, j + 4), db * (float)((g2 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 5));
            }
        }
    }
};

} // namespace pf
