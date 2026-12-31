// Device helpers of the batched prefill kernels: vector types, F16 / BF16 packing, and the dequantisation of weight rows to F16, 32 elements at a time.
// The values are those of src/core/quant/dequant.cpp (the ggml reference), rounded to F16.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "iq_tables_dev.h"

namespace pf {

typedef _Float16 f16;
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));   // for arrays of 16-byte values: a uint4 or a float4 that is only copied can end up in scratch memory
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
struct u4x2 { uint4 a, b; };   // 32 bytes

// With the exponential and the reciprocal of the hardware, which are right to one unit in the last place
__device__ __forceinline__ float sigm(float x) { return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(x * -1.44269504f)); }
__device__ __forceinline__ float silu_f(float x) { return x * sigm(x); }

__device__ __forceinline__ float h2f(uint32_t h) { return (float)__builtin_bit_cast(f16, (unsigned short)h); }
__device__ __forceinline__ unsigned short f2h_bits(float x) { return __builtin_bit_cast(unsigned short, (f16)x); }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return (uint32_t)f2h_bits(a) | ((uint32_t)f2h_bits(b) << 16); }
__device__ __forceinline__ unsigned short f2bf_bits(float x) {   // round to nearest even, as the CPU reference
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ uint32_t ld2(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }   // 16 and 32 bits at any address
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }
__device__ __forceinline__ float ldh(const uint8_t* p) { return h2f(ld2(p)); }

__device__ __forceinline__ half16 ld_frag(const f16* p) {   // 16 consecutive halves, 16-byte aligned
    u4x2 v;
    v.a = *reinterpret_cast<const uint4*>(p);
    v.b = *reinterpret_cast<const uint4*>(p + 8);
    return __builtin_bit_cast(half16, v);
}

// ---- dequantisation ----------------------------------------------------------------------------------------------------------------------------------------
// BE, BB: elements and bytes of a block (src/core/quant/blocks.h). The 32 elements of sub-block sb of the weight row rowp go to o[16], two halves a word, the lower element in the low half.
// load() issues the global loads and nothing else, conv() does the arithmetic, so that the caller can put work in between. The types whose values come from tables in memory (kDeferred = false) do all
// of it in load().
__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, int j) { return (w[j >> 2] >> (8 * (j & 3))) & 0xffu; }
__device__ __forceinline__ uint32_t half_of(const uint32_t* w, int l) { return (w[l >> 2] >> (8 * (l & 3))) & 0xffffu; }   // l even

struct DQ_Q8_0 {
    static constexpr int BE = 32, BB = 34;
    static constexpr bool kDeferred = true;
    struct Raw { uint32_t h, q[8]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)sb * BB;
        r.h = ld2(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.q[i] = ld4(bp + 2 + 4 * i);
    }
    // d q in F16: the halves 0x6400 + u are 1024 + u, with u = q + 128. The product of a byte and an F16 is exact in F32, so there is one rounding here as there
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
        const f16x2 d = __builtin_bit_cast(f16x2, r.h * 0x10001u), bias = {1152.0f16, 1152.0f16};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = r.q[i] ^ 0x80808080u;
            o[2 * i] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u)) - bias) * d);
            o[2 * i + 1] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u)) - bias) * d);
        }
    }
};

template <bool Q5>
struct DQ_K45 {
    static constexpr int BE = 256, BB = Q5 ? 176 : 144;
    static constexpr bool kDeferred = true;
    struct Raw { uint32_t dd, sc[3], qs[8], qh[Q5 ? 8 : 1]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * BB;
        r.dd = ld4(bp);
#pragma unroll
        for (int i = 0; i < 3; ++i) r.sc[i] = ld4(bp + 4 + 4 * i);
        const uint8_t* qs = bp + (Q5 ? 48 : 16) + 32 * ((sb & 7) >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.qs[i] = ld4(qs + 4 * i);
        if constexpr (Q5) {
#pragma unroll
            for (int i = 0; i < 8; ++i) r.qh[i] = ld4(bp + 16 + 4 * i);
        }
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int s = sb & 7, sh = 4 * (s & 1);
        const float d = h2f(r.dd & 0xffffu), dmin = h2f(r.dd >> 16);
        int sc, mn;   // 6 bits each, the sub-blocks 4 .. 7 with their upper bits in the bytes of 0 .. 3
        if (s < 4) { sc = byte_of(r.sc, s) & 63; mn = byte_of(r.sc, s + 4) & 63; }
        else { sc = (byte_of(r.sc, s + 4) & 0xF) | ((byte_of(r.sc, s - 4) >> 6) << 4); mn = (byte_of(r.sc, s + 4) >> 4) | ((byte_of(r.sc, s) >> 6) << 4); }
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t q = (r.qs[i] >> sh) & 0x0F0F0F0Fu;
            if constexpr (Q5) q |= ((r.qh[i] >> s) & 0x01010101u) << 4;
            o[2 * i] = pack2(d1 * (float)(q & 0xffu) - m1, d1 * (float)((q >> 8) & 0xffu) - m1);
            o[2 * i + 1] = pack2(d1 * (float)((q >> 16) & 0xffu) - m1, d1 * (float)(q >> 24) - m1);
        }
    }
};
using DQ_Q4_K = DQ_K45<false>;
using DQ_Q5_K = DQ_K45<true>;

struct DQ_Q6_K {
    static constexpr int BE = 256, BB = 210;
    static constexpr bool kDeferred = true;
    struct Raw { uint32_t ql[8], qh[8], sc, d; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * BB;
        const int n = (sb & 7) >> 2, m = sb & 3;
        r.d = ld2(bp + 208);
        const uint8_t* ql = bp + 64 * n + ((m & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + 32 * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) { r.ql[i] = ld4(ql + 4 * i); r.qh[i] = ld4(qh + 4 * i); }
        r.sc = ld2(bp + 192 + 8 * n + 2 * m);   // two int8 scales, 16 elements each
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int m = sb & 3, shl = m >= 2 ? 4 : 0, shh = 2 * m;
        const float d = h2f(r.d);
#pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const uint32_t wl = half_of(r.ql, l), wh = half_of(r.qh, l);
            const int q0 = (int)(((wl >> shl) & 15) | (((wh >> shh) & 3) << 4)) - 32;
            const int q1 = (int)(((wl >> (8 + shl)) & 15) | (((wh >> (8 + shh)) & 3) << 4)) - 32;
            const float s = d * (float)(int8_t)((r.sc >> (8 * (l >> 4))) & 0xff);
            o[l >> 1] = pack2(s * (float)q0, s * (float)q1);
        }
    }
};

__device__ __constant__ int8_t kv_iq4nl_c[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ uint32_t iq4nl_lut4(uint32_t idx) {   // the same table in four registers: four indices, one per byte -> four entries
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t m = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

struct DQ_IQ4_XS {
    static constexpr int BE = 256, BB = 136;
    static constexpr bool kDeferred = true;
    struct Raw { uint32_t hdr, sbyte, q[4]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * BB;
        const int ib = sb & 7;
        r.hdr = ld4(bp);
        r.sbyte = bp[4 + (ib >> 1)];
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = ld4(bp + 8 + 16 * ib + 4 * i);
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int ib = sb & 7;
        const int ls = ((r.sbyte >> (4 * (ib & 1))) & 0xF) | (((r.hdr >> (16 + 2 * ib)) & 3) << 4);
        const float dl = h2f(r.hdr & 0xffffu) * (float)(ls - 32);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t l4 = iq4nl_lut4(r.q[w] & 0x0F0F0F0Fu), h4 = iq4nl_lut4((r.q[w] >> 4) & 0x0F0F0F0Fu);
            o[2 * w] = pack2(dl * (float)(int8_t)(l4 & 0xff), dl * (float)(int8_t)((l4 >> 8) & 0xff));
            o[2 * w + 1] = pack2(dl * (float)(int8_t)((l4 >> 16) & 0xff), dl * (float)(int8_t)(l4 >> 24));
            o[8 + 2 * w] = pack2(dl * (float)(int8_t)(h4 & 0xff), dl * (float)(int8_t)((h4 >> 8) & 0xff));
            o[8 + 2 * w + 1] = pack2(dl * (float)(int8_t)((h4 >> 16) & 0xff), dl * (float)(int8_t)(h4 >> 24));
        }
    }
};

struct DQ_Table {   // base of the types that read tables
    static constexpr bool kDeferred = false;
    struct Raw { uint32_t o[16]; };
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = r.o[i];
    }
};
__device__ __forceinline__ float sgn_pm(uint32_t signs, int j) { return (signs >> j) & 1u ? -1.0f : 1.0f; }

struct DQ_IQ2_XXS : DQ_Table {
    static constexpr int BE = 256, BB = 66;
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 66;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint32_t a0 = ld4(bp + 2 + 8 * ib), a1 = ld4(bp + 2 + 8 * ib + 4);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = iq2xxs_grid_dev[(a0 >> (8 * l)) & 255];
            const uint32_t sg = ksigns_iq2xs_dev[(a1 >> (7 * l)) & 127];
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                r.o[4 * l + (j >> 1)] = pack2(db * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ2_XS : DQ_Table {
    static constexpr int BE = 256, BB = 74;
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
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
                r.o[4 * l + (j >> 1)] = pack2(dl * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), dl * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ2_S : DQ_Table {
    static constexpr int BE = 256, BB = 82;
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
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
                r.o[4 * l + (j >> 1)] = pack2(dl * (float)((g >> (8 * j)) & 255) * sgn_pm(sg, j), dl * (float)((g >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
        }
    }
};

struct DQ_IQ3_XXS : DQ_Table {
    static constexpr int BE = 256, BB = 98;
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 98;
        const int ib = sb & 7;
        const float d = ldh(bp);
        const uint8_t* qs = bp + 2 + 8 * ib;
        const uint32_t aux = ld4(bp + 2 + 64 + 4 * ib);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns_iq2xs_dev[(aux >> (7 * l)) & 127];
            const uint32_t g1 = iq3xxs_grid_dev[qs[2 * l]], g2 = iq3xxs_grid_dev[qs[2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                r.o[4 * l + (j >> 1)] = pack2(db * (float)((g1 >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g1 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
                r.o[4 * l + 2 + (j >> 1)] = pack2(db * (float)((g2 >> (8 * j)) & 255) * sgn_pm(sg, j + 4), db * (float)((g2 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 5));
            }
        }
    }
};

struct DQ_IQ3_S : DQ_Table {
    static constexpr int BE = 256, BB = 110;
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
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
                r.o[4 * l + (j >> 1)] = pack2(db * (float)((g1 >> (8 * j)) & 255) * sgn_pm(sg, j), db * (float)((g1 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 1));
                r.o[4 * l + 2 + (j >> 1)] = pack2(db * (float)((g2 >> (8 * j)) & 255) * sgn_pm(sg, j + 4), db * (float)((g2 >> (8 * (j + 1))) & 255) * sgn_pm(sg, j + 5));
            }
        }
    }
};

} // namespace pf
