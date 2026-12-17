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

// M6.4: the 16-entry IQ4_NL table held in four registers, looked up four nibbles at a time with v_perm_b32 (used by DQ_IQ4_XS_D; DQ_IQ4_XS indexes the
// __constant__ table per element). Identical values: same table entries.
__device__ __forceinline__ uint32_t iq4nl_lut4(uint32_t idx) {   // idx: four nibble indices in the low nibbles of its bytes -> four int8 table entries
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;   // {-127,-104,-83,-65}, {-49,-35,-22,-10}, {1,13,25,38}, {53,69,89,113}
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t m = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

// ---- M6.4: deferred dequantisation. Raw = the bytes deq32 reads for one 32-element sub-block, held in registers; load() issues only the global loads,
// conv() does the arithmetic of deq32 (identical operations and values). The GEMM main loop issues load() for tile k + 1 before the WMMAs of tile k and
// calls conv() after them, so the load latency is covered by the WMMAs of the same wave (deq32 waits for its loads before the WMMAs can start).
__device__ __forceinline__ uint32_t ldu32(const uint8_t* p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }   // unaligned-safe 32-bit load
__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, int j) { return (w[j >> 2] >> (8 * (j & 3))) & 0xffu; }
__device__ __forceinline__ uint32_t half_of(const uint32_t* w, int l) { return (w[l >> 2] >> (8 * (l & 3))) & 0xffffu; }   // l even

struct DQ_Q8_0_D {
    static constexpr int BE = 32, BB = 34;
    struct Raw { uint32_t h, q[8]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)sb * 34;
        r.h = ld2(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.q[i] = ldu32(bp + 2 + 4 * i);
    }
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
        const float d = h2f(r.h);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = half_of(r.q, 2 * i);
            o[i] = pack2(d * (float)(int8_t)(w & 0xff), d * (float)(int8_t)(w >> 8));
        }
    }
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) { Raw r; load(rowp, sb, r); conv(r, sb, o); }
};

template <bool Q5>
struct DQ_K45_D {
    static constexpr int BE = 256, BB = Q5 ? 176 : 144;
    struct Raw { uint32_t dd, sc[3], qs[8], qh[Q5 ? 8 : 1]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * BB;
        const int c = (sb & 7) >> 1;
        r.dd = ldu32(bp);
#pragma unroll
        for (int i = 0; i < 3; ++i) r.sc[i] = ldu32(bp + 4 + 4 * i);
        const uint8_t* qs = bp + (Q5 ? 48 : 16) + 32 * c;
#pragma unroll
        for (int i = 0; i < 8; ++i) r.qs[i] = ldu32(qs + 4 * i);
        if constexpr (Q5) {
#pragma unroll
            for (int i = 0; i < 8; ++i) r.qh[i] = ldu32(bp + 16 + 4 * i);
        }
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int sbi = sb & 7;
        const float d = h2f(r.dd & 0xffffu), dmin = h2f(r.dd >> 16);
        int sc, mn;   // get_scale_min_k4 on the 12 scale bytes
        if (sbi < 4) { sc = byte_of(r.sc, sbi) & 63; mn = byte_of(r.sc, sbi + 4) & 63; }
        else { sc = (byte_of(r.sc, sbi + 4) & 0xF) | ((byte_of(r.sc, sbi - 4) >> 6) << 4); mn = (byte_of(r.sc, sbi + 4) >> 4) | ((byte_of(r.sc, sbi) >> 6) << 4); }
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hi = sbi & 1;
#pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const uint32_t w = half_of(r.qs, l);
            int q0 = hi ? ((w >> 4) & 15) : (w & 15), q1 = hi ? ((w >> 12) & 15) : ((w >> 8) & 15);
            if constexpr (Q5) {
                const uint32_t h = half_of(r.qh, l);
                q0 += ((h >> sbi) & 1) << 4;
                q1 += ((h >> (8 + sbi)) & 1) << 4;
            }
            o[l >> 1] = pack2(d1 * (float)q0 - m1, d1 * (float)q1 - m1);
        }
    }
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) { Raw r; load(rowp, sb, r); conv(r, sb, o); }
};
using DQ_Q4_K_D = DQ_K45_D<false>;
using DQ_Q5_K_D = DQ_K45_D<true>;

// M6.7: the same loads and float arithmetic as DQ_K45_D, with the 4- and 5-bit values extracted four bytes at a time (one shift and mask per 32-bit word
// for the nibbles, one shift, mask and shift for the high bits) instead of per element with a lane select. Bit-identical: the integers q and the
// expression d1 * (float)q - m1 per element are unchanged.
template <bool Q5>
struct DQ_K45_E : DQ_K45_D<Q5> {
    using Raw = typename DQ_K45_D<Q5>::Raw;
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int sbi = sb & 7;
        const float d = h2f(r.dd & 0xffffu), dmin = h2f(r.dd >> 16);
        int sc, mn;
        if (sbi < 4) { sc = byte_of(r.sc, sbi) & 63; mn = byte_of(r.sc, sbi + 4) & 63; }
        else { sc = (byte_of(r.sc, sbi + 4) & 0xF) | ((byte_of(r.sc, sbi - 4) >> 6) << 4); mn = (byte_of(r.sc, sbi + 4) >> 4) | ((byte_of(r.sc, sbi) >> 6) << 4); }
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int sh = 4 * (sbi & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t q = (r.qs[i] >> sh) & 0x0F0F0F0Fu;
            if constexpr (Q5) q |= ((r.qh[i] >> sbi) & 0x01010101u) << 4;
            o[2 * i] = pack2(d1 * (float)(q & 0xffu) - m1, d1 * (float)((q >> 8) & 0xffu) - m1);
            o[2 * i + 1] = pack2(d1 * (float)((q >> 16) & 0xffu) - m1, d1 * (float)(q >> 24) - m1);
        }
    }
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) { Raw r; DQ_K45_D<Q5>::load(rowp, sb, r); conv(r, sb, o); }
};
using DQ_Q4_K_E = DQ_K45_E<false>;
using DQ_Q5_K_E = DQ_K45_E<true>;

struct DQ_Q6_K_D {
    static constexpr int BE = 256, BB = 210;
    struct Raw { uint32_t ql[8], qh[8], sc, d; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 210;
        const int s8 = sb & 7, n = s8 >> 2, m = s8 & 3;
        r.d = ld2(bp + 208);
        const uint8_t* ql = bp + 64 * n + ((m & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + 32 * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) { r.ql[i] = ldu32(ql + 4 * i); r.qh[i] = ldu32(qh + 4 * i); }
        r.sc = ld2(bp + 192 + 8 * n + 2 * m);   // the two int8 scales scl[2m], scl[2m + 1]
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int m = sb & 3;
        const float d = h2f(r.d);
        const int shl = (m >= 2) ? 4 : 0, shh = 2 * m;
#pragma unroll
        for (int l = 0; l < 32; l += 2) {
            const uint32_t wl = half_of(r.ql, l), wh = half_of(r.qh, l);
            const int q0 = (int)(((wl >> shl) & 15) | (((wh >> shh) & 3) << 4)) - 32;
            const int q1 = (int)(((wl >> (8 + shl)) & 15) | (((wh >> (8 + shh)) & 3) << 4)) - 32;
            const float s0 = d * (float)(int8_t)((r.sc >> (8 * (l >> 4))) & 0xff), s1 = d * (float)(int8_t)((r.sc >> (8 * ((l + 1) >> 4))) & 0xff);
            o[l >> 1] = pack2(s0 * (float)q0, s1 * (float)q1);
        }
    }
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) { Raw r; load(rowp, sb, r); conv(r, sb, o); }
};

struct DQ_IQ4_XS_D {
    static constexpr int BE = 256, BB = 136;
    struct Raw { uint32_t hdr, sbyte; uint32_t q[4]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
        const uint8_t* bp = rowp + (size_t)(sb >> 3) * 136;
        const int ib = sb & 7;
        r.hdr = ldu32(bp);
        r.sbyte = bp[4 + (ib >> 1)];
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = ldu32(bp + 8 + 16 * ib + 4 * i);
    }
    __device__ static void conv(const Raw& r, int sb, uint32_t* o) {
        const int ib = sb & 7;
        const float d = h2f(r.hdr & 0xffffu);
        const uint32_t sh = r.hdr >> 16;
        const int ls = ((r.sbyte >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t l4 = iq4nl_lut4(r.q[w] & 0x0F0F0F0Fu), h4 = iq4nl_lut4((r.q[w] >> 4) & 0x0F0F0F0Fu);
            o[2 * w] = pack2(dl * (float)(int8_t)(l4 & 0xff), dl * (float)(int8_t)((l4 >> 8) & 0xff));
            o[2 * w + 1] = pack2(dl * (float)(int8_t)((l4 >> 16) & 0xff), dl * (float)(int8_t)(l4 >> 24));
            o[8 + 2 * w] = pack2(dl * (float)(int8_t)(h4 & 0xff), dl * (float)(int8_t)((h4 >> 8) & 0xff));
            o[8 + 2 * w + 1] = pack2(dl * (float)(int8_t)((h4 >> 16) & 0xff), dl * (float)(int8_t)(h4 >> 24));
        }
    }
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) { Raw r; load(rowp, sb, r); conv(r, sb, o); }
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
