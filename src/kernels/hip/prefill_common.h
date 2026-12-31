// Device helpers of the batched prefill kernels: vector types, F16 / BF16 packing, and the dequantisation of weight rows to F16, 32 elements at a time.
// The values are those of src/core/quant/dequant.cpp (the ggml reference), rounded to F16.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>
#include <utility>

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

// ---- what the compiler does not do by itself ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fence() { asm volatile("" ::: "memory"); }   // keeps the compiler from loading operands long before their use, which costs registers
template <int N, class V> __device__ __forceinline__ void fence(V* v) {   // the same for values: v[0 .. N) are ready here, and what is made of them comes later
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+v"(v[i]) :: "memory");
}

// An address that is the same in the whole wave plus an offset of the lane: one vector register for all the addresses that share the offset; `more` goes into the instruction (up to 4095). The compiler finds
// this form only if the offset is a 32-bit value of the same basic block, hence here()
typedef uint8_t __attribute__((address_space(1))) GlobalByte;
template <class V, class T>
__device__ __forceinline__ V* at(T* base, uint32_t bytes, int more = 0) {
    asm("" : "+s"(base));
    return (V*)((GlobalByte*)(uint8_t*)base + bytes + more);
}
__device__ __forceinline__ void here(uint32_t& offset) { asm("" : "+v"(offset)); }
template <class... O> __device__ __forceinline__ void here(uint32_t& first, O&... rest) { here(first); here(rest...); }

// The number of the WGP that runs the thread, unique on the device
__device__ __forceinline__ int wgp_id() { return __builtin_amdgcn_s_getreg(23 | 10 << 6 | 10 << 11); }   // HW_ID1, bits 10 .. 20: WGP, shader array, shader engine

// f(0) .. f(N - 1), with constants for numbers
template <class F, int... I> __device__ __forceinline__ void each_of(F& f, std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> __device__ __forceinline__ void each(F f) { each_of(f, std::make_integer_sequence<int, N>{}); }

// The value of lane l ^ M (M < 16), l ^ 16
template <int M, class V> __device__ __forceinline__ V of_lane_xor(V v) { return __builtin_bit_cast(V, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + M, 0xf, 0xf, false)); }
__device__ __forceinline__ uint32_t of_lane_xor16(uint32_t v) {
    uint32_t any;   // what lanes without a source would get
    return __builtin_amdgcn_permlanex16(any, v, 0x76543210u, 0xfedcba98u, false, false);
}

__device__ __forceinline__ float sum16(float v) {   // over the lanes 0 .. 15 or 16 .. 31
    v += of_lane_xor<8>(v);
    v += of_lane_xor<4>(v);
    v += of_lane_xor<2>(v);
    return v + of_lane_xor<1>(v);
}
__device__ __forceinline__ float sum32(float v) { v = sum16(v); return v + __builtin_bit_cast(float, of_lane_xor16(__builtin_bit_cast(uint32_t, v))); }

// ---- dequantisation ----------------------------------------------------------------------------------------------------------------------------------------
// BE, BB: elements and bytes of a block (src/core/quant/blocks.h). The 32 elements of sub-block sb of the weight row rowp go to o[16], two halves a word, the lower element in the low half.
// load() issues the global loads and nothing else, conv() does the arithmetic, so that the caller can put work in between. The types whose values come from tables in memory (kDeferred = false) do all
// of it in load().
__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, int j) { return (w[j >> 2] >> (8 * (j & 3))) & 0xffu; }

// The types with packed integers are unpacked four values at a time, as the bytes of a word. The half 0x00uu is the subnormal F16 number u 2^-24, and an instruction that takes halves and gives a half calculates
// exactly in between. So the last step, s u + c, is one instruction per value and rounds once.
struct Line {
    float s, c;
    __device__ __forceinline__ Line(float scale, float offset) : s(scale * 0x1p24f), c(offset) {}
    __device__ __forceinline__ void operator()(uint32_t u, uint32_t* o) const {   // four values
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const f16x2 h = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, u, i ? 0x0c030c02u : 0x0c010c00u));
            o[i] = pack2(__builtin_fmaf((float)h.x, s, c), __builtin_fmaf((float)h.y, s, c));
        }
    }
};
__device__ __forceinline__ uint32_t choose(uint32_t mask, uint32_t a, uint32_t b) { return (a & mask) | (b & ~mask); }
// The low four bits of the bytes of lo, and above them the bits of hi from position n on
__device__ __forceinline__ uint32_t join(uint32_t lo, uint32_t hi, int n) { return choose(0x0F0F0F0Fu, lo, __builtin_amdgcn_alignbit(hi, hi, (uint32_t)(n - 4) & 31u)); }

// The 16 bytes u as the halves 1024 + u: the half 0x6400 + u is that number. top: the upper bytes of the even and of the odd ones; 0xe4 for 0x64 makes it -1024 - u
__device__ __forceinline__ void halves_of(u32x4 u, uint32_t* o, uint32_t top = 0x6464u) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { o[2 * i] = __builtin_amdgcn_perm(top, u[i], 0x05010400u); o[2 * i + 1] = __builtin_amdgcn_perm(top, u[i], 0x05030402u); }
}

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
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
        const float d = h2f(r.h);
        const Line f(d, -128.0f * d);
#pragma unroll
        for (int i = 0; i < 8; ++i) f(r.q[i] ^ 0x80808080u, o + 2 * i);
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
        const Line f(d * (float)sc, -dmin * (float)mn);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = r.qs[i] >> sh;
            if constexpr (Q5) f(join(q, r.qh[i], s) & 0x1F1F1F1Fu, o + 2 * i);
            else f(q & 0x0F0F0F0Fu, o + 2 * i);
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
        const int m = sb & 3;
        const float d = h2f(r.d), s0 = d * (float)(int8_t)r.sc, s1 = d * (float)(int8_t)(r.sc >> 8);
        const Line f[2] = {{s0, -32.0f * s0}, {s1, -32.0f * s1}};
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i >> 2](join(r.ql[i] >> (m & 2 ? 4 : 0), r.qh[i], 2 * m) & 0x3F3F3F3Fu, o + 2 * i);
    }
};

__device__ __constant__ constexpr int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// A table of 16 bytes in four registers. v_perm_b32 picks each byte of its result out of eight. An index beyond them gives a constant: the sign of byte 1, 3, 5 or 7 in all bits for 8 .. 11, 0 for 12 and 0xff
// from 13 on. So the entry i is entry(0, i) ^ entry(1, i ^ 8), if the constant that the one half gives is already in the entries of the other one.
struct Table16 {
    uint8_t t[2][8];
    constexpr uint8_t entry(int half, int i) const { return i < 8 ? t[half][i] : i < 12 ? (t[half][2 * i - 15] & 0x80 ? 0xff : 0) : i == 12 ? 0 : 0xff; }
    constexpr uint32_t word(int half, int w) const { return t[half][4 * w] | t[half][4 * w + 1] << 8 | t[half][4 * w + 2] << 16 | (uint32_t)t[half][4 * w + 3] << 24; }
};
constexpr Table16 iq4_table() {   // of the values + 128
    Table16 x{};
    for (int round = 0; round < 4; ++round)   // a constant depends on a sign in the other half, which depends on another constant
        for (int i = 0; i < 16; ++i) x.t[i >> 3][i & 7] = (uint8_t)(kIq4Values[i] + 128) ^ x.entry(i >> 3 ^ 1, (i & 7) + 8);
    return x;
}
constexpr bool right(const Table16& x) {
    for (int i = 0; i < 16; ++i)
        if ((x.entry(0, i) ^ x.entry(1, i ^ 8)) != kIq4Values[i] + 128) return false;
    return true;
}
static_assert(right(iq4_table()));
__device__ __forceinline__ uint32_t iq4_bytes(uint32_t idx) {   // four indices, one per byte -> the values + 128
    constexpr Table16 x = iq4_table();
    constexpr uint32_t a0 = x.word(0, 0), a1 = x.word(0, 1), b0 = x.word(1, 0), b1 = x.word(1, 1);
    return __builtin_amdgcn_perm(a1, a0, idx) ^ __builtin_amdgcn_perm(b1, b0, idx ^ 0x08080808u);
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
        const Line f(dl, -128.0f * dl);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            f(iq4_bytes(r.q[w] & 0x0F0F0F0Fu), o + 2 * w);
            f(iq4_bytes((r.q[w] >> 4) & 0x0F0F0F0Fu), o + 8 + 2 * w);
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
