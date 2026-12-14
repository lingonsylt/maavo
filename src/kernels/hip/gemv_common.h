// Decode-path quantized GEMV: shared device code (M3.1).
//
//   y[n][row] = sum_col W[row][col] * x[n][col],   n < N <= 8 tokens, F32 accumulation, F32 output.
//
// W is in raw GGUF block layout (pack v0 copies GGUF blocks unchanged; no padding between
// blocks or rows). Nothing here assumes more than 2-byte alignment of a block: the hardware
// handles unaligned global loads and a loader's alignment is measured, not assumed (see
// docs/reports/task_m3.1_report.md).
//
// Activation format (written by quantize_x.hip, per token): x is quantized per 32-element block
// to TWO int8 terms (M2.4): hi = rint(x/d1), d1 = amax/127; residual r = x - hi*d1,
// lo = rint(r/d2), d2 = rmax/127 (about 15 bits in total). Each term has its own scale and the
// integer sums of its first and second 16 elements (needed by the K-quant "min" terms and the
// Q6_K -32 offset). Term t of token n is stored as "virtual token" 2n+t of the xq / xm arrays.
// dot = d_w * (d1*dot4(w,hi) + d2*dot4(w,lo)), exact int32 accumulation inside each term; the
// integer path uses v_dot4_i32_iu8 (__builtin_amdgcn_sudot4). `terms` = 1 reads only the hi
// terms (the single-term M3.1 format, kept as a runtime A/B switch); the lo array is then unused.
//
// Lane mapping: a "row slot" of LROW lanes works on one row; LPB lanes share one weight block;
// a wave holds 32/LROW row slots; each slot processes RPW rows with the same x registers;
// KS waves can split the columns of the same rows (LDS reduction at the end).
//
// Tables of the IQ formats: MIT, the ggml authors (see iq_tables_dev.h).
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "tid.h"

#include "core/quant/blocks.h"

namespace maavo_dev {

typedef unsigned u32x4 __attribute__((ext_vector_type(4), aligned(1), may_alias));
typedef unsigned u32x2 __attribute__((ext_vector_type(2), aligned(1), may_alias));
typedef unsigned u32u __attribute__((aligned(1), may_alias));
typedef unsigned short u16u __attribute__((aligned(1), may_alias));

__device__ __forceinline__ u32x4 ld16(const void* p) { return *reinterpret_cast<const u32x4*>(p); }
// activation loads (M3.5): the activation arrays are 16 byte (data) / 8 byte (XMeta) aligned, so these can be single b128 / b64 accesses
// also from LDS (ds_read_b128); the weight loads above stay byte-aligned.
typedef unsigned u32x4a __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef unsigned u32x2a __attribute__((ext_vector_type(2), aligned(8), may_alias));
__device__ __forceinline__ u32x4 ldx16(const void* p) { return *reinterpret_cast<const u32x4a*>(p); }
__device__ __forceinline__ u32x2 ldx8(const void* p) { return *reinterpret_cast<const u32x2a*>(p); }
// weight loads: M3.3 experiment, non-temporal (streaming) hint so the weight stream does not evict hot lines from L2
#ifndef MAAVO_NT_W
#define MAAVO_NT_W 0
#endif
__device__ __forceinline__ u32x4 ldw16(const void* p) {
    if constexpr (MAAVO_NT_W) return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    else return *reinterpret_cast<const u32x4*>(p);
}
__device__ __forceinline__ u32x2 ldw8(const void* p) {
    if constexpr (MAAVO_NT_W) return __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    else return *reinterpret_cast<const u32x2*>(p);
}
__device__ __forceinline__ u32x2 ld8(const void* p) { return *reinterpret_cast<const u32x2*>(p); }
__device__ __forceinline__ unsigned ld4(const void* p) { return *reinterpret_cast<const u32u*>(p); }
__device__ __forceinline__ unsigned ld2(const void* p) { return *reinterpret_cast<const u16u*>(p); }

// 8 bytes per 32-element activation block.
struct XMeta {
    float d;
    int16_t s0;   // sum of q[0..15]
    int16_t s1;   // sum of q[16..31]
};
static_assert(sizeof(XMeta) == 8, "XMeta");

struct GemvParams {
    const uint8_t* w;       // weights, raw GGUF blocks, rows contiguous
    const int8_t* xq;       // [ntok][2 terms][cols] int8
    const XMeta* xm;        // [ntok][2 terms][cols/32]
    float* y;               // [ntok][y_stride]; element (n,row) at y[n*y_stride+row]
    size_t row_bytes;
    int rows;
    int cols;
    int ntok;               // tokens present (<= N of the instantiation)
    int y_stride;
    int lrow_log2;          // log2(lanes per row slot): 2..5
    int terms;              // activation terms read: 2 (default) or 1 (A/B)
};

// ---- small helpers ---------------------------------------------------------------------------

// signed x signed
__device__ __forceinline__ int sdot4(unsigned a, unsigned b, int c) {
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
// a: unsigned bytes, b: signed bytes
__device__ __forceinline__ int udot4(unsigned a, unsigned b, int c) {
    return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);
}
__device__ __forceinline__ float h2f(unsigned h16) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)h16);
}
__device__ __forceinline__ int as_i(float v) { return __builtin_bit_cast(int, v); }
__device__ __forceinline__ float as_f(int v) { return __builtin_bit_cast(float, v); }

// lane ^ M within 32 lanes (M < 16: DPP row_xmask, VALU speed; M == 16: ds_swizzle)
template <int M>
__device__ __forceinline__ float xor_shuf(float v) {
    if constexpr (M < 16) {
        return as_f(__builtin_amdgcn_update_dpp(0, as_i(v), 0x160 + M, 0xF, 0xF, false));
    } else {
        return as_f(__builtin_amdgcn_ds_swizzle(as_i(v), (M << 10) | 0x1F));
    }
}

// Sum over the lanes of a row slot (2^lrow_log2 lanes, aligned). Uniform branches.
template <int NA>
__device__ __forceinline__ void reduce_slot(float (&a)[NA], int lrow_log2) {
    if (lrow_log2 > 0) {
#pragma unroll
        for (int i = 0; i < NA; ++i) a[i] += xor_shuf<1>(a[i]);
    }
    if (lrow_log2 > 1) {
#pragma unroll
        for (int i = 0; i < NA; ++i) a[i] += xor_shuf<2>(a[i]);
    }
    if (lrow_log2 > 2) {
#pragma unroll
        for (int i = 0; i < NA; ++i) a[i] += xor_shuf<4>(a[i]);
    }
    if (lrow_log2 > 3) {
#pragma unroll
        for (int i = 0; i < NA; ++i) a[i] += xor_shuf<8>(a[i]);
    }
    if (lrow_log2 > 4) {
#pragma unroll
        for (int i = 0; i < NA; ++i) a[i] += xor_shuf<16>(a[i]);
    }
}

__device__ __forceinline__ XMeta ld_meta(const XMeta* xm, int tn, int nblk32, int blk32) {
    u32x2 v = ldx8(xm + (size_t)tn * nblk32 + blk32);
    XMeta m;
    m.d = as_f((int)v.x);
    m.s0 = (int16_t)(v.y & 0xFFFFu);
    m.s1 = (int16_t)(v.y >> 16);
    return m;
}

__device__ __forceinline__ int dot16s(const u32x4& w, const u32x4& x, int c) {
    c = sdot4(w.x, x.x, c);
    c = sdot4(w.y, x.y, c);
    c = sdot4(w.z, x.z, c);
    c = sdot4(w.w, x.w, c);
    return c;
}
__device__ __forceinline__ int dot16u(const u32x4& w, const u32x4& x, int c) {
    c = udot4(w.x, x.x, c);
    c = udot4(w.y, x.y, c);
    c = udot4(w.z, x.z, c);
    c = udot4(w.w, x.w, c);
    return c;
}

// =================================================================================================
// Type policies. Each one defines:
//   BE (elements per block), BB (bytes per block), LPB (lanes sharing a block), LDS_BYTES, init_lds()
//   W  load_w(block pointer, sub)                         (sub = lane index within the block, < LPB)
//   X  load_x(...)  per token                              (activations of this lane for block blk)
//   dot(W, X, acc)                                         (acc += this lane's share of the block)
// =================================================================================================

// ---- Q8_0: 32 elements, 34 B, two lanes per block (16 elements each) ------------------------------
struct PolQ8_0 {
    static constexpr int BE = 32, BB = 34, LPB = 2, LDS_BYTES = 0;
    struct W { u32x4 q; float d; };
    struct X { u32x4 q; float d; };
    __device__ static void init_lds(char*) {}
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        w.q = ldw16(bp + 2 + 16 * sub);
        w.d = h2f(ld2(bp));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        x.q = ldx16(xq + (size_t)tn * cols + blk * 32 + 16 * sub);
        x.d = ld_meta(xm, tn, cols >> 5, blk).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char*) {
        int a = dot16s(w.q, x.q, 0);
        acc += (float)a * (w.d * x.d);
    }
};

// ---- Q4_K / Q5_K: 256 elements, eight lanes per block -----------------------------------------------
// lane j: chunk c = j>>1 (64 elements), half p = j&1 (16 of the 32 positions).
// low nibbles -> elements 64c+16p+i (sub-block 2c), high nibbles -> 64c+32+16p+i (sub-block 2c+1).
template <bool Q5>
struct PolK45 {
    static constexpr int BE = 256, BB = Q5 ? 176 : 144, LPB = 8, LDS_BYTES = 0;
    struct W {
        u32x4 q;        // qs chunk
        u32x4 h;        // qh chunk (Q5 only)
        float d, dmin;
        float sc_lo, sc_hi, m_lo, m_hi;
        int c;
    };
    struct X {
        u32x4 lo, hi;
        float dxl, dxh;
        int sl, sh;     // sums of the 16 elements of this lane's half
    };
    __device__ static void init_lds(char*) {}
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        const int c = sub >> 1;
        w.c = c;
        const u32x4 hd = ldw16(bp);
        w.d = h2f(hd.x & 0xFFFFu);
        w.dmin = h2f(hd.x >> 16);
        const unsigned u0 = hd.y, u1 = hd.z, u2 = hd.w;
        const unsigned t0 = u0 & 0x3f3f3f3fu;
        const unsigned t1 = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const unsigned t2 = u1 & 0x3f3f3f3fu;
        const unsigned t3 = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const unsigned scw = (c < 2) ? t0 : t1;
        const unsigned mnw = (c < 2) ? t2 : t3;
        const int sh = 16 * (c & 1);
        const unsigned sp = scw >> sh, mp = mnw >> sh;
        w.sc_lo = (float)(sp & 0xFF);
        w.sc_hi = (float)((sp >> 8) & 0xFF);
        w.m_lo = (float)(mp & 0xFF);
        w.m_hi = (float)((mp >> 8) & 0xFF);
        if constexpr (Q5) {
            w.q = ldw16(bp + 48 + 16 * sub);
            w.h = ldw16(bp + 16 + 16 * (sub & 1));
        } else {
            w.q = ldw16(bp + 16 + 16 * sub);
            w.h = w.q;
        }
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int c = sub >> 1, p = sub & 1;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 64 * c + 16 * p;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 32);
        const XMeta ml = ld_meta(xm, tn, cols >> 5, blk * 8 + 2 * c);
        const XMeta mh = ld_meta(xm, tn, cols >> 5, blk * 8 + 2 * c + 1);
        x.dxl = ml.d;
        x.dxh = mh.d;
        x.sl = p ? ml.s1 : ml.s0;
        x.sh = p ? mh.s1 : mh.s0;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char*) {
        u32x4 lo, hi;
        if constexpr (Q5) {
            const int c = w.c;
            lo.x = (w.q.x & 0x0f0f0f0fu) | (((w.h.x >> (2 * c)) & 0x01010101u) << 4);
            lo.y = (w.q.y & 0x0f0f0f0fu) | (((w.h.y >> (2 * c)) & 0x01010101u) << 4);
            lo.z = (w.q.z & 0x0f0f0f0fu) | (((w.h.z >> (2 * c)) & 0x01010101u) << 4);
            lo.w = (w.q.w & 0x0f0f0f0fu) | (((w.h.w >> (2 * c)) & 0x01010101u) << 4);
            hi.x = ((w.q.x >> 4) & 0x0f0f0f0fu) | (((w.h.x >> (2 * c + 1)) & 0x01010101u) << 4);
            hi.y = ((w.q.y >> 4) & 0x0f0f0f0fu) | (((w.h.y >> (2 * c + 1)) & 0x01010101u) << 4);
            hi.z = ((w.q.z >> 4) & 0x0f0f0f0fu) | (((w.h.z >> (2 * c + 1)) & 0x01010101u) << 4);
            hi.w = ((w.q.w >> 4) & 0x0f0f0f0fu) | (((w.h.w >> (2 * c + 1)) & 0x01010101u) << 4);
        } else {
            lo.x = w.q.x & 0x0f0f0f0fu; lo.y = w.q.y & 0x0f0f0f0fu;
            lo.z = w.q.z & 0x0f0f0f0fu; lo.w = w.q.w & 0x0f0f0f0fu;
            hi.x = (w.q.x >> 4) & 0x0f0f0f0fu; hi.y = (w.q.y >> 4) & 0x0f0f0f0fu;
            hi.z = (w.q.z >> 4) & 0x0f0f0f0fu; hi.w = (w.q.w >> 4) & 0x0f0f0f0fu;
        }
        const int dl = dot16u(lo, x.lo, 0);
        const int dh = dot16u(hi, x.hi, 0);
        const float fl = w.d * x.dxl, fh = w.d * x.dxh;
        const float gl = w.dmin * x.dxl, gh = w.dmin * x.dxh;
        acc += fl * w.sc_lo * (float)dl - gl * w.m_lo * (float)x.sl
             + fh * w.sc_hi * (float)dh - gh * w.m_hi * (float)x.sh;
    }
};
using PolQ4_K = PolK45<false>;
using PolQ5_K = PolK45<true>;

// ---- Q6_K: 256 elements, 210 B, four lanes per block --------------------------------------------------
// lane j: n = j>>1 (128-element half), is = j&1 (16 of the 32 positions l of each of 4 outputs).
// outputs m=0..3 are elements 128n + 32m + 16is + i, in 32-blocks 4n+m.
struct PolQ6_K {
    static constexpr int BE = 256, BB = 210, LPB = 4, LDS_BYTES = 0;
    struct W {
        u32x4 qa, qb, qh;
        unsigned sc;    // scales sc[8n+is+2m] for m=0..3 in bytes 0..3 (signed int8)
        float d;
    };
    struct X {
        u32x4 q[4];
        float d[4];
        int s[4];
    };
    __device__ static void init_lds(char*) {}
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        const int n = sub >> 1, is = sub & 1;
        w.qa = ldw16(bp + 64 * n + 16 * is);
        w.qb = ldw16(bp + 64 * n + 32 + 16 * is);
        w.qh = ldw16(bp + 128 + 32 * n + 16 * is);
        const u32x2 s8 = ldw8(bp + 192 + 8 * n);   // bytes sc[8n .. 8n+7]
        // want bytes is, is+2, is+4, is+6
        const unsigned lo = s8.x >> (8 * is), hi = s8.y >> (8 * is);
        w.sc = (lo & 0xFFu) | (((lo >> 16) & 0xFFu) << 8) | ((hi & 0xFFu) << 16) | (((hi >> 16) & 0xFFu) << 24);
        w.d = h2f(ld2(bp + 208));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int n = sub >> 1, is = sub & 1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            x.q[m] = ldx16(xq + (size_t)tn * cols + blk * 256 + 128 * n + 32 * m + 16 * is);
            const XMeta mm = ld_meta(xm, tn, cols >> 5, blk * 8 + 4 * n + m);
            x.d[m] = mm.d;
            x.s[m] = is ? mm.s1 : mm.s0;
        }
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char*) {
        int d4[4] = {0, 0, 0, 0};
        {
            const unsigned a[4] = {w.qa.x, w.qa.y, w.qa.z, w.qa.w};
            const unsigned b[4] = {w.qb.x, w.qb.y, w.qb.z, w.qb.w};
            const unsigned h[4] = {w.qh.x, w.qh.y, w.qh.z, w.qh.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned q1 = (a[k] & 0x0f0f0f0fu) | ((h[k] & 0x03030303u) << 4);
                const unsigned q2 = (b[k] & 0x0f0f0f0fu) | (((h[k] >> 2) & 0x03030303u) << 4);
                const unsigned q3 = ((a[k] >> 4) & 0x0f0f0f0fu) | (((h[k] >> 4) & 0x03030303u) << 4);
                const unsigned q4 = ((b[k] >> 4) & 0x0f0f0f0fu) | (((h[k] >> 6) & 0x03030303u) << 4);
                const unsigned xk0 = k == 0 ? x.q[0].x : k == 1 ? x.q[0].y : k == 2 ? x.q[0].z : x.q[0].w;
                const unsigned xk1 = k == 0 ? x.q[1].x : k == 1 ? x.q[1].y : k == 2 ? x.q[1].z : x.q[1].w;
                const unsigned xk2 = k == 0 ? x.q[2].x : k == 1 ? x.q[2].y : k == 2 ? x.q[2].z : x.q[2].w;
                const unsigned xk3 = k == 0 ? x.q[3].x : k == 1 ? x.q[3].y : k == 2 ? x.q[3].z : x.q[3].w;
                d4[0] = udot4(q1, xk0, d4[0]);
                d4[1] = udot4(q2, xk1, d4[1]);
                d4[2] = udot4(q3, xk2, d4[2]);
                d4[3] = udot4(q4, xk3, d4[3]);
            }
        }
        float r = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int sc = (int)(int8_t)((w.sc >> (8 * m)) & 0xFFu);
            r += (float)(sc * (d4[m] - 32 * x.s[m])) * x.d[m];
        }
        acc += w.d * r;
    }
};

// ---- IQ4_XS: 256 elements, 136 B, eight lanes per block (one 32-element sub-block each) -------------
struct PolIQ4_XS {
    static constexpr int BE = 256, BB = 136, LPB = 8, LDS_BYTES = 0;
    struct W { u32x4 q; float dl; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char*) {}
    // kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}, 4 int8 per word
    __device__ static unsigned lut(unsigned q4) {
        constexpr unsigned T0 = 0xbfad9881u, T1 = 0xf6eaddcfu, T2 = 0x26190d01u, T3 = 0x71594535u;
        const unsigned sel = q4 & 0x07070707u;
        const unsigned a = __builtin_amdgcn_perm(T1, T0, sel);
        const unsigned b = __builtin_amdgcn_perm(T3, T2, sel);
        const unsigned m = ((q4 >> 3) & 0x01010101u) * 0xFFu;
        return (a & ~m) | (b & m);
    }
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        const u32x2 hd = ldw8(bp);
        const unsigned ls = ((hd.y >> (8 * (sub >> 1) + 4 * (sub & 1))) & 0xFu) |
                            ((((hd.x >> 16) >> (2 * sub)) & 3u) << 4);
        w.dl = h2f(hd.x & 0xFFFFu) * (float)((int)ls - 32);
        w.q = ldw16(bp + 8 + 16 * sub);
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char*) {
        int a = 0;
        a = sdot4(lut(w.q.x & 0x0f0f0f0fu), x.lo.x, a);
        a = sdot4(lut(w.q.y & 0x0f0f0f0fu), x.lo.y, a);
        a = sdot4(lut(w.q.z & 0x0f0f0f0fu), x.lo.z, a);
        a = sdot4(lut(w.q.w & 0x0f0f0f0fu), x.lo.w, a);
        a = sdot4(lut((w.q.x >> 4) & 0x0f0f0f0fu), x.hi.x, a);
        a = sdot4(lut((w.q.y >> 4) & 0x0f0f0f0fu), x.hi.y, a);
        a = sdot4(lut((w.q.z >> 4) & 0x0f0f0f0fu), x.hi.z, a);
        a = sdot4(lut((w.q.w >> 4) & 0x0f0f0f0fu), x.hi.w, a);
        acc += (float)a * (w.dl * x.d);
    }
};

// ---- IQ3_XXS / IQ2_XXS: 256 elements, eight lanes per block (one 32-element group each) ---------------
// Tables live in LDS (filled once per workgroup): grid + a 128-entry table of 8-byte sign masks
// (byte j = 0xFF if sign bit j is set). A signed weight word is (g ^ m) + (m & 0x01010101); the grid
// bytes are never 0 (IQ3: 4..62, IQ2: 8, 25, 43), so the +1 never carries between bytes.
__device__ __forceinline__ unsigned sign_apply(unsigned g, unsigned m) { return (g ^ m) + (m & 0x01010101u); }

struct PolIQ3_XXS {
    static constexpr int BE = 256, BB = 98, LPB = 8, LDS_BYTES = 256 * 4 + 128 * 8;
    struct W { u32x2 idx; unsigned aux; float d; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char* lds);
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        w.idx = ldw8(bp + 2 + 8 * sub);
        w.aux = ld4(bp + 66 + 4 * sub);
        w.d = h2f(ld2(bp));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char* lds) {
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 1024);
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? w.idx.x : w.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned g1 = grid[(word >> sh) & 0xFFu];
            const unsigned g2 = grid[(word >> (sh + 8)) & 0xFFu];
            const unsigned long long m = smask[(w.aux >> (7 * l)) & 127u];
            a = sdot4(sign_apply(g1, (unsigned)m), xw[2 * l], a);
            a = sdot4(sign_apply(g2, (unsigned)(m >> 32)), xw[2 * l + 1], a);
        }
        const float db = w.d * (0.5f + (float)(w.aux >> 28)) * 0.5f;
        acc += (float)a * (db * x.d);
    }
};

// ---- IQ3_S: 256 elements, 110 B (d, qs[64], qh[8], signs[32], scales[4]), eight lanes per block (one 32-element group each) ----
// LDS: 512-entry grid (4 bytes each, values 1..15 odd) + 256-entry table of 8-byte sign masks indexed by the plain sign byte.
struct PolIQ3_S {
    static constexpr int BE = 256, BB = 110, LPB = 8, LDS_BYTES = 512 * 4 + 256 * 8;
    struct W { u32x2 idx; unsigned qh, sg; float db; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char* lds);
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        w.idx = ldw8(bp + 2 + 8 * sub);
        w.qh = bp[66 + sub];
        w.sg = ld4(bp + 74 + 4 * sub);
        w.db = h2f(ld2(bp)) * (float)(1 + 2 * (int)((bp[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char* lds) {
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? w.idx.x : w.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned g1 = grid[((word >> sh) & 0xFFu) | ((w.qh << (8 - 2 * l)) & 256u)];
            const unsigned g2 = grid[((word >> (sh + 8)) & 0xFFu) | ((w.qh << (7 - 2 * l)) & 256u)];
            const unsigned long long m = smask[(w.sg >> (8 * l)) & 255u];
            a = sdot4(sign_apply(g1, (unsigned)m), xw[2 * l], a);
            a = sdot4(sign_apply(g2, (unsigned)(m >> 32)), xw[2 * l + 1], a);
        }
        acc += (float)a * (w.db * x.d);
    }
};

struct PolIQ2_XXS {
    static constexpr int BE = 256, BB = 66, LPB = 8, LDS_BYTES = 256 * 8 + 128 * 8;
    struct W { unsigned aux0, aux1; float d; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char* lds);
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        const u32x2 a = ldw8(bp + 2 + 8 * sub);
        w.aux0 = a.x;
        w.aux1 = a.y;
        w.d = h2f(ld2(bp));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char* lds) {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = grid[(w.aux0 >> (8 * l)) & 0xFFu];
            const unsigned long long m = smask[(w.aux1 >> (7 * l)) & 127u];
            a = sdot4(sign_apply((unsigned)g, (unsigned)m), xw[2 * l], a);
            a = sdot4(sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32)), xw[2 * l + 1], a);
        }
        const float db = w.d * (0.5f + (float)(w.aux1 >> 28)) * 0.25f;
        acc += (float)a * (db * x.d);
    }
};

// ---- IQ2_XS: 256 elements, 74 B (d, qs u16[32], scales u8[8]); lane = one 32-element group -------------
// q16 = 9-bit grid index (512 grids of 8 bytes) | 7-bit sign index (ksigns_iq2xs); per-group scales are 4-bit.
struct PolIQ2_XS {
    static constexpr int BE = 256, BB = 74, LPB = 8, LDS_BYTES = 512 * 8 + 128 * 8;
    struct W { u32x2 q; unsigned sc; float d; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char* lds);
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        w.q = ldw8(bp + 2 + 8 * sub);
        w.sc = bp[66 + sub];
        w.d = h2f(ld2(bp));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char* lds) {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 4096);
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? w.q.x : w.q.y;
            const unsigned q = (word >> (16 * (l & 1))) & 0xFFFFu;
            const unsigned long long g = grid[q & 511u];
            const unsigned long long m = smask[q >> 9];
            int& a = l < 2 ? a0 : a1;
            a = sdot4(sign_apply((unsigned)g, (unsigned)m), xw[2 * l], a);
            a = sdot4(sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32)), xw[2 * l + 1], a);
        }
        const float db0 = w.d * (0.5f + (float)(w.sc & 0xFu)) * 0.25f;
        const float db1 = w.d * (0.5f + (float)(w.sc >> 4)) * 0.25f;
        acc += ((float)a0 * db0 + (float)a1 * db1) * x.d;
    }
};

// ---- IQ2_S: 256 elements, 82 B (d, qs u8[64] = 32 grid-low bytes + 32 sign bytes, qh u8[8], scales u8[8]) -------
// grid index = qs[l] | 2 bits of qh (1024 grids); the sign byte is an explicit per-element mask.
__device__ __forceinline__ unsigned spread4(unsigned x) { return ((x * 0x00204081u) & 0x01010101u) * 0xFFu; }
struct PolIQ2_S {
    static constexpr int BE = 256, BB = 82, LPB = 8, LDS_BYTES = 1024 * 8;
    struct W { unsigned qs, sg, qh, sc; float d; };
    struct X { u32x4 lo, hi; float d; };
    __device__ static void init_lds(char* lds);
    __device__ static W load_w(const uint8_t* bp, int sub) {
        W w;
        w.qs = ld4(bp + 2 + 4 * sub);
        w.sg = ld4(bp + 34 + 4 * sub);
        w.qh = bp[66 + sub];
        w.sc = bp[74 + sub];
        w.d = h2f(ld2(bp));
        return w;
    }
    __device__ static X load_x(const int8_t* xq, const XMeta* xm, int cols, int tn, int blk, int sub) {
        X x;
        const int8_t* xp = xq + (size_t)tn * cols + blk * 256 + 32 * sub;
        x.lo = ldx16(xp);
        x.hi = ldx16(xp + 16);
        x.d = ld_meta(xm, tn, cols >> 5, blk * 8 + sub).d;
        return x;
    }
    __device__ static void dot(const W& w, const X& x, float& acc, const char* lds) {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned idx = ((w.qs >> (8 * l)) & 0xFFu) | ((w.qh << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = grid[idx];
            const unsigned sb = (w.sg >> (8 * l)) & 0xFFu;
            int& a = l < 2 ? a0 : a1;
            a = sdot4(sign_apply((unsigned)g, spread4(sb & 15u)), xw[2 * l], a);
            a = sdot4(sign_apply((unsigned)(g >> 32), spread4(sb >> 4)), xw[2 * l + 1], a);
        }
        const float db0 = w.d * (0.5f + (float)(w.sc & 0xFu)) * 0.25f;
        const float db1 = w.d * (0.5f + (float)(w.sc >> 4)) * 0.25f;
        acc += ((float)a0 * db0 + (float)a1 * db1) * x.d;
    }
};

// =================================================================================================
// Activation quantizer for one 32-element block, shared by quantize_x and the MoE down kernel.
// Eight consecutive lanes (lane8 = lane & 7, aligned) hold 4 elements each. Returns, for both lanes of a
// term, the packed int8 of this lane's elements; lane8 == 0 additionally holds the block meta.
// Arithmetic is bit for bit that of roundtrip_maavo2 (src/cpu/ref/ops.cpp): the residual rounds q*d
// before the subtraction (no fma contraction).
// =================================================================================================
struct QBlock {
    unsigned pk[2];
    XMeta m[2];
};
__device__ __forceinline__ QBlock quant_block8(const float4 v, int terms) {
#pragma clang fp contract(off)
    QBlock o;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, xor_shuf<1>(amax));
    amax = fmaxf(amax, xor_shuf<2>(amax));
    amax = fmaxf(amax, xor_shuf<4>(amax));
    const float d = amax / 127.f;
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    const int q0 = (int)rintf(v.x * id), q1 = (int)rintf(v.y * id), q2 = (int)rintf(v.z * id), q3 = (int)rintf(v.w * id);
    o.pk[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((unsigned)q3 << 24);
    float s = (float)(q0 + q1 + q2 + q3);
    s += xor_shuf<1>(s);
    s += xor_shuf<2>(s);
    const float s_other = xor_shuf<4>(s);
    o.m[0].d = d;
    o.m[0].s0 = (int16_t)(int)s;
    o.m[0].s1 = (int16_t)(int)s_other;
    o.pk[1] = 0;
    o.m[1].d = 0.f;
    o.m[1].s0 = o.m[1].s1 = 0;
    if (terms < 2) return o;
    const float r0 = v.x - (float)q0 * d, r1 = v.y - (float)q1 * d, r2 = v.z - (float)q2 * d, r3 = v.w - (float)q3 * d;
    float rmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    rmax = fmaxf(rmax, xor_shuf<1>(rmax));
    rmax = fmaxf(rmax, xor_shuf<2>(rmax));
    rmax = fmaxf(rmax, xor_shuf<4>(rmax));
    const float id2 = rmax > 0.f ? 127.f / rmax : 0.f;
    const int p0 = (int)rintf(r0 * id2), p1 = (int)rintf(r1 * id2), p2 = (int)rintf(r2 * id2), p3 = (int)rintf(r3 * id2);
    o.pk[1] = (p0 & 0xFFu) | ((p1 & 0xFFu) << 8) | ((p2 & 0xFFu) << 16) | ((unsigned)p3 << 24);
    float s2 = (float)(p0 + p1 + p2 + p3);
    s2 += xor_shuf<1>(s2);
    s2 += xor_shuf<2>(s2);
    const float s2_other = xor_shuf<4>(s2);
    o.m[1].d = rmax / 127.f;
    o.m[1].s0 = (int16_t)(int)s2;
    o.m[1].s1 = (int16_t)(int)s2_other;
    return o;
}

// =================================================================================================
// Skeleton
// =================================================================================================

constexpr int kWaves = 8;   // 256 threads per workgroup
#ifndef MAAVO_GEMV_N2_UNR1
#define MAAVO_GEMV_N2_UNR1 0   // M3.4 experiment: no compiler unrolling of the column-block loop for N >= 2
#endif
// M3.4 experiment: unroll factor of the column-block loop of gemv_wg (more weight loads in flight per wave before the first use).
#ifndef MAAVO_GEMV_UNR
#define MAAVO_GEMV_UNR 1
#endif

// y[n][row] = value
struct DenseEp {
    float* y;
    int y_stride, ntok, rows;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row < rows && n < ntok) y[(size_t)n * y_stride + row] = v[0];
    }
};

// One workgroup: RG = kWaves/KS row groups of waves; every wave has RS = 32/LROW row slots, each
// slot RPW rows; KS waves share the same rows and split the column blocks.
// NMAT weight matrices with identical shape are walked together (gate+up of the MoE kernel).
// Optional row remap (M3.2): the matrix row read for virtual row r is rm(r); the epilogue still receives r.
struct IdentityRemap {
    __device__ __forceinline__ int operator()(int r) const { return r; }
};

// rg_force >= 0 (M3.2, persistent kernel): every wave works as row group `rg_force` (all waves compute the same rows,
// typically from different weight pointers / activations); only valid with KS == 1.
template <class T, int N, int RPW, int KS, int NMAT, class Ep, class Remap = IdentityRemap>
__device__ __forceinline__ void gemv_wg(const uint8_t* const (&wbase)[NMAT], size_t row_bytes,
                                        const int8_t* xq, const XMeta* xm, int cols, int ntok, int rows,
                                        int lrow_log2, int terms, int wg_row0, const char* lds, const Ep& ep,
                                        const Remap& rm = Remap(), int rg_force = -1) {
    static_assert(kWaves % KS == 0, "KS");
    constexpr int RG = kWaves / KS;
    constexpr int NA = NMAT * RPW * N;
    const int lane = M76_TG & 31, wave = M76_TG >> 5;
    const int rg = rg_force >= 0 ? rg_force : wave / KS, ks = wave % KS;
    const int lr = lane & ((1 << lrow_log2) - 1), rs = lane >> lrow_log2;
    const int RS = 32 >> lrow_log2;
    const int bslot = lr / T::LPB, sub = lr % T::LPB;
    const int bpi = (1 << lrow_log2) / T::LPB;
    const int nblk = cols / T::BE;

    const uint8_t* wp[NMAT][RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        int row = wg_row0 + (rg * RPW + i) * RS + rs;
        row = row < rows ? row : rows - 1;
#pragma unroll
        for (int m = 0; m < NMAT; ++m) wp[m][i] = wbase[m] + (size_t)rm(row) * row_bytes;
    }

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.f;

    auto block_body = [&](int b) {
        if constexpr (N <= 2) {
            // both terms' activations in registers; each weight block is loaded once and used by both
            typename T::X xr[2][N];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int n = 0; n < N; ++n)
                    if (t < terms) xr[t][n] = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
            }
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
#pragma unroll
                for (int m = 0; m < NMAT; ++m) {
                    const typename T::W w = T::load_w(wp[m][i] + (size_t)b * T::BB, sub);
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        T::dot(w, xr[0][n], acc[(i * NMAT + m) * N + n], lds);
                        if (terms > 1) T::dot(w, xr[1][n], acc[(i * NMAT + m) * N + n], lds);
                    }
                }
            }
        } else {
            // N = 4, 8: too many registers for both terms at once; the weights of all (row, matrix) pairs
            // stay in registers and the terms are processed one after the other
            typename T::W wr[RPW * NMAT];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
#pragma unroll
                for (int m = 0; m < NMAT; ++m) wr[i * NMAT + m] = T::load_w(wp[m][i] + (size_t)b * T::BB, sub);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t >= terms) break;
                typename T::X xr[N];
#pragma unroll
                for (int n = 0; n < N; ++n) xr[n] = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
#pragma unroll
                    for (int m = 0; m < NMAT; ++m) {
#pragma unroll
                        for (int n = 0; n < N; ++n) T::dot(wr[i * NMAT + m], xr[n], acc[(i * NMAT + m) * N + n], lds);
                    }
                }
            }
        }
    };
    if constexpr (N >= 2 && MAAVO_GEMV_N2_UNR1) {
#pragma unroll 1
        for (int b = bslot + bpi * ks; b < nblk; b += bpi * KS) block_body(b);
    } else {
        for (int b = bslot + bpi * ks; b < nblk; b += bpi * KS) block_body(b);
    }

    reduce_slot<NA>(acc, lrow_log2);

    if constexpr (KS == 1) {
        if (lr == 0) {
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int row = wg_row0 + (rg * RPW + i) * RS + rs;
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    float v[NMAT];
#pragma unroll
                    for (int m = 0; m < NMAT; ++m) v[m] = acc[(i * NMAT + m) * N + n];
                    ep.store(row, n, v);
                }
            }
        }
    } else {
        // KS waves hold partial sums of the same rows. RS <= 2 (lrow_log2 >= 4) is required here.
        constexpr int VMAX = 2 * NA;
        __shared__ float red[kWaves * VMAX];
        if (lr == 0 && rs < 2) {
#pragma unroll
            for (int a = 0; a < NA; ++a) red[wave * VMAX + a * 2 + rs] = acc[a];
        }
        __syncthreads();
        const int V = RS * NA;
        for (int t = M76_TG; t < RG * V; t += blockDim.x) {
            const int g = t / V, v = t % V;
            const int a = v / RS, s = v % RS;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < KS; ++k) sum += red[(g * KS + k) * VMAX + a * 2 + s];
            const int i = a / (NMAT * N), mn = a % (NMAT * N), m = mn / N, n = mn % N;
            const int row = wg_row0 + (g * RPW + i) * RS + s;
            // only NMAT == 1 is supported on this path (the MoE kernels use KS == 1)
            if constexpr (NMAT == 1) {
                float vv[1] = {sum};
                ep.store(row, n, vv);
            }
            (void)m;
        }
    }
}

template <class T, int N, int RPW, int KS>
__device__ __forceinline__ void gemv_dense(const GemvParams& p) {
    __shared__ __attribute__((aligned(16))) char lds[T::LDS_BYTES > 0 ? T::LDS_BYTES : 16];
    if constexpr (T::LDS_BYTES > 0) {
        T::init_lds(lds);
        __syncthreads();
    }
    constexpr int RG = kWaves / KS;
    const int RS = 32 >> p.lrow_log2;
    const uint8_t* wb[1] = {p.w};
    DenseEp ep{p.y, p.y_stride, p.ntok, p.rows};
    gemv_wg<T, N, RPW, KS, 1>(wb, p.row_bytes, p.xq, p.xm, p.cols, p.ntok, p.rows, p.lrow_log2, p.terms,
                              (int)blockIdx.x * (RG * RS * RPW), lds, ep);
}

} // namespace maavo_dev

#define MAAVO_GEMV_K(POL, NAME, N, R, K)                                                              \
    extern "C" __global__ __launch_bounds__(256) void gemv_##NAME##_n##N##_r##R##_k##K(               \
        maavo_dev::GemvParams p) {                                                                    \
        maavo_dev::gemv_dense<maavo_dev::POL, N, R, K>(p);                                            \
    }
#define MAAVO_GEMV_NR(POL, NAME, N, R) \
    MAAVO_GEMV_K(POL, NAME, N, R, 1) MAAVO_GEMV_K(POL, NAME, N, R, 2) MAAVO_GEMV_K(POL, NAME, N, R, 4)
#define MAAVO_GEMV_N(POL, NAME, N) \
    MAAVO_GEMV_NR(POL, NAME, N, 1) MAAVO_GEMV_NR(POL, NAME, N, 2) MAAVO_GEMV_NR(POL, NAME, N, 4)
#define MAAVO_GEMV_ALL(POL, NAME)                                                                     \
    MAAVO_GEMV_N(POL, NAME, 1) MAAVO_GEMV_N(POL, NAME, 2) MAAVO_GEMV_N(POL, NAME, 4)                  \
    MAAVO_GEMV_NR(POL, NAME, 8, 1) MAAVO_GEMV_NR(POL, NAME, 8, 2)
