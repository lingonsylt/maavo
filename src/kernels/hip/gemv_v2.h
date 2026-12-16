// GEMV loop of the window kernel, version 2 (M3.5).
//
// Same arithmetic as gemv_wg (gemv_common.h), restructured for N > 1:
//  * every weight block is loaded and DEQUANTIZED ONCE into registers (V2<T>::unpack: grid / sign / nibble expansion, scales) and then
//    reused for all N tokens and both activation terms (V2<T>::dotu is only dot4 + the float scale math);
//  * the float expressions of dotu are exactly those of T::dot, evaluated in the same order for every (row, token) accumulator
//    (block order, term 0 then term 1), so results are bit-identical to gemv_wg (checked by the logit hash, see
//    docs/reports/task_m3.5_report.md);
//  * the memory loads of a block (load_raw) are separate from the ALU work (unpack), so a load can be issued early.
// Only KS == 1 (no column split across waves) is supported: that is all the window kernel uses.
#pragma once
#include "gemv_common.h"

// the loop over the two activation terms is not unrolled for instantiations with N >= M35_T1_MINN (halves the live activation registers and the code size; M3.5)
#ifndef M36_MEMONLY
#define M36_MEMONLY 0   // experiment switch (wrong results): 1 = MoE gate/up phase loads weights only, 2 = MoE down phase, 3 = both
#endif
#ifndef M37_PIPE_MEMONLY
#define M37_PIPE_MEMONLY 0   // experiment switch (wrong results): the pipelined MoE gate/up loop only loads weights
#endif
#ifndef M35_T1_MINN
#define M35_T1_MINN 4
#endif
// M3.8 attribution switches (phase_bench code objects only; both 0 in the shipped kernel; results are wrong when set):
//   M38_LOADS_ONLY 1: every tile loop only loads the weights (raw words are xor-folded into the accumulators), no unpack / dot work
//   M38_ALIAS      1: the weight rows of every tile alias 8 rows (row & 7): the loads hit the caches, the arithmetic is unchanged ("cache resident")
// M7.16/M7.17 (D1): an epilogue with store_all<N>(row, v[N]) gets all tokens of a row at once (NMAT == 1): the GDN qkvz conv epilogue (EpConvN) keeps the
// three-tap conv history in registers across the tokens of the window instead of a per-token store -> load round trip through global memory.
// Used only for N >= 2 (M7.16: at N = 1 it cost +0.09 ms per pass through the monolith's register allocation; N = 1 keeps store()). 0 = off (A/B switch).
#ifndef M717_CONVREG
#define M717_CONVREG 0   // decode_window_spec.hip sets 1; decode_window.co keeps the HEAD code (its N = 1 kernels must stay ISA-identical)
#endif
#ifndef M717_CONVREG_MINN
#define M717_CONVREG_MINN 2
#endif
template <class Ep, int NN>
concept HasStoreAll = requires(const Ep& e, int r, const float (&v)[NN]) { e.template store_all<NN>(r, v); };
#ifndef M38_LOADS_ONLY
#define M38_LOADS_ONLY 0
#endif
#ifndef M38_ALIAS
#define M38_ALIAS 0
#endif

namespace maavo_dev {

template <class T>
struct V2;

__device__ __forceinline__ unsigned comp4(const u32x4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// ---- Q8_0 ---------------------------------------------------------------------------------------------------
template <>
struct V2<PolQ8_0> {
    struct Raw { u32x4 q; unsigned dh; };
    struct WU { u32x4 q; float d; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.q = ldw16(bp + 2 + 16 * sub);
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char*) {
        WU w;
        w.q = r.q;
        w.d = h2f(r.dh);
        return w;
    }
    __device__ static void dotu(const WU& w, const PolQ8_0::X& x, float& acc) {
        const int a = dot16s(w.q, x.q, 0);
        acc += (float)a * (w.d * x.d);
    }
};

// ---- Q4_K / Q5_K --------------------------------------------------------------------------------------------
template <bool Q5>
struct V2<PolK45<Q5>> {
    using P = PolK45<Q5>;
    struct Raw { u32x4 hd, q, h; };
    struct WU { u32x4 lo, hi; float d, dmin, sc_lo, sc_hi, m_lo, m_hi; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.hd = ldw16(bp);
        if constexpr (Q5) {
            r.q = ldw16(bp + 48 + 16 * sub);
            r.h = ldw16(bp + 16 + 16 * (sub & 1));
        } else {
            r.q = ldw16(bp + 16 + 16 * sub);
            r.h = r.q;
        }
        return r;
    }
    __device__ static WU unpack(const Raw& r, int sub, const char*) {
        WU w;
        const int c = sub >> 1;
        const u32x4 hd = r.hd;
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
            w.lo.x = (r.q.x & 0x0f0f0f0fu) | (((r.h.x >> (2 * c)) & 0x01010101u) << 4);
            w.lo.y = (r.q.y & 0x0f0f0f0fu) | (((r.h.y >> (2 * c)) & 0x01010101u) << 4);
            w.lo.z = (r.q.z & 0x0f0f0f0fu) | (((r.h.z >> (2 * c)) & 0x01010101u) << 4);
            w.lo.w = (r.q.w & 0x0f0f0f0fu) | (((r.h.w >> (2 * c)) & 0x01010101u) << 4);
            w.hi.x = ((r.q.x >> 4) & 0x0f0f0f0fu) | (((r.h.x >> (2 * c + 1)) & 0x01010101u) << 4);
            w.hi.y = ((r.q.y >> 4) & 0x0f0f0f0fu) | (((r.h.y >> (2 * c + 1)) & 0x01010101u) << 4);
            w.hi.z = ((r.q.z >> 4) & 0x0f0f0f0fu) | (((r.h.z >> (2 * c + 1)) & 0x01010101u) << 4);
            w.hi.w = ((r.q.w >> 4) & 0x0f0f0f0fu) | (((r.h.w >> (2 * c + 1)) & 0x01010101u) << 4);
        } else {
            w.lo.x = r.q.x & 0x0f0f0f0fu; w.lo.y = r.q.y & 0x0f0f0f0fu;
            w.lo.z = r.q.z & 0x0f0f0f0fu; w.lo.w = r.q.w & 0x0f0f0f0fu;
            w.hi.x = (r.q.x >> 4) & 0x0f0f0f0fu; w.hi.y = (r.q.y >> 4) & 0x0f0f0f0fu;
            w.hi.z = (r.q.z >> 4) & 0x0f0f0f0fu; w.hi.w = (r.q.w >> 4) & 0x0f0f0f0fu;
        }
        return w;
    }
    __device__ static void dotu(const WU& w, const typename P::X& x, float& acc) {
        const int dl = dot16u(w.lo, x.lo, 0);
        const int dh = dot16u(w.hi, x.hi, 0);
        const float fl = w.d * x.dxl, fh = w.d * x.dxh;
        const float gl = w.dmin * x.dxl, gh = w.dmin * x.dxh;
        acc += fl * w.sc_lo * (float)dl - gl * w.m_lo * (float)x.sl
             + fh * w.sc_hi * (float)dh - gh * w.m_hi * (float)x.sh;
    }
};

// ---- Q6_K ---------------------------------------------------------------------------------------------------
template <>
struct V2<PolQ6_K> {
    struct Raw { u32x4 qa, qb, qh; u32x2 s8; unsigned dh; };
    struct WU { unsigned q[4][4]; unsigned sc; float d; };   // q[m][k]: weights of output m, word k
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        const int n = sub >> 1, is = sub & 1;
        r.qa = ldw16(bp + 64 * n + 16 * is);
        r.qb = ldw16(bp + 64 * n + 32 + 16 * is);
        r.qh = ldw16(bp + 128 + 32 * n + 16 * is);
        r.s8 = ldw8(bp + 192 + 8 * n);
        r.dh = ld2(bp + 208);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int sub, const char*) {
        WU w;
        const int is = sub & 1;
        const unsigned lo = r.s8.x >> (8 * is), hi = r.s8.y >> (8 * is);
        w.sc = (lo & 0xFFu) | (((lo >> 16) & 0xFFu) << 8) | ((hi & 0xFFu) << 16) | (((hi >> 16) & 0xFFu) << 24);
        w.d = h2f(r.dh);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned a = comp4(r.qa, k), b = comp4(r.qb, k), h = comp4(r.qh, k);
            w.q[0][k] = (a & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4);
            w.q[1][k] = (b & 0x0f0f0f0fu) | (((h >> 2) & 0x03030303u) << 4);
            w.q[2][k] = ((a >> 4) & 0x0f0f0f0fu) | (((h >> 4) & 0x03030303u) << 4);
            w.q[3][k] = ((b >> 4) & 0x0f0f0f0fu) | (((h >> 6) & 0x03030303u) << 4);
        }
        return w;
    }
    __device__ static void dotu(const WU& w, const PolQ6_K::X& x, float& acc) {
        int d4[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int m = 0; m < 4; ++m) d4[m] = udot4(w.q[m][k], comp4(x.q[m], k), d4[m]);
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

// ---- IQ4_XS -------------------------------------------------------------------------------------------------
template <>
struct V2<PolIQ4_XS> {
    struct Raw { u32x2 hd; u32x4 q; };
    struct WU { unsigned l[8]; float dl; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.hd = ldw8(bp);
        r.q = ldw16(bp + 8 + 16 * sub);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int sub, const char*) {
        WU w;
        const unsigned ls = ((r.hd.y >> (8 * (sub >> 1) + 4 * (sub & 1))) & 0xFu) | ((((r.hd.x >> 16) >> (2 * sub)) & 3u) << 4);
        w.dl = h2f(r.hd.x & 0xFFFFu) * (float)((int)ls - 32);
        w.l[0] = PolIQ4_XS::lut(r.q.x & 0x0f0f0f0fu);
        w.l[1] = PolIQ4_XS::lut(r.q.y & 0x0f0f0f0fu);
        w.l[2] = PolIQ4_XS::lut(r.q.z & 0x0f0f0f0fu);
        w.l[3] = PolIQ4_XS::lut(r.q.w & 0x0f0f0f0fu);
        w.l[4] = PolIQ4_XS::lut((r.q.x >> 4) & 0x0f0f0f0fu);
        w.l[5] = PolIQ4_XS::lut((r.q.y >> 4) & 0x0f0f0f0fu);
        w.l[6] = PolIQ4_XS::lut((r.q.z >> 4) & 0x0f0f0f0fu);
        w.l[7] = PolIQ4_XS::lut((r.q.w >> 4) & 0x0f0f0f0fu);
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ4_XS::X& x, float& acc) {
        int a = 0;
        a = sdot4(w.l[0], x.lo.x, a);
        a = sdot4(w.l[1], x.lo.y, a);
        a = sdot4(w.l[2], x.lo.z, a);
        a = sdot4(w.l[3], x.lo.w, a);
        a = sdot4(w.l[4], x.hi.x, a);
        a = sdot4(w.l[5], x.hi.y, a);
        a = sdot4(w.l[6], x.hi.z, a);
        a = sdot4(w.l[7], x.hi.w, a);
        acc += (float)a * (w.dl * x.d);
    }
};

// ---- IQ3_XXS ------------------------------------------------------------------------------------------------
template <>
struct V2<PolIQ3_XXS> {
    struct Raw { u32x2 idx; unsigned aux, dh; };
    struct WU { unsigned s[8]; float db; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.idx = ldw8(bp + 2 + 8 * sub);
        r.aux = ld4(bp + 66 + 4 * sub);
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char* lds) {
        WU w;
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 1024);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? r.idx.x : r.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned g1 = grid[(word >> sh) & 0xFFu];
            const unsigned g2 = grid[(word >> (sh + 8)) & 0xFFu];
            const unsigned long long m = smask[(r.aux >> (7 * l)) & 127u];
            w.s[2 * l] = sign_apply(g1, (unsigned)m);
            w.s[2 * l + 1] = sign_apply(g2, (unsigned)(m >> 32));
        }
        w.db = h2f(r.dh) * (0.5f + (float)(r.aux >> 28)) * 0.5f;
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ3_XXS::X& x, float& acc) {
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) a = sdot4(w.s[l], xw[l], a);
        acc += (float)a * (w.db * x.d);
    }
};

// ---- IQ3_S --------------------------------------------------------------------------------------------------
template <>
struct V2<PolIQ3_S> {
    struct Raw { u32x2 idx; unsigned qh, sg, sc, dh; };
    struct WU { unsigned s[8]; float db; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.idx = ldw8(bp + 2 + 8 * sub);
        r.qh = bp[66 + sub];
        r.sg = ld4(bp + 74 + 4 * sub);
        r.sc = (bp[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu;
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char* lds) {
        WU w;
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? r.idx.x : r.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned g1 = grid[((word >> sh) & 0xFFu) | ((r.qh << (8 - 2 * l)) & 256u)];
            const unsigned g2 = grid[((word >> (sh + 8)) & 0xFFu) | ((r.qh << (7 - 2 * l)) & 256u)];
            const unsigned long long m = smask[(r.sg >> (8 * l)) & 255u];
            w.s[2 * l] = sign_apply(g1, (unsigned)m);
            w.s[2 * l + 1] = sign_apply(g2, (unsigned)(m >> 32));
        }
        w.db = h2f(r.dh) * (float)(1 + 2 * (int)r.sc);
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ3_S::X& x, float& acc) {
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) a = sdot4(w.s[l], xw[l], a);
        acc += (float)a * (w.db * x.d);
    }
};

// ---- IQ2_XXS ------------------------------------------------------------------------------------------------
template <>
struct V2<PolIQ2_XXS> {
    struct Raw { unsigned aux0, aux1, dh; };
    struct WU { unsigned s[8]; float db; };
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        const u32x2 a = ldw8(bp + 2 + 8 * sub);
        r.aux0 = a.x;
        r.aux1 = a.y;
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char* lds) {
        WU w;
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = grid[(r.aux0 >> (8 * l)) & 0xFFu];
            const unsigned long long m = smask[(r.aux1 >> (7 * l)) & 127u];
            w.s[2 * l] = sign_apply((unsigned)g, (unsigned)m);
            w.s[2 * l + 1] = sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32));
        }
        w.db = h2f(r.dh) * (0.5f + (float)(r.aux1 >> 28)) * 0.25f;
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ2_XXS::X& x, float& acc) {
        const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
        int a = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) a = sdot4(w.s[l], xw[l], a);
        acc += (float)a * (w.db * x.d);
    }
};

// ---- IQ2_XS / IQ2_S: two partial sums with two sub-block scales ------------------------------------------------
struct WU2S { unsigned s[8]; float db0, db1; };
template <class X>
__device__ __forceinline__ void dotu_2s(const WU2S& w, const X& x, float& acc) {
    const unsigned xw[8] = {x.lo.x, x.lo.y, x.lo.z, x.lo.w, x.hi.x, x.hi.y, x.hi.z, x.hi.w};
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) a0 = sdot4(w.s[l], xw[l], a0);
#pragma unroll
    for (int l = 4; l < 8; ++l) a1 = sdot4(w.s[l], xw[l], a1);
    acc += ((float)a0 * w.db0 + (float)a1 * w.db1) * x.d;
}

template <>
struct V2<PolIQ2_XS> {
    struct Raw { u32x2 q; unsigned sc, dh; };
    using WU = WU2S;
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.q = ldw8(bp + 2 + 8 * sub);
        r.sc = bp[66 + sub];
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char* lds) {
        WU w;
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 4096);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? r.q.x : r.q.y;
            const unsigned q = (word >> (16 * (l & 1))) & 0xFFFFu;
            const unsigned long long g = grid[q & 511u];
            const unsigned long long m = smask[q >> 9];
            w.s[2 * l] = sign_apply((unsigned)g, (unsigned)m);
            w.s[2 * l + 1] = sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32));
        }
        const float d = h2f(r.dh);
        w.db0 = d * (0.5f + (float)(r.sc & 0xFu)) * 0.25f;
        w.db1 = d * (0.5f + (float)(r.sc >> 4)) * 0.25f;
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ2_XS::X& x, float& acc) { dotu_2s(w, x, acc); }
};

template <>
struct V2<PolIQ2_S> {
    struct Raw { unsigned qs, sg, qh, sc, dh; };
    using WU = WU2S;
    __device__ static Raw load_raw(const uint8_t* bp, int sub) {
        Raw r;
        r.qs = ld4(bp + 2 + 4 * sub);
        r.sg = ld4(bp + 34 + 4 * sub);
        r.qh = bp[66 + sub];
        r.sc = bp[74 + sub];
        r.dh = ld2(bp);
        return r;
    }
    __device__ static WU unpack(const Raw& r, int, const char* lds) {
        WU w;
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned idx = ((r.qs >> (8 * l)) & 0xFFu) | ((r.qh << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = grid[idx];
            const unsigned sb = (r.sg >> (8 * l)) & 0xFFu;
            w.s[2 * l] = sign_apply((unsigned)g, spread4(sb & 15u));
            w.s[2 * l + 1] = sign_apply((unsigned)(g >> 32), spread4(sb >> 4));
        }
        const float d = h2f(r.dh);
        w.db0 = d * (0.5f + (float)(r.sc & 0xFu)) * 0.25f;
        w.db1 = d * (0.5f + (float)(r.sc >> 4)) * 0.25f;
        return w;
    }
    __device__ static void dotu(const WU& w, const PolIQ2_S::X& x, float& acc) { dotu_2s(w, x, acc); }
};

// =================================================================================================
// Drop-in for gemv_wg<T, N, RPW, 1, NMAT> (same arguments except the template KS and the unused `terms`, always 2).
// =================================================================================================
template <class T, int N, int RPW, int NMAT, class Ep, class Remap = IdentityRemap>
__device__ __forceinline__ void gemv_wg2(const uint8_t* const (&wbase)[NMAT], size_t row_bytes, const int8_t* xq, const XMeta* xm, int cols,
                                         int ntok, int rows, int lrow_log2, int wg_row0, const char* lds, const Ep& ep,
                                         const Remap& rm = Remap(), int rg_force = -1, unsigned tmask = 0xFu) {
    using V = V2<T>;
    constexpr int NA = NMAT * RPW * N;
    const int lane = M76_TG & 31, wave = (M76_TG >> 5);
    const int rg = rg_force >= 0 ? rg_force : wave;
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
        for (int m = 0; m < NMAT; ++m) wp[m][i] = wbase[m] + (size_t)rm(M38_ALIAS ? (row & 7) : row) * row_bytes;
    }

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.f;

    for (int b = bslot; b < nblk; b += bpi) {
        typename V::WU wu[RPW * NMAT];
        {
            typename V::Raw raw[RPW * NMAT];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
#pragma unroll
                for (int m = 0; m < NMAT; ++m) raw[i * NMAT + m] = V::load_raw(wp[m][i] + (size_t)b * T::BB, sub);
            }
#if M36_MEMONLY
            if (NMAT == 2 ? (M36_MEMONLY & 1) : (rg_force >= 0 && (M36_MEMONLY & 2))) {   // experiment only (wrong results): fold the raw loads into the accumulators
#pragma unroll
                for (int i = 0; i < RPW * NMAT; ++i) {
                    const unsigned* rp = reinterpret_cast<const unsigned*>(&raw[i]);
                    unsigned xr = 0;
#pragma unroll
                    for (unsigned k = 0; k < sizeof(typename V::Raw) / 4; ++k) xr ^= rp[k];
                    acc[(i % (RPW * NMAT)) * N] += (float)(int)xr;
                }
                continue;
            }
#endif
#if M38_LOADS_ONLY
#pragma unroll
            for (int i = 0; i < RPW * NMAT; ++i) {
                const unsigned* rp = reinterpret_cast<const unsigned*>(&raw[i]);
                unsigned xr = 0;
#pragma unroll
                for (unsigned k = 0; k < sizeof(typename V::Raw) / 4; ++k) xr ^= rp[k];
                acc[(i % (RPW * NMAT)) * N] += (float)(int)xr;
            }
            continue;
#endif
#pragma unroll
            for (int i = 0; i < RPW * NMAT; ++i) wu[i] = V::unpack(raw[i], sub, lds);
        }
#if M35_T1_MINN <= 8
        if constexpr (N >= M35_T1_MINN) {
#pragma unroll 1
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    if (!((tmask >> n) & 1u)) continue;   // M3.6: token n is not routed to this expert (uniform over the wave)
                    const typename T::X x = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                    for (int i = 0; i < RPW; ++i) {
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) V::dotu(wu[i * NMAT + m], x, acc[(i * NMAT + m) * N + n]);
                    }
                }
            }
        } else
#endif
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                if (!((tmask >> n) & 1u)) continue;
                const typename T::X x = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
#pragma unroll
                    for (int m = 0; m < NMAT; ++m) V::dotu(wu[i * NMAT + m], x, acc[(i * NMAT + m) * N + n]);
                }
            }
        }
    }

    reduce_slot<NA>(acc, lrow_log2);

    if (lr == 0) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int row = wg_row0 + (rg * RPW + i) * RS + rs;
            if constexpr (M717_CONVREG && N >= M717_CONVREG_MINN && NMAT == 1 && HasStoreAll<Ep, N>) {
                float vv[N];
#pragma unroll
                for (int n = 0; n < N; ++n) vv[n] = acc[i * N + n];
                ep.template store_all<N>(row, vv);
            } else {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                float v[NMAT];
#pragma unroll
                for (int m = 0; m < NMAT; ++m) v[m] = acc[(i * NMAT + m) * N + n];
                ep.store(row, n, v);
            }
            }
        }
    }
}

// =================================================================================================
// Software-pipelined tile loop (M3.5). One wave works on RPW rows (x RS row slots) of every tile of a list of tiles; the raw weight
// loads of the next (tile, chunk) unit are issued before the current unit is dequantized and multiplied, so a wave always has about
// one unit of weights in flight (the M3.4 loop paid a full memory round trip per tile). A chunk is CH consecutive block iterations
// of a lane. Activations come from xq / xm (LDS copies or global memory), loaded when needed.
//
// TF must provide   void desc(int t, const uint8_t* (&wb)[NMAT], int& row0) const   (weight bases of the matrices and first row of tile t)
// and               Ep make_ep(int t) const.   Row r of tile t is row0 + (wave * RPW + i) * RS + rs.
// Arithmetic per (row, token) accumulator is that of gemv_wg2 (block order, term 0 then term 1, then the lane-slot reduction).
// =================================================================================================
template <class T, int N, int RPW, int NMAT, int CH, class TF>
__device__ __forceinline__ void gemv_pipe(const TF& tf, int t_first, int t_end, int t_step, size_t row_bytes, const int8_t* xq, const XMeta* xm,
                                          int cols, int ntok, int rows, int ll, const char* lds) {
    using V = V2<T>;
    using Ep = decltype(tf.make_ep(0));
    constexpr int NR = RPW * NMAT;
    constexpr int NA = NR * N;
    const int lane = M76_TG & 31, wave = M76_TG >> 5;
    const int lr = lane & ((1 << ll) - 1), rs = lane >> ll;
    const int RS = 32 >> ll;
    const int bslot = lr / T::LPB, sub = lr % T::LPB;
    const int bpi = (1 << ll) / T::LPB;
    const int nblk = cols / T::BE;
    const int nit = (nblk - bslot + bpi - 1) / bpi;
    const int nchunks = (nit + CH - 1) / CH;
    const int ntile = t_first < t_end ? (t_end - t_first + t_step - 1) / t_step : 0;
    const int S = ntile * nchunks;

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.f;

    typename V::Raw cur[CH][NR], nxt[CH][NR];

    auto issue = [&](int s, typename V::Raw (&buf)[CH][NR]) {
        const int k = s / nchunks, c = s - k * nchunks;
        const uint8_t* wb[NMAT];
        int row0;
        tf.desc(t_first + k * t_step, wb, row0);
        const uint8_t* wp[NR];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            int row = row0 + (wave * RPW + i) * RS + rs;
            row = row < rows ? row : rows - 1;
#pragma unroll
            for (int m = 0; m < NMAT; ++m) wp[i * NMAT + m] = wb[m] + (size_t)(M38_ALIAS ? (row & 7) : row) * row_bytes;
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int it = c * CH + j;
            if (it < nit) {
                const size_t boff = (size_t)(bslot + it * bpi) * T::BB;
#pragma unroll
                for (int r = 0; r < NR; ++r) buf[j][r] = V::load_raw(wp[r] + boff, sub);
            }
        }
    };

    if (S > 0) issue(0, cur);
    for (int s = 0; s < S; ++s) {
        if (s + 1 < S) issue(s + 1, nxt);
        const int k = s / nchunks, c = s - k * nchunks;
        const unsigned tmask = tf.mask(t_first + k * t_step);
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int it = c * CH + j;
            if (it < nit) {
                const int b = bslot + it * bpi;
                if (M38_LOADS_ONLY || (M37_PIPE_MEMONLY && NMAT == 2)) {   // experiment only (wrong results): fold the raw words into the accumulators
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const unsigned* rp = reinterpret_cast<const unsigned*>(&cur[j][r]);
                        unsigned xr = 0;
#pragma unroll
                        for (unsigned kk = 0; kk < sizeof(typename V::Raw) / 4; ++kk) xr ^= rp[kk];
                        acc[r * N] += (float)(int)xr;
                    }
                    continue;
                }
                typename V::WU wu[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) wu[r] = V::unpack(cur[j][r], sub, lds);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        if (!((tmask >> n) & 1u)) continue;
                        const typename T::X x = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                        for (int r = 0; r < NR; ++r) V::dotu(wu[r], x, acc[r * N + n]);
                    }
                }
            }
        }
        if (c == nchunks - 1) {
            reduce_slot<NA>(acc, ll);
            if (lr == 0) {
                const int t = t_first + k * t_step;
                const uint8_t* wb[NMAT];
                int row0;
                tf.desc(t, wb, row0);
                const Ep ep = tf.make_ep(t);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    const int row = row0 + (wave * RPW + i) * RS + rs;
                    if constexpr (M717_CONVREG && N >= M717_CONVREG_MINN && NMAT == 1 && HasStoreAll<Ep, N>) {
                        float vv[N];
#pragma unroll
                        for (int n = 0; n < N; ++n) vv[n] = acc[i * N + n];
                        ep.template store_all<N>(row, vv);
                    } else {
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        float v[NMAT];
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) v[m] = acc[(i * NMAT + m) * N + n];
                        ep.store(row, n, v);
                    }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.f;
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
#pragma unroll
            for (int r = 0; r < NR; ++r) cur[j][r] = nxt[j][r];
        }
    }
}

// M3.7: DEP = depth of the register ring of raw weight units (DEP - 1 units are in flight while one is consumed; M3.5/M3.6 had DEP = 2, i.e. one
// unit of weights in flight per wave, which makes a latency-bound loop: one unit per memory latency). WAVE_ROWS = false: all waves of the workgroup
// work on the same rows (the caller's descriptor selects a different matrix per wave, as the MoE down phase does).
template <class T, int N, int RPW, int NMAT, int CH, class TF, int DEP = 2, bool WAVE_ROWS = true>
__device__ __forceinline__ void gemv_pipe_d(const TF& tf, int t_first, int t_end, int t_step, size_t row_bytes, const int8_t* xq, const XMeta* xm,
                                          int cols, int ntok, int rows, int ll, const char* lds) {
    using V = V2<T>;
    using Ep = decltype(tf.make_ep(0));
    constexpr int NR = RPW * NMAT;
    constexpr int NA = NR * N;
    static_assert(DEP >= 2, "ring depth");
    const int lane = M76_TG & 31, wave = (M76_TG >> 5);
    const int lr = lane & ((1 << ll) - 1), rs = lane >> ll;
    const int RS = 32 >> ll;
    const int bslot = lr / T::LPB, sub = lr % T::LPB;
    const int bpi = (1 << ll) / T::LPB;
    const int nblk = cols / T::BE;
    const int nit = (nblk - bslot + bpi - 1) / bpi;
    const int nchunks = (nit + CH - 1) / CH;
    const int ntile = t_first < t_end ? (t_end - t_first + t_step - 1) / t_step : 0;
    const int S = ntile * nchunks;
    const int rwave = WAVE_ROWS ? wave : 0;

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.f;

    typename V::Raw ring[DEP][CH][NR];

    auto issue = [&](int s, typename V::Raw (&buf)[CH][NR]) {
        const int k = s / nchunks, c = s - k * nchunks;
        const uint8_t* wb[NMAT];
        int row0;
        tf.desc(t_first + k * t_step, wb, row0);
        const uint8_t* wp[NR];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            int row = row0 + (rwave * RPW + i) * RS + rs;
            row = row < rows ? row : rows - 1;
#pragma unroll
            for (int m = 0; m < NMAT; ++m) wp[i * NMAT + m] = wb[m] + (size_t)(M38_ALIAS ? (row & 7) : row) * row_bytes;
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int it = c * CH + j;
            if (it < nit) {
                const size_t boff = (size_t)(bslot + it * bpi) * T::BB;
#pragma unroll
                for (int r = 0; r < NR; ++r) buf[j][r] = V::load_raw(wp[r] + boff, sub);
            }
        }
    };
    auto compute = [&](int s, typename V::Raw (&cur)[CH][NR]) {
        const int k = s / nchunks, c = s - k * nchunks;
        const unsigned tmask = tf.mask(t_first + k * t_step);
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int it = c * CH + j;
            if (it < nit) {
                const int b = bslot + it * bpi;
                if (M38_LOADS_ONLY) {
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const unsigned* rp = reinterpret_cast<const unsigned*>(&cur[j][r]);
                        unsigned xr = 0;
#pragma unroll
                        for (unsigned kk = 0; kk < sizeof(typename V::Raw) / 4; ++kk) xr ^= rp[kk];
                        acc[r * N] += (float)(int)xr;
                    }
                    continue;
                }
                typename V::WU wu[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) wu[r] = V::unpack(cur[j][r], sub, lds);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        if (!((tmask >> n) & 1u)) continue;
                        const typename T::X x = T::load_x(xq, xm, cols, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                        for (int r = 0; r < NR; ++r) V::dotu(wu[r], x, acc[r * N + n]);
                    }
                }
            }
        }
        if (c == nchunks - 1) {
            reduce_slot<NA>(acc, ll);
            if (lr == 0) {
                const int t = t_first + k * t_step;
                const uint8_t* wb[NMAT];
                int row0;
                tf.desc(t, wb, row0);
                const Ep ep = tf.make_ep(t);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    const int row = row0 + (rwave * RPW + i) * RS + rs;
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        float v[NMAT];
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) v[m] = acc[(i * NMAT + m) * N + n];
                        ep.store(row, n, v);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.f;
        }
    };

#pragma unroll
    for (int d = 0; d < DEP - 1; ++d)
        if (d < S) issue(d, ring[d]);
    for (int s0 = 0; s0 < S; s0 += DEP) {
#pragma unroll
        for (int j = 0; j < DEP; ++j) {
            const int s = s0 + j;
            if (s < S) {
                if (s + DEP - 1 < S) issue(s + DEP - 1, ring[(j + DEP - 1) % DEP]);
                compute(s, ring[j]);
            }
        }
    }
}

} // namespace maavo_dev
