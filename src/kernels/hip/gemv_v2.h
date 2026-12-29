// The weight blocks of a type in two steps, for loops that multiply a block with several activation vectors:
//   Raw load_raw(row, sub)      the words of a lane's part of a block, as they lie in memory
//   WU unpack(raw, sub, tab)    dequantized once: integers and scales
//   dotu(wu, x, acc)            adds the product with one activation term of one token
// The float expressions of dotu are those of T::dot (gemv_common.h), evaluated in the same order.
#pragma once
#include "gemv_common.h"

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
    // The low nibbles of the four bytes through kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}. v_perm looks up eight values; for a selector from 8 to 15 it gives
    // 0 or 0xFF by the table's sign bits. So each half of the table holds its values with the other half's answer to their selectors already in them, and the xor of both is the value.
    __device__ __forceinline__ static unsigned decode(unsigned q) {
        const unsigned s = q & 0x0f0f0f0fu;
        return __builtin_amdgcn_perm(0x091522cfu, 0x40529881u, s) ^ __builtin_amdgcn_perm(0x8ea6ba35u, 0x26190dfeu, s ^ 0x08080808u);
    }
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
        w.l[0] = decode(r.q.x);
        w.l[1] = decode(r.q.y);
        w.l[2] = decode(r.q.z);
        w.l[3] = decode(r.q.w);
        w.l[4] = decode(r.q.x >> 4);
        w.l[5] = decode(r.q.y >> 4);
        w.l[6] = decode(r.q.z >> 4);
        w.l[7] = decode(r.q.w >> 4);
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
} // namespace maavo_dev
