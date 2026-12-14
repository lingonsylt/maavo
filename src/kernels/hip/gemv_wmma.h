// WMMA int8 GEMV tile (M3.9). Same arithmetic as gemv_wg2 / gemv_v2.h, bit for bit, with the dot4 sums replaced by v_wmma_i32_16x16x16_iu8.
//
// WHY IT STAYS EXACT. The per-unit integer dot (a 32-element block, or its 16-element halves for some types) is an int32 sum of at most 32
// products of int8 (or uint8 x int8) values: exact in any order. The float part (scale multiplies, the sequential accumulation over the blocks
// of a lane slot in iteration order, term 0 before term 1, and the xor-shuffle reduction tree over the lane slots) is reproduced here
// in the same order with the same expressions (W2<T>::fin below is a copy of the float lines of V2<T>::dotu).
//
// GEOMETRY (measured, bench/results/m3.9/wmma_layout.txt, gfx1101 wave32): v_wmma_i32_16x16x16_iu8 is two INDEPENDENT 8x16x16 products, one per
// lane half. Half h = lane >> 4: output register i of lane (h, n) is C[row 2i+h][col n] = sum_k A[2i+h][k] * B[n][k], where the A row 2i+h is
// held by lane (h, 2i+h) of the half (16 contiguous K int8 in 4 VGPRs) and column n of B by lane (h, n) (16 contiguous K int8). So one
// instruction multiplies 8 activation rows (token-terms: row i = token i/2, term i%2) by 16 weight rows per half, 32 weight rows per wave.
//   B (weights): lane = weight row (row0 + lane), the dequantized int8 of one unit, as in V2<T>::unpack (lane = row instead of lane = lane slot)
//   A (activations): token-term i = (lane & 15) >> 1 (lanes of the wrong parity hold copies; their rows are not read by the hardware)
//   C: register i of lane (h, n) = integer dot of token-term i with weight row (h*16 + n) of the wave's 32-row group.
// A wave owns a 32-row group completely (no cross-wave reduction, no LDS partials): it walks the original lane slots L = (bslot, sub) in order
// and merges the per-slot float sums with a stack that reproduces the xor tree (pairs differing in bit 0 first, then bit 1, ...).
#pragma once
#include <type_traits>
#include "gemv_v2.h"

#ifndef M39_SCHED
#define M39_SCHED 1
#endif
#ifndef M39_RING
#define M39_RING 4   // units of raw weight loads in flight per wave in the WMMA tile
#endif

namespace maavo_dev {

template <int... I, class F>
__device__ __forceinline__ void wm_static_for(std::integer_sequence<int, I...>, F&& f) { (f(std::integral_constant<int, I>()), ...); }

typedef int wv4i __attribute__((ext_vector_type(4)));
typedef int wv8i __attribute__((ext_vector_type(8)));

template <bool BSIGN>
__device__ __forceinline__ wv8i wmma_iu8(const wv4i& a, const wv4i& b, const wv8i& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, BSIGN, b, c, false);
}
__device__ __forceinline__ wv4i as_wv4(const u32x4& v) { return __builtin_bit_cast(wv4i, v); }
__device__ __forceinline__ wv4i mk_wv4(unsigned a, unsigned b, unsigned c, unsigned d) {
    wv4i r;
    r.x = (int)a; r.y = (int)b; r.z = (int)c; r.w = (int)d;
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Per-type traits. NSL = K16 slices per unit (a unit = what one lane of the dot4 code handles per block iteration), NOUT = distinct integer
// outputs of a unit (slices with the same OUT accumulate into one int32), BSIGN = the dequantized weights are signed int8 (else uint8).
template <class T>
struct W2;

// Q8_0: unit = 16 elements (one half of a 32-element block)
template <>
struct W2<PolQ8_0> {
    using V = V2<PolQ8_0>;
    static constexpr int NSL = 1, NOUT = 1;
    static constexpr bool BSIGN = true;
    struct XS { float d; };
    __device__ static constexpr int out_of(int) { return 0; }
    __device__ static wv4i bslice(const V::WU& w, int) { return as_wv4(w.q); }
    __device__ static int xoff(int sub, int) { return 16 * sub; }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int) { XS x; x.d = ld_meta(xm, vt, cols >> 5, b).d; return x; }
    __device__ static void fin(const V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) { acc += (float)c[0] * (w.d * x.d); }
};

// Q4_K / Q5_K: unit = 2 x 16 elements (low-nibble half and high-nibble half of lane (c, p))
template <bool Q5>
struct W2<PolK45<Q5>> {
    using P = PolK45<Q5>;
    using V = V2<P>;
    static constexpr int NSL = 2, NOUT = 2;
    static constexpr bool BSIGN = false;
    struct XS { float dxl, dxh; int sl, sh; };
    __device__ static constexpr int out_of(int s) { return s; }
    __device__ static wv4i bslice(const typename V::WU& w, int s) { return as_wv4(s == 0 ? w.lo : w.hi); }
    __device__ static int xoff(int sub, int s) { return 64 * (sub >> 1) + 16 * (sub & 1) + 32 * s; }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int sub) {
        XS x;
        const int c = sub >> 1, p = sub & 1;
        const XMeta ml = ld_meta(xm, vt, cols >> 5, b * 8 + 2 * c);
        const XMeta mh = ld_meta(xm, vt, cols >> 5, b * 8 + 2 * c + 1);
        x.dxl = ml.d;
        x.dxh = mh.d;
        x.sl = p ? ml.s1 : ml.s0;
        x.sh = p ? mh.s1 : mh.s0;
        return x;
    }
    __device__ static void fin(const typename V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) {
        const int dl = c[0], dh = c[1];
        const float fl = w.d * x.dxl, fh = w.d * x.dxh;
        const float gl = w.dmin * x.dxl, gh = w.dmin * x.dxh;
        acc += fl * w.sc_lo * (float)dl - gl * w.m_lo * (float)x.sl
             + fh * w.sc_hi * (float)dh - gh * w.m_hi * (float)x.sh;
    }
};

// Q6_K: unit = 4 x 16 elements
template <>
struct W2<PolQ6_K> {
    using V = V2<PolQ6_K>;
    static constexpr int NSL = 4, NOUT = 4;
    static constexpr bool BSIGN = false;
    struct XS { float d[4]; int s[4]; };
    __device__ static constexpr int out_of(int s) { return s; }
    __device__ static wv4i bslice(const V::WU& w, int m) { return mk_wv4(w.q[m][0], w.q[m][1], w.q[m][2], w.q[m][3]); }
    __device__ static int xoff(int sub, int m) { return 128 * (sub >> 1) + 32 * m + 16 * (sub & 1); }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int sub) {
        XS x;
        const int n = sub >> 1, is = sub & 1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const XMeta mm = ld_meta(xm, vt, cols >> 5, b * 8 + 4 * n + m);
            x.d[m] = mm.d;
            x.s[m] = is ? mm.s1 : mm.s0;
        }
        return x;
    }
    __device__ static void fin(const V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) {
        float r = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int sc = (int)(int8_t)((w.sc >> (8 * m)) & 0xFFu);
            r += (float)(sc * (c[m] - 32 * x.s[m])) * x.d[m];
        }
        acc += w.d * r;
    }
};

// IQ4_XS: unit = 32 elements, one int32 output (both slices accumulate)
template <>
struct W2<PolIQ4_XS> {
    using V = V2<PolIQ4_XS>;
    static constexpr int NSL = 2, NOUT = 1;
    static constexpr bool BSIGN = true;
    struct XS { float d; };
    __device__ static constexpr int out_of(int) { return 0; }
    __device__ static wv4i bslice(const V::WU& w, int s) { return s == 0 ? mk_wv4(w.l[0], w.l[1], w.l[2], w.l[3]) : mk_wv4(w.l[4], w.l[5], w.l[6], w.l[7]); }
    __device__ static int xoff(int sub, int s) { return 32 * sub + 16 * s; }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int sub) { XS x; x.d = ld_meta(xm, vt, cols >> 5, b * 8 + sub).d; return x; }
    __device__ static void fin(const V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) { acc += (float)c[0] * (w.dl * x.d); }
};

// IQ3_XXS / IQ3_S / IQ2_XXS: unit = 32 elements, WU {s[8], db}
template <class P>
struct W2IQ1 {
    using V = V2<P>;
    static constexpr int NSL = 2, NOUT = 1;
    static constexpr bool BSIGN = true;
    struct XS { float d; };
    __device__ static constexpr int out_of(int) { return 0; }
    __device__ static wv4i bslice(const typename V::WU& w, int s) { return s == 0 ? mk_wv4(w.s[0], w.s[1], w.s[2], w.s[3]) : mk_wv4(w.s[4], w.s[5], w.s[6], w.s[7]); }
    __device__ static int xoff(int sub, int s) { return 32 * sub + 16 * s; }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int sub) { XS x; x.d = ld_meta(xm, vt, cols >> 5, b * 8 + sub).d; return x; }
    __device__ static void fin(const typename V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) { acc += (float)c[0] * (w.db * x.d); }
};
template <> struct W2<PolIQ3_XXS> : W2IQ1<PolIQ3_XXS> {};
template <> struct W2<PolIQ3_S> : W2IQ1<PolIQ3_S> {};
template <> struct W2<PolIQ2_XXS> : W2IQ1<PolIQ2_XXS> {};

// IQ2_XS / IQ2_S: unit = 32 elements, two outputs (first and second 16 elements) with their own scale
template <class P>
struct W2IQ2 {
    using V = V2<P>;
    static constexpr int NSL = 2, NOUT = 2;
    static constexpr bool BSIGN = true;
    struct XS { float d; };
    __device__ static constexpr int out_of(int s) { return s; }
    __device__ static wv4i bslice(const typename V::WU& w, int s) { return s == 0 ? mk_wv4(w.s[0], w.s[1], w.s[2], w.s[3]) : mk_wv4(w.s[4], w.s[5], w.s[6], w.s[7]); }
    __device__ static int xoff(int sub, int s) { return 32 * sub + 16 * s; }
    __device__ static XS load_xs(const XMeta* xm, int cols, int vt, int b, int sub) { XS x; x.d = ld_meta(xm, vt, cols >> 5, b * 8 + sub).d; return x; }
    __device__ static void fin(const typename V::WU& w, const int (&c)[NOUT], const XS& x, float& acc) {
        acc += ((float)c[0] * w.db0 + (float)c[1] * w.db1) * x.d;
    }
};
template <> struct W2<PolIQ2_XS> : W2IQ2<PolIQ2_XS> {};
template <> struct W2<PolIQ2_S> : W2IQ2<PolIQ2_S> {};

// number of lane slots of a row in the dot4 code (lrow_of): the xor tree runs over log2 of this many slots
template <class P>
constexpr int wm_ll(int cols) {
    const int lanes = (cols / P::BE) * P::LPB;
    return lanes >= 32 ? 5 : lanes >= 16 ? 4 : lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}
constexpr int wm_log2(int v) { return v <= 1 ? 0 : 1 + wm_log2(v >> 1); }

// ---------------------------------------------------------------------------------------------------------------------------
// One wave, one 32-row group (rows row0 .. row0 + 31; row = row0 + lane), NMAT matrices of identical shape (gate + up), COLS columns.
// ep.store(row, n, v[NMAT]) is called by every lane for its row and every token n < N (the epilogue guards row < rows and n < ntok).
// xq / xm: two-term int8 activations (LDS copy or global), virtual token 2n + t.
//
// Loop structure: the lane slots L = (bslot, sub) of the dot4 code (L = bslot * LPB + sub, NL = 2^LL of them) are walked in increasing order by a RUNTIME loop
// (unrolled by the ring depth D only); for every slot the NIT block iterations are done in order and their float terms added in the dot4 code's
// order. A finished slot value is merged into a stack of LL partial sums with the carry rule of a binary counter, which adds exactly the pairs
// (L, L ^ 1), then (.., ^ 2), ... of the xor-shuffle tree, left operand = lower slot (float + is commutative, so lane l and lane l ^ m got the same value).
template <class T, int N, int NMAT, int COLS, class Ep>
__device__ __forceinline__ void wmma_rowgroup(const uint8_t* const (&wbase)[NMAT], const int8_t* xq, const XMeta* xm, int ntok, int rows, int row0, const char* lds, const Ep& ep) {
    using V = V2<T>;
    using W = W2<T>;
    constexpr int LL = wm_ll<T>(COLS), NL = 1 << LL, LPB = T::LPB;
    constexpr int NB = NL / LPB;                 // blocks per iteration of the dot4 code (bpi)
    constexpr int NBLK = COLS / T::BE, NIT = NBLK / NB;
    static_assert(NL % LPB == 0 && NBLK % NB == 0, "shape");
    constexpr size_t RB = (size_t)NBLK * T::BB;
    constexpr int NSL = W::NSL, NOUT = W::NOUT;
    constexpr int D = (M39_RING < NL ? M39_RING : NL);
    static_assert(NL % D == 0, "ring");

    const int lane = threadIdx.x & 31;
    const int row = row0 + lane;
    const int rowc = row < rows ? row : rows - 1;
    const uint8_t* wp[NMAT];
#pragma unroll
    for (int m = 0; m < NMAT; ++m) wp[m] = wbase[m] + (size_t)rowc * RB;
    const int ia = (lane & 15) >> 1;
    const int vta = ia < 2 * ntok ? ia : 2 * ntok - 1;
    const int8_t* xa = xq + (size_t)vta * COLS;

    float st[LL > 0 ? LL : 1][NMAT][N];          // binary-counter stack of merged slot sums
    float res[NMAT][N];
#pragma unroll
    for (int m = 0; m < NMAT; ++m)
#pragma unroll
        for (int n = 0; n < N; ++n) { res[m][n] = 0.f; for (int k = 0; k < (LL > 0 ? LL : 1); ++k) st[k][m][n] = 0.f; }

    typename V::Raw ring[D][NIT][NMAT];
    auto issue = [&](int Lq, auto slot) {
        constexpr int SL = decltype(slot)::value;
        const int q = Lq / LPB, sub = Lq % LPB;
#pragma unroll
        for (int it = 0; it < NIT; ++it)
#pragma unroll
            for (int m = 0; m < NMAT; ++m) ring[SL][it][m] = V::load_raw(wp[m] + (size_t)(q + NB * it) * T::BB, sub);
    };
    wm_static_for(std::make_integer_sequence<int, D>(), [&](auto jc) { issue(jc.value, jc); });

#pragma unroll 1
    for (int L0 = 0; L0 < NL; L0 += D) {
        wm_static_for(std::make_integer_sequence<int, D>(), [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            const int L = L0 + j;
            const int q = L / LPB, sub = L % LPB;
            float v[NMAT][N];
#pragma unroll
            for (int m = 0; m < NMAT; ++m)
#pragma unroll
                for (int n = 0; n < N; ++n) v[m][n] = 0.f;
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int b = q + NB * it;
                typename V::WU wu[NMAT];
#pragma unroll
                for (int m = 0; m < NMAT; ++m) wu[m] = V::unpack(ring[j][it][m], sub, lds);
                wv4i a[NSL];
#pragma unroll
                for (int s = 0; s < NSL; ++s) a[s] = as_wv4(ldx16(xa + (size_t)b * T::BE + W::xoff(sub, s)));
                wv8i c[NMAT][NOUT];
#pragma unroll
                for (int m = 0; m < NMAT; ++m)
#pragma unroll
                    for (int o = 0; o < NOUT; ++o) c[m][o] = wv8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < NSL; ++s)
#pragma unroll
                    for (int m = 0; m < NMAT; ++m) {
                        const int o = W::out_of(s);
                        c[m][o] = wmma_iu8<W::BSIGN>(a[s], W::bslice(wu[m], s), c[m][o]);
                    }
#pragma unroll
                for (int n = 0; n < N; ++n) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const typename W::XS xs = W::load_xs(xm, COLS, 2 * (n < ntok ? n : ntok - 1) + t, b, sub);
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) {
                            int ci[NOUT];
#pragma unroll
                            for (int o = 0; o < NOUT; ++o) ci[o] = c[m][o][2 * n + t];
                            W::fin(wu[m], ci, xs, v[m][n]);
                        }
                    }
                }
            }
            if (L + D < NL) issue(L + D, jc);   // refill this ring slot with the slot D positions ahead
            // merge v into the stack (carry rule over the bits of L)
            bool done = false;
#pragma unroll
            for (int k = 0; k < LL; ++k) {
                if (!done) {
                    if ((L >> k) & 1) {
#pragma unroll
                        for (int m = 0; m < NMAT; ++m)
#pragma unroll
                            for (int n = 0; n < N; ++n) v[m][n] = st[k][m][n] + v[m][n];
                    } else {
#pragma unroll
                        for (int m = 0; m < NMAT; ++m)
#pragma unroll
                            for (int n = 0; n < N; ++n) st[k][m][n] = v[m][n];
                        done = true;
                    }
                }
            }
            if (L == NL - 1) {
#pragma unroll
                for (int m = 0; m < NMAT; ++m)
#pragma unroll
                    for (int n = 0; n < N; ++n) res[m][n] = v[m][n];
            }
        });
    }

#pragma unroll
    for (int n = 0; n < N; ++n) {
        float vv[NMAT];
#pragma unroll
        for (int m = 0; m < NMAT; ++m) vv[m] = res[m][n];
        ep.store(row, n, vv);
    }
}

} // namespace maavo_dev
