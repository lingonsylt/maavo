// Wave-level helpers and the two-term int8 activation quantizer of the persistent decode kernel (M3.2).
// Kept in a header so the quantizer can be benchmarked on its own.
#pragma once
#include "gemv_common.h"

namespace maavo_dev {

// Lane l <-> lane l^16 of a wave32 (gfx11 v_permlanex16 with identity selects): the same value as xs(x, 16) without
// going through the LDS crossbar (ds_bpermute).
__device__ __forceinline__ float xor16(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(unsigned, x), 0x76543210u, 0xFEDCBA98u, false, false));
}
// lane ^ m (m a compile-time constant after unrolling) for wave32: DPP row_xmask for m < 16, v_permlanex16 for 16.
__device__ __forceinline__ float xs(float v, int m) {
    if (m == 16) return xor16(v);
    if (m == 8) return xor_shuf<8>(v);
    if (m == 4) return xor_shuf<4>(v);
    if (m == 2) return xor_shuf<2>(v);
    return xor_shuf<1>(v);
}
__device__ __forceinline__ int xs(int v, int m) { return as_i(xs(as_f(v), m)); }

// ---------------------------------------------------------------------------------------------
// Two-term int8 quantization of one 32-element block held one element per lane of a wave (elementwise identical to
// quant_block8 in gemv_common.h: the maxima and the integer sums do not depend on the lane mapping).
// Results: q0/q1 for this lane; lane 0 additionally gets the meta of both terms.
struct QW {
    int8_t q0, q1;
    XMeta m0, m1;
};
__device__ __forceinline__ QW quant_wave(float v) {
#pragma clang fp contract(off)
    QW o;
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, xs(amax, m));
    const float d = amax / 127.f;
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    const int q = (int)rintf(v * id);
    float s = (float)q;
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1) s += xs(s, m);
    const float so = xs(s, 16);
    const bool lo = (threadIdx.x & 31) < 16;
    o.q0 = (int8_t)q;
    o.m0.d = d;
    o.m0.s0 = (int16_t)(int)(lo ? s : so);
    o.m0.s1 = (int16_t)(int)(lo ? so : s);
    const float r = v - (float)q * d;
    float rmax = fabsf(r);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) rmax = fmaxf(rmax, xs(rmax, m));
    const float id2 = rmax > 0.f ? 127.f / rmax : 0.f;
    const int p = (int)rintf(r * id2);
    float s2 = (float)p;
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1) s2 += xs(s2, m);
    const float so2 = xs(s2, 16);
    o.q1 = (int8_t)p;
    o.m1.d = rmax / 127.f;
    o.m1.s0 = (int16_t)(int)(lo ? s2 : so2);
    o.m1.s1 = (int16_t)(int)(lo ? so2 : s2);
    return o;
}
// N independent blocks at once: every stage runs over all N before the next one starts, so the cross-lane / divide latency
// chains of the blocks overlap. Same per-element arithmetic as quant_wave.
template <int N>
__device__ __forceinline__ void quant_wave_n(const float (&v)[N], QW (&o)[N]) {
#pragma clang fp contract(off)
    const bool lo = (threadIdx.x & 31) < 16;
    float amax[N], s[N], so[N], q[N], r[N], rmax[N], s2[N], so2[N];
#pragma unroll
    for (int j = 0; j < N; ++j) amax[j] = fabsf(v[j]);
#pragma unroll
    for (int j = 0; j < N; ++j) amax[j] = fmaxf(amax[j], xor16(amax[j]));
#pragma unroll
    for (int m = 8; m > 0; m >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) amax[j] = fmaxf(amax[j], xs(amax[j], m));
    float d[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        d[j] = amax[j] / 127.f;
        const float id = amax[j] > 0.f ? 127.f / amax[j] : 0.f;
        const int qi = (int)rintf(v[j] * id);
        q[j] = (float)qi;
        s[j] = q[j];
        o[j].q0 = (int8_t)qi;
        o[j].m0.d = d[j];
    }
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) s[j] += xs(s[j], m);
#pragma unroll
    for (int j = 0; j < N; ++j) so[j] = xor16(s[j]);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        o[j].m0.s0 = (int16_t)(int)(lo ? s[j] : so[j]);
        o[j].m0.s1 = (int16_t)(int)(lo ? so[j] : s[j]);
        r[j] = v[j] - q[j] * d[j];
        rmax[j] = fabsf(r[j]);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) rmax[j] = fmaxf(rmax[j], xor16(rmax[j]));
#pragma unroll
    for (int m = 8; m > 0; m >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) rmax[j] = fmaxf(rmax[j], xs(rmax[j], m));
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float id2 = rmax[j] > 0.f ? 127.f / rmax[j] : 0.f;
        const int p = (int)rintf(r[j] * id2);
        s2[j] = (float)p;
        o[j].q1 = (int8_t)p;
        o[j].m1.d = rmax[j] / 127.f;
    }
#pragma unroll
    for (int m = 1; m <= 8; m <<= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) s2[j] += xs(s2[j], m);
#pragma unroll
    for (int j = 0; j < N; ++j) so2[j] = xor16(s2[j]);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        o[j].m1.s0 = (int16_t)(int)(lo ? s2[j] : so2[j]);
        o[j].m1.s1 = (int16_t)(int)(lo ? so2[j] : s2[j]);
    }
}
// store a block: term t of the vector goes to xq[t * cols + elem], meta to xm[t * nblk32 + blk]
__device__ __forceinline__ void put_q(int8_t* xq, XMeta* xm, int cols, int elem, int blk, const QW& q) {
    const int nb = cols >> 5;
    xq[elem] = q.q0;
    xq[cols + elem] = q.q1;
    if ((threadIdx.x & 31) == 0) {
        xm[blk] = q.m0;
        xm[nb + blk] = q.m1;
    }
}


} // namespace maavo_dev
