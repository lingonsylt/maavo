// Hyper-connections. The residual H has four streams of 2048 channels. In front of a token mixer, of the experts and of the head:
//     H_s <- H_s + 2 sigm(w_s / 4) y               y: output of the half layer before, w: its inject weights, a row of D per stream
//     x_s  = H_s / rms(H_s) * g_s                  g: norm weights
//     lo   = silu(1/4 sum_s D_s x_s)               D: down projection to 256 values
//     a    = 1/4 sum_s x_s * sigm(U_s lo)          U: up projection; a: input of the half layer
//
// Down phase: update, norm and down projection in one. The projection is linear, so the scale 1 / rms can be applied to the partial sums of a stream. A wave owns 128 channels of all four streams
// (lane = 8 * stream + slice of 16 channels) and a few rows of D. It multiplies floats: the values never pass through memory. The scale needs the sum of squares of the whole stream: the first wave
// of a channel group publishes the group's share, and every wave picks up the 16 shares when it has done its products, without a grid barrier.
// Up phase: adds the 16 partial sums of a row, projects up and mixes.
#pragma once
#include "decode_flow.h"

constexpr int kDownRows = 11;     // rows of a wave at once: all it has on a grid of 48 workgroups or more

// Scale and minimum of sub-block `sub` of a Q4_K or Q5_K block with the header hd: six bits each, those of the sub-blocks 4..7 in two parts
__device__ __forceinline__ void sub_scales(const u32x4& hd, int sub, float& sc, float& mn) {
    const int i = 8 * (sub & 3);
    const unsigned a = hd.y >> i, b = hd.z >> i, c = hd.w >> i;
    sc = h2f(hd.x & 0xFFFFu) * (float)(sub < 4 ? a & 63u : (c & 15u) | ((a >> 2) & 48u));
    mn = h2f(hd.x >> 16) * (float)(sub < 4 ? b & 63u : ((c >> 4) & 15u) | ((b >> 2) & 48u));
}

// The 16 weights of a lane in a row of D
template <class T> struct Slice;
template <>
struct Slice<PolQ8_0> {
    static constexpr int RB = kHD / 32 * 34;
    struct Raw { u32x4 q; unsigned d; };
    unsigned qo, d;
    __device__ __forceinline__ Slice(int s, int group, int lane) {
        const unsigned b = (unsigned)(s * (kE / 32) + group * 4 + ((lane & 7) >> 1)) * 34;
        qo = byte_off(b + 2 + 16 * (lane & 1));
        d = byte_off(b);
    }
    __device__ __forceinline__ Raw load(const uint8_t PK_AS* row) const { return {at<u32x4>(row, qo), at<u16u>(row, d)}; }
    // v[n] = sum of w_k x[n][k]; sum[n] = sum of x[n][k]
    template <int N>
    __device__ __forceinline__ void dot(const Raw& r, const float (&x)[N][16], const float (&sum)[N], float (&v)[N]) const {
        const unsigned w[4] = {r.q.x ^ 0x80808080u, r.q.y ^ 0x80808080u, r.q.z ^ 0x80808080u, r.q.w ^ 0x80808080u};   // w + 128: one instruction converts an unsigned byte
        const float scale = h2f(r.d);
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] = -128.f * sum[n];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float wf = (float)((w[k >> 2] >> (8 * (k & 3))) & 0xFFu);
#pragma unroll
            for (int n = 0; n < N; ++n) v[n] = __builtin_fmaf(wf, x[n][k], v[n]);
        }
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] = v[n] * scale;
    }
};
template <bool Q5>
struct Slice<PolK45<Q5>> {
    static constexpr int BB = PolK45<Q5>::BB, RB = kHD / 256 * BB;
    struct Raw { u32x4 hd, q, h; };
    const int sub, half;          // sub-block of 32, which of its halves
    unsigned hd, qo, ho;
    __device__ __forceinline__ Slice(int s, int group, int lane) : sub((group & 1) * 4 + ((lane & 7) >> 1)), half(lane & 1) {
        const unsigned b = (unsigned)(s * (kE / 256) + (group >> 1)) * BB;
        hd = byte_off(b);
        qo = byte_off(b + (Q5 ? 48 : 16) + (sub >> 1) * 32 + half * 16);
        ho = byte_off(b + 16 + half * 16);
    }
    __device__ __forceinline__ Raw load(const uint8_t PK_AS* row) const {
        Raw r;
        r.hd = at<u32x4>(row, hd);
        r.q = at<u32x4>(row, qo);
        r.h = Q5 ? at<u32x4>(row, ho) : r.q;
        return r;
    }
    template <int N>
    __device__ __forceinline__ void dot(const Raw& r, const float (&x)[N][16], const float (&sum)[N], float (&v)[N]) const {
        float sc, mn;
        sub_scales(r.hd, sub, sc, mn);
        const unsigned q[4] = {r.q.x, r.q.y, r.q.z, r.q.w}, h[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
        unsigned w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ((q[k] >> (4 * (sub & 1))) & 0x0f0f0f0fu) | (Q5 ? ((h[k] >> sub) & 0x01010101u) << 4 : 0u);
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float wf = (float)((w[k >> 2] >> (8 * (k & 3))) & 0xFFu);
#pragma unroll
            for (int n = 0; n < N; ++n) v[n] = __builtin_fmaf(wf, x[n][k], v[n]);
        }
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] = __builtin_fmaf(v[n], sc, -(mn * sum[n]));
    }
};

// Weight of a half layer's output y in a stream
__device__ __forceinline__ float inject_weight(float w) { return sigm(w * 0.25f) * 2.0f; }

// tag: a value that no record of this launch or of the one before has
template <int NT, class T>
__device__ __forceinline__ void phase_hc_down(const PGlobalW* G, const PHc& hc, int pend, int cur, unsigned tag, const Here& me, Gate& gate) {
    using S = Slice<T>;
    const int lane = me.lane, s = lane >> 3;
    const int waves = me.nwg * 8, W = me.wg * 8 + me.wave;
    const int group = W * kHcParts / waves, first = (group * waves + kHcParts - 1) / kHcParts, end = ((group + 1) * waves + kHcParts - 1) / kHcParts, j = W - first;   // wave j of the channel group
    const int rows = hc.down.rows, r0 = j * rows / (end - first), r1 = (j + 1) * rows / (end - first);
    const int ch = group * 128 + (lane & 7) * 16;                                                   // first channel of the lane
    const unsigned si = (unsigned)(s * kE + ch);
    const S slice(s, group, lane);
    const uint8_t PK_AS* const w = pin((const uint8_t PK_AS*)hc.down.w);

    typename S::Raw raw[kDownRows];
    const auto weights = [&](int from) {
#pragma unroll
        for (int i = 0; i < kDownRows; ++i) raw[i] = slice.load(w + (size_t)min(from + i, r1 - 1) * S::RB);
        issued();
    };
    weights(r0);
    float g[16];
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
        const float4 v = at<float4>(hc.norm, (si + k) * 4);
        g[k] = v.x; g[k + 1] = v.y; g[k + 2] = v.z; g[k + 3] = v.w;
    }
    gate.pass();

    // updated residual, its share of the sum of squares, activations; two tokens at a time (registers)
    float x[NT][16], sq[NT];
#pragma unroll
    for (int b = 0; b < NT; b += 2) {
        constexpr int BM = NT < 2 ? 1 : 2;
        float4 h[BM][4], ya[BM][4], yb[BM][4];
        float wz[BM], sg[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const int n = b + m;
            if (n >= NT) continue;
            const float PK_AS* from = G->Hb + ((size_t)cur * kWMax + n) * kHD + si;
#pragma unroll
            for (int k = 0; k < 4; ++k) h[m][k] = *reinterpret_cast<const float4 PK_AS*>(from + 4 * k);
            if (pend) {
                wz[m] = G->hc_inj[((pend - 1) * kWMax + n) * kHC + s];
                const float PK_AS* y0 = (pend == 1 ? G->ybuf : G->routed) + (size_t)n * kE + ch;
#pragma unroll
                for (int k = 0; k < 4; ++k) ya[m][k] = *reinterpret_cast<const float4 PK_AS*>(y0 + 4 * k);
                if (pend == 2) {
                    sg[m] = G->sgv[n];
                    const float PK_AS* y1 = G->shout + (size_t)n * kE + ch;
#pragma unroll
                    for (int k = 0; k < 4; ++k) yb[m][k] = *reinterpret_cast<const float4 PK_AS*>(y1 + 4 * k);
                }
            }
        }
        issued();
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const int n = b + m;
            if (n >= NT) continue;
            if (pend) {
                const float wgt = inject_weight(wz[m]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 y = ya[m][k];
                    if (pend == 2) {
                        y.x = __builtin_fmaf(yb[m][k].x, sg[m], y.x); y.y = __builtin_fmaf(yb[m][k].y, sg[m], y.y);
                        y.z = __builtin_fmaf(yb[m][k].z, sg[m], y.z); y.w = __builtin_fmaf(yb[m][k].w, sg[m], y.w);
                    }
                    h[m][k].x = __builtin_fmaf(y.x, wgt, h[m][k].x); h[m][k].y = __builtin_fmaf(y.y, wgt, h[m][k].y);
                    h[m][k].z = __builtin_fmaf(y.z, wgt, h[m][k].z); h[m][k].w = __builtin_fmaf(y.w, wgt, h[m][k].w);
                }
            }
            if (j == n) {
                float PK_AS* to = G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD + si;
#pragma unroll
                for (int k = 0; k < 4; ++k) *reinterpret_cast<float4 PK_AS*>(to + 4 * k) = h[m][k];
            }
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a = __builtin_fmaf(h[m][k].x, h[m][k].x, a); a = __builtin_fmaf(h[m][k].y, h[m][k].y, a);
                a = __builtin_fmaf(h[m][k].z, h[m][k].z, a); a = __builtin_fmaf(h[m][k].w, h[m][k].w, a);
                x[n][4 * k] = h[m][k].x * g[4 * k]; x[n][4 * k + 1] = h[m][k].y * g[4 * k + 1];
                x[n][4 * k + 2] = h[m][k].z * g[4 * k + 2]; x[n][4 * k + 3] = h[m][k].w * g[4 * k + 3];
            }
            sq[n] = a;
        }
    }
    unsigned long long PK_AS* const share = G->hc_sq + s * kHcParts;                                // of token 0 and the lane's stream; token n: 4 streams further on
    if (j == 0) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            float a = sq[n];
            a += xs(a, 1); a += xs(a, 2); a += xs(a, 4);
            if ((lane & 7) == 0) __hip_atomic_store((unsigned long long*)share + n * kHC * kHcParts + group, ((unsigned long long)tag << 32) | (unsigned)as_i(a), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    using Res = Grid<NT, kDownRows>;
    float sum[NT], scale = 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) a += x[n][k];
        sum[n] = a;
    }
    for (int from = r0; from < r1; from += kDownRows) {
        if (from != r0) weights(from);
        Floats<Res::K> v = {};
#pragma unroll
        for (int i = 0; i < kDownRows; ++i) {
            float a[NT];
            slice.dot(raw[i], x, sum, a);
#pragma unroll
            for (int n = 0; n < NT; ++n) v.v[Res::index(n, i)] = a[n];
        }
        auto part = lane_sums<3, 1, Res::have()>(v);   // over the lanes of a stream
        if (from == r0) {   // the scale of the lane's stream and token
            unsigned long long rec[NT][2];
            unsigned spins = 0;
            unsigned long long t0 = 0;
            for (;;) {
                bool ok = true;
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int k = 0; k < 2; ++k) rec[n][k] = __hip_atomic_load((const unsigned long long*)share + n * kHC * kHcParts + (lane & 7) + 8 * k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
                for (int n = 0; n < NT; ++n) ok = ok && (unsigned)(rec[n][0] >> 32) == tag && (unsigned)(rec[n][1] >> 32) == tag;
                if (__builtin_amdgcn_ballot_w32(!ok) == 0) break;
                if (t0 == 0) t0 = wall_clock64();
                if (((++spins) & 63u) == 0 && (load_now(&G->ctl->abort) || wall_clock64() - t0 > kGiveUp)) {
                    if (lane == 0) __hip_atomic_store((unsigned*)&G->ctl->abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
            }
            Floats<Grid<NT, 1>::K> a = {};
#pragma unroll
            for (int n = 0; n < NT; ++n) a.v[n] = as_f((int)(unsigned)rec[n][0]) + as_f((int)(unsigned)rec[n][1]);
            scale = 1.0f / sqrtf(lane_sums<3, 1, Grid<NT, 1>::have()>(a).v[0] / (float)kE + G->rms_eps);
            if (W == 0 && (lane & 7) < NT) G->hc_scl[(lane & 7) * kHC + s] = scale;
        }
#pragma unroll
        for (int k = 0; k < (int)(sizeof part / 4); ++k) part.v[k] *= scale;
        const auto sums = lane_sums<2, 8, halved(halved(halved(Res::have())))>(part);
#pragma unroll
        for (int k = 0; k < (int)(sizeof sums / 4); ++k) {
            const int at = k * 32 + lane, n = Res::token(at), i = Res::row(at);
            if (at < Res::K && n < NT && i < kDownRows && from + i < r1) G->hc_part[((size_t)n * kHcRows + from + i) * kHcParts + group] = sums.v[k];
        }
    }
}

// The 16 partial sums of a row of D, and their sum
struct Parts {
    float4 p[4];
    __device__ __forceinline__ void load(const float PK_AS* from) {
#pragma unroll
        for (int k = 0; k < 4; ++k) p[k] = *reinterpret_cast<const float4 PK_AS*>(from + 4 * k);
    }
    __device__ __forceinline__ float sum() const {
        const float4 a = make_float4(p[0].x + p[1].x, p[0].y + p[1].y, p[0].z + p[1].z, p[0].w + p[1].w);
        const float4 b = make_float4(p[2].x + p[3].x, p[2].y + p[3].y, p[2].z + p[3].z, p[2].w + p[3].w);
        return ((a.x + b.x) + (a.y + b.y)) + ((a.z + b.z) + (a.w + b.w));
    }
};

// half: where the inject weights of the half layer go (0 mixer, 1 experts). Every address is known at the start, so all loads are requested first. A tile is 32 channels of the four streams; the
// one or two tiles of a workgroup are computed together.
template <int NT, class T>
__device__ __forceinline__ void phase_hc_up(const PGlobalW* G, const PHc& hc, int half, int cur, const Here& me, Gate& gate) {
    using L = LaneAt<T>;
    using Sh = RowShape<T, 256>;
    constexpr int TILES = kE / 32, TL = 2, RW = kHC * 32 / (8 * Sh::RS);   // tiles together; rows of a wave per tile and row slot
    constexpr int MIX = (TL * NT + 7) / 8;                                 // shares of the mix per wave
    static_assert(Sh::NIT == 1 && RW * 8 * Sh::RS == kHC * 32);
    const int t = me.t, w = me.wave, lane = me.lane, nwg = me.nwg;
    const L la = Sh::lane_at(lane);
    const XAt<T> xa(Sh::block(lane), Sh::part(lane), true);
    // s_x: the low vectors of the tokens, planes and records, then what the rows give, [TL][NT][128]
    constexpr int RECS = NT * 512, SUMS = RECS + NT * rec_bytes(256);
    float* const gl = reinterpret_cast<float*>(s_x + SUMS);
    const uint8_t PK_AS* const up = pin((const uint8_t PK_AS*)hc.up.w);
    for (int base = me.wg; base < TILES; base += TL * nwg) {
        const int nt = base + nwg < TILES ? 2 : 1;
        Parts p[NT];
        typename L::Raw raw[TL][RW];
#pragma unroll
        for (int q = 0; q < TL; ++q) {   // rows r = (w * RW + i) * RS + slot of the 128 of a tile: stream r / 32, channel r % 32
            if (q < nt) {
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    const int r = (w * RW + i) * Sh::RS;
                    raw[q][i] = la.template load<0>(up + (size_t)((r >> 5) * kE + (base + q * nwg) * 32 + (r & 31)) * Sh::RB);
                }
            }
        }
        issued();
        gate.pass();
        if (base == me.wg) {
#pragma unroll
            for (int n = 0; n < NT; ++n) p[n].load(G->hc_part + ((size_t)n * kHcRows + t) * kHcParts);
        }
        // the mix: share NT * q + n is token n of tile q
        struct { float h[kHC], norm[kHC], scale[kHC]; } in[MIX];
        const auto share = [&](int i, const auto& f) {
            const int at = w + 8 * i, q = at / NT, n = at - q * NT;
            if (q < nt) f(q, n, base + q * nwg);
        };
#pragma unroll
        for (int i = 0; i < MIX; ++i) {
            share(i, [&](int, int n, int tile) {
                const int ch = tile * 32 + lane;
                const float PK_AS* H = G->Hb + ((size_t)cur * kWMax + n) * kHD;
#pragma unroll
                for (int s = 0; s < kHC; ++s) {
                    in[i].h[s] = H[s * kE + ch];
                    in[i].norm[s] = hc.norm[s * kE + ch];
                    in[i].scale[s] = G->hc_scl[n * kHC + s];
                }
            });
        }
        issued();
        if (base == me.wg) {
            float v[NT];
            Quant q[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) v[n] = silu(p[n].sum() * 0.25f);
            quantize(v, q);
#pragma unroll
            for (int n = 0; n < NT; ++n) put_quant<true>(reinterpret_cast<int8_t*>(s_x), s_x + RECS, 256, n, w, q[n]);
        }
        lds_sync();
        float x[MIX][kHC];
#pragma unroll
        for (int i = 0; i < MIX; ++i)
#pragma unroll
            for (int s = 0; s < kHC; ++s) x[i][s] = in[i].h[s] * in[i].scale[s] * in[i].norm[s];
#pragma unroll
        for (int i = 0; i < MIX; ++i) need(x[i][0], x[i][1], x[i][2], x[i][3]);   // three registers become one before the products need them
        float acc[TL][RW * NT];
#pragma unroll
        for (int q = 0; q < TL; ++q) {
            if (q < nt) {
                typename L::WU wu[RW];
#pragma unroll
                for (int i = 0; i < RW; ++i) wu[i] = la.unpack(raw[q][i], nullptr);
#pragma unroll
                for (int i = 0; i < RW * NT; ++i) acc[q][i] = 0.f;
                constexpr bool AHEAD = one_ahead<typename L::X>();
                typename L::X low[NT];
                low[0] = xa.staged(0, 256, RECS);
#pragma unroll
                for (int n = 0; n < NT; ++n) {   // as in Flow::compute
                    const int m = n + AHEAD;
                    if (m > 0 && m < NT) low[m] = xa.staged(m * 512, 256, RECS + m * rec_bytes(256));
                    issued();
                    low[n].arrive();
                    add_rows<L>(wu, low[n], &acc[q][n], NT);
#pragma unroll
                    for (int i = 0; i < RW; ++i) need(acc[q][i * NT + n]);
                }
                using Res = Grid<NT, RW>;
                Floats<Res::K> a = {};
#pragma unroll
                for (int i = 0; i < RW; ++i)
#pragma unroll
                    for (int n = 0; n < NT; ++n) a.v[Res::index(n, i)] = acc[q][i * NT + n];
                const auto sums = lane_sums<Sh::LL, 1, Res::have()>(a);
#pragma unroll
                for (int k = 0; k < (int)(sizeof sums / 4); ++k) {
                    const int at = (k << Sh::LL) + Sh::place(lane), n = Res::token(at), i = Res::row(at);
                    if (at < Res::K && n < NT) gl[(q * NT + n) * 128 + (w * RW + i) * Sh::RS + Sh::slot(lane)] = sums.v[k];
                }
                issued();   // one tile after the other: the sums of both need more registers than there are
            }
        }
        lds_sync();
#pragma unroll
        for (int i = 0; i < MIX; ++i) {
            share(i, [&](int q, int n, int tile) {
                float sum = 0.f;
#pragma unroll
                for (int s = 0; s < kHC; ++s) sum += x[i][s] * sigm(gl[(q * NT + n) * 128 + s * 32 + lane]);
                const float a = 0.25f * sum;
                G->a_f32[(size_t)n * kE + tile * 32 + lane] = a;
                put_quant(G->xq_a, G->xm_a, kE, n, tile, quantize(a));
            });
        }
        if (base == nwg - 1 && w == 7 && hc.down.rows > 256 && lane < kHC * NT) {   // the inject weights: by the wave with the least to do in a workgroup with one tile
            Parts p;
            p.load(G->hc_part + ((size_t)(lane / kHC) * kHcRows + 256 + lane % kHC) * kHcParts);
            G->hc_inj[(half * kWMax + lane / kHC) * kHC + lane % kHC] = p.sum();
        }
        if (base + TL * nwg < TILES) lds_sync();
    }
}
