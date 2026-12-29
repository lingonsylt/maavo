// V4: hyper-connection half layer with the stream preparation (A0) and the down projection (A1) in one phase and an up phase (A2) with all loads issued first (V4_HCF = 1; default 0:
// unused). Not bit-identical to the int8 path of V4_HCF = 0 (the down projection takes float activations), so every window size must run it.
//
// H'_s = H_s + w_s y, sc_s = 1 / rms(H'_s), z = 1/4 sum_s sc_s D_s (g_s * H'_s): the projection is linear, so the RMS factor can be applied to the partial
// sums of a stream after the products. One wave owns 128 channels of all four streams (lane = stream * 8 + 16-channel slice) and a few rows of the down matrix:
//   1. loads its slice of H, y and g, forms H' and x = g * H' in registers (floats: no int8 quantization, no staging),
//   2. the first wave of a channel group publishes the sums of squares, the first ntok waves store H',
//   3. multiplies its rows (weight loads are issued with the activation loads, so both latencies overlap),
//   4. picks up the 16 partial sums of squares (tagged 64-bit records, no grid barrier), applies sc_s and stores one partial per (token, row, channel group).
// The up phase (hcf_up2; hcf_up for matrices other than Q6_K) adds the 16 partials of a row. A partial is computed by one wave with fixed orders, so the result depends neither on the grid size nor on NT.
#pragma once

constexpr int kHcfG = 16;          // channel groups (128 channels each)
constexpr int kHcfRB = 10;         // rows per batch: all rows of a wave on grids of 52 workgroups or more (260 / (52 * 8 / 16))
// tag of the records of a phase = kHcfTag | (layer * 32 + kind + 1): differs from the previous hc phase of the launch and, for the first one, from the last one of any earlier launch that
// ran to its end, the only records a reader can find before the new ones (after a launch that gave up at a barrier the host clears the records: Engine::Impl::clear_aborted_window); the upper half is no XMeta::s1 the int8 path could have left in xm_h
constexpr unsigned kHcfTag = 0x5A5A0000u;
// buffers of the int8 path that are free here: xq_h [W][2][8192] bytes = partials of rows 0..255 [n][row][g]; xm_h [16384 B] = records [n][s][g], then partials of the inject rows [n][4][g]
__device__ __forceinline__ float* hcf_part(const PGlobalW* G, int n, int row) {
    return row < 256 ? reinterpret_cast<float*>((int8_t*)G->xq_h) + ((size_t)n * 256 + row) * kHcfG
                     : reinterpret_cast<float*>((char*)G->xm_h + 4096) + ((size_t)n * 4 + (row - 256)) * kHcfG;
}
__device__ __forceinline__ unsigned long long* hcf_sq(const PGlobalW* G, int n, int s, int g) {
    return reinterpret_cast<unsigned long long*>((void*)G->xm_h) + (n * 4 + s) * kHcfG + g;
}
__device__ __forceinline__ float cub(unsigned w, int k) { return (float)((w >> (8 * k)) & 0xFFu); }

template <int NT, class Wait>
__device__ __forceinline__ void hcf_down(const PGlobalW* G, const PHc& hc, int hidx, int pend, int cur, int phase, const Wait& wait) {
    constexpr bool early = !std::is_same_v<Wait, NoWait>;   // the weights are requested in front of the barrier
    const int t = M76_T, lane = t & 31;
    const int nw = (int)gridDim.x * 8, W = (int)blockIdx.x * 8 + (int)__builtin_amdgcn_readfirstlane(t >> 5);
    const int cg = W * kHcfG / nw, w0 = (cg * nw + kHcfG - 1) / kHcfG, w1 = ((cg + 1) * nw + kHcfG - 1) / kHcfG, nc = w1 - w0, j = W - w0;
    const int rows = hc.down.rows, r0 = j * rows / nc, r1 = (j + 1) * rows / nc;
    const int s = lane >> 3, si = s * kE + cg * 128 + (lane & 7) * 16;
    const unsigned tag = kHcfTag | (unsigned)(phase + 1);
    const uint8_t* wp = (const uint8_t*)hc.down.w + (size_t)(s * 64 + cg * 4 + ((lane >> 1) & 3)) * 34;
    const size_t rb = (size_t)(hc.down.cols / 32) * 34;

    float gn[16], x[NT][16], ssq[NT];
    u32x4 q[kHcfRB];
    unsigned dh[kHcfRB];
    auto issue = [&](int base) {
#pragma unroll
        for (int i = 0; i < kHcfRB; ++i) {
            const uint8_t* bp = wp + (size_t)(base + i < r1 ? base + i : base) * rb;
            q[i] = ldw16(bp + 2 + 16 * (lane & 1));
            dh[i] = ld2(bp);
        }
        asm volatile("" ::: "memory");   // the loads stay ahead of the arithmetic below
    };
    if constexpr (early) issue(r0);
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
        const float4 v = *reinterpret_cast<const float4*>((const float*)hc.norm + si + k);
        gn[k] = v.x; gn[k + 1] = v.y; gn[k + 2] = v.z; gn[k + 3] = v.w;
    }
    wait();
    // tokens in batches of two (registers)
#pragma unroll
    for (int b = 0; b < NT; b += 2) {
        constexpr int BM = NT < 2 ? 1 : 2;
        float4 h[BM][4], ya[BM][4], yb[BM][4];
        float wz[BM], sg[BM];
        const int ybase = si & (kE - 1);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const int n = b + m;
            if (n >= NT) continue;
            const float* Hs = (const float*)G->Hb + ((size_t)cur * kWMax + n) * kHD + si;
#pragma unroll
            for (int k = 0; k < 4; ++k) h[m][k] = *reinterpret_cast<const float4*>(Hs + 4 * k);
            if (pend) {
                wz[m] = G->zb[((pend - 1) * kWMax + n) * 272 + 256 + s];
                const float* y0 = (pend == 1 ? (const float*)G->ybuf : (const float*)G->routed) + (size_t)n * kE + ybase;
#pragma unroll
                for (int k = 0; k < 4; ++k) ya[m][k] = *reinterpret_cast<const float4*>(y0 + 4 * k);
                if (pend == 2) {
                    sg[m] = G->sgv[n];
                    const float* y1 = (const float*)G->shout + (size_t)n * kE + ybase;
#pragma unroll
                    for (int k = 0; k < 4; ++k) yb[m][k] = *reinterpret_cast<const float4*>(y1 + 4 * k);
                }
            }
        }
        if (!early && b + 2 >= NT) issue(r0); else asm volatile("" ::: "memory");
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const int n = b + m;
            if (n >= NT) continue;
            if (pend) {
                const float wgt = sigm(wz[m] * 0.25f) * 2.0f;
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
                float* Hd = (float*)G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD + si;
#pragma unroll
                for (int k = 0; k < 4; ++k) *reinterpret_cast<float4*>(Hd + 4 * k) = h[m][k];
            }
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a = __builtin_fmaf(h[m][k].x, h[m][k].x, a); a = __builtin_fmaf(h[m][k].y, h[m][k].y, a);
                a = __builtin_fmaf(h[m][k].z, h[m][k].z, a); a = __builtin_fmaf(h[m][k].w, h[m][k].w, a);
                x[n][4 * k] = h[m][k].x * gn[4 * k]; x[n][4 * k + 1] = h[m][k].y * gn[4 * k + 1];
                x[n][4 * k + 2] = h[m][k].z * gn[4 * k + 2]; x[n][4 * k + 3] = h[m][k].w * gn[4 * k + 3];
            }
            ssq[n] = a;
        }
    }
    if (j == 0) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            float a = ssq[n];
            a += xs(a, 1); a += xs(a, 2); a += xs(a, 4);
            if ((lane & 7) == 0) __hip_atomic_store(hcf_sq(G, n, s, cg), ((unsigned long long)tag << 32) | (unsigned)as_i(a), __ATOMIC_RELAXED, AGENT);
        }
    }
    float sc[NT], xsum[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) a += x[n][k];
        xsum[n] = -128.f * a;
    }
    for (int base = r0; base < r1; base += kHcfRB) {
        if (base != r0) issue(base);
        float v[kHcfRB][NT];
#pragma unroll
        for (int i = 0; i < kHcfRB; ++i) {
            const unsigned wu[4] = {q[i].x ^ 0x80808080u, q[i].y ^ 0x80808080u, q[i].z ^ 0x80808080u, q[i].w ^ 0x80808080u};   // w + 128: one conversion per weight
            const float d = h2f(dh[i]);
            float acc[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) acc[n] = xsum[n];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float wf = cub(wu[k >> 2], k & 3);
#pragma unroll
                for (int n = 0; n < NT; ++n) acc[n] = __builtin_fmaf(wf, x[n][k], acc[n]);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) v[i][n] = acc[n] * d;
        }
#pragma unroll
        for (int m = 1; m <= 4; m <<= 1)
#pragma unroll
            for (int i = 0; i < kHcfRB; ++i)
#pragma unroll
                for (int n = 0; n < NT; ++n) v[i][n] += xs(v[i][n], m);
        if (base == r0) {   // sc of the lane's stream from the 16 partial sums of squares
            unsigned long long rec[NT][2];
            unsigned spins = 0;
            unsigned long long t0 = 0;
            for (;;) {
                bool ok = true;
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int k = 0; k < 2; ++k) rec[n][k] = __hip_atomic_load(hcf_sq(G, n, s, (lane & 7) + 8 * k), __ATOMIC_RELAXED, AGENT);
#pragma unroll
                for (int n = 0; n < NT; ++n) ok = ok && (unsigned)(rec[n][0] >> 32) == tag && (unsigned)(rec[n][1] >> 32) == tag;
                if (__builtin_amdgcn_ballot_w32(!ok) == 0) break;
                if (t0 == 0) t0 = wall_clock64();
                if (((++spins) & 63u) == 0 && (sload_glc(&G->ctl->abort) || wall_clock64() - t0 > M37_BAR_TIMEOUT)) {
                    if (lane == 0) __hip_atomic_store(&G->ctl->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                    break;
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                float a = as_f((int)(unsigned)rec[n][0]) + as_f((int)(unsigned)rec[n][1]);
                a += xs(a, 1); a += xs(a, 2); a += xs(a, 4);
                sc[n] = 1.0f / sqrtf(a / (float)kE + G->rms_eps);
                if (W == 0 && (lane & 7) == 0) G->scl[(hidx * kWMax + n) * 4 + s] = sc[n];
            }
        }
#pragma unroll
        for (int i = 0; i < kHcfRB; ++i)
#pragma unroll
            for (int n = 0; n < NT; ++n) v[i][n] *= sc[n];
#pragma unroll
        for (int m = 8; m <= 16; m <<= 1)
#pragma unroll
            for (int i = 0; i < kHcfRB; ++i)
#pragma unroll
                for (int n = 0; n < NT; ++n) v[i][n] += xs(v[i][n], m);
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < kHcfRB; ++i)
#pragma unroll
                for (int n = 0; n < NT; ++n)
                    if (base + i < r1) hcf_part(G, n, base + i)[cg] = v[i][n];
        }
    }
}

// sum of the 16 partials of a row (fixed order)
__device__ __forceinline__ float hcf_sum16(const float4 (&p)[4]) {
    const float4 a = make_float4(p[0].x + p[1].x, p[0].y + p[1].y, p[0].z + p[1].z, p[0].w + p[1].w);
    const float4 b = make_float4(p[2].x + p[3].x, p[2].y + p[3].y, p[2].z + p[3].z, p[2].w + p[3].w);
    return ((a.x + b.x) + (a.y + b.y)) + ((a.z + b.z) + (a.w + b.w));
}

// A2 with the low-rank vector summed from the partials (rest as a2_phase)
template <int NT>
__device__ __forceinline__ void hcf_up(const PGlobalW* G, const PHc& hc, int hidx, int cur, int ntok) {
    const int t = M76_T, w = (t >> 5), lane = t & 31, nwg = gridDim.x, wg = blockIdx.x;
    if (wg == nwg - 1 && t < 4 * ntok && hc.down.rows > 256) {   // the inject values for the update of the next half layer
        const int n = t >> 2, r = t & 3;
        float4 p[4];
        const float* src = hcf_part(G, n, 256 + r);
#pragma unroll
        for (int k = 0; k < 4; ++k) p[k] = *reinterpret_cast<const float4*>(src + 4 * k);
        G->zb[(hidx * kWMax + n) * 272 + 256 + r] = hcf_sum16(p);
    }
    if (wg >= 64) return;
    int8_t* lq = reinterpret_cast<int8_t*>(s_act);                       // [NT][2][256]
    XMeta* lm = reinterpret_cast<XMeta*>(s_act + 2048);                  // [NT][2][8]
    float* gl = reinterpret_cast<float*>(s_act + 2560);                  // [NT][128]
    float4 p[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const float* src = hcf_part(G, n, 0) + (size_t)t * kHcfG;
#pragma unroll
        for (int k = 0; k < 4; ++k) p[n][k] = *reinterpret_cast<const float4*>(src + 4 * k);
    }
    float v[NT];
    QW q[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) v[n] = silu_f(hcf_sum16(p[n]) * 0.25f);
    quant_wave_n<NT>(v, q);
#pragma unroll
    for (int n = 0; n < NT; ++n) put_q(lq + n * 2 * 256, lm + n * 2 * 8, 256, t, w, q[n]);
    __syncthreads();
    for (int tile = wg; tile < 64; tile += nwg) {
        const int i0 = tile * 32;
        if (hc.up.type == 0) up_tile<PolQ8_0, NT, 8>(hc.up, i0, lq, lm, ntok, gl);
        else if (hc.up.type == 4) up_tile<PolQ4_K, NT, 4>(hc.up, i0, lq, lm, ntok, gl);
        else if (hc.up.type == 1) up_tile<PolQ5_K, NT, 4>(hc.up, i0, lq, lm, ntok, gl);
        else up_tile<PolQ6_K, NT, 2>(hc.up, i0, lq, lm, ntok, gl);
        __syncthreads();
        for (int n = w; n < ntok; n += 8) {   // one wave per token
            const float* Hn = G->Hb + ((size_t)cur * kWMax + n) * kHD;
            const int i = i0 + lane;
            float sum = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float xn = Hn[s * kE + i] * G->scl[(hidx * kWMax + n) * 4 + s] * hc.norm[s * kE + i];
                sum += xn * sigm(gl[n * 128 + s * 32 + lane]);
            }
            const float a = 0.25f * sum;
            G->a_f32[(size_t)n * kE + i] = a;
            const QW q = quant_wave(a);
            put_q(G->xq_a + (size_t)n * 2 * kE, reinterpret_cast<XMeta*>(G->xm_a) + (size_t)n * 2 * (kE / 32), kE, i, tile, q);
        }
        __syncthreads();
    }
}

// The up phase for Q6_K matrices with every load issued at the start of the phase (partials of lo, weights, H', norm: all addresses are known) and the one or two
// tiles of a workgroup computed together. Same arithmetic as hcf_up (low-rank vector quantized per 32, V2<PolQ6_K>::dotu in the order token term 0, 1).
template <int NT, class Wait>
__device__ __forceinline__ void hcf_up2(const PGlobalW* G, const PHc& hc, int hidx, int cur, const Wait& wait) {
    constexpr bool early = !std::is_same_v<Wait, NoWait>;   // the weights are requested in front of the barrier
    using V = V2<PolQ6_K>;
    constexpr int TL = 2, RW = 2;     // tiles together, rows per wave and tile and slot
    const int t = M76_T, lane = t & 31, nwg = gridDim.x, wg = blockIdx.x;
    const int w = __builtin_amdgcn_readfirstlane(t >> 5);
    int8_t* lq = reinterpret_cast<int8_t*>(s_act);                       // [NT][2][256]
    XMeta* lm = reinterpret_cast<XMeta*>(s_act + 2048);                  // [NT][2][8]
    float* gl = reinterpret_cast<float*>(s_act + 2560);                  // [TL][NT][128]
    for (int base = wg; base < 64; base += TL * nwg) {
        const int nt = base + nwg < 64 ? 2 : 1;
        float4 p[NT][4], pi[4];
        const bool inj = base == nwg - 1 && w == 0 && hc.down.rows > 256;   // the inject values for the update of the next half layer
        V::Raw raw[TL][RW];
        const auto weights = [&] {   // row r = (w * RW + i) * 8 + slot of a tile's 128 virtual rows (stream = r >> 5, channel = r & 31)
#pragma unroll
            for (int q = 0; q < TL; ++q) {
                if (q < nt) {
#pragma unroll
                    for (int i = 0; i < RW; ++i) {
                        const int r = (w * RW + i) * 8 + (lane >> 2);
                        raw[q][i] = V::load_raw((const uint8_t*)hc.up.w + (size_t)((r >> 5) * kE + (base + q * nwg) * 32 + (r & 31)) * PolQ6_K::BB, lane & 3);
                    }
                }
            }
        };
        if constexpr (early) {
            weights();
            asm volatile("" ::: "memory");
            wait();
        }
        if (base == wg) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float* src = hcf_part(G, n, 0) + (size_t)t * kHcfG;
#pragma unroll
                for (int k = 0; k < 4; ++k) p[n][k] = *reinterpret_cast<const float4*>(src + 4 * k);
            }
            if (inj) {
                const float* src = hcf_part(G, lane < 4 * NT ? lane >> 2 : 0, 256 + (lane & 3));
#pragma unroll
                for (int k = 0; k < 4; ++k) pi[k] = *reinterpret_cast<const float4*>(src + 4 * k);
            }
        }
        if constexpr (!early) weights();
        // inputs of the mix: wave (tile q, token n)
        const int mq = w / NT, mn = w - mq * NT, mt = base + (mq < nt ? mq : 0) * nwg;
        const bool mix = mq < nt;
        const int mi = mt * 32 + lane;
        float hv[4], nv[4], sv[4];
        if (mix) {
            const float* Hn = (const float*)G->Hb + ((size_t)cur * kWMax + mn) * kHD;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                hv[s] = Hn[s * kE + mi];
                nv[s] = hc.norm[s * kE + mi];
                sv[s] = G->scl[(hidx * kWMax + mn) * 4 + s];
            }
        }
        asm volatile("" ::: "memory");   // the loads stay ahead of the arithmetic
        if (base == wg) {
            float v[NT];
            QW q[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) v[n] = silu_f(hcf_sum16(p[n]) * 0.25f);
            quant_wave_n<NT>(v, q);
#pragma unroll
            for (int n = 0; n < NT; ++n) put_q(lq + n * 2 * 256, lm + n * 2 * 8, 256, t, w, q[n]);
            if (inj && lane < 4 * NT) G->zb[(hidx * kWMax + (lane >> 2)) * 272 + 256 + (lane & 3)] = hcf_sum16(pi);
        }
        __syncthreads();
        float acc[TL][RW][NT];
#pragma unroll
        for (int q = 0; q < TL; ++q) {
            if (q < nt) {
                V::WU wu[RW];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    wu[i] = V::unpack(raw[q][i], lane & 3, nullptr);
#pragma unroll
                    for (int n = 0; n < NT; ++n) acc[q][i][n] = 0.f;
                }
#pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const PolQ6_K::X x = PolQ6_K::load_x(lq, lm, 256, 2 * n + tm, 0, lane & 3);
#pragma unroll
                        for (int i = 0; i < RW; ++i) V::dotu(wu[i], x, acc[q][i][n]);
                    }
                }
#pragma unroll
                for (int m = 1; m <= 2; m <<= 1)
#pragma unroll
                    for (int i = 0; i < RW; ++i)
#pragma unroll
                        for (int n = 0; n < NT; ++n) acc[q][i][n] += xs(acc[q][i][n], m);
                if ((lane & 3) == 0) {
#pragma unroll
                    for (int i = 0; i < RW; ++i)
#pragma unroll
                        for (int n = 0; n < NT; ++n) gl[(q * NT + n) * 128 + (w * RW + i) * 8 + (lane >> 2)] = acc[q][i][n];
                }
            }
        }
        __syncthreads();
        if (mix) {
            float sum = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float xn = hv[s] * sv[s] * nv[s];
                sum += xn * sigm(gl[(mq * NT + mn) * 128 + s * 32 + lane]);
            }
            const float a = 0.25f * sum;
            G->a_f32[(size_t)mn * kE + mi] = a;
            const QW q = quant_wave(a);
            put_q(G->xq_a + (size_t)mn * 2 * kE, reinterpret_cast<XMeta*>(G->xm_a) + (size_t)mn * 2 * (kE / 32), kE, mi, mt, q);
        }
        if (base + TL * nwg < 64) __syncthreads();
    }
}
