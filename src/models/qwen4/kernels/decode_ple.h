// Per-layer embedding (docs/spec, 3.3): the 16 engram rows of a token enter the residual at the start of some blocks, gated by how well their key fits the residual.
#pragma once
#include "decode_hc.h"
#include "decode_seq.h"

constexpr int kHistTaps = 9;      // positions in the history of the dilated convolution

// The engram rows of token wg, as soon as the host has them: IQ4_NL (ggml type 20) or Q4_1 (3), 16 rows of 128 channels; quantized as well when the projections of the file take int8 activations
template <int NT>
__device__ __forceinline__ void phase_ple_rows(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    const int n = me.wg;
    if (n >= NT) return;
    const PInputs PK_AS* const in = G->in;
    const unsigned pass = (unsigned)uniform((int)s_tok.seq);
    gate.ok = group_wait(G->ctl, me, false, [&] {
        const unsigned of = load_now(&in->engram_of);
        if (of == kNoEngram && me.lane == 0) __hip_atomic_store((unsigned*)&G->ctl->abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);   // ends this wait as well
        return of == pass;
    });
    if (!gate.ok) return;
    // Two words per thread are more than the rows of a token have. What lies behind them is a part of `in` as well
    static_assert(kEngramBytes <= 512 * 4 && 512 * 4 <= kXBytes && (kWMax - 1) * kEngramBytes + 512 * 4 <= kWMax * kEngramBytes + (int)sizeof(PSched));
    const unsigned first = in->engram[n][me.t], second = in->engram[n][me.t + 256];
    unsigned* const rows = reinterpret_cast<unsigned*>(s_x);
    rows[me.t] = first;
    rows[me.t + 256] = second;
    lds_sync();
    const bool q41 = G->engram_type == 3;
    const int bytes = q41 ? 20 : 18;
    float v[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int i = me.t + 256 * m, j = i & 127, l = j & 31;
        const uint8_t* b = reinterpret_cast<const uint8_t*>(rows) + (i >> 7) * G->engram_row_bytes + (j >> 5) * bytes;
        const unsigned q = (b[bytes - 16 + (l & 15)] >> (l < 16 ? 0 : 4)) & 15u;
        const float d = h2f((unsigned)b[0] | ((unsigned)b[1] << 8));
        v[m] = q41 ? (float)q * d + h2f((unsigned)b[2] | ((unsigned)b[3] << 8)) : d * (float)kIQ4NL[q];
        G->ple_eg[(size_t)n * kE + i] = v[m];
    }
    if (Ly->ple_key.type == kBF16) return;
    Quant q[8];
    quantize(v, q);
#pragma unroll
    for (int m = 0; m < 8; ++m) put_quant(G->xq_a, G->xm_a, kE, n, m * 8 + me.wave, q[m]);
}
template <int NT, int TYPE>
__device__ __forceinline__ void phase_ple_kv(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    const PlainJob<NT, 2> job{{plain_mat(Ly->ple_key, G->ple_k, kHD), plain_mat(Ly->ple_value, G->ple_v, kE)}};
    if constexpr (TYPE == kBF16) float_flow<true, kE, NT, 4, (NT > 2 ? 2 : 4)>(job, G->ple_eg, kE, me, me.wg, me.nwg, gate);
    else dense_flow<Policy<TYPE>, kE, NT, 4, 2>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
}

// Stream wg of every token: H <- H + v g + silu(conv(v g)), v: value, g: gate, conv: over the normalized values at distances 0, 3, 6 and 9. The update of the half layer before is still due.
template <int NT>
__device__ __forceinline__ void phase_ple_add(const PGlobalW* G, const PLayer* Ly, int pos0, int pend, int cur, const Here& me) {
    constexpr int M = kE / 256;
    const int s = me.wg, t = me.t;
    if (s >= kHC) return;
    const float eps = G->rms_eps;
    for (int n = 0; n < NT; ++n) {
        const float PK_AS* H = G->Hb + ((size_t)cur * kWMax + n) * kHD + s * kE;
        float h[M], k[M], g[M];
        const float wgt = pend ? inject_weight(G->hc_inj[((pend - 1) * kWMax + n) * kHC + s]) : 0.f, sg = pend == 2 ? G->sgv[n] : 0.f;
        float sums[2] = {0.f, 0.f};
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int i = t + 256 * m;
            h[m] = H[i];
            if (pend == 1) h[m] = G->ybuf[(size_t)n * kE + i] * wgt + h[m];
            if (pend == 2) h[m] = (G->routed[(size_t)n * kE + i] + G->shout[(size_t)n * kE + i] * sg) * wgt + h[m];
            k[m] = G->ple_k[(size_t)n * kHD + s * kE + i];
            sums[0] += k[m] * k[m];
            sums[1] += h[m] * h[m];
        }
        group_sum(me, sums);
        const float ks = 1.0f / sqrtf(sums[0] / (float)kE + eps), qs = 1.0f / sqrtf(sums[1] / (float)kE + eps);
        float dot = 0.f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int ch = s * kE + t + 256 * m;
            const float kn = k[m] * ks * Ly->ple_nk[ch], qn = h[m] * qs * Ly->ple_nq[ch];
            dot += kn * qn;
        }
        const float fit = group_sum(me, dot) * (1.0f / sqrtf((float)kE));
        const float gate = sigm((fit > 0.f ? 1.f : fit < 0.f ? -1.f : 0.f) * sqrtf(fmaxf(fabsf(fit), 1e-6f)));
        float sq = 0.f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            g[m] = G->ple_v[(size_t)n * kE + t + 256 * m] * gate;
            sq += g[m] * g[m];
        }
        const float gs = 1.0f / sqrtf(group_sum(me, sq) / (float)kE + eps);
        const Seq q = seq_of(G, Ly, pos0, n);
        const float PK_AS* from = q.hist + (size_t)q.slot(1) * kHistSlot;
        float PK_AS* to = q.hist + (size_t)q.slot(0) * kHistSlot;
        float PK_AS* out = G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int ch = s * kE + t + 256 * m;
            const float v = g[m] * gs * Ly->ple_nc[ch];
            float sum = 0.f;
            sum += Ly->ple_conv[ch * 4 + 0] * from[0 * kHD + ch];
            sum += Ly->ple_conv[ch * 4 + 1] * from[3 * kHD + ch];
            sum += Ly->ple_conv[ch * 4 + 2] * from[6 * kHD + ch];
            sum += Ly->ple_conv[ch * 4 + 3] * v;
            out[ch] = h[m] + (g[m] + silu(sum));
#pragma unroll
            for (int j = 0; j < kHistTaps - 1; ++j) to[j * kHD + ch] = from[(j + 1) * kHD + ch];
            to[(kHistTaps - 1) * kHD + ch] = v;
        }
    }
}
