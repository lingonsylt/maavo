// Gated delta net, the token mixer of the recurrent blocks (docs/spec, 3.5). The state after every token of the pass goes to a ring of snapshots, so taking tokens back costs nothing.
#pragma once
#include "decode_flow.h"
#include "decode_seq.h"

constexpr int kGH = 128;          // channels of a head

// Rows of the input projection: the first kCD (q, k and v) pass a causal convolution over the last three positions and silu, the rest is the gate of the output.
// The convolution state in front of the pass comes from memory, the later ones are the values themselves.
template <int N>
struct ConvJob {
    static constexpr int NS = MULTI ? N : 1;   // several sequences: every token may be the first of its own
    struct Aux { float4 w; float3 s[NS]; };
    const uint8_t PK_AS* m;
    int nrow;
    float PK_AS *z, *u;
    const float PK_AS* cw;
    const float PK_AS* in[NS];     // state in front of token n
    float PK_AS* out[N];           // state after token n
    bool first[NS];                // token n is the first of its sequence
    __device__ __forceinline__ ConvJob(const PGlobalW* G, const PLayer* Ly, int pos0)
        : m(pin((const uint8_t PK_AS*)Ly->qkvz.w)), nrow(Ly->qkvz.rows), z(pin(G->z)), u(pin(G->u)), cw(pin(Ly->conv1d)) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const Seq q = seq_of(G, Ly, pos0, n);
            out[n] = pin(q.st->gdn_conv + (size_t)q.slot(0) * kCSlot);
            if (n < NS) { in[n] = pin(q.st->gdn_conv + (size_t)q.slot(1) * kCSlot); first[n] = q.first == n; }
        }
    }
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int row, Aux& x) const {
        const unsigned r = byte_off(row < kCD ? row : 0);
        x.w = at<float4>(cw, r * 16);
#pragma unroll
        for (int n = 0; n < NS; ++n) x.s[n] = at<float3>(in[n], r * 12);
    }
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux& a) const {
        if (row >= kCD) {
            const unsigned r = byte_off(row - kCD);
#pragma unroll
            for (int n = 0; n < N; ++n) put(z + (size_t)n * kMix, r * 4, v[n][0]);
            return;
        }
        const unsigned r = byte_off(row);
        float s0 = a.s[0].x, s1 = a.s[0].y, s2 = a.s[0].z;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if constexpr (MULTI) if (n > 0 && first[n]) { s0 = a.s[n].x; s1 = a.s[n].y; s2 = a.s[n].z; }
            const float x = v[n][0];
            float sum = 0.f;
            sum += a.w.x * s0;
            sum += a.w.y * s1;
            sum += a.w.z * s2;
            sum += a.w.w * x;
            put(u + (size_t)n * kCD, r * 4, silu(sum));
            put(out[n], r * 12, make_float3(s1, s2, x));
            s0 = s1; s1 = s2; s2 = x;
        }
    }
};
// q, k, v and gate, then beta and alpha
template <int NT, class T>
__device__ __forceinline__ void phase_gdn_in(const PGlobalW* G, const PLayer* Ly, int pos0, const Here& me, Gate& gate) {
    const ConvJob<NT> job(G, Ly, pos0);
    const int before = dense_flow<T, kE, NT, 2, 2>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
    const PlainJob<NT, 1> ba{{plain_mat(Ly->beta_alpha, G->ba, 2 * kNV)}};
    dense_more<PolQ8_0, kE, NT, 1, 2>(ba, me, next_tile(me.wg, me.nwg, before), me.nwg);
}

// One head over the tokens of a sequence (delta rule with decay): read S, write S', output. Row c of the state is held by thread c, in registers from the first token to the last.
template <int NT>
__device__ __forceinline__ void gdn_head(const PGlobalW* G, const PLayer* Ly, int j, const Run& run, int pos0, const Here& me) {
    const int t = me.t, c = t & (kGH - 1), qh = j & 15, nb = run.first, count = run.count;
    const bool act = t < kGH;
    const Seq q0 = seq_of(G, Ly, pos0, nb);
    float* const ls = reinterpret_cast<float*>(s_x);                     // [NT][q, k][kGH]
    float4 S[kGH / 4];
    const size_t row = ((size_t)j * kGH + c) * kGH;
    if (act) {
        const float PK_AS* from = q0.st->gdn_S + (size_t)q0.slot(1) * kSSlot + row;
#pragma unroll
        for (int i = 0; i < kGH / 4; ++i) S[i] = *reinterpret_cast<const float4 PK_AS*>(from + 4 * i);
    }
    const float eps = G->rms_eps, l2eps = eps / (float)kGH, isq = 1.0f / sqrtf((float)kGH);
    float qv[NT], kv[NT], vc[NT], sq[2 * NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const float PK_AS* u = G->u + (size_t)(nb + (n < count ? n : 0)) * kCD;
        qv[n] = act ? u[qh * kGH + c] : 0.f;
        kv[n] = act ? u[2048 + qh * kGH + c] : 0.f;
        vc[n] = act ? u[4096 + j * kGH + c] : 0.f;
        sq[2 * n] = qv[n] * qv[n];
        sq[2 * n + 1] = kv[n] * kv[n];
    }
    group_sum(me, sq);
    if (act) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            ls[(2 * n) * kGH + c] = qv[n] * (1.0f / sqrtf(sq[2 * n] / (float)kGH + l2eps)) * isq;
            ls[(2 * n + 1) * kGH + c] = kv[n] * (1.0f / sqrtf(sq[2 * n + 1] / (float)kGH + l2eps)) * isq;
        }
    }
    lds_sync();
    float o[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) o[n] = 0.f;
    if (act) {
        for (int n = 0; n < count; ++n) {
            const float PK_AS* ba = G->ba + (size_t)(nb + n) * 2 * kNV;
            const float beta = sigm(ba[j]);
            const float alpha = ba[kNV + j] + Ly->dt[j];
            const float decay = expf((alpha > 20.f ? alpha : log1pf(expf(alpha))) * Ly->A[j]);
            const float *qs = ls + (2 * n) * kGH, *ks = ls + (2 * n + 1) * kGH;
            float sum = 0.f;
            // the scheduling barriers keep the compiler from reading all of LDS ahead (registers)
#pragma unroll
            for (int i = 0; i < kGH / 4; ++i) {
                S[i] = make_float4(S[i].x * decay, S[i].y * decay, S[i].z * decay, S[i].w * decay);
                sum = __builtin_fmaf(S[i].x, ks[4 * i], sum);
                sum = __builtin_fmaf(S[i].y, ks[4 * i + 1], sum);
                sum = __builtin_fmaf(S[i].z, ks[4 * i + 2], sum);
                sum = __builtin_fmaf(S[i].w, ks[4 * i + 3], sum);
                if ((i & 3) == 3) __builtin_amdgcn_sched_barrier(0);
            }
            const float delta = (vc[n] - sum) * beta;
            issued();   // k comes from LDS again: beside S it does not fit the registers
            float out = 0.f;
            float PK_AS* to = q0.st->gdn_S + (size_t)((q0.pos + n) % q0.ring) * kSSlot + row;
#pragma unroll
            for (int i = 0; i < kGH / 4; ++i) {
                const float r0 = __builtin_fmaf(ks[4 * i], delta, S[i].x);
                const float r1 = __builtin_fmaf(ks[4 * i + 1], delta, S[i].y);
                const float r2 = __builtin_fmaf(ks[4 * i + 2], delta, S[i].z);
                const float r3 = __builtin_fmaf(ks[4 * i + 3], delta, S[i].w);
                out = __builtin_fmaf(r0, qs[4 * i], out);
                out = __builtin_fmaf(r1, qs[4 * i + 1], out);
                out = __builtin_fmaf(r2, qs[4 * i + 2], out);
                out = __builtin_fmaf(r3, qs[4 * i + 3], out);
                S[i] = make_float4(r0, r1, r2, r3);
                *reinterpret_cast<float4 PK_AS*>(to + 4 * i) = S[i];
                if ((i & 3) == 3) __builtin_amdgcn_sched_barrier(0);
            }
            need(out);   // here, not where it is used: S and q would have to stay in registers
            o[n] = out * isq;
        }
    }
    float so[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) so[n] = o[n] * o[n];
    group_sum(me, so);
    if (act) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n >= count) continue;
            const float gate = sigm(G->z[(size_t)(nb + n) * kMix + j * kGH + c]);
            const float v = (o[n] * (1.0f / sqrtf(so[n] / (float)kGH + eps)) * Ly->ssm_norm[c]) * gate;
            put_quant(G->xq_b + (size_t)(nb + n) * 2 * kMix, (XMeta*)G->xm_b + (size_t)(nb + n) * 2 * (kMix / 32), kMix, j * 4 + me.wave, quantize(v));
        }
    }
    lds_sync();
}
template <int NT>
__device__ __forceinline__ void phase_gdn_step(const PGlobalW* G, const PLayer* Ly, int pos0, const Here& me) {
    for (int i = me.wg; i < runs() * kNV; i += me.nwg) gdn_head<NT>(G, Ly, i % kNV, run_of<NT>(i / kNV), pos0, me);
}

// Output projections of the token mixers: kE rows of kMix columns. Five rows per wave are enough for 52 workgroups, six for 43.
template <int NT, class T>
__device__ __forceinline__ void phase_mixer_out(const PGlobalW* G, const PLin& L, const Here& me, Gate& gate) {
    if constexpr (RowShape<T, kMix>::NIT == 2) sweep<T, kMix, NT, 3, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);   // Q6_K: more rows do not fit the registers
    else if (me.nwg * 8 * 5 >= L.rows) sweep<T, kMix, NT, 5, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
    else sweep<T, kMix, NT, 6, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
}
