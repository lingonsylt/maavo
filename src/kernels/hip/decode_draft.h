// The draft chain: the native MTP block (docs/spec, 3.9) runs once per step and proposes one token. This file has what the block does not share with the trunk: the input of a step, and what becomes
// of the logits. The drafts are proposals that the trunk verifies.
//
// Greedy chain: a draft is the best row of the head. Sampled chain (PTokenM::ds): it is drawn from the head's distribution, inside the launch, and published to the host at once, which gathers the
// host inputs of the window pass meanwhile. The draw needs one workgroup, so it shares a phase with the input of the next step.
#pragma once
#include "decode_head.h"
#include "decode_hc.h"
#include "round_params.h"
#include "small_sampler.h"

__shared__ PTokenM s_draft;      // argument of the launch

__device__ __forceinline__ const PMtp* mtp_of(const PGlobalW* G) { return CONST_MEM(PMtp, G->mtp); }
// The draft that the head of a step produces
__device__ __forceinline__ int draft_of(int step) { return step - (uniform(s_draft.ncatch) - 1); }
// Steps before this one end when their rows are stored
__device__ __forceinline__ int full_steps(const PTokenM& tk) { return tk.cut_catch ? tk.ncatch - (tk.nd > 0) : 0; }
__device__ __forceinline__ int full_steps() { return uniform(full_steps(s_draft)); }
__device__ __forceinline__ bool sampled() { return uniform((int)(s_draft.ds.mail != nullptr)) != 0; }

// Where the head of a step leaves its logits; null: nobody wants them. Those of a greedy chain are needed until its next step
__device__ __forceinline__ float PK_AS* draft_logits(const PGlobalW* G, int step) {
    float PK_AS* const z = s_draft.logits;
    return z ? z + (size_t)(sampled() ? draft_of(step) : 0) * G->n_vocab : nullptr;
}

// ---------------------------------------------------------------------------------------------
// The next token

__device__ __forceinline__ void put_draft(const PMtp* M, int di, int row) {
    M->d_row[di] = row;
    M->d_tok[di] = M->idmap[row];
}
// Draft di, drawn from its candidate list (small_sampler.h). Every calling workgroup computes the same row; the one with `publish` writes it down, together with the distribution, which the
// verification needs, and the host's mail (tag last). fin: no draft follows. Returns the row, or -1 when the gate ends the chain here.
// The gate looks at the weight sums W of the distributions only (sampling::DraftGate::more, same double arithmetic), never at the drawn token: that would bias the output.
__device__ __forceinline__ int draw_draft(const PGlobalW* G, const PMtp* M, int di, bool publish, bool fin, const Here& me) {
    static_assert(sizeof(small_smp::Lds) <= kXBytes);
    const maavo_rnd::DraftSample& D = s_draft.ds;
    small_smp::Lds* L = reinterpret_cast<small_smp::Lds*>(s_x);
    maavo_rnd::CandList* C = D.cand + di;
    const small_smp::Cut c = small_smp::cand_cut(C, D.prm, M->n_rows, me.t, L);
    const int h = small_smp::cand_draw(c.n, smp_math::rng64(D.seed, D.index0 + (unsigned long long)di, 1), c.W, me.t, L);
    const int row = h >= 0 ? L->idx[h] : c.zarg;
    bool last = fin;
    if (!fin && D.gate) {
        const auto qmax = [](unsigned long long W) { return W <= 1 ? 1.0 : 17592186044416.0 / (double)W; };   // 2^44 / W
        last = !(di == 0 ? qmax(c.W) >= D.first : qmax(D.qst[di - 1].W) * qmax(c.W) >= D.second);
    }
    if (publish && me.t == 0) {
        put_draft(M, di, row);
        maavo_smp::State* st = D.qst + di;
        st->z = (const float*)(s_draft.logits + (size_t)di * M->n_rows); st->n = M->n_rows; st->zarg = c.zarg; st->zmax = c.zmax; st->invT = D.prm.invT; st->min_p = D.prm.min_p;
        st->kappa = c.kappa; st->tlast = D.prm.tlast; st->greedy = 0; st->W = c.W;
        C->stop = last;
        maavo_rnd::DraftMail* m = D.mail->draft + di;
        m->Wq = c.W;
        m->last = last;
        m->row = row;
        m->overflow = C->n > (unsigned)maavo_rnd::kCandMax;
        D.mail->mtp_bad_ptr = G->ctl->bad_ptr;
        __hip_atomic_store(&m->tag, ((unsigned long long)D.seq << 32) | (unsigned)M->idmap[row], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    lds_sync();
    return last && !fin ? -1 : row;
}
// The draft of the step's head, by the calling workgroup; see draw_draft
__device__ __forceinline__ int next_draft(const PGlobalW* G, const PMtp* M, int di, bool publish, bool fin, const Here& me) {
    if (sampled()) return draw_draft(G, M, di, publish, fin, me);
    const int row = grid_best(G, 0, me);
    if (publish && me.t == 0) put_draft(M, di, row);
    return row;
}

// Candidates of the sampler: every workgroup scans a slice of the logits
__device__ __forceinline__ void phase_draft_cand(const PGlobalW* G, int step, const Here& me) {
    const maavo_rnd::DraftSample& D = s_draft.ds;
    const int di = draft_of(step), n = mtp_of(G)->n_rows, per = ((n >> 2) + me.nwg - 1) / me.nwg * 4, lo = min(n, me.wg * per), hi = min(n, lo + per);
    const float bound = small_smp::cand_bound((const float*)G->cand_v, me.nwg, D.prm.top_k, me.t, reinterpret_cast<small_smp::Lds*>(s_x));
    small_smp::cand_scan((const float*)s_draft.logits + (size_t)di * n, lo, hi, bound, me.t, D.cand + di);
}
// The last draft: no step follows whose input phase would take it
__device__ __forceinline__ void phase_draft_last(const PGlobalW* G, int step, const Here& me) {
    if (me.wg == 0) next_draft(G, mtp_of(G), draft_of(step), true, true, me);
}

// ---------------------------------------------------------------------------------------------
// Input of a step

// Elements ch[] of a row of token embeddings, bit for bit what the host's dequantizer gives (src/core/quant/dequant.cpp: no fma)
template <int N>
__device__ __forceinline__ void embedding(int type, const uint8_t PK_AS* row, const int (&ch)[N], float (&v)[N]) {
#pragma clang fp contract(off)
    if (type == 13) {          // Q5_K
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 8) * PolQ5_K::BB;
            const int i = ch[m] & 255, sub = i >> 5, l = i & 31;
            float sc, mn;
            sub_scales(*(const u32x4 PK_AS*)b, sub, sc, mn);
            v[m] = sc * (float)(((b[48 + (i >> 6) * 32 + l] >> (4 * (sub & 1))) & 15) + 16 * ((b[16 + l] >> sub) & 1)) - mn;
        }
    } else if (type == 8) {    // Q8_0
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 5) * 34;
            v[m] = (float)(int8_t)b[2 + (ch[m] & 31)] * h2f(*(const uint16_t PK_AS*)b);
        }
    } else {                   // IQ4_NL
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 5) * 18;
            const int l = ch[m] & 31;
            v[m] = h2f(*(const uint16_t PK_AS*)b) * (float)kIQ4NL[(b[2 + (l & 15)] >> (l < 16 ? 0 : 4)) & 15];
        }
    }
}
// The vectors of a step's input, quantized: 0 is rms_norm(embedding of the token) * enorm, 1..4 are the streams of rms_norm(hidden state) * hnorm. A unit, one workgroup, makes 512 channels of
// one of them; those of vector 0 find out the token first. cur: the half of Hb with the block's own hidden state.
constexpr int kInVecs = 1 + kHC, kInParts = 4, kInBlocks = kE / (kInParts * 256);
__device__ __forceinline__ void phase_draft_emb(const PGlobalW* G, int step, int cur, const Here& me) {
    const PMtp* M = mtp_of(G);
    const int di = draft_of(step), t = me.t;
    const bool chained = di > 0;                 // the token is draft di - 1
    if (me.wg == me.nwg - 1 && t == 0 && di >= 0 && sampled()) s_draft.ds.cand[di].n = 0;   // the draw of this phase reads the list of di - 1
    for (int u = me.wg; u < kInVecs * kInParts; u += me.nwg) {
        const int vec = u / kInParts, part = u % kInParts;
        float x[kInBlocks], sq = 0.f;            // channels part * 512 + 256 * m + t of the vector
        const float PK_AS* norm;
        if (vec == 0) {
            const float PK_AS* emb = nullptr;
            int row = 0;
            if (chained) {
                row = next_draft(G, M, di - 1, u == 0, false, me);
                if (row < 0) return;             // the gate ended the chain: all leave behind the next barrier
            } else if (s_draft.chain_row) row = *s_draft.chain_row;
            else emb = s_draft.emb_cat + (size_t)step * kE;
            float v[kE / 256];
            if (emb) {
#pragma unroll
                for (int m = 0; m < kE / 256; ++m) v[m] = emb[t + 256 * m];
            } else {
                int ch[kE / 256];
#pragma unroll
                for (int m = 0; m < kE / 256; ++m) ch[m] = t + 256 * m;
                embedding(uniform(M->emb_type), M->emb + (size_t)uniform(row) * M->emb_row, ch, v);
            }
#pragma unroll
            for (int m = 0; m < kE / 256; ++m) {
                sq = __builtin_fmaf(v[m], v[m], sq);
                if (m / kInBlocks == part) x[m % kInBlocks] = v[m];
            }
            norm = M->enorm;
        } else {
            const float PK_AS* h = chained ? G->Hb + (size_t)cur * kWMax * kHD : s_draft.hsrc[step];
            float4 a[kHD / 1024];
#pragma unroll
            for (int m = 0; m < kHD / 1024; ++m) a[m] = ((const float4 PK_AS*)h)[t + 256 * m];
#pragma unroll
            for (int m = 0; m < kInBlocks; ++m) x[m] = h[(vec - 1) * kE + (part * kInBlocks + m) * 256 + t];
#pragma unroll
            for (int m = 0; m < kHD / 1024; ++m) {
                sq = __builtin_fmaf(a[m].x, a[m].x, sq); sq = __builtin_fmaf(a[m].y, a[m].y, sq);
                sq = __builtin_fmaf(a[m].z, a[m].z, sq); sq = __builtin_fmaf(a[m].w, a[m].w, sq);
            }
            norm = M->hnorm + (vec - 1) * kE;
        }
        float g[kInBlocks];
#pragma unroll
        for (int m = 0; m < kInBlocks; ++m) g[m] = norm[(part * kInBlocks + m) * 256 + t];
        const float scale = 1.0f / sqrtf(group_sum(me, sq) / (float)(vec == 0 ? kE : kHD) + G->rms_eps);
        Quant q[kInBlocks];
#pragma unroll
        for (int m = 0; m < kInBlocks; ++m) x[m] = x[m] * scale * g[m];
        quantize(x, q);
#pragma unroll
        for (int m = 0; m < kInBlocks; ++m) put_quant(M->xq, M->xm, kE, vec, (part * kInBlocks + m) * 8 + me.wave, q[m]);
        lds_sync();
    }
}

// Activations of the input projection for Sweep: the first half of the columns is vector 0 for every stream, the second half the stream's own
template <class T>
struct StreamsX {
    using Sh = RowShape<T, 2 * kE>;
    static constexpr int SHARED = Sh::NIT / 2;
    static_assert(Sh::NIT % 2 == 0 && RowShape<T, kE>::BPI == Sh::BPI);
    Stage<kE, kInVecs> x;
    const LdsX<T, kE, kInVecs> act;
    __device__ __forceinline__ explicit StreamsX(int lane) : act(lane) {}
    __device__ __forceinline__ void load(const Here& me, const int8_t PK_AS* xq, const void PK_AS* xm) { x.load(me, xq, xm); }
    template <int S> __device__ __forceinline__ void stage(const Here& me) { if constexpr (S == 0) x.store(me); }
    template <int S> __device__ __forceinline__ typename LaneAt<T>::X get(int n) const {
        typename LdsX<T, kE, kInVecs>::Slot none;
        return act.template get<S % SHARED>(none, S < SHARED ? 0 : 1 + n);
    }
};
// Streams of the residual: eh_proj applied to [embedding, stream of the hidden state]. false: the gate has ended the chain
template <class T>
__device__ __forceinline__ bool phase_draft_in(const PGlobalW* G, int step, int cur, const Here& me, Gate& gate) {
    const PMtp* M = mtp_of(G);
    const int di = draft_of(step);
    const unsigned PK_AS* stop = di > 0 && sampled() ? (const unsigned PK_AS*)&s_draft.ds.cand[di - 1].stop : nullptr;   // written by the phase before
    return sweep<T, 2 * kE, kHC, 5, 2, StreamsX<T>>(M->eh_proj, M->xq, M->xm, G->Hb + (size_t)cur * kWMax * kHD, kE, me, gate, [&] { return stop ? *stop : 0u; });
}
