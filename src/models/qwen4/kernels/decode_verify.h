// The end of the window pass of a fused sampled round: how many of its drafts are accepted, and the token behind them. The decision and the draws are those of the general sampler (sampler.hip,
// mode 1), from candidate lists (small_sampler.h): no penalties, 1 <= top_k <= workers. Copied drafts (RoundVerify::point) go the same way. What the host needs of the pass goes to the round's mail
// too, and one store publishes all of it.
#pragma once
#include "decode_head.h"
#include "decode_seq.h"
#include "small_sampler.h"

// A struct in LDS, or whatever is the same on all lanes, in scalar registers
template <class T>
__device__ __forceinline__ T scalars(const T& v) {
    struct Words { int w[sizeof(T) / 4]; } r = __builtin_bit_cast(Words, v);
#pragma unroll
    for (int i = 0; i < (int)(sizeof(T) / 4); ++i) r.w[i] = uniform(r.w[i]);
    return __builtin_bit_cast(T, r);
}

// Candidates of every row: every workgroup scans a slice of the logits
template <int NT>
__device__ __forceinline__ void phase_cand(const PGlobalW* G, const Here& me) {
    const maavo_rnd::RoundVerify A = scalars(s_tok.verify);
    small_smp::Lds* const L = reinterpret_cast<small_smp::Lds*>(s_x);
    const int n = G->n_vocab, per = ((n >> 2) + me.nwg - 1) / me.nwg * 4, lo = min(n, me.wg * per), hi = min(n, lo + per);
#pragma unroll 1
    for (int r = 0; r < NT; ++r) {
        const float bound = small_smp::cand_bound((const float*)G->cand_v + r * me.nwg, me.nwg, A.prm.top_k, me.t, L);
        small_smp::cand_scan((const float*)G->logits + (size_t)r * n, lo, hi, bound, me.t, A.cand + r);
    }
}

// Workgroup r finds out what comes of the round if the drafts in front of row r are accepted: whether draft r is too (the last row has none), and the token if not. The others copy the reply.
template <int NT>
__device__ __forceinline__ void phase_verify(const PGlobalW* G, const Here& me, Gate& gate) {
    using namespace smp_math;
    static_assert(sizeof(small_smp::Lds) <= kXBytes);
    const maavo_rnd::RoundVerify A = scalars(s_tok.verify);
    maavo_rnd::RoundMail* const mail = A.mail;
    const int t = me.t, n = G->n_vocab, k = NT - 1;
    if (me.wg < NT) {
        const int r = me.wg;
        small_smp::Lds* const L = reinterpret_cast<small_smp::Lds*>(s_x);
        const small_smp::Cut c = small_smp::cand_cut(A.cand + r, A.prm, n, t, L);
        int acc = 0, empty = 0, tok;
        if (r == k || A.point) {
            // A fixed draft is accepted when it is the token drawn from the row, with the draw of plain sampling: every token is then the one that plain sampling draws from these logits
            const int h = small_smp::cand_draw(c.n, rng64(A.seed, A.index0 + (u64)r, 0), c.W, t, L);
            tok = h >= 0 ? L->idx[h] : c.zarg;
            acc = r < k && tok == s_tok.verify.pt[r];
        } else {
            const maavo_smp::State q = A.qst[r];
            if (t == 0) {
                const int x = A.dtok[r], xr = A.drow[r];
                const u64 wp = elemw(G->logits[(size_t)r * n + x], x, c.zmax, c.zarg, A.prm.invT, A.prm.min_p, c.kappa, A.prm.tlast, 0);
                const u64 wq = elemw(q.z[xr], xr, q.zmax, q.zarg, q.invT, q.min_p, q.kappa, q.tlast, q.greedy);
                const double u = unit_double(rng64(A.seed, A.index0 + (u64)r, 2));
                acc = u * (double)wq * (double)c.W < (double)wp * (double)q.W;
            }
            // residual weights floor(max(0, P - Q) * 2^52) of the kept elements (the others have P = 0)
            lds_sync();
            u64 w = 0;
            if (t < c.n && L->w[t]) {
                const int i = L->idx[t], row = A.inv_map ? A.inv_map[i] : i;
                const u64 wq = row >= 0 ? elemw(q.z[row], row, q.zmax, q.zarg, q.invT, q.min_p, q.kappa, q.tlast, q.greedy) : 0ull;
                const double d = (double)L->w[t] / (double)c.W - (wq ? (double)wq / (double)q.W : 0.0);
                w = d > 0.0 ? (u64)(d * 4503599627370496.0) : 0ull;
            }
            lds_sync();
            L->w[t] = w;
            lds_sync();
            const u64 W = small_smp::cand_mass(c.n, L);
            const int h = small_smp::cand_draw(c.n, rng64(A.seed, A.index0 + (u64)r, 3), W, t, L);
            tok = h >= 0 ? L->idx[h] : c.zarg;
            empty = W == 0;
        }
        if (t == 0) {
            int PK_AS* const v = G->verdict + 4 * r;
            v[0] = acc;
            v[1] = tok;
            v[2] = empty;
            v[3] = A.cand[r].n > (unsigned)maavo_rnd::kCandMax;
        }
    } else {
        constexpr int CTL = sizeof(Ctl) / 4;
        const int words = CTL + (G->route_log ? NT * kLogLayers * 8 : 0), stride = (me.nwg - NT) * 256;
        for (int i = (me.wg - NT) * 256 + t; i < words; i += stride) {
            if (i < CTL) reinterpret_cast<unsigned*>(&mail->ctl)[i] = ((const unsigned PK_AS*)G->ctl)[i];
            else mail->routes[i - CTL] = G->route_log[i - CTL];
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");   // system scope: the host sees the copies before the tag
    if (!gate.next()) return;
    if (me.wg == 0 && t == 0) {
        const int PK_AS* const v = G->verdict;
        int m = 0, over = 0;
        for (int r = 0; r < NT; ++r) { over |= v[4 * r + 3]; A.cand[r].n = 0; }
        while (m < k && v[4 * m]) ++m;
        mail->accepted = m;
        mail->token = v[4 * m + 1];
        mail->residual_empty = v[4 * m + 2];
        mail->overflow = over;
        __hip_atomic_store(&mail->verify_tag, (u64)A.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
