// Persistent window kernel (M3.4, decision D4 / D7): one cooperative launch evaluates ntok = 1..4 consecutive token positions
// (a speculative-decoding verify window). Weights are read once per pass and used for all tokens; every GEMV phase computes
// NT outputs per row. Same arithmetic as decode_persistent.hip for every token (same reduction orders, same expressions), so the
// outputs equal ntok sequential single-token evaluations (tested bit for bit, see docs/reports/task_m3.4_report.md).
//
// Differences against decode_persistent.hip (M3.2/M3.3):
//  * A0 phase: the stream preparation (pending residual update, RMSNorm, two-term int8 quantization) is distributed over
//    workgroups, one (token, stream) per workgroup, and published in global memory (the redundant per-workgroup prologue of
//    M3.2 does not fit LDS for ntok > 1). One extra barrier per half layer.
//  * Router top-8 is computed once per token in its own workgroup (phase T, beside the shared-expert gate/up GEMVs) and
//    published; the shared-expert gate value is computed there too.
//  * Routed experts: the union of the experts of the window is walked once (GU / GQ / DN); hidden-state quantization is a
//    distributed phase (GQ).
//  * Recurrent state (GDN S, conv, PLE history) is kept in a ring of kRing snapshots: the state after position p lives in slot
//    p mod kRing, written by token p and read by token p + 1. A rollback to position q is therefore only a change of n_past.
//  * QSA attends causally inside the window (K/V of the window positions are written by Q2 before Q5 reads them). The indexer
//    top-k path (more than 512 pooled blocks) is not implemented here (the host refuses such contexts).
//  * Head: candidate / argmax per token, optional logits for every token.
#include "window_common.h"
#ifndef M78_UNION
#define M78_UNION 3   // default 3; bit mask, 1: GQ, 2: DN: the combine-quantize (GQ) and down (DN) phases reuse the expert union of the gate/up phase kept in LDS instead of rebuilding it
#endif

// ---------------------------------------------------------------------------------------------
// SPLITK = false (M7.6): the variant without the split-K attention code. The host launches it only when every token of the window has fewer than
// M73_THR cells, i.e. when the split-K kernels would run the per-head path for all tokens (and no barrier): the same qsa_attn_head calls, so the
// same bits, with the register budget of the kernel before M7.3.
#if M103_MS
#if M77_SCORE
#error "M10.3: the multi-session window has no one-sweep score loop (M77_SCORE)"
#endif
template <int NT, bool SPLITK>
__device__ __forceinline__ void window_kernel(const PGlobalW* __restrict__ G, PTokenW tk, const PTokMs& ms) {
#else
template <int NT, bool SPLITK>
__device__ __forceinline__ void window_kernel(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) {
#endif
    const int wg = blockIdx.x, nwg = gridDim.x;
    int t = M76_T, w = (t >> 5), lane = t & 31;
    const int nl = G->n_layer;
    const int pos0 = tk.pos0;
#ifdef M717_SPEC_ONLY
    // M7.20: the host selects the speculative entry point by the exact number of tokens.
    constexpr int ntok = NT;
#else
    const int ntok = tk.ntok;
#endif
#if M103_MS
    if (t == 0) s_ms = ms;   // the token table of the pass (window_common.h: ms_pos, ms_desc, ms_lay); read after the barrier below
    __syncthreads();
#elif M113_IMG
    if (t == 0) s_img = img;
    __syncthreads();
#endif
    Sync S;
    S.c = G->ctl;
    S.G = nwg;
    S.target = M37_BAR == 0 ? __hip_atomic_load(&G->ctl->gen, __ATOMIC_RELAXED, AGENT) : 0u;
    S.barriers = 0;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (M36_HEAD_CHUNK > 0 && wg == 0 && t == 0) __hip_atomic_store(&G->ctl->head_next, 0u, __ATOMIC_RELAXED, AGENT);   // read by the head phase, hundreds of barriers later
    unsigned long long* prof = tk.prof ? G->prof : nullptr;
#if M78_STAMP
    if (t == 0) s_p78 = prof ? G->prof + 2 * kProfPairs + (size_t)kProfBar * kProfWg * 2 + 8 : nullptr;
#endif
    if (t == 0) s_stp = ((M37_STAMP || M77_STAMP) && prof && wg == 0) ? G->prof + 2 * kProfPairs + (size_t)kProfBar * kProfWg * 2 : nullptr;
    int nprof = 0;
    if (prof && wg == 0 && t == 0) { prof[0] = wall_clock64(); prof[1] = 0xFFFF; nprof = 1; }

    int cur = 0, pend = 0;
    int tab0 = -1;
    const float kq_scale = 1.0f / sqrtf(256.0f);

    for (int il = 0; il <= nl; ++il) {
        const bool head = il == nl;
        const PLayer* Ly = &G->layers[head ? nl - 1 : il];
        const bool has_ple = !head && Ly->has_ple;
        const bool gdn = !head && Ly->gdn;
        const int o = has_ple ? 3 : 0;
        const int m = gdn ? 3 : 6;
        const int nph = head ? (tk.want_head ? 4 : 0) : o + 3 + m + 8;
        for (int k = 0; k < nph; ++k) {
            int kind;
            if (head) kind = W_A0H + k;
            else if (k < o) kind = W_PLE0 + k;
            else if (k < o + 3) kind = W_A0A + (k - o);
            else if (k < o + 3 + m) kind = (gdn ? W_G1 : W_Q1) + (k - o - 3);
            else kind = W_A0F + (k - o - 3 - m);
            if ((kind == W_Q3 || kind == W_Q4) && ((pos0 + ntok) >> 2) <= G->idx_top_blocks) continue;   // no token of the window needs the top-k selection

#if M76_TID & 8
            t = M76_T; w = t >> 5; lane = t & 31;   // M7.6: re-derived per phase (opaque), not one value live across the whole kernel
#endif
#if M78_STAMP
            if (t == 0) s_b78 = S.barriers;
#endif
            PfPlan pfp{nullptr, 0};
            if constexpr (M37_PFNEXT != 0) {
                int nkind;
                const PLayer* nLy;
                if (next_phase(G, tk, il, k, nkind, nLy)) pfp = pf_plan<NT>(G, nLy, nkind, ntok, pos0);
            }
            float bv[NT];
            int bi[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) { bv[n] = -INFINITY; bi[n] = 0x7fffffff; }
            int wg0 = 0, nw = nwg;

            switch (kind) {
            // ----------------------------------------------------------------------------- PLE
            case W_PLE0:
#if M121_VAR
                if (wg < ntok) ple_dequant_var(G, wg);
#else
                if (wg < ntok) ple_dequant(G, wg);
#endif
                break;
            case W_PLE1: break;
            case W_PLE2: {
                if (wg < kHC) {
                    for (int n = 0; n < ntok; ++n) ple_inject_stream(G, *Ly, wg, n, pos0, pend, cur, s_red);
                }
                cur ^= 1;
                pend = 0;
                break;
            }
            // ----------------------------------------------------------------------------- A0: stream preparation
            case W_A0A: case W_A0F: case W_A0H: {
                const int hidx = kind == W_A0A ? 0 : kind == W_A0F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                constexpr int AP = NT <= 3 ? 4 : 2;   // M78_A0SPLIT: parts per unit
                if (M78_A0SPLIT && nwg >= 4 * ntok * AP) {
                    if (wg < 4 * ntok * AP) {
                        const int u = wg / AP;
                        a0_unit_split<8 / AP>(G, hc, hidx, pend, cur, u >> 2, u & 3, wg % AP);
                    }
                } else if (wg < 4 * ntok) {
                    a0_unit(G, hc, hidx, pend, cur, wg >> 2, wg & 3);
                }
                cur ^= 1;
                pend = 0;
                break;
            }
            case W_A1A: case W_A1F: case W_A1H: break;
            case W_A2A: case W_A2F: case W_A2H: {
                const int hidx = kind == W_A2A ? 0 : kind == W_A2F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                a2_phase<NT>(G, hc, hidx, cur, ntok, (M36_STAMP_A2 && prof && wg == 0) ? G->prof + 2 * kProfPairs + (size_t)kProfBar * kProfWg * 2 : nullptr);
                break;
            }
            // ----------------------------------------------------------------------------- GDN
            case W_G1: break;
            case W_G2: {
                float* qs = reinterpret_cast<float*>(s_act);
                float* ks = qs + 128;
#if M103_MS
                // M10.3: units (run, head): the register-resident step over the tokens of one session's run, its state in that session's ring (any NT: gdn_head_win
                // gives the bits of gdn_head per token)
                (void)qs; (void)ks;
                for (int u = wg; u < s_ms.nrun * kNV; u += nwg) {
                    const int r = u / kNV, j = u - r * kNV;
                    gdn_head_win<NT>(G, *Ly, j, s_ms.run_w[r], s_ms.run_b[r], reinterpret_cast<float*>(s_act), s_red, nullptr);
                }
                break;
                if constexpr (NT >= M36_GDN_MINN) {
#else
                if constexpr (NT >= M36_GDN_MINN) {
#endif
                for (int j = wg; j < kNV; j += nwg) gdn_head_win<NT>(G, *Ly, j, ntok, pos0, qs, s_red, (!M36_STAMP_A2 && !M37_STAMP && prof && wg == 0 && j == 0) ? G->prof + 2 * kProfPairs + (size_t)kProfBar * kProfWg * 2 : nullptr);
                } else {
                for (int j = wg; j < kNV; j += nwg)
                    for (int n = 0; n < ntok; ++n) gdn_head(G, *Ly, j, n, pos0, qs, ks, s_red);
                }
                break;
            }
            case W_G3: pend = 1; break;
            // ----------------------------------------------------------------------------- QSA
            case W_Q1: break;
            case W_Q2: {
                float* xq = reinterpret_cast<float*>(s_act);
                for (int b = wg; b < 24 * ntok; b += nwg) {
                    const int n = b / 24, bb = b % 24;
                    if (bb == 23 && ((WPOS_(pos0, n) + 1) & 3) != 0) continue;
                    qsa_prep_task(G, *Ly, bb, n, pos0, xq, s_red);
                }
                if (wg == nwg - 1) {   // tokens with at most idx_top_blocks pooled blocks select all of them; the others go through Q3 / Q4
                    for (int n = 0; n < ntok; ++n) {
                        const int nvn = (WPOS_(pos0, n) + 1) >> 2;
                        if (nvn > G->idx_top_blocks) continue;
                        for (int i = t; i < nvn; i += 256) G->sel[(size_t)n * kSelStride + i] = i;
                        if (t == 0) G->nsel[n] = nvn;
                    }
                }
                break;
            }
            case W_Q3: {
                float* qv = reinterpret_cast<float*>(s_act);   // M7.1: the queries of all tokens once, then barrier-free score loops
                for (int i = t; i < ntok * 512; i += 256) qv[i] = G->IQn[i];
                __syncthreads();
#if M77_SCORE
                qsa_score_loop_multi(G, *Ly, ntok, pos0, qv);
#else
                for (int n = 0; n < ntok; ++n) {
                    const int nvn = (WPOS_(pos0, n) + 1) >> 2;
                    if (nvn > G->idx_top_blocks) qsa_score_loop(G, *Ly, n, nvn, qv + n * 512);
                }
#endif
                __syncthreads();
                break;
            }
            case W_Q4: {
                if (M77_STAMP) { if (wg == 0 && t == 0) s_stp[0] = wall_clock64(); }   // slot 0: entry of the top-k phase (slots 1..6: inside the top-k; 7: barrier released)
                if (wg < ntok) {
                    const int nvn = (WPOS_(pos0, wg) + 1) >> 2;
                    if (nvn > G->idx_top_blocks)
                        qsa_topk_sel(G->scores + (size_t)wg * G->score_stride, nvn, G->idx_top_blocks, G->sel + (size_t)wg * kSelStride, G->nsel + wg,
                                    reinterpret_cast<int*>(s_act), reinterpret_cast<int*>(s_red));
                }
                break;
            }
            case W_Q5: {
                if constexpr (M73_SPLIT_WIN != 0 && SPLITK) {   // M7.3: split-K units + in-phase barrier + merge
                    if (!qsa_attn_split<NT == 1>(G, *Ly, ntok, pos0, kq_scale, S)) return;
                } else {
                float* sc = reinterpret_cast<float*>(s_act);
                float* qh = sc + 2080;
                int* cl = reinterpret_cast<int*>(qh + 256);   // cell list: 2051 ints at most (byte 9344 .. 17548 of s_x)
                for (int job = wg; job < 16 * ntok; job += nwg) qsa_attn_head(G, *Ly, job & 15, job >> 4, WPOS_(pos0, job >> 4), kq_scale, sc, qh, cl, s_red);
                }
                break;
            }
            case W_Q6: pend = 1; break;
            // ----------------------------------------------------------------------------- MoE
            case W_R: break;
            case W_T: {
                // WG n: router softmax + top-8 of token n; WG ntok + n: shared-expert gate of token n; the others: shared gate/up GEMVs
                if (wg < ntok) {
                    moe_top8(G, wg, s_red, G->route_log ? G->route_log + ((size_t)wg * kLogLayers + il) * 8 : nullptr);
                } else if (wg < 2 * ntok) {
                    const int n = wg - ntok;
                    float d = 0.f;
                    for (int i = t; i < kE; i += 256) d += Ly->shexp_gate[i] * G->a_f32[(size_t)n * kE + i];
                    d = block_sum(d, s_red);
                    if (t == 0) G->sgv[n] = sigm(d);
                }
                wg0 = 2 * ntok;
                nw = nwg - 2 * ntok;
                break;
            }
            case W_GU: {
                if (M37_STAMP == 1) ST(0);
#ifdef M717_SPEC_ONLY
                build_union_ballot(G, ntok, Ly);
#else
                build_union(G, ntok, Ly);
#endif
                const int U = s_U;
                if (M37_STAMP == 1) ST(1);
                if (wg == 0 && t == 0) { atomicAdd(&G->ctl->usum, (unsigned)U); atomicAdd(&G->ctl->ucnt, 1u); }
#ifdef M41_IQ3
                // UD-IQ3_XXS code object (decode_window_iq3.hip): kinds 0 (IQ4_XS gate/up, layers 24..31), 5 (IQ3_XXS) and 6 (IQ3_S)
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); moe_gu_run<PolIQ4_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    case 5: tab_init_if<PolIQ3_XXS>(tab0, 106, s_tab); moe_gu_run<PolIQ3_XXS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    default: tab_init_if<PolIQ3_S>(tab0, 107, s_tab); moe_gu_run<PolIQ3_S, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                }
#elif M121_VAR
                switch (Ly->moe_kind) {   // M12.1: kinds 0 and 1 only (the host refuses the others)
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); moe_gu_run<PolIQ4_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    default: tab_init_if<PolQ5_K>(tab0, 101, s_tab); moe_gu_run<PolQ5_K, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                }
#else
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); moe_gu_run<PolIQ4_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 101, s_tab); moe_gu_run<PolQ5_K, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    case 2: tab_init_if<PolIQ2_XXS>(tab0, 102, s_tab); moe_gu_run<PolIQ2_XXS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    case 3: tab_init_if<PolIQ2_XS>(tab0, 103, s_tab); moe_gu_run<PolIQ2_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                    default: tab_init_if<PolIQ2_S>(tab0, 104, s_tab); moe_gu_run<PolIQ2_S, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                }
#endif
                if (M37_STAMP == 1) ST(5);
                break;
            }
            case W_GQ: {
                // two-term quantization of the expert hidden vectors (U x ntok x 16 blocks) and of the shared-expert hidden vectors
                // (ntok x 16 blocks), one 32-element block per wave
                if (!(M78_UNION & 1)) build_union(G, ntok);   // M78_UNION bit 0: s_U / s_umap / s_umask are still those built by this layer's gate/up phase (LDS persists, nothing writes them in between)
                const int U = s_U;
                const int nexp = U * ntok * 16, total = nexp + ntok * 16;
                for (int bidx = wg * 8 + w; bidx < total; bidx += nwg * 8) {
                    if (bidx < nexp) {
                        const int u = bidx / (ntok * 16), r = bidx % (ntok * 16), n = r >> 4, b = r & 15;
                        if (NT >= M36_MASK_MINN && !((s_umask[u] >> n) & 1u)) continue;   // token n does not use expert u
                        const float v = G->moe_h[((size_t)u * kWMax + n) * 512 + b * 32 + lane];
                        const QW q = quant_wave(v);
                        put_q(G->xq_hq + ((size_t)u * kWMax + n) * 2 * 512, reinterpret_cast<XMeta*>(G->xm_hq) + ((size_t)u * kWMax + n) * 2 * 16, 512, b * 32 + lane, b, q);
                    } else {
                        const int r = bidx - nexp, n = r >> 4, b = r & 15;
                        const int i = b * 32 + lane;
                        const float v = silu_f(G->shg[(size_t)n * 512 + i]) * G->shu[(size_t)n * 512 + i];
                        const QW q = quant_wave(v);
                        put_q(G->xq_sh + (size_t)n * 2 * 512, reinterpret_cast<XMeta*>(G->xm_sh) + (size_t)n * 2 * 16, 512, i, b, q);
                    }
                }
                break;
            }
            case W_DN: {
                if (M37_STAMP == 2) ST(0);
                if (!(M78_UNION & 2)) build_union(G, ntok);   // M78_UNION bit 1
                const int U = s_U;
                if (M37_STAMP == 2) ST(1);
                float* pr = reinterpret_cast<float*>(s_act);
#ifdef M41_IQ3
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); moe_dn_run<PolQ4_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    case 5: tab_init_if<PolIQ3_S>(tab0, 206, s_tab); moe_dn_run<PolIQ3_S, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    default: tab_init_if<PolIQ4_XS>(tab0, 207, s_tab); moe_dn_run<PolIQ4_XS, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                }
#elif M121_VAR
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); moe_dn_run<PolQ4_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    default: tab_init_if<PolQ5_K>(tab0, 201, s_tab); moe_dn_run<PolQ5_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                }
#else
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); moe_dn_run<PolQ4_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 201, s_tab); moe_dn_run<PolQ5_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    case 2: tab_init_if<PolIQ2_XS>(tab0, 202, s_tab); moe_dn_run<PolIQ2_XS, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    case 3: tab_init_if<PolIQ2_S>(tab0, 203, s_tab); moe_dn_run<PolIQ2_S, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                    default: tab_init_if<PolIQ3_XXS>(tab0, 204, s_tab); moe_dn_run<PolIQ3_XXS, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                }
#endif
                if (M37_STAMP == 2) ST(5);
                pend = 2;
                break;
            }
            case W_HEAD: break;
            default: break;
            }

            ST78(0);
#if M103_MS
            run_jobs<NT>(G, Ly, kind, ntok, head ? 0 : il, wg0, nw, tk.want_logits, bv, bi);   // M10.3: the conv epilogue (EpConvN) takes the block index in place of pos0
#else
            run_jobs<NT>(G, Ly, kind, ntok, pos0, wg0, nw, tk.want_logits, bv, bi);
#endif

            if constexpr (M36_PREFETCH != 0) {
                // workgroups without work in this phase warm the weights of the next one
                if (!head) {
                    if ((M36_PREFETCH & 1) && (kind == W_A0A || kind == W_A0F)) {
                        const PHc& hc = kind == W_A0A ? Ly->hc_attn : Ly->hc_ffn;
                        if (wg >= 4 * ntok) prefetch_lin(hc.down, wg - 4 * ntok, nwg - 4 * ntok);
                    }
                    if ((M36_PREFETCH & 2) && (kind == W_A1A || kind == W_A1F)) {
                        const PHc& hc = kind == W_A1A ? Ly->hc_attn : Ly->hc_ffn;
                        const int rp = job_rpt(hc.down, kind_rpw<NT>(kind));
                        const int ntl = (hc.down.rows + rp - 1) / rp;
                        if (wg >= ntl) prefetch_lin(hc.up, wg - ntl, nwg - ntl);
                    }
                    if ((M36_PREFETCH & 4) && kind == W_G2 && wg >= kNV) prefetch_lin(Ly->ssm_out, wg - kNV, nwg - kNV);
                    if ((M36_PREFETCH & 8) && kind == W_Q5 && wg >= 16 * ntok) prefetch_lin(Ly->o, wg - 16 * ntok, nwg - 16 * ntok);
                    if ((M36_PREFETCH & 16) && kind == W_R) {
                        const int rp = job_rpt(Ly->router, kind_rpw<NT>(kind));
                        const int ntl = (Ly->router.rows + rp - 1) / rp;
                        if (wg >= ntl) { prefetch_lin(Ly->sh_gate, wg - ntl, nwg - ntl); prefetch_lin(Ly->sh_up, wg - ntl, nwg - ntl); }
                    }
                }
            }

            if (kind == W_HEAD) {
                // workgroup candidate per token: max over the threads (lowest row on ties)
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    float v = bv[n];
                    int ix = bi[n];
                    for (int mm = 16; mm > 0; mm >>= 1) {
                        const float ov = xs(v, mm);
                        const int oi = xs(ix, mm);
                        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                    }
                    if (lane == 0) { s_cv[n * 8 + w] = v; s_ci[n * 8 + w] = ix; }
                }
                __syncthreads();
                if (t < ntok) {
                    float v = s_cv[t * 8];
                    int ix = s_ci[t * 8];
                    for (int i = 1; i < 8; ++i)
                        if (s_cv[t * 8 + i] > v || (s_cv[t * 8 + i] == v && s_ci[t * 8 + i] < ix)) { v = s_cv[t * 8 + i]; ix = s_ci[t * 8 + i]; }
                    G->cand_v[t * nwg + wg] = v;
                    G->cand_i[t * nwg + wg] = ix;
                }
            }

            if (prof) {   // per-workgroup timeline: [barrier][wg][end of own work, barrier released]
                __syncthreads();
                if (t == 0 && S.barriers < kProfBar) prof[2 * kProfPairs + ((size_t)S.barriers * kProfWg + wg) * 2] = wall_clock64();
            }
            unsigned pfn[2];
            if constexpr (M37_PFNEXT != 0) pf_touch<2>(pfp, pfn);
            if (!gsync(S)) return;
            if constexpr (M37_PFNEXT != 0) pf_sink<2>(pfn);   // consumed after the barrier: the touches had the arrival wait to land, and no loop-carried copy forces an early wait
            if ((M37_STAMP == 1 || M37_STAMP == 2) && kind == (M37_STAMP == 1 ? W_GU : W_DN)) ST(6);
            if (prof && t == 0 && S.barriers <= kProfBar) prof[2 * kProfPairs + ((size_t)(S.barriers - 1) * kProfWg + wg) * 2 + 1] = wall_clock64();
            if (M77_STAMP && kind == W_Q4 && wg == 0 && t == 0) s_stp[7] = wall_clock64();   // slot 7: barrier after the top-k released
            if (prof && wg == 0 && t == 0 && nprof < kProfPairs - 1) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = kind; ++nprof; }

            if (kind == W_HEAD && wg == 0 && w < ntok) {
                // final argmax per token over the workgroup candidates (lowest row on ties): one wave per token
                float v = -INFINITY;
                int ix = 0x7fffffff;
                for (int c = lane; c < nwg; c += 32) {
                    const float cv = G->cand_v[w * nwg + c];
                    const int ci = G->cand_i[w * nwg + c];
                    if (cv > v || (cv == v && ci < ix)) { v = cv; ix = ci; }
                }
                for (int mm = 16; mm > 0; mm >>= 1) {
                    const float ov = xs(v, mm);
                    const int oi = xs(ix, mm);
                    if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                }
                if (lane == 0) G->out_token[w] = ix;
            }
        }
    }
    if (M37_BAR != 0 && t == 0) gsync_exit(S);
    if (wg == 0 && t == 0) {
        G->ctl->barriers = S.barriers;
        if (prof) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = 0xFFFE; }
    }
}

#if M103_MS
// M10.3: decode_window_ms.hip: the multi-session kernels only (split-K attention variant; its per-head path covers tokens below M73_THR cells with the same bits)
extern "C" __global__ __launch_bounds__(256) void decode_window_ms1(const PGlobalW* __restrict__ G, PTokenW tk, PTokMs ms) { window_kernel<1, true>(G, tk, ms); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ms2(const PGlobalW* __restrict__ G, PTokenW tk, PTokMs ms) { window_kernel<2, true>(G, tk, ms); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ms3(const PGlobalW* __restrict__ G, PTokenW tk, PTokMs ms) { window_kernel<3, true>(G, tk, ms); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ms4(const PGlobalW* __restrict__ G, PTokenW tk, PTokMs ms) { window_kernel<4, true>(G, tk, ms); }
#else
// M7.17: decode_window_spec.hip defines M717_SPEC_ONLY: its code object holds only the N = 2..4 kernels (plain decode keeps decode_window.co; LLVM compiles
// the kernels of one module with module-wide state, so the N = 1 kernels must not share a module with changed N >= 2 code)
#ifndef M717_SPEC_ONLY
extern "C" __global__ __launch_bounds__(256) void decode_window_n1(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<1, true>(G, tk IMG_ARG); }
#endif
#if !M113_IMG || defined(M717_SPEC_ONLY)   // M11.3b: decode_window_img.co holds the N = 1 kernels only
extern "C" __global__ __launch_bounds__(256) void decode_window_n2(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<2, true>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_n3(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<3, true>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_n4(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<4, true>(G, tk IMG_ARG); }
#endif
// M7.6: variants without the split-K code (selected by the host when every token has fewer than M73_THR cells)
#ifndef M717_SPEC_ONLY
extern "C" __global__ __launch_bounds__(256) void decode_window_ns1(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<1, false>(G, tk IMG_ARG); }
#endif
#if !M113_IMG || defined(M717_SPEC_ONLY)
extern "C" __global__ __launch_bounds__(256) void decode_window_ns2(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<2, false>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ns3(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<3, false>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ns4(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<4, false>(G, tk IMG_ARG); }
#endif
#endif
