// MTP draft kernel (M5.2, decisions D4 / D7): one cooperative launch evaluates the native MTP block (block 40, its own experts and its own KV /
// indexer cache) for up to kMaxCatch "catch-up" tokens (true trunk hidden state paired with each token, spec 3.9) and then chains up to
// kMaxDraft - 1 further draft steps entirely on the device: the argmax of the reduced-vocabulary head selects a row, the row's embedding comes from a
// gathered F32 table (embv), the MTP block's own residual is the next step's hidden input. No host round trip between draft steps.
//
// Step (position p, token x_p, hidden h_{p-1}):
//   M_EMB  e = RMSNorm(emb(x_p)) * enorm ; hn = RMSNorm_8192(h) * hnorm ; per stream s: [e | hn_s] -> two-term int8 (one workgroup per stream)
//   M_EH   eh_proj (4096 -> 2048) per stream -> the block's input residual (4 streams)
//   QSA layer + MoE layer of block 40 (the phases of the window kernel at NT = 1, same code, window_common.h)
//   head   hc head mixer (nextn.hc_head_*), reduced head GEMV over V rows, argmax -> d_row / d_tok.
// Same arithmetic building blocks as the trunk kernels (int8 two-term activations); the draft is only a proposal, the trunk verifies it.
#include "window_common.h"
#include "mtp_params.h"

// V7: element e (0..2047) of a quantized embedding row, bit-identical to core/quant/dequant.cpp (no FMA there: the file is built for baseline x86-64).
__device__ __forceinline__ float emb_q5_k(const uint8_t* row, int e) {
#pragma clang fp contract(off)
    const maavo_block_q5_K* b = reinterpret_cast<const maavo_block_q5_K*>(row) + (e >> 8);
    const int i = e & 255, sb = i >> 5, l = i & 31, g = i >> 6;
    const uint8_t* s = b->scales;
    int sc, mn;
    if (sb < 4) { sc = s[sb] & 63; mn = s[sb + 4] & 63; }
    else { sc = (s[sb + 4] & 0xF) | ((s[sb - 4] >> 6) << 4); mn = (s[sb + 4] >> 4) | ((s[sb] >> 6) << 4); }
    const int lo = (b->qs[g * 32 + l] >> (4 * (sb & 1))) & 0xF, hi = (b->qh[l] >> sb) & 1;
    const float d1 = maavo_dev::h2f(b->d) * (float)sc, m1 = maavo_dev::h2f(b->dmin) * (float)mn;
    return d1 * (float)(lo + 16 * hi) - m1;
}
__device__ __forceinline__ float emb_q8_0(const uint8_t* row, int e) {
    const maavo_block_q8_0* b = reinterpret_cast<const maavo_block_q8_0*>(row) + (e >> 5);
    return (float)b->qs[e & 31] * maavo_dev::h2f(b->d);
}

__device__ __forceinline__ void mtp_prologue(const PGlobalW* G, const PMtp* M, const PTokenM& tk, int step, int cur, int s) {
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const float* emb;
    const float* hp;
    int qrow = -1;   // V7: >= 0: the embedding is row qrow of the quantized table
    if (step < tk.ncatch) {
        if (tk.chain_row && M->embq_type) { qrow = *tk.chain_row; emb = nullptr; }
        else emb = tk.chain_row ? M->embv + (size_t)(*tk.chain_row) * kE : tk.emb_cat + (size_t)step * kE;   // M5.3: sampled draft token (row of the draft vocabulary)
        hp = tk.hsrc[step];
    } else {
        // chained step: the previous step's head argmax (candidates of every workgroup, lowest row on ties) selects the embedding row
        float v = -INFINITY;
        int ix = 0x7fffffff;
        for (int c = lane; c < (int)gridDim.x; c += 32) {
            const float cv = G->cand_v[c];
            const int ci = G->cand_i[c];
            if (cv > v || (cv == v && ci < ix)) { v = cv; ix = ci; }
        }
        for (int mm = 16; mm > 0; mm >>= 1) {
            const float ov = xs(v, mm);
            const int oi = xs(ix, mm);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (M->embq_type) { qrow = ix; emb = nullptr; }
        else emb = M->embv + (size_t)ix * kE;
        hp = G->Hb + (size_t)cur * kWMax * kHD;
    }
    float ev[8], hs[8];
    float sqe = 0.f, sqh = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (qrow < 0) ev[m] = emb[t + 256 * m];
        else {
            const uint8_t* qr = M->embq + (size_t)qrow * M->embq_row;
            ev[m] = M->embq_type == 13 ? emb_q5_k(qr, t + 256 * m) : emb_q8_0(qr, t + 256 * m);
        }
        sqe = __builtin_fmaf(ev[m], ev[m], sqe);
    }
#pragma unroll
    for (int s2 = 0; s2 < kHC; ++s2) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float x = hp[s2 * kE + t + 256 * m];
            sqh = __builtin_fmaf(x, x, sqh);
            if (s2 == s) hs[m] = x;
        }
    }
    sqe = block_sum(sqe, s_red);
    sqh = block_sum(sqh, s_red);
    const float se = 1.0f / sqrtf(sqe / (float)kE + G->rms_eps);
    const float sh = 1.0f / sqrtf(sqh / (float)kHD + G->rms_eps);
    float xe[8], xh[8];
    QW qe[8], qh[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        xe[m] = ev[m] * se * M->enorm[t + 256 * m];
        xh[m] = hs[m] * sh * M->hnorm[s * kE + t + 256 * m];
    }
    quant_wave_n<8>(xe, qe);
    quant_wave_n<8>(xh, qh);
    int8_t* xq = M->xq_m + (size_t)s * 2 * 4096;
    XMeta* xm = reinterpret_cast<XMeta*>(M->xm_m) + (size_t)s * 2 * 128;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        put_q(xq, xm, 4096, t + 256 * m, m * 8 + w, qe[m]);
        put_q(xq, xm, 4096, kE + t + 256 * m, 64 + m * 8 + w, qh[m]);
    }
}

__device__ __forceinline__ void mtp_kernel(const PGlobalW* __restrict__ G, const PMtp* __restrict__ M, PTokenM tk IMG_PARAM) {
    constexpr int NT = 1;
    const int t = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const int w = (t >> 5), lane = t & 31;
#if M113_IMG
    if (t == 0) s_img = img;
    __syncthreads();
#endif
    Sync S;
    S.c = G->ctl;
    S.G = nwg;
    S.target = M37_BAR == 0 ? __hip_atomic_load(&G->ctl->gen, __ATOMIC_RELAXED, AGENT) : 0u;
    S.barriers = 0;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    unsigned long long* prof = tk.prof ? G->prof : nullptr;
    int nprof = 0;
    if (prof && wg == 0 && t == 0) { prof[0] = wall_clock64(); prof[1] = 0xFFFF; nprof = 1; }
    if (t == 0) s_stp = nullptr;

    const PLayer* Ly = &M->layer;
    int cur = 0, pend = 0;
    int tab0 = -1;
    const float kq_scale = 1.0f / sqrtf(256.0f);
    const int nsteps = tk.ncatch + (tk.nd > 1 ? tk.nd - 1 : 0);

    for (int step = 0; step < nsteps; ++step) {
        const int pos0 = tk.pos0 + step;
        const bool want_head = tk.nd > 0 && step >= tk.ncatch - 1;
        const int di = step - (tk.ncatch - 1);   // index of the draft this step's head produces
        pend = 0;
        // phase sequence of a step
        static constexpr int kSeq[23] = {M_EMB, M_EH, W_A0A, W_A1A, W_A2A, W_Q1, W_Q2, W_Q3, W_Q4, W_Q5, W_Q6, W_A0F, W_A1F, W_A2F, W_R, W_T, W_GU, W_GQ, W_DN,
                                         W_A0H, W_A1H, W_A2H, W_HEAD};
        const int nph = want_head ? 23 : 19;
        for (int k = 0; k < nph; ++k) {
            const int kind = kSeq[k];
            if ((kind == W_Q3 || kind == W_Q4) && ((pos0 + 1) >> 2) <= G->idx_top_blocks) continue;   // all pooled blocks are selected: no top-k
            float bv[NT];
            int bi[NT];
            bv[0] = -INFINITY;
            bi[0] = 0x7fffffff;
            int wg0 = 0, nw = nwg;
            switch (kind) {
            case M_EMB:
                if (wg < kHC) mtp_prologue(G, M, tk, step, cur, wg);
                break;
            case M_EH: {
                // four jobs (one per stream), same weights; tiles round-robin over the workgroups
                const PLin* L = &M->eh_proj;
                const int rpt = job_rpt(*L, 2);
                const int ntl = (L->rows + rpt - 1) / rpt;
                int tile = wg;
#pragma unroll
                for (int q = 0; q < kHC; ++q) {
                    if (tile < (q + 1) * ntl) {
                        JobW jb = mkjob(L, M->xq_m + (size_t)q * 2 * 4096, reinterpret_cast<const XMeta*>(M->xm_m) + (size_t)q * 2 * 128, nullptr, 0,
                                        G->Hb + (size_t)cur * kWMax * kHD + q * kE, 0);
                        const int first = tile - q * ntl;
                        job_tiles<NT, 2>(jb, 1, pos0, bv, bi, first, ntl, nwg);
                        tile += ((ntl - first + nwg - 1) / nwg) * nwg;
                    }
                }
                break;
            }
            case W_A0A: case W_A0F: case W_A0H: {
                const int hidx = kind == W_A0A ? 0 : kind == W_A0F ? 1 : 2;
                const PHc& hc = kind == W_A0H ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                if (wg < 4) a0_unit(G, hc, hidx, pend, cur, 0, wg);
                cur ^= 1;
                pend = 0;
                break;
            }
            case W_A1A: case W_A1F: case W_A1H: break;
            case W_A2A: case W_A2F: case W_A2H: {
                const int hidx = kind == W_A2A ? 0 : kind == W_A2F ? 1 : 2;
                const PHc& hc = kind == W_A2H ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                a2_phase<NT>(G, hc, hidx, cur, 1, nullptr);
                break;
            }
            case W_Q1: break;
            case W_Q2: {
                float* xq = reinterpret_cast<float*>(s_act);
                for (int b = wg; b < 24; b += nwg) {
                    if (b == 23 && ((pos0 + 1) & 3) != 0) continue;
                    qsa_prep_task(G, *Ly, b, 0, pos0, xq, s_red);
                }
                if (wg == nwg - 1) {   // at most idx_top_blocks pooled blocks: select all of them
                    const int nvn = (pos0 + 1) >> 2;
                    if (nvn <= G->idx_top_blocks) {
                        for (int i = t; i < nvn; i += 256) G->sel[i] = i;
                        if (t == 0) G->nsel[0] = nvn;
                    }
                }
                break;
            }
            case W_Q3: {
                float* qv = reinterpret_cast<float*>(s_act);
                const int nvn = (pos0 + 1) >> 2;
                for (int i = t; i < 512; i += 256) qv[i] = G->IQn[i];
                __syncthreads();
#if M77_SCORE
                qsa_score_loop_multi(G, *Ly, 1, pos0, qv);
#else
                qsa_score_loop(G, *Ly, 0, nvn, qv);
#endif
                __syncthreads();
                break;
            }
            case W_Q4: {
                if (wg == 0) {
                    const int nvn = (pos0 + 1) >> 2;
                    qsa_topk_sel(G->scores, nvn, G->idx_top_blocks, G->sel, G->nsel, reinterpret_cast<int*>(s_act), reinterpret_cast<int*>(s_red));
                }
                break;
            }
            case W_Q5: {
                if constexpr (M73_SPLIT_MTP != 0) {   // M7.3: split-K units + in-phase barrier + merge
                    if (!qsa_attn_split<true>(G, *Ly, 1, pos0, kq_scale, S)) return;
                } else {
                float* sc = reinterpret_cast<float*>(s_act);
                float* qh = sc + 2080;
                int* cl = reinterpret_cast<int*>(qh + 256);
                for (int job = wg; job < 16; job += nwg) qsa_attn_head(G, *Ly, job, 0, pos0, kq_scale, sc, qh, cl, s_red);
                }
                break;
            }
            case W_Q6: pend = 1; break;
            case W_R: break;
            case W_T: {
                if (wg == 0) {
                    moe_top8(G, 0, s_red, G->route_log ? G->route_log + step * 8 : nullptr);
                } else if (wg == 1) {
                    float d = 0.f;
                    for (int i = t; i < kE; i += 256) d += Ly->shexp_gate[i] * G->a_f32[i];
                    d = block_sum(d, s_red);
                    if (t == 0) G->sgv[0] = sigm(d);
                }
                wg0 = 2;
                nw = nwg - 2;
                break;
            }
            case W_GU: {
                build_union(G, 1, Ly);
                const int U = s_U;
#if M121_MTP_Q8
                moe_gu_run<PolQ8_0, NT, WRPW_GU>(G, *Ly, s_tab, 1, U);   // moe_kind 8: Q8_0 gate / up / down (no lookup table)
#else
                switch (Ly->moe_kind) {
                    case 1: tab_init_if<PolQ5_K>(tab0, 101, s_tab); moe_gu_run<PolQ5_K, NT, WRPW_GU>(G, *Ly, s_tab, 1, U); break;
                    default: tab_init_if<PolQ4_K>(tab0, 105, s_tab); moe_gu_run<PolQ4_K, NT, WRPW_GU>(G, *Ly, s_tab, 1, U); break;   // moe_kind 5: Q4_K gate / up / down
                }
#endif
                break;
            }
            case W_GQ: {
                build_union(G, 1);
                const int U = s_U;
                const int nexp = U * 16, total = nexp + 16;
                for (int bidx = wg * 8 + w; bidx < total; bidx += nwg * 8) {
                    if (bidx < nexp) {
                        const int u = bidx >> 4, b = bidx & 15;
                        const float v = G->moe_h[((size_t)u * kWMax) * 512 + b * 32 + lane];
                        const QW q = quant_wave(v);
                        put_q(G->xq_hq + ((size_t)u * kWMax) * 2 * 512, reinterpret_cast<XMeta*>(G->xm_hq) + ((size_t)u * kWMax) * 2 * 16, 512, b * 32 + lane, b, q);
                    } else {
                        const int b = bidx - nexp;
                        const int i = b * 32 + lane;
                        const float v = silu_f(G->shg[i]) * G->shu[i];
                        const QW q = quant_wave(v);
                        put_q(G->xq_sh, reinterpret_cast<XMeta*>(G->xm_sh), 512, i, b, q);
                    }
                }
                break;
            }
            case W_DN: {
                build_union(G, 1);
                const int U = s_U;
                float* pr = reinterpret_cast<float*>(s_act);
#if M121_MTP_Q8
                moe_dn_run<PolQ8_0, NT, WRPW_DN>(G, *Ly, s_tab, 1, U, pr);
#else
                switch (Ly->moe_kind) {
                    case 1: tab_init_if<PolQ5_K>(tab0, 201, s_tab); moe_dn_run<PolQ5_K, NT, WRPW_DN>(G, *Ly, s_tab, 1, U, pr); break;
                    default: tab_init_if<PolQ4_K>(tab0, 205, s_tab); moe_dn_run<PolQ4_K, NT, WRPW_DN>(G, *Ly, s_tab, 1, U, pr); break;
                }
#endif
                pend = 2;
                break;
            }
            default: break;
            }

            if (kind != M_EMB && kind != M_EH) run_jobs<NT>(G, Ly, kind, 1, pos0, wg0, nw, tk.want_logits, bv, bi);

            if (kind == W_HEAD) {
                float v = bv[0];
                int ix = bi[0];
                for (int mm = 16; mm > 0; mm >>= 1) {
                    const float ov = xs(v, mm);
                    const int oi = xs(ix, mm);
                    if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                }
                if (lane == 0) { s_cv[w] = v; s_ci[w] = ix; }
                __syncthreads();
                if (t == 0) {
                    float bvv = s_cv[0];
                    int bii = s_ci[0];
                    for (int i = 1; i < 8; ++i)
                        if (s_cv[i] > bvv || (s_cv[i] == bvv && s_ci[i] < bii)) { bvv = s_cv[i]; bii = s_ci[i]; }
                    G->cand_v[wg] = bvv;
                    G->cand_i[wg] = bii;
                }
            }

            if (!gsync(S)) return;
            if (prof && wg == 0 && t == 0 && nprof < kProfPairs - 1) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = kind; ++nprof; }

            if (kind == W_HEAD && wg == 0 && w == 0) {
                // final argmax over the workgroup candidates (lowest row on ties): the draft of this step
                float v = -INFINITY;
                int ix = 0x7fffffff;
                for (int c = lane; c < nwg; c += 32) {
                    const float cv = G->cand_v[c];
                    const int ci = G->cand_i[c];
                    if (cv > v || (cv == v && ci < ix)) { v = cv; ix = ci; }
                }
                for (int mm = 16; mm > 0; mm >>= 1) {
                    const float ov = xs(v, mm);
                    const int oi = xs(ix, mm);
                    if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                }
                if (lane == 0 && di >= 0 && di < kMaxDraft && !tk.skip_draft_out) {
                    M->d_row[di] = ix;
                    M->d_tok[di] = M->idmap ? M->idmap[ix] : ix;
                }
            }
        }
    }
    if (M37_BAR != 0 && t == 0) gsync_exit(S);
    if (wg == 0 && t == 0) {
        G->ctl->barriers = S.barriers;
        if (prof) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = 0xFFFE; }
    }
}

extern "C" __global__ __launch_bounds__(256) void decode_mtp(const PGlobalW* __restrict__ G, const PMtp* __restrict__ M, PTokenM tk IMG_PARAM) { mtp_kernel(G, M, tk IMG_ARG); }
