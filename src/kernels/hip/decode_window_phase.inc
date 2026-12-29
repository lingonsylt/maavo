// The work of one phase of the window kernel up to its grid barrier. Included in the phase loop of window_kernel, or (VP26_SHELL) in the body of window_phase_fn, one function per phase
// class. In scope: G, tk, Ly, il, nl, head, kind, ntok, pos0, wg, nwg, t, w, lane, kq_scale, cur, pend, tab0, S, prof.
#ifndef PHASE_ABORT
#define PHASE_ABORT return
#define PHASE_WAIT NoWait{}
#define PHASE_ONLY(k)
#define PHASE_HAS(k) true
#define PHASE_JOBS run_jobs<NT>
#endif
            float bv[NT];
            int bi[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) { bv[n] = -INFINITY; bi[n] = 0x7fffffff; }
            int wg0 = 0, nw = nwg;

            switch (kind) {
            // ----------------------------------------------------------------------------- PLE
            case W_PLE0: PHASE_ONLY(W_PLE0)
#if M121_VAR
                if (wg < ntok) ple_dequant_var(G, wg);
#else
                if (wg < ntok) ple_dequant(G, wg);
#endif
                break;
            case W_PLE1: PHASE_ONLY(W_PLE1) break;
            case W_PLE2: PHASE_ONLY(W_PLE2) {
                if (wg < kHC) {
                    for (int n = 0; n < ntok; ++n) ple_inject_stream(G, *Ly, wg, n, pos0, pend, cur, s_red);
                }
                cur ^= 1;
                pend = 0;
                break;
            }
            // ----------------------------------------------------------------------------- A0: stream preparation
            case W_A0A: case W_A0F: case W_A0H: PHASE_ONLY(W_A0A) {
                const int hidx = kind == W_A0A ? 0 : kind == W_A0F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
#if V4_HCF
                hcf_down<NT>(G, hc, hidx, pend, cur, il * 32 + kind, PHASE_WAIT);
#else
                constexpr int AP = NT <= 3 ? 4 : 2;   // M78_A0SPLIT: parts per unit
                if (M78_A0SPLIT && nwg >= 4 * ntok * AP) {
                    if (wg < 4 * ntok * AP) {
                        const int u = wg / AP;
                        a0_unit_split<8 / AP>(G, hc, hidx, pend, cur, u >> 2, u & 3, wg % AP);
                    }
                } else if (wg < 4 * ntok) {
                    a0_unit(G, hc, hidx, pend, cur, wg >> 2, wg & 3);
                }
#endif
                cur ^= 1;
                pend = 0;
                break;
            }
            case W_A1A: case W_A1F: case W_A1H: PHASE_ONLY(W_A1A) break;
            case W_A2A: case W_A2F: case W_A2H: PHASE_ONLY(W_A2A) {
                const int hidx = kind == W_A2A ? 0 : kind == W_A2F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
#if V4_HCF
                if (hc.up.type == 2) hcf_up2<NT>(G, hc, hidx, cur, PHASE_WAIT);
                else {
                    const auto wait = PHASE_WAIT;
                    wait();
                    hcf_up<NT>(G, hc, hidx, cur, ntok);
                }
#else
                a2_phase<NT>(G, hc, hidx, cur, ntok, (M36_STAMP_A2 && prof && wg == 0) ? G->prof + 2 * kProfPairs + (size_t)kProfBar * kProfWg * 2 : nullptr);
#endif
                break;
            }
            // ----------------------------------------------------------------------------- GDN
            case W_G1: PHASE_ONLY(W_G1) break;
            case W_G2: PHASE_ONLY(W_G2) {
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
            case W_G3: PHASE_ONLY(W_G3) pend = 1; break;
            // ----------------------------------------------------------------------------- QSA
            case W_Q1: PHASE_ONLY(W_Q1) break;
            case W_Q2: PHASE_ONLY(W_Q2) {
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
            case W_Q3: PHASE_ONLY(W_Q3) {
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
            case W_Q4: PHASE_ONLY(W_Q4) {
                if (M77_STAMP) { if (wg == 0 && t == 0) s_stp[0] = wall_clock64(); }   // slot 0: entry of the top-k phase (slots 1..6: inside the top-k; 7: barrier released)
                if (wg < ntok) {
                    const int nvn = (WPOS_(pos0, wg) + 1) >> 2;
                    if (nvn > G->idx_top_blocks)
                        qsa_topk_sel(G->scores + (size_t)wg * G->score_stride, nvn, G->idx_top_blocks, G->sel + (size_t)wg * kSelStride, G->nsel + wg,
                                    reinterpret_cast<int*>(s_act), reinterpret_cast<int*>(s_red));
                }
                break;
            }
            case W_Q5: PHASE_ONLY(W_Q5) {
                if constexpr (M73_SPLIT_WIN != 0 && SPLITK) {   // M7.3: split-K units + in-phase barrier + merge
                    if (!qsa_attn_split<NT == 1>(G, *Ly, ntok, pos0, kq_scale, S)) PHASE_ABORT;
                } else {
                float* sc = reinterpret_cast<float*>(s_act);
                float* qh = sc + 2080;
                int* cl = reinterpret_cast<int*>(qh + 256);   // cell list: 2051 ints at most (byte 9344 .. 17548 of s_x)
                for (int job = wg; job < 16 * ntok; job += nwg) qsa_attn_head(G, *Ly, job & 15, job >> 4, WPOS_(pos0, job >> 4), kq_scale, sc, qh, cl, s_red);
                }
                break;
            }
            case W_Q6: PHASE_ONLY(W_Q6) pend = 1; break;
            // ----------------------------------------------------------------------------- MoE
            case W_R: PHASE_ONLY(W_R) break;
            case W_T: PHASE_ONLY(W_T) {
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
            case W_GU: PHASE_ONLY(W_GU) {
                if (M37_STAMP == 1) ST(0);
#if MAAVO_LANES
                build_union_lanes(G, ntok, Ly, il, tk.sched != 0);
                const int R = __builtin_amdgcn_readfirstlane(s_R), M = __builtin_amdgcn_readfirstlane(s_U) - R;
#define GU_RUN(P) moe_gu_split<P, NT, WRPW_GU>(G, *Ly, s_tab, R, M)
#else
#define GU_RUN(P) moe_gu_run<P, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U)
#ifdef M717_SPEC_ONLY
                build_union_ballot(G, ntok, Ly);
#else
                build_union(G, ntok, Ly);
#endif
#endif
                const int U = s_U;
                if (M37_STAMP == 1) ST(1);
                if (wg == 0 && t == 0) { atomicAdd(&G->ctl->usum, (unsigned)U); atomicAdd(&G->ctl->ucnt, 1u); }
#ifdef M41_IQ3
                // UD-IQ3_XXS code object (decode_window_iq3.hip): kinds 0 (IQ4_XS gate/up, layers 24..31), 5 (IQ3_XXS) and 6 (IQ3_S)
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); GU_RUN(PolIQ4_XS); break;
                    case 5: tab_init_if<PolIQ3_XXS>(tab0, 106, s_tab); GU_RUN(PolIQ3_XXS); break;
                    default: tab_init_if<PolIQ3_S>(tab0, 107, s_tab); GU_RUN(PolIQ3_S); break;
                }
#elif M121_VAR
                switch (Ly->moe_kind) {   // M12.1: kinds 0 and 1 only (the host refuses the others)
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); GU_RUN(PolIQ4_XS); break;
                    default: tab_init_if<PolQ5_K>(tab0, 101, s_tab); GU_RUN(PolQ5_K); break;
                }
#else
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); GU_RUN(PolIQ4_XS); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 101, s_tab); GU_RUN(PolQ5_K); break;
                    case 2: tab_init_if<PolIQ2_XXS>(tab0, 102, s_tab); GU_RUN(PolIQ2_XXS); break;
                    case 3: tab_init_if<PolIQ2_XS>(tab0, 103, s_tab); GU_RUN(PolIQ2_XS); break;
                    default: tab_init_if<PolIQ2_S>(tab0, 104, s_tab); GU_RUN(PolIQ2_S); break;
                }
#endif
#undef GU_RUN
                if (M37_STAMP == 1) ST(5);
                break;
            }
            case W_GQ: PHASE_ONLY(W_GQ) {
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
            case W_DN: PHASE_ONLY(W_DN) {
                if (M37_STAMP == 2) ST(0);
                if (!(M78_UNION & 2)) build_union(G, ntok);   // M78_UNION bit 1
                const int U = s_U;
                if (M37_STAMP == 2) ST(1);
#if MAAVO_LANES
                const int R = __builtin_amdgcn_readfirstlane(s_R), nl = n_lanes(__builtin_amdgcn_readfirstlane(s_U) - R);
                nw = nwg - nl;   // the shared expert's down projection (below) keeps off the lanes
#define DN_RUN(P) moe_dn_part<P, NT, WRPW_DN>(G, *Ly, s_tab, R, U - R, nl)
#else
                float* pr = reinterpret_cast<float*>(s_act);
#define DN_RUN(P) moe_dn_run<P, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr)
#endif
#ifdef M41_IQ3
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); DN_RUN(PolQ4_K); break;
                    case 5: tab_init_if<PolIQ3_S>(tab0, 206, s_tab); DN_RUN(PolIQ3_S); break;
                    default: tab_init_if<PolIQ4_XS>(tab0, 207, s_tab); DN_RUN(PolIQ4_XS); break;
                }
#elif M121_VAR
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); DN_RUN(PolQ4_K); break;
                    default: tab_init_if<PolQ5_K>(tab0, 201, s_tab); DN_RUN(PolQ5_K); break;
                }
#else
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); DN_RUN(PolQ4_K); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 201, s_tab); DN_RUN(PolQ5_K); break;
                    case 2: tab_init_if<PolIQ2_XS>(tab0, 202, s_tab); DN_RUN(PolIQ2_XS); break;
                    case 3: tab_init_if<PolIQ2_S>(tab0, 203, s_tab); DN_RUN(PolIQ2_S); break;
                    default: tab_init_if<PolIQ3_XXS>(tab0, 204, s_tab); DN_RUN(PolIQ3_XXS); break;
                }
#endif
#undef DN_RUN
                if (M37_STAMP == 2) ST(5);
                pend = 2;
                break;
            }
            case W_HEAD: PHASE_ONLY(W_HEAD) break;
            default: break;
            }

            ST78(0);
#if M103_MS
            PHASE_JOBS(G, Ly, kind, ntok, head ? 0 : il, wg0, nw, tk.want_logits, bv, bi);   // M10.3: the conv epilogue (EpConvN) takes the block index in place of pos0
#else
            PHASE_JOBS(G, Ly, kind, ntok, pos0, wg0, nw, tk.want_logits, bv, bi);
#endif
#if MAAVO_LANES
            if (PHASE_HAS(W_DN) && kind == W_DN) {
                const int R = __builtin_amdgcn_readfirstlane(s_R), M = __builtin_amdgcn_readfirstlane(s_U) - R;
                if (M > 0) { if (!gsync(S)) PHASE_ABORT; }
                else __syncthreads();
                moe_dn_combine<NT>(G, R, M, nwg - nw);
            }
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

            if (PHASE_HAS(W_HEAD) && kind == W_HEAD) {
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
