// M3.8 attribution harness: isolated phases of the window kernel, run in a loop of their own with the real engine buffers and weights.
// Same tile code (window_common.h / gemv_v2.h, no copy), the same grid barrier after every repetition, 60 workgroups of 256 threads, launched
// cooperatively like the window kernel. Not part of the decode path; built only for the attribution (docs/reports/task_m3.8_report.md).
//
// Conditions: hot = the same layer (and the same experts) every repetition; cold = repetition r uses layer r mod n_layer (and an expert window that advances
// by U per repetition), so the weights are never re-read within the repetitions the 64 MiB Infinity Cache can hold. flush_units > 0 additionally streams a
// large buffer through the caches before every timed repetition. The timed interval of repetition r is [end of barrier r-1, end of barrier r] seen by WG 0,
// the same definition as the phase times of --prof in the real kernel (barrier included).
// Compile-time switches (code-object variants): M38_LOADS_ONLY, M38_ALIAS (gemv_v2.h).
#include "window_common.h"

template <int NT>
__device__ __forceinline__ int pb_layer(const PGlobalW* G, int mode, int rep, int hot) {
    // the rep-th layer that has the layer type the phase needs (GDN or QSA layers for the type specific phases, any layer otherwise)
    const int nl = G->n_layer;
    const int want = (mode == PB_QKVZ || mode == PB_SSMOUT || mode == PB_GDN) ? 1 : (mode == PB_QSA_QKV || mode == PB_QSA_O) ? 0 : -1;
    int cnt = 0;
    for (int i = 0; i < nl; ++i)
        if (want < 0 || (G->layers[i].gdn != 0) == (want == 1)) ++cnt;
    const int r = hot ? 0 : rep % cnt;
    int k = 0;
    for (int i = 0; i < nl; ++i) {
        if (want >= 0 && (G->layers[i].gdn != 0) != (want == 1)) continue;
        if (k == r) return i;
        ++k;
    }
    return 0;
}
// expert ids of the window: token n takes the experts at positions floor(n (U - 8) / (N - 1)) + 0..7 of a ring of U experts, so the union has U experts (N = 1: U = 8)
__device__ __forceinline__ int pb_id(int l, int ntok, int U, int base) {
    const int n = l >> 3, k = l & 7;
    const int pos = ntok > 1 ? (n * (U - 8)) / (ntok - 1) : 0;
    return (base + pos + k) & 255;
}

// PB_ONLY=<mode>: the code object contains only that phase (the others are dead code), i.e. the register budget and code size of a kernel of its own
// ("split monolith" condition of attribution rule D1); without it every phase is compiled in and the mode is a run-time value.
#ifdef PB_ONLY
#define PB_MODE(pb) ((int)(PB_ONLY))
#else
#define PB_MODE(pb) ((pb).mode)
#endif
template <int NT>
__device__ __forceinline__ void pb_kernel(const PGlobalW* __restrict__ G, PTokenW tk, PBench pb) {
    const int t = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const int pmode = PB_MODE(pb);
    const int w = t >> 5, lane = t & 31;
    const int ntok = tk.ntok, pos0 = tk.pos0;
    Sync S;
    S.c = G->ctl;
    S.G = nwg;
    S.target = M37_BAR == 0 ? __hip_atomic_load(&G->ctl->gen, __ATOMIC_RELAXED, AGENT) : 0u;
    S.barriers = 0;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    int tab0 = -1;
    const int cur = 0, pend = 0;
    float bv[NT];
    int bi[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) { bv[n] = -INFINITY; bi[n] = 0x7fffffff; }
    unsigned long long tprev = 0;
    int il = pb_layer<NT>(G, pmode, 0, pb.hot);   // chosen outside the timed interval (it is a loop over the layer table)
    if (t == 0) tprev = wall_clock64();
    for (int rep = 0; rep < pb.reps; ++rep) {
        if (pb.flush_units > 0) {
            unsigned acc = 0;
            for (int i = wg * 256 + t; i < pb.flush_units; i += nwg * 256) {
                const uint4 v = reinterpret_cast<const uint4 PK_AS*>(pb.flush)[i];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            asm volatile("" : : "v"(acc));
            if (!gsync(S)) return;
            if (t == 0) tprev = wall_clock64();
        }
        const PLayer* Ly = &G->layers[il];
        const int hidx = (pb.hot ? 0 : (rep & 1));
        const PHc& hc = hidx == 0 ? Ly->hc_attn : Ly->hc_ffn;
        int wg0 = 0, nw = nwg;
        switch (pmode) {
        case PB_QKVZ: run_jobs<NT>(G, Ly, W_G1, ntok, pos0, 0, nwg, 0, bv, bi); break;
        case PB_SSMOUT: run_jobs<NT>(G, Ly, W_G3, ntok, pos0, 0, nwg, 0, bv, bi); break;
        case PB_QSA_O: run_jobs<NT>(G, Ly, W_Q6, ntok, pos0, 0, nwg, 0, bv, bi); break;
        case PB_QSA_QKV: run_jobs<NT>(G, Ly, W_Q1, ntok, pos0, 0, nwg, 0, bv, bi); break;
        case PB_HCDOWN: {
            // the real phase kinds W_A1A / W_A1F differ only in the layer's hc block: build the job by hand
            run_jobs<NT>(G, Ly, hidx == 0 ? W_A1A : W_A1F, ntok, pos0, 0, nwg, 0, bv, bi);
            break;
        }
        case PB_HCUP: a2_phase<NT>(G, hc, hidx, cur, ntok, nullptr); break;
        case PB_ROUTER: run_jobs<NT>(G, Ly, W_R, ntok, pos0, 0, nwg, 0, bv, bi); break;
        case PB_TSH: run_jobs<NT>(G, Ly, W_T, ntok, pos0, 2 * ntok, nwg - 2 * ntok, 0, bv, bi); break;
        case PB_A0: if (wg < 4 * ntok) a0_unit(G, hc, hidx, pend, cur, wg >> 2, wg & 3); break;
        case PB_GU: case PB_GU_GROUPED: {
            build_union(G, ntok, Ly);
            const int U = s_U;
            if (pmode == PB_GU_GROUPED) {   // probe of the fused-GQ tile order (IQ2_XXS gate/up only; M3.8 uses the UD-IQ2_XXS file)
                tab_init_if<PolIQ2_XXS>(tab0, 102, s_tab);
                moe_gu_run<PolIQ2_XXS, NT, WRPW_GU, true>(G, *Ly, s_tab, ntok, U);
                break;
            }
            switch (Ly->moe_kind) {
                case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); moe_gu_run<PolIQ4_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                case 1: tab_init_if<PolQ5_K>(tab0, 101, s_tab); moe_gu_run<PolQ5_K, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                case 2: tab_init_if<PolIQ2_XXS>(tab0, 102, s_tab); moe_gu_run<PolIQ2_XXS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                case 3: tab_init_if<PolIQ2_XS>(tab0, 103, s_tab); moe_gu_run<PolIQ2_XS, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
                default: tab_init_if<PolIQ2_S>(tab0, 104, s_tab); moe_gu_run<PolIQ2_S, NT, WRPW_GU>(G, *Ly, s_tab, ntok, U); break;
            }
            break;
        }
        case PB_GQ: {
            build_union(G, ntok);
            const int U = s_U;
            const int nexp = U * ntok * 16, total = nexp + ntok * 16;
            for (int bidx = wg * 8 + w; bidx < total; bidx += nwg * 8) {
                if (bidx < nexp) {
                    const int u = bidx / (ntok * 16), r = bidx % (ntok * 16), n = r >> 4, b = r & 15;
                    if (NT >= M36_MASK_MINN && !((s_umask[u] >> n) & 1u)) continue;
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
        case PB_DN: {
            build_union(G, ntok, Ly);   // fills s_eptr (in the real kernel the gate/up phase of the same layer did that; a missing Ly here made the first solo DN run read stale LDS as expert pointers and hang the GPU)
            const int U = s_U;
            float* pr = reinterpret_cast<float*>(s_act);
            switch (Ly->moe_kind) {
                case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); moe_dn_run<PolQ4_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                case 1: tab_init_if<PolQ5_K>(tab0, 201, s_tab); moe_dn_run<PolQ5_K, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                case 2: tab_init_if<PolIQ2_XS>(tab0, 202, s_tab); moe_dn_run<PolIQ2_XS, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                case 3: tab_init_if<PolIQ2_S>(tab0, 203, s_tab); moe_dn_run<PolIQ2_S, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
                default: tab_init_if<PolIQ3_XXS>(tab0, 204, s_tab); moe_dn_run<PolIQ3_XXS, NT, WRPW_DN>(G, *Ly, s_tab, ntok, U, pr); break;
            }
            run_jobs<NT>(G, Ly, W_DN, ntok, pos0, 0, nwg, 0, bv, bi);   // shared-expert down, as in the real phase
            break;
        }
        case PB_GDN: {   // M7.14: the GDN step as in the window kernel (W_G2): one V head per workgroup, the state ring slots of pos0 (read) and pos0 + n (written), so repetitions are idempotent
            float* qs = reinterpret_cast<float*>(s_act);
            float* ks = qs + 128;
            if constexpr (NT >= M36_GDN_MINN) {
                for (int j = wg; j < kNV; j += nwg) gdn_head_win<NT>(G, *Ly, j, ntok, pos0, qs, s_red, nullptr);
            } else {
                for (int j = wg; j < kNV; j += nwg)
                    for (int n = 0; n < ntok; ++n) gdn_head(G, *Ly, j, n, pos0, qs, ks, s_red);
            }
            break;
        }
        default: break;
        }
        if (!gsync(S)) return;
        if (t == 0) {
            const unsigned long long tn = wall_clock64();
            if (wg == 0) pb.out[rep] = tn - tprev;
        }
        il = pb_layer<NT>(G, pmode, rep + 1, pb.hot);
        if (pmode >= PB_GU && pmode <= PB_DN + 1) {
            // expert ids of the next repetition: written by WG 0 after the timed barrier, one more barrier (outside the timed interval) before anybody reads them.
            // M7.14: in cache mode the ring position is mapped to a resident expert of the next repetition's layer (pb.rmap), so no read goes over PCIe
            if (wg == 0 && t < ntok * 8) {
                const int p = pb_id(t, ntok, pb.U, pb.hot ? 0 : (rep + 1) * pb.U);
                pb.ids_dev[t] = pb.rmap ? (int)pb.rmap[(size_t)il * 256 + p] : p;
            }
            if (!gsync(S)) return;
        }
        if (t == 0) tprev = wall_clock64();
    }
    if (M37_BAR != 0 && t == 0) gsync_exit(S);
    (void)lane;
}

extern "C" __global__ __launch_bounds__(256) void phase_bench_n1(const PGlobalW* __restrict__ G, PTokenW tk, PBench pb) { pb_kernel<1>(G, tk, pb); }
extern "C" __global__ __launch_bounds__(256) void phase_bench_n2(const PGlobalW* __restrict__ G, PTokenW tk, PBench pb) { pb_kernel<2>(G, tk, pb); }
extern "C" __global__ __launch_bounds__(256) void phase_bench_n3(const PGlobalW* __restrict__ G, PTokenW tk, PBench pb) { pb_kernel<3>(G, tk, pb); }
extern "C" __global__ __launch_bounds__(256) void phase_bench_n4(const PGlobalW* __restrict__ G, PTokenW tk, PBench pb) { pb_kernel<4>(G, tk, pb); }
