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
#if V4_HCF
#include "hc_fused.h"
#endif
#ifndef MAAVO_LANES
#define MAAVO_LANES 0   // 1: the missing experts of a layer are read by workgroups of their own (moe_lanes.h); windows of 2 or more tokens
#endif
#if MAAVO_LANES
#include "moe_lanes.h"
#endif
#ifndef M78_UNION
#define M78_UNION 3   // default 3; bit mask, 1: GQ, 2: DN: the combine-quantize (GQ) and down (DN) phases reuse the expert union of the gate/up phase kept in LDS instead of rebuilding it
#endif

#ifndef VP26_SHELL
#define VP26_SHELL 0
#endif
#if VP26_SHELL
// The per-pass tables of the multi-session and image variants (s_ms, s_img) are workgroup variables, so the phase functions read what window_kernel stored.
// a pointer to memory that nobody writes while passes run (address space 4: uniform reads become scalar loads). Through an integer: a direct cast folds away.
#define SHELL_CONST(T, p) ((const T*)(const T __attribute__((address_space(4)))*)(uintptr_t)(p))
// V6 thin shell: every phase class is a function of its own (own register allocation and schedule). window_kernel keeps only scalars across the calls. The
// arguments are uniform; they arrive in VGPRs (C calling convention) and are moved back to SGPRs, and the parameter tables are read as constant memory, so that the
// function's control flow and table loads stay scalar.
__device__ __forceinline__ int v6_rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
// Keep all three of static, noinline and not_tail_called: without not_tail_called LLVM marks the calls as tail calls and every call saves up to 112 callee-saved VGPRs to scratch
// (seen in the ISA; its time was not measured alone), without any warning. prof is null in here: the stamps inside a phase are absent in this build, the barrier timeline of window_kernel stays.
template <int NT, bool SPLITK, int CL>
static __device__ __attribute__((noinline, not_tail_called)) int window_phase_fn(unsigned glo, unsigned ghi, int d, int pos0, int want_logits, unsigned target) {
    const unsigned long long gp = ((unsigned long long)(unsigned)v6_rfl((int)ghi) << 32) | (unsigned)v6_rfl((int)glo);
    const PGlobalW* G = SHELL_CONST(PGlobalW, gp);
    d = v6_rfl(d);
    const int il = d & 255, kind = (d >> 8) & 255;
    int cur = (d >> 16) & 1, pend = (d >> 20) & 3, tab0 = -1;
    PTokenW tk{};
#if MAAVO_LANES
    tk.sched = (d >> 24) & 1;
#endif
    tk.pos0 = v6_rfl(pos0);
    tk.ntok = NT;
    tk.want_logits = v6_rfl(want_logits);
    Sync S;
    S.c = G->ctl;
    S.G = gridDim.x;
    S.target = (unsigned)v6_rfl((int)target);
    S.barriers = 0;
    const int nl = G->n_layer;
    const bool head = il == nl;
    const PLayer* Ly = SHELL_CONST(PLayer, &G->layers[head ? nl - 1 : il]);
    const int wg = blockIdx.x, nwg = gridDim.x, t = M76_T, w = t >> 5, lane = t & 31;
    const float kq_scale = 1.0f / sqrtf(256.0f);
    constexpr int ntok = NT;
    unsigned long long* const prof = nullptr;
#define PHASE_ABORT return -1
#define PHASE_ONLY(k) if constexpr (phase_class(k) != CL) __builtin_unreachable();
#define PHASE_HAS(k) (phase_class(k) == CL)
#define PHASE_JOBS run_jobs<NT, CL>
#include "decode_window_phase.inc"
    return (int)S.barriers | (cur << 16) | (pend << 20);   // the state of the residual stream after the phase and the grid barriers passed inside it
}
template <int NT, bool SPLITK>
__device__ __forceinline__ int window_phase_call(const PGlobalW* G, const PTokenW& tk, int il, int kind, int cur, int pend, unsigned target) {
    const unsigned long long gp = (unsigned long long)G;
#if MAAVO_LANES
    const int d = il | (kind << 8) | (cur << 16) | (pend << 20) | (tk.sched << 24);
#else
    const int d = il | (kind << 8) | (cur << 16) | (pend << 20);
#endif
    int r = 0;
    switch (phase_class(kind)) {
#define SHELL_CASE(c) case c: r = window_phase_fn<NT, SPLITK && (c) == 10, c>((unsigned)gp, (unsigned)(gp >> 32), d, tk.pos0, tk.want_logits, target); break;
        SHELL_CASE(0) SHELL_CASE(1) SHELL_CASE(2) SHELL_CASE(3) SHELL_CASE(4) SHELL_CASE(5) SHELL_CASE(6) SHELL_CASE(7) SHELL_CASE(8) SHELL_CASE(9) SHELL_CASE(10) SHELL_CASE(11) SHELL_CASE(12) SHELL_CASE(13) SHELL_CASE(14) SHELL_CASE(15)
        default: r = window_phase_fn<NT, false, 16>((unsigned)gp, (unsigned)(gp >> 32), d, tk.pos0, tk.want_logits, target); break;
#undef SHELL_CASE
    }
    return v6_rfl(r);
}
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
            if (V4_HCF && (kind == W_A1A || kind == W_A1F || kind == W_A1H)) continue;   // part of the A0 phase (hc_fused.h)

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
#if VP26_SHELL
            {
                const int r = window_phase_call<NT, SPLITK>(G, tk, il, kind, cur, pend, S.target);
                if (r < 0) return;
                const unsigned more = (unsigned)r & 0xFFFFu;   // grid barriers passed inside the phase (split-K attention)
                S.target += more * S.G;
                S.barriers += more;
                cur = (r >> 16) & 1;
                pend = (r >> 20) & 3;
            }
#else
#include "decode_window_phase.inc"
#endif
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
#if (!M113_IMG && !defined(V4_N1_ONLY)) || defined(M717_SPEC_ONLY)   // M11.3b: decode_window_img.co holds the N = 1 kernels only
extern "C" __global__ __launch_bounds__(256) void decode_window_n2(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<2, true>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_n3(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<3, true>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_n4(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<4, true>(G, tk IMG_ARG); }
#endif
// M7.6: variants without the split-K code (selected by the host when every token has fewer than M73_THR cells)
#ifndef M717_SPEC_ONLY
extern "C" __global__ __launch_bounds__(256) void decode_window_ns1(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<1, false>(G, tk IMG_ARG); }
#endif
#if (!M113_IMG && !defined(V4_N1_ONLY)) || defined(M717_SPEC_ONLY)
extern "C" __global__ __launch_bounds__(256) void decode_window_ns2(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<2, false>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ns3(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<3, false>(G, tk IMG_ARG); }
extern "C" __global__ __launch_bounds__(256) void decode_window_ns4(const PGlobalW* __restrict__ G, PTokenW tk IMG_PARAM) { window_kernel<4, false>(G, tk IMG_ARG); }
#endif
#endif
