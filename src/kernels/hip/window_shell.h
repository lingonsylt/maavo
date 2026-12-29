// The window kernel as a loop over phase functions: every phase class is a function of its own, with its own registers and schedule, and a grid barrier separates two phases.
//
// The code of a phase is cold when its turn comes: since its last use a layer has read more weights than L2 and the Infinity Cache hold. From VRAM the instructions cost about 0.9 us per KB that
// runs, from L2 0.35 us (docs/reports/task_hotpath_report.md). So the host tells the kernel where the functions are (g_code), and the workgroups that finish a phase first read the code of the next
// one as data while the others are still busy.
#pragma once
#include "window_phases.h"
#include "moe_flow.h"

__device__ PCode g_code[kWMax][2][W_FIN];   // load_window in engine.cpp

// A pointer to memory that nobody writes while a pass runs (address space 4: uniform reads become scalar loads). Through an integer: a direct cast folds away.
#define SHELL_CONST(T, p) ((const T*)(const T __attribute__((address_space(4)))*)(uintptr_t)(p))

// Arguments of a phase function in one word: block, kind, state of the residual stream (cur, pend), expert schedule valid, profiling
__device__ __forceinline__ int pack_phase(int il, int kind, int cur, int pend, bool sched, bool prof) {
    return il | (kind << 8) | (cur << 16) | (pend << 20) | ((int)sched << 24) | ((int)prof << 25);
}

// One phase, called with the grid barrier in front of it still pending. Returns -1 when a barrier gave up, else the grid barriers passed inside the phase (bits 0..15) and the new cur, pend.
//
// The arguments are uniform. They arrive in VGPRs (calling convention) and go back to SGPRs, and the parameter tables are read as constant memory, so control flow and table loads stay scalar.
//
// Keep all three of static, noinline and not_tail_called: without the last one LLVM marks the calls as tail calls, and every call saves up to 112 VGPRs to scratch without any warning.
template <int NT, bool SPLITK, int CL>
static __device__ __attribute__((noinline, not_tail_called)) int window_phase_fn(unsigned glo, unsigned ghi, int d, int pos0, int want_logits, unsigned target) {
    const PGlobalW* G = SHELL_CONST(PGlobalW, ((unsigned long long)(unsigned)uniform((int)ghi) << 32) | (unsigned)uniform((int)glo));
    d = uniform(d);
    const int il = d & 255, kind = (d >> 8) & 255;
    int cur = (d >> 16) & 1, pend = (d >> 20) & 3, tab0 = -1;
    PTokenW tk{};
    tk.pos0 = pos0 = uniform(pos0);
    tk.ntok = NT;
    tk.want_logits = uniform(want_logits);
    tk.sched = (d >> 24) & 1;
    Sync S{G->ctl, (unsigned)uniform((int)target), gridDim.x, 0u};
    Gate gate{S, ((d >> 25) & 1) != 0, false, true};
    const auto result = [&] { return gate.ok ? (int)S.barriers | (cur << 16) | (pend << 20) : -1; };
    if constexpr (!phase_early(CL)) {
        gate.pass();
        if (!gate.ok) return -1;
    }
    const int nl = G->n_layer;
    const bool head = il == nl;
    const PLayer* Ly = SHELL_CONST(PLayer, &G->layers[head ? nl - 1 : il]);
#if V4_HCF
    if constexpr (CL == 4) {
        phase_g1<NT>(G, Ly, M103_MS ? il : pos0, [&] { gate.pass(); });   // several sessions: the conv state is found through the block index
        return result();
    }
#endif
    if constexpr (CL == 15) {
        phase_down<NT>(G, Ly, [&] { gate.pass(); }, [&] { return gsync(S); });
        pend = 2;
        return result();
    }
    const int wg = blockIdx.x, nwg = gridDim.x, t = M76_T, w = t >> 5, lane = t & 31;
    const float kq_scale = 1.0f / sqrtf(256.0f);
    constexpr int ntok = NT;
    unsigned long long* const prof = nullptr;   // the stamps inside the phases belong to the monolith
#define PHASE_ABORT return -1
#define PHASE_WAIT [&] { gate.pass(); }
#define PHASE_ONLY(k) if constexpr (phase_class(k) != CL) __builtin_unreachable();
#define PHASE_HAS(k) (phase_class(k) == CL)
#define PHASE_JOBS run_jobs<NT, CL>
#include "decode_window_phase.inc"
    gate.pass();
    if constexpr (CL == 16) {   // the last phase of a pass: the best row of the grid
        if (!gate.ok || !gsync(S)) return -1;
        head_argmax(G, NT);
    }
    return result();
}

template <int NT, bool SPLITK>
__device__ __forceinline__ int window_phase_call(const PGlobalW* G, const PTokenW& tk, int kind, int d, unsigned target) {
    const unsigned long long gp = (unsigned long long)G;
    int r = 0;
    switch (phase_class(kind)) {
#define SHELL_CASE(c) case c: r = window_phase_fn<NT, SPLITK && (c) == 10, c>((unsigned)gp, (unsigned)(gp >> 32), d, tk.pos0, tk.want_logits, target); break;
        SHELL_CASE(0) SHELL_CASE(1) SHELL_CASE(3) SHELL_CASE(4) SHELL_CASE(5) SHELL_CASE(6) SHELL_CASE(7) SHELL_CASE(8) SHELL_CASE(9) SHELL_CASE(10) SHELL_CASE(11) SHELL_CASE(12) SHELL_CASE(13)
        SHELL_CASE(14) SHELL_CASE(15)
#if !V4_HCF
        SHELL_CASE(2)
#endif
        default: r = window_phase_fn<NT, false, 16>((unsigned)gp, (unsigned)(gp >> 32), d, tk.pos0, tk.want_logits, target); break;
#undef SHELL_CASE
    }
    return uniform(r);
}

struct Step { int il, kind; };   // a phase of the pass; kind < 0: none

// The phases of a pass in their order
struct Order {
    unsigned long long gdn, ple;   // bit il: block il has the GDN phases / the PLE phases
    int nl;
    bool want_head, topk;          // topk: a token of the window has more pooled blocks than the attention takes
    __device__ __forceinline__ Step start(int il) const {
        if (il == nl) return {il, want_head ? (int)W_A0H : -1};
        return {il, (ple >> il) & 1 ? W_PLE0 : W_A0A};
    }
    __device__ __forceinline__ Step after(Step p) const {
        const int k = p.kind + 1;
        switch (k) {
#if V4_HCF
            case W_A1A: case W_A1F: case W_A1H: return {p.il, k + 1};   // the A0 phase includes them (hc_fused.h)
#endif
            case W_G1: return {p.il, (gdn >> p.il) & 1 ? W_G1 : W_Q1};
            case W_Q1: return {p.il, W_A0F};                            // W_G3 was the last GDN phase
            case W_Q3: return {p.il, topk ? W_Q3 : W_Q5};
            case W_A0H: return start(p.il + 1);
            case W_FIN: return {p.il, -1};
            default: return {p.il, k};
        }
    }
};

// The code of every phase kind. In LDS: looking it up in g_code would cost a load from cold memory before the first touch.
__shared__ const char PK_AS* s_code[W_FIN];
__shared__ int s_lines[W_FIN];
template <int NT, bool SPLITK>
__device__ __forceinline__ void load_code_table() {
    const int kind = M76_T;
    if (kind >= W_FIN) return;
    const PCode c = g_code[NT - 1][SPLITK][kind];
    s_code[kind] = (const char PK_AS*)&g_code + c.at;
    s_lines[kind] = c.lines;
}
// Brings the code of a phase into L2
__device__ __forceinline__ void warm(int kind) {
    const char PK_AS* code = s_code[kind];
    const int n = s_lines[kind];
    int t = M76_T;
    asm volatile("" : "+v"(t));   // or the products with t are computed once, in front of the loop over the phases
    unsigned x = 0;
    for (int i = t; i < n; i += 256) x ^= *(const unsigned PK_AS*)(code + (size_t)i * 128);
    asm volatile("" :: "v"(x));
}
constexpr int kWarmers = 2;   // either of them would do: the second makes up for a late first

// Stamps of a pass with PTokenW::prof: workgroup 0 marks the end of every phase, and every workgroup when it had done its part of phase i and when it saw the barrier behind it open
struct Stamps {
    unsigned long long* p;   // null: off
    __device__ __forceinline__ void end(int i, int kind, unsigned long long when) const {
        const int wg = blockIdx.x;
        if (i < kProfBar) p[2 * kProfPairs + ((size_t)i * kProfWg + wg) * 2 + 1] = when;
        if (wg == 0 && i + 2 < kProfPairs) { p[2 * (i + 1)] = when; p[2 * (i + 1) + 1] = kind; }
    }
    __device__ __forceinline__ void done(int i, unsigned long long when) const {
        if (i < kProfBar) p[2 * kProfPairs + ((size_t)i * kProfWg + (int)blockIdx.x) * 2] = when;
    }
};

#if M103_MS
template <int NT, bool SPLITK>
__device__ __forceinline__ void window_kernel(const PGlobalW* G_, PTokenW tk, const PTokMs& ms) {
#else
template <int NT, bool SPLITK>
__device__ __forceinline__ void window_kernel(const PGlobalW* G_, PTokenW tk IMG_PARAM) {
#endif
    // Across the calls this function may hold scalars only: a vector register that lives longer goes to scratch memory, and reading it back costs a trip to VRAM in front of a barrier.
    // Hence the constant address space for G, and M76_T where the thread index is needed.
    const PGlobalW* G = SHELL_CONST(PGlobalW, G_);
    const int wg = blockIdx.x, nwg = gridDim.x;
    if (M76_T == 0) {   // the tables of the pass
#if M103_MS
        s_ms = ms;
#elif M113_IMG
        s_img = img;
#endif
    }
    load_code_table<NT, SPLITK>();
    __syncthreads();
    Sync S{G->ctl, 0u, (unsigned)nwg, 0u};
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const Order order{G->gdn_layers, G->ple_layers, G->n_layer, tk.want_head != 0, ((tk.pos0 + NT) >> 2) > G->idx_top_blocks};
    const Stamps stamps{tk.prof ? G->prof : nullptr};
    if (stamps.p && wg == 0 && M76_T == 0) { stamps.p[0] = wall_clock64(); stamps.p[1] = 0xFFFF; }

    int cur = 0, pend = 0, i = 0, before = -1;
    for (Step p = order.start(0);; ++i) {
        const Step next = order.after(p);
        const int r = window_phase_call<NT, SPLITK>(G, tk, p.kind, pack_phase(p.il, p.kind, cur, pend, tk.sched != 0, tk.prof != 0), S.target);
        if (r < 0) return;
        const unsigned inner = (unsigned)r & 0xFFFFu;
        S.target += inner * S.G;
        S.barriers += inner;
        cur = (r >> 16) & 1;
        pend = (r >> 20) & 3;
        if (stamps.p) {
            __syncthreads();
            if (M76_T == 0) {
                const unsigned long long now = wall_clock64();
                if (i > 0) stamps.end(i - 1, before, s_rel);
                stamps.done(i, now);
                if (next.kind < 0) stamps.end(i, p.kind, now);
            }
        }
        if (next.kind < 0) break;
        gsync_arrive(S);
        int last = nwg;
        if (p.kind == W_GU) last -= n_lanes(s_U - s_R);   // lanes with missing experts are the last to finish
        if (wg >= last - kWarmers && wg < last) warm(next.kind);
        before = p.kind;
        p = next;
    }
    if (M76_T == 0) gsync_exit(S);
    if (wg == 0 && M76_T == 0) {
        G->ctl->barriers = S.barriers;
        if (stamps.p) { stamps.p[2 * (i + 2)] = wall_clock64(); stamps.p[2 * (i + 2) + 1] = 0xFFFE; }
    }
}
