// The decode kernels: a loop over phase functions. Every phase class is a function of its own, one per type of its matrix, with its own registers and its own schedule, and a grid barrier stands
// between two phases.
//
// The code of a phase is cold when its turn comes: since its last use a layer has read more weights than L2 and the Infinity Cache hold. From VRAM the instructions cost about 0.9 us per KB that
// runs, from L2 0.35 us (docs/reports/task_hotpath_report.md). So the engine tells the kernel where the functions are (g_code), and the workgroups that finish a phase first read the code of the
// next one, as data, while the others are still busy.
#pragma once
#if DRAFT
#include "decode_draft.h"
#else
#include "decode_input.h"
#include "decode_ple.h"
#include "decode_verify.h"
#endif
#include "decode_gdn.h"
#include "decode_head.h"
#include "decode_moe.h"
#include "decode_qsa.h"
#include "decode_stream.h"
#include "cache_policy.h"

// The phase functions of a code object: class and variant, the type of the phase's matrix or the kind of the experts. The engine reads the list from the symbol table, tells the kernel which variant
// the model needs (PGlobalW::variant, expert_kind), and refuses a model for which one is missing.
#if DRAFT
#define PHASES_OF_TYPE(X, T) X(P_EH, T) X(P_DOWN_A, T) X(P_UP_A, T) X(P_QSA_IN, T) X(P_GDN_OUT, T) X(P_ROUTE, T)
#define PHASES(X)                                                                                                                                                                     \
    PHASES_OF_TYPE(X, kQ5_K) PHASES_OF_TYPE(X, kQ4_K) PHASES_OF_TYPE(X, kQ8_0) X(P_INPUT, 0) X(P_QSA_PREP, 0) X(P_QSA_ATTN, 0) X(P_QSA_ATTN, 1)                                          \
    X(P_GATE_UP, kQ5K_Q5K) X(P_GATE_UP, kQ4K_Q4K) X(P_GATE_UP, kQ8_Q8) X(P_EXPERT_DOWN, kQ5K_Q5K) X(P_EXPERT_DOWN, kQ4K_Q4K) X(P_EXPERT_DOWN, kQ8_Q8)                  \
    X(P_HEAD, kQ6_K) X(P_HEAD, kQ5_K) X(P_HEAD, kQ8_0) X(P_SCREEN, 0) X(P_EXACT, kQ6_K) X(P_EXACT, kQ5_K) X(P_EXACT, kQ8_0) X(P_CAND, 0) X(P_DRAW, 0)
#else
#define PHASES_OF_KIND(X, K) X(P_GATE_UP, K) X(P_EXPERT_DOWN, K)
#define PHASES(X)                                                                                                                                                                     \
    X(P_INPUT, 0) X(P_PLE_ROWS, 0) X(P_PLE_KV, kBF16) X(P_PLE_KV, kQ8_0) X(P_PLE_ADD, 0) X(P_DOWN_A, kQ8_0) X(P_UP_A, kQ6_K) X(P_UP_A, kQ4_K) X(P_UP_A, kQ8_0)                                      \
    X(P_GDN_IN, kQ5_K) X(P_GDN_IN, kQ4_K) X(P_GDN_IN, kQ6_K) X(P_GDN_IN, kQ8_0) X(P_GDN_STEP, 0) X(P_GDN_OUT, kQ8_0) X(P_GDN_OUT, kQ6_K)                                              \
    X(P_QSA_IN, kQ8_0) X(P_QSA_IN, kQ6_K) X(P_QSA_PREP, 0) X(P_QSA_ATTN, 0) X(P_QSA_ATTN, 1) X(P_ROUTE, kQ8_0)                      \
    PHASES_OF_KIND(X, kIQ4XS_Q4K) PHASES_OF_KIND(X, kQ5K_Q5K) PHASES_OF_KIND(X, kIQ2XXS_IQ2XS) PHASES_OF_KIND(X, kIQ2XS_IQ2S) PHASES_OF_KIND(X, kIQ2S_IQ3XXS)                         \
    PHASES_OF_KIND(X, kIQ3XXS_IQ3S) PHASES_OF_KIND(X, kIQ3S_IQ4XS) X(P_HEAD, kQ6_K) X(P_HEAD, kQ5_K) X(P_HEAD, kQ8_0)                                                              \
    X(P_SCREEN, 0) X(P_EXACT, kQ6_K) X(P_EXACT, kQ5_K) X(P_EXACT, kQ8_0) X(P_CAND, 0) X(P_DRAW, 0)
#endif

// ---------------------------------------------------------------------------------------------
// Phase functions

// What a phase has to know beside the tables, in one word
struct Job {
    int il, phase;            // block (draft: step), phase
    int cur, pend;            // half of Hb with the residual streams; half layer whose output is not added yet: 1 mixer, 2 experts, 0 none
    bool sched, prof, logits;
    int top;                  // of the screened head
    __device__ __forceinline__ int pack(int wave) const {
        return il | (phase << 8) | (cur << 14) | (pend << 15) | ((int)sched << 17) | ((int)prof << 18) | ((int)logits << 19) | (wave << 20) | (top << 23);
    }
    __device__ __forceinline__ static Job of(int d) {
        return {d & 255, (d >> 8) & 63, (d >> 14) & 1, (d >> 15) & 3, ((d >> 17) & 1) != 0, ((d >> 18) & 1) != 0, ((d >> 19) & 1) != 0, (d >> 23) & 255};
    }
    static_assert(kScreenTop < 256);
};
constexpr int kEnded = 1 << 16;   // result of a phase function: the chain ends here

// What a phase leaves in the caches, by measurement (docs/reports/task_cache_policy_report.md). Weights and the recurrent state leave L2 first, except where the waves of a phase share lines. In a
// window pass they stay out of the Infinity Cache too, which belongs to the streamers. A draft chain keeps there what every step reads, about 50 MB; the experts and the full head would not fit.
template <int CL>
__device__ __forceinline__ void cache_policy() {
    if constexpr (DRAFT && (CL == P_EH || CL == P_QSA_IN || CL == P_GDN_OUT || CL == P_SCREEN)) {
        CACHE_POLICY("load slc");
    } else if constexpr (DRAFT && (CL == P_DOWN_A || CL == P_UP_A || CL == P_ROUTE || CL == P_EXACT)) {
    } else if constexpr (CL == P_PLE_KV || CL == P_GDN_IN || CL == P_GDN_OUT || CL == P_QSA_IN || CL == P_GATE_UP || CL == P_SCREEN) {
        CACHE_POLICY("load slc dlc");
    } else if constexpr (CL == P_GDN_STEP) {
        CACHE_POLICY("load slc dlc");
        CACHE_POLICY("store slc dlc");
    } else if constexpr (CL == P_DOWN_A || CL == P_UP_A || CL == P_QSA_ATTN || CL == P_ROUTE || CL == P_EXPERT_DOWN || CL == P_HEAD || CL == P_EXACT) {
        CACHE_POLICY("load dlc");
    }
}

// One phase, called with the grid barrier in front of it still standing. Returns the number of grid barriers inside the phase, or -1 when one gave up.
//
// The arguments are uniform. They arrive in VGPRs (calling convention) and go back to SGPRs, and the parameter tables are read as constant memory, so control flow and table loads stay scalar.
//
// Keep all three of static, noinline and not_tail_called: without the last one LLVM marks the calls as tail calls, and every call saves up to 112 VGPRs to scratch without any warning.
constexpr int NT = TOKENS;        // tokens of a pass
template <int CL, int V>
static __device__ __attribute__((noinline, not_tail_called)) int decode_phase(unsigned glo, unsigned ghi, int word, int pos0, unsigned tag, unsigned target) {
    cache_policy<CL>();
    const PGlobalW* G = CONST_MEM(PGlobalW, ((unsigned long long)(unsigned)uniform((int)ghi) << 32) | (unsigned)uniform((int)glo));
    word = uniform(word);
    pos0 = uniform(pos0);
    tag = (unsigned)uniform((int)tag);
    const Job job = Job::of(word);
    const int wave = (word >> 20) & 7, lane = __lane_id(), il = job.il, phase = job.phase;
    const Here me{worker_index(G), G->n_wg, wave, lane, wave * 32 + lane};
    const PLayer* Ly = CONST_MEM(PLayer, G->layers + (DRAFT || il == G->n_layer ? 0 : il));
    Gate gate{G->ctl, me, (unsigned)uniform((int)target), job.prof};
    int flags = 0;
    // phases that request weights in front of the barrier pass it themselves
    if constexpr (CL == P_DOWN_A) {
        phase_hc_down<NT, Policy<V>>(G, phase == P_DOWN_A ? Ly->hc_attn : phase == P_DOWN_F ? Ly->hc_ffn : G->head_hc, job.pend, job.cur, tag, me, gate);
    } else if constexpr (CL == P_UP_A) {
        phase_hc_up<NT, Policy<V>>(G, phase == P_UP_A ? Ly->hc_attn : phase == P_UP_F ? Ly->hc_ffn : G->head_hc, phase == P_UP_F, job.cur, me, gate);
    } else if constexpr (CL == P_GDN_OUT) {
        phase_mixer_out<NT, Policy<V>>(G, phase == P_GDN_OUT ? Ly->ssm_out : Ly->o, me, gate);
    } else if constexpr (CL == P_QSA_IN) {
#if DRAFT
        const bool choose = il >= full_steps();
#else
        constexpr bool choose = true;
#endif
        phase_qsa_in<NT, Policy<V>>(G, Ly, pos0, tag, choose, me, gate);
    } else if constexpr (CL == P_ROUTE) {
        phase_route<NT, Policy<V>>(G, Ly, me, gate);
    } else if constexpr (CL == P_GATE_UP) {
#if DRAFT
        int PK_AS* const log = s_tok.route_log;
        phase_gate_up<NT, Policy<gate_type(V)>>(G, Ly, 0, false, log ? log + il * 8 : nullptr, 0, me, gate);
#else
        phase_gate_up<NT, Policy<gate_type(V)>>(G, Ly, il, job.sched, G->route_log ? G->route_log + il * 8 : nullptr, kLogLayers * 8, me, gate);
#endif
    } else if constexpr (CL == P_EXPERT_DOWN) {
        phase_expert_down<NT, Policy<down_type(V)>, Policy<DRAFT ? down_type(V) : (int)kQ8_0>>(G, Ly, me, gate);
#if DRAFT
    } else if constexpr (CL == P_EH) {
        if (!phase_draft_in<Policy<V>>(G, il, job.cur, me, gate)) flags = kEnded;
    } else if constexpr (CL == P_HEAD) {
        phase_head<NT, Policy<V>>(G, (const uint8_t PK_AS*)G->output.w, draft_logits(G, il), me, gate);
    } else if constexpr (CL == P_SCREEN) {
        phase_screen<NT>(G, draft_logits(G, il), me, gate);
    } else if constexpr (CL == P_EXACT) {
        phase_exact<NT, Policy<V>>(G, draft_logits(G, il), job.top, me, gate);
#else
    } else if constexpr (CL == P_GDN_IN) {
        phase_gdn_in<NT, Policy<V>>(G, Ly, pos0, tag, me, gate);
    } else if constexpr (CL == P_GDN_STEP) {
        phase_gdn_step<NT>(G, Ly, pos0, tag, me, gate);
    } else if constexpr (CL == P_PLE_KV) {
        phase_ple_kv<NT, V>(G, Ly, me, gate);
    } else if constexpr (CL == P_SCREEN) {
        phase_screen<NT>(G, G->logits, me, gate);
    } else if constexpr (CL == P_HEAD || CL == P_EXACT) {
        if constexpr (CL == P_HEAD) phase_head<NT, Policy<V>>(G, s_tok.matrix ? s_tok.matrix : (const uint8_t PK_AS*)G->output.w, job.logits ? G->logits : nullptr, me, gate);
        else phase_exact<NT, Policy<V>>(G, G->logits, job.top, me, gate);
        if (uniform((int)(s_tok.verify.mail != nullptr))) return gate.ok ? gate.inner : -1;
        if (gate.next() && me.wg == 0 && wave < NT) {   // the best row of the grid
            const int row = grid_best(G, wave, me);
            if (lane == 0) G->out_token[wave] = row;
        }
#endif
    } else {
        gate.pass();
        if constexpr (CL == P_QSA_PREP) phase_qsa_prep<NT>(G, Ly, pos0, me);
        else if constexpr (CL == P_QSA_ATTN) phase_qsa_attn<NT, V != 0>(G, Ly, pos0, me, gate);
#if DRAFT
        else if constexpr (CL == P_INPUT) phase_draft_emb(G, il, job.cur, me);
        else if constexpr (CL == P_CAND) phase_draft_cand(G, il, me);
        else phase_draft_last(G, il, me);
#else
        else if constexpr (CL == P_INPUT) phase_input<NT>(G, me);
        else if constexpr (CL == P_PLE_ROWS) phase_ple_rows<NT>(G, Ly, me, gate);
        else if constexpr (CL == P_PLE_ADD) phase_ple_add<NT>(G, Ly, pos0, job.pend, job.cur, me);
        else if constexpr (CL == P_CAND) phase_cand<NT>(G, me);
        else phase_verify<NT>(G, me, gate);
#endif
    }
    return gate.ok ? gate.inner | flags : -1;
}
__device__ __forceinline__ int call_phase(const PGlobalW* G, int variant, int phase, int word, int pos0, unsigned tag, unsigned target) {
    const unsigned long long g = (unsigned long long)G;
    int r = 0;
    switch (phase_class(phase) * 16 + variant) {
#define PHASE_CASE(c, v) case (c) * 16 + (v): r = decode_phase<c, v>((unsigned)g, (unsigned)(g >> 32), word, pos0, tag, target); break;
        PHASES(PHASE_CASE)
#undef PHASE_CASE
        default: __builtin_unreachable();   // the engine has checked the list
    }
    return uniform(r);
}

// ---------------------------------------------------------------------------------------------
// The program

struct Step { int il, phase; };   // P_END: none
#if DRAFT
// The phases of a draft chain. il: the step
struct Order {
    int pos0;                     // position of step 0
    int full, heads, steps;       // full_steps(); steps from `heads` on have a head
    bool screen, cand, last;      // the screened head; the drafts are sampled; the last one is drawn in a phase of its own
    __device__ __forceinline__ Order(const PGlobalW* G, const Token& tk)
        : pos0(tk.pos0), full(full_steps(tk)), heads(tk.nd > 0 ? tk.ncatch - 1 : tk.ncatch), steps(tk.ncatch + max(tk.nd - 1, 0)),
          screen(tk.top > 0), cand(tk.ds.mail != nullptr), last(tk.nd > 0 && !tk.skip_out) {}
    __device__ __forceinline__ Step start(int i) const { return {i, i < steps ? (int)P_INPUT : (int)P_END}; }
    __device__ __forceinline__ int pos(Step p) const { return pos0 + p.il; }
    __device__ __forceinline__ Step after(Step p) const {
        const int i = p.il, k = p.phase + 1;
        const Step next = i + 1 < steps ? Step{i + 1, P_INPUT} : Step{i, last ? (int)P_DRAW : (int)P_END};   // behind a head
        switch (k) {
            case P_PLE_ROWS: return {i, P_DOWN_A};
            case P_GDN_IN: return {i, P_QSA_IN};
            case P_QSA_ATTN: return i < full ? start(i + 1) : Step{i, P_QSA_ATTN};
            case P_DOWN_H: return i >= heads ? Step{i, P_DOWN_H} : start(i + 1);
            case P_HEAD: return {i, screen ? P_SCREEN : P_HEAD};
            case P_SCREEN: case P_CAND: return cand ? Step{i, P_CAND} : next;   // behind the head
            case P_DRAW: return next;
            default: return {i, k};
        }
    }
};
#else
// The phases of a window pass. il: the block, n_layer for the head
struct Order {
    unsigned long long gdn, ple;  // bit il: block il is a GDN block, has the PLE phases
    int nl, pos0;
    int first;                    // block behind the inputs: nl for a pass that is only the head
    bool head, screen, verify;    // screen: the screened head
    __device__ __forceinline__ Order(const PGlobalW* G, const Token& tk)
        : gdn(G->gdn_layers), ple(G->ple_layers), nl(G->n_layer), pos0(tk.pos0), first(tk.behind ? G->n_layer : 0), head(tk.want_head != 0), screen(tk.top > 0), verify(tk.verify.mail != nullptr) {}
    __device__ __forceinline__ Step start(int) const { return {0, P_INPUT}; }
    __device__ __forceinline__ Step block(int il) const {
        if (il == nl) return {il, head ? (int)P_DOWN_H : (int)P_END};
        return {il, (ple >> il) & 1 ? P_PLE_ROWS : P_DOWN_A};
    }
    __device__ __forceinline__ int pos(Step) const { return pos0; }
    __device__ __forceinline__ Step after(Step p) const {
        const int il = p.il, k = p.phase + 1;
        switch (k) {
            case P_EH: return block(first);             // behind the inputs
            case P_GDN_IN: return {il, (gdn >> il) & 1 ? P_GDN_IN : P_QSA_IN};
            case P_QSA_IN: return {il, P_DOWN_F};       // P_GDN_OUT was the last phase of the mixer
            case P_DOWN_H: return block(il + 1);
            case P_HEAD: return {il, screen ? P_SCREEN : P_HEAD};
            case P_SCREEN: case P_CAND: return {il, verify ? (int)P_CAND : (int)P_END};   // behind the head
            default: return {il, k};
        }
    }
};
#endif

// ---------------------------------------------------------------------------------------------
// Code and tables of the next phase

__device__ PCode g_code[kSlots];       // the engine writes it when it loads the object
__shared__ PCode s_code[kSlots];       // in LDS: looking it up would cost a load from cold memory before the first touch
constexpr int kWarmers = 2;            // either of them would do: the second makes up for a late first

// Where this thread is. Computed anew wherever the kernel needs it: a vector register that lives across the call of a phase goes to scratch memory, and reading it back costs a trip to VRAM.
__device__ __forceinline__ Here here(int wg, int nwg, int wave) {
    int lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(lane));
    return {wg, nwg, wave, lane, wave * 32 + lane};
}
// Brings the function in a slot of the code table and the tables it reads into L2
__device__ __forceinline__ void warm(const PGlobalW* G, const PLayer PK_AS* layer, int slot, const Here& me) {
    constexpr int LAYER = (sizeof(PLayer) + 127) / 128 + 1, GLOBAL = (sizeof(PGlobalW) + 127) / 128 + 1;
    const int n = s_code[slot].lines;
    const char PK_AS* const code = (const char PK_AS*)&g_code + s_code[slot].at;
    unsigned x = 0;
    for (int i = me.t; i < n + LAYER + GLOBAL; i += 256) {
        const char PK_AS* p = i < n ? code + (size_t)i * 128 : i < n + LAYER ? (const char PK_AS*)layer + (size_t)min((i - n) * 128, (int)sizeof(PLayer) - 4)
                                                                             : (const char PK_AS*)G + (size_t)min((i - n - LAYER) * 128, (int)sizeof(PGlobalW) - 4);
        x ^= *(const unsigned PK_AS*)p;
    }
    asm volatile("" :: "v"(x));
}

// Stamps of a profiled launch: workgroup 0 marks the end of every phase, and every workgroup when it had done its part of phase i and when it saw the barrier behind it open
struct Stamps {
    unsigned long long PK_AS* p;   // null: off
    __device__ __forceinline__ void end(int i, int phase, int wg, unsigned long long when) const {
        if (i < kProfBar) p[2 * kProfPairs + ((size_t)i * kProfWg + wg) * 2 + 1] = when;
        if (wg == 0 && i + 2 < kProfPairs) { p[2 * (i + 1)] = when; p[2 * (i + 1) + 1] = (unsigned long long)phase; }
    }
    __device__ __forceinline__ void done(int i, int wg, unsigned long long when) const {
        if (i < kProfBar) p[2 * kProfPairs + ((size_t)i * kProfWg + wg) * 2] = when;
    }
};

// The part of a worker: all phases. Across the calls it holds scalars only (see here()). False: given up at a barrier
__device__ __forceinline__ bool work(const PGlobalW* G, const Token& tk, int wave) {
    const int wg = worker_index(G), nwg = G->n_wg;
    {
        const int t = threadIdx.x;
        if (t < kSlots) s_code[t] = g_code[t];
        if (t == 0) s_tok = tk;
        lds_sync();
    }
    const Order order(G, tk);
    const Stamps stamps{tk.prof ? G->prof : nullptr};
    if (stamps.p && wg == 0 && threadIdx.x == 0) { stamps.p[0] = wall_clock64(); stamps.p[1] = kProfStart; }

    Job job{0, 0, 0, 0, false, tk.prof != 0, false, 0};
#if !DRAFT
    job.sched = tk.sched != 0;
    job.logits = tk.want_logits != 0;
#endif
    job.top = tk.top;
    const auto slot_of = [&](Step p) {   // of the code table; the variant is at the same place of a table of its own
        int kind = 0;
        if (p.phase == P_GATE_UP || p.phase == P_EXPERT_DOWN) {
            const int il = DRAFT ? 0 : p.il;
#pragma unroll
            for (int b = 0; b < 4; ++b) kind |= (int)((G->expert_kind[b] >> il) & 1) << b;
        }
        return std::pair<int, int>{code_slot(p.phase, kind), p.phase == P_GATE_UP || p.phase == P_EXPERT_DOWN ? kind : G->variant[p.phase]};
    };
    unsigned target = 0;
    int i = 0, before = P_END;
    Step p = order.start(0);
    auto [slot, variant] = slot_of(p);
    for (;; ++i) {
        const Step next = order.after(p);
#if DRAFT
        if (p.phase == P_INPUT) {   // a catch-up step does not go on with the residual of the step before
            job.pend = 0;
            if (p.il < tk.ncatch) job.cur = 0;
        }
#endif
#if !DRAFT
        if (wg == 0 && here(wg, nwg, wave).t == 0) __hip_atomic_store((int*)&G->ctl->at, phase_code(p.il, p.phase), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
        job.il = p.il;
        job.phase = p.phase;
        const int cl = phase_class(p.phase);
        const int r = call_phase(G, variant, p.phase, job.pack(wave), order.pos(p), (tk.seq << 10) | (unsigned)i, target);
        if (r < 0) return false;
        target += (unsigned)((r & 0xFFFF) * nwg);
        if (cl == P_DOWN_A || p.phase == P_PLE_ADD) { job.cur ^= 1; job.pend = 0; }
        if (cl == P_GDN_OUT) job.pend = 1;
        if (p.phase == P_EXPERT_DOWN) job.pend = 2;
        const bool end = next.phase == P_END || (r & kEnded);
        if (stamps.p) {
            lds_sync();
            if (here(wg, nwg, wave).t == 0) {
                const unsigned long long now = wall_clock64();
                if (i > 0) stamps.end(i - 1, before, wg, s_opened);
                stamps.done(i, wg, now);
                if (end) stamps.end(i, p.phase, wg, now);
            }
        }
        if (end) break;
        const Here me = here(wg, nwg, wave);
        clear_counters(G, i, me);
        if (gdn_flows(NT) && p.phase == P_GDN_IN && !stamps.p) lds_sync();   // no barrier behind this phase (decode_gdn.h)
        else {
            arrive(G->ctl, me);
            target += (unsigned)nwg;
        }
        const auto [slot2, variant2] = slot_of(next);
        const int last = nwg - (p.phase == P_GATE_UP ? lanes_of(G, uniform(s_union) - uniform(s_resident)) : 0);   // lanes with missing experts are the last to finish
        if (wg >= last - kWarmers && wg < last) warm(G, G->layers + (DRAFT || next.il == G->n_layer ? 0 : next.il), slot2, me);
        before = p.phase;
        p = next;
        slot = slot2;
        variant = variant2;
    }
    group_barrier();
    if (wg == 0 && here(wg, nwg, wave).t == 0) {
        Ctl PK_AS* const c = G->ctl;
        c->barriers = target / (unsigned)nwg;
        __hip_atomic_store((int*)&c->at, kPassOver, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (stamps.p) { stamps.p[2 * (i + 2)] = wall_clock64(); stamps.p[2 * (i + 2) + 1] = kProfEnd; }
    }
    return true;
}

__device__ __forceinline__ void decode_kernel(const PGlobalW* G_, const Token& tk) {
    const PGlobalW* G = CONST_MEM(PGlobalW, G_);
    const int wave = uniform((int)threadIdx.x >> 5);
    if (is_watch(G)) {
        if (!keep_watch(G, wave)) return;
    } else
#if !DRAFT
    if (is_streamer(G)) {
        if (!read_ahead(G, tk, wave)) return;
    } else
#endif
    if (!work(G, tk, wave)) return;
    // the last workgroup to leave prepares the control block for the next launch
    group_barrier();
    Ctl PK_AS* const c = G->ctl;
    if (here(0, 0, wave).t == 0 && __hip_atomic_fetch_add((unsigned*)&c->gen, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (unsigned)G->grid - 1) {
        __hip_atomic_store((unsigned*)&c->count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store((int*)&c->at, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store((unsigned*)&c->gen, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}
