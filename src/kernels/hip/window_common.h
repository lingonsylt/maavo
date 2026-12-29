// Shared device code of the window kernel (M3.4..M3.7) and the MTP draft kernel (M5.2): grid barrier, GEMV job machinery, hyper-connection
// phases, GDN / QSA / PLE / MoE building blocks. Moved verbatim out of decode_window.hip in M5.2 (no functional change); both .hip files include it.
#pragma once
#include <type_traits>
#include "gemv_v2.h"
#include "gemv_wmma.h"
#include "iq_lds_init.h"
#include "kv_guard.h"
#include "pk_quant.h"
#include "window_params.h"

using namespace maavo_dev;
using namespace maavo_pk;

typedef _Float16 f16;

#ifndef WRPW_G1
#define WRPW_G1 2
#endif
#ifndef WRPW_G3
#define WRPW_G3 1
#endif
#ifndef WRPW_Q1
#define WRPW_Q1 1
#endif
#ifndef WRPW_HEAD
#define WRPW_HEAD 2
#endif
#ifndef WRPW_GU
#define WRPW_GU 1
#endif
#ifndef WRPW_DN
#define WRPW_DN 4
#endif
// M3.5: MAAVO_V2 = 1 uses gemv_wg2 (weights dequantized once per block and reused for all tokens/terms, gemv_v2.h), 0 the M3.4 loop
#ifndef MAAVO_V2
#define MAAVO_V2 2   // 2: pipelined tile loop (gemv_pipe) where implemented, 1: gemv_wg2, 0: M3.4 loop
#endif
#ifndef MAAVO_PIPE_DENSE_MAXN
#define MAAVO_PIPE_DENSE_MAXN 0   // the pipelined loop is used for the dense GEMV jobs of instantiations with NT <= this (others: gemv_wg2 loop, x still staged)
#endif
#ifndef MAAVO_PIPE_GU_MAXN
#define MAAVO_PIPE_GU_MAXN 2      // same for the MoE gate/up phase
#endif
#ifndef M37_GU_DEP
#define M37_GU_DEP 2   // depth of the weight ring of the MoE gate/up phase (units in the register ring; DEP - 1 in flight)
#endif
#ifndef M36_HEAD_CHUNK
#define M36_HEAD_CHUNK 0          // output-head tiles per dynamic grab (0 = static round-robin assignment)
#endif
#ifndef M36_STAMP_A2
#define M36_STAMP_A2 0            // diagnostic: in-kernel stamps of the hc up phase (words 0..3) instead of the GDN step stamps
#endif
#ifndef M36_PREFETCH
#define M36_PREFETCH 0            // bit mask of the idle-workgroup weight prefetches: 1 hc down (in A0), 2 hc up (in A1), 4 ssm_out (in GDN step), 8 attention o (in attention), 16 shared expert (in router)
#endif
#ifndef M36_F32_UNR
#define M36_F32_UNR 4             // unroll factor of the F32 / BF16 row loops (independent loads of the iterations are issued ahead)
#endif
#ifndef M36_BF16_UNR
#define M36_BF16_UNR 2
#endif
#ifndef M36_PIPE_Q8_MAXN
#define M36_PIPE_Q8_MAXN 0        // the dense Q8_0 jobs (hc down, shared experts) of instantiations with NT <= this use the pipelined tile loop
#endif
#ifndef M36_Q8_CH
#define M36_Q8_CH 4               // block iterations per prefetch chunk of the pipelined Q8_0 loop
#endif
#ifndef MAAVO_XLDS
#define MAAVO_XLDS 1   // stage the quantized activations of a GEMV job / the MoE gate-up phase in LDS
#endif
#ifndef M36_GDN_CH
#define M36_GDN_CH 4   // float4 iterations between scheduler barriers in gdn_head_win (power of 2)
#endif
#ifndef M36_GDN_NOSTORE
#define M36_GDN_NOSTORE 0   // experiment only (breaks rollback): store only the last token's state
#endif
#ifndef M36_GDN_MINN
#define M36_GDN_MINN 2   // instantiations with NT >= this use the register-resident GDN step (gdn_head_win); smaller ones the M3.4/M3.5 gdn_head per token
#endif
#ifndef M36_MASK_MINN
#define M36_MASK_MINN 3  // instantiations with NT >= this compute only the (expert, token) pairs that are routed (token masks of the expert union)
#endif
// M3.8 balanced row partition (bit mask): 1 = hc down (A1: 260 rows spread as 5 rows per workgroup instead of 8 rows in 33 workgroups), 2 = router (F32, 256 rows, same)
#ifndef M38_BAL
#define M38_BAL 0
#endif
// M3.9 WMMA int8 tiles (gemv_wmma.h), bit-identical to the dot4 tiles. M39_WMMA is a bit mask of the tile classes that use them (default 0 = off):
// 1 = MoE gate/up, 2 = dense GEMV jobs (qkvz, ssm_out, QSA q/k/v/o, head), 4 = MoE down. M39_MINN_<class> = smallest instantiation NT that uses them.
#ifndef M39_WMMA
#define M39_WMMA 0
#endif
#ifndef M39_MINN_GU
#define M39_MINN_GU 1
#endif
#ifndef M39_MINN_DENSE
#define M39_MINN_DENSE 1
#endif
#ifndef M39_MINN_DN
#define M39_MINN_DN 1
#endif
#define AGENT __HIP_MEMORY_SCOPE_AGENT
#define SYSTEM __HIP_MEMORY_SCOPE_SYSTEM

// WGEMV(T, N, RPW, NMAT, (args)): the GEMV loop of one tile (args as gemv_wg without the template KS)
#if MAAVO_V2 >= 1
#define WGEMV_ARGS_DROP_TERMS(wb, rb, xq, xm, cols, ntok, rows, ll, terms, ...) wb, rb, xq, xm, cols, ntok, rows, ll, __VA_ARGS__
#define WGEMV(T, N, RPW, NMAT, args) gemv_wg2<T, N, RPW, NMAT>(WGEMV_ARGS_DROP_TERMS args)
#else
#define WGEMV(T, N, RPW, NMAT, args) gemv_wg<T, N, RPW, 1, NMAT>args
#endif

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// block sum over the 256 threads, fixed order (identical to ops.hip block_sum); result on all threads.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
    const int w = (M76_T >> 5), l = M76_T & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < 8; ++i) r += sh[i];
    return r;
}

// ---------------------------------------------------------------------------------------------
// Grid barrier: arrival counter + generation flag (validated in M0.2 / M3.2).
struct Sync {
    Ctl* c;
    unsigned target, G, barriers;
};
__shared__ int s_ok;

#ifndef M37_BAR
#define M37_BAR 1   // 0: M3.2..M3.6 barrier (compiler fences: waits for all outstanding loads), 1: M3.7 barrier that leaves vector loads in flight
#endif
#ifndef M37_BAR_TIMEOUT
#define M37_BAR_TIMEOUT 3000000000ull   // wall_clock64 ticks (100 MHz): 30 s. Was 3 s; under host memory pressure the driver can suspend the queues for seconds (suspected cause of the run5_bad and M7.10 aborts), so 3 s turned such a pause into an abort
#endif

__device__ __forceinline__ bool gsync_old(Sync& S) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    ++S.target;
    ++S.barriers;
    if (M76_T == 0) {
        int ok = 1;
        const unsigned old = __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT);
        if (old == S.G - 1) {
            __hip_atomic_store(&S.c->count, 0u, __ATOMIC_RELAXED, AGENT);
            __hip_atomic_store(&S.c->gen, S.target, __ATOMIC_RELEASE, AGENT);
        } else {
            unsigned spins = 0;
            const unsigned long long t0 = wall_clock64();
            while ((int)(__hip_atomic_load(&S.c->gen, __ATOMIC_RELAXED, AGENT) - S.target) < 0) {
                if (((++spins) & 255u) == 0) {
                    if (__hip_atomic_load(&S.c->abort, __ATOMIC_RELAXED, AGENT) || wall_clock64() - t0 > M37_BAR_TIMEOUT) {
                        __hip_atomic_store(&S.c->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                        ok = 0;
                        break;
                    }
                }
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return s_ok != 0;
}

// ---- M3.7: grid barrier that does not drain vector loads --------------------------------------------------------------
// The compiler's release / acquire fences (and __syncthreads) wait for vmcnt(0), i.e. for every outstanding vector load, so a weight load
// issued before the barrier is waited for before the workgroup can arrive. RDNA3 counts loads (vmcnt) and stores (vscnt) separately, so:
//   release: lgkmcnt(0) (own LDS traffic) + vscnt(0) (own global stores are complete at L2); NO vmcnt wait
//   arrive : one lane of wave 0 does a no-return atomic add on a monotonic counter (a returning atomic would be waited for through vmcnt,
//            which also covers all older loads, since loads return in order)
//   wait   : wave 0 polls the counter with scalar loads (s_load glc dlc: bypass the scalar cache, counted in lgkmcnt, not vmcnt; measured in bench/spikes/m3.7/spin_test.hip: glc alone
//            keeps returning a stale value, glc + dlc sees the other workgroup's atomic)
//   acquire: after the workgroup barrier every wave invalidates L0 and GL1 (activations written by other workgroups may be stale there);
//            loads still in flight are not waited for. Loads issued before the barrier must therefore read immutable data only (weights).
// The counter is monotonic during a launch (target = G * barriers passed) and reset by the last workgroup to leave (Ctl::gen is used as the exit
// counter); the host zeroes the control block at allocation and after an abort.
__device__ __forceinline__ unsigned sload_glc(const void* p) {
    // the address is uniform; readfirstlane states that, so the "s" operand is satisfied also when the compiler holds the pointer in VGPRs
    const unsigned long long a = reinterpret_cast<unsigned long long>(p);
    const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a), hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
    const unsigned long long au = ((unsigned long long)hi << 32) | lo;
    unsigned v;
    asm volatile("s_load_b32 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(au) : "memory");
    return v;
}
__device__ __forceinline__ void wait_lds_stores() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); }
// the s_barrier intrinsic carries no memory semantics (compilers may move memory operations across it): use an asm statement with a memory clobber
__device__ __forceinline__ void wg_barrier() { asm volatile("s_barrier" ::: "memory"); }
__device__ __forceinline__ void inv_l0_l1() { asm volatile("buffer_gl0_inv\n\tbuffer_gl1_inv" ::: "memory"); }

__device__ __forceinline__ bool gsync_new(Sync& S) {
    wait_lds_stores();
    wg_barrier();
    ++S.barriers;
    S.target += S.G;   // monotonic arrival count that releases this barrier
    if (__builtin_amdgcn_readfirstlane(M76_T >> 5) == 0) {   // wave 0 (wave-uniform branch, stated explicitly: the scalar loads below need uniform operands)
        if ((M76_T & 31) == 0) __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT);
        int ok = 1;
        if (sload_glc(&S.c->count) < S.target) {
            unsigned spins = 0;
            const unsigned long long t0 = wall_clock64();
            while (sload_glc(&S.c->count) < S.target) {
                if (((++spins) & 63u) == 0) {
                    if (sload_glc(&S.c->abort) || wall_clock64() - t0 > M37_BAR_TIMEOUT) {
                        if ((M76_T & 31) == 0) __hip_atomic_store(&S.c->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                        ok = 0;
                        break;
                    }
                }
            }
        }
        if ((M76_T & 31) == 0) s_ok = ok;
    }
    wait_lds_stores();
    wg_barrier();
    inv_l0_l1();
    return s_ok != 0;
}
// The two halves of gsync_new, for the shell build: a phase requests its first weights (immutable, at addresses known beforehand) between its predecessor's arrival and the wait, so that they
// are on their way while the slower workgroups finish.
__shared__ unsigned long long s_rel;   // --prof: when the workgroup saw the barrier released
__device__ __forceinline__ void gsync_arrive(Sync& S) {
    wait_lds_stores();
    wg_barrier();
    ++S.barriers;
    S.target += S.G;
    if (M76_T == 0) __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT);
}
__device__ __forceinline__ bool gsync_wait(const Sync& S, bool prof) {
    if (__builtin_amdgcn_readfirstlane(M76_T >> 5) == 0) {
        int ok = 1;
        if (sload_glc(&S.c->count) < S.target) {
            unsigned spins = 0;
            const unsigned long long t0 = wall_clock64();
            while (sload_glc(&S.c->count) < S.target) {
                if (((++spins) & 63u) == 0) {
                    if (sload_glc(&S.c->abort) || wall_clock64() - t0 > M37_BAR_TIMEOUT) {
                        if ((M76_T & 31) == 0) __hip_atomic_store(&S.c->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                        ok = 0;
                        break;
                    }
                }
            }
        }
        if ((M76_T & 31) == 0) s_ok = ok;
        if (prof) { const unsigned long long now = wall_clock64(); if ((M76_T & 31) == 0) s_rel = now; }
    }
    wait_lds_stores();
    wg_barrier();
    inv_l0_l1();
    return s_ok != 0;
}
struct NoWait { __device__ __forceinline__ void operator()() const {} };   // the phase starts behind its barrier (the monolithic builds)
// The grid barrier in front of a phase; pass() may be called at several places, the first call waits
struct Gate {
    const Sync& S;
    bool prof, passed, ok;
    __device__ __forceinline__ void pass() {
        if (passed) return;
        passed = true;
        ok = gsync_wait(S, prof);
    }
};
// last workgroup to leave resets the counters (nobody polls any more); called once at the end of a launch by thread 0 of every workgroup
__device__ __forceinline__ void gsync_exit(Sync& S) {
    const unsigned old = __hip_atomic_fetch_add(&S.c->gen, 1u, __ATOMIC_RELAXED, AGENT);
    if (old == S.G - 1) {
        __hip_atomic_store(&S.c->count, 0u, __ATOMIC_RELAXED, AGENT);
        __hip_atomic_store(&S.c->gen, 0u, __ATOMIC_RELAXED, AGENT);
    }
}
__device__ __forceinline__ bool gsync(Sync& S) {
    if constexpr (M37_BAR == 0) return gsync_old(S);
    else return gsync_new(S);
}

// ---------------------------------------------------------------------------------------------
// Static LDS
__shared__ __attribute__((aligned(16))) char s_tab[8192];        // IQ lookup table of the current gate/up or down policy (largest: IQ2_S)
__shared__ float s_red[64];
__shared__ float s_pv[256];
__shared__ int s_ids[8];
__shared__ float s_wr[8], s_wts[8];
__shared__ int s_uid[kMaxU], s_umap[kMaxU], s_U;
__shared__ PExpert s_eptr[kMaxU];   // expert weight pointers of the union (filled by build_union)
__shared__ unsigned s_umask[kMaxU]; // M3.6: bit n set when token n of the window routes to union expert u
// activation staging buffer (M3.5): the quantized activations of a phase, copied once into LDS (layout of the global arrays: q [nvt][cols], then XMeta [nvt][cols/32])
// aliased with the phase scratch s_act (A2 lo vector, GDN q/k, QSA scores, DN partial sums): no phase uses both (phases are separated by grid barriers,
// stage_x starts with __syncthreads)
constexpr int kXStage = 20480;   // total LDS per workgroup must stay below about 32 KB (two workgroups per WGP, cooperative launch)
__shared__ __attribute__((aligned(16))) char s_x[kXStage];
#define s_act s_x
__shared__ float s_cv[kWMax * 8];
__shared__ int s_ci[kWMax * 8];

// ---------------------------------------------------------------------------------------------
// M10.3 multi-session window (decode_window_ms.hip defines M103_MS = 1; every other code object compiles the code below #else, unchanged). The token table of
// the pass (PTokMs, window_params.h) is copied into LDS at the start of the kernel; position, session state and KV rows of token n come from it.
#ifndef M103_MS
#define M103_MS 0
#endif
// M11.3b sequence with images (decode_window_img.hip, decode_window_spec_img.hip, decode_mtp_img.hip define M113_IMG = 1; every other code object compiles ROPE_POS(rank) as the rank,
// unchanged). The rotary position of thread t's pair: a constant below the rank, except for the pooled key of the block in which the last image ends (PImagePos, window_params.h).
#ifndef M113_IMG
#define M113_IMG 0
#endif
#if M113_IMG
__shared__ PImagePos s_img;
__device__ __forceinline__ int img_rope_pos(int rank) { return rank == s_img.rank ? s_img.pos[M76_T % 3] : rank - s_img.shift; }
#define ROPE_POS(rank) img_rope_pos(rank)
#define IMG_PARAM , PImagePos img
#define IMG_ARG , img
#else
#define ROPE_POS(rank) (rank)
#define IMG_PARAM
#define IMG_ARG
#endif
#if M103_MS
__shared__ PTokMs s_ms;
#ifndef MS_IL
#define MS_IL(G, Ly) ((int)(&(Ly) - (const PLayer*)(G)->layers))   // block index of a layer of the window pass (the MTP variant defines its own)
#endif
__device__ __forceinline__ const PSessDesc* ms_desc(int n) { return (const PSessDesc*)(s_ms.sess + s_ms.sid[n]); }
__device__ __forceinline__ const PSessLayer* ms_lay(const PGlobalW* G, const PLayer& Ly, int n) { return (const PSessLayer*)(ms_desc(n)->L + MS_IL(G, Ly)); }
__device__ __forceinline__ int ms_pos(int n) { return s_ms.pos[n]; }
// first window token of the run of token n (the tokens of a session are contiguous, at consecutive positions)
__device__ __forceinline__ bool ms_first(int n) { return n == 0 || s_ms.sid[n] != s_ms.sid[n - 1]; }
__device__ __forceinline__ int ms_runb(int n) { int b = n; while (b > 0 && s_ms.sid[b - 1] == s_ms.sid[n]) --b; return b; }
__device__ __forceinline__ int ms_vr(const PSessKv& v, int p) { return v.pt ? v.pt[p >> 10] * v.mK + (p & 1023) : p; }
__device__ __forceinline__ int ms_vi(const PSessKv& v, int p) { return v.pt ? v.pt[p >> 10] * v.mI + (p & 1023) : p; }
__device__ __forceinline__ int ms_vb(const PSessKv& v, int b) { return v.pt ? v.pt[b >> 8] * v.mP + (b & 255) : b; }
// the device KV guard compares positions with the primary's limit; the host checks the range of every session of a pass instead (Engine::eval_ms)
#undef KVG
#define KVG(kind, v) ((void)0)
#endif

#ifndef M78_A0SPLIT
#define M78_A0SPLIT 1   // 1 (default): the A0 phase of the window kernel quantizes in parts over several workgroups per (token, stream) (a0_unit_split: 4 parts for N <= 3, 2 parts for N = 4); 0: one workgroup per unit (a0_unit)
#endif
#ifndef M78_STAMP
#define M78_STAMP 0   // M7.8 diagnostic: per (barrier, workgroup) in-phase stamps, 0 = after the phase-specific code (MoE: end of the phase), 1 = job plan done (before the job), 2 = activations staged (end of stage_x), 3 = MoE union built; a0 / a2 phases use 1..3 inside
#endif
#if M78_STAMP
__shared__ unsigned long long* s_p78;
__shared__ unsigned s_b78;
#define ST78(i) do { if (s_p78 && M76_T == 0) s_p78[((size_t)s_b78 * kProfWg + blockIdx.x) * 4 + (i)] = wall_clock64(); } while (0)
#else
#define ST78(i) do { } while (0)
#endif

// ---------------------------------------------------------------------------------------------
// M3.7: weight touch ("flood") prefetch. A gemv tile loop keeps one unit of weights in flight per wave (a register ring deeper than that spills in this
// 256-VGPR kernel), so a phase streams about one unit per memory latency. The workgroup knows its whole tile list, so before the loop (or a few tiles ahead
// of it) every thread issues plain dword loads to one 128-byte line each of the weights the list will read; the loads fill L2 (their results are
// never used, they only occupy NP registers until the end of the phase) and the gemv loop then finds its weights in cache. Weights are immutable, so no
// acquire is involved. The numerics are untouched.
#ifndef M37_FLOOD
#define M37_FLOOD 0   // bit mask: 1 = MoE gate/up, 2 = MoE down, 4 = dense jobs (tiles ahead, M37_DENSE_AHEAD)
#endif
#ifndef M37_DENSE_AHEAD
#define M37_DENSE_AHEAD 2
#endif
// touch load: a plain load from the global address space (a volatile or generic-pointer load compiles to flat_load ... glc dlc, which is counted in lgkmcnt as
// well, and the grid barrier waits for lgkmcnt(0)); the result is only consumed by pf_sink
__device__ __forceinline__ unsigned ld_touch(uintptr_t a) { return *reinterpret_cast<const unsigned PK_AS*>(a & ~(uintptr_t)3); }
template <int NP, class PtrFn>
__device__ __forceinline__ void pf_flood(unsigned (&v)[NP], int nseg, int seg_lines, PtrFn ptr) {
    const int total = nseg * seg_lines;
#pragma unroll
    for (int k = 0; k < NP; ++k) {
        int f = (int)M76_T + k * 256;
        f = f < total ? f : total - 1;
        if (total <= 0) f = 0;
        const int sg = f / seg_lines, i = f - sg * seg_lines;
        v[k] = ld_touch(reinterpret_cast<uintptr_t>(ptr(total > 0 ? sg : 0)) + (uintptr_t)i * 128);
    }
}
template <int NP>
__device__ __forceinline__ void pf_sink(const unsigned (&v)[NP]) {
#pragma unroll
    for (int k = 0; k < NP; ++k) asm volatile("" : : "v"(v[k]));
}

// ---------------------------------------------------------------------------------------------
// Dense GEMV jobs. Activations: two-term int8, term t of token n is virtual token 2n+t (xq[(2n+t)*cols], xm[(2n+t)*cols/32]).
struct JobW {
    const PLin* L;
    const int8_t* xq;
    const XMeta* xm;
    const float* xf;      // F32 / BF16 weights: float activations, token n at xf + n * xfs
    int xfs;
    float* y;
    int ys, mode;         // y[n * ys + row]; mode 0 plain, 1 gdn conv, 2 head (logits + running max)
    const float* cw;      // conv weights
    float* cs;            // conv state, slot 0 base
    float* u;             // conv output [n][8192]
    float* logits;        // head: [n][n_vocab] or null
    int vocab;
    unsigned* dyn;        // head: dynamic tile counter (Ctl::head_next), null = static tile assignment
    int trows;            // M3.8: > 0: rows per tile of a balanced job (waves >= trows are idle in the tile; only for jobs of one row per wave), 0 = the default tile
};
__device__ __forceinline__ JobW mkjob(const PLin* L, const int8_t* xq, const XMeta* xm, const float* xf, int xfs, float* y, int ys) {
    JobW j{};
    j.L = L; j.xq = xq; j.xm = xm; j.xf = xf; j.xfs = xfs; j.y = y; j.ys = ys;
    return j;
}

template <class P>
__device__ __forceinline__ int lrow_of(int cols) {
    const int lanes = (cols / P::BE) * P::LPB;
    return lanes >= 32 ? 5 : lanes >= 16 ? 4 : lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}
template <class P>
__device__ __forceinline__ int rpt_of(int cols, int rpw) { return 8 * (32 >> lrow_of<P>(cols)) * rpw; }
__device__ __forceinline__ int job_rpt(const PLin& L, int rpw) {
    switch (L.type) {
        case 0: return rpt_of<PolQ8_0>(L.cols, rpw);
        case 1: return rpt_of<PolQ5_K>(L.cols, rpw);
        case 2: return rpt_of<PolQ6_K>(L.cols, rpw);
        case 3: return rpt_of<PolIQ4_XS>(L.cols, rpw);
        case 4: return rpt_of<PolQ4_K>(L.cols, rpw);
        default: return 8;   // F32 / BF16: one wave per row
    }
}

struct EpPlainN {
    float* y; int ys, rows, ntok;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row < rows && n < ntok) y[(size_t)n * ys + row] = v[0];
    }
};
#if M103_MS
// M10.3: the conv state of token n is in the ring of its session (ring slot pos mod R of the session); the last field carries the block index instead of pos0 (the
// window kernel passes il to run_jobs in this object). Same expressions in the same order as below, so the results are bit-identical.
struct EpConvN {
    float* y; int ys, rows, ntok; const float* cw; float* cs; float* u; int il;
    __device__ __forceinline__ float* ring(int n, int back) const {
        const PSessDesc* d = ms_desc(n);
        const int R = d->R, p = ms_pos(n);
        return d->L[il].gdn_conv + (size_t)((p + R - back) % R) * kCSlot;
    }
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows || n >= ntok) return;
        const float x = v[0];
        if (row < 8192) {
            const float* sin_ = ring(n, 1) + (size_t)row * 3;
            float* sout = ring(n, 0) + (size_t)row * 3;
            const float* wc = cw + (size_t)row * 4;
            const float s0 = sin_[0], s1 = sin_[1], s2 = sin_[2];
            float sum = 0.f;
            sum += wc[0] * s0;
            sum += wc[1] * s1;
            sum += wc[2] * s2;
            sum += wc[3] * x;
            u[(size_t)n * 8192 + row] = silu_f(sum);
            sout[0] = s1;
            sout[1] = s2;
            sout[2] = x;
        } else {
            y[(size_t)n * ys + row] = x;
        }
    }
    // D1 (as below): the three-tap history stays in registers along the run of a session; the first token of every run reloads it from its session's slot of pos - 1
    template <int NN>
    __device__ __forceinline__ void store_all(int row, const float (&v)[NN]) const {
        if (row >= rows) return;
        if (row < 8192) {
            const float* wc = cw + (size_t)row * 4;
            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
            for (int n = 0; n < NN; ++n) {
                if (n >= ntok) break;
                if (ms_first(n)) {
                    const float* sin_ = ring(n, 1) + (size_t)row * 3;
                    s0 = sin_[0]; s1 = sin_[1]; s2 = sin_[2];
                }
                const float x = v[n];
                float sum = 0.f;
                sum += w0 * s0;
                sum += w1 * s1;
                sum += w2 * s2;
                sum += w3 * x;
                u[(size_t)n * 8192 + row] = silu_f(sum);
                float* sout = ring(n, 0) + (size_t)row * 3;
                sout[0] = s1;
                sout[1] = s2;
                sout[2] = x;
                s0 = s1; s1 = s2; s2 = x;
            }
        } else {
#pragma unroll
            for (int n = 0; n < NN; ++n)
                if (n < ntok) y[(size_t)n * ys + row] = v[n];
        }
    }
};
#else
struct EpConvN {   // gdn: rows < 8192 -> causal conv + silu into u (state ring: read the slot of position p - 1, write the slot of p), the rest plain
    float* y; int ys, rows, ntok; const float* cw; float* cs; float* u; int pos0;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows || n >= ntok) return;
        const float x = v[0];
        if (row < 8192) {
            const float* sin_ = cs + (size_t)((pos0 + n + kRing - 1) % kRing) * kCSlot + (size_t)row * 3;
            float* sout = cs + (size_t)((pos0 + n) % kRing) * kCSlot + (size_t)row * 3;
            const float* wc = cw + (size_t)row * 4;
            const float s0 = sin_[0], s1 = sin_[1], s2 = sin_[2];
            float sum = 0.f;
            sum += wc[0] * s0;
            sum += wc[1] * s1;
            sum += wc[2] * s2;
            sum += wc[3] * x;
            u[(size_t)n * 8192 + row] = silu_f(sum);
            sout[0] = s1;
            sout[1] = s2;
            sout[2] = x;
        } else {
            y[(size_t)n * ys + row] = x;
        }
    }
    // M7.16/M7.17 (D1, N >= 2 only, gemv_v2.h M717_CONVREG): all tokens of the window at once. The conv state of slot pos0 - 1 is read once and shifted in
    // registers; token n's input state is (s1, s2, x_{n-1}) of token n - 1, exactly the values store() would reload from the slot token n - 1 just wrote, with the
    // same expressions in the same order, so the result is bit-identical. Removes the per-token store -> load round trip through global memory.
    template <int NN>
    __device__ __forceinline__ void store_all(int row, const float (&v)[NN]) const {
        if (row >= rows) return;
        if (row < 8192) {
            const float* sin_ = cs + (size_t)((pos0 + kRing - 1) % kRing) * kCSlot + (size_t)row * 3;
            const float* wc = cw + (size_t)row * 4;
            float s0 = sin_[0], s1 = sin_[1], s2 = sin_[2];
            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
#pragma unroll
            for (int n = 0; n < NN; ++n) {
                if (n >= ntok) break;
                const float x = v[n];
                float sum = 0.f;
                sum += w0 * s0;
                sum += w1 * s1;
                sum += w2 * s2;
                sum += w3 * x;
                u[(size_t)n * 8192 + row] = silu_f(sum);
                float* sout = cs + (size_t)((pos0 + n) % kRing) * kCSlot + (size_t)row * 3;
                sout[0] = s1;
                sout[1] = s2;
                sout[2] = x;
                s0 = s1; s1 = s2; s2 = x;
            }
        } else {
#pragma unroll
            for (int n = 0; n < NN; ++n)
                if (n < ntok) y[(size_t)n * ys + row] = v[n];
        }
    }
};
#endif
template <int NT>
struct EpHdN {   // head: logits (optional) + running max per token (lowest row on ties, independent of the tile order); state in the caller's arrays
    float* logits; int vocab, rows, ntok;
    float* bv; int* bi;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows || n >= ntok) return;
        const float a = v[0];
        if (logits) logits[(size_t)n * vocab + row] = a;
        if (a > bv[n] || (a == bv[n] && row < bi[n])) { bv[n] = a; bi[n] = row; }
    }
};

// ---- activation staging in LDS ----
__device__ __forceinline__ size_t xq_bytes(int cols, int nvt) { return ((size_t)nvt * cols + 15) & ~(size_t)15; }
__device__ __forceinline__ bool x_fits(int cols, int nvt) { return xq_bytes(cols, nvt) + (size_t)nvt * (cols / 32) * 8 <= (size_t)kXStage; }
// copy the nvt virtual tokens (q and XMeta) into s_x. Contains __syncthreads before (previous readers are done) and after.
__device__ __forceinline__ void stage_x(const int8_t* xq, const XMeta* xm, int cols, int nvt) {
    const size_t qb = (size_t)nvt * cols, mb = (size_t)nvt * (cols / 32) * 8, moff = xq_bytes(cols, nvt);
    __syncthreads();
    for (size_t i = (size_t)M76_T * 16; i < qb; i += 256 * 16) *reinterpret_cast<u32x4a*>(s_x + i) = ldx16(reinterpret_cast<const char*>(xq) + i);
    for (size_t i = (size_t)M76_T * 8; i < mb; i += 256 * 8) *reinterpret_cast<u32x2a*>(s_x + moff + i) = ldx8(reinterpret_cast<const char*>(xm) + i);
    __syncthreads();
    ST78(2);
}

template <class P> constexpr int kChOf = 2;          // block iterations per prefetch chunk (registers: raw weights of 2 chunks)
template <> constexpr int kChOf<PolQ8_0> = 4;
template <> constexpr int kChOf<PolQ6_K> = 1;

template <class Ep>
struct DenseTF {
    const uint8_t* w; int rpt; Ep ep0;
    __device__ __forceinline__ void desc(int t, const uint8_t* (&wb)[1], int& row0) const { wb[0] = w; row0 = t * rpt; }
    __device__ __forceinline__ Ep make_ep(int) const { return ep0; }
    __device__ __forceinline__ unsigned mask(int) const { return 0xFu; }
};

// XL: the activations are in s_x (staged by the caller for nvt = 2 * ntok virtual tokens), else read from xq / xm
template <class P, int NT, int RPW, bool XL, class Ep>
__device__ __forceinline__ void tiles_ep(const PLin L, const int8_t* xq, const XMeta* xm, int ntok, const Ep& ep, int first_local, int end_local, int step, int trows = 0) {
    const int ll = lrow_of<P>(L.cols);
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const size_t rb = (size_t)(L.cols / P::BE) * P::BB;
    const int rpt = trows > 0 ? trows : 8 * (32 >> ll) * RPW;
    if constexpr (XL) {
        xq = reinterpret_cast<const int8_t*>(s_x);
        xm = reinterpret_cast<const XMeta*>(s_x + xq_bytes(L.cols, 2 * ntok));
    }
    if constexpr (MAAVO_V2 >= 2 && (NT <= MAAVO_PIPE_DENSE_MAXN || (std::is_same_v<P, PolQ8_0> && NT <= M36_PIPE_Q8_MAXN))) {
        if (trows == 0) {   // balanced jobs (idle waves in the tile) use the plain loop
            DenseTF<Ep> tf{wb[0], rpt, ep};
            gemv_pipe<P, NT, RPW, 1, (std::is_same_v<P, PolQ8_0> ? M36_Q8_CH : kChOf<P>)>(tf, first_local, end_local, step, rb, xq, xm, L.cols, ntok, L.rows, ll, nullptr);
            return;
        }
    }
    {
        // waves >= trows have no row in a balanced tile (wave-uniform: no barrier inside the loop)
        const int wv = __builtin_amdgcn_readfirstlane((int)(M76_T >> 5));
        if (trows == 0 || wv < trows)
            for (int t = first_local; t < end_local; t += step)
                WGEMV(P, NT, RPW, 1, (wb, rb, xq, xm, L.cols, ntok, L.rows, ll, 2, t * rpt, nullptr, ep));
    }
}
template <int NT, int RPW, bool XL, class Ep>
__device__ __forceinline__ void tiles_type(const PLin L, const int8_t* xq, const XMeta* xm, int ntok, const Ep& ep, int first_local, int end_local, int step, int trows = 0) {
    if constexpr (XL) {
        switch (L.type) {
            case 0: tiles_ep<PolQ8_0, NT, RPW, true>(L, xq, xm, ntok, ep, first_local, end_local, step, trows); break;
            case 1: tiles_ep<PolQ5_K, NT, RPW, true>(L, xq, xm, ntok, ep, first_local, end_local, step, trows); break;
            case 2: tiles_ep<PolQ6_K, NT, RPW, true>(L, xq, xm, ntok, ep, first_local, end_local, step, trows); break;
            case 3: tiles_ep<PolIQ4_XS, NT, RPW, true>(L, xq, xm, ntok, ep, first_local, end_local, step, trows); break;
            default: tiles_ep<PolQ4_K, NT, RPW, true>(L, xq, xm, ntok, ep, first_local, end_local, step, trows); break;
        }
    } else {
        // activations too large for s_x: the hc down projection (Q8_0, 8192 columns) at 2..4 tokens, ssm_out / attention output (Q6_K, 4096 columns) at 3..4
        // (the host checks that no other job gets here)
        if (L.type == 0) tiles_ep<PolQ8_0, NT, RPW, false>(L, xq, xm, ntok, ep, first_local, end_local, step, trows);
        else tiles_ep<PolQ6_K, NT, RPW, false>(L, xq, xm, ntok, ep, first_local, end_local, step, trows);
    }
}

// F32 / BF16 weight tiles: one wave per row, token loop inside (the weights of a row are read once for all tokens).
template <int NT>
__device__ __forceinline__ void tile_f32(const JobW& jb, int ntok, int tile) {
    const PLin& L = *jb.L;
    const int tr = jb.trows > 0 ? jb.trows : 8;
    const int row = tile * tr + ((M76_T >> 5)), lane = M76_T & 31;
    if (row < L.rows && (int)(M76_T >> 5) < tr) {
        const float* wr = (const float*)L.w + (size_t)(M38_ALIAS ? (row & 7) : row) * L.cols;
        float acc[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[n] = 0.f;
#pragma unroll M36_F32_UNR
        for (int c = lane * 4; c < L.cols; c += 128) {
            const float4 a = *reinterpret_cast<const float4*>(wr + c);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntok) {
                    const float4 b = *reinterpret_cast<const float4*>(jb.xf + (size_t)n * jb.xfs + c);
                    acc[n] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            float v = acc[n];
            for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
            if (lane == 0 && n < ntok) jb.y[(size_t)n * jb.ys + row] = v;
        }
    }
}
template <int NT>
__device__ __forceinline__ void tile_bf16(const JobW& jb, int ntok, int tile) {
    const PLin& L = *jb.L;
    const int tr = jb.trows > 0 ? jb.trows : 8;
    const int row = tile * tr + ((M76_T >> 5)), lane = M76_T & 31;
    if (row < L.rows && (int)(M76_T >> 5) < tr) {
        const uint16_t* wr = (const uint16_t*)L.w + (size_t)(M38_ALIAS ? (row & 7) : row) * L.cols;
        float acc[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[n] = 0.f;
#pragma unroll M36_BF16_UNR
        for (int c = lane * 8; c < L.cols; c += 256) {
            const uint4 raw = *reinterpret_cast<const uint4*>(wr + c);
            const unsigned rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntok) {
                    const float* xf = jb.xf + (size_t)n * jb.xfs;
                    float p = 0.f;
                    for (int k = 0; k < 4; ++k) {
                        const float w0 = __uint_as_float(rw[k] << 16);
                        const float w1 = __uint_as_float(rw[k] & 0xFFFF0000u);
                        p += w0 * xf[c + 2 * k] + w1 * xf[c + 2 * k + 1];
                    }
                    acc[n] += p;
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            float v = acc[n];
            for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
            if (lane == 0 && n < ntok) jb.y[(size_t)n * jb.ys + row] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The window shell compiles one function per phase class (phase_class in window_params.h); CL = -1 is the monolith with all kinds in one body.
// JOB_ONLY prunes the kinds of the other classes.
#define JOB_ONLY(k) if constexpr (CL >= 0 && phase_class(k) != CL) __builtin_unreachable();
#ifndef V4_HCF
#define V4_HCF 0   // 1: stream preparation and hc down projection in one phase, up phase with early loads (hc_fused.h); not bit-identical to 0
#endif
// Classes whose functions pass the barrier in front of them themselves, after their first weight loads
__host__ __device__ constexpr bool phase_early(int cl) { return cl == 15 || (V4_HCF && (cl == 1 || cl == 3 || cl == 4)); }
// Jobs of a phase kind, rebuilt on demand
template <int CL = -1>
__device__ __forceinline__ int n_jobs(int kind) {
    if (V4_HCF && (kind == W_A1A || kind == W_A1F || kind == W_A1H)) return 0;
    switch (kind) {
        case W_PLE1: JOB_ONLY(W_PLE1) return 2;
        case W_A1A: case W_A1F: case W_A1H: JOB_ONLY(W_A1A) return 1;
        case W_G1: JOB_ONLY(W_G1) return 2;
        case W_G3: case W_Q6: JOB_ONLY(W_G3) return 1;
        case W_Q1: JOB_ONLY(W_Q1) return 5;
        case W_R: JOB_ONLY(W_R) return 1;
        case W_T: JOB_ONLY(W_T) return 2;
        case W_DN: JOB_ONLY(W_DN) return 1;
        case W_HEAD: JOB_ONLY(W_HEAD) return 1;
        default: return 0;
    }
}
// rows per wave of the dense GEMV phases (x is re-read from L1 per tile, so more rows per wave amortize it; limited by registers)
#ifndef WRPW2_G1
#define WRPW2_G1 2
#endif
#ifndef WRPW2_G3
#define WRPW2_G3 2
#endif
#ifndef WRPW2_Q1
#define WRPW2_Q1 2
#endif
#ifndef WRPW2_HEAD
#define WRPW2_HEAD 2
#endif
#ifndef WRPW4_G1
#define WRPW4_G1 2
#endif
#ifndef WRPW4_G3
#define WRPW4_G3 2
#endif
#ifndef WRPW4_Q1
#define WRPW4_Q1 2
#endif
#ifndef WRPW4_HEAD
#define WRPW4_HEAD 2
#endif
// M3.8: rows per wave of the shared-expert gate/up (T phase) and of the shared-expert down projection (inside the DN phase) (default 1 = the M3.4..M3.7 tiling)
#ifndef WRPW_T
#define WRPW_T 1
#endif
#ifndef WRPW2_T
#define WRPW2_T 1
#endif
#ifndef WRPW4_T
#define WRPW4_T 1
#endif
#ifndef WRPW_SHD
#define WRPW_SHD 1
#endif
#ifndef WRPW2_SHD
#define WRPW2_SHD 1
#endif
#ifndef WRPW4_SHD
#define WRPW4_SHD 1
#endif
template <int NT>
__host__ __device__ constexpr int kind_rpw_c(int kind) {
    switch (kind) {
        case W_G1: return NT == 1 ? WRPW_G1 : NT == 2 ? WRPW2_G1 : WRPW4_G1;
        case W_G3: case W_Q6: return NT == 1 ? WRPW_G3 : NT == 2 ? WRPW2_G3 : WRPW4_G3;
        case W_Q1: return NT == 1 ? WRPW_Q1 : NT == 2 ? WRPW2_Q1 : WRPW4_Q1;
        case W_HEAD: return NT == 1 ? WRPW_HEAD : NT == 2 ? WRPW2_HEAD : WRPW4_HEAD;
        case W_T: return NT == 1 ? WRPW_T : NT == 2 ? WRPW2_T : WRPW4_T;
        case W_DN: return NT == 1 ? WRPW_SHD : NT == 2 ? WRPW2_SHD : WRPW4_SHD;
        default: return 1;
    }
}
template <int NT>
__device__ __forceinline__ int kind_rpw(int kind) { return kind_rpw_c<NT>(kind); }
template <int NT, int R>
__host__ __device__ constexpr bool rpw_used() {
    for (int k = 0; k < W_COUNT; ++k)
        if (kind_rpw_c<NT>(k) == R) return true;
    return false;
}
// M3.8 balanced row partition: rows per tile of a single-round job that is spread evenly over the `nw` workgroups (0 = keep the default tile)
template <int NT, int RPW>
__device__ __forceinline__ int bal_rows(int kind, const PLin& L, int nw) {
    if constexpr (M38_BAL != 0) {
        const bool a1 = kind == W_A1A || kind == W_A1F || kind == W_A1H;
        if (((M38_BAL & 1) && a1) || ((M38_BAL & 2) && kind == W_R)) {
            const int per = (L.rows + nw - 1) / nw;
            if (per < job_rpt(L, RPW)) return per;
        }
    }
    return 0;
}
template <int CL = -1>
__device__ __forceinline__ JobW get_job(const PGlobalW* G, const PLayer* Ly, int kind, int q, int pos0, int want_logits) {
    const XMeta* const xma = reinterpret_cast<const XMeta*>(G->xm_a);
    switch (kind) {
        case W_PLE1: JOB_ONLY(W_PLE1)
#if M121_VAR
            if (Ly->ple_key.type <= 4)   // quantized projections (the host accepts both quantized or both BF16): int8 activations of ple_dequant_var
                return q == 0 ? mkjob(&Ly->ple_key, G->xq_a, xma, nullptr, 0, G->ple_key_out, 8192) : mkjob(&Ly->ple_value, G->xq_a, xma, nullptr, 0, G->ple_val_out, 2048);
#endif
            return q == 0 ? mkjob(&Ly->ple_key, nullptr, nullptr, G->ple_eg, 2048, G->ple_key_out, 8192)
                          : mkjob(&Ly->ple_value, nullptr, nullptr, G->ple_eg, 2048, G->ple_val_out, 2048);
        case W_A1A: JOB_ONLY(W_A1A) return mkjob(&Ly->hc_attn.down, G->xq_h, reinterpret_cast<const XMeta*>(G->xm_h), nullptr, 0, G->zb + 0 * kWMax * 272, 272);
        case W_A1F: JOB_ONLY(W_A1F) return mkjob(&Ly->hc_ffn.down, G->xq_h, reinterpret_cast<const XMeta*>(G->xm_h), nullptr, 0, G->zb + 1 * kWMax * 272, 272);
        case W_A1H: JOB_ONLY(W_A1H) return mkjob(&G->head_hc.down, G->xq_h, reinterpret_cast<const XMeta*>(G->xm_h), nullptr, 0, G->zb + 2 * kWMax * 272, 272);
        case W_G1: JOB_ONLY(W_G1) {
            if (q == 0) {
                JobW j = mkjob(&Ly->qkvz, G->xq_a, xma, nullptr, 0, G->qkvz, 12288);
                j.mode = 1;
                j.cw = Ly->conv1d;
                j.cs = Ly->gdn_conv;
                j.u = G->u;
                return j;
            }
            return mkjob(&Ly->beta_alpha, G->xq_a, xma, nullptr, 0, G->ba, 64);
        }
        case W_G3: JOB_ONLY(W_G3) return mkjob(&Ly->ssm_out, G->xq_og, reinterpret_cast<const XMeta*>(G->xm_og), nullptr, 0, G->ybuf, 2048);
        case W_Q6: JOB_ONLY(W_Q6) return mkjob(&Ly->o, G->xq_O, reinterpret_cast<const XMeta*>(G->xm_O), nullptr, 0, G->ybuf, 2048);
        case W_Q1: JOB_ONLY(W_Q1)
            switch (q) {
                case 0: return mkjob(&Ly->q, G->xq_a, xma, nullptr, 0, G->Qf, 8192);
                case 1: return mkjob(&Ly->k, G->xq_a, xma, nullptr, 0, G->Kp, 512);
                case 2: return mkjob(&Ly->v, G->xq_a, xma, nullptr, 0, G->Vp, 512);
                case 3: return mkjob(&Ly->idx_k, nullptr, nullptr, G->a_f32, 2048, G->Ik, 128);
                default: return mkjob(&Ly->idx_q, nullptr, nullptr, G->a_f32, 2048, G->Iq, 512);
            }
        case W_R: JOB_ONLY(W_R) return mkjob(&Ly->router, nullptr, nullptr, G->a_f32, 2048, G->rlog, 256);
        case W_T: JOB_ONLY(W_T) return q == 0 ? mkjob(&Ly->sh_gate, G->xq_a, xma, nullptr, 0, G->shg, 512) : mkjob(&Ly->sh_up, G->xq_a, xma, nullptr, 0, G->shu, 512);
        case W_DN: JOB_ONLY(W_DN) return mkjob(&Ly->sh_down, G->xq_sh, reinterpret_cast<const XMeta*>(G->xm_sh), nullptr, 0, G->shout, 2048);
        default: { JOB_ONLY(W_HEAD)   // W_HEAD
            JobW j = mkjob(&G->output, G->xq_a, xma, nullptr, 0, nullptr, 0);
            j.mode = 2;
            j.logits = want_logits ? G->logits : nullptr;
            j.vocab = G->n_vocab;
            j.dyn = M36_HEAD_CHUNK > 0 ? &G->ctl->head_next : nullptr;
            return j;
        }
    }
}

template <int NT, int RPW, class Ep>
__device__ __forceinline__ void job_tiles_ep(const PLin& L, const JobW& jb, int ntok, const Ep& ep, int first_local, int end_local, int step) {
    const int nvt = 2 * ntok;
    const bool stage = MAAVO_XLDS && first_local < end_local && x_fits(L.cols, nvt);
    if (stage) {
        stage_x(jb.xq, jb.xm, L.cols, nvt);
        tiles_type<NT, RPW, true>(L, jb.xq, jb.xm, ntok, ep, first_local, end_local, step, jb.trows);
    } else {
        tiles_type<NT, RPW, false>(L, jb.xq, jb.xm, ntok, ep, first_local, end_local, step, jb.trows);
    }
}

// M3.6: head GEMV with dynamic tile scheduling. The two workgroups that share a WGP do not run at the same speed (measured: 30 workgroups finish
// about 14% later than the other 30 at N=4), so static round-robin leaves the fast ones idle at the barrier. Chunks of M36_HEAD_CHUNK consecutive tiles
// are taken from a global counter; the result does not depend on which workgroup computes a tile (logits per row, argmax tie rule = lowest row).
__shared__ int s_dyn;
#ifndef M37_STAMP
#define M37_STAMP 0   // diagnostic: in-kernel stamps of WG 0 (1 = MoE gate/up phase, 2 = MoE down phase), printed by --prof with --bench-window (last stamped layer)
#endif
__shared__ unsigned long long* s_stp;
#define ST(i) do { if (M37_STAMP && s_stp && M76_T == 0) s_stp[i] = wall_clock64(); } while (0)
#ifndef M77_STAMP
#define M77_STAMP 0   // M7.7 diagnostic: in-kernel stamps of WG 0 inside the QSA top-k (printed by maavo-long --mode passes --prof)
#endif
#define ST7(i) do { if (M77_STAMP && s_stp && M76_T == 0) s_stp[i] = wall_clock64(); } while (0)
template <int NT, int RPW, class Ep>
__device__ __forceinline__ void job_tiles_dyn(const PLin& L, const JobW& jb, int ntok, const Ep& ep, int total_tiles) {
    const int nvt = 2 * ntok;
    const bool stage = x_fits(L.cols, nvt);
    if (stage) stage_x(jb.xq, jb.xm, L.cols, nvt);
    for (;;) {
        __syncthreads();   // everyone is done with the previous chunk (and has read s_dyn)
        if (M76_T == 0) s_dyn = (int)__hip_atomic_fetch_add(jb.dyn, (unsigned)M36_HEAD_CHUNK, __ATOMIC_RELAXED, AGENT);
        __syncthreads();
        const int base = s_dyn;
        if (base >= total_tiles) break;
        const int e = base + M36_HEAD_CHUNK < total_tiles ? base + M36_HEAD_CHUNK : total_tiles;
        if (stage) tiles_type<NT, RPW, true>(L, jb.xq, jb.xm, ntok, ep, base, e, 1);
        else tiles_type<NT, RPW, false>(L, jb.xq, jb.xm, ntok, ep, base, e, 1);
    }
}

template <int NT, int RPW>
__device__ __forceinline__ void job_tiles(const JobW& jb, int ntok, int pos0, float (&bv)[NT], int (&bi)[NT], int first_local, int end_local, int step) {
    const PLin L = *jb.L;
    if (L.type == kF32) { for (int t = first_local; t < end_local; t += step) tile_f32<NT>(jb, ntok, t); return; }
    if (L.type == kBF16) { for (int t = first_local; t < end_local; t += step) tile_bf16<NT>(jb, ntok, t); return; }
    if (jb.mode == 0) {
        EpPlainN ep{jb.y, jb.ys, L.rows, ntok};
        job_tiles_ep<NT, RPW>(L, jb, ntok, ep, first_local, end_local, step);
    } else if (jb.mode == 1) {
        EpConvN ep{jb.y, jb.ys, L.rows, ntok, jb.cw, jb.cs, jb.u, pos0};
        job_tiles_ep<NT, RPW>(L, jb, ntok, ep, first_local, end_local, step);
    } else {
        EpHdN<NT> ep{jb.logits, jb.vocab, L.rows, ntok, bv, bi};
        if (jb.dyn) job_tiles_dyn<NT, RPW>(L, jb, ntok, ep, end_local);   // end_local = number of tiles of the job (the job starts at tile 0)
        else job_tiles_ep<NT, RPW>(L, jb, ntok, ep, first_local, end_local, step);
    }
}

// ---- M3.9: WMMA dense jobs -----------------------------------------------------------------------------------------------------
// Jobs the WMMA tile (gemv_wmma.h) takes: quantized types (0..4 = Q8_0, Q5_K, Q6_K, IQ4_XS, Q4_K) with 2048 columns, and Q6_K with 4096 columns.
// One task = one wave, one 32-row group; tasks are dealt over all waves of the workgroups of the phase (workgroup index fastest).
__device__ __forceinline__ bool wm_job_ok(const PLin& L) { return L.type <= 4 && (L.cols == 2048 || (L.type == 2 && L.cols == 4096)); }
template <class P, int NT, int COLS, class Ep>
__device__ __forceinline__ void wm_tasks(const PLin& L, const int8_t* xq, const XMeta* xm, int ntok, const Ep& ep, int slot, int nslots) {
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const int ngrp = (L.rows + 31) / 32;
    for (int tk = slot; tk < ngrp; tk += nslots) wmma_rowgroup<P, NT, 1, COLS>(wb, xq, xm, ntok, L.rows, tk * 32, nullptr, ep);
}
template <int NT, class Ep>
__device__ __forceinline__ void wm_job_ep(const PLin& L, const int8_t* xq, const XMeta* xm, int ntok, const Ep& ep, int slot, int nslots) {
    if (L.cols == 4096) { wm_tasks<PolQ6_K, NT, 4096>(L, xq, xm, ntok, ep, slot, nslots); return; }
    switch (L.type) {
        case 0: wm_tasks<PolQ8_0, NT, 2048>(L, xq, xm, ntok, ep, slot, nslots); break;
        case 1: wm_tasks<PolQ5_K, NT, 2048>(L, xq, xm, ntok, ep, slot, nslots); break;
        case 2: wm_tasks<PolQ6_K, NT, 2048>(L, xq, xm, ntok, ep, slot, nslots); break;
        case 3: wm_tasks<PolIQ4_XS, NT, 2048>(L, xq, xm, ntok, ep, slot, nslots); break;
        default: wm_tasks<PolQ4_K, NT, 2048>(L, xq, xm, ntok, ep, slot, nslots); break;
    }
}
template <int NT>
__device__ __forceinline__ void wm_job(const JobW& jb, int ntok, int pos0, float (&bv)[NT], int (&bi)[NT], int slot, int nslots) {
    const PLin L = *jb.L;
    const int nvt = 2 * ntok;
    const int8_t* xq = jb.xq;
    const XMeta* xm = jb.xm;
    if (MAAVO_XLDS && x_fits(L.cols, nvt)) {
        stage_x(jb.xq, jb.xm, L.cols, nvt);
        xq = reinterpret_cast<const int8_t*>(s_x);
        xm = reinterpret_cast<const XMeta*>(s_x + xq_bytes(L.cols, nvt));
    }
    if (jb.mode == 0) { EpPlainN ep{jb.y, jb.ys, L.rows, ntok}; wm_job_ep<NT>(L, xq, xm, ntok, ep, slot, nslots); }
    else if (jb.mode == 1) { EpConvN ep{jb.y, jb.ys, L.rows, ntok, jb.cw, jb.cs, jb.u, pos0}; wm_job_ep<NT>(L, xq, xm, ntok, ep, slot, nslots); }
    else { EpHdN<NT> ep{jb.logits, jb.vocab, L.rows, ntok, bv, bi}; wm_job_ep<NT>(L, xq, xm, ntok, ep, slot, nslots); }
}

constexpr int kMaxJobs = 5;
// Runs all tiles of the jobs of a phase kind, round-robin over the workgroups [wg0, wg0 + nw).
template <int NT, int RPW, int CL = -1>
__device__ __forceinline__ void run_jobs_t(const PGlobalW* G, const PLayer* Ly, int kind, int ntok, int pos0, int wg0, int nw, int want_logits,
                                           float (&bv)[NT], int (&bi)[NT]) {
    const int nj = n_jobs<CL>(kind);
    if constexpr ((M39_WMMA & 2) && NT >= M39_MINN_DENSE) {
        if ((int)blockIdx.x >= wg0) {
            const int slot = ((int)(M76_T >> 5)) * nw + ((int)blockIdx.x - wg0);
#pragma unroll
            for (int q = 0; q < kMaxJobs; ++q) {
                if (q < nj) {
                    const JobW jb = get_job<CL>(G, Ly, kind, q, pos0, want_logits);
                    if (wm_job_ok(*jb.L)) wm_job<NT>(jb, ntok, pos0, bv, bi, slot, 8 * nw);
                }
            }
        }
    }
    int cum[kMaxJobs + 1];
    cum[0] = 0;
#pragma unroll
    for (int q = 0; q < kMaxJobs; ++q) {
        int nt = 0;
        if (q < nj) {
            const PLin* L = get_job<CL>(G, Ly, kind, q, pos0, 0).L;
            if constexpr ((M39_WMMA & 2) && NT >= M39_MINN_DENSE) { if (wm_job_ok(*L)) { cum[q + 1] = cum[q]; continue; } }
            const int ov = bal_rows<NT, RPW>(kind, *L, nw);
            const int r = ov > 0 ? ov : job_rpt(*L, RPW);
            nt = (L->rows + r - 1) / r;
        }
        cum[q + 1] = cum[q] + nt;
    }
    int tile = (int)blockIdx.x - wg0;   // next global tile of this workgroup
    if (tile < 0) return;
#pragma unroll
    for (int q = 0; q < kMaxJobs; ++q) {
        if (q < nj && tile < cum[q + 1]) {
            JobW jb = get_job<CL>(G, Ly, kind, q, pos0, want_logits);
            jb.trows = bal_rows<NT, RPW>(kind, *jb.L, nw);
            const int first = tile - cum[q], end = cum[q + 1] - cum[q];
            ST78(1);
            job_tiles<NT, RPW>(jb, ntok, pos0, bv, bi, first, end, nw);
            const int n = (end - first + nw - 1) / nw;   // tiles done: next global tile
            tile += n * nw;
        }
    }
}
template <int NT, int CL = -1>
__device__ __forceinline__ void run_jobs(const PGlobalW* G, const PLayer* Ly, int kind, int ntok, int pos0, int wg0, int nw, int want_logits, float (&bv)[NT], int (&bi)[NT]) {
    if (n_jobs<CL>(kind) == 0) return;
    if constexpr (CL >= 0) {   // one tile height per class
        constexpr int R = CL == 4 ? kind_rpw_c<NT>(W_G1) : CL == 6 ? kind_rpw_c<NT>(W_G3) : CL == 7 ? kind_rpw_c<NT>(W_Q1) : CL == 12 ? kind_rpw_c<NT>(W_T) : CL == 15 ? kind_rpw_c<NT>(W_DN) : CL == 16 ? kind_rpw_c<NT>(W_HEAD) : 1;
        run_jobs_t<NT, R, CL>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi);
        return;
    }
    const int rpw = kind_rpw<NT>(kind);
    if constexpr (rpw_used<NT, 5>()) if (rpw == 5) { run_jobs_t<NT, 5>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi); return; }
    if constexpr (rpw_used<NT, 4>()) if (rpw == 4) { run_jobs_t<NT, 4>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi); return; }
    if constexpr (rpw_used<NT, 3>()) if (rpw == 3) { run_jobs_t<NT, 3>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi); return; }
    if (rpw == 2) run_jobs_t<NT, 2>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi);
    else run_jobs_t<NT, 1>(G, Ly, kind, ntok, pos0, wg0, nw, want_logits, bv, bi);
}


// Output head: the best row of the grid for every token (lowest row on ties), one wave of workgroup 0 per token
__device__ __forceinline__ void head_argmax(const PGlobalW* G, int ntok) {
    const int w = M76_T >> 5, lane = M76_T & 31, nwg = gridDim.x;
    if (blockIdx.x != 0 || w >= ntok) return;
    float v = -INFINITY;
    int ix = 0x7fffffff;
    for (int c = lane; c < nwg; c += 32) {
        const float cv = G->cand_v[w * nwg + c];
        const int ci = G->cand_i[w * nwg + c];
        if (cv > v || (cv == v && ci < ix)) { v = cv; ix = ci; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = xs(v, m);
        const int oi = xs(ix, m);
        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    if (lane == 0) G->out_token[w] = ix;
}

// ---------------------------------------------------------------------------------------------
// M3.6: weight prefetch by idle workgroups. Many phases keep part of the grid idle (hc down uses 34 of 60 workgroups, GDN step 32, QSA attention
// 16 x ntok, router 32). Those workgroups read the weights of the NEXT phase into L2 (and warm the TLB), so the first tiles of the next phase do not pay
// the cold-DRAM latency. Plain loads, results discarded through an asm sink; no effect on the numerics.
__device__ __forceinline__ size_t lin_bytes(const PLin& L) {
    const size_t r = (size_t)L.rows, c = (size_t)L.cols;
    switch (L.type) {
        case 0: return r * (c / 32) * 34;
        case 1: return r * (c / 256) * 176;
        case 2: return r * (c / 256) * 210;
        case 3: return r * (c / 256) * 136;
        case 4: return r * (c / 256) * 144;
        case kF32: return r * c * 4;
        case kBF16: return r * c * 2;
        default: return 0;
    }
}
// slice `part` of `nparts` of the matrix, one load per 128-byte line, 256 threads
__device__ __forceinline__ void prefetch_lin(const PLin& L, int part, int nparts) {
    if (nparts <= 0) return;
    const size_t bytes = lin_bytes(L);
    const char* b = reinterpret_cast<const char*>(L.w);
    const size_t lines = bytes / 128;
    const size_t lo = lines * (size_t)part / (size_t)nparts, hi = lines * (size_t)(part + 1) / (size_t)nparts;
    unsigned acc = 0;
#pragma unroll 4
    for (size_t i = lo + M76_T; i < hi; i += 256) acc += *reinterpret_cast<const volatile unsigned*>(b + i * 128);
    asm volatile("" : : "v"(acc));
}

// ---------------------------------------------------------------------------------------------
// M3.7: cross-phase first-tile touch. Before a workgroup arrives at the grid barrier it issues touch loads (one dword per 128-byte line, results unused)
// for the weights of its first tile of the NEXT phase, so the DRAM ramp of the next phase overlaps the barrier wait instead of starting after it. The
// loads are not waited for at the barrier (see gsync_new) and their registers are consumed one phase later (pf_sink). Immutable data only.
#ifndef M37_PFNEXT
#define M37_PFNEXT 0
#endif
// kind / layer of the phase that follows (il, k); false at the end of the pass
__device__ __forceinline__ bool next_phase(const PGlobalW* G, const PTokenW& tk, int il, int k, int& kind, const PLayer*& Ly) {
    const int nl = G->n_layer;
    ++k;
    for (;;) {
        if (il > nl) return false;
        const bool head = il == nl;
        const PLayer* L2 = &G->layers[head ? nl - 1 : il];
        const bool has_ple = !head && L2->has_ple;
        const bool gdn = !head && L2->gdn;
        const int o = has_ple ? 3 : 0, m = gdn ? 3 : 6;
        const int nph = head ? (tk.want_head ? 4 : 0) : o + 3 + m + 8;
        if (k >= nph) { ++il; k = 0; continue; }
        int kd;
        if (head) kd = W_A0H + k;
        else if (k < o) kd = W_PLE0 + k;
        else if (k < o + 3) kd = W_A0A + (k - o);
        else if (k < o + 3 + m) kd = (gdn ? W_G1 : W_Q1) + (k - o - 3);
        else kd = W_A0F + (k - o - 3 - m);
        if ((kd == W_Q3 || kd == W_Q4) && ((tk.pos0 + tk.ntok) >> 2) <= G->idx_top_blocks) { ++k; continue; }
        kind = kd;
        Ly = L2;
        return true;
    }
}
// first-tile plan of the next phase (descriptor loads and tile arithmetic: issued at the START of the current phase, so their latency overlaps its work)
struct PfPlan { const char* base; int lines; };
template <int NT>
__device__ __forceinline__ PfPlan pf_plan(const PGlobalW* G, const PLayer* Ly, int kind, int ntok, int pos0) {
    PfPlan pl{nullptr, 0};
    const int nj = n_jobs(kind);
    if (nj == 0) return pl;
    const int tile = (int)blockIdx.x - (kind == W_T ? 2 * ntok : 0);
    if (tile < 0) return pl;
    int cum = 0;
    for (int q = 0; q < nj; ++q) {
        const PLin L = *get_job(G, Ly, kind, q, pos0, 0).L;
        const int r = job_rpt(L, kind_rpw<NT>(kind));
        const int nt = (L.rows + r - 1) / r;
        if (tile < cum + nt) {
            const int first = tile - cum;
            const size_t rowb = lin_bytes(L) / (size_t)L.rows;
            const int rows_here = (L.rows - first * r) < r ? (L.rows - first * r) : r;
            pl.base = reinterpret_cast<const char*>(L.w) + (size_t)first * r * rowb;
            pl.lines = (int)(((size_t)rows_here * rowb + 127) / 128);
            return pl;
        }
        cum += nt;
    }
    return pl;
}
template <int NP>
__device__ __forceinline__ void pf_touch(const PfPlan& pl, unsigned (&v)[NP]) {
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        int f = (int)M76_T + i * 256;
        f = f < pl.lines ? f : pl.lines - 1;
        v[i] = pl.lines > 0 ? ld_touch(reinterpret_cast<uintptr_t>(pl.base + (size_t)f * 128)) : 0u;
    }
}

// ---------------------------------------------------------------------------------------------
// hyper-connection helpers
// Loads stream s of token n of the residual (this thread: elements t + 256 m, m < 8) and applies the pending update of the previous
// half layer: 1 = hc_combine with the mixer output, 2 = moe_finish with the routed + shared expert output (shared gate sg).
__device__ __forceinline__ void load_stream(const PGlobalW* G, int pend, int n, const float* Hsrc, int s, float (&h)[8]) {
    const int t = M76_T;
    if (pend == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) h[m] = Hsrc[s * kE + t + 256 * m];
    } else if (pend == 1) {
        const float wgt = sigm(G->zb[(0 * kWMax + n) * 272 + 256 + s] * 0.25f) * 2.0f;
        const float* yb = G->ybuf + (size_t)n * kE;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i = t + 256 * m;
            h[m] = yb[i] * wgt + Hsrc[s * kE + i];
        }
    } else {
        const float sg = G->sgv[n];
        const float wgt = sigm(G->zb[(1 * kWMax + n) * 272 + 256 + s] * 0.25f) * 2.0f;
        const float* rb = G->routed + (size_t)n * kE;
        const float* sb = G->shout + (size_t)n * kE;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i = t + 256 * m;
            const float y = rb[i] + sb[i] * sg;
            h[m] = y * wgt + Hsrc[s * kE + i];
        }
    }
}

// A0: one (token n, stream s) per workgroup: apply the pending update, RMSNorm scale, write the updated stream to the other
// residual buffer, quantize the normalized stream (two-term int8) into xq_h / xm_h.
__device__ __forceinline__ void a0_unit(const PGlobalW* G, const PHc& hc, int hidx, int pend, int cur, int n, int s) {
    const int t = M76_T, w = (t >> 5);
    const float* Hsrc = G->Hb + ((size_t)cur * kWMax + n) * kHD;
    float hn[8];
    load_stream(G, pend, n, Hsrc, s, hn);
    float a = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) a = __builtin_fmaf(hn[m], hn[m], a);   // explicit: the per-op rmsnorm_rows contracts s += x*x
    if (M78_STAMP) { asm volatile("" : : "v"(a) : "memory"); ST78(1); }
    a = block_sum(a, s_red);
    const float sc = 1.0f / sqrtf(a / (float)kE + G->rms_eps);
    if (M78_STAMP) { asm volatile("" : : "v"(sc) : "memory"); ST78(2); }
    if (t == 0) G->scl[(hidx * kWMax + n) * 4 + s] = sc;
    float* Hn = G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD;
    float xn[8];
    QW qq[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        Hn[s * kE + t + 256 * m] = hn[m];
        xn[m] = hn[m] * sc * hc.norm[s * kE + t + 256 * m];
    }
    quant_wave_n<8>(xn, qq);
    if (M78_STAMP) { asm volatile("" : : "v"((int)qq[7].q0) : "memory"); ST78(3); }
    int8_t* xq = G->xq_h + (size_t)n * 2 * kHD;
    XMeta* xm = reinterpret_cast<XMeta*>(G->xm_h) + (size_t)n * 2 * (kHD / 32);
#pragma unroll
    for (int m = 0; m < 8; ++m) put_q(xq, xm, kHD, s * kE + t + 256 * m, s * 64 + m * 8 + w, qq[m]);
}

// M7.8: A0 with the quantization split over P = 8 / NB workgroups per (token, stream). Every workgroup of a unit loads the stream and computes the same sum of squares
// (same code, same order, so the same scale), but quantizes and stores only the NB blocks per wave m = part * NB .. part * NB + NB - 1 of the 8 that one thread holds
// (blocks m * 8 + w of the stream). The quantizer is ~1400 dependent VALU / cross-lane instructions for 8 blocks (about 3.5 us for the workgroup, measured), so a part with
// NB = 2 takes about a quarter of that. Every element of Hn / xq / xm is written by exactly one workgroup, the values are those of a0_unit.
template <int NB>
__device__ __forceinline__ void a0_unit_split(const PGlobalW* G, const PHc& hc, int hidx, int pend, int cur, int n, int s, int part) {
    const int t = M76_T, w = (t >> 5);
    const float* Hsrc = G->Hb + ((size_t)cur * kWMax + n) * kHD;
    float hn[8];
    load_stream(G, pend, n, Hsrc, s, hn);
    float nv[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) nv[j] = hc.norm[s * kE + t + 256 * (part * NB + j)];
    float a = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) a = __builtin_fmaf(hn[m], hn[m], a);   // explicit: the per-op rmsnorm_rows contracts s += x*x
    a = block_sum(a, s_red);
    const float sc = 1.0f / sqrtf(a / (float)kE + G->rms_eps);
    if (t == 0 && part == 0) G->scl[(hidx * kWMax + n) * 4 + s] = sc;
    float* Hn = G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD;
    float xn[NB];
    QW qq[NB];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m / NB == part) {   // part is uniform: exactly one branch per m is taken, the array indices are compile-time
            Hn[s * kE + t + 256 * m] = hn[m];
            xn[m % NB] = hn[m] * sc * nv[m % NB];
        }
    }
    quant_wave_n<NB>(xn, qq);
    int8_t* xq = G->xq_h + (size_t)n * 2 * kHD;
    XMeta* xm = reinterpret_cast<XMeta*>(G->xm_h) + (size_t)n * 2 * (kHD / 32);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int m = part * NB + j;
        put_q(xq, xm, kHD, s * kE + t + 256 * m, s * 64 + m * 8 + w, qq[j]);
    }
}

// A2 up projection: virtual rows r = s * 32 + i of one 32-channel tile -> matrix row s * 2048 + i0 + i
struct UpRemap {
    int i0;
    __device__ __forceinline__ int operator()(int r) const { return (r >> 5) * kE + i0 + (r & 31); }
};
struct EpGateN {
    float* gl; int ntok;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { if (n < ntok) gl[n * 128 + row] = v[0]; }
};
template <class P, int NT, int RPW>
__device__ __forceinline__ void up_tile(const PLin& L, int i0, const int8_t* xq, const XMeta* xm, int ntok, float* gl) {
    const int ll = lrow_of<P>(L.cols);
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const size_t rb = (size_t)(L.cols / P::BE) * P::BB;
    WGEMV(P, NT, RPW, 1, (wb, rb, xq, xm, L.cols, ntok, 128, ll, 2, 0, nullptr, EpGateN{gl, ntok}, UpRemap{i0}));
}
template <int NT>
__device__ __forceinline__ void a2_phase(const PGlobalW* G, const PHc& hc, int hidx, int cur, int ntok, unsigned long long* stp) {
    const int t = M76_T, w = (t >> 5), lane = t & 31, nwg = gridDim.x, wg = blockIdx.x;
    if (wg >= 64) return;
#define A2STAMP(i) do { if (stp && M76_T == 0) stp[i] = wall_clock64(); } while (0)
    A2STAMP(0);
    // lo = silu(z / 4) of the 256 low-rank entries of every token, quantized (8 blocks of 32: one per wave)
    int8_t* lq = reinterpret_cast<int8_t*>(s_act);                       // [NT][2][256]
    XMeta* lm = reinterpret_cast<XMeta*>(s_act + 2048);                  // [NT][2][8]
    float* gl = reinterpret_cast<float*>(s_act + 2560);                  // [NT][128]
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n < ntok) {
            const float v = G->zb[(hidx * kWMax + n) * 272 + t] * 0.25f;
            const QW q = quant_wave(silu_f(v));
            put_q(lq + n * 2 * 256, lm + n * 2 * 8, 256, t, w, q);
        }
    }
    __syncthreads();
    A2STAMP(1);
    ST78(1);
    for (int tile = wg; tile < 64; tile += nwg) {
        const int i0 = tile * 32;
        if (hc.up.type == 0) up_tile<PolQ8_0, NT, 8>(hc.up, i0, lq, lm, ntok, gl);
        else if (hc.up.type == 4) up_tile<PolQ4_K, NT, 4>(hc.up, i0, lq, lm, ntok, gl);
        else if (hc.up.type == 1) up_tile<PolQ5_K, NT, 4>(hc.up, i0, lq, lm, ntok, gl);
        else up_tile<PolQ6_K, NT, 2>(hc.up, i0, lq, lm, ntok, gl);
        __syncthreads();
        A2STAMP(2);
        ST78(2);
        for (int n = w; n < ntok; n += 8) {   // one wave per token
            const float* Hn = G->Hb + ((size_t)cur * kWMax + n) * kHD;
            const int i = i0 + lane;
            float sum = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float xn = Hn[s * kE + i] * G->scl[(hidx * kWMax + n) * 4 + s] * hc.norm[s * kE + i];
                sum += xn * sigm(gl[n * 128 + s * 32 + lane]);
            }
            const float a = 0.25f * sum;
            G->a_f32[(size_t)n * kE + i] = a;
            const QW q = quant_wave(a);
            put_q(G->xq_a + (size_t)n * 2 * kE, reinterpret_cast<XMeta*>(G->xm_a) + (size_t)n * 2 * (kE / 32), kE, i, tile, q);
        }
        __syncthreads();
        A2STAMP(3);
        ST78(3);
    }
#undef A2STAMP
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet step of one V head of token n (spec 3.5). 128 active threads (one per state row); all 256 take part in the block
// sums. The state row is read from the snapshot slot of position p - 1 and written to the slot of p.
__device__ __forceinline__ void gdn_head(const PGlobalW* G, const PLayer& Ly, int j, int n, int pos0, float* qs, float* ks, float* sh) {
    constexpr int D = 128;
    const int t = M76_T, c = t & 127, kh = j & 15;
    const bool act = t < 128;
    const float* ba = G->ba + (size_t)n * 64;
    const float beta = sigm(ba[j]);
    const float alpha = ba[kNV + j] + Ly.dt[j];
    const float sp = alpha > 20.f ? alpha : log1pf(expf(alpha));
    const float gdec = sp * Ly.A[j];
    const float* u = G->u + (size_t)n * 8192;
    const float qv = act ? u[kh * D + c] : 0.f, kv = act ? u[2048 + kh * D + c] : 0.f, vc = act ? u[4096 + j * D + c] : 0.f;
    const float sq = block_sum(qv * qv, sh);
    const float sk = block_sum(kv * kv, sh);
    const float eps = G->rms_eps;
    const float l2eps = eps / (float)D;
    const float isq = 1.0f / sqrtf((float)D);
    if (act) {
        qs[c] = qv * (1.0f / sqrtf(sq / (float)D + l2eps)) * isq;
        ks[c] = kv * (1.0f / sqrtf(sk / (float)D + l2eps)) * isq;
    }
    __syncthreads();
    float out = 0.f;
    if (act) {
        const float* rin = Ly.gdn_S + (size_t)((pos0 + n + kRing - 1) % kRing) * kSSlot + ((size_t)j * D + c) * D;
        float* rout = Ly.gdn_S + (size_t)((pos0 + n) % kRing) * kSSlot + ((size_t)j * D + c) * D;
        const float decay = expf(gdec);
        // Two passes over the row (second read hits L1/L2). Per element the arithmetic is the same as the per-op gdn_step:
        // r = row*decay; sum += r*k; r += k*delta; out += r*q (explicit fma, the per-op kernel contracts these).
        float sum = 0.f;
#pragma unroll 4
        for (int i = 0; i < D; i += 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(rin + i);
            sum = __builtin_fmaf(v4.x * decay, ks[i], sum);
            sum = __builtin_fmaf(v4.y * decay, ks[i + 1], sum);
            sum = __builtin_fmaf(v4.z * decay, ks[i + 2], sum);
            sum = __builtin_fmaf(v4.w * decay, ks[i + 3], sum);
        }
        const float delta = (vc - sum) * beta;
#pragma unroll 4
        for (int i = 0; i < D; i += 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(rin + i);
            const float r0 = __builtin_fmaf(ks[i], delta, v4.x * decay);
            const float r1 = __builtin_fmaf(ks[i + 1], delta, v4.y * decay);
            const float r2 = __builtin_fmaf(ks[i + 2], delta, v4.z * decay);
            const float r3 = __builtin_fmaf(ks[i + 3], delta, v4.w * decay);
            out = __builtin_fmaf(r0, qs[i], out);
            out = __builtin_fmaf(r1, qs[i + 1], out);
            out = __builtin_fmaf(r2, qs[i + 2], out);
            out = __builtin_fmaf(r3, qs[i + 3], out);
            *reinterpret_cast<float4*>(rout + i) = make_float4(r0, r1, r2, r3);
        }
        out *= isq;
    }
    const float so = block_sum(out * out, sh);
    const float nsc = 1.0f / sqrtf(so / (float)D + eps);
    if (t < 128) {   // waves 0..3 hold the four 32-blocks of the head output
        const float z = G->qkvz[(size_t)n * 12288 + 8192 + j * D + c];
        const float o = (out * nsc * Ly.ssm_norm[c]) * sigm(z);
        const QW q = quant_wave(o);
        put_q(G->xq_og + (size_t)n * 2 * 4096, reinterpret_cast<XMeta*>(G->xm_og) + (size_t)n * 2 * 128, 4096, j * D + c, j * 4 + (t >> 5), q);
    }
    __syncthreads();
}


// M3.6: block sums of M values at once. Per value the arithmetic and its order are exactly those of block_sum (xor-shuffle tree inside the wave, then the
// 8 wave partials added in order); sh needs 8 * M floats.
template <int M>
__device__ __forceinline__ void block_sum_multi(float (&v)[M], float* sh) {
#pragma unroll
    for (int m = 0; m < M; ++m)
        for (int mm = 16; mm > 0; mm >>= 1) v[m] += xs(v[m], mm);
    const int w = (M76_T >> 5), l = M76_T & 31;
    __syncthreads();
    if (l == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) sh[m * 8 + w] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float r = 0.f;
        for (int i = 0; i < 8; ++i) r += sh[m * 8 + i];
        v[m] = r;
    }
}

// Gated DeltaNet step of one V head for all NT tokens of the window (M3.6, register-resident state). Thread c < 128 holds the state row c of the head
// in registers: it is read once (slot of position pos0 - 1), advanced through the tokens in order with the same float operations as gdn_head, and
// the row after each token is stored to that token's snapshot slot (rollback keeps every position). The q/k normalisations and the output norms
// of all tokens are batched into one block sum each (they do not depend on the state).
#ifndef M36_GDN_NOINLINE
#define M36_GDN_NOINLINE 0
#endif
#if M36_GDN_NOINLINE
#define GDN_FN __attribute__((noinline))
#else
#define GDN_FN __attribute__((always_inline))
#endif
template <int NT>
__device__ GDN_FN void gdn_head_win(const PGlobalW* G, const PLayer& Ly, int j, int ntok, int pos0, float* ls, float* sh, unsigned long long* stp) {
    constexpr int D = 128;
#define GSTAMP(i) do { if (stp && M76_T == 0) stp[i] = wall_clock64(); } while (0)
    GSTAMP(0);
    const int t = M76_T, c = t & 127, kh = j & 15;
#if M103_MS
    const int nb = pos0;   // M10.3: the pos0 argument is the first window token of the session's run (ntok = the run's length)
#endif
    const bool act = t < 128;
    float4 S4[D / 4];
    if (act) {
#if M103_MS
        const float* rin = ms_lay(G, Ly, nb)->gdn_S + (size_t)((ms_pos(nb) + ms_desc(nb)->R - 1) % ms_desc(nb)->R) * kSSlot + ((size_t)j * D + c) * D;
#else
        const float* rin = Ly.gdn_S + (size_t)((pos0 + kRing - 1) % kRing) * kSSlot + ((size_t)j * D + c) * D;
#endif
#pragma unroll
        for (int i = 0; i < D / 4; ++i) S4[i] = *reinterpret_cast<const float4*>(rin + 4 * i);
    }
    const float eps = G->rms_eps;
    const float l2eps = eps / (float)D;
    const float isq = 1.0f / sqrtf((float)D);
    float qv[NT], kv[NT], vc[NT], red[2 * NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#if M103_MS
        const float* u = G->u + (size_t)(nb + (n < ntok ? n : 0)) * 8192;
#else
        const float* u = G->u + (size_t)(n < ntok ? n : 0) * 8192;
#endif
        qv[n] = act ? u[kh * D + c] : 0.f;
        kv[n] = act ? u[2048 + kh * D + c] : 0.f;
        vc[n] = act ? u[4096 + j * D + c] : 0.f;
        red[2 * n] = qv[n] * qv[n];
        red[2 * n + 1] = kv[n] * kv[n];
    }
    block_sum_multi<2 * NT>(red, sh);
    GSTAMP(1);
    if (act) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            ls[(2 * n) * D + c] = qv[n] * (1.0f / sqrtf(red[2 * n] / (float)D + l2eps)) * isq;
            ls[(2 * n + 1) * D + c] = kv[n] * (1.0f / sqrtf(red[2 * n + 1] / (float)D + l2eps)) * isq;
        }
    }
    __syncthreads();
    GSTAMP(2);
    float outv[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) outv[n] = 0.f;
    if (act) {
        for (int n = 0; n < ntok; ++n) {
#if M103_MS
            const float* ba = G->ba + (size_t)(nb + n) * 64;
#else
            const float* ba = G->ba + (size_t)n * 64;
#endif
            const float beta = sigm(ba[j]);
            const float alpha = ba[kNV + j] + Ly.dt[j];
            const float sp = alpha > 20.f ? alpha : log1pf(expf(alpha));
            const float gdec = sp * Ly.A[j];
            const float decay = expf(gdec);
            const float* qs = ls + (2 * n) * D;
            const float* ks = ls + (2 * n + 1) * D;
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < D / 4; ++i) {
                sum = __builtin_fmaf(S4[i].x * decay, ks[4 * i], sum);
                sum = __builtin_fmaf(S4[i].y * decay, ks[4 * i + 1], sum);
                sum = __builtin_fmaf(S4[i].z * decay, ks[4 * i + 2], sum);
                sum = __builtin_fmaf(S4[i].w * decay, ks[4 * i + 3], sum);
                if ((i & (M36_GDN_CH - 1)) == M36_GDN_CH - 1) __builtin_amdgcn_sched_barrier(0);   // keep the scheduler from hoisting all LDS reads (register pressure)
            }
            const float delta = (vc[n] - sum) * beta;
            float out = 0.f;
#if M103_MS
            float* rout = ms_lay(G, Ly, nb)->gdn_S + (size_t)((ms_pos(nb) + n) % ms_desc(nb)->R) * kSSlot + ((size_t)j * D + c) * D;
#else
            float* rout = Ly.gdn_S + (size_t)((pos0 + n) % kRing) * kSSlot + ((size_t)j * D + c) * D;
#endif
#pragma unroll
            for (int i = 0; i < D / 4; ++i) {
                const float r0 = __builtin_fmaf(ks[4 * i], delta, S4[i].x * decay);
                const float r1 = __builtin_fmaf(ks[4 * i + 1], delta, S4[i].y * decay);
                const float r2 = __builtin_fmaf(ks[4 * i + 2], delta, S4[i].z * decay);
                const float r3 = __builtin_fmaf(ks[4 * i + 3], delta, S4[i].w * decay);
                out = __builtin_fmaf(r0, qs[4 * i], out);
                out = __builtin_fmaf(r1, qs[4 * i + 1], out);
                out = __builtin_fmaf(r2, qs[4 * i + 2], out);
                out = __builtin_fmaf(r3, qs[4 * i + 3], out);
                S4[i] = make_float4(r0, r1, r2, r3);
#if M36_GDN_NOSTORE
                if (n == ntok - 1)
#endif
                *reinterpret_cast<float4*>(rout + 4 * i) = S4[i];
                if ((i & (M36_GDN_CH - 1)) == M36_GDN_CH - 1) __builtin_amdgcn_sched_barrier(0);
            }
            outv[n] = out * isq;
        }
    }
    GSTAMP(3);
    float so[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) so[n] = outv[n] * outv[n];
    block_sum_multi<NT>(so, sh);
    GSTAMP(4);
    if (act) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n < ntok) {
                const float nsc = 1.0f / sqrtf(so[n] / (float)D + eps);
#if M103_MS
                const float z = G->qkvz[(size_t)(nb + n) * 12288 + 8192 + j * D + c];
                const float o = (outv[n] * nsc * Ly.ssm_norm[c]) * sigm(z);
                const QW q = quant_wave(o);
                put_q(G->xq_og + (size_t)(nb + n) * 2 * 4096, reinterpret_cast<XMeta*>(G->xm_og) + (size_t)(nb + n) * 2 * 128, 4096, j * D + c, j * 4 + (t >> 5), q);
#else
                const float z = G->qkvz[(size_t)n * 12288 + 8192 + j * D + c];
                const float o = (outv[n] * nsc * Ly.ssm_norm[c]) * sigm(z);
                const QW q = quant_wave(o);
                put_q(G->xq_og + (size_t)n * 2 * 4096, reinterpret_cast<XMeta*>(G->xm_og) + (size_t)n * 2 * 128, 4096, j * D + c, j * 4 + (t >> 5), q);
#endif
            }
        }
    }
    __syncthreads();
    GSTAMP(5);
#undef GSTAMP
}

// ---------------------------------------------------------------------------------------------
// QSA pieces (spec 3.6)
__device__ __forceinline__ float rms_block(float v, float w, int n, float eps, float* sh) {
    const float sq = block_sum(v * v, sh);
    return v * (1.0f / sqrtf(sq / (float)n + eps)) * w;
}
__device__ __forceinline__ void rope_lds(float* xs_, int n_rot, int pos, float theta_scale) {
    const int t = M76_T;
    if (t < n_rot / 2) {
        float theta = (float)pos;
        for (int k = 0; k < t; ++k) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = xs_[t], x1 = xs_[t + n_rot / 2];
        xs_[t] = x0 * cs - x1 * sn;
        xs_[t + n_rot / 2] = x0 * sn + x1 * cs;
    }
}
// task b of 24 of token n (position pos0 + n): 0..15 q heads, 16..17 kv groups, 18..21 indexer q heads, 22 raw indexer key, 23 pooled key (when due)
__device__ __forceinline__ void qsa_prep_task(const PGlobalW* G, const PLayer& Ly, int b, int n, int pos0, float* xs_, float* sh) {
    const int t = M76_T;
#if M103_MS
    const int pos = ms_pos(n);
    const PSessKv& kv = ms_lay(G, Ly, n)->kv;
#else
    const int pos = pos0 + n;
#endif
    const float eps = G->rms_eps, ts = G->theta_scale;
    const int n_rot = G->n_rot;
    if (b < 16) {
        const float v = G->Qf[(size_t)n * 8192 + b * 512 + t];
        xs_[t] = rms_block(v, Ly.q_norm[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs_, n_rot, ROPE_POS(pos), ts);
        __syncthreads();
        G->Qn[(size_t)n * 4096 + b * 256 + t] = xs_[t];
    } else if (b < 18) {
        const int g = b - 16;
        const float v = G->Kp[(size_t)n * 512 + g * 256 + t];
        xs_[t] = rms_block(v, Ly.k_norm[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs_, n_rot, ROPE_POS(pos), ts);
        __syncthreads();
        if (t == 0) KVG(1, pos);
        if (Ly.kv_i8) {   // M7.1: int8 rows with one F16 scale per (position, group): scale = f16(amax / 127), q = round(x / scale)
            const float kx = xs_[t], vx = G->Vp[(size_t)n * 512 + g * 256 + t];
            float ka = fabsf(kx), va = fabsf(vx);
            for (int m = 16; m > 0; m >>= 1) { ka = fmaxf(ka, xs(ka, m)); va = fmaxf(va, xs(va, m)); }
            const int w = t >> 5, l = t & 31;
            __syncthreads();
            if (l == 0) { sh[w] = ka; sh[8 + w] = va; }
            __syncthreads();
            ka = sh[0]; va = sh[8];
            for (int i = 1; i < 8; ++i) { ka = fmaxf(ka, sh[i]); va = fmaxf(va, sh[8 + i]); }
            const f16 ksf = (f16)(ka * (1.0f / 127.0f)), vsf = (f16)(va * (1.0f / 127.0f));
            const float ksc = (float)ksf, vsc = (float)vsf;
#if M103_MS
            const int vr = ms_vr(kv, pos);
            reinterpret_cast<int8_t*>(kv.K)[(size_t)vr * 512 + g * 256 + t] = (int8_t)(ksc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(kx / ksc))) : 0.f);
            reinterpret_cast<int8_t*>(kv.V)[(size_t)vr * 512 + g * 256 + t] = (int8_t)(vsc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(vx / vsc))) : 0.f);
            if (t == 0) { kv.Ks[(size_t)vr * 2 + g] = __builtin_bit_cast(uint16_t, ksf); kv.Vs[(size_t)vr * 2 + g] = __builtin_bit_cast(uint16_t, vsf); }
#else
            reinterpret_cast<int8_t*>(Ly.Kc)[(size_t)pos * 512 + g * 256 + t] = (int8_t)(ksc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(kx / ksc))) : 0.f);
            reinterpret_cast<int8_t*>(Ly.Vc)[(size_t)pos * 512 + g * 256 + t] = (int8_t)(vsc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(vx / vsc))) : 0.f);
            if (t == 0) { Ly.Ks[(size_t)pos * 2 + g] = __builtin_bit_cast(uint16_t, ksf); Ly.Vs[(size_t)pos * 2 + g] = __builtin_bit_cast(uint16_t, vsf); }
#endif
        } else {
#if M103_MS
        const int vr = ms_vr(kv, pos);
        kv.K[(size_t)vr * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)xs_[t]);
        kv.V[(size_t)vr * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)G->Vp[(size_t)n * 512 + g * 256 + t]);
#else
        Ly.Kc[(size_t)pos * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)xs_[t]);
        Ly.Vc[(size_t)pos * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)G->Vp[(size_t)n * 512 + g * 256 + t]);
#endif
        }
    } else if (b < 22) {
        const int h = b - 18;
        const float v = t < 128 ? G->Iq[(size_t)n * 512 + h * 128 + t] : 0.f;
        const float y = rms_block(v, t < 128 ? Ly.idx_q_norm[t] : 0.f, 128, eps, sh);
        xs_[t] = y;
        __syncthreads();
        rope_lds(xs_, n_rot, ROPE_POS(pos), ts);
        __syncthreads();
        if (t < 128) G->IQn[(size_t)n * 512 + h * 128 + t] = xs_[t];
    } else if (b == 22) {
        if (t == 0) KVG(2, pos);
#if M103_MS
        if (t < 128) kv.idx[(size_t)ms_vi(kv, pos) * 128 + t] = __builtin_bit_cast(uint16_t, (f16)G->Ik[(size_t)n * 128 + t]);
#else
        if (t < 128) Ly.idxraw[(size_t)pos * 128 + t] = __builtin_bit_cast(uint16_t, (f16)G->Ik[(size_t)n * 128 + t]);
#endif
    } else {
        // pooled key of the block completed by token pos (pos % 4 == 3): the raw keys of the block come from the cache, except for
        // the positions of this window, which are read from Ik (rounded to F16 like the stored ones) because the same phase writes idxraw
        const int blk = pos >> 2;
        if (t == 0) { KVG(3, blk * 4 + 3); KVG(6, blk * 4); }
#if M103_MS
        const f16* r0 = reinterpret_cast<const f16*>(kv.idx);
        const int run0 = pos - (n - ms_runb(n));   // first position of this session's run in the pass: positions from there on are read from Ik (token n - (pos - p))
#else
        const f16* r0 = reinterpret_cast<const f16*>(Ly.idxraw);
#endif
        float s = 0.f, m = 0.f;
        if (t < 128) {
            for (int j = 0; j < 4; ++j) {
                const int p = blk * 4 + j;
#if M103_MS
                const float v = p >= run0 ? (float)(f16)G->Ik[(size_t)(n - (pos - p)) * 128 + t] : (float)r0[(size_t)ms_vi(kv, p) * 128 + t];
#else
                const float v = p >= pos0 ? (float)(f16)G->Ik[(size_t)(p - pos0) * 128 + t] : (float)r0[(size_t)p * 128 + t];
#endif
                s = j == 0 ? v : s + v;
            }
            m = s * 0.25f;
        }
        xs_[t] = rms_block(m, t < 128 ? Ly.idx_k_norm[t] : 0.f, 128, eps, sh);
        __syncthreads();
        rope_lds(xs_, n_rot, ROPE_POS(blk * 4), ts);
        __syncthreads();
#if M103_MS
        if (t < 128) reinterpret_cast<f16*>(kv.pooled)[(size_t)ms_vb(kv, blk) * 128 + t] = (f16)xs_[t];
#else
        if (t < 128) reinterpret_cast<f16*>(Ly.pooled)[(size_t)blk * 128 + t] = (f16)xs_[t];
#endif
    }
    __syncthreads();
}

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int block_sum_i(int v, int* sh) {
    for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
    const int w = (M76_T >> 5), l = M76_T & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < 8; ++i) r += sh[i];
    return r;
}
__device__ __forceinline__ int scan_incl256(int* s, int v) {
    const int t = M76_T;
    __syncthreads();
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int add = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += add;
        __syncthreads();
    }
    return s[t];
}
// top-`top` blocks by score (descending, ties -> lower index); sel ascending (same selection as the N=1 kernel).
// M7.1: radix select instead of the 32-pass bit search and a ballot-based gather with one barrier per 256 blocks (the Hillis-Steele scans took 32 barriers per chunk of 256):
// three histogram passes (11 + 11 + 10 bits, LDS atomics) find the threshold key, then the selected indices are written in ascending order. The selection is bit-identical
// to the previous implementation (threshold = the `top`-th largest key, the first `ties_needed` equal keys by index). LDS: s_a needs 2048 + 256 + 64 ints.
__device__ __forceinline__ void qsa_topk_wg(const float* scores, int nv, int top, int* sel, int* nsel, int* s_a, int* ish) {
    const int t = M76_T, w = t >> 5, l = t & 31;
    int* hist = s_a;                 // 2048 bins
    int* scan = s_a + 2048;          // 256
    int* wc = s_a + 2304;            // 2 x 2 x 8 wave counts (double buffered)
    unsigned prefix = 0;
    int need = top;
    if (M77_STAMP) ST7(1);
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int width = pass == 2 ? 10 : 11;
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int b = t; b < nv; b += 256) {
            const unsigned k = fkey(scores[b]);
            if (pass == 0 || (k >> (shift + width)) == prefix) atomicAdd(&hist[(k >> shift) & ((1u << width) - 1u)], 1);
        }
        __syncthreads();
        if (M77_STAMP && pass == 0) ST7(2);
        if (M77_STAMP && pass == 2) ST7(4);
        // thread t owns bins 8r .. 8r + 7 with r = 255 - t; the inclusive scan over t is the count of all bins >= 8r
        const int r = 255 - t;
        int c8[8], sv = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { c8[i] = hist[8 * r + i]; sv += c8[i]; }
        const int cum_incl = scan_incl256(scan, sv);
        const int cum_excl = cum_incl - sv;
        if (cum_incl >= need && cum_excl < need) {
            int above = cum_excl, bin = 8 * r;
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                if (above + c8[i] >= need) { bin = 8 * r + i; break; }
                above += c8[i];
            }
            ish[0] = bin;
            ish[1] = above;
        }
        __syncthreads();
        need -= ish[1];
        prefix = (prefix << width) | static_cast<unsigned>(ish[0]);
        __syncthreads();
        if (M77_STAMP && pass == 0) ST7(3);
    }
    if (M77_STAMP) ST7(5);
    const unsigned thr = prefix;
    const int ties_needed = need;
    int base = 0, tie_base = 0;
    int ph = 0;
    for (int start = 0; start < nv; start += 256) {
        const int b = start + t;
        const bool valid = b < nv;
        const unsigned k = valid ? fkey(scores[b]) : 0u;
        const bool gt = valid && k > thr, eq = valid && k == thr;
        const unsigned lm = (1u << l) - 1u;
        const unsigned mgt = static_cast<unsigned>(__ballot(gt)), meq = static_cast<unsigned>(__ballot(eq));
        int* wcur = wc + ph * 16;
        if (l == 0) { wcur[w] = __popc(mgt); wcur[8 + w] = __popc(meq); }
        __syncthreads();
        // counts of the earlier waves and of the whole chunk
        int gt_before = 0, eq_before = 0, eq_tot = 0, f_tot = 0, f_before = 0, eq_run = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int g = wcur[i], e = wcur[8 + i];
            const int take = max(0, min(e, ties_needed - (tie_base + eq_run)));   // equal keys of wave i that are selected
            if (i < w) { gt_before += g; eq_before += e; f_before += g + take; }
            eq_run += e;
            eq_tot += e;
            f_tot += g + take;
        }
        const int rank = tie_base + eq_before + __popc(meq & lm);
        const bool f = gt || (eq && rank < ties_needed);
        const unsigned mf = static_cast<unsigned>(__ballot(f));
        if (f) sel[base + f_before + __popc(mf & lm)] = b;
        base += f_tot;
        tie_base += eq_tot;
        ph ^= 1;   // the next chunk writes the other half of the wave counts, so no second barrier is needed
        (void)gt_before;
    }
    __syncthreads();
    if (t == 0) *nsel = base;
    if (M77_STAMP) ST7(6);
}
// ---------------------------------------------------------------------------------------------
// M7.7: the same top-k selection with a much shorter dependent chain (the single-workgroup radix select of M7.1 took 19 us more at 32K than at 4K, and 11 us at 4K).
// Measured on WG 0 (the stamps of -DM77_STAMP=1), M7.1 at 32K: histogram sweep 5.3 us, scan 1.8, passes 1 and 2 8.1, scan 1.2, gather 12.9 (one barrier per 256 blocks), barrier 0.8.
//   * the scans over the 2048 bins use wave shuffles and one barrier (scan_incl256 took 16 barriers; 3 scans per call);
//   * every sweep over the scores issues eight loads per thread before the first is used (the address is clamped, no branch around a load: a guarded load is waited for at once);
//   * the selected set is written as bitmaps (one ballot per wave and 32 blocks) and expanded to the ascending index list by a per-thread scan (instead of a barrier per 256 blocks).
// The selection is bit-identical to qsa_topk_wg: the threshold key is the `top`-th largest key (same three histogram passes), keys above it are taken, and of the keys equal to it the
// ones with the lowest indices (when more keys equal the threshold than are needed, the lowest `need` of them are kept by an ordered scan of the equality bitmap).
// Code size matters in this phase: it runs once per layer on one workgroup and its instructions are fetched cold every time (about 0.4 us per 64 bytes), so the sweeps are loops.
// LDS: s_a needs 2048 (histogram) + 2 x 1056 (bitmaps) + 16 (scan totals) ints = 16704 B of the 20480 B of s_act.
#ifndef M77_TOPK
#define M77_TOPK 0       // 1: compact top-k (qsa_topk_fast); NOT default, see docs/reports/task_m7.7_report.md
#endif
constexpr int kTkWords = kQsaTopkMaxBlocks / 32;   // bitmap words: at most 33792 pooled blocks = 135168 positions
// inclusive scan of one int per thread over the 256 threads; `wt` holds 8 wave totals and must not be reused by another scan without a barrier in between
__device__ __forceinline__ int tk_scan_incl(int v, int* wt) {
    const int w = M76_T >> 5, l = M76_T & 31;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up(v, d, 32);
        if (l >= d) v += o;
    }
    if (l == 31) wt[w] = v;
    __syncthreads();
    int add = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) add += i < w ? wt[i] : 0;
    return v + add;
}
__device__ __forceinline__ void qsa_topk_fast(const float* scores, int nv, int top, int* sel, int* nsel, int* s_a, int* ish) {
    const int t = M76_T, l = t & 31, w = t >> 5;
    int* hist = s_a;
    unsigned* gtb = reinterpret_cast<unsigned*>(s_a + 2048);
    unsigned* eqb = gtb + kTkWords;
    int* wt0 = s_a + 2048 + 2 * kTkWords;
    int* wt1 = wt0 + 8;
    unsigned prefix = 0;
    int need = top, ecount = 0;
    if (M77_STAMP) ST7(1);
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int width = pass == 2 ? 10 : 11;
        const unsigned wmask = (1u << width) - 1u;
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
#pragma unroll 1
        for (int b0 = t; b0 < nv; b0 += 2048) {
            float v[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) v[q] = scores[min(b0 + 256 * q, nv - 1)];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const unsigned k = fkey(v[q]);
                if (b0 + 256 * q < nv && (pass == 0 || (k >> (shift + width)) == prefix)) atomicAdd(&hist[(k >> shift) & wmask], 1);
            }
        }
        __syncthreads();
        if (M77_STAMP && pass == 0) ST7(2);
        if (M77_STAMP && pass == 2) ST7(4);
        // thread t owns bins 8r .. 8r + 7 with r = 255 - t; the inclusive scan over t is the count of all bins >= 8r
        const int r = 255 - t;
        int c8[8], sv = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { c8[i] = hist[8 * r + i]; sv += c8[i]; }
        const int cum_incl = tk_scan_incl(sv, wt0);
        const int cum_excl = cum_incl - sv;
        if (cum_incl >= need && cum_excl < need) {
            int above = cum_excl, bin = 8 * r, cnt = c8[0];
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                if (above + c8[i] >= need) { bin = 8 * r + i; cnt = c8[i]; break; }
                above += c8[i];
            }
            ish[0] = bin;
            ish[1] = above;
            ish[2] = cnt;
        }
        __syncthreads();
        if (M77_STAMP && pass == 0) ST7(3);
        need -= ish[1];
        ecount = ish[2];
        prefix = (prefix << width) | static_cast<unsigned>(ish[0]);
    }
    if (M77_STAMP) ST7(5);
    const unsigned thr = prefix;        // the `top`-th largest key; `need` of the `ecount` keys equal to it are selected (the lowest indices)
    const bool ties = ecount > need;
    // classification: one ballot per wave and 32 blocks; word (c0 + 256 q) / 32 + w of the group of 256 blocks c0 + 256 q
#pragma unroll 1
    for (int c0 = 0; c0 < nv; c0 += 2048) {
        float v[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) v[q] = scores[min(c0 + 256 * q + t, nv - 1)];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const bool ok = c0 + 256 * q + t < nv;
            const unsigned k = fkey(v[q]);
            const unsigned mg = static_cast<unsigned>(__ballot(ok && k > thr)), me = static_cast<unsigned>(__ballot(ok && k == thr));
            if (l == 0 && c0 + 256 * q < nv) { gtb[((c0 + 256 * q) >> 5) + w] = mg; eqb[((c0 + 256 * q) >> 5) + w] = me; }
        }
    }
    __syncthreads();
    const int nw = (nv + 31) >> 5;
    const int per = (nw + 255) >> 8;
    const int wb = min(t * per, nw), we = min(wb + per, nw);
    int eq_before = 0;
    if (ties) {   // rare: more keys equal the threshold than are needed; the lowest indices win, found by an ordered scan of the equality bitmap
        int ce = 0;
        for (int i = wb; i < we; ++i) ce += __popc(eqb[i]);
        eq_before = tk_scan_incl(ce, wt1) - ce;
    }
    int cnt = 0;
    for (int i = wb; i < we; ++i) {
        unsigned q = eqb[i];
        if (ties) {
            const int rem = need - eq_before;
            if (rem <= 0) q = 0;
            else {
                if (__popc(q) > rem) {
                    unsigned keep = 0, qq = q;
                    for (int sidx = 0; sidx < rem; ++sidx) { const unsigned low = qq & (0u - qq); keep |= low; qq ^= low; }
                    q = keep;
                }
                eq_before += __popc(q);
            }
        }
        const unsigned m = gtb[i] | q;
        gtb[i] = m;
        cnt += __popc(m);
    }
    const int incl = tk_scan_incl(cnt, wt0);   // wt0 was last used by the pass-3 scan, several barriers ago
    int base = incl - cnt;
    for (int i = wb; i < we; ++i) {
        unsigned m = gtb[i];
        while (m) {
            sel[base++] = i * 32 + __builtin_ctz(m);
            m &= m - 1u;
        }
    }
    if (t == 255) *nsel = incl;
    __syncthreads();
    if (M77_STAMP) ST7(6);
}

// top-k entry point of the window and MTP kernels
__device__ __forceinline__ void qsa_topk_sel(const float* scores, int nv, int top, int* sel, int* nsel, int* s_a, int* ish) {
#if M77_TOPK
    qsa_topk_fast(scores, nv, top, sel, nsel, s_a, ish);   // the engine refuses contexts above 135168 positions (nv <= kTkWords * 32)
#else
    qsa_topk_wg(scores, nv, top, sel, nsel, s_a, ish);
#endif
}

// scores of 8 pooled blocks of token n per workgroup tile (one wave per block)
__device__ __forceinline__ void qsa_score_tile(const PGlobalW* G, const PLayer& Ly, int n, int tile, int nv, float* qv) {
    for (int i = M76_T; i < 512; i += 256) qv[i] = G->IQn[(size_t)n * 512 + i];
    __syncthreads();
    const int b = tile * 8 + ((M76_T >> 5)), lane = M76_T & 31;
    if (b < nv) {
        if (lane == 0) KVG(5, b * 4 + 3);
        const f16* kp = reinterpret_cast<const f16*>(Ly.pooled) + (size_t)b * 128 + lane * 4;
        const float k0 = (float)kp[0], k1 = (float)kp[1], k2 = (float)kp[2], k3 = (float)kp[3];
        const float w = 1.0f / sqrtf(128.0f);
        float score = 0.f;
        for (int h = 0; h < 4; ++h) {
            const float* q = qv + h * 128 + lane * 4;
            float d = q[0] * k0 + q[1] * k1 + q[2] * k2 + q[3] * k3;
            for (int m = 16; m > 0; m >>= 1) d += xs(d, m);
            score += fmaxf(d, 0.f) * w;
        }
        if (lane == 0) G->scores[(size_t)n * G->score_stride + b] = score;
    }
    __syncthreads();
}
// M7.1: the same scores for all blocks 0..nv-1 of token n, no barriers inside: the query (512 floats) is already in LDS (qv); every wave of the grid takes blocks gw, gw + 8 * nwg, ...
// Same arithmetic as qsa_score_tile (bit-identical scores). Four blocks per iteration keep their pooled-key loads in flight together.
__device__ __forceinline__ void qsa_score_loop(const PGlobalW* G, const PLayer& Ly, int n, int nv, const float* qv) {
    const int lane = M76_T & 31;
    if (M76_T == 0 && nv > 0) KVG(5, nv * 4 - 1);   // the highest pooled block read (the loop reads blocks 0..nv-1)
    const int gw = blockIdx.x * 8 + (M76_T >> 5), nW = gridDim.x * 8;
#if M103_MS
    const PSessKv& kv = ms_lay(G, Ly, n)->kv;
    const f16* pooled = reinterpret_cast<const f16*>(kv.pooled);
#else
    const f16* pooled = reinterpret_cast<const f16*>(Ly.pooled);
#endif
    const float wgt = 1.0f / sqrtf(128.0f);
    float4 q4[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) q4[h] = *reinterpret_cast<const float4*>(qv + h * 128 + lane * 4);
    float* out = G->scores + (size_t)n * G->score_stride;
#pragma unroll 1
    for (int b0 = gw; b0 < nv; b0 += 4 * nW) {
        float k[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j * nW;
            if (b < nv) {
#if M103_MS
                const f16* kp = pooled + (size_t)ms_vb(kv, b) * 128 + lane * 4;
#else
                const f16* kp = pooled + (size_t)b * 128 + lane * 4;
#endif
                k[j][0] = (float)kp[0]; k[j][1] = (float)kp[1]; k[j][2] = (float)kp[2]; k[j][3] = (float)kp[3];
            } else { k[j][0] = k[j][1] = k[j][2] = k[j][3] = 0.f; }
        }
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j] = q4[h].x * k[j][0] + q4[h].y * k[j][1] + q4[h].z * k[j][2] + q4[h].w * k[j][3];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
#pragma unroll
                for (int j = 0; j < 4; ++j) d[j] += xs(d[j], m);
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] += fmaxf(d[j], 0.f) * wgt;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j * nW;
            if (lane == 0 && b < nv) out[b] = sc[j];
        }
    }
}

// M7.7: the scores of all tokens of the window in ONE sweep over the pooled keys (the per-token loop above re-read the keys once per token): each key block is loaded once
// and scored against every token's query (read from LDS). The per-token arithmetic is the same expression as qsa_score_loop's, so the scores are bit-identical.
// Tokens with at most idx_top_blocks pooled blocks select all of them and are skipped. Eight blocks per iteration keep their pooled-key loads in flight together.
#ifndef M77_SCORE
#define M77_SCORE 0      // 1: one score sweep for all tokens (qsa_score_loop_multi); NOT default, see the M7.7 report
#endif
#ifndef M77_SB
#define M77_SB 4         // blocks per wave and iteration
#endif
__device__ __forceinline__ void qsa_score_loop_multi(const PGlobalW* G, const PLayer& Ly, int ntok, int pos0, const float* qv) {
    const int lane = M76_T & 31;
    const int gw = blockIdx.x * 8 + (M76_T >> 5), nW = gridDim.x * 8;
    const f16* pooled = reinterpret_cast<const f16*>(Ly.pooled);
    const float wgt = 1.0f / sqrtf(128.0f);
    int nvmax = 0;
    for (int n = 0; n < ntok; ++n) {
        const int nvn = (pos0 + n + 1) >> 2;
        if (nvn > G->idx_top_blocks) nvmax = max(nvmax, nvn);
    }
    if (M76_T == 0 && nvmax > 0) KVG(5, nvmax * 4 - 1);
    if (gw >= nvmax) return;
    // the keys of one iteration are loaded as one 8-byte load per block, clamped to the last block (no branch: all loads of an iteration are in flight together), and the
    // loads of the next iteration are issued before the scores of this one are computed
    uint2 kr[M77_SB], kn[M77_SB];
#pragma unroll
    for (int j = 0; j < M77_SB; ++j) kn[j] = *reinterpret_cast<const uint2*>(pooled + (size_t)min(gw + j * nW, nvmax - 1) * 128 + lane * 4);
#pragma unroll 1
    for (int b0 = gw; b0 < nvmax; b0 += M77_SB * nW) {
#pragma unroll
        for (int j = 0; j < M77_SB; ++j) kr[j] = kn[j];
#pragma unroll
        for (int j = 0; j < M77_SB; ++j) kn[j] = *reinterpret_cast<const uint2*>(pooled + (size_t)min(b0 + (M77_SB + j) * nW, nvmax - 1) * 128 + lane * 4);
        float k[M77_SB][4];
#pragma unroll
        for (int j = 0; j < M77_SB; ++j) {
            k[j][0] = (float)__builtin_bit_cast(f16, (unsigned short)(kr[j].x & 0xffffu));
            k[j][1] = (float)__builtin_bit_cast(f16, (unsigned short)(kr[j].x >> 16));
            k[j][2] = (float)__builtin_bit_cast(f16, (unsigned short)(kr[j].y & 0xffffu));
            k[j][3] = (float)__builtin_bit_cast(f16, (unsigned short)(kr[j].y >> 16));
        }
#pragma unroll 1
        for (int n = 0; n < ntok; ++n) {
            const int nvn = (pos0 + n + 1) >> 2;
            if (nvn <= G->idx_top_blocks) continue;
            float sc[M77_SB];
#pragma unroll
            for (int j = 0; j < M77_SB; ++j) sc[j] = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 q = *reinterpret_cast<const float4*>(qv + n * 512 + h * 128 + lane * 4);
                float d[M77_SB];
#pragma unroll
                for (int j = 0; j < M77_SB; ++j) d[j] = q.x * k[j][0] + q.y * k[j][1] + q.z * k[j][2] + q.w * k[j][3];
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
#pragma unroll
                    for (int j = 0; j < M77_SB; ++j) d[j] += xs(d[j], m);
#pragma unroll
                for (int j = 0; j < M77_SB; ++j) sc[j] += fmaxf(d[j], 0.f) * wgt;
            }
            float* out = G->scores + (size_t)n * G->score_stride;
#pragma unroll
            for (int j = 0; j < M77_SB; ++j) {
                const int b = b0 + j * nW;
                if (lane == 0 && b < nvn) out[b] = sc[j];
            }
        }
    }
}

// attention of one head of token n over the selected blocks (+ tail); writes the quantized head output.
// M3.6: the cell list of the head (selected blocks x 4 + tail) is computed once into LDS (cl), so the score and value loops have no dependent global
// load (sel -> K / V) per iteration and their independent K / V loads can be issued ahead; the arithmetic and its order are unchanged.
__device__ __forceinline__ void qsa_attn_head(const PGlobalW* G, const PLayer& Ly, int h, int n, int pos, float kq_scale, float* sc, float* qh, int* cl, float* sh) {
    const int g = h >> 3, t = M76_T, w = (t >> 5), lane = t & 31;
    const int nv = (pos + 1) >> 2;
    const int nb = (int)sload_glc(G->nsel + n);   // coherent: a plain uniform load may be served stale by the scalar cache (written by another workgroup in an earlier phase)
    const int ntail = pos + 1 - nv * 4;
    const int ncell = nb * 4 + ntail;
#if M103_MS
    const PSessKv& kv = ms_lay(G, Ly, n)->kv;   // the cell list holds the rows (vrow) of the cells: same loads below, other base
    const f16* Kc = reinterpret_cast<const f16*>(kv.K);
    const f16* Vc = reinterpret_cast<const f16*>(kv.V);
    const bool i8 = Ly.kv_i8 != 0;
    const int8_t* Kq = reinterpret_cast<const int8_t*>(kv.K);
    const int8_t* Vq = reinterpret_cast<const int8_t*>(kv.V);
    const f16* Ksc = reinterpret_cast<const f16*>(kv.Ks);
    const f16* Vsc = reinterpret_cast<const f16*>(kv.Vs);
#else
    const f16* Kc = reinterpret_cast<const f16*>(Ly.Kc);
    const f16* Vc = reinterpret_cast<const f16*>(Ly.Vc);
    const bool i8 = Ly.kv_i8 != 0;
    const int8_t* Kq = reinterpret_cast<const int8_t*>(Ly.Kc);
    const int8_t* Vq = reinterpret_cast<const int8_t*>(Ly.Vc);
    const f16* Ksc = reinterpret_cast<const f16*>(Ly.Ks);
    const f16* Vsc = reinterpret_cast<const f16*>(Ly.Vs);
#endif
    const int* sel = G->sel + (size_t)n * kSelStride;
    qh[t] = G->Qn[(size_t)n * 4096 + h * 256 + t];
#if M103_MS
    for (int c = t; c < ncell; c += 256) cl[c] = ms_vr(kv, c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4));
#else
    for (int c = t; c < ncell; c += 256) { cl[c] = c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4); KVG(4, cl[c]); }
#endif
    __syncthreads();
    float qr[8];
    for (int k = 0; k < 8; ++k) qr[k] = qh[lane * 8 + k];
#pragma unroll 4
    for (int c = w; c < ncell; c += 8) {
        const int cell = cl[c];
        float d = 0.f;
        if (i8) {
            const int8_t* kp = Kq + (size_t)cell * 512 + g * 256 + lane * 8;
            for (int k = 0; k < 8; ++k) d += qr[k] * (float)kp[k];
            d *= (float)Ksc[(size_t)cell * 2 + g];
        } else {
            const f16* kp = Kc + (size_t)cell * 512 + g * 256 + lane * 8;
            for (int k = 0; k < 8; ++k) d += qr[k] * (float)kp[k];
        }
        for (int m = 16; m > 0; m >>= 1) d += xs(d, m);
        if (lane == 0) sc[c] = d * kq_scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = t; c < ncell; c += 256) mx = fmaxf(mx, sc[c]);
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xs(mx, m));
    __syncthreads();
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    float sum = 0.f;
    for (int c = t; c < ncell; c += 256) {
        const float e = expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    __syncthreads();
    float acc = 0.f;
    if (i8) {
#pragma unroll 8
        for (int c = 0; c < ncell; ++c) {
            const int cell = cl[c];
            acc += (sc[c] * (float)Vsc[(size_t)cell * 2 + g]) * (float)Vq[(size_t)cell * 512 + g * 256 + t];
        }
    } else {
#pragma unroll 8
    for (int c = 0; c < ncell; ++c) {
        const int cell = cl[c];
        acc += sc[c] * (float)Vc[(size_t)cell * 512 + g * 256 + t];
    }
    }
    const float o = (acc * inv) * sigm(G->Qf[(size_t)n * 8192 + h * 512 + 256 + t]);
    const QW q = quant_wave(o);
    put_q(G->xq_O + (size_t)n * 2 * 4096, reinterpret_cast<XMeta*>(G->xm_O) + (size_t)n * 2 * 128, 4096, h * 256 + t, h * 8 + w, q);
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// M7.3: split-K ("flash-decoding") QSA attention. qsa_attn_head above runs one workgroup per (head, token) and walks all cells of the token
// serially (16 of 60 workgroups busy at N = 1, the V loop is one dependent chain of up to 2051 cells). Here the cells of every (token, KV group)
// are split into S chunks; a unit = (token, group, chunk) is one workgroup and computes all 8 query heads of the group, so each K / V row is
// loaded once for 8 heads. A unit writes an online-softmax partial (per head: max m, sum l, unnormalized acc[256]) to G->apart; after an
// in-phase grid barrier one wave per (token, head, 32-dim block) merges the S partials, applies the gate and quantizes (same output as before
// up to summation order). Cost: one extra grid barrier per QSA layer.
//   apart layout: unit u: ml at apart[u * 16 + h] (m) / [u * 16 + 8 + h] (l); acc at apart[kAttnMlFloats + u * 2048 + h * 256 + d].
#ifndef M73_SPLIT
#define M73_SPLIT 1      // 0: the M3.6 / M7.1 per-head attention (qsa_attn_head)
#endif
#ifndef M73_SPLIT_WIN
#define M73_SPLIT_WIN M73_SPLIT   // per kernel (A/B and fault isolation): window kernel
#endif
#ifndef M73_SPLIT_MTP
#define M73_SPLIT_MTP M73_SPLIT   // MTP draft kernel
#endif
#ifndef M73_DIAG
#define M73_DIAG 0       // timing experiments only (wrong results): 1 = no K loads, 2 = no V loads, 4 = no partial loads in the merge, 8 = no cell list loads,
                         // 16 = no unit work at all, 32 = no merge at all, 64 = every cell folded into positions 0..63
#endif
#ifndef M73_SMAX
#define M73_SMAX 32      // most chunks per (token, group); also bounded by nwg / 2. At most 32 (the merge holds one partial per lane)
#endif
#ifndef M73_MINC
#define M73_MINC 32      // smallest chunk (cells) per unit: S = min(nwg / 2, M73_SMAX, ceil(ncell / M73_MINC)), so 30 chunks per group on 60 workgroups
#endif
// M73_THR (cells below which a token uses the per-head path): defined in window_params.h, the host selects kernels with it (M7.6)
static_assert(M73_SMAX <= 32, "merge: one partial per lane");
static_assert(M73_THR <= 2080, "qsa_attn_head holds at most 2080 scores in LDS");
constexpr int kAttnTile = 144;                 // cells per LDS tile of a unit (a unit with more cells loops over tiles, online softmax)

// number of chunks of one (token, group): a function of the token's own cell count and the grid size only, NOT of the window size, so a token's
// attention is bit-identical whether it is evaluated alone or inside a window of up to 4 tokens (the window tests and exact speculative decoding need that)
__device__ __forceinline__ int qsa_split_count(int ncell, int nwg) {
    const int s = (ncell + M73_MINC - 1) / M73_MINC;
    const int smax = max(1, min(min(nwg / 2, M73_SMAX), kAttnMaxUnits / (2 * kWMax)));
    return max(1, min(s, smax));
}
// cells of token n: selected blocks x 4 + tail.
//  - qsa_ncell_max: min(nv, idx_top_blocks) x 4 + tail, a function of the position only. The split plan (per-head or split, chunks, unit bases, whether
//    the in-phase barrier runs) is built from it, so every workgroup derives the same plan (a plan from loaded data broke the grid barrier: the barrier
//    invalidates the vector caches, not the scalar cache, and a stale scalar load of nsel made workgroups disagree on the barrier count).
//  - qsa_nsel: the selected-block count the top-k actually wrote (can be below idx_top_blocks: reading stale sel entries past it gave NaN logits
//    after a KV shrink / regrow, M7.3), loaded with a coherent scalar load; it only clamps the cells of a unit.
__device__ __forceinline__ int qsa_ncell_max(const PGlobalW* G, int pos) {
    const int nv = (pos + 1) >> 2;
    return min(nv, G->idx_top_blocks) * 4 + (pos + 1 - nv * 4);
}
__device__ __forceinline__ int qsa_nsel(const PGlobalW* G, int n) { return (int)sload_glc(G->nsel + n); }

// LDS-only workgroup barrier: waits for this wave's LDS traffic, not for its global loads (__syncthreads waits vmcnt(0), so it would drain the
// V prefetch, and it also waits for stores and invalidates L0). Global data shared between waves of the unit never goes through memory here.
#ifndef M73_LDSBAR
#define M73_LDSBAR 1
#endif
__device__ __forceinline__ void lds_sync() {
    if constexpr (M73_LDSBAR) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    else __syncthreads();
}
#ifndef M73_QK
#define M73_QK 9         // cells per wave and iteration of the score step (8 x 9 = 72 >= the 69-cell chunk of 2051 cells / 30 chunks: one round trip)
#endif
#ifndef M73_PV
#define M73_PV 36        // cells per thread and batch of the P x V step (2 x 36 = 72: the whole chunk in flight, issued before the score step)
#endif
#ifndef M73_MB
#define M73_MB 32        // partials per batch of the merge (S <= 30: one round trip)
#endif
constexpr int kQkCells = M73_QK;
constexpr int kPvCells = M73_PV;
static_assert(kAttnTile % (8 * kQkCells) == 0 && kAttnTile % (2 * kPvCells) == 0, "tile = whole score / P x V batches (padded cells)");

// partial of one unit: token n (position pos), KV group g, cells [c0, c1) of the token's cell list.
// LDS (s_act, 20480 B): q [8][256] f32 8 KB | sc [kAttnTile][8] f32 | cl, vsc [kAttnTile] | alpha [8]; the P x V half-sum reuses q (8 KB) at the end.
// Loads are issued without per-load branches: the cell list is padded with the tile's first real cell up to the tile size (valid, written memory), padded cells get
// probability 0 and their scores are not stored, so every K / V load of a batch is unconditional and they all go out back to back (M7.3 stamps:
// guarded loads with an LDS wait each issued at about 0.2 us per load). int8 / F16 is a template parameter for the same reason.
#ifndef M73_DBGREC
#define M73_DBGREC 0     // debug builds: first non-finite query / K / V / partial / merge output of a launch into a record after the partials
#endif
// record: [0] type (1 query, 2 partial, 3 merge output, 4 V value, 5 K value), [1..15] ints, [16..31] floats; the host prints and clears it
__device__ __noinline__ void m73_rec(const PGlobalW* G, int type, int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, float f0, float f1, float f2, float f3) {
    int* r = reinterpret_cast<int*>(G->apart + kAttnPartFloats);
    if (atomicCAS(r, 0, type) != 0) return;
    const int iv[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
    for (int k = 0; k < 8; ++k) r[1 + k] = iv[k];
    r[9] = (int)blockIdx.x; r[10] = (int)M76_T;
    float* f = reinterpret_cast<float*>(r + 16);
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3;
    __threadfence_system();
}
__device__ __forceinline__ bool m73_bad(float x) { return !(x * 0.f == 0.f); }
template <bool I8>
__device__ __forceinline__ void qsa_attn_unit_t(const PGlobalW* G, const PLayer& Ly, int n, int g, int pos, int c0, int c1, float kq_scale, int u, char* lds, int nb4) {
    const int t = M76_T, w = t >> 5, lane = t & 31;
    const int nv = (pos + 1) >> 2;
    const int* sel = G->sel + (size_t)n * kSelStride;
    float* qs = reinterpret_cast<float*>(lds);                  // [8][256]
    float* sc = qs + 2048;                                      // [kAttnTile][8] scores, then probabilities (x V scale)
    int* cl = reinterpret_cast<int*>(sc + kAttnTile * 8);       // [kAttnTile] cell positions (the first real cell past the end)
    float* vsc = reinterpret_cast<float*>(cl + kAttnTile);      // [kAttnTile] V scale of the cell (int8) or 1
    float* alpha = vsc + kAttnTile;                             // [8] rescale factor of the running acc per head
    float* apart = G->apart;
    {   // queries of the 8 heads of the group (contiguous 2048 floats). The barrier first: the previous unit of this workgroup (long windows have
        // more units than workgroups) ends with waves 0..3 reading its P x V half-sums from the same LDS (hx), which waves 4..7 do not wait for
        lds_sync();
        const float4* qp = reinterpret_cast<const float4*>(G->Qn + (size_t)n * 4096 + g * 2048);
        float4* q4 = reinterpret_cast<float4*>(qs);
        q4[t] = qp[t];
        q4[t + 256] = qp[t + 256];
        if (M73_DBGREC) {
            const float4 x = q4[t], y = q4[t + 256];
            if (m73_bad(x.x + x.y + x.z + x.w + y.x + y.y + y.z + y.w)) m73_rec(G, 1, n, g, pos, c0, c1, t, 0, 0, x.x, x.y, y.x, y.y);
        }
    }
    const int hl = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);   // head of this lane after the reduce-scatter
    float m_run = -INFINITY, l_run = 0.f;            // wave w = head w (uniform over the lanes)
    const int dp = t & 127, ch = t >> 7;             // P x V: dims 2dp, 2dp+1 of all 8 heads, cells ch, ch + 2, ... (ch is wave-uniform)
    float acc[8][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = 0.f;
    // byte bases of this unit's rows: K / V element (cell, g * 256 + e) at cell * rowb + g * 256 * esz + e * esz
    constexpr unsigned esz = I8 ? 1u : 2u, rowb = 512u * esz;
#if M103_MS
    const PSessKv& kv = ms_lay(G, Ly, n)->kv;   // the cell list holds the rows (vrow) of the cells: same loads below, other base
    const char* Kb = reinterpret_cast<const char*>(kv.K) + (size_t)g * 256 * esz + (size_t)lane * 8 * esz;
    const char* Vb = reinterpret_cast<const char*>(kv.V) + (size_t)g * 256 * esz + (size_t)2 * dp * esz;
    const f16* Ksc = reinterpret_cast<const f16*>(kv.Ks);
    const f16* Vsc = reinterpret_cast<const f16*>(kv.Vs);
#else
    const char* Kb = reinterpret_cast<const char*>(Ly.Kc) + (size_t)g * 256 * esz + (size_t)lane * 8 * esz;
    const char* Vb = reinterpret_cast<const char*>(Ly.Vc) + (size_t)g * 256 * esz + (size_t)2 * dp * esz;
    const f16* Ksc = reinterpret_cast<const f16*>(Ly.Ks);
    const f16* Vsc = reinterpret_cast<const f16*>(Ly.Vs);
#endif
#pragma unroll 1
    for (int cs = c0; cs < c1; cs += kAttnTile) {
        const int tn = min(kAttnTile, c1 - cs);
        lds_sync();   // q stored / previous tile done with sc, cl
        // padding cell: the tile's first real cell (written, finite K / V). Position 0 is not safe: a cell the token does not attend to may be
        // unwritten or stale (KV pages remapped without zero fill), and 0 x Inf / NaN in the P x V sum gives NaN (M7.3: 32K F16 drafts broke)
#if M103_MS
        const int cpad = ms_vr(kv, (M73_DIAG & 8) ? cs : cs < nb4 ? sel[cs >> 2] * 4 + (cs & 3) : nv * 4 + (cs - nb4));
#else
        const int cpad = (M73_DIAG & 8) ? cs : cs < nb4 ? sel[cs >> 2] * 4 + (cs & 3) : nv * 4 + (cs - nb4);
#endif
        for (int i = t; i < kAttnTile; i += 256) {
            const int c = cs + i;
            int cell = cpad;
            if (i < tn) {
                cell = (M73_DIAG & 8) ? c : c < nb4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb4);
                if (M73_DIAG & 64) cell &= 63;
                KVG(4, cell);
#if M103_MS
                cell = ms_vr(kv, cell);
#endif
            }
            cl[i] = cell;
            vsc[i] = I8 ? (float)Vsc[(size_t)cell * 2 + g] : 1.0f;
        }
        lds_sync();
        if (M37_STAMP >= 3) ST(1);
        const int ntq = (tn + 8 * kQkCells - 1) / (8 * kQkCells);   // score batches of this tile
        const int ntv = (tn + 2 * kPvCells - 1) / (2 * kPvCells);   // P x V batches
        unsigned rv[kPvCells];   // first batch of V words of this thread, issued right after the first batch of K loads (lands during the score / softmax steps)
        // scores: wave w takes cells w, w + 8, ...; all K loads of a batch first, then the dot products
#pragma unroll 1
        for (int bq = 0; bq < ntq; ++bq) {
            const int i0 = bq * 8 * kQkCells + w;
            uint4 kr[kQkCells];
            float ks[kQkCells];
            int ck[kQkCells];
#pragma unroll
            for (int j = 0; j < kQkCells; ++j) ck[j] = cl[i0 + 8 * j];
#pragma unroll
            for (int j = 0; j < kQkCells; ++j) {
                const char* pk = Kb + (size_t)(unsigned)ck[j] * rowb;
                if (M73_DIAG & 1) { kr[j] = make_uint4(0u, 0u, 0u, 0u); ks[j] = 1.0f; continue; }
                if (I8) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(pk);
                    kr[j] = make_uint4(kv.x, kv.y, 0u, 0u);
                    ks[j] = (float)Ksc[(size_t)ck[j] * 2 + g];
                } else {
                    kr[j] = *reinterpret_cast<const uint4*>(pk);
                    ks[j] = 1.0f;
                }
            }
            // keep the issue order: all K loads of the batch, then (first batch) the V loads, then the arithmetic. Without the scheduling barriers the
            // compiler issued 2 K loads, waited for them behind the 36 V loads, and only then issued the other K loads (two round trips)
            __builtin_amdgcn_sched_barrier(0);
            if (bq == 0) {
                int cv[kPvCells];
#pragma unroll
                for (int j = 0; j < kPvCells; ++j) cv[j] = cl[ch + 2 * j];
#pragma unroll
                for (int j = 0; j < kPvCells; ++j) {
                    const char* pv = Vb + (size_t)(unsigned)cv[j] * rowb;
                    rv[j] = (M73_DIAG & 2) ? 0x3C003C00u : I8 ? (unsigned)*reinterpret_cast<const unsigned short*>(pv) : *reinterpret_cast<const unsigned*>(pv);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if (M37_STAMP == 4) ST(3);
            float qr[8][8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(qs + h * 256 + lane * 8);
                const float4 b = *reinterpret_cast<const float4*>(qs + h * 256 + lane * 8 + 4);
                qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w; qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
            }
#pragma unroll
            for (int j = 0; j < kQkCells; ++j) {
                float kf[8];
                if (I8) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { kf[k] = (float)(int8_t)(kr[j].x >> (8 * k)); kf[4 + k] = (float)(int8_t)(kr[j].y >> (8 * k)); }
                } else {
                    const unsigned wds[4] = {kr[j].x, kr[j].y, kr[j].z, kr[j].w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        kf[2 * k] = (float)__builtin_bit_cast(f16, (uint16_t)(wds[k] & 0xFFFFu));
                        kf[2 * k + 1] = (float)__builtin_bit_cast(f16, (uint16_t)(wds[k] >> 16));
                    }
                    if (M73_DBGREC) {
                        float sk = 0.f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) sk += kf[k];
                        if (m73_bad(sk)) m73_rec(G, 5, n, g, pos, c0, c1, ck[j], i0 + 8 * j, tn, kf[0], kf[1], 0.f, 0.f);
                    }
                }
                float v[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float sacc = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) sacc += qr[h][k] * kf[k];
                    v[h] = sacc * ks[j];
                }
                // reduce-scatter over the 32 lanes: 4 + 2 + 1 exchanges leave head hl in every lane, two more finish the sum
                const bool b16 = (lane & 16) != 0, b8 = (lane & 8) != 0, b4 = (lane & 4) != 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float snd = b16 ? v[k] : v[k + 4];
                    const float kp = b16 ? v[k + 4] : v[k];
                    v[k] = kp + xs(snd, 16);
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float snd = b8 ? v[k] : v[k + 2];
                    const float kp = b8 ? v[k + 2] : v[k];
                    v[k] = kp + xs(snd, 8);
                }
                {
                    const float snd = b4 ? v[0] : v[1];
                    const float kp = b4 ? v[1] : v[0];
                    v[0] = kp + xs(snd, 4);
                }
                v[0] += xs(v[0], 2);
                v[0] += xs(v[0], 1);
                const int i = i0 + 8 * j;
                if ((lane & 3) == 0) sc[i * 8 + hl] = i < tn ? v[0] * kq_scale : -INFINITY;   // padded cells: probability 0
                if (M37_STAMP == 4 && j == 0) ST(4);
            }
            if (M37_STAMP == 4) ST(5);
        }
        lds_sync();
        if (M37_STAMP >= 3) ST(2);
        // online softmax: wave w = head w (padded cells hold -inf: exp gives 0, they never set the max because every tile has a real cell)
        {
            const int tp = ntv * 2 * kPvCells;   // cells the P x V step reads (>= tn, padded)
            float mt = -INFINITY;
            for (int i = lane; i < tn; i += 32) mt = fmaxf(mt, sc[i * 8 + w]);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) mt = fmaxf(mt, xs(mt, m));
            const float mn = fmaxf(m_run, mt);
            const float al = expf(m_run - mn);   // m_run = -inf on the first tile: 0
            float ls = 0.f;
            for (int i = lane; i < tp; i += 32) {
                const float p = i < tn ? expf(sc[i * 8 + w] - mn) : 0.f;
                ls += p;
                sc[i * 8 + w] = p * vsc[i];
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) ls += xs(ls, m);
            l_run = l_run * al + ls;
            m_run = mn;
            if (lane == 0) alpha[w] = al;
        }
        lds_sync();
        if (M37_STAMP == 3) ST(3);
        // P x V (padded cells have p = 0 and a valid V row)
        {
            const float4 a0 = *reinterpret_cast<const float4*>(alpha), a1 = *reinterpret_cast<const float4*>(alpha + 4);
            const float al[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) { acc[k][0] *= al[k]; acc[k][1] *= al[k]; }
#pragma unroll 1
            for (int bv = 0; bv < ntv; ++bv) {
                const int i0 = bv * 2 * kPvCells + ch;
                if (bv > 0) {   // further batches (tiles longer than 2 x kPvCells cells): not pipelined
                    int cv[kPvCells];
#pragma unroll
                    for (int j = 0; j < kPvCells; ++j) cv[j] = cl[i0 + 2 * j];
#pragma unroll
                    for (int j = 0; j < kPvCells; ++j) {
                        const char* pv = Vb + (size_t)(unsigned)cv[j] * rowb;
                        rv[j] = (M73_DIAG & 2) ? 0x3C003C00u : I8 ? (unsigned)*reinterpret_cast<const unsigned short*>(pv) : *reinterpret_cast<const unsigned*>(pv);
                    }
                }
                static_assert(kPvCells % 4 == 0, "P x V groups of 4 cells");
#pragma unroll
                for (int j4 = 0; j4 < kPvCells; j4 += 4) {
                float4 pp0[4], pp1[4];   // the probabilities of 4 cells read together (one LDS wait per group, not per cell)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    pp0[q] = *reinterpret_cast<const float4*>(sc + (i0 + 2 * (j4 + q)) * 8);
                    pp1[q] = *reinterpret_cast<const float4*>(sc + (i0 + 2 * (j4 + q)) * 8 + 4);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int j = j4 + q;
                    float v0, v1;
                    if (I8) { v0 = (float)(int8_t)(rv[j] & 0xFF); v1 = (float)(int8_t)((rv[j] >> 8) & 0xFF); }
                    else { v0 = (float)__builtin_bit_cast(f16, (uint16_t)(rv[j] & 0xFFFFu)); v1 = (float)__builtin_bit_cast(f16, (uint16_t)(rv[j] >> 16)); }
                    if (M73_DBGREC && m73_bad(v0 + v1)) m73_rec(G, 4, n, g, pos, c0, c1, cl[i0 + 2 * j], i0 + 2 * j, tn, v0, v1, pp0[q].x, 0.f);
                    const float4 p0 = pp0[q], p1 = pp1[q];
                    acc[0][0] += p0.x * v0; acc[0][1] += p0.x * v1;
                    acc[1][0] += p0.y * v0; acc[1][1] += p0.y * v1;
                    acc[2][0] += p0.z * v0; acc[2][1] += p0.z * v1;
                    acc[3][0] += p0.w * v0; acc[3][1] += p0.w * v1;
                    acc[4][0] += p1.x * v0; acc[4][1] += p1.x * v1;
                    acc[5][0] += p1.y * v0; acc[5][1] += p1.y * v1;
                    acc[6][0] += p1.z * v0; acc[6][1] += p1.z * v1;
                    acc[7][0] += p1.w * v0; acc[7][1] += p1.w * v1;
                }
                }
            }
        }
    }
    // partial of the unit: the odd-cell half (ch = 1) hands its sums to the even half through LDS (q region, 8 KB)
    if (M37_STAMP == 3) { lds_sync(); ST(4); }
    if (lane == 0) { apart[u * 16 + w] = m_run; apart[u * 16 + 8 + w] = l_run; }
    if (M73_DBGREC) {
        float sa = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sa += acc[k][0] + acc[k][1];
        if (m73_bad(sa) || m73_bad(m_run) || !(l_run > 0.f)) m73_rec(G, 2, n, g, pos, c0, c1, u, w, nb4, m_run, l_run, sa, 0.f);
    }
    lds_sync();
    float2* hx = reinterpret_cast<float2*>(lds);   // [8][128] float2
    if (ch == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) hx[k * 128 + dp] = make_float2(acc[k][0], acc[k][1]);
    }
    lds_sync();
    if (ch == 0) {
        float* pa = apart + kAttnMlFloats + (size_t)u * 2048;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 o = hx[k * 128 + dp];
            *reinterpret_cast<float2*>(pa + k * 256 + 2 * dp) = make_float2(acc[k][0] + o.x, acc[k][1] + o.y);
        }
    }
}

// merge of the S partials (units u0 .. u0 + S - 1, S <= 32) of (token n, head h, 32-dim block blk) by one wave; gate, quantization and store as in
// qsa_attn_head. m and l are loaded lane-parallel (lane j: partial j), the weights w_j = exp(m_j - M) computed once per lane and broadcast with readlane;
// all acc loads of the wave are issued together (index clamped, masked by w = 0). `gate` = Qf gate value, loaded before the barrier (Qf is not written in this phase).
__device__ __forceinline__ void qsa_attn_merge(const float* apart, int8_t* xq_O, XMeta* xm_O, int n, int h, int blk, int u0, int S, float gate) {
    const int lane = M76_T & 31;
    const int hh = h & 7;
    const int d = blk * 32 + lane;
    const int ul = u0 + min(lane, S - 1);
    float aj[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) aj[k] = (M73_DIAG & 4) ? 0.01f : apart[kAttnMlFloats + (size_t)(u0 + min(k, S - 1)) * 2048 + hh * 256 + d];
    float mj = (M73_DIAG & 4) ? 0.f : apart[ul * 16 + hh];
    const float lj = (M73_DIAG & 4) ? 1.f : apart[ul * 16 + 8 + hh];
    if (M37_STAMP == 3) { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); ST(6); }   // diagnostic: merge loads landed (WG 0, wave 0)
    if (lane >= S) mj = -INFINITY;   // past S; empty chunks have m = -inf (their l / acc are not written)
    float M = mj;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) M = fmaxf(M, xs(M, m));
    const float wj = mj == -INFINITY ? 0.f : expf(mj - M);
    float L = wj * (mj == -INFINITY ? 0.f : lj);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) L += xs(L, m);
    float A = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float wk = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wj), k));
        A += wk != 0.f ? wk * aj[k] : 0.f;
    }
    const float o = (A / L) * sigm(gate);
    if (M73_DBGREC && m73_bad(o)) {
        int* r = reinterpret_cast<int*>(const_cast<float*>(apart) + kAttnPartFloats);
        if (atomicCAS(r, 0, 3) == 0) { r[1] = n; r[2] = h; r[3] = blk; r[4] = u0; r[5] = S; r[6] = lane; float* f = reinterpret_cast<float*>(r + 16); f[0] = M; f[1] = L; f[2] = A; f[3] = gate; __threadfence_system(); }
    }
    const QW q = quant_wave(o);
    put_q(xq_O + (size_t)n * 2 * 4096, xm_O + (size_t)n * 2 * 128, 4096, h * 256 + d, h * 8 + blk, q);
}

// the whole attention phase of ntok tokens (positions pos0 ..): units, in-phase grid barrier, merge. Returns false when the barrier aborted.
// Units of token n: [ub[n], ub[n] + 2 * S_n), group g's chunk j is unit ub[n] + g * S_n + j.
// Split plan of the window (a function of the positions only): chunks per (token, group) sn[n] (0: the token uses the per-head path), first unit ub[n]
// M10.3: position of window token n (M103_MS: from the token table of the pass)
#if M103_MS
#define WPOS_(p0, n) ms_pos(n)
#else
#define WPOS_(p0, n) ((p0) + (n))
#endif
struct AttnPlan {
    int ub[kWMax + 1], sn[kWMax], nc[kWMax];
};
__device__ __forceinline__ void qsa_attn_plan(const PGlobalW* G, int ntok, int pos0, int nwg, AttnPlan& P) {
    P.ub[0] = 0;
#pragma unroll
    for (int n = 0; n < kWMax; ++n) {
        P.nc[n] = n < ntok ? qsa_ncell_max(G, WPOS_(pos0, n)) : 0;   // plan: positions only
        P.sn[n] = n < ntok && P.nc[n] >= M73_THR ? qsa_split_count(P.nc[n], nwg) : 0;   // 0: this token runs the per-head path
        P.ub[n + 1] = P.ub[n] + 2 * P.sn[n];
    }
}

// The two halves are separate, NOT inlined functions: inlined into the persistent kernel their register demand (scores of 8 heads, 36 V words in
// flight, acc[8][2]) raised the spills of the whole kernel (decode_window_n1: VGPR spills 52 -> 110, scratch 200 -> 432 B), and the values live across
// the layer loop were then reloaded in every phase (M7.3: every other phase 3-13 % slower, short prompts -5.4 %).
// First half: the split units, then the (token, head) jobs of the per-head path for the tokens with fewer than M73_THR cells.
__device__ __forceinline__ void qsa_attn_units_b(const PGlobalW* G, const PLayer* Lp, int ntok, int pos0, float kq_scale) {
    const PLayer& Ly = *Lp;
    const int wg = blockIdx.x, nwg = gridDim.x;
    float* apart = G->apart;
    const int i8 = Ly.kv_i8;
    AttnPlan P;
    qsa_attn_plan(G, ntok, pos0, nwg, P);
    const int units = P.ub[ntok];
    // selected cells (x 4 blocks) of the split tokens, loaded once per phase (one coherent load per unit raised the spills of decode_window_n1: 55 -> 92)
    int ns4[kWMax];
#pragma unroll
    for (int k = 0; k < kWMax; ++k) ns4[k] = k < ntok && P.sn[k] ? qsa_nsel(G, k) * 4 : 0;
    if (M37_STAMP >= 3) ST(0);
    for (int u = wg; u < units + ntok * 16; u += nwg) {
        if (u >= units) {
            const int n = (u - units) >> 4, h = (u - units) & 15;
            int split = P.sn[0];
#pragma unroll
            for (int q = 1; q < kWMax; ++q)
                if (q == n) split = P.sn[q];
            if (split) continue;
            // LDS: qh / cl lie above the 8 KB a previous unit's last readers (hx) may still use; sc is written after the first __syncthreads
            float* sc = reinterpret_cast<float*>(s_act);
            float* qh = sc + 2080;
            qsa_attn_head(G, Ly, h, n, WPOS_(pos0, n), kq_scale, sc, qh, reinterpret_cast<int*>(qh + 256), s_red);
            continue;
        }
        int n = 0, Sn = P.sn[0], b = 0, ncn = P.nc[0], nsel4 = ns4[0];   // selects with constant indices (no dynamically indexed private arrays)
#pragma unroll
        for (int k = 1; k < kWMax; ++k)
            if (k < ntok && u >= P.ub[k]) { n = k; Sn = P.sn[k]; b = P.ub[k]; ncn = P.nc[k]; nsel4 = ns4[k]; }
        const int r = u - b;
        const int g = r >= Sn ? 1 : 0, j = r - g * Sn;
        const int chunk = (ncn + Sn - 1) / Sn;   // plan from the position (ncn = qsa_ncell_max)
        const int nv = (WPOS_(pos0, n) + 1) >> 2;
        const int nb4 = nsel4;
        const int nact = nb4 + (WPOS_(pos0, n) + 1 - nv * 4);   // cells actually selected (<= ncn): later chunks may be empty
        const int c0 = j * chunk, c1 = min(nact, c0 + chunk);
        if (c0 >= c1) {
            if (M76_T < 8) apart[u * 16 + M76_T] = -INFINITY;
            continue;
        }
        if (!(M73_DIAG & 16)) {
            if (i8) qsa_attn_unit_t<true>(G, Ly, n, g, WPOS_(pos0, n), c0, c1, kq_scale, u, s_act, nb4);
            else qsa_attn_unit_t<false>(G, Ly, n, g, WPOS_(pos0, n), c0, c1, kq_scale, u, s_act, nb4);
        }
    }
}
// Second half (after the in-phase grid barrier): one wave per (token, head, 32-dim block) of the split tokens merges their partials.
// job jb runs on workgroup jb % nwg, wave jb / nwg (round robin over the workgroups first: the merge reads are spread over all CUs)
__device__ __forceinline__ void qsa_attn_merges_b(const PGlobalW* G, int ntok, int pos0) {
    const int wg = blockIdx.x, nwg = gridDim.x;
    const float* apart = G->apart;
    const float* Qf = G->Qf;
    int8_t* xq_O = G->xq_O;
    XMeta* xm_O = reinterpret_cast<XMeta*>(G->xm_O);
    AttnPlan P;
    qsa_attn_plan(G, ntok, pos0, nwg, P);
    if (M37_STAMP == 3) ST(5);
    const int nW = nwg * 8;
    for (int jb = (M76_T >> 5) * nwg + wg; !(M73_DIAG & 32) && jb < ntok * 128; jb += nW) {
        const int n = jb >> 7, h = (jb >> 3) & 15;
        int Sn = P.sn[0], b = 0;
#pragma unroll
        for (int q = 1; q < kWMax; ++q)
            if (q == n) { Sn = P.sn[q]; b = P.ub[q]; }
        if (Sn == 0) continue;   // per-head token: its output is already stored
        const float gate = Qf[(size_t)n * 8192 + h * 512 + 256 + (jb & 7) * 32 + (M76_T & 31)];
        qsa_attn_merge(apart, xq_O, xm_O, n, h, jb & 7, b + (h >> 3) * Sn, Sn, gate);
    }
    if (M37_STAMP == 3) { lds_sync(); ST(7); }
}
__device__ __attribute__((noinline)) void qsa_attn_units(const PGlobalW* G, const PLayer* Lp, int ntok, int pos0, float kq_scale) { qsa_attn_units_b(G, Lp, ntok, pos0, kq_scale); }
__device__ __attribute__((noinline)) void qsa_attn_merges(const PGlobalW* G, int ntok, int pos0) { qsa_attn_merges_b(G, ntok, pos0); }
// the whole attention phase of ntok tokens (positions pos0 ..). Units of token n: [ub[n], ub[n] + 2 * S_n), group g's chunk j is unit ub[n] + g * S_n + j.
// Returns false when the barrier aborted.
// NOINL: call the two halves (decode_window_n1, decode_mtp) or inline them (decode_window_n2..n4: there the calls raised the spills of the
// whole kernel instead, VGPR spill count 218..232 -> 1522..2014, and speculative decoding of short prompts lost 14.6 %)
template <bool NOINL>
__device__ __forceinline__ bool qsa_attn_split(const PGlobalW* G, const PLayer& Ly, int ntok, int pos0, float kq_scale, Sync& S) {
    if constexpr (NOINL) qsa_attn_units(G, &Ly, ntok, pos0, kq_scale);
    else qsa_attn_units_b(G, &Ly, ntok, pos0, kq_scale);
    bool any = false;   // a split token in the window (uniform over the grid): partials to merge after an in-phase barrier
#pragma unroll
    for (int n = 0; n < kWMax; ++n) any |= n < ntok && qsa_ncell_max(G, WPOS_(pos0, n)) >= M73_THR;
    if (!any) return true;
    if (!gsync(S)) return false;
    if constexpr (NOINL) qsa_attn_merges(G, ntok, pos0);
    else qsa_attn_merges_b(G, ntok, pos0);
    return true;
}

// ---------------------------------------------------------------------------------------------
// PLE (spec 3.3)
__constant__ int8_t kv_iq4nl_p[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void ple_dequant(const PGlobalW* G, int n) {
    const int t = M76_T;
    float* Eg = G->ple_eg + (size_t)n * kE;
    for (int m2 = 0; m2 < 8; ++m2) {
        const int idx = t + 256 * m2;
        const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
        const uint8_t* b = G->eng_dev + ((size_t)n * 16 + h) * G->engram_row_bytes + blk * 18;
        const uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        const float d = (float)__builtin_bit_cast(f16, dh);
        const uint8_t q = b[2 + (jj & 15)];
        const int nib = jj < 16 ? (q & 15) : (q >> 4);
        Eg[idx] = d * (float)kv_iq4nl_p[nib];
    }
}
#if M121_VAR
// M12.1: engram rows in IQ4_NL or Q4_1 (PGlobalW::engram_type, a ggml type id the host has checked); the F32 values go to ple_eg (BF16 projections) and, two-term
// quantized like every other activation, to xq_a / xm_a (quantized projections). xq_a is free here: the layer's own activations are written by the A2 phase
// that follows, those of the previous layer were last read by its gate/up phase.
__device__ __forceinline__ void ple_dequant_var(const PGlobalW* G, int n) {
    const int t = M76_T, w = t >> 5;
    const bool q41 = G->engram_type == 3;
    const int bb = q41 ? 20 : 18;
    float* Eg = G->ple_eg + (size_t)n * kE;
    float v[8];
#pragma unroll
    for (int m2 = 0; m2 < 8; ++m2) {
        const int idx = t + 256 * m2;
        const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
        const uint8_t* b = G->eng_dev + ((size_t)n * 16 + h) * G->engram_row_bytes + blk * bb;
        const float d = (float)__builtin_bit_cast(f16, (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8)));
        const uint8_t q = b[bb - 16 + (jj & 15)];
        const int nib = jj < 16 ? (q & 15) : (q >> 4);
        if (q41) v[m2] = (float)nib * d + (float)__builtin_bit_cast(f16, (uint16_t)((uint16_t)b[2] | ((uint16_t)b[3] << 8)));
        else v[m2] = d * (float)kv_iq4nl_p[nib];
        Eg[idx] = v[m2];
    }
    QW qq[8];
    quant_wave_n<8>(v, qq);
    int8_t* xq = G->xq_a + (size_t)n * 2 * kE;
    XMeta* xm = reinterpret_cast<XMeta*>(G->xm_a) + (size_t)n * 2 * (kE / 32);
#pragma unroll
    for (int m2 = 0; m2 < 8; ++m2) put_q(xq, xm, kE, t + 256 * m2, m2 * 8 + w, qq[m2]);
}
#endif
__device__ __forceinline__ void ple_inject_stream(const PGlobalW* G, const PLayer& Ly, int s, int n, int pos0, int pend, int cur, float* sh) {
    constexpr int PER = 8, HD = 8192;
    const int t = M76_T;
    const float eps = G->rms_eps;
    const float* Hsrc = G->Hb + ((size_t)cur * kWMax + n) * kHD;
    float* Hdst = G->Hb + ((size_t)(cur ^ 1) * kWMax + n) * kHD;
    float hr[PER];
    load_stream(G, pend, n, Hsrc, s, hr);
    float kr[PER];
    float sk = 0.f, sq = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        kr[m] = G->ple_key_out[(size_t)n * HD + s * kE + i];
        sk += kr[m] * kr[m];
        sq += hr[m] * hr[m];
    }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    const float ks = 1.0f / sqrtf(sk / (float)kE + eps), qs = 1.0f / sqrtf(sq / (float)kE + eps);
    float dot = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        const float Kn = kr[m] * ks * Ly.ple_nk[s * kE + i];
        const float Qn = hr[m] * qs * Ly.ple_nq[s * kE + i];
        dot += Kn * Qn;
    }
    dot = block_sum(dot, sh);
    const float scv = dot * (1.0f / sqrtf((float)kE));
    const float mag = sqrtf(fmaxf(fabsf(scv), 1e-6f));
    const float sgv = scv > 0.f ? 1.f : (scv < 0.f ? -1.f : 0.f);
    const float gate = sigm(sgv * mag);
    float g[PER];
    float sg2 = 0.f;
    for (int m = 0; m < PER; ++m) {
        g[m] = G->ple_val_out[(size_t)n * kE + t + 256 * m] * gate;
        sg2 += g[m] * g[m];
    }
    sg2 = block_sum(sg2, sh);
    const float gs = 1.0f / sqrtf(sg2 / (float)kE + eps);
#if M103_MS
    const PSessDesc* sd = ms_desc(n);
    const float* hin = sd->ple_hist + (size_t)((ms_pos(n) + sd->R - 1) % sd->R) * kHistSlot;
    float* hout = sd->ple_hist + (size_t)(ms_pos(n) % sd->R) * kHistSlot;
#else
    const float* hin = G->ple_hist + (size_t)((pos0 + n + kRing - 1) % kRing) * kHistSlot;
    float* hout = G->ple_hist + (size_t)((pos0 + n) % kRing) * kHistSlot;
#endif
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m, ch = s * kE + i;
        const float Nn = g[m] * gs * Ly.ple_nc[ch];
        float sum = 0.f;
        sum += Ly.ple_conv[ch * 4 + 0] * hin[0 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 1] * hin[3 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 2] * hin[6 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 3] * Nn;
        Hdst[s * kE + i] = hr[m] + (g[m] + silu_f(sum));
        for (int j = 0; j < 8; ++j) hout[j * HD + ch] = hin[(j + 1) * HD + ch];
        hout[8 * HD + ch] = Nn;
    }
}

// ---------------------------------------------------------------------------------------------
// MoE
struct SwigluEpN {
    float* h;
    int rows, ntok;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[2]) const {
        if (row < rows && n < ntok) {
            const float g = v[0];
            h[(size_t)n * 512 + row] = g / (1.f + expf(-g)) * v[1];
        }
    }
};
struct DnEpN {
    float* pr;      // LDS [u][NT][8] for this expert u
    int row0, ntok, nt;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { if (n < ntok) pr[n * 8 + (row - row0)] = v[0]; }
};

struct DnEpW {   // M3.9: partial sums of one expert, 32 rows of a tile: pr[n * 32 + (row - row0)]
    float* pr;
    int row0, ntok, rows;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { if (n < ntok && row < rows) pr[n * 32 + (row - row0)] = v[0]; }
};

// token mask of union expert u (wave-uniform): all tokens when the instantiation does not use masks
template <int NT>
__device__ __forceinline__ unsigned umask_of(int u) { return NT >= M36_MASK_MINN ? (unsigned)__builtin_amdgcn_readfirstlane(s_umask[u]) : 0xFu; }

template <class TGU>
__device__ __forceinline__ void tab_init_if(int& cur, int id, char* tab) {
    if constexpr (TGU::LDS_BYTES > 0) {
        if (cur != id) {   // one shared slot: re-filled only when the policy changes
            __syncthreads();
            TGU::init_lds(tab);
            __syncthreads();
            cur = id;
        }
    }
}

// One expert table entry. The table changes between passes, so the loads are atomic: they do not come from a cache line of an earlier pass. In cache mode every pointer is checked: one outside
// the host store and the arena is not followed but counted in ctl->bad_ptr, which the host reports as an error after the pass, and the host copy of the expert is read instead.
__device__ __forceinline__ PExpert ld_expert(const PGlobalW* G, const PLayer* Ly, int id) {
    const unsigned long long* e = reinterpret_cast<const unsigned long long*>(Ly->experts + id);
    unsigned long long v[3];
    v[0] = __hip_atomic_load(e + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    v[1] = __hip_atomic_load(e + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    v[2] = __hip_atomic_load(e + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const PCacheRng* r = Ly->xrng;
    if (r && r->host_lo) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const bool ok = (v[k] >= r->host_lo && v[k] < r->host_hi) || (v[k] >= r->arena_lo && v[k] < r->arena_hi);
            if (!ok) {
                const unsigned long long bad = v[k];
                v[k] = r->host_lo + (unsigned long long)id * r->stride + r->off[k];
                atomicAdd(&G->ctl->bad_ptr, 1u);
                G->ctl->bad_blk = (unsigned)Ly->blk; G->ctl->bad_id = (unsigned)id; G->ctl->bad_k = (unsigned)k; G->ctl->bad_val = bad;
            }
        }
    }
    PExpert x;
    x.gate = (const void PK_AS*)(v[0]);
    x.up = (const void PK_AS*)(v[1]);
    x.down = (const void PK_AS*)(v[2]);
    return x;
}

// union of the experts selected by the window (first occurrence order over (token, rank)): s_uid[u], s_umap[n * 8 + k], s_U
__device__ __forceinline__ void build_union(const PGlobalW* G, int ntok, const PLayer* Ly = nullptr) {
    if (M76_TM < 32) {
        const int l = M76_TM;
        const bool act = l < ntok * 8;
        const int id = act ? G->ids[l] : -1 - l;
        int f = l;
        for (int l2 = 0; l2 < 32; ++l2) {
            const int o = __shfl(id, l2, 32);
            if (l2 < f && o == id) f = l2;
        }
        const bool first = f == l && act;
        const unsigned m = (unsigned)__ballot(first);
        if (act) {
            const int idx = __popc(m & ((1u << f) - 1u));
            s_umap[l] = idx;
            if (first) s_uid[idx] = id;
        }
        if (l == 0) s_U = __popc(m);
    }
    __syncthreads();
    if ((int)M76_TM < s_U) {
        unsigned mk = 0;
        for (int l = 0; l < ntok * 8; ++l) mk |= s_umap[l] == (int)M76_TM ? 1u << (l >> 3) : 0u;
        s_umask[M76_TM] = mk;
        if (Ly) s_eptr[M76_TM] = ld_expert(G, Ly, s_uid[M76_TM]);
    }
    __syncthreads();
    ST78(3);
}

// M7.20: the first wave constructs the union and snapshots its expert pointers
// in one pass. Publish the same map, masks and count as build_union.
__device__ __forceinline__ void build_union_ballot(const PGlobalW* G, int ntok, const PLayer* Ly) {
    static_assert(kMaxU <= 32, "one wave must cover every route");
    if (M76_TM < 32) {
        const int l = M76_TM;
        const bool act = l < ntok * 8;
        const int id = act ? G->ids[l] : -1 - l;
        // Intersect the lanes that agree on each bit of the 256-way router ID.
        // Each live lane includes itself. Only live lanes use the first index.
        unsigned peers = (unsigned)__ballot(act);
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            const bool set = (id >> bit) & 1;
            const unsigned ones = (unsigned)__ballot(set);
            peers &= set ? ones : ~ones;
        }
        const int f = __ffs(peers) - 1;
        const bool first = f == l && act;
        // Rank first occurrences in route order, as in build_union.
        const unsigned m = (unsigned)__ballot(first);
        if (act) {
            const int idx = __popc(m & ((1u << f) - 1u));
            s_umap[l] = idx;
            if (first) {
                s_uid[idx] = id;
                // Each byte represents the eight routes of one token.
                unsigned mk = 0;
#pragma unroll
                for (int n = 0; n < kWMax; ++n) if (peers & (255u << (8 * n))) mk |= 1u << n;
                s_umask[idx] = mk;
                if (Ly) s_eptr[idx] = ld_expert(G, Ly, id);
            }
        }
        if (l == 0) s_U = __popc(m);
    }
    __syncthreads();
    ST78(3);
}

struct GuTF {
    const PExpert* ex; float* h; int tpp, rpt, ntok;
    __device__ __forceinline__ void desc(int t, const uint8_t* (&wb)[2], int& row0) const {
        const int u = t / tpp;
        wb[0] = (const uint8_t*)ex[u].gate;
        wb[1] = (const uint8_t*)ex[u].up;
        row0 = (t - u * tpp) * rpt;
    }
    __device__ __forceinline__ SwigluEpN make_ep(int t) const { return SwigluEpN{h + (size_t)(t / tpp) * kWMax * 512, 512, ntok}; }
    __device__ __forceinline__ unsigned mask(int t) const { return M36_MASK_MINN <= 2 ? __builtin_amdgcn_readfirstlane(s_umask[t / tpp]) : 0xFu; }
};
// M3.8 probe (D5): the tile order a fused-GQ gate/up phase would need: a workgroup owns groups of 4 consecutive 8-row tiles (32 rows of one expert, i.e. one
// quantisation block of the hidden vector), groups are dealt round-robin. Same tile code and epilogue as GuTF; only the order and the number of rounds differ.
struct GuTFG {
    const PExpert* ex; float* h; int tpp, rpt, ntok, wg, nwg;
    __device__ __forceinline__ int tile_of(int i) const { return ((wg + (i >> 2) * nwg) << 2) | (i & 3); }
    __device__ __forceinline__ void desc(int i, const uint8_t* (&wb)[2], int& row0) const {
        const int t = tile_of(i), u = t / tpp;
        wb[0] = (const uint8_t*)ex[u].gate;
        wb[1] = (const uint8_t*)ex[u].up;
        row0 = (t - u * tpp) * rpt;
    }
    __device__ __forceinline__ SwigluEpN make_ep(int i) const { return SwigluEpN{h + (size_t)(tile_of(i) / tpp) * kWMax * 512, 512, ntok}; }
    __device__ __forceinline__ unsigned mask(int i) const { return M36_MASK_MINN <= 2 ? __builtin_amdgcn_readfirstlane(s_umask[tile_of(i) / tpp]) : 0xFu; }
};
template <class TGU, int NT, int RPW, bool GRP = false>
__device__ __forceinline__ void moe_gu_run(const PGlobalW* G, const PLayer& Ly, const char* tab, int ntok, int U) {
    constexpr int ROWS = 512, COLS = 2048;
    if (M37_STAMP == 1) ST(2);
    const int ll = lrow_of<TGU>(COLS);
    const int rpt = 8 * (32 >> ll) * RPW;
    const int tpp = ROWS / rpt;
    const size_t rb = (size_t)(COLS / TGU::BE) * TGU::BB;
    const int8_t* xq = G->xq_a;
    const XMeta* xm = (const XMeta*)G->xm_a;
    if (MAAVO_XLDS && MAAVO_V2 >= 2) {
        stage_x(xq, xm, COLS, 2 * ntok);
        xq = reinterpret_cast<const int8_t*>(s_x);
        xm = reinterpret_cast<const XMeta*>(s_x + xq_bytes(COLS, 2 * ntok));
    }
    constexpr int NPG = NT == 1 ? 3 : NT == 2 ? 4 : 6;
    unsigned pfv[NPG];
    if constexpr ((M37_FLOOD & 1) != 0) {
        const int ntl = (U * tpp - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;   // tiles of this workgroup
        const size_t tb = (size_t)rpt * rb;
        const int ml = (int)((tb + 127) / 128) + 1;
        const int bx = blockIdx.x, gx = gridDim.x;
        pf_flood<NPG>(pfv, ntl > 0 ? ntl * 2 : 0, ml, [&](int sg) {
            const int tile = bx + (sg >> 1) * gx;
            const int u = tile / tpp, rt = tile - u * tpp;
            const PExpert e = s_eptr[u < U ? u : 0];
            return reinterpret_cast<const char*>((sg & 1) ? e.up : e.gate) + (size_t)rt * tb;
        });
    }
    if (M37_STAMP == 1) ST(3);
    if constexpr (!GRP && (M39_WMMA & 1) && NT >= M39_MINN_GU) {
        // M3.9: one wave owns a 32-row group of one expert (gate and up together); tasks are dealt over all waves of the grid, workgroup index fastest
        constexpr int NGRP = ROWS / 32;
        const int wv = (int)(M76_TM >> 5), nwg = (int)gridDim.x;
        for (int tk = wv * nwg + (int)blockIdx.x; tk < U * NGRP; tk += 8 * nwg) {
            const int u = tk / NGRP, rg = tk - u * NGRP;
            const PExpert ep = s_eptr[u];
            const uint8_t* wb[2] = {(const uint8_t*)ep.gate, (const uint8_t*)ep.up};
            SwigluEpN e{G->moe_h + (size_t)u * kWMax * 512, ROWS, ntok};
            wmma_rowgroup<TGU, NT, 2, COLS>(wb, xq, xm, ntok, ROWS, rg * 32, tab, e);
        }
    } else if constexpr (GRP) {
        // groups of 4 tiles: tpp is a multiple of 4 (checked by the 8-row tile / 512-row expert shape), the number of groups is U * tpp / 4
        const int ngroups = U * tpp / 4;
        const int mine = ((int)blockIdx.x < ngroups) ? ((ngroups - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x) : 0;
        GuTFG tf{s_eptr, G->moe_h, tpp, rpt, ntok, (int)blockIdx.x, (int)gridDim.x};
        gemv_pipe<TGU, NT, RPW, 2, kChOf<TGU>>(tf, 0, mine * 4, 1, rb, xq, xm, COLS, ntok, ROWS, ll, tab);
    } else if constexpr (MAAVO_V2 >= 2 && NT <= MAAVO_PIPE_GU_MAXN) {
        GuTF tf{s_eptr, G->moe_h, tpp, rpt, ntok};
        if constexpr (M37_GU_DEP == 2) gemv_pipe<TGU, NT, RPW, 2, kChOf<TGU>>(tf, (int)blockIdx.x, U * tpp, (int)gridDim.x, rb, xq, xm, COLS, ntok, ROWS, ll, tab);
        else gemv_pipe_d<TGU, NT, RPW, 2, kChOf<TGU>, GuTF, M37_GU_DEP>(tf, (int)blockIdx.x, U * tpp, (int)gridDim.x, rb, xq, xm, COLS, ntok, ROWS, ll, tab);
    } else {
        for (int tile = blockIdx.x; tile < U * tpp; tile += gridDim.x) {
            const int u = tile / tpp, rt = tile % tpp;
            const PExpert ep = s_eptr[u];   // the snapshot taken (atomically, range-checked) by build_union of this layer
            const uint8_t* wb[2] = {(const uint8_t*)ep.gate, (const uint8_t*)ep.up};
            SwigluEpN e{G->moe_h + (size_t)u * kWMax * 512, ROWS, ntok};
            WGEMV(TGU, NT, RPW, 2, (wb, rb, xq, xm, COLS, ntok, ROWS, ll, 2, rt * rpt, tab, e, IdentityRemap(), -1, umask_of<NT>(u)));
        }
    }
    if (M37_STAMP == 1) ST(4);
    if constexpr ((M37_FLOOD & 1) != 0) pf_sink<NPG>(pfv);
}
template <class TD, int NT, int RPW>
__device__ __forceinline__ void moe_dn_run(const PGlobalW* G, const PLayer& Ly, const char* tab, int ntok, int U, float* pr) {
    constexpr int ROWS = 2048, COLS = 512;
    if (M37_STAMP == 2) ST(2);
    const int ll = lrow_of<TD>(COLS);
    const int rpt = (32 >> ll) * RPW;   // rows per tile = rows per wave (every wave works on another expert)
    const size_t rb = (size_t)(COLS / TD::BE) * TD::BB;
    const int w = (M76_TM >> 5);
    constexpr int NPD = NT == 1 ? 2 : NT == 2 ? 3 : 4;
    unsigned pfv[NPD];
    if constexpr ((M37_FLOOD & 2) != 0) {
        const int ntl = ((ROWS / rpt) - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
        const size_t tb = (size_t)rpt * rb;
        const int ml = (int)((tb + 127) / 128) + 1;
        const int bx = blockIdx.x, gx = gridDim.x;
        pf_flood<NPD>(pfv, ntl > 0 ? ntl * U : 0, ml, [&](int sg) {
            const int j = sg / U, u = sg - j * U;
            return reinterpret_cast<const char*>(s_eptr[u].down) + (size_t)(bx + j * gx) * tb;
        });
    }
    if constexpr ((M39_WMMA & 4) && NT >= M39_MINN_DN) {
        // M3.9: a tile is 32 rows of all U experts; wave w takes the experts w, w + 8, ... (one WMMA row group of 32 rows each)
        for (int tile = blockIdx.x; tile < ROWS / 32; tile += gridDim.x) {
            const int row0 = tile * 32;
            for (int u = w; u < U; u += 8) {
                const PExpert ep = s_eptr[u];
                const uint8_t* wb[1] = {(const uint8_t*)ep.down};
                DnEpW e{pr + (size_t)u * NT * 32, row0, ntok, ROWS};
                wmma_rowgroup<TD, NT, 1, COLS>(wb, G->xq_hq + (size_t)u * kWMax * 2 * 512, (const XMeta*)G->xm_hq + (size_t)u * kWMax * 2 * 16, ntok, ROWS, row0, tab, e);
            }
            __syncthreads();
            const int n = M76_TM >> 5, r = M76_TM & 31;
            if (n < ntok) {
                float acc = 0.f;
                for (int k = 0; k < 8; ++k) acc += G->wts[n * 8 + k] * pr[(s_umap[n * 8 + k] * NT + n) * 32 + r];
                G->routed[(size_t)n * kE + row0 + r] = acc;
            }
            __syncthreads();
        }
    } else
#ifdef M717_SPEC_ONLY
    if constexpr (NT == 4) {
        // M7.19: 256 tiles on the default 60 workgroups give four or five tiles
        // per workgroup. All five fit in the activation buffer, even for NT=4.
        constexpr int tiles = 5;
        constexpr int stride = kMaxU * NT * 8;
        static_assert(tiles * stride * sizeof(float) <= kXStage);
        const int gx = gridDim.x;
        for (int base = blockIdx.x; base < ROWS / rpt; base += tiles * gx) {
            int count = 1;
#pragma unroll
            for (int j = 1; j < tiles; ++j) count += base + j * gx < ROWS / rpt;

            // Interleave (tile, expert) pairs across waves. Carry the expert
            // index into the next tile so waves can proceed without waiting.
            // A short union uses only its first U waves.
            for (int j = 0, u = w; j < count && u < U; ) {
                const int row0 = (base + j * gx) * rpt;
                const PExpert ep = s_eptr[u];
                const uint8_t* wb[1] = {(const uint8_t*)ep.down};
                DnEpN e{pr + j * stride + u * NT * 8, row0, ntok, NT};
                WGEMV(TD, NT, RPW, 1, (wb, rb, G->xq_hq + (size_t)u * kWMax * 2 * 512, (const XMeta*)G->xm_hq + (size_t)u * kWMax * 2 * 16, COLS, ntok, ROWS, ll, 2, row0,
                                       tab, e, IdentityRemap(), 0, umask_of<NT>(u)));
                u += min(U, 8);
                if (u >= U) { u -= U; ++j; }
            }
            __syncthreads();
            // One wave combines each tile in the original router order.
            const int j = M76_TM >> 5, n = (M76_TM >> 3) & 3, r = M76_TM & 7;
            if (j < count && n < ntok && r < rpt) {
                float acc = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) acc += G->wts[n * 8 + k] * pr[j * stride + (s_umap[n * 8 + k] * NT + n) * 8 + r];
                G->routed[(size_t)n * kE + (base + j * gx) * rpt + r] = acc;
            }
            __syncthreads();
        }
    } else
#endif
    for (int tile = blockIdx.x; tile < ROWS / rpt; tile += gridDim.x) {
        const int row0 = tile * rpt;
        for (int u = w; u < U; u += 8) {
            const PExpert ep = s_eptr[u];   // the snapshot taken (atomically, range-checked) by build_union of this layer
            const uint8_t* wb[1] = {(const uint8_t*)ep.down};
            DnEpN e{pr + u * NT * 8, row0, ntok, NT};
            WGEMV(TD, NT, RPW, 1, (wb, rb, G->xq_hq + (size_t)u * kWMax * 2 * 512, (const XMeta*)G->xm_hq + (size_t)u * kWMax * 2 * 16, COLS, ntok, ROWS, ll, 2, row0,
                                   tab, e, IdentityRemap(), 0, umask_of<NT>(u)));
        }
        __syncthreads();
        const int n = M76_TM >> 3, r = M76_TM & 7;
        if (n < ntok && r < rpt) {
            float acc = 0.f;
            for (int k = 0; k < 8; ++k) acc += G->wts[n * 8 + k] * pr[(s_umap[n * 8 + k] * NT + n) * 8 + r];
            G->routed[(size_t)n * kE + row0 + r] = acc;
        }
        __syncthreads();
    }
    if (M37_STAMP == 2) ST(3);
    if constexpr ((M37_FLOOD & 2) != 0) pf_sink<NPD>(pfv);
}

// Router softmax + top-8 selection of one token (same arithmetic as moe_route_k; the 8 sequential argmax rounds are replaced by a
// rank count, which selects the same experts in the same order). Publishes ids / weights of the token.
__device__ __forceinline__ void moe_top8(const PGlobalW* G, int n, float* sh, int PK_AS * log = nullptr) {
    const int t = M76_T, w = (t >> 5), lane = t & 31;
    const float l = G->rlog[(size_t)n * 256 + t];
    float mx = l;
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xs(mx, m));
    __syncthreads();
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    const float e = expf(l - mx);
    const float sum = block_sum(e, sh);
    const float p = e * (1.0f / sum);
    s_pv[t] = p;
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < 256; ++j) {
        const float pj = s_pv[j];
        rank += (pj > p || (pj == p && j < t)) ? 1 : 0;
    }
    if (rank < 8) {
        s_ids[rank] = t;
        s_wr[rank] = p;
    }
    __syncthreads();
    if (t == 0) {
        double s = 0.0;
        for (int r = 0; r < 8; ++r) s += (double)s_wr[r];
        const float sf = fmaxf((float)s, 6.103515625e-5f);
        for (int r = 0; r < 8; ++r) s_wts[r] = s_wr[r] / sf;
    }
    __syncthreads();
    if (t < 8) { G->ids[n * 8 + t] = s_ids[t]; G->wts[n * 8 + t] = s_wts[t]; if (log) log[t] = s_ids[t]; }
}

