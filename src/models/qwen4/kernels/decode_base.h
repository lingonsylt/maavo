// Common ground of the decode kernels: where a thread is, memory, LDS, the grid barrier, sums over lanes.
#pragma once
#include <utility>

#include "decode_params.h"
#include "kernels/hip/gemv_common.h"
#include "kernels/hip/kv_guard.h"

#ifndef DRAFT
#define DRAFT 0      // 1: the draft chain of the MTP block (decode_mtp.hip), 0: a window pass of the trunk (decode_window.hip)
#endif

using namespace maavo_dev;
using namespace maavo_pk;
typedef _Float16 f16;

__device__ __forceinline__ int uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
// The value of one lane. Only where all lanes are active: a register that the compiler reloads from the stack under a narrower mask holds rubbish in the other lanes.
__device__ __forceinline__ int lane_of(int v, int lane) { return __builtin_amdgcn_readlane(v, lane); }

// Where a thread is
struct Here {
    int wg, nwg;      // its workgroup, and how many there are
    int wave, lane;   // its wave (0..7) and its place in the wave
    int t;            // 32 * wave + lane
};

// ---------------------------------------------------------------------------------------------
// Memory

// Memory that nobody writes while the kernel runs: uniform loads from address space 4 are scalar loads. Through an integer, because a direct cast folds away.
#define CONST_MEM(T, p) ((const T*)(const T __attribute__((address_space(4)))*)(uintptr_t)(p))
// A uniform address, computed here and not where it is used first
template <class T>
__device__ __forceinline__ T PK_AS* pin(T PK_AS* p) {
    const unsigned long long v = (unsigned long long)p;
    unsigned lo = (unsigned)uniform((int)(unsigned)v), hi = (unsigned)uniform((int)(unsigned)(v >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    return (T PK_AS*)(((unsigned long long)hi << 32) | lo);
}
// Load at a uniform base, a 32-bit byte offset per lane and a constant: one address register and no address arithmetic
template <class V, int ADD = 0>
__device__ __forceinline__ V at(const void PK_AS* base, unsigned off) { return *(const V PK_AS*)((const char PK_AS*)base + (size_t)off + ADD); }
template <class V>
__device__ __forceinline__ void put(void PK_AS* base, unsigned off, V v) { *(V PK_AS*)((char PK_AS*)base + (size_t)off) = v; }
// A byte offset the optimizer does not take apart again (it would add the pieces to the 64-bit base, in vector registers)
__device__ __forceinline__ unsigned byte_off(unsigned o) { asm("" : "+v"(o)); return o; }
// Loads issued before this point are not moved behind it
__device__ __forceinline__ void issued() { asm volatile("" ::: "memory"); }
// The loads of these registers are complete from here on: the wait stands here
template <class V>
__device__ __forceinline__ void need(V& v) { asm volatile("" : "+v"(v)); }
template <class V, class... Rest>
__device__ __forceinline__ void need(V& v, Rest&... rest) { need(v); need(rest...); }

// ---------------------------------------------------------------------------------------------
// LDS. Two workgroups share the 128 KB of a WGP, and on one of them the watch is a third (decode_stream.h).
#if DRAFT
constexpr int kXBytes = 5 * (2 * kE + kE / 2);      // the activations of a step's input projection: embedding and four streams
#else
constexpr int kXBytes = (TOKENS > 4 ? TOKENS : 4) * (2 * kE + kE / 2);      // the activations of the tokens (act_bytes)
__shared__ __attribute__((aligned(16))) char s_tab[8192];     // lookup table of the experts' types
#endif
__shared__ __attribute__((aligned(16))) char s_x[kXBytes];    // the activations of a phase, or its own scratch
__shared__ float s_sum[64];                              // group_sum; scratch

__device__ __forceinline__ void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// ---------------------------------------------------------------------------------------------
// The grid barrier. Every workgroup adds one to Ctl::count and waits until the count has reached its target, workgroups times barriers so far. The last workgroup to leave the kernel resets it.
//
// The compiler's fences wait for every vector load on its way. This barrier waits for the stores (release), polls with scalar loads, which the hardware counts separately, and invalidates the
// vector caches (acquire). So a phase can request its first weights in front of the barrier, while slower workgroups still work on the phase before. What is loaded that way must be constant.
constexpr unsigned long long kGiveUp = 3000000000ull;    // 30 s of wall_clock64: the driver can suspend the queues for seconds when the host runs short of memory
__shared__ int s_open;                                   // wave 0 has seen the barrier open; 0: it gave up
__shared__ unsigned long long s_opened;                  // when, for the barrier in front of a phase (profile)

// A word as L2 has it. glc alone returns old values of the scalar cache.
__device__ __forceinline__ unsigned load_now(const void PK_AS* p) {
    const unsigned long long a = (unsigned long long)p, u = ((unsigned long long)(unsigned)uniform((int)(a >> 32)) << 32) | (unsigned)uniform((int)(unsigned)a);
    unsigned v;
    asm volatile("s_load_b32 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(u) : "memory");
    return v;
}
// What this wave has stored is in L2. Its loads may still be on their way
__device__ __forceinline__ void stores_done() { asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory"); }
__device__ __forceinline__ void group_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void arrive(Ctl PK_AS* c, const Here& me) {
    group_barrier();
    if (me.t == 0) __hip_atomic_fetch_add((unsigned*)&c->count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// The calling wave waits until come() is true. False: it gave up, or another one did
template <class F>
__device__ __forceinline__ bool wait_until(Ctl PK_AS* c, int lane, F&& come) {
    if (come()) return true;
    const unsigned long long t0 = wall_clock64();
    for (unsigned spins = 1; !come(); ++spins) {
        if (spins & 63u) continue;
        if (load_now(&c->abort) || wall_clock64() - t0 > kGiveUp) {
            if (lane == 0) __hip_atomic_store((unsigned*)&c->abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            return false;
        }
    }
    return true;
}
// The calling workgroup waits until come() is true. What the others have stored before that is valid then
template <class F>
__device__ __forceinline__ bool group_wait(Ctl PK_AS* c, const Here& me, bool prof, F&& come) {
    if (me.wave == 0) {
        const int ok = wait_until(c, me.lane, come);
        if (me.lane == 0) s_open = ok;
        if (prof) { const unsigned long long now = wall_clock64(); if (me.lane == 0) s_opened = now; }
    }
    group_barrier();
    asm volatile("buffer_gl0_inv\n\tbuffer_gl1_inv" ::: "memory");
    return uniform(s_open) != 0;
}
__device__ __forceinline__ bool wait_open(Ctl PK_AS* c, const Here& me, unsigned target, bool prof) {
    return group_wait(c, me, prof, [&] { return load_now(&c->count) >= target; });
}

// Counters of a phase in the control block, a line of 32 words for each of two purposes. They are zero when the phase begins: worker 0 clears them four phases before. That leaves room for phases that
// do not wait at the barrier in front of them.
__device__ __forceinline__ unsigned PK_AS* counters(const PGlobalW* G, unsigned tag, int line) { return pin((unsigned PK_AS*)G->ctl->ticket[tag & 7][line]); }
__device__ __forceinline__ void clear_counters(const PGlobalW* G, int phase, const Here& me) {
    if (me.wg != 0 || me.t >= 64) return;
#pragma unroll 1
    for (int i = phase ? phase + 4 : 2; i <= phase + 4; ++i) __hip_atomic_store((unsigned*)&G->ctl->ticket[i & 7][me.wave][me.lane], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // phases 0 and 1 have none
}

// The barriers as a phase sees them. It starts with the one behind the phase before still in front of it.
struct Gate {
    Ctl PK_AS* const c;
    const Here& me;
    unsigned target;          // arrivals that open it
    const bool prof;
    int inner = 0;            // barriers the phase has added
    bool passed = false, ok = true;
    // What the phases before have written is valid from here on. Only the first call waits.
    __device__ __forceinline__ void pass() {
        if (passed) return;
        passed = true;
        ok = wait_open(c, me, target, prof);
    }
    // A barrier of the phase itself; false: given up
    __device__ __forceinline__ bool next() {
        if (!ok) return false;
        arrive(c, me);
        target += (unsigned)me.nwg;
        ++inner;
        return ok = wait_open(c, me, target, false);
    }
};

// Barriers among some of the workgroups of a phase, `us`: a word of the phase's counters for each
struct Meet {
    unsigned PK_AS* count;
    const Here& us;
    Gate& gate;
    __device__ __forceinline__ bool next() {
        group_barrier();
        if (us.t == 0) __hip_atomic_fetch_add((unsigned*)count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        gate.ok = group_wait(gate.c, us, false, [&] { return load_now(count) >= (unsigned)us.nwg; });
        ++count;
        return gate.ok;
    }
};

// ---------------------------------------------------------------------------------------------
// Workers that have a WGP for themselves (decode_stream.h). They are faster than two that share one.
__device__ __forceinline__ int first_lone(const PGlobalW* G) { return max(G->n_wg + G->streamers - kWgps, 0); }
__device__ __forceinline__ int lone_workers(const PGlobalW* G) { return max(min(G->n_wg + G->streamers, G->stream_from) - first_lone(G), 0); }
// Place of a worker among the first n in a deal that goes round: what is left over in the last round falls to the first places, and these are the workers above.
__device__ __forceinline__ int place_of(const PGlobalW* G, const Here& me, int n) {
    const int p = me.wg - first_lone(G);
    return p < 0 ? p + n : p;
}

// ---------------------------------------------------------------------------------------------
// Small math
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// The value of lane ^ m; m is 1, 2, 4, 8 or 16 and known when the loop around it is unrolled
__device__ __forceinline__ float xs(float v, int m) {
    if (m == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(unsigned, v), 0x76543210u, 0xFEDCBA98u, false, false));
    if (m == 8) return xor_shuf<8>(v);
    if (m == 4) return xor_shuf<4>(v);
    if (m == 2) return xor_shuf<2>(v);
    return xor_shuf<1>(v);
}
__device__ __forceinline__ int xs(int v, int m) { return as_i(xs(as_f(v), m)); }

// c ? a : b for elements of arrays. Written out, that is an address chosen by c, and the compiler turns an array in registers with such an address into a comparison per element.
__device__ __forceinline__ float pick(bool c, float a, float b) { return c ? a : b; }

// Sums over the lanes of the wave, largest distance first
template <int M>
__device__ __forceinline__ void wave_sum(float (&v)[M]) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
#pragma unroll
        for (int i = 0; i < M; ++i) v[i] += xs(v[i], m);
}
template <int M>
__device__ __forceinline__ void wave_max(float (&v)[M]) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
#pragma unroll
        for (int i = 0; i < M; ++i) v[i] = fmaxf(v[i], xs(v[i], m));
}
// ---- Sums that end in different lanes
// K sums, each over a group of 2^STEPS lanes. Forming all of them on every lane takes K additions per step. Here a lane keeps, at the step of distance M, only the values with its own bit M in their index,
// so the number halves, and the sums are where they are stored from: lane l ends up with the values of index l % 2^STEPS (+ 2^STEPS j). The order of the additions is that of reduce_slot.
template <int K> struct Floats { float v[K]; };

// r = x + xs(x, M) in the lanes with bit M. The masks of a DPP instruction select groups of four lanes, for smaller ones the others are switched off; the operand comes from them all the same (fi).
template <int M>
__device__ __forceinline__ void upper_sum(float& r, float x) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8);
    if constexpr (M < 4) {
        unsigned exec;
        asm("s_and_saveexec_b32 %1, %3\n\tv_add_f32_dpp %0, %2, %2 row_xmask:%4 row_mask:0xf bank_mask:0xf fi:1\n\ts_mov_b32 exec_lo, %1"
            : "+v"(r), "=&s"(exec) : "v"(x), "n"(M == 1 ? 0xAAAAAAAAu : 0xCCCCCCCCu), "n"(M) : "scc");
    } else asm("v_add_f32_dpp %0, %1, %1 row_xmask:%2 row_mask:0xf bank_mask:%3" : "+v"(r) : "v"(x), "n"(M), "n"(M == 4 ? 0xa : 0xc));
}
// Which values there are: bit i stands for value i. halved: after a step
using ValueSet = unsigned __int128;
__host__ __device__ constexpr ValueSet halved(ValueSet have) {
    ValueSet r = 0;
    for (int i = 0; i < 64; ++i) if ((have >> (2 * i)) & 3) r |= (ValueSet)1 << i;
    return r;
}
// The step at distance M and the STEPS - 1 after it. K: a power of two; HAVE: the values that exist, the lower one of a pair always does. The others are not looked at
template <int STEPS, int M, ValueSet HAVE, int K>
__device__ __forceinline__ auto lane_sums(const Floats<K>& a) {
#pragma clang fp contract(off)   // a product among the values would be fused into the additions of some lanes
    if constexpr (STEPS == 0) return a;
    else if constexpr (K == 1) return lane_sums<STEPS - 1, 2 * M, HAVE>(Floats<1>{{a.v[0] + xs(a.v[0], M)}});
    else {
        static_assert(((HAVE >> 1) & ~HAVE & ~(ValueSet)0 / 3) == 0);
        Floats<K / 2> r;
        const bool upper = (__lane_id() & M) != 0;
#pragma unroll
        for (int i = 0; i < K / 2; ++i) {
            const float lo = a.v[2 * i], hi = a.v[2 * i + 1];
            const bool both = (HAVE >> (2 * i + 1)) & 1, one = (HAVE >> (2 * i)) & 1;
            if (!one) { r.v[i] = 0.f; continue; }
            if constexpr (M == 16) r.v[i] = both ? pick(upper, hi, lo) + xs(pick(upper, lo, hi), 16) : lo + xs(lo, 16);
            else {
                r.v[i] = lo + xs(lo, M);
                if (both) upper_sum<M>(r.v[i], hi);
            }
        }
        return lane_sums<STEPS - 1, 2 * M, halved(HAVE)>(r);
    }
}
__host__ __device__ constexpr int pow2(int n) { int p = 1; while (p < n) p *= 2; return p; }
// Values of N tokens and R rows, or whatever has two indices, as lane_sums takes them. The token is in the lowest bits of the index, or, where that would take more places than a wave has lanes, the
// rows follow each other without gaps. The tokens of a row are neighbours either way.
template <int N, int R>
struct Grid {
    static constexpr bool DENSE = pow2(N) * pow2(R) > 32 && pow2(N * R) <= 32;
    static constexpr int T = DENSE ? N : pow2(N), K = DENSE ? pow2(N * R) : T * pow2(R);
    __host__ __device__ static constexpr int index(int n, int r) { return r * T + n; }
    __host__ __device__ static constexpr int token(int i) { return i % T; }
    __host__ __device__ static constexpr int row(int i) { return i / T; }
    static_assert(K <= 128);
    __host__ __device__ static constexpr ValueSet have() {
        ValueSet h = 0;
        for (int r = 0; r < R; ++r) for (int n = 0; n < N; ++n) h |= (ValueSet)1 << index(n, r);
        return h;
    }
};

// Sums over the workgroup
template <int M>
__device__ __forceinline__ void group_sum(const Here& me, float (&v)[M]) {
    static_assert(M <= 8);
    wave_sum(v);
    lds_sync();
    if (me.lane == 0) {
#pragma unroll
        for (int i = 0; i < M; ++i) s_sum[i * 8 + me.wave] = v[i];
    }
    lds_sync();
#pragma unroll
    for (int i = 0; i < M; ++i) {
        float r = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) r += s_sum[i * 8 + w];
        v[i] = r;
    }
}
__device__ __forceinline__ float group_sum(const Here& me, float v) {
    float a[1] = {v};
    group_sum(me, a);
    return a[0];
}

__constant__ int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};   // values of the IQ4_NL blocks
