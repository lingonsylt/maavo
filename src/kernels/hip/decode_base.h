// Common ground of the decode kernels: where a thread is, memory, the grid barrier, LDS, the quantizer of the activations.
#pragma once
#include <utility>

#include "decode_params.h"
#include "gemv_v2.h"
#include "kv_guard.h"

#ifndef DRAFT
#define DRAFT 0      // 1: the draft chain of the MTP block (decode_mtp.hip), 0: a window pass of the trunk (decode_window.hip)
#endif

using namespace maavo_dev;
using namespace maavo_pk;
typedef _Float16 f16;

__device__ __forceinline__ int uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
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
// LDS. Two workgroups share a WGP, and HIP refuses a cooperative launch of more than 32 KB per workgroup.
#if DRAFT
constexpr int kXBytes = 5 * 2 * (kE + kE / 32 * 8);      // the input projection of a step: embedding and four streams, two terms each, with their metadata
#else
constexpr int kXBytes = 4 * 2 * (kE + kE / 32 * 8);      // the activations of four tokens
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
__device__ __forceinline__ void group_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void arrive(Ctl PK_AS* c, const Here& me) {
    group_barrier();
    if (me.t == 0) __hip_atomic_fetch_add((unsigned*)&c->count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ bool wait_open(Ctl PK_AS* c, const Here& me, unsigned target, bool prof) {
    if (me.wave == 0) {
        int ok = 1;
        if (load_now(&c->count) < target) {
            const unsigned long long t0 = wall_clock64();
            for (unsigned spins = 1; load_now(&c->count) < target; ++spins) {
                if (spins & 63u) continue;
                if (load_now(&c->abort) || wall_clock64() - t0 > kGiveUp) {
                    if (me.lane == 0) __hip_atomic_store((unsigned*)&c->abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ok = 0;
                    break;
                }
            }
        }
        if (me.lane == 0) s_open = ok;
        if (prof) { const unsigned long long now = wall_clock64(); if (me.lane == 0) s_opened = now; }
    }
    group_barrier();
    asm volatile("buffer_gl0_inv\n\tbuffer_gl1_inv" ::: "memory");
    return uniform(s_open) != 0;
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
// Sums over the lanes of the wave of M values, a power of two up to 32, in the order of wave_sum: v[0] of lane l becomes the sum of v[l % M]. Halves the values at every step instead of moving all of
// them five times.
template <int M>
__device__ __forceinline__ void scatter_sum(float (&v)[M], int lane) {
    int n = M;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        if (m < M) {
            n = m;
            const bool upper = (lane & m) != 0;
#pragma unroll
            for (int i = 0; i < m; ++i) v[i] = pick(upper, v[i + m], v[i]) + xs(pick(upper, v[i], v[i + m]), m);
        } else {
#pragma unroll
            for (int i = 0; i < n; ++i) v[i] += xs(v[i], m);
        }
    }
}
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

// ---------------------------------------------------------------------------------------------
// Two-term int8 activations: v = q0 * d0 + q1 * d1 with |q| <= 127 and scales per block of 32, one element per lane. The metadata also holds the sums of the first and the last 16 values.
struct Quant {
    int8_t q0, q1;
    XMeta m0, m1;     // lane 0
};
// N blocks at once: every stage runs over all of them before the next, so that their latencies overlap
template <int N>
__device__ __forceinline__ void quantize(const float (&v)[N], Quant (&o)[N]) {
#pragma clang fp contract(off)
    const bool lo = __lane_id() < 16;
    float r[N];
#pragma unroll
    for (int j = 0; j < N; ++j) r[j] = v[j];
#pragma unroll
    for (int term = 0; term < 2; ++term) {
        float a[N], s[N], so[N];
#pragma unroll
        for (int j = 0; j < N; ++j) a[j] = fabsf(r[j]);
        wave_max(a);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float d = a[j] / 127.f, id = a[j] > 0.f ? 127.f / a[j] : 0.f;
            const int q = (int)rintf(r[j] * id);
            s[j] = (float)q;
            (term ? o[j].q1 : o[j].q0) = (int8_t)q;
            (term ? o[j].m1 : o[j].m0).d = d;
            if (term == 0) r[j] = r[j] - (float)q * d;
        }
#pragma unroll
        for (int m = 1; m <= 8; m <<= 1)
#pragma unroll
            for (int j = 0; j < N; ++j) s[j] += xs(s[j], m);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            so[j] = xs(s[j], 16);
            XMeta& m = term ? o[j].m1 : o[j].m0;
            m.s0 = (int16_t)(int)(lo ? s[j] : so[j]);
            m.s1 = (int16_t)(int)(lo ? so[j] : s[j]);
        }
    }
}
__device__ __forceinline__ Quant quantize(float v) {
    const float a[1] = {v};
    Quant o[1];
    quantize(a, o);
    return o[0];
}
// Stores element `block * 32 + lane` of a vector of `cols` values
template <class Q, class M>
__device__ __forceinline__ void put_quant(Q* xq, M* xm, int cols, int block, const Quant& q) {
    const int lane = __lane_id(), i = block * 32 + lane;
    xq[i] = q.q0;
    xq[cols + i] = q.q1;
    if (lane == 0) {
        xm[block] = q.m0;
        xm[(cols >> 5) + block] = q.m1;
    }
}
