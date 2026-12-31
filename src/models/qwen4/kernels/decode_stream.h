// The streamers: workgroups of a window pass that take part in no phase. They read the weights of the phases to come and drop them, a fixed distance in front of the pass. What counts is that the
// weights lie in the Infinity Cache (64 MB) when their phase begins, because from there they come three times as fast as from VRAM. The bus has time for it: in the many short phases, in which the
// workgroups wait for each other more than they read, it would stand still.
//
// The engine makes the list (decode_program.cpp): the matrices of a pass that do not depend on the routing, in the order of the phases that read them. Worker 0 writes the phase it begins to
// Ctl::at. A streamer leaves out what comes too late, waits when it is too far ahead, and is not part of the grid barrier, so the workers never wait for it.
//
// They also keep the PCIe link awake. When nothing has crossed it for some 50 us it goes to sleep, and a read that wakes it takes 70 us instead of one (docs/reports/task_round_launches_report.md).
// Between the missing experts of two blocks that would happen again and again, so the first wave of a streamer reads a word of host memory every few microseconds. A launch without streamers has one
// workgroup more for this, the watch, the last of the grid.
#pragma once
#include "decode_base.h"

constexpr int kPassOver = 0x7fffffff;    // Ctl::at behind the last phase

// Workgroups i and i + kWgps of a launch share a WGP, and a grid that is not full leaves the WGPs with the highest numbers to one workgroup each. There the streamers stand: on the WGPs from
// stream_from on. The workers count without them.
__device__ __forceinline__ bool is_streamer(const PGlobalW* G) { return (int)blockIdx.x % kWgps >= G->stream_from; }
__device__ __forceinline__ bool is_watch(const PGlobalW* G) { return G->streamers == 0 && (int)blockIdx.x == G->grid - 1; }
__device__ __forceinline__ int worker_index(const PGlobalW* G) {
    const int i = blockIdx.x, from = G->stream_from;
    return i < kWgps ? i : i - (kWgps - from) - max(i - kWgps - from, 0);
}

// Where the pass is, for the waves of a streamer: Ctl::at in the lower half, in the upper one the first page of the list that is too far ahead
__shared__ unsigned long long s_pass;
__device__ __forceinline__ void tell(int at, int limit) { __atomic_store_n(&s_pass, (unsigned long long)(unsigned)limit << 32 | (unsigned)at, __ATOMIC_RELAXED); }

// Wave 0 of a streamer, and of the watch, follows the pass, so that the others never wait for an answer from global memory, which takes longest when they have the most to do. False: the workers have
// given up.
static __device__ __attribute__((noinline, not_tail_called)) bool follow_pass(unsigned glo, unsigned ghi) {
    const PGlobalW* G = CONST_MEM(PGlobalW, ((unsigned long long)(unsigned)uniform((int)ghi) << 32) | (unsigned)uniform((int)glo));
    const PStream* const list = CONST_MEM(PStream, G->stream);
    Ctl PK_AS* const c = G->ctl;
    const int n = G->n_stream, ahead = G->stream_ahead;
    const unsigned long long t0 = wall_clock64();
    int begun = 0;                       // entries of the list whose phase has begun
    for (unsigned spins = 1;; ++spins) {
        const int at = (int)load_now(&c->at);
        while (begun < n && list[begun].code <= at) ++begun;
        tell(at, (begun < n ? list[begun].first : kPassOver - ahead) + ahead);
        if (at == kPassOver) return true;
        if ((spins & 15u) == 0) (void)load_now(G->bus);
        if ((spins & 63u) == 0 && (load_now(&c->abort) || wall_clock64() - t0 > kGiveUp)) {
            tell(kPassOver, 0);
            return false;
        }
    }
}

// Another wave of the streamers, number `me` of `waves`. DEPTH: pages it has on their way. absent: bit p: the pass has no phase p. Returns the number of pages it has read.
//
// A page of 4 KB is one load, a word of each of its 32 lines. Nobody looks at the words, so the loads are written as assembly: they share a register, and the compiler neither waits for them nor
// drops them.
template <int DEPTH>
static __device__ __attribute__((noinline, not_tail_called)) int stream_weights(unsigned glo, unsigned ghi, int me, int waves, unsigned absent) {
    const PGlobalW* G = CONST_MEM(PGlobalW, ((unsigned long long)(unsigned)uniform((int)ghi) << 32) | (unsigned)uniform((int)glo));
    me = uniform(me);
    waves = uniform(waves);
    absent = (unsigned)uniform((int)absent);
    const PStream* const list = CONST_MEM(PStream, G->stream);
    const int n = G->n_stream, lane = __lane_id();
    int at = 0, limit = 0, fresh = 0;    // the last look at s_pass; pages to read before the next one
    int pages = 0;
    unsigned sink;
    asm volatile("" : "=v"(sink));
    for (int e = 0; e < n && at != kPassOver; ++e) {
        const PStream s = list[e];
        if ((absent >> (s.code & 63)) & 1) continue;
        const void PK_AS* const w = pin((const char PK_AS*)s.w);
        for (int p = ((me - s.first) % waves + waves) % waves; p < s.pages; p += waves) {
            if (--fresh < 0 || s.first + p >= limit) {
                do {
                    const unsigned long long pass = __atomic_load_n(&s_pass, __ATOMIC_RELAXED);
                    at = uniform((int)pass);
                    limit = uniform((int)(pass >> 32));
                } while (s.first + p >= limit && at != kPassOver);
                fresh = 4;
            }
            if (s.code <= at) break;     // too late, or the pass is over
            asm volatile("global_load_b32 %0, %1, %2 slc\n\ts_waitcnt vmcnt(%3)" : "+v"(sink) : "v"(min(p * 4096 + lane * 128, s.last)), "s"(w), "n"(DEPTH - 1));
            ++pages;
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(sink));
    return pages;
}

// The part of the watch in a launch: that of the first wave of a streamer
__device__ __forceinline__ bool keep_watch(const PGlobalW* G, int wave) {
    const unsigned long long g = (unsigned long long)G;
    return wave != 0 || follow_pass((unsigned)g, (unsigned)(g >> 32));
}
#if !DRAFT
// The part of a streamer in a pass. False: the workers have given up
__device__ __forceinline__ bool read_ahead(const PGlobalW* G, const PTokenW& tk, int wave) {
    const unsigned long long g = (unsigned long long)G;
    const unsigned lo = (unsigned)g, hi = (unsigned)(g >> 32);
    if (wave == 0) tell(0, 0);
    lds_sync();
    if (wave == 0) return follow_pass(lo, hi);
    unsigned absent = 0;
    if (!tk.want_head) absent = 1u << P_DOWN_H | 1u << P_UP_H | 1u << P_HEAD | 1u << P_SCREEN;
    else absent = 1u << (tk.top > 0 ? P_HEAD : P_SCREEN);
    if (tk.behind) absent |= ~(1u << P_DOWN_H | 1u << P_UP_H | 1u << P_HEAD | 1u << P_SCREEN);
#if MULTI
    absent |= 1u << P_GDN_STEP;          // the list has the state of the primary sequence
#endif
    const int i = blockIdx.x, from = G->stream_from, me = (i < kWgps ? i - from : i - 2 * from) * 7 + wave - 1, waves = G->streamers * 7;   // the ones on the second places follow the others
    const int pages = G->stream_depth == 4 ? stream_weights<4>(lo, hi, me, waves, absent) : stream_weights<8>(lo, hi, me, waves, absent);
    if (__lane_id() == 0) __hip_atomic_fetch_add((unsigned*)&G->ctl->streamed, (unsigned)pages, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return true;
}
#endif
