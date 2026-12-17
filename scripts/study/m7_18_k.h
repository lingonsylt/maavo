// M7.18 study kernels. Every kernel records, per launch index, four wall-clock stamps (100 MHz, s_memrealtime) in ts[4*idx..]:
//   [0] min over WGs of the WG's first instruction, [1] max of the same, [2] min over WGs of the last instruction, [3] max of the same.
// gap(i) = ts[4*(i+1)+0] - ts[4*i+3]: last instruction of kernel i (any WG) to first instruction of kernel i+1 (any WG), on the GPU clock.
#pragma once
#include <hip/hip_runtime.h>

struct Ts { unsigned long long* p; };

__device__ __forceinline__ void m718_begin(unsigned long long* ts, int idx, unsigned long long& t0) {
    t0 = wall_clock64();
    if (threadIdx.x == 0) { atomicMin(&ts[4 * idx + 0], t0); atomicMax(&ts[4 * idx + 1], t0); }
}
__device__ __forceinline__ void m718_end(unsigned long long* ts, int idx, unsigned long long t0, unsigned spin) {
    while (wall_clock64() - t0 < spin) { __builtin_amdgcn_s_sleep(1); }
    __syncthreads();
    if (threadIdx.x == 0) { unsigned long long t = wall_clock64(); atomicMin(&ts[4 * idx + 2], t); atomicMax(&ts[4 * idx + 3], t); }
}

// base: nothing but stamps
#define M718_KERNEL_BASE(NAME, ARGS_PAD, EXTRA_DECL, EXTRA_BODY, LB) \
extern "C" __global__ __launch_bounds__(LB) void NAME(unsigned long long* ts, int idx, unsigned spin ARGS_PAD) { \
    EXTRA_DECL \
    unsigned long long t0; m718_begin(ts, idx, t0); \
    EXTRA_BODY \
    m718_end(ts, idx, t0, spin); }

#define NOPAD
#define PAD(n) , Pad<n> pad
template <int N> struct Pad { char b[N]; };

M718_KERNEL_BASE(k_base, NOPAD, , , 256)
M718_KERNEL_BASE(k_pad256, PAD(256), , , 256)
M718_KERNEL_BASE(k_pad1024, PAD(1024), , , 256)
M718_KERNEL_BASE(k_pad3000, PAD(3000), , , 256)
// LDS footprint 31472 B (the production window kernel), written so it is not optimised away
M718_KERNEL_BASE(k_lds, NOPAD, __shared__ int s[7868];, s[threadIdx.x * 3 % 7868] = idx; __syncthreads(); if (spin == 0xffffffffu) ts[0] = s[(threadIdx.x * 5) % 7868];, 256)
// VGPR footprint ~252 (the production kernels are at 163..256)
M718_KERNEL_BASE(k_vgpr, NOPAD, , asm volatile("v_mov_b32 v250, 1" ::: "v250"); asm volatile("" :: : "v249", "v248", "v247", "v246", "v245", "v244");, 256)
// scratch ~1 KB per lane (the window kernels spill 350..970 B)
M718_KERNEL_BASE(k_scratch, NOPAD, , { volatile int buf[256]; for (int i = 0; i < 4; i++) buf[(threadIdx.x + i * 37 + idx) & 255] = i; int a = 0; for (int i = 0; i < 4; i++) a += buf[(threadIdx.x * 7 + i) & 255]; if (spin == 0xffffffffu) ts[0] = a; }, 256)
// all three at once
M718_KERNEL_BASE(k_big, PAD(256), __shared__ int s[7868];, { s[threadIdx.x * 3 % 7868] = idx; __syncthreads(); asm volatile("v_mov_b32 v250, 1" ::: "v250"); asm volatile("" :: : "v249", "v248", "v247", "v246", "v245", "v244");
    volatile int buf[256]; for (int i = 0; i < 4; i++) buf[(threadIdx.x + i * 37 + idx) & 255] = i; int a = s[(threadIdx.x * 5) % 7868]; for (int i = 0; i < 4; i++) a += buf[(threadIdx.x * 7 + i) & 255]; if (spin == 0xffffffffu) ts[0] = a; }, 256)

// straight-line code footprint, executed once per WG before the spin (cold instruction cache test); scratch on, like the production window kernel
#define M718_CODE(NAME, REPS) M718_KERNEL_BASE(NAME, NOPAD, , { volatile int buf[256]; buf[(threadIdx.x + idx) & 255] = idx; int x = buf[(threadIdx.x * 7) & 255]; \
    asm volatile(".rept " #REPS "\n v_add_nc_u32 %0, 1, %0\n .endr" : "+v"(x)); if (spin == 0xffffffffu) ts[0] = x; }, 256)
M718_CODE(k_code16k, 4096)
M718_CODE(k_code64k, 16384)
M718_CODE(k_code256k, 65536)
M718_CODE(k_code1m, 262144)
// the same 1 MB / 256 KB of code in the object, in a non-inlined function that is never called at run time (object size without executing it)
#define M718_BIGFN(FN, REPS) __device__ __noinline__ int FN(int x) { asm volatile(".rept " #REPS "\n v_add_nc_u32 %0, 1, %0\n .endr" : "+v"(x)); return x; }
M718_BIGFN(m718_big256k, 65536)
M718_BIGFN(m718_big1m, 262144)
#define M718_CODE_SKIP(NAME, FN) M718_KERNEL_BASE(NAME, NOPAD, , { volatile int buf[256]; buf[(threadIdx.x + idx) & 255] = idx; int x = buf[(threadIdx.x * 7) & 255]; \
    if (spin == 0xfffffffeu) x = FN(x); if (spin == 0xffffffffu) ts[0] = x; }, 256)
M718_CODE_SKIP(k_skip256k, m718_big256k)
M718_CODE_SKIP(k_skip1m, m718_big1m)

// production-like: one cooperative grid barrier (software, atomic counter) inside the kernel, ts layout unchanged.
extern "C" __global__ __launch_bounds__(256) void k_gbar(unsigned long long* ts, int idx, unsigned spin, unsigned* bar, int nwg) {
    unsigned long long t0; m718_begin(ts, idx, t0);
    __syncthreads();
    if (threadIdx.x == 0) { atomicAdd(&bar[idx], 1u); while (__hip_atomic_load(&bar[idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned)nwg) __builtin_amdgcn_s_sleep(1); }
    m718_end(ts, idx, t0, spin);
}

// grid barrier with a bounded wait (5 ms): a WG that is not co-resident shows up as durExtra >= 5000 us instead of a hang. _s: with scratch.
__device__ __forceinline__ void m718_gbar_t(unsigned* bar, int idx, int nwg) {
    __syncthreads();
    if (threadIdx.x == 0) { atomicAdd(&bar[idx], 1u); unsigned long long t = wall_clock64();
        while (__hip_atomic_load(&bar[idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned)nwg && wall_clock64() - t < 500000ull) __builtin_amdgcn_s_sleep(1); }
    __syncthreads();
}
extern "C" __global__ __launch_bounds__(256) void k_gbar_t(unsigned long long* ts, int idx, unsigned spin, unsigned* bar, int nwg) {
    unsigned long long t0; m718_begin(ts, idx, t0); m718_gbar_t(bar, idx, nwg); m718_end(ts, idx, t0, spin); }
extern "C" __global__ __launch_bounds__(256) void k_gbar_s(unsigned long long* ts, int idx, unsigned spin, unsigned* bar, int nwg) {
    unsigned long long t0; m718_begin(ts, idx, t0);
    { volatile int buf[256]; buf[(threadIdx.x + idx) & 255] = idx; if (spin == 0xffffffffu) ts[0] = buf[(threadIdx.x * 7) & 255]; }
    m718_gbar_t(bar, idx, nwg); m718_end(ts, idx, t0, spin); }

// per-WG diagnostic: wg[3*blockIdx] = start stamp, [3*b+1] = end stamp, [3*b+2] = hardware id (__smid) of thread 0
// idx bits: 1 busy-spin (no s_sleep), 2 no __syncthreads, 4 scratch access before the spin, 8 scratch access after the spin, 16 LDS access before the spin
extern "C" __global__ __launch_bounds__(1024) void k_wg(unsigned long long* wg, int idx, unsigned spin) {
    unsigned long long t0 = wall_clock64();
    __shared__ int s[512];
    int a = 0;
    if (idx & 4) { volatile int buf[256]; for (int i = 0; i < 4; i++) buf[(threadIdx.x + i * 37 + idx) & 255] = i; for (int i = 0; i < 4; i++) a += buf[(threadIdx.x * 7 + i) & 255]; }
    if (idx & 16) { s[threadIdx.x & 511] = idx; a += s[(threadIdx.x * 5) & 511]; }
    if (idx & 1) { while (wall_clock64() - t0 < spin) { } } else { while (wall_clock64() - t0 < spin) { __builtin_amdgcn_s_sleep(1); } }
    if (idx & 8) { volatile int buf[256]; for (int i = 0; i < 4; i++) buf[(threadIdx.x + i * 37 + idx) & 255] = i; for (int i = 0; i < 4; i++) a += buf[(threadIdx.x * 7 + i) & 255]; }
    if (!(idx & 2)) __syncthreads();
    if (threadIdx.x == 0) { wg[3 * blockIdx.x] = t0; wg[3 * blockIdx.x + 1] = wall_clock64(); wg[3 * blockIdx.x + 2] = __smid() + (a == 0x7fffffff); }
}
