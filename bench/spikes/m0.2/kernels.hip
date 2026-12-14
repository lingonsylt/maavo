// M0.2 dispatch and bandwidth spike: device code.
// Compiled offline with `hipcc --genco` (see build.sh) and loaded with
// hipModuleLoadData. All kernels are extern "C" and launched with
// hipModuleLaunchKernel / hipModuleLaunchCooperativeKernel.
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <stdint.h>

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

#define SCOPE_AGENT __HIP_MEMORY_SCOPE_AGENT
#define SCOPE_SYSTEM __HIP_MEMORY_SCOPE_SYSTEM

extern "C" {

// ---------------------------------------------------------------- task 1
__global__ void k_empty() {}

// One "decode op": reads and writes a 2048-float vector (8 blocks x 256).
// out = in + 1.0f. Exactly representable, so the final value after N
// dependent steps is init + N and can be checked on the host.
__global__ void __launch_bounds__(256) k_tiny(const float* __restrict__ in, float* __restrict__ out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = in[i] + 1.0f;
}

// ---------------------------------------------------------------- task 2
// Persistent kernel stub. W = gridDim.x workgroups of 256 threads, nphases
// phases separated by a device-wide barrier.
//   ctrl layout (unsigned words, one 256-byte line each):
//     [0]            arrival counter (barrier mode 0)
//     [64]           generation flag (both modes)
//     [128 + 64*w]   per-workgroup arrival flag (barrier mode 1)
//   err[0]: set to 1 if a spin limit was hit (deadlock guard)
//   err[1]: host abort request (checked every 1024 spins)
//   times[0..1]: wall_clock64 at start and end of the phase loop (WG 0)
// barrier mode 0: atomic arrival counter + generation flag (as specified).
// barrier mode 1: each WG writes its own flag, WG 0 polls all flags with one
//                 thread per WG, then bumps the generation. No contended RMW.
// sleepmode: 0 none, 1 s_sleep(1), 2 s_sleep(8).
// work: 1 = each phase does a small dependent computation across workgroups.
__device__ __forceinline__ void do_sleep(int sleepmode) {
    if (sleepmode == 1) __builtin_amdgcn_s_sleep(1);
    else if (sleepmode == 2) __builtin_amdgcn_s_sleep(8);
}

__device__ __forceinline__ void gbar_atomic(unsigned* ctrl, unsigned target, int sleepmode, unsigned* err) {
    unsigned W = gridDim.x;
    unsigned* count = ctrl;
    unsigned* gen = ctrl + 64;
    if (threadIdx.x == 0) {
        unsigned old = __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, SCOPE_AGENT);
        if (old == W - 1) {
            __hip_atomic_store(count, 0u, __ATOMIC_RELAXED, SCOPE_AGENT);
            __hip_atomic_store(gen, target, __ATOMIC_RELEASE, SCOPE_AGENT);
        } else {
            unsigned spins = 0;
            while (__hip_atomic_load(gen, __ATOMIC_RELAXED, SCOPE_AGENT) < target) {
                do_sleep(sleepmode);
                if (++spins > 20000000u) { __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, SCOPE_SYSTEM); break; }
                if ((spins & 1023u) == 0 && __hip_atomic_load(err + 1, __ATOMIC_RELAXED, SCOPE_SYSTEM)) break;
            }
        }
    }
}

__device__ __forceinline__ void gbar_flags(unsigned* ctrl, unsigned target, int sleepmode, unsigned* err) {
    unsigned W = gridDim.x;
    unsigned* gen = ctrl + 64;
    unsigned* flags = ctrl + 128;
    if (blockIdx.x != 0) {
        if (threadIdx.x == 0) {
            __hip_atomic_store(flags + 64 * blockIdx.x, target, __ATOMIC_RELEASE, SCOPE_AGENT);
            unsigned spins = 0;
            while (__hip_atomic_load(gen, __ATOMIC_RELAXED, SCOPE_AGENT) < target) {
                do_sleep(sleepmode);
                if (++spins > 20000000u) { __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, SCOPE_SYSTEM); break; }
                if ((spins & 1023u) == 0 && __hip_atomic_load(err + 1, __ATOMIC_RELAXED, SCOPE_SYSTEM)) break;
            }
        }
    } else {
        // WG 0: thread w (1..W-1) polls the flag of workgroup w.
        unsigned t = threadIdx.x;
        if (t >= 1 && t < W) {
            unsigned spins = 0;
            while (__hip_atomic_load(flags + 64 * t, __ATOMIC_RELAXED, SCOPE_AGENT) < target) {
                do_sleep(sleepmode);
                if (++spins > 20000000u) { __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, SCOPE_SYSTEM); break; }
                if ((spins & 1023u) == 0 && __hip_atomic_load(err + 1, __ATOMIC_RELAXED, SCOPE_SYSTEM)) break;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            __hip_atomic_store(gen, target, __ATOMIC_RELEASE, SCOPE_AGENT);
        }
    }
}

__global__ void __launch_bounds__(256) k_persist(unsigned* ctrl, unsigned* bufA, unsigned* bufB, int nphases,
                                                  int sleepmode, int barmode, int work, unsigned* err,
                                                  unsigned long long* times) {
    unsigned W = gridDim.x;
    unsigned idx = blockIdx.x * 256 + threadIdx.x;
    unsigned nb = ((blockIdx.x + 1) % W) * 256 + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x == 0) times[0] = wall_clock64();
    for (int p = 0; p < nphases; ++p) {
        if (work) {
            unsigned* src = (p & 1) ? bufB : bufA;
            unsigned* dst = (p & 1) ? bufA : bufB;
            dst[idx] = src[nb] * 1664525u + 1013904223u + (unsigned)p;
        }
        // Make this phase's stores visible device-wide, then barrier.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        unsigned target = (unsigned)p + 1u;
        if (barmode == 0) gbar_atomic(ctrl, target, sleepmode, err);
        else gbar_flags(ctrl, target, sleepmode, err);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) times[1] = wall_clock64();
}

// Same stub using the HIP cooperative-groups grid sync (launched with
// hipModuleLaunchCooperativeKernel).
__global__ void __launch_bounds__(256) k_coop(unsigned* bufA, unsigned* bufB, int nphases, int work,
                                               unsigned long long* times) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    unsigned W = gridDim.x;
    unsigned idx = blockIdx.x * 256 + threadIdx.x;
    unsigned nb = ((blockIdx.x + 1) % W) * 256 + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x == 0) times[0] = wall_clock64();
    for (int p = 0; p < nphases; ++p) {
        if (work) {
            unsigned* src = (p & 1) ? bufB : bufA;
            unsigned* dst = (p & 1) ? bufA : bufB;
            dst[idx] = src[nb] * 1664525u + 1013904223u + (unsigned)p;
        }
        grid.sync();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) times[1] = wall_clock64();
}

// ---------------------------------------------------------------- task 3
// Ping-pong with the host over system-scope atomics. One thread.
//   A: GPU -> host sequence flag, B: host -> GPU reply flag (both in host memory).
//   rtt[i]: GPU wall_clock64 ticks from "store A=i+1" to "saw B==i+1".
//   B == 0xFFFFFFFF means abort (host watchdog).
__global__ void k_pingpong(unsigned* A, unsigned* B, int iters, unsigned long long* rtt, unsigned* err) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 1; i <= iters; ++i) {
        unsigned long long t0 = wall_clock64();
        __hip_atomic_store(A, (unsigned)i, __ATOMIC_RELEASE, SCOPE_SYSTEM);
        unsigned spins = 0;
        unsigned v;
        while ((v = __hip_atomic_load(B, __ATOMIC_ACQUIRE, SCOPE_SYSTEM)) != (unsigned)i) {
            if (v == 0xFFFFFFFFu) { err[0] = 2; return; }
            if (++spins > 5000000u) { err[0] = 1; return; }
        }
        rtt[i - 1] = wall_clock64() - t0;
    }
}

// GPU-side cost of a system-scope store plus release fence (time until the
// GPU considers the write performed), and of a system-scope load from the
// same host location (PCIe read round trip). One thread.
__global__ void k_syscost(unsigned* H, int iters, unsigned long long* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long t0 = wall_clock64();
    unsigned acc = 0;
    for (int i = 0; i < iters; ++i) {
        acc += __hip_atomic_load(H, __ATOMIC_ACQUIRE, SCOPE_SYSTEM);
    }
    unsigned long long t1 = wall_clock64();
    for (int i = 0; i < iters; ++i) {
        __hip_atomic_store(H + 16, (unsigned)i, __ATOMIC_RELEASE, SCOPE_SYSTEM);
    }
    unsigned long long t2 = wall_clock64();
    out[0] = t1 - t0;
    out[1] = t2 - t1;
    out[2] = acc;
}

// ---------------------------------------------------------------- task 4/5/6
}  // extern "C"

// Streaming kernels, 128-bit accesses, grid-stride. U = independent vector
// accesses in flight per thread per iteration, NT = nontemporal.
__device__ __forceinline__ void wave_sum_atomic(unsigned acc, unsigned* out) {
    for (int o = warpSize >> 1; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if ((threadIdx.x & (warpSize - 1)) == 0) atomicAdd(out, acc);
}

template <int U, int NT>
__device__ __forceinline__ void rd_body(const u32x4* __restrict__ p, size_t n, unsigned passes, unsigned* out) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    // Successive passes read a rotated view of the buffer (offset = pass * shift mod n), so a
    // block does not re-read its own just-read slice from cache: reuse across passes only
    // happens if the whole buffer stays resident.
    size_t shift = (size_t)((double)n * 0.6180339887498949) | 1;  // golden ratio: passes land far apart
    for (unsigned pass = 0; pass < passes; ++pass) {
        // Compiler barrier: keeps the loads of each pass from being merged with the previous pass.
        __asm__ volatile("" ::: "memory");
        size_t base = ((size_t)pass * (shift % n)) % n;
        for (size_t i = gid; i < n; i += stride * U) {
            u32x4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                size_t j = i + (size_t)u * stride;
                if (j < n) {
                    size_t jj = j + base;
                    if (jj >= n) jj -= n;
                    if (NT) v[u] = __builtin_nontemporal_load(p + jj);
                    else v[u] = p[jj];
                } else {
                    v[u] = (u32x4){0, 0, 0, 0};
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc += v[u].x + v[u].y + v[u].z + v[u].w;
        }
    }
    wave_sum_atomic(acc, out);
}

template <int U, int NT>
__device__ __forceinline__ void wr_body(u32x4* __restrict__ p, size_t n, unsigned val) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    u32x4 v = {val, val, val, val};
    for (size_t i = gid; i < n; i += stride * U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            size_t j = i + (size_t)u * stride;
            if (j < n) {
                if (NT) __builtin_nontemporal_store(v, p + j);
                else p[j] = v;
            }
        }
    }
}

template <int U, int NT>
__device__ __forceinline__ void cp_body(const u32x4* __restrict__ s, u32x4* __restrict__ d, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = gid; i < n; i += stride * U) {
        u32x4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            size_t j = i + (size_t)u * stride;
            if (j < n) {
                if (NT) v[u] = __builtin_nontemporal_load(s + j);
                else v[u] = s[j];
            } else {
                v[u] = (u32x4){0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            size_t j = i + (size_t)u * stride;
            if (j < n) {
                if (NT) __builtin_nontemporal_store(v[u], d + j);
                else d[j] = v[u];
            }
        }
    }
}

extern "C" {

#define DEF_KERNELS(U, NT)                                                                                     \
    __global__ void __launch_bounds__(1024) k_rd_u##U##_n##NT(const u32x4* p, size_t n, unsigned passes,       \
                                                              unsigned* out) { rd_body<U, NT>(p, n, passes, out); } \
    __global__ void __launch_bounds__(1024) k_wr_u##U##_n##NT(u32x4* p, size_t n, unsigned val) {              \
        wr_body<U, NT>(p, n, val);                                                                             \
    }                                                                                                          \
    __global__ void __launch_bounds__(1024) k_cp_u##U##_n##NT(const u32x4* s, u32x4* d, size_t n) {            \
        cp_body<U, NT>(s, d, n);                                                                               \
    }
DEF_KERNELS(1, 0)
DEF_KERNELS(2, 0)
DEF_KERNELS(4, 0)
DEF_KERNELS(8, 0)
DEF_KERNELS(1, 1)
DEF_KERNELS(2, 1)
DEF_KERNELS(4, 1)
DEF_KERNELS(8, 1)

// Read kernel that also records the in-kernel time span (wall_clock64 ticks):
// span[0] = min start over workgroups, span[1] = max end. Both must be
// initialised by the host (min to ~0, max to 0).
__global__ void __launch_bounds__(1024) k_rd_timed(const u32x4* __restrict__ p, size_t n, unsigned* out,
                                                    unsigned long long* span) {
    unsigned long long t0 = wall_clock64();
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (size_t i = gid; i < n; i += stride * 4) {
        u32x4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            size_t j = i + (size_t)u * stride;
            v[u] = (j < n) ? p[j] : (u32x4){0, 0, 0, 0};
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) acc += v[u].x + v[u].y + v[u].z + v[u].w;
    }
    wave_sum_atomic(acc, out);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long t1 = wall_clock64();
        atomicMin(span, t0);
        atomicMax(span + 1, t1);
    }
}

// Dependent pointer chase, one thread. buf[i] holds the index of the next
// element (32-bit, element stride chosen by the host). Returns ticks.
__global__ void k_chase(const unsigned* buf, int hops, unsigned long long* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned p = 0;
    unsigned long long t0 = wall_clock64();
    for (int i = 0; i < hops; ++i) p = buf[p];
    unsigned long long t1 = wall_clock64();
    out[0] = t1 - t0;
    out[1] = p;
}

}  // extern "C"
