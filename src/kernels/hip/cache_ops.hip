// Expert cache maintenance kernels (M4.1 / M4.1c). The policy thread refills slots and rewrites table entries with these instead of hipMemcpyAsync: a
// copy done by a shader goes through the GPU's L2 like every other access, so the window / MTP kernels can never read a stale L2 line of a slot or of a
// table entry that a DMA engine overwrote behind the cache's back. Table pointers are written as single 64-bit atomic stores (M4.1c): a reader sees
// the complete old or the complete new pointer, never a mix of two.
#include <hip/hip_runtime.h>
#include <stdint.h>

// dst[0 .. n) = src[0 .. n); n is a multiple of 16, both 16-byte aligned. src may be pinned host memory (device-visible address): the read goes over PCIe.
extern "C" __global__ __launch_bounds__(256) void cache_copy(uint4* __restrict__ dst, const uint4* __restrict__ src, unsigned long long n16) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) dst[i] = src[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// dst[0 .. n) = 0; n multiple of 16, dst 16-byte aligned. Used on fresh allocations so that no line of an earlier allocation at the same address survives.
extern "C" __global__ __launch_bounds__(256) void cache_zero(uint4* __restrict__ dst, unsigned long long n16) {
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) dst[i] = z;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// dst[0 .. n) = src[0 .. n) in 64-bit words, each one a single atomic store (tables: a pointer is one word). n8 = number of 8-byte words; 8-byte aligned.
extern "C" __global__ __launch_bounds__(256) void cache_copy_words(unsigned long long* dst, const unsigned long long* src, unsigned long long n8) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n8; i += (unsigned long long)gridDim.x * 256)
        __hip_atomic_store(dst + i, __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// table entry {gate, up, down} := the three pointers; three independent 64-bit atomic stores
extern "C" __global__ void cache_set_entry(unsigned long long* e, unsigned long long g, unsigned long long u, unsigned long long d) {
    if (threadIdx.x == 0) {
        __hip_atomic_store(e + 0, g, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(e + 1, u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(e + 2, d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// n table entries in one launch (lend(): the demotion of all lent residents). list[4 i .. 4 i + 3] = {entry address, gate, up, down} (pinned host memory, read over PCIe); every pointer is
// one 64-bit atomic store exactly as in cache_set_entry.
extern "C" __global__ __launch_bounds__(256) void cache_set_entries(const unsigned long long* list, int n) {
    for (int i = threadIdx.x; i < n; i += 256) {
        unsigned long long* e = reinterpret_cast<unsigned long long*>(__hip_atomic_load(list + 4 * i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
        for (int k = 0; k < 3; ++k)
            __hip_atomic_store(e + k, __hip_atomic_load(list + 4 * i + 1 + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
