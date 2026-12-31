// Expert cache maintenance (expert_cache.cpp). The cache writes its cells and tables with these shaders, never with the DMA engine: a shader's stores go through the GPU's L2 like every other
// access, so no kernel can read a stale line of a cell or a table entry.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "table_write.h"

// dst[0 .. n) = src[0 .. n); n16 = n / 16, both 16-byte aligned. src may be pinned host memory: the read goes over PCIe.
extern "C" __global__ __launch_bounds__(256) void cache_copy(uint4* __restrict__ dst, const uint4* __restrict__ src, unsigned long long n16) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) dst[i] = src[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// Copies cells of n16 * 16 bytes: list[2 i] = to, list[2 i + 1] = from. A workgroup takes `piece` * 16 bytes of one
extern "C" __global__ __launch_bounds__(256) void cache_move(const unsigned long long* list, unsigned long long n16, unsigned piece) {
    const unsigned pieces = (unsigned)((n16 + piece - 1) / piece), cell = blockIdx.x / pieces, first = blockIdx.x % pieces * piece;
    uint4* __restrict__ to = reinterpret_cast<uint4*>(list[2 * cell]);
    const uint4* __restrict__ from = reinterpret_cast<const uint4*>(list[2 * cell + 1]);
    const unsigned end = min(first + piece, (unsigned)n16);
    for (unsigned i = first + threadIdx.x; i < end; i += 256) to[i] = from[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// dst[0 .. n) = 0; n16 = n / 16, dst 16-byte aligned. For fresh allocations: no line of an earlier allocation at the same address survives.
extern "C" __global__ __launch_bounds__(256) void cache_zero(uint4* __restrict__ dst, unsigned long long n16) {
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) dst[i] = z;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// dst[0 .. n8) = src[0 .. n8), 8-byte words
extern "C" __global__ __launch_bounds__(256) void cache_copy_words(unsigned long long* dst, const unsigned long long* src, unsigned long long n8) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n8; i += (unsigned long long)gridDim.x * 256) dst[i] = src[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

// The table changes of the expert cache in front of a pass that does not make them itself
extern "C" __global__ __launch_bounds__(256) void cache_write_table(const unsigned long long* list, int n) {
    write_table(list, n, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
