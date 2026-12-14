// Kernels that exist only for the benchmarks (M3.1): a plain streaming-read roofline reference.
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Each wave streams contiguous 16B-per-lane chunks (fully coalesced); `n_chunks` uint4 elements, grid-stride.
extern "C" __global__ __launch_bounds__(256) void bw_read(const uint4* __restrict__ p, size_t n_chunks,
                                                          unsigned* __restrict__ out) {
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    size_t i = gid;
    for (; i + 3 * stride < n_chunks; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n_chunks; i += stride) {
        const uint4 a = p[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;   // keeps the loads alive
}
