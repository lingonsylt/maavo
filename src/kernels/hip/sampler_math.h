// Arithmetic of the GPU sampler shared by sampler.hip and the in-round sampler (small_sampler.h): RNG, monotone float key, fixed-point weights. One definition, so that both
// produce the same bits. The CPU reference is src/core/sampling.h.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace smp_math {
typedef unsigned long long u64;

// ---- RNG: must stay identical to src/core/sampling.h ----
__device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ u64 rng64(u64 seed, u64 index, u64 role) { return mix64(mix64(mix64(seed) ^ index) ^ role); }
__device__ __forceinline__ double unit_double(u64 r) { return (double)(r >> 11) * (1.0 / 9007199254740992.0); }
__device__ __forceinline__ u64 mulhi64(u64 a, u64 b) { return __umul64hi(a, b); }

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ u64 wgt(float e) { return (u64)(e * 17592186044416.0f); }   // 2^44

// kept weight of one element (0: not kept)
__device__ __forceinline__ u64 elemw(float zv, int idx, float zmax, int zarg, float invT, float min_p, unsigned kappa, int tlast, int greedy) {
    if (greedy) return idx == zarg ? 1ull : 0ull;
    if (fkey(zv) < kappa) return 0;
    const float dd = zv - zmax;
    const float a = dd * invT;
    if (min_p > 0.f && expf(tlast ? dd : a) < min_p) return 0;
    return wgt(expf(a));
}

} // namespace smp_math
