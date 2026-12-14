// M3.7 spike: does a scalar load with glc see an atomic add of another workgroup?  variants: 0 = s_load glc, 1 = s_load glc dlc, 2 = s_load glc + s_dcache_inv, 3 = vector load glc
#include <hip/hip_runtime.h>
#include <cstdio>
#define AGENT __HIP_MEMORY_SCOPE_AGENT
__device__ __forceinline__ unsigned sl(const void* p, int var) {
    unsigned v;
    if (var == 0) asm volatile("s_load_b32 %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    else if (var == 1) asm volatile("s_load_b32 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    else if (var == 2) asm volatile("s_dcache_inv\n\ts_load_b32 %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    else if (var == 3) asm volatile("s_gl1_inv\n\ts_load_b32 %0, %1, 0x0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    else v = __hip_atomic_load((const unsigned*)p, __ATOMIC_RELAXED, AGENT);
    return v;
}
__global__ void k(unsigned* c, int var, unsigned* out) {
    if (blockIdx.x == 0) {
        // delay then arrive
        unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 100000) {}   // 1 ms
        if (threadIdx.x == 0) __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, AGENT);
    } else if (threadIdx.x < 32) {
        unsigned long long t0 = wall_clock64();
        unsigned spins = 0, v = 0;
        while ((v = sl(c, var)) < 1) { ++spins; if (wall_clock64() - t0 > 30000000ull) break; }
        if (threadIdx.x == 0) { out[blockIdx.x * 2] = v; out[blockIdx.x * 2 + 1] = spins; }
    }
}
int main() {
    unsigned *c, *out; hipMalloc(&c, 4096); hipMalloc(&out, 4096);
    for (int var = 0; var < 5; ++var) {
        hipMemset(c, 0, 4096); hipMemset(out, 0, 4096);
        hipLaunchKernelGGL(k, dim3(4), dim3(256), 0, 0, c, var, out);
        hipDeviceSynchronize();
        unsigned h[8]; hipMemcpy(h, out, 32, hipMemcpyDeviceToHost);
        printf("variant %d: wg1 saw %u after %u spins; wg2 %u/%u\n", var, h[2], h[3], h[4], h[5]);
    }
}
