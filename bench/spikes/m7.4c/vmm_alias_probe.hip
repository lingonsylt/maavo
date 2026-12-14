// M7.4c probe: can one physical handle (hipMemCreate) be mapped into two VA ranges at once, and do a shader write through one range and a read through the other agree?
// Also: does hipMemMap accept offset != 0 / size smaller than the handle (would let a 2 MiB KV chunk alias a part of a bigger arena chunk)?
//   hipcc -O2 --offload-arch=gfx1101 vmm_alias_probe.hip -o vmm_alias_probe && scripts/gpu_run.sh ./vmm_alias_probe
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 1; } } while (0)
__global__ void fill(uint32_t* p, size_t n, uint32_t seed) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = seed + (uint32_t)i * 2654435761u; }
__global__ void check(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* bad) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) if (p[i] != seed + (uint32_t)i * 2654435761u) atomicAdd(bad, 1ull); }
int main() {
    hipMemAllocationProp prop{}; prop.type = hipMemAllocationTypePinned; prop.location.type = hipMemLocationTypeDevice; int dev = 0; CK(hipGetDevice(&dev)); prop.location.id = dev;
    size_t g = 0; CK(hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended));
    std::printf("granularity %zu\n", g);
    const int N = 64;                                   // chunks
    std::vector<hipMemGenericAllocationHandle_t> h(N);
    for (int i = 0; i < N; ++i) CK(hipMemCreate(&h[i], g, &prop, 0));
    void *va = nullptr, *vb = nullptr;
    CK(hipMemAddressReserve(&va, N * g, 0, nullptr, 0)); CK(hipMemAddressReserve(&vb, N * g, 0, nullptr, 0));
    // VA a: chunk i -> handle i; VA b: chunk i -> handle N-1-i (reversed alias)
    for (int i = 0; i < N; ++i) { CK(hipMemMap((char*)va + i * g, g, 0, h[i], 0)); CK(hipMemMap((char*)vb + i * g, g, 0, h[N - 1 - i], 0)); }
    hipMemAccessDesc ad{}; ad.location = prop.location; ad.flags = hipMemAccessFlagsProtReadWrite;
    CK(hipMemSetAccess(va, N * g, &ad, 1)); CK(hipMemSetAccess(vb, N * g, &ad, 1));
    unsigned long long* bad; CK(hipMalloc(&bad, 8)); CK(hipMemset(bad, 0, 8));
    const size_t words = g / 4;
    // write through a, read through b (chunk i of b == chunk N-1-i of a)
    for (int i = 0; i < N; ++i) fill<<<256, 256>>>((uint32_t*)((char*)va + i * g), words, 1000 + i);
    CK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) check<<<256, 256>>>((uint32_t*)((char*)vb + (N - 1 - i) * g), words, 1000 + i, bad);
    CK(hipDeviceSynchronize());
    unsigned long long hb = 0; CK(hipMemcpy(&hb, bad, 8, hipMemcpyDeviceToHost));
    std::printf("alias a->b: %llu mismatching words of %zu\n", hb, (size_t)N * words);
    // write through b, read through a, plus host readback of one chunk through each
    CK(hipMemset(bad, 0, 8));
    for (int i = 0; i < N; ++i) fill<<<256, 256>>>((uint32_t*)((char*)vb + i * g), words, 77 + i);
    CK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) check<<<256, 256>>>((uint32_t*)((char*)va + (N - 1 - i) * g), words, 77 + i, bad);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(&hb, bad, 8, hipMemcpyDeviceToHost));
    std::printf("alias b->a: %llu mismatching words\n", hb);
    // unmap one mapping of a handle, the other stays usable
    CK(hipMemUnmap(vb, N * g));
    CK(hipMemset(bad, 0, 8));
    for (int i = 0; i < N; ++i) fill<<<256, 256>>>((uint32_t*)((char*)va + i * g), words, 5 + i);
    for (int i = 0; i < N; ++i) check<<<256, 256>>>((uint32_t*)((char*)va + i * g), words, 5 + i, bad);
    CK(hipDeviceSynchronize()); CK(hipMemcpy(&hb, bad, 8, hipMemcpyDeviceToHost));
    std::printf("after unmapping b, a still works: %llu mismatches\n", hb);
    // offset / partial size mapping of a bigger handle
    hipMemGenericAllocationHandle_t big; CK(hipMemCreate(&big, 4 * g, &prop, 0));
    void* vc = nullptr; CK(hipMemAddressReserve(&vc, 4 * g, 0, nullptr, 0));
    hipError_t e1 = hipMemMap(vc, g, 0, big, 0);
    std::printf("hipMemMap(size g of a 4g handle, offset 0): %s\n", hipGetErrorString(e1));
    hipError_t e2 = hipMemMap((char*)vc + g, g, g, big, 0);
    std::printf("hipMemMap(size g, offset g of a 4g handle): %s\n", hipGetErrorString(e2));
    std::printf("probe done\n");
    return 0;
}
