// M10.1 item 4: zero-copy read rate of small, randomly placed blocks from pinned host memory (the access pattern of a sparse-attention KV block cache miss), against the same
// pattern from VRAM. Standalone study tool, not engine code. Build: hipcc --offload-arch=gfx1101 -O2 -o m10_1_zc_blocks m10_1_zc_blocks.hip
// Run under the GPU lock: scripts/gpu_run.sh ./m10_1_zc_blocks
// Test 1 (throughput): G workgroups of 256 threads, each reads `nb` random blocks of `bs` bytes one after another (all threads of the workgroup read the block together, 16 B per thread
//   per step, a dependent XOR chain keeps the loads alive). Rate = bytes / (last end - first start) of the workgroups, from wall_clock64() (100 MHz).
// Test 2 (one layer's misses): m random 2 KiB blocks read by a single kernel launch, spread over the G workgroups, timed with hipEvent against an empty launch.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <random>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void rd_blocks(const uint4* base, const uint32_t* idx, int nb_per_wg, int bs16, uint4* sink, unsigned long long* tt) {
    const int wg = blockIdx.x;
    if (threadIdx.x == 0) tt[2 * wg] = wall_clock64();
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int b = 0; b < nb_per_wg; ++b) {
        const uint32_t blk = idx[wg * nb_per_wg + b];
        const uint4* p = base + size_t(blk) * bs16;
        for (int o = threadIdx.x; o < bs16; o += 256) { uint4 v = p[o]; acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; }
    }
    sink[wg * 256 + threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) tt[2 * wg + 1] = wall_clock64();
}
__global__ void empty_k() {}

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    const size_t total = size_t(1) << 30;                 // 1 GiB of source
    uint4 *hbuf = nullptr, *dbuf = nullptr, *sink = nullptr; unsigned long long* tt = nullptr; uint32_t* didx = nullptr;
    CK(hipHostMalloc(reinterpret_cast<void**>(&hbuf), total, hipHostMallocDefault));
    CK(hipMalloc(reinterpret_cast<void**>(&dbuf), total));
    CK(hipMalloc(reinterpret_cast<void**>(&sink), size_t(1024) * 256 * 16));
    CK(hipMalloc(reinterpret_cast<void**>(&tt), 4096 * 16));
    CK(hipMalloc(reinterpret_cast<void**>(&didx), 1 << 24));
    std::vector<uint32_t> init(total / 4); for (size_t i = 0; i < init.size(); ++i) init[i] = uint32_t(i * 2654435761u);
    std::memcpy(hbuf, init.data(), total); CK(hipMemcpy(dbuf, init.data(), total, hipMemcpyHostToDevice));
    std::mt19937 rng(7);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::printf("# pinned host (hipHostMalloc default) vs VRAM; 1 GiB source; wall_clock64 at 100 MHz\n");
    std::printf("test1 throughput: where, block bytes, WGs, blocks/WG, GB/s (min/median/max of 5), us per block per WG (median)\n");
    for (int bs : {2048, 4096, 16384, 65536, 1703936}) {
        const int bs16 = bs / 16; const size_t nblk = total / bs;
        for (int G : {1, 8, 32, 96, 256}) {
            int nb = std::max(8, int(std::min<size_t>(100000000 / (size_t(bs) * G), 200))); if (bs >= 1703936) nb = 4;
            for (int w = 0; w < 2; ++w) {
                const uint4* src = w ? hbuf : dbuf;
                std::vector<double> rates, us;
                for (int rep = 0; rep < 6; ++rep) {
                    std::vector<uint32_t> idx(size_t(G) * nb); for (auto& x : idx) x = rng() % nblk;
                    CK(hipMemcpy(didx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
                    rd_blocks<<<G, 256>>>(src, didx, nb, bs16, sink, tt); CK(hipDeviceSynchronize());
                    std::vector<unsigned long long> t(2 * G); CK(hipMemcpy(t.data(), tt, 2 * G * 8, hipMemcpyDeviceToHost));
                    unsigned long long s = ~0ull, e = 0; for (int g = 0; g < G; ++g) { s = std::min(s, t[2 * g]); e = std::max(e, t[2 * g + 1]); }
                    const double sec = double(e - s) / 1e8;
                    if (rep > 0) { rates.push_back(double(size_t(G) * nb * bs) / sec / 1e9); us.push_back(sec * 1e6 / nb); }
                }
                std::sort(rates.begin(), rates.end()); std::sort(us.begin(), us.end());
                std::printf("%s %8d %4d %4d  %7.2f %7.2f %7.2f  %8.2f\n", w ? "host" : "vram", bs, G, nb, rates.front(), rates[rates.size() / 2], rates.back(), us[us.size() / 2]);
            }
        }
    }
    std::printf("test2 one launch reading m random 2 KiB blocks over G WGs (hipEvent time minus an empty launch), median of 20: where m G us\n");
    float empty_ms = 0; { std::vector<float> v; for (int i = 0; i < 40; ++i) { CK(hipEventRecord(e0)); empty_k<<<96, 256>>>(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); if (i >= 10) v.push_back(ms); } std::sort(v.begin(), v.end()); empty_ms = v[v.size() / 2]; }
    std::printf("empty launch %.1f us\n", empty_ms * 1000);
    const int bs16 = 128; const size_t nblk = total / 2048;
    for (int m : {1, 4, 8, 16, 32, 64, 128, 256, 512}) for (int G : {1, 16, 96}) {
        if (G > m) continue;
        const int nb = (m + G - 1) / G;
        for (int w = 0; w < 2; ++w) {
            const uint4* src = w ? hbuf : dbuf; std::vector<float> v;
            for (int rep = 0; rep < 20; ++rep) {
                std::vector<uint32_t> idx(size_t(G) * nb); for (auto& x : idx) x = rng() % nblk;
                CK(hipMemcpy(didx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0)); rd_blocks<<<G, 256>>>(src, didx, nb, bs16, sink, tt); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
                float ms; CK(hipEventElapsedTime(&ms, e0, e1)); v.push_back(ms);
            }
            std::sort(v.begin(), v.end());
            std::printf("test2 %s m=%d G=%d  %.1f us (launch included)  %.1f us net\n", w ? "host" : "vram", m, G, v[v.size() / 2] * 1000, (v[v.size() / 2] - empty_ms) * 1000);
        }
    }
    return 0;
}
