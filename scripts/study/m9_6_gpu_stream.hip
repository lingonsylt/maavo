// M9.6 study tool (NOT engine code): a GPU kernel that streams expert-sized records (1,703,936 B, random picks) from a pinned host buffer, zero-copy over PCIe,
// the access pattern of the window / MoE kernels reading missed experts. Used as the "concurrent GPU kernel reading the pinned store" condition for the CPU expert
// benchmark. Prints one line per kernel launch: wall-clock epoch milliseconds at the end of the launch, bytes read, launch ms.
//   m9_6_gpu_stream --secs 30 [--stop-file F] [--pool-mb 1744] [--wgs 240] [--per-wg 2] [--unroll 4|8|16]
// Build: scripts/study/m9_6_build.sh (hipcc --offload-arch=gfx1101 -O2). Run under scripts/gpu_run.sh.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <sys/stat.h>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); std::exit(1); } } while (0)
constexpr size_t kRec = 1703936;

template <int U>
__global__ void stream(const uint4* base, const uint32_t* idx, int per_wg, uint4* sink) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    const size_t n16 = kRec / 16;   // 106496 uint4 per record
    for (int i = 0; i < per_wg; ++i) {
        const uint4* p = base + size_t(idx[blockIdx.x * per_wg + i]) * n16;
        for (size_t o = threadIdx.x; o < n16; o += 256 * U) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = p[o + 256 * u];
#pragma unroll
            for (int u = 0; u < U; ++u) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
        }
    }
    sink[blockIdx.x * 256 + threadIdx.x] = acc;
}

int main(int argc, char** argv) {
    double secs = 20; std::string stop; size_t pool_mb = 1744; int wgs = 240, per_wg = 2, unroll = 4;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--secs")) secs = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--stop-file")) stop = argv[i + 1];
        else if (!std::strcmp(argv[i], "--pool-mb")) pool_mb = std::atoll(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--wgs")) wgs = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--per-wg")) per_wg = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--unroll")) unroll = std::atoi(argv[i + 1]);
    }
    const size_t nrec = pool_mb * 1048576 / kRec;
    uint8_t* host; CK(hipHostMalloc((void**)&host, nrec * kRec));
    { std::mt19937_64 r(5); uint64_t* q = (uint64_t*)host; for (size_t i = 0; i < nrec * kRec / 8; ++i) q[i] = r(); }   // touch every page with non-zero data
    std::vector<uint32_t> idx(size_t(wgs) * per_wg); std::mt19937 rng(9);
    uint32_t* didx; CK(hipMalloc(&didx, idx.size() * 4)); uint4* sink; CK(hipMalloc(&sink, size_t(wgs) * 256 * 16));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const double bytes_per = double(idx.size()) * kRec;
    auto epoch_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    const auto t_start = std::chrono::steady_clock::now(); double tot = 0; int n = 0;
    std::printf("# pool %zu records (%.2f GB pinned), %d WGs x %d records per launch = %.1f MB per launch\n", nrec, nrec * kRec / 1e9, wgs, per_wg, bytes_per / 1e6);
    for (;;) {
        for (auto& v : idx) v = rng() % nrec;
        CK(hipMemcpy(didx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
        CK(hipEventRecord(e0)); if (unroll == 8) hipLaunchKernelGGL(stream<8>, dim3(wgs), dim3(256), 0, 0, (const uint4*)host, didx, per_wg, sink); else if (unroll == 16) hipLaunchKernelGGL(stream<16>, dim3(wgs), dim3(256), 0, 0, (const uint4*)host, didx, per_wg, sink); else hipLaunchKernelGGL(stream<4>, dim3(wgs), dim3(256), 0, 0, (const uint4*)host, didx, per_wg, sink); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("L %.1f %.0f %.3f\n", epoch_ms(), bytes_per, ms); tot += bytes_per; ++n;
        if (n % 8 == 0) std::fflush(stdout);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        struct stat sb;
        if (el > secs || (!stop.empty() && stat(stop.c_str(), &sb) == 0)) break;
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("# total %.2f GB in %.2f s (includes the per-launch index copy and launch gaps) = %.2f GB/s average\n", tot / 1e9, el, tot / el / 1e9);
    return 0;
}
