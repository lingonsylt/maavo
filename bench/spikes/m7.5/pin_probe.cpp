// M7.5 spike: how fast can host memory be pinned for the GPU? (the expert store of Engine::open pins 17 GB: hipHostMalloc took 50-62 s)
// Host-side only: no kernel, no device allocation. Compares hipHostMalloc (default / non-coherent flags), mmap + MAP_POPULATE + hipHostRegister, and parallel allocation.
//   build: g++ -O2 -std=c++20 -I$ROCM/include -D__HIP_PLATFORM_AMD__=1 pin_probe.cpp -L$ROCM/lib -lamdhip64 -lpthread -o pin_probe
#include <chrono>
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define OK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)
int main(int argc, char** argv) {
    const std::size_t MB = argc > 1 ? std::atoi(argv[1]) : 1024;
    const std::size_t n = MB << 20;
    int cnt = 0;
    OK(hipGetDeviceCount(&cnt));
    OK(hipSetDevice(0));
    void* warm = nullptr;
    OK(hipHostMalloc(&warm, 1 << 20, hipHostMallocDefault));   // runtime init out of the timings
    auto t = now();
    void* a = nullptr;
    OK(hipHostMalloc(&a, n, hipHostMallocDefault));
    std::printf("hipHostMalloc default            %zu MiB: %7.0f ms\n", MB, (now() - t) * 1000);
    t = now(); std::memset(a, 1, n); std::printf("  memset (second touch)                  %7.0f ms\n", (now() - t) * 1000);
    t = now(); OK(hipHostFree(a)); std::printf("  hipHostFree                            %7.0f ms\n", (now() - t) * 1000);
    t = now();
    OK(hipHostMalloc(&a, n, hipHostMallocNonCoherent));
    std::printf("hipHostMalloc NonCoherent        %zu MiB: %7.0f ms\n", MB, (now() - t) * 1000);
    OK(hipHostFree(a));
    t = now();
    OK(hipHostMalloc(&a, n, hipHostMallocMapped | hipHostMallocNonCoherent));
    std::printf("hipHostMalloc Mapped+NonCoherent %zu MiB: %7.0f ms\n", MB, (now() - t) * 1000);
    OK(hipHostFree(a));
    // mmap + populate, then register
    t = now();
    void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    const double t_pop = (now() - t) * 1000;
    t = now();
    hipError_t e = hipHostRegister(m, n, hipHostRegisterDefault);
    std::printf("mmap MAP_POPULATE %7.0f ms + hipHostRegister(Default) %7.0f ms (%s)\n", t_pop, (now() - t) * 1000, hipGetErrorString(e));
    if (e == hipSuccess) { void* dp = nullptr; t = now(); e = hipHostGetDevicePointer(&dp, m, 0); std::printf("  hipHostGetDevicePointer %s (%.0f ms)\n", hipGetErrorString(e), (now() - t) * 1000); OK(hipHostUnregister(m)); }
    munmap(m, n);
    t = now();
    m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE | MAP_HUGETLB, -1, 0);
    if (m == MAP_FAILED) std::printf("mmap MAP_HUGETLB: unavailable (no reserved huge pages)\n");
    else { std::printf("mmap MAP_HUGETLB populate %.0f ms\n", (now() - t) * 1000); munmap(m, n); }
    // parallel hipHostMalloc: T threads, each n / T
    for (int T : {2, 4, 8}) {
        std::vector<void*> p(T, nullptr);
        std::vector<std::thread> th;
        t = now();
        for (int i = 0; i < T; ++i) th.emplace_back([&, i] { OK(hipHostMalloc(&p[i], n / T, hipHostMallocDefault)); });
        for (auto& x : th) x.join();
        std::printf("hipHostMalloc %d threads x %zu MiB: %7.0f ms\n", T, MB / T, (now() - t) * 1000);
        for (void* q : p) OK(hipHostFree(q));
    }
    return 0;
}
