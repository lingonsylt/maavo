// M7.5 spike: why does the expert-store build of Engine::open take 90-105 s (hipHostMalloc 50-62 s of it) although pinning 1 GiB takes 59 ms (pin_probe)?
// Reproduces the build loop on a model file: per "layer" one hipHostMalloc of CH MiB, then 8 threads copy CH MiB out of the mmap'd file. Variants:
//   0  as the engine does it
//   1  after the copy of a layer: madvise(MADV_PAGEOUT) on its source range (the clean file pages of the layer leave the page cache at once)
//   2  MADV_SEQUENTIAL on the mapping + variant 1
//   3  pread() into the pinned buffer (8 threads), POSIX_FADV_DONTNEED behind it (no mmap faults at all)
//   4  all hipHostMalloc calls first (the whole 17 GB), then the copies (what Engine::open does since M7.5)
//   5  as 4, but the hipHostMalloc calls come from 4 threads
// The file's page cache is dropped first (posix_fadvise DONTNEED, no root needed). Host side only: no kernel, no device memory.
//   usage: open_probe <gguf> <variant> [GiB = 17] [chunk MiB = 416]
#include <chrono>
#include <hip/hip_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define OK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)
static void meminfo(const char* tag) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    char l[256]; long avail = 0, cached = 0, free_ = 0;
    while (std::fgets(l, sizeof l, f)) { std::sscanf(l, "MemAvailable: %ld", &avail); std::sscanf(l, "Cached: %ld", &cached); std::sscanf(l, "MemFree: %ld", &free_); }
    std::fclose(f);
    std::printf("  [%s] MemFree %ld MiB, Cached %ld MiB, MemAvailable %ld MiB\n", tag, free_ / 1024, cached / 1024, avail / 1024);
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const int var = std::atoi(argv[2]);
    const std::size_t total = (argc > 3 ? std::atoll(argv[3]) : 17) << 30, ch = (argc > 4 ? std::atoll(argv[4]) : 416) << 20;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    OK(hipSetDevice(0));
    void* warm; OK(hipHostMalloc(&warm, 1 << 20, hipHostMallocDefault));
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    meminfo("start, file cache dropped");
    const std::size_t n = total / ch;
    const unsigned char* src = nullptr;
    if (var != 3) {
        const off_t sz = lseek(fd, 0, SEEK_END);
        src = static_cast<const unsigned char*>(mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0));
        if (src == MAP_FAILED) { std::perror("mmap"); return 1; }
        if (var == 2) madvise(const_cast<unsigned char*>(src), sz, MADV_SEQUENTIAL);
    }
    std::vector<void*> buf(n, nullptr);
    double t_pin = 0, t_cp = 0;
    const double t0 = now();
    auto pin = [&](std::size_t i) { const double t = now(); OK(hipHostMalloc(&buf[i], ch, hipHostMallocDefault)); t_pin += now() - t; };
    auto copy = [&](std::size_t i) {
        const double t = now();
        std::vector<std::thread> th;
        for (int k = 0; k < 8; ++k)
            th.emplace_back([&, k] {
                const std::size_t a = ch / 8 * k, b = k == 7 ? ch : ch / 8 * (k + 1);
                if (var == 3) { std::size_t o = 0; while (o < b - a) { const ssize_t r = pread(fd, static_cast<unsigned char*>(buf[i]) + a + o, b - a - o, off_t(i * ch + a + o)); if (r <= 0) break; o += std::size_t(r); } }
                else std::memcpy(static_cast<unsigned char*>(buf[i]) + a, src + i * ch + a, b - a);
            });
        for (auto& x : th) x.join();
        if (var == 1 || var == 2) madvise(const_cast<unsigned char*>(src) + i * ch, ch, MADV_PAGEOUT);
        if (var == 3) posix_fadvise(fd, off_t(i * ch), off_t(ch), POSIX_FADV_DONTNEED);
        t_cp += now() - t;
    };
    if (var == 5) {
        const double t = now(); std::vector<std::thread> th;
        for (int k = 0; k < 4; ++k) th.emplace_back([&, k] { for (std::size_t i = k; i < n; i += 4) OK(hipHostMalloc(&buf[i], ch, hipHostMallocDefault)); });
        for (auto& x : th) x.join(); t_pin = now() - t; meminfo("all pinned (4 threads)");
        for (std::size_t i = 0; i < n; ++i) copy(i);
    } else if (var == 4) { for (std::size_t i = 0; i < n; ++i) pin(i); meminfo("all pinned"); for (std::size_t i = 0; i < n; ++i) copy(i); }
    else for (std::size_t i = 0; i < n; ++i) { pin(i); copy(i); if (i % 10 == 9) { std::printf("  chunk %zu: pin so far %.1f s, copy so far %.1f s\n", i + 1, t_pin, t_cp); } }
    std::printf("variant %d: %zu GiB in %.1f s total: hipHostMalloc %.1f s, copy %.1f s (%.2f GB/s)\n", var, total >> 30, now() - t0, t_pin, t_cp, double(total) / 1e9 / (now() - t0));
    meminfo("end");
    return 0;
}
