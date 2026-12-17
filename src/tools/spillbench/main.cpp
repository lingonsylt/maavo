// maavo-spillbench (task M10.6a): the sequential direct-I/O write and read rates of a directory, measured through the platform spill layer (platform_spill.h) the
// way the park spill tier uses it: one file, chunks of --chunk-mib written / read by --threads threads (thread t takes chunks t, t + T, ...), so T requests are in
// flight. No root, no fio. The file is deleted at the end.
//   maavo-spillbench --dir D [--mib 2048] [--chunk-mib 16] [--threads 4] [--reps 3]
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "platform/platform.h"
#include "platform/platform_spill.h"

using namespace maavo;

int main(int argc, char** argv) {
    std::string dir;
    std::size_t mib = 2048, chunk_mib = 16;
    int threads = 4, reps = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--dir") dir = val();
        else if (a == "--mib") mib = std::strtoull(val(), nullptr, 10);
        else if (a == "--chunk-mib") chunk_mib = std::strtoull(val(), nullptr, 10);
        else if (a == "--threads") threads = std::atoi(val());
        else if (a == "--reps") reps = std::atoi(val());
        else { std::fprintf(stderr, "usage: maavo-spillbench --dir D [--mib 2048] [--chunk-mib 16] [--threads 4] [--reps 3]\n"); return 2; }
    }
    if (dir.empty() || mib == 0 || chunk_mib == 0 || threads < 1 || reps < 1) { std::fprintf(stderr, "maavo-spillbench: --dir is required; sizes, threads and reps must be > 0\n"); return 2; }
    std::string note, err;
    if (!platform::spill_prepare_dir(dir, note, err)) { std::fprintf(stderr, "spill dir: %s\n", err.c_str()); return 1; }
    const std::size_t chunk = chunk_mib << 20, total = mib << 20, n = (total + chunk - 1) / chunk;
    std::printf("dir %s (%s), file %zu MiB, chunk %zu MiB, threads %d, reps %d\n", dir.c_str(), note.c_str(), mib, chunk_mib, threads, reps);
    std::vector<void*> buf(static_cast<std::size_t>(threads));
    for (auto& b : buf) {
        b = platform::aligned_alloc(chunk);
        if (!b) { std::fprintf(stderr, "aligned_alloc failed\n"); return 1; }
        std::memset(b, 0, chunk);
    }
    const std::string path = dir + "/spillbench.bin";
    bool ok = true;
    for (int rep = 0; rep < reps && ok; ++rep) {
        platform::SpillFile f;
        auto t0 = std::chrono::steady_clock::now();
        if (!platform::spill_create(path, total, f, err)) { std::fprintf(stderr, "create: %s\n", err.c_str()); return 1; }
        const double alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::atomic<bool> fail{false};
        std::string terr[64];
        auto run = [&](bool write) {
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t)
                th.emplace_back([&, t] {
                    auto* p = static_cast<std::uint64_t*>(buf[static_cast<std::size_t>(t)]);
                    for (std::size_t k = static_cast<std::size_t>(t); k < n && !fail; k += static_cast<std::size_t>(threads)) {
                        const std::size_t len = std::min(chunk, total - k * chunk);
                        if (write) {
                            p[0] = k * 2654435761u + static_cast<std::uint64_t>(rep);   // a marker per chunk, checked after the read
                            if (!platform::spill_pwrite(f, k * chunk, p, len, terr[t % 64])) fail = true;
                        } else {
                            if (!platform::spill_pread(f, k * chunk, p, len, terr[t % 64])) fail = true;
                            else if (p[0] != k * 2654435761u + static_cast<std::uint64_t>(rep)) { terr[t % 64] = "content mismatch in chunk " + std::to_string(k); fail = true; }
                        }
                    }
                });
            for (auto& x : th) x.join();
        };
        t0 = std::chrono::steady_clock::now();
        run(true);
        const double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        platform::spill_close(f);
        std::uint64_t size = 0;
        if (!fail && !platform::spill_open_read(path, f, size, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        t0 = std::chrono::steady_clock::now();
        if (!fail) run(false);
        const double r = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        platform::spill_close(f);
        if (fail) {
            for (int t = 0; t < threads && t < 64; ++t) if (!terr[t].empty()) std::fprintf(stderr, "thread %d: %s\n", t, terr[t].c_str());
            ok = false;
            break;
        }
        std::printf("rep %d: fallocate %.1f ms, write %.1f ms = %.3f GB/s, read %.1f ms = %.3f GB/s\n", rep, alloc_ms, w * 1e3, static_cast<double>(total) / w / 1e9, r * 1e3,
                    static_cast<double>(total) / r / 1e9);
    }
    platform::spill_remove(path, err);
    for (auto* b : buf) platform::aligned_free(b);
    return ok ? 0 : 1;
}
