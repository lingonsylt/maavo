#pragma once
// Reserve VRAM and compute units as in maavo start monitors. Relying on
// hipMemGetInfo alone can starve the display compositor and crash the desktop.
// The VRAM: what others hold plus 3072 MiB, at least 5120 MiB. MAAVO_TEST_RESERVE_MIB=N overrides it, for a card without a desktop.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "core/gpu_info.h"
#include "platform/platform_ext.h"

namespace gputest {

// VRAM that programs hold now, in MiB, by the driver's count; -1: unavailable. The test program before this one may still be giving its memory back:
// the count is read until it has not fallen for half a second.
inline int vram_held_mib() {
    long long least = -1;
    for (int same = 0, reads = 0; same < 5 && reads < 200; ++reads) {
        long long total = -1, used = -1;   // of the card with the most VRAM: the processor's own graphics is a card too
        for (const auto& c : maavo::discover_gpus(maavo::platform::system_fs()).cards)
            if (c.vram_total > total) { total = c.vram_total; used = c.vram_used; }
        if (used < 0) return -1;
        if (least < 0 || used < least) { least = used; same = 0; }
        else ++same;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return static_cast<int>(least >> 20);
}

// Measured at the first call: call it before the process allocates VRAM.
inline int reserve_mib() {
    static const int mib = [] {
        if (const char* e = std::getenv("MAAVO_TEST_RESERVE_MIB")) return std::atoi(e);
        const int others = vram_held_mib();
        const int r = std::max(5120, others + 3072);
        if (others >= 0) std::printf("other programs hold %d MiB of VRAM: test engines leave %d MiB free\n", others, r);
        else std::printf("VRAM of other programs unavailable: test engines leave %d MiB free\n", r);
        return r;
    }();
    return mib;
}

// Workgroups of an engine whose test does not say how many: 52 of 60 compute units. MAAVO_TEST_WGS=60 tests the headless setting, for a card without a desktop.
inline int workgroups() {
    static const int n = [] { const char* e = std::getenv("MAAVO_TEST_WGS"); return e ? std::atoi(e) : 52; }();
    return n;
}

} // namespace gputest
