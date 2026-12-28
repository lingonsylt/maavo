// maavo_gpu_tests entry point: runs the registered GPU tests, or skips with a reason when no free
// gfx1101 device is present (docs/spec/engine_architecture.md section 8).
//   maavo_gpu_tests [name-filter]
#include <cstdio>
#include <string>

#include "gpu/device.h"
#include "gpu_pool.h"
#include "test_framework.h"

namespace gputest {
maavo::gpu::DeviceInfo g_device;
}

int main(int argc, char** argv) {
    gputest::reserve_mib();   // before this process holds VRAM itself
    std::string why;
    maavo::gpu::DeviceInfo d;
    try {
        if (!maavo::gpu::find_gfx1101(d, why)) {
            std::printf("SKIPPED: no gfx1101 GPU: %s\n", why.c_str());
            return 0;
        }
        MAAVO_HIP(hipSetDevice(d.index));
        std::size_t free_b = 0, total_b = 0;
        maavo::gpu::vram_info(free_b, total_b);
        const std::size_t used = total_b - free_b;
        if (used > (std::size_t(1) << 30)) {
            std::printf("SKIPPED: GPU busy: %zu MiB of VRAM already in use (> 1024 MiB); stop the model server and rerun\n",
                        used >> 20);
            return 0;
        }
        gputest::g_device = d;
        std::printf("device: %s (%s), %d CUs, VRAM in use before tests: %zu MiB\n", d.name.c_str(), d.arch.c_str(),
                    d.compute_units, used >> 20);
    } catch (const std::exception& e) {
        std::printf("SKIPPED: GPU runtime unavailable: %s\n", e.what());
        return 0;
    }
    const int rc = mft::run_all(argc > 1 ? argv[1] : nullptr);
    gputest::pool_close();   // M7.5: the shared engine and the pinned store are destroyed while the HIP runtime is still alive
    gputest::pool_release_store();
    return rc;
}
