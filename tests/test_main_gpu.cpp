// maavo_gpu_tests [name-filter]
#include "gpu_pool.h"
#include "gpu_test_main.h"

namespace gputest {
maavo::gpu::DeviceInfo g_device;
}

int main(int argc, char** argv) {
    if (!gputest::take_device(gputest::g_device)) return 0;
    const int rc = mft::run_all(argc > 1 ? argv[1] : nullptr);
    gputest::pool_close();   // M7.5: the shared engine and the pinned store are destroyed while the HIP runtime is still alive
    gputest::pool_release_store();
    return rc;
}
