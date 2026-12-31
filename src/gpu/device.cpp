#include "gpu/device.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <stdexcept>

#include "core/gpu_info.h"
#include "platform/platform.h"
#include "platform/platform_ext.h"

namespace maavo::gpu {

bool find_gfx1101(DeviceInfo& out, std::string& why) {
    // What the runtime takes of the VRAM is missing for the experts. It reads these at its first call:
    platform::default_env("GPU_MAX_HW_QUEUES", "1");                // streams of the same priority share a queue. Each one costs 27.5 MiB, and only copies run beside another kernel (ExpertCache::copy_stream)
    platform::default_env("HSA_SCRATCH_SINGLE_LIMIT", "33554432");  // scratch memory held ready for a queue: 32 MiB instead of 140. A kernel that needs more gets it for one launch; the largest in production needs 10
    int n = 0;
    hipError_t e = hipGetDeviceCount(&n);
    if (e != hipSuccess) {
        why = std::string("hipGetDeviceCount failed: ") + hipGetErrorString(e);
        return false;
    }
    int best = -1;
    std::size_t best_vram = 0;
    std::string seen;
    for (int i = 0; i < n; ++i) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, i) != hipSuccess) continue;
        std::string arch = p.gcnArchName;
        seen += (seen.empty() ? "" : ", ") + arch;
        if (arch.compare(0, 7, "gfx1101") == 0 && p.totalGlobalMem > best_vram) {
            best = i;
            best_vram = p.totalGlobalMem;
        }
    }
    if (best < 0) {
        why = "no gfx1101 device among " + std::to_string(n) + " HIP devices (" + seen + ")";
        return false;
    }
    hipDeviceProp_t p;
    MAAVO_HIP(hipGetDeviceProperties(&p, best));
    out.index = best;
    out.name = p.name;
    out.arch = p.gcnArchName;
    out.arch = out.arch.substr(0, out.arch.find(':'));
    out.vram_total = p.totalGlobalMem;
    out.compute_units = p.multiProcessorCount;
    out.wave_size = p.warpSize;
    out.clock_khz = p.clockRate;
    out.l2_bytes = p.l2CacheSize;
    out.max_shared_per_block = static_cast<int>(p.sharedMemPerBlock);
    return true;
}

DeviceInfo select_gfx1101() {
    DeviceInfo d;
    std::string why;
    if (!find_gfx1101(d, why)) throw std::runtime_error("unavailable: " + why);
    MAAVO_HIP(hipSetDevice(d.index));
    return d;
}

void vram_info(std::size_t& free_bytes, std::size_t& total_bytes) {
    MAAVO_HIP(hipMemGetInfo(&free_bytes, &total_bytes));
}

FreeVram::FreeVram(int device) {
    char id[64] = {};
    MAAVO_HIP(hipDeviceGetPCIBusId(id, sizeof id, device));
    const GpuInventory all = discover_gpus(platform::system_fs());
    GpuSelection card;
    if (all.ok) card = select_primary_gpu(all.cards, id); else card.error = all.error;
    if (!card.ok) throw std::runtime_error("unavailable: the VRAM counter of the card " + std::string(id) + ": " + card.error);
    const GpuCard& c = all.cards[card.index];
    if (c.vram_total <= 0 || c.vram_used < 0) throw std::runtime_error("unavailable: " + c.card + " has no mem_info_vram_used");
    used_ = c.device_dir + "/mem_info_vram_used";
    total_ = static_cast<std::size_t>(c.vram_total);
}
std::size_t FreeVram::operator()() const {
    std::string text;
    std::size_t used = 0;
    if (!sysfs_read_value(platform::system_fs(), used_, text) || std::from_chars(text.data(), text.data() + text.size(), used).ec != std::errc()) throw std::runtime_error("unavailable: " + used_ + " cannot be read");
    return total_ - std::min(total_, used);
}

} // namespace maavo::gpu
