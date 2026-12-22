#pragma once
// GPU and memory readings for the dashboard (task M13.1). Read-only sysfs through the SysFs interface; never talks to the GPU runtime.
// A reading that cannot be had stays empty and `note` says why.
#include <optional>
#include <string>

#include "core/sysfs.h"

namespace maavo::dashboard {

struct Readings {
    std::optional<double> vram_total_mib, vram_used_mib, gpu_busy, power_w, power_cap_w, temp_edge, temp_junction, temp_mem, sclk_mhz, mclk_mhz;
    std::optional<double> ram_total_mib, ram_available_mib;
    std::string note;   // "" or "unavailable: <reason>"
};

class Sensors {
public:
    explicit Sensors(const SysFs& fs, std::string drm_root = "/sys/class/drm") : fs_(fs), root_(std::move(drm_root)) {}
    Readings read();   // GPU part only; the caller adds the memory numbers

private:
    bool find(std::string& why);
    std::optional<double> number(const std::string& path, double scale) const;
    const SysFs& fs_;
    std::string root_, dev_, hwmon_;
    unsigned reads_ = 0;
};

} // namespace maavo::dashboard
