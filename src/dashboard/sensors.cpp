#include "dashboard/sensors.h"

#include <cstdlib>
#include <vector>

namespace maavo::dashboard {

std::optional<double> Sensors::number(const std::string& path, double scale) const {
    std::string v;
    if (!sysfs_read_value(fs_, path, v)) return std::nullopt;
    char* end = nullptr;
    const double d = std::strtod(v.c_str(), &end);
    if (end == v.c_str()) return std::nullopt;
    return d * scale;
}

// The card with the most VRAM, as scripts/maavo.sh picks it (the iGPU reports some too).
bool Sensors::find(std::string& why) {
    std::vector<std::string> names;
    std::string err;
    if (!fs_.list(root_, names, err)) { why = err; return false; }
    double best = 0;
    dev_.clear();
    hwmon_.clear();
    for (const auto& n : names) {
        if (n.rfind("card", 0) != 0 || n.find_first_not_of("0123456789", 4) != std::string::npos || n.size() == 4) continue;
        const std::string dev = root_ + "/" + n + "/device";
        const auto v = number(dev + "/mem_info_vram_total", 1);
        if (v && *v > best) { best = *v; dev_ = dev; }
    }
    if (dev_.empty()) { why = "no card with VRAM information in " + root_; return false; }
    std::vector<std::string> hw;
    if (fs_.list(dev_ + "/hwmon", hw, err))
        for (const auto& h : hw)
            if (h.rfind("hwmon", 0) == 0) { hwmon_ = dev_ + "/hwmon/" + h; break; }
    return true;
}

Readings Sensors::read() {
    Readings r;
    std::string why;
    // Again while the temperature sensors are missing (the driver may still be loading at boot), and now and then for a bigger card that appeared late.
    if ((dev_.empty() || hwmon_.empty() || ++reads_ % 64 == 0) && !find(why)) { r.note = "unavailable: " + why; return r; }
    std::string state;
    if (sysfs_read_value(fs_, dev_ + "/power/runtime_status", state) && state == "suspended") {   // reading the sensors would wake the card
        r.note = "unavailable: the graphics card is asleep";
        return r;
    }
    const double mib = 1.0 / (1024.0 * 1024.0);
    r.vram_total_mib = number(dev_ + "/mem_info_vram_total", mib);
    r.vram_used_mib = number(dev_ + "/mem_info_vram_used", mib);
    r.gpu_busy = number(dev_ + "/gpu_busy_percent", 1);
    if (!r.vram_used_mib) { r.note = "unavailable: " + dev_ + " cannot be read"; dev_.clear(); hwmon_.clear(); return r; }   // look again next time
    if (hwmon_.empty()) { r.note = "unavailable: no temperature and power sensors (hwmon)"; return r; }
    r.power_w = number(hwmon_ + "/power1_average", 1e-6);
    r.power_cap_w = number(hwmon_ + "/power1_cap", 1e-6);
    r.sclk_mhz = number(hwmon_ + "/freq1_input", 1e-6);
    r.mclk_mhz = number(hwmon_ + "/freq2_input", 1e-6);
    for (int i = 1; i <= 3; ++i) {
        const std::string t = hwmon_ + "/temp" + std::to_string(i);
        std::string label;
        if (!sysfs_read_value(fs_, t + "_label", label)) continue;
        const auto v = number(t + "_input", 1e-3);
        if (label == "edge") r.temp_edge = v;
        else if (label == "junction") r.temp_junction = v;
        else if (label == "mem") r.temp_mem = v;
    }
    return r;
}

} // namespace maavo::dashboard
