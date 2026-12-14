#pragma once
// GPU discovery and identity from sysfs and the KFD topology (task 0.2c).
// Pure logic on top of the SysFs interface: every amdgpu DRM card is
// enumerated, matched to its KFD node by PCI location, and the primary GPU is
// the one with the largest VRAM (or the --gpu override). Anything a file does
// not provide stays "not present" with a reason; nothing is guessed except
// where a value is explicitly tagged "estimated" (PCI-id table).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/sysfs.h"

namespace maavo {

// ---------- KFD topology ----------
struct KfdNode {
    bool ok = false;
    int index = -1;                       // topology node number
    std::string name;                     // contents of nodes/N/name ("" if absent)
    std::string name_error;               // why name is empty
    std::map<std::string, unsigned long long> props;

    long long get(const char* key, long long fallback = -1) const;
    bool is_gpu() const { return get("simd_count", 0) > 0; }
    long long cu_count() const;           // simd_count / simd_per_cu, -1 if unknown
    std::string gfx_name() const;         // from gfx_target_version, "" if 0/absent
    std::string bdf() const;              // from domain + location_id, "" if absent
};
KfdNode parse_kfd_properties(const std::string& text);
// 110001 -> "gfx1101" (major, minor, stepping; the last two as hex digits).
std::string gfx_name_from_version(unsigned long long gfx_target_version);
// domain 0, location_id 0x300 -> "0000:03:00.0".
std::string bdf_from_location(unsigned long long domain, unsigned long long location_id);

// ---------- small sysfs text parsers ----------
struct DpmLevel {
    std::string index;
    long mhz = 0;
    bool active = false;
};
// Lines like "1: 2124Mhz *" (the index token is kept verbatim: the real
// capture contains "S: 35Mhz *").
std::vector<DpmLevel> parse_dpm_levels(const std::string& text);
// pp_power_profile_mode: returns the "<index> <NAME>" of the line carrying
// the '*' marker, "" when none is marked.
std::string parse_active_power_profile(const std::string& text);
// "16.0 GT/s PCIe" -> 16.0 ; 0 when unparseable.
double parse_pcie_gts(const std::string& speed_text);
const char* pcie_gen_name(double gts);
// Usable bytes per second after line encoding (8b/10b below 8 GT/s, 128b/130b
// up to 32 GT/s). NaN for speeds that are not modelled (gen 6) or bad input.
double pcie_link_bytes_per_second(double gts, long width);

// ---------- PCI hops ----------
struct PciPathHop {
    std::string bdf;
    std::string dir;                      // absolute sysfs directory of this hop
};
// "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/..." -> hops root->leaf.
std::vector<PciPathHop> pci_hops_from_path(const std::string& resolved_path);

struct PciHop {
    std::string bdf;
    std::string role;                     // root port / switch or bridge port / endpoint
    bool have_cur = false, have_max = false;
    std::string cur_speed, max_speed;
    double cur_gts = 0.0, max_gts = 0.0;
    long cur_width = -1, max_width = -1;
    std::string note;                     // why a field is missing
};
// Reads current/max link speed and width of one hop's device directory.
PciHop read_pci_hop(const SysFs& fs, const PciPathHop& path_hop);
std::vector<PciHop> read_pci_chain(const SysFs& fs, const std::string& resolved_path);
// Index of the hop that describes the link from the root port down to the
// first device below it (the upstream "slot" link); -1 when the chain has no
// such link (device sits directly on the root complex).
int upstream_slot_hop_index(const std::vector<PciHop>& chain);
std::string describe_hop(const PciHop& h);

// ---------- hwmon ----------
struct HwmonTemp {
    std::string label;
    double celsius = 0.0;
};
struct HwmonInfo {
    bool found = false;
    std::string dir;
    std::string error;                    // why not found
    bool have_cap = false, have_cap_max = false, have_cap_default = false,
         have_cap_min = false, have_power_avg = false, have_power_input = false;
    double cap_w = 0, cap_max_w = 0, cap_default_w = 0, cap_min_w = 0,
           power_avg_w = 0, power_input_w = 0;
    std::vector<HwmonTemp> temps;
    bool have_sclk_hz = false, have_mclk_hz = false;
    double sclk_hz = 0, mclk_hz = 0;
};
HwmonInfo read_hwmon(const SysFs& fs, const std::string& device_dir);

// ---------- cards ----------
struct GpuCard {
    std::string card;                     // "card1"
    std::string drm_path;                 // /sys/class/drm/card1
    std::string device_dir;               // /sys/class/drm/card1/device
    std::string resolved_path;            // canonical PCI path
    std::string bdf;                      // "0000:03:00.0"
    unsigned vendor_id = 0, device_id = 0;
    long long vram_total = -1, vram_used = -1;
    long gpu_busy = -1;
    bool have_display_info = false;
    bool display_connected = false;
    std::vector<std::string> connected_connectors;

    // KFD identity ("ok" source). have_kfd false -> only the PCI table applies.
    bool have_kfd = false;
    KfdNode kfd;
    std::string kfd_error;                // why no KFD node matched
    // PCI-id table identity, tagged "estimated" wherever it is used.
    bool have_table_identity = false;
    std::string table_name, table_gfx;

    std::vector<PciHop> chain;
    int slot_hop = -1;

    std::vector<DpmLevel> sclk_levels, mclk_levels;
    bool have_sclk = false, have_mclk = false;
    std::string force_perf_level, power_dpm_state, power_profile_active;
    std::string power_profile_error;
    HwmonInfo hwmon;
    std::vector<std::string> notes;       // every file that was absent, and why

    std::string gfx_target() const;       // KFD first, else table ("" if neither)
    bool gfx_from_kfd() const { return have_kfd && !kfd.gfx_name().empty(); }
};

struct GpuInventory {
    bool ok = false;                      // at least one amdgpu card found
    std::string error;
    std::vector<GpuCard> cards;
    std::vector<std::string> notes;       // KFD topology problems etc.
};
GpuInventory discover_gpus(const SysFs& fs);
// Re-reads only the load figures (VRAM used, busy %) of one card; used for
// the contention check so every GPU is sampled at the same moment.
void refresh_gpu_load(const SysFs& fs, GpuCard& card);

struct GpuSelection {
    bool ok = false;
    std::string error;
    std::size_t index = 0;
    std::string how;                      // human-readable selection rule
};
// selector "" -> largest mem_info_vram_total (ties: lowest card number);
// "cardN" or a PCI BDF ("0000:03:00.0" or "03:00.0", case-insensitive).
GpuSelection select_primary_gpu(const std::vector<GpuCard>& cards,
                                const std::string& selector);

const char* pci_id_table_name(unsigned vendor, unsigned device);
const char* pci_id_table_gfx(unsigned vendor, unsigned device);

// RX 7800 XT / gfx1101 target test on a card (plan section 3).
struct TargetMatch {
    bool match = false;
    std::string reason;
    bool estimated = false;               // true when only the PCI-id table said so
};
TargetMatch evaluate_target(const GpuCard& primary, const std::string& hip_name);

} // namespace maavo
