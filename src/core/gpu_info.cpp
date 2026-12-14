#include "core/gpu_info.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/parsers.h"

namespace maavo {

namespace {

std::string trim(const std::string& s) {
    std::size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) ++b;
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    return s.substr(b, e - b);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        out.push_back(text.substr(pos, eol - pos));
        pos = eol + 1;
    }
    return out;
}

bool parse_ll(const std::string& v, long long& out) {
    if (v.empty()) return false;
    char* end = nullptr;
    out = std::strtoll(v.c_str(), &end, 10);
    return end && *end == '\0';
}

bool parse_hex(const std::string& v, unsigned& out) {
    if (v.empty()) return false;
    char* end = nullptr;
    out = (unsigned)std::strtoul(v.c_str(), &end, 16);
    return end && *end == '\0';
}

bool is_card_name(const std::string& n) {
    if (n.size() < 5 || n.compare(0, 4, "card") != 0) return false;
    for (std::size_t i = 4; i < n.size(); ++i)
        if (n[i] < '0' || n[i] > '9') return false;
    return true;
}

bool is_bdf(const std::string& s) {
    // dddd:bb:dd.f, lowercase hex
    if (s.size() != 12) return false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (i == 4 || i == 7) { if (c != ':') return false; }
        else if (i == 10) { if (c != '.') return false; }
        else if (!std::isxdigit((unsigned char)c)) return false;
    }
    return true;
}

} // namespace

// ---------- KFD ----------
long long KfdNode::get(const char* key, long long fallback) const {
    auto it = props.find(key);
    return it == props.end() ? fallback : (long long)it->second;
}

long long KfdNode::cu_count() const {
    const long long simd = get("simd_count", 0);
    const long long per = get("simd_per_cu", 0);
    if (simd <= 0 || per <= 0) return -1;
    return simd / per;
}

std::string KfdNode::gfx_name() const {
    const long long v = get("gfx_target_version", 0);
    if (v <= 0) return std::string();
    return gfx_name_from_version((unsigned long long)v);
}

std::string KfdNode::bdf() const {
    if (!props.count("location_id") || !props.count("domain")) return std::string();
    return bdf_from_location(props.at("domain"), props.at("location_id"));
}

std::string gfx_name_from_version(unsigned long long v) {
    const unsigned major = (unsigned)(v / 10000);
    const unsigned minor = (unsigned)((v / 100) % 100);
    const unsigned step = (unsigned)(v % 100);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "gfx%u%x%x", major, minor, step);
    return buf;
}

std::string bdf_from_location(unsigned long long domain, unsigned long long location_id) {
    const unsigned bus = (unsigned)((location_id >> 8) & 0xff);
    const unsigned devfn = (unsigned)(location_id & 0xff);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04llx:%02x:%02x.%x", domain, bus,
                  devfn >> 3, devfn & 7);
    return buf;
}

KfdNode parse_kfd_properties(const std::string& text) {
    KfdNode n;
    for (const std::string& raw : lines_of(text)) {
        const std::string line = trim(raw);
        if (line.empty() || line[0] == '#') continue;
        const std::size_t sp = line.find_first_of(" \t");
        if (sp == std::string::npos) continue;
        const std::string key = line.substr(0, sp);
        const std::string val = trim(line.substr(sp + 1));
        char* end = nullptr;
        const unsigned long long v = std::strtoull(val.c_str(), &end, 10);
        if (end == val.c_str() || *end != '\0') continue;
        n.props[key] = v;
    }
    n.ok = !n.props.empty();
    return n;
}

// ---------- text parsers ----------
std::vector<DpmLevel> parse_dpm_levels(const std::string& text) {
    std::vector<DpmLevel> out;
    for (const std::string& raw : lines_of(text)) {
        const std::string line = trim(raw);
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) continue;
        const std::string idx = trim(line.substr(0, colon));
        const std::string rest = trim(line.substr(colon + 1));
        char* end = nullptr;
        const long mhz = std::strtol(rest.c_str(), &end, 10);
        if (end == rest.c_str() || mhz <= 0) continue;
        const std::string unit = lower(trim(std::string(end)));
        if (unit.compare(0, 3, "mhz") != 0) continue;
        DpmLevel l;
        l.index = idx;
        l.mhz = mhz;
        l.active = unit.find('*') != std::string::npos;
        out.push_back(l);
    }
    return out;
}

std::string parse_active_power_profile(const std::string& text) {
    for (const std::string& raw : lines_of(text)) {
        const std::string line = trim(raw);
        if (line.empty() || !std::isdigit((unsigned char)line[0])) continue;
        const std::size_t star = line.find('*');
        if (star == std::string::npos) continue;
        // The marker sits right after the profile name, before the ':' that
        // introduces the parameter columns (if any).
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos && colon < star) continue;
        std::string head = trim(line.substr(0, star));
        // collapse inner whitespace
        std::string out;
        bool sp = false;
        for (char c : head) {
            if (std::isspace((unsigned char)c)) { sp = true; continue; }
            if (sp && !out.empty()) out.push_back(' ');
            sp = false;
            out.push_back(c);
        }
        return out;
    }
    return std::string();
}

double parse_pcie_gts(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || v <= 0) return 0.0;
    return v;
}

const char* pcie_gen_name(double gts) {
    if (std::fabs(gts - 2.5) < 0.01) return "PCIe 1.0";
    if (std::fabs(gts - 5.0) < 0.01) return "PCIe 2.0";
    if (std::fabs(gts - 8.0) < 0.01) return "PCIe 3.0";
    if (std::fabs(gts - 16.0) < 0.01) return "PCIe 4.0";
    if (std::fabs(gts - 32.0) < 0.01) return "PCIe 5.0";
    if (std::fabs(gts - 64.0) < 0.01) return "PCIe 6.0";
    return "PCIe (unknown generation)";
}

double pcie_link_bytes_per_second(double gts, long width) {
    if (gts <= 0 || width <= 0) return std::nan("");
    double eff;
    if (gts < 7.9) eff = 8.0 / 10.0;
    else if (gts < 33.0) eff = 128.0 / 130.0;
    else return std::nan("");
    return gts * 1e9 * eff / 8.0 * (double)width;
}

// ---------- PCI hops ----------
std::vector<PciPathHop> pci_hops_from_path(const std::string& path) {
    std::vector<PciPathHop> out;
    std::size_t pos = 0;
    std::string prefix;
    while (pos < path.size()) {
        std::size_t slash = path.find('/', pos);
        if (slash == std::string::npos) slash = path.size();
        const std::string comp = path.substr(pos, slash - pos);
        if (!comp.empty()) {
            prefix = path.substr(0, slash);
            if (is_bdf(comp)) out.push_back({lower(comp), prefix});
        }
        pos = slash + 1;
    }
    return out;
}

PciHop read_pci_hop(const SysFs& fs, const PciPathHop& ph) {
    PciHop h;
    h.bdf = ph.bdf;
    std::string v;
    std::vector<std::string> missing;
    if (sysfs_read_value(fs, ph.dir + "/current_link_speed", v)) {
        h.cur_speed = v;
        h.cur_gts = parse_pcie_gts(v);
    } else missing.push_back("current_link_speed");
    long long w = 0;
    if (sysfs_read_value(fs, ph.dir + "/current_link_width", v) && parse_ll(v, w))
        h.cur_width = (long)w;
    else missing.push_back("current_link_width");
    if (sysfs_read_value(fs, ph.dir + "/max_link_speed", v)) {
        h.max_speed = v;
        h.max_gts = parse_pcie_gts(v);
    } else missing.push_back("max_link_speed");
    if (sysfs_read_value(fs, ph.dir + "/max_link_width", v) && parse_ll(v, w))
        h.max_width = (long)w;
    else missing.push_back("max_link_width");
    h.have_cur = h.cur_gts > 0 && h.cur_width > 0;
    h.have_max = h.max_gts > 0 && h.max_width > 0;
    if (!missing.empty()) {
        h.note = "not exposed:";
        for (const std::string& m : missing) h.note += " " + m;
    }
    return h;
}

std::vector<PciHop> read_pci_chain(const SysFs& fs, const std::string& resolved_path) {
    std::vector<PciHop> chain;
    const std::vector<PciPathHop> hops = pci_hops_from_path(resolved_path);
    for (std::size_t i = 0; i < hops.size(); ++i) {
        PciHop h = read_pci_hop(fs, hops[i]);
        if (i == 0 && hops.size() > 1) h.role = "root port";
        else if (i + 1 == hops.size()) h.role = hops.size() == 1 ? "endpoint on the root complex" : "endpoint (the device itself)";
        else h.role = "switch/bridge port";
        chain.push_back(h);
    }
    return chain;
}

int upstream_slot_hop_index(const std::vector<PciHop>& chain) {
    return chain.size() >= 2 ? 1 : -1;
}

std::string describe_hop(const PciHop& h) {
    char buf[256];
    std::string cur = h.have_cur
        ? h.cur_speed + " x" + std::to_string(h.cur_width) : std::string("current n/a");
    std::string mx = h.have_max
        ? h.max_speed + " x" + std::to_string(h.max_width) : std::string("max n/a");
    std::snprintf(buf, sizeof(buf), "%s [%s]: current %s, max %s", h.bdf.c_str(),
                  h.role.c_str(), cur.c_str(), mx.c_str());
    std::string s = buf;
    if (!h.note.empty()) s += " (" + h.note + ")";
    return s;
}

// ---------- hwmon ----------
HwmonInfo read_hwmon(const SysFs& fs, const std::string& device_dir) {
    HwmonInfo h;
    std::vector<std::string> names;
    std::string err;
    if (!fs.list(device_dir + "/hwmon", names, err)) {
        h.error = device_dir + "/hwmon not listable: " + err;
        return h;
    }
    std::string chosen;
    for (const std::string& n : names) {
        if (n.compare(0, 5, "hwmon") != 0) continue;
        std::string nm;
        sysfs_read_value(fs, device_dir + "/hwmon/" + n + "/name", nm);
        if (nm == "amdgpu") { chosen = n; break; }
        if (chosen.empty()) chosen = n;
    }
    if (chosen.empty()) {
        h.error = device_dir + "/hwmon has no hwmon* directory";
        return h;
    }
    h.found = true;
    h.dir = device_dir + "/hwmon/" + chosen;
    auto micro = [&](const char* file, bool& have, double& out) {
        std::string v;
        long long x = 0;
        if (sysfs_read_value(fs, h.dir + "/" + file, v) && parse_ll(v, x)) {
            have = true;
            out = (double)x / 1e6;
        }
    };
    micro("power1_cap", h.have_cap, h.cap_w);
    micro("power1_cap_max", h.have_cap_max, h.cap_max_w);
    micro("power1_cap_default", h.have_cap_default, h.cap_default_w);
    micro("power1_cap_min", h.have_cap_min, h.cap_min_w);
    micro("power1_average", h.have_power_avg, h.power_avg_w);
    micro("power1_input", h.have_power_input, h.power_input_w);
    for (int i = 1; i <= 6; ++i) {
        std::string v, label;
        long long x = 0;
        const std::string base = h.dir + "/temp" + std::to_string(i);
        if (sysfs_read_value(fs, base + "_input", v) && parse_ll(v, x)) {
            sysfs_read_value(fs, base + "_label", label);
            if (label.empty()) label = "temp" + std::to_string(i);
            h.temps.push_back({label, (double)x / 1000.0});
        }
    }
    std::string v;
    long long x = 0;
    if (sysfs_read_value(fs, h.dir + "/freq1_input", v) && parse_ll(v, x)) {
        h.have_sclk_hz = true;
        h.sclk_hz = (double)x;
    }
    if (sysfs_read_value(fs, h.dir + "/freq2_input", v) && parse_ll(v, x)) {
        h.have_mclk_hz = true;
        h.mclk_hz = (double)x;
    }
    return h;
}

// ---------- PCI-id table (estimated identities) ----------
namespace {
struct PciIdEntry { unsigned vendor, device; const char* name; const char* gfx; };
const PciIdEntry kPciIds[] = {
    {0x1002, 0x747e, "Navi 32 [Radeon RX 7700 XT / 7800 XT]", "gfx1101"},
    {0x1002, 0x164e, "Raphael integrated graphics (Radeon 610M class)", "gfx1036"},
};
const PciIdEntry* lookup(unsigned v, unsigned d) {
    for (const PciIdEntry& e : kPciIds)
        if (e.vendor == v && e.device == d) return &e;
    return nullptr;
}
} // namespace
const char* pci_id_table_name(unsigned v, unsigned d) {
    const PciIdEntry* e = lookup(v, d);
    return e ? e->name : nullptr;
}
const char* pci_id_table_gfx(unsigned v, unsigned d) {
    const PciIdEntry* e = lookup(v, d);
    return e ? e->gfx : nullptr;
}

std::string GpuCard::gfx_target() const {
    if (gfx_from_kfd()) return kfd.gfx_name();
    if (have_table_identity) return table_gfx;
    return std::string();
}

// ---------- discovery ----------
namespace {

void read_card_load(const SysFs& fs, GpuCard& c) {
    std::string v;
    long long x = 0;
    if (sysfs_read_value(fs, c.device_dir + "/mem_info_vram_used", v) && parse_ll(v, x))
        c.vram_used = x;
    else c.vram_used = -1;
    if (sysfs_read_value(fs, c.device_dir + "/gpu_busy_percent", v) && parse_ll(v, x))
        c.gpu_busy = (long)x;
    else c.gpu_busy = -1;
}

} // namespace

void refresh_gpu_load(const SysFs& fs, GpuCard& card) { read_card_load(fs, card); }

GpuInventory discover_gpus(const SysFs& fs) {
    GpuInventory inv;
    std::vector<std::string> drm;
    std::string err;
    if (!fs.list("/sys/class/drm", drm, err)) {
        inv.error = "cannot list /sys/class/drm: " + err;
        return inv;
    }

    // KFD nodes first, keyed by PCI location.
    std::vector<KfdNode> kfd_nodes;
    std::string kfd_problem;
    {
        std::vector<std::string> nodes;
        const std::string base = "/sys/class/kfd/kfd/topology/nodes";
        if (!fs.list(base, nodes, err)) {
            kfd_problem = "KFD topology unreadable (" + base + "): " + err;
        } else {
            for (const std::string& n : nodes) {
                std::string text, e2;
                if (!fs.read(base + "/" + n + "/properties", text, e2)) {
                    inv.notes.push_back("KFD node " + n + " properties unreadable: " + e2);
                    continue;
                }
                KfdNode k = parse_kfd_properties(text);
                long long idx = 0;
                k.index = parse_ll(n, idx) ? (int)idx : -1;
                std::string nm;
                if (sysfs_read_value(fs, base + "/" + n + "/name", nm)) k.name = nm;
                else k.name_error = base + "/" + n + "/name not present or empty";
                if (k.ok) kfd_nodes.push_back(k);
            }
        }
    }
    if (!kfd_problem.empty()) inv.notes.push_back(kfd_problem);

    for (const std::string& name : drm) {
        if (!is_card_name(name)) continue;
        GpuCard c;
        c.card = name;
        c.drm_path = "/sys/class/drm/" + name;
        c.device_dir = c.drm_path + "/device";
        std::string vendor;
        if (!sysfs_read_value(fs, c.device_dir + "/vendor", vendor)) continue;
        unsigned vid = 0;
        if (!parse_hex(vendor.compare(0, 2, "0x") == 0 ? vendor.substr(2) : vendor, vid)
            || vid != 0x1002)
            continue; // not an AMD (amdgpu) device
        c.vendor_id = vid;
        std::string v;
        if (sysfs_read_value(fs, c.device_dir + "/device", v))
            parse_hex(v.compare(0, 2, "0x") == 0 ? v.substr(2) : v, c.device_id);
        if (!fs.real_path(c.device_dir, c.resolved_path, err)) {
            c.notes.push_back("device symlink unresolvable: " + err);
        } else {
            const std::vector<PciPathHop> hops = pci_hops_from_path(c.resolved_path);
            if (!hops.empty()) c.bdf = hops.back().bdf;
            c.chain = read_pci_chain(fs, c.resolved_path);
            c.slot_hop = upstream_slot_hop_index(c.chain);
        }
        long long x = 0;
        if (sysfs_read_value(fs, c.device_dir + "/mem_info_vram_total", v) && parse_ll(v, x))
            c.vram_total = x;
        else c.notes.push_back("mem_info_vram_total not exposed");
        read_card_load(fs, c);
        if (c.vram_used < 0) c.notes.push_back("mem_info_vram_used not exposed");
        if (c.gpu_busy < 0) c.notes.push_back("gpu_busy_percent not exposed");

        // Connectors of this card: /sys/class/drm/cardN-<connector>/status.
        for (const std::string& e : drm) {
            if (e.size() <= name.size() + 1 || e.compare(0, name.size(), name) != 0
                || e[name.size()] != '-')
                continue;
            std::string st;
            if (!sysfs_read_value(fs, "/sys/class/drm/" + e + "/status", st)) continue;
            c.have_display_info = true;
            if (st == "connected") {
                c.display_connected = true;
                c.connected_connectors.push_back(e);
            }
        }

        // Clocks and power management.
        std::string text, e3;
        if (fs.read(c.device_dir + "/pp_dpm_sclk", text, e3)) {
            c.sclk_levels = parse_dpm_levels(text);
            c.have_sclk = !c.sclk_levels.empty();
        }
        if (!c.have_sclk) c.notes.push_back("pp_dpm_sclk not exposed or unparseable");
        if (fs.read(c.device_dir + "/pp_dpm_mclk", text, e3)) {
            c.mclk_levels = parse_dpm_levels(text);
            c.have_mclk = !c.mclk_levels.empty();
        }
        if (!c.have_mclk) c.notes.push_back("pp_dpm_mclk not exposed or unparseable");
        if (!sysfs_read_value(fs, c.device_dir + "/power_dpm_force_performance_level",
                              c.force_perf_level))
            c.notes.push_back("power_dpm_force_performance_level not exposed");
        sysfs_read_value(fs, c.device_dir + "/power_dpm_state", c.power_dpm_state);
        if (fs.read(c.device_dir + "/pp_power_profile_mode", text, e3)) {
            c.power_profile_active = parse_active_power_profile(text);
            if (c.power_profile_active.empty())
                c.power_profile_error = "pp_power_profile_mode readable but no profile is marked '*'";
        } else {
            c.power_profile_error = "pp_power_profile_mode not exposed: " + e3;
        }
        c.hwmon = read_hwmon(fs, c.device_dir);
        if (!c.hwmon.found) c.notes.push_back(c.hwmon.error);

        if (const char* tn = pci_id_table_name(c.vendor_id, c.device_id)) {
            c.have_table_identity = true;
            c.table_name = tn;
            c.table_gfx = pci_id_table_gfx(c.vendor_id, c.device_id);
        }
        inv.cards.push_back(c);
    }

    for (GpuCard& c : inv.cards) {
        for (const KfdNode& k : kfd_nodes) {
            if (!k.is_gpu()) continue;
            if (!c.bdf.empty() && k.bdf() == c.bdf) {
                c.have_kfd = true;
                c.kfd = k;
                break;
            }
        }
        if (!c.have_kfd)
            c.kfd_error = kfd_problem.empty()
                ? "no KFD GPU node with location " + c.bdf
                : kfd_problem;
    }

    std::sort(inv.cards.begin(), inv.cards.end(), [](const GpuCard& a, const GpuCard& b) {
        return std::strtol(a.card.c_str() + 4, nullptr, 10)
             < std::strtol(b.card.c_str() + 4, nullptr, 10);
    });
    inv.ok = !inv.cards.empty();
    if (!inv.ok) inv.error = "no amdgpu (vendor 0x1002) card found in /sys/class/drm";
    return inv;
}

// ---------- selection ----------
namespace {
std::string normalise_bdf(std::string s) {
    s = lower(trim(s));
    // "03:00.0" -> "0000:03:00.0"
    if (s.size() == 7 && s[2] == ':' && s[5] == '.') s = "0000:" + s;
    return s;
}
} // namespace

GpuSelection select_primary_gpu(const std::vector<GpuCard>& cards,
                                const std::string& selector) {
    GpuSelection sel;
    if (cards.empty()) {
        sel.error = "no GPU cards to choose from";
        return sel;
    }
    const std::string s = trim(selector);
    if (!s.empty()) {
        const std::string want_card = lower(s);
        const std::string want_bdf = normalise_bdf(s);
        for (std::size_t i = 0; i < cards.size(); ++i) {
            if (cards[i].card == want_card || (!cards[i].bdf.empty() && cards[i].bdf == want_bdf)) {
                sel.ok = true;
                sel.index = i;
                sel.how = "--gpu " + s + " (explicit override)";
                return sel;
            }
        }
        sel.error = "--gpu '" + s + "' matches no amdgpu card; available:";
        for (const GpuCard& c : cards) sel.error += " " + c.card + " (" + c.bdf + ")";
        return sel;
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < cards.size(); ++i)
        if (cards[i].vram_total > cards[best].vram_total) best = i;
    sel.ok = true;
    sel.index = best;
    if (cards[best].vram_total < 0)
        sel.how = "first card (no card reports mem_info_vram_total)";
    else
        sel.how = "largest mem_info_vram_total (" + std::to_string(cards[best].vram_total)
                  + " bytes) of " + std::to_string(cards.size()) + " amdgpu card(s)";
    return sel;
}

// ---------- target ----------
TargetMatch evaluate_target(const GpuCard& c, const std::string& hip_name) {
    TargetMatch m;
    const std::string gfx = c.gfx_target();
    const bool gfx_match = gfx == "gfx1101";
    std::string name_lower = lower(hip_name);
    const bool name_match = name_lower.find("7800 xt") != std::string::npos
                            || name_lower.find("7800xt") != std::string::npos;
    std::string src;
    if (c.gfx_from_kfd()) src = "KFD topology (ok)";
    else if (c.have_table_identity) src = "PCI id table (estimated)";
    std::string cu;
    if (c.have_kfd && c.kfd.cu_count() > 0)
        cu = ", " + std::to_string(c.kfd.cu_count()) + " CUs";
    if (gfx_match || name_match) {
        m.match = true;
        m.estimated = !c.gfx_from_kfd() && !name_match;
        m.reason = "match: primary GPU " + c.card + " (" + c.bdf + ") gfx target '"
                   + (gfx.empty() ? "unknown" : gfx) + "' from " + (src.empty() ? "no source" : src)
                   + cu + (hip_name.empty() ? std::string() : ", HIP name '" + hip_name + "'")
                   + " matches the RX 7800 XT / gfx1101 target"
                   + (m.estimated ? " [estimated from the PCI id only]" : "");
    } else if (gfx.empty() && hip_name.empty()) {
        m.reason = "no gfx1101 device identified: primary GPU " + c.card + " (" + c.bdf
                   + ") has no KFD identity (" + (c.kfd_error.empty() ? "unknown reason" : c.kfd_error)
                   + ") and its PCI id is not in the table";
    } else {
        m.reason = "no match: primary GPU " + c.card + " (" + c.bdf + ") gfx target '"
                   + (gfx.empty() ? "unknown" : gfx) + "' from " + (src.empty() ? "no source" : src)
                   + (hip_name.empty() ? std::string() : ", HIP name '" + hip_name + "'")
                   + " is not an RX 7800 XT / gfx1101";
    }
    return m;
}

} // namespace maavo
