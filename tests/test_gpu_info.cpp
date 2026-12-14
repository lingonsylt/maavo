// Unit tests for GPU discovery, KFD parsing, primary selection and the PCI
// chain walk (task 0.2c). The fake sysfs is populated from the real captures
// in tests/fixtures/linux_real/ (test system: card0 = Raphael iGPU, card1 = RX
// 7800 XT). Items that were NOT captured are marked SYNTHETIC below.
#include <cmath>
#include <sstream>
#include <string>

#include "core/gpu_info.h"
#include "fake_sysfs.h"
#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;
using maavo_tests::FakeFs;

namespace {

std::string fx(const char* name) {
    platform::TextRead r =
        platform::read_file_text(std::string(MAAVO_FIXTURES_DIR) + "/linux_real/" + name);
    if (!r.ok) throw mft::CheckFailure(std::string("fixture unreadable: ") + name + ": " + r.error);
    return r.text;
}

// Text between "<header>:" and the next "<word>:" header line.
std::string section(const std::string& text, const std::string& header) {
    std::istringstream in(text);
    std::string line, out;
    bool on = false;
    while (std::getline(in, line)) {
        const bool is_header = !line.empty() && line.back() == ':' && line.find(' ') == std::string::npos;
        if (is_header) { on = (line == header + ":"); continue; }
        if (on) out += line + "\n";
    }
    return out;
}

// "key = value" lines of a fixture become files in `dir`.
void load_key_values(FakeFs& fs, const std::string& text, const std::string& dir) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t eq = line.find(" = ");
        if (eq == std::string::npos || line[0] == '#') continue;
        const std::string key = line.substr(0, eq), val = line.substr(eq + 3);
        if (val == "ABSENT" || val.find("<file not present") == 0) continue;
        fs.file(dir + "/" + key, val + "\n");
    }
}

const char* kCard0Path = "/sys/devices/pci0000:00/0000:00:08.1/0000:0f:00.0";
// Chain from the real lspci.txt: 00:01.1 GPP bridge -> 01:00.0 switch upstream
// -> 02:00.0 switch downstream -> 03:00.0 GPU. The sysfs path itself was not
// captured, so it is reconstructed from that lspci listing (SYNTHETIC path).
const char* kCard1Path =
    "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0";

void set_link(FakeFs& fs, const std::string& dir, const char* cs, int cw, const char* ms, int mw) {
    fs.file(dir + "/current_link_speed", std::string(cs) + "\n");
    fs.file(dir + "/current_link_width", std::to_string(cw) + "\n");
    fs.file(dir + "/max_link_speed", std::string(ms) + "\n");
    fs.file(dir + "/max_link_width", std::to_string(mw) + "\n");
}

void build_machine(FakeFs& fs, bool with_kfd) {
    // card0 (iGPU) and card1 (dGPU): values from gpu_sysfs_card*.txt.
    for (int c = 0; c < 2; ++c) {
        const std::string card = "/sys/class/drm/card" + std::to_string(c);
        const std::string real = c == 0 ? kCard0Path : kCard1Path;
        fs.link(card + "/device", real);
        fs.file(real + "/vendor", "0x1002\n");
        fs.file(real + "/device", c == 0 ? "0x164e\n" : "0x747e\n");
        fs.file(real + "/mem_info_vram_total", c == 0 ? "536870912\n" : "17163091968\n");
        fs.file(real + "/mem_info_vram_used", c == 0 ? "23101440\n" : "16996143104\n");
        fs.file(real + "/gpu_busy_percent", c == 0 ? "0\n" : "81\n");
        const std::string dpm = fx(c == 0 ? "card0_pp_dpm.txt" : "card1_pp_dpm.txt");
        fs.file(real + "/pp_dpm_sclk", section(dpm, "pp_dpm_sclk"));
        fs.file(real + "/pp_dpm_mclk", section(dpm, "pp_dpm_mclk"));
        auto first_line = [](const std::string& t) { return t.substr(0, t.find('\n') + 1); };
        fs.file(real + "/power_dpm_force_performance_level",
                first_line(section(dpm, "power_dpm_force_performance_level")));
        fs.file(real + "/power_dpm_state", first_line(section(dpm, "power_dpm_state")));
    }
    // Link speeds: the endpoint values are from gpu_sysfs_card1.txt; the three
    // parent hops are SYNTHETIC (user-mode lspci -vv could not read them).
    set_link(fs, kCard0Path, "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    set_link(fs, "/sys/devices/pci0000:00/0000:00:08.1", "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    set_link(fs, kCard1Path, "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    set_link(fs, "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0",
             "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    set_link(fs, "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0",
             "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    set_link(fs, "/sys/devices/pci0000:00/0000:00:01.1", "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
    // hwmon of card1 (real: card1_hwmon1.txt) and card0 (real: card0_hwmon.txt).
    load_key_values(fs, fx("card1_hwmon1.txt"),
                    std::string(kCard1Path) + "/hwmon/hwmon1");
    fs.file(std::string(kCard1Path) + "/hwmon/hwmon1/name", "amdgpu\n");
    fs.file(std::string(kCard0Path) + "/hwmon/hwmon2/name", "amdgpu\n");
    fs.file(std::string(kCard0Path) + "/hwmon/hwmon2/temp1_input", "41000\n");   // SYNTHETIC value
    fs.file(std::string(kCard0Path) + "/hwmon/hwmon2/temp1_label", "edge\n");
    // Display connectors (real: drm_status.txt).
    {
        std::istringstream in(fx("drm_status.txt"));
        std::string line;
        while (std::getline(in, line)) {
            const std::size_t eq = line.find(" = ");
            if (eq == std::string::npos || line[0] == '#') continue;
            fs.file(line.substr(0, eq), line.substr(eq + 3) + "\n");
        }
    }
    if (with_kfd) {
        const std::string base = "/sys/class/kfd/kfd/topology/nodes/";
        fs.file(base + "0/properties", fx("kfd_node0_properties.txt"));
        fs.file(base + "1/properties", fx("kfd_node1_properties.txt"));
        fs.file(base + "2/properties", fx("kfd_node2_properties.txt"));
    }
}

} // namespace

MAAVO_TEST(gpu_kfd_parse_real_node1) {
    const KfdNode k = parse_kfd_properties(fx("kfd_node1_properties.txt"));
    CHECK(k.ok);
    CHECK(k.is_gpu());
    CHECK_EQ(k.get("gfx_target_version"), 110001LL);
    CHECK_EQ(k.gfx_name(), std::string("gfx1101"));
    CHECK_EQ(k.cu_count(), 60LL);                  // simd_count 120 / simd_per_cu 2
    CHECK_EQ(k.get("max_engine_clk_fcompute"), 2124LL);
    CHECK_EQ(k.get("wave_front_size"), 32LL);
    CHECK_EQ(k.get("lds_size_in_kb"), 64LL);
    CHECK_EQ(k.bdf(), std::string("0000:03:00.0"));   // location_id 768
    const KfdNode igpu = parse_kfd_properties(fx("kfd_node2_properties.txt"));
    CHECK_EQ(igpu.gfx_name(), std::string("gfx1036"));
    CHECK_EQ(igpu.cu_count(), 2LL);
    CHECK_EQ(igpu.bdf(), std::string("0000:0f:00.0")); // location_id 3840
    const KfdNode cpu = parse_kfd_properties(fx("kfd_node0_properties.txt"));
    CHECK(!cpu.is_gpu());
    CHECK_EQ(cpu.cu_count(), -1LL);
}

MAAVO_TEST(gpu_small_helpers) {
    CHECK_EQ(gfx_name_from_version(110001), std::string("gfx1101"));
    CHECK_EQ(gfx_name_from_version(110000), std::string("gfx1100"));
    CHECK_EQ(gfx_name_from_version(90010), std::string("gfx90a"));  // stepping 10 = 'a'
    CHECK_EQ(bdf_from_location(0, 768), std::string("0000:03:00.0"));
    CHECK_EQ(bdf_from_location(0, 0x0a28), std::string("0000:0a:05.0"));
    CHECK(std::fabs(parse_pcie_gts("16.0 GT/s PCIe") - 16.0) < 1e-9);
    CHECK_EQ(parse_pcie_gts("Unknown"), 0.0);
    // PCIe 4.0 x4: 16 GT/s * 128/130 / 8 * 4 = 7.877 GB/s
    CHECK(std::fabs(pcie_link_bytes_per_second(16.0, 4) - 7.8769e9) < 1e6);
    CHECK(std::fabs(pcie_link_bytes_per_second(16.0, 16) - 31.508e9) < 1e7);
    CHECK(std::fabs(pcie_link_bytes_per_second(2.5, 1) - 250e6) < 1.0);
    CHECK(std::isnan(pcie_link_bytes_per_second(0, 4)));
    CHECK(std::isnan(pcie_link_bytes_per_second(64.0, 4)));
    CHECK_EQ(std::string(pcie_gen_name(16.0)), std::string("PCIe 4.0"));
}

MAAVO_TEST(gpu_dpm_levels_real_capture) {
    const std::string dpm = fx("card1_pp_dpm.txt");
    const std::vector<DpmLevel> s = parse_dpm_levels(section(dpm, "pp_dpm_sclk"));
    CHECK_EQ(s.size(), (std::size_t)3);
    CHECK_EQ(s[0].mhz, 35L);
    CHECK(s[0].active);                // the real capture contains "S: 35Mhz *"
    CHECK(!s[1].active);
    CHECK_EQ(s[2].mhz, 2124L);
    const std::vector<DpmLevel> m = parse_dpm_levels(section(dpm, "pp_dpm_mclk"));
    CHECK_EQ(m.size(), (std::size_t)4);
    CHECK_EQ(m[3].mhz, 1218L);
    CHECK(m[3].active && !m[0].active);
}

MAAVO_TEST(gpu_power_profile_active_marker) {
    // SYNTHETIC: pp_power_profile_mode was not captured on the test system. This
    // is the documented amdgpu layout (marker after the profile name).
    const std::string t =
        "PROFILE_INDEX(NAME)  CLOCK_TYPE(NAME)  FPS  MinSclk\n"
        "  0 BOOTUP_DEFAULT : 0 0 0\n"
        "  1   3D_FULL_SCREEN *: 0 0 0\n"
        "  2     POWER_SAVING : 0 0 0\n";
    CHECK_EQ(parse_active_power_profile(t), std::string("1 3D_FULL_SCREEN"));
    CHECK_EQ(parse_active_power_profile("0 BOOTUP_DEFAULT:\n"), std::string());
    CHECK_EQ(parse_active_power_profile(""), std::string());
}

MAAVO_TEST(gpu_pci_hops_from_path) {
    const std::vector<PciPathHop> h = pci_hops_from_path(kCard1Path);
    CHECK_EQ(h.size(), (std::size_t)4);
    CHECK_EQ(h[0].bdf, std::string("0000:00:01.1"));
    CHECK_EQ(h[3].bdf, std::string("0000:03:00.0"));
    CHECK_EQ(h[1].dir, std::string("/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0"));
    // NVMe path from the real nvme_pci_device.txt capture.
    const std::vector<PciPathHop> n =
        pci_hops_from_path("/sys/devices/pci0000:00/0000:00:01.2/0000:04:00.0");
    CHECK_EQ(n.size(), (std::size_t)2);
    CHECK_EQ(n[1].bdf, std::string("0000:04:00.0"));
    CHECK(pci_hops_from_path("/sys/devices/virtual/block/zram0").empty());
}

MAAVO_TEST(gpu_discovery_picks_card1_gfx1101_60cu) {
    FakeFs fs;
    build_machine(fs, true);
    const GpuInventory inv = discover_gpus(fs);
    CHECK(inv.ok);
    CHECK_EQ(inv.cards.size(), (std::size_t)2);
    CHECK_EQ(inv.cards[0].card, std::string("card0"));
    CHECK_EQ(inv.cards[1].card, std::string("card1"));
    CHECK_EQ(inv.cards[0].vram_total, 536870912LL);
    CHECK_EQ(inv.cards[1].vram_total, 17163091968LL);

    // Primary = largest VRAM = card1, the RX 7800 XT.
    const GpuSelection sel = select_primary_gpu(inv.cards, "");
    CHECK(sel.ok);
    CHECK_EQ(sel.index, (std::size_t)1);
    const GpuCard& c = inv.cards[sel.index];
    CHECK_EQ(c.bdf, std::string("0000:03:00.0"));
    CHECK(c.have_kfd);
    CHECK_EQ(c.gfx_target(), std::string("gfx1101"));
    CHECK(c.gfx_from_kfd());
    CHECK_EQ(c.kfd.cu_count(), 60LL);
    CHECK_EQ(c.kfd.get("max_engine_clk_fcompute"), 2124LL);
    CHECK_EQ(c.vendor_id, 0x1002u);
    CHECK_EQ(c.device_id, 0x747eu);
    CHECK(c.display_connected);                       // card1-DP-1/DP-2 connected
    CHECK(!inv.cards[0].display_connected);           // iGPU connectors all disconnected
    CHECK_EQ(c.connected_connectors.size(), (std::size_t)2);
    // iGPU matched to its own KFD node.
    CHECK(inv.cards[0].have_kfd);
    CHECK_EQ(inv.cards[0].gfx_target(), std::string("gfx1036"));

    // Target tag from the sysfs/KFD identity alone (works in --dry-run).
    const TargetMatch tm = evaluate_target(c, "");
    CHECK(tm.match);
    CHECK(!tm.estimated);
    const TargetMatch igpu = evaluate_target(inv.cards[0], "");
    CHECK(!igpu.match);
}

MAAVO_TEST(gpu_selection_overrides) {
    FakeFs fs;
    build_machine(fs, true);
    const GpuInventory inv = discover_gpus(fs);
    CHECK(select_primary_gpu(inv.cards, "card0").ok);
    CHECK_EQ(select_primary_gpu(inv.cards, "card0").index, (std::size_t)0);
    CHECK_EQ(select_primary_gpu(inv.cards, "0000:0f:00.0").index, (std::size_t)0);
    CHECK_EQ(select_primary_gpu(inv.cards, "03:00.0").index, (std::size_t)1);
    CHECK_EQ(select_primary_gpu(inv.cards, "0000:03:00.0").index, (std::size_t)1);
    CHECK_EQ(select_primary_gpu(inv.cards, "CARD1").index, (std::size_t)1);
    const GpuSelection bad = select_primary_gpu(inv.cards, "card7");
    CHECK(!bad.ok);
    CHECK(bad.error.find("card1") != std::string::npos);   // lists what exists
    CHECK(!select_primary_gpu({}, "").ok);
}

MAAVO_TEST(gpu_without_kfd_is_estimated_from_pci_id) {
    FakeFs fs;
    build_machine(fs, false);
    const GpuInventory inv = discover_gpus(fs);
    CHECK(inv.ok);
    const GpuCard& c = inv.cards[1];
    CHECK(!c.have_kfd);
    CHECK(!c.kfd_error.empty());
    CHECK(c.have_table_identity);
    CHECK_EQ(c.gfx_target(), std::string("gfx1101"));
    CHECK(!c.gfx_from_kfd());
    const TargetMatch tm = evaluate_target(c, "");
    CHECK(tm.match);
    CHECK(tm.estimated);                               // tagged "estimated"
    CHECK(tm.reason.find("estimated") != std::string::npos);
}

MAAVO_TEST(gpu_pcie_chain_and_slot_link) {
    FakeFs fs;
    build_machine(fs, true);
    const GpuInventory inv = discover_gpus(fs);
    const GpuCard& c = inv.cards[1];
    CHECK_EQ(c.chain.size(), (std::size_t)4);
    CHECK_EQ(c.chain[0].role, std::string("root port"));
    CHECK_EQ(c.chain[3].bdf, std::string("0000:03:00.0"));
    CHECK_EQ(c.slot_hop, 1);                           // 01:00.0, below root port 00:01.1
    CHECK(c.chain[3].have_cur);
    CHECK_EQ(c.chain[3].cur_width, 16L);
    CHECK(std::fabs(c.chain[3].cur_gts - 16.0) < 1e-9);
    // iGPU: root port + device only; its own link is the slot link.
    CHECK_EQ(inv.cards[0].chain.size(), (std::size_t)2);
    CHECK_EQ(inv.cards[0].slot_hop, 1);
    CHECK_EQ(upstream_slot_hop_index({}), -1);
}

MAAVO_TEST(gpu_hwmon_and_clocks_real_capture) {
    FakeFs fs;
    build_machine(fs, true);
    const GpuInventory inv = discover_gpus(fs);
    const GpuCard& c = inv.cards[1];
    CHECK(c.hwmon.found);
    CHECK(c.hwmon.have_cap && std::fabs(c.hwmon.cap_w - 212.0) < 1e-9);
    CHECK(c.hwmon.have_cap_max && std::fabs(c.hwmon.cap_max_w - 244.0) < 1e-9);
    CHECK(c.hwmon.have_cap_default && std::fabs(c.hwmon.cap_default_w - 212.0) < 1e-9);
    CHECK(c.hwmon.have_cap_min && std::fabs(c.hwmon.cap_min_w - 190.0) < 1e-9);
    CHECK(c.hwmon.have_power_avg && std::fabs(c.hwmon.power_avg_w - 188.0) < 1e-9);
    CHECK(!c.hwmon.have_power_input);                  // power1_input = ABSENT
    CHECK(c.have_sclk && c.have_mclk);
    CHECK_EQ(c.force_perf_level, std::string("auto"));
    CHECK_EQ(c.power_dpm_state, std::string("performance"));
    // card0 has no power1_cap (real card0_hwmon.txt) but does expose a temperature.
    const GpuCard& i = inv.cards[0];
    CHECK(i.hwmon.found);
    CHECK(!i.hwmon.have_cap);
    CHECK_EQ(i.hwmon.temps.size(), (std::size_t)1);
}

MAAVO_TEST(gpu_load_refresh_reads_current_values) {
    FakeFs fs;
    build_machine(fs, true);
    GpuInventory inv = discover_gpus(fs);
    CHECK_EQ(inv.cards[1].gpu_busy, 81L);
    fs.file(std::string(kCard1Path) + "/gpu_busy_percent", "3\n");
    fs.file(std::string(kCard1Path) + "/mem_info_vram_used", "1048576\n");
    refresh_gpu_load(fs, inv.cards[1]);
    CHECK_EQ(inv.cards[1].gpu_busy, 3L);
    CHECK_EQ(inv.cards[1].vram_used, 1048576LL);
}

MAAVO_TEST(gpu_discovery_reports_missing_drm) {
    FakeFs fs;
    const GpuInventory inv = discover_gpus(fs);
    CHECK(!inv.ok);
    CHECK(!inv.error.empty());
}
