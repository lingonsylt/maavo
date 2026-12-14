#include <cmath>
#include <string>

#include "core/cpu_features.h"
#include "core/parsers.h"
#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;

namespace {

std::string fixture(const char* name) {
    platform::TextRead r =
        platform::read_file_text(std::string(MAAVO_FIXTURES_DIR) + "/" + name);
    if (!r.ok) throw mft::CheckFailure("fixture unreadable: " + std::string(name) + ": " + r.error);
    return r.text;
}

} // namespace

MAAVO_TEST(parse_lscpu) {
    const maavo::LscpuInfo info = maavo::parse_lscpu(fixture("lscpu.txt"));
    CHECK(info.ok);
    CHECK_EQ(info.model_name, std::string("13th Gen Intel(R) Core(TM) i7-1355U"));
    CHECK_EQ(info.sockets, 1L);
    CHECK_EQ(info.cores_per_socket, 7L);
    CHECK_EQ(info.threads_per_core, 2L);
    CHECK_EQ(info.cpus, 14L);
    // Broken fixture has no "CPU(s)" line: ok must be false.
    const maavo::LscpuInfo broken = maavo::parse_lscpu(fixture("lscpu_broken.txt"));
    CHECK(!broken.ok);
    CHECK_EQ(broken.model_name, std::string("13th Gen Intel(R) Core(TM) i7-1355U"));
}

MAAVO_TEST(parse_proc_cpuinfo) {
    const maavo::ProcCpuinfo info = maavo::parse_proc_cpuinfo(fixture("proc_cpuinfo.txt"));
    CHECK(info.ok);
    CHECK_EQ(info.processors, 2L);
    CHECK_EQ(info.model_name, std::string("13th Gen Intel(R) Core(TM) i7-1355U"));
    CHECK_EQ(info.flags, std::string("avx2 avx512f ssse3 f16c"));
}

MAAVO_TEST(parse_meminfo) {
    const maavo::MemInfo info = maavo::parse_meminfo(fixture("meminfo.txt"));
    CHECK(info.ok);
    CHECK_EQ(info.mem_total_kb, 15876544LL);
    CHECK_EQ(info.mem_available_kb, 12000000LL);
    CHECK_EQ(info.mem_free_kb, 1024000LL);
    CHECK_EQ(info.buffers_kb, 512000LL);
    CHECK_EQ(info.cached_kb, 4096000LL);
    CHECK_EQ(info.swap_total_kb, 2097148LL);
    CHECK_EQ(info.swap_free_kb, 2097148LL);
    const maavo::MemInfo no_total = maavo::parse_meminfo(fixture("meminfo_no_total.txt"));
    CHECK(!no_total.ok);
    CHECK_EQ(no_total.mem_free_kb, 1024000LL);
}

MAAVO_TEST(parse_sysfs_value_trims) {
    CHECK_EQ(maavo::parse_sysfs_value("  42\n"), std::string("42"));
    CHECK_EQ(maavo::parse_sysfs_value(""), std::string(""));
    CHECK_EQ(maavo::parse_sysfs_value("  \n "), std::string(""));
}

MAAVO_TEST(parse_rocminfo_gpu_agents_only) {
    const maavo::RocmInfo info = maavo::parse_rocminfo(fixture("rocminfo.txt"));
    CHECK(info.ok);
    CHECK_EQ(info.gpu_agents.size(), 1u);
    CHECK_EQ(info.gpu_agents[0].name, std::string("gfx1101"));
    CHECK_EQ(info.gpu_agents[0].gfx, std::string("gfx1101"));
    CHECK_EQ(info.gpu_agents[0].marketing_name, std::string("AMD Radeon RX 7800 XT"));
    CHECK_EQ(info.gpu_agents[0].compute_units, 52L);
    const maavo::RocmInfo empty = maavo::parse_rocminfo(fixture("rocminfo_empty.txt"));
    CHECK(!empty.ok);
    CHECK_EQ(empty.gpu_agents.size(), 0u);
}

MAAVO_TEST(parse_rocm_smi_vram_and_use) {
    const maavo::RocmSmiVram vram = maavo::parse_rocm_smi_vram(fixture("rocm_smi_vram.txt"));
    CHECK(vram.ok);
    CHECK(vram.have_used);
    CHECK_EQ(vram.used_bytes, 536870912LL);
    CHECK(vram.have_total);
    CHECK_EQ(vram.total_bytes, 16609103872LL);
    const maavo::RocmSmiUse use = maavo::parse_rocm_smi_use(fixture("rocm_smi_use.txt"));
    CHECK(use.ok);
    CHECK_EQ(use.gpu_use_percent, 42L);
    // Garbage input yields ok=false, never a crash.
    const maavo::RocmSmiVram bad = maavo::parse_rocm_smi_vram("nothing here");
    CHECK(!bad.ok);
    CHECK(!bad.have_used && !bad.have_total);
}
MAAVO_TEST(parse_lspci_both_slot_shapes) {
    const std::vector<maavo::LspciDevice> devs = maavo::parse_lspci(fixture("lspci.txt"));
    CHECK_EQ(devs.size(), 3u);
    CHECK_EQ(devs[0].slot, std::string("00:02.0"));
    CHECK(devs[0].description.find("Intel Corporation") != std::string::npos);
    CHECK_EQ(devs[1].slot, std::string("03:00.0"));
    CHECK(devs[1].description.find("RX 7800 XT") != std::string::npos);
    CHECK_EQ(devs[2].slot, std::string("0000:00:17.0"));
    CHECK(devs[2].description.find("SATA") != std::string::npos);
    // Empty and junk input.
    CHECK_EQ(maavo::parse_lspci("").size(), 0u);
    CHECK_EQ(maavo::parse_lspci("no devices here").size(), 0u);
}

MAAVO_TEST(parse_pci_link_cap_and_sta) {
    const maavo::PciLinkInfo link = maavo::parse_pci_link(fixture("lspci_vv.txt"));
    CHECK(link.ok);
    CHECK_EQ(link.max_speed, std::string("16 GT/s"));
    CHECK_EQ(link.max_width, std::string("x16"));
    CHECK_EQ(link.current_speed, std::string("16 GT/s"));
    CHECK_EQ(link.current_width, std::string("x16"));
    const maavo::PciLinkInfo none = maavo::parse_pci_link("Capabilities: [80] Express");
    CHECK(!none.ok);
}

MAAVO_TEST(parse_nvidia_smi_csv) {
    const maavo::NvidiaSmiGpu gpu = maavo::parse_nvidia_smi(fixture("nvidia_smi.csv"));
    CHECK(gpu.ok);
    CHECK_EQ(gpu.name, std::string("NVIDIA GeForce MX550"));
    CHECK_EQ(gpu.driver_version, std::string("551.86"));
    CHECK_EQ(gpu.memory_total_mib, 4096LL);
    CHECK_EQ(gpu.memory_used_mib, 1234LL);
    CHECK_EQ(gpu.utilization_percent, 3L);
    // Short CSV: name only, rest stay unknown, never guessed.
    const maavo::NvidiaSmiGpu short_gpu = maavo::parse_nvidia_smi(fixture("nvidia_smi_short.csv"));
    CHECK(short_gpu.ok);
    CHECK_EQ(short_gpu.name, std::string("NVIDIA GeForce MX550"));
    CHECK_EQ(short_gpu.memory_total_mib, -1LL);
    CHECK_EQ(short_gpu.memory_used_mib, -1LL);
    CHECK_EQ(short_gpu.utilization_percent, -1L);
}

MAAVO_TEST(parse_cpu_stat_and_busy_percent) {
    const maavo::CpuTimeCounters a = maavo::parse_cpu_stat_line(fixture("proc_stat.txt"));
    CHECK(a.ok);
    CHECK_EQ(a.user, 1000ULL);
    CHECK_EQ(a.nice, 50ULL);
    CHECK_EQ(a.system, 800ULL);
    CHECK_EQ(a.idle, 20000ULL);
    CHECK_EQ(a.iowait, 100ULL);
    CHECK_EQ(a.irq, 10ULL);
    CHECK_EQ(a.softirq, 20ULL);
    CHECK_EQ(a.steal, 5ULL);
    const maavo::CpuTimeCounters b = maavo::parse_cpu_stat_line(fixture("proc_stat_second.txt"));
    CHECK(b.ok);
    // d_total = 670, d_idle = 520 -> busy = 100 * 150/670.
    const double busy = maavo::cpu_busy_percent(a, b);
    CHECK(std::fabs(busy - 22.388059701492537) < 1e-9);
    // No advance -> NaN, never 0 or inf.
    CHECK(std::isnan(maavo::cpu_busy_percent(a, a)));
    CHECK(std::isnan(maavo::cpu_busy_percent(maavo::parse_cpu_stat_line(fixture("proc_stat_broken.txt")), a)));
    CHECK(!maavo::parse_cpu_stat_line(fixture("proc_stat_broken.txt")).ok);
}

MAAVO_TEST(parse_loadavg) {
    const maavo::LoadAvg la = maavo::parse_loadavg(fixture("loadavg.txt"));
    CHECK(la.ok);
    CHECK(std::fabs(la.l1 - 1.25) < 1e-12);
    CHECK(std::fabs(la.l5 - 0.75) < 1e-12);
    CHECK(std::fabs(la.l15 - 0.50) < 1e-12);
    CHECK_EQ(la.runnable, 2L);
    CHECK_EQ(la.total, 567L);
    CHECK(!maavo::parse_loadavg(fixture("loadavg_broken.txt")).ok);
    CHECK(!maavo::parse_loadavg("").ok);
}

MAAVO_TEST(parse_proc_pid_stat) {
    const maavo::ProcPidStat ps = maavo::parse_proc_pid_stat(fixture("proc_pid_stat.txt"));
    CHECK(ps.ok);
    CHECK_EQ(ps.pid, 1234L);
    CHECK_EQ(ps.comm, std::string("llama-server"));
    CHECK_EQ(ps.utime_ticks, 300ULL);
    CHECK_EQ(ps.stime_ticks, 150ULL);
    CHECK_EQ(ps.rss_pages, 5000LL);
    const maavo::ProcPidStat trunc = maavo::parse_proc_pid_stat(fixture("proc_pid_stat_truncated.txt"));
    CHECK(!trunc.ok);
    CHECK(!maavo::parse_proc_pid_stat("no parens here").ok);
}
MAAVO_TEST(parse_reg_query) {
    const std::string text = fixture("reg_query.txt");
    const std::vector<maavo::RegValue> values = maavo::parse_reg_query(text);
    CHECK_EQ(values.size(), 3u);
    CHECK_EQ(values[0].name, std::string("ProcessorNameString"));
    CHECK_EQ(values[0].type, std::string("REG_SZ"));
    CHECK_EQ(values[0].data, std::string("13th Gen Intel(R) Core(TM) i7-1355U"));
    std::string data;
    CHECK(maavo::find_reg_value(text, "processornamEstring", data));
    CHECK_EQ(data, std::string("13th Gen Intel(R) Core(TM) i7-1355U"));
    CHECK(!maavo::find_reg_value(text, "NoSuchValue", data));
    // Key-path lines (no REG_ type) are skipped, not parsed as values.
    CHECK(maavo::parse_reg_query("HKEY_LOCAL_MACHINE\\SOFTWARE").empty());
}

MAAVO_TEST(parse_memory_module_lines) {
    const maavo::MemoryModuleInfo info =
        maavo::parse_memory_module_lines(fixture("memory_modules.txt"));
    CHECK(info.ok);
    CHECK_EQ(info.modules.size(), 2u);
    CHECK_EQ(info.modules[0].bank_label, std::string("Bank 0"));
    CHECK_EQ(info.modules[0].capacity_bytes, 17179869184LL);
    CHECK_EQ(info.modules[0].speed_mts, 4800L);
    CHECK_EQ(info.modules[0].configured_speed_mts, 4800L);
    CHECK_EQ(info.modules[0].type_detail, 128L);
    CHECK_EQ(info.modules[0].type_string, std::string("DDR4"));
    CHECK_EQ(info.modules[0].manufacturer, std::string("Samsung"));
    CHECK_EQ(info.modules[0].part_number, std::string("M471A5244CB0-CWE"));
    // Bad line count is an error, never a partial success.
    const maavo::MemoryModuleInfo bad =
        maavo::parse_memory_module_lines(fixture("memory_modules_bad.txt"));
    CHECK(!bad.ok);
    CHECK(bad.error.find("expected 8") != std::string::npos);
    CHECK(!maavo::parse_memory_module_lines("").ok);
}

MAAVO_TEST(parse_dmidecode_memory) {
    const maavo::DmidecodeMemory mem =
        maavo::parse_dmidecode_memory(fixture("dmidecode_memory.txt"));
    CHECK(mem.ok);
    CHECK_EQ(mem.installed_modules.size(), 1u);
    CHECK_EQ(mem.total_size_mb, 16384LL);
    CHECK_EQ(mem.installed_modules[0].locator, std::string("ChannelA-DIMM0"));
    CHECK_EQ(mem.installed_modules[0].size_mb, 16384LL);
    CHECK_EQ(mem.installed_modules[0].speed_mts, 4800L);
    CHECK_EQ(mem.installed_modules[0].type, std::string("DDR5"));
    CHECK_EQ(mem.installed_modules[0].manufacturer, std::string("Samsung"));
    CHECK_EQ(mem.installed_modules[0].part_number, std::string("M471A5244CB0-CWE"));
    // Non-dmidecode input is rejected, not silently empty.
    CHECK(!maavo::parse_dmidecode_memory(fixture("dmidecode_memory_empty.txt")).ok);
}

MAAVO_TEST(parse_uname_a) {
    const maavo::UnameInfo u = maavo::parse_uname_a(fixture("uname_a.txt"));
    CHECK(u.ok);
    CHECK_EQ(u.kernel_name, std::string("Linux"));
    CHECK_EQ(u.nodename, std::string("cachyos"));
    CHECK_EQ(u.release, std::string("6.6.9-1-cachyos"));
    CHECK_EQ(u.machine, std::string("x86_64"));
    CHECK_EQ(u.version, std::string("#1 SMP PREEMPT_DYNAMIC Thu, 01 Feb 2024 00:00:00 UTC"));
    // Without the GNU/Linux suffix.
    const maavo::UnameInfo u2 = maavo::parse_uname_a("Linux host 6.1.0 #1 SMP x86_64");
    CHECK(u2.ok);
    CHECK_EQ(u2.machine, std::string("x86_64"));
    CHECK_EQ(u2.version, std::string("#1 SMP"));
    CHECK(!maavo::parse_uname_a("Linux host").ok);
}
MAAVO_TEST(summarize_cpu_capacities) {
    const maavo::CpuCapacitySummary empty = maavo::summarize_cpu_capacities({});
    CHECK(!empty.ok);
    // Single capacity class: not hybrid, all cores count as the high group.
    std::vector<maavo::CpuCapacityEntry> uniform = {
        {0, 100}, {1, 100}, {2, 100}, {3, 100},
    };
    const maavo::CpuCapacitySummary one = maavo::summarize_cpu_capacities(uniform);
    CHECK(one.ok);
    CHECK(!one.hybrid);
    CHECK_EQ(one.logical_cpu_count, 4L);
    CHECK_EQ(one.higher_capacity_cores, 4L);
    CHECK_EQ(one.distinct_capacities.size(), 1u);
    // Two distinct capacities -> hybrid; higher group = max-capacity cores.
    std::vector<maavo::CpuCapacityEntry> hybrid = {
        {0, 100}, {1, 100}, {2, 64}, {3, 64}, {4, 100}, {5, 64},
    };
    const maavo::CpuCapacitySummary two = maavo::summarize_cpu_capacities(hybrid);
    CHECK(two.ok);
    CHECK(two.hybrid);
    CHECK_EQ(two.logical_cpu_count, 6L);
    CHECK_EQ(two.higher_capacity_cores, 3L);
    CHECK_EQ(two.distinct_capacities.size(), 2u);
    CHECK_EQ(two.distinct_capacities[0], 64L);
    CHECK_EQ(two.distinct_capacities[1], 100L);
}

MAAVO_TEST(cpu_features_decode_bit_positions) {
    maavo::CpuidWords zero;
    const maavo::CpuFeatures none = maavo::decode_cpu_features(zero);
    CHECK(!none.avx && !none.f16c && !none.avx2 && !none.avx512f && !none.fma);
    CHECK(!none.avx512bf16 && !none.avx512vnni && !none.avx_vnni);
    CHECK(!none.avx512_usable() && !none.avx2_usable());

    // Each bit is independent and lives in the documented register.
    maavo::CpuidWords w;
    w.leaf7_0_ecx = (1u << 11);
    maavo::CpuFeatures f = maavo::decode_cpu_features(w);
    CHECK(f.avx512vnni && !f.avx512bf16 && !f.avx_vnni);
    w = maavo::CpuidWords();
    w.leaf7_1_eax = (1u << 5);
    f = maavo::decode_cpu_features(w);
    CHECK(f.avx512bf16 && !f.avx512vnni && !f.avx_vnni);
    w = maavo::CpuidWords();
    w.leaf7_1_eax = (1u << 4);
    f = maavo::decode_cpu_features(w);
    CHECK(f.avx_vnni && !f.avx512bf16 && !f.avx512vnni);
    // The old, wrong position (leaf 7.1 EAX bit 11) must mean nothing.
    w = maavo::CpuidWords();
    w.leaf7_1_eax = (1u << 11);
    f = maavo::decode_cpu_features(w);
    CHECK(!f.avx512vnni && !f.avx512bf16 && !f.avx_vnni);
    // XCR0 gating.
    w = maavo::CpuidWords();
    w.leaf7_0_ebx = (1u << 16);
    w.have_xcr0 = true;
    w.xcr0 = 0x6;                        // SSE+AVX only
    f = maavo::decode_cpu_features(w);
    CHECK(f.avx512f && f.os_ymm_state && !f.os_zmm_state && !f.avx512_usable());
    w.xcr0 = 0xe6;                       // + opmask, ZMM_Hi256, Hi16_ZMM
    f = maavo::decode_cpu_features(w);
    CHECK(f.os_zmm_state && f.avx512_usable());
}

MAAVO_TEST(cpu_features_real_cpuid_agrees_with_proc_cpuinfo) {
    const maavo::CpuidDump dump =
        maavo::parse_cpuid_dump(fixture("linux_real/cpuid_leaves.txt"));
    CHECK(dump.ok);
    CHECK(dump.words.have_xcr0);
    const maavo::CpuFeatures f = maavo::decode_cpu_features(dump.words);
    const maavo::ProcCpuinfo ci =
        maavo::parse_proc_cpuinfo(fixture("linux_real/proc_cpuinfo.txt"));
    CHECK(ci.ok);
    // Flag set of the first processor, space-delimited.
    const std::string flags = " " + ci.flags + " ";
    int compared = 0;
    for (const auto& kv : maavo::cpuinfo_flag_view(f)) {
        const bool in_cpuinfo = flags.find(" " + kv.first + " ") != std::string::npos;
        if (in_cpuinfo != kv.second)
            throw mft::CheckFailure("CPUID and /proc/cpuinfo disagree on flag '"
                                    + kv.first + "'");
        ++compared;
    }
    CHECK(compared >= 16);
    // The values this machine is known to have (Zen 4, no VEX VNNI).
    CHECK(f.avx512f && f.avx512dq && f.avx512bw && f.avx512vl && f.avx512ifma);
    CHECK(f.avx512vbmi && f.avx512vbmi2 && f.avx512vnni && f.avx512bitalg);
    CHECK(f.avx512vpopcntdq && f.avx512bf16);
    CHECK(f.avx2 && f.fma && f.f16c);
    CHECK(!f.avx_vnni);
    CHECK(f.avx512_usable());
}

// ---------------------------------------------------------------------------
// Real captures from the test system (tests/fixtures/linux_real/, task 0.2).
// Static hardware fields are valid; load/memory-in-use values reflect the
// example workload and are only checked for shape, never
// for exact numbers.
// ---------------------------------------------------------------------------

MAAVO_TEST(parse_real_capture_cpuinfo_and_meminfo) {
    const ProcCpuinfo ci =
        maavo::parse_proc_cpuinfo(fixture("linux_real/proc_cpuinfo.txt"));
    CHECK(ci.ok);
    CHECK_EQ(ci.processors, 12L);
    CHECK_EQ(ci.model_name, std::string("AMD Ryzen 5 7600X 6-Core Processor"));
    CHECK(ci.flags.find("avx512f") != std::string::npos);
    CHECK(ci.flags.find("avx512_bf16") != std::string::npos);
    CHECK(ci.flags.find("avx512_vnni") != std::string::npos);
    CHECK(ci.flags.find(" avx_vnni") == std::string::npos); // no VEX AVX-VNNI

    const MemInfo mi = maavo::parse_meminfo(fixture("linux_real/proc_meminfo.txt"));
    CHECK(mi.ok);
    CHECK_EQ(mi.mem_total_kb, 31906736LL); // static: 32 GB module
    CHECK(mi.mem_available_kb > 0);        // load-dependent, shape only
    CHECK(mi.mem_free_kb >= 0);
}

MAAVO_TEST(parse_real_capture_lscpu_and_uname) {
    const LscpuInfo li = maavo::parse_lscpu(fixture("linux_real/lscpu.txt"));
    CHECK(li.ok);
    CHECK_EQ(li.model_name, std::string("AMD Ryzen 5 7600X 6-Core Processor"));
    CHECK_EQ(li.sockets, 1L);
    CHECK_EQ(li.cores_per_socket, 6L);
    CHECK_EQ(li.threads_per_core, 2L);
    CHECK_EQ(li.cpus, 12L);

    const UnameInfo u = maavo::parse_uname_a(fixture("linux_real/uname_a.txt"));
    CHECK(u.ok);
    CHECK_EQ(u.kernel_name, std::string("Linux"));
    CHECK_EQ(u.release, std::string("7.3.7-2-cachyos"));
    CHECK_EQ(u.machine, std::string("x86_64"));
    CHECK_EQ(u.nodename, std::string("redacted-host")); // hostname redacted
}

MAAVO_TEST(parse_real_capture_lspci) {
    const std::vector<LspciDevice> devs =
        maavo::parse_lspci(fixture("linux_real/lspci.txt"));
    CHECK_EQ(devs.size(), 47u); // static device list on this board
    bool saw_dgpu = false, saw_igpu = false;
    for (const LspciDevice& d : devs) {
        if (d.slot == "03:00.0") {
            saw_dgpu = true;
            CHECK(d.description.find("Navi 32") != std::string::npos);
            CHECK(d.description.find("7800 XT") != std::string::npos);
        }
        if (d.slot == "0f:00.0") {
            saw_igpu = true;
            CHECK(d.description.find("Raphael") != std::string::npos);
        }
    }
    CHECK(saw_dgpu);
    CHECK(saw_igpu);
    // Unprivileged lspci -vv cannot read capabilities on this machine; the
    // capture documents "Capabilities: <access denied>" instead of LnkCap /
    // LnkSta, so parse_pci_link has no real link data to parse here.
    const PciLinkInfo link =
        maavo::parse_pci_link(fixture("linux_real/lspci_vv_gpu.txt"));
    CHECK(!link.ok);
    CHECK(link.max_speed.empty());
    CHECK(link.current_speed.empty());
}

MAAVO_TEST(parse_real_capture_rocm_smi_and_failures) {
    // Real rocm-smi has no "VRAM Total Available" line: the total comes from
    // "VRAM Total Memory (B)". First GPU (the dGPU) must win over the iGPU.
    const RocmSmiVram vram =
        maavo::parse_rocm_smi_vram(fixture("linux_real/rocm_smi_vram.txt"));
    CHECK(vram.ok);
    CHECK(vram.have_total);
    CHECK_EQ(vram.total_bytes, 17163091968LL); // static: 7800 XT VRAM
    CHECK(vram.have_used);
    CHECK(vram.used_bytes > 0); // load-dependent, shape only
    CHECK(vram.used_bytes <= vram.total_bytes);

    const RocmSmiUse use =
        maavo::parse_rocm_smi_use(fixture("linux_real/rocm_smi_use.txt"));
    CHECK(use.ok);
    CHECK(use.gpu_use_percent >= 0 && use.gpu_use_percent <= 100);

    // rocminfo fails without /dev/kfd access: no GPU agents, ok=false.
    const RocmInfo ri =
        maavo::parse_rocminfo(fixture("linux_real/rocminfo_unavailable.txt"));
    CHECK(!ri.ok);
    CHECK_EQ(ri.gpu_agents.size(), 0u);

    // dmidecode without root fails: capture must not parse as memory info.
    CHECK(!maavo::parse_dmidecode_memory(
        fixture("linux_real/dmidecode_memory_unavailable.txt")).ok);

    // Synthetic /proc/<pid>/stat line for a shell.
    const ProcPidStat ps =
        maavo::parse_proc_pid_stat(fixture("linux_real/proc_pid_stat.txt"));
    CHECK(ps.ok);
    CHECK_EQ(ps.comm, std::string("bash"));
    CHECK(ps.rss_pages > 0);
}
