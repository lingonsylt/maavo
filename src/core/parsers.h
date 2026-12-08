#pragma once
// Pure text parsers for machine-profile captures. Every parser takes text and
// fills a struct; none of them touch the OS, so they are unit-tested here
// against fixtures in tests/fixtures (all labelled synthetic).
#include <cstdint>
#include <string>
#include <vector>

namespace maavo {

// ---------- lscpu ----------
struct LscpuInfo {
    bool ok = false;
    std::string model_name;
    long sockets = 0;
    long cores_per_socket = 0;
    long threads_per_core = 0;
    long cpus = 0;
};
LscpuInfo parse_lscpu(const std::string& text);

// ---------- /proc/cpuinfo ----------
struct ProcCpuinfo {
    bool ok = false;
    std::string model_name;
    std::string flags;   // flags line of the first processor entry
    long processors = 0; // number of "processor" entries
};
ProcCpuinfo parse_proc_cpuinfo(const std::string& text);

// ---------- /proc/meminfo ----------
struct MemInfo {
    bool ok = false;
    long long mem_total_kb = 0;
    long long mem_available_kb = 0;
    long long mem_free_kb = 0;
    long long buffers_kb = 0;
    long long cached_kb = 0;
    long long swap_total_kb = 0;
    long long swap_free_kb = 0;
};
MemInfo parse_meminfo(const std::string& text);

// ---------- sysfs single-value files ----------
// Trims surrounding whitespace/newlines; returns "" for empty input.
std::string parse_sysfs_value(const std::string& text);

// ---------- rocminfo ----------
struct RocmAgent {
    std::string name;           // agent name as printed
    std::string marketing_name; // e.g. "AMD Radeon RX 7800 XT"
    std::string gfx;            // raw gfx string as printed, e.g. "gfx1101"
    long compute_units = -1;
};
struct RocmInfo {
    bool ok = false;
    std::vector<RocmAgent> gpu_agents; // GPU agents only; CPU agents skipped
};
RocmInfo parse_rocminfo(const std::string& text);

// ---------- rocm-smi (subset of --showmeminfo vram / --showuse) ----------
struct RocmSmiVram {
    bool ok = false;
    bool have_used = false;
    long long used_bytes = -1;
    bool have_total = false;
    long long total_bytes = -1;
};
RocmSmiVram parse_rocm_smi_vram(const std::string& text);

struct RocmSmiUse {
    bool ok = false;
    long gpu_use_percent = -1;
};
RocmSmiUse parse_rocm_smi_use(const std::string& text);

// ---------- lspci ----------
struct LspciDevice {
    std::string slot;        // e.g. "03:00.0"
    std::string description; // rest of the line
};
std::vector<LspciDevice> parse_lspci(const std::string& text);

// ---------- PCI link capability/status (lspci -vv) ----------
struct PciLinkInfo {
    bool ok = false;
    std::string current_speed; // e.g. "16.0 GT/s PCI Express 4.0 x16"
    std::string current_width; // e.g. "x16"
    std::string max_speed;
    std::string max_width;
};
PciLinkInfo parse_pci_link(const std::string& text);
// ---------- nvidia-smi --query-gpu=... --format=csv,noheader,nounits ----------
struct NvidiaSmiGpu {
    bool ok = false;
    std::string name;
    std::string driver_version;
    long long memory_total_mib = -1;
    long long memory_used_mib = -1;
    long utilization_percent = -1;
};
NvidiaSmiGpu parse_nvidia_smi(const std::string& text);

// ---------- /proc/stat ----------
struct CpuTimeCounters {
    bool ok = false;
    unsigned long long user = 0;
    unsigned long long nice = 0;
    unsigned long long system = 0;
    unsigned long long idle = 0;
    unsigned long long iowait = 0;
    unsigned long long irq = 0;
    unsigned long long softirq = 0;
    unsigned long long steal = 0;
};
CpuTimeCounters parse_cpu_stat_line(const std::string& text);

// Busy percent between two samples taken some wall-clock time apart.
// Returns NaN when the counters did not advance.
double cpu_busy_percent(const CpuTimeCounters& prev, const CpuTimeCounters& cur);

// ---------- /proc/loadavg ----------
struct LoadAvg {
    bool ok = false;
    double l1 = 0.0;
    double l5 = 0.0;
    double l15 = 0.0;
    long runnable = -1;
    long total = -1;
};
LoadAvg parse_loadavg(const std::string& text);

// ---------- /proc/<pid>/stat ----------
// Field order (1-based): pid, comm, state, ..., utime(14), stime(15), ...,
// rss(24, in pages). comm may contain spaces and parentheses.
struct ProcPidStat {
    bool ok = false;
    long pid = -1;
    std::string comm; // without parentheses
    unsigned long long utime_ticks = 0;
    unsigned long long stime_ticks = 0;
    long long rss_pages = -1;
};
ProcPidStat parse_proc_pid_stat(const std::string& text);

// ---------- Windows registry (reg query output) ----------
struct RegValue {
    std::string name;
    std::string type;  // REG_SZ, REG_DWORD, ...
    std::string data;
};
std::vector<RegValue> parse_reg_query(const std::string& text);
bool find_reg_value(const std::string& text, const std::string& value_name,
                    std::string& data);

// ---------- Windows memory modules (CIM/WMI fallback, pipe-separated) ----------
// One line per module:
// bank|capacity_bytes|speed_mts|configured_speed_mts|type_detail|form_factor|manufacturer|part_number
struct MemoryModule {
    std::string bank_label;
    long long capacity_bytes = 0;
    long speed_mts = 0;
    long configured_speed_mts = 0;
    long type_detail = -1;
    std::string type_string; // mapped when known, else "unknown (raw TypeDetail=N)"
    std::string form_factor;
    std::string manufacturer;
    std::string part_number;
};
struct MemoryModuleInfo {
    bool ok = false;
    std::string error;
    std::vector<MemoryModule> modules;
};
MemoryModuleInfo parse_memory_module_lines(const std::string& text);

// ---------- dmidecode -t memory (Linux module details) ----------
struct DmidecodeModule {
    std::string locator;
    bool installed = false;
    long long size_mb = 0;       // 0 when unknown
    long speed_mts = 0;          // 0 when unknown
    std::string type;            // e.g. "DDR5", "DDR4"
    std::string manufacturer;
    std::string part_number;
};
struct DmidecodeMemory {
    bool ok = false;
    std::vector<DmidecodeModule> installed_modules;
    long long total_size_mb = 0;
};
// Parses the standard dmidecode "Memory Device" block layout. Only the fields
// listed above are extracted; anything absent stays unknown (never guessed).
DmidecodeMemory parse_dmidecode_memory(const std::string& text);

// ---------- Linux P/E topology via /sys/.../cpu_capacity ----------
struct CpuCapacityEntry {
    long cpu = -1;
    long capacity = -1;
};
struct CpuCapacitySummary {
    bool ok = false;
    bool hybrid = false;          // true when >= 2 distinct capacities exist
    long logical_cpu_count = -1;
    long higher_capacity_cores = -1; // cores at the maximum capacity (P on Intel)
    std::vector<long> distinct_capacities;
    std::string note;
};
CpuCapacitySummary summarize_cpu_capacities(const std::vector<CpuCapacityEntry>& entries);

// ---------- CPUID words -> ISA flags ----------
struct CpuidWords {
    uint32_t leaf1_ecx = 0;
    uint32_t leaf7_0_ebx = 0;
    uint32_t leaf7_1_eax = 0;
};
struct IsaFlags {
    bool avx = false;        // CPUID.1:ECX[28] (OSXSAVE[27] required by caller)
    bool f16c = false;       // CPUID.1:ECX[29]
    bool avx2 = false;       // CPUID.7.0:EBX[5]
    bool avx512f = false;    // CPUID.7.0:EBX[16]
    bool avx512_bf16 = false; // CPUID.7.1:EAX[5]
    bool avx512_vnni = false; // CPUID.7.1:EAX[11]
    // AVX-VNNI (VEX-encoded) is deliberately absent: its CPUID bit position
    // could not be verified offline. Doctor reports it as unavailable.
};
IsaFlags cpu_flags_from_cpuid(const CpuidWords& words);

// ---------- uname -a ----------
struct UnameInfo {
    bool ok = false;
    std::string kernel_name;
    std::string nodename;
    std::string release;
    std::string version;
    std::string machine;
};
UnameInfo parse_uname_a(const std::string& text);

} // namespace maavo