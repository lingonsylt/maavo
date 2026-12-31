// glibc visibility: this translation unit is compiled as strict ISO C++,
// which hides POSIX and misc declarations (clock_gettime, nanosleep,
// statvfs.f_mntfromname, ...) unless we opt in here.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif

// Linux platform implementation (plan D11). Compiles clean under -Wall
// -Wextra -Wpedantic with gcc 16.2.1 and clang 23.1.5 on the CachyOS target
// (task 0.2). Every failure path reports "unavailable: <reason>" rather than
// guessing. Measurements on this machine are only meaningful with the model
// server stopped; see AGENTS.md.
#include "platform/platform.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cpuid.h>
#include <dlfcn.h>
#include <set>
#include <utility>

#include "core/parsers.h"
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <time.h>
#include <sys/statvfs.h>

namespace maavo::platform {

std::uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (std::uint64_t)ts.tv_sec * 1000000000ull + (std::uint64_t)ts.tv_nsec;
}

long long now_epoch_seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long)ts.tv_sec;
}

void sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, nullptr);
}

TextRead read_file_text(const std::string& path) {
    TextRead out;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        out.error = std::string("fopen failed: ") + strerror(errno);
        return out;
    }
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.text.append(buf, n);
    if (ferror(f)) {
        out.error = "read error";
        fclose(f);
        return out;
    }
    fclose(f);
    out.ok = true;
    return out;
}

CommandResult run_command(const std::string& exe, const std::vector<std::string>& args) {
    CommandResult out;
    // stdout and stderr go to a file in memory. A pipe would have to be drained while the command runs, and a process that the command leaves behind would keep it open.
    const int fd = memfd_create("maavo_cmd", MFD_CLOEXEC);
    if (fd < 0) { out.error = std::string("memfd_create failed: ") + strerror(errno); return out; }
    std::vector<char*> argv{const_cast<char*>(exe.c_str())};
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    posix_spawn_file_actions_t io;
    posix_spawn_file_actions_init(&io);
    posix_spawn_file_actions_adddup2(&io, fd, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&io, fd, STDERR_FILENO);
    pid_t pid = -1;
    const int failed = posix_spawnp(&pid, exe.c_str(), &io, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&io);
    if (failed) {
        out.error = "cannot run " + exe + ": " + strerror(failed);
    } else {
        int status = 0;
        pid_t done;
        do { done = waitpid(pid, &status, 0); } while (done < 0 && errno == EINTR);
        char buf[65536];
        ssize_t n = 0;
        while ((n = pread(fd, buf, sizeof buf, (off_t)out.output.size())) > 0) out.output.append(buf, (size_t)n);
        if (done < 0) out.error = std::string("waitpid failed: ") + strerror(errno);
        else if (WIFSIGNALED(status)) out.error = std::string("ended by signal ") + strsignal(WTERMSIG(status));
        else if ((out.exit_code = WEXITSTATUS(status)) != 0) out.error = "exit code " + std::to_string(out.exit_code);
        else if (n < 0) out.error = "cannot read the output";
        else out.ok = true;
    }
    close(fd);
    return out;
}

bool path_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

bool make_directories(const std::string& path) {
    if (path.empty()) return false;
    struct stat st;
    if (stat(path.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    for (size_t i = 1; i < path.size(); ++i) {
        // Create every ancestor prefix path[0, i) that ends before a '/'.
        // i starts at 1 so a leading "/" (the root) is never passed to mkdir.
        if (path[i] != '/') continue;
        const std::string cur = path.substr(0, i);
        if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

bool delete_file(const std::string& path, std::string& error) {
    if (unlink(path.c_str()) == 0) {
        error.clear();
        return true;
    }
    error = std::string("unlink failed: ") + strerror(errno);
    return false;
}

long long file_size(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return -1;
    return (long long)st.st_size;
}

std::string temp_dir() {
    const char* t = getenv("TMPDIR");
    if (t && *t) return std::string(t);
    return "/tmp";
}

void default_env(const char* name, const char* value) { (void)setenv(name, value, 0); }

std::string exe_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    std::string s(buf);
    std::string::size_type slash = s.find_last_of('/');
    return slash == std::string::npos ? std::string() : s.substr(0, slash);
}
MemoryStatus memory_status() {
    MemoryStatus out;
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_size <= 0) {
        out.error = "sysconf(_SC_PHYS_PAGES/_SC_PAGESIZE) unavailable";
        return out;
    }
    // MemAvailable is the honest "available" figure (kernel 3.14+).
    TextRead tr = read_file_text("/proc/meminfo");
    if (!tr.ok) {
        out.error = "/proc/meminfo unreadable: " + tr.error;
        return out;
    }
    // Minimal inline scan (parsers live in core; here we only need one line).
    unsigned long long avail = 0;
    size_t pos = 0;
    while (pos < tr.text.size()) {
        size_t eol = tr.text.find('\n', pos);
        if (eol == std::string::npos) eol = tr.text.size();
        std::string line = tr.text.substr(pos, eol - pos);
        pos = eol + 1;
        if (line.rfind("MemAvailable:", 0) == 0) avail = strtoull(line.c_str() + 13, nullptr, 10);
    }
    out.ok = true;
    out.total_bytes = (unsigned long long)pages * (unsigned long long)page_size;
    out.available_bytes = avail * 1024ull; // meminfo reports kB
    if (avail == 0) out.available_bytes = 0;
    return out;
}

ProcessMemory process_memory() {
    ProcessMemory out;
    TextRead tr = read_file_text("/proc/self/status");
    if (!tr.ok) {
        out.error = "/proc/self/status unreadable: " + tr.error;
        return out;
    }
    size_t pos = 0;
    int found = 0;
    while (pos < tr.text.size()) {
        size_t eol = tr.text.find('\n', pos);
        if (eol == std::string::npos) eol = tr.text.size();
        const std::string line = tr.text.substr(pos, eol - pos);
        pos = eol + 1;
        unsigned long long* dst = nullptr;
        size_t skip = 0;
        if (line.rfind("RssAnon:", 0) == 0) { dst = &out.rss_anon; skip = 8; }
        else if (line.rfind("RssFile:", 0) == 0) { dst = &out.rss_file; skip = 8; }
        else if (line.rfind("RssShmem:", 0) == 0) { dst = &out.rss_shmem; skip = 9; }
        else if (line.rfind("VmSwap:", 0) == 0) { dst = &out.swap_bytes; skip = 7; }
        if (dst) { *dst = strtoull(line.c_str() + skip, nullptr, 10) * 1024ull; ++found; }
    }
    if (found < 4) { out.error = "/proc/self/status lacks the Rss fields"; return out; }
    out.ok = true;
    return out;
}

DiskFree disk_free_bytes(const std::string& path) {
    DiskFree out;
    struct statvfs vfs;
    if (statvfs(path.c_str(), &vfs) != 0) {
        out.error = std::string("statvfs failed: ") + strerror(errno);
        return out;
    }
    out.ok = true;
    out.bytes = (unsigned long long)vfs.f_bavail * (unsigned long long)vfs.f_frsize;
    return out;
}

CpuidResult cpuid_info() {
    CpuidResult out;
    uint32_t regs[4];
    if (!__get_cpuid(1, &regs[0], &regs[1], &regs[2], &regs[3])) {
        out.error = "CPUID leaf 1 unavailable";
        return out;
    }
    out.leaf1_ecx = regs[2];
    uint32_t max_leaf = regs[0];
    if (max_leaf >= 7) {
        if (!__get_cpuid_count(7, 0, &regs[0], &regs[1], &regs[2], &regs[3])) {
            out.error = "CPUID leaf 7 unavailable";
            return out;
        }
        out.leaf7_0_ebx = regs[1];
        if (max_leaf >= 7) {
            __get_cpuid_count(7, 1, &regs[0], &regs[1], &regs[2], &regs[3]);
            out.leaf7_1_eax = regs[0];
        }
    }
    out.ok = true;
    return out;
}

CoreTopology core_topology() {
    CoreTopology out;
    // Logical CPUs from /sys/devices/system/cpu/present ("0-19" or "0-15").
    TextRead present = read_file_text("/sys/devices/system/cpu/present");
    if (!present.ok) {
        out.error = "/sys/devices/system/cpu/present unreadable: " + present.error;
        return out;
    }
    int logical = 0;
    size_t pos = 0;
    std::string text = present.text;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        size_t dash = line.find('-');
        if (dash == std::string::npos) {
            long v = strtol(line.c_str(), nullptr, 10);
            if (v >= 0) logical += 1;
        } else {
            long a = strtol(line.c_str(), nullptr, 10);
            long b = strtol(line.c_str() + dash + 1, nullptr, 10);
            if (a >= 0 && b >= a) logical += (int)(b - a + 1);
        }
    }
    out.logical_cpus = logical;

    // Physical cores: unique (package_id, core_id) pairs from sysfs topology.
    std::set<std::pair<long, long>> cores;
    for (int cpu = 0; cpu < logical; ++cpu) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        TextRead pkg = read_file_text(base + "physical_package_id");
        TextRead core = read_file_text(base + "core_id");
        if (pkg.ok && core.ok) {
            cores.insert({strtol(parse_sysfs_value(pkg.text).c_str(), nullptr, 10),
                          strtol(parse_sysfs_value(core.text).c_str(), nullptr, 10)});
        }
    }
    out.physical_cores = (int)cores.size();

    // Hybrid detection via cpu_capacity (present on Intel 12th+ with the
    // kernel's scheduling classes; absent on AMD -> hybrid stays false with a
    // note, never guessed).
    std::set<long> capacities;
    bool any_capacity = false;
    for (int cpu = 0; cpu < logical; ++cpu) {
        TextRead cap = read_file_text(
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
        if (!cap.ok) continue;
        long v = strtol(parse_sysfs_value(cap.text).c_str(), nullptr, 10);
        capacities.insert(v);
        any_capacity = true;
    }
    out.ok = true;
    out.hybrid = capacities.size() >= 2;
    if (!any_capacity) {
        out.detail = "cpu_capacity files absent; hybrid (P/E) detection unavailable on this kernel/CPU";
    } else {
        out.detail = "distinct cpu_capacity values: " + std::to_string(capacities.size());
    }
    return out;
}

CpuTimesSample cpu_times_sample() {
    CpuTimesSample out;
    TextRead tr = read_file_text("/proc/stat");
    if (!tr.ok) {
        out.error = "/proc/stat unreadable: " + tr.error;
        return out;
    }
    size_t eol = tr.text.find('\n');
    if (eol == std::string::npos) eol = tr.text.size();
    CpuTimeCounters c = parse_cpu_stat_line(tr.text.substr(0, eol));
    if (!c.ok) {
        out.error = "/proc/stat first line unparseable";
        return out;
    }
    out.ok = true;
    out.user = c.user + c.nice;
    out.system = c.system + c.irq + c.softirq;
    out.idle = c.idle + c.iowait;
    return out;
}
void* load_dynamic_library(const std::string& name) {
    return dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL);
}

void* dynamic_symbol(void* lib, const std::string& name) {
    if (!lib) return nullptr;
    return dlsym(lib, name.c_str());
}

void unload_dynamic_library(void* lib) {
    if (lib) dlclose(lib);
}

const char* gpu_runtime_library_name() { return "libamdhip64.so"; }

extern "C" void* platform_load_library(const char* name) {
    // Try the unversioned soname first, then the versioned one. Both attempts
    // are reported by the caller if both fail (no silent fallback).
    (void)name;
    void* lib = dlopen("libamdhip64.so", RTLD_LAZY | RTLD_LOCAL);
    if (lib) return lib;
    return dlopen("libamdhip64.so.6", RTLD_LAZY | RTLD_LOCAL);
}

extern "C" void* platform_symbol(void* lib, const char* name) {
    return dynamic_symbol(lib, name ? name : "");
}

extern "C" void platform_unload_library(void* lib) { unload_dynamic_library(lib); }

MemoryModuleCapture memory_module_capture() {
    MemoryModuleCapture out;
    CommandResult dmidecode = run_command("dmidecode", {"-t", "memory"});
    out.raw_capture_name = "dmidecode_t_memory.txt";
    out.raw_capture_text = dmidecode.output;
    if (dmidecode.ok) {
        out.ok = true;
        out.format = "dmidecode";
        out.source = "command:dmidecode -t memory";
        return out;
    }
    out.error = "dmidecode failed: " + dmidecode.error
                + " (reading SMBIOS memory details usually requires root)";
    return out;
}

CpuModelInfo cpu_model_info() {
    CpuModelInfo out;
    CommandResult lscpu = run_command("lscpu", {});
    out.raw_capture_name = "lscpu.txt";
    out.raw_capture_text = lscpu.output;
    if (lscpu.ok) {
        LscpuInfo li = parse_lscpu(lscpu.output);
        if (li.ok && !li.model_name.empty()) {
            out.ok = true;
            out.model = li.model_name;
            // trim in place
            size_t b = 0, e = out.model.size();
            while (b < e && (out.model[b] == ' ' || out.model[b] == '\t')) ++b;
            while (e > b && (out.model[e-1] == ' ' || out.model[e-1] == '\t')) --e;
            out.model = out.model.substr(b, e - b);
            out.source = "command:lscpu";
            return out;
        }
    }
    TextRead ci = read_file_text("/proc/cpuinfo");
    if (!ci.text.empty()) {
        out.raw_capture_name = "proc_cpuinfo.txt";
        out.raw_capture_text = ci.text;
    }
    if (ci.ok) {
        ProcCpuinfo pci = parse_proc_cpuinfo(ci.text);
        if (pci.ok && !pci.model_name.empty()) {
            out.ok = true;
            out.model = pci.model_name;
            size_t b = 0, e = out.model.size();
            while (b < e && (out.model[b] == ' ' || out.model[b] == '\t')) ++b;
            while (e > b && (out.model[e-1] == ' ' || out.model[e-1] == '\t')) --e;
            out.model = out.model.substr(b, e - b);
            out.source = "file:/proc/cpuinfo";
            return out;
        }
    }
    out.error = "lscpu failed (" + lscpu.error + ") and /proc/cpuinfo unreadable ("
                + ci.error + ")";
    return out;
}

GpuDriverInfo gpu_driver_info() {
    GpuDriverInfo out;
    TextRead tr = read_file_text("/sys/module/amdgpu/version");
    if (tr.ok) {
        std::string v = parse_sysfs_value(tr.text);
        if (!v.empty()) {
            out.ok = true;
            out.driver_version = v;
            out.source = "file:/sys/module/amdgpu/version";
            return out;
        }
    }
    out.error = "unavailable: /sys/module/amdgpu/version unreadable (" + tr.error
                + "); amdgpu may not be loaded or version is not exposed";
    return out;
}

namespace {

std::string read_sysfs_first(const std::string& path) {
    TextRead tr = read_file_text(path);
    if (!tr.ok) return std::string();
    return parse_sysfs_value(tr.text);
}

} // namespace

GpuSysInfo gpu_sys_info() {
    GpuSysInfo out;
    // Find the first DRM card that has a device symlink.
    std::string card;
    for (int i = 0; i < 8; ++i) {
        std::string cand = "/sys/class/drm/card" + std::to_string(i);
        if (path_exists(cand + "/device")) { card = cand; break; }
    }
    if (card.empty()) {
        out.ok = false;
        out.error = "no /sys/class/drm/card*/device found; GPU sysfs info unavailable";
        return out;
    }
    out.ok = true;
    std::string dev = card + "/device";

    // Display status lives on the card's connectors
    // (/sys/class/drm/cardN-<connector>/status); /sys/class/drm/cardN/status
    // does not exist on real Linux (verified against the target, task 0.2).
    // Any connected connector of this card counts as display attached.
    {
        const std::string card_name = card.substr(card.find_last_of('/') + 1);
        DIR* drm = opendir("/sys/class/drm");
        if (drm) {
            struct dirent* ent;
            while ((ent = readdir(drm)) != nullptr) {
                const std::string name = ent->d_name;
                if (name.size() <= card_name.size() + 1) continue;
                if (name.compare(0, card_name.size(), card_name) != 0) continue;
                if (name[card_name.size()] != '-') continue;
                TextRead st =
                    read_file_text("/sys/class/drm/" + name + "/status");
                if (!st.ok) continue;
                out.have_display = true;
                if (parse_sysfs_value(st.text) == "connected")
                    out.display_attached = true;
            }
            closedir(drm);
        }
    }
    std::string cur_speed = read_sysfs_first(dev + "/current_link_speed");
    if (!cur_speed.empty()) { out.have_link_cur_speed = true; out.link_cur_speed = cur_speed; }
    std::string cur_width = read_sysfs_first(dev + "/current_link_width");
    if (!cur_width.empty()) {
        out.have_link_cur_width = true;
        out.link_cur_width = (long)strtol(cur_width.c_str(), nullptr, 10);
    }
    std::string max_speed = read_sysfs_first(dev + "/max_link_speed");
    if (!max_speed.empty()) { out.have_link_max_speed = true; out.link_max_speed = max_speed; }
    std::string max_width = read_sysfs_first(dev + "/max_link_width");
    if (!max_width.empty()) {
        out.have_link_max_width = true;
        out.link_max_width = (long)strtol(max_width.c_str(), nullptr, 10);
    }
    std::string vram_used = read_sysfs_first(dev + "/mem_info_vram_used");
    if (!vram_used.empty()) {
        out.have_vram_used = true;
        out.vram_used_bytes = strtoll(vram_used.c_str(), nullptr, 10);
    }
    std::string busy = read_sysfs_first(dev + "/gpu_busy_percent");
    if (!busy.empty()) {
        out.have_gpu_busy = true;
        out.gpu_busy_percent = (long)strtol(busy.c_str(), nullptr, 10);
    }
    std::string cap = read_sysfs_first(dev + "/power1_cap");
    if (!cap.empty()) {
        // power1_cap is in microwatts.
        out.have_power_cap = true;
        out.power_cap_watts = strtod(cap.c_str(), nullptr) / 1000000.0;
    }
    std::string sclk = read_sysfs_first(dev + "/pp_dpm_sclk");
    if (!sclk.empty()) { out.have_sclk = true; out.sclk = sclk; }
    std::string mclk = read_sysfs_first(dev + "/pp_dpm_mclk");
    if (!mclk.empty()) { out.have_mem_clock = true; out.mem_clock = mclk; }
    std::string dpm = read_sysfs_first(dev + "/power_dpm_state");
    if (dpm.empty()) dpm = read_sysfs_first(dev + "/pp_dpm_power_level");
    if (!dpm.empty()) {
        out.have_power_management = true;
        out.power_management = dpm;
    }
    return out;
}

StorageInfo storage_info(const std::string& path) {
    StorageInfo out;
    // Correlate the tested path with a block device by matching stat()'s
    // device number (major:minor) against the /sys/block/*/dev files. The
    // statvfs f_mntfromname glibc extension no longer exists on this glibc.
    // Falls back to the first NVMe device with an explicit note (never
    // silently assumed).
    std::string block;
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        const std::string want = std::to_string(gnu_dev_major(st.st_dev)) + ":"
                               + std::to_string(gnu_dev_minor(st.st_dev));
        DIR* blk = opendir("/sys/block");
        if (blk) {
            struct dirent* ent;
            while ((ent = readdir(blk)) != nullptr) {
                if (ent->d_name[0] == '.') continue;
                std::string disk = std::string("/sys/block/") + ent->d_name;
                TextRead dv = read_file_text(disk + "/dev");
                if (dv.ok && parse_sysfs_value(dv.text) == want) {
                    block = disk;
                    break;
                }
                // Partitions carry their own dev files under the disk entry.
                DIR* parts = opendir(disk.c_str());
                if (parts) {
                    struct dirent* pe;
                    while ((pe = readdir(parts)) != nullptr) {
                        if (pe->d_name[0] == '.') continue;
                        TextRead pv = read_file_text(
                            disk + "/" + pe->d_name + "/dev");
                        if (pv.ok && parse_sysfs_value(pv.text) == want) {
                            block = disk;
                            break;
                        }
                    }
                    closedir(parts);
                }
                if (!block.empty()) break;
            }
            closedir(blk);
        }
    }
    if (block.empty() || !path_exists(block)) {
        // Fallback: first NVMe device, reported as such.
        for (int i = 0; i < 4; ++i) {
            std::string cand = "/sys/block/nvme" + std::to_string(i) + "n1";
            if (path_exists(cand)) {
                block = cand;
                out.error = "path not mapped to a block device; used the first NVMe "
                            "device instead (correlation unverified)";
                break;
            }
        }
    }
    if (block.empty()) {
        out.error = "no block device found for path and no /sys/block/nvme*n1 present";
        return out;
    }
    TextRead model = read_file_text(block + "/device/model");
    out.raw_capture_name = "sysfs_storage_model.txt";
    out.raw_capture_text = model.text;
    if (model.ok) {
        std::string m = parse_sysfs_value(model.text);
        if (!m.empty()) {
            out.model = m;
            out.ok = true;
            out.source = "file:" + block + "/device/model";
        }
    }
    TextRead ls = read_file_text(block + "/device/current_link_speed");
    if (ls.ok) {
        std::string v = parse_sysfs_value(ls.text);
        if (!v.empty()) { out.have_link_speed = true; out.link_speed = v; }
    }
    TextRead lw = read_file_text(block + "/device/current_link_width");
    if (lw.ok) {
        std::string v = parse_sysfs_value(lw.text);
        if (!v.empty()) { out.have_link_width = true; out.link_width = v; }
    }
    if (!out.ok) {
        out.error = (out.error.empty() ? std::string() : out.error + "; ")
                    + "model not readable at " + block + "/device/model ("
                    + model.error + ")";
    }
    return out;
}

void* aligned_alloc(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = (bytes + kDirectIoAlignment - 1) / kDirectIoAlignment
                     * kDirectIoAlignment;
    return std::aligned_alloc(kDirectIoAlignment, aligned);
}

void aligned_free(void* ptr) {
    std::free(ptr);
}

ProcessList list_processes() {
    ProcessList out;
    long page_size = sysconf(_SC_PAGESIZE);
    bool any = false;
    DIR* proc = opendir("/proc");
    if (!proc) {
        out.error = std::string("opendir(/proc) failed: ") + strerror(errno);
        return out;
    }
    struct dirent* ent;
    while ((ent = readdir(proc)) != nullptr) {
        // Only numeric entries are pids.
        const char* n = ent->d_name;
        bool numeric = *n != '\0';
        for (const char* q = n; *q; ++q)
            if (*q < '0' || *q > '9') { numeric = false; break; }
        if (!numeric) continue;
        std::string base = std::string("/proc/") + n;
        TextRead tr = read_file_text(base + "/stat");
        if (!tr.ok) continue; // process may have exited
        ProcPidStat ps = parse_proc_pid_stat(tr.text);
        if (!ps.ok) continue;
        ProcessSnapshot snap;
        snap.pid = std::strtol(n, nullptr, 10);
        snap.name = ps.comm;
        snap.user_ticks = ps.utime_ticks;
        snap.system_ticks = ps.stime_ticks;
        snap.resident_bytes = (ps.rss_pages >= 0 && page_size > 0)
                                  ? (unsigned long long)ps.rss_pages * (unsigned long long)page_size
                                  : 0;
        out.processes.push_back(std::move(snap));
        any = true;
    }
    closedir(proc);
    out.ok = any;
    if (!any) out.error = "no readable /proc/<pid>/stat entries";
    return out;
}
// ---------- read-only file mapping ----------
MapResult map_file_readonly(const std::string& path, MapAdvice advice) {
    MapResult out;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        out.error = "unavailable: open(" + path + ") failed: " + strerror(errno);
        return out;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        out.error = "unavailable: fstat(" + path + ") failed: " + strerror(errno);
        close(fd);
        return out;
    }
    if (!S_ISREG(st.st_mode)) {
        out.error = "unavailable: " + path + " is not a regular file";
        close(fd);
        return out;
    }
    if (st.st_size <= 0) {
        out.error = "unavailable: " + path + " is empty";
        close(fd);
        return out;
    }
    const std::size_t len = static_cast<std::size_t>(st.st_size);
    void* p = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_errno = errno;
    close(fd); // the mapping keeps the file alive
    if (p == MAP_FAILED) {
        out.error = "unavailable: mmap(" + path + ", " + std::to_string(len) +
                    " bytes) failed: " + strerror(map_errno);
        return out;
    }
    int adv = MADV_NORMAL;
    if (advice == MapAdvice::Sequential) adv = MADV_SEQUENTIAL;
    else if (advice == MapAdvice::Random) adv = MADV_RANDOM;
    if (adv != MADV_NORMAL) (void)madvise(p, len, adv); // a hint only; failure is harmless
    out.ok = true;
    out.file.data = p;
    out.file.size = static_cast<std::uint64_t>(len);
    out.file.handle = p;
    return out;
}

void evict_file_cache(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // clean pages only; a hint
    close(fd);
}

void release_mapped_pages(const MappedFile& f) {
    if (f.handle && f.size) (void)madvise(f.handle, static_cast<std::size_t>(f.size), MADV_DONTNEED);   // read-only private file mapping: the data is re-read from the page cache on access
}

void release_mapped_range(const MappedFile& f, const void* p, std::uint64_t bytes) {
    if (!f.handle || !f.size || !p || !bytes) return;
    const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(f.handle), end_map = base + static_cast<std::uintptr_t>(f.size);
    std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p), b = a + static_cast<std::uintptr_t>(bytes);
    a = (a + page - 1) / page * page;   // whole pages inside the range only: a neighbouring tensor may share the edge pages
    b = b / page * page;
    if (a < base) a = base;
    if (b > end_map) b = end_map;
    if (b > a) (void)madvise(reinterpret_cast<void*>(a), static_cast<std::size_t>(b - a), MADV_DONTNEED);   // read-only private file mapping: re-read from the file on access
}

void evict_file_range(const std::string& path, std::uint64_t offset, std::uint64_t bytes) {
    if (!bytes) return;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void)posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);   // clean, unmapped pages only; a hint
    close(fd);
}

bool advise_mapped_range(const MappedFile& f, const void* p, std::uint64_t bytes, MapAdvice advice, std::string& error) {
    if (!f.handle || !f.size || !p || !bytes) { error = "unavailable: empty range or no mapping"; return false; }
    const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(f.handle), end_map = base + static_cast<std::uintptr_t>(f.size);
    std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p), b = a + static_cast<std::uintptr_t>(bytes);
    if (a < base || b > end_map) { error = "unavailable: the range is not inside the mapping"; return false; }
    a = a / page * page;   // every page that overlaps the range (advice does not change data)
    b = (b + page - 1) / page * page;
    if (b > end_map) b = end_map;
    const int adv = advice == MapAdvice::Random ? MADV_RANDOM : advice == MapAdvice::Sequential ? MADV_SEQUENTIAL : MADV_NORMAL;
    if (madvise(reinterpret_cast<void*>(a), static_cast<std::size_t>(b - a), adv) != 0) { error = std::string("unavailable: madvise failed: ") + strerror(errno); return false; }
    return true;
}

void prefetch_mapped(const MappedFile& f, const void* const* ptrs, int n, std::uint64_t len) {
    if (!f.handle || !f.size || !ptrs || n <= 0 || !len) return;
    const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(f.handle), end_map = base + static_cast<std::uintptr_t>(f.size);
    for (int i = 0; i < n; ++i) {
        std::uintptr_t a = reinterpret_cast<std::uintptr_t>(ptrs[i]);
        std::uintptr_t b = a + static_cast<std::uintptr_t>(len);
        if (a < base || b > end_map) continue;
        a = a / page * page;
        b = (b + page - 1) / page * page;
        if (b > end_map) b = end_map;
        (void)madvise(reinterpret_cast<void*>(a), static_cast<std::size_t>(b - a), MADV_WILLNEED);   // file mapping: starts the read of exactly these pages, returns without waiting
    }
}

bool mapped_resident(const void* p, std::uint64_t len, bool& known) {
    known = false;
    if (!p || !len) return false;
    const std::uintptr_t page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p) / page * page;
    const std::uintptr_t b = (reinterpret_cast<std::uintptr_t>(p) + static_cast<std::uintptr_t>(len) + page - 1) / page * page;
    unsigned char vec[8];
    const std::size_t np = static_cast<std::size_t>((b - a) / page);
    if (np > sizeof(vec)) return false;
    if (mincore(reinterpret_cast<void*>(a), static_cast<std::size_t>(b - a), vec) != 0) return false;
    known = true;
    for (std::size_t i = 0; i < np; ++i) if (!(vec[i] & 1)) return false;
    return true;
}

bool open_random_reader(const std::string& path, RandomReader& r, std::string& error) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { error = "unavailable: open(" + path + ") failed: " + strerror(errno); return false; }
    const int e = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // this descriptor only: no read-ahead
    if (e != 0) { error = std::string("unavailable: posix_fadvise(RANDOM) failed: ") + strerror(e); close(fd); return false; }
    r.handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(fd) + 1);
    return true;
}

void close_random_reader(RandomReader& r) {
    if (r.handle) close(static_cast<int>(reinterpret_cast<std::intptr_t>(r.handle) - 1));
    r.handle = nullptr;
}

bool read_at(const RandomReader& r, std::uint64_t offset, void* buf, std::size_t len, std::string& error) {
    if (!r.handle) { error = "read_at: file not open"; return false; }
    const int fd = static_cast<int>(reinterpret_cast<std::intptr_t>(r.handle) - 1);
    auto* p = static_cast<char*>(buf);
    while (len > 0) {
        const ssize_t n = pread(fd, p, len, static_cast<off_t>(offset));
        if (n < 0) { if (errno == EINTR) continue; error = std::string("pread failed: ") + strerror(errno); return false; }
        if (n == 0) { error = "pread: short read (end of file)"; return false; }
        p += n; offset += static_cast<std::uint64_t>(n); len -= static_cast<std::size_t>(n);
    }
    return true;
}

void prefetch_at(const RandomReader& r, const std::uint64_t* offs, int n, std::uint64_t len) {
    if (!r.handle || !offs || n <= 0 || !len) return;
    const int fd = static_cast<int>(reinterpret_cast<std::intptr_t>(r.handle) - 1);
    const std::uint64_t page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    for (int i = 0; i < n; ++i) {
        const std::uint64_t a = offs[i] / page * page, b = (offs[i] + len + page - 1) / page * page;
        (void)posix_fadvise(fd, static_cast<off_t>(a), static_cast<off_t>(b - a), POSIX_FADV_WILLNEED);   // starts the read of exactly these pages
    }
}

FaultCounts process_faults() {
    FaultCounts out;
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) { out.error = std::string("unavailable: getrusage failed: ") + strerror(errno); return out; }
    out.ok = true;
    out.minor = static_cast<unsigned long long>(ru.ru_minflt);
    out.major = static_cast<unsigned long long>(ru.ru_majflt);
    return out;
}

FaultCounts thread_faults() {
    FaultCounts out;
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) != 0) { out.error = std::string("unavailable: getrusage(RUSAGE_THREAD) failed: ") + strerror(errno); return out; }
    out.ok = true;
    out.minor = static_cast<unsigned long long>(ru.ru_minflt);
    out.major = static_cast<unsigned long long>(ru.ru_majflt);
    return out;
}

CpuTime cpu_time() {
    CpuTime out;
    struct timespec a, b;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &a) != 0 || clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b) != 0) {
        out.error = std::string("unavailable: clock_gettime failed: ") + strerror(errno);
        return out;
    }
    out.ok = true;
    out.process_ns = static_cast<unsigned long long>(a.tv_sec) * 1000000000ull + static_cast<unsigned long long>(a.tv_nsec);
    out.thread_ns = static_cast<unsigned long long>(b.tv_sec) * 1000000000ull + static_cast<unsigned long long>(b.tv_nsec);
    return out;
}

void unmap_file(MappedFile& f) {
    if (f.handle && f.size) munmap(f.handle, static_cast<std::size_t>(f.size));
    f = MappedFile{};
}

LockResult lock_memory(void* ptr, std::size_t bytes) {
    LockResult out;
    if (!ptr || bytes == 0) {
        out.error = "null pointer or zero size";
        return out;
    }
    if (mlock(ptr, bytes) == 0) {
        out.ok = true;
        return out;
    }
    out.error = std::string("mlock failed: ") + strerror(errno);
    return out;
}

void unlock_memory(void* ptr, std::size_t bytes) {
    if (ptr && bytes) munlock(ptr, bytes);
}

MemlockLimit memlock_limit() {
    MemlockLimit out;
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        out.ok = false;
        out.note = std::string("getrlimit(RLIMIT_MEMLOCK) failed: ") + strerror(errno);
        out.bytes = -1;
        return out;
    }
    out.ok = true;
    if (rl.rlim_cur == RLIM_INFINITY) {
        out.note = "unlimited";
        out.bytes = -1;
    } else {
        out.note = "soft limit";
        out.bytes = (long long)rl.rlim_cur;
    }
    return out;
}

bool direct_open_write(const std::string& path, DirectIoFile& f, std::string& error) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
        error = std::string("open(O_DIRECT, write) failed: ") + strerror(errno);
        return false;
    }
    f.handle = (void*)(intptr_t)fd;
    f.pos = 0;
    error.clear();
    return true;
}

bool direct_open_read(const std::string& path, DirectIoFile& f, std::string& error) {
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        error = std::string("open(O_DIRECT, read) failed: ") + strerror(errno);
        return false;
    }
    f.handle = (void*)(intptr_t)fd;
    f.pos = 0;
    error.clear();
    return true;
}

bool direct_seek(DirectIoFile& f, unsigned long long offset, std::string& error) {
    int fd = (int)(intptr_t)f.handle;
    if (lseek(fd, (off_t)offset, SEEK_SET) < 0) {
        error = std::string("lseek failed: ") + strerror(errno);
        return false;
    }
    f.pos = offset;
    error.clear();
    return true;
}

bool direct_read(DirectIoFile& f, void* buf, std::size_t bytes,
                 std::size_t& read_bytes, std::string& error) {
    read_bytes = 0;
    int fd = (int)(intptr_t)f.handle;
    // O_DIRECT reads must not straddle EOF partially; read() may return less
    // than requested only at EOF. Retry on EINTR.
    ssize_t n;
    do {
        n = read(fd, buf, bytes);
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
        error = std::string("read failed: ") + strerror(errno);
        return false;
    }
    read_bytes = (std::size_t)n;
    f.pos += (unsigned long long)n;
    error.clear();
    return true;
}

bool direct_write(DirectIoFile& f, const void* buf, std::size_t bytes,
                  std::string& error) {
    int fd = (int)(intptr_t)f.handle;
    std::size_t done = 0;
    while (done < bytes) {
        ssize_t n = write(fd, (const char*)buf + done, bytes - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("write failed: ") + strerror(errno);
            return false;
        }
        done += (std::size_t)n;
    }
    f.pos += bytes;
    error.clear();
    return true;
}

bool direct_flush(DirectIoFile& f, std::string& error) {
    int fd = (int)(intptr_t)f.handle;
    if (fsync(fd) != 0) {
        error = std::string("fsync failed: ") + strerror(errno);
        return false;
    }
    error.clear();
    return true;
}

void direct_close(DirectIoFile& f) {
    if (f.handle) close((int)(intptr_t)f.handle);
    f.handle = nullptr;
    f.pos = 0;
}

std::string compiler_version_string() {
#if defined(__clang__)
    return "clang " + std::string(__clang_version__);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__)
           + "." + std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "unknown compiler";
#endif
}

OsInfo os_info() {
    OsInfo out;
    struct utsname un;
    if (uname(&un) != 0) {
        out.error = std::string("uname failed: ") + strerror(errno);
        return out;
    }
    out.ok = true;
    out.name = un.sysname; // "Linux"
    out.version = un.release;
    out.pretty = std::string(un.sysname) + " " + un.release + " (" + un.machine + ")";
    return out;
}

} // namespace maavo::platform
