#pragma once
// Platform interface (plan D11): one header, two implementations
// (src/platform/windows, src/platform/linux), selected at build time by
// CMake. Shared code never contains OS ifdefs. Everything the doctor needs
// from the OS is behind this interface; anything unobtainable is reported as
// "unavailable: <reason>" by the implementation, never guessed.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/contention.h" // ProcessSnapshot

namespace maavo::platform {

// ---------- time ----------
// Monotonic nanoseconds (high-resolution timer).
std::uint64_t now_ns();
// Wall-clock seconds since the Unix epoch (UTC).
long long now_epoch_seconds();
void sleep_ms(int ms);

// ---------- files and commands ----------
struct TextRead {
    bool ok = false;
    std::string text;
    std::string error; // reason when !ok
};
TextRead read_file_text(const std::string& path);

struct CommandResult {
    bool ok = false;          // command ran and exited 0
    int exit_code = -1;
    std::string output;       // stdout (and stderr merged on Linux)
    std::string error;        // spawn/read failure reason
};
CommandResult run_command(const std::string& exe,
                          const std::vector<std::string>& args);

bool path_exists(const std::string& path);
bool make_directories(const std::string& path); // recursive
bool delete_file(const std::string& path, std::string& error);
long long file_size(const std::string& path); // -1 on error
std::string temp_dir();                        // OS temp directory, trailing slash removed
std::string exe_dir();                           // directory of the running executable (" if unobtainable)
void default_env(const char* name, const char* value);   // for this process, unless the variable is set already. Not while other threads read the environment

// ---------- memory and disk ----------
struct MemoryStatus {
    bool ok = false;
    std::string error;
    unsigned long long total_bytes = 0;
    unsigned long long available_bytes = 0;
};
MemoryStatus memory_status();

// M7.11: host memory of this process. rss_anon / rss_file / rss_shmem are the resident bytes by kind (Linux: RssAnon, RssFile and RssShmem of /proc/self/status; the pinned host memory of the
// GPU runtime shows up as shmem), swap_bytes what the OS has swapped out of it. ok = false with `error` set when the platform cannot tell.
struct ProcessMemory {
    bool ok = false;
    std::string error;
    unsigned long long rss_anon = 0, rss_file = 0, rss_shmem = 0, swap_bytes = 0;
};
ProcessMemory process_memory();

struct DiskFree {
    bool ok = false;
    std::string error;
    unsigned long long bytes = 0;
};
DiskFree disk_free_bytes(const std::string& path);

// Physical memory module details (type/speed/population). Windows uses the
// CIM fallback; Linux uses dmidecode (may require root - failure is reported).
struct MemoryModuleCapture {
    bool ok = false;
    std::string error;
    std::string source;
    std::string format;            // "cim_lines" or "dmidecode"
    std::string raw_capture_name;  // for the doctor raw sink
    std::string raw_capture_text;
};
MemoryModuleCapture memory_module_capture();

// ---------- CPU ----------
struct CpuidResult {
    bool ok = false;
    std::string error;
    std::uint32_t leaf1_ecx = 0;
    std::uint32_t leaf7_0_ebx = 0;
    std::uint32_t leaf7_1_eax = 0;
};
CpuidResult cpuid_info();

struct CoreTopology {
    bool ok = false;
    std::string error;
    int logical_cpus = 0;
    int physical_cores = 0;
    bool hybrid = false;      // true when P/E (or similar) asymmetry detected
    std::string detail;       // human-readable topology notes / raw codes
};
CoreTopology core_topology();

// Whole-system CPU time sample for busy-percent computation. Units are
// OS-native counters; the ratio between two samples is what matters.
struct CpuTimesSample {
    bool ok = false;
    std::string error;
    unsigned long long user = 0;
    unsigned long long system = 0;
    unsigned long long idle = 0;
};
CpuTimesSample cpu_times_sample();

// ---------- dynamic libraries (used to load HIP at run time) ----------
void* load_dynamic_library(const std::string& name);
void* dynamic_symbol(void* lib, const std::string& name);
void unload_dynamic_library(void* lib);
// Name of the HIP runtime library on this OS ("libamdhip64.so" / "amdhip64.dll").
const char* gpu_runtime_library_name();

// C-ABI shims injected into the core HIP loader (keeps core OS-free).
extern "C" {
void* platform_load_library(const char* name);
void* platform_symbol(void* lib, const char* name);
void platform_unload_library(void* lib);
}

// ---------- GPU ----------
struct GpuDriverInfo {
    bool ok = false;
    std::string error;
    std::string driver_version;
    std::string source; // which probe produced it (registry, CIM, sysfs, ...)
};

// CPU marketing name, with the raw capture attached so doctor can save it.
struct CpuModelInfo {
    bool ok = false;
    std::string error;
    std::string model;
    std::string source;             // e.g. "command:lscpu"
    std::string raw_capture_name;   // file name for the raw sink ("" if none)
    std::string raw_capture_text;
};
CpuModelInfo cpu_model_info();
GpuDriverInfo gpu_driver_info();

// Sysfs/driver-exposed GPU facts. Every member is optional: have_* false
// means the OS does not expose it (caller reports "unavailable: <reason>").
struct GpuSysInfo {
    bool ok = false;
    std::string error;
    bool have_display = false;
    bool display_attached = false; // drives a monitor
    bool have_link_cur_speed = false;
    std::string link_cur_speed;    // e.g. "16.0 GT/s"
    bool have_link_cur_width = false;
    long link_cur_width = -1;
    bool have_link_max_speed = false;
    std::string link_max_speed;
    bool have_link_max_width = false;
    long link_max_width = -1;
    bool have_vram_used = false;
    long long vram_used_bytes = -1;
    bool have_gpu_busy = false;
    long gpu_busy_percent = -1;
    bool have_power_cap = false;
    double power_cap_watts = -1.0;
    bool have_sclk = false;
    std::string sclk;              // current core clock lines, raw text
    bool have_mem_clock = false;
    std::string mem_clock;         // memory clock lines, raw text
    bool have_power_management = false;
    std::string power_management;  // e.g. power_dpm_state / pp_dpm_power_level
};

// Storage device identity for the path doctor tests (NVMe model, PCIe link).
struct StorageInfo {
    bool ok = false;
    std::string error;
    std::string model;
    std::string source;
    bool have_link_speed = false;
    std::string link_speed;
    bool have_link_width = false;
    std::string link_width;
    std::string raw_capture_name;
    std::string raw_capture_text;
};
StorageInfo storage_info(const std::string& path);

// Aligned allocation for direct I/O buffers (offsets and sizes respect
// kDirectIoAlignment). Returns nullptr on failure.
void* aligned_alloc(std::size_t bytes);
void aligned_free(void* ptr);
GpuSysInfo gpu_sys_info();

// ---------- processes ----------
struct ProcessList {
    bool ok = false;
    std::string error;
    std::vector<ProcessSnapshot> processes;
};
ProcessList list_processes();

// ---------- memory locking ----------
struct LockResult {
    bool ok = false;
    std::string error;
};
LockResult lock_memory(void* ptr, std::size_t bytes);
void unlock_memory(void* ptr, std::size_t bytes);

struct MemlockLimit {
    bool ok = false;
    std::string note;              // e.g. "not applicable on Windows"
    long long bytes = -1;          // -1 means unlimited when ok
};
MemlockLimit memlock_limit();

// ---------- read-only file mapping (GGUF / pack readers) ----------
// Maps a whole file read-only. The mapping stays valid until unmap_file().
// Large files are mapped, never read into memory; pages are faulted in on
// access. Failure is reported as "unavailable: <reason>" in `error`.
enum class MapAdvice { Normal, Sequential, Random };
struct MappedFile {
    const void* data = nullptr;   // nullptr when !ok
    std::uint64_t size = 0;
    void* handle = nullptr;       // opaque, owned by the platform layer
};
struct MapResult {
    bool ok = false;
    std::string error;
    MappedFile file;
};
MapResult map_file_readonly(const std::string& path, MapAdvice advice = MapAdvice::Normal);
void unmap_file(MappedFile& f);
// M7.5: drops this process's page-table entries of the mapping (the file's data stays in the OS page cache and is read back on the next access). A mapping whose pages were all touched
// (a reference run, a copy of the whole model) makes the kernel's reclaim slow when a big allocation follows: measured 37 s instead of 12 s for the 17 GB pinned expert store. A hint;
// a no-op where the platform has no such call.
void release_mapped_pages(const MappedFile& f);
// M7.5: asks the OS to drop the file's clean pages from its page cache (pages that are still mapped by a process stay: call release_mapped_pages first). Pinning 17 GB for the GPU takes 28 s
// instead of 9 to 15 s while another 17 GB of clean page cache fills the memory; the pinned copy of the experts makes the cache copy useless anyway.
// A hint; a no-op where the platform has no such call.
void evict_file_cache(const std::string& path);
// M7.11: the same two hints for a byte range. release_mapped_range drops the page-table entries of the whole pages inside [p, p + bytes) of a mapping made by map_file_readonly;
// evict_file_range asks the OS to drop the clean cached pages of the file range [offset, offset + bytes) (pages that are still mapped stay: release first). Used while the expert store is
// copied out of the model file (a layer's source pages are useless once copied) and after open (dense tensors are on the GPU), so the page cache of the source never grows to the model size.
// Hints; no-ops where the platform has no such call.
void release_mapped_range(const MappedFile& f, const void* p, std::uint64_t bytes);
void evict_file_range(const std::string& path, std::uint64_t offset, std::uint64_t bytes);

// M9.3: advice for a byte range of a mapping made by map_file_readonly (whole pages that overlap [p, p + bytes)). Random: a page fault reads only the page it needs (no
// read-around), used for the 11.5 GB engram table whose rows are hashed n-grams spread over the whole file. Returns false with `error` ("unavailable: <reason>") when the
// platform cannot apply it.
bool advise_mapped_range(const MappedFile& f, const void* p, std::uint64_t bytes, MapAdvice advice, std::string& error);
// M9.3: asks the OS to start reading the pages that hold [ptrs[i], ptrs[i] + len) of a mapping in the background, without waiting (a hint: nothing is read on a platform without
// such a call). Lets a later access to several cold pages wait for one read time instead of one per page.
void prefetch_mapped(const MappedFile& f, const void* const* ptrs, int n, std::uint64_t len);
// M9.3: true when every page that holds [p, p + len) of a mapping is in memory (the OS page cache); false when one is not or the platform cannot tell (`known` = false then).
bool mapped_resident(const void* p, std::uint64_t len, bool& known);

// ---------- direct (unbuffered) I/O ----------
// Files opened through this interface bypass the page cache; buffers and
// offsets must respect kDirectIoAlignment.
constexpr std::size_t kDirectIoAlignment = 4096;

struct DirectIoFile {
    void* handle = nullptr;
    unsigned long long pos = 0; // current read/write offset
};

bool direct_open_write(const std::string& path, DirectIoFile& f, std::string& error);
bool direct_open_read(const std::string& path, DirectIoFile& f, std::string& error);
bool direct_seek(DirectIoFile& f, unsigned long long offset, std::string& error);
bool direct_read(DirectIoFile& f, void* buf, std::size_t bytes,
                 std::size_t& read_bytes, std::string& error);
bool direct_write(DirectIoFile& f, const void* buf, std::size_t bytes,
                  std::string& error);
bool direct_flush(DirectIoFile& f, std::string& error);
void direct_close(DirectIoFile& f);

// ---------- positional reads with the OS read-ahead off (M9.3) ----------
// A file opened for small random reads: read_at() reads through the OS page cache (pages stay cached and age like any other read) but never reads
// around or ahead of what was asked (Linux: pread on a descriptor with POSIX_FADV_RANDOM). prefetch_at() starts the reads of the pages that hold
// [offs[i], offs[i] + len) without waiting (a hint). Used for the engram table, whose 72-byte rows are spread over 11.5 GB.
struct RandomReader {
    void* handle = nullptr;   // opaque; nullptr when closed
};
bool open_random_reader(const std::string& path, RandomReader& r, std::string& error);   // error: "unavailable: <reason>"
void close_random_reader(RandomReader& r);
bool read_at(const RandomReader& r, std::uint64_t offset, void* buf, std::size_t len, std::string& error);
void prefetch_at(const RandomReader& r, const std::uint64_t* offs, int n, std::uint64_t len);

// ---------- page faults (M9.3) ----------
// Page faults since the start of the process (whole process) or of the calling thread. major: the page had to be read from storage (or swap); minor: it was already in memory.
// ok = false with `error` = "unavailable: <reason>" where the platform cannot count them.
struct FaultCounts {
    bool ok = false;
    std::string error;
    unsigned long long minor = 0, major = 0;
};
FaultCounts process_faults();
FaultCounts thread_faults();

// ---------- GPU runtime host threads (M9.3) ----------
// The CPU time of this process and of the calling thread, in nanoseconds (user + system). ok = false where unavailable.
struct CpuTime {
    bool ok = false;
    std::string error;
    unsigned long long process_ns = 0, thread_ns = 0;
};
CpuTime cpu_time();

// ---------- misc ----------
// Compiler identity of the translation unit that provides this (for doctor's
// "compiler versions" field).
std::string compiler_version_string();

struct OsInfo {
    bool ok = false;
    std::string error;
    std::string name;     // "Windows" / "Linux"
    std::string version;  // build number / kernel release
    std::string pretty;   // e.g. "Windows 11 (build 22631)" / "Linux 6.x"
};
OsInfo os_info();

} // namespace maavo::platform