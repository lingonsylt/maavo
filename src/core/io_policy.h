#pragma once
// Decision logic for the NVMe I/O test (task 0.2c). Pure and unit-tested:
// which filesystems may host the scratch file, /proc/self/mountinfo parsing,
// mapping a mount to its backing disk and PCI device, and the plausibility
// check of the measured numbers.
#include <cstdint>
#include <string>
#include <vector>

#include "core/gpu_info.h"
#include "core/sysfs.h"

namespace maavo {

// ---------- filesystem policy ----------
struct FsDecision {
    bool allowed = false;
    std::string fs_name;       // best name we have ("btrfs", "tmpfs", "unknown (0x...)")
    std::string reason;        // why refused (or "disk-backed local filesystem")
};
// f_type is the statfs(2) magic. mountinfo_fstype is the name from
// /proc/self/mountinfo ("" if unknown); a RAM-backed name there refuses too.
// Unknown magic numbers are refused: we cannot confirm they are disk-backed.
FsDecision decide_scratch_fs(unsigned long long f_type, const std::string& mountinfo_fstype);

// ---------- /proc/self/mountinfo ----------
struct MountEntry {
    int id = -1;
    int parent = -1;
    std::string major_minor;
    std::string root;
    std::string mount_point;
    std::string options;
    std::string fstype;
    std::string source;
    std::string super_options;
};
// Lines starting with '#' (fixture headers) are skipped; octal escapes such as
// \040 in paths are decoded.
std::vector<MountEntry> parse_mountinfo(const std::string& text);
// Longest mount point that is a path-prefix of `path`; later entries win
// ties (mounts stack). nullptr when nothing matches.
const MountEntry* find_mount_for_path(const std::vector<MountEntry>& entries,
                                      const std::string& path);

// ---------- backing device ----------
struct StorageDevice {
    bool ok = false;
    std::string error;
    std::string source;        // e.g. /dev/nvme0n1p7
    std::string block_name;    // nvme0n1p7
    std::string disk_name;     // nvme0n1
    std::string model;
    std::string pci_path;      // resolved sysfs path used for the PCI chain
    std::vector<PciHop> chain; // root port ... NVMe endpoint
};
// entry.source must be a /dev/<name> block device known to /sys/class/block.
StorageDevice resolve_storage_device(const SysFs& fs, const MountEntry& entry);
// Without a scratch path: the first /sys/class/nvme/nvme* controller.
StorageDevice resolve_first_nvme(const SysFs& fs);

// ---------- plausibility ----------
constexpr double kSuspectRandomReadP50Us = 20.0;
struct NvmePlausibility {
    bool suspect = false;
    std::vector<std::string> reasons;   // "suspect: ..." sentences
    std::vector<std::string> notes;     // what could not be assessed
    std::string summary() const;        // "suspect: a; b" / "plausible ..." text
};
// seq_bytes_per_second / p50 latency may be absent (have_* false). The link
// is the device's own current link (falls back to the caller passing max).
NvmePlausibility assess_nvme_plausibility(bool have_seq, double seq_bytes_per_second,
                                          bool have_p50, double random_4k_p50_us,
                                          double link_gts, long link_width);

} // namespace maavo
