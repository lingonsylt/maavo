#include "core/io_policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace maavo {

namespace {

struct FsMagic { unsigned long long magic; const char* name; bool ram_backed; const char* refuse; };

const FsMagic kFsTable[] = {
    // RAM-backed: the I/O test would measure memory, not flash.
    {0x01021994ull, "tmpfs", true, "tmpfs is RAM-backed"},
    {0x858458f6ull, "ramfs", true, "ramfs is RAM-backed"},
    {0x958458f6ull, "hugetlbfs", true, "hugetlbfs is RAM-backed"},
    {0x794c7630ull, "overlayfs", false, "overlayfs: the backing store cannot be verified; use a plain disk filesystem"},
    {0x00009fa0ull, "procfs", true, "procfs is not a disk"},
    {0x62656572ull, "sysfs", true, "sysfs is not a disk"},
    {0x1cd1ull,     "devpts", true, "devpts is not a disk"},
    {0x27e0ebull,   "cgroup", true, "cgroup is not a disk"},
    {0x63677270ull, "cgroup2", true, "cgroup2 is not a disk"},
    {0xde5e81e4ull, "efivarfs", true, "efivarfs is not a disk"},
    // Network and user-space filesystems: not a local flash device.
    {0x6969ull,     "nfs", false, "network filesystem, not a local flash device"},
    {0x517bull,     "smb", false, "network filesystem, not a local flash device"},
    {0xff534d42ull, "cifs", false, "network filesystem, not a local flash device"},
    {0xfe534d42ull, "smb2", false, "network filesystem, not a local flash device"},
    {0x01021997ull, "9p", false, "9p (virtual or network), not a local flash device"},
    {0x65735546ull, "fuse", false, "FUSE filesystem, not verifiably a local flash device"},
    // Disk-backed local filesystems.
    {0xef53ull,     "ext2/3/4", false, nullptr},
    {0x9123683eull, "btrfs", false, nullptr},
    {0x58465342ull, "xfs", false, nullptr},
    {0xf2f52010ull, "f2fs", false, nullptr},
    {0x2fc12fc1ull, "zfs", false, nullptr},
    {0x5346544eull, "ntfs", false, nullptr},
    {0x7366746eull, "ntfs3", false, nullptr},
    {0x2011bab0ull, "exfat", false, nullptr},
    {0x4d44ull,     "vfat", false, nullptr},
    {0xca451a4eull, "bcachefs", false, nullptr},
    {0x3153464aull, "jfs", false, nullptr},
    {0x52654973ull, "reiserfs", false, nullptr},
};

bool ram_name(const std::string& n) {
    return n == "tmpfs" || n == "ramfs" || n == "devtmpfs" || n == "hugetlbfs"
           || n == "rootfs" || n == "proc" || n == "sysfs";
}

std::string hex(unsigned long long v) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%llx", v);
    return b;
}

std::string unescape_mount(const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size() + 0 && s[i + 1] >= '0' && s[i + 1] <= '3'
            && s[i + 2] >= '0' && s[i + 2] <= '7' && s[i + 3] >= '0' && s[i + 3] <= '7') {
            out.push_back((char)(((s[i + 1] - '0') << 6) | ((s[i + 2] - '0') << 3)
                                | (s[i + 3] - '0')));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::vector<std::string> words(const std::string& line) {
    std::vector<std::string> w;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        std::size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    return w;
}

} // namespace

FsDecision decide_scratch_fs(unsigned long long f_type, const std::string& mountinfo_fstype) {
    FsDecision d;
    const FsMagic* hit = nullptr;
    for (const FsMagic& m : kFsTable)
        if (m.magic == f_type) { hit = &m; break; }
    if (hit) d.fs_name = hit->name;
    else d.fs_name = "unknown (" + hex(f_type) + ")";
    if (!mountinfo_fstype.empty() && (!hit || mountinfo_fstype != hit->name))
        d.fs_name += " [mountinfo: " + mountinfo_fstype + "]";

    if (hit && hit->refuse) {
        d.reason = std::string("refused: ") + hit->refuse + " (statfs f_type " + hex(f_type)
                   + "). Pass --scratch-dir on a disk-backed filesystem on the NVMe drive.";
        return d;
    }
    if (ram_name(mountinfo_fstype)) {
        d.reason = "refused: mountinfo reports '" + mountinfo_fstype
                   + "', a RAM-backed filesystem. Pass --scratch-dir on the NVMe drive.";
        return d;
    }
    if (!hit) {
        d.reason = "refused: unrecognised filesystem type " + hex(f_type)
                   + "; cannot confirm it is disk-backed. Use a known local disk filesystem.";
        return d;
    }
    d.allowed = true;
    d.reason = "disk-backed local filesystem";
    return d;
}

std::vector<MountEntry> parse_mountinfo(const std::string& text) {
    std::vector<MountEntry> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        const std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> w = words(line);
        // id parent maj:min root mount options [optional...] - fstype source super
        std::size_t dash = 0;
        for (std::size_t i = 6; i < w.size(); ++i)
            if (w[i] == "-") { dash = i; break; }
        if (dash == 0 || w.size() < dash + 3) continue;
        MountEntry e;
        e.id = std::atoi(w[0].c_str());
        e.parent = std::atoi(w[1].c_str());
        e.major_minor = w[2];
        e.root = unescape_mount(w[3]);
        e.mount_point = unescape_mount(w[4]);
        e.options = w[5];
        e.fstype = w[dash + 1];
        e.source = unescape_mount(w[dash + 2]);
        if (w.size() > dash + 3) e.super_options = w[dash + 3];
        out.push_back(e);
    }
    return out;
}

const MountEntry* find_mount_for_path(const std::vector<MountEntry>& entries,
                                      const std::string& path) {
    const MountEntry* best = nullptr;
    std::size_t best_len = 0;
    for (const MountEntry& e : entries) {
        const std::string& mp = e.mount_point;
        bool covers;
        if (mp == "/") covers = !path.empty() && path[0] == '/';
        else covers = path == mp
                      || (path.size() > mp.size() && path.compare(0, mp.size(), mp) == 0
                          && path[mp.size()] == '/');
        if (!covers) continue;
        if (!best || mp.size() >= best_len) {
            best = &e;
            best_len = mp.size();
        }
    }
    return best;
}

namespace {

bool fill_device_from_block_path(const SysFs& fs, const std::string& block_real,
                                 StorageDevice& d) {
    d.pci_path = block_real;
    // Is this a partition? Then the disk is the parent directory.
    std::string disk_dir = block_real;
    std::string tmp;
    if (sysfs_read_value(fs, block_real + "/partition", tmp)) {
        const std::size_t s = block_real.find_last_of('/');
        if (s == std::string::npos) { d.error = "odd block path " + block_real; return false; }
        disk_dir = block_real.substr(0, s);
    }
    const std::size_t s2 = disk_dir.find_last_of('/');
    d.disk_name = s2 == std::string::npos ? disk_dir : disk_dir.substr(s2 + 1);
    std::string model;
    if (sysfs_read_value(fs, disk_dir + "/device/model", model)) d.model = model;
    d.chain = read_pci_chain(fs, block_real);
    if (d.chain.empty()) {
        d.error = "no PCI device in the sysfs path " + block_real
                  + " (not a PCIe-attached disk?)";
        return false;
    }
    d.ok = true;
    return true;
}

} // namespace

StorageDevice resolve_storage_device(const SysFs& fs, const MountEntry& entry) {
    StorageDevice d;
    d.source = entry.source;
    if (entry.source.compare(0, 5, "/dev/") != 0) {
        d.error = "mount source '" + entry.source + "' is not a /dev block device";
        return d;
    }
    d.block_name = entry.source.substr(5);
    std::string real, err;
    if (!fs.real_path("/sys/class/block/" + d.block_name, real, err)) {
        d.error = "/sys/class/block/" + d.block_name + " not resolvable: " + err
                  + " (device-mapper/LVM/LUKS stacks are not followed)";
        return d;
    }
    fill_device_from_block_path(fs, real, d);
    return d;
}

StorageDevice resolve_first_nvme(const SysFs& fs) {
    StorageDevice d;
    std::vector<std::string> names;
    std::string err;
    if (!fs.list("/sys/class/nvme", names, err) || names.empty()) {
        d.error = "no NVMe controller under /sys/class/nvme" + (err.empty() ? std::string() : ": " + err);
        return d;
    }
    const std::string ctrl = "/sys/class/nvme/" + names.front();
    std::string real;
    if (!fs.real_path(ctrl + "/device", real, err)) {
        d.error = ctrl + "/device not resolvable: " + err;
        return d;
    }
    d.block_name = names.front();
    d.disk_name = names.front();
    d.pci_path = real;
    std::string model;
    if (sysfs_read_value(fs, ctrl + "/model", model)) d.model = model;
    d.chain = read_pci_chain(fs, real);
    if (d.chain.empty()) {
        d.error = "no PCI device in " + real;
        return d;
    }
    d.ok = true;
    return d;
}

std::string NvmePlausibility::summary() const {
    std::string s;
    if (suspect) {
        for (std::size_t i = 0; i < reasons.size(); ++i) {
            if (i) s += "; ";
            s += reasons[i];
        }
    } else {
        s = "plausible: no suspect indicator tripped";
    }
    for (const std::string& n : notes) s += " [" + n + "]";
    return s;
}

NvmePlausibility assess_nvme_plausibility(bool have_seq, double seq_bps, bool have_p50,
                                          double p50_us, double link_gts, long link_width) {
    NvmePlausibility r;
    char buf[320];
    if (have_seq) {
        const double limit = pcie_link_bytes_per_second(link_gts, link_width);
        if (std::isnan(limit)) {
            r.notes.push_back("PCIe link speed/width unknown, so sequential throughput was not "
                              "checked against the link limit");
        } else if (seq_bps > limit) {
            std::snprintf(buf, sizeof(buf),
                "suspect: sequential throughput %.2f GB/s exceeds the PCIe link limit of %.2f GB/s "
                "(%.1f GT/s x%ld)", seq_bps / 1e9, limit / 1e9, link_gts, link_width);
            r.reasons.push_back(buf);
        }
    } else {
        r.notes.push_back("no sequential result to assess");
    }
    if (have_p50) {
        if (p50_us < kSuspectRandomReadP50Us) {
            std::snprintf(buf, sizeof(buf),
                "suspect: 4 KiB random-read p50 latency %.1f us is below %.0f us "
                "(suggests a cache, not the flash)", p50_us, kSuspectRandomReadP50Us);
            r.reasons.push_back(buf);
        }
    } else {
        r.notes.push_back("no 4 KiB random-read result to assess");
    }
    r.suspect = !r.reasons.empty();
    return r;
}

} // namespace maavo
