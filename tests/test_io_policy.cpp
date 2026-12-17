// Unit tests for the I/O test policy (task 0.2c bug 3 and item 10):
// filesystem refusal, mountinfo parsing on the real capture, backing-device
// resolution, and the NVMe plausibility check.
#include <chrono>
#include <cmath>
#include <filesystem>
#include <string>

#include "core/gpu_info.h"
#include "core/io_policy.h"
#include "fake_sysfs.h"
#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;
using maavo_tests::FakeFs;

namespace {
std::string fx(const char* name) {
    platform::TextRead r =
        platform::read_file_text(std::string(MAAVO_FIXTURES_DIR) + "/linux_real/" + name);
    if (!r.ok) throw mft::CheckFailure(std::string("fixture unreadable: ") + name);
    return r.text;
}
} // namespace

MAAVO_TEST(io_fs_policy_refuses_ram_backed) {
    FsDecision tmpfs = decide_scratch_fs(0x01021994ull, "tmpfs");
    CHECK(!tmpfs.allowed);
    CHECK(tmpfs.reason.find("RAM-backed") != std::string::npos);
    CHECK_EQ(tmpfs.fs_name, std::string("tmpfs"));
    CHECK(!decide_scratch_fs(0x858458f6ull, "ramfs").allowed);
    CHECK(!decide_scratch_fs(0x958458f6ull, "hugetlbfs").allowed);
    // mountinfo naming a RAM filesystem refuses even if f_type is a disk one.
    CHECK(!decide_scratch_fs(0x9123683eull, "tmpfs").allowed);
    // network / user-space filesystems are not a local flash device either
    CHECK(!decide_scratch_fs(0x6969ull, "nfs").allowed);
    CHECK(!decide_scratch_fs(0x65735546ull, "fuse.portal").allowed);
}

MAAVO_TEST(io_fs_policy_allows_disk_filesystems) {
    FsDecision b = decide_scratch_fs(0x9123683eull, "btrfs");
    CHECK(b.allowed);
    CHECK_EQ(b.fs_name, std::string("btrfs"));
    CHECK(decide_scratch_fs(0xef53ull, "ext4").allowed);
    CHECK(decide_scratch_fs(0x58465342ull, "xfs").allowed);
    CHECK(decide_scratch_fs(0xf2f52010ull, "f2fs").allowed);
    // Unknown magic: refused (cannot confirm it is disk-backed), with the hex.
    FsDecision u = decide_scratch_fs(0x12345678ull, "");
    CHECK(!u.allowed);
    CHECK(u.reason.find("0x12345678") != std::string::npos);
}

MAAVO_TEST(io_mountinfo_real_capture) {
    const std::vector<MountEntry> m = parse_mountinfo(fx("proc_mountinfo.txt"));
    CHECK(m.size() > 40);
    // The project directory: btrfs on /dev/nvme0n1p7 with zstd compression.
    const MountEntry* e = find_mount_for_path(m, "/home/example/src/maavo/scratch");
    CHECK(e != nullptr);
    CHECK_EQ(e->fstype, std::string("btrfs"));
    CHECK_EQ(e->source, std::string("/dev/nvme0n1p7"));
    CHECK(e->super_options.find("compress=zstd:1") != std::string::npos);
    CHECK_EQ(e->mount_point, std::string("/home/example/src/maavo"));
    // A directory elsewhere in home resolves to the /home mount.
    const MountEntry* h = find_mount_for_path(m, "/home/example/nvme_scratch");
    CHECK(h != nullptr);
    CHECK_EQ(h->mount_point, std::string("/home"));
    CHECK_EQ(h->fstype, std::string("btrfs"));
    // /tmp is stacked tmpfs: the later entry wins, and it is tmpfs.
    const MountEntry* t = find_mount_for_path(m, "/tmp/doctor");
    CHECK(t != nullptr);
    CHECK_EQ(t->fstype, std::string("tmpfs"));
    CHECK(!decide_scratch_fs(0x01021994ull, t->fstype).allowed);
    // /dev/shm is tmpfs too; "/homework" must not match the /home mount.
    CHECK_EQ(find_mount_for_path(m, "/dev/shm/x")->fstype, std::string("tmpfs"));
    CHECK_EQ(find_mount_for_path(m, "/homework")->mount_point, std::string("/"));
}

MAAVO_TEST(io_mountinfo_parser_edges) {
    const std::string text =
        "# comment header\n"
        "30 25 8:1 / /mnt/with\\040space rw,noatime shared:1 - ext4 /dev/sda1 rw,errors=remount-ro\n"
        "garbage line\n"
        "31 25 0:5 / /mnt/x rw - tmpfs tmpfs rw\n";
    const std::vector<MountEntry> m = parse_mountinfo(text);
    CHECK_EQ(m.size(), (std::size_t)2);
    CHECK_EQ(m[0].mount_point, std::string("/mnt/with space"));
    CHECK_EQ(m[0].fstype, std::string("ext4"));
    CHECK_EQ(m[0].super_options, std::string("rw,errors=remount-ro"));
    CHECK(find_mount_for_path(m, "/nonexistent-root") == nullptr);
}

MAAVO_TEST(io_resolve_backing_device_and_nvme_link) {
    // Real captures: mount source /dev/nvme0n1p7 (proc_mountinfo.txt), the
    // controller's PCI device 0000:00:01.2/0000:04:00.0 and its link
    // (nvme_pci_device.txt), model (nvme_model.txt). The block-device
    // symlink target for the partition is SYNTHETIC (derived from the
    // captured controller path).
    const std::string pci = "/sys/devices/pci0000:00/0000:00:01.2/0000:04:00.0";
    FakeFs fs;
    fs.link("/sys/class/block/nvme0n1p7", pci + "/nvme/nvme0/nvme0n1/nvme0n1p7");
    fs.file(pci + "/nvme/nvme0/nvme0n1/nvme0n1p7/partition", "7\n");
    fs.file(pci + "/nvme/nvme0/nvme0n1/device/model", "Samsung SSD 990 PRO 2TB                 \n");
    fs.file(pci + "/current_link_speed", "16.0 GT/s PCIe\n");
    fs.file(pci + "/current_link_width", "4\n");
    fs.file(pci + "/max_link_speed", "16.0 GT/s PCIe\n");
    fs.file(pci + "/max_link_width", "4\n");
    fs.file("/sys/devices/pci0000:00/0000:00:01.2/current_link_speed", "16.0 GT/s PCIe\n");
    fs.file("/sys/devices/pci0000:00/0000:00:01.2/current_link_width", "4\n");
    fs.file("/sys/devices/pci0000:00/0000:00:01.2/max_link_speed", "16.0 GT/s PCIe\n");
    fs.file("/sys/devices/pci0000:00/0000:00:01.2/max_link_width", "4\n");

    const std::vector<MountEntry> m = parse_mountinfo(fx("proc_mountinfo.txt"));
    const MountEntry* e = find_mount_for_path(m, "/home/example/scratch");
    CHECK(e != nullptr);
    const StorageDevice d = resolve_storage_device(fs, *e);
    CHECK(d.ok);
    CHECK_EQ(d.disk_name, std::string("nvme0n1"));
    CHECK_EQ(d.model, std::string("Samsung SSD 990 PRO 2TB"));
    CHECK_EQ(d.chain.size(), (std::size_t)2);
    CHECK_EQ(d.chain.back().bdf, std::string("0000:04:00.0"));
    CHECK(d.chain.back().have_cur);
    CHECK_EQ(d.chain.back().cur_width, 4L);
    CHECK(std::fabs(d.chain.back().cur_gts - 16.0) < 1e-9);
    CHECK_EQ(d.chain.back().max_width, 4L);

    // A non-/dev source is reported, not guessed.
    MountEntry tmp;
    tmp.source = "tmpfs";
    CHECK(!resolve_storage_device(fs, tmp).ok);
    // Unknown block device.
    MountEntry nope;
    nope.source = "/dev/sdz9";
    const StorageDevice bad = resolve_storage_device(fs, nope);
    CHECK(!bad.ok);
    CHECK(!bad.error.empty());
}

MAAVO_TEST(io_plausibility_link_limit) {
    // PCIe 4.0 x4 limit is 7.877 GB/s.
    NvmePlausibility ok = assess_nvme_plausibility(true, 6.5e9, true, 85.0, 16.0, 4);
    CHECK(!ok.suspect);
    CHECK(ok.summary().find("plausible") != std::string::npos);
    // 25 GB/s from a gen4 x4 device is RAM, not flash.
    NvmePlausibility ram = assess_nvme_plausibility(true, 25.0e9, true, 85.0, 16.0, 4);
    CHECK(ram.suspect);
    CHECK_EQ(ram.reasons.size(), (std::size_t)1);
    CHECK(ram.reasons[0].find("suspect: sequential throughput") == 0);
    CHECK(ram.reasons[0].find("exceeds the PCIe link limit") != std::string::npos);
    // Exactly at the limit is not above it.
    CHECK(!assess_nvme_plausibility(true, pcie_link_bytes_per_second(16.0, 4), false, 0, 16.0, 4).suspect);
    // Unknown link: the sequential check is skipped and says so.
    NvmePlausibility nolink = assess_nvme_plausibility(true, 25.0e9, false, 0, 0.0, 0);
    CHECK(!nolink.suspect);
    CHECK(!nolink.notes.empty());
}

MAAVO_TEST(io_plausibility_latency_floor) {
    NvmePlausibility cache = assess_nvme_plausibility(false, 0, true, 3.2, 16.0, 4);
    CHECK(cache.suspect);
    CHECK(cache.reasons[0].find("suspect: 4 KiB random-read p50 latency") == 0);
    CHECK(cache.reasons[0].find("cache, not the flash") != std::string::npos);
    CHECK(!assess_nvme_plausibility(false, 0, true, 20.0, 16.0, 4).suspect);   // 20 us is the floor
    CHECK(assess_nvme_plausibility(false, 0, true, 19.9, 16.0, 4).suspect);
    CHECK(!assess_nvme_plausibility(false, 0, true, 60.0, 16.0, 4).suspect);
    // Both indicators together are both reported.
    NvmePlausibility both = assess_nvme_plausibility(true, 30e9, true, 5.0, 16.0, 4);
    CHECK_EQ(both.reasons.size(), (std::size_t)2);
    CHECK(both.summary().find("suspect:") == 0);
}

// make_directories must create every missing ancestor (M10.6a found the Linux
// walk dropped the separators, so "/a/b/c" became "/a", "/ab", ...).
MAAVO_TEST(platform_make_directories_nested) {
    namespace fs = std::filesystem;
    const fs::path root = fs::path(platform::temp_dir()) /
        ("maavo_mkdirs_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path deep = root / "a" / "bb" / "ccc";
    CHECK(platform::make_directories(deep.string()));
    CHECK(fs::is_directory(deep));
    CHECK(platform::make_directories(deep.string()));          // existing: still true
    CHECK(platform::make_directories((root / "a" / "x/").string())); // trailing slash
    CHECK(fs::is_directory(root / "a" / "x"));
    fs::remove_all(root, ec);
}
