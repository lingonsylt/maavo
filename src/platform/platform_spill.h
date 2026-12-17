#pragma once
// Platform interface of task M10.6a (D11: one header, two implementations: linux/linux_platform_spill.cpp and windows/windows_platform_spill.cpp):
// the files of the NVMe tier of parked sessions. Large positional reads and writes that bypass the OS page cache (Linux: O_DIRECT, pread / pwrite,
// several threads may use one file at once), the spill directory and its housekeeping. Every failure comes back as false with a reason; anything a
// platform cannot do is "unavailable: <reason>".
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maavo::platform {

// Buffers, offsets and sizes of spill_pread / spill_pwrite are multiples of this (kDirectIoAlignment of platform.h).
constexpr std::size_t kSpillAlignment = 4096;

struct SpillFile {
    void* handle = nullptr;   // opaque; nullptr when closed
};

// The user's cache directory (Linux: $XDG_CACHE_HOME, else $HOME/.cache). "" with `error` when it cannot be determined.
std::string user_cache_dir(std::string& error);
// Creates `dir` (recursive) and prepares it for spill files. Refuses a RAM-backed file system (the spill would take host RAM instead of freeing it). On a copy-on-write
// file system it asks for no copy-on-write on the directory (Linux btrfs: the NOCOW attribute, inherited by new files: no checksums, no compression, direct I/O in place).
// `note` says what was found and done (file system, NOCOW set or why not).
bool spill_prepare_dir(const std::string& dir, std::string& note, std::string& error);
// Bytes free for an unprivileged user on the file system of `path`; false with the reason.
bool spill_free_bytes(const std::string& path, std::uint64_t& bytes, std::string& error);
// Creates (truncates) `path` for direct writes and reserves `bytes` on the device first (Linux: fallocate), so that a full disk fails here (ENOSPC) and not halfway.
bool spill_create(const std::string& path, std::uint64_t bytes, SpillFile& f, std::string& error);
// Opens `path` for direct reads; `size` receives the file size.
bool spill_open_read(const std::string& path, SpillFile& f, std::uint64_t& size, std::string& error);
// The whole range or false (a short transfer is an error). Thread safe on one file.
bool spill_pwrite(const SpillFile& f, std::uint64_t offset, const void* buf, std::size_t bytes, std::string& error);
bool spill_pread(const SpillFile& f, std::uint64_t offset, void* buf, std::size_t bytes, std::string& error);
void spill_close(SpillFile& f);
bool spill_remove(const std::string& path, std::string& error);
// Directory housekeeping: the names in `dir` (no "." / ".."), removing an empty directory, this process's id and whether a process id is running.
bool spill_list_dir(const std::string& dir, std::vector<std::string>& names, std::string& error);
bool spill_remove_dir(const std::string& dir, std::string& error);
long spill_process_id();
bool spill_process_alive(long pid);

} // namespace maavo::platform
