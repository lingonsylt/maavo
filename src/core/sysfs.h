#pragma once
// Read-only view of the machine's /sys-style file tree. The platform layer
// supplies the real implementation (platform::system_fs()); unit tests supply
// a map-based fake built from real captures. Core code that walks sysfs only
// ever talks to this interface, so it stays testable and OS-free.
#include <string>
#include <vector>

namespace maavo {

struct SysFs {
    virtual ~SysFs() = default;
    // Whole file contents. false + error text when missing/unreadable.
    virtual bool read(const std::string& path, std::string& text,
                      std::string& error) const = 0;
    // Entry names (no path, no "." or ".."), sorted.
    virtual bool list(const std::string& path, std::vector<std::string>& names,
                      std::string& error) const = 0;
    // Canonical path with symlinks resolved (like realpath(3)).
    virtual bool real_path(const std::string& path, std::string& resolved,
                           std::string& error) const = 0;
};

// Trimmed single-value read ("" and false when absent or empty).
bool sysfs_read_value(const SysFs& fs, const std::string& path, std::string& value);
bool sysfs_exists(const SysFs& fs, const std::string& path);

} // namespace maavo
