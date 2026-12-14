#pragma once
// Platform interface additions of task 0.2c (D11: one header, two
// implementations: linux/linux_platform_ext.cpp and
// windows/windows_platform_ext.cpp). Everything the doctor needs for sysfs-
// style device discovery, filesystem checks and explicit HIP library loading.
// Functions a platform cannot provide report "unavailable: <reason>".
#include <string>
#include <vector>

#include "core/cpu_features.h"
#include "core/sysfs.h"

namespace maavo::platform {

// Real file tree for core's sysfs walkers. On a platform without sysfs the
// implementation fails every call with a clear reason.
const SysFs& system_fs();

struct FsInfo {
    bool ok = false;
    std::string error;
    std::string checked_path;        // path actually inspected (nearest existing ancestor)
    std::string real_path;           // canonical form of checked_path
    unsigned long long fs_type = 0;  // statfs f_type magic (0 where not applicable)
    bool path_existed = false;       // false: an ancestor was inspected instead
};
FsInfo fs_info(const std::string& path);

struct LibraryOpen {
    void* handle = nullptr;
    std::string error;               // loader error text when handle is null
};
LibraryOpen open_library(const std::string& path_or_name);
// Where the loader actually found the library ("" if it cannot tell).
std::string library_file_path(void* handle);
void close_library(void* handle);
// Default names the HIP runtime is tried under by the dynamic loader.
std::vector<std::string> default_hip_library_names();

struct CpuidExt {
    bool ok = false;
    std::string error;
    CpuidWords words;
};
// CPUID leaves 1 and 7 (subleaves 0 and 1) plus XGETBV(0) when the OS has
// enabled it.
CpuidExt cpuid_extended();

struct RlimitMemlock {
    bool ok = false;
    std::string note;                // reason when !ok
    bool soft_unlimited = false, hard_unlimited = false;
    long long soft = -1, hard = -1;  // bytes (valid when not unlimited)
};
// RLIMIT_MEMLOCK soft and hard limits (Linux). Windows reports unavailable.
RlimitMemlock memlock_rlimits();

// True where the scratch-filesystem policy (fs_info + RAM-backed refusal) is
// implemented. Where it is not (Windows, for now) the doctor keeps the old
// behaviour of defaulting the scratch directory to the OS temp directory.
bool fs_policy_supported();

} // namespace maavo::platform
