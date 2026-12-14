// Windows implementation of platform_ext.h (task 0.2c).
// Unverified on Windows.
// The sysfs-style discovery has no Windows equivalent yet, so
// the SysFs fails every call with a clear reason and the doctor falls back to
// the older per-OS probes (gpu_sys_info and friends).
#include "platform/platform_ext.h"

#include <windows.h>
#include <intrin.h>

#include <cstdint>
#include <string>

namespace maavo::platform {

namespace {

class NoSysFs : public SysFs {
public:
    bool read(const std::string&, std::string&, std::string& error) const override {
        error = "sysfs does not exist on Windows";
        return false;
    }
    bool list(const std::string&, std::vector<std::string>&, std::string& error) const override {
        error = "sysfs does not exist on Windows";
        return false;
    }
    bool real_path(const std::string&, std::string&, std::string& error) const override {
        error = "sysfs does not exist on Windows";
        return false;
    }
};

std::string win_error_text(DWORD code) {
    return "error code " + std::to_string((unsigned long)code);
}

} // namespace

const SysFs& system_fs() {
    static const NoSysFs fs;
    return fs;
}

FsInfo fs_info(const std::string& path) {
    FsInfo out;
    if (path.empty()) {
        out.error = "empty path";
        return out;
    }
    // Filesystem-type classification is not implemented on Windows yet; the
    // scratch-directory policy stays unverified there.
    out.error = "unavailable: filesystem type check is not implemented on Windows yet";
    return out;
}

LibraryOpen open_library(const std::string& path_or_name) {
    LibraryOpen out;
    HMODULE h = LoadLibraryA(path_or_name.c_str());
    if (!h) out.error = "LoadLibrary failed: " + win_error_text(GetLastError());
    out.handle = (void*)h;
    return out;
}

std::string library_file_path(void* handle) {
    if (!handle) return std::string();
    char buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameA((HMODULE)handle, buf, (DWORD)sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return std::string();
    return std::string(buf, n);
}

void close_library(void* handle) {
    if (handle) FreeLibrary((HMODULE)handle);
}

std::vector<std::string> default_hip_library_names() {
    return {"amdhip64.dll"};
}

CpuidExt cpuid_extended() {
    CpuidExt out;
    int regs[4];
    __cpuid(regs, 0);
    const unsigned max_leaf = (unsigned)regs[0];
    if (max_leaf < 7) {
        out.error = "CPUID max leaf " + std::to_string(max_leaf) + " < 7";
        return out;
    }
    __cpuid(regs, 1);
    out.words.leaf1_ecx = (std::uint32_t)regs[2];
    const bool osxsave = ((std::uint32_t)regs[2] >> 27) & 1u;
    __cpuidex(regs, 7, 0);
    const unsigned max_sub = (unsigned)regs[0];
    out.words.leaf7_0_ebx = (std::uint32_t)regs[1];
    out.words.leaf7_0_ecx = (std::uint32_t)regs[2];
    if (max_sub >= 1) {
        __cpuidex(regs, 7, 1);
        out.words.leaf7_1_eax = (std::uint32_t)regs[0];
    }
    if (osxsave) {
        out.words.xcr0 = (std::uint64_t)_xgetbv(0);
        out.words.have_xcr0 = true;
    }
    out.ok = true;
    return out;
}

RlimitMemlock memlock_rlimits() {
    RlimitMemlock out;
    out.note = "not applicable on Windows (no RLIMIT_MEMLOCK; the process working-set quota applies)";
    return out;
}

bool fs_policy_supported() { return false; }

} // namespace maavo::platform
