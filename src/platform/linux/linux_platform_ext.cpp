// Linux implementation of platform_ext.h (task 0.2c). Read-only access to
// sysfs and the filesystem, dlopen with error text, CPUID/XGETBV.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include "platform/platform_ext.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cpuid.h>
#include <dirent.h>
#include <dlfcn.h>
#include <link.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace maavo::platform {

namespace {

class RealFs : public SysFs {
public:
    bool read(const std::string& path, std::string& text, std::string& error) const override {
        text.clear();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            error = std::string("open failed: ") + std::strerror(errno);
            return false;
        }
        char buf[8192];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
        const bool bad = std::ferror(f) != 0;
        const int e = errno;
        std::fclose(f);
        if (bad) {
            error = std::string("read failed: ") + std::strerror(e);
            return false;
        }
        return true;
    }
    bool list(const std::string& path, std::vector<std::string>& names,
              std::string& error) const override {
        names.clear();
        DIR* d = opendir(path.c_str());
        if (!d) {
            error = std::string("opendir failed: ") + std::strerror(errno);
            return false;
        }
        while (struct dirent* e = readdir(d)) {
            if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
            names.push_back(e->d_name);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        return true;
    }
    bool real_path(const std::string& path, std::string& resolved,
                   std::string& error) const override {
        char buf[PATH_MAX];
        if (!::realpath(path.c_str(), buf)) {
            error = std::string("realpath failed: ") + std::strerror(errno);
            return false;
        }
        resolved = buf;
        return true;
    }
};

} // namespace

const SysFs& system_fs() {
    static const RealFs fs;
    return fs;
}

FsInfo fs_info(const std::string& path) {
    FsInfo out;
    if (path.empty()) {
        out.error = "empty path";
        return out;
    }
    // Walk up to the nearest existing ancestor so a not-yet-created scratch
    // directory is judged by the filesystem it WOULD be created on.
    std::string cur = path;
    struct stat st;
    out.path_existed = true;
    while (::stat(cur.c_str(), &st) != 0) {
        if (errno != ENOENT) {
            out.error = "stat(" + cur + ") failed: " + std::strerror(errno);
            return out;
        }
        out.path_existed = false;
        const std::size_t slash = cur.find_last_of('/');
        if (slash == std::string::npos) { cur = "."; continue; }
        cur = slash == 0 ? std::string("/") : cur.substr(0, slash);
        if (cur == "/" && ::stat("/", &st) != 0) break;
    }
    out.checked_path = cur;
    char buf[PATH_MAX];
    if (!::realpath(cur.c_str(), buf)) {
        out.error = std::string("realpath failed: ") + std::strerror(errno);
        return out;
    }
    out.real_path = buf;
    struct statfs sf;
    if (::statfs(cur.c_str(), &sf) != 0) {
        out.error = "statfs(" + cur + ") failed: " + std::strerror(errno);
        return out;
    }
    out.fs_type = (unsigned long long)(unsigned long)sf.f_type;
    out.ok = true;
    return out;
}

LibraryOpen open_library(const std::string& path_or_name) {
    LibraryOpen out;
    dlerror(); // clear
    out.handle = dlopen(path_or_name.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!out.handle) {
        const char* e = dlerror();
        out.error = e ? e : "dlopen failed (no error text)";
    }
    return out;
}

std::string library_file_path(void* handle) {
    if (!handle) return std::string();
    struct link_map* lm = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) != 0 || !lm || !lm->l_name || !*lm->l_name)
        return std::string();
    char buf[PATH_MAX];
    if (::realpath(lm->l_name, buf)) return buf;
    return lm->l_name;
}

void close_library(void* handle) {
    if (handle) dlclose(handle);
}

std::vector<std::string> default_hip_library_names() {
    return {"libamdhip64.so", "libamdhip64.so.7"};
}

CpuidExt cpuid_extended() {
    CpuidExt out;
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0, &a, &b, &c, &d)) {
        out.error = "CPUID is not available";
        return out;
    }
    const unsigned max_leaf = a;
    if (max_leaf < 7) {
        out.error = "CPUID max leaf " + std::to_string(max_leaf) + " < 7";
        return out;
    }
    __get_cpuid(1, &a, &b, &c, &d);
    out.words.leaf1_ecx = c;
    const bool osxsave = (c >> 27) & 1u;
    __cpuid_count(7, 0, a, b, c, d);
    const unsigned max_sub = a;
    out.words.leaf7_0_ebx = b;
    out.words.leaf7_0_ecx = c;
    if (max_sub >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        out.words.leaf7_1_eax = a;
    }
    if (osxsave) {
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        out.words.xcr0 = ((unsigned long long)hi << 32) | lo;
        out.words.have_xcr0 = true;
    }
    out.ok = true;
    return out;
}

RlimitMemlock memlock_rlimits() {
    RlimitMemlock out;
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        out.note = std::string("getrlimit(RLIMIT_MEMLOCK) failed: ") + std::strerror(errno);
        return out;
    }
    out.ok = true;
    out.soft_unlimited = rl.rlim_cur == RLIM_INFINITY;
    out.hard_unlimited = rl.rlim_max == RLIM_INFINITY;
    out.soft = out.soft_unlimited ? -1 : (long long)rl.rlim_cur;
    out.hard = out.hard_unlimited ? -1 : (long long)rl.rlim_max;
    return out;
}

bool fs_policy_supported() { return true; }

} // namespace maavo::platform
