// Linux implementation of platform_spill.h (task M10.6a): O_DIRECT files with pread / pwrite, fallocate, btrfs NOCOW directories.
#include "platform/platform_spill.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/magic.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#include "platform/platform.h"

namespace maavo::platform {

namespace {
int fd_of(const SpillFile& f) { return static_cast<int>(reinterpret_cast<std::intptr_t>(f.handle)) - 1; }   // handle = fd + 1, so that fd 0 is not nullptr
std::string err_text(const char* what, const std::string& path) { return std::string(what) + " " + path + ": " + std::strerror(errno); }
}   // namespace

std::string user_cache_dir(std::string& error) {
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x == '/') return x;
    if (const char* h = std::getenv("HOME"); h && *h == '/') return std::string(h) + "/.cache";
    error = "unavailable: neither XDG_CACHE_HOME nor HOME is set to an absolute path";
    return {};
}

bool spill_prepare_dir(const std::string& dir, std::string& note, std::string& error) {
    note.clear();
    if (dir.empty() || dir[0] != '/') { error = "spill directory must be an absolute path: '" + dir + "'"; return false; }
    if (!make_directories(dir)) { error = err_text("cannot create the spill directory", dir); return false; }
    struct statfs sf;
    if (::statfs(dir.c_str(), &sf) != 0) { error = err_text("statfs", dir); return false; }
    const auto t = static_cast<unsigned long>(sf.f_type);
    if (t == TMPFS_MAGIC || t == RAMFS_MAGIC) { error = "unavailable: the spill directory " + dir + " is on a RAM-backed file system (tmpfs / ramfs)"; return false; }
    if (t != BTRFS_SUPER_MAGIC) {
        char b[48];
        std::snprintf(b, sizeof b, "fs type 0x%lx", t);
        note = b;
        return true;
    }
    note = "btrfs";
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) { error = err_text("open", dir); return false; }
    int flags = 0;
    if (::ioctl(fd, FS_IOC_GETFLAGS, &flags) != 0) {
        note += ", NOCOW not set (FS_IOC_GETFLAGS: " + std::string(std::strerror(errno)) + ")";
    } else if (flags & FS_NOCOW_FL) {
        note += ", NOCOW already set";
    } else {
        flags |= FS_NOCOW_FL;
        if (::ioctl(fd, FS_IOC_SETFLAGS, &flags) != 0) note += ", NOCOW not set (FS_IOC_SETFLAGS: " + std::string(std::strerror(errno)) + ")";
        else note += ", NOCOW set on the directory";
    }
    ::close(fd);
    return true;
}

bool spill_free_bytes(const std::string& path, std::uint64_t& bytes, std::string& error) {
    struct statvfs sv;
    if (::statvfs(path.c_str(), &sv) != 0) { error = err_text("statvfs", path); return false; }
    bytes = static_cast<std::uint64_t>(sv.f_bavail) * static_cast<std::uint64_t>(sv.f_frsize);
    return true;
}

bool spill_create(const std::string& path, std::uint64_t bytes, SpillFile& f, std::string& error) {
    f.handle = nullptr;
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0) { error = err_text("open(O_DIRECT) for writing", path); return false; }
    if (bytes > 0) {
        int rc;
        do { rc = ::fallocate(fd, 0, 0, static_cast<off_t>(bytes)); } while (rc != 0 && errno == EINTR);
        if (rc != 0) {
            error = err_text(("fallocate of " + std::to_string(bytes) + " bytes for").c_str(), path);
            ::close(fd);
            ::unlink(path.c_str());
            return false;
        }
    }
    f.handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(fd) + 1);
    return true;
}

bool spill_open_read(const std::string& path, SpillFile& f, std::uint64_t& size, std::string& error) {
    f.handle = nullptr;
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) { error = err_text("open(O_DIRECT) for reading", path); return false; }
    struct stat st;
    if (::fstat(fd, &st) != 0) { error = err_text("fstat", path); ::close(fd); return false; }
    size = static_cast<std::uint64_t>(st.st_size);
    f.handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(fd) + 1);
    return true;
}

bool spill_pwrite(const SpillFile& f, std::uint64_t offset, const void* buf, std::size_t bytes, std::string& error) {
    const int fd = fd_of(f);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd, static_cast<const char*>(buf) + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("pwrite of ") + std::to_string(bytes) + " bytes at " + std::to_string(offset) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) { error = "pwrite wrote nothing at " + std::to_string(offset + done); return false; }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool spill_pread(const SpillFile& f, std::uint64_t offset, void* buf, std::size_t bytes, std::string& error) {
    const int fd = fd_of(f);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, static_cast<char*>(buf) + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("pread of ") + std::to_string(bytes) + " bytes at " + std::to_string(offset) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) { error = "pread: end of file at " + std::to_string(offset + done) + " (file shorter than expected)"; return false; }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

void spill_close(SpillFile& f) {
    if (f.handle) ::close(fd_of(f));
    f.handle = nullptr;
}

bool spill_remove(const std::string& path, std::string& error) {
    if (::unlink(path.c_str()) != 0 && errno != ENOENT) { error = err_text("unlink", path); return false; }
    return true;
}

bool spill_list_dir(const std::string& dir, std::vector<std::string>& names, std::string& error) {
    names.clear();
    DIR* d = ::opendir(dir.c_str());
    if (!d) { error = err_text("opendir", dir); return false; }
    while (const dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") names.push_back(n);
    }
    ::closedir(d);
    return true;
}

bool spill_remove_dir(const std::string& dir, std::string& error) {
    if (::rmdir(dir.c_str()) != 0 && errno != ENOENT) { error = err_text("rmdir", dir); return false; }
    return true;
}

long spill_process_id() { return static_cast<long>(::getpid()); }

bool spill_process_alive(long pid) {
    if (pid <= 0) return false;
    struct stat st;
    return ::stat(("/proc/" + std::to_string(pid)).c_str(), &st) == 0;
}

} // namespace maavo::platform
