// Windows implementation of platform_spill.h (task M10.6a). A stub: the NVMe tier of parked sessions is not implemented on Windows yet, so every call
// fails with "unavailable: <reason>" and the server refuses --park-spill-dir with that reason.
// Unverified on Windows.
#include "platform/platform_spill.h"

#include <windows.h>

namespace maavo::platform {

namespace {
const char* kNo = "unavailable: the park spill tier is not implemented on Windows (M10.6a stub)";
}

std::string user_cache_dir(std::string& error) { error = kNo; return {}; }
bool spill_prepare_dir(const std::string&, std::string& note, std::string& error) { note.clear(); error = kNo; return false; }
bool spill_free_bytes(const std::string&, std::uint64_t& bytes, std::string& error) { bytes = 0; error = kNo; return false; }
bool spill_create(const std::string&, std::uint64_t, SpillFile& f, std::string& error) { f.handle = nullptr; error = kNo; return false; }
bool spill_open_read(const std::string&, SpillFile& f, std::uint64_t& size, std::string& error) { f.handle = nullptr; size = 0; error = kNo; return false; }
bool spill_pwrite(const SpillFile&, std::uint64_t, const void*, std::size_t, std::string& error) { error = kNo; return false; }
bool spill_pread(const SpillFile&, std::uint64_t, void*, std::size_t, std::string& error) { error = kNo; return false; }
void spill_close(SpillFile& f) { f.handle = nullptr; }
bool spill_remove(const std::string&, std::string& error) { error = kNo; return false; }
bool spill_list_dir(const std::string&, std::vector<std::string>& names, std::string& error) { names.clear(); error = kNo; return false; }
bool spill_remove_dir(const std::string&, std::string& error) { error = kNo; return false; }
long spill_process_id() { return static_cast<long>(GetCurrentProcessId()); }
bool spill_process_alive(long) { return false; }

} // namespace maavo::platform
