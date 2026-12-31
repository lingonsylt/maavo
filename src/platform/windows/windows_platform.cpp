// Windows platform implementation (plan D11). Built with
// MSVC; never run on a target machine. Uses plain Win32 APIs first; WMI/CIM
// only as a fallback where a value is otherwise unobtainable. Everything
// blocked by the sandbox or the OS is reported as "unavailable: <reason>".
#include "platform/platform.h"

#include <windows.h>

#include <psapi.h>
#include <tlhelp32.h>
#include <intrin.h>
#include <map>
#include <thread>

#include "core/parsers.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#pragma comment(lib, "psapi.lib")

namespace maavo::platform {

namespace {

// UTF-8 std::string -> wide string for Win32 path APIs.
std::wstring to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}

std::string to_utf8(const wchar_t* w, int len) {
    if (!w || len <= 0) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), n, nullptr, nullptr);
    return s;
}

std::string trim_local(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e-1] == ' ' || s[e-1] == '\t' || s[e-1] == '\r' || s[e-1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string last_error() {
    DWORD e = GetLastError();
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Win32 error %lu", (unsigned long)e);
    LPWSTR msg = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM
                       | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, e, 0, (LPWSTR)&msg, 0, nullptr);
    std::string out = buf;
    if (msg) {
        out += ": ";
        out += to_utf8(msg, (int)wcslen(msg));
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        LocalFree(msg);
    }
    return out;
}

// Quote one argument for a CreateProcess command line (inverse of
// CommandLineToArgvW rules), so embedded double quotes survive.
std::wstring quote_cmd_arg(const std::wstring& a) {
    std::wstring out;
    out.push_back(L'"');
    std::size_t backslashes = 0;
    for (wchar_t ch : a) {
        if (ch == L'\\') {
            ++backslashes;
            continue;
        }
        if (ch == L'"') {
            out.append(backslashes * 2, L'\\');
            out.push_back(L'\\');
            out.push_back(L'"');
            backslashes = 0;
            continue;
        }
        out.append(backslashes, L'\\');
        backslashes = 0;
        out.push_back(ch);
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::string first_line_text(const std::string& s) {
    const std::size_t eol = s.find('\n');
    const std::string line = (eol == std::string::npos) ? s : s.substr(0, eol);
    return trim_local(line);
}

} // namespace

std::uint64_t now_ns() {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    // Scale to ns; overflow-safe for the measurement window sizes we use.
    return (std::uint64_t)(cnt.QuadPart * 1000000000LL / freq.QuadPart);
}

long long now_epoch_seconds() {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER ull;
    ull.LowPart = ft.dwLowDateTime;
    ull.HighPart = ft.dwHighDateTime;
    // 100ns intervals since 1601; convert to Unix epoch seconds.
    const unsigned long long epoch_diff = 116444736000000000ULL;
    if (ull.QuadPart < epoch_diff) return 0;
    return (long long)((ull.QuadPart - epoch_diff) / 10000000ULL);
}

void sleep_ms(int ms) {
    if (ms > 0) Sleep((DWORD)ms);
}

TextRead read_file_text(const std::string& path) {
    TextRead out;
    HANDLE h = CreateFileW(to_wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        out.error = "CreateFile failed: " + last_error();
        return out;
    }
    std::string data;
    char buf[65536];
    DWORD read = 0;
    bool failed = false;
    while (true) {
        const BOOL rok = ReadFile(h, buf, sizeof(buf), &read, nullptr);
        if (!rok) { failed = true; break; }
        if (read == 0) break;
        data.append(buf, read);
        if (read < sizeof(buf)) break;
    }
    if (failed) {
        out.error = "ReadFile failed: " + last_error();
        CloseHandle(h);
        return out;
    }
    CloseHandle(h);
    out.ok = true;
    out.text = std::move(data);
    return out;
}

CommandResult run_command(const std::string& exe,
                          const std::vector<std::string>& args) {
    CommandResult out;
    // Capture merged stdout+stderr through a pipe drained on a helper thread.
    // (A file handle passed via STARTUPINFO is not reliably inherited here.)
    std::wstring cmd_line = quote_cmd_arg(to_wide(exe));
    for (const std::string& a : args) {
        cmd_line += L' ';
        cmd_line += quote_cmd_arg(to_wide(a));
    }

    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;
    HANDLE pipe_read = nullptr;
    HANDLE pipe_write = nullptr;
    if (!CreatePipe(&pipe_read, &pipe_write, &sa, 65536)) {
        out.error = "CreatePipe failed: " + last_error();
        return out;
    }
    SetHandleInformation(pipe_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nullptr;
    si.hStdOutput = pipe_write;
    si.hStdError = pipe_write;
    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof(pi));

    if (!CreateProcessW(nullptr, cmd_line.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        out.error = "CreateProcess failed: " + last_error();
        CloseHandle(pipe_read);
        CloseHandle(pipe_write);
        return out;
    }
    // Close the parent copy so the reader sees EOF once the child exits.
    CloseHandle(pipe_write);

    std::string captured;
    std::thread reader([&captured, pipe_read]() {
        char buf[16384];
        DWORD got = 0;
        while (ReadFile(pipe_read, buf, sizeof(buf), &got, nullptr) && got > 0) {
            captured.append(buf, got);
        }
    });
    reader.join();
    CloseHandle(pipe_read);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    out.output = std::move(captured);
    out.exit_code = (int)exit_code;
    out.ok = (exit_code == 0);
    if (!out.ok) out.error = "exit code " + std::to_string(exit_code);
    return out;
}

bool path_exists(const std::string& path) {
    DWORD attr = GetFileAttributesW(to_wide(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES;
}

bool make_directories(const std::string& path) {
    std::wstring w = to_wide(path);
    if (w.empty()) return false;
    for (size_t j = 0; j < w.size(); ++j)
        if (w[j] == L'/') w[j] = L'\\';
    DWORD attr = GetFileAttributesW(w.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES)
        return (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
    size_t i = 0;
    while (i < w.size()) {
        size_t next = w.find(L'\\', i);
        if (next == std::wstring::npos) next = w.size();
        std::wstring prefix = w.substr(0, next);
        if (!prefix.empty() && prefix != L"\\") {
            if (!CreateDirectoryW(prefix.c_str(), nullptr)
                && GetLastError() != ERROR_ALREADY_EXISTS) {
                return false;
            }
        }
        i = next + 1;
    }
    return true;
}
bool delete_file(const std::string& path, std::string& error) {
    if (DeleteFileW(to_wide(path).c_str())) {
        error.clear();
        return true;
    }
    error = "DeleteFile failed: " + last_error();
    return false;
}

long long file_size(const std::string& path) {
    HANDLE h = CreateFileW(to_wide(path).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    BOOL r = GetFileSizeEx(h, &sz);
    CloseHandle(h);
    if (!r) return -1;
    return (long long)sz.QuadPart;
}

std::string temp_dir() {
    wchar_t buf[MAX_PATH];
    UINT n = GetTempPathW(MAX_PATH, buf);
    if (n == 0 || n > MAX_PATH) return std::string();
    std::string s = to_utf8(buf, (int)n);
    while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return s;
}

void default_env(const char* name, const char* value) {
    if (!std::getenv(name)) (void)_putenv_s(name, value);
}

std::string exe_dir() {
    wchar_t buf[MAX_PATH];
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n > MAX_PATH) return std::string();
    std::string s = to_utf8(buf, (int)n);
    std::string::size_type slash = s.find_last_of("\\/ ");
    return slash == std::string::npos ? std::string() : s.substr(0, slash);
}


ProcessMemory process_memory() {   // M7.11: not implemented on this platform
    ProcessMemory out;
    out.error = "unavailable: process_memory is not implemented on this platform";
    return out;
}

MemoryStatus memory_status() {
    MemoryStatus out;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        out.error = "GlobalMemoryStatusEx failed: " + last_error();
        return out;
    }
    out.ok = true;
    out.total_bytes = ms.ullTotalPhys;
    out.available_bytes = ms.ullAvailPhys;
    return out;
}

DiskFree disk_free_bytes(const std::string& path) {
    DiskFree out;
    ULARGE_INTEGER free_bytes, total, free_res;
    if (!GetDiskFreeSpaceExW(to_wide(path).c_str(), &free_bytes, &total, &free_res)) {
        out.error = "GetDiskFreeSpaceEx failed: " + last_error();
        return out;
    }
    out.ok = true;
    out.bytes = free_bytes.QuadPart;
    return out;
}

CpuidResult cpuid_info() {
    CpuidResult out;
    int regs[4];
    __cpuid(regs, 0);
    unsigned max_leaf = (unsigned)regs[0];
    if (max_leaf < 1) {
        out.error = "CPUID: no leaf 1";
        return out;
    }
    __cpuid(regs, 1);
    out.leaf1_ecx = (std::uint32_t)regs[2];
    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        out.leaf7_0_ebx = (std::uint32_t)regs[1];
        __cpuidex(regs, 7, 1);
        out.leaf7_1_eax = (std::uint32_t)regs[0];
    }
    out.ok = true;
    return out;
}

CoreTopology core_topology() {
    CoreTopology out;
    // Physical cores and logical CPUs via GetLogicalProcessorInformationEx.
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) {
        out.error = "GetLogicalProcessorInformationEx(size) failed: " + last_error();
        return out;
    }
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                          &len)) {
        out.error = "GetLogicalProcessorInformationEx failed: " + last_error();
        return out;
    }
    int cores = 0, logical = 0;
    unsigned char* p = buf.data();
    unsigned char* end = buf.data() + len;
    while (p < end) {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(p);
        if (rec->Relationship == RelationProcessorCore) {
            ++cores;
            // Count set bits in each group mask.
            for (DWORD g = 0; g < rec->Processor.GroupCount; ++g) {
                // GROUP_AFFINITY.Mask is a KAFFINITY (ULONGLONG); SDK 19041
                // declares GroupMask as GROUP_AFFINITY, so read it directly.
                unsigned long long mask = rec->Processor.GroupMask[g].Mask;
                while (mask) mask &= mask - 1, ++logical;
            }
        }
        p += rec->Size;
    }
    out.logical_cpus = logical;
    out.physical_cores = cores;

    // Hybrid detection: CPUID leaf 0x1A EAX[12:8] core type, sampled per
    // logical processor by pinning thread affinity. Raw codes and counts are
    // reported; their P/E labels are NOT verified here.
    if (logical <= 0 || logical > 64) {
        out.ok = true;
        out.hybrid = false;
        out.detail = "core-type sampling unavailable: logical CPU count outside 1..64";
        return out;
    }
    HANDLE self = GetCurrentThread();
    GROUP_AFFINITY old_mask, new_mask;
    ZeroMemory(&old_mask, sizeof(old_mask));
    if (!GetThreadGroupAffinity(self, &old_mask)) {
        out.ok = true;
        out.detail = "core-type sampling unavailable: GetThreadGroupAffinity failed: " + last_error();
        return out;
    }
    int regs[4];
    __cpuid(regs, 0);
    if ((unsigned)regs[0] < 0x1a) {
        out.ok = true;
        out.detail = "CPUID leaf 0x1A not present; hybrid detection unavailable";
        return out;
    }
    std::map<unsigned, int> code_counts;
    bool sampling_ok = true;
    for (unsigned cpu = 0; cpu < (unsigned)logical; ++cpu) {
        ZeroMemory(&new_mask, sizeof(new_mask));
        new_mask.Mask = 1ull << (cpu % 64);
        new_mask.Group = old_mask.Group;
        if (!SetThreadGroupAffinity(self, &new_mask, nullptr)) {
            sampling_ok = false;
            break;
        }
        __cpuidex(regs, 0x1a, 0);
        unsigned code = ((unsigned)regs[0] >> 8) & 0x1f;
        ++code_counts[code];
    }
    SetThreadGroupAffinity(self, &old_mask, nullptr);
    if (!sampling_ok) {
        out.ok = true;
        out.detail = "core-type sampling interrupted: SetThreadGroupAffinity failed";
        return out;
    }
    out.ok = true;
    out.hybrid = code_counts.size() >= 2;
    char buf2[512];
    int off = 0;
    for (const auto& kv : code_counts) {
        off += std::snprintf(buf2 + off, sizeof(buf2) - (size_t)off,
                             "core type code %u x%d; ", kv.first, kv.second);
    }
    std::string detail = buf2;
    detail += "raw CPUID leaf 0x1A EAX[12:8] codes; P/E labels unverified on this build";
    out.detail = detail;
    return out;
}

CpuTimesSample cpu_times_sample() {
    CpuTimesSample out;
    FILETIME idle, kernel, user;
    if (!GetSystemTimes(&idle, &kernel, &user)) {
        out.error = "GetSystemTimes failed: " + last_error();
        return out;
    }
    auto to_ull = [](const FILETIME& ft) -> unsigned long long {
        ULARGE_INTEGER ull;
        ull.LowPart = ft.dwLowDateTime;
        ull.HighPart = ft.dwHighDateTime;
        return ull.QuadPart;
    };
    unsigned long long k = to_ull(kernel), u = to_ull(user), i = to_ull(idle);
    out.ok = true;
    out.idle = i;
    out.system = (k >= i) ? (k - i) : 0; // kernel time includes idle
    out.user = u;
    return out;
}
void* load_dynamic_library(const std::string& name) {
    HMODULE m = LoadLibraryExW(to_wide(name).c_str(), nullptr, 0);
    return (void*)m;
}

void* dynamic_symbol(void* lib, const std::string& name) {
    if (!lib) return nullptr;
    return (void*)GetProcAddress((HMODULE)lib, name.c_str());
}

void unload_dynamic_library(void* lib) {
    if (lib) FreeLibrary((HMODULE)lib);
}

const char* gpu_runtime_library_name() { return "amdhip64.dll"; }

extern "C" void* platform_load_library(const char* name) {
    // The core passes an advisory name; on Windows we always load the HIP
    // runtime DLL itself. A null/empty name is treated the same.
    (void)name;
    return load_dynamic_library(gpu_runtime_library_name());
}

extern "C" void* platform_symbol(void* lib, const char* name) {
    return dynamic_symbol(lib, name ? name : "");
}

extern "C" void platform_unload_library(void* lib) { unload_dynamic_library(lib); }

MemoryModuleCapture memory_module_capture() {
    MemoryModuleCapture out;
    CommandResult cim = run_command("powershell.exe",
        {"-NoProfile", "-NonInteractive", "-Command",
         "$ErrorActionPreference = 'Stop'; "
         "Get-CimInstance Win32_PhysicalMemory | ForEach-Object { "
         "\"$($_.BankLabel)|$($_.Capacity)|$($_.Speed)|$($_.ConfiguredMemorySpeed)|"
         "$($_.TypeDetail)|$($_.FormFactor)|$($_.Manufacturer)|$($_.PartNumber)\" }"});
    out.raw_capture_name = "cim_physical_memory.txt";
    out.raw_capture_text = cim.output;
    if (cim.ok && !trim_local(cim.output).empty()) {
        out.ok = true;
        out.format = "cim_lines";
        out.source = "command:powershell Get-CimInstance Win32_PhysicalMemory";
        return out;
    }
    std::string why = cim.ok ? "empty output" : cim.error;
    const std::string first_line = first_line_text(cim.output);
    if (!first_line.empty()) why += "; first output line: " + first_line;
    out.error = "CIM fallback failed: " + why;
    return out;
}

CpuModelInfo cpu_model_info() {
    CpuModelInfo out;
    CommandResult r = run_command("reg",
        {"query", "HKLM\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
         "/v", "ProcessorNameString"});
    out.raw_capture_name = "reg_cpu_processorname.txt";
    out.raw_capture_text = r.output;
    std::string name;
    if (r.ok && find_reg_value(r.output, "ProcessorNameString", name)) {
        out.ok = true;
        out.model = trim_local(name);
        out.source = "registry:HKLM\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
        return out;
    }
    out.error = r.ok ? "ProcessorNameString not found in reg query output" : r.error;
    return out;
}

GpuDriverInfo gpu_driver_info() {
    GpuDriverInfo out;
    // Plain registry read first: display adapter class key.
    const wchar_t* class_key =
        L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    HKEY hkey = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, class_key, 0, KEY_READ, &hkey) == ERROR_SUCCESS) {
        wchar_t sub[64];
        for (DWORD i = 0;; ++i) {
            swprintf_s(sub, L"%04d", i);
            HKEY subkey = nullptr;
            if (RegOpenKeyExW(hkey, sub, 0, KEY_READ, &subkey) != ERROR_SUCCESS) break;
            wchar_t drv[256];
            DWORD size = sizeof(drv);
            DWORD type = 0;
            if (RegQueryValueExW(subkey, L"DriverVersion", nullptr, &type,
                                 (BYTE*)drv, &size) == ERROR_SUCCESS && type == REG_SZ) {
                size = sizeof(drv);
                if (RegQueryValueExW(subkey, L"DriverVersion", nullptr, nullptr,
                                     (BYTE*)drv, &size) == ERROR_SUCCESS) {
                    out.driver_version = to_utf8(drv, (int)wcslen(drv));
                }
                out.ok = true;
                RegCloseKey(subkey);
                break;
            }
            RegCloseKey(subkey);
        }
        RegCloseKey(hkey);
    }
    if (out.ok) return out;
    // Fallback: CIM via PowerShell (WMI fallback, allowed by the task rules).
    CommandResult r = run_command("powershell.exe",
        {"-NoProfile", "-NonInteractive", "-Command",
         "(Get-CimInstance Win32_VideoController | Select-Object -First 1).DriverVersion"});
    if (r.ok && !r.output.empty()) {
        std::string v = r.output;
        while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
        if (!v.empty()) {
            out.ok = true;
            out.driver_version = v;
            out.source = "command:powershell Get-CimInstance Win32_VideoController";
            return out;
        }
    }
    out.error = "unavailable: registry DriverVersion not found and CIM fallback failed: "
                + (r.ok ? "empty output" : r.error);
    return out;
}

StorageInfo storage_info(const std::string& path) {
    StorageInfo out;
    (void)path; // model/link come from CIM, not path-scoped; free space is
                // disk_free_bytes(path)'s job.
    // Plain Win32 does not expose disk model names; CIM fallback (allowed).
    CommandResult r = run_command("powershell.exe",
        {"-NoProfile", "-NonInteractive", "-Command",
         "$ErrorActionPreference = 'Stop'; "
         "Get-PhysicalDisk | Select-Object FriendlyName,BusType,MediaType | "
         "Format-List"});
    out.raw_capture_name = "cim_physical_disk.txt";
    out.raw_capture_text = r.output;
    if (!r.ok) {
        const std::string first_line = first_line_text(r.output);
        out.error = "Get-PhysicalDisk failed: " + r.error;
        if (!first_line.empty()) out.error += "; first output line: " + first_line;
        return out;
    }
    // Extract FriendlyName from the Format-List output.
    size_t pos = 0;
    while (pos < r.output.size()) {
        size_t eol = r.output.find('\n', pos);
        if (eol == std::string::npos) eol = r.output.size();
        std::string line = r.output.substr(pos, eol - pos);
        pos = eol + 1;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        // trim key
        size_t kb = key.find_first_not_of(" \t");
        size_t ke = key.find_last_not_of(" \t\r");
        if (kb == std::string::npos) continue;
        key = key.substr(kb, ke - kb + 1);
        if (key == "FriendlyName") {
            std::string val = line.substr(colon + 1);
            size_t vb = val.find_first_not_of(" \t");
            if (vb != std::string::npos) {
                out.model = val.substr(vb);
                while (!out.model.empty() && (out.model.back() == '\r')) out.model.pop_back();
            }
        }
    }
    if (out.model.empty()) {
        const std::string first_line = first_line_text(r.output);
        out.error = first_line.empty()
            ? "no FriendlyName found in Get-PhysicalDisk output (empty output)"
            : "Get-PhysicalDisk produced no FriendlyName; first output line: " + first_line;
        return out;
    }
    out.ok = true;
    out.source = "command:powershell Get-PhysicalDisk";
    out.error = "PCIe link speed/width not exposed to user-mode tools on Windows";
    return out;
}

void* aligned_alloc(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = (bytes + 4095) / 4096 * 4096;
    return _aligned_malloc(aligned, 4096);
}

void aligned_free(void* ptr) {
    _aligned_free(ptr);
}

GpuSysInfo gpu_sys_info() {
    // Windows has no sysfs equivalent. AMD driver exposure via plain Win32 is
    // not available without vendor tools; report unavailable rather than guess.
    GpuSysInfo out;
    out.ok = false;
    out.error = "GPU sysfs/driver queries not implemented on Windows; use rocm-smi or nvidia-smi output instead";
    return out;
}

ProcessList list_processes() {
    ProcessList out;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        out.error = "CreateToolhelp32Snapshot failed: " + last_error();
        return out;
    }
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof(pe);
    if (!Process32FirstW(snap, &pe)) {
        out.error = "Process32First failed: " + last_error();
        CloseHandle(snap);
        return out;
    }
    bool any = false;
    do {
        ProcessSnapshot ps;
        ps.pid = (long)pe.th32ProcessID;
        ps.name = to_utf8(pe.szExeFile, (int)wcslen(pe.szExeFile));
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
                               FALSE, pe.th32ProcessID);
        if (h) {
            FILETIME ct, et, ut, st;
            if (GetProcessTimes(h, &ct, &et, &ut, &st)) {
                auto to_ull = [](const FILETIME& ft) -> unsigned long long {
                    ULARGE_INTEGER ull;
                    ull.LowPart = ft.dwLowDateTime;
                    ull.HighPart = ft.dwHighDateTime;
                    return ull.QuadPart;
                };
                // Convert 100ns units to ticks of 1ms granularity is lossy;
                // keep 100ns units but scale down to keep numbers sane:
                const unsigned long long scale = 10000; // 100ns -> 1ms units
                ps.user_ticks = to_ull(ut) / scale;
                ps.system_ticks = to_ull(st) / scale;
            }
            PROCESS_MEMORY_COUNTERS pmc;
            pmc.cb = sizeof(pmc);
            if (GetProcessMemoryInfo(h, &pmc, sizeof(pmc)))
                ps.resident_bytes = pmc.WorkingSetSize;
            CloseHandle(h);
            any = true;
        }
        // Processes we cannot open are skipped (permission-bound); the list is
        // still usable for contention analysis.
        out.processes.push_back(std::move(ps));
    } while (Process32NextW(snap, &pe));
    CloseHandle(snap);
    out.ok = any;
    if (!any) out.error = "no processes could be opened";
    return out;
}
// ---------- read-only file mapping ----------
// Windows file mapping is unimplemented (D11). Report it as unavailable.
MapResult map_file_readonly(const std::string& path, MapAdvice) {
    MapResult out;
    out.error = "unavailable: file mapping is not implemented on Windows yet (" + path + ")";
    return out;
}

void unmap_file(MappedFile& f) { f = MappedFile{}; }
void evict_file_cache(const std::string&) {}   // M7.5: a hint, no equivalent used here
void release_mapped_range(const MappedFile&, const void*, std::uint64_t) {}   // M7.11: a hint; no mapping on this platform
void evict_file_range(const std::string&, std::uint64_t, std::uint64_t) {}    // M7.11: a hint
void release_mapped_pages(const MappedFile&) {}
// M9.3: not implemented on this platform (no file mapping yet); reported as unavailable, never faked.
bool advise_mapped_range(const MappedFile&, const void*, std::uint64_t, MapAdvice, std::string& error) { error = "unavailable: file mapping is not implemented on Windows yet"; return false; }
void prefetch_mapped(const MappedFile&, const void* const*, int, std::uint64_t) {}   // a hint
bool mapped_resident(const void*, std::uint64_t, bool& known) { known = false; return false; }
bool open_random_reader(const std::string&, RandomReader&, std::string& error) { error = "unavailable: open_random_reader is not implemented on this platform"; return false; }
void close_random_reader(RandomReader& r) { r.handle = nullptr; }
bool read_at(const RandomReader&, std::uint64_t, void*, std::size_t, std::string& error) { error = "unavailable: read_at is not implemented on this platform"; return false; }
void prefetch_at(const RandomReader&, const std::uint64_t*, int, std::uint64_t) {}   // a hint
FaultCounts process_faults() { FaultCounts out; out.error = "unavailable: process_faults is not implemented on this platform"; return out; }
FaultCounts thread_faults() { FaultCounts out; out.error = "unavailable: thread_faults is not implemented on this platform"; return out; }
CpuTime cpu_time() { CpuTime out; out.error = "unavailable: cpu_time is not implemented on this platform"; return out; }
   // M7.5: a hint; this platform's reads go through a plain read into memory (no mapping to release)

LockResult lock_memory(void* ptr, std::size_t bytes) {
    LockResult out;
    if (!ptr || bytes == 0) {
        out.error = "null pointer or zero size";
        return out;
    }
    if (VirtualLock(ptr, (SIZE_T)bytes)) {
        out.ok = true;
        return out;
    }
    out.error = "VirtualLock failed: " + last_error();
    return out;
}

void unlock_memory(void* ptr, std::size_t bytes) {
    if (ptr && bytes) VirtualUnlock(ptr, (SIZE_T)bytes);
}

MemlockLimit memlock_limit() {
    MemlockLimit out;
    out.ok = false;
    out.note = "not applicable on Windows: no memlock rlimit; VirtualLock is governed by the working-set quota";
    out.bytes = -1;
    return out;
}

namespace {

HANDLE open_direct(const std::string& path, DWORD creation, DWORD access) {
    return CreateFileW(to_wide(path).c_str(), access, 0, nullptr, creation,
                       FILE_FLAG_NO_BUFFERING | FILE_ATTRIBUTE_NORMAL, nullptr);
}

} // namespace

bool direct_open_write(const std::string& path, DirectIoFile& f, std::string& error) {
    HANDLE h = open_direct(path, CREATE_ALWAYS, GENERIC_WRITE);
    if (h == INVALID_HANDLE_VALUE) {
        error = "CreateFile (unbuffered write) failed: " + last_error();
        return false;
    }
    f.handle = h;
    f.pos = 0;
    error.clear();
    return true;
}

bool direct_open_read(const std::string& path, DirectIoFile& f, std::string& error) {
    HANDLE h = open_direct(path, OPEN_EXISTING, GENERIC_READ);
    if (h == INVALID_HANDLE_VALUE) {
        error = "CreateFile (unbuffered read) failed: " + last_error();
        return false;
    }
    f.handle = h;
    f.pos = 0;
    error.clear();
    return true;
}

bool direct_seek(DirectIoFile& f, unsigned long long offset, std::string& error) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)offset;
    DWORD move = SetFilePointerEx((HANDLE)f.handle, li, nullptr, FILE_BEGIN);
    if (!move) {
        error = "SetFilePointerEx failed: " + last_error();
        return false;
    }
    f.pos = offset;
    error.clear();
    return true;
}

bool direct_read(DirectIoFile& f, void* buf, std::size_t bytes,
                 std::size_t& read_bytes, std::string& error) {
    read_bytes = 0;
    DWORD got = 0;
    if (!ReadFile((HANDLE)f.handle, buf, (DWORD)bytes, &got, nullptr)) {
        error = "ReadFile failed: " + last_error();
        return false;
    }
    read_bytes = got;
    f.pos += got;
    error.clear();
    return true;
}

bool direct_write(DirectIoFile& f, const void* buf, std::size_t bytes,
                  std::string& error) {
    DWORD put = 0;
    if (!WriteFile((HANDLE)f.handle, buf, (DWORD)bytes, &put, nullptr)) {
        error = "WriteFile failed: " + last_error();
        return false;
    }
    if (put != bytes) {
        error = "short write: " + std::to_string(put) + " of " + std::to_string(bytes);
        return false;
    }
    f.pos += bytes;
    error.clear();
    return true;
}

bool direct_flush(DirectIoFile& f, std::string& error) {
    if (!FlushFileBuffers((HANDLE)f.handle)) {
        error = "FlushFileBuffers failed: " + last_error();
        return false;
    }
    error.clear();
    return true;
}

void direct_close(DirectIoFile& f) {
    if (f.handle) CloseHandle((HANDLE)f.handle);
    f.handle = nullptr;
    f.pos = 0;
}

std::string compiler_version_string() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER) + " (" + __DATE__ + ")";
#else
    return "unknown compiler";
#endif
}

OsInfo os_info() {
    OsInfo out;
    // RtlGetVersion via ntdll: the version-info macros lie under manifests;
    // the native API does not.
    typedef LONG (NTAPI *RtlGetVersionFn)(PRTL_OSVERSIONINFOW);
    HMODULE ntdll = LoadLibraryW(L"ntdll.dll");
    if (!ntdll) {
        out.error = "ntdll.dll unavailable: " + last_error();
        return out;
    }
    RtlGetVersionFn fn = (RtlGetVersionFn)(void*)GetProcAddress(ntdll, "RtlGetVersion");
    if (!fn) {
        out.error = "RtlGetVersion symbol missing";
        FreeLibrary(ntdll);
        return out;
    }
    RTL_OSVERSIONINFOW vi;
    vi.dwOSVersionInfoSize = sizeof(vi);
    if (fn(&vi) != 0) {
        out.error = "RtlGetVersion failed";
        FreeLibrary(ntdll);
        return out;
    }
    FreeLibrary(ntdll);
    out.ok = true;
    out.name = "Windows";
    out.version = std::to_string(vi.dwBuildNumber);
    out.pretty = std::string(vi.dwBuildNumber >= 22000 ? "Windows 11" : "Windows 10")
                 + " (build " + std::to_string(vi.dwBuildNumber) + ")";
    return out;
}

} // namespace maavo::platform
