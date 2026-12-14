#pragma once
// HIP runtime loaded at run time through function pointers resolved from the
// platform's dynamic-library loader. Doctor never links against HIP, so a
// matching binary can run without the HIP development headers.
// Only stable C API calls are used; hipDeviceProp_t is intentionally never
// read (its layout changes between versions).
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace maavo {

// hipDeviceAttribute_t values, taken from the ROCm 7.13 SDK header
// (hip/hip_runtime_api.h, the Linux SDK) in task 0.2c.
// The old CUDA-style numbers used before were wrong (MULTIPROCESSOR_COUNT=16
// is hipDeviceAttributeIntegrated in HIP). The runtime on this machine is
// 7.18; the enum has been append-only across 7.x, but doctor still prints
// the CU count next to the KFD value so a mismatch would be visible.
namespace hip {
constexpr int ATTR_CLOCK_RATE_KHZ = 5;
constexpr int ATTR_INTEGRATED = 16;
constexpr int ATTR_MEMORY_BUS_WIDTH_BITS = 59;
constexpr int ATTR_MEMORY_CLOCK_RATE_KHZ = 60;
constexpr int ATTR_MULTIPROCESSOR_COUNT = 63;
constexpr int ATTR_PCI_BUS_ID = 67;
constexpr int ATTR_PCI_DEVICE_ID = 68;    // PCI device (slot) number on the bus
constexpr int ATTR_PCI_DOMAIN_ID = 69;
constexpr int ATTR_WARP_SIZE = 87;

// hipMemcpyKind
constexpr int MEMCOPY_HOST_TO_HOST = 0;
constexpr int MEMCOPY_HOST_TO_DEVICE = 1;
constexpr int MEMCOPY_DEVICE_TO_HOST = 2;
constexpr int MEMCOPY_DEVICE_TO_DEVICE = 3;
constexpr int MEMCOPY_DEFAULT = 4;

constexpr int HOST_MALLOC_DEFAULT = 0;
constexpr int HOST_REGISTER_DEFAULT = 0;
} // namespace hip

struct HipFunctions {
    // hipError_t hipGetDeviceCount(int*)
    int (*hipGetDeviceCount)(int*) = nullptr;
    // hipError_t hipDeviceGetName(char*, int, int)
    int (*hipDeviceGetName)(char*, int, int) = nullptr;
    // hipError_t hipDeviceGetAttribute(int*, int, int)
    int (*hipDeviceGetAttribute)(int*, int, int) = nullptr;
    // hipError_t hipMemGetInfo(size_t*, size_t*)
    int (*hipMemGetInfo)(std::size_t*, std::size_t*) = nullptr;
    // hipError_t hipHostMalloc(void**, size_t, unsigned int)
    int (*hipHostMalloc)(void**, std::size_t, unsigned int) = nullptr;
    // hipError_t hipHostFree(void*)
    int (*hipHostFree)(void*) = nullptr;
    // hipError_t hipMalloc(void**, size_t)
    int (*hipMalloc)(void**, std::size_t) = nullptr;
    // hipError_t hipFree(void*)
    int (*hipFree)(void*) = nullptr;
    // hipError_t hipMemcpy(void*, const void*, size_t, int)
    int (*hipMemcpy)(void*, const void*, std::size_t, int) = nullptr;
    // hipError_t hipMemcpyAsync(void*, const void*, size_t, int, hipStream_t)
    int (*hipMemcpyAsync)(void*, const void*, std::size_t, int, void*) = nullptr;
    // hipError_t hipStreamCreate(hipStream_t*)
    int (*hipStreamCreate)(void**) = nullptr;
    // hipError_t hipStreamSynchronize(hipStream_t)
    int (*hipStreamSynchronize)(void*) = nullptr;
    // hipError_t hipStreamDestroy(hipStream_t)
    int (*hipStreamDestroy)(void*) = nullptr;
    // hipError_t hipEventCreate(hipEvent_t*)
    int (*hipEventCreate)(void**) = nullptr;
    // hipError_t hipEventRecord(hipEvent_t, hipStream_t)
    int (*hipEventRecord)(void*, void*) = nullptr;
    // hipError_t hipEventSynchronize(hipEvent_t)
    int (*hipEventSynchronize)(void*) = nullptr;
    // hipError_t hipEventElapsedTime(float*, hipEvent_t, hipEvent_t)
    int (*hipEventElapsedTime)(float*, void*, void*) = nullptr;
    // hipError_t hipEventDestroy(hipEvent_t)
    int (*hipEventDestroy)(void*) = nullptr;
    // hipError_t hipRuntimeGetVersion(int*)
    int (*hipRuntimeGetVersion)(int*) = nullptr;
    // hipError_t hipSetDevice(int)
    int (*hipSetDevice)(int) = nullptr;
    // hipError_t hipHostRegister(void*, size_t, unsigned int)
    int (*hipHostRegister)(void*, std::size_t, unsigned int) = nullptr;
    // hipError_t hipHostUnregister(void*)
    int (*hipHostUnregister)(void*) = nullptr;
    // const char* hipGetErrorString(hipError_t)
    const char* (*hipGetErrorString)(int) = nullptr;
};

// Loader signatures injected by the platform layer (LoadLibrary/dlopen and
// GetProcAddress/dlsym equivalents). Kept as plain function pointers so the
// core stays free of OS headers.
using LibraryLoadFn = void* (*)(const char*);
using SymbolLookupFn = void* (*)(void*, const char*);

// Loads the HIP runtime and resolves the functions above.
// - Library missing -> returns false, error "HIP runtime not found" (+ path).
// - Library present but hipGetDeviceCount unresolved -> false with reason.
// - Individual optional functions may remain nullptr; check before use.
// Returns the list of symbols that could not be resolved in `missing`.
bool hip_load(LibraryLoadFn load_fn, SymbolLookupFn symbol_fn,
              HipFunctions& out, std::string& error, std::vector<std::string>& missing);

// ---------- library search (task 0.2c) ----------
// Search order: --hip-lib, env MAAVO_HIP_LIB, default dlopen names, then the
// candidate paths from config/doctor.json. An explicit source (--hip-lib or
// the env var) is "strict": if it fails, the search stops there and reports
// the failure instead of quietly loading some other copy.
struct HipCandidate {
    std::string path;     // path or soname
    std::string origin;   // "--hip-lib", "MAAVO_HIP_LIB", "default name", "config"
    bool strict = false;
};
struct HipLoadAttempt {
    HipCandidate candidate;
    bool ok = false;
    std::string error;    // why it failed
};
struct HipLoadReport {
    bool loaded = false;
    HipCandidate used;            // valid when loaded
    std::string resolved_path;    // where the loader says the library really is
    std::vector<HipLoadAttempt> attempts; // every path tried, in order
    std::string summary() const;  // "loaded X from Y" or every path + reason
};
// Builds the ordered, tilde-expanded candidate list. `home` is the user's
// home directory for "~/" expansion ("" leaves "~" entries failing loudly).
std::vector<HipCandidate> build_hip_candidates(
    const std::string& cli_path, const std::string& env_path,
    const std::vector<std::string>& default_names,
    const std::vector<std::string>& config_paths, const std::string& home);

struct HipLibraryOps {
    std::function<void*(const std::string& path, std::string& error)> open;
    std::function<void*(void* lib, const char* name)> symbol;
    std::function<void(void* lib)> close;
    std::function<std::string(void* lib)> path_of;   // optional
};
// Tries the candidates in order; the first library that opens AND exports
// hipGetDeviceCount wins. `report` always lists every attempt.
bool hip_load_search(const std::vector<HipCandidate>& candidates, const HipLibraryOps& ops,
                     HipFunctions& out, HipLoadReport& report,
                     std::vector<std::string>& missing);

// hipRuntimeGetVersion integer -> "7.18.26473" (major*10^7 + minor*10^5 + patch).
std::string decode_hip_version(int v);

// Minimal hipError_t -> name mapping for the codes doctor may observe.
const char* hip_error_name(int code);

} // namespace maavo
