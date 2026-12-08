#pragma once
// HIP runtime loaded at run time through function pointers resolved from the
// platform's dynamic-library loader. Doctor never links against HIP, so a
// matching binary can run without the HIP development headers.
// Only stable C API calls are used; hipDeviceProp_t is intentionally never
// read (its layout changes between versions).
#include <cstddef>
#include <string>
#include <vector>

namespace maavo {

// HIP enum values mirror the long-stable CUDA-style numbering HIP kept.
// Sanity-check against the first target run; if a value disagrees with the
// installed ROCm headers, the doctor output flags it.
namespace hip {
constexpr int WARP_SIZE = 10;
constexpr int MAX_REGISTERS_PER_BLOCK = 12;
constexpr int CLOCK_RATE_KHZ = 13;
constexpr int MEMORY_CLOCK_RATE_KHZ = 36;
constexpr int GLOBAL_MEMORY_BUS_WIDTH_BITS = 37;
constexpr int MULTIPROCESSOR_COUNT = 16;
constexpr int INTEGRATED = 18;

// hipMemcpyKind
constexpr int MEMCOPY_HOST_TO_HOST = 0;
constexpr int MEMCOPY_HOST_TO_DEVICE = 1;
constexpr int MEMCOPY_DEVICE_TO_HOST = 2;
constexpr int MEMCOPY_DEVICE_TO_DEVICE = 3;
constexpr int MEMCOPY_DEFAULT = 4;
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

// Minimal hipError_t -> name mapping for the codes doctor may observe.
const char* hip_error_name(int code);

} // namespace maavo
