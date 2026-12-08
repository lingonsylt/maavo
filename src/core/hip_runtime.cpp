#include "core/hip_runtime.h"

namespace maavo {

namespace {

template <typename Fn>
bool resolve(SymbolLookupFn symbol_fn, void* lib, const char* name, Fn& slot) {
    void* sym = symbol_fn(lib, name);
    if (!sym) return false;
    slot = reinterpret_cast<Fn>(sym);
    return true;
}

} // namespace

bool hip_load(LibraryLoadFn load_fn, SymbolLookupFn symbol_fn,
              HipFunctions& out, std::string& error, std::vector<std::string>& missing) {
    out = HipFunctions();
    missing.clear();
    error.clear();
    if (!load_fn || !symbol_fn) {
        error = "HIP runtime not found: no platform loader provided";
        return false;
    }
    void* lib = load_fn("libamdhip64");
    if (!lib) {
        error = "HIP runtime not found (libamdhip64 could not be loaded)";
        return false;
    }
    // Required: device enumeration. Everything else is optional but expected.
    if (!resolve(symbol_fn, lib, "hipGetDeviceCount", out.hipGetDeviceCount)) {
        error = "HIP runtime loaded but hipGetDeviceCount is missing";
        return false;
    }
    // Resolve optional symbols. The generic lambda deduces each member's
    // function-pointer type, keeping this list in sync with the struct.
    auto resolve_optional = [&](const char* name, auto& slot) {
        if (!resolve(symbol_fn, lib, name, slot)) missing.push_back(name);
    };
    resolve_optional("hipDeviceGetName", out.hipDeviceGetName);
    resolve_optional("hipDeviceGetAttribute", out.hipDeviceGetAttribute);
    resolve_optional("hipMemGetInfo", out.hipMemGetInfo);
    resolve_optional("hipHostMalloc", out.hipHostMalloc);
    resolve_optional("hipHostFree", out.hipHostFree);
    resolve_optional("hipMalloc", out.hipMalloc);
    resolve_optional("hipFree", out.hipFree);
    resolve_optional("hipMemcpy", out.hipMemcpy);
    resolve_optional("hipMemcpyAsync", out.hipMemcpyAsync);
    resolve_optional("hipStreamCreate", out.hipStreamCreate);
    resolve_optional("hipStreamSynchronize", out.hipStreamSynchronize);
    resolve_optional("hipStreamDestroy", out.hipStreamDestroy);
    resolve_optional("hipEventCreate", out.hipEventCreate);
    resolve_optional("hipEventRecord", out.hipEventRecord);
    resolve_optional("hipEventSynchronize", out.hipEventSynchronize);
    resolve_optional("hipEventElapsedTime", out.hipEventElapsedTime);
    resolve_optional("hipEventDestroy", out.hipEventDestroy);
    resolve_optional("hipRuntimeGetVersion", out.hipRuntimeGetVersion);
    resolve_optional("hipSetDevice", out.hipSetDevice);
    return true;
}

const char* hip_error_name(int code) {
    switch (code) {
        case 0: return "hipSuccess";
        case 1: return "hipErrorInvalidValue";
        case 2: return "hipErrorOutOfMemory";
        case 3: return "hipErrorNotInitialized";
        case 4: return "hipErrorDeinitialized";
        case 5: return "hipErrorProfilerDisabled";
        case 7: return "hipErrorInvalidDeviceFunction";
        case 8: return "hipErrorInvalidDevice";
        case 10: return "hipErrorInvalidConfiguration";
        case 11: return "hipErrorInvalidPitchValue";
        case 12: return "hipErrorInvalidSymbol";
        case 14: return "hipErrorInvalidDevicePointer";
        case 15: return "hipErrorInvalidMemcpyDirection";
        case 16: return "hipErrorApiFailureBase";
        case 200: return "hipErrorNoDevice";
        case 201: return "hipErrorInvalidContext";
        case 205: return "hipErrorMapFailed";
        case 206: return "hipErrorUnmapFailed";
        case 207: return "hipErrorArrayIsMapped";
        case 208: return "hipErrorAlreadyMapped";
        case 209: return "hipErrorNoBinaryForGpu";
        case 210: return "hipErrorAlreadyAcquired";
        case 211: return "hipErrorNotMapped";
        case 212: return "hipErrorNotMappedAsArray";
        case 213: return "hipErrorNotMappedAsPointer";
        case 214: return "hipErrorECCNotSupported";
        case 216: return "hipErrorNotSupported";
        case 217: return "hipErrorContextAlreadyCurrent";
        case 218: return "hipErrorMapFailed";
        case 219: return "hipErrorArrayIsMapped";
        case 220: return "hipErrorAlreadyAcquired";
        case 30: return "hipErrorInternalError";
        case 999: return "hipErrorUnknown";
        default: return "hipErrorUnknownCode";
    }
}

} // namespace maavo