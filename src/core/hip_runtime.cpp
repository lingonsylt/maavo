#include "core/hip_runtime.h"

#include <cstdio>

namespace maavo {

namespace {

template <typename Fn>
bool resolve(const std::function<void*(const char*)>& lookup, const char* name, Fn& slot) {
    void* sym = lookup(name);
    if (!sym) return false;
    slot = reinterpret_cast<Fn>(sym);
    return true;
}

// Resolves every function from an already opened library.
bool resolve_all(const std::function<void*(const char*)>& lookup, HipFunctions& out,
                 std::string& error, std::vector<std::string>& missing) {
    // Required: device enumeration. Everything else is optional but expected.
    if (!resolve(lookup, "hipGetDeviceCount", out.hipGetDeviceCount)) {
        error = "HIP runtime loaded but hipGetDeviceCount is missing";
        return false;
    }
    // The generic lambda deduces each member's function-pointer type, keeping
    // this list in sync with the struct.
    auto opt = [&](const char* name, auto& slot) {
        if (!resolve(lookup, name, slot)) missing.push_back(name);
    };
    opt("hipDeviceGetName", out.hipDeviceGetName);
    opt("hipDeviceGetAttribute", out.hipDeviceGetAttribute);
    opt("hipMemGetInfo", out.hipMemGetInfo);
    opt("hipHostMalloc", out.hipHostMalloc);
    opt("hipHostFree", out.hipHostFree);
    opt("hipMalloc", out.hipMalloc);
    opt("hipFree", out.hipFree);
    opt("hipMemcpy", out.hipMemcpy);
    opt("hipMemcpyAsync", out.hipMemcpyAsync);
    opt("hipStreamCreate", out.hipStreamCreate);
    opt("hipStreamSynchronize", out.hipStreamSynchronize);
    opt("hipStreamDestroy", out.hipStreamDestroy);
    opt("hipEventCreate", out.hipEventCreate);
    opt("hipEventRecord", out.hipEventRecord);
    opt("hipEventSynchronize", out.hipEventSynchronize);
    opt("hipEventElapsedTime", out.hipEventElapsedTime);
    opt("hipEventDestroy", out.hipEventDestroy);
    opt("hipRuntimeGetVersion", out.hipRuntimeGetVersion);
    opt("hipSetDevice", out.hipSetDevice);
    opt("hipHostRegister", out.hipHostRegister);
    opt("hipHostUnregister", out.hipHostUnregister);
    opt("hipGetErrorString", out.hipGetErrorString);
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
    return resolve_all([&](const char* n) { return symbol_fn(lib, n); }, out, error, missing);
}

std::string HipLoadReport::summary() const {
    std::string s;
    if (loaded) {
        s = "loaded '" + used.path + "' (from " + used.origin + ")";
        if (!resolved_path.empty()) s += ", resolved to " + resolved_path;
        if (attempts.size() > 1) {
            s += "; earlier attempts failed:";
            for (const HipLoadAttempt& a : attempts)
                if (!a.ok) s += " [" + a.candidate.origin + " '" + a.candidate.path + "': " + a.error + "]";
        }
        return s;
    }
    if (attempts.empty()) return "no candidate libraries to try";
    s = "not loaded; tried:";
    for (const HipLoadAttempt& a : attempts)
        s += " [" + a.candidate.origin + " '" + a.candidate.path + "': " + a.error + "]";
    return s;
}

std::vector<HipCandidate> build_hip_candidates(
    const std::string& cli_path, const std::string& env_path,
    const std::vector<std::string>& default_names,
    const std::vector<std::string>& config_paths, const std::string& home) {
    auto expand = [&](const std::string& p) {
        if (p == "~" || p.compare(0, 2, "~/") == 0) {
            if (home.empty()) return p; // stays "~..." and fails loudly
            return home + p.substr(1);
        }
        return p;
    };
    std::vector<HipCandidate> out;
    if (!cli_path.empty()) out.push_back({expand(cli_path), "--hip-lib", true});
    if (!env_path.empty()) out.push_back({expand(env_path), "MAAVO_HIP_LIB", true});
    for (const std::string& n : default_names) out.push_back({n, "default name", false});
    for (const std::string& p : config_paths) out.push_back({expand(p), "config/doctor.json", false});
    return out;
}

bool hip_load_search(const std::vector<HipCandidate>& candidates, const HipLibraryOps& ops,
                     HipFunctions& out, HipLoadReport& report,
                     std::vector<std::string>& missing) {
    out = HipFunctions();
    missing.clear();
    report = HipLoadReport();
    if (!ops.open || !ops.symbol) {
        HipLoadAttempt a;
        a.error = "no platform loader provided";
        report.attempts.push_back(a);
        return false;
    }
    for (const HipCandidate& c : candidates) {
        HipLoadAttempt att;
        att.candidate = c;
        std::string err;
        void* lib = ops.open(c.path, err);
        if (!lib) {
            att.error = err.empty() ? std::string("open failed (no error text)") : err;
            report.attempts.push_back(att);
            if (c.strict) return false;
            continue;
        }
        HipFunctions fns;
        std::vector<std::string> miss;
        std::string load_err;
        if (!resolve_all([&](const char* n) { return ops.symbol(lib, n); }, fns, load_err, miss)) {
            att.error = "opened but unusable: " + load_err;
            report.attempts.push_back(att);
            if (ops.close) ops.close(lib);
            if (c.strict) return false;
            continue;
        }
        att.ok = true;
        report.attempts.push_back(att);
        report.loaded = true;
        report.used = c;
        if (ops.path_of) report.resolved_path = ops.path_of(lib);
        out = fns;
        missing = miss;
        return true;
    }
    return false;
}

std::string decode_hip_version(int v) {
    if (v < 0) return std::string();
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%d.%d.%d", v / 10000000, (v / 100000) % 100, v % 100000);
    return buf;
}

const char* hip_error_name(int code) {
    // Names and values from the ROCm 7.13 header (hip_runtime_api.h).
    switch (code) {
        case 0: return "hipSuccess";
        case 1: return "hipErrorInvalidValue";
        case 2: return "hipErrorOutOfMemory";
        case 3: return "hipErrorNotInitialized";
        case 4: return "hipErrorDeinitialized";
        case 5: return "hipErrorProfilerDisabled";
        case 6: return "hipErrorProfilerNotInitialized";
        case 7: return "hipErrorProfilerAlreadyStarted";
        case 8: return "hipErrorProfilerAlreadyStopped";
        case 9: return "hipErrorInvalidConfiguration";
        case 12: return "hipErrorInvalidPitchValue";
        case 13: return "hipErrorInvalidSymbol";
        case 17: return "hipErrorInvalidDevicePointer";
        case 21: return "hipErrorInvalidMemcpyDirection";
        case 35: return "hipErrorInsufficientDriver";
        case 52: return "hipErrorMissingConfiguration";
        case 53: return "hipErrorPriorLaunchFailure";
        case 98: return "hipErrorInvalidDeviceFunction";
        case 100: return "hipErrorNoDevice";
        case 101: return "hipErrorInvalidDevice";
        case 200: return "hipErrorInvalidImage";
        case 201: return "hipErrorInvalidContext";
        case 202: return "hipErrorContextAlreadyCurrent";
        case 205: return "hipErrorMapFailed";
        case 206: return "hipErrorUnmapFailed";
        case 207: return "hipErrorArrayIsMapped";
        case 208: return "hipErrorAlreadyMapped";
        case 209: return "hipErrorNoBinaryForGpu";
        case 210: return "hipErrorAlreadyAcquired";
        case 211: return "hipErrorNotMapped";
        case 212: return "hipErrorNotMappedAsArray";
        case 213: return "hipErrorNotMappedAsPointer";
        case 214: return "hipErrorECCNotCorrectable";
        case 215: return "hipErrorUnsupportedLimit";
        case 216: return "hipErrorContextAlreadyInUse";
        case 217: return "hipErrorPeerAccessUnsupported";
        case 218: return "hipErrorInvalidKernelFile";
        case 219: return "hipErrorInvalidGraphicsContext";
        case 300: return "hipErrorInvalidSource";
        case 301: return "hipErrorFileNotFound";
        case 302: return "hipErrorSharedObjectSymbolNotFound";
        case 303: return "hipErrorSharedObjectInitFailed";
        case 304: return "hipErrorOperatingSystem";
        case 400: return "hipErrorInvalidHandle";
        case 401: return "hipErrorIllegalState";
        case 500: return "hipErrorNotFound";
        case 600: return "hipErrorNotReady";
        case 700: return "hipErrorIllegalAddress";
        case 701: return "hipErrorLaunchOutOfResources";
        case 702: return "hipErrorLaunchTimeOut";
        case 704: return "hipErrorPeerAccessAlreadyEnabled";
        case 705: return "hipErrorPeerAccessNotEnabled";
        case 708: return "hipErrorSetOnActiveProcess";
        case 709: return "hipErrorContextIsDestroyed";
        case 710: return "hipErrorAssert";
        case 712: return "hipErrorHostMemoryAlreadyRegistered";
        case 713: return "hipErrorHostMemoryNotRegistered";
        case 719: return "hipErrorLaunchFailure";
        case 720: return "hipErrorCooperativeLaunchTooLarge";
        case 801: return "hipErrorNotSupported";
        case 999: return "hipErrorUnknown";
        case 1052: return "hipErrorRuntimeMemory";
        case 1053: return "hipErrorRuntimeOther";
        default: return "hipErrorUnknownCode";
    }
}

} // namespace maavo
