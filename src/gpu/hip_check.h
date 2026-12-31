#pragma once
// Error handling for the host-side GPU runtime (src/gpu). Only src/gpu, src/models
// and src/tools may include HIP headers (docs/spec/engine_architecture.md section 2).
// Standard headers first: the HIP headers define __noinline__ as a macro, which
// breaks libstdc++ headers included after them.
#include <stdexcept>
#include <string>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

namespace maavo::gpu {

struct HipError : std::runtime_error {
    hipError_t code;
    HipError(hipError_t c, const std::string& what) : std::runtime_error(what), code(c) {}
};

[[noreturn]] inline void throw_hip(hipError_t e, const char* expr, const char* file, int line) {
    throw HipError(e, std::string("HIP error ") + hipGetErrorName(e) + " (" + hipGetErrorString(e) +
                          ") in " + expr + " at " + file + ":" + std::to_string(line));
}

} // namespace maavo::gpu

// Throws maavo::gpu::HipError on failure. No silent fallbacks (plan rule 7).
#define MAAVO_HIP(call)                                                            \
    do {                                                                           \
        hipError_t maavo_e_ = (call);                                              \
        if (maavo_e_ != hipSuccess) ::maavo::gpu::throw_hip(maavo_e_, #call, __FILE__, __LINE__); \
    } while (0)
