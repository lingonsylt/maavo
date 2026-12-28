#pragma once
// Launcher for the non-GEMV device ops (src/models/qwen4/kernels/ops.hip, M2.2). Kernel parameter types must match the
// device signatures exactly (pointers as pointers, int as int, float as float).
#include <cstdint>
#include <string>
#include <unordered_map>

#include "gpu/module.h"

namespace maavo::gpu {

class OpsLauncher {
public:
    explicit OpsLauncher(const char* object = "ops") : mod_(object) {}   // M12.1: `object`: another code object with ops of the same launch form

    template <class... A>
    void launch(const char* kernel, unsigned grid, unsigned block, hipStream_t s, A... a) const {
        void* argv[sizeof...(A) ? sizeof...(A) : 1] = {static_cast<void*>(&a)...};
        MAAVO_HIP(hipModuleLaunchKernel(fn(kernel), grid, 1, 1, block, 1, 1, 0, s, argv, nullptr));
        ++launches;
    }
    mutable std::uint64_t launches = 0;   // number of launches through this object

private:
    hipFunction_t fn(const char* k) const {
        auto it = cache_.find(k);
        if (it != cache_.end()) return it->second;
        hipFunction_t f = mod_.function(k);
        cache_.emplace(k, f);
        return f;
    }
    Module mod_;
    mutable std::unordered_map<std::string, hipFunction_t> cache_;
};

} // namespace maavo::gpu
