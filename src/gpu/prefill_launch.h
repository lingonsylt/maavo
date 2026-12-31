#pragma once
// Typed launcher for the batched prefill code objects (src/models/qwen4/kernels/prefill_gemm.hip, prefill_ops.hip; M6.1). Same conventions as OpsLauncher
// (parameter types must match the device signature exactly) but with 3-D grids and a code object chosen by name.
#include <cstdint>
#include <string>
#include <unordered_map>

#include "gpu/module.h"

namespace maavo::gpu {

class PfLauncher {
public:
    explicit PfLauncher(const std::string& module) : mod_(module) {}

    template <class... A>
    void launch(const char* kernel, dim3 grid, unsigned block, hipStream_t s, A... a) const {
        void* argv[sizeof...(A) ? sizeof...(A) : 1] = {static_cast<void*>(&a)...};
        MAAVO_HIP(hipModuleLaunchKernel(fn(kernel), grid.x, grid.y, grid.z, block, 1, 1, 0, s, argv, nullptr));
        ++launches;
    }
    bool has(const char* kernel) const { return mod_.has_function(kernel); }
    const Module& module() const { return mod_; }
    mutable std::uint64_t launches = 0;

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
