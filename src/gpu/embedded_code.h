#pragma once
// A code object that is part of the binary (cmake/maavo_gpu.cmake). No HIP: the generated files include only this.
#include <cstddef>

namespace maavo::gpu {

struct EmbeddedCode {
    const char* name;            // e.g. "gemv_q8_0"
    const unsigned char* data;
    std::size_t size;
};

} // namespace maavo::gpu
