// Trivial vector-add HIP kernel for the gfx1101 toolchain check
// (Task 0.2, step 7). COMPILE ONLY: this file is built into an object
// file to prove the HIP toolchain produces gfx1101 code. The object is
// never linked into a runnable program by the build, and nothing here
// is ever executed as part of the check.
#include <hip/hip_runtime.h>

__global__ void vector_add_kernel(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// Host-side launcher kept so the file exercises the full HIP compile
// path. Not executed by the toolchain check.
extern "C" int vector_add_launch(const float* a, const float* b, float* out, int n) {
    const int blocks = (n + 255) / 256;
    vector_add_kernel<<<blocks, 256>>>(a, b, out, n);
    return 0;
}
