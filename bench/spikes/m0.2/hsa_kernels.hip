// M0.2 task 7: kernels for the raw HSA/AQL dispatch test. Compiled to an unbundled ELF
// code object (hipcc --genco --no-gpu-bundle-output) that is loaded with
// hsa_code_object_reader_create_from_memory. Fixed block size 256 and no blockDim/gridDim use,
// so the kernels need no hidden kernel arguments from the dispatch.
#include <hip/hip_runtime.h>

extern "C" {
__global__ void __launch_bounds__(256) h_empty() {}

__global__ void __launch_bounds__(256) h_tiny(const float* __restrict__ in, float* __restrict__ out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = in[i] + 1.0f;
}
}
