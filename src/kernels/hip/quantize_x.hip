// Activation quantization for the integer GEMV paths: F32 x[n][cols] -> two int8 terms per 32-block (M2.4).
//   term 0 (hi): d1 = amax/127 (F32), q1 = rint(x * (127/amax))
//   term 1 (lo): r = x - q1*d1 (F32, product rounded first), d2 = rmax/127, q2 = rint(r * (127/rmax))
// plus, for each term, the sums of q over each 16-element half. Term t of token n goes to virtual token 2n+t
// of xq / xm (see gemv_common.h). terms == 1 writes only the hi term. The arithmetic (quant_block8 in
// gemv_common.h) is bit for bit that of roundtrip_maavo2 in src/cpu/ref/ops.cpp (maavo-ref --emulate-maavo-quant2).
// In the real decode loop this is fused into the kernel that produces x (RMSNorm etc.); it is a
// separate kernel here so its cost can be measured on its own.
#include "gemv_common.h"

using namespace maavo_dev;

// One 8-lane group per 32-element block; each lane quantizes 4 elements. grid-stride loop.
extern "C" __global__ __launch_bounds__(256) void quantize_x(const float* __restrict__ x, int8_t* __restrict__ xq,
                                                             XMeta* __restrict__ xm, int cols, int ntok, int terms) {
    const int nblk = cols >> 5;
    const long long total = (long long)nblk * ntok;
    const int lane8 = threadIdx.x & 7;
    long long g = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const long long stride = ((long long)gridDim.x * blockDim.x) >> 3;
    for (; g < total; g += stride) {
        const long long n = g / nblk, b = g % nblk;
        const float4 v = *reinterpret_cast<const float4*>(x + n * cols + b * 32 + lane8 * 4);
        const QBlock q = quant_block8(v, terms);
        const long long vt = n * 2;   // virtual token of the hi term
        *reinterpret_cast<unsigned*>(xq + vt * cols + b * 32 + lane8 * 4) = q.pk[0];
        if (lane8 == 0) xm[vt * nblk + b] = q.m[0];
        if (terms < 2) continue;
        *reinterpret_cast<unsigned*>(xq + (vt + 1) * cols + b * 32 + lane8 * 4) = q.pk[1];
        if (lane8 == 0) xm[(vt + 1) * nblk + b] = q.m[1];
    }
}
