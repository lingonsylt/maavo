// The matrices S of the GDN blocks, which a window pass leaves behind as the factors of its tokens (decode_params.h, kFactors)
#include <hip/hip_runtime.h>

#include "decode_params.h"

using namespace maavo_pk;

// A workgroup per head. The steps of a decode pass (decode_gdn.h, gdn_quarter): the same operations in the same order, so the same bits.
extern "C" __global__ __launch_bounds__(128) void gdn_fold(PFoldJob A) {
#pragma clang fp contract(off)
    __shared__ float s_key[kFactors][kGH], s_delta[kFactors][kGH], s_decay[kFactors];
    const int block = blockIdx.x / kNV, head = blockIdx.x % kNV, c = threadIdx.x, steps = A.to - A.from;
    for (int r = 0; r < steps; ++r) {
        const float* f = A.F + ((size_t)block * kFactors + (unsigned)(A.from + r) % kFactors) * kFSlot;
        s_key[r][c] = f[head % kKeyHeads * kGH + spread_at(c)];
        s_delta[r][c] = f[kFDelta + head * kGH + c];
        if (c == 0) s_decay[r] = f[kFDecay + head];
    }
    const int row = (head * kGH + c) * kGH;
    const float4* const in = reinterpret_cast<const float4*>(A.S + (size_t)block * kSSlot + row);
    float s[kGH];
#pragma unroll
    for (int i = 0; i < kGH; i += 4) {
        const float4 v = in[i / 4];
        s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w;
    }
    __syncthreads();
    for (int r = 0; r < steps; ++r) {
        const float delta = s_delta[r][c], decay = s_decay[r];
#pragma unroll
        for (int i = 0; i < kGH; ++i) s[i] = __builtin_fmaf(s_key[r][i], delta, s[i] * decay);
    }
    float4* const out = reinterpret_cast<float4*>(A.out_S + block * A.out_S_step + row);
#pragma unroll
    for (int i = 0; i < kGH; i += 4) out[i / 4] = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
    if (!A.out_conv) return;
    constexpr int kShare = kCSlot / (kNV * kGH);   // floats per thread
#pragma unroll
    for (int i = 0; i < kShare; ++i) {
        const int at = (head * kGH + c) * kShare + i;
        A.out_conv[block * A.out_conv_step + at] = A.conv[block * A.conv_step + at];
    }
}
