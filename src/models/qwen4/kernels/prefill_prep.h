#pragma once
// Sums over a workgroup, and what the batched prefill does with the queries, keys and values of a QSA block before the attention: norms, rotary positions, the KV cache. For prefill_ops.hip and
// prefill_image.hip, which differ in the rotary positions only.
#include "kernels/hip/kv_guard.h"
#include "kernels/hip/prefill_common.h"
#include "prefill_params.h"

namespace pf {

using maavo_pf::row16;
using maavo_pf::row32;

__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}
__device__ __forceinline__ float rms_block(float v, float w, int n, float eps, float* sh) {   // threads >= n must pass v = 0
    const float sq = block_sum(v * v, sh);
    return v * (1.0f / sqrtf(sq / (float)n + eps)) * w;
}
__device__ __forceinline__ void rope_lds(float* xs, int n_rot, int pos, float theta_scale) {   // NeoX partial rope, the angles by repeated multiplication (as ops.hip)
    const int t = threadIdx.x;
    if (t < n_rot / 2) {
        float theta = (float)pos;
        for (int k = 0; k < t; ++k) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = xs[t], x1 = xs[t + n_rot / 2];
        xs[t] = x0 * cs - x1 * sn;
        xs[t + n_rot / 2] = x0 * sn + x1 * cs;
    }
}

// grid = (23, T), block 256: the 16 query heads, the 2 groups of keys and values, the 4 heads of indexer queries, the raw indexer key. Token t stands at position pos0 + t; pos_of: position -> rotary
// position of this thread. kv_only: the caches only.
template <class Pos>
__device__ __forceinline__ void qsa_prep(const float* Qf, const float* Kp, const float* Vp, const float* Ik, const float* Iq, const float* qn, const float* kn, const float* iqn, float* Qn, float* IQn,
                                         f16* Kc, f16* Vc, f16* idxraw, int pos0, float theta_scale, int n_rot, float eps, int kv_only, f16* Ks, f16* Vs, int kv_i8, const Pos& pos_of) {
    __shared__ float xs[256], sh[32];
    const int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, pos = pos0 + t;
    if (kv_only && (b < 16 || (b >= 18 && b < 22))) return;
    if (b < 16) {
        const float v = Qf[(size_t)t * row32(8192) + b * 512 + tid];
        xs[tid] = rms_block(v, qn[tid], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos_of(pos), theta_scale);
        __syncthreads();
        Qn[(size_t)t * row32(4096) + b * 256 + tid] = xs[tid];
    } else if (b < 18) {
        const int g = b - 16;
        const float v = Kp[(size_t)t * row32(512) + g * 256 + tid];
        xs[tid] = rms_block(v, kn[tid], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos_of(pos), theta_scale);
        __syncthreads();
        if (tid == 0) KVG(1, pos);
        if (kv_i8) {   // int8 rows, one F16 scale per position and group = f16(largest magnitude / 127), as the window kernel
            const float kx = xs[tid], vx = Vp[(size_t)t * row32(512) + g * 256 + tid];
            float ka = fabsf(kx), va = fabsf(vx);
            for (int m = 16; m > 0; m >>= 1) { ka = fmaxf(ka, __shfl_xor(ka, m)); va = fmaxf(va, __shfl_xor(va, m)); }
            __syncthreads();
            if ((tid & 31) == 0) { sh[tid >> 5] = ka; sh[8 + (tid >> 5)] = va; }
            __syncthreads();
            ka = sh[0]; va = sh[8];
            for (int i = 1; i < 8; ++i) { ka = fmaxf(ka, sh[i]); va = fmaxf(va, sh[8 + i]); }
            const f16 ksf = (f16)(ka * (1.0f / 127.0f)), vsf = (f16)(va * (1.0f / 127.0f));
            const float ksc = (float)ksf, vsc = (float)vsf;
            reinterpret_cast<int8_t*>(Kc)[(size_t)pos * 512 + g * 256 + tid] = (int8_t)(ksc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(kx / ksc))) : 0.f);
            reinterpret_cast<int8_t*>(Vc)[(size_t)pos * 512 + g * 256 + tid] = (int8_t)(vsc > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(vx / vsc))) : 0.f);
            if (tid == 0) { Ks[(size_t)pos * 2 + g] = ksf; Vs[(size_t)pos * 2 + g] = vsf; }
        } else {
            Kc[(size_t)pos * 512 + g * 256 + tid] = (f16)xs[tid];
            Vc[(size_t)pos * 512 + g * 256 + tid] = (f16)Vp[(size_t)t * row32(512) + g * 256 + tid];
        }
    } else if (b < 22) {
        const int h = b - 18;
        const float v = tid < 128 ? Iq[(size_t)t * row32(512) + h * 128 + tid] : 0.f;
        const float y = rms_block(v, tid < 128 ? iqn[tid] : 0.f, 128, eps, sh);
        xs[tid] = y;
        __syncthreads();
        rope_lds(xs, n_rot, pos_of(pos), theta_scale);
        __syncthreads();
        if (tid < 128) IQn[(size_t)t * row32(512) + h * 128 + tid] = xs[tid];
    } else {
        if (tid == 0) KVG(2, pos);
        if (tid < 128) idxraw[(size_t)pos * 128 + tid] = (f16)Ik[(size_t)t * row32(128) + tid];
    }
}

// The pooled keys of the blocks of 4 positions from b0 on, all of whose keys are in the cache: mean, norm, rope at the first position of the block. grid = blocks, block 128.
template <class Pos>
__device__ __forceinline__ void qsa_pool(const f16* idxraw, f16* pooled, const float* kn, int b0, float theta_scale, int n_rot, float eps, const Pos& pos_of) {
    __shared__ float xs[128], sh[32];
    const int t = threadIdx.x, blk = b0 + blockIdx.x;
    if (t == 0) { KVG(3, blk * 4 + 3); KVG(6, blk * 4); }
    const f16* r0 = idxraw + (size_t)(blk * 4) * 128;
    float s = (float)r0[t];
    s = s + (float)r0[128 + t];
    s = s + (float)r0[256 + t];
    s = s + (float)r0[384 + t];
    const float m = s * 0.25f;
    xs[t] = rms_block(m, kn[t], 128, eps, sh);
    __syncthreads();
    rope_lds(xs, n_rot, pos_of(blk * 4), theta_scale);
    __syncthreads();
    pooled[(size_t)blk * 128 + t] = (f16)xs[t];
}

} // namespace pf
