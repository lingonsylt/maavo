// The batched prefill between its matrix products (docs/spec/prefill_design.md, section 3), for a chunk of T tokens of one sequence. Every kernel does for all tokens what its counterpart in ops.hip and
// in the CPU reference (src/cpu/ref/layers.cpp) does for one. Wave size 32. Every sum has a fixed order, so the results are the same in every run.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>
#include <utility>

#include "decode_params.h"
#include "kv_guard.h"
#include "prefill_common.h"
#include "prefill_params.h"
#include "prefill_prep.h"

using namespace pf;

constexpr int E = 2048, HD = 8192;

template <int M>
__device__ __forceinline__ float dpp_xm(float v) {   // the value of lane l ^ M, M < 16
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xf, 0xf, false));
}

// ---- hyper-connections (spec 3.4) --------------------------------------------------------------------------------------------------------------------------
// The residual H [T][4 streams][2048], F32. xn16 = f16(rmsnorm(H[t][s]) gamma[s]), rs [T][4] the scales of the norm. One wave per row of 2048: grid = ceil(4 T / 8).
extern "C" __global__ __launch_bounds__(256) void pf_hc_norm(const float* H, const float* gamma, f16* xn16, float eps, int nrows, float* rs) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= nrows) return;
    const int t = row >> 2, s = row & 3;
    const float* x = H + (size_t)t * HD + s * E;
    const float* gm = gamma + s * E;
    float4 xv[16], gv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) xv[j] = *reinterpret_cast<const float4*>(x + j * 128 + l * 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) gv[j] = *reinterpret_cast<const float4*>(gm + j * 128 + l * 4);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) ss += xv[j].x * xv[j].x + xv[j].y * xv[j].y + xv[j].z * xv[j].z + xv[j].w * xv[j].w;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor(ss, m);
    const float scale = 1.0f / sqrtf(ss / (float)E + eps);
    if (l == 0) rs[row] = scale;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 g = gv[j];
        f16 o[4] = {(f16)(xv[j].x * scale * g.x), (f16)(xv[j].y * scale * g.y), (f16)(xv[j].z * scale * g.z), (f16)(xv[j].w * scale * g.w)};
        *reinterpret_cast<uint2*>(xn16 + (size_t)t * HD + s * E + j * 128 + l * 4) = *reinterpret_cast<const uint2*>(o);
    }
}

// Behind the down projection: z is the sum of nsplit partial sums [T][ldz], pstride elements apart. lo16[t][k] = f16(silu(z / 4)) for k < 256, inj[t][s] = z[256 + s] / 4. grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_hc_lo(const float* z, int ldz, int nz, f16* lo16, float* inj, int nsplit, unsigned long long pstride) {
    const int t = blockIdx.x, k = threadIdx.x;
    float v = z[(size_t)t * ldz + k];
    for (int p = 1; p < nsplit; ++p) v += z[(size_t)p * pstride + (size_t)t * ldz + k];
    lo16[(size_t)t * 256 + k] = (f16)silu_f(v * 0.25f);
    if (nz > 256 && k < nz - 256) {
        float w = z[(size_t)t * ldz + 256 + k];
        for (int p = 1; p < nsplit; ++p) w += z[(size_t)p * pstride + (size_t)t * ldz + 256 + k];
        inj[t * 4 + k] = w * 0.25f;
    }
}

// H[t][s] += y[t] * 2 sigmoid(inj[t][s]). grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_combine(float* H, const float* y, const float* inj) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float yv = y[(size_t)t * E + i];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float w = sigm(inj[t * 4 + s]) * 2.0f;
            H[(size_t)t * HD + s * E + i] = yv * w + H[(size_t)t * HD + s * E + i];
        }
    }
}

// pf_combine and, in the same pass over H, the norm of the hyper-connection that follows (gamma, xn16 and rs as in pf_hc_norm). grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_combine_norm(float* H, const float* y, const float* inj, const float* gamma, f16* xn16, float* rs, float eps) {
    __shared__ float sh4[4][8];
    const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    float4 hv[4][2];
    float ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float wg = sigm(inj[t * 4 + s]) * 2.0f;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const size_t o = (size_t)t * HD + s * E + j * 1024 + tid * 4;
            const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)t * E + j * 1024 + tid * 4), h = *reinterpret_cast<const float4*>(H + o);
            const float4 r = make_float4(yv.x * wg + h.x, yv.y * wg + h.y, yv.z * wg + h.z, yv.w * wg + h.w);
            *reinterpret_cast<float4*>(H + o) = r;
            hv[s][j] = r;
            a += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor(a, m);
        ss[s] = a;
    }
    if (l == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) sh4[s][w] = ss[s];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += sh4[s][i];
        const float scale = 1.0f / sqrtf(a / (float)E + eps);
        if (tid == 0) rs[t * 4 + s] = scale;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 g = *reinterpret_cast<const float4*>(gamma + s * E + j * 1024 + tid * 4), x = hv[s][j];
            f16 o[4] = {(f16)(x.x * scale * g.x), (f16)(x.y * scale * g.y), (f16)(x.z * scale * g.z), (f16)(x.w * scale * g.w)};
            *reinterpret_cast<uint2*>(xn16 + (size_t)t * HD + s * E + j * 1024 + tid * 4) = *reinterpret_cast<const uint2*>(o);
        }
    }
}

// ---- PLE (spec 3.3) ------------------------------------------------------------------------------------------------------------------------------------------
// Engram rows [T][16][row_bytes] in IQ4_NL to F32 and BF16 [T][2048]. grid = 8 T.
extern "C" __global__ __launch_bounds__(256) void pf_engram_deq(const uint8_t* rows, int row_bytes, float* Eg, unsigned short* Ebf) {
    const int t = blockIdx.x >> 3, idx = (blockIdx.x & 7) * 256 + threadIdx.x;   // 0..2047
    const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
    const uint8_t* b = rows + ((size_t)t * 16 + h) * row_bytes + blk * 18;
    const float d = ldh(b);
    const uint8_t q = b[2 + (jj & 15)];
    const int nib = jj < 16 ? (q & 15) : (q >> 4);
    const float v = d * (float)kv_iq4nl_c[nib];
    Eg[(size_t)t * E + idx] = v;
    Ebf[(size_t)t * E + idx] = f2bf_bits(v);
}

// The gate of every stream, G = value * gate, Nn = rmsnorm(G) * nc. key [T][8192], value [T][2048]. grid = 4 T.
extern "C" __global__ __launch_bounds__(256) void pf_ple_gate(const float* key, const float* value, const float* H, const float* nk, const float* nq, const float* nc,
                                                             float eps, float* G, float* Nn) {
    __shared__ float sh[32];
    constexpr int PER = 8;
    const int t = blockIdx.x >> 2, s = blockIdx.x & 3, tid = threadIdx.x;
    float kr[PER], hr[PER];
    float sk = 0.f, sq = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = tid + 256 * m;
        kr[m] = key[(size_t)t * HD + s * E + i];
        hr[m] = H[(size_t)t * HD + s * E + i];
        sk += kr[m] * kr[m];
        sq += hr[m] * hr[m];
    }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    const float ks = 1.0f / sqrtf(sk / (float)E + eps), qs = 1.0f / sqrtf(sq / (float)E + eps);
    float dot = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = tid + 256 * m;
        const float Kn = kr[m] * ks * nk[s * E + i];
        const float Qn = hr[m] * qs * nq[s * E + i];
        dot += Kn * Qn;
    }
    dot = block_sum(dot, sh);
    const float sc = dot * (1.0f / sqrtf((float)E));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgv = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float gate = sigm(sgv * mag);
    float g[PER];
    float sg = 0.f;
    for (int m = 0; m < PER; ++m) {
        g[m] = value[(size_t)t * E + tid + 256 * m] * gate;
        sg += g[m] * g[m];
    }
    sg = block_sum(sg, sh);
    const float gs = 1.0f / sqrtf(sg / (float)E + eps);
    for (int m = 0; m < PER; ++m) {
        const int ch = s * E + tid + 256 * m;
        G[(size_t)t * HD + ch] = g[m];
        Nn[(size_t)t * HD + ch] = g[m] * gs * nc[ch];
    }
}

// H += G + silu(c), c the causal convolution of Nn with 4 taps, 3 tokens apart. hist [9][8192]: the 9 vectors in front of the chunk, oldest first. grid = (32, T).
extern "C" __global__ __launch_bounds__(256) void pf_ple_conv(float* H, const float* G, const float* Nn, const float* hist, const float* conv_w) {
    const int t = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    auto src = [&](int tt) -> float { return tt >= 0 ? Nn[(size_t)tt * HD + ch] : hist[(size_t)(9 + tt) * HD + ch]; };
    float sum = 0.f;
    sum += conv_w[ch * 4 + 0] * src(t - 9);
    sum += conv_w[ch * 4 + 1] * src(t - 6);
    sum += conv_w[ch * 4 + 2] * src(t - 3);
    sum += conv_w[ch * 4 + 3] * src(t);
    const size_t o = (size_t)t * HD + ch;
    H[o] = H[o] + (G[o] + silu_f(sum));
}

// The history behind the first T tokens. grid = (32, 9).
extern "C" __global__ __launch_bounds__(256) void pf_ple_hist(const float* Nn, const float* hist_in, float* hist_out, int T) {
    const int j = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    const int tt = T - 9 + j;
    hist_out[(size_t)j * HD + ch] = tt >= 0 ? Nn[(size_t)tt * HD + ch] : hist_in[(size_t)(9 + tt) * HD + ch];
}

// ---- GDN (spec 3.5) ------------------------------------------------------------------------------------------------------------------------------------------
// The causal convolution of q, k and v (4 taps) with silu; q and k are then normalised (32 heads of 128 channels: the blocks 0 .. 15). u [T][8192]. Also the scalars of the scan, beta and the exponent gdec of the
// decay [T][32], and the state of the convolution behind the chunk: conv_in, conv_out [8192][3], the last 3 inputs, oldest first. grid = (32, T).
extern "C" __global__ __launch_bounds__(256) void pf_gdn_conv(const float* qkvz, const float* conv_w, const float* conv_in, float* conv_out, float* u, const float* ba,
                                                              const float* dt, const float* A, float* beta, float* gdec, int T, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    auto samp = [&](int tt) -> float { return tt >= 0 ? qkvz[(size_t)tt * 12288 + ch] : conv_in[(size_t)ch * 3 + 3 + tt]; };
    float sum = 0.f;
    sum += conv_w[ch * 4 + 0] * samp(t - 3);
    sum += conv_w[ch * 4 + 1] * samp(t - 2);
    sum += conv_w[ch * 4 + 2] * samp(t - 1);
    sum += conv_w[ch * 4 + 3] * samp(t);
    float v = silu_f(sum);
    if (blockIdx.x < 16) {   // block-uniform
        constexpr int D = 128;
        float s = v * v;
        for (int m = 16; m > 0; m >>= 1) s += __shfl_xor(s, m);
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) sh[w] = s;
        __syncthreads();
        const int h0 = (w >> 2) * 4;
        float r = 0.f;
        for (int i = 0; i < 4; ++i) r += sh[h0 + i];
        v = v * (1.0f / sqrtf(r / (float)D + eps / (float)D)) * (1.0f / sqrtf((float)D));
    }
    u[(size_t)t * 8192 + ch] = v;
    if (t == 0)
        for (int j = 0; j < 3; ++j) conv_out[(size_t)ch * 3 + j] = samp(T - 3 + j);
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        const int j = threadIdx.x;
        beta[t * 32 + j] = sigm(ba[t * 64 + j]);
        const float alpha = ba[t * 64 + 32 + j] + dt[j];
        const float sp = alpha > 20.f ? alpha : log1pf(expf(alpha));
        gdec[t * 32 + j] = sp * A[j];
    }
}

// The state of the convolution behind the first Tm tokens of the chunk. grid = 32.
extern "C" __global__ __launch_bounds__(256) void pf_gdn_convstate(const float* qkvz, const float* conv_in, float* conv_out, int Tm) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    for (int j = 0; j < 3; ++j) {
        const int tt = Tm - 3 + j;
        conv_out[(size_t)ch * 3 + j] = tt >= 0 ? qkvz[(size_t)tt * 12288 + ch] : conv_in[(size_t)ch * 3 + 3 + tt];
    }
}

// The scan: per token the state S decays, S = exp(g_t) S, and takes the correction S += beta_t (v_t - S k_t) k_t^T; the output is S q_t. It runs over sub-chunks of 64 positions, all of it matrix products.
// With S0 the state in front of a sub-chunk, gamma_t = exp(G_t), G_t the sum of the exponents g of the sub-chunk up to t, and the rows t, s of the sub-chunk:
//   A[t][s] = beta_t exp(G_t - G_s) (k_t . k_s) for s < t,  Tm = (I + A)^-1                                   (pf_gdn_c1, F32 forward substitution)
//   P[t][s] = exp(G_t - G_s) (q_t . k_s) for s <= t                                                            (pf_gdn_c1)
//   R = diag(beta) (V - diag(gamma) K S0^T),  U = Tm R                       (U row t = the delta beta_t (v_t - S~_t k_t) of the per-token form)
//   O = diag(gamma) Q S0^T + P U,  S = gamma_last S0 + sum_s exp(G_last - G_s) u_s k_s^T                       (pf_gdn_c2, sequential over the sub-chunks)
// All products are WMMA with F16 operands and F32 accumulation; the state is F32 and rounded to F16 only as an operand.
// Sub-chunks are aligned to absolute positions: sub-chunk c holds the rows v = 64 c + p, token t = v - a0 (a0 = pos0 & 63). Rows outside [0, T) are padding
// (q = k = v = 0, beta = 0, decay exponent 0) and add exact zeros everywhere, so the result of a sub-chunk depends only on its tokens and its alignment: a run cut
// at a multiple of 64 gives the same bits as one uninterrupted run (cuts elsewhere round differently).
// Scratch per call (nch = ceil((a0 + T) / 64)): Kh, Qh [nch][16][64][128] F16 (k, q of the 16 key heads); Tm, Pm [nch][32][10][16][16] F16 (the 10 lower
// 16x16 tiles of each 64x64 matrix, tile (mi, ni <= mi) at mi (mi + 1) / 2 + ni, row-major inside); gsc [nch][32][3][64] F32: gamma_t, exp(G_last - G_t), beta_t.
__device__ __forceinline__ int gc_tri(int mi, int ni) { return mi * (mi + 1) / 2 + ni; }
// Element at a 32-bit byte offset from a wave-uniform base (global addressing with a scalar base and a 32-bit vector offset: no 64-bit address per lane).
template <class X> __device__ __forceinline__ const X* gc_at(const X* base, unsigned byte_ofs) { return reinterpret_cast<const X*>(reinterpret_cast<const char*>(base) + byte_ofs); }
template <class X> __device__ __forceinline__ X* gc_atw(X* base, unsigned byte_ofs) { return reinterpret_cast<X*>(reinterpret_cast<char*>(base) + byte_ofs); }
// Workgroup barrier that orders LDS only: __syncthreads() also waits for every outstanding global load and store, which would put the global latency of the
// next sub-chunk's loads (and of the output stores) on the sequential critical path.
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#define GC_OCC __attribute__((amdgpu_waves_per_eu(5)))   // pf_gdn_c2: 5 waves per SIMD, all 128 blocks resident on the 30 WGPs, up to 256 VGPRs per wave

// grid = (16 key heads, nch), block 256 (the key heads of one sub-chunk run together: they read the same token rows). Value heads kh and kh + 16 share the key head (and so K K^T and Q K^T).
extern "C" __global__ __launch_bounds__(256) void pf_gdn_c1(const float* __restrict__ u, const float* __restrict__ beta, const float* __restrict__ gdec, int T, int a0,
                                                           f16* __restrict__ Kh, f16* __restrict__ KhT, f16* __restrict__ Qh, f16* __restrict__ Tm, f16* __restrict__ Pm,
                                                           float* __restrict__ gsc) {
    constexpr int D = 128, KP = 136, AP = 68;
    __shared__ __attribute__((aligned(16))) unsigned char smem[2 * 64 * AP * 4 + 2 * 48 * 64 * 4];   // ks, qs [64][KP] F16, then A^T [2][64][AP] and Xs [2][48][64] F32
    __shared__ float sG[2][64], sB[2][64];
    f16* ks = reinterpret_cast<f16*>(smem);
    f16* qs = ks + 64 * KP;
    float* As = reinterpret_cast<float*>(smem);
    float* Xs = As + 2 * 64 * AP;
    const int ch = blockIdx.y, kh = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, lr = l & 15, hi = l >> 4;
    float4 xin[16];   // 64 rows x (q | k) x 32 float4: all loads issued before the first store
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const int idx = tid + 256 * m, p = idx >> 6, qk = (idx >> 5) & 1, v4 = idx & 31, t = ch * 64 + p - a0;
        xin[m] = (t >= 0 && t < T) ? *reinterpret_cast<const float4*>(u + (size_t)t * 8192 + (qk ? 2048 : 0) + kh * D + v4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const int idx = tid + 256 * m, p = idx >> 6, qk = (idx >> 5) & 1, v4 = idx & 31;
        const float4 x = xin[m];
        const uint2 hv = make_uint2(pack2(x.x, x.y), pack2(x.z, x.w));
        *reinterpret_cast<uint2*>((qk ? ks : qs) + p * KP + v4 * 4) = hv;
        *reinterpret_cast<uint2*>((qk ? Kh : Qh) + ((size_t)(ch * 16 + kh) * 64 + p) * D + v4 * 4) = hv;
    }
    if (tid < 128) {
        const int h = tid >> 6, p = tid & 63, j = kh + 16 * h, t = ch * 64 + p - a0;
        const bool ok = t >= 0 && t < T;
        sB[h][p] = ok ? beta[t * 32 + j] : 0.f;
        sG[h][p] = ok ? gdec[t * 32 + j] : 0.f;
    }
    __syncthreads();
    if (tid < 2) {   // inclusive prefix sums of the decay exponents, in row order
        float g = 0.f;
        for (int p = 0; p < 64; ++p) { g += sG[tid][p]; sG[tid][p] = g; }
    }
    // Gram tiles: ids 0..9 = K K^T, 10..19 = Q K^T, lower tiles (mi >= ni) in gc_tri order. Wave w computes ids w, w + 8, w + 16.
    float8 acc[3];
    int tmi[3], tni[3];
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        acc[n] = float8{0, 0, 0, 0, 0, 0, 0, 0};
        const int id = w + 8 * n, tr = id % 10;
        const int mi = tr >= 6 ? 3 : tr >= 3 ? 2 : tr >= 1 ? 1 : 0;
        tmi[n] = mi;
        tni[n] = tr - gc_tri(mi, 0);
        if (id < 20) {
            const f16* A = (id < 10 ? ks : qs) + (16 * mi + lr) * KP;
            const f16* B = ks + (16 * tni[n] + lr) * KP;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(A + 16 * k), ld_frag(B + 16 * k), acc[n]);
        }
    }
    // K^T of the sub-chunk ([key dim][row], the B operand of the state update in pf_gdn_c2), from the F16 rows in LDS
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx = tid + 256 * m, i = idx >> 3, p8 = (idx & 7) * 8;
        f16 x[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = ks[(p8 + e) * KP + i];
        *reinterpret_cast<uint4*>(KhT + ((size_t)(ch * 16 + kh) * D + i) * 64 + p8) = *reinterpret_cast<const uint4*>(x);
    }
    __syncthreads();   // ks / qs are dead from here (As overwrites them); the prefix sums are visible
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const int id = w + 8 * n;
        if (id >= 20) continue;
        const int mi = tmi[n], ni = tni[n], s = 16 * ni + lr;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (id < 10) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = 16 * mi + 2 * r + hi;
                    As[(h * 64 + s) * AP + t] = s < t ? sB[h][t] * expf(sG[h][t] - sG[h][s]) * acc[n][r] : 0.f;   // transposed
                }
            } else {
                f16* pb = Pm + ((size_t)(ch * 32 + kh + 16 * h) * 10 + gc_tri(mi, ni)) * 256;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = 16 * mi + 2 * r + hi;
                    pb[(2 * r + hi) * 16 + lr] = (f16)(s <= t ? expf(sG[h][t] - sG[h][s]) * acc[n][r] : 0.f);
                }
            }
        }
    }
    if (tid < 128) {
        const int h = tid >> 6, p = tid & 63;
        float* g = gsc + (size_t)(ch * 32 + kh + 16 * h) * 192;
        g[p] = expf(sG[h][p]);
        g[64 + p] = expf(sG[h][63] - sG[h][p]);
        g[128 + p] = sB[h][p];
    }
    __syncthreads();
    // (I + A)^-1 by forward substitution, one column s per thread (x_t = T[t][s]): x_t = [t == s] - sum_{r < t} A[t][r] x_r, summed in r order. Right-looking in
    // blocks of 16 rows: y holds the partial sums of the current block; the finished rows of the earlier blocks are read back from LDS (Xs). A is held transposed
    // (At[r][t] = A[t][r]) so that one row r gives the coefficients of 16 consecutive t as four broadcast float4 reads.
    if (tid < 128) {
        const int h = tid >> 6, s = tid & 63, ni = s >> 4;
        const float* At = As + h * 64 * AP;
        float* Xh = Xs + h * 48 * 64;
        f16* tb = Tm + (size_t)(ch * 32 + kh + 16 * h) * 10 * 256;
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            float y[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) y[q] = 16 * b + q == s ? 1.f : 0.f;
#pragma unroll 2
            for (int r = 0; r < 16 * b; ++r) {
                const float xr = Xh[r * 64 + s];
                const float4* ar = reinterpret_cast<const float4*>(At + r * AP + 16 * b);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 a = ar[q];
                    y[4 * q] -= a.x * xr;
                    y[4 * q + 1] -= a.y * xr;
                    y[4 * q + 2] -= a.z * xr;
                    y[4 * q + 3] -= a.w * xr;
                }
            }
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const float xr = y[rr];
                if (b < 3) Xh[(16 * b + rr) * 64 + s] = xr;
                if (ni <= b) tb[gc_tri(b, ni) * 256 + rr * 16 + (s & 15)] = (f16)xr;
                const float4* ar = reinterpret_cast<const float4*>(At + (16 * b + rr) * AP + 16 * b);
#pragma unroll
                for (int q = (rr + 1) / 4; q < 4; ++q) {
                    const float4 a = ar[q];
                    if (4 * q > rr) y[4 * q] -= a.x * xr;
                    if (4 * q + 1 > rr) y[4 * q + 1] -= a.y * xr;
                    if (4 * q + 2 > rr) y[4 * q + 2] -= a.z * xr;
                    if (4 * q + 3 > rr) y[4 * q + 3] -= a.w * xr;
                }
            }
        }
    }
}

// grid = 32 value heads x 4 blocks of 32 value columns (blockIdx = j * 4 + cb), block 128 (4 waves; all 128 blocks resident at 5 waves per SIMD, so every wave
// has the registers to load the global inputs of a phase as one batch). Sequential over the nch sub-chunks. Wave w owns the rows 16 w .. 16 w + 15 of the
// sub-chunk (Y = K S0^T, Z = Q S0^T, R, U = Tm R, O = gamma Z + P U) and the state tiles (value rows 16 (w >> 1) .., key columns 16 ((w & 1) * 4 + e) .., e < 4),
// held in F32 in WMMA accumulator layout. Three LDS barriers per sub-chunk; every LDS buffer is read before the barrier after which the next sub-chunk rewrites
// it (S0h: Y, Z; sg: R, Z, U2T and gl; RT: U; UT, U2T: O and the state update, rewritten after the first barrier of the next sub-chunk).
extern "C" __global__ __launch_bounds__(128) GC_OCC void pf_gdn_c2(const float* __restrict__ u, const f16* __restrict__ Kh, const f16* __restrict__ KhT, const f16* __restrict__ Qh,
                                                                  const f16* __restrict__ Tm, const f16* __restrict__ Pm, const float* __restrict__ gsc, const float* S_in,
                                                                  float* S_out, float* __restrict__ o, int T, int a0, int nch, float* S_mid, int mid_ch) {
    constexpr int D = 128, SP = 136, TP = 72;
    __shared__ __attribute__((aligned(16))) f16 S0h[32 * SP];
    __shared__ __attribute__((aligned(16))) f16 RT[32 * TP], UT[32 * TP], U2T[32 * TP];   // [value column][row]
    __shared__ float sg[192];
    const int j = blockIdx.x >> 2, c0 = (blockIdx.x & 3) * 32, kh = j & 15, tid = threadIdx.x, w = tid >> 5, l = tid & 31, lr = l & 15, hi = l >> 4;
    const float isq = 1.0f / sqrtf((float)D);
    const int sm = w >> 1, sn0 = (w & 1) * 4;
    float8 S[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int r = 0; r < 8; ++r) S[e][r] = S_in[((size_t)j * D + c0 + 16 * sm + 2 * r + hi) * D + 16 * (sn0 + e) + lr];
    for (int ch = 0; ch < nch; ++ch) {
        const int tb = (ch * 32 + j) * 10 * 256;
        // phase 1 inputs: the A fragments of Y and Z (rows 16 w ..), v (unconditional loads, row clamped into the call: padding rows have beta = 0), the scalars
        half16 fy[8], fz[8];
        {
            const unsigned ao = (unsigned)((((ch * 16 + kh) * 64 + 16 * w + lr) * D) * 2);
#pragma unroll
            for (int k = 0; k < 8; ++k) fy[k] = ld_frag(gc_at(Kh, ao + 32 * k));
#pragma unroll
            for (int k = 0; k < 8; ++k) fz[k] = ld_frag(gc_at(Qh, ao + 32 * k));
        }
        float vv[2][8];
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int t = min(max(ch * 64 + 16 * w + 2 * r + hi - a0, 0), T - 1);
                vv[ct][r] = *gc_at(u, (unsigned)((t * 8192 + 4096 + j * D + c0 + 16 * ct + lr) * 4));
            }
        const float sg0 = *gc_at(gsc, (unsigned)(((ch * 32 + j) * 192 + tid) * 4));
        const float sg1 = tid < 64 ? *gc_at(gsc, (unsigned)(((ch * 32 + j) * 192 + 128 + tid) * 4)) : 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int r = 0; r < 8; ++r) S0h[(16 * sm + 2 * r + hi) * SP + 16 * (sn0 + e) + lr] = (f16)S[e][r];
        sg[tid] = sg0;
        if (tid < 64) sg[128 + tid] = sg1;
        lds_sync();
        float8 Y[2], Z[2];
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) Y[ct] = Z[ct] = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const half16 b = ld_frag(S0h + (16 * ct + lr) * SP + 16 * k);
                Y[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fy[k], b, Y[ct]);
                Z[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fz[k], b, Z[ct]);
            }
        // phase 2 inputs: Tm row block w (blocks above the diagonal are not used: the load is clamped to the diagonal block)
        half16 ft[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) ft[k] = ld_frag(gc_at(Tm, (unsigned)((tb + gc_tri(w, min(k, w)) * 256 + lr * 16) * 2)));
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = 16 * w + 2 * r + hi, c = 16 * ct + lr;
                RT[c * TP + p] = (f16)(sg[128 + p] * (vv[ct][r] - sg[p] * Y[ct][r]));
                Z[ct][r] *= sg[p];
            }
        const float gl = sg[63];
        lds_sync();
        // phase 3 inputs: P row block w, the K^T fragments of the first two state tiles
        half16 fp[4], fk[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) fp[k] = ld_frag(gc_at(Pm, (unsigned)((tb + gc_tri(w, min(k, w)) * 256 + lr * 16) * 2)));
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int k = 0; k < 4; ++k) fk[e][k] = ld_frag(gc_at(KhT, (unsigned)((((ch * 16 + kh) * D + 16 * (sn0 + e) + lr) * 64 + 16 * k) * 2)));
#pragma unroll
        for (int uc = 0; uc < 2; ++uc) {   // U = Tm R: tiles (rows 16 w .., columns 16 uc ..)
            float8 U = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 4; ++k)
                if (k <= w) U = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ft[k], ld_frag(RT + (16 * uc + lr) * TP + 16 * k), U);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = 16 * w + 2 * r + hi, c = 16 * uc + lr;
                UT[c * TP + p] = (f16)U[r];
                U2T[c * TP + p] = (f16)(sg[64 + p] * U[r]);
            }
        }
        lds_sync();
#pragma unroll
        for (int e = 2; e < 4; ++e)
#pragma unroll
            for (int k = 0; k < 4; ++k) fk[e][k] = ld_frag(gc_at(KhT, (unsigned)((((ch * 16 + kh) * D + 16 * (sn0 + e) + lr) * 64 + 16 * k) * 2)));
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {   // O = gamma Z + P U
#pragma unroll
            for (int k = 0; k < 4; ++k)
                if (k <= w) Z[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fp[k], ld_frag(UT + (16 * ct + lr) * TP + 16 * k), Z[ct]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int t = ch * 64 + 16 * w + 2 * r + hi - a0;
                if (t >= 0 && t < T) *gc_atw(o, (unsigned)((t * 4096 + j * D + c0 + 16 * ct + lr) * 4)) = Z[ct][r] * isq;
            }
        }
        half16 fu[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) fu[k] = ld_frag(U2T + (16 * sm + lr) * TP + 16 * k);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
#pragma unroll
            for (int r = 0; r < 8; ++r) S[e][r] *= gl;
#pragma unroll
            for (int k = 0; k < 4; ++k) S[e] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fu[k], fk[e][k], S[e]);
        }
        if (ch == mid_ch) {   // a checkpoint position inside the chunk: what a chunk that ends here would leave
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int r = 0; r < 8; ++r) S_mid[((size_t)j * D + c0 + 16 * sm + 2 * r + hi) * D + 16 * (sn0 + e) + lr] = S[e][r];
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int r = 0; r < 8; ++r) S_out[((size_t)j * D + c0 + 16 * sm + 2 * r + hi) * D + 16 * (sn0 + e) + lr] = S[e][r];
}

// og16[t][j] = f16(rmsnorm(o[t][j]) ssm_norm sigmoid(z[t][j])) for the 32 heads j of 128; z: the last 4096 columns of qkvz. grid = 32 T.
extern "C" __global__ __launch_bounds__(128) void pf_gdn_out(const float* o, const float* qkvz, const float* ssm_norm, float eps, f16* og16) {
    __shared__ float sh[32];
    constexpr int D = 128;
    const int t = blockIdx.x >> 5, j = blockIdx.x & 31, c = threadIdx.x;
    const float v = o[(size_t)t * 4096 + j * D + c];
    const float so = block_sum(v * v, sh);
    const float nsc = 1.0f / sqrtf(so / (float)D + eps);
    const float z = qkvz[(size_t)t * 12288 + 8192 + j * D + c];
    og16[(size_t)t * 4096 + j * D + c] = (f16)((v * nsc * ssm_norm[c]) * sigm(z));
}

// ---- QSA (spec 3.6) ------------------------------------------------------------------------------------------------------------------------------------------
struct TextPos { __device__ int operator()(int rank) const { return rank; } };
extern "C" __global__ __launch_bounds__(256) void pf_qsa_prep(const float* Qf, const float* Kp, const float* Vp, const float* Ik, const float* Iq, const float* qn, const float* kn,
                                                             const float* iqn, float* Qn, float* IQn, f16* Kc, f16* Vc, f16* idxraw, int pos0, float theta_scale, int n_rot, float eps, int kv_only,
                                                             f16* Ks, f16* Vs, int kv_i8) {
    qsa_prep(Qf, Kp, Vp, Ik, Iq, qn, kn, iqn, Qn, IQn, Kc, Vc, idxraw, pos0, theta_scale, n_rot, eps, kv_only, Ks, Vs, kv_i8, TextPos{});
}
extern "C" __global__ __launch_bounds__(128) void pf_qsa_pool(const f16* idxraw, f16* pooled, const float* kn, int b0, float theta_scale, int n_rot, float eps) {
    qsa_pool(idxraw, pooled, kn, b0, theta_scale, n_rot, eps, TextPos{});
}

// Scores of the pooled keys: sum over the 4 heads of max(0, q k) / sqrt(128), for 16 tokens x 256 blocks. A query is a sum of two F16 numbers, high and low, which are multiplied one after the other: the
// scores decide what is attended to. A token at position p sees the (p + 1) / 4 complete blocks; with `top` or fewer of them nothing has to be chosen. grid = (blocks / 256, T / 16).
extern "C" __global__ __launch_bounds__(256) void pf_qsa_score(const float* IQn, const f16* pooled, float* scores, int stride, int pos0, int top, int T) {
    constexpr int QP = 128;   // the fragments of a row are permuted by its number: rows a power of two apart would collide in the banks of LDS, and padding would cost a workgroup per WGP
    using h8 = f16 __attribute__((ext_vector_type(8)));
    __shared__ __attribute__((aligned(16))) f16 q[4][2][16 * QP];
    const int t0 = blockIdx.y * 16, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int nv = (pos0 + min(t0 + 16, T)) >> 2;
    const int base = blockIdx.x * 256;
    if (nv <= top || base >= nv) return;
#pragma unroll
    for (int i = threadIdx.x; i < 16 * 512 / 8; i += 256) {
        const int row = i / 64, h = (i / 16) & 3, d = (i & 15) * 8;
        float8 x = {};
        if (t0 + row < T) __builtin_memcpy(&x, IQn + (size_t)t0 * 512 + i * 8, sizeof x);
        const h8 hi = __builtin_convertvector(x, h8);
        const h8 lo = __builtin_convertvector(x - __builtin_convertvector(hi, float8), h8);
        *reinterpret_cast<h8*>(&q[h][0][row * QP + (d ^ ((row & 7) * 16))]) = hi;
        *reinterpret_cast<h8*>(&q[h][1][row * QP + (d ^ ((row & 7) * 16))]) = lo;
    }
    __syncthreads();
    const int b0 = base + w * 32;
    if (b0 >= nv) return;
    const int b = b0 + (l & 15);
    float8 acc[2][4] = {};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const half16 k0 = ld_frag(pooled + (size_t)min(b, nv - 1) * 128 + k);
        const half16 k1 = ld_frag(pooled + (size_t)min(b + 16, nv - 1) * 128 + k);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const half16 a = ld_frag(q[h][part] + (l & 15) * QP + (k ^ ((l & 7) * 16)));
                acc[0][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, k0, acc[0][h]);
                acc[1][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, k1, acc[1][h]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + 2 * i + (l >> 4), visible = (pos0 + t + 1) >> 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float sc = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) sc += fmaxf(acc[j][h][i], 0.f) * (1.f / sqrtf(128.f));
            if (t < T && visible > top && b + j * 16 < visible) scores[(size_t)t * stride + b + j * 16] = sc;
        }
    }
}

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Prefix sums over the lanes of a wave. All 32 waves scan the same 32 counts.
__device__ __forceinline__ int qsa_wave_scan(int value, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up(value, d);
        if (lane >= d) value += prev;
    }
    return value;
}

// The `top` blocks with the highest scores, the lower one of equals, in ascending order. Three radix passes (11, 11, 10 bits) find the threshold, then the blocks above it and the first ones that equal it are
// collected. Counts of both kinds share a word: a tile has 1024 scores. grid = T, block 1024.
extern "C" __global__ __launch_bounds__(1024) void pf_qsa_topk(const float* scores_all, int stride, int pos0, int top, int* sel_all, int sel_stride, int* nsel_all) {
    __shared__ int hist[2048];
    __shared__ int ws[32];
    __shared__ int s_bin, s_above;
    const int tk = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int nv = (pos0 + tk + 1) >> 2;
    const float* scores = scores_all + (size_t)tk * stride;
    int* sel = sel_all + (size_t)tk * sel_stride;
    if (nv <= top) {
        for (int i = t; i < nv; i += 1024) sel[i] = i;
        if (t == 0) nsel_all[tk] = nv;
        return;
    }
    unsigned prefix = 0;
    int need = top;
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int width = pass == 2 ? 10 : 11;
        hist[t] = 0;
        hist[t + 1024] = 0;
        __syncthreads();
        for (int b = t; b < nv; b += 1024) {
            const unsigned k = fkey(scores[b]);
            if (pass == 0 || (k >> (shift + width)) == prefix) atomicAdd(&hist[(k >> shift) & ((1u << width) - 1u)], 1);
        }
        __syncthreads();
        // thread t covers the bin pair r = 1023 - t (bins 2r, 2r+1); the inclusive scan over t is then the count of all bins >= 2r
        const int r = 1023 - t;
        const int a0 = hist[2 * r], a1 = hist[2 * r + 1], sv = a0 + a1;
        int inc = sv;
        for (int m = 1; m < 32; m <<= 1) { const int o = __shfl_up(inc, m); if (l >= m) inc += o; }
        if (l == 31) ws[w] = inc;
        __syncthreads();
        const int scan = qsa_wave_scan(ws[l], l);
        const int wpre = __shfl(scan, w) - ws[w];
        const int cum_incl = wpre + inc, cum_excl = cum_incl - sv;
        if (cum_incl >= need && cum_excl < need) {
            if (cum_excl + a1 >= need) { s_bin = 2 * r + 1; s_above = cum_excl; }
            else { s_bin = 2 * r; s_above = cum_excl + a1; }
        }
        __syncthreads();
        need -= s_above;
        prefix = (prefix << width) | (unsigned)s_bin;
        __syncthreads();
    }
    const unsigned thr = prefix;
    const int ties_needed = need;
    int base = 0, tie_base = 0;
    for (int start = 0; start < nv; start += 1024) {
        const int b = start + t;
        const bool valid = b < nv;
        const unsigned k = valid ? fkey(scores[b]) : 0u;
        const bool gt = valid && k > thr, eq = valid && k == thr;
        const unsigned lm = (1u << l) - 1u;
        const unsigned meq = (unsigned)__ballot(eq);
        const unsigned mgt = (unsigned)__ballot(gt);
        if (l == 0) ws[w] = (__popc(mgt) << 16) | __popc(meq);
        __syncthreads();
        const int scan = qsa_wave_scan(ws[l], l);
        const int total = __shfl(scan, 31);
        const int pre = __shfl(scan, w) - ws[w];
        const int tie_rank = tie_base + (pre & 65535) + __popc(meq & lm);
        if (gt || (eq && tie_rank < ties_needed)) {
            const int greater = base + (pre >> 16) + __popc(mgt & lm);
            sel[greater + min(tie_rank, ties_needed)] = b;
        }
        base += total >> 16;
        tie_base += total & 65535;
        __syncthreads();
    }
    if (t == 0) nsel_all[tk] = base + min(tie_base, ties_needed);
}

// 8 int8 values of a row of the KV cache times its scale, in F16
__device__ __forceinline__ uint4 dq8(uint2 raw, float scale) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
    f16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (f16)((float)q[i] * scale);
    uint4 r;
    __builtin_memcpy(&r, h, 16);
    return r;
}

// The attention evaluates the tokens 2k and 2k + 1 of the chunk together: they share the loads of K and V. A pair visits the union of the blocks its tokens selected (and of their tail blocks, which are not
// complete yet), and every token leaves out what it did not select.
constexpr int QT = 2;
constexpr int UB_NW = 1056;   // words of the bitmap: block ids up to 33791, positions up to 135167

// Union of the blocks of the pair blockIdx.x in ascending order: block id | (1 << 28 when the first token has it) | (1 << 29 when the second one has it). grid = pairs.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_union(const int* sel_all, int sel_stride, const int* nsel_all, int T, int pos0, unsigned* ub_all, int ub_stride, int* nub_all) {
    __shared__ unsigned bm[QT][UB_NW];
    __shared__ int csum[256];
    const int tile = blockIdx.x, t0 = tile * QT, tid = threadIdx.x;
    const int tlast = min(T, t0 + QT) - 1;
    const int nw = (((pos0 + tlast + 1) >> 2) >> 5) + 1;
    if (nw > UB_NW) __builtin_trap();   // the host has checked the context against it
    for (int i = tid; i < QT * UB_NW; i += 256) (&bm[0][0])[i] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        const int t = t0 + q;
        if (t >= T) continue;
        const int n = nsel_all[t];
        const int* sel = sel_all + (size_t)t * sel_stride;
        for (int i = tid; i < n; i += 256) { const int b = sel[i]; atomicOr(&bm[q][b >> 5], 1u << (b & 31)); }
        if (tid == 0) {
            const int pos = pos0 + t;
            if (((pos + 1) & 3) != 0) { const int b = (pos + 1) >> 2; atomicOr(&bm[q][b >> 5], 1u << (b & 31)); }
        }
    }
    __syncthreads();
    unsigned mm[5];
    int cs = 0;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int w = tid * 5 + k;
        unsigned m = 0u;
        if (w < nw) {
#pragma unroll
            for (int q = 0; q < QT; ++q) m |= bm[q][w];
        }
        mm[k] = m;
        cs += __popc(m);
    }
    csum[tid] = cs;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int a = tid >= off ? csum[tid - off] : 0;
        __syncthreads();
        csum[tid] += a;
        __syncthreads();
    }
    int run = csum[tid] - cs;
    unsigned* ub = ub_all + (size_t)tile * ub_stride;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int w = tid * 5 + k;
        unsigned m = mm[k];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            unsigned fl = 0;
#pragma unroll
            for (int q = 0; q < QT; ++q) fl |= ((bm[q][w] >> bit) & 1u) << q;
            ub[run++] = (unsigned)(w * 32 + bit) | (fl << 28);
        }
    }
    if (tid == 255) nub_all[tile] = csum[255];
}
// Online softmax over tiles of 16 cells, a wave of its own for every eighth tile, merged at the end: 16 rows (2 tokens x 8 heads of KV group blockIdx.y). O16[t][h] = f16(softmax(q k / 16) v sigmoid(gate)).
// The next fragment of K is loaded in front of the WMMA of the last one; the scheduling barrier keeps the compiler from moving the load back to its use. P and V^T share the LDS of the wave: with 38 KB
// three workgroups fit into a WGP. LDS operations of a wave take effect in the order of issue; the asm statements keep the compiler from reordering them. grid = (pairs, 2).
template <bool KV8>
struct QsaKRaw { u4x2 v; };   // F16: 16 halves
template <>
struct QsaKRaw<true> { uint4 v; };   // int8: 16 bytes
template <bool KV8>
__device__ __forceinline__ void qsa_attn(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub_all, int ub_stride, const int* nub_all,
                                             f16* O16, int T, int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    constexpr int QP = 264, VP = 24, PP = 24;
    __shared__ __attribute__((aligned(16))) f16 Qs[16 * QP];
    __shared__ __attribute__((aligned(16))) f16 Vt[8][64 * VP];   // per wave: P (rows 0..15), then V^T of one 64-d pass; Of[16][256] (F32) in the merge
    __shared__ float wm_s[8][16], wl_s[8][16];
    __shared__ unsigned ubs[QT * 513];
    const int tile = blockIdx.x, g = blockIdx.y, t0 = tile * QT, tid = threadIdx.x, w = tid >> 5, l = tid & 31, lr = l & 15, hi = l >> 4;
    const int nu = nub_all[tile];
    const unsigned* ub = ub_all + (size_t)tile * ub_stride;
    int nvq[QT], posq[QT];
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        posq[q] = pos0 + t0 + q;
        nvq[q] = (t0 + q < T) ? ((posq[q] + 1) >> 2) : -2;
    }
    for (int i = tid; i < nu; i += 256) ubs[i] = ub[i];
    for (int i = tid; i < 16 * 256; i += 256) {
        const int row = i >> 8, q = row >> 3, h = row & 7, d = i & 255;
        Qs[row * QP + d] = (t0 + q < T) ? (f16)Qn[(size_t)(t0 + q) * 4096 + (g * 8 + h) * 256 + d] : (f16)0;
    }
    __syncthreads();
    const int ncell = nu * 4, nchunk = (ncell + 15) >> 4;
    float8 acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    float mrow[8], lrow[8];   // rows 2 i + hi
#pragma unroll
    for (int i = 0; i < 8; ++i) { mrow[i] = -INFINITY; lrow[i] = 0.f; }
    f16* vt = Vt[w];
    f16* pw = Vt[w];
    const int8_t* K8 = reinterpret_cast<const int8_t*>(Kc);
    const int8_t* V8 = reinterpret_cast<const int8_t*>(Vc);
    auto kload = [&](int rl, int kk) {
        QsaKRaw<KV8> k;
        if constexpr (KV8) k.v = *reinterpret_cast<const uint4*>(K8 + (size_t)rl * 512 + g * 256 + kk * 16);
        else {
            k.v.a = *reinterpret_cast<const uint4*>(Kc + (size_t)rl * 512 + g * 256 + kk * 16);
            k.v.b = *reinterpret_cast<const uint4*>(Kc + (size_t)rl * 512 + g * 256 + kk * 16 + 8);
        }
        return k;
    };
    auto kfrag = [&](const QsaKRaw<KV8>& k, float ksc) {
        if constexpr (KV8) {
            u4x2 v;
            v.a = dq8(make_uint2(k.v.x, k.v.y), ksc);
            v.b = dq8(make_uint2(k.v.z, k.v.w), ksc);
            return __builtin_bit_cast(half16, v);
        } else {
            (void)ksc;
            return __builtin_bit_cast(half16, k.v);
        }
    };
    using VRaw = typename std::conditional<KV8, uint2, uint4>::type;
    auto vload = [&](int r, int pp, VRaw (&x)[4]) {
        const int d0 = pp * 64 + hi * 32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (KV8) x[k] = r < 0 ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(V8 + (size_t)r * 512 + g * 256 + d0 + k * 8);
            else x[k] = r < 0 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(Vc + (size_t)r * 512 + g * 256 + d0 + k * 8);
        }
    };
    for (int ch = w; ch < nchunk; ch += 8) {
        const int c = ch * 16 + lr;
        int f = 0, r = -1;
        if (c < ncell) {
            const unsigned e = ubs[c >> 2];
            const int b = (int)(e & 0x0fffffffu), o = c & 3;
#pragma unroll
            for (int q = 0; q < QT; ++q)
                if (((e >> (28 + q)) & 1u) && (b != nvq[q] || o <= posq[q] - 4 * nvq[q])) f |= 1 << q;
            if (f) r = b * 4 + o;
        }
        const int rl = r >= 0 ? r : 0;   // masked cells read row 0 (always present); their scores are discarded
        float8 s = float8{0, 0, 0, 0, 0, 0, 0, 0};
        float ksc = 0.f;
        if (KV8) ksc = (float)Ks[(size_t)rl * 2 + g];
        QsaKRaw<KV8> kb[2];
        kb[0] = kload(rl, 0);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) kb[(kk + 1) & 1] = kload(rl, kk + 1);
            __builtin_amdgcn_sched_barrier(0);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qs + lr * QP + kk * 16), kfrag(kb[kk & 1], ksc), s);
        }
        asm volatile("" ::: "memory");
        float alpha[8];
        bool rescale = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool v = (f >> (i >> 2)) & 1;
            const float sv = v ? s[i] * kq_scale : -INFINITY;
            float mx = sv;
            mx = fmaxf(mx, dpp_xm<8>(mx));
            mx = fmaxf(mx, dpp_xm<4>(mx));
            mx = fmaxf(mx, dpp_xm<2>(mx));
            mx = fmaxf(mx, dpp_xm<1>(mx));
            const float m_new = fmaxf(mrow[i], mx);
            const f16 p = v ? (f16)expf(sv - m_new) : (f16)0;
            float ls = (float)p;
            ls += dpp_xm<8>(ls);
            ls += dpp_xm<4>(ls);
            ls += dpp_xm<2>(ls);
            ls += dpp_xm<1>(ls);
            alpha[i] = mrow[i] == -INFINITY ? 0.f : expf(mrow[i] - m_new);
            rescale |= alpha[i] != 1.f;
            lrow[i] = lrow[i] * alpha[i] + ls;
            mrow[i] = m_new;
            pw[(2 * i + hi) * PP + lr] = p;
        }
        if (__any(rescale)) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] *= alpha[i];
        }
        const half16 pa = ld_frag(pw + lr * PP);
        asm volatile("" ::: "memory");
        float vsc = 0.f;
        if (KV8 && r >= 0) vsc = (float)Vs[(size_t)r * 2 + g];
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            VRaw xv[4];
            vload(r, pp, xv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 xk;
                if constexpr (KV8) xk = r < 0 ? make_uint4(0, 0, 0, 0) : dq8(xv[k], vsc);
                else xk = xv[k];
                const uint32_t a[4] = {xk.x, xk.y, xk.z, xk.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned short hv = (unsigned short)((a[e >> 1] >> (16 * (e & 1))) & 0xffffu);
                    reinterpret_cast<unsigned short*>(vt)[(hi * 32 + k * 8 + e) * VP + lr] = hv;
                }
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) acc[pp * 4 + jj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, ld_frag(vt + (jj * 16 + lr) * VP), acc[pp * 4 + jj]);
        }
        asm volatile("" ::: "memory");
    }
    // the partial results of the 8 waves: row maximum, rescale, sum in the order of the waves
    if (lr == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { wm_s[w][2 * i + hi] = mrow[i]; wl_s[w][2 * i + hi] = lrow[i]; }
    }
    __syncthreads();
    float fac[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = 2 * i + hi;
        float M = -INFINITY;
        for (int v = 0; v < 8; ++v) M = fmaxf(M, wm_s[v][row]);
        fac[i] = mrow[i] == -INFINITY ? 0.f : expf(mrow[i] - M);
    }
    float* Of = reinterpret_cast<float*>(&Vt[0][0]);
    for (int rr = 0; rr < 8; ++rr) {
        if (w == rr) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float* dst = Of + (2 * i + hi) * 256 + j * 16 + lr;
                    const float v = acc[j][i] * fac[i];
                    *dst = rr == 0 ? v : *dst + v;
                }
        }
        __syncthreads();
    }
    for (int i = tid; i < 16 * 256; i += 256) {
        const int row = i >> 8, q = row >> 3, h = row & 7, d = i & 255, tq = t0 + q;
        if (tq >= T) continue;
        float M = -INFINITY, L = 0.f;
        for (int v = 0; v < 8; ++v) M = fmaxf(M, wm_s[v][row]);
        for (int v = 0; v < 8; ++v) L += wm_s[v][row] == -INFINITY ? 0.f : wl_s[v][row] * expf(wm_s[v][row] - M);
        const float gate = Qf[(size_t)tq * 8192 + (g * 8 + h) * 256 * 2 + 256 + d];
        O16[(size_t)tq * 4096 + (g * 8 + h) * 256 + d] = (f16)((Of[i] / L) * sigm(gate));
    }
}

extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_f16(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                  int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    qsa_attn<false>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_i8(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                 int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    qsa_attn<true>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}

// ---- MoE (spec 3.7) ------------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float xor_f(float v, int m) {
    switch (m) {
        case 1: return dpp_xm<1>(v);
        case 2: return dpp_xm<2>(v);
        case 4: return dpp_xm<4>(v);
        case 8: return dpp_xm<8>(v);
        default: return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    }
}
__device__ __forceinline__ int xor_i(int v, int m) { return __float_as_int(xor_f(__int_as_float(v), m)); }

__device__ __forceinline__ void route_token(const float (&lg)[8], const float* ar, const float* gate_w, int tk, int l, int* ids, float* wts, float* sgate) {
    float mx = lg[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) mx = fmaxf(mx, lg[j]);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xor_f(mx, m));
    float e[8], S[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { e[j] = expf(lg[j] - mx); S[j] = e[j]; }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) S[j] += xor_f(S[j], m);
    }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += S[j];
    float p[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = e[j] * (1.0f / sum);
    unsigned taken = 0u;
    int pid[8];
    float pw[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = (taken & 1u) ? -1.f : p[0];
        int ix = l;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            const float ov = ((taken >> j) & 1u) ? -1.f : p[j];
            if (ov > v) { v = ov; ix = 32 * j + l; }   // ids of one lane ascend with j: ties keep the lower id
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = xor_f(v, m);
            const int oi = xor_i(ix, m);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        pid[r] = ix;
        pw[r] = v;
        if ((ix & 31) == l) taken |= 1u << (ix >> 5);
    }
    float d[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) { const int i = 32 * j + l + 256 * q; s += gate_w[i] * ar[i]; }
        d[j] = s;
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] += xor_f(d[j], m);
    }
    float dd = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dd += d[j];
    if (l == 0) {
        double s = 0.0;
#pragma unroll
        for (int r = 0; r < 8; ++r) s += (double)pw[r];
        const float sf = fmaxf((float)s, 6.103515625e-5f);
#pragma unroll
        for (int r = 0; r < 8; ++r) { ids[tk * 8 + r] = pid[r]; wts[tk * 8 + r] = pw[r] / sf; }
        sgate[tk] = sigm(dd);
    }
}

// Block: TM tokens x NEX = 256 / EQ experts (slice blockIdx.y). Thread (ex = tid % EXG, tg = tid / EXG) owns EPT consecutive experts of the slice and the TMt tokens tg * TMt ..; tg is the same in a wave.
// A logit is one chain of fused multiply-adds in the order of k. W goes through LDS, the rows of A come by scalar loads. EQ = 1: the choice of the experts follows in the same kernel; EQ > 1: the logits go to
// rlog, for pf_route_w.
template <int TM, int KT, int EQ>
__device__ __forceinline__ void router_gemm(const float* __restrict__ A, const unsigned short* __restrict__ W, const float* __restrict__ gate_w, int T, int* ids, float* wts, float* sgate, float* rlog) {
    constexpr int K = 2048, NE = 256, NEX = NE / EQ, EPT = EQ == 1 ? 4 : 2, EXG = NEX / EPT, TGN = 256 / EXG, TMt = TM / TGN;
    constexpr int PW = NEX + 4, KV = KT / 4, WV = NEX * KT / 4 / 256, TH = TM < 16 ? TM : 16;   // TH: tokens per logit staging pass of the tail
    constexpr int SM = KT * PW > TH * (NE + 1) ? KT * PW : TH * (NE + 1);
    static_assert(EXG >= 32 && TMt >= 1 && WV >= 1, "tile shape");
    __shared__ __attribute__((aligned(16))) float Ws[SM];
    const int tid = threadIdx.x, ex = tid % EXG, tg = tid / EXG, m0 = blockIdx.x * TM, n0 = blockIdx.y * NEX;
    const int tgu = __builtin_amdgcn_readfirstlane(tg);
    const float* arow[TMt];
#pragma unroll
    for (int i = 0; i < TMt; ++i) arow[i] = A + (size_t)min(m0 + tgu * TMt + i, T - 1) * K;   // rows past T: valid memory, outputs never stored
    float acc[TMt][EPT];
#pragma unroll
    for (int i = 0; i < TMt; ++i)
#pragma unroll
        for (int j = 0; j < EPT; ++j) acc[i][j] = 0.f;
    uint2 rw[WV];   // four BF16 each
    auto fetch = [&](int k0) {
#pragma unroll
        for (int r = 0; r < WV; ++r) {
            const int v = tid + 256 * r, row = v / KV, kc = (v % KV) * 4;
            rw[r] = *reinterpret_cast<const uint2*>(W + (size_t)(n0 + row) * K + k0 + kc);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += KT) {
#pragma unroll
        for (int r = 0; r < WV; ++r) {
            const int v = tid + 256 * r, row = v / KV, kc = (v % KV) * 4;
            unsigned* const to = reinterpret_cast<unsigned*>(Ws) + kc * PW + row;
            to[0] = rw[r].x << 16; to[PW] = rw[r].x & 0xffff0000u; to[2 * PW] = rw[r].y << 16; to[3 * PW] = rw[r].y & 0xffff0000u;
        }
        __syncthreads();
        if (k0 + KT < K) fetch(k0 + KT);
#pragma unroll
        for (int kq = 0; kq < KT; kq += 4) {
            float4 a4[TMt];
#pragma unroll
            for (int i = 0; i < TMt; ++i) a4[i] = *reinterpret_cast<const float4*>(arow[i] + k0 + kq);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float bv[EPT];
                if constexpr (EPT == 4) {
                    const float4 b = *reinterpret_cast<const float4*>(Ws + (kq + kk) * PW + ex * 4);
                    bv[0] = b.x; bv[1] = b.y; bv[2] = b.z; bv[3] = b.w;
                } else {
                    const float2 b = *reinterpret_cast<const float2*>(Ws + (kq + kk) * PW + ex * 2);
                    bv[0] = b.x; bv[1] = b.y;
                }
#pragma unroll
                for (int i = 0; i < TMt; ++i) {
                    const float av = kk == 0 ? a4[i].x : kk == 1 ? a4[i].y : kk == 2 ? a4[i].z : a4[i].w;
#pragma unroll
                    for (int j = 0; j < EPT; ++j) acc[i][j] = fmaf(av, bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (EQ > 1) {
#pragma unroll
        for (int i = 0; i < TMt; ++i)
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const int tl = tg * TMt + i;
                if (m0 + tl < T) rlog[(size_t)(m0 + tl) * NE + n0 + ex * EPT + j] = acc[i][j];
            }
    }
    if constexpr (EQ == 1) {   // tail, in passes of TH tokens staged through LDS (the W tile is free after the last barrier)
        float* Ls = Ws;
        const int w = tid >> 5, l = tid & 31;
#pragma unroll
        for (int h0 = 0; h0 < TM; h0 += TH) {
            if (h0) __syncthreads();
#pragma unroll
            for (int i = 0; i < TMt; ++i) {
                const int tl = tg * TMt + i;
                if (tl >= h0 && tl < h0 + TH)
#pragma unroll
                    for (int j = 0; j < EPT; ++j) Ls[(tl - h0) * (NE + 1) + ex * EPT + j] = acc[i][j];
            }
            __syncthreads();
            for (int tq = w; tq < TH; tq += 8) {
                const int tk = m0 + h0 + tq;
                if (tk >= T) break;
                float lg[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) lg[j] = Ls[tq * (NE + 1) + 32 * j + l];
                route_token(lg, A + (size_t)tk * K, gate_w, tk, l, ids, wts, sgate);
            }
        }
    }
}
// grid = ceil(T / 32 or 16)
extern "C" __global__ __launch_bounds__(256) void pf_router_topk32(const float* A, const unsigned short* W, const float* gate_w, int T, int* ids, float* wts, float* sgate) {
    router_gemm<32, 16, 1>(A, W, gate_w, T, ids, wts, sgate, nullptr);
}
extern "C" __global__ __launch_bounds__(256) void pf_router_topk16(const float* A, const unsigned short* W, const float* gate_w, int T, int* ids, float* wts, float* sgate) {
    router_gemm<16, 16, 1>(A, W, gate_w, T, ids, wts, sgate, nullptr);
}
// For short chunks, 4 times the blocks: the logits of a quarter of the experts, then the tail on its own. grid = (ceil(T / 16), 4)
extern "C" __global__ __launch_bounds__(256) void pf_router_lg16(const float* A, const unsigned short* W, int T, float* rlog) {
    router_gemm<16, 64, 4>(A, W, nullptr, T, nullptr, nullptr, nullptr, rlog);
}
// grid = ceil(T / 8)
extern "C" __global__ __launch_bounds__(256) void pf_route_w(const float* logits, const float* gate_w, const float* a, int T, int* ids, float* wts, float* sgate) {
    const int tk = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (tk >= T) return;
    float lg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lg[j] = logits[(size_t)tk * 256 + 32 * j + l];
    route_token(lg, a + (size_t)tk * 2048, gate_w, tk, l, ids, wts, sgate);
}

// The pairs (token, choice), sorted by expert and stable, 1024 at a time: hist[b][e] = pairs of expert e in block b. grid = blocks nb = ceil(8 T / 1024).
extern "C" __global__ __launch_bounds__(256) void pf_sort_count(const int* ids, int npairs, int* hist) {
    __shared__ int h[256];
    const int b = blockIdx.x, t = threadIdx.x;
    h[t] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = b * 1024 + i * 256 + t;
        if (p < npairs) atomicAdd(&h[ids[p]], 1);
    }
    __syncthreads();
    hist[b * 256 + t] = h[t];
}
// The plan of a layer: pairs[e] of every expert, first[b][e] = position of the first pair of expert e from block b on, the tiles. The experts in the cache get their addresses from the table of the layer. A
// pointer that leads out of the store and the cells, or one that contradicts `away`, is counted: bad = count, then block, expert and matrix (3: contradiction) of the last one. The feed brings the experts
// that are away; when everything else is written it may know the routes. range null: experts without a cache, all pointers are good. grid = 1.
extern "C" __global__ __launch_bounds__(256) void pf_moe_plan(const int* hist, int nb, maavo_pf::Away away, const maavo_pk::PExpert* table, const maavo_pk::PCacheRng* range, int blk, int* pairs, int* first,
                                                              maavo_pf::Tile* tiles, maavo_pf::TileRanges* ranges, unsigned long long* where, unsigned* bad, unsigned* known, unsigned epoch) {
    __shared__ int sum[3][256];
    const int e = threadIdx.x;
    const bool gone = (away.bits[e >> 5] >> (e & 31)) & 1;
    int n = 0;
    for (int b = 0; b < nb; ++b) n += hist[b * 256 + e];
    pairs[e] = n;
    const int nt = (n + 127) >> 7, own[3] = {n, gone ? 0 : nt, gone ? nt : 0};
#pragma unroll
    for (int i = 0; i < 3; ++i) sum[i][e] = own[i];
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        int a[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) a[i] = e >= off ? sum[i][e - off] : 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 3; ++i) sum[i][e] += a[i];
        __syncthreads();
    }
    const int p0 = sum[0][e] - n, here = sum[1][255], t0 = gone ? here + sum[2][e] - nt : sum[1][e] - nt;
    int at = p0;
    for (int b = 0; b < nb; ++b) { first[b * 256 + e] = at; at += hist[b * 256 + e]; }
    for (int k = 0; k < nt; ++k) tiles[t0 + k] = {e, p0 + k * 128, min(128, n - k * 128), 0};
    if (e == 0) {
        const int all = here + sum[2][255];
        *ranges = {{0, here}, {here, all}, {0, all}};
    }
    const unsigned long long* entry = reinterpret_cast<const unsigned long long*>(table + e);
    int wrong = -1;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const unsigned long long v = __hip_atomic_load(entry + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (range) {
            const bool store = v >= range->host_lo && v < range->host_hi, cell = v >= range->arena_lo && v < range->arena_hi;
            if (!store && !cell) wrong = k;
            else if (store != gone) wrong = 3;
        }
        if (!gone) where[e * 3 + k] = v;
    }
    if (wrong >= 0) {
        atomicAdd(&bad[0], 1u);
        bad[1] = (unsigned)blk; bad[2] = (unsigned)e; bad[3] = (unsigned)wrong;
        if (!gone && wrong < 3)
#pragma unroll
            for (int k = 0; k < 3; ++k) where[e * 3 + k] = range->host_lo + (unsigned long long)e * range->stride + range->off[k];
    }
    __syncthreads();
    if (e == 0 && known) __hip_atomic_store(known, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
// pair_tok[position] = token of the pair, slot[pair] = its position. 4 rounds of 256 pairs: equal experts are ranked inside a wave by ballots over the 8 bits of the expert, across the waves by counts. grid = nb.
extern "C" __global__ __launch_bounds__(256) void pf_sort_scatter(const int* ids, int npairs, const int* first, int* pair_tok, int* slot) {
    __shared__ int run[256];
    __shared__ int wc[8][256];
    const int b = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    run[t] = first[b * 256 + t];
#pragma unroll
    for (int i = 0; i < 8; ++i) wc[i][t] = 0;
    __syncthreads();
    const unsigned lt = (1u << l) - 1u;
    for (int q = 0; q < 4; ++q) {
        const int p = b * 1024 + q * 256 + t;
        const bool v = p < npairs;
        const int e = v ? ids[p] : 0;
        unsigned m = (unsigned)__ballot(v);
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            const unsigned bb = (unsigned)__ballot((e >> bit) & 1);
            m &= ((e >> bit) & 1) ? bb : ~bb;
        }
        const int rk = __popc(m & lt);
        if (v && rk == 0) wc[w][e] = __popc(m);
        __syncthreads();
        if (v) {
            int pre = 0;
            for (int i = 0; i < w; ++i) pre += wc[i][e];
            const int pos = run[e] + pre + rk;
            pair_tok[pos] = p >> 3;
            slot[p] = pos;
        }
        __syncthreads();
        int add = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { add += wc[i][t]; wc[i][t] = 0; }
        run[t] += add;
        __syncthreads();
    }
}

// The feed. It runs on a stream of its own beside the layers in front of the one it works for, and brings the experts that are not in the cache from the store into the staging memory, one after the other in
// the order the host gives. When the routes of the layer become known in the meantime, it leaves out the experts that no token needs. So nothing has to be decided in advance: a long chunk finds all of them
// in place, a short one the likely ones, and the link is never idle while an expert is missing. The feed waits for nobody. What does not fit into the staging memory is read from the store.
// One workgroup: 8 waves copy, each with 16 loads of 512 bytes on their way, the last one watches for the routes. grid = 1, block 288.
template <int... J, class F>
__device__ __forceinline__ void unrolled(F&& f, std::integer_sequence<int, J...>) { (f(std::integral_constant<int, J>{}), ...); }

typedef volatile int __attribute__((address_space(3))) Flag;   // in LDS, read and written by waves that do not wait for each other

extern "C" __global__ __launch_bounds__(288) void pf_feed(maavo_pf::Feed f) {
    constexpr int kCopy = 8, kFly = 16, kOpen = -2, kNone = -1;
    constexpr std::make_integer_sequence<int, kFly> each{};
    __shared__ int ids[256], needed[256];
    __shared__ int slot[256];                       // [number in f.order] its place in the staging memory
    __shared__ int pick_[256], routes_, over_;
    Flag* const pick = (Flag*)pick_;                // [i] the i-th expert that is copied, its number in f.order; kNone: there is no more; kOpen: not decided
    Flag &routes = *(Flag*)&routes_, &over = *(Flag*)&over_;
    const int tid = threadIdx.x, lane = tid & 31, w = __builtin_amdgcn_readfirstlane(tid >> 5);
    if (tid < 256) {
        ids[tid] = tid < f.n ? f.order[tid] : 0;
        pick[tid] = kOpen;
        slot[tid] = -1;
    }
    if (tid == 0) { routes = 0; over = 0; }
    __syncthreads();
    if (w == kCopy) {
        while (!over) {
            if (__builtin_amdgcn_readfirstlane(__hip_atomic_load(f.known, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) == f.epoch) {
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
#pragma unroll
                for (int e = lane; e < 256; e += 32) needed[e] = f.pairs[e] > 0;
                asm volatile("" ::: "memory");   // LDS writes of a wave take effect in their order
                routes = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(32);   // about 1 us
        }
    } else {
        // The first wave that asks for the i-th expert decides which one it is
        const auto next = [&](int i, int last) {
            if (i >= f.cap) return kNone;
            int k = pick[i];
            if (k == kOpen) {
                k = last + 1;
                if (routes)
                    while (k < f.n && !needed[ids[k]]) ++k;
                if (k >= f.n) k = kNone;
                const int was = atomicCAS(&pick_[i], kOpen, k);
                if (was != kOpen) k = was;
                else if (k >= 0) slot[k] = i;
            }
            return __builtin_amdgcn_readfirstlane(k);
        };
        // 512 bytes of the expert are a piece, one load of a wave. The last pieces of an expert whose size is not a multiple of kCopy * kFly pieces are copied more than once.
        const unsigned pieces = (f.bytes + 511) >> 9, mine = ((pieces + kCopy - 1) / kCopy + kFly - 1) / kFly * kFly, end = f.bytes - 16;
        const auto ofs = [&](unsigned i) { return min((w + i * kCopy) * 512 + lane * 16, end); };
        u32x4 r[kFly];
        int i = 0, k = next(0, -1);
        if (k >= 0) {
            const uint8_t* from = f.store + (size_t)ids[k] * f.stride;
            uint8_t* to = f.stage;
            const auto load = [&](auto j, unsigned at) { r[j()] = *reinterpret_cast<const u32x4*>(from + ofs(at + j())); };
            const auto store = [&](auto j, unsigned at) { *reinterpret_cast<u32x4*>(to + ofs(at + j())) = r[j()]; };
            unrolled([&](auto j) { load(j, 0); }, each);
            for (;;) {
                for (unsigned at = kFly; at < mine; at += kFly) unrolled([&](auto j) { store(j, at - kFly); load(j, at); }, each);
                k = next(++i, k);
                if (k < 0) break;
                from = f.store + (size_t)ids[k] * f.stride;
                unrolled([&](auto j) { store(j, mine - kFly); load(j, 0); }, each);
                to = f.stage + (size_t)i * f.stride;
            }
            unrolled([&](auto j) { store(j, mine - kFly); }, each);
        }
        over = 1;
    }
    __syncthreads();
    if (tid < f.n) {
        const int e = ids[tid], at = slot[tid];
        const uint8_t* const x = at >= 0 ? f.stage + (size_t)at * f.stride : f.store + (size_t)e * f.stride;
#pragma unroll
        for (int m = 0; m < 3; ++m) f.where[e * 3 + m] = reinterpret_cast<unsigned long long>(x) + f.off[m];
        f.place[e] = at;
    }
}

// y[t] = ((ypair[slot[t][0]] w0 + ypair[slot[t][1]] w1) + ..) + shout[t] sgate[t] in the columns c0 .. c0 + nc - 1, in the order of the choices. ypair holds y / 8 (pf_moe_dn_*). grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_moe_combine(const f16* ypair, const int* slot_pos, const float* wts, const float* shout, const float* sgate, float* y, int c0, int nc) {
    const int t = blockIdx.x;
    size_t rowp[8];
    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { rowp[k] = (size_t)slot_pos[t * 8 + k] * nc; wk[k] = wts[t * 8 + k]; }
    const float sg = sgate[t];
    for (int i = threadIdx.x * 2; i < nc; i += 512) {
        uint32_t v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = *reinterpret_cast<const uint32_t*>(ypair + rowp[k] + i);
        float o0 = h2f(v[0] & 0xffffu) * 8.0f * wk[0], o1 = h2f(v[0] >> 16) * 8.0f * wk[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            o0 = o0 + h2f(v[k] & 0xffffu) * 8.0f * wk[k];
            o1 = o1 + h2f(v[k] >> 16) * 8.0f * wk[k];
        }
        const float2 sh = *reinterpret_cast<const float2*>(shout + (size_t)t * E + c0 + i);
        *reinterpret_cast<float2*>(y + (size_t)t * E + c0 + i) = make_float2(o0 + sh.x * sg, o1 + sh.y * sg);
    }
}

// ---- MTP cache fill (spec 7) ---------------------------------------------------------------------------------------------------------------------------------
// X[(t * 4 + s)][4096] = F16 [ rmsnorm(emb_t) * enorm | (rmsnorm(h_{t-1} over all 8192) * hnorm)[s] ] with h_{-1} = hprev (the hidden state of the
// position before the chunk; zeros at position 0). emb: [T][2048] F32 token embeddings, H: [T][8192] final residual of the chunk. grid = T, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_mtp_prep(const float* emb, const float* H, const float* hprev, const float* enorm, const float* hnorm, float eps, f16* X) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) ss += emb[(size_t)t * E + i] * emb[(size_t)t * E + i];
    ss = block_sum(ss, sh);
    const float es = 1.0f / sqrtf(ss / (float)E + eps);
    const float* hrow = t == 0 ? hprev : H + (size_t)(t - 1) * HD;
    float sq = 0.f;
    for (int i = threadIdx.x; i < HD; i += 256) sq += hrow[i] * hrow[i];
    sq = block_sum(sq, sh);
    const float hs = 1.0f / sqrtf(sq / (float)HD + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const f16 v = (f16)(emb[(size_t)t * E + i] * es * enorm[i]);
#pragma unroll
        for (int s = 0; s < 4; ++s) X[((size_t)t * 4 + s) * 4096 + i] = v;
    }
    for (int i = threadIdx.x; i < HD; i += 256) X[((size_t)t * 4 + (i >> 11)) * 4096 + E + (i & 2047)] = (f16)(hrow[i] * hs * hnorm[i]);
}

// ---- input and output ----------------------------------------------------------------------------------------------------------------------------------------
// The scratch of a prefill can be memory of the expert cache: only shaders write there, never a DMA engine.

// The embeddings [T][2048] of the chunk, in pinned memory, go to all four streams of H, and to emb unless it is null. grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_embed(const float* rows, float* H, float* emb) {
    const int t = blockIdx.x;
#pragma unroll
    for (int i = threadIdx.x; i < E / 4; i += 256) {
        const u32x4 v = reinterpret_cast<const u32x4*>(rows + (size_t)t * E)[i];
#pragma unroll
        for (int s = 0; s < 4; ++s) reinterpret_cast<u32x4*>(H + (size_t)t * HD + s * E)[i] = v;
        if (emb) reinterpret_cast<u32x4*>(emb + (size_t)t * E)[i] = v;
    }
}

// Rows of row_bytes; addresses, pitches and row_bytes are multiples of 16. grid = (blocks per row, rows).
extern "C" __global__ __launch_bounds__(256) void pf_copy_rows(uint8_t* dst, const uint8_t* src, unsigned long long row_bytes, unsigned long long dst_pitch, unsigned long long src_pitch) {
    u32x4* const d = reinterpret_cast<u32x4*>(dst + blockIdx.y * dst_pitch);
    const u32x4* const s = reinterpret_cast<const u32x4*>(src + blockIdx.y * src_pitch);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < row_bytes >> 4; i += (size_t)gridDim.x * 256) d[i] = s[i];
}

// The greedy token of every row, the lower one of equals. grid = rows.
extern "C" __global__ __launch_bounds__(1024) void pf_argmax_rows(const float* logits, int n, int* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* lg = logits + (size_t)blockIdx.x * n;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = lg[i];
        if (v > bv) { bv = v; bi = i; }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(bv, m);
        const int oi = __shfl_xor(bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = sv[0];
        int ix = si[0];
        for (int i = 1; i < 32; ++i)
            if (sv[i] > v || (sv[i] == v && si[i] < ix)) { v = sv[i]; ix = si[i]; }
        out[blockIdx.x] = ix;
    }
}
