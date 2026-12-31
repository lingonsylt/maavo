// The batched prefill between its matrix products (docs/spec/prefill_design.md, section 3), for a chunk of T tokens of one sequence. Every kernel does for all tokens what its counterpart in ops.hip and
// in the CPU reference (src/models/qwen4/ref/layers.cpp) does for one. Wave size 32. Every sum has a fixed order, so the results are the same in every run.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>
#include <utility>

#include "decode_params.h"
#include "kernels/hip/kv_guard.h"
#include "kernels/hip/prefill_common.h"
#include "prefill_params.h"
#include "prefill_prep.h"

using namespace pf;
using maavo_pf::kStream;
using maavo_pf::kToken;

constexpr int E = 2048, HD = 8192;

// ---- hyper-connections (spec 3.4) --------------------------------------------------------------------------------------------------------------------------
// The passes over the residual H [T][4 streams][2048] F32 between two blocks are in prefill_gemm.hip.

// rs[t][s] = 1 / rms(H[t][s]), for a hyper-connection without a block in front of it. One wave per row of 2048: grid = ceil(4 T / 8).
extern "C" __global__ __launch_bounds__(256) void pf_hc_scale(const float* H, float eps, int nrows, float* rs) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= nrows) return;
    const f32x4* x = reinterpret_cast<const f32x4*>(H + (size_t)(row >> 2) * kToken + (row & 3) * kStream) + l;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { const f32x4 v = x[j * 32]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor(ss, m);
    if (l == 0) rs[row] = 1.0f / sqrtf(ss / (float)E + eps);
}

// Behind the down projection: z is the sum of the parts of the four streams [T][ldz], which are pitch elements apart. lo16[t][k] = f16(silu(z / 4)) for k < 256, inj[t][s] = z[256 + s] / 4, if there are
// more than 256 values. grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_hc_lo(const float* z, int ldz, int nz, unsigned long long pitch, f16* lo16, float* inj) {
    const int t = blockIdx.x, k = threadIdx.x;
    const auto sum = [&](int i) { const float* p = z + (size_t)t * ldz + i; return p[0] + p[pitch] + p[2 * pitch] + p[3 * pitch]; };
    lo16[(size_t)t * 256 + k] = (f16)silu_f(sum(k) * 0.25f);
    if (k < nz - 256) inj[t * 4 + k] = sum(256 + k) * 0.25f;
}

// H[t][s] += y[t] 2 sigmoid(inj[t][s]), for a block that has no hyper-connection behind it. grid = T.
extern "C" __global__ __launch_bounds__(256) void pf_combine(float* H, const float* y, const float* inj) {
    const int t = blockIdx.x;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = j * 1024 + threadIdx.x * 4;
        const f32x4 v = *reinterpret_cast<const f32x4*>(y + (size_t)t * row32(E) + i);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            f32x4* const h = reinterpret_cast<f32x4*>(H + (size_t)t * kToken + s * kStream + i);
            const float w = 2.0f * sigm(inj[t * 4 + s]);
            f32x4 x = *h;
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = __builtin_fmaf(v[e], w, x[e]);
            *h = x;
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
    Eg[(size_t)t * row32(E) + idx] = v;
    Ebf[(size_t)t * row16(E) + idx] = f2bf_bits(v);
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
        kr[m] = key[(size_t)t * row32(HD) + s * E + i];
        hr[m] = H[(size_t)t * kToken + s * kStream + i];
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
        g[m] = value[(size_t)t * row32(E) + tid + 256 * m] * gate;
        sg += g[m] * g[m];
    }
    sg = block_sum(sg, sh);
    const float gs = 1.0f / sqrtf(sg / (float)E + eps);
    for (int m = 0; m < PER; ++m) {
        const int ch = s * E + tid + 256 * m;
        G[(size_t)t * row32(HD) + ch] = g[m];
        Nn[(size_t)t * row32(HD) + ch] = g[m] * gs * nc[ch];
    }
}

// H += G + silu(c), c the causal convolution of Nn with 4 taps, 3 tokens apart. hist [9][8192]: the 9 vectors in front of the chunk, oldest first. grid = (32, T).
extern "C" __global__ __launch_bounds__(256) void pf_ple_conv(float* H, const float* G, const float* Nn, const float* hist, const float* conv_w) {
    const int t = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    auto src = [&](int tt) -> float { return tt >= 0 ? Nn[(size_t)tt * row32(HD) + ch] : hist[(size_t)(9 + tt) * HD + ch]; };
    float sum = 0.f;
    sum += conv_w[ch * 4 + 0] * src(t - 9);
    sum += conv_w[ch * 4 + 1] * src(t - 6);
    sum += conv_w[ch * 4 + 2] * src(t - 3);
    sum += conv_w[ch * 4 + 3] * src(t);
    float& h = H[(size_t)t * kToken + (ch >> 11) * kStream + (ch & 2047)];
    h = h + (G[(size_t)t * row32(HD) + ch] + silu_f(sum));
}

// The history behind the first T tokens. grid = (32, 9).
extern "C" __global__ __launch_bounds__(256) void pf_ple_hist(const float* Nn, const float* hist_in, float* hist_out, int T) {
    const int j = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    const int tt = T - 9 + j;
    hist_out[(size_t)j * HD + ch] = tt >= 0 ? Nn[(size_t)tt * row32(HD) + ch] : hist_in[(size_t)(9 + tt) * HD + ch];
}

// ---- GDN (spec 3.5) ------------------------------------------------------------------------------------------------------------------------------------------
// The causal convolution (4 taps) of q, k and v with silu: u [T][8192], 64 rows of 128 channels, 16 of q, 16 of k and 32 of v, of which those of q and k are then normalised. Also the scalars of the scan,
// beta and the exponent gdec of the decay [T][32], and the state of the convolution behind the chunk: conv_in, conv_out [8192][3], the last 3 inputs, oldest first.
// A wave takes one row for 8 tokens. grid = (8, ceil(T / 8)).
extern "C" __global__ __launch_bounds__(256) void pf_gdn_conv(const f16* qkvz, const float* conv_w, const float* conv_in, float* conv_out, f16* u, const float* ba,
                                                              const float* dt, const float* A, float* beta, float* gdec, int T, float eps) {
    constexpr int R = 8;
    const int t0 = blockIdx.y * R, tid = threadIdx.x, ch = blockIdx.x * 1024 + tid * 4;
    float x[R + 3][4];   // the tokens t0 - 3 ..
    f32x4 taps[4];
    f16x4 raw[R + 3];
#pragma unroll
    for (int i = 0; i < R + 3; ++i) raw[i] = *reinterpret_cast<const f16x4*>(qkvz + (size_t)min(max(t0 - 3 + i, 0), T - 1) * row16(12288) + ch);
#pragma unroll
    for (int c = 0; c < 4; ++c) taps[c] = *reinterpret_cast<const f32x4*>(conv_w + (ch + c) * 4);
#pragma unroll
    for (int i = 0; i < R + 3; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) x[i][c] = t0 || i >= 3 ? (float)raw[i][c] : conv_in[(ch + c) * 3 + i];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float v[4], s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v[c] = silu_f(taps[c].x * x[i][c] + taps[c].y * x[i + 1][c] + taps[c].z * x[i + 2][c] + taps[c].w * x[i + 3][c]);
            s += v[c] * v[c];
        }
        const float scale = blockIdx.x < 4 ? __builtin_amdgcn_rsqf(sum32(s) + eps) : 1.f;
        if (t0 + i < T) *reinterpret_cast<f16x4*>(u + (size_t)(t0 + i) * row16(8192) + ch) = f16x4{(f16)(v[0] * scale), (f16)(v[1] * scale), (f16)(v[2] * scale), (f16)(v[3] * scale)};
    }
    if (t0 == 0)
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < 3; ++i) conv_out[(ch + c) * 3 + i] = T - 3 + i >= 0 ? (float)qkvz[(size_t)(T - 3 + i) * row16(12288) + ch + c] : conv_in[(ch + c) * 3 + T + i];
    const int t = t0 + (tid >> 5), j = tid & 31;
    if (blockIdx.x == 0 && t < T) {
        beta[t * 32 + j] = sigm(ba[t * 64 + j]);
        const float alpha = ba[t * 64 + 32 + j] + dt[j];
        gdec[t * 32 + j] = (alpha > 20.f ? alpha : log1pf(expf(alpha))) * A[j];
    }
}

// The state of the convolution behind the first n tokens of the chunk. grid = 32.
extern "C" __global__ __launch_bounds__(256) void pf_gdn_convstate(const f16* qkvz, const float* conv_in, float* conv_out, int n) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    for (int i = 0; i < 3; ++i) conv_out[ch * 3 + i] = n - 3 + i >= 0 ? (float)qkvz[(size_t)(n - 3 + i) * row16(12288) + ch] : conv_in[ch * 3 + n + i];
}

// The scan: per token the state S decays, S = exp(g_t) S, and takes the correction S += beta_t (v_t - S k_t) k_t^T; the output is S q_t. It runs over sub-chunks of 64 positions, all of it matrix products.
// With S0 the state in front of a sub-chunk, gamma_t = exp(G_t), G_t the sum of the exponents g of the sub-chunk up to t, and the rows t, s of the sub-chunk:
//   A[t][s] = beta_t exp(G_t - G_s) (k_t . k_s) for s < t,  M = (I + A)^-1 diag(beta)                          (pf_gdn_prep, F32 forward substitution)
//   P[t][s] = exp(G_t - G_s) (q_t . k_s) for s <= t                                                            (pf_gdn_prep)
//   R = V - diag(gamma) K S0^T,  U = M R                                     (U row t = the delta beta_t (v_t - S~_t k_t) of the per-token form)
//   O = diag(gamma) Q S0^T + P U,  S = gamma_last S0 + sum_s exp(G_last - G_s) u_s k_s^T                       (pf_gdn_scan, one sub-chunk after the other)
// All products are WMMA with F16 operands and F32 accumulation; the state is F32 and rounded to F16 only as an operand.
// Sub-chunks are aligned to absolute positions: sub-chunk c holds the rows v = 64 c + p, token t = v - a0 (a0 = pos0 & 63). For the rows outside [0, T) k is 0 in A and P, beta 0 and the exponent of the
// decay 0. They add exact zeros everywhere, so the result of a sub-chunk depends only on its tokens and its alignment: a run cut at a multiple of 64 gives the same bits as one uninterrupted run (cuts
// elsewhere round differently).
// From one kernel to the other, for the nch = ceil((a0 + T) / 64) sub-chunks, matrices in tiles of 16 x 16 F16 (row-major inside): Kt [nch][16 key heads][8][4] = K^T; M, P [nch][32][10], the lower tiles
// of the 64 x 64, tile (r, c <= r) at tri(r, c); gs [nch][32][2][64] F32: gamma_t, exp(G_last - G_t).
__device__ __forceinline__ int tri(int r, int c) { return r * (r + 1) / 2 + c; }
// Workgroup barrier that orders LDS only: __syncthreads() also waits for every outstanding global load and store
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// grid = (16 key heads, nch), block 256 (the key heads of one sub-chunk run together: they read the same token rows). Value heads kh and kh + 16 share the key head (and so K K^T and Q K^T).
extern "C" __global__ __launch_bounds__(256) void pf_gdn_prep(const f16* __restrict__ u, const float* __restrict__ beta, const float* __restrict__ gdec, int T, int a0,
                                                             f16* __restrict__ Kt, f16* __restrict__ Mt, f16* __restrict__ Pt, float* __restrict__ gs, int* taken) {
    constexpr int D = 128, KP = 136, AP = 68;
    __shared__ __attribute__((aligned(16))) unsigned char smem[2 * 64 * AP * 4 + 2 * 48 * 64 * 4];   // ks, qs [64][KP] F16, then A^T [2][64][AP] and Xs [2][48][64] F32
    __shared__ float sG[2][64], sB[2][64];
    f16* ks = reinterpret_cast<f16*>(smem);
    f16* qs = ks + 64 * KP;
    float* As = reinterpret_cast<float*>(smem);
    float* Xs = As + 2 * 64 * AP;
    const int ch = blockIdx.y, kh = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, lr = l & 15, hi = l >> 4;
    if (ch == 0 && kh == 0 && tid < 2) taken[tid] = 0;   // for pf_gdn_scan
    u32x4 xin[8];   // 64 rows x (q | k) x 16 vectors
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int t = ch * 64 + w + 8 * m - a0;
        xin[m] = t >= 0 && t < T ? *reinterpret_cast<const u32x4*>(u + (size_t)t * row16(8192) + hi * 2048 + kh * D + lr * 8) : u32x4{0, 0, 0, 0};
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) *reinterpret_cast<u32x4*>((hi ? ks : qs) + (w + 8 * m) * KP + lr * 8) = xin[m];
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
    // Gram tiles: ids 0..9 = K K^T, 10..19 = Q K^T, lower tiles (mi >= ni) in the order of tri. Wave w computes ids w, w + 8, w + 16.
    float8 acc[3];
    int tmi[3], tni[3];
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        acc[n] = float8{0, 0, 0, 0, 0, 0, 0, 0};
        const int id = w + 8 * n, tr = id % 10;
        const int mi = tr >= 6 ? 3 : tr >= 3 ? 2 : tr >= 1 ? 1 : 0;
        tmi[n] = mi;
        tni[n] = tr - tri(mi, 0);
        if (id < 20) {
            const f16* A = (id < 10 ? ks : qs) + (16 * mi + lr) * KP;
            const f16* B = ks + (16 * tni[n] + lr) * KP;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(A + 16 * k), ld_frag(B + 16 * k), acc[n]);
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {   // K^T
        const int idx = tid + 256 * m, d = idx >> 3, s = (idx & 7) * 8;
        f16 x[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = ks[(s + e) * KP + d];
        *reinterpret_cast<uint4*>(Kt + (((size_t)(ch * 16 + kh) * 8 + (d >> 4)) * 4 + (s >> 4)) * 256 + (d & 15) * 16 + (s & 15)) = *reinterpret_cast<const uint4*>(x);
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
                f16* pb = Pt + ((size_t)(ch * 32 + kh + 16 * h) * 10 + tri(mi, ni)) * 256;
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
        float* g = gs + (size_t)(ch * 32 + kh + 16 * h) * 128;
        g[p] = expf(sG[h][p]);
        g[64 + p] = expf(sG[h][63] - sG[h][p]);
    }
    __syncthreads();
    // (I + A)^-1 by forward substitution, one column s per thread (x_t = X[t][s]): x_t = [t == s] - sum_{r < t} A[t][r] x_r, summed in r order. Right-looking in
    // blocks of 16 rows: y holds the partial sums of the current block; the finished rows of the earlier blocks are read back from LDS (Xs). A is held transposed
    // (At[r][t] = A[t][r]) so that one row r gives the coefficients of 16 consecutive t as four broadcast float4 reads.
    if (tid < 128) {
        const int h = tid >> 6, s = tid & 63, ni = s >> 4;
        const float bs = sB[h][s];
        const float* At = As + h * 64 * AP;
        float* Xh = Xs + h * 48 * 64;
        f16* tb = Mt + (size_t)(ch * 32 + kh + 16 * h) * 10 * 256;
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
                if (ni <= b) tb[tri(b, ni) * 256 + rr * 16 + (s & 15)] = (f16)(xr * bs);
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

// Block 128 = 4 waves: a part of the work is 32 of the 128 columns of a value head. All of the kScanParts parts run at the same time, at most 5 waves per SIMD. A block takes the next part. On the WGP of the
// feed every load waits for those from the host memory, and the slowest part decides about the time: a block that starts there leaves its part to another one, as long as there are enough of them.
// taken: the parts that are taken, the blocks that left. grid = kScanBlocks.
// Wave w has the rows 16 w .. of K, Q, V, of K S0^T, Q S0^T, R and O; the state for the key dimensions 32 w .. 32 w + 31; and of U the tiles w & 1 of the columns, those for the rows 0 and 3 or 1 and 2 (in
// tiles), which take 5 products of tiles either way.
// The sub-chunks form one chain, and a load that is waited for in it stops the block. What they read is known in advance, so the operands from memory are one stream of fragments in the order of their use,
// of which AHEAD are under way. Every buffer in LDS is read before the barrier behind which it is written again.
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(5))) void pf_gdn_scan(const f16* u, const f16* Kt, const f16* Mt, const f16* Pt, const float* gs, const float* S_in,
                                                                                                      float* S_out, f16* o, int T, int a0, int nch, float* S_mid, int mid_ch, int* taken, const int* feed_home) {
    __shared__ int mine;
    if (threadIdx.x == 0)
        mine = __hip_atomic_load(feed_home, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != wgp_id() || atomicAdd(&taken[1], 1) >= maavo_pf::kScanBlocks - maavo_pf::kScanParts ? atomicAdd(&taken[0], 1)
                                                                                                                                                               : maavo_pf::kScanParts;
    __syncthreads();
    const int part = __builtin_amdgcn_readfirstlane(mine);
    if (part >= maavo_pf::kScanParts) return;
    constexpr int D = 128, SP = 136, TP = 72;   // pitches that spread a column of fragments over the banks of LDS
    constexpr int V0 = 16, M0 = V0 + 2, P0 = M0 + 5, K0 = P0 + 4, N = K0 + 8, AHEAD = 12;   // the stream of a sub-chunk: K and Q in turn, then V, M, P and K^T
    __shared__ __attribute__((aligned(16))) f16 S0[32 * SP], R[32 * TP], U[32 * TP], Ue[32 * TP], one[16 * 16];   // [column][key dimension], [column][row]; Ue[c][s] = exp(G_last - G_s) U[c][s]
    __shared__ float sg[2][64];
    const int j = part >> 2, c0 = (part & 3) * 32, kh = j & 15, tid = threadIdx.x, l = tid & 31, lr = l & 15, hi = l >> 4;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5), inner = w >> 1, uc = w & 1;
    const float isq = 1.0f / sqrtf((float)D);

    struct Step { const f16 *m, *p, *k; uint32_t row; };   // tiles of the sub-chunk; offset of the lane's row of u
    const auto step_of = [&](int ch) __attribute__((always_inline)) {
        const size_t tiles = (size_t)(ch * 32 + j) * 10 * 256;
        return Step{Mt + tiles, Pt + tiles, Kt + (size_t)((ch * 16 + kh) * 8 + 2 * w) * 4 * 256, (uint32_t)min(max(ch * 64 + 16 * w + lr - a0, 0), T - 1) * (uint32_t)(row16(8192) * 2)};
    };
    const f16* const uh = u + kh * D;
    const f16* const uv = u + 4096 + j * D + c0;
    uint32_t lane = lr * 32;
    const auto frag = [](const f16* base, uint32_t bytes, int more) __attribute__((always_inline)) {
        struct { u32x4 a, b; } v = {*at<const u32x4>(base, bytes, more), *at<const u32x4>(base, bytes, more + 16)};
        return __builtin_bit_cast(half16, v);
    };
    const auto load = [&](auto I, Step& s) __attribute__((always_inline)) -> half16 {
        here(s.row, lane);
        if constexpr (I < V0) return frag(uh + (I & 1 ? 0 : 2048), s.row, (I >> 1) * 32);
        else if constexpr (I < M0) return frag(uv, s.row, (I - V0) * 32);
        else if constexpr (I < P0) return frag(s.m + (I - M0 < 1 + inner ? tri(inner, I - M0) : tri(3 - inner, I - M0 - 1 - inner)) * 256, lane, 0);
        else if constexpr (I < K0) return frag(s.p + tri(w, min(I - P0, w)) * 256, lane, 0);   // the tiles above the diagonal are not used
        else return frag(s.k, lane, ((I - K0) & 1) * 2048 + ((I - K0) >> 1) * 512);
    };
    uint32_t cell = (hi * D + lr) * 4;
    const auto state = [&](auto* s, int i, int r) __attribute__((always_inline)) {   // value r of the lane in tile i
        here(cell);
        return at<std::remove_pointer_t<decltype(s)>>(s + (size_t)(j * D + c0 + 16 * (i >> 1) + (r & 4) * 2) * D + 32 * w, cell, ((r & 3) * 2 * D + 16 * (i & 1)) * 4);
    };

    float8 S[2][2];   // tiles [columns][key dimensions]
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) S[i >> 1][i & 1][r] = *state(S_in, i, r);
#pragma unroll
    for (int i = 0; i < 4; ++i)   // the matrix that turns V, which comes in rows, into the layout of a product
        if (tid < 64) one[tid * 4 + i] = (tid * 4 + i) % 17 == 0 ? 1.f16 : 0.f16;
    half16 f[N + AHEAD];   // the fragments of this sub-chunk and the first ones of the next
    Step now = step_of(0);
    each<AHEAD>([&](auto I) __attribute__((always_inline)) { f[I] = load(I, now); });
    float g = gs[j * 128 + tid];
    for (int ch = 0; ch < nch; ++ch) {
        const int behind = min(ch + 1, nch - 1);
        Step next = step_of(behind);
        const auto refill = [&](auto I) __attribute__((always_inline)) {   // fragment I has been used
            fence();
            if constexpr (I + AHEAD < N) f[I + AHEAD] = load(std::integral_constant<int, I + AHEAD>{}, now);
            else f[I + AHEAD] = load(std::integral_constant<int, I + AHEAD - N>{}, next);
            fence();
        };
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) S0[(16 * (i >> 1) + 2 * r + hi) * SP + 32 * w + 16 * (i & 1) + lr] = (f16)S[i >> 1][i & 1][r];
        sg[tid >> 6][tid & 63] = g;
        g = gs[(behind * 32 + j) * 128 + tid];
        lds_sync();

        float8 Y[2] = {}, Z[2] = {};
        each<8>([&](auto K) __attribute__((always_inline)) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const half16 b = ld_frag(S0 + (16 * c + lr) * SP + 16 * K);
                Y[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[2 * K], b, Y[c]);
                Z[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[2 * K + 1], b, Z[c]);
            }
            refill(std::integral_constant<int, 2 * K>{});
            refill(std::integral_constant<int, 2 * K + 1>{});
        });
        float gamma[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) gamma[r] = sg[0][16 * w + 2 * r + hi];
        const half16 unit = ld_frag(one + lr * 16);
        each<2>([&](auto C) __attribute__((always_inline)) {
#pragma unroll
            for (int r = 0; r < 8; ++r) { Y[C][r] *= -gamma[r]; Z[C][r] *= gamma[r]; }
            Y[C] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[V0 + C], unit, Y[C]);
            refill(std::integral_constant<int, V0 + C>{});
#pragma unroll
            for (int r = 0; r < 8; ++r) R[(16 * C + lr) * TP + 16 * w + 2 * r + hi] = (f16)Y[C][r];
        });
        const float last = sg[0][63];
        lds_sync();

        float8 un[2] = {};   // U for the rows of tile `inner` and of tile 3 - inner
        each<5>([&](auto I) __attribute__((always_inline)) {
            const half16 b = ld_frag(R + (16 * uc + lr) * TP + 16 * (I < 1 + inner ? I : I - 1 - inner));
            if constexpr (I == 0) un[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[M0 + I], b, un[0]);
            else if constexpr (I > 1) un[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[M0 + I], b, un[1]);
            else if (inner) un[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[M0 + I], b, un[0]);
            else un[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[M0 + I], b, un[1]);
            refill(std::integral_constant<int, M0 + I>{});
        });
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = 16 * (i ? 3 - inner : inner) + 2 * r + hi, at = (16 * uc + lr) * TP + p;
                U[at] = (f16)un[i][r];
                Ue[at] = (f16)(sg[1][p] * un[i][r]);
            }
        lds_sync();

        each<4>([&](auto K) __attribute__((always_inline)) {
            if (K <= w)
#pragma unroll
                for (int c = 0; c < 2; ++c) Z[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(f[P0 + K], ld_frag(U + (16 * c + lr) * TP + 16 * K), Z[c]);
            refill(std::integral_constant<int, P0 + K>{});
        });
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) S[i >> 1][i & 1][r] *= last;
        each<4>([&](auto K) __attribute__((always_inline)) {
            const half16 a[2] = {ld_frag(Ue + lr * TP + 16 * K), ld_frag(Ue + (16 + lr) * TP + 16 * K)};
            each<2>([&](auto I) __attribute__((always_inline)) {
#pragma unroll
                for (int c = 0; c < 2; ++c) S[c][I] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[c], f[K0 + 2 * K + I], S[c][I]);
                refill(std::integral_constant<int, K0 + 2 * K + I>{});
            });
        });
        const int t0 = ch * 64 + 16 * w - a0;   // the token of the wave's first row
        const auto put = [&](auto Whole) __attribute__((always_inline)) {
            uint32_t ofs = (uint32_t)(t0 + hi) * (row16(4096) * 2) + lr * 2;
#pragma unroll
            for (int r = 0; r < 8; ++r, ofs += 2 * row16(4096) * 2)
                if (Whole || (t0 + 2 * r + hi >= 0 && t0 + 2 * r + hi < T)) {
                    here(ofs);
#pragma unroll
                    for (int c = 0; c < 2; ++c) *at<f16>(o + j * D + c0, ofs, c * 32) = (f16)(Z[c][r] * isq);
                }
        };
        if (t0 >= 0 && t0 + 16 <= T) put(std::true_type{});
        else put(std::false_type{});
        if (ch == mid_ch) {   // a checkpoint position inside the chunk: what a chunk that ends here would leave
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) *state(S_mid, i, r) = S[i >> 1][i & 1][r];
        }
        now = next;
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) f[i] = f[N + i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) *state(S_out, i, r) = S[i >> 1][i & 1][r];
}

// o16[t][j] = f16(rmsnorm(o[t][j]) ssm_norm sigmoid(z[t][j])) for the 32 heads j of 128; z: the last 4096 columns of qkvz. A wave takes one head for 4 tokens: grid = (4, ceil(T / 4)).
extern "C" __global__ __launch_bounds__(256) void pf_gdn_out(const f16* o, const f16* qkvz, const float* ssm_norm, float eps, int T, f16* o16) {
    constexpr int R = 4;
    const int t0 = blockIdx.y * R, ch = blockIdx.x * 1024 + threadIdx.x * 4;
    const f32x4 norm = *reinterpret_cast<const f32x4*>(ssm_norm + (threadIdx.x & 31) * 4);
    f16x4 v[R], z[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const size_t t = min(t0 + i, T - 1);
        v[i] = *reinterpret_cast<const f16x4*>(o + t * row16(4096) + ch);
        z[i] = *reinterpret_cast<const f16x4*>(qkvz + t * row16(12288) + 8192 + ch);
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) s += (float)v[i][c] * (float)v[i][c];
        const float scale = __builtin_amdgcn_rsqf(sum32(s) / 128.f + eps);
        f16x4 r;
#pragma unroll
        for (int c = 0; c < 4; ++c) r[c] = (f16)((float)v[i][c] * scale * norm[c] * sigm((float)z[i][c]));
        if (t0 + i < T) *reinterpret_cast<f16x4*>(o16 + (size_t)(t0 + i) * row16(4096) + ch) = r;
    }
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
        if (t0 + row < T) __builtin_memcpy(&x, IQn + (size_t)(t0 + row) * row32(512) + (i & 63) * 8, sizeof x);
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

// The attention evaluates the tokens at the positions 2k and 2k + 1 together: they share the loads of K and V. A pair visits the union of the blocks its tokens selected (and of their tail blocks, which are not
// complete yet), and every token leaves out what it did not select.
constexpr int QT = 2;
constexpr int UB_NW = 1056;   // words of the bitmap: block ids up to 33791, positions up to 135167

// Union of the blocks of a pair in ascending order: block id | (1 << 28 when the first token has it) | (1 << 29 when the second one has it). Pair blockIdx.x: the positions 2 (pos0 / 2 + blockIdx.x) + (0, 1),
// not all of which need to be in the chunk. grid = pairs.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_union(const int* sel_all, int sel_stride, const int* nsel_all, int T, int pos0, unsigned* ub_all, int ub_stride, int* nub_all) {
    __shared__ unsigned bm[QT][UB_NW];
    __shared__ int csum[256];
    const int tile = blockIdx.x, t0 = tile * QT - (pos0 & 1), tid = threadIdx.x;
    const int tlast = min(T, t0 + QT) - 1;
    const int nw = (((pos0 + tlast + 1) >> 2) >> 5) + 1;
    if (nw > UB_NW) __builtin_trap();   // the host has checked the context against it
    for (int i = tid; i < QT * UB_NW; i += 256) (&bm[0][0])[i] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        const int t = t0 + q;
        if (t < 0 || t >= T) continue;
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
// Softmax over the cells of the union, 16 at a time, a wave of its own for every eighth tile; the waves add their sums up at the end. 16 rows: 2 tokens x the 8 heads of KV group blockIdx.y.
// O16[t][h] = f16(softmax(q k / 16) v sigmoid(gate)). grid = (pairs, 2).
// The products take an int8 value q as the half 1152 + q (halves_of). What the 1152 adds to a score, 1152 sum(query), is known and goes off again. The same with the sums over V; but there it would be large
// against the sum itself, and the products are not exact, so every other cell goes in as q - 1151. The scales of the rows of K and V are applied to the scores and to the weights.
// The weights p = 2^(score - ref) refer to a score near the highest one so far. They may grow up to 2^14 before all sums move to a new reference, so that happens a few times per wave only.
// K and V arrive as a stream of vectors that is AHEAD of its use, also across the end of a tile. The LDS operations of a wave take effect in the order of issue; the fences keep the compiler from changing it.
template <bool KV8>
__device__ __forceinline__ void qsa_attn(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub_all, int ub_stride, const int* nub_all, f16* O16, int T, int pos0, float kq_scale,
                                         const f16* Ks, const f16* Vs) {
#pragma clang fp contract(off)
    constexpr int EB = KV8 ? 1 : 2, NK = 16 * EB, NV = 8 * EB, AHEAD = 6;   // bytes of a value; vectors of 16 bytes that a thread loads of K and of V for a tile
    constexpr int QP = 264, PP = 24, OWN = 16 * PP * 2 + 64 * 16 * EB;       // pitches of the queries and of the weights; bytes of a wave: the weights and 64 columns of V, transposed
    __shared__ __attribute__((aligned(16))) f16 Qs[16 * QP];
    __shared__ __attribute__((aligned(16))) uint8_t own[8 * OWN > 16384 ? 8 * OWN : 16384];   // at the end: the sums [16][256] in F32
    __shared__ float ref_s[8][16], sum_s[8][16], bias[16];
    __shared__ unsigned ubs[2 * 513];
    const int tile = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, lr = tid & 15, hi = (tid >> 4) & 1, w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int t0 = tile * 2 - (pos0 & 1), nu = nub_all[tile], ncell = nu * 4, nchunk = (ncell + 15) >> 4;
    const unsigned* const ub = ub_all + (size_t)tile * ub_stride;
    for (int i = tid; i < nu; i += 256) ubs[i] = ub[i];
#pragma unroll
    for (int row = 0; row < 16; ++row) {
        const int t = t0 + (row >> 3);
        f16 q = (f16)Qn[(size_t)min(max(t, 0), T - 1) * row32(4096) + (g * 8 + (row & 7)) * 256 + tid];
        if (t < 0 || t >= T) q = 0;
        Qs[row * QP + tid] = q;
        const float s = sum16((float)q);
        if (lr == 0) (hi ? sum_s : ref_s)[w][row] = s;
    }
    __syncthreads();
    if (tid < 16) {
        float s = 0.f;
        for (int v = 0; v < 8; ++v) s = s + (ref_s[v][tid] + sum_s[v][tid]);
        bias[tid] = -1152.f * s;
    }
    __syncthreads();

    // The thread's cell in a tile: where its row begins in K, and where the thread's part of the row begins in V; the scales of the rows; the limits of its scores for the two tokens: -inf leaves the cell out
    struct Cell { uint32_t k, v; f16 ks, vs; float most[2]; };
    const auto cell = [&](int ch) __attribute__((always_inline)) {
        const int c = ch * 16 + lr;
        const unsigned e = ubs[min(c, ncell - 1) >> 2];
        const int pos = (int)(e & 0x0fffffffu) * 4 + (c & 3);
        const bool a = c < ncell && (e >> 28 & 1u) && pos <= pos0 + t0, b = c < ncell && (e >> 29 & 1u) && pos <= pos0 + t0 + 1;
        const uint32_t r = a || b ? pos : 0;   // row 0 is always there
        Cell x{r * (512 * EB), r * (512 * EB) + hi * (32 * EB), 1, 1, {a ? INFINITY : -INFINITY, b ? INFINITY : -INFINITY}};
        if constexpr (KV8) { x.ks = Ks[(size_t)r * 2 + g]; x.vs = Vs[(size_t)r * 2 + g]; }
        return x;
    };
    const uint8_t *const Kg = reinterpret_cast<const uint8_t*>(Kc) + g * (256 * EB), *const Vg = reinterpret_cast<const uint8_t*>(Vc) + g * (256 * EB);
    const auto fetch = [&](auto N, const Cell& x) __attribute__((always_inline)) -> u32x4 {   // vector N of a tile: K, then four times 64 columns of V, of which the thread has 32
        if constexpr (N < NK) return *at<const u32x4>(Kg, x.k, N * 16);
        else return *at<const u32x4>(Vg, x.v, (N - NK) / (2 * EB) * (64 * EB) + (N - NK) % (2 * EB) * 16);
    };
    f16* const pw = reinterpret_cast<f16*>(own + w * OWN);
    uint8_t* const vt = own + w * OWN + 16 * PP * 2;
    const uint32_t halves[2] = {0x05040100u, 0x03020706u}, bytes[2] = {0x06020400u, 0x03070105u};   // a thread and its partner swap halves or bytes: by the bit of the lane in which they differ
    const uint32_t swap2 = lr & 2 ? halves[1] : halves[0], swap1 = KV8 ? (lr & 1 ? bytes[1] : bytes[0]) : (lr & 1 ? halves[1] : halves[0]);

    const uint32_t flip = lr & 1 ? 0x7f7f7f7fu : 0x80808080u;   // q -> 127 - q or q + 128

    float8 acc[16] = {};
    float ref[8], sum[8] = {}, psum[8] = {};   // of the rows 2 i + hi: the reference, sum(p), the sum of the weights as they go into the products
#pragma unroll
    for (int i = 0; i < 8; ++i) ref[i] = -1e30f;
    u32x4 win[AHEAD];
    Cell now, next = cell(w);
    each<AHEAD>([&](auto N) __attribute__((always_inline)) { win[N] = fetch(N, next); });
    for (int ch = w; ch < nchunk; ch += 8) {
        now = next;
        next = cell(ch + 8);
        const auto refill = [&](auto N) __attribute__((always_inline)) {   // vector N has been used
            constexpr int M = N + AHEAD;
            if constexpr (M < NK + NV) win[N % AHEAD] = fetch(std::integral_constant<int, M>{}, now);
            else win[N % AHEAD] = fetch(std::integral_constant<int, M - NK - NV>{}, next);
        };
        float8 s;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = KV8 ? bias[2 * i + hi] : 0.f;
        each<16>([&](auto I) __attribute__((always_inline)) {
            uint32_t k[8];
            if constexpr (KV8) halves_of(win[I % AHEAD] ^ 0x80808080u, k);
            else each<8>([&](auto J) __attribute__((always_inline)) { k[J] = win[(2 * I + J / 4) % AHEAD][J % 4]; });
            fence<8>(k);
            each<EB>([&](auto J) __attribute__((always_inline)) { refill(std::integral_constant<int, I * EB + J>{}); });
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qs + lr * QP + I * 16), __builtin_bit_cast(half16, k), s);
            fence();
        });

        const float f = kq_scale * 1.44269504f * (float)now.ks, vs = (float)now.vs;
        float e[8], most = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) { e[i] = fminf(__builtin_fmaf(s[i], f, -ref[i]), now.most[i >> 2]); most = fmaxf(most, e[i]); }
        if (__any(most > 14.f)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float m = fminf(s[i] * f, now.most[i >> 2]);
                m = fmaxf(m, of_lane_xor<8>(m));
                m = fmaxf(m, of_lane_xor<4>(m));
                m = fmaxf(m, of_lane_xor<2>(m));
                m = fmaxf(m, of_lane_xor<1>(m));
                const float r = m - ref[i] > 14.f ? m - 7.f : ref[i], a = __builtin_amdgcn_exp2f(ref[i] - r);
                ref[i] = r;
                sum[i] *= a;
                psum[i] *= a;
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[j][i] *= a;
                e[i] = fminf(__builtin_fmaf(s[i], f, -r), now.most[i >> 2]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = __builtin_amdgcn_exp2f(e[i]);
            const f16 q = (f16)(p * vs);
            sum[i] += p;
            psum[i] += (float)q;
            pw[(2 * i + hi) * PP + lr] = q;
        }
        fence();
        const half16 pa = ld_frag(pw + lr * PP);
        fence();

        here(now.v, next.k);
        each<4>([&](auto P) __attribute__((always_inline)) {
            constexpr int N0 = NK + P * 2 * EB, W = 8 * EB;
            uint32_t x[W];   // of the thread's cell, the columns 32 hi + 4 i .. + 3 (int8) or 32 hi + 2 i, + 1 (F16) of the 64
            each<W>([&](auto J) __attribute__((always_inline)) { x[J] = win[(N0 + J / 4) % AHEAD][J % 4]; });
            fence<W>(x);
            each<2 * EB>([&](auto J) __attribute__((always_inline)) { refill(std::integral_constant<int, N0 + J>{}); });
            // Four (two) lanes swap, and a thread has one of these columns for four (two) cells
#pragma unroll
            for (int i = 0; i < W; ++i) {
                uint32_t v = x[i];
                if constexpr (KV8) { v ^= flip; v = __builtin_amdgcn_perm(of_lane_xor<2>(v), v, swap2); }
                v = __builtin_amdgcn_perm(of_lane_xor<1>(v), v, swap1);
                *reinterpret_cast<uint32_t*>(vt + (hi * 32 + (lr & (4 / EB - 1))) * (16 * EB) + (lr & ~(4 / EB - 1)) * EB + i * 64) = v;
            }
            fence();
            each<4>([&](auto J) __attribute__((always_inline)) {
                const uint8_t* const col = vt + (J * 16 + lr) * (16 * EB);
                half16 v;
                if constexpr (KV8) { uint32_t h[8]; halves_of(*reinterpret_cast<const u32x4*>(col), h, 0xe464u); v = __builtin_bit_cast(half16, h); }
                else v = ld_frag(reinterpret_cast<const f16*>(col));
                acc[P * 4 + J] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, v, acc[P * 4 + J]);
            });
            fence();
        });
    }

    // Every wave has its own references
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        psum[i] = KV8 ? sum16(psum[i] * (lr & 1 ? -1151.f : 1152.f)) : 0.f;
        const float s = sum16(sum[i]);
        if (lr == 0) { ref_s[w][2 * i + hi] = ref[i]; sum_s[w][2 * i + hi] = s; }
    }
    __syncthreads();
    float fac[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float m = -1e30f;
        for (int v = 0; v < 8; ++v) m = fmaxf(m, ref_s[v][2 * i + hi]);
        fac[i] = __builtin_amdgcn_exp2f(ref[i] - m);
    }
    float* const Of = reinterpret_cast<float*>(own);
    for (int turn = 0; turn < 8; ++turn) {
        if (w == turn) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float* const o = Of + (2 * i + hi) * 256 + j * 16 + lr;
                    const float v = acc[j][i] - psum[i];
                    *o = turn == 0 ? v * fac[i] : __builtin_fmaf(v, fac[i], *o);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int row = 0; row < 16; ++row) {
        const int t = t0 + (row >> 3), h = g * 8 + (row & 7);
        if (t < 0 || t >= T) continue;
        float m = -1e30f, s = 0.f;
        for (int v = 0; v < 8; ++v) m = fmaxf(m, ref_s[v][row]);
        for (int v = 0; v < 8; ++v) s = __builtin_fmaf(sum_s[v][row], __builtin_amdgcn_exp2f(ref_s[v][row] - m), s);
        const float gate = Qf[(size_t)t * row32(8192) + h * 512 + 256 + tid];
        O16[(size_t)t * row16(4096) + h * 256 + tid] = (f16)(Of[row * 256 + tid] / s * sigm(gate));
    }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) void pf_qsa_attn_f16(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                  int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    qsa_attn<false>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) void pf_qsa_attn_i8(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                 int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    qsa_attn<true>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}

// ---- MoE (spec 3.7) ------------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float xor_f(float v, int m) {
    switch (m) {
        case 1: return of_lane_xor<1>(v);
        case 2: return of_lane_xor<2>(v);
        case 4: return of_lane_xor<4>(v);
        case 8: return of_lane_xor<8>(v);
        default: return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    }
}
__device__ __forceinline__ int xor_i(int v, int m) { return __float_as_int(xor_f(__int_as_float(v), m)); }

// The routes of the tokens: ids [T][8] the experts with the highest probabilities, wts [T][8] these probabilities over their sum, sgate [T] = sigmoid(a gate_w) for the shared expert. One wave per token:
// grid = ceil(T / 8).
extern "C" __global__ __launch_bounds__(256) void pf_route(const float* logits, const float* gate_w, const f16* a16, int T, int* ids, float* wts, float* sgate) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (t >= T) return;
    // of the experts, the lane has 32 j + l
    float p[8], mx = -INFINITY, sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { p[j] = logits[(size_t)t * 256 + 32 * j + l]; mx = fmaxf(mx, p[j]); }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xor_f(mx, m));
#pragma unroll
    for (int j = 0; j < 8; ++j) { p[j] = expf(p[j] - mx); sum += p[j]; }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sum += xor_f(sum, m);
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] *= 1.0f / sum;
    int id[8];
    float w[8];
    double all = 0.0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = p[0];
        int e = l;
#pragma unroll
        for (int j = 1; j < 8; ++j)
            if (p[j] > v) { v = p[j]; e = 32 * j + l; }   // of equal ones the first
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = xor_f(v, m);
            const int oe = xor_i(e, m);
            if (ov > v || (ov == v && oe < e)) { v = ov; e = oe; }
        }
        id[r] = e;
        w[r] = v;
        all += (double)v;
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = e == 32 * j + l ? -1.f : p[j];
    }
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = q * 256 + l * 8;
        const f16x4* const a = reinterpret_cast<const f16x4*>(a16 + (size_t)t * row16(E) + i);
        const f32x4* const g = reinterpret_cast<const f32x4*>(gate_w + i);
#pragma unroll
        for (int e = 0; e < 8; ++e) s = __builtin_fmaf((float)a[e >> 2][e & 3], g[e >> 2][e & 3], s);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) s += xor_f(s, m);
    if (l != 0) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) { ids[t * 8 + r] = id[r]; wts[t * 8 + r] = w[r] / fmaxf((float)all, 6.103515625e-5f); }
    sgate[t] = sigm(s);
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
    if (tid == 0) { routes = 0; over = 0; __hip_atomic_store(f.home, wgp_id(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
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
    if (tid == 0) __hip_atomic_store(f.home, -1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
    for (int k = 0; k < 8; ++k) { rowp[k] = (size_t)slot_pos[t * 8 + k] * row16(nc); wk[k] = wts[t * 8 + k]; }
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
        const float2 sh = *reinterpret_cast<const float2*>(shout + (size_t)t * row32(E) + c0 + i);
        *reinterpret_cast<float2*>(y + (size_t)t * row32(E) + c0 + i) = make_float2(o0 + sh.x * sg, o1 + sh.y * sg);
    }
}

// ---- MTP cache fill (spec 7) ---------------------------------------------------------------------------------------------------------------------------------
// X[s][t][4096] = F16 [ rmsnorm(emb_t) * enorm | (rmsnorm(h_{t-1} over all 8192) * hnorm)[s] ] with h_{-1} = hprev [8192] (the hidden state of the position before the chunk; zeros at position 0).
// emb [T][2048]: token embeddings, H: final residual of the chunk. grid = T, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_mtp_prep(const float* emb, const float* H, const float* hprev, const float* enorm, const float* hnorm, float eps, f16* X, int T) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) ss += emb[(size_t)t * row32(E) + i] * emb[(size_t)t * row32(E) + i];
    ss = block_sum(ss, sh);
    const float es = 1.0f / sqrtf(ss / (float)E + eps);
    const float* const hrow = t == 0 ? hprev : H + (size_t)(t - 1) * kToken;
    const int stream = t == 0 ? E : kStream;
    float sq = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s)
        for (int i = threadIdx.x; i < E; i += 256) { const float v = hrow[s * stream + i]; sq += v * v; }
    sq = block_sum(sq, sh);
    const float hs = 1.0f / sqrtf(sq / (float)HD + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const f16 v = (f16)(emb[(size_t)t * row32(E) + i] * es * enorm[i]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            f16* const x = X + ((size_t)s * T + t) * row16(2 * E) + i;
            x[0] = v;
            x[E] = (f16)(hrow[s * stream + i] * hs * hnorm[s * E + i]);
        }
    }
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
        for (int s = 0; s < 4; ++s) reinterpret_cast<u32x4*>(H + (size_t)t * kToken + s * kStream)[i] = v;
        if (emb) reinterpret_cast<u32x4*>(emb + (size_t)t * row32(E))[i] = v;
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
