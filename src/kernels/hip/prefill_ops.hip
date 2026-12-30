// Batched prefill ops (M6.1, docs/spec/prefill_design.md section 3): everything between the GEMMs, for a chunk of T tokens of one sequence.
// Each kernel mirrors the matching N = 1 op of ops.hip (and the CPU reference of src/cpu/ref/layers.cpp), with the token index as an extra grid dimension.
// Wave size 32. Reductions are deterministic (fixed order).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "decode_params.h"
#include "prefill_common.h"
#include "kv_guard.h"

using namespace pf;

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
__device__ __forceinline__ int block_sum_i(int v, int* sh) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

constexpr int E = 2048, HD = 8192;

// M11.3b: prefill_image.hip compiles this file with M113_IMG = 1 and gets only pf_qsa_prep and pf_qsa_pool, with the rotary positions from a table: mrope[r - mrope0] = (t, h, w) of rank r.
// Without the macro ROPE_POS(rank) is the rank, and the code object is unchanged.
#ifndef M113_IMG
#define M113_IMG 0
#endif
#if M113_IMG
#define ROPE_POS(rank) mrope[((rank) - mrope0) * 3 + threadIdx.x % 3]
#define IMG_PARAMS , const int* mrope, int mrope0
#else
#define ROPE_POS(rank) (rank)
#define IMG_PARAMS
#endif

#if !M113_IMG

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Hyper-connections (spec 3.4). H: F32 [T][8192].
// One wave per (token, stream) row of 2048 (no block barriers): grid = ceil(T * 4 / 8), block 256 (8 rows). xn16[t][s*2048 + i] = f16(rmsnorm(H[t][s]) * gamma[s*2048 + i]).
extern "C" __global__ __launch_bounds__(256) void pf_hc_norm(const float* H, const float* gamma, f16* xn16, float eps, int nrows, float* rs) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= nrows) return;
    const int t = row >> 2, s = row & 3;
    const float* x = H + (size_t)t * HD + s * E;
    const float* gm = gamma + s * E;
    // M5.5: gamma is loaded together with the row (before the reduction), so its latency is not exposed after the shuffle tree; the arithmetic is unchanged
    // (per-lane sequential sum over j, then xor-shuffle over 32 lanes).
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
    if (rs && l == 0) rs[row] = scale;   // M6.3: the scale of every (token, stream) row, for the fused mix epilogue
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 g = gv[j];
        f16 o[4] = {(f16)(xv[j].x * scale * g.x), (f16)(xv[j].y * scale * g.y), (f16)(xv[j].z * scale * g.z), (f16)(xv[j].w * scale * g.w)};
        *reinterpret_cast<uint2*>(xn16 + (size_t)t * HD + s * E + j * 128 + l * 4) = *reinterpret_cast<const uint2*>(o);
    }
}

// z: nsplit partial sums [nsplit][T][ldz] F32 (down projection, split-K: summed here in order 0..nsplit-1). lo16[t][k] = f16(silu(z * 0.25)) for k < 256;
// inj[t][s] = z[256 + s] * 0.25 when nz > 256. grid = T, block 256. pstride = elements between two partial sums.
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

// a[t][i] = 0.25 * sum_s xn[t][s][i] * sigmoid(gate[t][s*2048 + i]); written as F32, F16 and BF16. grid = T, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_hc_mix(const float* H, const float* gamma, const float* gate, float eps, float* a32, f16* a16, unsigned short* abf) {
    __shared__ float sh4[4][8];
    const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const float* x = H + (size_t)t * HD;
    const float* g = gate + (size_t)t * HD;
    float4 xv[4][2];
    float ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            xv[s][j] = *reinterpret_cast<const float4*>(x + s * E + j * 1024 + tid * 4);
            a += xv[s][j].x * xv[s][j].x + xv[s][j].y * xv[s][j].y + xv[s][j].z * xv[s][j].z + xv[s][j].w * xv[s][j].w;
        }
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor(a, m);
        ss[s] = a;
    }
    if (l == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) sh4[s][w] = ss[s];
    }
    __syncthreads();
    float scale[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += sh4[s][i];
        scale[s] = 1.0f / sqrtf(a / (float)E + eps);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 gm = *reinterpret_cast<const float4*>(gamma + s * E + j * 1024 + tid * 4);
            const float4 gt = *reinterpret_cast<const float4*>(g + s * E + j * 1024 + tid * 4);
            sum[0] += xv[s][j].x * scale[s] * gm.x * sigm(gt.x);
            sum[1] += xv[s][j].y * scale[s] * gm.y * sigm(gt.y);
            sum[2] += xv[s][j].z * scale[s] * gm.z * sigm(gt.z);
            sum[3] += xv[s][j].w * scale[s] * gm.w * sigm(gt.w);
        }
        float4 v = make_float4(0.25f * sum[0], 0.25f * sum[1], 0.25f * sum[2], 0.25f * sum[3]);
        const size_t o = (size_t)t * E + j * 1024 + tid * 4;
        *reinterpret_cast<float4*>(a32 + o) = v;
        if (a16) {
            f16 h[4] = {(f16)v.x, (f16)v.y, (f16)v.z, (f16)v.w};
            *reinterpret_cast<uint2*>(a16 + o) = *reinterpret_cast<const uint2*>(h);
        }
        if (abf) {
            unsigned short h[4] = {f2bf_bits(v.x), f2bf_bits(v.y), f2bf_bits(v.z), f2bf_bits(v.w)};
            *reinterpret_cast<uint2*>(abf + o) = *reinterpret_cast<const uint2*>(h);
        }
    }
}

// H[t][s][i] = y[t][i] * (sigmoid(inj[t][s]) * 2) + H[t][s][i]. grid = T, block 256.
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

// M6.3: pf_combine fused with the RMS norm of the NEXT hyper-connection op: after H += y * w the four stream rows are normalised with `gamma` (the next op's norm weights) into
// xn16 (F16, the A operand of its down GEMM) and the scale of every row is stored to rs[t * 4 + s]. Removes the separate pf_hc_norm pass over H. grid = T, block 256.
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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// PLE (spec 3.3), block 1. eng: [T][16][row_bytes = 72] IQ4_NL rows. Eg32 / Ebf: [T][2048].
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

// grid = T * 4 (token, stream), block 256: gate, G = value * gate, Nn = rmsnorm(G) * norm_conv. key: [T][8192], value: [T][2048].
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

// dilated causal conv (taps 4, dilation 3) + residual update: H += G + silu(C). hist: [9][8192] oldest first (the 9 vectors before this chunk). grid = (32, T), block 256.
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

// new history = the 9 last N vectors of the sequence (hist_in = the 9 before the chunk). grid = (32, 9), block 256.
extern "C" __global__ __launch_bounds__(256) void pf_ple_hist(const float* Nn, const float* hist_in, float* hist_out, int T) {
    const int j = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    const int tt = T - 9 + j;
    hist_out[(size_t)j * HD + ch] = tt >= 0 ? Nn[(size_t)tt * HD + ch] : hist_in[(size_t)(9 + tt) * HD + ch];
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Gated DeltaNet (spec 3.5). qkvz: [T][12288], ba: [T][64], u: [T][8192].
// grid = (32, T): conv over the 8192 qkv channels (+ silu), 256 channels per block. conv_in / conv_out: [8192][3] (oldest first), distinct buffers.
// Block (0, t) also computes beta and the decay exponent of the 32 heads.
extern "C" __global__ __launch_bounds__(256) void pf_gdn_conv(const float* qkvz, const float* conv_w, const float* conv_in, float* conv_out, float* u, const float* ba,
                                                             const float* dt, const float* A, float* beta, float* gdec, int T) {
    const int t = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    auto samp = [&](int tt) -> float { return tt >= 0 ? qkvz[(size_t)tt * 12288 + ch] : conv_in[(size_t)ch * 3 + 3 + tt]; };
    float sum = 0.f;
    sum += conv_w[ch * 4 + 0] * samp(t - 3);
    sum += conv_w[ch * 4 + 1] * samp(t - 2);
    sum += conv_w[ch * 4 + 2] * samp(t - 1);
    sum += conv_w[ch * 4 + 3] * samp(t);
    u[(size_t)t * 8192 + ch] = silu_f(sum);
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

// M6.6c: the conv state (the last 3 conv inputs, oldest first) after the first Tm rows of the call; conv_in as in pf_gdn_conv. grid = 32, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_gdn_convstate(const float* qkvz, const float* conv_in, float* conv_out, int Tm) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    for (int j = 0; j < 3; ++j) {
        const int tt = Tm - 3 + j;
        conv_out[(size_t)ch * 3 + j] = tt >= 0 ? qkvz[(size_t)tt * 12288 + ch] : conv_in[(size_t)ch * 3 + 3 + tt];
    }
}

// L2-normalise q and k heads in place: x * (1 / sqrt(sum x^2 / 128 + eps / 128)) * (1 / sqrt(128)). grid = T * 32 (16 q heads, then 16 k heads), block 128.
extern "C" __global__ __launch_bounds__(128) void pf_gdn_norm(float* u, float eps) {
    __shared__ float sh[32];
    constexpr int D = 128;
    const int t = blockIdx.x >> 5, h = blockIdx.x & 31, c = threadIdx.x;
    float* x = u + (size_t)t * 8192 + (h < 16 ? h * D : 2048 + (h - 16) * D);
    const float v = x[c];
    const float s = block_sum(v * v, sh);
    x[c] = v * (1.0f / sqrtf(s / (float)D + eps / (float)D)) * (1.0f / sqrtf((float)D));
}

// The delta-rule recurrence. One column c of one V head j (its state row S[j][c][0..127]) is owned by TWO adjacent lanes, each holding 64 of the 128 key dimensions in registers
// (the dot products S.k and S.q are completed with one shuffle each: no register spills, twice the waves). The columns are independent, so a block of 64 columns
// (grid = 32 heads * 2, 128 threads) runs the whole chunk sequentially in token order. S: [32][128 (c)][128 (i)] (the layout of gdn_step / the window kernel).
// o[t][j*128 + c] = (S . q) / sqrt(128). Tokens are processed in batches of 16: q, k, exp(g), beta and v of the batch go through LDS (all global loads of a batch are issued
// before the first dependent operation: the scan is latency bound).
extern "C" __global__ __launch_bounds__(128) void pf_gdn_scan(const float* u, const float* beta, const float* gdec, const float* S_in, float* S_out, float* o, int T) {
    constexpr int D = 128, H2 = 64, TT = 16;
    __shared__ __attribute__((aligned(16))) float kq[TT][2][D + 4];   // M6.3: the second 64-element half is padded by 4 floats: the two halves read different banks (was a 2-way LDS conflict)
    __shared__ float sdec[TT], sbet[TT], sv[TT][64];
    const int j = blockIdx.x >> 1, cl = threadIdx.x >> 1, hf = threadIdx.x & 1, c = (blockIdx.x & 1) * 64 + cl, kh = j & 15, ho = hf * H2;
    float r[H2];
    const float* row = S_in + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < H2; i += 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + i);
        r[i] = v4.x; r[i + 1] = v4.y; r[i + 2] = v4.z; r[i + 3] = v4.w;
    }
    const float isq = 1.0f / sqrtf((float)D);
    for (int t0 = 0; t0 < T; t0 += TT) {
        const int nt = min(TT, T - t0);
        __syncthreads();
        if (hf == 0) {
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) sv[tt][cl] = tt < nt ? u[(size_t)(t0 + tt) * 8192 + 4096 + j * D + c] : 0.f;
        }
        for (int idx = threadIdx.x; idx < nt * 2 * 32; idx += 128) {   // 32 float4 per (token, q|k)
            const int tt = idx >> 6, qk = (idx >> 5) & 1, v = idx & 31;
            const float4 x = *reinterpret_cast<const float4*>(u + (size_t)(t0 + tt) * 8192 + (qk ? 2048 : 0) + kh * D + v * 4);
            *reinterpret_cast<float4*>(&kq[tt][qk ? 1 : 0][v * 4 + (v >= 16 ? 4 : 0)]) = x;
        }
        if (threadIdx.x < nt) {
            sdec[threadIdx.x] = expf(gdec[(t0 + threadIdx.x) * 32 + j]);
            sbet[threadIdx.x] = beta[(t0 + threadIdx.x) * 32 + j];
        }
        __syncthreads();
#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const float decay = sdec[tt], bt = sbet[tt];
            const float* kk = &kq[tt][1][hf ? H2 + 4 : 0];
            const float* qq = &kq[tt][0][hf ? H2 + 4 : 0];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int i = 0; i < H2; i += 4) {   // 16-byte LDS reads (kk, qq are 16-byte aligned: ho is 0 or 64 floats)
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i);
                r[i] *= decay; r[i + 1] *= decay; r[i + 2] *= decay; r[i + 3] *= decay;
                s0 += r[i] * k4.x;
                s1 += r[i + 1] * k4.y;
                s2 += r[i + 2] * k4.z;
                s3 += r[i + 3] * k4.w;
            }
            float sk = (s0 + s1) + (s2 + s3);
            sk += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sk), 0xB1, 0xF, 0xF, false));   // M6.3: DPP quad-perm swap of adjacent lanes (was ds_bpermute)
            const float delta = (sv[tt][cl] - sk) * bt;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int i = 0; i < H2; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i), q4 = *reinterpret_cast<const float4*>(qq + i);
                r[i] += k4.x * delta; r[i + 1] += k4.y * delta; r[i + 2] += k4.z * delta; r[i + 3] += k4.w * delta;
                o0 += r[i] * q4.x;
                o1 += r[i + 1] * q4.y;
                o2 += r[i + 2] * q4.z;
                o3 += r[i + 3] * q4.w;
            }
            float so = (o0 + o1) + (o2 + o3);
            so += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(so), 0xB1, 0xF, 0xF, false));
            if (hf == 0) o[(size_t)(t0 + tt) * 4096 + j * D + c] = so * isq;
        }
    }
    float* orow = S_out + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < H2; i += 4) *reinterpret_cast<float4*>(orow + i) = make_float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
}

// M6.4: pf_gdn_scan with the global loads of a batch software-pipelined. pf_gdn_scan issues the loads of a batch one at a time, each followed by a wait
// (about 25 serialised memory round trips per 16 tokens), which dominated its time. Here every thread loads its share of batch b + 1 into registers
// (8 float4 of q / k, 8 floats of v, decay and beta) before the 16 tokens of batch b are computed, and stores them to LDS after the batch. The arithmetic,
// its order and the LDS layout are those of pf_gdn_scan (bit-identical output and state). grid = 64, block 128.
extern "C" __global__ __launch_bounds__(128) void pf_gdn_scan2(const float* u, const float* beta, const float* gdec, const float* S_in, float* S_out, float* o, int T) {
    constexpr int D = 128, H2 = 64, TT = 16;
    __shared__ __attribute__((aligned(16))) float kq[TT][2][D + 4];
    __shared__ float sdec[TT], sbet[TT], sv[TT][64];
    const int j = blockIdx.x >> 1, cl = threadIdx.x >> 1, hf = threadIdx.x & 1, c = (blockIdx.x & 1) * 64 + cl, kh = j & 15, ho = hf * H2;
    const int tid = threadIdx.x;
    float r[H2];
    const float* row = S_in + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < H2; i += 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + i);
        r[i] = v4.x; r[i + 1] = v4.y; r[i + 2] = v4.z; r[i + 3] = v4.w;
    }
    const float isq = 1.0f / sqrtf((float)D);
    // prefetch registers of one batch: q / k float4 number idx = tid + 128 m (m = 0..7): token idx >> 6, q|k (idx >> 5) & 1, vector idx & 31;
    // v of token (tid >> 6) + 2 m, column tid & 63 of this block; decay exponent and beta of token tid (tid < 16)
    float4 pqk[8];
    float pv[8], pg = 0.f, pb = 0.f;
    const int vcol = (blockIdx.x & 1) * 64 + (tid & 63);
    auto fetch = [&](int t0) {
        const int nt = min(TT, T - t0);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + 128 * m, tt = idx >> 6, qk = (idx >> 5) & 1, v = idx & 31;
            pqk[m] = tt < nt ? *reinterpret_cast<const float4*>(u + (size_t)(t0 + tt) * 8192 + (qk ? 2048 : 0) + kh * D + v * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int tt = (tid >> 6) + 2 * m;
            pv[m] = tt < nt ? u[(size_t)(t0 + tt) * 8192 + 4096 + j * D + vcol] : 0.f;
        }
        if (tid < nt) {
            pg = gdec[(t0 + tid) * 32 + j];
            pb = beta[(t0 + tid) * 32 + j];
        }
    };
    if (T > 0) fetch(0);
    for (int t0 = 0; t0 < T; t0 += TT) {
        const int nt = min(TT, T - t0);
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + 128 * m, tt = idx >> 6, qk = (idx >> 5) & 1, v = idx & 31;
            if (tt < nt) *reinterpret_cast<float4*>(&kq[tt][qk ? 1 : 0][v * 4 + (v >= 16 ? 4 : 0)]) = pqk[m];
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) sv[(tid >> 6) + 2 * m][tid & 63] = pv[m];
        if (tid < nt) {
            sdec[tid] = expf(pg);
            sbet[tid] = pb;
        }
        __syncthreads();
        if (t0 + TT < T) fetch(t0 + TT);
#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const float decay = sdec[tt], bt = sbet[tt];
            const float* kk = &kq[tt][1][hf ? H2 + 4 : 0];
            const float* qq = &kq[tt][0][hf ? H2 + 4 : 0];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int i = 0; i < H2; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i);
                r[i] *= decay; r[i + 1] *= decay; r[i + 2] *= decay; r[i + 3] *= decay;
                s0 += r[i] * k4.x;
                s1 += r[i + 1] * k4.y;
                s2 += r[i + 2] * k4.z;
                s3 += r[i + 3] * k4.w;
            }
            float sk = (s0 + s1) + (s2 + s3);
            sk += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sk), 0xB1, 0xF, 0xF, false));
            const float delta = (sv[tt][cl] - sk) * bt;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int i = 0; i < H2; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i), q4 = *reinterpret_cast<const float4*>(qq + i);
                r[i] += k4.x * delta; r[i + 1] += k4.y * delta; r[i + 2] += k4.z * delta; r[i + 3] += k4.w * delta;
                o0 += r[i] * q4.x;
                o1 += r[i + 1] * q4.y;
                o2 += r[i + 2] * q4.z;
                o3 += r[i + 3] * q4.w;
            }
            float so = (o0 + o1) + (o2 + o3);
            so += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(so), 0xB1, 0xF, 0xF, false));
            if (hf == 0) o[(size_t)(t0 + tt) * 4096 + j * D + c] = so * isq;
        }
    }
    float* orow = S_out + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < H2; i += 4) *reinterpret_cast<float4*>(orow + i) = make_float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
}

// og16[t][j*128 + c] = f16(rmsnorm(o_j) * ssm_norm[c] * sigmoid(z)); z = qkvz[t][8192 + j*128 + c]. grid = T * 32, block 128.

// M6.5: the scan of pf_gdn_scan2 with the key dimension of a state row split over KS lanes (KS = 2 is pf_gdn_scan2's arithmetic, bit-identical).
// grid = 64 (head j = blockIdx >> 1, value columns (blockIdx & 1) * 64 ..), block 64 * KS: lane = (column, part); part owns keys part * 128 / KS ..
// More lanes per state row = more waves in flight and a shorter dependent chain per token; the dot products are summed in a different order for KS > 2.
template <int M>
__device__ __forceinline__ float dpp_xm(float v) {   // value of lane (l ^ M) within the 16-lane row (DPP16 row_xmask, gfx10+), M < 16
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xf, 0xf, false));
}
template <int KS>
__device__ __forceinline__ float part_sum(float v) {
    if constexpr (KS == 2) return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
    if constexpr (KS == 4) {
        v += dpp_xm<1>(v);
        v += dpp_xm<2>(v);
        return v;
    }
}
template <int KS>
__device__ __forceinline__ void gdn_scan_ks(const float* u, const float* beta, const float* gdec, const float* S_in, float* S_out, float* o, int T) {
    constexpr int D = 128, HK = D / KS, TT = 16, NT = 64 * KS, NQ = TT * 2 * 32 / NT, NV = TT * 64 / NT, VP = 32 / KS;
    __shared__ __attribute__((aligned(16))) float kq[TT][2][D + 4 * KS];
    __shared__ float sdec[TT], sbet[TT], sv[TT][64];
    const int tid = threadIdx.x, j = blockIdx.x >> 1, cl = tid / KS, part = tid % KS, c = (blockIdx.x & 1) * 64 + cl, kh = j & 15, ho = part * HK, po = part * (HK + 4);
    float r[HK];
    const float* row = S_in + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < HK; i += 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + i);
        r[i] = v4.x; r[i + 1] = v4.y; r[i + 2] = v4.z; r[i + 3] = v4.w;
    }
    const float isq = 1.0f / sqrtf((float)D);
    float4 pqk[NQ];
    float pv[NV], pg = 0.f, pb = 0.f;
    const int cbase = (blockIdx.x & 1) * 64;
    auto fetch = [&](int t0) {
        const int nt = min(TT, T - t0);
#pragma unroll
        for (int m = 0; m < NQ; ++m) {
            const int idx = tid + NT * m, tt = idx >> 6, qk = (idx >> 5) & 1, v = idx & 31;
            pqk[m] = tt < nt ? *reinterpret_cast<const float4*>(u + (size_t)(t0 + tt) * 8192 + (qk ? 2048 : 0) + kh * D + v * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NV; ++m) {
            const int idx = tid + NT * m, tt = idx >> 6;
            pv[m] = tt < nt ? u[(size_t)(t0 + tt) * 8192 + 4096 + j * D + cbase + (idx & 63)] : 0.f;
        }
        if (tid < nt) {
            pg = gdec[(t0 + tid) * 32 + j];
            pb = beta[(t0 + tid) * 32 + j];
        }
    };
    if (T > 0) fetch(0);
    for (int t0 = 0; t0 < T; t0 += TT) {
        const int nt = min(TT, T - t0);
        __syncthreads();
#pragma unroll
        for (int m = 0; m < NQ; ++m) {
            const int idx = tid + NT * m, tt = idx >> 6, qk = (idx >> 5) & 1, v = idx & 31;
            if (tt < nt) *reinterpret_cast<float4*>(&kq[tt][qk][v * 4 + (v / VP) * 4]) = pqk[m];
        }
#pragma unroll
        for (int m = 0; m < NV; ++m) { const int idx = tid + NT * m; sv[idx >> 6][idx & 63] = pv[m]; }
        if (tid < nt) {
            sdec[tid] = expf(pg);
            sbet[tid] = pb;
        }
        __syncthreads();
        if (t0 + TT < T) fetch(t0 + TT);
#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const float decay = sdec[tt], bt = sbet[tt];
            const float* kk = &kq[tt][1][po];
            const float* qq = &kq[tt][0][po];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int i = 0; i < HK; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i);
                r[i] *= decay; r[i + 1] *= decay; r[i + 2] *= decay; r[i + 3] *= decay;
                s0 += r[i] * k4.x;
                s1 += r[i + 1] * k4.y;
                s2 += r[i + 2] * k4.z;
                s3 += r[i + 3] * k4.w;
            }
            const float sk = part_sum<KS>((s0 + s1) + (s2 + s3));
            const float delta = (sv[tt][cl] - sk) * bt;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int i = 0; i < HK; i += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(kk + i), q4 = *reinterpret_cast<const float4*>(qq + i);
                r[i] += k4.x * delta; r[i + 1] += k4.y * delta; r[i + 2] += k4.z * delta; r[i + 3] += k4.w * delta;
                o0 += r[i] * q4.x;
                o1 += r[i + 1] * q4.y;
                o2 += r[i + 2] * q4.z;
                o3 += r[i + 3] * q4.w;
            }
            const float so = part_sum<KS>((o0 + o1) + (o2 + o3));
            if (part == 0) o[(size_t)(t0 + tt) * 4096 + j * D + c] = so * isq;
        }
    }
    float* orow = S_out + ((size_t)j * D + c) * D + ho;
#pragma unroll
    for (int i = 0; i < HK; i += 4) *reinterpret_cast<float4*>(orow + i) = make_float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
}
extern "C" __global__ __launch_bounds__(128) void pf_gdn_scan3_k2(const float* u, const float* beta, const float* gdec, const float* S_in, float* S_out, float* o, int T) {
    gdn_scan_ks<2>(u, beta, gdec, S_in, S_out, o, T);
}
extern "C" __global__ __launch_bounds__(256) void pf_gdn_scan3_k4(const float* u, const float* beta, const float* gdec, const float* S_in, float* S_out, float* o, int T) {
    gdn_scan_ks<4>(u, beta, gdec, S_in, S_out, o, T);
}

// ---- M6.6b: chunked GDN scan (WY / UT form, WMMA) -------------------------------------------------------------------------------------------------
// The recurrence of pf_gdn_scan (decay, then delta update) over sub-chunks of 64 positions. With S0 the state before a sub-chunk, gamma_t = exp(G_t) (G_t: the
// inclusive sum of the decay exponents of the sub-chunk up to t), and every matrix indexed by the sub-chunk rows t, s:
//   A[t][s] = beta_t exp(G_t - G_s) (k_t . k_s) for s < t,  Tm = (I + A)^-1                                   (pf_gdn_c1, F32 forward substitution)
//   P[t][s] = exp(G_t - G_s) (q_t . k_s) for s <= t                                                            (pf_gdn_c1)
//   R = diag(beta) (V - diag(gamma) K S0^T),  U = Tm R                       (U row t = the delta beta_t (v_t - S~_t k_t) of the per-token form)
//   O = diag(gamma) Q S0^T + P U,  S = gamma_last S0 + sum_s exp(G_last - G_s) u_s k_s^T                       (pf_gdn_c2, sequential over the sub-chunks)
// All products are WMMA with F16 operands and F32 accumulation; the state is kept in F32 and rounded to F16 only as an operand. Not bit-identical to the scan.
// Sub-chunks are aligned to ABSOLUTE positions: sub-chunk c holds the rows v = 64 c + p, token t = v - a0 (a0 = pos0 & 63). Rows outside [0, T) are padding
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
        if (ch == mid_ch) {   // M6.6c: the state after this sub-chunk (the last one before an aligned checkpoint position inside the call), same bits as the state a call ending there would leave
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

#endif   // !M113_IMG

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// QSA (spec 3.6).
__device__ __forceinline__ float rms_block(float v, float w, int n, float eps, float* sh) {
    const float sq = block_sum(v * v, sh);   // threads >= n must pass v = 0
    return v * (1.0f / sqrtf(sq / (float)n + eps)) * w;
}
__device__ __forceinline__ void rope_lds(float* xs, int n_rot, int pos, float theta_scale) {   // NeoX partial rope, angle by repeated multiplication (as ops.hip)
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

// grid = (23, T): items 0..15 q heads, 16..17 kv groups, 18..21 indexer q heads, 22 raw indexer key. Position of token t = pos0 + t.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_prep(const float* Qf, const float* Kp, const float* Vp, const float* Ik, const float* Iq, const float* qn, const float* kn,
                                                             const float* iqn, float* Qn, float* IQn, f16* Kc, f16* Vc, f16* idxraw, int pos0, float theta_scale, int n_rot, float eps, int kv_only,
                                                             f16* Ks, f16* Vs, int kv_i8 IMG_PARAMS) {
    __shared__ float xs[256], sh[32];
    const int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, pos = pos0 + t;
    if (kv_only && (b < 16 || (b >= 18 && b < 22))) return;   // MTP cache fill: only K, V and the raw indexer key are needed
    if (b < 16) {
        const float v = Qf[(size_t)t * 8192 + b * 512 + tid];
        xs[tid] = rms_block(v, qn[tid], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, ROPE_POS(pos), theta_scale);
        __syncthreads();
        Qn[(size_t)t * 4096 + b * 256 + tid] = xs[tid];
    } else if (b < 18) {
        const int g = b - 16;
        const float v = Kp[(size_t)t * 512 + g * 256 + tid];
        xs[tid] = rms_block(v, kn[tid], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, ROPE_POS(pos), theta_scale);
        __syncthreads();
        if (tid == 0) KVG(1, pos);
        if (kv_i8) {   // M7.1: int8 rows, one F16 scale per (position, group) = f16(amax / 127) (same rule as qsa_prep_task of the window kernel)
            const float kx = xs[tid], vx = Vp[(size_t)t * 512 + g * 256 + tid];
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
        Vc[(size_t)pos * 512 + g * 256 + tid] = (f16)Vp[(size_t)t * 512 + g * 256 + tid];
        }
    } else if (b < 22) {
        const int h = b - 18;
        const float v = tid < 128 ? Iq[(size_t)t * 512 + h * 128 + tid] : 0.f;
        const float y = rms_block(v, tid < 128 ? iqn[tid] : 0.f, 128, eps, sh);
        xs[tid] = y;
        __syncthreads();
        rope_lds(xs, n_rot, ROPE_POS(pos), theta_scale);
        __syncthreads();
        if (tid < 128) IQn[(size_t)t * 512 + h * 128 + tid] = xs[tid];
    } else {
        if (tid == 0) KVG(2, pos);
        if (tid < 128) idxraw[(size_t)pos * 128 + tid] = (f16)Ik[(size_t)t * 128 + tid];
    }
}

// Pooled keys of blocks b0 .. b0 + gridDim.x - 1 (every member is cached): mean of 4 raw F16 keys, rmsnorm, rope at the block's first position, F16. block 128.
extern "C" __global__ __launch_bounds__(128) void pf_qsa_pool(const f16* idxraw, f16* pooled, const float* kn, int b0, float theta_scale, int n_rot, float eps IMG_PARAMS) {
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
    rope_lds(xs, n_rot, ROPE_POS(blk * 4), theta_scale);
    __syncthreads();
    pooled[(size_t)blk * 128 + t] = (f16)xs[t];
}

#if !M113_IMG
// scores[t][b] = sum_h max(IQn[t][h] . pooled[b], 0) / sqrt(128) for the visible blocks b < (pos + 1) / 4 of tokens with more than `top` visible blocks (the others select every block).
// grid = (ceil(nblk_max / 8), T), one wave per block, 8 per workgroup.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_score(const float* IQn, const f16* pooled, float* scores, int stride, int pos0, int top) {
    __shared__ float qv[512];
    const int t = blockIdx.y, nv = (pos0 + t + 1) >> 2;
    if (nv <= top) return;
    for (int i = threadIdx.x; i < 512; i += 256) qv[i] = IQn[(size_t)t * 512 + i];
    __syncthreads();
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nv) return;
    const f16* kp = pooled + (size_t)b * 128 + lane * 4;
    const float k0 = (float)kp[0], k1 = (float)kp[1], k2 = (float)kp[2], k3 = (float)kp[3];
    const float w = 1.0f / sqrtf(128.0f);
    float score = 0.f;
    for (int h = 0; h < 4; ++h) {
        const float* q = qv + h * 128 + lane * 4;
        float d = q[0] * k0 + q[1] * k1 + q[2] * k2 + q[3] * k3;
        for (int m = 16; m > 0; m >>= 1) d += __shfl_xor(d, m);
        score += fmaxf(d, 0.f) * w;
    }
    if (lane == 0) scores[(size_t)t * stride + b] = score;
}

// WMMA indexer scores (M6.2). Same result as pf_qsa_score up to F32 summation order: the F32 query is split into two F16 halves (hi + lo, 22 bits of mantissa) so that the product with
// the F16 pooled keys keeps the FMA kernel's precision; accumulation in F32. A tile is 16 tokens x 16 blocks per wave; the workgroup (8 waves) covers 128 blocks.
// grid = (ceil(nblk_max / 128), ceil(T / 16)), block 256. Writes scores[t][b] for b < nv(t) (tokens with nv <= top are skipped, as in pf_qsa_score).
extern "C" __global__ __launch_bounds__(256) void pf_qsa_score_w(const float* IQn, const f16* pooled, float* scores, int stride, int pos0, int top, int T) {
    constexpr int QP = 136;   // padded row of 128 halves
    __shared__ __attribute__((aligned(16))) f16 Qh[4][16 * QP];
    __shared__ __attribute__((aligned(16))) f16 Ql[4][16 * QP];
    const int t0 = blockIdx.y * 16, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int nv_last = (pos0 + min(t0 + 15, T - 1) + 1) >> 2;
    const int bbase = blockIdx.x * 128;
    if (nv_last <= top || bbase >= nv_last) return;
    for (int i = threadIdx.x; i < 16 * 512; i += 256) {   // token r, head h, dim d
        const int r = i >> 9, hd = i & 511, h = hd >> 7, d = hd & 127;
        const int t = t0 + r;
        const float q = t < T ? IQn[(size_t)t * 512 + hd] : 0.f;
        const f16 hi = (f16)q;
        Qh[h][r * QP + d] = hi;
        Ql[h][r * QP + d] = (f16)(q - (float)hi);
    }
    __syncthreads();
    const int b0 = bbase + w * 16;
    if (b0 >= nv_last) return;
    float8 acc[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) acc[h] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    const int bcol = min(b0 + (l & 15), nv_last - 1);   // clamp: the columns past the last visible block are discarded
    const f16* kp = pooled + (size_t)bcol * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const half16 bf = ld_frag(kp + ks * 16);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qh[h] + (l & 15) * QP + ks * 16), bf, acc[h]);
            acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Ql[h] + (l & 15) * QP + ks * 16), bf, acc[h]);
        }
    }
    const float wgt = 1.0f / sqrtf(128.0f);
    const int b = b0 + (l & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + 2 * i + (l >> 4);
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) sc += fmaxf(acc[h][i], 0.f) * wgt;
        if (t < T && b < ((pos0 + t + 1) >> 2) && ((pos0 + t + 1) >> 2) > top) scores[(size_t)t * stride + b] = sc;
    }
}

// M6.10: each wave evaluates two 16-column key tiles with the same query
// fragments. Convert eight adjacent components at once and store both halves
// with aligned LDS writes. Keep the high/low accumulation order of score_w.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_score_w2(const float* IQn, const f16* pooled, float* scores, int stride, int pos0, int top, int T) {
    // Permute whole 16-half fragments across rows to fit two 32 KiB tiles per WGP.
    constexpr int QP = 128;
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
__device__ __forceinline__ int scan_incl(int* s, int v) {
    const int t = threadIdx.x;
    __syncthreads();
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const int add = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += add;
        __syncthreads();
    }
    return s[t];
}

// Top-`top` blocks by score (descending, ties -> lower index), ascending ids in sel[t][0..nsel). If nv <= top every block is selected. grid = T, block 1024.
extern "C" __global__ __launch_bounds__(1024) void pf_qsa_topk(const float* scores_all, int stride, int pos0, int top, int* sel_all, int sel_stride, int* nsel_all) {
    __shared__ int ish[32];
    __shared__ int s_a[1024];
    const int tk = blockIdx.x, t = threadIdx.x;
    const int nv = (pos0 + tk + 1) >> 2;
    const float* scores = scores_all + (size_t)tk * stride;
    int* sel = sel_all + (size_t)tk * sel_stride;
    if (nv <= top) {
        for (int i = t; i < nv; i += 1024) sel[i] = i;
        if (t == 0) nsel_all[tk] = nv;
        return;
    }
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int c = 0;
        for (int b = t; b < nv; b += 1024) c += fkey(scores[b]) >= cand ? 1 : 0;
        const int tot = block_sum_i(c, ish);
        if (tot >= top) thr = cand;
    }
    int cg = 0;
    for (int b = t; b < nv; b += 1024) cg += fkey(scores[b]) > thr ? 1 : 0;
    const int cgt = block_sum_i(cg, ish);
    const int ties_needed = top - cgt;
    int base = 0, tie_base = 0;
    for (int start = 0; start < nv; start += 1024) {
        const int b = start + t;
        const bool valid = b < nv;
        const unsigned k = valid ? fkey(scores[b]) : 0u;
        const int gt = valid && k > thr, eq = valid && k == thr;
        const int ie = scan_incl(s_a, eq);
        const int tot_eq = s_a[1023];
        const int rank = tie_base + ie - eq;
        const int f = gt || (eq && rank < ties_needed);
        const int is = scan_incl(s_a, f);
        const int tot_sel = s_a[1023];
        if (f) sel[base + is - f] = b;
        base += tot_sel;
        tie_base += tot_eq;
        __syncthreads();
    }
    if (t == 0) nsel_all[tk] = base;
}

// Each of the 32 waves scans the same 32 counts and reads its own prefix.
// A packed count uses two 16-bit fields. Neither can overflow in a 1024-score tile.
__device__ __forceinline__ int qsa_wave_scan(int value, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up(value, d);
        if (lane >= d) value += prev;
    }
    return value;
}

// Three radix passes (11/11/10 bits) select the threshold. Keep larger scores
// and the lowest-index ties in ascending index order. grid = T, block = 1024.
// M6.9 packs strict and equal counts into one scan. M6.2 uses separate scans.
template<bool Packed>
__device__ __forceinline__ void qsa_topk_hist(const float* scores_all, int stride, int pos0, int top, int* sel_all, int sel_stride, int* nsel_all) {
    __shared__ int hist[2048];
    __shared__ int ws[32], ws2[32];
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
        int wpre = 0;
        if constexpr (Packed) {
            const int scan = qsa_wave_scan(ws[l], l);
            wpre = __shfl(scan, w) - ws[w];
        } else {
            for (int i = 0; i < w; ++i) wpre += ws[i];
        }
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
        if constexpr (Packed) {
            // Each half counts at most 1024 entries per tile. The first ties_needed
            // equal scores survive, even when the cutoff falls in an earlier tile.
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
            continue;
        }
        if (l == 0) ws[w] = __popc(meq);
        __syncthreads();
        int wpre = 0, tot = 0;
        for (int i = 0; i < 32; ++i) { const int v = ws[i]; wpre += i < w ? v : 0; tot += v; }
        const int rank = tie_base + wpre + __popc(meq & lm);
        const bool f = gt || (eq && rank < ties_needed);
        const unsigned mf = (unsigned)__ballot(f);
        if (l == 0) ws2[w] = __popc(mf);
        __syncthreads();
        int wpre2 = 0, tot2 = 0;
        for (int i = 0; i < 32; ++i) { const int v = ws2[i]; wpre2 += i < w ? v : 0; tot2 += v; }
        if (f) sel[base + wpre2 + __popc(mf & lm)] = b;
        base += tot2;
        tie_base += tot;
        __syncthreads();
    }
    if (t == 0) nsel_all[tk] = Packed ? base + min(tie_base, ties_needed) : base;
}

extern "C" __global__ __launch_bounds__(1024) void pf_qsa_topk2(const float* scores_all, int stride, int pos0, int top, int* sel_all, int sel_stride, int* nsel_all) {
    qsa_topk_hist<false>(scores_all, stride, pos0, top, sel_all, sel_stride, nsel_all);
}

extern "C" __global__ __launch_bounds__(1024) void pf_qsa_topk3(const float* scores_all, int stride, int pos0, int top, int* sel_all, int sel_stride, int* nsel_all) {
    qsa_topk_hist<true>(scores_all, stride, pos0, top, sel_all, sel_stride, nsel_all);
}

// Sparse attention of token t for the 8 query heads of KV group g over the selected blocks + tail (cells <= 2051), online softmax in tiles of 64 cells.
// grid = (T, 2), block 256 (thread = value channel d). O16[t][h*256 + d] = f16(softmax(q.k / 16) . v * sigmoid(gate)).
// M7.1: 8 int8 values (one uint2) of a cache row times its F16 scale -> 8 F16 values (the register form the F16 path loads)
__device__ __forceinline__ uint4 dq8(uint2 raw, float scale) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
    f16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (f16)((float)q[i] * scale);
    uint4 r;
    __builtin_memcpy(&r, h, 16);
    return r;
}

extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const int* sel_all, int sel_stride, const int* nsel_all,
                                                             f16* O16, int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    constexpr int TL = 64;
    __shared__ __attribute__((aligned(16))) f16 KV[TL * 256];   // K tile, then the V tile
    __shared__ float qh[8][256];
    __shared__ float P[8][TL];
    __shared__ float st_m[8], st_l[8], st_a[8];
    __shared__ int ci[TL];
    const int t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int pos = pos0 + t;
    const int nv = (pos + 1) >> 2;
    const int nb = nsel_all[t];
    const int* sel = sel_all + (size_t)t * sel_stride;
    const int ntail = pos + 1 - nv * 4;
    const int ncell = nb * 4 + ntail;
    for (int h = 0; h < 8; ++h) qh[h][tid] = Qn[(size_t)t * 4096 + (g * 8 + h) * 256 + tid];
    if (tid < 8) { st_m[tid] = -INFINITY; st_l[tid] = 0.f; }
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h] = 0.f;
    for (int c0 = 0; c0 < ncell; c0 += TL) {
        const int nc = min(TL, ncell - c0);
        __syncthreads();
        if (tid < TL) {
            const int c = c0 + tid;
            ci[tid] = c < ncell ? (c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4)) : 0;
            if (c < ncell) KVG(4, ci[tid]);
        }
        __syncthreads();
        // K tile: TL cells x 256 halves (32 16-byte vectors per cell)
        for (int v = tid; v < TL * 32; v += 256) {
            const int cc = v >> 5, part = v & 31;
            uint4 x = make_uint4(0, 0, 0, 0);
            if (cc < nc) {
                if (kv_i8) x = dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Kc) + (size_t)ci[cc] * 512 + g * 256 + part * 8), (float)Ks[(size_t)ci[cc] * 2 + g]);
                else x = *reinterpret_cast<const uint4*>(Kc + (size_t)ci[cc] * 512 + g * 256 + part * 8);
            }
            *reinterpret_cast<uint4*>(KV + cc * 256 + part * 8) = x;
        }
        __syncthreads();
        {   // scores: thread (cell c = tid & 63, heads 2hp, 2hp + 1)
            const int c = tid & 63, hp = tid >> 6;
            float s0 = 0.f, s1 = 0.f;
            const f16* kr = KV + c * 256;
#pragma unroll 8
            for (int d = 0; d < 256; ++d) {
                const float kv = (float)kr[d];
                s0 += qh[2 * hp][d] * kv;
                s1 += qh[2 * hp + 1][d] * kv;
            }
            P[2 * hp][c] = s0 * kq_scale;
            P[2 * hp + 1][c] = s1 * kq_scale;
        }
        __syncthreads();
        {   // softmax update: wave w handles head w
            const float s_a = (lane < nc) ? P[w][lane] : -INFINITY, s_b = (lane + 32 < nc) ? P[w][lane + 32] : -INFINITY;
            float mx = fmaxf(s_a, s_b);
            for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
            const float m_old = st_m[w], m_new = fmaxf(m_old, mx);
            const float pa = (lane < nc) ? expf(s_a - m_new) : 0.f, pb = (lane + 32 < nc) ? expf(s_b - m_new) : 0.f;
            float ls = pa + pb;
            for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor(ls, m);
            const float alpha = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            P[w][lane] = pa;
            P[w][lane + 32] = pb;
            if (lane == 0) { st_a[w] = alpha; st_l[w] = st_l[w] * alpha + ls; st_m[w] = m_new; }
        }
        __syncthreads();
        // V tile
        for (int v = tid; v < TL * 32; v += 256) {
            const int cc = v >> 5, part = v & 31;
            uint4 x = make_uint4(0, 0, 0, 0);
            if (cc < nc) {
                if (kv_i8) x = dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + (size_t)ci[cc] * 512 + g * 256 + part * 8), (float)Vs[(size_t)ci[cc] * 2 + g]);
                else x = *reinterpret_cast<const uint4*>(Vc + (size_t)ci[cc] * 512 + g * 256 + part * 8);
            }
            *reinterpret_cast<uint4*>(KV + cc * 256 + part * 8) = x;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] *= st_a[h];
        for (int c = 0; c < nc; ++c) {
            const float vv = (float)KV[c * 256 + tid];
#pragma unroll
            for (int h = 0; h < 8; ++h) acc[h] += P[h][c] * vv;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float gate = Qf[(size_t)t * 8192 + (g * 8 + h) * 512 + 256 + tid];
        O16[(size_t)t * 4096 + (g * 8 + h) * 256 + tid] = (f16)((acc[h] / st_l[h]) * sigm(gate));
    }
}

// WMMA version of the sparse attention (same inputs, outputs and cell order as pf_qsa_attn). One block per (token, KV group); the 8 query heads of the group are the M rows (padded to 16)
// of two WMMA products per tile of 64 cells: S = Q K^T (A = Q [head][d], B = K tile [cell][d], both d-contiguous) and O += P V (A = P [head][cell], B = V tile transposed in LDS
// [d][cell]). P is rounded to F16 (the sum l uses the rounded values, so the weights sum to one). Q is rounded to F16 as well; K and V already are F16 in the cache.
// LDS: Q 8.3 KiB, K tile / V^T tile (shared region) 36 KiB, scores 4 KiB, P 2.3 KiB.
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_w(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const int* sel_all, int sel_stride, const int* nsel_all,
                                                               f16* O16, int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    constexpr int TL = 64, QP = 264, VP = 72;
    __shared__ __attribute__((aligned(16))) f16 Qs[16 * QP];
    __shared__ __attribute__((aligned(16))) f16 KV[256 * VP];   // K tile [64][QP] (33.8 KiB) or V^T tile [256][VP] (36 KiB)
    __shared__ __attribute__((aligned(16))) f16 Ps[16 * VP];
    __shared__ float S1[2][8][TL];
    __shared__ float st_m[8], st_l[8], st_a[8];
    __shared__ int ci[TL];
    const int t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int pos = pos0 + t;
    const int nv = (pos + 1) >> 2;
    const int nb = nsel_all[t];
    const int* sel = sel_all + (size_t)t * sel_stride;
    const int ntail = pos + 1 - nv * 4;
    const int ncell = nb * 4 + ntail;
    for (int i = tid; i < 16 * QP; i += 256) Qs[i] = (f16)0;
    for (int i = tid; i < 16 * VP; i += 256) Ps[i] = (f16)0;
    __syncthreads();
    for (int i = tid; i < 8 * 256; i += 256) Qs[(i >> 8) * QP + (i & 255)] = (f16)Qn[(size_t)t * 4096 + (g * 8 + (i >> 8)) * 256 + (i & 255)];
    if (tid < 8) { st_m[tid] = -INFINITY; st_l[tid] = 0.f; st_a[tid] = 0.f; }
    float8 acc[2];
    acc[0] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = acc[0];
    // Software-pipelined gathers: the K and V rows of the next tile are loaded into registers while the current tile is computed.
    const int kcc = tid >> 5, kpart = tid & 31, vcp = tid & 31, vdb = tid >> 5;
    auto cell_row = [&](int c) -> int { return c < ncell ? (c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4)) : -1; };
    uint4 kr[8], vr[8];
    auto load_k = [&](int c0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = cell_row(c0 + kcc + 8 * i);
            if (r >= 0) KVG(4, r);
            if (r < 0) kr[i] = make_uint4(0, 0, 0, 0);
            else if (kv_i8) kr[i] = dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Kc) + (size_t)r * 512 + g * 256 + kpart * 8), (float)Ks[(size_t)r * 2 + g]);
            else kr[i] = *reinterpret_cast<const uint4*>(Kc + (size_t)r * 512 + g * 256 + kpart * 8);
        }
    };
    auto load_v = [&](int c0) {
        const int r0 = cell_row(c0 + 2 * vcp), r1 = cell_row(c0 + 2 * vcp + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int dv = vdb + 8 * q;
            if (kv_i8) {
                vr[2 * q] = r0 >= 0 ? dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + (size_t)r0 * 512 + g * 256 + dv * 8), (float)Vs[(size_t)r0 * 2 + g]) : make_uint4(0, 0, 0, 0);
                vr[2 * q + 1] = r1 >= 0 ? dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + (size_t)r1 * 512 + g * 256 + dv * 8), (float)Vs[(size_t)r1 * 2 + g]) : make_uint4(0, 0, 0, 0);
            } else {
            vr[2 * q] = r0 >= 0 ? *reinterpret_cast<const uint4*>(Vc + (size_t)r0 * 512 + g * 256 + dv * 8) : make_uint4(0, 0, 0, 0);
            vr[2 * q + 1] = r1 >= 0 ? *reinterpret_cast<const uint4*>(Vc + (size_t)r1 * 512 + g * 256 + dv * 8) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    load_k(0);
    load_v(0);
    for (int c0 = 0; c0 < ncell; c0 += TL) {
        const int nc = min(TL, ncell - c0);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(KV + (kcc + 8 * i) * QP + kpart * 8) = kr[i];
        if (c0 + TL < ncell) load_k(c0 + TL);
        __syncthreads();
        {   // S = Q K^T: wave (n-tile of 16 cells = w & 3, half of d = w >> 2)
            const int nt = w & 3, kh = w >> 2;
            float8 sc = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kk = kh * 128 + ks * 16;
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qs + (l & 15) * QP + kk), ld_frag(KV + (nt * 16 + (l & 15)) * QP + kk), sc);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) S1[kh][2 * i + (l >> 4)][nt * 16 + (l & 15)] = sc[i];
        }
        __syncthreads();
        {   // online softmax of head w over the tile
            const float s_a = (l < nc) ? (S1[0][w][l] + S1[1][w][l]) * kq_scale : -INFINITY;
            const float s_b = (l + 32 < nc) ? (S1[0][w][l + 32] + S1[1][w][l + 32]) * kq_scale : -INFINITY;
            float mx = fmaxf(s_a, s_b);
            for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
            const float m_old = st_m[w], m_new = fmaxf(m_old, mx);
            const f16 pa = (l < nc) ? (f16)expf(s_a - m_new) : (f16)0, pb = (l + 32 < nc) ? (f16)expf(s_b - m_new) : (f16)0;
            float ls = (float)pa + (float)pb;
            for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor(ls, m);
            const float alpha = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            Ps[w * VP + l] = pa;
            Ps[w * VP + l + 32] = pb;
            if (l == 0) { st_a[w] = alpha; st_l[w] = st_l[w] * alpha + ls; st_m[w] = m_new; }
        }
        __syncthreads();
        {   // V tile transposed into LDS (rows prefetched into vr)
            const int cp = vcp;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int dv = vdb + 8 * q;
                const uint4 x0 = vr[2 * q], x1 = vr[2 * q + 1];
                const uint32_t a[4] = {x0.x, x0.y, x0.z, x0.w}, bq[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t lo = (a[e >> 1] >> (16 * (e & 1))) & 0xffffu, hi = (bq[e >> 1] >> (16 * (e & 1))) & 0xffffu;
                    *reinterpret_cast<uint32_t*>(KV + (dv * 8 + e) * VP + 2 * cp) = lo | (hi << 16);
                }
            }
            if (c0 + TL < ncell) load_v(c0 + TL);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= st_a[2 * i + (l >> 4)];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const half16 pa = ld_frag(Ps + (l & 15) * VP + ks * 16);
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, ld_frag(KV + ((w * 2 + j) * 16 + (l & 15)) * VP + ks * 16), acc[j]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = 2 * i + (l >> 4), d = (w * 2 + j) * 16 + (l & 15);
            const float gate = Qf[(size_t)t * 8192 + (g * 8 + h) * 512 + 256 + d];
            O16[(size_t)t * 4096 + (g * 8 + h) * 256 + d] = (f16)((acc[j][i] / st_l[h]) * sigm(gate));
        }
}


// ---------------------------------------------------------------------------------------------------------------------------------------------------
// M6.3: multi-token sparse attention. QT consecutive query tokens of one KV group share every K/V tile: the tile cells are the UNION of the blocks the tokens selected
// (+ each token's tail block), and every query row keeps its own membership mask, so each token still attends to exactly its own selected blocks and tail (the selection
// is unchanged; only the summation order of the online softmax differs). Rows = QT tokens x 8 heads (16 * QT / 2 WMMA rows, no padding), so the K/V traffic per token drops
// to about union / (QT * own) of pf_qsa_attn_w and every WMMA row is used.
constexpr int UB_NW = 1056;   // bitmap words of the union builder: block ids up to 33791 (135,164 positions)

// Union of the selected blocks (+ tail blocks) of the QT tokens t0 .. t0 + QT - 1, tile = blockIdx.x. ub[tile][i] = block id | membership bits (token q: bit 28 + q), ascending ids.
template <int QT>
__device__ __forceinline__ void qsa_union(const int* sel_all, int sel_stride, const int* nsel_all, int T, int pos0, unsigned* ub_all, int ub_stride, int* nub_all) {
    __shared__ unsigned bm[QT][UB_NW];
    __shared__ int csum[256];
    const int tile = blockIdx.x, t0 = tile * QT, tid = threadIdx.x;
    const int tlast = min(T, t0 + QT) - 1;
    const int nw = (((pos0 + tlast + 1) >> 2) >> 5) + 1;
    if (nw > UB_NW) __builtin_trap();   // the host checks the context against UB_NW; a trap is a loud failure, never a silent wrong answer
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
extern "C" __global__ __launch_bounds__(256) void pf_qsa_union_q2(const int* sel_all, int sel_stride, const int* nsel_all, int T, int pos0, unsigned* ub, int ub_stride, int* nub) {
    qsa_union<2>(sel_all, sel_stride, nsel_all, T, pos0, ub, ub_stride, nub);
}
extern "C" __global__ __launch_bounds__(256) void pf_qsa_union_q4(const int* sel_all, int sel_stride, const int* nsel_all, int T, int pos0, unsigned* ub, int ub_stride, int* nub) {
    qsa_union<4>(sel_all, sel_stride, nsel_all, T, pos0, ub, ub_stride, nub);
}

// grid = (ceil(T / QT), 2), block 256 (8 waves). Same structure as pf_qsa_attn_w: per tile of TL cells S = Q K^T (WMMA, d split in two halves over 8 waves), online softmax per row
// (wave w owns head w of every token), V^T into LDS, O += P V (WMMA, wave w owns d tiles 2w, 2w + 1).
template <int QT, int TL>
__device__ __forceinline__ void qsa_attn2(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub_all, int ub_stride, const int* nub_all, f16* O16, int T,
                                          int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    constexpr int QP = 264, VP = TL + 8, MT = QT / 2, NT = TL / 16, R = 8 * QT, NCP = TL / 2, DG = 256 / NCP, VQ = 32 / DG, KI = TL / 8;
    constexpr int KVE = (TL * QP > 256 * VP) ? TL * QP : 256 * VP;
    __shared__ __attribute__((aligned(16))) f16 Qs[R * QP];
    __shared__ __attribute__((aligned(16))) f16 KV[KVE];
    __shared__ __attribute__((aligned(16))) f16 Ps[R * VP];
    __shared__ float S1[2][R][TL];
    __shared__ float st_m[R], st_l[R], st_a[R];
    __shared__ unsigned ubs[QT * 513];
    const int tile = blockIdx.x, g = blockIdx.y, t0 = tile * QT, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int nu = nub_all[tile];
    const unsigned* ub = ub_all + (size_t)tile * ub_stride;
    int nvq[QT], posq[QT];
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        posq[q] = pos0 + t0 + q;
        nvq[q] = (t0 + q < T) ? ((posq[q] + 1) >> 2) : -2;
    }
    for (int i = tid; i < nu; i += 256) ubs[i] = ub[i];
    for (int i = tid; i < R * QP; i += 256) Qs[i] = (f16)0;
    for (int i = tid; i < R * VP; i += 256) Ps[i] = (f16)0;
    __syncthreads();
    for (int i = tid; i < R * 256; i += 256) {
        const int q = i / 2048, rem = i & 2047;   // row = q * 8 + h, d = rem & 255
        if (t0 + q < T) Qs[(i >> 8) * QP + (i & 255)] = (f16)Qn[(size_t)(t0 + q) * 4096 + (g * 8 + (rem >> 8)) * 256 + (i & 255)];
    }
    if (tid < R) { st_m[tid] = -INFINITY; st_l[tid] = 0.f; st_a[tid] = 0.f; }
    const int ncell = nu * 4;
    float8 acc[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc[m][0] = float8{0, 0, 0, 0, 0, 0, 0, 0}; acc[m][1] = acc[m][0]; }
    // flags of a cell: bit q = valid for token q (block selected by token q, or its tail block up to its own position)
    auto cell_flags = [&](int c) -> int {
        const unsigned e = ubs[c >> 2];
        const int b = (int)(e & 0x0fffffffu), o = c & 3;
        int f = 0;
#pragma unroll
        for (int q = 0; q < QT; ++q)
            if (((e >> (28 + q)) & 1u) && (b != nvq[q] || o <= posq[q] - 4 * nvq[q])) f |= 1 << q;
        return f;
    };
    auto cell_row = [&](int c) -> int { return (c < ncell && cell_flags(c) != 0) ? (int)(ubs[c >> 2] & 0x0fffffffu) * 4 + (c & 3) : -1; };
    const int kcc = tid >> 5, kpart = tid & 31, vcp = tid % NCP, vdb = tid / NCP;
    uint4 kr[KI], vr[2 * VQ];
    auto load_k = [&](int c0) {
#pragma unroll
        for (int i = 0; i < KI; ++i) {
            const int r = cell_row(c0 + kcc + 8 * i);
            if (r >= 0) KVG(4, r);
            if (r < 0) kr[i] = make_uint4(0, 0, 0, 0);
            else if (kv_i8) kr[i] = dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Kc) + (size_t)r * 512 + g * 256 + kpart * 8), (float)Ks[(size_t)r * 2 + g]);
            else kr[i] = *reinterpret_cast<const uint4*>(Kc + (size_t)r * 512 + g * 256 + kpart * 8);
        }
    };
    auto load_v = [&](int c0) {
        const int r0 = cell_row(c0 + 2 * vcp), r1 = cell_row(c0 + 2 * vcp + 1);
#pragma unroll
        for (int q = 0; q < VQ; ++q) {
            const int dv = vdb + DG * q;
            if (kv_i8) {
                vr[2 * q] = r0 >= 0 ? dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + (size_t)r0 * 512 + g * 256 + dv * 8), (float)Vs[(size_t)r0 * 2 + g]) : make_uint4(0, 0, 0, 0);
                vr[2 * q + 1] = r1 >= 0 ? dq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + (size_t)r1 * 512 + g * 256 + dv * 8), (float)Vs[(size_t)r1 * 2 + g]) : make_uint4(0, 0, 0, 0);
            } else {
                vr[2 * q] = r0 >= 0 ? *reinterpret_cast<const uint4*>(Vc + (size_t)r0 * 512 + g * 256 + dv * 8) : make_uint4(0, 0, 0, 0);
                vr[2 * q + 1] = r1 >= 0 ? *reinterpret_cast<const uint4*>(Vc + (size_t)r1 * 512 + g * 256 + dv * 8) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    __syncthreads();   // ubs complete
    load_k(0);
    load_v(0);
    for (int c0 = 0; c0 < ncell; c0 += TL) {
        const int nc = min(TL, ncell - c0);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < KI; ++i) *reinterpret_cast<uint4*>(KV + (kcc + 8 * i) * QP + kpart * 8) = kr[i];
        if (c0 + TL < ncell) load_k(c0 + TL);
        __syncthreads();
        {   // S = Q K^T: wave (tile = w & 3 of the MT x NT output tiles, half of d = w >> 2)
            const int tl = w & 3, kh = w >> 2, mi = tl / NT, ni = tl % NT;
            float8 sc = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kk = kh * 128 + ks * 16;
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qs + (mi * 16 + (l & 15)) * QP + kk), ld_frag(KV + (ni * 16 + (l & 15)) * QP + kk), sc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) S1[kh][mi * 16 + 2 * i + (l >> 4)][ni * 16 + (l & 15)] = sc[i];
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < QT; ++q) {   // online softmax of row q * 8 + w over the tile
            const int row = q * 8 + w;
            const int ca = l, cb = l + 32;
            const bool va = ca < nc && ((cell_flags(c0 + ca) >> q) & 1), vb = (TL > 32) && cb < nc && ((cell_flags(c0 + cb) >> q) & 1);
            const float s_a = va ? (S1[0][row][ca] + S1[1][row][ca]) * kq_scale : -INFINITY;
            const float s_b = vb ? (S1[0][row][(TL > 32) ? cb : 0] + S1[1][row][(TL > 32) ? cb : 0]) * kq_scale : -INFINITY;
            float mx = fmaxf(s_a, s_b);
            for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
            const float m_old = st_m[row], m_new = fmaxf(m_old, mx);
            const f16 pa = va ? (f16)expf(s_a - m_new) : (f16)0, pb = vb ? (f16)expf(s_b - m_new) : (f16)0;
            float ls = (float)pa + (float)pb;
            for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor(ls, m);
            const float alpha = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            Ps[row * VP + ca] = pa;
            if (TL > 32) Ps[row * VP + cb] = pb;
            if (l == 0) { st_a[row] = alpha; st_l[row] = st_l[row] * alpha + ls; st_m[row] = m_new; }
        }
        __syncthreads();
        {   // V tile transposed into LDS (rows prefetched into vr)
#pragma unroll
            for (int q = 0; q < VQ; ++q) {
                const int dv = vdb + DG * q;
                const uint4 x0 = vr[2 * q], x1 = vr[2 * q + 1];
                const uint32_t a[4] = {x0.x, x0.y, x0.z, x0.w}, bq[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t lo = (a[e >> 1] >> (16 * (e & 1))) & 0xffffu, hi = (bq[e >> 1] >> (16 * (e & 1))) & 0xffffu;
                    *reinterpret_cast<uint32_t*>(KV + (dv * 8 + e) * VP + 2 * vcp) = lo | (hi << 16);
                }
            }
            if (c0 + TL < ncell) load_v(c0 + TL);
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][j][i] *= st_a[m * 16 + 2 * i + (l >> 4)];
#pragma unroll
        for (int ks = 0; ks < TL / 16; ++ks)
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const half16 pa = ld_frag(Ps + (m * 16 + (l & 15)) * VP + ks * 16);
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[m][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, ld_frag(KV + ((w * 2 + j) * 16 + (l & 15)) * VP + ks * 16), acc[m][j]);
            }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m * 16 + 2 * i + (l >> 4), q = row >> 3, h = row & 7, d = (w * 2 + j) * 16 + (l & 15), tq = t0 + q;
                if (tq < T) {
                    const float gate = Qf[(size_t)tq * 8192 + (g * 8 + h) * 512 + 256 + d];
                    O16[(size_t)tq * 4096 + (g * 8 + h) * 256 + d] = (f16)((acc[m][j][i] / st_l[row]) * sigm(gate));
                }
            }
}
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_q2(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                 int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    qsa_attn2<2, 64>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs, kv_i8);
}
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_q4(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                 int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    qsa_attn2<4, 32>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs, kv_i8);
}

// M6.5: wave-split attention of token pairs over the union lists of pf_qsa_union_q2. grid = (ceil(T / 2), 2), block 256 (8 waves).
// pf_qsa_attn_q2 synchronises all 8 waves four times per 64-cell tile for 16 WMMAs per wave. Here every wave owns whole 16-cell chunks (chunk w, w + 8, ...):
// S = Q K^T with the K fragments read straight from global memory (lane = cell, 16 consecutive d), online softmax of the 16 rows inside the wave (16-lane
// reductions, the S accumulator layout already puts one row in one lane half), P through a wave-private LDS tile, V transposed into a wave-private LDS tile in
// 4 passes of 64 d, O += P V. No workgroup barrier in the main loop. The 8 partial (m, l, O) are merged at the end in fixed wave order (deterministic).
__device__ __forceinline__ void qsa_attn_q2s(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub_all, int ub_stride, const int* nub_all,
                                                                  f16* O16, int T, int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    constexpr int QT = 2, QP = 264, VP = 24, PP = 24;
    __shared__ __attribute__((aligned(16))) f16 Qs[16 * QP];
    __shared__ __attribute__((aligned(16))) f16 Vt[8][64 * VP];   // per wave: V^T of one 64-d pass; reused as Of[16][256] (F32) in the merge
    __shared__ __attribute__((aligned(16))) f16 Pw[8][16 * PP];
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
    f16* pw = Pw[w];
    const int8_t* K8 = reinterpret_cast<const int8_t*>(Kc);
    const int8_t* V8 = reinterpret_cast<const int8_t*>(Vc);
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
        if (kv_i8) ksc = (float)Ks[(size_t)rl * 2 + g];
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            half16 kb;
            if (kv_i8) {
                const uint2* p8 = reinterpret_cast<const uint2*>(K8 + (size_t)rl * 512 + g * 256 + kk * 16);
                u4x2 v;
                v.a = dq8(p8[0], ksc);
                v.b = dq8(p8[1], ksc);
                kb = __builtin_bit_cast(half16, v);
            } else {
                kb = ld_frag(Kc + (size_t)rl * 512 + g * 256 + kk * 16);
            }
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(Qs + lr * QP + kk * 16), kb, s);
        }
        // online softmax: element i of lane l is row 2 i + hi (token i >> 2, head (2 i + hi) & 7), cell lr. Row reductions over the 16 lanes of a half with DPP row_xmask.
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
        if (__any(rescale)) {   // wave-uniform: skipped once the row maxima have settled (alpha = 1 exactly; the result is the same either way)
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] *= alpha[i];
        }
        const half16 pa = ld_frag(pw + lr * PP);
        float vsc = 0.f;
        if (kv_i8 && r >= 0) vsc = (float)Vs[(size_t)r * 2 + g];
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            uint4 x[4];
            const int d0 = pp * 64 + hi * 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (r < 0) x[k] = make_uint4(0, 0, 0, 0);
                else if (kv_i8) x[k] = dq8(*reinterpret_cast<const uint2*>(V8 + (size_t)r * 512 + g * 256 + d0 + k * 8), vsc);
                else x[k] = *reinterpret_cast<const uint4*>(Vc + (size_t)r * 512 + g * 256 + d0 + k * 8);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t a[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned short hv = (unsigned short)((a[e >> 1] >> (16 * (e & 1))) & 0xffffu);
                    reinterpret_cast<unsigned short*>(vt)[(hi * 32 + k * 8 + e) * VP + lr] = hv;
                }
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) acc[pp * 4 + jj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, ld_frag(vt + (jj * 16 + lr) * VP), acc[pp * 4 + jj]);
        }
    }
    // merge the 8 wave-partial results: row max, rescale, sum in wave order 0..7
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
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_q2s(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                  int pos0, float kq_scale, const f16* Ks, const f16* Vs, int kv_i8) {
    qsa_attn_q2s(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs, kv_i8);
}
// M6.8: q2s with the K fragment loads software-pipelined and less LDS. In q2s the compiler serialises every K fragment (load, s_waitcnt vmcnt(0), WMMA), so each
// 16-cell chunk waits for 16 memory round trips one after another. Here fragment kk + 1 is loaded before the WMMA of fragment kk, and a scheduling barrier keeps
// the compiler from sinking the load back to its use (it then keeps 2 to 3 fragments in flight). P lives in rows 0..15 of the wave's V^T tile (same pitch) instead
// of a separate 6 KB tile: 38 KB of LDS instead of 44 KB, so 3 blocks (6 waves per SIMD, the VGPR limit) fit in a WGP instead of 2. Within a wave LDS operations
// execute in issue order, so the V^T writes after the P fragment read and the P writes after the last V^T fragment read are safe; asm barriers stop the compiler
// from reordering them. Rejected (prefill_perf_qsa): K groups of 2 or 4 (slower, more VGPRs), V pass prefetch (every form slower or spilling). Same arithmetic in
// the same order as q2s: bit-identical output.
template <bool KV8>
struct QsaKRaw { u4x2 v; };   // F16: 16 halves
template <>
struct QsaKRaw<true> { uint4 v; };   // int8: 16 bytes
template <bool KV8>
__device__ __forceinline__ void qsa_attn_q2p(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub_all, int ub_stride, const int* nub_all,
                                             f16* O16, int T, int pos0, float kq_scale, const f16* Ks, const f16* Vs) {
    constexpr int QT = 2, QP = 264, VP = 24, PP = 24;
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
    // merge the 8 wave-partial results: row max, rescale, sum in wave order 0..7 (as q2s)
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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// MTP cache fill (spec 7). X[(t * 4 + s)][4096] = F16 [ rmsnorm(emb_t) * enorm | (rmsnorm(h_{t-1} over all 8192) * hnorm)[s] ] with h_{-1} = hprev (the hidden state of the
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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// MoE (spec 3.7).
// Router tail, one block of 256 threads per token: softmax over the logits, top-8 (ties -> lower id), weights normalised (double-precision sum, 6.1035e-5 clamp); the
// shared-expert gate sigmoid(gate_w . a). logits: [T][256], a: [T][2048].
extern "C" __global__ __launch_bounds__(256) void pf_route(const float* logits, const float* gate_w, const float* a, int* ids, float* wts, float* sgate) {
    __shared__ float sv[8], sh[32];
    __shared__ int si[8], pick;
    const int tk = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    int* idt = ids + tk * 8;
    float* wt = wts + tk * 8;
    float l = logits[(size_t)tk * 256 + t];
    float mx = l;
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
    if (lane == 0) sv[w] = mx;
    __syncthreads();
    mx = sv[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sv[i]);
    __syncthreads();
    const float e = expf(l - mx);
    const float sum = block_sum(e, sh);
    float p = e * (1.0f / sum);
    bool taken = false;
    for (int r = 0; r < 8; ++r) {
        float v = taken ? -1.f : p;
        int ix = t;
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(v, m);
            const int oi = __shfl_xor(ix, m);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        __syncthreads();
        if (lane == 0) { sv[w] = v; si[w] = ix; }
        __syncthreads();
        if (t == 0) {
            float bv = sv[0];
            int bi = si[0];
            for (int i = 1; i < 8; ++i)
                if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
            pick = bi;
            idt[r] = bi;
        }
        __syncthreads();
        if (t == pick) { taken = true; wt[r] = p; }
        __syncthreads();
    }
    if (t == 0) {
        double s = 0.0;
        for (int r = 0; r < 8; ++r) s += (double)wt[r];
        const float sf = fmaxf((float)s, 6.103515625e-5f);
        for (int r = 0; r < 8; ++r) wt[r] = wt[r] / sf;
    }
    float d = 0.f;
    for (int i = t; i < E; i += 256) d += gate_w[i] * a[(size_t)tk * E + i];
    d = block_sum(d, sh);
    if (t == 0) sgate[tk] = sigm(d);
}

// Counting sort of the (token, slot) pairs by expert. counts[256] must be zero. grid = ceil(npairs / 256), block 256.
extern "C" __global__ __launch_bounds__(256) void pf_sort_count(const int* ids, int npairs, int* counts) {
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p < npairs) atomicAdd(&counts[ids[p]], 1);
}
// One block of 256 threads (one expert each): offsets[e] = exclusive prefix of counts; tiles of up to 128 rows per expert (M6.3): tile_e / tile_r0 / tile_cnt, *ntiles.
extern "C" __global__ __launch_bounds__(256) void pf_sort_prefix(const int* counts, int* offsets, int* tile_e, int* tile_r0, int* tile_cnt, int* ntiles) {
    __shared__ int s[256], s2[256];
    const int e = threadIdx.x;
    const int c = counts[e], nt = (c + 127) >> 7;
    s[e] = c;
    s2[e] = nt;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int a = e >= off ? s[e - off] : 0, b = e >= off ? s2[e - off] : 0;
        __syncthreads();
        s[e] += a;
        s2[e] += b;
        __syncthreads();
    }
    const int base = s[e] - c, tbase = s2[e] - nt;
    offsets[e] = base;
    for (int k = 0; k < nt; ++k) {
        tile_e[tbase + k] = e;
        tile_r0[tbase + k] = base + k * 128;
        tile_cnt[tbase + k] = min(128, c - k * 128);
    }
    if (e == 255) { offsets[256] = s[255]; *ntiles = s2[255]; }
}
// Stable scatter: block e filters the pairs of expert e in (token, slot) order. pair_tok[offsets[e] + rank] = token, slot_pos[pair] = offsets[e] + rank. grid = 256, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_sort_scatter(const int* ids, int npairs, const int* offsets, int* pair_tok, int* slot_pos) {
    __shared__ int s[256];
    const int e = blockIdx.x, t = threadIdx.x;
    int base = offsets[e];
    for (int p0 = 0; p0 < npairs; p0 += 256) {
        const int p = p0 + t;
        const int m = (p < npairs && ids[p] == e) ? 1 : 0;
        __syncthreads();
        s[t] = m;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int a = t >= off ? s[t - off] : 0;
            __syncthreads();
            s[t] += a;
            __syncthreads();
        }
        if (m) {
            const int pos = base + s[t] - 1;
            pair_tok[pos] = p >> 3;
            slot_pos[p] = pos;
        }
        base += s[255];
    }
}

// Resolved expert pointers of one layer for this chunk: eptr[256][3] = (gate, up, down) from the layer's device table (64-bit atomic loads), range-checked in cache mode
// as ld_expert of the window kernel (a bad pointer is replaced by the expert's record in the pinned host store and counted in bad[0]; bad[1..4] = last offender).
extern "C" __global__ __launch_bounds__(256) void pf_resolve(const maavo_pk::PExpert* table, const maavo_pk::PCacheRng* r, int blk, const int* stage_idx, unsigned long long sbase,
                                                            unsigned long long sstride, unsigned o0, unsigned o1, unsigned o2, unsigned long long* eptr, unsigned* bad) {
    const int id = threadIdx.x;
    const int si = stage_idx ? stage_idx[id] : -1;
    if (si >= 0) {   // the expert's record was copied into the VRAM staging buffer (same record layout as a cache slot)
        const unsigned long long rec = sbase + (unsigned long long)si * sstride;
        eptr[id * 3 + 0] = rec + o0;
        eptr[id * 3 + 1] = rec + o1;
        eptr[id * 3 + 2] = rec + o2;
        return;
    }
    const unsigned long long* e = reinterpret_cast<const unsigned long long*>(table + id);
    unsigned long long v[3];
    v[0] = __hip_atomic_load(e + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    v[1] = __hip_atomic_load(e + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    v[2] = __hip_atomic_load(e + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (r && r->host_lo) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const bool ok = (v[k] >= r->host_lo && v[k] < r->host_hi) || (v[k] >= r->arena_lo && v[k] < r->arena_hi);
            if (!ok) {
                atomicAdd(&bad[0], 1u);
                bad[1] = (unsigned)blk; bad[2] = (unsigned)id; bad[3] = (unsigned)k;
                v[k] = r->host_lo + (unsigned long long)id * r->stride + r->off[k];
            }
        }
    }
    eptr[id * 3 + 0] = v[0];
    eptr[id * 3 + 1] = v[1];
    eptr[id * 3 + 2] = v[2];
}

// h16 = f16(silu(g) * u) elementwise (shared expert).
extern "C" __global__ __launch_bounds__(256) void pf_swiglu(const float* g, const float* u, f16* h, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) h[i] = (f16)(silu_f(g[i]) * u[i]);
}

// y[t] = (((ypair[slot_pos[t][0]] w0 + ypair[..1] w1) + ...) + shout[t] * sgate[t]; selection order as the CPU reference. grid = T, block 256.
// M6.3: ypair is F16 holding y / 8 (pf_moe_dn_*), read two elements at a time; the factor 8 is exact.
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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Row-wise greedy argmax (lower index wins ties). grid = rows, block 1024.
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

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// M6.2: shader copies from pinned host memory (device-visible address) into device memory that was lent by the expert cache. Same rule as the cache's own refills
// (cache_copy): the data in a slot / in lent scratch is only ever written by shaders, never by the DMA engine.
// pf_copy_rows: grid (nx, rows); row r: dst + r * dst_pitch <- src + r * src_pitch, row_bytes (multiple of 4) each; 16-byte accesses when everything is 16-byte aligned.
extern "C" __global__ __launch_bounds__(256) void pf_copy_rows(unsigned char* dst, const unsigned char* src, unsigned long long row_bytes, unsigned long long dst_pitch, unsigned long long src_pitch) {
    unsigned char* d = dst + (unsigned long long)blockIdx.y * dst_pitch;
    const unsigned char* s = src + (unsigned long long)blockIdx.y * src_pitch;
    const bool al = (((unsigned long long)d | (unsigned long long)s | row_bytes) & 15ull) == 0;
    if (al) {
        const unsigned long long n16 = row_bytes >> 4;
        for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256)
            reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(s)[i];
    } else {
        const unsigned long long n4 = row_bytes >> 2;
        for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n4; i += (unsigned long long)gridDim.x * 256)
            reinterpret_cast<unsigned*>(d)[i] = reinterpret_cast<const unsigned*>(s)[i];
    }
}

// pf_stage_gather: record k of the list = expert list[k]: dst + k * stride <- src + list[k] * stride, `bytes` (multiple of 16) each. A SMALL grid (every block walks all records):
// the copy is PCIe bound, so a wide grid would only occupy the CUs the compute kernels of the main stream need.
extern "C" __global__ __launch_bounds__(256) void pf_stage_gather(unsigned char* dst, const unsigned char* src, const int* list, unsigned long long stride, unsigned long long bytes, int n) {
    const unsigned long long n16 = bytes >> 4;
    for (int k = 0; k < n; ++k) {
        unsigned char* d = dst + (unsigned long long)k * stride;
        const unsigned char* s = src + (unsigned long long)list[k] * stride;
        for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256)
            reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(s)[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// M6.6a: route-aware expert staging. After the counting sort of layer il, one block of 256 threads (one expert each) lists the experts the chunk routes to (counts[e] > 0)
// whose table pointer is in the pinned host store (not resident in a VRAM slot): the first `cap` of them, in expert order, get a staging record (stage_idx[e] = k,
// list[k] = e, *nlist = number staged), the rest keep stage_idx = -1 and are read through the table (zero-copy). The tile list of pf_sort_prefix is partitioned into the tiles
// of the experts that are not staged (tA_*, ntAB[0]) and of the staged ones (tB_*, ntAB[1]), both in the original (expert) order, so that the gate/up GEMM of the first part
// can run while the copy of the second part is in flight. Every tile is computed by one block on its own, so the split does not change any result.
// acc[0] += staged experts, acc[1] += routed non-resident experts left to the zero-copy path (statistics).
extern "C" __global__ __launch_bounds__(256) void pf_stage_plan(const maavo_pk::PExpert* table, const maavo_pk::PCacheRng* r, const int* counts, const int* offsets, int cap,
                                                               int* stage_idx, int* list, int* nlist, int* tA_e, int* tA_r0, int* tA_cnt, int* tB_e, int* tB_r0, int* tB_cnt,
                                                               int* ntAB, int* acc) {
    __shared__ int sw[256], sa[256], sb[256];
    const int e = threadIdx.x;
    const int c = counts[e];
    bool host = false;
    if (c > 0 && r && r->host_lo) {
        const unsigned long long v = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(table + e), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        host = v >= r->host_lo && v < r->host_hi;
    }
    const int want = host ? 1 : 0;
    sw[e] = want;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int a = e >= off ? sw[e - off] : 0;
        __syncthreads();
        sw[e] += a;
        __syncthreads();
    }
    const int kw = sw[e] - want, nwant = sw[255];
    const bool staged = want && kw < cap;
    stage_idx[e] = staged ? kw : -1;
    if (staged) list[kw] = e;
    const int nt = (c + 127) >> 7, na = staged ? 0 : nt, nb = staged ? nt : 0;
    sa[e] = na;
    sb[e] = nb;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int a = e >= off ? sa[e - off] : 0, b = e >= off ? sb[e - off] : 0;
        __syncthreads();
        sa[e] += a;
        sb[e] += b;
        __syncthreads();
    }
    const int base = offsets[e];
    int* te = staged ? tB_e : tA_e;
    int* tr = staged ? tB_r0 : tA_r0;
    int* tc = staged ? tB_cnt : tA_cnt;
    const int tb = staged ? sb[e] - nb : sa[e] - na;
    for (int k = 0; k < nt; ++k) {
        te[tb + k] = e;
        tr[tb + k] = base + k * 128;
        tc[tb + k] = min(128, c - k * 128);
    }
    if (e == 255) {
        const int ns = min(nwant, cap);
        *nlist = ns;
        ntAB[0] = sa[255];
        ntAB[1] = sb[255];
        acc[0] += ns;
        acc[1] += nwant - ns;
    }
}

// pf_stage_gather with the record count read from the device (*n, written by pf_stage_plan on the main stream).
extern "C" __global__ __launch_bounds__(256) void pf_stage_gather_n(unsigned char* dst, const unsigned char* src, const int* list, unsigned long long stride, unsigned long long bytes, const int* np) {
    const unsigned long long n16 = bytes >> 4;
    const int n = *np;
    for (int k = 0; k < n; ++k) {
        unsigned char* d = dst + (unsigned long long)k * stride;
        const unsigned char* s = src + (unsigned long long)list[k] * stride;
        for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256)
            reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(s)[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// M6.8: MoE router GEMM fused with the router tail, bit-identical to pf_sgemm_f32v + pf_route.
// Every logit is one fmaf chain over k = 0 .. 2047 in order from 0 (as pf_sgemm_f32v). W goes through k-major LDS tiles (register prefetch of the next tile);
// A is read from wave-uniform addresses (scalar loads, SGPR operands of the FMAs): the token rows of a wave are the same for all its lanes.
// Tail (route_token): one wave per token; lane l holds the logits of pf_route's threads 32 j + l (j = 0..7), so every reduction of pf_route is replayed in the
// same order (each of pf_route's wave xor trees, then the sum over its 8 waves in order); top-8 by (p desc, id asc); weights normalised with the same double sum;
// the shared-expert gate from pf_route's per-thread partial sums. Cross-lane moves by DPP row_xmask / permlanex16 (exact moves, the values of its ds_bpermute shuffles).
template <int M>
__device__ __forceinline__ float dpp_xmf(float v) { return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xf, 0xf, false)); }
__device__ __forceinline__ float xor_f(float v, int m) {
    switch (m) {
        case 1: return dpp_xmf<1>(v);
        case 2: return dpp_xmf<2>(v);
        case 4: return dpp_xmf<4>(v);
        case 8: return dpp_xmf<8>(v);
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

// Block: TM tokens x NEX = 256 / EQ experts (expert slice blockIdx.y), 256 threads. Thread (ex = tid % EXG, tg = tid / EXG) owns EPT consecutive experts of the slice
// and the TMt tokens tg * TMt ..; tg is uniform within a wave (EXG >= 32). EQ = 1: the router tail runs in the same kernel (rlog optional);
// EQ > 1: only the logits are written (rlog), pf_route_w finishes.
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
    if (rlog) {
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
// T >= 1920: TM 32 (T >= 3840) or 16 tokens x all experts, tail fused. grid = ceil(T / TM).
extern "C" __global__ __launch_bounds__(256) void pf_router_topk32(const float* A, const unsigned short* W, const float* gate_w, int T, int* ids, float* wts, float* sgate, float* rlog) {
    router_gemm<32, 16, 1>(A, W, gate_w, T, ids, wts, sgate, rlog);
}
extern "C" __global__ __launch_bounds__(256) void pf_router_topk16(const float* A, const unsigned short* W, const float* gate_w, int T, int* ids, float* wts, float* sgate, float* rlog) {
    router_gemm<16, 16, 1>(A, W, gate_w, T, ids, wts, sgate, rlog);
}
// Short chunks: 16 tokens x a quarter of the experts per block (4x the blocks), 64-k tiles; logits to rlog, then pf_route_w. grid = (ceil(T / 16), 4).
extern "C" __global__ __launch_bounds__(256) void pf_router_lg16(const float* A, const unsigned short* W, int T, float* rlog) {
    router_gemm<16, 64, 4>(A, W, nullptr, T, nullptr, nullptr, nullptr, rlog);
}
// Router tail alone, one wave per token (the arithmetic of pf_route). grid = ceil(T / 8), block 256.
extern "C" __global__ __launch_bounds__(256) void pf_route_w(const float* logits, const float* gate_w, const float* a, int T, int* ids, float* wts, float* sgate) {
    const int tk = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (tk >= T) return;
    float lg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lg[j] = logits[(size_t)tk * 256 + 32 * j + l];
    route_token(lg, a + (size_t)tk * 2048, gate_w, tk, l, ids, wts, sgate);
}

// M6.8: bucketed stable counting sort of the (token, slot) pairs by expert, the same outputs as pf_sort_count + pf_sort_prefix + pf_sort_scatter (no memset, no global atomics).
// Pairs are cut into blocks of 1024 (nb = ceil(npairs / 1024) <= 32).
// pf_sort_hist: bh[b][e] = pairs of expert e in block b. grid = nb, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_sort_hist(const int* ids, int npairs, int* bh) {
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
    bh[b * 256 + t] = h[t];
}
// pf_sort_prefix2: counts[e], boff[b][e] = pairs of expert e in blocks before b, then pf_sort_prefix's offsets and 128-row tile lists. grid = 1, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_sort_prefix2(const int* bh, int nb, int* counts, int* boff, int* offsets, int* tile_e, int* tile_r0, int* tile_cnt, int* ntiles) {
    __shared__ int s[256], s2[256];
    const int e = threadIdx.x;
    int c = 0;
    for (int b = 0; b < nb; ++b) { boff[b * 256 + e] = c; c += bh[b * 256 + e]; }
    counts[e] = c;
    const int nt = (c + 127) >> 7;
    s[e] = c;
    s2[e] = nt;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int a = e >= off ? s[e - off] : 0, bb = e >= off ? s2[e - off] : 0;
        __syncthreads();
        s[e] += a;
        s2[e] += bb;
        __syncthreads();
    }
    const int base = s[e] - c, tbase = s2[e] - nt;
    offsets[e] = base;
    for (int k = 0; k < nt; ++k) {
        tile_e[tbase + k] = e;
        tile_r0[tbase + k] = base + k * 128;
        tile_cnt[tbase + k] = min(128, c - k * 128);
    }
    if (e == 255) { offsets[256] = s[255]; *ntiles = s2[255]; }
}
// pf_sort_scatter2: block b places its 1024 pairs in (token, slot) order: 4 rounds of 256, within a wave by an 8-bit ballot multisplit, across waves by per-wave counts.
// pair_tok[pos] = token, slot_pos[pair] = pos (stable, so identical to pf_sort_scatter). grid = nb, block 256.
extern "C" __global__ __launch_bounds__(256) void pf_sort_scatter2(const int* ids, int npairs, const int* offsets, const int* boff, int* pair_tok, int* slot_pos) {
    __shared__ int run[256];
    __shared__ int wc[8][256];
    const int b = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    run[t] = offsets[t] + boff[b * 256 + t];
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
            slot_pos[p] = pos;
        }
        __syncthreads();
        int add = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { add += wc[i][t]; wc[i][t] = 0; }
        run[t] += add;
        __syncthreads();
    }
}

// M6.8: pf_gdn_conv with pf_gdn_norm fused (bit-identical): blocks 0..15 hold the 32 q / k heads of 128 channels (2 per block, 4 waves each); their silu outputs are
// L2-normalised in registers with pf_gdn_norm's reduction order (each wave's xor tree, then the 4 wave sums in order) before the single store. grid = (32, T), block 256.
extern "C" __global__ __launch_bounds__(256) void pf_gdn_convn(const float* qkvz, const float* conv_w, const float* conv_in, float* conv_out, float* u, const float* ba,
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


// M6.8 (MAAVO_PF_ATTNP): pipelined, LDS-lean q2s. q2p: F16 KV cache, q2p8: int8 KV cache (fixed at compile time; the kv_i8 argument is ignored).
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_q2p(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                  int pos0, float kq_scale, const f16* Ks, const f16* Vs, int) {
    qsa_attn_q2p<false>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}
extern "C" __global__ __launch_bounds__(256) void pf_qsa_attn_q2p8(const float* Qn, const float* Qf, const f16* Kc, const f16* Vc, const unsigned* ub, int ub_stride, const int* nub, f16* O16, int T,
                                                                   int pos0, float kq_scale, const f16* Ks, const f16* Vs, int) {
    qsa_attn_q2p<true>(Qn, Qf, Kc, Vc, ub, ub_stride, nub, O16, T, pos0, kq_scale, Ks, Vs);
}
#endif   // !M113_IMG
