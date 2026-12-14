// Batched prefill GEMMs (M6.1, docs/spec/prefill_design.md sections 3.1 and 3.6): F16 / BF16 WMMA (16x16x16, wave32, F32 accumulation) with the quantised
// weight rows dequantised per 32-element sub-block into LDS. C[m][n] = sum_k A[m][k] W[n][k].
//   dense: pf_gemm_<type>, pf_gemm_bf16, pf_sgemm_f32
//   grouped experts: pf_moe_gu_<type> (gate + up + SwiGLU), pf_moe_dn_<type> (down)
// WMMA fragment layout (verified on the device, see the report): lane l holds row (l & 15) of A / column (l & 15) of B, 16 consecutive k;
// accumulator element i of lane l is C[2 i + (l >> 4)][l & 15].
#include "prefill_common.h"

#ifndef PF_OCC
#define PF_OCC __attribute__((amdgpu_waves_per_eu(8)))
#endif
namespace pf {

constexpr int BK = 64, LDK = 72;   // k per iteration, LDS row pitch in halves (144 B: 16-byte aligned rows)

template <int BM, int BN, int WGM, int WGN>
struct Cfg {
    static constexpr int TM = BM / WGM / 16, TN = BN / WGN / 16;
    static constexpr int AV = BM * 8 / 256;   // 16-byte vectors of the A tile per thread
    static constexpr size_t A_B = (size_t)BM * LDK * 2, B_B = (size_t)BN * LDK * 2;
};

struct DQ_BF16 {
    static constexpr int BE = 1, BB = 2;
    __device__ static void deq32(const uint8_t* rowp, int sb, uint32_t* o) {
        const uint4* s = reinterpret_cast<const uint4*>(rowp + (size_t)sb * 64);
        uint4* d = reinterpret_cast<uint4*>(o);
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    }
};

template <bool BF>
__device__ __forceinline__ float8 wmma(const f16* a, const f16* b, float8 c) {
    if constexpr (BF) return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(short16, ld_frag(a)), __builtin_bit_cast(short16, ld_frag(b)), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(a), ld_frag(b), c);
}

// One output tile. ap[i]: source pointer of the i-th 16-byte vector of this thread's A rows (nullptr = zeros), bp: weight row of this thread (nullptr = zeros).
// brow = tile row loaded by this thread (tid >> 1), sbi = tid & 1.
template <class DQ, bool BF, int BM, int BN, int WGM, int WGN>
__device__ __forceinline__ void mainloop(const f16* const (&ap)[Cfg<BM, BN, WGM, WGN>::AV], const uint8_t* bp, int K, f16* As, f16* Bs,
                                         float8 (&acc)[Cfg<BM, BN, WGM, WGN>::TM][Cfg<BM, BN, WGM, WGN>::TN], int mrows = BM) {
    using C = Cfg<BM, BN, WGM, WGN>;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const int brow = tid >> 1, sbi = tid & 1;
    // Software pipeline: the global loads and the weight dequantisation of tile k0 + BK are issued before the WMMAs of tile k0 (registers hold the next tile; LDS is single buffered).
    uint4 ax[C::AV];
    uint32_t o[16];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < C::AV; ++i) {
            const int c = (tid + i * 256) & 7;
            ax[i] = make_uint4(0, 0, 0, 0);
            if (ap[i]) ax[i] = *reinterpret_cast<const uint4*>(ap[i] + k0 + c * 8);
        }
        if (bp) DQ::deq32(bp, (k0 >> 5) + sbi, o);
        else {
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] = 0;
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < C::AV; ++i) {
            const int v = tid + i * 256, row = v >> 3, c = v & 7;
            *reinterpret_cast<uint4*>(As + row * LDK + c * 8) = ax[i];
        }
        uint4* bd = reinterpret_cast<uint4*>(Bs + brow * LDK + sbi * 32);
        bd[0] = make_uint4(o[0], o[1], o[2], o[3]);
        bd[1] = make_uint4(o[4], o[5], o[6], o[7]);
        bd[2] = make_uint4(o[8], o[9], o[10], o[11]);
        bd[3] = make_uint4(o[12], o[13], o[14], o[15]);
        __syncthreads();
        if (k0 + BK < K) fetch(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks)
#pragma unroll
            for (int tm = 0; tm < C::TM; ++tm)
#pragma unroll
                for (int tn = 0; tn < C::TN; ++tn)
                    if (wm * (BM / WGM) + tm * 16 < mrows)   // M6.3: sub-tiles entirely beyond the valid rows are skipped (wave-uniform)
                    acc[tm][tn] = wmma<BF>(As + (wm * (BM / WGM) + tm * 16 + (l & 15)) * LDK + ks * 16, Bs + (wn * (BN / WGN) + tn * 16 + (l & 15)) * LDK + ks * 16, acc[tm][tn]);
        __syncthreads();
    }
}

// M6.3: F16 epilogue for the grouped down projection: out = f16(acc * scale), wave-private staging of 32 x 32 floats per pass in the pipeline buffers (free after the main loop), 16-byte stores of 8 halves (64 contiguous bytes per row).
// The scale (1/8 for ypair) keeps expert outputs inside the F16 range with 3 bits of headroom; the combine kernel multiplies it back (exact, a power of two).
template <int TM, int TN>
__device__ __forceinline__ void store_tile_f16(const float8 (&acc)[TM][TN], float* smem_f, int wave_row0, int m0, int mrows, int n0, int ncols, f16* Cg, int ldc, float scale) {
    static_assert(TN == 2, "wave sub-tile is 32 columns wide");
    constexpr int PITCH = 36;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float* tile = smem_f + w * (32 * PITCH);
#pragma unroll
    for (int th = 0; th < TM / 2; ++th) {
        __syncthreads();
#pragma unroll
        for (int tm2 = 0; tm2 < 2; ++tm2)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int i = 0; i < 8; ++i) tile[(tm2 * 16 + 2 * i + (l >> 4)) * PITCH + tn * 16 + (l & 15)] = acc[th * 2 + tm2][tn][i];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = (l >> 2) + 8 * k, c = (l & 3) * 8;
            const int m = m0 + wave_row0 + th * 32 + r, n = n0 + c;
            const float4 a = *reinterpret_cast<const float4*>(tile + r * PITCH + c), b = *reinterpret_cast<const float4*>(tile + r * PITCH + c + 4);
            if (m < mrows && n < ncols) {
                uint4 o;
                o.x = pack2(a.x * scale, a.y * scale);
                o.y = pack2(a.z * scale, a.w * scale);
                o.z = pack2(b.x * scale, b.y * scale);
                o.w = pack2(b.z * scale, b.w * scale);
                *reinterpret_cast<uint4*>(Cg + (size_t)m * ldc + n) = o;
            }
        }
    }
}

// ---- dense -----------------------------------------------------------------------------------------------------------------------------------------------
// A: [M][lda] (F16, or BF16 bits for the BF16 kernel), W: raw rows of K / BE blocks, C: [M][ldc] F32. grid = (ceil(M / 128), ceil(N / 128)).
template <class DQ, bool BF, int BM = 128, int BN = 128, int WGM = 2, int WGN = 4>
__device__ __forceinline__ void gemm_dense(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* Cg, int ldc, int kofs = 0, int kcnt = -1) {
    using C = Cfg<BM, BN, WGM, WGN>;
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    f16* As = smem;
    f16* Bs = smem + BM * LDK;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const f16* ap[C::AV];
#pragma unroll
    for (int i = 0; i < C::AV; ++i) {
        const int v = tid + i * 256, row = v >> 3;
        ap[i] = (m0 + row < M) ? A + (size_t)(m0 + row) * lda + kofs : nullptr;
    }
    const size_t rb = (size_t)(K / DQ::BE) * DQ::BB;
    const int nrow = n0 + (tid >> 1);
    const uint8_t* bp = nrow < N ? W + (size_t)nrow * rb + (size_t)(kofs / DQ::BE) * DQ::BB : nullptr;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    mainloop<DQ, BF, BM, BN, WGM, WGN>(ap, bp, kcnt < 0 ? K : kcnt, As, Bs, acc);
#pragma unroll
    for (int tm = 0; tm < C::TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < C::TN; ++tn) {
            const int n = n0 + wn * (BN / WGN) + tn * 16 + (l & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + wm * (BM / WGM) + tm * 16 + 2 * i + (l >> 4);
                if (m < M && n < N) Cg[(size_t)m * ldc + n] = acc[tm][tn][i];
            }
        }
}

#define PF_DENSE(NAME, DQT, BFF)                                                                                                                   \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) { \
        gemm_dense<DQT, BFF>(A, lda, W, M, N, K, C, ldc);                                                                                          \
    }
// M6.2: 64-row tiles (twice the blocks) for the GEMMs that fill fewer than about 3 blocks per CU with 128 x 128 tiles (N <= 512 at 2048 tokens): grid = (ceil(M / 64), ceil(N / 128))
#define PF_DENSE_S(NAME, DQT, BFF)                                                                                                                 \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##_s(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) { \
        gemm_dense<DQT, BFF, 64, 128, 2, 4>(A, lda, W, M, N, K, C, ldc);                                                                           \
    }
// M6.3 split-K: 64-row tiles, blockIdx.z selects a K slice of kslice elements; slice z writes its partial sum to C + z * pstride (summed by the consumer, pf_hc_lo).
#define PF_DENSE_SK(NAME, DQT, BFF)                                                                                                                \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##_sk(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc, int kslice, \
                                                                           unsigned long long pstride) {                                                 \
        gemm_dense<DQT, BFF, 64, 128, 2, 4>(A, lda, W, M, N, K, C + (size_t)blockIdx.z * pstride, ldc, (int)blockIdx.z * kslice, kslice);              \
    }
PF_DENSE(q8_0, DQ_Q8_0, false)
PF_DENSE(q5_k, DQ_Q5_K, false)
PF_DENSE(q6_k, DQ_Q6_K, false)
PF_DENSE(q4_k, DQ_Q4_K, false)
PF_DENSE(iq4_xs, DQ_IQ4_XS, false)
PF_DENSE(iq3_xxs, DQ_IQ3_XXS, false)
PF_DENSE(iq3_s, DQ_IQ3_S, false)
PF_DENSE(iq2_xxs, DQ_IQ2_XXS, false)
PF_DENSE(iq2_xs, DQ_IQ2_XS, false)
PF_DENSE(iq2_s, DQ_IQ2_S, false)
PF_DENSE(bf16, DQ_BF16, true)   // A and W are BF16 bit patterns
PF_DENSE_S(q8_0, DQ_Q8_0, false)
PF_DENSE_S(q5_k, DQ_Q5_K, false)
PF_DENSE_S(q6_k, DQ_Q6_K, false)
PF_DENSE_S(q4_k, DQ_Q4_K, false)
PF_DENSE_S(iq4_xs, DQ_IQ4_XS, false)
PF_DENSE_S(iq3_xxs, DQ_IQ3_XXS, false)
PF_DENSE_S(iq3_s, DQ_IQ3_S, false)
PF_DENSE_S(iq2_xxs, DQ_IQ2_XXS, false)
PF_DENSE_S(iq2_xs, DQ_IQ2_XS, false)
PF_DENSE_S(iq2_s, DQ_IQ2_S, false)
PF_DENSE_S(bf16, DQ_BF16, true)
PF_DENSE_SK(q8_0, DQ_Q8_0, false)
PF_DENSE_SK(q5_k, DQ_Q5_K, false)
PF_DENSE_SK(q6_k, DQ_Q6_K, false)
PF_DENSE_SK(q4_k, DQ_Q4_K, false)
PF_DENSE_SK(iq4_xs, DQ_IQ4_XS, false)
PF_DENSE_SK(iq3_xxs, DQ_IQ3_XXS, false)
PF_DENSE_SK(iq3_s, DQ_IQ3_S, false)
PF_DENSE_SK(iq2_xxs, DQ_IQ2_XXS, false)
PF_DENSE_SK(iq2_xs, DQ_IQ2_XS, false)
PF_DENSE_SK(iq2_s, DQ_IQ2_S, false)



// ---- F32 x F32 (router: near-tie sensitive, plan section 11) --------------------------------------------------------------------------------------------
// C[m][n] = sum_k A[m][k] W[n][k]; 64 x 64 tile, 16 x 16 threads, 4 x 4 per thread, K tiles of 32 through LDS. grid = (ceil(M / 64), ceil(N / 64)).
extern "C" __global__ __launch_bounds__(256) void pf_sgemm_f32(const float* A, const float* W, int M, int N, int K, float* C, int ldc) {
    __shared__ float As[64][33], Ws[64][33];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = threadIdx.x; i < 64 * 32; i += 256) {
            const int r = i >> 5, c = i & 31;
            As[r][c] = (m0 + r < M) ? A[(size_t)(m0 + r) * K + k0 + c] : 0.f;
            Ws[r][c] = (n0 + r < N) ? W[(size_t)(n0 + r) * K + k0 + c] : 0.f;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[ty + 16 * i][k]; b[i] = Ws[tx + 16 * i][k]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (m < M && n < N) C[(size_t)m * ldc + n] = acc[i][j];
        }
}

// ---- grouped experts ------------------------------------------------------------------------------------------------------------------------------------
// Tile table (built by pf_sort): tile_e[t] expert, tile_r0[t] first sorted pair row, tile_cnt[t] rows (<= 128, M6.3: was 64). eptr: resolved expert pointers [256][3] (gate, up, down).
// WMMA sub-tiles of 16 rows beyond tile_cnt are skipped, so a tile costs its dequantisation plus ceil(cnt / 16) row groups of WMMA.
// gate/up: tile columns are 8 groups of 16 weight rows ordered g0 u0 g1 u1 ...; wave wn owns groups 2wn, 2wn+1 = gate and up of the same 16 hidden columns n0 + 16wn..,
// so h = silu(g) * u is formed in registers (no LDS staging of the C tile).
template <class DQ>
__device__ __forceinline__ void moe_gu(const f16* a16, const int* pair_tok, const int* tile_e, const int* tile_r0, const int* tile_cnt, const int* ntiles,
                                       const unsigned long long* eptr, f16* h16) {
    constexpr int BM = 128, BN = 128, WGM = 2, WGN = 4;
    using C = Cfg<BM, BN, WGM, WGN>;
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    const int tile = blockIdx.x;
    if (tile >= *ntiles) return;
    f16* As = smem;
    f16* Bs = smem + BM * LDK;
    const int e = tile_e[tile], r0 = tile_r0[tile], cnt = tile_cnt[tile], n0 = blockIdx.y * 64;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const f16* ap[C::AV];
#pragma unroll
    for (int i = 0; i < C::AV; ++i) {
        const int v = tid + i * 256, row = v >> 3;
        ap[i] = row < cnt ? a16 + (size_t)pair_tok[r0 + row] * 2048 : nullptr;
    }
    const size_t rb = (size_t)(2048 / DQ::BE) * DQ::BB;
    const int brow = tid >> 1, grp = brow >> 4;
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(eptr[e * 3 + (grp & 1)]);
    const uint8_t* bp = wbase + (size_t)(n0 + (grp >> 1) * 16 + (brow & 15)) * rb;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    mainloop<DQ, false, BM, BN, WGM, WGN>(ap, bp, 2048, As, Bs, acc, cnt);
    const int n = n0 + wn * 16 + (l & 15);
#pragma unroll
    for (int tm = 0; tm < C::TM; ++tm)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm * (BM / WGM) + tm * 16 + 2 * i + (l >> 4);
            if (r < cnt) h16[(size_t)(r0 + r) * 512 + n] = (f16)(silu_f(acc[tm][0][i]) * acc[tm][1][i]);
        }
}

// down: A = h16 rows r0.. [512 wide], B rows = down rows n0.. (128 per block), out ypair[(r0 + r)][n]
template <class DQ>
__device__ __forceinline__ void moe_dn(const f16* h16, const int* tile_e, const int* tile_r0, const int* tile_cnt, const int* ntiles, const unsigned long long* eptr,
                                       f16* ypair, int c0, int nc) {
    constexpr int BM = 128, BN = 128, WGM = 2, WGN = 4;
    using C = Cfg<BM, BN, WGM, WGN>;
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    const int tile = blockIdx.x;
    if (tile >= *ntiles) return;
    f16* As = smem;
    f16* Bs = smem + BM * LDK;
    const int e = tile_e[tile], r0 = tile_r0[tile], cnt = tile_cnt[tile], n0 = c0 + blockIdx.y * 128;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const f16* ap[C::AV];
#pragma unroll
    for (int i = 0; i < C::AV; ++i) {
        const int v = tid + i * 256, row = v >> 3;
        ap[i] = row < cnt ? h16 + (size_t)(r0 + row) * 512 : nullptr;
    }
    const size_t rb = (size_t)(512 / DQ::BE) * DQ::BB;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(eptr[e * 3 + 2]) + (size_t)(n0 + (tid >> 1)) * rb;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    mainloop<DQ, false, BM, BN, WGM, WGN>(ap, bp, 512, As, Bs, acc, cnt);
    store_tile_f16<C::TM, C::TN>(acc, reinterpret_cast<float*>(smem), wm * (BM / WGM), 0, cnt, blockIdx.y * 128 + wn * (BN / WGN), nc, ypair + (size_t)r0 * nc, nc, 0.125f);
}

#define PF_MOE(NAME, DQT)                                                                                                                              \
    extern "C" __global__ __launch_bounds__(256) PF_OCC void pf_moe_gu_##NAME(const f16* a16, const int* pair_tok, const int* tile_e, const int* tile_r0,   \
                                                                       const int* tile_cnt, const int* ntiles, const unsigned long long* eptr,       \
                                                                       f16* h16) {                                                                   \
        moe_gu<DQT>(a16, pair_tok, tile_e, tile_r0, tile_cnt, ntiles, eptr, h16);                                                                    \
    }                                                                                                                                                \
    extern "C" __global__ __launch_bounds__(256) PF_OCC void pf_moe_dn_##NAME(const f16* h16, const int* tile_e, const int* tile_r0, const int* tile_cnt,    \
                                                                       const int* ntiles, const unsigned long long* eptr, f16* ypair, int c0, int nc) { \
        moe_dn<DQT>(h16, tile_e, tile_r0, tile_cnt, ntiles, eptr, ypair, c0, nc);                                                                            \
    }
PF_MOE(iq4_xs, DQ_IQ4_XS)
PF_MOE(q4_k, DQ_Q4_K)
PF_MOE(q5_k, DQ_Q5_K)
PF_MOE(iq3_xxs, DQ_IQ3_XXS)
PF_MOE(iq3_s, DQ_IQ3_S)
PF_MOE(iq2_xxs, DQ_IQ2_XXS)
PF_MOE(iq2_xs, DQ_IQ2_XS)
PF_MOE(iq2_s, DQ_IQ2_S)

} // namespace pf
