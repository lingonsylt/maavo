// Batched prefill GEMMs (M6.1, docs/spec/prefill_design.md sections 3.1 and 3.6): F16 / BF16 WMMA (16x16x16, wave32, F32 accumulation) with the quantised
// weight rows dequantised per 32-element sub-block into LDS. C[m][n] = sum_k A[m][k] W[n][k].
//   dense: pf_gemm_<type>, pf_gemm_bf16, pf_sgemm_f32
//   grouped experts: pf_moe_gu_<type> (gate + up + SwiGLU), pf_moe_dn_<type> (down)
// WMMA fragment layout (verified on the device, see the report): lane l holds row (l & 15) of A / column (l & 15) of B, 16 consecutive k;
// accumulator element i of lane l is C[2 i + (l >> 4)][l & 15].
#include "kernels/hip/prefill_common.h"

#ifndef PF_OCC
#define PF_OCC __attribute__((amdgpu_waves_per_eu(8)))
#endif
namespace pf {

constexpr int BK = 64, LDK = 72;   // k per iteration, LDS row pitch in halves (144 B: 16-byte aligned rows)
template <class DQ, bool DEF> struct raw_of { using type = int; };
template <class DQ> struct raw_of<DQ, true> { using type = typename DQ::Raw; };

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
template <class DQ, bool BF, int BM, int BN, int WGM, int WGN, bool NS = false>
__device__ __forceinline__ void mainloop(const f16* const (&ap)[Cfg<BM, BN, WGM, WGN>::AV], const uint8_t* bp, int K, f16* As, f16* Bs,
                                         float8 (&acc)[Cfg<BM, BN, WGM, WGN>::TM][Cfg<BM, BN, WGM, WGN>::TN], int mrows = BM, int ncols = BN) {
    using C = Cfg<BM, BN, WGM, WGN>;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const int brow = tid >> 1, sbi = tid & 1;
    // Software pipeline: the global loads and the weight dequantisation of tile k0 + BK are issued before the WMMAs of tile k0 (registers hold the next tile; LDS is single buffered).
    // M6.4: types with a Raw (DQ_*_D) defer the arithmetic: the raw bytes of tile k0 + BK are loaded before the WMMAs of tile k0 and converted after them.
    constexpr bool DEF = requires { typename DQ::Raw; };
    uint4 ax[C::AV];
    uint32_t o[16];
    typename raw_of<DQ, DEF>::type raw;
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < C::AV; ++i) {
            const int c = (tid + i * 256) & 7;
            ax[i] = make_uint4(0, 0, 0, 0);
            if (ap[i]) ax[i] = *reinterpret_cast<const uint4*>(ap[i] + k0 + c * 8);
        }
        if constexpr (DEF) {
            if (bp) DQ::load(bp, (k0 >> 5) + sbi, raw);
        } else {
            if (bp) DQ::deq32(bp, (k0 >> 5) + sbi, o);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) o[i] = 0;
            }
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        if constexpr (DEF) {
            if (bp) DQ::conv(raw, (k0 >> 5) + sbi, o);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) o[i] = 0;
            }
        }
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
                    if (wm * (BM / WGM) + tm * 16 < mrows && (!NS || wn * (BN / WGN) + tn * 16 < ncols))   // M6.3: sub-tiles entirely beyond the valid rows are skipped (wave-uniform); M6.4 (NS): also columns
                    acc[tm][tn] = wmma<BF>(As + (wm * (BM / WGM) + tm * 16 + (l & 15)) * LDK + ks * 16, Bs + (wn * (BN / WGN) + tn * 16 + (l & 15)) * LDK + ks * 16, acc[tm][tn]);
        __syncthreads();
    }
}

// ---- M6.7 main loop (bit-identical to mainloop: same WMMAs in the same k order per accumulator) ---------------------------------------------------------
// The M6.4 loop computes the wave index from threadIdx.x, which the compiler cannot prove wave-uniform, so every WMMA sat in its own exec-masked block with
// its own fragment loads and an lgkmcnt(0) wait; and the dequantisation of tile k + 1 waited for its global loads before the WMMAs of tile k (thread trace:
// 29 % of wave cycles in LDS waits, 25 % in global-load waits). Here the wave index is readfirstlane'd, the valid 16-row groups of the wave (ntm) are
// a scalar, each k step is straight-line code for one ntm (switch once per k step), all fragments of a 16-wide k slice are loaded before its WMMAs, and the
// dequantisation is always deferred (raw bytes of tile k + 1 are loaded before the WMMAs of tile k and converted after them).
// Callers pass valid (clamped) A row pointers and weight row: rows beyond mrows / columns beyond ncols compute garbage that is never stored.
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
template <bool BF>
__device__ __forceinline__ float8 wmma_v(half16 a, half16 b, float8 c) {
    if constexpr (BF) return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(short16, a), __builtin_bit_cast(short16, b), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
// Workgroup barrier for LDS only. __syncthreads() is a workgroup-scope fence plus s_barrier, and in WGP mode that fence waits for every outstanding
// global load (s_waitcnt vmcnt(0)), so a register prefetch issued before a barrier had to land at it. The main loop needs only its LDS stores
// complete and visible (lgkmcnt(0)); the global loads go to registers, whose uses the compiler guards with vmcnt waits itself. The memory clobber
// keeps the compiler from moving LDS accesses across.
__device__ __forceinline__ void bar_lds() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// One BK = 64 step of WMMAs for the first NTM row groups and NTN column groups of the wave tile. Aw / Bw: this lane's fragment row of the wave tile.
// (An explicit two-slice fragment pipeline, fragments of slice ks + 1 loaded before the WMMAs of slice ks, was measured: more VGPRs, spills at
// the 240 VGPR cap of 6 waves; not kept.)
template <bool BF, int TM, int TN, int NTM, int NTN>
__device__ __forceinline__ void kstep(const f16* Aw, const f16* Bw, float8 (&acc)[TM][TN]) {
#pragma unroll
    for (int ks = 0; ks < BK / 16; ++ks) {
        half16 a[NTM], b[NTN];
#pragma unroll
        for (int tm = 0; tm < NTM; ++tm) a[tm] = ld_frag(Aw + tm * 16 * LDK + ks * 16);
#pragma unroll
        for (int tn = 0; tn < NTN; ++tn) b[tn] = ld_frag(Bw + tn * 16 * LDK + ks * 16);
#pragma unroll
        for (int tm = 0; tm < NTM; ++tm)
#pragma unroll
            for (int tn = 0; tn < NTN; ++tn) acc[tm][tn] = wmma_v<BF>(a[tm], b[tn], acc[tm][tn]);
    }
}
template <bool BF, int TM, int TN, int NTN>
__device__ __forceinline__ void kstep_rows(int ntm, const f16* Aw, const f16* Bw, float8 (&acc)[TM][TN]) {   // ntm: wave-uniform (SGPR)
    static_assert(TM <= 4, "row groups per wave");
    if (ntm >= TM) kstep<BF, TM, TN, TM, NTN>(Aw, Bw, acc);
    else if (ntm == 3) { if constexpr (TM > 3) kstep<BF, TM, TN, 3, NTN>(Aw, Bw, acc); }
    else if (ntm == 2) { if constexpr (TM > 2) kstep<BF, TM, TN, 2, NTN>(Aw, Bw, acc); }
    else if (ntm == 1) { if constexpr (TM > 1) kstep<BF, TM, TN, 1, NTN>(Aw, Bw, acc); }
}

template <class DQ, bool BF, int BM, int BN, int WGM, int WGN, bool NS = false, int PD = 1, bool MA = false>
__device__ __forceinline__ void mainloop2(const f16* const (&ap)[Cfg<BM, BN, WGM, WGN>::AV], const uint8_t* bp, int K, f16* As, f16* Bs,
                                          float8 (&acc)[Cfg<BM, BN, WGM, WGN>::TM][Cfg<BM, BN, WGM, WGN>::TN], int mrows = BM, int ncols = BN) {
    // PD: prefetch distance of the weight bytes in k steps. PD = 2 (grouped experts: the weights stream from DRAM) keeps the raw weight loads of
    // tiles k + 1 and k + 2 in flight; the A rows (L2 / MALL) are always fetched one step ahead (A at distance 2 measured slower: more VGPRs).
    // PD = 2 needs a deferred loader (DQ::Raw). MA: rows beyond mrows are not loaded (zeros).
    using C = Cfg<BM, BN, WGM, WGN>;
    constexpr int TM = C::TM, TN = C::TN;
    const int tid = threadIdx.x, l = tid & 31;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = w / WGN, wn = w % WGN;
    const int brow = tid >> 1, sbi = tid & 1;
    const int ntm = min(TM, max(0, (mrows - wm * (BM / WGM) + 15) >> 4));
    const int ntn = NS ? min(TN, max(0, (ncols - wn * (BN / WGN) + 15) >> 4)) : TN;
    const f16* Aw = As + (wm * (BM / WGM) + (l & 15)) * LDK;
    const f16* Bw = Bs + (wn * (BN / WGN) + (l & 15)) * LDK;
    constexpr bool DEF = requires { typename DQ::Raw; };
    static_assert(PD == 1 || (PD == 2 && DEF), "prefetch distance 2 needs a deferred loader");
    u32x4 ax[C::AV];   // a native vector (a uint4 struct array copied global -> private -> LDS stayed in scratch)
    uint32_t o[16];
    typename raw_of<DQ, DEF>::type raw[PD];
    auto fetchA = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < C::AV; ++i) {
            const int c = (tid + i * 256) & 7;
            if constexpr (MA) {   // rows beyond mrows: no load (partial expert tiles; a duplicate row would still cost load bandwidth)
                ax[i] = u32x4{0, 0, 0, 0};
                if (((tid + i * 256) >> 3) < mrows) ax[i] = *reinterpret_cast<const u32x4*>(ap[i] + k0 + c * 8);
            } else {
                ax[i] = *reinterpret_cast<const u32x4*>(ap[i] + k0 + c * 8);
            }
        }
    };
    auto fetchB = [&]<int S>(int k0) __attribute__((always_inline)) {
        if constexpr (DEF) DQ::load(bp, (k0 >> 5) + sbi, raw[S]);
        else DQ::deq32(bp, (k0 >> 5) + sbi, o);
    };
    auto step = [&]<int S>(int k0) __attribute__((always_inline)) {
        if constexpr (DEF) DQ::conv(raw[S], (k0 >> 5) + sbi, o);
#pragma unroll
        for (int i = 0; i < C::AV; ++i) {
            const int v = tid + i * 256, row = v >> 3, c = v & 7;
            *reinterpret_cast<u32x4*>(As + row * LDK + c * 8) = ax[i];
        }
        uint4* bd = reinterpret_cast<uint4*>(Bs + brow * LDK + sbi * 32);
        bd[0] = make_uint4(o[0], o[1], o[2], o[3]);
        bd[1] = make_uint4(o[4], o[5], o[6], o[7]);
        bd[2] = make_uint4(o[8], o[9], o[10], o[11]);
        bd[3] = make_uint4(o[12], o[13], o[14], o[15]);
        bar_lds();
        if (k0 + BK < K) fetchA(k0 + BK);
        if (k0 + PD * BK < K) fetchB.template operator()<S>(k0 + PD * BK);
        if (!NS || ntn >= TN) kstep_rows<BF, TM, TN, TN>(ntm, Aw, Bw, acc);
        else if constexpr (NS && TN == 2) { if (ntn == 1) kstep_rows<BF, TM, TN, 1>(ntm, Aw, Bw, acc); }
        else if constexpr (NS) {
            static_assert(!NS || TN == 2, "NS with TN == 2 only");
        }
        bar_lds();
    };
    fetchA(0);
    fetchB.template operator()<0>(0);
    if constexpr (PD == 1) {
        for (int k0 = 0; k0 < K; k0 += BK) step.template operator()<0>(k0);
    } else {
        if (BK < K) fetchB.template operator()<1>(BK);
        for (int k0 = 0; k0 < K; k0 += 2 * BK) {
            step.template operator()<0>(k0);
            if (k0 + BK < K) step.template operator()<1>(k0 + BK);   // K an odd multiple of BK (split-K slices)
        }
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
template <class DQ, bool BF, int BM = 128, int BN = 128, int WGM = 2, int WGN = 4, bool NS = false, bool XN = false, bool V2 = false>
__device__ __forceinline__ void gemm_dense(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* Cg, int ldc, int kofs = 0, int kcnt = -1) {
    using C = Cfg<BM, BN, WGM, WGN>;
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    f16* As = smem;
    f16* Bs = smem + BM * LDK;
    const int m0 = (XN ? blockIdx.y : blockIdx.x) * BM, n0 = (XN ? blockIdx.x : blockIdx.y) * BN;   // M6.5 XN: column tiles fastest in the grid (the tiles that share A rows run together)
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const f16* ap[C::AV];
#pragma unroll
    for (int i = 0; i < C::AV; ++i) {
        const int v = tid + i * 256, row = v >> 3;
        if constexpr (V2) ap[i] = A + (size_t)min(m0 + row, M - 1) * lda + kofs;   // M6.7: clamped rows (their outputs are not stored)
        else ap[i] = (m0 + row < M) ? A + (size_t)(m0 + row) * lda + kofs : nullptr;
    }
    const size_t rb = (size_t)(K / DQ::BE) * DQ::BB;
    const int nrow = n0 + (tid >> 1);
    const uint8_t* bp = nrow < N ? W + (size_t)nrow * rb + (size_t)(kofs / DQ::BE) * DQ::BB : nullptr;
    if constexpr (V2) bp = W + (size_t)min(nrow, N - 1) * rb + (size_t)(kofs / DQ::BE) * DQ::BB;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (V2) {
        mainloop2<DQ, BF, BM, BN, WGM, WGN, NS>(ap, bp, kcnt < 0 ? K : kcnt, As, Bs, acc, M - m0, N - n0);
    } else if constexpr (NS) {   // M6.4: the column checks only in the tiles that reach past N
        if (N - n0 < BN) mainloop<DQ, BF, BM, BN, WGM, WGN, true>(ap, bp, kcnt < 0 ? K : kcnt, As, Bs, acc, BM, N - n0);
        else mainloop<DQ, BF, BM, BN, WGM, WGN, false>(ap, bp, kcnt < 0 ? K : kcnt, As, Bs, acc);
    } else {
        mainloop<DQ, BF, BM, BN, WGM, WGN>(ap, bp, kcnt < 0 ? K : kcnt, As, Bs, acc);
    }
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
// M6.4: split-K with the WMMA sub-tiles beyond N skipped (the hyper-connection down GEMM: N = 260 in tiles of 128 columns), bit-identical to _sk
#define PF_DENSE_SKN(NAME, DQT, BFF)                                                                                                               \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##n_sk(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc, int kslice, \
                                                                            unsigned long long pstride) {                                                \
        gemm_dense<DQT, BFF, 64, 128, 2, 4, true>(A, lda, W, M, N, K, C + (size_t)blockIdx.z * pstride, ldc, (int)blockIdx.z * kslice, kslice);      \
    }
// M6.5: as n_sk with the column tiles fastest in the grid: grid = (ceil(N / 128), ceil(M / 64), slices). Same arithmetic per tile (bit-identical); only the dispatch order differs.
#define PF_DENSE_SKNX(NAME, DQT, BFF)                                                                                                              \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##n_skx(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc, int kslice, \
                                                                             unsigned long long pstride) {                                               \
        gemm_dense<DQT, BFF, 64, 128, 2, 4, true, true>(A, lda, W, M, N, K, C + (size_t)blockIdx.z * pstride, ldc, (int)blockIdx.z * kslice, kslice); \
    }
PF_DENSE_SKNX(q8_0, DQ_Q8_0, false)
PF_DENSE_SKNX(q5_k, DQ_Q5_K, false)
PF_DENSE_SKN(q8_0, DQ_Q8_0, false)
PF_DENSE_SKN(q5_k, DQ_Q5_K, false)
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
PF_DENSE(q8_0d, DQ_Q8_0_D, false)   // M6.4: deferred dequantisation variants (bit-identical to the plain ones)
PF_DENSE(q5_kd, DQ_Q5_K_D, false)
PF_DENSE(q6_kd, DQ_Q6_K_D, false)
PF_DENSE(q4_kd, DQ_Q4_K_D, false)
PF_DENSE(iq4_xsd, DQ_IQ4_XS_D, false)
PF_DENSE_S(q8_0d, DQ_Q8_0_D, false)
PF_DENSE_S(q5_kd, DQ_Q5_K_D, false)
PF_DENSE_S(q6_kd, DQ_Q6_K_D, false)
PF_DENSE_S(q4_kd, DQ_Q4_K_D, false)
PF_DENSE_S(iq4_xsd, DQ_IQ4_XS_D, false)
PF_DENSE_SK(q8_0d, DQ_Q8_0_D, false)
PF_DENSE_SK(q5_kd, DQ_Q5_K_D, false)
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

// ---- M6.7: the dense GEMMs on mainloop2 (bit-identical to the plain kernels; suffix 2). Types with a deferred loader use it (DQ_*_D).
#define PF_DENSE2(NAME, DQT, BFF)                                                                                                                  \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##2(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) { \
        gemm_dense<DQT, BFF, 128, 128, 2, 4, false, false, true>(A, lda, W, M, N, K, C, ldc);                                                      \
    }                                                                                                                                              \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##2_s(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) { \
        gemm_dense<DQT, BFF, 64, 128, 2, 4, false, false, true>(A, lda, W, M, N, K, C, ldc);                                                       \
    }
PF_DENSE2(q8_0, DQ_Q8_0_D, false)
PF_DENSE2(q5_k, DQ_Q5_K_E, false)
PF_DENSE2(q6_k, DQ_Q6_K_D, false)
PF_DENSE2(q4_k, DQ_Q4_K_E, false)
PF_DENSE2(iq4_xs, DQ_IQ4_XS_D, false)
PF_DENSE2(iq3_xxs, DQ_IQ3_XXS, false)
PF_DENSE2(iq3_s, DQ_IQ3_S, false)
PF_DENSE2(iq2_xxs, DQ_IQ2_XXS, false)
PF_DENSE2(iq2_xs, DQ_IQ2_XS, false)
PF_DENSE2(iq2_s, DQ_IQ2_S, false)
PF_DENSE2(bf16, DQ_BF16, true)
#define PF_DENSE2_SKX(NAME, DQT, BFF)                                                                                                              \
    extern "C" __global__ __launch_bounds__(256) void pf_gemm_##NAME##n_skx2(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc, int kslice, \
                                                                              unsigned long long pstride) {                                              \
        gemm_dense<DQT, BFF, 64, 128, 2, 4, true, true, true>(A, lda, W, M, N, K, C + (size_t)blockIdx.z * pstride, ldc, (int)blockIdx.z * kslice, kslice); \
    }
PF_DENSE2_SKX(q8_0, DQ_Q8_0_D, false)
PF_DENSE2_SKX(q5_k, DQ_Q5_K_E, false)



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

// M6.4: the same product with the operands stored k-major in LDS, so a thread reads its 4 A values and 4 W values with two 16-byte loads per k
// (pf_sgemm_f32: eight scalar loads per 16 FMAs). Thread (tx, ty) owns rows m0 + 4 ty + i and columns n0 + 4 tx + j. Every output is still one fmaf chain over
// k = 0 .. K - 1 in order, so the result is bit-identical to pf_sgemm_f32. K must be a multiple of 32, A and W rows 16-byte aligned. grid = (ceil(M / 64), ceil(N / 64)).
extern "C" __global__ __launch_bounds__(256) void pf_sgemm_f32v(const float* A, const float* W, int M, int N, int K, float* C, int ldc) {
    constexpr int P = 68;   // row pitch (floats): 16-byte aligned rows
    __shared__ __attribute__((aligned(16))) float As[32 * P];
    __shared__ __attribute__((aligned(16))) float Ws[32 * P];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float acc[4][4] = {};
    float4 ra[2], rw[2];   // the next K tile, loaded before the FMAs of the current one
    auto fetch = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int v = tid + 256 * r, row = v >> 3, kc = (v & 7) * 4;
            ra[r] = (m0 + row < M) ? *reinterpret_cast<const float4*>(A + (size_t)(m0 + row) * K + k0 + kc) : make_float4(0.f, 0.f, 0.f, 0.f);
            rw[r] = (n0 + row < N) ? *reinterpret_cast<const float4*>(W + (size_t)(n0 + row) * K + k0 + kc) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int v = tid + 256 * r, row = v >> 3, kc = (v & 7) * 4;
            const float4 a = ra[r], w = rw[r];
            As[(kc + 0) * P + row] = a.x; As[(kc + 1) * P + row] = a.y; As[(kc + 2) * P + row] = a.z; As[(kc + 3) * P + row] = a.w;
            Ws[(kc + 0) * P + row] = w.x; Ws[(kc + 1) * P + row] = w.y; Ws[(kc + 2) * P + row] = w.z; Ws[(kc + 3) * P + row] = w.w;
        }
        __syncthreads();
        if (k0 + 32 < K) fetch(k0 + 32);
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(As + k * P + ty * 4), b = *reinterpret_cast<const float4*>(Ws + k * P + tx * 4);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx * 4 + j;
            if (n < N) C[(size_t)m * ldc + n] = acc[i][j];
        }
    }
}

#ifndef PF_MOE_PD
#define PF_MOE_PD 2
#endif
#ifndef PF_MOE_MA
#define PF_MOE_MA false
#endif
template <class DQ> constexpr int MOE_PD = requires { typename DQ::Raw; } ? PF_MOE_PD : 1;   // M6.7: prefetch distance of the grouped expert kernels on mainloop2

// ---- grouped experts ------------------------------------------------------------------------------------------------------------------------------------
// Tile table (built by pf_sort): tile_e[t] expert, tile_r0[t] first sorted pair row, tile_cnt[t] rows (<= 128, M6.3: was 64). eptr: resolved expert pointers [256][3] (gate, up, down).
// WMMA sub-tiles of 16 rows beyond tile_cnt are skipped, so a tile costs its dequantisation plus ceil(cnt / 16) row groups of WMMA.
// gate/up: tile columns are 8 groups of 16 weight rows ordered g0 u0 g1 u1 ...; wave wn owns groups 2wn, 2wn+1 = gate and up of the same 16 hidden columns n0 + 16wn..,
// so h = silu(g) * u is formed in registers (no LDS staging of the C tile).
template <class DQ, bool V2 = false>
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
        if constexpr (V2) ap[i] = a16 + (size_t)pair_tok[r0 + min(row, cnt - 1)] * 2048;   // M6.7: clamped rows (outputs not stored)
        else ap[i] = row < cnt ? a16 + (size_t)pair_tok[r0 + row] * 2048 : nullptr;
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
    if constexpr (V2) mainloop2<DQ, false, BM, BN, WGM, WGN, false, MOE_PD<DQ>, PF_MOE_MA>(ap, bp, 2048, As, Bs, acc, cnt);
    else mainloop<DQ, false, BM, BN, WGM, WGN>(ap, bp, 2048, As, Bs, acc, cnt);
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
template <class DQ, bool V2 = false>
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
        if constexpr (V2) ap[i] = h16 + (size_t)(r0 + min(row, cnt - 1)) * 512;
        else ap[i] = row < cnt ? h16 + (size_t)(r0 + row) * 512 : nullptr;
    }
    const size_t rb = (size_t)(512 / DQ::BE) * DQ::BB;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(eptr[e * 3 + 2]) + (size_t)(n0 + (tid >> 1)) * rb;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (V2) mainloop2<DQ, false, BM, BN, WGM, WGN, false, MOE_PD<DQ>, PF_MOE_MA>(ap, bp, 512, As, Bs, acc, cnt);
    else mainloop<DQ, false, BM, BN, WGM, WGN>(ap, bp, 512, As, Bs, acc, cnt);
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

// ---- M6.4: hyper-connection up GEMM with the mix as its epilogue (replaces pf_gemm_<up> + pf_hc_mix: no F32 gate round trip through memory) ----------
// Tile: 128 tokens x 128 gate rows = 32 hidden columns i (cb * 32 ..) of each of the 4 streams; tile column c -> weight row (c >> 5) * 2048 + cb * 32 + (c & 31).
// The main loop is the one of pf_gemm_<type> (same k order, so the gate values are those of the up GEMM). Wave layout 4 x 2: waves wn = 0 hold streams 0, 1,
// waves wn = 1 streams 2, 3; the stream terms H * rs * gamma * sigmoid(gate) of streams 2, 3 go through LDS and are added in the order of pf_hc_mix
// (sum = 0, += s0, += s1, += s2, += s3; a = 0.25 sum). rs[t][s]: RMS scale of the stream rows (pf_hc_norm / pf_combine_norm). grid = (2048 / 32, ceil(T / 128)).
template <class DQ, bool V2 = false>
__device__ __forceinline__ void hc_upmix(const f16* lo16, const uint8_t* Wu, int T, const float* H, const float* gamma, const float* rs, float* a32, f16* a16, unsigned short* abf) {
    constexpr int BM = 128, BN = 128, WGM = 4, WGN = 2, K = 256, NI = 2048;
    using C = Cfg<BM, BN, WGM, WGN>;
    static_assert(C::TM == 2 && C::TN == 4, "wave tile 32 x 64");
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    f16* As = smem;
    f16* Bs = smem + BM * LDK;
    const int m0 = blockIdx.y * BM, cb = blockIdx.x;   // column blocks fastest: concurrent workgroups read whole H rows of the same tokens (M6.4: the other order cost 2.9 ms per call)
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int wm = w / WGN, wn = w % WGN;
    const f16* ap[C::AV];
#pragma unroll
    for (int i = 0; i < C::AV; ++i) {
        const int v = tid + i * 256, row = v >> 3;
        if constexpr (V2) ap[i] = lo16 + (size_t)min(m0 + row, T - 1) * K;
        else ap[i] = (m0 + row < T) ? lo16 + (size_t)(m0 + row) * K : nullptr;
    }
    const size_t rb = (size_t)(K / DQ::BE) * DQ::BB;
    const int c = tid >> 1;
    const uint8_t* bp = Wu + (size_t)((c >> 5) * NI + cb * 32 + (c & 31)) * rb;
    float8 acc[C::TM][C::TN];
#pragma unroll
    for (int i = 0; i < C::TM; ++i)
#pragma unroll
        for (int j = 0; j < C::TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (V2) mainloop2<DQ, false, BM, BN, WGM, WGN>(ap, bp, K, As, Bs, acc, T - m0);
    else mainloop<DQ, false, BM, BN, WGM, WGN>(ap, bp, K, As, Bs, acc, T - m0);
    // epilogue, per half of 64 tokens (the main loop ends with a barrier: smem is free): the gate tile goes to LDS (X[row][c], c = stream * 32 + column), then
    // every thread forms outputs (row, column) with coalesced reads of H: a = 0.25 * (((0 + s0) + s1) + s2) + s3, the order of pf_hc_mix.
    constexpr int XP = BN + 1;
    float* X = reinterpret_cast<float*>(smem);
    static_assert(64 * XP * 4 <= (BM + BN) * LDK * 2, "gate half tile fits the pipeline buffers");
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        if ((wm >> 1) == hh) {
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 4; ++tn)
#pragma unroll
                    for (int e = 0; e < 8; ++e) X[((wm & 1) * 32 + tm * 16 + 2 * e + (l >> 4)) * XP + wn * 64 + tn * 16 + (l & 15)] = acc[tm][tn][e];
        }
        __syncthreads();
        const int c = tid & 31, i = cb * 32 + c;
        float gm[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) gm[s] = gamma[s * NI + i];
#pragma unroll 2
        for (int r = tid >> 5; r < 64; r += 8) {
            const int t = m0 + hh * 64 + r;
            if (t < T) {
                const float* hp = H + (size_t)t * (4 * NI) + i;
                float sum = 0.f;
#pragma unroll
                for (int s = 0; s < 4; ++s) sum += hp[s * NI] * rs[t * 4 + s] * gm[s] * sigm(X[r * XP + s * 32 + c]);
                const float v = 0.25f * sum;
                const size_t o = (size_t)t * NI + i;
                a32[o] = v;
                if (a16) a16[o] = (f16)v;
                if (abf) abf[o] = f2bf_bits(v);
            }
        }
        __syncthreads();
    }
}
#define PF_HCUM(NAME, DQT)                                                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void pf_hc_upmix_##NAME(const f16* lo16, const uint8_t* Wu, int T, const float* H, const float* gamma, const float* rs, \
                                                                          float* a32, f16* a16, unsigned short* abf) {                                     \
        hc_upmix<DQT>(lo16, Wu, T, H, gamma, rs, a32, a16, abf);                                                                                         \
    }
PF_HCUM(q6_k, DQ_Q6_K)
PF_HCUM(q8_0, DQ_Q8_0)
PF_HCUM(q5_k, DQ_Q5_K)

PF_MOE(iq4_xsd, DQ_IQ4_XS_D)   // M6.4: deferred dequantisation (register table lookup for IQ4_XS), bit-identical
PF_MOE(q4_kd, DQ_Q4_K_D)
PF_MOE(q5_kd, DQ_Q5_K_D)
PF_HCUM(q6_kd, DQ_Q6_K_D)
PF_HCUM(q8_0d, DQ_Q8_0_D)
PF_HCUM(q5_kd, DQ_Q5_K_D)

// M6.7: grouped experts and hc upmix on mainloop2 (bit-identical; suffix 2)
#ifndef PF_OCC2
#define PF_OCC2 __attribute__((amdgpu_waves_per_eu(6)))   // M6.7: LDS allows 6 waves per SIMD (3 workgroups of 36 KB per WGP); at most 240 VGPRs keeps all 6
#endif
#define PF_MOE2(NAME, DQT)                                                                                                                             \
    extern "C" __global__ __launch_bounds__(256) PF_OCC2 void pf_moe_gu_##NAME##2(const f16* a16, const int* pair_tok, const int* tile_e, const int* tile_r0, \
                                                                          const int* tile_cnt, const int* ntiles, const unsigned long long* eptr,    \
                                                                          f16* h16) {                                                                \
        moe_gu<DQT, true>(a16, pair_tok, tile_e, tile_r0, tile_cnt, ntiles, eptr, h16);                                                              \
    }                                                                                                                                                \
    extern "C" __global__ __launch_bounds__(256) PF_OCC2 void pf_moe_dn_##NAME##2(const f16* h16, const int* tile_e, const int* tile_r0, const int* tile_cnt, \
                                                                          const int* ntiles, const unsigned long long* eptr, f16* ypair, int c0, int nc) { \
        moe_dn<DQT, true>(h16, tile_e, tile_r0, tile_cnt, ntiles, eptr, ypair, c0, nc);                                                              \
    }
PF_MOE2(iq4_xs, DQ_IQ4_XS_D)
PF_MOE2(q4_k, DQ_Q4_K_E)
PF_MOE2(q5_k, DQ_Q5_K_E)
PF_MOE2(iq3_xxs, DQ_IQ3_XXS)
PF_MOE2(iq3_s, DQ_IQ3_S)
PF_MOE2(iq2_xxs, DQ_IQ2_XXS)
PF_MOE2(iq2_xs, DQ_IQ2_XS)
PF_MOE2(iq2_s, DQ_IQ2_S)
#define PF_HCUM2(NAME, DQT)                                                                                                                            \
    extern "C" __global__ __launch_bounds__(256) void pf_hc_upmix_##NAME##2(const f16* lo16, const uint8_t* Wu, int T, const float* H, const float* gamma, const float* rs, \
                                                                             float* a32, f16* a16, unsigned short* abf) {                                  \
        hc_upmix<DQT, true>(lo16, Wu, T, H, gamma, rs, a32, a16, abf);                                                                                 \
    }
PF_HCUM2(q6_k, DQ_Q6_K_D)
PF_HCUM2(q8_0, DQ_Q8_0_D)
PF_HCUM2(q5_k, DQ_Q5_K_E)

} // namespace pf
