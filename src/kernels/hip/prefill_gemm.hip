// Matrix products of the batched prefill (docs/spec/prefill_design.md): C[m][n] = sum_k A[m][k] W[n][k] with F16 (or BF16) WMMA, 16 x 16 x 16, F32 accumulation. The quantised weight rows are
// dequantised to F16 on the way into LDS, 64 elements of k at a time.
//   pf_gemm_<type>[_s]      dense, tiles of 128 (64) tokens x 128 columns
//   pf_gemm_router          the same for the routers: BF16 weights, F16 rows
//   pf_hc_in_<type>, pf_hc_first_<type>   between two blocks: the sum, the norm and the down projection of the hyper-connection; the same without a sum
//   pf_hc_upmix_<type>      up projection of the hyper-connection and the mix of the four streams
//   pf_shared_gu_<type>     the shared expert: gate, up and SwiGLU
//   pf_moe_gu_<type>, pf_moe_dn_<type>   the routed experts: gate, up and SwiGLU; down
//
// WMMA fragments: lane l holds row (l & 15) of A / column (l & 15) of B, 16 consecutive k; accumulator element i of lane l is C[2 i + (l >> 4)][l & 15].
// Every result is one chain of WMMAs in the order of k, so it does not depend on the shape of the tiles.
#include "prefill_common.h"
#include "prefill_params.h"

namespace pf {

using maavo_pf::kStream;
using maavo_pf::kToken;
using maavo_pf::row16;
using maavo_pf::row32;

constexpr int BK = 64, LDK = 72;   // k per step; LDS row pitch in halves (144 B, so that the rows stay 16-byte aligned)

// A tile of BM x BN results. Its 8 waves are WGM rows x WGN columns of waves, each with TM x TN accumulators of 16 x 16.
template <int BM_, int BN_, int WGM_, int WGN_>
struct Tile {
    static constexpr int BM = BM_, BN = BN_, WGM = WGM_, WGN = WGN_;
    static_assert(WGM * WGN == 8);
    static constexpr int TM = BM / WGM / 16, TN = BN / WGN / 16;
    static constexpr int AV = BM * 8 / 256;   // 16-byte vectors of the A tile per thread and step
    static constexpr int kLds = (BM + BN) * LDK;
    using Acc = float8[TM][TN];
};
using Tile128 = Tile<128, 128, 2, 4>;
using Tile64 = Tile<64, 128, 2, 4>;
using TileMix = Tile<128, 128, 4, 2>;

// The waves per SIMD that LDS admits, 3 or 4 workgroups per WGP. The registers must admit them too: at most 240 or 192 VGPRs.
#define PF_WAVES_128 __attribute__((amdgpu_waves_per_eu(6)))
#define PF_WAVES_64 __attribute__((amdgpu_waves_per_eu(8)))

struct DQ_BF16 {   // BF16 weights as they are
    static constexpr int BE = 1, BB = 2;
    struct Raw { u32x4 v[4]; };
    __device__ static void load(const uint8_t* rowp, int sb, Raw& r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = reinterpret_cast<const u32x4*>(rowp + (size_t)sb * 64)[i];
    }
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = r.v[i >> 2][i & 3];
    }
};

struct DQ_BF16_F16 : DQ_BF16 {   // BF16 weights as F16. Those below 2^-14 lose bits
    __device__ static void conv(const Raw& r, int, uint32_t* o) {
#pragma unroll
        for (int i = 0; i < 16; ++i) { const uint32_t v = r.v[i >> 2][i & 3]; o[i] = pack2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
    }
};

template <bool BF>
__device__ __forceinline__ float8 wmma(half16 a, half16 b, float8 c) {
    if constexpr (BF) return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(short16, a), __builtin_bit_cast(short16, b), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ void fence() { asm volatile("" ::: "memory"); }   // keeps the compiler from loading operands long before their use, which costs registers
template <int N, class V> __device__ __forceinline__ void fence(V* v) {   // the same for values: v[0 .. N) are ready here, and what is made of them comes later
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+v"(v[i]) :: "memory");
}
// Workgroup barrier for LDS only. In WGP mode the fence of __syncthreads() also waits for every outstanding global load, i.e. for the operands of the next step. The compiler waits for those itself
// where they are used; the memory clobber keeps LDS accesses on their side of the barrier.
__device__ __forceinline__ void bar_lds() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// The WMMAs of one step for the first NTM row groups of the wave. Aw, Bw: the fragment rows of this lane.
template <bool BF, int TM, int TN, int NTM>
__device__ __forceinline__ void kstep(const f16* Aw, const f16* Bw, float8 (&acc)[TM][TN]) {
#pragma unroll
    for (int ks = 0; ks < BK / 16; ++ks) {
        half16 a[NTM], b[TN];
#pragma unroll
        for (int tm = 0; tm < NTM; ++tm) a[tm] = ld_frag(Aw + tm * 16 * LDK + ks * 16);
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) b[tn] = ld_frag(Bw + tn * 16 * LDK + ks * 16);
#pragma unroll
        for (int tm = 0; tm < NTM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = wmma<BF>(a[tm], b[tn], acc[tm][tn]);
    }
}
template <bool BF, int TM, int TN>
__device__ __forceinline__ void kstep_rows(int ntm, const f16* Aw, const f16* Bw, float8 (&acc)[TM][TN]) {
    static_assert(TM <= 4);
    if (ntm >= TM) kstep<BF, TM, TN, TM>(Aw, Bw, acc);
    else if (ntm == 3) { if constexpr (TM > 3) kstep<BF, TM, TN, 3>(Aw, Bw, acc); }
    else if (ntm == 2) { if constexpr (TM > 2) kstep<BF, TM, TN, 2>(Aw, Bw, acc); }
    else if (ntm == 1) { if constexpr (TM > 1) kstep<BF, TM, TN, 1>(Aw, Bw, acc); }
}

// The product of one tile. ap[i]: row of A that the i-th 16-byte vector of this thread belongs to; bp: weight row of this thread (tid >> 1). Rows of A beyond mrows and weight rows beyond ncols must be
// valid memory; their results are garbage that nobody stores.
// A step: the operands of step k go to LDS, a barrier, the loads for the steps to come, the WMMAs, a barrier. The global loads and the WMMAs of a wave overlap, because the raw bytes of a weight row stay
// in registers until their step (DQ::load, DQ::conv). AHEAD: steps the weights are loaded in advance; 2 for the experts, whose weights come from DRAM. The rows of A come from the caches: one step.
template <class DQ, bool BF, class T, int AHEAD = 1>
__device__ __forceinline__ void multiply(const f16* const (&ap)[T::AV], const uint8_t* bp, int K, f16* As, f16* Bs, typename T::Acc& acc, int mrows) {
    constexpr int TM = T::TM, TN = T::TN;
    const int tid = threadIdx.x, l = tid & 31, half = tid & 1;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5), wm = w / T::WGN, wn = w % T::WGN;
    const int ntm = min(TM, max(0, (mrows - wm * (T::BM / T::WGM) + 15) >> 4));   // the same in the whole wave
    const f16* Aw = As + (wm * (T::BM / T::WGM) + (l & 15)) * LDK;
    const f16* Bw = Bs + (wn * (T::BN / T::WGN) + (l & 15)) * LDK;
    u32x4 ax[T::AV];
    typename DQ::Raw raw[AHEAD];
    auto load_a = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < T::AV; ++i) ax[i] = *reinterpret_cast<const u32x4*>(ap[i] + k0 + (tid & 7) * 8);
    };
    auto load_b = [&]<int S>(int k0) __attribute__((always_inline)) { DQ::load(bp, (k0 >> 5) + half, raw[S]); };
    auto step = [&]<int S>(int k0) __attribute__((always_inline)) {
        uint32_t o[16];
        DQ::conv(raw[S], (k0 >> 5) + half, o);
#pragma unroll
        for (int i = 0; i < T::AV; ++i) *reinterpret_cast<u32x4*>(As + ((tid >> 3) + i * 32) * LDK + (tid & 7) * 8) = ax[i];
#pragma unroll
        for (int i = 0; i < 4; ++i) reinterpret_cast<u32x4*>(Bs + (tid >> 1) * LDK + half * 32)[i] = u32x4{o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]};
        bar_lds();
        if (k0 + BK < K) load_a(k0 + BK);
        if (k0 + AHEAD * BK < K) load_b.template operator()<S>(k0 + AHEAD * BK);
        kstep_rows<BF, TM, TN>(ntm, Aw, Bw, acc);
        bar_lds();
    };
    load_a(0);
    load_b.template operator()<0>(0);
    if constexpr (AHEAD == 1) {
        for (int k0 = 0; k0 < K; k0 += BK) step.template operator()<0>(k0);
    } else {
        load_b.template operator()<1>(BK);
        for (int k0 = 0; k0 < K; k0 += 2 * BK) {   // K: a multiple of 2 BK
            step.template operator()<0>(k0);
            step.template operator()<1>(k0 + BK);
        }
    }
}

// ---- dense -----------------------------------------------------------------------------------------------------------------------------------------------
// A [M][lda], C [M][ldc] F32, W: rows of K / BE blocks
template <class DQ, bool BF, class T>
__device__ __forceinline__ void dense(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* Cg, int ldc) {
    __shared__ __attribute__((aligned(16))) f16 smem[T::kLds];
    const int m0 = blockIdx.y * T::BM, n0 = blockIdx.x * T::BN;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wm = w / T::WGN, wn = w % T::WGN;
    const f16* ap[T::AV];
#pragma unroll
    for (int i = 0; i < T::AV; ++i) ap[i] = A + (size_t)min(m0 + (tid >> 3) + i * 32, M - 1) * lda;
    const uint8_t* bp = W + (size_t)min(n0 + (tid >> 1), N - 1) * ((size_t)(K / DQ::BE) * DQ::BB);
    typename T::Acc acc{};
    multiply<DQ, BF, T>(ap, bp, K, smem, smem + T::BM * LDK, acc, M - m0);
#pragma unroll
    for (int tm = 0; tm < T::TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < T::TN; ++tn) {
            const int n = n0 + wn * (T::BN / T::WGN) + tn * 16 + (l & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + wm * (T::BM / T::WGM) + tm * 16 + 2 * i + (l >> 4);
                if (m < M && n < N) Cg[(size_t)m * ldc + n] = acc[tm][tn][i];
            }
        }
}

// grid = (ceil(N / 128), ceil(M / 128 or 64)): the blocks of a time read the same rows of A. The small tiles are for products that would fill too few blocks with the large ones.
#define PF_DENSE(NAME, DQ, BF)                                                                                                                                                                   \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_gemm_##NAME(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) {                             \
        dense<DQ, BF, Tile128>(A, lda, W, M, N, K, C, ldc);                                                                                                                                      \
    }                                                                                                                                                                                            \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_64 void pf_gemm_##NAME##_s(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) {                          \
        dense<DQ, BF, Tile64>(A, lda, W, M, N, K, C, ldc);                                                                                                                                       \
    }
PF_DENSE(q8_0, DQ_Q8_0, false)
PF_DENSE(q6_k, DQ_Q6_K, false)
PF_DENSE(q5_k, DQ_Q5_K, false)
PF_DENSE(q4_k, DQ_Q4_K, false)
PF_DENSE(iq4_xs, DQ_IQ4_XS, false)
PF_DENSE(iq3_xxs, DQ_IQ3_XXS, false)
PF_DENSE(iq3_s, DQ_IQ3_S, false)
PF_DENSE(iq2_xxs, DQ_IQ2_XXS, false)
PF_DENSE(iq2_xs, DQ_IQ2_XS, false)
PF_DENSE(iq2_s, DQ_IQ2_S, false)
PF_DENSE(bf16, DQ_BF16, true)   // A and W are BF16
extern "C" __global__ __launch_bounds__(256) PF_WAVES_64 void pf_gemm_router(const f16* A, int lda, const uint8_t* W, int M, int N, int K, float* C, int ldc) {   // a BF16 matrix for F16 rows
    dense<DQ_BF16_F16, false, Tile64>(A, lda, W, M, N, K, C, ldc);
}

// ---- hyper-connections (spec 3.4) ------------------------------------------------------------------------------------------------------------------------------
// The residual H [T][4 streams][2048] is F32. It is by far the largest thing that a layer reads and writes, so what happens to it between two blocks is one pass over it: hc_in adds the output of the block
// before, norms the rows and multiplies them with the down projection. pf_hc_lo adds the products of the four streams up, and hc_upmix mixes the input of the next block.

// An address that is the same in the whole wave plus an offset of the lane: one vector register for all the addresses that share the offset. The compiler finds this form only if the offset is a 32-bit
// value of the same basic block, hence here()
typedef uint8_t __attribute__((address_space(1))) GlobalByte;
template <class V, class T>
__device__ __forceinline__ V* at(T* base, uint32_t bytes) {
    asm("" : "+s"(base));
    return (V*)((GlobalByte*)(uint8_t*)base + bytes);
}
__device__ __forceinline__ void here(uint32_t& offset) { asm("" : "+v"(offset)); }
template <class... O> __device__ __forceinline__ void here(uint32_t& first, O&... rest) { here(first); here(rest...); }
__device__ __forceinline__ uint32_t of_lane_xor16(uint32_t v) {
    uint32_t any;   // what lanes without a source would get
    return __builtin_amdgcn_permlanex16(any, v, 0x76543210u, 0xfedcba98u, false, false);
}
template <int M> __device__ __forceinline__ float of_lane_xor(float v) { return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xf, 0xf, false)); }   // M < 16

// For one stream s of 64 tokens: H[t] += y[t] 2 sigmoid(inj[t][s]) (ADD), rs[t][s] = the scale 1 / rms of H[t], and z[s][t][n] = sum_k H[t][k] rs[t][s] gamma[k] W[n][s * 2048 + k] for the N = 256 columns
// of the up projection and 4 for the gates of the block's output, if the matrix has them.
// The scale is known at the end of the row only. Until then the row goes with the one that rs holds at the start, of the residual before the sum, which keeps the values in the range of F16; then the products
// are multiplied by the quotient of the two.
// A wave has all 64 tokens x 32 columns and gets its weights without LDS: lane l unpacks 32 elements of row l & 15, and the two halves of the wave swap. The weights of the gates are unpacked once, at the
// start, and the waves share the products with them: wave w takes 16 tokens and one half of the k of every step.
// Tokens beyond T: the tile is computed as a whole, so all of the arrays need room for a multiple of 64 tokens. grid = (4, ceil(T / 64)).
template <class DQ, bool ADD>
__device__ __forceinline__ void hc_in(float* H, const float* y, const float* inj, const float* gamma, const uint8_t* W, int N, float* z, int ldz, unsigned long long pitch, float* rs, float eps) {
#pragma clang fp contract(off)
    constexpr int K = 2048, R = 64;
    __shared__ __attribute__((aligned(16))) f16 X[2][R * LDK], G[4 * K];   // the rows for two steps; the weights of the gates
    const int s = blockIdx.x, m0 = blockIdx.y * R, tid = threadIdx.x, lane = tid & 15, half = (tid >> 4) & 1;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const size_t row = (size_t)(4 * K / DQ::BE) * DQ::BB;
    const uint8_t* const Ws = W + (size_t)(s * K / DQ::BE) * DQ::BB;
    const bool gates = N > 256;
    if (gates) {
        typename DQ::Raw r;
        uint32_t o[16];
        DQ::load(Ws + (size_t)(256 + (tid >> 6)) * row, tid & 63, r);
        DQ::conv(r, tid & 63, o);
#pragma unroll
        for (int i = 0; i < 4; ++i) reinterpret_cast<u32x4*>(G + (tid >> 6) * K + (tid & 63) * 32)[i] = u32x4{o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]};
    }
    // of the rows, the thread has 4 columns in each of r0 + 16 i
    const int r0 = tid >> 4, c = lane * 4;
    float* const Hs = H + (size_t)m0 * kToken + s * kStream;
    const float *const ys = y + (size_t)m0 * row32(K), *const gs = gamma + s * K;
    uint32_t ho = (r0 * kToken + c) * 4, yo = (r0 * row32(K) + c) * 4, go = c * 4;
    float pre[4], add[4], ss[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + r0 + 16 * i;
        pre[i] = rs[t * 4 + s];
        add[i] = ADD ? 2.0f * sigm(inj[t * 4 + s]) : 0.f;
        ss[i] = 0.f;
    }
    const uint8_t* const w0 = Ws + (size_t)(w * 32) * row;
    uint32_t wo = lane * (uint32_t)row + (DQ::BE == 32 ? half * DQ::BB : 0);
    f32x4 hx[4], yx[4], gx;
    typename DQ::Raw raw[2];
    auto load = [&](int k0) __attribute__((always_inline)) {
        here(ho, yo, go, wo);
#pragma unroll
        for (int i = 0; i < 4; ++i) hx[i] = *at<const f32x4>(Hs + i * 16 * kToken + k0, ho);
        if constexpr (ADD)
#pragma unroll
            for (int i = 0; i < 4; ++i) yx[i] = *at<const f32x4>(ys + i * 16 * row32(K) + k0, yo);
        gx = *at<const f32x4>(gs + k0, go);
#pragma unroll
        for (int j = 0; j < 2; ++j) DQ::load(at<const uint8_t>(w0 + 16 * j * row + (size_t)(k0 / DQ::BE) * DQ::BB, wo), DQ::BE == 32 ? 0 : (k0 % DQ::BE >> 5) + half, raw[j]);
    };
    float8 acc[4][2]{}, ag{};
    auto step = [&]<int B>(int k0) __attribute__((always_inline)) {
        f16* const Xb = X[B];
        here(ho);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f32x4 h = hx[i];
            if constexpr (ADD) {
#pragma unroll
                for (int e = 0; e < 4; ++e) h[e] = __builtin_fmaf(yx[i][e], add[i], h[e]);
                *at<f32x4>(Hs + i * 16 * kToken + k0, ho) = h;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) ss[i] = __builtin_fmaf(h[e], h[e], ss[i]);
            fence<1>(ss + i);
            const f32x4 x = h * pre[i] * gx;
            *reinterpret_cast<uint2*>(Xb + (r0 + 16 * i) * LDK + c) = make_uint2(pack2(x.x, x.y), pack2(x.z, x.w));
        }
        uint32_t o[2][16];
#pragma unroll
        for (int j = 0; j < 2; ++j) { DQ::conv(raw[j], (k0 >> 5) + half, o[j]); fence<16>(o[j]); }
        if (k0 + BK < K) load(k0 + BK);
        bar_lds();   // the other part of X is free: every wave is through with the step before
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t b[2][2][8];   // k0 + 16 p .. from the lanes below 16, k0 + 32 + 16 p .. from the others
#pragma unroll
            for (int j = 0; j < 2; ++j) fence<8>(o[j] + 8 * p);
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t own = o[j][8 * p + e], other = of_lane_xor16(own);
                    b[0][j][e] = half ? other : own;
                    b[1][j][e] = half ? own : other;
                }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                fence();
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const half16 a = ld_frag(Xb + (tm * 16 + lane) * LDK + q * 32 + p * 16);
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[tm][j] = wmma<false>(a, __builtin_bit_cast(half16, b[q][j]), acc[tm][j]);
                }
            }
        }
        if (gates)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = (w & 1) * 32 + q * 16;
                ag = wmma<false>(ld_frag(Xb + ((w >> 1) * 16 + lane) * LDK + k), ld_frag(G + (lane & 3) * K + k0 + k), ag);
            }
    };
    load(0);
    for (int k0 = 0; k0 < K; k0 += 2 * BK) {
        step.template operator()<0>(k0);
        step.template operator()<1>(k0 + BK);
    }

    __syncthreads();
    float *const quot = reinterpret_cast<float*>(X), *const part = quot + R;   // [R]; [2][R][4]
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = ss[i];
        a += of_lane_xor<1>(a);
        a += of_lane_xor<2>(a);
        a += of_lane_xor<4>(a);
        a += of_lane_xor<8>(a);
        if (lane == 0) {
            const float scale = 1.0f / sqrtf(a / (float)K + eps);
            rs[(m0 + r0 + 16 * i) * 4 + s] = scale;
            quot[r0 + 16 * i] = scale / pre[i];
        }
    }
    if (gates && lane < 4)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[(((w & 1) * R) + (w >> 1) * 16 + 2 * e + half) * 4 + lane] = ag[e];
    __syncthreads();
    float* const zs = z + s * pitch + (size_t)m0 * ldz;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = tm * 16 + 2 * e + half;
            const float f = quot[r];
#pragma unroll
            for (int j = 0; j < 2; ++j) zs[r * ldz + w * 32 + j * 16 + lane] = acc[tm][j][e] * f;
        }
    if (gates) zs[(tid >> 2) * ldz + 256 + (tid & 3)] = (part[tid] + part[R * 4 + tid]) * quot[tid >> 2];
}
#define PF_HC_IN(NAME, DQ)                                                                                                                                                                       \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_hc_in_##NAME(float* H, const float* y, const float* inj, const float* gamma, const uint8_t* W, int N, float* z, int ldz,   \
                                                                                  unsigned long long pitch, float* rs, float eps) {                                                              \
        hc_in<DQ, true>(H, y, inj, gamma, W, N, z, ldz, pitch, rs, eps);                                                                                                                         \
    }                                                                                                                                                                                            \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_hc_first_##NAME(float* H, const float* gamma, const uint8_t* W, int N, float* z, int ldz, unsigned long long pitch,       \
                                                                                     float* rs, float eps) {                                                                                     \
        hc_in<DQ, false>(H, nullptr, nullptr, gamma, W, N, z, ldz, pitch, rs, eps);                                                                                                              \
    }
PF_HC_IN(q8_0, DQ_Q8_0)
PF_HC_IN(q6_k, DQ_Q6_K)
PF_HC_IN(q5_k, DQ_Q5_K)
PF_HC_IN(q4_k, DQ_Q4_K)

// The up projection (lo16 [T][256] -> gates of the 4 streams x 2048 columns) with the mix behind it: a = 0.25 sum_s H[s] rs[s] gamma[s] sigmoid(gate[s]), summed from stream 0 on; as F16 and, unless abf is
// null, as BF16. A tile is 128 tokens x 32 columns of every stream: tile column c is weight row (c >> 5) * 2048 + blockIdx.x * 32 + (c & 31). grid = (2048 / 32, ceil(T / 128)): column blocks fastest, so
// that the blocks of a time read whole rows of H.
template <class DQ>
__device__ __forceinline__ void hc_upmix(const f16* lo16, const uint8_t* Wu, int T, const float* H, const float* gamma, const float* rs, f16* a16, unsigned short* abf) {
#pragma clang fp contract(off)
    using TT = TileMix;
    constexpr int K = 256, NI = 2048, XP = TT::BN + 4;   // XP: pitch of the gates in LDS
    __shared__ __attribute__((aligned(16))) f16 smem[TT::kLds];
    float* const X = reinterpret_cast<float*>(smem);
    static_assert(64 * XP * 4 <= TT::kLds * 2);
    const int m0 = blockIdx.y * TT::BM, i0 = blockIdx.x * 32;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wm = w / TT::WGN, wn = w % TT::WGN;
    const f16* ap[TT::AV];
#pragma unroll
    for (int i = 0; i < TT::AV; ++i) ap[i] = lo16 + (size_t)min(m0 + (tid >> 3) + i * 32, T - 1) * K;
    const int c = tid >> 1;
    const uint8_t* bp = Wu + (size_t)((c >> 5) * NI + i0 + (c & 31)) * ((size_t)(K / DQ::BE) * DQ::BB);
    // The mix goes by halves of 64 tokens. A thread has 4 columns of two tokens
    const int i = i0 + (tid & 7) * 4;
    f32x4 hx[2][4];
    auto load = [&](int hh) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int s = 0; s < 4; ++s) hx[j][s] = *reinterpret_cast<const f32x4*>(H + (size_t)min(m0 + hh * 64 + (tid >> 3) + j * 32, T - 1) * kToken + s * kStream + i);
    };
    load(0);
    TT::Acc acc{};
    multiply<DQ, false, TT>(ap, bp, K, smem, smem + TT::BM * LDK, acc, T - m0);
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
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = (tid >> 3) + j * 32, t = m0 + hh * 64 + r;
            f32x4 a = {0.f, 0.f, 0.f, 0.f};
            const f32x4 scale = *reinterpret_cast<const f32x4*>(rs + (size_t)min(t, T - 1) * 4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const f32x4 x = hx[j][s] * scale[s] * *reinterpret_cast<const f32x4*>(gamma + s * NI + i), g = *reinterpret_cast<const f32x4*>(X + r * XP + s * 32 + (tid & 7) * 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) a[e] = __builtin_fmaf(x[e], sigm(g[e]), a[e]);
            }
            a *= 0.25f;
            if (t < T) {
                const size_t o = (size_t)t * row16(NI) + i;
                *reinterpret_cast<uint2*>(a16 + o) = make_uint2(pack2(a.x, a.y), pack2(a.z, a.w));
                if (abf) *reinterpret_cast<uint2*>(abf + o) = make_uint2(f2bf_bits(a.x) | (uint32_t)f2bf_bits(a.y) << 16, f2bf_bits(a.z) | (uint32_t)f2bf_bits(a.w) << 16);
            }
        }
        if (hh == 0) load(1);
        __syncthreads();
    }
}
#define PF_HC_UPMIX(NAME, DQ)                                                                                                                                                                    \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_hc_upmix_##NAME(const f16* lo16, const uint8_t* Wu, int T, const float* H, const float* gamma, const float* rs, f16* a16,  \
                                                                                     unsigned short* abf) {                                                                                      \
        hc_upmix<DQ>(lo16, Wu, T, H, gamma, rs, a16, abf);                                                                                                                                       \
    }
PF_HC_UPMIX(q8_0, DQ_Q8_0)
PF_HC_UPMIX(q6_k, DQ_Q6_K)
PF_HC_UPMIX(q5_k, DQ_Q5_K)
PF_HC_UPMIX(q4_k, DQ_Q4_K)

// ---- the experts -------------------------------------------------------------------------------------------------------------------------------------------
// Gate and up of the hidden columns n0 .. n0 + 63 for cnt rows: h16[r0 + r] = f16(silu(g) u), row r0 + r of the input belongs to token tok(r0 + r). The weight rows are ordered g0 u0 g1 u1 .. in groups of
// 16, so that a wave has gate and up of the same columns.
template <class DQ, int AHEAD, class Tok>
__device__ __forceinline__ void gate_up(const f16* a16, const Tok& tok, const uint8_t* gate, const uint8_t* up, int r0, int cnt, int n0, f16* h16) {
    using T = Tile128;
    __shared__ __attribute__((aligned(16))) f16 smem[T::kLds];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wm = w / T::WGN, wn = w % T::WGN;
    const f16* ap[T::AV];
#pragma unroll
    for (int i = 0; i < T::AV; ++i) ap[i] = a16 + (size_t)tok(r0 + min((tid >> 3) + i * 32, cnt - 1)) * row16(2048);
    const int brow = tid >> 1, grp = brow >> 4;
    const uint8_t* bp = (grp & 1 ? up : gate) + (size_t)(n0 + (grp >> 1) * 16 + (brow & 15)) * ((size_t)(2048 / DQ::BE) * DQ::BB);
    T::Acc acc{};
    multiply<DQ, false, T, AHEAD>(ap, bp, 2048, smem, smem + T::BM * LDK, acc, cnt);
    const int n = n0 + wn * 16 + (l & 15);
#pragma unroll
    for (int tm = 0; tm < T::TM; ++tm)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm * (T::BM / T::WGM) + tm * 16 + 2 * i + (l >> 4);
            if (r < cnt) h16[(size_t)(r0 + r) * row16(512) + n] = (f16)(silu_f(acc[tm][0][i]) * acc[tm][1][i]);
        }
}

// The shared expert, for every token. grid = (ceil(T / 128), 512 / 64)
#define PF_SHARED(NAME, DQ)                                                                                                                                                                      \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_shared_gu_##NAME(const f16* a16, const uint8_t* gate, const uint8_t* up, int T, f16* h16) {                                  \
        gate_up<DQ, 1>(a16, [](int r) { return r; }, gate, up, blockIdx.x * 128, min(128, T - (int)blockIdx.x * 128), blockIdx.y * 64, h16);                                                       \
    }
PF_SHARED(q8_0, DQ_Q8_0)
PF_SHARED(q6_k, DQ_Q6_K)
PF_SHARED(q5_k, DQ_Q5_K)
PF_SHARED(q4_k, DQ_Q4_K)

// The routed experts: the tiles of a range (pf_moe_plan). where [256][3]: the addresses of the gate, up and down matrix of every expert. grid.x: at least the number of tiles; grid.y = 512 / 64 or, for down,
// nc / 128.
template <class DQ> constexpr int kAhead = DQ::kDeferred ? 2 : 1;

template <class DQ>
__device__ __forceinline__ void moe_gu(const f16* a16, const int* pair_tok, const maavo_pf::Tile* tiles, const maavo_pf::TileRange* range, const unsigned long long* where, f16* h16) {
    const int i = range->first + blockIdx.x;
    if (i >= range->end) return;
    const maavo_pf::Tile t = tiles[i];
    const unsigned long long* m = where + t.expert * 3;
    gate_up<DQ, kAhead<DQ>>(a16, [=](int r) { return pair_tok[r]; }, reinterpret_cast<const uint8_t*>(m[0]), reinterpret_cast<const uint8_t*>(m[1]), t.first, t.rows, blockIdx.y * 64, h16);
}

// Down for the nc columns from c0 on: ypair[pair][n - c0] = f16(y / 8). The factor keeps the outputs of an expert inside the range of F16.
template <class DQ>
__device__ __forceinline__ void moe_dn(const f16* h16, const maavo_pf::Tile* tiles, const maavo_pf::TileRange* range, const unsigned long long* where, f16* ypair, int c0, int nc) {
    using T = Tile128;
    __shared__ __attribute__((aligned(16))) f16 smem[T::kLds];
    const int at = range->first + blockIdx.x;
    if (at >= range->end) return;
    const maavo_pf::Tile t = tiles[at];
    const int r0 = t.first, cnt = t.rows, n0 = blockIdx.y * 128;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wm = w / T::WGN, wn = w % T::WGN;
    const f16* ap[T::AV];
#pragma unroll
    for (int i = 0; i < T::AV; ++i) ap[i] = h16 + (size_t)(r0 + min((tid >> 3) + i * 32, cnt - 1)) * row16(512);
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(where[t.expert * 3 + 2]) + (size_t)(c0 + n0 + (tid >> 1)) * ((size_t)(512 / DQ::BE) * DQ::BB);
    T::Acc acc{};
    multiply<DQ, false, T, kAhead<DQ>>(ap, bp, 512, smem, smem + T::BM * LDK, acc, cnt);
    // 32 rows x 32 columns of a wave at a time through its own part of LDS, so that a thread stores 8 results of one row
    constexpr int P = 36;
    float* tl = reinterpret_cast<float*>(smem) + w * (32 * P);
    f16* out = ypair + (size_t)r0 * row16(nc);
#pragma unroll
    for (int th = 0; th < T::TM / 2; ++th) {
        __syncthreads();
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < T::TN; ++tn)
#pragma unroll
                for (int i = 0; i < 8; ++i) tl[(tm * 16 + 2 * i + (l >> 4)) * P + tn * 16 + (l & 15)] = acc[th * 2 + tm][tn][i];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = (l >> 2) + 8 * k, c = (l & 3) * 8, m = wm * (T::BM / T::WGM) + th * 32 + r;
            const float4 a = *reinterpret_cast<const float4*>(tl + r * P + c), b = *reinterpret_cast<const float4*>(tl + r * P + c + 4);
            if (m < cnt)
                *reinterpret_cast<u32x4*>(out + (size_t)m * row16(nc) + n0 + wn * (T::BN / T::WGN) + c) = u32x4{pack2(a.x * 0.125f, a.y * 0.125f), pack2(a.z * 0.125f, a.w * 0.125f),
                                                                                                           pack2(b.x * 0.125f, b.y * 0.125f), pack2(b.z * 0.125f, b.w * 0.125f)};
        }
    }
}

#define PF_MOE(NAME, DQ)                                                                                                                                                                         \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_moe_gu_##NAME(const f16* a16, const int* pair_tok, const maavo_pf::Tile* tiles, const maavo_pf::TileRange* range,           \
                                                                                    const unsigned long long* where, f16* h16) {                                                                 \
        moe_gu<DQ>(a16, pair_tok, tiles, range, where, h16);                                                                                                                                     \
    }                                                                                                                                                                                            \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_moe_dn_##NAME(const f16* h16, const maavo_pf::Tile* tiles, const maavo_pf::TileRange* range,                                \
                                                                                    const unsigned long long* where, f16* ypair, int c0, int nc) {                                               \
        moe_dn<DQ>(h16, tiles, range, where, ypair, c0, nc);                                                                                                                                     \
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
