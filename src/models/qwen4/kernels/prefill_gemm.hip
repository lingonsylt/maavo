// Matrix products of the batched prefill (docs/spec/prefill_design.md): C[m][n] = sum_k A[m][k] W[n][k] with F16 (or BF16) WMMA, 16 x 16 x 16, F32 accumulation. The quantised weight rows are
// dequantised to F16 on the way into LDS, 64 elements of k at a time.
//   pf_gemm_<type>[_s]      dense, tiles of 128 (64) tokens x 128 columns
//   pf_gemm_router          the same for the routers: BF16 weights, F16 rows
//   pf_hc_<type>_<type>     all that happens between two blocks: the output of the one is added to the residual, the hyper-connection makes the input of the next
//   pf_shared_gu_<type>     the shared expert: gate, up and SwiGLU
//   pf_moe_gu_<type>, pf_moe_dn_<type>   the routed experts: gate, up and SwiGLU; down
//
// WMMA fragments: lane l holds row (l & 15) of A / column (l & 15) of B, 16 consecutive k; accumulator element i of lane l is C[2 i + (l >> 4)][l & 15].
// Every result is one chain of WMMAs in the order of k, so it does not depend on the shape of the tiles.
#include "kernels/hip/prefill_common.h"
#include "prefill_params.h"

namespace pf {

using maavo_pf::kStream;
using maavo_pf::kToken;
using maavo_pf::kZ;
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
// A [M][lda], C [M][ldc] F32 or, with `halves`, F16, W: rows of K / BE blocks
template <class DQ, bool BF, class T>
__device__ __forceinline__ void dense(const f16* A, int lda, const uint8_t* W, int M, int N, int K, void* C, int ldc, int halves) {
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
                if (m >= M || n >= N) continue;
                if (halves) static_cast<f16*>(C)[(size_t)m * ldc + n] = (f16)acc[tm][tn][i];
                else static_cast<float*>(C)[(size_t)m * ldc + n] = acc[tm][tn][i];
            }
        }
}

// grid = (ceil(N / 128), ceil(M / 128 or 64)): the blocks of a time read the same rows of A. The small tiles are for products that would fill too few blocks with the large ones.
#define PF_DENSE(NAME, DQ, BF)                                                                                                                                                                   \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_gemm_##NAME(const f16* A, int lda, const uint8_t* W, int M, int N, int K, void* C, int ldc, int halves) {                             \
        dense<DQ, BF, Tile128>(A, lda, W, M, N, K, C, ldc, halves);                                                                                                                                      \
    }                                                                                                                                                                                            \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_64 void pf_gemm_##NAME##_s(const f16* A, int lda, const uint8_t* W, int M, int N, int K, void* C, int ldc, int halves) {                          \
        dense<DQ, BF, Tile64>(A, lda, W, M, N, K, C, ldc, halves);                                                                                                                                       \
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
extern "C" __global__ __launch_bounds__(256) PF_WAVES_64 void pf_gemm_router(const f16* A, int lda, const uint8_t* W, int M, int N, int K, void* C, int ldc, int halves) {   // a BF16 matrix for F16 rows
    dense<DQ_BF16_F16, false, Tile64>(A, lda, W, M, N, K, C, ldc, halves);
}

// ---- hyper-connections (spec 3.4) ------------------------------------------------------------------------------------------------------------------------------
// The residual H [T][4 streams][2048] is F32, by far the largest thing that a layer reads and writes: 134 MB for 4096 tokens. All that happens to it between two blocks is one launch, in three kinds of parts:
//   in    64 tokens of one stream: adds the output of the block before, norms the rows and multiplies them with the down projection
//   low   128 tokens: adds the products of the four streams up. The workgroup that finishes the last of their parts of the first kind does it
//   out   128 tokens, 32 columns of every stream: the up projection and the mix of the streams, which is the input of the next block
// The workgroups take the parts one after the other. `out` follows `in` at a distance of `lead` parts: too close, and it waits for its rows; too far, and the residual has left the Infinity Cache before `out` reads
// it. A part waits only for parts that were taken before it, so it does not matter how many workgroups run at the same time.
// Tokens beyond T: a part of `in` is computed as a whole, so its arrays need room for a multiple of 64 tokens. What it reads there does not count, but nothing that the launch writes may lie there: the caches would
// keep the old contents for the parts that need it.
using maavo_pf::Hyper;
constexpr int kHcTile = (128 + 128) * LDK;   // halves in LDS for the operands of a step
typedef const Hyper __attribute__((address_space(4))) HyperArgs;   // the arguments of the launch, read with scalar loads

// The same value again, but the compiler does not know that. What a part derives from it lives as long as the part, not in registers for the whole kernel
__device__ __forceinline__ HyperArgs* again(HyperArgs* h) { asm("" : "+s"(h)); return h; }
__device__ __forceinline__ int again(int tid) { asm("" : "+v"(tid)); return tid; }

// `in`: H[t] += y[t] 2 sigmoid(gates[t][s]), new_scale[t][s] = 1 / rms of H[t], and z[s][t][n] = sum_k H[t][k] new_scale[t][s] norm[k] W[n][s * 2048 + k] for the 256 columns of the up projection and 4 for
// the gates of the next block's output, if the matrix has them.
// The scale is known at the end of the row only. Until then the row goes with the one of the residual before the sum, which keeps the values in the range of F16; then the products are multiplied by the
// quotient of the two.
// A wave has all 64 tokens x 32 columns and gets its weights without LDS: lane l unpacks 32 elements of row l & 15, and the two halves of the wave swap. The weights of the gates are unpacked once, at the
// start, and the waves share the products with them: wave w takes 16 tokens and one half of the k of every step.
template <class DQ>
__device__ __forceinline__ void hc_in(HyperArgs* h, int tid, f16* smem, int s, int m0) {
#pragma clang fp contract(off)
    constexpr int K = 2048, R = 64;
    f16* const G = smem + 2 * R * LDK;   // the weights of the gates [4][K]. In front of them the rows for two steps
    static_assert(2 * R * LDK + 4 * K <= kHcTile);
    const int lane = tid & 15, half = (tid >> 4) & 1;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const size_t row = (size_t)(4 * K / DQ::BE) * DQ::BB;
    const uint8_t* const Ws = h->down + (size_t)(s * K / DQ::BE) * DQ::BB;
    const bool gates = h->N > 256;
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
    float* const Hs = h->H + (size_t)m0 * kToken + s * kStream;
    const float *const ys = h->y + (size_t)m0 * row32(K), *const gs = h->norm + s * K;
    uint32_t ho = (r0 * kToken + c) * 4, yo = (r0 * row32(K) + c) * 4, go = c * 4;
    float pre[4], add[4], ss[4];
    int adds = h->gates != nullptr;
    asm("" : "+v"(adds));   // not known to be the same in all lanes: the compiler would make two loops of the one
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + r0 + 16 * i;
        pre[i] = h->scale[t * 4 + s];
        add[i] = h->gates ? 2.0f * sigm(h->gates[t * 4 + s]) : 0.f;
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
#pragma unroll
        for (int i = 0; i < 4; ++i) yx[i] = *at<const f32x4>(ys + i * 16 * row32(K) + k0, yo);
        gx = *at<const f32x4>(gs + k0, go);
#pragma unroll
        for (int j = 0; j < 2; ++j) DQ::load(at<const uint8_t>(w0 + 16 * j * row + (size_t)(k0 / DQ::BE) * DQ::BB, wo), DQ::BE == 32 ? 0 : (k0 % DQ::BE >> 5) + half, raw[j]);
    };
    float8 acc[4][2]{}, ag{};
    auto step = [&]<int B>(int k0) __attribute__((always_inline)) {
        f16* const Xb = smem + B * R * LDK;
        here(ho);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f32x4 x = hx[i];
            if (adds) {
#pragma unroll
                for (int e = 0; e < 4; ++e) x[e] = __builtin_fmaf(yx[i][e], add[i], x[e]);
                *at<f32x4>(Hs + i * 16 * kToken + k0, ho) = x;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) ss[i] = __builtin_fmaf(x[e], x[e], ss[i]);
            fence<1>(ss + i);
            x = x * pre[i] * gx;
            *reinterpret_cast<uint2*>(Xb + (r0 + 16 * i) * LDK + c) = make_uint2(pack2(x.x, x.y), pack2(x.z, x.w));
        }
        uint32_t o[2][16];
#pragma unroll
        for (int j = 0; j < 2; ++j) { DQ::conv(raw[j], (k0 >> 5) + half, o[j]); fence<16>(o[j]); }
        if (k0 + BK < K) load(k0 + BK);
        bar_lds();   // the other half of the rows is free: every wave is through with the step before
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
    float *const quot = reinterpret_cast<float*>(smem), *const part = quot + R;   // [R]; [2][R][4]
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = ss[i];
        a += of_lane_xor<1>(a);
        a += of_lane_xor<2>(a);
        a += of_lane_xor<4>(a);
        a += of_lane_xor<8>(a);
        if (lane == 0) {
            const float scale = 1.0f / sqrtf(a / (float)K + h->eps);
            h->new_scale[(m0 + r0 + 16 * i) * 4 + s] = scale;
            quot[r0 + 16 * i] = scale / pre[i];
        }
    }
    if (gates && lane < 4)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[(((w & 1) * R) + (w >> 1) * 16 + 2 * e + half) * 4 + lane] = ag[e];
    __syncthreads();
    float* const zs = h->z + s * h->pitch + (size_t)m0 * kZ;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = tm * 16 + 2 * e + half;
            const float f = quot[r];
#pragma unroll
            for (int j = 0; j < 2; ++j) zs[r * kZ + w * 32 + j * 16 + lane] = acc[tm][j][e] * f;
        }
    if (gates) zs[(tid >> 2) * kZ + 256 + (tid & 3)] = (part[tid] + part[R * 4 + tid]) * quot[tid >> 2];
}

// `low`: lo = silu(z / 4) and the gates of the next block's output, from the sums z of the four streams
__device__ __forceinline__ void hc_low(HyperArgs* h, int tid, int m0) {
#pragma clang fp contract(off)
    const int c = (tid & 63) * 4;
    const auto sum = [&](int t, int i) __attribute__((always_inline)) {
        const float* const p = h->z + (size_t)t * kZ + i;
        const f32x4 a = *reinterpret_cast<const f32x4*>(p), b = *reinterpret_cast<const f32x4*>(p + h->pitch), d = *reinterpret_cast<const f32x4*>(p + 2 * h->pitch), e = *reinterpret_cast<const f32x4*>(p + 3 * h->pitch);
        return (a + b + d + e) * 0.25f;
    };
    f16* const lo = reinterpret_cast<f16*>(h->lo);
    const int rows = min(128, h->T - m0);
    for (int r = tid >> 6; r < 128; r += 16) {
        f32x4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sum(m0 + min(r + 4 * i, rows - 1), c);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (r + 4 * i < rows) *reinterpret_cast<uint2*>(lo + (size_t)(m0 + r + 4 * i) * 256 + c) = make_uint2(pack2(silu_f(v[i].x), silu_f(v[i].y)), pack2(silu_f(v[i].z), silu_f(v[i].w)));
    }
    if (h->N > 256 && tid < rows) *reinterpret_cast<f32x4*>(h->new_gates + (size_t)(m0 + tid) * 4) = sum(m0 + tid, 256);
}

// `out`: the up projection (lo [T][256] -> gates of the 4 streams x 2048 columns) with the mix behind it: a = 0.25 sum_s H[s] scale[s] norm[s] sigmoid(gate[s]), summed from stream 0 on; as F16 and, unless
// abf is null, as BF16. For 128 tokens from m0 on and `count` blocks of 32 columns of every stream: column c of the product is weight row (c >> 5) * 2048 + block * 32 + (c & 31).
// The loads of a wave return in the order in which they were issued. So those of the residual, which are slow, stand behind the operands of the last step of the product, and those of the next block's first
// step behind them: everything is under way while the wave calculates.
template <class DQ>
__device__ __forceinline__ void hc_out(HyperArgs* h, int tid, f16* smem, int m0, int first, int count) {
#pragma clang fp contract(off)
    constexpr int K = 256, NI = 2048, STEPS = K / BK, XP = 132;   // XP: pitch of the gates in LDS
    constexpr size_t W = (size_t)(K / DQ::BE) * DQ::BB;
    static_assert(64 * XP * 4 <= kHcTile * 2);
    f16 *const As = smem, *const Bs = smem + 128 * LDK;
    float* const X = reinterpret_cast<float*>(smem);
    f32x4* const scales = reinterpret_cast<f32x4*>(smem + kHcTile);   // [128]
    const int l = tid & 31, half = tid & 1, c = tid >> 1;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5), wm = w >> 1, wn = w & 1;
    const int rows = h->T - m0;
    // Of the rows of the tile the thread has 16 bytes each of four: two in the first half of the tokens and two in the second. The mix goes by these halves
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = min((tid >> 3) + j * 32, rows - 1);
    const f16* const lo = reinterpret_cast<const f16*>(h->lo) + (size_t)m0 * K;
    const float* const H = h->H + (size_t)m0 * kToken;
    u32x4 ax[4];
    typename DQ::Raw raw;
    f32x4 hx[2][2][4], gx[4];
    const auto operands = [&](int block, int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t o = r[j] * (K * 2) + (tid & 7) * 16;
            here(o);
            ax[j] = *at<const u32x4>(lo + k0, o);
        }
        uint32_t o = ((c >> 5) * NI + (c & 31)) * (uint32_t)W + (DQ::BE == 32 ? half * DQ::BB : 0);
        here(o);
        DQ::load(at<const uint8_t>(h->up + (size_t)(block * 32) * W + (size_t)(k0 / DQ::BE) * DQ::BB, o), DQ::BE == 32 ? 0 : (k0 % DQ::BE >> 5) + half, raw);
    };
    const auto residual = [&](int block, int hh) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t o = r[2 * hh + j] * (kToken * 4) + (tid & 7) * 16;
            here(o);
#pragma unroll
            for (int s = 0; s < 4; ++s) hx[hh][j][s] = *at<const f32x4>(H + s * kStream + block * 32, o);
        }
    };
    operands(first, 0);
    if (tid < 128) scales[tid] = *reinterpret_cast<const f32x4*>(h->new_scale + (size_t)(m0 + min(tid, rows - 1)) * 4);
    for (int block = first; block < first + count; ++block) {
        float8 acc[2][4]{};
        const auto step = [&]<int S>() __attribute__((always_inline)) {
            uint32_t o[16];
            DQ::conv(raw, S * (BK / 32) + half, o);
#pragma unroll
            for (int j = 0; j < 4; ++j) *reinterpret_cast<u32x4*>(As + ((tid >> 3) + j * 32) * LDK + (tid & 7) * 8) = ax[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) reinterpret_cast<u32x4*>(Bs + c * LDK + half * 32)[i] = u32x4{o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]};
            bar_lds();
            if constexpr (S + 1 < STEPS) operands(block, (S + 1) * BK);
            if constexpr (S + 2 == STEPS) {
                uint32_t go = (tid & 7) * 16;
                here(go);
#pragma unroll
                for (int s = 0; s < 4; ++s) gx[s] = *at<const f32x4>(h->norm + s * NI + block * 32, go);
                residual(block, 0);
            }
            if constexpr (S + 1 == STEPS) residual(block, 1);
            kstep<false, 2, 4, 2>(As + (wm * 32 + (l & 15)) * LDK, Bs + (wn * 64 + (l & 15)) * LDK, acc);
            bar_lds();
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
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
            bar_lds();
            if (hh == 0) operands(min(block + 1, first + count - 1), 0);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = hh * 64 + (tid >> 3) + j * 32;
                const f32x4 scale = scales[row];
                f32x4 a = f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const f32x4 x = hx[hh][j][s] * scale[s] * gx[s], g = *reinterpret_cast<const f32x4*>(X + (row & 63) * XP + s * 32 + (tid & 7) * 4);
#pragma unroll
                    for (int e = 0; e < 4; ++e) a[e] = __builtin_fmaf(x[e], sigm(g[e]), a[e]);
                }
                a *= 0.25f;
                if (row >= rows) continue;
                const size_t o = (size_t)(m0 + row) * row16(NI) + block * 32 + (tid & 7) * 4;
                *reinterpret_cast<uint2*>(h->a16 + o) = make_uint2(pack2(a.x, a.y), pack2(a.z, a.w));
                if (h->abf) *reinterpret_cast<uint2*>(h->abf + o) = make_uint2(f2bf_bits(a.x) | (uint32_t)f2bf_bits(a.y) << 16, f2bf_bits(a.z) | (uint32_t)f2bf_bits(a.w) << 16);
            }
            bar_lds();
        }
    }
}

template <class DD, class DU>
__device__ __forceinline__ void hyper(HyperArgs* h) {
    __shared__ __attribute__((aligned(16))) f16 smem[kHcTile + 128 * 8];
    __shared__ uint32_t word, groups[2];
    const int tid = threadIdx.x;
    int* const taken = h->work;            // parts
    int* const left = h->work + 1;         // workgroups that are through
    auto* const ready = reinterpret_cast<unsigned long long*>(h->work + 2);   // a bit for each group of 128 tokens whose `low` is done
    int* const done = h->work + 4;         // [groups]: their parts of the first kind that are done
    // The order: `lead` parts of the first kind, then one of them and 8 / unit of the last kind in turn, then what is left
    const int n_in = (h->T + 63) / 64 * 4, unit = h->unit, n_out = (h->T + 127) / 128 * (64 / unit), lead = min(n_in, h->lead), period = 1 + 8 / unit;
    for (;;) {
        if (tid == 0) word = atomicAdd(taken, 1);
        if (tid == 32) {
            const unsigned long long r = __hip_atomic_load(ready, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            groups[0] = (uint32_t)r;
            groups[1] = (uint32_t)(r >> 32);
        }
        __syncthreads();
        const int n = __builtin_amdgcn_readfirstlane(word);
        if (n >= n_in + n_out) break;
        int in = -1, out = -1;
        if (n < lead) in = n;
        else {
            const int m = n - lead, q = m / period, r = m - q * period;
            if (q >= n_in - lead) out = n - n_in;
            else if (r == 0) in = lead + q;
            else out = m - q - 1;
        }
        if (in >= 0) {
            const int g = in >> 3;
            hc_in<DD>(again(h), again(tid), smem, in & 3, (in >> 2) * 64);
            __syncthreads();   // behind it, the stores of the workgroup have arrived
            if (tid == 0) word = atomicAdd(done + g, 1) + 1 == min(8, n_in - g * 8);
            __syncthreads();
            if (__builtin_amdgcn_readfirstlane(word)) {
                hc_low(again(h), again(tid), g * 128);
                __syncthreads();
                if (tid == 0) atomicAdd(ready, 1ull << g);
            }
        } else {
            const int per = 64 / unit, g = out / per;
            if (!(__builtin_amdgcn_readfirstlane(groups[g >> 5]) >> (g & 31) & 1)) {
                if (tid < 32)
                    while (!(__builtin_amdgcn_readfirstlane((uint32_t)(__hip_atomic_load(ready, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> g)) & 1)) __builtin_amdgcn_s_sleep(16);
                __syncthreads();
            }
            hc_out<DU>(again(h), again(tid), smem, g * 128, (out - g * per) * unit, unit);
        }
        __syncthreads();
    }
    __syncthreads();   // every wave has read the word
    // The last one leaves the table as it was
    if (tid == 0) word = atomicAdd(left, 1) == h->workers - 1;
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(word) && tid < maavo_pf::kHcWork) h->work[tid] = 0;
}
#define PF_HC(DOWN, UP, DD, DU) \
    extern "C" __global__ __launch_bounds__(256) PF_WAVES_128 void pf_hc_##DOWN##_##UP(Hyper) { hyper<DD, DU>((HyperArgs*)__builtin_amdgcn_kernarg_segment_ptr()); }
PF_HC(q8_0, q6_k, DQ_Q8_0, DQ_Q6_K)
PF_HC(q8_0, q8_0, DQ_Q8_0, DQ_Q8_0)
PF_HC(q8_0, q4_k, DQ_Q8_0, DQ_Q4_K)
PF_HC(q5_k, q5_k, DQ_Q5_K, DQ_Q5_K)
PF_HC(q4_k, q4_k, DQ_Q4_K, DQ_Q4_K)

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
