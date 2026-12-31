// Vision encoder kernels (M11.2, docs/spec/qwen4exp_vision.md). One code object of its own; no text kernel uses it.
// Wave32. Matrix products are F16 WMMA with F32 accumulation; the hidden state h stays F32 [N][E] (N patches).
// WMMA fragments (as in prefill_gemm.hip): lane l holds row (l & 15) of A / column (l & 15) of B, 16 consecutive k; accumulator element i of
// lane l is C[2 i + (l >> 4)][l & 15].
#include "kernels/hip/prefill_common.h"

using namespace pf;

#define VI_KERNEL extern "C" __global__ __launch_bounds__(256)
#define VI_WAVES(n) __attribute__((amdgpu_waves_per_eu(n)))

namespace {

constexpr int D = 72, DV = D / 8;   // head size; 16-byte vectors of a head row
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float8 wmma16(half16 a, half16 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
// LDS-only workgroup barrier: global loads that go to registers stay in flight (see bar_lds in prefill_gemm.hip).
__device__ __forceinline__ void bar_lds() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
// value of lane l ^ 16
__device__ __forceinline__ uint32_t swap16(uint32_t x) { return __builtin_amdgcn_permlanex16(0u, x, 0x76543210u, 0xfedcba98u, false, false); }
__device__ __forceinline__ float swap16f(float x) { return __uint_as_float(swap16(__float_as_uint(x))); }
// e^x by one v_exp_f32 (1 ULP; results below the F32 normal range become 0)
__device__ __forceinline__ float exp_fast(float x) { return __builtin_amdgcn_exp2f(x * 1.44269504088896341f); }

// ---- matrix product, 128 x 128 tile, 2 x 4 waves of 64 x 32 -------------------------------------------------------------------------------------------
// C[m][n] = sum_k A[m][k] W[row(n)][k]. Rows beyond M repeat row M - 1 and are not stored by the callers. With TAIL, loads read up to 96 bytes past A and W.
// TAIL is a compile-time choice, and partial tiles are not shortened: as run-time branches in the loop both made the compiler spill registers, and the
// products were clearly slower (docs/reports/task_m11.2_report.md).
constexpr int BM = 128, BN = 128, WGN = 4, TM = 4, TN = 2, BK = 64, LDK = 72, AV = 4;

__device__ __forceinline__ void kslice(const f16* Aw, const f16* Bw, int ks, float8 (&acc)[TM][TN]) {
    half16 a[TM], b[TN];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) a[tm] = ld_frag(Aw + tm * 16 * LDK + ks * 16);
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) b[tn] = ld_frag(Bw + tn * 16 * LDK + ks * 16);
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = wmma16(a[tm], b[tn], acc[tm][tn]);
}

template <bool TAIL, class RowOf>   // TAIL: K may be any multiple of 16, else of 64. RowOf(c): weight row of tile column c (0 .. 127), always a valid row
__device__ __forceinline__ void gemm_tile(const f16* A, int lda, int M, int m0, const f16* W, int K, const RowOf& row_of, f16* smem, float8 (&acc)[TM][TN]) {
    f16 *As = smem, *Bs = smem + BM * LDK;
    const int tid = threadIdx.x, l = tid & 31, w = __builtin_amdgcn_readfirstlane(tid >> 5), wm = w / WGN, wn = w % WGN;
    const int brow = tid >> 1, sb = tid & 1;
    const f16* Aw = As + (wm * 64 + (l & 15)) * LDK;
    const f16* Bw = Bs + (wn * 32 + (l & 15)) * LDK;
    const f16* ap[AV];
#pragma unroll
    for (int i = 0; i < AV; ++i) {
        const int v = tid + i * 256;
        ap[i] = A + (size_t)min(m0 + (v >> 3), M - 1) * lda + (v & 7) * 8;
    }
    const f16* bp = W + (size_t)row_of(brow) * K + sb * 32;
    u32x4 ax[AV], bx[4];
    auto fetch = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < AV; ++i) ax[i] = *reinterpret_cast<const u32x4*>(ap[i] + k0);
#pragma unroll
        for (int i = 0; i < 4; ++i) bx[i] = *reinterpret_cast<const u32x4*>(bp + k0 + i * 8);
    };
    auto to_lds = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < AV; ++i) {
            const int v = tid + i * 256;
            *reinterpret_cast<u32x4*>(As + (v >> 3) * LDK + (v & 7) * 8) = ax[i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) *reinterpret_cast<u32x4*>(Bs + brow * LDK + sb * 32 + i * 8) = bx[i];
        bar_lds();
    };
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    fetch(0);
    int k0 = 0;
    for (; k0 + BK <= K; k0 += BK) {
        to_lds();
        if (k0 + BK < K) fetch(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) kslice(Aw, Bw, ks, acc);
        bar_lds();
    }
    if constexpr (TAIL) {   // the last 16, 32 or 48 elements
        if (k0 < K) {
            to_lds();
#pragma nounroll
            for (int ks = 0; ks < (K - k0) >> 4; ++ks) kslice(Aw, Bw, ks, acc);
        }
    }
}

// 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), written as x * sigmoid(2 t): the same function without cancellation for negative x
__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float c = 2.0f * 0.79788456080286535587989211986876f;
    return x / (1.0f + exp_fast(-c * x * (1.0f + 0.044715f * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440084436210484f)); }

enum Epi { ADD, GELU_TANH, GELU_ERF, BIAS };
template <int E, bool TAIL = false, class Out>
__device__ __forceinline__ void gemm_bias(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, Out* C, int ldc) {
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, l = threadIdx.x & 31, w = threadIdx.x >> 5;
    float8 acc[TM][TN];
    gemm_tile<TAIL>(A, lda, M, m0, W, K, [&](int c) { return min(n0 + c, N - 1); }, smem, acc);
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int n = n0 + (w % WGN) * 32 + tn * 16 + (l & 15);
        if (n >= N) continue;
        const float b = bias[n];
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + (w / WGN) * 64 + tm * 16 + 2 * i + (l >> 4);
                if (m >= M) continue;
                Out* c = C + (size_t)m * ldc + n;
                const float y = acc[tm][tn][i] + b;
                if constexpr (E == ADD) *c += y;
                else if constexpr (E == GELU_TANH) *c = (Out)gelu_tanh(y);
                else if constexpr (E == GELU_ERF) *c = (Out)gelu_erf(y);
                else *c = y;
            }
    }
}

} // namespace

// C += A W^T + bias (F32), C = gelu(...) (F16), C = A W^T + bias (F32). grid = (ceil(M / 128), ceil(N / 128)). W: F16 [N][K]
VI_KERNEL VI_WAVES(6) void vi_gemm_add(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, float* C, int ldc) { gemm_bias<ADD>(A, lda, W, bias, M, N, K, C, ldc); }
VI_KERNEL VI_WAVES(6) void vi_gemm_add_tail(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, float* C, int ldc) { gemm_bias<ADD, true>(A, lda, W, bias, M, N, K, C, ldc); }
VI_KERNEL VI_WAVES(6) void vi_gemm_gelu_tanh(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, f16* C, int ldc) { gemm_bias<GELU_TANH>(A, lda, W, bias, M, N, K, C, ldc); }
VI_KERNEL VI_WAVES(6) void vi_gemm_gelu_erf(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, f16* C, int ldc) { gemm_bias<GELU_ERF>(A, lda, W, bias, M, N, K, C, ldc); }
VI_KERNEL VI_WAVES(6) void vi_gemm_bias(const f16* A, int lda, const f16* W, const float* bias, int M, int N, int K, float* C, int ldc) { gemm_bias<BIAS>(A, lda, W, bias, M, N, K, C, ldc); }

// ---- q, k, v with bias and 2D RoPE ------------------------------------------------------------------------------------------------------------------------
// The columns are computed in an order that puts the two halves (i, i + 36) of a rotation into the two column groups of one wave: a wave tile holds 16
// pairs of one part (q, k or v), P = ceil(E / 32) wave tiles per part. grid = (ceil(N / 128), ceil(3 P / 4)).
// Out: Q (times 1 / sqrt(72)) and Kq [H][N16][72]; V [H][72][N16] with the keys of every group of 16 in the order 0 2 .. 14 1 3 .. 15 (the order in which
// the accumulators of the attention hold them). N16 = N rounded up to 16; the rows from N to N16 are zero.
// rope[pos][18] = (cos, sin); pos[m] = patch (x, y).
VI_KERNEL VI_WAVES(6) void vi_qkv(const f16* x, const f16* W, const float* bias, const float2* rope, const int2* pos, f16* Q, f16* Kq, f16* V, int N, int N16, int E) {
    __shared__ __attribute__((aligned(16))) f16 smem[(BM + BN) * LDK];
    const int m0 = blockIdx.x * BM, l = threadIdx.x & 31, w = threadIdx.x >> 5, P = (E + 31) >> 5, np = E >> 1;
    auto col = [&](int st, int c) {   // wave tile st, column c (0 .. 31) -> column of qkv
        const int p = min((st % P) * 16 + (c & 15), np - 1);
        return min(st / P, 2) * E + (p / 36) * D + p % 36 + (c >> 4) * 36;
    };
    float8 acc[TM][TN];
    gemm_tile<false>(x, E, N, m0, W, E, [&](int c) { return col(blockIdx.y * 4 + (c >> 5), c & 31); }, smem, acc);
    const int st = blockIdx.y * 4 + w % WGN, part = st / P, p = (st % P) * 16 + (l & 15);
    if (part > 2 || p >= np) return;
    const int hd = p / 36, i36 = p % 36;
    const float b0 = bias[part * E + hd * D + i36], b1 = bias[part * E + hd * D + i36 + 36];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int g = m0 + (w / WGN) * 64 + tm * 16;
        if (g >= N16) continue;
        if (part == 2) {
            uint32_t o[2][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool a = g + 4 * j + (l >> 4) < N, b = g + 4 * j + 2 + (l >> 4) < N;
                o[0][j] = pack2(a ? acc[tm][0][2 * j] + b0 : 0.f, b ? acc[tm][0][2 * j + 1] + b0 : 0.f);
                o[1][j] = pack2(a ? acc[tm][1][2 * j] + b1 : 0.f, b ? acc[tm][1][2 * j + 1] + b1 : 0.f);
            }
            f16* v = V + ((size_t)hd * D + i36) * N16 + g + (l >> 4) * 8;
            *reinterpret_cast<u32x4*>(v) = u32x4{o[0][0], o[0][1], o[0][2], o[0][3]};
            *reinterpret_cast<u32x4*>(v + (size_t)36 * N16) = u32x4{o[1][0], o[1][1], o[1][2], o[1][3]};
        } else {
            f16* out = (part == 0 ? Q : Kq) + ((size_t)hd * N16 + g + (l >> 4)) * D + i36;
            const float s = part == 0 ? 0.11785113019775792073f : 1.0f;   // 1 / sqrt(72)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = g + 2 * i + (l >> 4);
                float u0 = 0.f, u1 = 0.f;
                if (m < N) {
                    const int2 xy = pos[m];
                    const float2 cs = i36 < 18 ? rope[xy.y * 18 + i36] : rope[xy.x * 18 + i36 - 18];
                    const float a = acc[tm][0][i] + b0, b = acc[tm][1][i] + b1;
                    u0 = (a * cs.x - b * cs.y) * s;
                    u1 = (a * cs.y + b * cs.x) * s;
                }
                out[2 * i * D] = (f16)u0;
                out[2 * i * D + 36] = (f16)u1;
            }
        }
    }
}

// ---- full attention ---------------------------------------------------------------------------------------------------------------------------------------
// o[m][h * 72 ..] = softmax(q_m K^T) V for one head and 128 queries per workgroup; grid = (ceil(N / 128), H). A wave owns 16 queries and passes once over all
// keys, 16 at a time: scores by WMMA into registers, weights exp(s - m) with the running maximum m of the query, weighted sum by WMMA. When m grows, the sums
// so far are scaled by exp(m_old - m_new). No score is ever stored. K and V come through LDS in tiles of 64 keys, shared by the 8 waves; the next tile is
// loaded into registers meanwhile.
VI_KERNEL VI_WAVES(8) void vi_attn(const f16* Q, const f16* Kq, const f16* V, f16* o16, int N, int N16, int E) {
    constexpr int KT = 64, KP = 88, VP = 72, NV = 5;   // LDS row pitches in halves (4 mod 8 dwords: 16-byte reads of 16 rows hit distinct banks)
    __shared__ __attribute__((aligned(16))) f16 Ks[KT * KP];
    __shared__ __attribute__((aligned(16))) f16 Vs[80 * VP];
    const int hd = blockIdx.y, tid = threadIdx.x, l = tid & 31, w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int q = blockIdx.x * 128 + w * 16 + (l & 15);
    const size_t hofs = (size_t)hd * N16 * D;
    // vector v of a tile: 0 .. 575 K (key, 9 vectors), 576 .. 1151 V (72 rows, 8 vectors)
    const f16* gp[NV];
    f16* lp[NV];
    int adv[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int v = tid + i * 256, u = v - KT * DV;
        if (u < 0) { gp[i] = Kq + hofs + v * 8; lp[i] = Ks + (v / DV) * KP + (v % DV) * 8; adv[i] = D; }
        else { gp[i] = V + hofs + (size_t)(u >> 3) * N16 + (u & 7) * 8; lp[i] = Vs + (u >> 3) * VP + (u & 7) * 8; adv[i] = 1; }
    }
    const bool last = tid < 2 * KT * DV - 4 * 256;   // the fifth vector exists for half of the threads
    u32x4 ax[NV];
    auto fetch = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < NV; ++i)
            if (i < 4 || last) ax[i] = *reinterpret_cast<const u32x4*>(gp[i] + k0 * adv[i]);
    };
    half16 qf[5];
    {
        const f16* qp = Q + hofs + (size_t)min(q, N16 - 1) * D;
#pragma unroll
        for (int s = 0; s < 4; ++s) qf[s] = ld_frag(qp + s * 16);
        u4x2 t;
        t.a = *reinterpret_cast<const uint4*>(qp + 64);
        t.b = make_uint4(0, 0, 0, 0);
        qf[4] = __builtin_bit_cast(half16, t);
    }
    if (tid < 64) {   // dimensions 72 .. 79 do not exist
        *reinterpret_cast<u32x4*>(Ks + tid * KP + D) = u32x4{0, 0, 0, 0};
        *reinterpret_cast<u32x4*>(Vs + (D + (tid >> 3)) * VP + (tid & 7) * 8) = u32x4{0, 0, 0, 0};
    }
    const float ninf = -__builtin_inff();
    float mx = ninf, z = 0.f;
    float8 O[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) O[i] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    fetch(0);
    for (int k0 = 0; k0 < N; k0 += KT) {
#pragma unroll
        for (int i = 0; i < NV; ++i)
            if (i < 4 || last) *reinterpret_cast<u32x4*>(lp[i]) = ax[i];
        bar_lds();
        if (k0 + KT < N) fetch(k0 + KT);
#pragma nounroll
        for (int g = 0; g < KT && k0 + g < N; g += 16) {
            float8 s = {0, 0, 0, 0, 0, 0, 0, 0};   // s[i]: key 2 i + (l >> 4) of the group, query l & 15
#pragma unroll
            for (int d = 0; d < 5; ++d) s = wmma16(ld_frag(Ks + (g + (l & 15)) * KP + d * 16), qf[d], s);
            if (k0 + g + 16 > N) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (k0 + g + 2 * i + (l >> 4) >= N) s[i] = ninf;
            }
            float t = s[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) t = fmaxf(t, s[i]);
            t = fmaxf(t, swap16f(t));
            if (__builtin_amdgcn_ballot_w32(t > mx)) {
                const float n = fmaxf(t, mx), r = t > mx ? exp_fast(mx - t) : 1.0f;
                mx = n;
                z *= r;
#pragma unroll
                for (int d = 0; d < 5; ++d) O[d] *= r;
            }
            uint32_t p[4], f[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = exp_fast(s[2 * i] - mx), b = exp_fast(s[2 * i + 1] - mx);
                z += a + b;
                p[i] = pack2(a, b);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // even keys, then odd keys: the order of V's rows
                const uint32_t o = swap16(p[i]);
                f[i] = l < 16 ? p[i] : o;
                f[4 + i] = l < 16 ? o : p[i];
            }
            u4x2 pf2;
            pf2.a = make_uint4(f[0], f[1], f[2], f[3]);
            pf2.b = make_uint4(f[4], f[5], f[6], f[7]);
            const half16 pw = __builtin_bit_cast(half16, pf2);
#pragma unroll
            for (int d = 0; d < 5; ++d) O[d] = wmma16(ld_frag(Vs + (d * 16 + (l & 15)) * VP + g), pw, O[d]);
        }
        bar_lds();
    }
    if (q >= N) return;
    const float rz = 1.0f / (z + swap16f(z));
    f16* out = o16 + (size_t)q * E + hd * D;
#pragma unroll
    for (int d = 0; d < 5; ++d) {   // O[d][i]: dimension 16 d + 2 i + (l >> 4); the two halves of the wave store 8 dimensions each
        uint32_t r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = f2h_bits(O[d][j] * rz), hi = f2h_bits(O[d][j + 4] * rz);
            const uint32_t send = l < 16 ? hi : lo, keep = l < 16 ? lo : hi, got = swap16(send);
            r[j] = l < 16 ? (keep | (got << 16)) : (got | (keep << 16));
        }
        if (d < 4 || l < 16) *reinterpret_cast<u32x4*>(out + d * 16 + (l >> 4) * 8) = u32x4{r[0], r[1], r[2], r[3]};
    }
}

// ---- LayerNorm ----------------------------------------------------------------------------------------------------------------------------------------------
// y = f16((x - mean) / sqrt(var + eps) * w + b), rows of E <= 1152 (a multiple of 16), one wave per row. grid = ceil(N / 8)
VI_KERNEL void vi_norm(const float* x, const float* w, const float* b, f16* y, int N, int E, float eps) {
    constexpr int J = 1152 / 4 / 32;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, nc = E >> 2;
    if (row >= N) return;
    float4 v[J], wv[J], bv[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = j * 32 + l;
        v[j] = wv[j] = bv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < nc) {
            v[j] = *reinterpret_cast<const float4*>(x + (size_t)row * E + c * 4);
            wv[j] = *reinterpret_cast<const float4*>(w + c * 4);
            bv[j] = *reinterpret_cast<const float4*>(b + c * 4);
        }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    for (int m = 16; m > 0; m >>= 1) s += __shfl_xor(s, m);
    const float mean = s / (float)E;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        if (j * 32 + l >= nc) continue;
        v[j].x -= mean; v[j].y -= mean; v[j].z -= mean; v[j].w -= mean;
        q += (v[j].x * v[j].x + v[j].y * v[j].y) + (v[j].z * v[j].z + v[j].w * v[j].w);
    }
    for (int m = 16; m > 0; m >>= 1) q += __shfl_xor(q, m);
    const float sc = 1.0f / sqrtf(q / (float)E + eps);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = j * 32 + l;
        if (c >= nc) continue;
        uint2 o;
        o.x = pack2(v[j].x * sc * wv[j].x + bv[j].x, v[j].y * sc * wv[j].y + bv[j].y);
        o.y = pack2(v[j].z * sc * wv[j].z + bv[j].z, v[j].w * sc * wv[j].w + bv[j].w);
        *reinterpret_cast<uint2*>(y + (size_t)row * E + c * 4) = o;
    }
}

// ---- patch embedding ------------------------------------------------------------------------------------------------------------------------------------------
// a[m][c][y][x]: the pixels of patch m from the interleaved RGB raster (width W); the product with the kernel is vi_gemm_f32. grid = N
VI_KERNEL void vi_patches(const float* px, const int2* pos, float* a, int P, int W) {
    const int2 p = pos[blockIdx.x];
    for (int i = threadIdx.x; i < 3 * P * P; i += 256) {
        const int c = i / (P * P), y = (i / P) % P, x = i % P;
        a[(size_t)blockIdx.x * 3 * P * P + i] = px[((size_t)(p.y * P + y) * W + p.x * P + x) * 3 + c];
    }
}
struct Tap { int i0, i1; float d; };   // cpu::ref::PosTap
// C[m][n] = sum_k A[m][k] W[n][k] in F32, one chain of fused multiply-adds in the order of k. Both operands go through LDS with k as the row, so that a thread reads its 4 values of A and of W at once. K: a
// multiple of 32. grid = (ceil(M / 64), ceil(N / 64))
extern "C" __global__ __launch_bounds__(256) void vi_gemm_f32(const float* A, const float* W, int M, int N, int K, float* C, int ldc) {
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
// h += bias + the position table (side x side rows of E) interpolated at the patch. grid = N
VI_KERNEL void vi_positions(float* h, const float* bias, const float* table, const Tap* tx, const Tap* ty, const int2* pos, int side, int E) {
    const int2 p = pos[blockIdx.x];
    const Tap x = tx[p.x], y = ty[p.y];
    const float *a = table + (size_t)(y.i0 * side + x.i0) * E, *b = table + (size_t)(y.i0 * side + x.i1) * E;
    const float *c = table + (size_t)(y.i1 * side + x.i0) * E, *d = table + (size_t)(y.i1 * side + x.i1) * E;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float pe = a[i] * (1 - x.d) * (1 - y.d) + b[i] * x.d * (1 - y.d) + c[i] * (1 - x.d) * y.d + d[i] * x.d * y.d;
        float* o = h + (size_t)blockIdx.x * E + i;
        *o = *o + bias[i] + pe;
    }
}

// ---- copies between pinned host memory and the block (shaders, no DMA: the block may be borrowed cache slots) ----------------------------------------------------
// n16 = number of 16-byte units, both addresses 16-byte aligned
VI_KERNEL void vi_copy(uint4* __restrict__ dst, const uint4* __restrict__ src, unsigned long long n16) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) dst[i] = src[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
// BF16 -> F16, round to nearest even
VI_KERNEL void vi_copy_bf16(uint4* __restrict__ dst, const uint4* __restrict__ src, unsigned long long n16) {
    auto cv = [](uint32_t v) { return pack2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); };
    for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * 256) {
        const uint4 s = src[i];
        dst[i] = make_uint4(cv(s.x), cv(s.y), cv(s.z), cv(s.w));
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
