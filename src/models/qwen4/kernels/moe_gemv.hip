// MoE expert kernels for decode / verify windows (M3.1).
//
// Per layer, token n picks 8 experts ids[n*8+k] with routing weights wts[n*8+k] (spec 3.7):
//   h_e = silu(gate_e . x) * (up_e . x)      (2048 -> 512, fused gate+up, one pass over both)
//   y_e = down_e . h_e                        (512 -> 2048)
//   out[n] = sum_k wts[n][k] * y_{ids[n][k]}  in selection order (deterministic, no atomics)
// An expert chosen by several tokens of the window is computed by its first occurrence ("owner" pair)
// for all N tokens, so its weights are read once. Weights are found through a per-expert pointer
// table (stands in for the slot pool of the expert cache). Three kernels: gate/up+SwiGLU, down, combine.
#include "kernels/hip/iq_lds_init.h"

using namespace maavo_dev;

struct ExpertPtrs {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
};

struct MoeParams {
    const ExpertPtrs* experts;   // [n_expert]
    const int* ids;              // [ntok*8]
    const float* wts;            // [ntok*8]
    const int8_t* xq;            // quantized layer input [ntok][2 terms][cols_gu]
    const XMeta* xm;             // [ntok][2 terms][cols_gu/32]
    float* h;                    // [ntok*8 pairs][N][rows_gu]
    float* part;                 // [ntok*8 pairs][N][rows_down]
    float* out;                  // [ntok][rows_down]
    size_t rowbytes_gu, rowbytes_down;
    int ntok, rows_gu, cols_gu, rows_down, cols_down;
    int lrow_gu, lrow_down;
    int terms;                   // activation terms: 2 (default) or 1 (A/B)
};

__device__ __forceinline__ int owner_of(const int* ids, int p) {
    const int e = ids[p];
    for (int q = 0; q < p; ++q)
        if (ids[q] == e) return q;
    return p;
}

struct SwigluEp {
    float* h;
    int rows, ntok, N;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[2]) const {
        if (row < rows && n < ntok) {
            const float g = v[0];
            h[(size_t)n * rows + row] = g / (1.f + expf(-g)) * v[1];
        }
    }
};

template <class TGU, int N, int RPW>
__device__ __forceinline__ void moe_gu(const MoeParams& P) {
    __shared__ __attribute__((aligned(16))) char lds[TGU::LDS_BYTES > 0 ? TGU::LDS_BYTES : 16];
    const int p = blockIdx.y;
    if (owner_of(P.ids, p) != p) return;           // duplicate expert in the window: its owner computes it
    if constexpr (TGU::LDS_BYTES > 0) { TGU::init_lds(lds, threadIdx.x); __syncthreads(); }
    const ExpertPtrs ep = P.experts[P.ids[p]];
    const uint8_t* wb[2] = {ep.gate, ep.up};
    SwigluEp e{P.h + (size_t)p * N * P.rows_gu, P.rows_gu, P.ntok, N};
    const int RS = 32 >> P.lrow_gu;
    gemv_wg<TGU, N, RPW, 1, 2>(wb, P.rowbytes_gu, P.xq, P.xm, P.cols_gu, P.ntok, P.rows_gu, P.lrow_gu, P.terms,
                               (int)blockIdx.x * (kWaves * RS * RPW), lds, e);
}

struct PartEp {
    float* part;
    int rows, ntok;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row < rows && n < ntok) part[(size_t)n * rows + row] = v[0];
    }
};

template <class TD, int N, int RPW>
__device__ __forceinline__ void moe_down(const MoeParams& P) {
    __shared__ __attribute__((aligned(16))) char lds[TD::LDS_BYTES > 0 ? TD::LDS_BYTES : 16];
    __shared__ int8_t sq[2 * N * 512];    // virtual token 2n+term
    __shared__ XMeta sm[2 * N * 16];
    const int p = blockIdx.y;
    if (owner_of(P.ids, p) != p) return;
    if constexpr (TD::LDS_BYTES > 0) TD::init_lds(lds, threadIdx.x);
    // quantize h[p][n][0..511] (F32) into LDS: two terms, same code as quantize_x (8 lanes per 32-block)
    const float* h = P.h + (size_t)p * N * P.rows_gu;
    {
        const int lane8 = threadIdx.x & 7;
        for (int g = threadIdx.x >> 3; g < N * 16; g += 32) {
            const int n = g >> 4, b = g & 15;
            const int nn = n < P.ntok ? n : P.ntok - 1;
            const float4 v = *reinterpret_cast<const float4*>(h + (size_t)nn * 512 + b * 32 + lane8 * 4);
            const QBlock q = quant_block8(v, P.terms);
            *reinterpret_cast<unsigned*>(sq + (2 * n) * 512 + b * 32 + lane8 * 4) = q.pk[0];
            if (lane8 == 0) sm[(2 * n) * 16 + b] = q.m[0];
            if (P.terms > 1) {
                *reinterpret_cast<unsigned*>(sq + (2 * n + 1) * 512 + b * 32 + lane8 * 4) = q.pk[1];
                if (lane8 == 0) sm[(2 * n + 1) * 16 + b] = q.m[1];
            }
        }
    }
    __syncthreads();
    const ExpertPtrs ep = P.experts[P.ids[p]];
    const uint8_t* wb[1] = {ep.down};
    PartEp e{P.part + (size_t)p * N * P.rows_down, P.rows_down, P.ntok};
    const int RS = 32 >> P.lrow_down;
    gemv_wg<TD, N, RPW, 1, 1>(wb, P.rowbytes_down, sq, sm, P.cols_down, P.ntok, P.rows_down, P.lrow_down, P.terms,
                              (int)blockIdx.x * (kWaves * RS * RPW), lds, e);
}

#define MOE_INST(GU, D, NAME, N, R)                                                                          \
    extern "C" __global__ __launch_bounds__(256) void moe_gu_##NAME##_n##N##_r##R(MoeParams p) { moe_gu<GU, N, R>(p); } \
    extern "C" __global__ __launch_bounds__(256) void moe_down_##NAME##_n##N##_r##R(MoeParams p) { moe_down<D, N, R>(p); }
#define MOE_ALL(GU, D, NAME)                                                                                 \
    MOE_INST(GU, D, NAME, 1, 1) MOE_INST(GU, D, NAME, 1, 2) MOE_INST(GU, D, NAME, 2, 1) MOE_INST(GU, D, NAME, 2, 2) \
    MOE_INST(GU, D, NAME, 4, 1) MOE_INST(GU, D, NAME, 4, 2) MOE_INST(GU, D, NAME, 8, 1) MOE_INST(GU, D, NAME, 8, 2)

MOE_ALL(PolIQ4_XS, PolQ4_K, iq4xs_q4k)    // UD-IQ4_XS trunk experts
MOE_ALL(PolQ5_K, PolQ5_K, q5k_q5k)        // MTP block experts
MOE_ALL(PolIQ2_XXS, PolIQ2_XS, iq2xxs_iq2xs)   // UD-IQ2_XXS trunk layers 0..23
MOE_ALL(PolIQ2_XS, PolIQ2_S, iq2xs_iq2s)       // layers 24..31
MOE_ALL(PolIQ2_S, PolIQ3_XXS, iq2s_iq3xxs)     // layers 32..39
MOE_ALL(PolIQ3_XXS, PolIQ3_S, iq3xxs_iq3s)     // UD-IQ3_XXS layers 0..23
MOE_ALL(PolIQ3_S, PolIQ4_XS, iq3s_iq4xs)       // UD-IQ3_XXS layers 32..39

// out[n][r] = sum_k wts[n][k] * part[owner(ids[n][k])][n][r], summed in selection order
extern "C" __global__ __launch_bounds__(256) void moe_combine(MoeParams P, int N) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (r >= P.rows_down) return;
    float acc = 0.f;
    for (int k = 0; k < 8; ++k) {
        const int o = owner_of(P.ids, n * 8 + k);
        acc += P.wts[n * 8 + k] * P.part[((size_t)o * N + n) * P.rows_down + r];
    }
    P.out[(size_t)n * P.rows_down + r] = acc;
}
