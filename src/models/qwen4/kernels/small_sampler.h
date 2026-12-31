// Exact top-k / top-p / min-p sampling of one logits row from a short candidate list. Same draws, same cutoff key, same integer weights as the general sampler (sampler.hip) for
// 1 <= top_k <= min(G, kMaxSmallK) without penalties:
//   * The maxima of G disjoint parts of the row are known (the output head computes them). Their top_k-th largest value is a lower bound of the row's top_k-th largest value, because
//     top_k different elements reach it. So the elements >= that bound contain every element the filters can keep.
//   * Every workgroup appends the elements of its slice that reach the bound to the list (cand_scan). After a grid barrier a single workgroup computes the cutoffs, the weights and
//     the draw over the list; the draw walks the kept elements in index order, as the general sampler does over the whole row.
//
// Functions of a workgroup of 256 threads; t: the thread. Every thread owns one list entry and goes over all of them, eight at a time so that their loads overlap. Entries past the end of the list
// are neutral.
#pragma once
#include "round_params.h"
#include "kernels/hip/sampler_math.h"

namespace small_smp {
using namespace smp_math;
using namespace maavo_rnd;

struct Lds {                      // of one row; overlay of the workgroup's scratch
    u64 w[kCandMax];
    float z[kCandMax];
    int idx[kCandMax];
    unsigned kk, kp;              // cutoff keys
    int hit;
    float thr;
};
constexpr int kStride = 8;
static_assert(kCandMax == 256);

// the top_k-th largest of the G maxima (top_k <= G <= 256)
__device__ __forceinline__ float cand_bound(const float* cand_v, int G, int top_k, int t, Lds* L) {
    const float v = t < G ? cand_v[t] : -INFINITY;
    __syncthreads();
    L->z[t] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < G; j += kStride) {
        float o[kStride];
#pragma unroll
        for (int k = 0; k < kStride; ++k) o[k] = L->z[j + k];
#pragma unroll
        for (int k = 0; k < kStride; ++k) rank += o[k] > v || (o[k] == v && j + k < t) ? 1 : 0;
    }
    if (t < G && rank == top_k - 1) L->thr = v;
    __syncthreads();
    return L->thr;
}

// slice [lo, hi) of the row (multiples of 4): appends the elements >= bound
__device__ __forceinline__ void cand_scan(const float* z, int lo, int hi, float bound, int t, CandList* C) {
    for (int i = lo + 4 * t; i < hi; i += 1024) {
        const float4 v4 = *reinterpret_cast<const float4*>(z + i);
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (vv[c] >= bound) {
                const unsigned s = __hip_atomic_fetch_add(&C->n, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (s < (unsigned)kCandMax) { C->idx[s] = i + c; C->z[s] = vv[c]; }
            }
        }
    }
}

// sum of the weights
__device__ __forceinline__ u64 cand_mass(int n, const Lds* L) {
    u64 W = 0;
    for (int j = 0; j < n; j += kStride) {
        u64 w[kStride];
#pragma unroll
        for (int k = 0; k < kStride; ++k) w[k] = L->w[j + k];
#pragma unroll
        for (int k = 0; k < kStride; ++k) W += w[k];
    }
    return W;
}

struct Cut { float zmax; int zarg; unsigned kappa; u64 W; int n; };

// cutoffs and weights; afterwards L->w / idx / z hold the list (w = 0: filtered out). n is clamped to kCandMax.
__device__ __forceinline__ Cut cand_cut(const CandList* C, const maavo_smp::Prm& P, int n_row, int t, Lds* L) {
    Cut r;
    r.n = min((int)C->n, kCandMax);
    const bool mine = t < r.n;
    const float zv = mine ? C->z[t] : -INFINITY;
    const int ix = mine ? C->idx[t] : 0x7fffffff;
    __syncthreads();
    L->z[t] = zv;
    L->idx[t] = ix;
    if (t == 0) { L->kk = 0; L->kp = 0; }
    __syncthreads();
    const unsigned key = fkey(zv);
    float zm = -INFINITY;
    int za = 0x7fffffff, ge = 0;
    for (int j = 0; j < r.n; j += kStride) {
        float o[kStride];
        int oi[kStride];
#pragma unroll
        for (int k = 0; k < kStride; ++k) { o[k] = L->z[j + k]; oi[k] = L->idx[j + k]; }
#pragma unroll
        for (int k = 0; k < kStride; ++k) {
            if (o[k] > zm || (o[k] == zm && oi[k] < za)) { zm = o[k]; za = oi[k]; }
            ge += j + k < r.n && fkey(o[k]) >= key ? 1 : 0;
        }
    }
    r.zmax = zm;
    r.zarg = za;
    if (P.top_k > 0 && P.top_k < n_row && mine && ge >= P.top_k) atomicMax(&L->kk, key);
    __syncthreads();
    unsigned kappa = L->kk;
    __syncthreads();
    if (P.top_p < 1.f) {
        const float dd = zv - zm;
        L->w[t] = mine && key >= kappa ? wgt(expf(P.tlast ? dd : dd * P.invT)) : 0ull;
        __syncthreads();
        u64 total = 0, F = 0;
        for (int j = 0; j < r.n; j += kStride) {
            u64 m[kStride];
            float o[kStride];
#pragma unroll
            for (int k = 0; k < kStride; ++k) { m[k] = L->w[j + k]; o[k] = L->z[j + k]; }
#pragma unroll
            for (int k = 0; k < kStride; ++k) { total += m[k]; F += fkey(o[k]) >= key ? m[k] : 0ull; }
        }
        const double tg = ceil((double)P.top_p * (double)total);
        const u64 tgt = tg < 1.0 ? 1ull : (tg >= (double)total ? total : (u64)tg);
        __syncthreads();
        if (mine && key >= kappa && F >= tgt) atomicMax(&L->kp, key);
        __syncthreads();
        kappa = max(kappa, L->kp);
        __syncthreads();
    }
    r.kappa = kappa;
    L->w[t] = mine ? elemw(zv, ix, zm, 0, P.invT, P.min_p, kappa, P.tlast, 0) : 0ull;
    __syncthreads();
    r.W = cand_mass(r.n, L);
    return r;
}

// list position of the element drawn by `rng` from the weights L->w (total W) in index order; -1: no mass
__device__ __forceinline__ int cand_draw(int n, u64 rng, u64 W, int t, Lds* L) {
    const u64 rr = mulhi64(rng, W);
    __syncthreads();
    if (t == 0) L->hit = -1;
    const u64 own = L->w[t];
    const int ix = L->idx[t];
    __syncthreads();
    u64 before = 0;
    for (int j = 0; j < n; j += kStride) {
        u64 w[kStride];
        int oi[kStride];
#pragma unroll
        for (int k = 0; k < kStride; ++k) { w[k] = L->w[j + k]; oi[k] = L->idx[j + k]; }
#pragma unroll
        for (int k = 0; k < kStride; ++k) before += oi[k] < ix ? w[k] : 0ull;
    }
    if (own && before <= rr && rr < before + own) L->hit = t;
    __syncthreads();
    const int h = L->hit;
    __syncthreads();
    return h;
}

} // namespace small_smp
