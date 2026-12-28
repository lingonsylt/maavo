// Exact top-k / top-p / min-p sampling of one logits row from a short candidate list (task V2). Same draws, same cutoff key, same integer weights as the general sampler
// (sampler.hip) for 1 <= top_k <= min(grid, kMaxSmallK) without penalties:
//   * The maxima of G disjoint parts of the row are known (the output head computes them). Their top_k-th largest value is a lower bound of the row's top_k-th largest value, because
//     top_k different elements reach it. So the elements >= that bound contain every element the filters can keep.
//   * Every workgroup appends the elements of its slice that reach the bound to the list (cand_scan). After a grid barrier a single workgroup computes the cutoffs, the weights and
//     the draw over the list; the draw walks the kept elements in index order, as the general sampler does over the whole row.
#pragma once
#include "round_params.h"
#include "kernels/hip/sampler_math.h"

namespace small_smp {
using namespace smp_math;
using namespace maavo_rnd;

struct Lds {                      // of one row; overlay of 256-thread workgroup scratch
    u64 w[kCandMax];
    float z[kCandMax];
    int idx[kCandMax];
    unsigned kk, kp;              // cutoff keys
    u64 W;
    int hit;
    float thr;
};

// the top_k-th largest of the G maxima (G <= 256, top_k <= G). Workgroup function; the result is in L->thr after the call.
__device__ __forceinline__ float cand_bound(const float* cand_v, int G, int top_k, Lds* L) {
    const int t = threadIdx.x;
    const float v = t < G ? cand_v[t] : 0.f;
    __syncthreads();
    if (t < G) L->z[t] = v;
    __syncthreads();
    if (t < G) {
        int rank = 0;
        for (int j = 0; j < G; ++j) { const float o = L->z[j]; rank += (o > v || (o == v && j < t)) ? 1 : 0; }
        if (rank == top_k - 1) L->thr = v;
    }
    __syncthreads();
    return L->thr;
}

// slice [lo, hi) of the row (multiples of 4): appends the elements >= bound; copy: optional copy of the slice
__device__ __forceinline__ void cand_scan(const float* z, float* copy, int lo, int hi, float bound, CandList* C) {
    for (int i = lo + 4 * (int)threadIdx.x; i < hi; i += 1024) {
        const float4 v4 = *reinterpret_cast<const float4*>(z + i);
        if (copy) *reinterpret_cast<float4*>(copy + i) = v4;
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

struct Cut { float zmax; int zarg; unsigned kappa; u64 W; int n; };

// cutoffs and weights; afterwards L->w / idx / z hold the list (w = 0: filtered out). n is clamped to kCandMax.
__device__ __forceinline__ Cut cand_cut(const CandList* C, const maavo_smp::Prm& P, int n_row, Lds* L) {
    const int t = threadIdx.x;
    Cut r;
    r.n = min((int)C->n, kCandMax);
    const float zv = t < r.n ? C->z[t] : -INFINITY;
    const int ix = t < r.n ? C->idx[t] : 0x7fffffff;
    __syncthreads();
    L->z[t] = zv;
    L->idx[t] = ix;
    if (t == 0) { L->kk = 0; L->kp = 0; }
    __syncthreads();
    const unsigned key = smp_math::fkey(zv);
    float zm = -INFINITY;
    int za = 0x7fffffff, ge = 0;
    for (int j = 0; j < r.n; ++j) {
        const float o = L->z[j];
        const int oi = L->idx[j];
        if (o > zm || (o == zm && oi < za)) { zm = o; za = oi; }
        ge += smp_math::fkey(o) >= key ? 1 : 0;
    }
    r.zmax = zm;
    r.zarg = za;
    if (P.top_k > 0 && P.top_k < n_row && t < r.n && ge >= P.top_k) atomicMax(&L->kk, key);
    __syncthreads();
    unsigned kappa = L->kk;
    __syncthreads();
    if (P.top_p < 1.f) {
        const float dd = zv - zm;
        L->w[t] = t < r.n && key >= kappa ? wgt(expf(P.tlast ? dd : dd * P.invT)) : 0ull;
        __syncthreads();
        u64 total = 0, F = 0;
        for (int j = 0; j < r.n; ++j) { const u64 m = L->w[j]; total += m; if (smp_math::fkey(L->z[j]) >= key) F += m; }
        const double tg = ceil((double)P.top_p * (double)total);
        const u64 tgt = tg < 1.0 ? 1ull : (tg >= (double)total ? total : (u64)tg);
        __syncthreads();
        if (t < r.n && key >= kappa && F >= tgt) atomicMax(&L->kp, key);
        __syncthreads();
        kappa = max(kappa, L->kp);
        __syncthreads();
    }
    r.kappa = kappa;
    L->w[t] = t < r.n ? elemw(zv, ix, zm, 0, P.invT, P.min_p, kappa, P.tlast, 0) : 0ull;
    __syncthreads();
    u64 W = 0;
    for (int j = 0; j < r.n; ++j) W += L->w[j];
    r.W = W;
    return r;
}

// list position of the element drawn by `rng` from the weights L->w (total W) in index order; -1: no mass
__device__ __forceinline__ int cand_draw(int n, u64 rng, u64 W, Lds* L) {
    const int t = threadIdx.x;
    const u64 rr = mulhi64(rng, W);
    __syncthreads();
    if (t == 0) L->hit = -1;
    __syncthreads();
    if (t < n) {
        const u64 w = L->w[t];
        const int ix = L->idx[t];
        u64 before = 0;
        for (int j = 0; j < n; ++j) if (L->idx[j] < ix) before += L->w[j];
        if (w && before <= rr && rr < before + w) L->hit = t;
    }
    __syncthreads();
    const int h = L->hit;
    __syncthreads();
    return h;
}

} // namespace small_smp
