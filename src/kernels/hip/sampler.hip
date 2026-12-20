// GPU sampler (M5.3): temperature / top-k / top-p / min-p / penalties over a full-vocabulary logits row, seeded sampling, and the exact speculative
// rejection step. One cooperative launch (all workgroups co-resident, hand-written counter barrier like the window kernel's) evaluates the
// distribution of up to kMaxRows rows in parallel and then draws a token (mode 0) or runs a verify round (mode 1). The semantics are those of the CPU
// reference in src/core/sampling.h; every sum is an exact 64-bit integer sum, so the result does not depend on the reduction order.
//
// Stages (every workgroup executes the same barrier sequence; rows are split over groups of G = nwg / nrows workgroups):
//   0  zero the histograms, apply the penalties in place                         | barrier
//   1  per-slice maximum (lowest index on ties), optional copy of the row         | barrier
//   top-k (count radix select, 4 digit passes of 8 bits over the monotone float key) and top-p (mass radix select, 4 passes): each pass is a
//   histogram of the elements matching the digits chosen so far, a barrier, and a 256-bin suffix scan that every workgroup repeats
//   F  per-slice sum of the kept weights                                          | barrier
//   mode 0: the owner of the draw walks its slice.  mode 1: the acceptance chain (redundantly in every workgroup), then the residual pass
//   (mass of max(0, p - q)) | barrier | walk, or the bonus draw from p.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "sampler_params.h"

using namespace maavo_smp;
typedef unsigned long long u64;

#define SMP_AGENT __HIP_MEMORY_SCOPE_AGENT

// ---- RNG: must stay identical to src/core/sampling.h ----
__device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ u64 rng64(u64 seed, u64 index, u64 role) { return mix64(mix64(mix64(seed) ^ index) ^ role); }
__device__ __forceinline__ double unit_double(u64 r) { return (double)(r >> 11) * (1.0 / 9007199254740992.0); }
__device__ __forceinline__ u64 mulhi64(u64 a, u64 b) { return __umul64hi(a, b); }

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ u64 wgt(float e) { return (u64)(e * 17592186044416.0f); }   // 2^44

// kept weight of one element (0: not kept)
__device__ __forceinline__ u64 elemw(float zv, int idx, float zmax, int zarg, float invT, float min_p, unsigned kappa, int tlast, int greedy) {
    if (greedy) return idx == zarg ? 1ull : 0ull;
    if (fkey(zv) < kappa) return 0;
    const float dd = zv - zmax;
    const float a = dd * invT;
    if (min_p > 0.f && expf(tlast ? dd : a) < min_p) return 0;
    return wgt(expf(a));
}

// ---- grid barrier: monotone arrival counter (target = G x barriers passed), reset by the last workgroup to leave ----
__shared__ int s_ok;
struct Bar { Scr* s; unsigned target, G; };
__device__ __forceinline__ bool gbar(Bar& b) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    b.target += b.G;
    if (threadIdx.x == 0) {
        int ok = 1;
        __hip_atomic_fetch_add(&b.s->bar_cnt, 1u, __ATOMIC_RELAXED, SMP_AGENT);
        unsigned spins = 0;
        const u64 t0 = wall_clock64();
        while (__hip_atomic_load(&b.s->bar_cnt, __ATOMIC_RELAXED, SMP_AGENT) < b.target) {
            if (((++spins) & 255u) == 0) {
                if (__hip_atomic_load(&b.s->reply.abort, __ATOMIC_RELAXED, SMP_AGENT) || wall_clock64() - t0 > 3000000000ull) {   // 30 s at 100 MHz (see M37_BAR_TIMEOUT)
                    __hip_atomic_store(&b.s->reply.abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ok = 0;
                    break;
                }
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return s_ok != 0;
}
__device__ __forceinline__ void gexit(Bar& b) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(&b.s->bar_exit, 1u, __ATOMIC_RELAXED, SMP_AGENT);
        if (old == b.G - 1) {
            __hip_atomic_store(&b.s->bar_cnt, 0u, __ATOMIC_RELAXED, SMP_AGENT);
            __hip_atomic_store(&b.s->bar_exit, 0u, __ATOMIC_RELAXED, SMP_AGENT);
        }
    }
}

__device__ __forceinline__ void slice_of(int n, int g, int G, int& lo, int& hi) {
    const int q = ((n >> 2) + G - 1) / G;
    lo = min(n, g * q * 4);
    hi = min(n, lo + q * 4);
}

// ---- shared memory ----
struct SRow { float zmax; int zarg; unsigned kappa; u64 W; };
__shared__ SRow s_row[kMaxRows];
__shared__ unsigned l_cnt[kBins];
__shared__ u64 l_mass[kBins];
__shared__ u64 wave_sum[8];
__shared__ int s_dig;
__shared__ u64 s_above;
__shared__ float s_fv[8];
__shared__ int s_fi[8];
__shared__ u64 s_wp[kMaxRows], s_wq[kMaxRows], s_Wq[kMaxRows];
__shared__ int s_m, s_res, s_owner;
__shared__ u64 s_u64[kMaxRows * kMaxWg];
__shared__ u64 s_val;

// Each of the eight wave32s publishes one partial sum. Integer weights
// make the regrouping exact. Callers synchronize before reusing wave_sum.
template <bool suffix>
__device__ __forceinline__ u64 block_scan(u64 v, u64& total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const u64 other = suffix ? __shfl_down(v, off) : __shfl_up(v, off);
        if (suffix ? lane + off < 32 : lane >= off) v += other;
    }
    if (lane == (suffix ? 0 : 31)) wave_sum[wave] = v;
    __syncthreads();
    total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const u64 sum = wave_sum[w];
        total += sum;
        if (suffix ? w > wave : w < wave) v += sum;
    }
    return v;
}

__device__ __forceinline__ u64 block_sum_u64(u64 v) {
    u64 total;
    block_scan<false>(v, total);
    __syncthreads();
    return total;
}

// Radix select over the monotone float keys of one row slice. Returns the largest key kappa with F(kappa) >= target, where F counts the elements with
// key >= kappa (count select, target = top_k) or sums their filter mass (mass select, target = ceil(top_p x total mass), computed from the first pass).
// Only elements with key >= kres take part.
__device__ unsigned descent(const SmpArgs& A, Scr* S, Bar& B, bool& ok, int r, int g, int G, bool mass, unsigned kres, const float* zw, int n, float zmax, float invT, int tlast, int top_k,
                            float top_p) {
    const int t = threadIdx.x;
    unsigned pfx = 0;
    u64 tgt = (u64)top_k;
    int lo = 0, hi = 0;
    if (r >= 0) slice_of(n, g, G, lo, hi);
    for (int p = 0; p < 4; ++p) {
        l_cnt[t] = 0;
        l_mass[t] = 0;
        if (t == 0) { s_dig = 0; s_above = 0; }
        __syncthreads();
        if (r >= 0) {
            const int shl = 24 - 8 * p, shh = 32 - 8 * p;
            for (int i = lo + 4 * t; i < hi; i += 1024) {
                const float4 v4 = *reinterpret_cast<const float4*>(zw + i);
                const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const unsigned key = fkey(vv[c]);
                    if (key >= kres && (p == 0 || (key >> shh) == pfx)) {
                        const int bin = (key >> shl) & 255;
                        if (mass) {
                            const float dd = vv[c] - zmax;
                            atomicAdd(&l_mass[bin], wgt(expf(tlast ? dd : dd * invT)));
                        } else {
                            atomicAdd(&l_cnt[bin], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (r >= 0) {
            if (mass) { const u64 m = l_mass[t]; if (m) atomicAdd(&S->mass_hist[r][p][t], m); }
            else { const unsigned c = l_cnt[t]; if (c) atomicAdd(&S->cnt_hist[r][p][t], c); }
        }
        if (!gbar(B)) { ok = false; return 0; }
        if (r >= 0) {
            const u64 gv = mass ? __hip_atomic_load(&S->mass_hist[r][p][t], __ATOMIC_RELAXED, SMP_AGENT) : (u64)__hip_atomic_load(&S->cnt_hist[r][p][t], __ATOMIC_RELAXED, SMP_AGENT);
            u64 total;
            const u64 sx = block_scan<true>(gv, total), sn = sx - gv;
            if (mass && p == 0) {
                const double tg = ceil((double)top_p * (double)total);
                tgt = tg < 1.0 ? 1ull : (tg >= (double)total ? total : (u64)tg);
            }
            if (sx >= tgt && sn < tgt) { s_dig = t; s_above = sn; }
            __syncthreads();
            pfx = (pfx << 8) | (unsigned)s_dig;
            tgt -= s_above;
            __syncthreads();
        }
    }
    return pfx;
}

// walk over [lo, hi): the first element whose inclusive cumulative weight (starting at 0 at lo) exceeds rem; -1 if none
template <class WF>
__device__ __forceinline__ int walk_slice(int lo, int hi, u64 rem, WF wf) {
    const int t = threadIdx.x;
    const int sub = (hi - lo + 255) / 256;
    const int a = min(hi, lo + t * sub), b = min(hi, a + sub);
    u64 s = 0;
    for (int i = a; i < b; ++i) s += wf(i);
    u64 total;
    const u64 incl = block_scan<false>(s, total), excl = incl - s;
    if (t == 0) s_res = -1;
    __syncthreads();
    if (excl <= rem && rem < incl) {
        u64 cum = excl;
        for (int i = a; i < b; ++i) {
            cum += wf(i);
            if (cum > rem) { s_res = i; break; }
        }
    }
    __syncthreads();
    return s_res;
}

extern "C" __global__ __launch_bounds__(256) void smp_run(SmpArgs A) {
    Scr* S = A.scr;
    const int wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x;
    Bar B{S, 0, (unsigned)nwg};
    const int nr = A.nrows;
    const int G = nwg / nr;
    const int r = (wg / G < nr) ? wg / G : -1;
    const int g = wg % G;
    const Prm& P0 = A.prm;
    // M10.4: with per_row (mode 0) every row has its own parameters; P is this workgroup's row's set. The barrier sequence must be the same in every workgroup, so the stages
    // run when any row needs them and a row that does not discards their result.
    const bool per_row = A.mode == 0 && A.per_row;
    const Prm& P = per_row && r >= 0 ? A.rows[r].prm : P0;
    bool ok = true;

    // ---- stage 0: zero the histograms, penalties ----
    {
        const int gid = wg * 256 + t, stride = nwg * 256;
        for (int i = gid; i < kMaxRows * 4 * kBins; i += stride) {
            (&S->cnt_hist[0][0][0])[i] = 0;
            (&S->mass_hist[0][0][0])[i] = 0;
        }
        for (int q = 0; q < nr; ++q) {
            const RowDesc& R = A.rows[q];
            const Prm& Q = per_row ? R.prm : P0;
            if (!Q.has_pen) continue;
            for (int e = gid; e < R.n_ent; e += stride) {
                const Ent en = R.ent[e];
                float v = R.z[en.idx];
                if (Q.rep != 1.f) v = v <= 0.f ? v * Q.rep : v / Q.rep;
                v -= (float)en.count * Q.freq + (float)(en.count > 0) * Q.pres;
                R.z[en.idx] = v;
            }
        }
    }
    if (!gbar(B)) return;

    // ---- stage 1: slice maxima (+ copy) ----
    const RowDesc* RD = r >= 0 ? &A.rows[r] : nullptr;
    const int n = A.rows[0].n;
    if (r >= 0) {
        int lo, hi;
        slice_of(RD->n, g, G, lo, hi);
        float bv = -INFINITY;
        int bi = lo;
        for (int i = lo + 4 * t; i < hi; i += 1024) {
            const float4 v4 = *reinterpret_cast<const float4*>(RD->z + i);
            if (RD->zcopy) *reinterpret_cast<float4*>(RD->zcopy + i) = v4;
            if (v4.x > bv) { bv = v4.x; bi = i; }
            if (v4.y > bv) { bv = v4.y; bi = i + 1; }
            if (v4.z > bv) { bv = v4.z; bi = i + 2; }
            if (v4.w > bv) { bv = v4.w; bi = i + 3; }
        }
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(bv, m);
            const int oi = __shfl_xor(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((t & 31) == 0) { s_fv[t >> 5] = bv; s_fi[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float v = s_fv[0];
            int ix = s_fi[0];
            for (int w = 1; w < 8; ++w)
                if (s_fv[w] > v || (s_fv[w] == v && s_fi[w] < ix)) { v = s_fv[w]; ix = s_fi[w]; }
            S->pmax[r][g] = v;
            S->pidx[r][g] = ix;
        }
    }
    if (!gbar(B)) return;

    // ---- stage 2: row maxima ----
    if (t < 32 * nr) {
        const int q = t >> 5, lane = t & 31;
        float v = -INFINITY;
        int ix = 0x7fffffff;
        for (int c = lane; c < G; c += 32) {
            const float cv = S->pmax[q][c];
            const int ci = S->pidx[q][c];
            if (cv > v || (cv == v && ci < ix)) { v = cv; ix = ci; }
        }
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(v, m);
            const int oi = __shfl_xor(ix, m);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) { s_row[q].zmax = v; s_row[q].zarg = ix; s_row[q].kappa = 0; s_row[q].W = 1; }
    }
    __syncthreads();

    // working pointer of this row: the copy if there is one
    const float* zw = r >= 0 ? (RD->zcopy ? RD->zcopy : RD->z) : nullptr;
    const int greedy = P.greedy;
    // launch-wide decisions (the same in every workgroup)
    bool all_greedy = P0.greedy, any_k = P0.top_k > 0 && P0.top_k < n, any_p = P0.top_p < 1.f;
    if (per_row) {
        all_greedy = true;
        any_k = any_p = false;
        for (int q = 0; q < nr; ++q) {
            const Prm& Q = A.rows[q].prm;
            all_greedy = all_greedy && Q.greedy;
            any_k = any_k || (!Q.greedy && Q.top_k > 0 && Q.top_k < n);
            any_p = any_p || (!Q.greedy && Q.top_p < 1.f);
        }
    }

    if (!all_greedy) {
        // ---- top-k, top-p (the barrier sequence is the same for every workgroup) ----
        unsigned kappa_k = 0, kappa_p = 0;
        const float zmax = r >= 0 ? s_row[r].zmax : 0.f;
        if (any_k) {
            kappa_k = descent(A, S, B, ok, r, g, G, false, 0u, zw, n, zmax, P.invT, P.tlast, P.top_k, P.top_p);
            if (!ok) return;
            if (!(P.top_k > 0 && P.top_k < n)) kappa_k = 0;   // per_row: a row without top-k
        }
        if (any_p) {
            kappa_p = descent(A, S, B, ok, r, g, G, true, kappa_k, zw, n, zmax, P.invT, P.tlast, P.top_k, P.top_p);
            if (!ok) return;
            if (!(P.top_p < 1.f)) kappa_p = 0;   // per_row: a row without top-p
        }
        const unsigned kappa = max(kappa_k, kappa_p);
        if (r >= 0 && g == 0 && t == 0) S->kap[r] = kappa;   // published to every workgroup by the barrier of stage F

        // ---- stage F: sums of the kept weights ----
        if (r >= 0) {
            int lo, hi;
            slice_of(RD->n, g, G, lo, hi);
            u64 acc = 0;
            for (int i = lo + 4 * t; i < hi; i += 1024) {
                const float4 v4 = *reinterpret_cast<const float4*>(zw + i);
                acc += elemw(v4.x, i, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0);
                acc += elemw(v4.y, i + 1, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0);
                acc += elemw(v4.z, i + 2, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0);
                acc += elemw(v4.w, i + 3, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0);
            }
            const u64 tot = block_sum_u64(acc);
            if (t == 0) S->psum[r][g] = tot;
        } else {
            block_sum_u64(0);
        }
        if (!gbar(B)) return;
        for (int i = t; i < nr * kMaxWg; i += 256) {
            const int q = i / kMaxWg, c = i % kMaxWg;
            s_u64[i] = c < G ? S->psum[q][c] : 0;
        }
        __syncthreads();
        if (t < nr) {
            u64 w = 0;
            for (int c = 0; c < G; ++c) w += s_u64[t * kMaxWg + c];
            s_row[t].W = w;
            s_row[t].kappa = S->kap[t];
        }
        __syncthreads();
        // mode 1: the weights of the draft tokens under the target rows (each with its own cutoff) and under the draft distributions
        if (A.mode == 1 && t == 0) {
            for (int j = 0; j < A.k; ++j) {
                const int x = A.dtok[j];
                s_wp[j] = elemw(A.rows[j].z[x], x, s_row[j].zmax, s_row[j].zarg, P.invT, P.min_p, s_row[j].kappa, P.tlast, 0);
                const State* q = &A.qst[j];
                const int xr = A.drow[j];
                s_wq[j] = elemw(q->z[xr], xr, q->zmax, q->zarg, q->invT, q->min_p, q->kappa, q->tlast, q->greedy);
                s_Wq[j] = q->W;
            }
        }
        __syncthreads();
    }

    // ---- outputs ----
    if (A.mode == 0) {
        for (int q = 0; q < nr; ++q) {
            const RowDesc& R = A.rows[q];
            if (!R.sample) continue;
            if (r == q) {   // P is row q's parameter set here
                if (greedy || all_greedy) {
                    if (g == 0 && t == 0) {
                        const int row = s_row[q].zarg;
                        if (R.out_row) *R.out_row = row;
                        *R.out_tok = R.idmap ? R.idmap[row] : row;
                    }
                } else {
                    // owner of the draw
                    if (t == 0) {
                        const u64 rr = mulhi64(rng64(per_row ? R.seed : A.seed, R.rng_index, R.rng_role), s_row[q].W);
                        u64 cum = 0;
                        int own = G - 1;
                        u64 rem = rr;
                        for (int c = 0; c < G; ++c) {
                            const u64 sv = s_u64[q * kMaxWg + c];
                            if (cum + sv > rr) { own = c; rem = rr - cum; break; }
                            cum += sv;
                        }
                        s_owner = own;
                        s_val = rem;
                    }
                    __syncthreads();
                    if (g == s_owner) {
                        int lo, hi;
                        slice_of(R.n, g, G, lo, hi);
                        const float zmax = s_row[q].zmax;
                        const unsigned kappa = s_row[q].kappa;
                        const int idx = walk_slice(lo, hi, s_val, [&](int i) { return elemw(zw[i], i, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0); });
                        if (t == 0) {
                            const int row = idx >= 0 ? idx : s_row[q].zarg;   // idx < 0 cannot happen (rem < the slice sum)
                            if (R.out_row) *R.out_row = row;
                            *R.out_tok = R.idmap ? R.idmap[row] : row;
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (r >= 0 && g == 0 && t == 0 && RD->st) {
            State* st = RD->st;
            st->z = zw; st->n = RD->n; st->zarg = s_row[r].zarg; st->zmax = s_row[r].zmax; st->invT = P.invT; st->min_p = P.min_p;
            st->kappa = s_row[r].kappa; st->tlast = P.tlast; st->greedy = greedy; st->W = s_row[r].W;
        }
    } else {
        // ---- mode 1: acceptance chain, residual or bonus draw ----
        const int k = A.k;
        if (t == 0) {
            int m = 0;
            for (; m < k; ++m) {
                u64 wp, wq, Wp, Wq;
                if (greedy) {
                    wp = A.dtok[m] == s_row[m].zarg ? 1ull : 0ull;
                    Wp = 1;
                    const State* q = &A.qst[m];
                    wq = q->greedy ? (A.drow[m] == q->zarg ? 1ull : 0ull) : s_wq[m];
                    Wq = q->greedy ? 1ull : s_Wq[m];
                } else {
                    wp = s_wp[m]; Wp = s_row[m].W; wq = s_wq[m]; Wq = s_Wq[m];
                }
                const double u = unit_double(rng64(A.seed, A.index0 + (u64)m, 2));
                if (!(u * (double)wq * (double)Wp < (double)wp * (double)Wq)) break;
            }
            s_m = m;
        }
        __syncthreads();
        const int m = s_m;
        if (m == k) {
            // bonus: draw from the target row k (its partial sums come from stage F, or from its one-hot)
            const int q = k;
            if (r == q) {
                if (greedy) {
                    if (g == 0 && t == 0) { A.out[0] = m; A.out[1] = s_row[q].zarg; A.out[2] = 0; }
                } else {
                    if (t == 0) {
                        const u64 rr = mulhi64(rng64(A.seed, A.index0 + (u64)k, 0), s_row[q].W);
                        u64 cum = 0;
                        int own = G - 1;
                        u64 rem = rr;
                        for (int c = 0; c < G; ++c) {
                            const u64 sv = s_u64[q * kMaxWg + c];
                            if (cum + sv > rr) { own = c; rem = rr - cum; break; }
                            cum += sv;
                        }
                        s_owner = own;
                        s_val = rem;
                    }
                    __syncthreads();
                    if (g == s_owner) {
                        int lo, hi;
                        slice_of(A.rows[q].n, g, G, lo, hi);
                        const float zmax = s_row[q].zmax;
                        const unsigned kappa = s_row[q].kappa;
                        const float* zq = A.rows[q].z;
                        const int idx = walk_slice(lo, hi, s_val, [&](int i) { return elemw(zq[i], i, zmax, 0, P.invT, P.min_p, kappa, P.tlast, 0); });
                        if (t == 0) { A.out[0] = m; A.out[1] = idx >= 0 ? idx : s_row[q].zarg; A.out[2] = 0; }
                    }
                }
            }
        } else {
            // residual of row m: weights floor(max(0, P - Q) * 2^52) over the whole vocabulary, all workgroups
            const float* zp = A.rows[m].z;
            const State* qs = &A.qst[m];
            const float zmax = s_row[m].zmax;
            const int zarg = s_row[m].zarg;
            const unsigned kappa = s_row[m].kappa;
            const u64 Wp = greedy ? 1ull : s_row[m].W;
            auto rw = [&](int i) -> u64 {
                const u64 wp = elemw(zp[i], i, zmax, zarg, P.invT, P.min_p, kappa, P.tlast, greedy);
                if (wp == 0) return 0;
                u64 wq = 0;
                const int row = A.inv_map ? A.inv_map[i] : i;
                if (row >= 0) wq = elemw(qs->z[row], row, qs->zmax, qs->zarg, qs->invT, qs->min_p, qs->kappa, qs->tlast, qs->greedy);
                const double Pp = (double)wp / (double)Wp;
                const double Qq = wq ? (double)wq / (double)(qs->greedy ? 1ull : qs->W) : 0.0;
                const double d = Pp - Qq;
                return d > 0.0 ? (u64)(d * 4503599627370496.0) : 0ull;
            };
            int lo, hi;
            slice_of(A.rows[m].n, wg, nwg, lo, hi);
            u64 acc = 0;
            for (int i = lo + t; i < hi; i += 256) acc += rw(i);
            const u64 tot = block_sum_u64(acc);
            if (t == 0) S->rpart[wg] = tot;
            if (!gbar(B)) return;
            if (t == 0) {
                u64 R = 0;
                for (int c = 0; c < nwg; ++c) R += S->rpart[c];
                s_val = R;
            }
            __syncthreads();
            const u64 R = s_val;
            if (R == 0) {
                // not expected (the row was rejected although p and q agree to 2^-52): drawn from p, counted
                if (wg == 0 && t == 0) {
                    atomicAdd(&S->resid_empty, 1u);
                    A.out[0] = m; A.out[1] = zarg; A.out[2] = 1;
                }
            } else {
                if (t == 0) {
                    const u64 rr = mulhi64(rng64(A.seed, A.index0 + (u64)m, 3), R);
                    u64 cum = 0;
                    int own = nwg - 1;
                    u64 rem = rr;
                    for (int c = 0; c < nwg; ++c) {
                        const u64 sv = S->rpart[c];
                        if (cum + sv > rr) { own = c; rem = rr - cum; break; }
                        cum += sv;
                    }
                    s_owner = own;
                    s_val = rem;
                }
                __syncthreads();
                if (wg == s_owner) {
                    int lo2, hi2;
                    slice_of(A.rows[m].n, wg, nwg, lo2, hi2);
                    const int idx = walk_slice(lo2, hi2, s_val, rw);
                    if (t == 0) { A.out[0] = m; A.out[1] = idx >= 0 ? idx : zarg; A.out[2] = 0; }
                }
            }
        }
    }
    gexit(B);
}
