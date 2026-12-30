// Kernels around a window pass.
//   window_in     host inputs of any window pass: embedding rows (one stream per token, replicated to the HC streams here), engram rows, the table changes of the expert cache and its state.
//                 A shader copy, so the stream has no switch to the DMA engine and back in front of the window kernel.
//   round_verify  the verification of a fused sampled round, without penalties and for 1 <= top_k <= workers of the window pass: the decision and the draw of the general sampler (sampler.hip, mode 1), from candidate
//                 lists (small_sampler.h); or of copied drafts (RoundVerify::point). It also copies what the host needs from the window launch (control block, argmax, routing log) into the round's
//                 mail and publishes it with one flag store.
//   gdn_fold      the matrices S of the GDN blocks, which a window pass leaves behind as the factors of its tokens
#include <hip/hip_runtime.h>

#include "round_params.h"
#include "small_sampler.h"
#include "table_write.h"

using namespace maavo_rnd;
using namespace smp_math;

constexpr int kE = 2048, kHC = 4;
__shared__ int s_ok;
__shared__ small_smp::Lds s_l;

// grid barrier: monotone arrival counter, reset by the last workgroup to leave (as sampler.hip)
__device__ __forceinline__ bool gbar(Bar* b, unsigned target) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        int ok = 1;
        __hip_atomic_fetch_add(&b->cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        unsigned spins = 0;
        const u64 t0 = wall_clock64();
        while (__hip_atomic_load(&b->cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (((++spins) & 255u) == 0 && (__hip_atomic_load(&b->abort, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) || wall_clock64() - t0 > 3000000000ull)) {   // 30 s at 100 MHz
                __hip_atomic_store(&b->abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                ok = 0;
                break;
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return s_ok != 0;
}

extern "C" __global__ __launch_bounds__(256) void window_in(WindowIn A) {
    const int id = blockIdx.x * 256 + threadIdx.x, stride = gridDim.x * 256;
    for (int i = id; i < A.ntok * (kE / 4); i += stride) {
        const int n = i / (kE / 4), c = i % (kE / 4);
        const float4 v = reinterpret_cast<const float4*>(A.h_emb + (size_t)n * kE)[c];
#pragma unroll
        for (int s = 0; s < kHC; ++s) reinterpret_cast<float4*>(A.Hb + ((size_t)n * kHC + s) * kE)[c] = v;
    }
    for (int i = id; i < A.eng_words; i += stride) A.eng[i] = A.h_eng[i];
    for (int i = id; i < A.sched_words; i += stride) A.sched[i] = A.h_sched[i];
    write_table(A.table, A.ntable, id, stride);
}

extern "C" __global__ __launch_bounds__(256) void round_verify(RoundVerify A) {
    const int wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x, nr = A.k + 1;
    const maavo_smp::Prm& P = A.prm;
    // candidates of every row
    for (int r = 0; r < nr; ++r) {
        const float bound = small_smp::cand_bound(A.cand_v + r * A.parts, A.parts, P.top_k, t, &s_l);
        const int per = ((A.n_vocab >> 2) + nwg - 1) / nwg * 4, lo = min(A.n_vocab, wg * per), hi = min(A.n_vocab, lo + per);
        small_smp::cand_scan(A.z + (size_t)r * A.n_vocab, lo, hi, bound, t, A.cand + r);
    }
    if (!gbar(A.bar, nwg)) return;
    if (wg < nr) {
        // workgroup r: the outcome of the round if the acceptance chain stops at row r (r < k: rejected, residual draw; r = k: bonus draw)
        const int r = wg;
        const small_smp::Cut c = small_smp::cand_cut(A.cand + r, P, A.n_vocab, t, &s_l);
        int acc = 0, empty = 0, tok;
        if (r == A.k || A.point) {
            // A fixed draft is accepted when it is the token drawn from the row, with the draw of plain sampling: every token is then the one that plain sampling draws from these logits.
            const int h = small_smp::cand_draw(c.n, rng64(A.seed, A.index0 + (u64)r, 0), c.W, t, &s_l);
            tok = h >= 0 ? s_l.idx[h] : c.zarg;
            acc = r < A.k && tok == A.pt[r];
        } else {
            const maavo_smp::State q = A.qst[r];
            if (t == 0) {
                const int x = A.dtok[r], xr = A.drow[r];
                const u64 wp = elemw(A.z[(size_t)r * A.n_vocab + x], x, c.zmax, c.zarg, P.invT, P.min_p, c.kappa, P.tlast, 0);
                const u64 wq = elemw(q.z[xr], xr, q.zmax, q.zarg, q.invT, q.min_p, q.kappa, q.tlast, q.greedy);
                const double u = unit_double(rng64(A.seed, A.index0 + (u64)r, 2));
                acc = u * (double)wq * (double)c.W < (double)wp * (double)q.W;
            }
            // residual weights floor(max(0, P - Q) * 2^52) of the kept elements (the others have P = 0)
            __syncthreads();
            u64 w = 0;
            if (t < c.n && s_l.w[t]) {
                const int i = s_l.idx[t], row = A.inv_map ? A.inv_map[i] : i;
                const u64 wq = row >= 0 ? elemw(q.z[row], row, q.zmax, q.zarg, q.invT, q.min_p, q.kappa, q.tlast, q.greedy) : 0ull;
                const double d = (double)s_l.w[t] / (double)c.W - (wq ? (double)wq / (double)q.W : 0.0);
                w = d > 0.0 ? (u64)(d * 4503599627370496.0) : 0ull;
            }
            __syncthreads();
            s_l.w[t] = w;
            __syncthreads();
            const u64 W = small_smp::cand_mass(c.n, &s_l);
            const int h = small_smp::cand_draw(c.n, rng64(A.seed, A.index0 + (u64)r, 3), W, t, &s_l);
            tok = h >= 0 ? s_l.idx[h] : c.zarg;
            empty = W == 0;
        }
        if (t == 0) {
            A.bar->res[r][0] = acc;
            A.bar->res[r][1] = tok;
            A.bar->res[r][2] = empty;
            A.bar->res[r][3] = A.cand[r].n > (unsigned)kCandMax;
        }
    }
    {   // reply of the window launch, spread over the rest of the grid
        const int w0 = nr, g = wg - w0, ng = nwg - w0;
        if (g >= 0) {
            const unsigned* cs = reinterpret_cast<const unsigned*>(A.ctl);
            unsigned* cd = reinterpret_cast<unsigned*>(&A.mail->ctl);
            constexpr int nc = sizeof(maavo_pk::Ctl) / 4;
            for (int i = g * 256 + t; i < nc + A.route_ints; i += ng * 256) {
                if (i < nc) cd[i] = cs[i];
                else A.mail->routes[i - nc] = A.route_log[i - nc];
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");   // system scope: the host copies before the flag
    if (!gbar(A.bar, 2 * nwg)) return;
    if (wg == 0 && t == 0) {
        int m = 0, over = 0;
        for (int r = 0; r < nr; ++r) over |= A.bar->res[r][3];
        while (m < A.k && A.bar->res[m][0]) ++m;
        A.mail->accepted = m;
        A.mail->token = A.bar->res[m][1];
        A.mail->residual_empty = A.bar->res[m][2];
        A.mail->overflow = over;
        for (int r = 0; r < nr; ++r) { A.mail->tokens[r] = A.out_token[r]; A.cand[r].n = 0; }
        __hip_atomic_store(&A.mail->verify_tag, (u64)A.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (t == 0) {
        const unsigned old = __hip_atomic_fetch_add(&A.bar->exit, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (old == (unsigned)nwg - 1) {
            __hip_atomic_store(&A.bar->cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&A.bar->exit, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// A workgroup per head. The steps of a decode pass (decode_gdn.h, gdn_quarter): the same operations in the same order, so the same bits.
extern "C" __global__ __launch_bounds__(128) void gdn_fold(Fold A) {
#pragma clang fp contract(off)
    using namespace maavo_pk;
    __shared__ float s_key[kFactors][kGH], s_delta[kFactors][kGH], s_decay[kFactors];
    const int block = blockIdx.x / kNV, head = blockIdx.x % kNV, c = threadIdx.x, steps = A.to - A.from;
    for (int r = 0; r < steps; ++r) {
        const float* f = A.F + ((size_t)block * kFactors + (unsigned)(A.from + r) % kFactors) * kFSlot;
        s_key[r][c] = f[head % kKeyHeads * kGH + spread_at(c)];
        s_delta[r][c] = f[kFDelta + head * kGH + c];
        if (c == 0) s_decay[r] = f[kFDecay + head];
    }
    const int row = (head * kGH + c) * kGH;
    const float4* const in = reinterpret_cast<const float4*>(A.S + (size_t)block * kSSlot + row);
    float s[kGH];
#pragma unroll
    for (int i = 0; i < kGH; i += 4) {
        const float4 v = in[i / 4];
        s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w;
    }
    __syncthreads();
    for (int r = 0; r < steps; ++r) {
        const float delta = s_delta[r][c], decay = s_decay[r];
#pragma unroll
        for (int i = 0; i < kGH; ++i) s[i] = __builtin_fmaf(s_key[r][i], delta, s[i] * decay);
    }
    float4* const out = reinterpret_cast<float4*>(A.out_S + block * A.out_S_step + row);
#pragma unroll
    for (int i = 0; i < kGH; i += 4) out[i / 4] = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
    if (!A.out_conv) return;
    constexpr int kShare = kCSlot / (kNV * kGH);   // floats per thread
#pragma unroll
    for (int i = 0; i < kShare; ++i) {
        const int at = (head * kGH + c) * kShare + i;
        A.out_conv[block * A.out_conv_step + at] = A.conv[block * A.conv_step + at];
    }
}
