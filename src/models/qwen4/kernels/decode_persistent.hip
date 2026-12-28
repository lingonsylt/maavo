// Persistent decode kernel (M3.2, decision D4): one launch per token. Every op of the per-op engine path
// (src/models/qwen4/engine/engine.cpp layer()) becomes a device-side phase over a fixed grid of co-resident workgroups;
// phases are separated by grid barriers only where a data dependency crosses workgroups. N = 1 token, two-term int8
// activations, F32 math as in the per-op path. All arithmetic is written to be bit-identical to the per-op kernels
// (same reduction orders, same expressions), so logits equal the per-op engine bit for bit.
//
// Phase list per layer (K_* in persistent_params.h):
//   [PLE1 PLE2]  A1A A2A  (G1 G2 G3 | Q1 Q2 [Q3 Q4] Q5 Q6)  A1F A2F  R GU DN
// A1 = hc down projection (the residual update of the previous half layer, RMSNorm and the activation quantization
// are done redundantly by every workgroup in its prologue); A2 = hc up projection + mix + quantization of the
// mixer input. The head is A1H A2H HEAD FIN. See docs/reports/task_m3.2_report.md.
#include "kernels/hip/iq_lds_init.h"
#include "kernels/hip/pk_quant.h"
#include "persistent_params.h"

using namespace maavo_dev;
using namespace maavo_pk;

typedef _Float16 f16;

#ifndef RPW_G1
#define RPW_G1 2
#endif
#ifndef RPW_G3
#define RPW_G3 1
#endif
#ifndef RPW_Q1
#define RPW_Q1 1
#endif
#ifndef RPW_R
#define RPW_R 1
#endif
#ifndef RPW_HEAD
#define RPW_HEAD 2
#endif
#ifndef RPW_GU
#define RPW_GU 1
#endif
#ifndef RPW_DN
#define RPW_DN 4
#endif

// M3.3 experiment switches (all off in the shipped configuration; see docs/reports/task_m3.3_report.md)
// M33_EXP: 1 conv epilogue off, 2 GEMV phases twice (timing), 3/4 per-tile timestamps, 5 touch next descriptor.
#ifndef M33_EXP
#define M33_EXP 0
#endif
#ifndef M33_PF
#define M33_PF 0          // cross-barrier prefetch of the next phase's first weights: 0 off, 1 before arrival, 2 while waiting at the barrier
#endif
#ifndef M33_PF_DEPTH
#define M33_PF_DEPTH 8
#endif
// M3.4 experiment switches (off in the shipped configuration; see docs/reports/task_m3.4_report.md)
// M34_EXP: 1 = extra timestamps at fixed points of the selected phase (layer 20, K_G3), slots 8.. of g_tprof (needs M33_EXP=3)
//          2 = s_icache_inv before every tile after the first of the selected phase (needs M33_EXP=3)
//          3 = s_icache_inv at the start of every phase (all workgroups)
#ifndef M34_EXP
#define M34_EXP 0
#endif
#define ICACHE_INV() asm volatile("s_icache_inv" ::: "memory")
#define AGENT __HIP_MEMORY_SCOPE_AGENT
#define SYSTEM __HIP_MEMORY_SCOPE_SYSTEM

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// block sum over the 256 threads, fixed order (identical to ops.hip block_sum); result on all threads.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < 8; ++i) r += sh[i];
    return r;
}
__device__ __forceinline__ int block_sum_i(int v, int* sh) {
    for (int m = 16; m > 0; m >>= 1) v += xs(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < 8; ++i) r += sh[i];
    return r;
}
// four independent block sums with one LDS round trip; each sum has exactly the order of block_sum.
__device__ __forceinline__ void block_sum4(float (&v)[4], float* sh /* >= 32 floats */) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float x = v[s];
        for (int m = 16; m > 0; m >>= 1) x += xs(x, m);
        v[s] = x;
    }
    __syncthreads();
    if (l == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) sh[s * 8 + w] = v[s];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float r = 0.f;
        for (int i = 0; i < 8; ++i) r += sh[s * 8 + i];
        v[s] = r;
    }
}

// ---------------------------------------------------------------------------------------------
// Grid barrier: arrival counter + generation flag (M0.2 spike, validated). Returns false after an abort.
struct Sync {
    Ctl* c;
    unsigned target, G, barriers;
    const struct PGlobal* pg;   // for the prefetch during the barrier wait
    int pf_il, pf_kind;         // phase to prefetch while waiting (pf_kind < 0: none)
};
__device__ __forceinline__ void prefetch_phase(const PGlobal* G, int il, int kind);
__shared__ int s_ok;
__shared__ int s_last;
__device__ __forceinline__ bool gsync(Sync& S) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    ++S.target;
    ++S.barriers;
    if (M33_PF == 2) {
        if (threadIdx.x == 0) s_last = __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT) == S.G - 1;
        __syncthreads();
        if (!s_last && S.pf_kind >= 0) prefetch_phase(S.pg, S.pf_il, S.pf_kind);
        if (threadIdx.x == 0) {
            int ok = 1;
            if (s_last) {
                __hip_atomic_store(&S.c->count, 0u, __ATOMIC_RELAXED, AGENT);
                __hip_atomic_store(&S.c->gen, S.target, __ATOMIC_RELEASE, AGENT);
            } else {
                unsigned spins = 0;
                const unsigned long long t0 = wall_clock64();
                while ((int)(__hip_atomic_load(&S.c->gen, __ATOMIC_RELAXED, AGENT) - S.target) < 0) {
                    if (((++spins) & 255u) == 0) {
                        if (__hip_atomic_load(&S.c->abort, __ATOMIC_RELAXED, AGENT) || wall_clock64() - t0 > 3000000000ull) {
                            __hip_atomic_store(&S.c->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                            ok = 0;
                            break;
                        }
                    }
                }
            }
            s_ok = ok;
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        return s_ok != 0;
    }
    if (threadIdx.x == 0) {
        int ok = 1;
        const unsigned old = __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT);
        if (old == S.G - 1) {
            __hip_atomic_store(&S.c->count, 0u, __ATOMIC_RELAXED, AGENT);
            __hip_atomic_store(&S.c->gen, S.target, __ATOMIC_RELEASE, AGENT);
        } else {
            unsigned spins = 0;
            const unsigned long long t0 = wall_clock64();
            while ((int)(__hip_atomic_load(&S.c->gen, __ATOMIC_RELAXED, AGENT) - S.target) < 0) {
                if (((++spins) & 255u) == 0) {
                    if (__hip_atomic_load(&S.c->abort, __ATOMIC_RELAXED, AGENT) || wall_clock64() - t0 > 3000000000ull) {
                        __hip_atomic_store(&S.c->abort, 1u, __ATOMIC_RELAXED, SYSTEM);
                        ok = 0;
                        break;
                    }
                }
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return s_ok != 0;
}

// ---------------------------------------------------------------------------------------------
// Static LDS. s_act is the per-phase scratch (A1: xq 16 KB + xm 4 KB; MoE down: h quantization; QSA attention ...).
__shared__ __attribute__((aligned(16))) char s_tab[8192];        // IQ lookup table of the current gate/up or down policy (largest: IQ2_S)
__shared__ __attribute__((aligned(16))) char s_act[21504];
__shared__ float s_red[64];
__shared__ float s_pv[256];
__shared__ int s_ids[8];
__shared__ float s_wr[8], s_wts[8];

// ---------------------------------------------------------------------------------------------
// Dense GEMV jobs
struct EpAny {
    float* y;
    int rows, mode;      // 0: y[row] = v   1: gdn conv epilogue (rows < 8192 -> u, else y)   2: head (logits + running max)
    const float* cw;
    float* cs;
    float* u;
    float* logits;
    mutable float bv;
    mutable int bi;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows) return;
        const float a = v[0];
        if (mode == 0) {
            y[row] = a;
        } else if (mode == 1) {
            if (row < 8192) {
                const float x = a;
                float* sc = cs + (size_t)row * 3;
                const float* wc = cw + (size_t)row * 4;
                const float s0 = sc[0], s1 = sc[1], s2 = sc[2];
                float sum = 0.f;
                sum += wc[0] * s0;
                sum += wc[1] * s1;
                sum += wc[2] * s2;
                sum += wc[3] * x;
                u[row] = silu_f(sum);
                sc[0] = s1;
                sc[1] = s2;
                sc[2] = x;
            } else {
                y[row] = a;
            }
        } else {
            if (logits) logits[row] = a;
            if (a > bv) { bv = a; bi = row; }
        }
    }
};

struct Job {
    const PLin* L;
    const int8_t* xq;
    const XMeta* xm;
    const float* xf;
    EpAny ep;
};
constexpr int kMaxJobs = 5;
__device__ __forceinline__ EpAny ep_plain(float* y, int rows) {
    EpAny e{};
    e.y = y; e.rows = rows; e.mode = 0;
    return e;
}
__device__ __forceinline__ Job mkjob(const PLin* L, const int8_t* xq, const XMeta* xm, const float* xf, float* y) {
    Job j{};
    j.L = L; j.xq = xq; j.xm = xm; j.xf = xf;
    j.ep = ep_plain(y, L->rows);
    return j;
}

template <class P>
__device__ __forceinline__ int lrow_of(int cols) {
    const int lanes = (cols / P::BE) * P::LPB;
    return lanes >= 32 ? 5 : lanes >= 16 ? 4 : lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}
// rows per tile of a dense job (8 waves)
template <class P>
__device__ __forceinline__ int rpt_of(int cols, int rpw) { return 8 * (32 >> lrow_of<P>(cols)) * rpw; }
__device__ __forceinline__ int job_rpt(const PLin& L, int rpw) {
    switch (L.type) {
        case 0: return rpt_of<PolQ8_0>(L.cols, rpw);
        case 1: return rpt_of<PolQ5_K>(L.cols, rpw);
        case 2: return rpt_of<PolQ6_K>(L.cols, rpw);
        case 3: return rpt_of<PolIQ4_XS>(L.cols, rpw);
        case 4: return rpt_of<PolQ4_K>(L.cols, rpw);
        default: return 8;   // F32 / BF16: one wave per row
    }
}

template <class P, int RPW>
__device__ __forceinline__ void tile_q(const Job& jb, int tile) {
    const PLin L = *jb.L;
    const int ll = lrow_of<P>(L.cols);
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const size_t rb = (size_t)(L.cols / P::BE) * P::BB;
    gemv_wg<P, 1, RPW, 1, 1>(wb, rb, jb.xq, jb.xm, L.cols, 1, L.rows, ll, 2, tile * (8 * (32 >> ll) * RPW), nullptr, jb.ep);
}
// Epilogues specialised per mode (M3.3): the generic EpAny keeps ~14 live values and a mode switch in the tile loop.
struct EpPlain {
    float* y;
    int rows;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row < rows) y[row] = v[0];
    }
};
struct EpConv {   // gdn: rows < 8192 -> causal conv + silu into u, the rest plain
    float* y; int rows; const float* cw; float* cs; float* u;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows) return;
        const float x = v[0];
        if (row < 8192) {
            float* sc = cs + (size_t)row * 3;
            const float* wc = cw + (size_t)row * 4;
            const float s0 = sc[0], s1 = sc[1], s2 = sc[2];
            float sum = 0.f;
            sum += wc[0] * s0;
            sum += wc[1] * s1;
            sum += wc[2] * s2;
            sum += wc[3] * x;
            u[row] = silu_f(sum);
            sc[0] = s1;
            sc[1] = s2;
            sc[2] = x;
        } else {
            y[row] = x;
        }
    }
};
struct EpHd {   // head: logits (optional) + running max
    float* logits; int rows; mutable float bv; mutable int bi;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row >= rows) return;
        const float a = v[0];
        if (logits) logits[row] = a;
        if (a > bv) { bv = a; bi = row; }
    }
};
__device__ unsigned long long* g_tprof = nullptr;   // M33_EXP == 3: per-tile timestamps [wg][tile][start, end] of the selected phase
__device__ int g_tsel = 0;
#define M34_STAMP(slot) do { if (M34_EXP == 1 && g_tsel && g_tprof && threadIdx.x == 0) g_tprof[((size_t)blockIdx.x * 32 + 8 + (slot)) * 2] = wall_clock64(); } while (0)
template <class P, int RPW, class Ep>
__device__ __forceinline__ void tiles_ep(const PLin L, const int8_t* xq, const XMeta* xm, Ep& ep, int first_local, int end_local, int step) {
    const int ll = lrow_of<P>(L.cols);
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const size_t rb = (size_t)(L.cols / P::BE) * P::BB;
    const int rpt = 8 * (32 >> ll) * RPW;
    int ti = 0;
    for (int t = first_local; t < end_local; t += step, ++ti) {
        if (M34_EXP == 2 && g_tsel && ti > 0) ICACHE_INV();
        if (ti == 0) M34_STAMP(4);
        if ((M33_EXP == 3 || M33_EXP == 4) && g_tsel && g_tprof && threadIdx.x == 0 && ti < 32) g_tprof[((size_t)blockIdx.x * 32 + ti) * 2] = wall_clock64();
        gemv_wg<P, 1, RPW, 1, 1>(wb, rb, xq, xm, L.cols, 1, L.rows, ll, 2, t * rpt, nullptr, ep);
        if ((M33_EXP == 3 || M33_EXP == 4) && g_tsel && g_tprof) {
            __syncthreads();
            if (threadIdx.x == 0 && ti < 32) g_tprof[((size_t)blockIdx.x * 32 + ti) * 2 + 1] = wall_clock64();
        }
    }
}
template <int RPW, class Ep>
__device__ __forceinline__ void tiles_type(const PLin L, const int8_t* xq, const XMeta* xm, Ep& ep, int first_local, int end_local, int step) {
    switch (L.type) {
        case 0: tiles_ep<PolQ8_0, RPW>(L, xq, xm, ep, first_local, end_local, step); break;
        case 1: tiles_ep<PolQ5_K, RPW>(L, xq, xm, ep, first_local, end_local, step); break;
        case 2: tiles_ep<PolQ6_K, RPW>(L, xq, xm, ep, first_local, end_local, step); break;
        case 3: tiles_ep<PolIQ4_XS, RPW>(L, xq, xm, ep, first_local, end_local, step); break;
        default: tiles_ep<PolQ4_K, RPW>(L, xq, xm, ep, first_local, end_local, step); break;
    }
}

template <int RPW>
__device__ __forceinline__ void do_tile(const Job& jb, int tile) {
    const PLin& L = *jb.L;
    switch (L.type) {
        case 0: tile_q<PolQ8_0, RPW>(jb, tile); break;
        case 1: tile_q<PolQ5_K, RPW>(jb, tile); break;
        case 2: tile_q<PolQ6_K, RPW>(jb, tile); break;
        case 3: tile_q<PolIQ4_XS, RPW>(jb, tile); break;
        case 4: tile_q<PolQ4_K, RPW>(jb, tile); break;
        case kF32: {
            const int row = tile * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
            if (row < L.rows) {
                const float* wr = (const float*)L.w + (size_t)row * L.cols;
                float acc = 0.f;
                for (int c = lane * 4; c < L.cols; c += 128) {
                    const float4 a = *reinterpret_cast<const float4*>(wr + c);
                    const float4 b = *reinterpret_cast<const float4*>(jb.xf + c);
                    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                for (int m = 16; m > 0; m >>= 1) acc += xs(acc, m);
                if (lane == 0) jb.ep.y[row] = acc;
            }
            break;
        }
        case kBF16: {
            const int row = tile * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
            if (row < L.rows) {
                const uint16_t* wr = (const uint16_t*)L.w + (size_t)row * L.cols;
                float acc = 0.f;
                for (int c = lane * 8; c < L.cols; c += 256) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(wr + c);
                    const unsigned rw[4] = {raw.x, raw.y, raw.z, raw.w};
                    float p = 0.f;
                    for (int k = 0; k < 4; ++k) {
                        const float w0 = __uint_as_float(rw[k] << 16);
                        const float w1 = __uint_as_float(rw[k] & 0xFFFF0000u);
                        p += w0 * jb.xf[c + 2 * k] + w1 * jb.xf[c + 2 * k + 1];
                    }
                    acc += p;
                }
                for (int m = 16; m > 0; m >>= 1) acc += xs(acc, m);
                if (lane == 0) jb.ep.y[row] = acc;
            }
            break;
        }
        default: break;
    }
}

// Jobs of a phase kind, rebuilt on demand (keeps them out of the live registers of the phase bodies).
__device__ __forceinline__ int n_jobs(int kind) {
    switch (kind) {
        case K_PLE1: return 2;
        case K_A1A: case K_A1F: case K_A1H: return 1;
        case K_G1: return 2;
        case K_G3: case K_Q6: return 1;
        case K_Q1: return 5;
        case K_R: return 3;
        case K_DN: return 1;
        case K_HEAD: return 1;
        default: return 0;
    }
}
__device__ __forceinline__ int kind_rpw(int kind) {
    switch (kind) {
        case K_G1: return RPW_G1;
        case K_G3: case K_Q6: return RPW_G3;
        case K_Q1: return RPW_Q1;
        case K_R: return RPW_R;
        case K_HEAD: return RPW_HEAD;
        default: return 1;
    }
}
__device__ __forceinline__ Job get_job(const PGlobal* G, const PLayer* Ly, int kind, int q, int want_logits) {
    int8_t* const act_q = reinterpret_cast<int8_t*>(s_act);
    XMeta* const act_m = reinterpret_cast<XMeta*>(s_act + 16384);
    const XMeta* const xma = reinterpret_cast<const XMeta*>(G->xm_a);
    switch (kind) {
        case K_PLE1: {
            float* Eg = reinterpret_cast<float*>(s_act);
            return q == 0 ? mkjob(&Ly->ple_key, nullptr, nullptr, Eg, G->ple_key_out) : mkjob(&Ly->ple_value, nullptr, nullptr, Eg, G->ple_val_out);
        }
        case K_A1A: return mkjob(&Ly->hc_attn.down, act_q, act_m, nullptr, G->zb);
        case K_A1F: return mkjob(&Ly->hc_ffn.down, act_q, act_m, nullptr, G->zb + 272);
        case K_A1H: return mkjob(&G->head_hc.down, act_q, act_m, nullptr, G->zb + 2 * 272);
        case K_G1: {
            if (q == 0) {
                Job j = mkjob(&Ly->qkvz, G->xq_a, xma, nullptr, G->qkvz);
                j.ep.mode = 1;
                j.ep.cw = Ly->conv1d;
                j.ep.cs = Ly->gdn_conv;
                j.ep.u = G->u;
                return j;
            }
            return mkjob(&Ly->beta_alpha, G->xq_a, xma, nullptr, G->ba);
        }
        case K_G3: return mkjob(&Ly->ssm_out, G->xq_og, reinterpret_cast<const XMeta*>(G->xm_og), nullptr, G->ybuf);
        case K_Q6: return mkjob(&Ly->o, G->xq_O, reinterpret_cast<const XMeta*>(G->xm_O), nullptr, G->ybuf);
        case K_Q1:
            switch (q) {
                case 0: return mkjob(&Ly->q, G->xq_a, xma, nullptr, G->Qf);
                case 1: return mkjob(&Ly->k, G->xq_a, xma, nullptr, G->Kp);
                case 2: return mkjob(&Ly->v, G->xq_a, xma, nullptr, G->Vp);
                case 3: return mkjob(&Ly->idx_k, nullptr, nullptr, G->a_f32, G->Ik);
                default: return mkjob(&Ly->idx_q, nullptr, nullptr, G->a_f32, G->Iq);
            }
        case K_R:
            switch (q) {
                case 0: return mkjob(&Ly->router, nullptr, nullptr, G->a_f32, G->rlog);
                case 1: return mkjob(&Ly->sh_gate, G->xq_a, xma, nullptr, G->shg);
                default: return mkjob(&Ly->sh_up, G->xq_a, xma, nullptr, G->shu);
            }
        case K_DN:
            return mkjob(&Ly->sh_down, reinterpret_cast<const int8_t*>(s_act + 11264), reinterpret_cast<const XMeta*>(s_act + 12288), nullptr, G->shout);
        default: {   // K_HEAD
            Job j = mkjob(&G->output, G->xq_a, xma, nullptr, nullptr);
            j.ep.mode = 2;
            j.ep.logits = want_logits ? G->logits : nullptr;
            return j;
        }
    }
}

// Tiles of one job. The job (type, pointers, epilogue) is resolved once per phase and the weight type is switched outside
// the tile loop, so the loop body is only the GEMV tile (M3.3: re-resolving per tile cost ~1.2 us per tile on the head).
template <int RPW>
__device__ __forceinline__ void job_tiles(const Job& jb, float& bv, int& bi, int first_local, int end_local, int step) {
    const PLin L = *jb.L;
    if (L.type == kF32 || L.type == kBF16) {
        for (int t = first_local; t < end_local; t += step) do_tile<RPW>(jb, t);
        return;
    }
    const int8_t* const xq = jb.xq;
    const XMeta* const xm = jb.xm;
    if (jb.ep.mode == 0 || (M33_EXP == 1 && jb.ep.mode == 1)) {
        EpPlain ep{jb.ep.y, jb.ep.rows};
        tiles_type<RPW>(L, xq, xm, ep, first_local, end_local, step);
    } else if (jb.ep.mode == 1) {
        EpConv ep{jb.ep.y, jb.ep.rows, jb.ep.cw, jb.ep.cs, jb.ep.u};
        tiles_type<RPW>(L, xq, xm, ep, first_local, end_local, step);
    } else {
        EpHd ep{jb.ep.logits, jb.ep.rows, bv, bi};
        tiles_type<RPW>(L, xq, xm, ep, first_local, end_local, step);
        bv = ep.bv;
        bi = ep.bi;
    }
}

// Runs all tiles of the jobs of a phase kind, round-robin over the workgroups. bv/bi: running max of the head mode.
template <int RPW>
__device__ __forceinline__ void run_jobs_t(const PGlobal* G, const PLayer* Ly, int kind, int want_logits, float& bv, int& bi) {
    const int nj = n_jobs(kind);
    int cum[kMaxJobs + 1];
    cum[0] = 0;
#pragma unroll
    for (int q = 0; q < kMaxJobs; ++q) {
        int nt = 0;
        if (q < nj) {
            const PLin* L = get_job(G, Ly, kind, q, 0).L;
            const int r = job_rpt(*L, RPW);
            nt = (L->rows + r - 1) / r;
        }
        cum[q + 1] = cum[q] + nt;
    }
    int tile = blockIdx.x;   // next global tile of this workgroup
    M34_STAMP(3);
#pragma unroll
    for (int q = 0; q < kMaxJobs; ++q) {
        if (q < nj && tile < cum[q + 1]) {
            Job jb = get_job(G, Ly, kind, q, want_logits);
            const int first = tile - cum[q], end = cum[q + 1] - cum[q];
            job_tiles<RPW>(jb, bv, bi, first, end, gridDim.x);
            // number of tiles done: ceil((end - first) / grid); next global tile
            const int n = (end - first + (int)gridDim.x - 1) / (int)gridDim.x;
            tile += n * gridDim.x;
        }
    }
}
__device__ __forceinline__ void run_jobs(const PGlobal* G, const PLayer* Ly, int kind, int want_logits, float& bv, int& bi) {
    if (n_jobs(kind) == 0) return;
    if (kind_rpw(kind) == 2) run_jobs_t<2>(G, Ly, kind, want_logits, bv, bi);
    else run_jobs_t<1>(G, Ly, kind, want_logits, bv, bi);
}

// ---------------------------------------------------------------------------------------------
// hyper-connection helpers
// Loads stream s of the residual (this thread: elements t + 256 m, m < 8) and applies the pending update of the previous
// half layer: 1 = hc_combine with the mixer output, 2 = moe_finish with the routed + shared expert output.
__device__ __forceinline__ void load_stream(const PGlobal* G, int pend, float sg, const float* Hsrc, int s, float (&h)[8]) {
    const int t = threadIdx.x;
    if (pend == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) h[m] = Hsrc[s * kE + t + 256 * m];
    } else if (pend == 1) {
        const float wgt = sigm(G->zb[256 + s] * 0.25f) * 2.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i = t + 256 * m;
            h[m] = G->ybuf[i] * wgt + Hsrc[s * kE + i];
        }
    } else {
        const float wgt = sigm(G->zb[272 + 256 + s] * 0.25f) * 2.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i = t + 256 * m;
            const float y = G->routed[i] + G->shout[i] * sg;
            h[m] = y * wgt + Hsrc[s * kE + i];
        }
    }
}
// sigmoid of the shared-expert gate of layer `Lp` (moe_finish): d = gate_w . a
__device__ __forceinline__ float shared_gate(const PGlobal* G, const PLayer* Lp) {
    float d = 0.f;
    for (int i = threadIdx.x; i < kE; i += 256) d += Lp->shexp_gate[i] * G->a_f32[i];
    d = block_sum(d, s_red);
    return sigm(d);
}

// A2 up projection: virtual rows r = s * 32 + i of one 32-channel tile -> matrix row s * 2048 + i0 + i
struct UpRemap {
    int i0;
    __device__ __forceinline__ int operator()(int r) const { return (r >> 5) * kE + i0 + (r & 31); }
};
struct EpGate {
    float* gl;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { gl[row] = v[0]; }
};
template <class P, int RPW>
__device__ __forceinline__ void up_tile(const PLin& L, int i0, const int8_t* xq, const XMeta* xm, float* gl) {
    const int ll = lrow_of<P>(L.cols);
    const uint8_t* wb[1] = {(const uint8_t*)L.w};
    const size_t rb = (size_t)(L.cols / P::BE) * P::BB;
    gemv_wg<P, 1, RPW, 1, 1>(wb, rb, xq, xm, L.cols, 1, 128, ll, 2, 0, nullptr, EpGate{gl}, UpRemap{i0});
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet step of one V head (spec 3.5). 128 active threads (one per state row); all 256 take part in the block sums.
__device__ __forceinline__ void gdn_head(const PGlobal* G, const PLayer& Ly, int j, float* qs, float* ks, float* sh) {
    constexpr int D = 128;
    const int t = threadIdx.x, c = t & 127, kh = j & 15;
    const bool act = t < 128;
    const float beta = sigm(G->ba[j]);
    const float alpha = G->ba[kNV + j] + Ly.dt[j];
    const float sp = alpha > 20.f ? alpha : log1pf(expf(alpha));
    const float gdec = sp * Ly.A[j];
    const float qv = act ? G->u[kh * D + c] : 0.f, kv = act ? G->u[2048 + kh * D + c] : 0.f, vc = act ? G->u[4096 + j * D + c] : 0.f;
    const float sq = block_sum(qv * qv, sh);
    const float sk = block_sum(kv * kv, sh);
    const float eps = G->rms_eps;
    const float l2eps = eps / (float)D;
    const float isq = 1.0f / sqrtf((float)D);
    if (act) {
        qs[c] = qv * (1.0f / sqrtf(sq / (float)D + l2eps)) * isq;
        ks[c] = kv * (1.0f / sqrtf(sk / (float)D + l2eps)) * isq;
    }
    __syncthreads();
    float out = 0.f;
    if (act) {
        float* row = Ly.gdn_S + ((size_t)j * D + c) * D;
        const float decay = expf(gdec);
        // Two passes over the row (second read hits L1/L2) to keep the register footprint small. Per element the
        // arithmetic is the same as the per-op gdn_step: r = row*decay; sum += r*k; r += k*delta; out += r*q.
        // explicit fma: the per-op gdn_step contracts sum += r*k, r += k*delta, out += r*q
        float sum = 0.f;
#pragma unroll 4
        for (int i = 0; i < D; i += 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(row + i);
            sum = __builtin_fmaf(v4.x * decay, ks[i], sum);
            sum = __builtin_fmaf(v4.y * decay, ks[i + 1], sum);
            sum = __builtin_fmaf(v4.z * decay, ks[i + 2], sum);
            sum = __builtin_fmaf(v4.w * decay, ks[i + 3], sum);
        }
        const float delta = (vc - sum) * beta;
#pragma unroll 4
        for (int i = 0; i < D; i += 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(row + i);
            const float r0 = __builtin_fmaf(ks[i], delta, v4.x * decay);
            const float r1 = __builtin_fmaf(ks[i + 1], delta, v4.y * decay);
            const float r2 = __builtin_fmaf(ks[i + 2], delta, v4.z * decay);
            const float r3 = __builtin_fmaf(ks[i + 3], delta, v4.w * decay);
            out = __builtin_fmaf(r0, qs[i], out);
            out = __builtin_fmaf(r1, qs[i + 1], out);
            out = __builtin_fmaf(r2, qs[i + 2], out);
            out = __builtin_fmaf(r3, qs[i + 3], out);
            *reinterpret_cast<float4*>(row + i) = make_float4(r0, r1, r2, r3);
        }
        out *= isq;
    }
    const float so = block_sum(out * out, sh);
    const float nsc = 1.0f / sqrtf(so / (float)D + eps);
    if (t < 128) {   // waves 0..3 hold the four 32-blocks of the head output
        const float z = G->qkvz[8192 + j * D + c];
        const float o = (out * nsc * Ly.ssm_norm[c]) * sigm(z);
        const QW q = quant_wave(o);
        put_q(G->xq_og, (XMeta*)G->xm_og, 4096, j * D + c, j * 4 + (t >> 5), q);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// QSA pieces (spec 3.6)
__device__ __forceinline__ float rms_block(float v, float w, int n, float eps, float* sh) {
    const float sq = block_sum(v * v, sh);
    return v * (1.0f / sqrtf(sq / (float)n + eps)) * w;
}
__device__ __forceinline__ void rope_lds(float* xs, int n_rot, int pos, float theta_scale) {
    const int t = threadIdx.x;
    if (t < n_rot / 2) {
        float theta = (float)pos;
        for (int k = 0; k < t; ++k) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = xs[t], x1 = xs[t + n_rot / 2];
        xs[t] = x0 * cs - x1 * sn;
        xs[t + n_rot / 2] = x0 * sn + x1 * cs;
    }
}
// task b of 24: 0..15 q heads, 16..17 kv groups, 18..21 indexer q heads, 22 raw indexer key, 23 pooled key (when due)
__device__ __forceinline__ void qsa_prep_task(const PGlobal* G, const PLayer& Ly, int b, int pos, float* xs, float* sh) {
    const int t = threadIdx.x;
    const float eps = G->rms_eps, ts = G->theta_scale;
    const int n_rot = G->n_rot;
    if (b < 16) {
        const float v = G->Qf[b * 512 + t];
        xs[t] = rms_block(v, Ly.q_norm[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos, ts);
        __syncthreads();
        G->Qn[b * 256 + t] = xs[t];
    } else if (b < 18) {
        const int g = b - 16;
        const float v = G->Kp[g * 256 + t];
        xs[t] = rms_block(v, Ly.k_norm[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos, ts);
        __syncthreads();
        Ly.Kc[(size_t)pos * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)xs[t]);
        Ly.Vc[(size_t)pos * 512 + g * 256 + t] = __builtin_bit_cast(uint16_t, (f16)G->Vp[g * 256 + t]);
    } else if (b < 22) {
        const int h = b - 18;
        const float v = t < 128 ? G->Iq[h * 128 + t] : 0.f;
        const float y = rms_block(v, t < 128 ? Ly.idx_q_norm[t] : 0.f, 128, eps, sh);
        xs[t] = y;
        __syncthreads();
        rope_lds(xs, n_rot, pos, ts);
        __syncthreads();
        if (t < 128) G->IQn[h * 128 + t] = xs[t];
    } else if (b == 22) {
        if (t < 128) Ly.idxraw[(size_t)pos * 128 + t] = __builtin_bit_cast(uint16_t, (f16)G->Ik[t]);
    } else {
        // pooled key of the block completed by token pos (pos % 4 == 3): the current token's raw key is read from Ik (rounded
        // to F16 like the stored one) because the same phase writes idxraw
        const int blk = pos >> 2;
        const f16* r0 = reinterpret_cast<const f16*>(Ly.idxraw) + (size_t)(blk * 4) * 128;
        float s = 0.f, m = 0.f;
        if (t < 128) {
            s = (float)r0[t];
            s = s + (float)r0[128 + t];
            s = s + (float)r0[256 + t];
            s = s + (float)(f16)G->Ik[t];
            m = s * 0.25f;
        }
        xs[t] = rms_block(m, t < 128 ? Ly.idx_k_norm[t] : 0.f, 128, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, blk * 4, ts);
        __syncthreads();
        if (t < 128) reinterpret_cast<f16*>(Ly.pooled)[(size_t)blk * 128 + t] = (f16)xs[t];
    }
    __syncthreads();
}

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int scan_incl256(int* s, int v) {
    const int t = threadIdx.x;
    __syncthreads();
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int add = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += add;
        __syncthreads();
    }
    return s[t];
}
// top-`top` blocks by score (descending, ties -> lower index); sel ascending. Same selection as qsa_topk (1024 threads).
__device__ __forceinline__ void qsa_topk_wg(const float* scores, int nv, int top, int* sel, int* nsel, int* s_a, int* ish) {
    const int t = threadIdx.x;
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int c = 0;
        for (int b = t; b < nv; b += 256) c += fkey(scores[b]) >= cand ? 1 : 0;
        const int tot = block_sum_i(c, ish);
        if (tot >= top) thr = cand;
    }
    int cg = 0;
    for (int b = t; b < nv; b += 256) cg += fkey(scores[b]) > thr ? 1 : 0;
    const int cgt = block_sum_i(cg, ish);
    const int ties_needed = top - cgt;
    int base = 0, tie_base = 0;
    for (int start = 0; start < nv; start += 256) {
        const int b = start + t;
        const bool valid = b < nv;
        const unsigned k = valid ? fkey(scores[b]) : 0u;
        const int gt = valid && k > thr, eq = valid && k == thr;
        const int ie = scan_incl256(s_a, eq);
        const int tot_eq = s_a[255];
        const int rank = tie_base + ie - eq;
        const int f = gt || (eq && rank < ties_needed);
        const int is = scan_incl256(s_a, f);
        const int tot_sel = s_a[255];
        if (f) sel[base + is - f] = b;
        base += tot_sel;
        tie_base += tot_eq;
        __syncthreads();
    }
    if (t == 0) *nsel = base;
}

// attention of one head over the selected blocks (+ tail); writes the quantized head output
__device__ __forceinline__ void qsa_attn_head(const PGlobal* G, const PLayer& Ly, int h, int pos, float kq_scale, float* sc, float* qh, float* sh) {
    const int g = h >> 3, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int nv = (pos + 1) >> 2;
    const int nb = *G->nsel;
    const int ntail = pos + 1 - nv * 4;
    const int ncell = nb * 4 + ntail;
    const f16* Kc = reinterpret_cast<const f16*>(Ly.Kc);
    const f16* Vc = reinterpret_cast<const f16*>(Ly.Vc);
    const int* sel = G->sel;
    qh[t] = G->Qn[h * 256 + t];
    __syncthreads();
    float qr[8];
    for (int k = 0; k < 8; ++k) qr[k] = qh[lane * 8 + k];
    for (int c = w; c < ncell; c += 8) {
        const int cell = c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4);
        const f16* kp = Kc + (size_t)cell * 512 + g * 256 + lane * 8;
        float d = 0.f;
        for (int k = 0; k < 8; ++k) d += qr[k] * (float)kp[k];
        for (int m = 16; m > 0; m >>= 1) d += xs(d, m);
        if (lane == 0) sc[c] = d * kq_scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = t; c < ncell; c += 256) mx = fmaxf(mx, sc[c]);
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xs(mx, m));
    __syncthreads();
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    float sum = 0.f;
    for (int c = t; c < ncell; c += 256) {
        const float e = expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    __syncthreads();
    float acc = 0.f;
    for (int c = 0; c < ncell; ++c) {
        const int cell = c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4);
        acc += sc[c] * (float)Vc[(size_t)cell * 512 + g * 256 + t];
    }
    const float o = (acc * inv) * sigm(G->Qf[h * 512 + 256 + t]);
    const QW q = quant_wave(o);
    put_q(G->xq_O, (XMeta*)G->xm_O, 4096, h * 256 + t, h * 8 + w, q);
    __syncthreads();
}

// scores of 8 pooled blocks per workgroup tile (one wave per block)
__device__ __forceinline__ void qsa_score_tile(const PGlobal* G, const PLayer& Ly, int tile, int nv, float* qv) {
    for (int i = threadIdx.x; i < 512; i += 256) qv[i] = G->IQn[i];
    __syncthreads();
    const int b = tile * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b < nv) {
        const f16* kp = reinterpret_cast<const f16*>(Ly.pooled) + (size_t)b * 128 + lane * 4;
        const float k0 = (float)kp[0], k1 = (float)kp[1], k2 = (float)kp[2], k3 = (float)kp[3];
        const float w = 1.0f / sqrtf(128.0f);
        float score = 0.f;
        for (int h = 0; h < 4; ++h) {
            const float* q = qv + h * 128 + lane * 4;
            float d = q[0] * k0 + q[1] * k1 + q[2] * k2 + q[3] * k3;
            for (int m = 16; m > 0; m >>= 1) d += xs(d, m);
            score += fmaxf(d, 0.f) * w;
        }
        if (lane == 0) G->scores[b] = score;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// PLE (spec 3.3)
__constant__ int8_t kv_iq4nl_p[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void ple_inject_stream(const PGlobal* G, const PLayer& Ly, int s, int pend, float sg, const float* Hsrc, float* Hdst, float* sh) {
    constexpr int PER = 8, HD = 8192;
    const int t = threadIdx.x;
    const float eps = G->rms_eps;
    float hr[PER];
    load_stream(G, pend, sg, Hsrc, s, hr);
    float kr[PER];
    float sk = 0.f, sq = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        kr[m] = G->ple_key_out[s * kE + i];
        sk += kr[m] * kr[m];
        sq += hr[m] * hr[m];
    }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    const float ks = 1.0f / sqrtf(sk / (float)kE + eps), qs = 1.0f / sqrtf(sq / (float)kE + eps);
    float dot = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        const float Kn = kr[m] * ks * Ly.ple_nk[s * kE + i];
        const float Qn = hr[m] * qs * Ly.ple_nq[s * kE + i];
        dot += Kn * Qn;
    }
    dot = block_sum(dot, sh);
    const float scv = dot * (1.0f / sqrtf((float)kE));
    const float mag = sqrtf(fmaxf(fabsf(scv), 1e-6f));
    const float sgv = scv > 0.f ? 1.f : (scv < 0.f ? -1.f : 0.f);
    const float gate = sigm(sgv * mag);
    float g[PER];
    float sg2 = 0.f;
    for (int m = 0; m < PER; ++m) {
        g[m] = G->ple_val_out[t + 256 * m] * gate;
        sg2 += g[m] * g[m];
    }
    sg2 = block_sum(sg2, sh);
    const float gs = 1.0f / sqrtf(sg2 / (float)kE + eps);
    float* hist = G->ple_hist;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m, ch = s * kE + i;
        const float Nn = g[m] * gs * Ly.ple_nc[ch];
        float sum = 0.f;
        sum += Ly.ple_conv[ch * 4 + 0] * hist[0 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 1] * hist[3 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 2] * hist[6 * HD + ch];
        sum += Ly.ple_conv[ch * 4 + 3] * Nn;
        Hdst[ch] = hr[m] + (g[m] + silu_f(sum));
        for (int j = 0; j < 8; ++j) hist[j * HD + ch] = hist[(j + 1) * HD + ch];
        hist[8 * HD + ch] = Nn;
    }
}

// ---------------------------------------------------------------------------------------------
// MoE
struct SwigluEp {
    float* h;
    int rows;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[2]) const {
        if (row < rows) {
            const float g = v[0];
            h[row] = g / (1.f + expf(-g)) * v[1];
        }
    }
};
struct DnEp {
    float* pr;
    int row0;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { pr[row - row0] = v[0]; }
};

template <class TGU>
__device__ __forceinline__ void tab_init_if(int& cur, int id, char* tab) {
    if constexpr (TGU::LDS_BYTES > 0) {
        if (cur != id) {   // one shared slot: re-filled only when the policy changes; policies without tables leave it alone
            __syncthreads();
            TGU::init_lds(tab);
            __syncthreads();
            cur = id;
        }
    }
}

template <class TGU, int RPW>
__device__ __forceinline__ void moe_gu_run(const PGlobal* G, const PLayer& Ly, const char* tab) {
    constexpr int ROWS = 512, COLS = 2048;
    const int ll = lrow_of<TGU>(COLS);
    const int rpt = 8 * (32 >> ll) * RPW;
    const int tpp = ROWS / rpt;
    const size_t rb = (size_t)(COLS / TGU::BE) * TGU::BB;
    for (int tile = blockIdx.x; tile < 8 * tpp; tile += gridDim.x) {
        const int p = tile / tpp, rt = tile % tpp;
        const PExpert ep = Ly.experts[s_ids[p]];
        const uint8_t* wb[2] = {(const uint8_t*)ep.gate, (const uint8_t*)ep.up};
        SwigluEp e{G->moe_h + p * 512, ROWS};
        gemv_wg<TGU, 1, RPW, 1, 2>(wb, rb, G->xq_a, (const XMeta*)G->xm_a, COLS, 1, ROWS, ll, 2, rt * rpt, tab, e);
    }
}
template <class TD, int RPW>
__device__ __forceinline__ void moe_dn_run(const PGlobal* G, const PLayer& Ly, const char* tab, const int8_t* sq, const XMeta* sm, float* pr) {
    constexpr int ROWS = 2048, COLS = 512;
    const int ll = lrow_of<TD>(COLS);
    const int rpt = (32 >> ll) * RPW;   // rows per wave = rows per tile (every wave works on another expert)
    const size_t rb = (size_t)(COLS / TD::BE) * TD::BB;
    const int w = threadIdx.x >> 5;
    const PExpert ep = Ly.experts[s_ids[w]];
    for (int tile = blockIdx.x; tile < ROWS / rpt; tile += gridDim.x) {
        const int row0 = tile * rpt;
        const uint8_t* wb[1] = {(const uint8_t*)ep.down};
        DnEp e{pr + w * 8, row0};
        gemv_wg<TD, 1, RPW, 1, 1>(wb, rb, sq + w * 1024, sm + w * 32, COLS, 1, ROWS, ll, 2, row0, tab, e, IdentityRemap(), 0);
        __syncthreads();
        if (threadIdx.x < rpt) {
            float acc = 0.f;
            for (int k = 0; k < 8; ++k) acc += s_wts[k] * pr[k * 8 + threadIdx.x];
            G->routed[row0 + threadIdx.x] = acc;
        }
        __syncthreads();
    }
}
constexpr int kDnTiles(int rpt) { return 2048 / rpt; }

// Router softmax + top-8 selection in every workgroup (same arithmetic as moe_route_k; the 8 sequential argmax rounds are
// replaced by a rank count, which selects the same experts in the same order).
__device__ __forceinline__ void moe_top8(const float* rlog, float* sh) {
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const float l = rlog[t];
    float mx = l;
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, xs(mx, m));
    __syncthreads();
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    const float e = expf(l - mx);
    const float sum = block_sum(e, sh);
    const float p = e * (1.0f / sum);
    s_pv[t] = p;
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < 256; ++j) {
        const float pj = s_pv[j];
        rank += (pj > p || (pj == p && j < t)) ? 1 : 0;
    }
    if (rank < 8) {
        s_ids[rank] = t;
        s_wr[rank] = p;
    }
    __syncthreads();
    if (t == 0) {
        double s = 0.0;
        for (int r = 0; r < 8; ++r) s += (double)s_wr[r];
        const float sf = fmaxf((float)s, 6.103515625e-5f);
        for (int r = 0; r < 8; ++r) s_wts[r] = s_wr[r] / sf;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Phase sequence helpers (M3.3): the kind of the phase after (il, k), used by the cross-barrier weight prefetch.
__device__ __forceinline__ int phase_count(const PGlobal* G, int nl, int want_head, int il) {
    if (il == nl) return want_head ? 3 : 0;
    const PLayer* Ly = &G->layers[il];
    return (Ly->has_ple ? 2 : 0) + 2 + (Ly->gdn ? 3 : 6) + 5;
}
__device__ __forceinline__ int phase_kind_at(const PGlobal* G, int nl, int il, int k) {
    if (il == nl) return K_A1H + k;
    const PLayer* Ly = &G->layers[il];
    const int o = Ly->has_ple ? 2 : 0, m = Ly->gdn ? 3 : 6;
    if (k < o) return K_PLE1 + k;
    if (k < o + 2) return K_A1A + (k - o);
    if (k < o + 2 + m) return (Ly->gdn ? K_G1 : K_Q1) + (k - o - 2);
    return K_A1F + (k - o - 2 - m);
}
// next phase after (il, k); false at the end of the token
__device__ __forceinline__ bool next_phase(const PGlobal* G, int nl, int want_head, bool full_topk, int il, int k, int& il2, int& kind2) {
    for (;;) {
        ++k;
        while (il <= nl && k >= phase_count(G, nl, want_head, il)) { ++il; k = 0; }
        if (il > nl) return false;
        const int kind = phase_kind_at(G, nl, il, k);
        if ((kind == K_Q3 || kind == K_Q4) && !full_topk) continue;
        il2 = il;
        kind2 = kind;
        return true;
    }
}
__device__ __forceinline__ size_t lin_row_bytes(const PLin& L) {
    switch (L.type) {
        case 0: return (size_t)(L.cols / 32) * 34;
        case 1: return (size_t)(L.cols / 256) * 176;
        case 2: return (size_t)(L.cols / 256) * 210;
        case 3: return (size_t)(L.cols / 256) * 136;
        case 4: return (size_t)(L.cols / 256) * 144;
        case kF32: return (size_t)L.cols * 4;
        default: return (size_t)L.cols * 2;
    }
}
// Touches the weights of the first tile of the first job of phase `kind` (layer il) so they are in L2 / MALL when the phase starts.
__device__ __forceinline__ void prefetch_phase(const PGlobal* G, int il, int kind) {
    switch (kind) {
        case K_A1A: case K_A1F: case K_A1H: case K_G1: case K_G3: case K_Q1: case K_Q6: case K_R: case K_HEAD: break;
        default: return;
    }
    const PLayer* Ly = &G->layers[il == G->n_layer ? il - 1 : il];
    const PLin L = *get_job(G, Ly, kind, 0, 0).L;
    const int rpt = job_rpt(L, kind_rpw(kind));
    const int tile = blockIdx.x;
    if (tile * rpt >= L.rows) return;
    const size_t rb = lin_row_bytes(L);
    const uint8_t* base = (const uint8_t*)L.w + (size_t)tile * rpt * rb;
    const size_t bytes = (size_t)min(rpt, L.rows - tile * rpt) * rb;
    unsigned acc = 0;
    u32x4 r[M33_PF_DEPTH];
#pragma unroll
    for (int i = 0; i < M33_PF_DEPTH; ++i) {
        const size_t off = (size_t)(i * 256 + threadIdx.x) * 16;
        r[i] = off + 16 <= bytes ? ld16(base + off) : u32x4{0, 0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < M33_PF_DEPTH; ++i) acc ^= r[i].x ^ r[i].y ^ r[i].z ^ r[i].w;
    if (acc == 0x9e3779b9u) G->ybuf[0] += 0.f;
}

// ---------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void decode_persistent(const PGlobal* __restrict__ G, PToken tk) {
    const int t = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const int w = t >> 5, lane = t & 31;
    const int nl = G->n_layer;
    Sync S;
    S.c = G->ctl;
    S.G = nwg;
    S.pg = G;
    S.pf_kind = -1;
    S.pf_il = 0;
    S.target = __hip_atomic_load(&G->ctl->gen, __ATOMIC_RELAXED, AGENT);
    S.barriers = 0;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    unsigned long long* prof = tk.prof ? G->prof : nullptr;
    int nprof = 0;
#define PK_MARK(id) do { if (prof && wg == 0 && t == 0 && nprof < 4095) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = (id); ++nprof; } } while (0)
    if (prof && wg == 0 && t == 0) { prof[0] = wall_clock64(); prof[1] = 0xFFFF; nprof = 1; }

    const int top_blocks = G->idx_top_blocks;
    int cur = 0, pend = 0;
    int tab0 = -1;
    int8_t* const act_q = reinterpret_cast<int8_t*>(s_act);
    XMeta* const act_m = reinterpret_cast<XMeta*>(s_act + 16384);
    const float kq_scale = 1.0f / sqrtf(256.0f);

    for (int il = 0; il <= nl; ++il) {
        const bool head = il == nl;
        if (M33_EXP == 5 && il + 1 < nl) {   // experiment: touch the next layer's descriptor (cold in L2 after the weight stream)
            const unsigned* nx = reinterpret_cast<const unsigned*>(&G->layers[il + 1]);
            unsigned a = 0;
#pragma unroll
            for (int i = 0; i < (int)(sizeof(PLayer) / 64); ++i) a ^= nx[i * 16];
            if (a == 0x9e3779b9u) G->ybuf[0] += 0.f;
        }
        const PLayer* Ly = &G->layers[head ? nl - 1 : il];
        const PLayer* Lprev = &G->layers[il > 0 ? il - 1 : 0];
        const bool has_ple = !head && Ly->has_ple;
        const bool gdn = !head && Ly->gdn;
        const int o = has_ple ? 2 : 0;
        const int m = gdn ? 3 : 6;
        const int nph = head ? (tk.want_head ? 3 : 0) : o + 2 + m + 5;
        const int nv = (tk.pos + 1) >> 2;
        const bool full_topk = nv > top_blocks;
        for (int k = 0; k < nph; ++k) {
            int kind;
            if (head) kind = K_A1H + k;
            else if (k < o) kind = K_PLE1 + k;
            else if (k < o + 2) kind = K_A1A + (k - o);
            else if (k < o + 2 + m) kind = (gdn ? K_G1 : K_Q1) + (k - o - 2);
            else kind = K_A1F + (k - o - 2 - m);
            if ((kind == K_Q3 || kind == K_Q4) && !full_topk) continue;

            float bv = -INFINITY;
            int bi = 0x7fffffff;
            const float* Hb = G->Hb;
            const bool m34sel = M34_EXP == 1 && prof && kind == K_G3 && il == 20;
#define M34_AT(slot) do { if (m34sel && t == 0) prof[8192 + 512 * 128 * 2 + ((size_t)wg * 32 + 8 + (slot)) * 2] = wall_clock64(); } while (0)
            M34_AT(0);
            if (M34_EXP == 3) ICACHE_INV();

            const bool m33_skip = M33_EXP == 2 && (kind == K_A2A || kind == K_A2F || kind == K_A2H || kind == K_G2 || kind == K_Q2 || kind == K_Q5 || kind == K_A1A || kind == K_A1F || kind == K_A1H);
            if (m33_skip) { if (kind == K_A1A || kind == K_A1F || kind == K_A1H) { cur ^= 1; pend = 0; } }
            else
            switch (kind) {
            // ----------------------------------------------------------------------------- PLE
            case K_PLE1: {
                float* Eg = reinterpret_cast<float*>(s_act);
                for (int m2 = 0; m2 < 8; ++m2) {
                    const int idx = t + 256 * m2;
                    const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
                    const uint8_t* b = G->eng_dev + (size_t)h * G->engram_row_bytes + blk * 18;
                    const uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
                    const float d = (float)__builtin_bit_cast(f16, dh);
                    const uint8_t q = b[2 + (jj & 15)];
                    const int nib = jj < 16 ? (q & 15) : (q >> 4);
                    Eg[idx] = d * (float)kv_iq4nl_p[nib];
                }
                __syncthreads();
                break;
            }
            case K_PLE2: {
                if (wg < kHC) {
                    float sg = 0.f;
                    if (pend == 2) sg = shared_gate(G, Lprev);
                    ple_inject_stream(G, *Ly, wg, pend, sg, Hb + cur * kHD, G->Hb + (cur ^ 1) * kHD, s_red);
                }
                cur ^= 1;
                pend = 0;
                break;
            }
            // ----------------------------------------------------------------------------- hc down (A1)
            case K_A1A: case K_A1F: case K_A1H: {
                const int hidx = kind == K_A1A ? 0 : kind == K_A1F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                const int ntiles = (hc.down.rows + job_rpt(hc.down, 1) - 1) / job_rpt(hc.down, 1);
                const bool have = wg < ntiles;
                if (have) {
                    float sg = 0.f;
                    if (pend == 2) sg = shared_gate(G, Lprev);
                    // Streams are visited in non-unrolled loops (the residual stream is re-read from L2 for the second pass):
                    // the straight-line code of a fully unrolled version does not fit the instruction cache, and the
                    // cold fetch of it cost more than the work itself.
                    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float hn[8];
                        load_stream(G, pend, sg, Hb + cur * kHD, s, hn);
                        float a = 0.f;
#pragma unroll
                        for (int m2 = 0; m2 < 8; ++m2) a = __builtin_fmaf(hn[m2], hn[m2], a);   // explicit: the per-op rmsnorm_rows contracts s += x*x
                        ss[0] = s == 0 ? a : ss[0];
                        ss[1] = s == 1 ? a : ss[1];
                        ss[2] = s == 2 ? a : ss[2];
                        ss[3] = s == 3 ? a : ss[3];
                    }
                    PK_MARK(K_MARK0);
                    block_sum4(ss, s_red);
                    PK_MARK(K_MARK1);
                    float scale[4];
#pragma unroll
                    for (int s = 0; s < 4; ++s) scale[s] = 1.0f / sqrtf(ss[s] / (float)kE + G->rms_eps);
                    if (wg == 0 && t < 4) G->scl[hidx * 4 + t] = scale[t];
                    // pass 2 is software-pipelined: the next stream's residual and norm weights are loaded before the
                    // current one is quantized, so the L2 / HBM latency is paid once, not four times.
                    float hn[8], nw[8];
                    load_stream(G, pend, sg, Hb + cur * kHD, 0, hn);
#pragma unroll
                    for (int m2 = 0; m2 < 8; ++m2) nw[m2] = hc.norm[t + 256 * m2];
#pragma unroll 1
                    for (int s = 0; s < 4; ++s) {
                        float hn2[8], nw2[8];
                        if (s < 3) {
                            load_stream(G, pend, sg, Hb + cur * kHD, s + 1, hn2);
#pragma unroll
                            for (int m2 = 0; m2 < 8; ++m2) nw2[m2] = hc.norm[(s + 1) * kE + t + 256 * m2];
                        }
                        const float sc = s == 0 ? scale[0] : s == 1 ? scale[1] : s == 2 ? scale[2] : scale[3];
                        if (wg == 0) {
                            float* Hn = G->Hb + (cur ^ 1) * kHD;
#pragma unroll
                            for (int m2 = 0; m2 < 8; ++m2) Hn[s * kE + t + 256 * m2] = hn[m2];
                        }
                        float xn[8];
                        QW qq[8];
#pragma unroll
                        for (int m2 = 0; m2 < 8; ++m2) xn[m2] = hn[m2] * sc * nw[m2];
                        quant_wave_n<8>(xn, qq);
#pragma unroll
                        for (int m2 = 0; m2 < 8; ++m2) put_q(act_q, act_m, kHD, s * kE + t + 256 * m2, s * 64 + m2 * 8 + w, qq[m2]);
#pragma unroll
                        for (int m2 = 0; m2 < 8; ++m2) { hn[m2] = hn2[m2]; nw[m2] = nw2[m2]; }
                    }
                    __syncthreads();
                    PK_MARK(K_MARK2);
                }
                cur ^= 1;
                pend = 0;
                break;
            }
            // ----------------------------------------------------------------------------- hc up + mix (A2)
            case K_A2A: case K_A2F: case K_A2H: {
                const int hidx = kind == K_A2A ? 0 : kind == K_A2F ? 1 : 2;
                const PHc& hc = head ? G->head_hc : (hidx == 0 ? Ly->hc_attn : Ly->hc_ffn);
                if (wg < 64) {
                    // lo = silu(z / 4) of the 256 low-rank entries, quantized (8 blocks: one per wave)
                    int8_t* lq = act_q;                              // [2][256]
                    XMeta* lm = reinterpret_cast<XMeta*>(s_act + 512);   // [2][8]
                    float* gl = reinterpret_cast<float*>(s_act + 1024);   // [128]
                    {
                        const float v = G->zb[hidx * 272 + t] * 0.25f;
                        const QW q = quant_wave(silu_f(v));
                        put_q(lq, lm, 256, t, w, q);
                    }
                    __syncthreads();
                    const float* Hn = G->Hb + cur * kHD;
                    for (int tile = wg; tile < 64; tile += nwg) {
                        const int i0 = tile * 32;
                        if (hc.up.type == 0) up_tile<PolQ8_0, 8>(hc.up, i0, lq, lm, gl);
                        else if (hc.up.type == 4) up_tile<PolQ4_K, 4>(hc.up, i0, lq, lm, gl);
                        else up_tile<PolQ6_K, 2>(hc.up, i0, lq, lm, gl);
                        __syncthreads();
                        if (w == 0) {
                            const int i = i0 + lane;
                            float sum = 0.f;
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const float xn = Hn[s * kE + i] * G->scl[hidx * 4 + s] * hc.norm[s * kE + i];
                                sum += xn * sigm(gl[s * 32 + lane]);
                            }
                            const float a = 0.25f * sum;
                            G->a_f32[i] = a;
                            const QW q = quant_wave(a);
                            put_q(G->xq_a, (XMeta*)G->xm_a, kE, i, tile, q);
                        }
                        __syncthreads();
                    }
                }
                break;
            }
            // ----------------------------------------------------------------------------- GDN
            case K_G1: break;
            case K_G2: {
                if (M33_EXP == 4 && wg >= 32) {   // experiment: idle workgroups pull the ssm_out weights into L2 / MALL
                    const size_t bytes = (size_t)Ly->ssm_out.rows * Ly->ssm_out.cols / 256 * 210;
                    const size_t per = (bytes / 16 + 27) / 28 * 16;
                    const uint8_t* base = (const uint8_t*)Ly->ssm_out.w + per * (wg - 32);
                    unsigned acc = 0;
                    for (size_t o = 0; o < per; o += 256 * 16 * 8) {
                        u32x4 r[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const size_t off = o + (size_t)(i * 256 + t) * 16;
                            r[i] = off < per && (size_t)(base - (const uint8_t*)Ly->ssm_out.w) + off + 16 <= bytes ? ld16(base + off) : u32x4{0, 0, 0, 0};
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc ^= r[i].x ^ r[i].y ^ r[i].z ^ r[i].w;
                    }
                    if (acc == 0x9e3779b9u) G->ybuf[0] += 0.f;
                }
                float* qs = reinterpret_cast<float*>(s_act);
                float* ks = qs + 128;
                for (int j = wg; j < kNV; j += nwg) gdn_head(G, *Ly, j, qs, ks, s_red);
                break;
            }
            case K_G3: pend = 1; break;
            // ----------------------------------------------------------------------------- QSA
            case K_Q1: break;
            case K_Q2: {
                const bool pool = ((tk.pos + 1) & 3) == 0;
                const int ntask = pool ? 24 : 23;
                float* xs = reinterpret_cast<float*>(s_act);
                for (int b = wg; b < ntask; b += nwg) qsa_prep_task(G, *Ly, b, tk.pos, xs, s_red);
                if (!full_topk && wg == nwg - 1) {   // every block is selected
                    for (int i = t; i < nv; i += 256) G->sel[i] = i;
                    if (t == 0) *G->nsel = nv;
                }
                break;
            }
            case K_Q3: {
                float* qv = reinterpret_cast<float*>(s_act);
                for (int tile = wg; tile < (nv + 7) / 8; tile += nwg) qsa_score_tile(G, *Ly, tile, nv, qv);
                break;
            }
            case K_Q4: {
                if (wg == 0) qsa_topk_wg(G->scores, nv, top_blocks, G->sel, G->nsel, reinterpret_cast<int*>(s_act), reinterpret_cast<int*>(s_red));
                break;
            }
            case K_Q5: {
                float* sc = reinterpret_cast<float*>(s_act);
                float* qh = sc + 2080;
                for (int h = wg; h < 16; h += nwg) qsa_attn_head(G, *Ly, h, tk.pos, kq_scale, sc, qh, s_red);
                break;
            }
            case K_Q6: pend = 1; break;
            // ----------------------------------------------------------------------------- MoE
            case K_R: break;
            case K_GU: {
                if (M33_EXP == 2) { if (t < 8) { s_ids[t] = t * 31; s_wts[t] = 0.125f; } __syncthreads(); } else
                moe_top8(G->rlog, s_red);
                if (wg == 0) {
                    if (t < 8) { G->ids[t] = s_ids[t]; G->wts[t] = s_wts[t]; }
                }
                PK_MARK(K_MARK4);
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolIQ4_XS>(tab0, 100, s_tab); PK_MARK(K_MARK5); moe_gu_run<PolIQ4_XS, RPW_GU>(G, *Ly, s_tab); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 101, s_tab); PK_MARK(K_MARK5); moe_gu_run<PolQ5_K, RPW_GU>(G, *Ly, s_tab); break;
                    case 2: tab_init_if<PolIQ2_XXS>(tab0, 102, s_tab); PK_MARK(K_MARK5); moe_gu_run<PolIQ2_XXS, RPW_GU>(G, *Ly, s_tab); break;
                    case 3: tab_init_if<PolIQ2_XS>(tab0, 103, s_tab); PK_MARK(K_MARK5); moe_gu_run<PolIQ2_XS, RPW_GU>(G, *Ly, s_tab); break;
                    default: tab_init_if<PolIQ2_S>(tab0, 104, s_tab); PK_MARK(K_MARK5); moe_gu_run<PolIQ2_S, RPW_GU>(G, *Ly, s_tab); break;
                }
                break;
            }
            case K_DN: {
                // ids / weights were published by WG 0 of the GU phase
                if (t < 8) { s_ids[t] = G->ids[t]; s_wts[t] = G->wts[t]; }
                __syncthreads();
                // quantize the 8 expert hidden vectors: wave w -> expert w
                int8_t* sq = reinterpret_cast<int8_t*>(s_act);
                XMeta* sm = reinterpret_cast<XMeta*>(s_act + 8192);
                float* pr = reinterpret_cast<float*>(s_act + 10240);
                for (int b = 0; b < 16; ++b) {
                    const float v = G->moe_h[w * 512 + b * 32 + lane];
                    const QW q = quant_wave(v);
                    int8_t* d = sq + w * 1024;
                    XMeta* dm = sm + w * 32;
                    d[b * 32 + lane] = q.q0;
                    d[512 + b * 32 + lane] = q.q1;
                    if (lane == 0) { dm[b] = q.m0; dm[16 + b] = q.m1; }
                }
                __syncthreads();
                PK_MARK(K_MARK6);
                switch (Ly->moe_kind) {
                    case 0: tab_init_if<PolQ4_K>(tab0, 200, s_tab); PK_MARK(K_MARK7); moe_dn_run<PolQ4_K, RPW_DN>(G, *Ly, s_tab, sq, sm, pr); break;
                    case 1: tab_init_if<PolQ5_K>(tab0, 201, s_tab); PK_MARK(K_MARK7); moe_dn_run<PolQ5_K, RPW_DN>(G, *Ly, s_tab, sq, sm, pr); break;
                    case 2: tab_init_if<PolIQ2_XS>(tab0, 202, s_tab); PK_MARK(K_MARK7); moe_dn_run<PolIQ2_XS, RPW_DN>(G, *Ly, s_tab, sq, sm, pr); break;
                    case 3: tab_init_if<PolIQ2_S>(tab0, 203, s_tab); PK_MARK(K_MARK7); moe_dn_run<PolIQ2_S, RPW_DN>(G, *Ly, s_tab, sq, sm, pr); break;
                    default: tab_init_if<PolIQ3_XXS>(tab0, 204, s_tab); PK_MARK(K_MARK7); moe_dn_run<PolIQ3_XXS, RPW_DN>(G, *Ly, s_tab, sq, sm, pr); break;
                }
                PK_MARK(K_MARK8);
                // shared expert: swiglu + quantize (every workgroup that has a tile), then its down projection through the job runner
                int8_t* shq = reinterpret_cast<int8_t*>(s_act + 11264);
                XMeta* shm = reinterpret_cast<XMeta*>(s_act + 12288);
                const int ntiles_sh = (Ly->sh_down.rows + job_rpt(Ly->sh_down, 1) - 1) / job_rpt(Ly->sh_down, 1);
                if (wg < ntiles_sh) {
                    for (int b = w; b < 16; b += 8) {
                        const int i = b * 32 + lane;
                        const float v = silu_f(G->shg[i]) * G->shu[i];
                        const QW q = quant_wave(v);
                        put_q(shq, shm, 512, i, b, q);
                    }
                    __syncthreads();
                }
                pend = 2;
                break;
            }
            // ----------------------------------------------------------------------------- head
            case K_HEAD: break;
            default: break;
            }

            M34_AT(1);
            if ((M33_EXP == 3 || M33_EXP == 4)) { g_tsel = (prof && kind == K_G3 && il == 20) ? 1 : 0; if (g_tsel && prof && wg == 0 && t == 0) prof[8192 + 512 * 128 * 2 + 128 * 32 * 2] = S.barriers; if (prof) g_tprof = prof + 8192 + 512 * 128 * 2; }
            M34_AT(2);
            run_jobs(G, Ly, kind, tk.want_logits, bv, bi);
            if (M33_EXP == 2 && kind == K_G3) { __syncthreads(); run_jobs(G, Ly, kind, tk.want_logits, bv, bi); }
            // M3.4: run the (idempotent) GEMV phase twice; 5 = with an instruction cache invalidation in between (data stays warm)
            if (M34_EXP >= 4 && M34_EXP <= 6 && (kind == K_G3 || kind == K_R)) {
                __syncthreads();
                if (M34_EXP == 5) ICACHE_INV();
                if (M34_EXP == 6) { for (volatile int sp = 0; sp < 1; sp = sp + 1) {} }
                run_jobs(G, Ly, kind, tk.want_logits, bv, bi);
            }

            if (kind == K_HEAD) {
                // workgroup candidate: max over the threads (lowest row on ties)
                for (int mm = 16; mm > 0; mm >>= 1) {
                    const float ov = xs(bv, mm);
                    const int oi = xs(bi, mm);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_pv[w] = bv; s_ids[w] = bi; }
                __syncthreads();
                if (t == 0) {
                    float v = s_pv[0];
                    int ix = s_ids[0];
                    for (int i = 1; i < 8; ++i)
                        if (s_pv[i] > v || (s_pv[i] == v && s_ids[i] < ix)) { v = s_pv[i]; ix = s_ids[i]; }
                    G->cand_v[wg] = v;
                    G->cand_i[wg] = ix;
                }
            }

            if (M33_PF == 1) {
                int il2, kind2;
                if (next_phase(G, nl, tk.want_head, full_topk, il, k, il2, kind2)) prefetch_phase(G, il2, kind2);
            } else if (M33_PF == 2) {
                int il2, kind2;
                S.pf_kind = next_phase(G, nl, tk.want_head, full_topk, il, k, il2, kind2) ? kind2 : -1;
                S.pf_il = il2;
            }
            PK_MARK(K_MARK3);   // WG 0 finished its share of the phase; the next entry is after the barrier
            if (prof) {   // per-workgroup timeline: [barrier][wg][end of own work, barrier released]
                __syncthreads();
                if (t == 0 && S.barriers < 512) prof[8192 + ((size_t)S.barriers * 128 + wg) * 2] = wall_clock64();
            }
            if (!gsync(S)) return;
            if (prof && t == 0 && S.barriers <= 512) prof[8192 + ((size_t)(S.barriers - 1) * 128 + wg) * 2 + 1] = wall_clock64();
            if (prof && wg == 0 && t == 0 && nprof < 4095) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = kind; ++nprof; }
            if (tk.dbg_stop >= 0 && il == tk.dbg_layer && kind == (tk.dbg_stop % 100)) {   // debug: dump a half-layer result (written by WG 0)
                if (wg == 0) {
                    float sg = 0.f;
                    if (kind == K_DN) sg = shared_gate(G, Ly);
                    if (tk.dbg_stop >= 300) { if (t < 12) tk.dbg_h[t] = G->scl[t]; return; }   // rms scales
                    if (tk.dbg_stop >= 200) { for (int i = t; i < 5120; i += 256) tk.dbg_h[i] = reinterpret_cast<const float*>(s_act)[i]; return; }   // quantized hc input (LDS)
                    if (tk.dbg_stop >= 100) { for (int i = t; i < 272; i += 256) tk.dbg_h[i] = G->zb[(kind == K_A1F ? 1 : 0) * 272 + i]; return; }   // z of the half
                    if (kind == K_A1A) {   // H as written by A1 (pending update applied) and the rms scales, for H / scl comparisons
                        for (int m2 = 0; m2 < 32; ++m2) tk.dbg_h[t + 256 * m2] = G->Hb[cur * kHD + t + 256 * m2];
                        return;
                    }
                    for (int m2 = 0; m2 < 8; ++m2) {
                        const int i = t + 256 * m2;
                        tk.dbg_h[i] = kind == K_DN ? G->routed[i] + G->shout[i] * sg : (kind == K_A2A || kind == K_A2F) ? G->a_f32[i] : G->ybuf[i];
                    }
                }
                return;
            }

            if (kind == K_HEAD && wg == 0) {
                // final argmax over the workgroup candidates (lowest row on ties)
                float v = -INFINITY;
                int ix = 0x7fffffff;
                if (t < nwg) { v = G->cand_v[t]; ix = G->cand_i[t]; }
                for (int mm = 16; mm > 0; mm >>= 1) {
                    const float ov = xs(v, mm);
                    const int oi = xs(ix, mm);
                    if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                }
                if (lane == 0) { s_pv[w] = v; s_ids[w] = ix; }
                __syncthreads();
                if (t == 0) {
                    v = s_pv[0];
                    ix = s_ids[0];
                    for (int i = 1; i < 8; ++i)
                        if (s_pv[i] > v || (s_pv[i] == v && s_ids[i] < ix)) { v = s_pv[i]; ix = s_ids[i]; }
                    *G->out_token = ix;
                }
            }
        }
        if (tk.dbg_layer >= 0 && il == tk.dbg_layer) {
            // debug: H after the layer (pending update applied), written by WG 0
            if (wg == 0) {
                float sg = 0.f;
                if (pend == 2) sg = shared_gate(G, &G->layers[il]);
                for (int s = 0; s < 4; ++s) {
                    float hh[8];
                    load_stream(G, pend, sg, G->Hb + cur * kHD, s, hh);
                    for (int m2 = 0; m2 < 8; ++m2) tk.dbg_h[s * kE + t + 256 * m2] = hh[m2];
                }
            }
            return;
        }
    }
    if (wg == 0 && t == 0) {
        G->ctl->barriers = S.barriers;
        if (prof) { prof[2 * nprof] = wall_clock64(); prof[2 * nprof + 1] = 0xFFFE; }
    }
}
