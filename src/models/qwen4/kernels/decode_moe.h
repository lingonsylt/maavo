// Mixture of experts (docs/spec, 3.7): 8 of 256 routed experts per token and a shared one, each  down(silu(gate(x)) * up(x)).
//
// A route is one of the eight experts of one token: q = 8 * token + rank. The different experts of the pass, their union, are computed once for all tokens that need them.
//
// Miss lanes. An expert that is not in VRAM is read over PCIe, and since the loads of a wave return in the order of their requests, a wave that reads one stalls on it whatever it requested after
// it. So a few workgroups, the lanes, take the missing experts of a block and nothing else, while the others compute the resident ones: the block takes the longer of the two times, not the sum.
// A lane copies the rows it needs into a free cell of the cache first. After the pass the cell holds the whole expert, and the host only has to publish it. PSched says what is resident and which
// cells are free. The addresses come from the expert table, so a wrong bit in PSched would cost time, not correctness.
#pragma once
#include "decode_flow.h"
#include "decode_seq.h"
#include "kernels/hip/iq_lds_init.h"

// Of the block in work, in LDS from P_GATE_UP to P_EXPERT_DOWN
__shared__ int s_id[kMaxU];              // expert of route q
__shared__ float s_share[kMaxU];         // its share in the output
__shared__ int s_at[kMaxU];              // its number in the union: the resident experts come first
__shared__ int s_union, s_resident;      // experts in the union, resident ones
__shared__ PExpert s_expert[kMaxU];      // of the union: addresses,
__shared__ unsigned s_users[kMaxU];      // tokens (bit n),
__shared__ unsigned s_rank[kMaxU];       // rank of the expert in the top 8 of token n (four bits each)
__shared__ int s_land, s_land_next;      // landing cells taken by the missing experts of the blocks before; the same with this block

#if DRAFT
constexpr bool kLanes = false;           // the experts of the MTP block stay in VRAM
#else
constexpr bool kLanes = true;
#endif
constexpr unsigned kNotRouted = 15u;     // rank
// A value per route or per expert of the union, in as few registers as it takes: entry i in lane i % 32 of register i / 32
template <int NT>
struct Entries {
    static constexpr int REGS = (8 * NT + 31) / 32;
    int v[REGS];
    __device__ __forceinline__ int operator[](int i) const {      // i: the same on all lanes
        if constexpr (REGS == 1) return lane_of(v[0], i);
        else return i < 32 ? lane_of(v[0], i & 31) : lane_of(v[1], i & 31);
    }
};
__device__ __forceinline__ const PSched* sched_of(const PGlobalW* G) { return CONST_MEM(PSched, G->sched); }
__device__ __forceinline__ int lanes_of(const PGlobalW* G, int missing) { return kLanes && missing > 0 ? min(sched_of(G)->lanes, G->n_wg / 4) : 0; }

// ---------------------------------------------------------------------------------------------
// Router, gate and up projection of the shared expert, and the weight of its output. The activations stay in s_x of every workgroup: the gate and up projections of the routed experts need them too.
template <int NT, class T>
__device__ __forceinline__ void phase_route(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    const int wg = me.wg, nwg = me.nwg - 1;   // the last one has the dot products
    Stage<kE, NT> x;
    if (wg == nwg) {
        gate.pass();
        x.load(me, G->xq_a, G->xm_a);
        float d[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) d[n] = 0.f;
#pragma unroll
        for (int i = me.t; i < kE; i += 256) {
            const float w = Ly->shexp_gate[i];
#pragma unroll
            for (int n = 0; n < NT; ++n) d[n] += w * G->a_f32[(size_t)n * kE + i];
        }
        x.store(me);
        group_sum(me, d);
#pragma unroll
        for (int n = 0; n < NT; ++n) if (me.t == n) G->sgv[n] = sigm(d[n]);
        return;
    }
    constexpr int RPW = 4, RS = RowShape<T, kE>::RS, TILES = 2 * kFF / (8 * RPW * RS);
    const PlainJob<NT, 2> shared{{plain_mat(Ly->sh_gate, G->shg, kFF), plain_mat(Ly->sh_up, G->shu, kFF)}};
    const PlainJob<NT, 1> router{{plain_mat(Ly->router, G->rlog, 256)}};
    if (wg < TILES) dense_flow<T, kE, NT, RPW, (T::BE == 32 ? 4 : 2)>(shared, G->xq_a, G->xm_a, me, wg, nwg, gate);
    float_flow<true, kE, NT, NT < 4 ? 2 : 4, NT < 4 ? 4 : 2>(router, G->a_f32, kE, me, next_tile(wg, nwg, TILES), nwg, gate);
    if (wg >= TILES) {
        x.load(me, G->xq_a, G->xm_a);
        x.store(me);
    }
}

// Softmax over the 256 router logits of a token and its eight best experts (the lower one on ties) with their share of the eight, by the calling wave
__device__ __forceinline__ void top8(const float PK_AS* logits, int* ids, float* share, int PK_AS* log, int lane) {
    float p[8], mx[1], sums[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = logits[32 * k + lane];
    mx[0] = p[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) mx[0] = fmaxf(mx[0], p[k]);
    wave_max(mx);
#pragma unroll
    for (int k = 0; k < 8; ++k) sums[k] = p[k] = expf(p[k] - mx[0]);
    wave_sum(sums);
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += sums[k];
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = p[k] * inv;
    float v[8];
    int id[8];
    double all = 0.0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float b[1] = {fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])))};
        wave_max(b);
        int i = 0;
#pragma unroll
        for (int k = 7; k >= 0; --k) {
            const unsigned who = (unsigned)__ballot(p[k] == b[0]);
            i = who ? 32 * k + __builtin_ctz(who) : i;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) if (i == 32 * k + lane) p[k] = -1.f;
        v[r] = b[0];
        id[r] = i;
        all += (double)b[0];
    }
    const float f = fmaxf((float)all, 6.103515625e-5f);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) { ids[r] = id[r]; share[r] = v[r] / f; if (log) log[r] = id[r]; }
    }
}

// Entries of a block's expert table. The host changes the table between passes, so the loads are atomic: they do not come from a cache line of an earlier pass. With an expert cache every
// address is checked: one outside the host store and the rows in VRAM is not followed but counted (the host reports it as an error after the pass), and the host's copy of the expert is read instead.
struct TableEntry {
    unsigned long long v[3];
    __device__ __forceinline__ void load(const PLayer* Ly, int id) {
        const unsigned long long* e = (const unsigned long long*)(Ly->experts + id);
#pragma unroll
        for (int k = 0; k < 3; ++k) v[k] = __hip_atomic_load(e + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __device__ __forceinline__ PExpert checked(const PGlobalW* G, const PLayer* Ly, int id) const {
        unsigned long long a[3] = {v[0], v[1], v[2]};
        const PCacheRng* r = CONST_MEM(PCacheRng, Ly->xrng);
        if (kLanes && Ly->xrng && r->host_lo) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                if ((a[k] >= r->host_lo && a[k] < r->host_hi) || (a[k] >= r->arena_lo && a[k] < r->arena_hi) || (a[k] >= r->loose_lo && a[k] < r->loose_hi)) continue;
                Ctl PK_AS* c = G->ctl;
                __hip_atomic_fetch_add((unsigned*)&c->bad_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                c->bad_blk = (unsigned)Ly->blk; c->bad_id = (unsigned)id; c->bad_k = (unsigned)k; c->bad_val = a[k];
                a[k] = r->host_lo + (unsigned long long)id * r->stride + r->off[k];
            }
        }
        return {(const void PK_AS*)a[0], (const void PK_AS*)a[1], (const void PK_AS*)a[2]};
    }
};
// The union of the routes in s_id, by the first wave: numbered in the order of the first route, resident experts first. sched: PSched is valid, else every expert counts as resident.
// Lane l has the routes l and, from the fifth token on, l + 32.
template <int NT>
__device__ __forceinline__ void make_union(const PGlobalW* G, const PLayer* Ly, int il, bool sched, const Here& me) {
    static_assert(NT <= 8, "a word has four bits per token");
    if (me.wave == 0) {
        constexpr int ROUTES = 8 * NT, SETS = Entries<NT>::REGS;
        using Mask = std::conditional_t<SETS == 1, unsigned, unsigned long long>;   // a bit per route
        const int l = me.lane;
        unsigned long long in[4] = {~0ull, ~0ull, ~0ull, ~0ull};
        if (kLanes && sched) {
#pragma unroll
            for (int i = 0; i < 4; ++i) in[i] = sched_of(G)->res[il][i];
        }
        const auto routes = [](const bool (&has)[SETS]) {
            Mask m = 0;
#pragma unroll
            for (int s = 0; s < SETS; ++s) m |= (Mask)(unsigned)__ballot(has[s]) << (32 * s);
            return m;
        };
        bool act[SETS], set[SETS], first[SETS], resident[SETS], missing[SETS];
        int id[SETS], f[SETS];
        Mask same[SETS];                    // routes with the expert of the lane's route
        TableEntry e[SETS];
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
            act[s] = l + 32 * s < ROUTES;
            id[s] = act[s] ? s_id[l + 32 * s] : 0;
            e[s].load(Ly, id[s]);
        }
        const Mask all = routes(act);
#pragma unroll
        for (int s = 0; s < SETS; ++s) same[s] = all;
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
#pragma unroll
            for (int s = 0; s < SETS; ++s) set[s] = (id[s] >> bit) & 1;
            const Mask ones = routes(set);
#pragma unroll
            for (int s = 0; s < SETS; ++s) same[s] &= set[s] ? ones : ~ones;
        }
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
            f[s] = SETS == 1 ? __ffs((unsigned)same[s]) - 1 : __ffsll((unsigned long long)same[s]) - 1;
            first[s] = act[s] && f[s] == l + 32 * s;
            const unsigned long long word = id[s] & 128 ? (id[s] & 64 ? in[3] : in[2]) : (id[s] & 64 ? in[1] : in[0]);
            set[s] = (word >> (id[s] & 63)) & 1;
            resident[s] = first[s] && set[s];
            missing[s] = first[s] && !set[s];
        }
        const Mask mr = routes(resident), mm = routes(missing);
        const auto count = [](Mask m) { return SETS == 1 ? __popc((unsigned)m) : __popcll(m); };
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
            if (!act[s]) continue;
            const Mask below = ((Mask)1 << f[s]) - 1;
            const int u = set[s] ? count(mr & below) : count(mr) + count(mm & below);
            s_at[l + 32 * s] = u;
            if (first[s]) {
                unsigned who = 0, rank = 0;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const unsigned of = (unsigned)(same[s] >> (8 * n)) & 255u;
                    if (of) who |= 1u << n;
                    rank |= ((unsigned)(__ffs(of) - 1) & kNotRouted) << (4 * n);
                }
                s_users[u] = who;
                s_rank[u] = rank;
                s_expert[u] = e[s].checked(G, Ly, id[s]);
            }
        }
        if (l == 0) {
            const int taken = il == 0 ? 0 : s_land_next;
            s_union = count(mr) + count(mm);
            s_resident = count(mr);
            s_land = taken;
            s_land_next = taken + count(mm);
        }
    }
    lds_sync();
}

// ---------------------------------------------------------------------------------------------
// Gate and up projections

// The lookup table of a type that has one
template <class T>
__device__ __forceinline__ const char* lookup_table(const Here& me) {
#if DRAFT
    static_assert(T::LDS_BYTES == 0, "the draft chain has no room for a table");
#else
    if constexpr (T::LDS_BYTES > 0) {
        lds_sync();
        T::init_lds(s_tab, me.t);
        lds_sync();
        return s_tab;
    }
#endif
    return nullptr;
}
// Output of a hidden unit
__device__ __forceinline__ float swiglu(float gate, float up) { return gate / (1.f + expf(-gate)) * up; }

// Quantized hidden vectors, in blocks of 32 hidden units of one expert for one token. A workgroup takes the rows of the gate and up projections in units of 32, the units u % kUnits of the experts
// u / kUnits, and quantizes what it computes: its waves have different rows of a block and pass them on in LDS, block j of the workgroup in HiddenLds::at(j). There are at most 8 blocks per token,
// because a workgroup takes at most one unit of an expert.
constexpr int kUnits = kFF / 32;
static_assert(kMinWg - kMinWg / 4 >= kUnits, "too few workgroups beside the lanes (lanes_of)");
template <class T, int N>
struct HiddenLds {
    static constexpr int STAGED = N * act_bytes(kE), BLOCK = 32 * 4;   // bytes of s_x that hold the activations; of a block
    static constexpr bool IN_X = STAGED + 8 * N * BLOCK <= kXBytes;
#if DRAFT
    static_assert(IN_X);
    static constexpr int BLOCKS = 8 * N;
#else
    static constexpr int TAB = T::LDS_BYTES, BLOCKS = IN_X || (int)sizeof s_tab - TAB >= 8 * N * BLOCK ? 8 * N : ((int)sizeof s_tab - TAB) / BLOCK;   // the rest go through PGlobalW::moe_h
#endif
    static constexpr bool SPILLS = BLOCKS < 8 * N;
    __device__ __forceinline__ static float* at(int j) {
#if !DRAFT
        if constexpr (!IN_X) return reinterpret_cast<float*>(s_tab + TAB + j * BLOCK);
#endif
        return reinterpret_cast<float*>(s_x + STAGED + j * BLOCK);
    }
};
// Behind the last row of all waves: the blocks of the units first, first + step, .. below `units` of the experts from `expert` on, one wave each. memory: all of them are in moe_h
template <class T, int NT>
__device__ __forceinline__ void quantize_hidden(const PGlobalW* G, int first, int step, int units, int expert, bool memory, const Here& me) {
    using Lds = HiddenLds<T, NT>;
    const bool fence = memory || Lds::SPILLS;
    if (fence) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_sync();
    if (fence) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    Entries<NT> users;
#pragma unroll
    for (int r = 0; r < Entries<NT>::REGS; ++r) users.v[r] = (int)s_users[min(me.lane + 32 * r, kMaxU - 1)];
    int j = 0;
#pragma clang loop unroll(disable)
    for (int u = first; u < units; u += step) {
        const int e = expert + u / kUnits, k = u % kUnits;
        const unsigned m = NT == 1 ? 1u : (unsigned)users[e];
#pragma clang loop unroll(disable)
        for (int n = 0; n < NT; ++n) {
            if (!((m >> n) & 1u)) continue;
            const int mine = j++;
            if ((mine & 7) != me.wave) continue;
            const size_t v = e * kWMax + n;
            const float x = memory || mine >= Lds::BLOCKS ? G->moe_h[v * kFF + k * 32 + me.lane] : Lds::at(mine)[me.lane];
            put_quant(G->xq_h, G->xm_h, kFF, (int)v, k, quantize(x));
        }
    }
}

// Rows of the resident experts: the workgroup takes the units first, first + step, .. below `units`. Both matrices of a row are computed together
template <class T, int N, int RPW>
struct GateSrc {
    using Sh = RowShape<T, kE>;
    static constexpr int TPU = 32 / (8 * RPW);   // steps per unit
    static_assert(8 * RPW * TPU == 32);
    static constexpr bool MASKED = N > 1;
    using Lds = HiddenLds<T, N>;
    struct Aux {};
    float PK_AS* const h;       // [expert][kWMax][kFF]
    const int first, step, units, last, wave;
    Entries<N> g[2], u[2];      // addresses of the experts, halves
    Entries<N> users;           // the tokens that go to them
    unsigned before;            // lane i: blocks of the workgroup's units in front of the i-th one
    __device__ __forceinline__ GateSrc(float PK_AS* h_, int experts, int first_, int step_, const Here& me)
        : h(h_), first(first_), step(step_), units(experts * kUnits), last(last_tile(first_, step_, experts * kUnits)), wave(me.wave) {
#pragma unroll
        for (int r = 0; r < Entries<N>::REGS; ++r) {
            const int e = min(me.lane + 32 * r, kMaxU - 1);
            const unsigned long long a = (unsigned long long)s_expert[e].gate, b = (unsigned long long)s_expert[e].up;
            g[0].v[r] = (int)(unsigned)a; g[1].v[r] = (int)(unsigned)(a >> 32);
            u[0].v[r] = (int)(unsigned)b; u[1].v[r] = (int)(unsigned)(b >> 32);
            users.v[r] = (int)s_users[e];
        }
        const int mine = first + me.lane * step, tokens = mine < units ? __popc(s_users[min(mine, units - 1) / kUnits]) : 0;
        before = 0;
#pragma unroll
        for (int bit = 0; bit < 3; ++bit) before += __popc((unsigned)__ballot((tokens >> bit) & 1) & ((1u << me.lane) - 1u)) << bit;
    }
    __device__ __forceinline__ int unit_of(int i) const { return min(first + i / TPU * step, last); }
    __device__ __forceinline__ bool more(int i) const { return first + i / TPU * step < units; }
    __device__ __forceinline__ unsigned mask(int i) const { return N == 1 ? 1u : (unsigned)users[unit_of(i) / kUnits]; }
    __device__ __forceinline__ int row_of(int i) const { return unit_of(i) % kUnits * 32 + (i % TPU * 8 + wave) * RPW; }
    __device__ __forceinline__ const uint8_t PK_AS* mat(const Entries<N> (&m)[2], int e) const { return (const uint8_t PK_AS*)(((unsigned long long)(unsigned)m[1][e] << 32) | (unsigned)m[0][e]); }
    __device__ __forceinline__ void bases(int i, const uint8_t PK_AS* (&b)[2 * RPW]) const {
        const int e = unit_of(i) / kUnits;
        const size_t at = (size_t)row_of(i) * Sh::RB;
        const uint8_t PK_AS *const mg = mat(g, e) + at, *const mu = mat(u, e) + at;
#pragma unroll
        for (int r = 0; r < RPW; ++r) { b[2 * r] = mg + r * Sh::RB; b[2 * r + 1] = mu + r * Sh::RB; }
    }
    __device__ __forceinline__ void load_aux(int, int, int, Aux&) const {}
    struct Place {
        int expert, row, block;     // block: that of the first token
        unsigned use;
    };
    __device__ __forceinline__ Place place(int i) const { return {unit_of(i) / kUnits, row_of(i), lane_of((int)before, i / TPU), mask(i)}; }
    __device__ __forceinline__ void store(const Place& p, int r, int n, const float (&v)[2], const Aux&) const {
        if (!((p.use >> n) & 1u)) return;
        const int j = p.block + (N > 1 ? __popc(p.use & ((1u << n) - 1u)) : 0), row = p.row + r;
        const float x = swiglu(v[0], v[1]);
        if (!Lds::SPILLS || j < Lds::BLOCKS) Lds::at(j)[row % 32] = x;
        else h[(size_t)(p.expert * kWMax + n) * kFF + row] = x;
    }
};

// Landing cell of the m-th missing expert of the block; null: none left
__device__ __forceinline__ uint8_t PK_AS* land_cell(const PGlobalW* G, int m) {
    const PSched* S = sched_of(G);
    const int i = uniform(s_land) + m;
    if (i >= S->nland) return nullptr;
    return (uint8_t PK_AS*)(S->cells + (unsigned long long)S->land[i] * 256u);
}
// The calling wave copies NM pieces of W 16-byte words
template <int NM, int W>
__device__ __forceinline__ void land(const uint8_t PK_AS* const (&from)[NM], uint8_t PK_AS* const (&to)[NM], int lane) {
    constexpr int NL = (NM * W + 31) / 32;
    u32x4 q[NL];
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int i = min(lane + 32 * j, NM * W - 1), m = i / W;
        q[j] = *(const u32x4a PK_AS*)(from[m] + (size_t)(i - m * W) * 16);
    }
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int i = min(lane + 32 * j, NM * W - 1), m = i / W;
        *(u32x4a PK_AS*)(to[m] + (size_t)(i - m * W) * 16) = q[j];
    }
}
// The row of a wave of a lane: one of the gate and one of the up projection of one expert
template <class T, int N>
struct LandSrc {
    static constexpr bool MASKED = N > 1;
    struct Aux {};
    float PK_AS* const h;       // hidden vectors of the expert, at the row
    const uint8_t PK_AS *const g, *const u;
    const unsigned use;
    __device__ __forceinline__ bool more(int i) const { return i < 1; }
    __device__ __forceinline__ unsigned mask(int) const { return use; }
    __device__ __forceinline__ void bases(int, const uint8_t PK_AS* (&b)[2]) const { b[0] = g; b[1] = u; }
    __device__ __forceinline__ void load_aux(int, int, int, Aux&) const {}
    __device__ __forceinline__ void store(int, int, int n, const float (&v)[2], const Aux&) const { if ((use >> n) & 1u) h[n * kFF] = swiglu(v[0], v[1]); }
};
// The missing experts R .. R + M - 1 of the union on lane `at` of nl, in units of 32 rows too. The values stay in memory until all are there: they may be more than LDS holds
template <int NT, class T>
__device__ __forceinline__ void gate_lane(const PGlobalW* G, const PLayer* Ly, const char* tab, int R, int M, int at, int nl, const Here& me) {
    using Sh = RowShape<T, kE>;
    constexpr int TPU = 32 / 8;   // tiles of a unit
    static_assert(Sh::RB % 16 == 0);
    const LdsX<T, kE, NT> act(me.lane);
    for (int i = 0; at + i / TPU * nl < M * kUnits; ++i) {
        const int unit = at + i / TPU * nl, m = unit / kUnits, e = R + m, row = unit % kUnits * 32 + i % TPU * 8 + me.wave;
        const uint8_t PK_AS* w[2] = {pin((const uint8_t PK_AS*)s_expert[e].gate) + (size_t)row * Sh::RB, pin((const uint8_t PK_AS*)s_expert[e].up) + (size_t)row * Sh::RB};
        if (uint8_t PK_AS* cell = land_cell(G, m)) {
            const unsigned* off = CONST_MEM(PCacheRng, Ly->xrng)->off;
            uint8_t PK_AS* const to[2] = {cell + off[0] + (size_t)row * Sh::RB, cell + off[1] + (size_t)row * Sh::RB};
            land<2, Sh::RB / 16>(w, to, me.lane);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent");   // the loads below see the copy, not a line that a neighbour cached before
            w[0] = to[0];
            w[1] = to[1];
        }
        const LandSrc<T, NT> src{G->moe_h + (size_t)e * kWMax * kFF + row, w[0], w[1], (unsigned)uniform((int)s_users[e])};
        Flow<T, kE, NT, 1, 2, 2, LandSrc<T, NT>> f(src, act, me.lane);
        f.begin();
        f.run(tab);
    }
}
// Top 8 of every token, the union, and the gate and up projections; the hidden vectors leave quantized, those of the shared expert too. log: where the experts of token n are written,
// [n * log_stride + rank]; null: nowhere
template <int NT, class T>
__device__ __forceinline__ void phase_gate_up(const PGlobalW* G, const PLayer* Ly, int il, bool sched, int PK_AS* log, int log_stride, const Here& me, Gate& gate) {
    const char* tab = lookup_table<T>(me);
    gate.pass();
    constexpr int FREE = NT > 4 ? NT : 4;   // the first of them
    if (me.wave < NT) top8(G->rlog + me.wave * 256, s_id + me.wave * 8, s_share + me.wave * 8, log && me.wg == 0 ? log + (size_t)me.wave * log_stride : nullptr, me.lane);
    else if (me.wave >= FREE) {
        for (int i = me.wg * (8 - FREE) + me.wave - FREE; i < NT * kUnits; i += me.nwg * (8 - FREE)) {   // the shared expert's, by waves that would wait
            const int b = i % kUnits, ch = b * 32 + me.lane;
            const size_t n = i / kUnits;
            put_quant(G->xq_s, G->xm_s, kFF, (int)n, b, quantize(silu(G->shg[n * kFF + ch]) * G->shu[n * kFF + ch]));
        }
    }
    lds_sync();
    make_union<NT>(G, Ly, il, sched, me);
    const int R = uniform(s_resident), M = uniform(s_union) - R, nl = lanes_of(G, M), nr = me.nwg - nl;
    if (me.wg == 0 && me.t == 0) {
        __hip_atomic_fetch_add((unsigned*)&G->ctl->usum, (unsigned)(R + M), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_fetch_add((unsigned*)&G->ctl->missed, (unsigned)M, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_fetch_add((unsigned*)&G->ctl->ucnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    const bool lane = kLanes && me.wg >= nr;
    if (lane) {
        gate_lane<NT, T>(G, Ly, tab, R, M, me.wg - nr, nl, me);
    } else {
        using Src = GateSrc<T, NT, 2>;
        const Src src(G->moe_h, R, me.wg, nr, me);
        if (!src.more(0)) return;
        const LdsX<T, kE, NT> act(me.lane);
        Flow<T, kE, NT, 2, 2, 2, Src> f(src, act, me.lane);
        f.begin();
        f.run(tab);
    }
    quantize_hidden<T, NT>(G, lane ? me.wg - nr : me.wg, lane ? nl : nr, (lane ? M : R) * kUnits, lane ? R : 0, lane, me);
}

// ---------------------------------------------------------------------------------------------
// Down projections. A workgroup computes partial sums, one per route and row, for its tiles of kDownTile rows and adds them in the order of the routes at the end, so that the result does not depend on
// who computed them. Those of the resident experts lie in LDS, part[(tile * 8 NT + route) * kDownTile + row], those of the missing ones, from the lanes, in PGlobalW::moe_h ([route][kE]; the hidden
// vectors are quantized by now).
constexpr int kDownTile = 8;
constexpr int kDownTiles = 15;    // of a workgroup, at most
static_assert(kDownTiles * (kMinWg - kMinWg / 4) >= kE / kDownTile, "too few workgroups beside the lanes (lanes_of)");
static_assert(kDownTiles * TOKENS * 8 * kDownTile * 4 <= kXBytes, "the partial sums of a workgroup do not fit");

// The resident routes in ascending order (every wave computes the same list)
template <int NT>
struct Routes {
    int n = 0;             // how many
    Entries<NT> q;         // their numbers,
    Entries<NT> wlo, whi;  // the addresses of their down projections
    Entries<NT> u;         // and the numbers of their experts in the union
    __device__ __forceinline__ Routes(int R, int lane) {
        int* const list = reinterpret_cast<int*>(s_sum);
        static_assert(8 * NT <= sizeof s_sum / 4);
#pragma unroll
        for (int r = 0; r < Entries<NT>::REGS; ++r) {
            const int route = lane + 32 * r;
            const bool res = route < 8 * NT && s_at[route] < R;
            const unsigned m = (unsigned)__ballot(res);
            if (res) list[n + __popc(m & ((1u << lane) - 1u))] = route;   // the LDS operations of a wave execute in order, and the other waves write the same values
            n += __popc(m);
        }
        issued();
#pragma unroll
        for (int r = 0; r < Entries<NT>::REGS; ++r) {
            const int i = lane + 32 * r;
            q.v[r] = i < n ? list[i] : 0;
            u.v[r] = s_at[q.v[r]];
            const unsigned long long p = (unsigned long long)s_expert[u.v[r]].down;
            wlo.v[r] = (int)(unsigned)p;
            whi.v[r] = (int)(unsigned)(p >> 32);
        }
    }
};
// The resident experts. A work item is one tile of one route: one step of weights for one wave. Two routes with the same expert read the same weights, the second time from L2.
template <class T, int NT, int DEP>
struct DownFlow {
    using L = LaneAt<T>;
    using Sh = RowShape<T, kFF>;
    static constexpr int RPW = kDownTile / Sh::RS;
    static_assert(Sh::NIT == 1 && RPW * Sh::RS == kDownTile, "a wave reads the rows of an item at once");
    struct Item { int at, q, u; const uint8_t PK_AS* w; };
    const Routes<NT>& routes;
    const uint8_t PK_AS *xq, *xm;
    const int tile, step, wave, lane, items, rcp;
    const L la;
    const XAt<T> xa;
    typename L::Raw raw[DEP][RPW];
    typename L::X x[DEP];

    __device__ __forceinline__ DownFlow(const PGlobalW* G, const Routes<NT>& r, int tile_, int step_, const Here& me)
        : routes(r), xq(pin((const uint8_t PK_AS*)G->xq_h)), xm(pin((const uint8_t PK_AS*)G->xm_h)), tile(tile_), step(step_), wave(me.wave), lane(me.lane),
          items((kE / kDownTile - tile_ + step_ - 1) / step_ * r.n), rcp(uniform((int)(65536.f * __builtin_amdgcn_rcpf((float)r.n))) + 1), la(Sh::lane_at(me.lane)), xa(Sh::block(me.lane), Sh::part(me.lane), false) {}
    __device__ __forceinline__ bool more(int g) const { return wave + 8 * g < items; }
    // Item g of this wave (past the end: the last one of the workgroup)
    __device__ __forceinline__ Item item(int g) const {
        const int i = min(wave + 8 * g, items - 1), j = (i * rcp) >> 16, p = i - j * routes.n;   // exact for i < 2^16 / n
        const int q = routes.q[p];
        const uint8_t PK_AS* w = (const uint8_t PK_AS*)(((unsigned long long)(unsigned)routes.whi[p] << 32) | (unsigned)routes.wlo[p]);
        return {(j * NT * 8 + q) * kDownTile, q, routes.u[p], w + (size_t)((tile + j * step) * kDownTile) * Sh::RB};
    }
    template <int SL, int... R>
    __device__ __forceinline__ void load_rows(const uint8_t PK_AS* w, std::integer_sequence<int, R...>) { ((raw[SL][R] = la.template load<R * Sh::RS * Sh::RB>(w)), ...); }
    template <int SL>
    __device__ __forceinline__ void weights(const Item& i) {
        load_rows<SL>(i.w, std::make_integer_sequence<int, RPW>{});
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void activations(const Item& i) {
        const size_t v = i.u * kWMax + (i.q >> 3);
        x[SL] = xa.template load<0, kFF>(xq + v * 2 * kFF, xm + v * rec_bytes(kFF));
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void compute(int g, const char* tab, float* part) {
        typename L::WU wu[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) L::arrive(raw[SL][r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = la.unpack(raw[SL][r], tab);
        x[SL].arrive();
        using Res = Grid<1, RPW>;
        static_assert(Res::K == RPW && RPW <= 1 << Sh::LL);
        Floats<RPW> a;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            a.v[r] = 0.f;
            L::add(wu[r], x[SL], a.v[r]);
        }
        const float v = lane_sums<Sh::LL, 1, Res::have()>(a).v[0];
        float* const out = part + item(g).at;
        if (Sh::place(lane) < RPW) out[Sh::place(lane) * Sh::RS + Sh::slot(lane)] = v;
    }
    // The weights of the first item: may stand in front of the barrier behind which the activations are valid
    __device__ __forceinline__ void begin() { weights<0>(item(0)); }
    template <int... J>
    __device__ __forceinline__ void ready(std::integer_sequence<int, J...>) { ((weights<J + 1>(item(J + 1)), activations<J + 1>(item(J + 1))), ...); }
    // Behind the barrier: the rest of the first DEP - 1 items, in the order of the loop
    __device__ __forceinline__ void ready() {
        activations<0>(item(0));
        ready(std::make_integer_sequence<int, DEP - 2>{});
    }
    template <int J>
    __device__ __forceinline__ void turn(int g0, const char* tab, float* part) {
        const Item next = item(g0 + J + DEP - 1);
        weights<(J + DEP - 1) % DEP>(next);
        activations<(J + DEP - 1) % DEP>(next);
        if constexpr (J > 0) if (!more(g0 + J)) return;
        compute<J>(g0 + J, tab, part);
    }
    template <int... J>
    __device__ __forceinline__ void turns(std::integer_sequence<int, J...>, int g0, const char* tab, float* part) { (turn<J>(g0, tab, part), ...); }
    __device__ __forceinline__ void run(const char* tab, float* part) {
        int g0 = 0;
        do turns(std::make_integer_sequence<int, DEP>{}, g0, tab, part);
        while (more(g0 += DEP));
    }
};
// The missing experts R .. R + M - 1 of the union on lane `at` of nl: a wave takes a tile of an expert for all tokens. The copies need nothing of the phase before, so they come first and in front of
// the barrier: a lane that was done early there does not wait.
template <int NT, class T>
__device__ __forceinline__ void down_lane(const PGlobalW* G, const PLayer* Ly, const char* tab, int R, int M, int at, int nl, const Here& me, Gate& gate) {
    using Sh = RowShape<T, kFF>;
    constexpr int TILES = kE / kDownTile, BYTES = kDownTile * Sh::RB;
    static_assert(BYTES % 16 == 0);
    const unsigned off = CONST_MEM(PCacheRng, Ly->xrng)->off[2];
    for (int i = at + me.wave * nl; i < M * TILES; i += 8 * nl) {
        const int m = i / TILES, row = i % TILES * kDownTile;
        uint8_t PK_AS* const cell = land_cell(G, m);
        if (!cell) break;            // none for the later ones either
        const uint8_t PK_AS* const from[1] = {pin((const uint8_t PK_AS*)s_expert[R + m].down) + (size_t)row * Sh::RB};
        uint8_t PK_AS* const to[1] = {cell + off + (size_t)row * Sh::RB};
        land<1, BYTES / 16>(from, to, me.lane);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    gate.pass();
    for (int i = at + me.wave * nl; i < M * TILES; i += 8 * nl) {
        const int m = i / TILES, e = R + m, row = i % TILES * kDownTile;
        uint8_t PK_AS* const cell = land_cell(G, m);
        const uint8_t PK_AS* const w = (cell ? cell + off : pin((const uint8_t PK_AS*)s_expert[e].down)) + (size_t)row * Sh::RB;
        Shot<T, kFF, NT, kDownTile> shot(me.lane);
        shot.weights(w);
        shot.activations(G->xq_h + (size_t)e * kWMax * 2 * kFF, (const char PK_AS*)G->xm_h + (size_t)e * kWMax * rec_bytes(kFF));
        const unsigned rank = (unsigned)uniform((int)s_rank[e]);
        shot.compute(tab, [&](int n, int r, float v) {
            const unsigned k = (rank >> (4 * n)) & 15u;
            if (k != kNotRouted) G->moe_h[(size_t)(n * 8 + k) * kE + row + r] = v;
        });
    }
}
// Adds the partial sums of a workgroup's tiles, a row for a token per thread
template <int NT>
__device__ __forceinline__ void down_combine(const PGlobalW* G, const float* part, int R, int M, int nr, const Here& me) {
    constexpr int OF_TILE = NT * kDownTile;
    if (me.wg >= nr) return;
    const int tiles = (kE / kDownTile - me.wg + nr - 1) / nr;
    for (int i = me.t; i < tiles * OF_TILE; i += 256) {
        const int j = i / OF_TILE, n = i % OF_TILE / kDownTile, r = i % kDownTile, row = (me.wg + j * nr) * kDownTile + r;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = n * 8 + k;
            sum += s_share[q] * (M == 0 || s_at[q] < R ? part[(j * NT * 8 + q) * kDownTile + r] : G->moe_h[(size_t)q * kE + row]);
        }
        G->routed[(size_t)n * kE + row] = sum;
    }
}
// The down projections of the routed experts (T) and of the shared one (TS)
template <int NT, class T, class TS>
__device__ __forceinline__ void phase_expert_down(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    constexpr int ROWS = !DRAFT ? (NT > 4 ? 6 : 7) : TS::BE == 32 ? 5 : 6;   // rows of the shared expert that a wave computes at once: 37 workgroups beside the lanes (43 for five tokens) take all of them in one round, 52 those of the draft
    using Shared = Shot<TS, kFF, NT, ROWS>;
    const int R = uniform(s_resident), M = uniform(s_union) - R, nl = lanes_of(G, M), nr = me.nwg - nl;
    float* const part = reinterpret_cast<float*>(s_x);
    const char* tab = lookup_table<T>(me);
    if (kLanes && me.wg >= nr) {
        down_lane<NT, T>(G, Ly, tab, R, M, me.wg - nr, nl, me, gate);
    } else {
        const Routes<NT> routes(R, me.lane);
        DownFlow<T, NT, 2> f(G, routes, me.wg, nr, me);
        const bool any = f.more(0);
        const uint8_t PK_AS* const w = pin((const uint8_t PK_AS*)Ly->sh_down.w);
        const int waves = nr * 8, shots = waves * ((kE + waves * ROWS - 1) / (waves * ROWS));
        const auto first_row = [&](int i) { return min(i * kE / shots, kE - ROWS); };   // even shares; what two waves have in common comes out the same
        const auto finish = [&](Shared& sh, int i) {
            const int row = first_row(i);
            sh.compute(nullptr, [&](int n, int r, float v) { G->shout[(size_t)n * kE + row + r] = v; });
        };
        int i = me.wg * 8 + me.wave;
        {
            Shared sh(me.lane);
            sh.weights(w + (size_t)first_row(i) * RowShape<TS, kFF>::RB);
            if (any) f.begin();
            gate.pass();
            sh.activations(G->xq_s, G->xm_s);
            if (any) f.ready();
            finish(sh, i);
            if (any) f.run(tab, part);
        }
        for (i += waves; i < shots; i += waves) {   // a small grid
            Shared sh(me.lane);
            sh.weights(w + (size_t)first_row(i) * RowShape<TS, kFF>::RB);
            sh.activations(G->xq_s, G->xm_s);
            finish(sh, i);
        }
    }
    if (M == 0) lds_sync();
    else if (!gate.next()) return;
    down_combine<NT>(G, part, R, M, nr, me);
}
