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
#include "iq_lds_init.h"

// Of the block in work, in LDS from P_GATE_UP to P_EXPERT_DOWN
__shared__ int s_id[kMaxU];              // expert of route q
__shared__ float s_share[kMaxU];         // its share in the output
__shared__ int s_at[kMaxU];              // its number in the union: the resident experts come first
__shared__ int s_union, s_resident;      // experts in the union, resident ones
__shared__ PExpert s_expert[kMaxU];      // of the union: addresses,
__shared__ unsigned s_users[kMaxU];      // tokens (bit n),
__shared__ unsigned s_rank[kMaxU];       // rank of the expert in the top 8 of token n (byte n; 0xFF: not routed)
__shared__ int s_land, s_land_next;      // landing cells taken by the missing experts of the blocks before; the same with this block

#if DRAFT
constexpr bool kLanes = false;           // the experts of the MTP block stay in VRAM
#else
constexpr bool kLanes = true;
#endif
__device__ __forceinline__ const PSched* sched_of(const PGlobalW* G) { return CONST_MEM(PSched, G->sched); }
__device__ __forceinline__ int lanes_of(const PGlobalW* G, int missing) { return kLanes && missing > 0 ? min(sched_of(G)->lanes, G->n_wg / 4) : 0; }

// ---------------------------------------------------------------------------------------------
// Router, gate and up projection of the shared expert, and the weight of its output. The activations stay in s_x of every workgroup: the gate and up projections of the routed experts need them too.
template <int NT, class T>
__device__ __forceinline__ void phase_route(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    const int wg = me.wg, nwg = me.nwg - 1;   // the last one has the dot products
    Stage<kE, 2 * NT> x;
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
    float_flow<false, kE, NT, 2, 4>(router, G->a_f32, kE, me, next_tile(wg, nwg, TILES), nwg, gate);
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

// One entry of a block's expert table. The host changes the table between passes, so the loads are atomic: they do not come from a cache line of an earlier pass. With an expert cache every
// address is checked: one outside the host store and the arena is not followed but counted (the host reports it as an error after the pass), and the host's copy of the expert is read instead.
__device__ __forceinline__ PExpert table_entry(const PGlobalW* G, const PLayer* Ly, int id) {
    const unsigned long long* e = (const unsigned long long*)(Ly->experts + id);
    unsigned long long v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] = __hip_atomic_load(e + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const PCacheRng* r = CONST_MEM(PCacheRng, Ly->xrng);
    if (kLanes && Ly->xrng && r->host_lo) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if ((v[k] >= r->host_lo && v[k] < r->host_hi) || (v[k] >= r->arena_lo && v[k] < r->arena_hi)) continue;
            Ctl PK_AS* c = G->ctl;
            __hip_atomic_fetch_add((unsigned*)&c->bad_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            c->bad_blk = (unsigned)Ly->blk; c->bad_id = (unsigned)id; c->bad_k = (unsigned)k; c->bad_val = v[k];
            v[k] = r->host_lo + (unsigned long long)id * r->stride + r->off[k];
        }
    }
    return {(const void PK_AS*)v[0], (const void PK_AS*)v[1], (const void PK_AS*)v[2]};
}
// The union of the routes in s_id, by the first wave: numbered in the order of the first route, resident experts first. sched: PSched is valid, else every expert counts as resident.
template <int NT>
__device__ __forceinline__ void make_union(const PGlobalW* G, const PLayer* Ly, int il, bool sched, const Here& me) {
    static_assert(kMaxU <= 32 && kWMax <= 4, "a wave has a lane per route, a word a byte per token");
    if (me.wave == 0) {
        const int l = me.lane;
        unsigned long long in[4] = {~0ull, ~0ull, ~0ull, ~0ull};
        if (kLanes && sched) {
#pragma unroll
            for (int i = 0; i < 4; ++i) in[i] = sched_of(G)->res[il][i];
        }
        const bool act = l < NT * 8;
        const int id = act ? s_id[l] : -1 - l;
        unsigned same = (unsigned)__ballot(act);   // routes with the expert of this lane
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            const bool set = (id >> bit) & 1;
            const unsigned ones = (unsigned)__ballot(set);
            same &= set ? ones : ~ones;
        }
        const int f = __ffs(same) - 1;
        const bool first = f == l && act;
        const unsigned long long word = id & 128 ? (id & 64 ? in[3] : in[2]) : (id & 64 ? in[1] : in[0]);
        const bool resident = (word >> (id & 63)) & 1;
        const unsigned mr = (unsigned)__ballot(first && resident), mm = (unsigned)__ballot(first && !resident);
        if (act) {
            const unsigned below = (1u << f) - 1u;
            const int u = resident ? __popc(mr & below) : __popc(mr) + __popc(mm & below);
            s_at[l] = u;
            if (first) {
                unsigned who = 0;
#pragma unroll
                for (int n = 0; n < kWMax; ++n) if (same & (255u << (8 * n))) who |= 1u << n;
                s_users[u] = who;
                s_rank[u] = 0xFFFFFFFFu;   // in front of the bytes below: the LDS operations of a wave execute in order
                s_expert[u] = table_entry(G, Ly, id);
            }
            reinterpret_cast<unsigned char*>(s_rank)[u * 4 + (l >> 3)] = (unsigned char)(l & 7);
        }
        if (l == 0) {
            const int taken = il == 0 ? 0 : s_land_next;
            s_union = __popc(mr) + __popc(mm);
            s_resident = __popc(mr);
            s_land = taken;
            s_land_next = taken + __popc(mm);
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

// Rows of the resident experts: tile i belongs to expert i / TPP of the union, both matrices of a row are computed together
template <class T, int N, int RPW>
struct GateSrc {
    using Sh = RowShape<T, kE>;
    static constexpr int RPT = 8 * RPW * Sh::RS, TPP = kFF / RPT;
    static constexpr bool MASKED = N > 1;
    struct Aux {};
    float PK_AS* const h;       // [expert][kWMax][kFF]
    const int tile, step, tiles, last, wave;
    unsigned g[2], u[2], use;   // lane i: addresses of expert i and the tokens that go to it
    __device__ __forceinline__ GateSrc(float PK_AS* h_, int experts, int tile_, int step_, const Here& me)
        : h(h_), tile(tile_), step(step_), tiles(experts * TPP), last(last_tile(tile_, step_, experts * TPP)), wave(me.wave) {
        const int e = min(me.lane, kMaxU - 1);
        const unsigned long long a = (unsigned long long)s_expert[e].gate, b = (unsigned long long)s_expert[e].up;
        g[0] = (unsigned)a; g[1] = (unsigned)(a >> 32);
        u[0] = (unsigned)b; u[1] = (unsigned)(b >> 32);
        use = s_users[e];
    }
    __device__ __forceinline__ int tile_of(int i) const { return min(tile + i * step, last); }
    __device__ __forceinline__ bool more(int i) const { return tile + i * step < tiles; }
    __device__ __forceinline__ unsigned mask(int i) const { return N == 1 ? 1u : (unsigned)lane_of((int)use, tile_of(i) / TPP); }
    __device__ __forceinline__ const uint8_t PK_AS* mat(const unsigned (&m)[2], int e) const { return (const uint8_t PK_AS*)(((unsigned long long)(unsigned)lane_of((int)m[1], e) << 32) | (unsigned)lane_of((int)m[0], e)); }
    __device__ __forceinline__ void bases(int i, const uint8_t PK_AS* (&b)[2 * RPW]) const {
        const int t = tile_of(i), e = t / TPP;
        const size_t first = (size_t)((t % TPP * 8 + wave) * (RPW * Sh::RS)) * Sh::RB;
        const uint8_t PK_AS *const mg = mat(g, e) + first, *const mu = mat(u, e) + first;
#pragma unroll
        for (int r = 0; r < RPW; ++r) { b[2 * r] = mg + r * Sh::RS * Sh::RB; b[2 * r + 1] = mu + r * Sh::RS * Sh::RB; }
    }
    __device__ __forceinline__ void load_aux(int, Aux&) const {}
    __device__ __forceinline__ void store(int i, int r, int rs, const float (&v)[N][2], const Aux&) const {
        const int t = tile_of(i), e = t / TPP, row = (t % TPP * 8 + wave) * (RPW * Sh::RS) + r * Sh::RS + rs;
        const unsigned m = mask(i);
#pragma unroll
        for (int n = 0; n < N; ++n) if ((m >> n) & 1u) h[(size_t)(e * kWMax + n) * kFF + row] = swiglu(v[n][0], v[n][1]);
    }
};

// Landing cell of the m-th missing expert of the block; null: none left
__device__ __forceinline__ uint8_t PK_AS* land_cell(const PGlobalW* G, int m) {
    const PSched* S = sched_of(G);
    const int i = uniform(s_land) + m;
    if (i >= S->nland) return nullptr;
    return (uint8_t PK_AS*)(S->arena + (unsigned long long)S->land[i] * 256u);
}
// The calling wave copies NM pieces of W 16-byte words. Its later loads see the copy: the stores are complete at L2, and the line that a neighbour's load may have cached before is dropped.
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
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent");
}
// Rows of a wave of a lane: RS rows of the gate and of the up projection of one expert, one group
template <class T, int N>
struct LandSrc {
    static constexpr bool MASKED = N > 1;
    struct Aux {};
    float PK_AS* const h;       // hidden vectors of the expert, at the first row
    const uint8_t PK_AS *const g, *const u;
    const unsigned use;
    __device__ __forceinline__ bool more(int i) const { return i < 1; }
    __device__ __forceinline__ unsigned mask(int) const { return use; }
    __device__ __forceinline__ void bases(int, const uint8_t PK_AS* (&b)[2]) const { b[0] = g; b[1] = u; }
    __device__ __forceinline__ void load_aux(int, Aux&) const {}
    __device__ __forceinline__ void store(int, int, int rs, const float (&v)[N][2], const Aux&) const {
#pragma unroll
        for (int n = 0; n < N; ++n) if ((use >> n) & 1u) h[(size_t)n * kFF + rs] = swiglu(v[n][0], v[n][1]);
    }
};
// The missing experts R .. R + M - 1 of the union on lane `at` of nl
template <int NT, class T>
__device__ __forceinline__ void gate_lane(const PGlobalW* G, const PLayer* Ly, const char* tab, int R, int M, int at, int nl, const Here& me) {
    using Sh = RowShape<T, kE>;
    constexpr int TPP = kFF / (8 * Sh::RS), BYTES = Sh::RS * Sh::RB;
    static_assert(BYTES % 16 == 0);
    const LdsX<T, kE, NT> act(me.lane);
    for (int tile = at; tile < M * TPP; tile += nl) {
        const int m = tile / TPP, e = R + m, row = (tile % TPP * 8 + me.wave) * Sh::RS;
        const uint8_t PK_AS* w[2] = {pin((const uint8_t PK_AS*)s_expert[e].gate) + (size_t)row * Sh::RB, pin((const uint8_t PK_AS*)s_expert[e].up) + (size_t)row * Sh::RB};
        if (uint8_t PK_AS* cell = land_cell(G, m)) {
            const unsigned* off = CONST_MEM(PCacheRng, Ly->xrng)->off;
            uint8_t PK_AS* const to[2] = {cell + off[0] + (size_t)row * Sh::RB, cell + off[1] + (size_t)row * Sh::RB};
            land<2, BYTES / 16>(w, to, me.lane);
            w[0] = to[0];
            w[1] = to[1];
        }
        const LandSrc<T, NT> src{G->moe_h + (size_t)e * kWMax * kFF + row, w[0], w[1], (unsigned)uniform((int)s_users[e])};
        Flow<T, kE, NT, 1, 2, 2, LandSrc<T, NT>> f(src, act, me.lane);
        f.begin();
        f.run(tab);
    }
}
// Top 8 of every token, the union, and the gate and up projections. log: where the experts of token n are written, [n * log_stride + rank]; null: nowhere
template <int NT, class T>
__device__ __forceinline__ void phase_gate_up(const PGlobalW* G, const PLayer* Ly, int il, bool sched, int PK_AS* log, int log_stride, const Here& me, Gate& gate) {
    const char* tab = lookup_table<T>(me);
    gate.pass();
    if (me.wave < NT) top8(G->rlog + me.wave * 256, s_id + me.wave * 8, s_share + me.wave * 8, log && me.wg == 0 ? log + (size_t)me.wave * log_stride : nullptr, me.lane);
    lds_sync();
    make_union<NT>(G, Ly, il, sched, me);
    const int R = uniform(s_resident), M = uniform(s_union) - R, nl = lanes_of(G, M), nr = me.nwg - nl;
    if (me.wg == 0 && me.t == 0) {
        __hip_atomic_fetch_add((unsigned*)&G->ctl->usum, (unsigned)(R + M), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_fetch_add((unsigned*)&G->ctl->ucnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if constexpr (kLanes) if (me.wg >= nr) { gate_lane<NT, T>(G, Ly, tab, R, M, me.wg - nr, nl, me); return; }
    using Src = GateSrc<T, NT, 2>;
    const Src src(G->moe_h, R, me.wg, nr, me);
    if (!src.more(0)) return;
    const LdsX<T, kE, NT> act(me.lane);
    Flow<T, kE, NT, 2, 2, 2, Src> f(src, act, me.lane);
    f.begin();
    f.run(tab);
}

// ---------------------------------------------------------------------------------------------
// Quantization of the hidden vectors: those of the routes, then the shared expert's. A wave takes a block of 32.
template <int NT>
__device__ __forceinline__ void phase_hidden(const PGlobalW* G, const Here& me) {
    constexpr int BLOCKS = kFF / 32, ROUTED = NT * 8 * BLOCKS;
    for (int i = me.wg * 8 + me.wave; i < ROUTED + NT * BLOCKS; i += me.nwg * 8) {
        const int b = i % BLOCKS, ch = b * 32 + me.lane;
        if (i < ROUTED) {
            const int q = i / BLOCKS;
            const size_t v = (size_t)uniform(s_at[q]) * kWMax + (q >> 3);   // of the route
            put_quant(G->xq_h + v * 2 * kFF, (XMeta*)G->xm_h + v * 2 * BLOCKS, kFF, b, quantize(G->moe_h[v * kFF + ch]));
        } else {
            const size_t n = (i - ROUTED) / BLOCKS;
            put_quant(G->xq_s + n * 2 * kFF, (XMeta*)G->xm_s + n * 2 * BLOCKS, kFF, b, quantize(silu(G->shg[n * kFF + ch]) * G->shu[n * kFF + ch]));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Down projections. A workgroup computes partial sums, one per route and row, for its tiles of kDownTile rows and adds them in the order of the routes at the end, so that the result does not depend on
// who computed them. Those of the resident experts lie in LDS, part[(tile * 8 NT + route) * kDownTile + row], those of the missing ones, from the lanes, in PGlobalW::moe_h ([route][kE]; the hidden
// vectors are quantized by now).
constexpr int kDownTile = 8;
constexpr int kDownTiles = 15;    // of a workgroup, at most
static_assert(kDownTiles * (kMinWg - kMinWg / 4) >= kE / kDownTile, "too few workgroups beside the lanes (lanes_of)");
static_assert(kDownTiles * kWMax * 8 * kDownTile * 4 <= kXBytes, "the partial sums of a workgroup do not fit");

// The resident routes, one per lane in ascending order (every wave computes the same list)
struct Routes {
    int n;                 // how many
    int q;                 // lane i: the i-th of them,
    unsigned wlo, whi;     // the address of its down projection
    int u;                 // and its expert's number in the union
    __device__ __forceinline__ Routes(int nq, int R, int lane) {
        int* const list = reinterpret_cast<int*>(s_sum);
        const bool res = lane < nq && s_at[lane] < R;
        const unsigned m = (unsigned)__ballot(res);
        n = __popc(m);
        if (res) list[__popc(m & ((1u << lane) - 1u))] = lane;   // the LDS operations of a wave execute in order, and the other waves write the same values
        issued();
        q = lane < n ? list[lane] : 0;
        u = s_at[q];
        const unsigned long long p = (unsigned long long)s_expert[u].down;
        wlo = (unsigned)p;
        whi = (unsigned)(p >> 32);
    }
};
// The resident experts. A work item is one tile of one route: one step of weights for one wave. Two routes with the same expert read the same weights, the second time from L2.
template <class T, int NT, int DEP>
struct DownFlow {
    using V = V2<T>;
    using Sh = RowShape<T, kFF>;
    static constexpr int RPW = kDownTile / Sh::RS;
    static_assert(Sh::NIT == 1 && RPW * Sh::RS == kDownTile, "a wave reads the rows of an item at once");
    struct Item { int at, q, u; const uint8_t PK_AS* w; };
    const Routes& routes;
    const uint8_t PK_AS *xq, *xm;
    const int tile, step, wave, lane, items, rcp;
    const LaneAt<T> la;
    const LaneX<T, kFF> lx;
    typename V::Raw raw[DEP][RPW];
    typename LaneX<T, kFF>::Raw x[DEP][2];

    __device__ __forceinline__ DownFlow(const PGlobalW* G, const Routes& r, int tile_, int step_, const Here& me)
        : routes(r), xq(pin((const uint8_t PK_AS*)G->xq_h)), xm(pin((const uint8_t PK_AS*)G->xm_h)), tile(tile_), step(step_), wave(me.wave), lane(me.lane),
          items((kE / kDownTile - tile_ + step_ - 1) / step_ * r.n), rcp(uniform((int)(65536.f * __builtin_amdgcn_rcpf((float)r.n))) + 1), la(Sh::lane_at(me.lane)), lx(Sh::block(me.lane), Sh::part(me.lane)) {}
    __device__ __forceinline__ bool more(int g) const { return wave + 8 * g < items; }
    // Item g of this wave (past the end: the last one of the workgroup)
    __device__ __forceinline__ Item item(int g) const {
        const int i = min(wave + 8 * g, items - 1), j = (i * rcp) >> 16, p = i - j * routes.n;   // exact for i < 2^16 / n
        const int q = lane_of(routes.q, p);
        const uint8_t PK_AS* w = (const uint8_t PK_AS*)(((unsigned long long)(unsigned)lane_of((int)routes.whi, p) << 32) | (unsigned)lane_of((int)routes.wlo, p));
        return {(j * NT * 8 + q) * kDownTile, q, lane_of(routes.u, p), w + (size_t)((tile + j * step) * kDownTile) * Sh::RB};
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
        const size_t v = (size_t)(i.u * kWMax + (i.q >> 3)) * 2;
        x[SL][0] = lx.template load<0>(xq + v * kFF, xm + v * (kFF / 32) * sizeof(XMeta));
        x[SL][1] = lx.template load<1>(xq + v * kFF, xm + v * (kFF / 32) * sizeof(XMeta));
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void compute(int g, const char* tab, float* part) {
        const int sub = Sh::part(lane);
        typename V::WU wu[RPW];
        float acc[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) LaneAt<T>::arrive(raw[SL][r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) { wu[r] = V::unpack(raw[SL][r], sub, tab); acc[r] = 0.f; }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const typename T::X a = lx.arrive(x[SL][t]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) V::dotu(wu[r], a, acc[r]);
        }
        reduce_slot<RPW>(acc, Sh::LL);
        float* const out = part + item(g).at;
        if (Sh::place(lane) == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) out[r * Sh::RS + Sh::slot(lane)] = acc[r];
        }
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
// The missing experts R .. R + M - 1 of the union on lane `at` of nl: a wave takes a tile of an expert for all tokens
template <int NT, class T>
__device__ __forceinline__ void down_lane(const PGlobalW* G, const PLayer* Ly, const char* tab, int R, int M, int at, int nl, const Here& me) {
    using Sh = RowShape<T, kFF>;
    constexpr int TILES = kE / kDownTile, BYTES = kDownTile * Sh::RB;
    static_assert(BYTES % 16 == 0);
    for (int i = at + me.wave * nl; i < M * TILES; i += 8 * nl) {
        const int m = i / TILES, e = R + m, row = i % TILES * kDownTile;
        const uint8_t PK_AS* w = pin((const uint8_t PK_AS*)s_expert[e].down) + (size_t)row * Sh::RB;
        if (uint8_t PK_AS* cell = land_cell(G, m)) {
            const uint8_t PK_AS* const from[1] = {w};
            uint8_t PK_AS* const to[1] = {cell + CONST_MEM(PCacheRng, Ly->xrng)->off[2] + (size_t)row * Sh::RB};
            land<1, BYTES / 16>(from, to, me.lane);
            w = to[0];
        }
        Shot<T, kFF, NT, kDownTile> shot(me.lane);
        shot.weights(w);
        shot.activations(G->xq_h + (size_t)e * kWMax * 2 * kFF, (const XMeta PK_AS*)G->xm_h + (size_t)e * kWMax * 2 * (kFF / 32));
        const unsigned rank = (unsigned)uniform((int)s_rank[e]);
        shot.compute(tab, [&](int n, int r, float v) {
            const unsigned k = (rank >> (8 * n)) & 255u;
            if (k < 8) G->moe_h[(size_t)(n * 8 + k) * kE + row + r] = v;
        });
    }
}
// Adds the partial sums of a workgroup's tiles, one wave per tile
template <int NT>
__device__ __forceinline__ void down_combine(const PGlobalW* G, const float* part, int R, int M, int nr, const Here& me) {
    const int n = me.lane >> 3, r = me.lane & 7;
    if (me.wg >= nr || n >= NT) return;
    float share[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) share[k] = s_share[n * 8 + k];
    for (int j = me.wave; me.wg + j * nr < kE / kDownTile; j += 8) {
        const int row = (me.wg + j * nr) * kDownTile + r;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = n * 8 + k;
            sum += share[k] * (M == 0 || s_at[q] < R ? part[(j * NT * 8 + q) * kDownTile + r] : G->moe_h[(size_t)q * kE + row]);
        }
        G->routed[(size_t)n * kE + row] = sum;
    }
}
// The down projections of the routed experts (T) and of the shared one (TS)
template <int NT, class T, class TS>
__device__ __forceinline__ void phase_expert_down(const PGlobalW* G, const PLayer* Ly, const Here& me, Gate& gate) {
    constexpr int ROWS = TS::BE == 32 ? 5 : 6;   // rows of the shared expert per wave: 410 or 342 waves take all of them
    using Shared = Shot<TS, kFF, NT, ROWS>;
    const int R = uniform(s_resident), M = uniform(s_union) - R, nl = lanes_of(G, M), nr = me.nwg - nl;
    float* const part = reinterpret_cast<float*>(s_x);
    const char* tab = lookup_table<T>(me);
    if (kLanes && me.wg >= nr) {
        gate.pass();
        down_lane<NT, T>(G, Ly, tab, R, M, me.wg - nr, nl, me);
    } else {
        const Routes routes(NT * 8, R, me.lane);
        DownFlow<T, NT, 2> f(G, routes, me.wg, nr, me);
        const bool any = f.more(0);
        const uint8_t PK_AS* const w = pin((const uint8_t PK_AS*)Ly->sh_down.w);
        const auto first_row = [](int i) { return min(i * ROWS, kE - ROWS); };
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
        for (i += nr * 8; i * ROWS < kE; i += nr * 8) {   // a small grid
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
