// The routed experts of a window in the shell build: the projections of the resident experts as pipelined loops, the missing ones on the miss lanes (moe_lanes.h).
//
// A route is one of the eight experts of one token: q = 8 * token + rank. The union of the window's experts, its order (resident ones first) and the pointers come from build_union_lanes.
#pragma once
#include "gemv_flow.h"

// One activation block of a lane in registers, as it comes from memory: for loops whose activations are too many for LDS. load<VT>: virtual token VT (two terms per token) of a vector of COLS values
template <class T, int COLS>
struct LaneX {
    using Raw = typename T::X;
    int blk, sub;
    __device__ __forceinline__ LaneX(int b, int s) : blk(b), sub(s) {}
    template <int VT> __device__ __forceinline__ Raw load(const uint8_t PK_AS* q, const uint8_t PK_AS* m) const { return T::load_x((const int8_t*)q, (const XMeta*)m, COLS, VT, blk, sub); }
    __device__ __forceinline__ typename T::X arrive(Raw& r) const { need(r.lo, r.hi, r.d); return r; }
};
template <bool Q5, int COLS>
struct LaneX<PolK45<Q5>, COLS> {
    struct Raw { u32x4 lo, hi, m; };   // m: the metadata of the two 32-element blocks
    unsigned qo, mo;
    int half;
    __device__ __forceinline__ LaneX(int b, int s) : qo(byte_off(b * 256 + 64 * (s >> 1) + 16 * (s & 1))), mo(byte_off((b * 8 + 2 * (s >> 1)) * (int)sizeof(XMeta))), half(s & 1) {}
    template <int VT> __device__ __forceinline__ Raw load(const uint8_t PK_AS* q, const uint8_t PK_AS* m) const {
        return {at<u32x4, VT * COLS>(q, qo), at<u32x4, VT * COLS + 32>(q, qo), at<u32x4, VT * (COLS / 32) * (int)sizeof(XMeta)>(m, mo)};
    }
    __device__ __forceinline__ typename PolK45<Q5>::X arrive(Raw& r) const {
        need(r.lo, r.hi, r.m);
        const auto sum = [&](unsigned v) { return half ? (int)(int16_t)(v >> 16) : (int)(int16_t)(v & 0xFFFFu); };
        return {r.lo, r.hi, as_f((int)r.m.x), as_f((int)r.m.z), sum(r.m.y), sum(r.m.w)};
    }
};
template <int COLS>
struct LaneX<PolQ8_0, COLS> {
    struct Raw { u32x4 q; float d; };
    unsigned qo, mo;
    __device__ __forceinline__ LaneX(int b, int s) : qo(byte_off(b * 32 + 16 * s)), mo(byte_off(b * (int)sizeof(XMeta))) {}
    template <int VT> __device__ __forceinline__ Raw load(const uint8_t PK_AS* q, const uint8_t PK_AS* m) const {
        return {at<u32x4, VT * COLS>(q, qo), at<float, VT * (COLS / 32) * (int)sizeof(XMeta)>(m, mo)};
    }
    __device__ __forceinline__ PolQ8_0::X arrive(Raw& r) const { need(r.q, r.d); return {r.q, r.d}; }
};

// The routes of this workgroup's LDS whose expert is resident, one per lane in ascending order (every wave computes the same list)
struct Routes {
    int n;                 // resident routes
    int q;                 // lane i: the i-th of them,
    unsigned wlo, whi;     // the address of its down projection,
    int u;                 // and its expert (index in the union)
    __device__ __forceinline__ Routes(int nq, int R) {
        const int lane = M76_TM & 31;
        int* const list = reinterpret_cast<int*>(s_red);
        const bool res = lane < nq && s_umap[lane] < R;
        const unsigned m = (unsigned)__ballot(res);
        n = __popc(m);
        if (res) list[__popc(m & ((1u << lane) - 1u))] = lane;   // the operations of a wave on LDS execute in order, and the other waves write the same values
        asm volatile("" ::: "memory");
        q = lane < n ? list[lane] : 0;
        u = s_umap[q];
        const unsigned long long p = (unsigned long long)s_eptr[u].down;
        wlo = (unsigned)p;
        whi = (unsigned)(p >> 32);
    }
};
__device__ __forceinline__ int lane_of(int v, int lane) { return __builtin_amdgcn_readlane(v, lane); }

// Down projections of the resident experts. A workgroup owns every nr-th tile of kDnRows rows and computes its tiles for all routes. A work item is one tile of one route: one step of weights
// for one wave, whose partial sums go to LDS: part[(tile * 8 NT + route) * kDnRows + row]. Two routes with the same expert read the same weights, the second time from L2.
template <class T, int NT, int DEP>
struct DownFlow {
    using V = V2<T>;
    using Sh = RowShape<T, 512>;
    static constexpr int RPW = kDnRows / Sh::RS;
    static_assert(Sh::NIT == 1 && RPW * Sh::RS == kDnRows, "a wave reads the 8 rows of an item at once");
    struct Item { int at, q, u; const uint8_t PK_AS* w; };
    const Routes& routes;
    const uint8_t PK_AS *xq, *xm;
    const int tile, step, wave, items, rcp, lr, rs;
    const LaneAt<T> la;
    const LaneX<T, 512> lx;
    typename V::Raw raw[DEP][RPW];
    typename LaneX<T, 512>::Raw x[DEP][2];

    __device__ __forceinline__ DownFlow(const PGlobalW* G, const Routes& r, int tile_, int step_)
        : routes(r), xq(pin((const uint8_t PK_AS*)G->xq_hq)), xm(pin((const uint8_t PK_AS*)G->xm_hq)), tile(tile_), step(step_), wave(uniform(M76_TM >> 5)),
          items((2048 / kDnRows - tile_ + step_ - 1) / step_ * r.n), rcp(uniform((int)(65536.f * __builtin_amdgcn_rcpf((float)r.n))) + 1), lr(M76_TM & ((1 << Sh::LL) - 1)), rs((M76_TM & 31) >> Sh::LL),
          la((unsigned)(rs * Sh::RB + lr / T::LPB * T::BB), lr % T::LPB), lx(lr / T::LPB, lr % T::LPB) {}
    __device__ __forceinline__ bool more(int g) const { return wave + 8 * g < items; }
    // Item g of this wave (past the end: the last one of the workgroup)
    __device__ __forceinline__ Item item(int g) const {
        const int i = min(wave + 8 * g, items - 1), j = (i * rcp) >> 16, p = i - j * routes.n;   // exact for i < 2^16 / n
        const int q = lane_of(routes.q, p);
        const uint8_t PK_AS* w = (const uint8_t PK_AS*)(((unsigned long long)(unsigned)lane_of((int)routes.whi, p) << 32) | (unsigned)lane_of((int)routes.wlo, p));
        return {(j * NT * 8 + q) * kDnRows, q, lane_of(routes.u, p), w + (size_t)((tile + j * step) * kDnRows) * Sh::RB};
    }
    template <int SL>
    __device__ __forceinline__ void weights(const Item& i) {
        load_rows<SL>(i.w, std::make_integer_sequence<int, RPW>{});
        issued();
    }
    template <int SL, int... R>
    __device__ __forceinline__ void load_rows(const uint8_t PK_AS* w, std::integer_sequence<int, R...>) { ((raw[SL][R] = la.template load<R * Sh::RS * Sh::RB>(w)), ...); }
    template <int SL>
    __device__ __forceinline__ void activations(const Item& i) {
        const size_t v = (size_t)(i.u * kWMax + (i.q >> 3)) * 2;
        x[SL][0] = lx.template load<0>(xq + v * 512, xm + v * 16 * sizeof(XMeta));
        x[SL][1] = lx.template load<1>(xq + v * 512, xm + v * 16 * sizeof(XMeta));
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void compute(int g, const char* tab, float* part) {
        typename V::WU wu[RPW];
        float acc[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) LaneAt<T>::arrive(raw[SL][r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) { wu[r] = V::unpack(raw[SL][r], lr % T::LPB, tab); acc[r] = 0.f; }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const typename T::X a = lx.arrive(x[SL][t]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) V::dotu(wu[r], a, acc[r]);
        }
        reduce_slot<RPW>(acc, Sh::LL);
        float* const out = part + item(g).at;
        if (lr == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) out[r * Sh::RS + rs] = acc[r];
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

// RPW rows of a dense matrix whose rows are one step long, requested at once and computed at once: rows i * RPW and up, the last ones for an i past the end
template <class T, int COLS, int NT, int RPW>
struct Shot {
    using V = V2<T>;
    using Sh = RowShape<T, COLS>;
    static_assert(Sh::NIT == 1 && Sh::RS == 1);
    const int row, lane;
    const LaneAt<T> la;
    const LaneX<T, COLS> lx;
    typename V::Raw raw[RPW];
    typename LaneX<T, COLS>::Raw x[NT * 2];
    __device__ __forceinline__ Shot(int rows, int i) : row(min(i * RPW, rows - RPW)), lane(M76_TM & 31), la((unsigned)(lane / T::LPB * T::BB), lane % T::LPB), lx(lane / T::LPB, lane % T::LPB) {}
    template <int... R>
    __device__ __forceinline__ void weights(const uint8_t PK_AS* w, std::integer_sequence<int, R...>) { ((raw[R] = la.template load<R * Sh::RB>(w)), ...); }
    __device__ __forceinline__ void weights(const void* w) {
        weights(pin((const uint8_t PK_AS*)w) + (size_t)row * Sh::RB, std::make_integer_sequence<int, RPW>{});
        issued();
    }
    template <int... VT>
    __device__ __forceinline__ void activations(const uint8_t PK_AS* q, const uint8_t PK_AS* m, std::integer_sequence<int, VT...>) { ((x[VT] = lx.template load<VT>(q, m)), ...); }
    __device__ __forceinline__ void activations(const void* q, const void* m) {
        activations(pin((const uint8_t PK_AS*)q), pin((const uint8_t PK_AS*)m), std::make_integer_sequence<int, NT * 2>{});
        issued();
    }
    __device__ __forceinline__ void compute(float PK_AS* y, int ys) {   // y[n * ys + row]
        typename V::WU wu[RPW];
        float acc[RPW * NT];
#pragma unroll
        for (int r = 0; r < RPW; ++r) LaneAt<T>::arrive(raw[r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = V::unpack(raw[r], lane % T::LPB, nullptr);
#pragma unroll
        for (int i = 0; i < RPW * NT; ++i) acc[i] = 0.f;
#pragma unroll
        for (int v = 0; v < 2 * NT; ++v) {
            const typename T::X a = lx.arrive(x[v]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) V::dotu(wu[r], a, acc[r * NT + v / 2]);
        }
        reduce_slot<RPW * NT>(acc, Sh::LL);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int n = 0; n < NT; ++n) y[(size_t)n * ys + row + r] = acc[r * NT + n];
        }
    }
};

// f(policy of the down projections of an expert kind)
template <class F>
__device__ __forceinline__ void down_type(int kind, const F& f) {
    switch (kind) {
        case 0: f(PolQ4_K{}); break;
        case 1: f(PolQ5_K{}); break;
        case 2: f(PolIQ2_XS{}); break;
        case 3: f(PolIQ2_S{}); break;
        default: f(PolIQ3_XXS{}); break;
    }
}
// Fills s_tab with the lookup table of a policy that has one
template <class T>
__device__ __forceinline__ void lookup_table() {
    int none = -1;
    tab_init_if<T>(none, 0, s_tab);
}
#ifndef FLOW_DN_DEP
#define FLOW_DN_DEP 2
#endif
template <class T> struct DownDep { static constexpr int v = FLOW_DN_DEP; };
template <> struct DownDep<PolQ5_K> { static constexpr int v = 2; };   // a third item does not fit the registers

// The down projections of the routed experts and of the shared one. The first weights are requested in front of the barrier that wait() passes; inner() is a further grid barrier (false: given up).
template <int NT, class Wait, class Inner>
__device__ __forceinline__ void phase_down(const PGlobalW* G, const PLayer* Ly, const Wait& wait, const Inner& inner) {
    constexpr int ROWS = 2048, RPS = 5;   // rows of the shared expert per wave: 410 waves take all of them
    const int R = uniform(s_R), M = uniform(s_U) - R, nl = n_lanes(M), nr = (int)gridDim.x - nl, wg = blockIdx.x, wave = wg * 8 + uniform(M76_TM >> 5);
    using Shared = Shot<PolQ8_0, 512, NT, RPS>;
    down_type(Ly->moe_kind, [&](auto p) {
        using T = decltype(p);
        lookup_table<T>();
        if (wg >= nr) {
            wait();
            moe_dn_lanes<T, NT, WRPW_DN>(G, *Ly, s_tab, R, M, nl);
            return;
        }
        const Routes routes(NT * 8, R);
        Shared sh(ROWS, wave);
        DownFlow<T, NT, DownDep<T>::v> f(G, routes, wg, nr);
        const bool any = f.more(0);
        sh.weights(Ly->sh_down.w);
        if (any) f.begin();
        wait();
        sh.activations(G->xq_sh, G->xm_sh);
        if (any) f.ready();
        sh.compute((float PK_AS*)G->shout, ROWS);
        if (any) f.run(s_tab, dn_part<NT>());
    });
    if (wg < nr) {
        for (int i = wave + nr * 8; i * RPS < ROWS; i += nr * 8) {   // small grids
            Shared sh(ROWS, i);
            sh.weights(Ly->sh_down.w);
            sh.activations(G->xq_sh, G->xm_sh);
            sh.compute((float PK_AS*)G->shout, ROWS);
        }
    }
    if (M == 0) lds_sync();
    else if (!inner()) return;
    moe_dn_combine<NT>(G, R, M, nl);
}
