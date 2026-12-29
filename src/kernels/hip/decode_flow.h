// Matrix products of the decode kernels, software-pipelined.
//
// A wave works through a list of row groups (RPW rows per row slot, NMAT matrices at once). A group is read in NIT steps, one weight block per lane each. DEP steps are held in a ring of registers,
// so DEP - 1 of them are on their way while one is computed. Four rules make this a pipeline:
//  * The compiler puts one number into each s_waitcnt vmcnt(n), "until at most n loads are outstanding", and takes the strictest of all paths that lead there. So no load is issued under a
//    run-time condition inside the loop (past the end of its list a wave requests its last tile again, which is still in a near cache), and the loop has one exit.
//  * Reading a register waits for its load, so a ring slot is never copied: the loop body is unrolled over the ring.
//  * The scheduler moves arithmetic in front of loads. need() pins the wait for a step behind the request of the step that takes the freed place in the ring.
//  * The loads of a wave return in order. What the end of a group needs from memory (Src::Aux) is requested together with its last weights.
// Requests are not free: with few registers left for the arithmetic, or many loads in the queue, deeper rings lose. The depths in use were measured (docs/reports/task_hotpath_report.md).
//
// Row and token of a result are computed with the same operations in the same order whatever the number of tokens, so a token gets the same bits in every window.
#pragma once
#include <type_traits>

#include "decode_base.h"

#pragma clang diagnostic ignored "-Walign-mismatch"   // need(): the words of a block are unaligned in memory, in registers it does not matter

// ---------------------------------------------------------------------------------------------
// Matrices

template <int TYPE> struct PolicyOf;
template <> struct PolicyOf<kQ8_0> { using T = PolQ8_0; };
template <> struct PolicyOf<kQ5_K> { using T = PolQ5_K; };
template <> struct PolicyOf<kQ6_K> { using T = PolQ6_K; };
template <> struct PolicyOf<kIQ4_XS> { using T = PolIQ4_XS; };
template <> struct PolicyOf<kQ4_K> { using T = PolQ4_K; };
template <> struct PolicyOf<kIQ3_XXS> { using T = PolIQ3_XXS; };
template <> struct PolicyOf<kIQ3_S> { using T = PolIQ3_S; };
template <> struct PolicyOf<kIQ2_XXS> { using T = PolIQ2_XXS; };
template <> struct PolicyOf<kIQ2_XS> { using T = PolIQ2_XS; };
template <> struct PolicyOf<kIQ2_S> { using T = PolIQ2_S; };
template <int TYPE> using Policy = typename PolicyOf<TYPE>::T;

// Byte offsets of a lane's loads in a row group: o = start of the lane's first block, sub = the lane's part of the block. load<ADD>: the block ADD bytes further on
template <class T>
struct LaneAt {
    unsigned o;
    int sub;
    __device__ __forceinline__ LaneAt(unsigned o_, int s) : o(o_), sub(s) {}
    template <int ADD> __device__ __forceinline__ typename V2<T>::Raw load(const uint8_t PK_AS* base) const { return V2<T>::load_raw((const uint8_t*)(base + (size_t)o + ADD), sub); }
    __device__ __forceinline__ static void arrive(typename V2<T>::Raw&) {}
};
template <>
struct LaneAt<PolQ8_0> {
    unsigned q, d;
    __device__ __forceinline__ LaneAt(unsigned o, int s) : q(byte_off(o + 2 + 16 * s)), d(byte_off(o)) {}
    template <int ADD> __device__ __forceinline__ V2<PolQ8_0>::Raw load(const uint8_t PK_AS* base) const {
        V2<PolQ8_0>::Raw r;
        r.q = at<u32x4, ADD>(base, q);
        r.dh = at<u16u, ADD>(base, d);
        return r;
    }
    __device__ __forceinline__ static void arrive(V2<PolQ8_0>::Raw& r) { need(r.q, r.dh); }
};
template <bool Q5>
struct LaneAt<PolK45<Q5>> {
    unsigned hd, q, h;
    __device__ __forceinline__ LaneAt(unsigned o, int s) : hd(byte_off(o)), q(byte_off(o + (Q5 ? 48 : 16) + 16 * s)), h(byte_off(o + 16 + 16 * (s & 1))) {}
    template <int ADD> __device__ __forceinline__ typename V2<PolK45<Q5>>::Raw load(const uint8_t PK_AS* base) const {
        typename V2<PolK45<Q5>>::Raw r;
        r.hd = at<u32x4, ADD>(base, hd);
        r.q = at<u32x4, ADD>(base, q);
        if constexpr (Q5) r.h = at<u32x4, ADD>(base, h);
        else r.h = r.q;
        return r;
    }
    __device__ __forceinline__ static void arrive(typename V2<PolK45<Q5>>::Raw& r) {
        need(r.hd, r.q);
        if constexpr (Q5) need(r.h);
    }
};
template <>
struct LaneAt<PolQ6_K> {
    unsigned a, h, s, d;
    __device__ __forceinline__ LaneAt(unsigned o, int sb)
        : a(byte_off(o + 64 * (sb >> 1) + 16 * (sb & 1))), h(byte_off(o + 128 + 32 * (sb >> 1) + 16 * (sb & 1))), s(byte_off(o + 192 + 8 * (sb >> 1))), d(byte_off(o + 208)) {}
    template <int ADD> __device__ __forceinline__ V2<PolQ6_K>::Raw load(const uint8_t PK_AS* base) const {
        V2<PolQ6_K>::Raw r;
        r.qa = at<u32x4, ADD>(base, a);
        r.qb = at<u32x4, ADD + 32>(base, a);
        r.qh = at<u32x4, ADD>(base, h);
        r.s8 = at<u32x2, ADD>(base, s);
        r.dh = at<u16u, ADD>(base, d);
        return r;
    }
    __device__ __forceinline__ static void arrive(V2<PolQ6_K>::Raw& r) { need(r.qa, r.qb, r.qh, r.s8, r.dh); }
};
template <>
struct LaneAt<PolIQ4_XS> {
    unsigned hd, q;
    __device__ __forceinline__ LaneAt(unsigned o, int s) : hd(byte_off(o)), q(byte_off(o + 8 + 16 * s)) {}
    template <int ADD> __device__ __forceinline__ V2<PolIQ4_XS>::Raw load(const uint8_t PK_AS* base) const {
        V2<PolIQ4_XS>::Raw r;
        r.hd = at<u32x2, ADD>(base, hd);
        r.q = at<u32x4, ADD>(base, q);
        return r;
    }
    __device__ __forceinline__ static void arrive(V2<PolIQ4_XS>::Raw& r) { need(r.hd, r.q); }
};

// BF16 (BF) and F32 matrices: a lane takes 16 bytes of a row per step, eight or four elements. The activations are floats, one term per token.
template <bool BF>
struct PolFloat {
    static constexpr int BE = BF ? 8 : 4, BB = 16, LPB = 1, TERMS = 1;
    struct X { float v[BE]; };
};
template <bool BF>
struct V2<PolFloat<BF>> {
    using Raw = u32x4;
    using WU = u32x4;
    __device__ __forceinline__ static WU unpack(const Raw& r, int, const char*) { return r; }
    __device__ __forceinline__ static void dotu(const WU& w, const typename PolFloat<BF>::X& x, float& acc) {
        const unsigned rw[4] = {w.x, w.y, w.z, w.w};
        if constexpr (BF) {
            float p = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) p += __uint_as_float(rw[k] << 16) * x.v[2 * k] + __uint_as_float(rw[k] & 0xFFFF0000u) * x.v[2 * k + 1];
            acc += p;
        } else {
            acc += as_f((int)rw[0]) * x.v[0] + as_f((int)rw[1]) * x.v[1] + as_f((int)rw[2]) * x.v[2] + as_f((int)rw[3]) * x.v[3];
        }
    }
};
template <bool BF>
struct LaneAt<PolFloat<BF>> {
    unsigned o;
    __device__ __forceinline__ LaneAt(unsigned o_, int) : o(byte_off(o_)) {}
    template <int ADD> __device__ __forceinline__ u32x4 load(const uint8_t PK_AS* base) const { return at<u32x4, ADD>(base, o); }
    __device__ __forceinline__ static void arrive(u32x4& r) { need(r); }
};
template <class T> __host__ __device__ constexpr int terms() { if constexpr (requires { T::TERMS; }) return T::TERMS; else return 2; }

__host__ __device__ constexpr int lcm_cx(int a, int b) {
    int m = a;
    while (m % b) m += a;
    return m;
}
// Shape of a row group of policy T with COLS columns
template <class T, int COLS>
struct RowShape {
    static constexpr int LANES = (COLS / T::BE) * T::LPB, LL = LANES >= 32 ? 5 : LANES >= 16 ? 4 : LANES >= 8 ? 3 : LANES >= 4 ? 2 : LANES >= 2 ? 1 : 0;   // log2 of the lanes of a row slot
    static constexpr int RS = 32 >> LL, BPI = (1 << LL) / T::LPB, NIT = COLS / T::BE / BPI;   // row slots of a wave, blocks per step, steps
    static constexpr int RB = COLS / T::BE * T::BB;                                             // bytes of a row
    static constexpr int BIAS = (NIT - 1) * BPI * T::BB + 32 > 4095 ? 4096 : 0;                 // row pointers point this far into the row: an instruction reaches 4 KB to either side
    static_assert(NIT * BPI * T::BE == COLS && (NIT - 1) * BPI * T::BB + 32 - BIAS <= 4095, "whole steps, and their offsets fit the instruction");
    // Of a lane: its place in the row slot, the block in which it starts and its part of the block
    __device__ __forceinline__ static int place(int lane) { return lane & ((1 << LL) - 1); }
    __device__ __forceinline__ static int slot(int lane) { return lane >> LL; }
    __device__ __forceinline__ static int block(int lane) { return place(lane) / T::LPB; }
    __device__ __forceinline__ static int part(int lane) { return place(lane) % T::LPB; }
    __device__ __forceinline__ static LaneAt<T> lane_at(int lane) { return LaneAt<T>((unsigned)(slot(lane) * RB + block(lane) * T::BB), part(lane)); }
};

// ---------------------------------------------------------------------------------------------
// Activations in LDS: NVT virtual tokens (two terms per token) of COLS values, then their block metadata; or one of PARTS equal ranges of their columns
template <int COLS, int NVT, int PARTS = 1>
struct Stage {
    static constexpr int PC = COLS / PARTS, QT = PC / 16, MT = PC / 64, QW = NVT * QT, MW = NVT * MT, QN = (QW + 255) / 256, MN = (MW + 255) / 256;   // columns; 16-byte words per token, in all, per thread
    static_assert((QW + MW) * 16 <= kXBytes && (PARTS == 1 || QN * 256 == QW));
    u32x4 q[QN], m[MN];
    __device__ __forceinline__ void load(const Here& me, const int8_t PK_AS* xq, const void PK_AS* xm, int part = 0) {
        const int8_t PK_AS* const q0 = pin(xq + part * PC);
        const int8_t PK_AS* const m0 = pin((const int8_t PK_AS*)xm + part * MT * 16);
        // word i of the part belongs to token i / QT and lies (PARTS - 1) parts of every token before it further on
#pragma unroll
        for (int k = 0; k < QN; ++k) { const int i = min(me.t + 256 * k, QW - 1); q[k] = at<u32x4>(q0, (unsigned)(i + i / QT * (PARTS - 1) * QT) * 16); }
#pragma unroll
        for (int k = 0; k < MN; ++k) { const int i = min(me.t + 256 * k, MW - 1); m[k] = at<u32x4>(m0, (unsigned)(i + i / MT * (PARTS - 1) * MT) * 16); }
        issued();
    }
    // Nobody in the workgroup reads s_x any more when this is called
    __device__ __forceinline__ void store(const Here& me) {
#pragma unroll
        for (int k = 0; k < QN; ++k) if (me.t + 256 * k < QW) *reinterpret_cast<u32x4a*>(s_x + (me.t + 256 * k) * 16) = q[k];
#pragma unroll
        for (int k = 0; k < MN; ++k) if (me.t + 256 * k < MW) *reinterpret_cast<u32x4a*>(s_x + (QW + me.t + 256 * k) * 16) = m[k];
        lds_sync();
    }
};
__device__ __forceinline__ const int8_t* staged_q() { return reinterpret_cast<const int8_t*>(s_x); }
template <int COLS, int NVT>
__device__ __forceinline__ const XMeta* staged_m() { return reinterpret_cast<const XMeta*>(s_x + NVT * COLS); }

// Where Flow has its activations from. Slot: registers of a step on its way; load<IT>(slot): requests step IT; get<IT>(slot, v): virtual token v of it.
// The staged ones:
template <class T, int COLS, int N>
struct LdsX {
    using Sh = RowShape<T, COLS>;
    struct Slot {};
    const int b, sub;
    __device__ __forceinline__ explicit LdsX(int lane) : b(Sh::block(lane)), sub(Sh::part(lane)) {}
    template <int IT> __device__ __forceinline__ void load(Slot&) const {}
    template <int IT> __device__ __forceinline__ typename T::X get(Slot&, int v) const { return T::load_x(staged_q(), staged_m<COLS, 2 * N>(), COLS, v, b + IT * Sh::BPI, sub); }
};
// Floats in memory, token n at x + n * stride:
template <class T, int COLS, int N>
struct MemX {
    using Sh = RowShape<T, COLS>;
    static constexpr int W = T::BE / 4, BIAS = COLS * 4 > 4096 ? 4096 : 0;   // 16-byte words per lane and token
    struct Slot { u32x4 v[N][W]; };
    const uint8_t PK_AS* x[N];
    unsigned o;
    __device__ __forceinline__ MemX(const float PK_AS* p, int stride, int lane) : o(byte_off(Sh::block(lane) * T::BE * 4)) {
#pragma unroll
        for (int n = 0; n < N; ++n) x[n] = pin((const uint8_t PK_AS*)(p + (size_t)n * stride)) + BIAS;
    }
    template <int IT> __device__ __forceinline__ void load(Slot& s) const {
        constexpr int AT = IT * Sh::BPI * T::BE * 4 - BIAS;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            s.v[n][0] = at<u32x4, AT>(x[n], o);
            if constexpr (W == 2) s.v[n][1] = at<u32x4, AT + 16>(x[n], o);
        }
    }
    template <int IT> __device__ __forceinline__ typename T::X get(Slot& s, int n) const {
        typename T::X r;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            need(s.v[n][w]);
            r.v[4 * w] = as_f((int)s.v[n][w].x); r.v[4 * w + 1] = as_f((int)s.v[n][w].y); r.v[4 * w + 2] = as_f((int)s.v[n][w].z); r.v[4 * w + 3] = as_f((int)s.v[n][w].w);
        }
        return r;
    }
};
// One activation block of a lane straight from memory, for loops whose activations are too many for LDS. load<VT>: virtual token VT of a vector of COLS values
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

// ---------------------------------------------------------------------------------------------
// Src: the wave's list of row groups; MASKED: some of them concern only some of the tokens. more(g): group g exists; bases(g, b): addresses of its RPW x NMAT rows (uniform; valid for any g); mask(g): tokens that need it (uniform);
//      Aux, load_aux(g, aux): memory operands of store; store(g, i, rs, v, aux): row i of row slot rs is done, v[token][matrix]
template <class T, int COLS, int N, int RPW, int NMAT, int DEP, class Src, class Act = LdsX<T, COLS, N>>
struct Flow {
    using V = V2<T>;
    using Sh = RowShape<T, COLS>;
    static constexpr int NIT = Sh::NIT, UF = lcm_cx(DEP, NIT), NR = RPW * NMAT;
    const Src& src;
    const int lane;
    const LaneAt<T> la;
    const Act& act;
    const uint8_t PK_AS* b[NR];
    typename V::Raw raw[DEP][NR];
    typename Act::Slot x[DEP];
    typename Src::Aux aux[DEP];
    float acc[NR * N];

    __device__ __forceinline__ Flow(const Src& s, const Act& a, int lane_) : src(s), lane(lane_), la(Sh::lane_at(lane_)), act(a) {}

    // J counts the steps of the unrolled loop
    template <int J, bool X = true>
    __device__ __forceinline__ void issue(int g) {
        constexpr int IT = J % NIT, SL = J % DEP;
        if constexpr (IT == 0) src.bases(g, b);
#pragma unroll
        for (int r = 0; r < NR; ++r) raw[SL][r] = la.template load<IT * Sh::BPI * T::BB - Sh::BIAS>(b[r] + Sh::BIAS);
        if constexpr (X) act.template load<IT>(x[SL]);
        if constexpr (IT == NIT - 1) src.load_aux(g, aux[SL]);
        issued();
    }
    template <int J>
    __device__ __forceinline__ void compute(int g, const char* tab) {
        constexpr int IT = J % NIT, SL = J % DEP, TM = terms<T>();
        const int sub = Sh::part(lane);
        typename V::WU wu[NR];
        typename T::X a[N][TM];
        if constexpr (Src::MASKED) {   // the tokens are branches below: their activations are requested here, or every branch waits for its own
#pragma unroll
            for (int v = 0; v < N * TM; ++v) a[v / TM][v % TM] = act.template get<IT>(x[SL], v);
            issued();
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) LaneAt<T>::arrive(raw[SL][r]);
#pragma unroll
        for (int r = 0; r < NR; ++r) wu[r] = V::unpack(raw[SL][r], sub, tab);
        if constexpr (IT == 0) {
#pragma unroll
            for (int i = 0; i < NR * N; ++i) acc[i] = 0.f;
        }
        const unsigned mask = src.mask(g);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (!((mask >> n) & 1u)) continue;
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if constexpr (Src::MASKED) {
#pragma unroll
                    for (int r = 0; r < NR; ++r) V::dotu(wu[r], a[n][t], acc[r * N + n]);
                } else {
                    const typename T::X b = act.template get<IT>(x[SL], TM * n + t);
#pragma unroll
                    for (int r = 0; r < NR; ++r) V::dotu(wu[r], b, acc[r * N + n]);
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) need(acc[r * N + n]);   // the sums are formed here: left alone, the compiler keeps the integer products of many steps for later
        }
        if constexpr (IT == NIT - 1) {
            if constexpr (TM == 1) wave_sum(acc);
            else reduce_slot<NR * N>(acc, Sh::LL);
            if (Sh::place(lane) == 0) {
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    float v[N][NMAT];
#pragma unroll
                    for (int n = 0; n < N; ++n)
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) v[n][m] = acc[(i * NMAT + m) * N + n];
                    src.store(g, i, Sh::slot(lane), v, aux[SL]);
                }
            }
        }
    }
    template <int... J>
    __device__ __forceinline__ void begin(std::integer_sequence<int, J...>) { (issue<J, false>(J / NIT), ...); }
    template <int... J>
    __device__ __forceinline__ void ready(std::integer_sequence<int, J...>) { (act.template load<J % NIT>(x[J]), ...); issued(); }
    // Requests the weights of the first DEP - 1 steps; ready(): their activations, once they are valid
    __device__ __forceinline__ void begin() { begin(std::make_integer_sequence<int, DEP - 1>{}); }
    __device__ __forceinline__ void ready() { ready(std::make_integer_sequence<int, DEP - 1>{}); }

    template <int J>
    __device__ __forceinline__ void step(int g0, const char* tab) {
        issue<(J + DEP - 1) % UF>(g0 + (J + DEP - 1) / NIT);
        if constexpr (J >= NIT) if (!src.more(g0 + J / NIT)) return;
        compute<J>(g0 + J / NIT, tab);
    }
    template <int... J>
    __device__ __forceinline__ void body(std::integer_sequence<int, J...>, int g0, const char* tab) { (step<J>(g0, tab), ...); }
    // All groups; begin() and ready() came first. For waves with at least one group.
    __device__ __forceinline__ void run(const char* tab) {
        int g0 = 0;
        do body(std::make_integer_sequence<int, UF>{}, g0, tab);
        while (src.more(g0 += UF / NIT));
    }
};

// ---------------------------------------------------------------------------------------------
// Rows of a matrix so long that a wave takes all it has to compute at the same time, step by step over the columns: RPW rows with DEP - 1 steps of them on their way.
// Act: the activations. load(): requests them; stage<S>(): puts into LDS what the steps from S on need; get<S>(v): virtual token v at step S; SHARED: the first steps are the same for all N tokens.

// Vectors of COLS columns, in LDS at once or, when they do not fit, one half of the columns after the other
template <class T, int COLS, int N>
struct HalvesX {
    using Sh = RowShape<T, COLS>;
    static constexpr int PARTS = 2 * N * (COLS + COLS / 32 * 8) <= kXBytes ? 1 : 2, PC = COLS / PARTS, PIT = Sh::NIT / PARTS, SHARED = 0;
    static_assert(Sh::NIT % PARTS == 0);
    Stage<COLS, 2 * N, PARTS> x[PARTS];
    __device__ __forceinline__ void load(const Here& me, const int8_t PK_AS* xq, const void PK_AS* xm) {
#pragma unroll
        for (int p = 0; p < PARTS; ++p) x[p].load(me, xq, xm, p);
    }
    template <int S> __device__ __forceinline__ void stage(const Here& me) {
        if constexpr (S % PIT == 0) {
            if (S > 0) lds_sync();
            x[S / PIT].store(me);
        }
    }
    template <int S> __device__ __forceinline__ typename T::X get(int v, int lane) const {
        return T::load_x(staged_q(), staged_m<PC, 2 * N>(), PC, v, Sh::block(lane) + S % PIT * Sh::BPI, Sh::part(lane));
    }
};
template <class T, int COLS, int N, int RPW, int DEP, class Act = HalvesX<T, COLS, N>>
struct Sweep {
    using V = V2<T>;
    using Sh = RowShape<T, COLS>;
    static constexpr int NIT = Sh::NIT;
    static_assert(Sh::RS == 1);
    const Here& me;
    const int row;
    const LaneAt<T> la;
    const uint8_t PK_AS* b[RPW];
    typename V::Raw raw[DEP][RPW];
    float acc[RPW * N];
    Act x;

    // rows i * RPW and up, the last ones for an i past the end
    __device__ __forceinline__ Sweep(const PLin& L, const Here& h, int i) : me(h), row(min(i * RPW, L.rows - RPW)), la(Sh::lane_at(h.lane)) {
        const uint8_t PK_AS* const w = pin((const uint8_t PK_AS*)L.w);
#pragma unroll
        for (int r = 0; r < RPW; ++r) b[r] = w + (size_t)(row + r) * Sh::RB;
    }
    template <int S>
    __device__ __forceinline__ void issue() {
        if constexpr (S < NIT) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) raw[S % DEP][r] = la.template load<S * Sh::BPI * T::BB - Sh::BIAS>(b[r] + Sh::BIAS);
            issued();
        }
    }
    template <int... S>
    __device__ __forceinline__ void begin(std::integer_sequence<int, S...>) { (issue<S>(), ...); }
    // The weights of the first DEP - 1 steps
    __device__ __forceinline__ void begin() { begin(std::make_integer_sequence<int, DEP - 1>{}); }
    __device__ __forceinline__ void activations(const int8_t PK_AS* xq, const void PK_AS* xm) {
        x.load(me, xq, xm);
        x.template stage<0>(me);
    }
    template <int S>
    __device__ __forceinline__ void step() {
        constexpr int TOK = S < Act::SHARED ? 1 : N;
        issue<S + DEP - 1>();
        if constexpr (S > 0) x.template stage<S>(me);
        typename V::WU wu[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) LaneAt<T>::arrive(raw[S % DEP][r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = V::unpack(raw[S % DEP][r], Sh::part(me.lane), nullptr);
#pragma unroll
        for (int v = 0; v < 2 * TOK; ++v) {
            const typename T::X a = x.template get<S>(v, me.lane);
#pragma unroll
            for (int r = 0; r < RPW; ++r) V::dotu(wu[r], a, acc[r * N + v / 2]);
            if (v & 1) {   // see Flow::compute
#pragma unroll
                for (int r = 0; r < RPW; ++r) need(acc[r * N + v / 2]);
            }
        }
        if constexpr (S + 1 == Act::SHARED) {
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int n = 1; n < N; ++n) acc[r * N + n] = acc[r * N];
        }
    }
    template <int... S>
    __device__ __forceinline__ void steps(std::integer_sequence<int, S...>) { (step<S>(), ...); }
    __device__ __forceinline__ void run(float PK_AS* y, int ys) {   // y[n * ys + row]
#pragma unroll
        for (int i = 0; i < RPW * N; ++i) acc[i] = 0.f;
        steps(std::make_integer_sequence<int, NIT>{});
        reduce_slot<RPW * N>(acc, Sh::LL);
        if (me.lane == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int n = 0; n < N; ++n) y[(size_t)n * ys + row + r] = acc[r * N + n];
        }
    }
};
// A matrix of long rows from its first weights in front of the barrier to its last row. Every wave of the grid takes RPW rows, more than once in a small grid.
// quit(): loaded behind the barrier; not 0: there is nothing to do, and the result is false.
struct Never { __device__ __forceinline__ unsigned operator()() const { return 0; } };
template <class T, int COLS, int N, int RPW, int DEP, class Act = HalvesX<T, COLS, N>, class Quit = Never>
__device__ __forceinline__ bool sweep(const PLin& L, const int8_t PK_AS* xq, const void PK_AS* xm, float PK_AS* y, int ys, const Here& me, Gate& gate, const Quit& quit = {}) {
    const int waves = me.nwg * 8, rows = L.rows;
    int i = me.wg * 8 + me.wave;
    for (int done = 0; done < rows; done += waves * RPW, i += waves) {
        Sweep<T, COLS, N, RPW, DEP, Act> f(L, me, i);
        f.begin();
        unsigned q = 0;
        if (done == 0) {
            gate.pass();
            q = quit();
        } else lds_sync();
        f.activations(xq, xm);
        if (!std::is_same_v<Quit, Never> && uniform((int)q)) return false;   // tested here: the load of q and those of the activations overlap
        f.run(y, ys);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// ROWS rows of a matrix whose rows are one step long, by one wave: requested at once and computed at once
template <class T, int COLS, int N, int ROWS>
struct Shot {
    using V = V2<T>;
    using Sh = RowShape<T, COLS>;
    static constexpr int RPW = ROWS / Sh::RS;
    static_assert(Sh::NIT == 1 && RPW * Sh::RS == ROWS);
    const int lane;
    const LaneAt<T> la;
    const LaneX<T, COLS> lx;
    typename V::Raw raw[RPW];
    typename LaneX<T, COLS>::Raw x[N * 2];
    __device__ __forceinline__ explicit Shot(int lane_) : lane(lane_), la(Sh::lane_at(lane_)), lx(Sh::block(lane_), Sh::part(lane_)) {}
    template <int... R>
    __device__ __forceinline__ void weights(const uint8_t PK_AS* w, std::integer_sequence<int, R...>) { ((raw[R] = la.template load<R * Sh::RS * Sh::RB>(w)), ...); }
    // w: address of the first row
    __device__ __forceinline__ void weights(const uint8_t PK_AS* w) {
        weights(w, std::make_integer_sequence<int, RPW>{});
        issued();
    }
    template <int... VT>
    __device__ __forceinline__ void activations(const uint8_t PK_AS* q, const uint8_t PK_AS* m, std::integer_sequence<int, VT...>) { ((x[VT] = lx.template load<VT>(q, m)), ...); }
    __device__ __forceinline__ void activations(const void PK_AS* q, const void PK_AS* m) {
        activations(pin((const uint8_t PK_AS*)q), pin((const uint8_t PK_AS*)m), std::make_integer_sequence<int, N * 2>{});
        issued();
    }
    // store(n, r, v): value of token n in row r of the ROWS, called by one lane per row
    template <class Store>
    __device__ __forceinline__ void compute(const char* tab, const Store& store) {
        typename V::WU wu[RPW];
        float acc[RPW * N];
#pragma unroll
        for (int r = 0; r < RPW; ++r) LaneAt<T>::arrive(raw[r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = V::unpack(raw[r], Sh::part(lane), tab);
#pragma unroll
        for (int i = 0; i < RPW * N; ++i) acc[i] = 0.f;
#pragma unroll
        for (int v = 0; v < 2 * N; ++v) {
            const typename T::X a = lx.arrive(x[v]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) V::dotu(wu[r], a, acc[r * N + v / 2]);
        }
        reduce_slot<RPW * N>(acc, Sh::LL);
        if (Sh::place(lane) == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int n = 0; n < N; ++n) store(n, r * Sh::RS + Sh::slot(lane), acc[r * N + n]);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Dense jobs. A tile is what the 8 waves of a workgroup compute together, 8 x RPW rows per row slot; tiles are dealt round-robin to the workgroups.

// The last of the tiles tile, tile + step, .. below n (tile < n)
__device__ __forceinline__ int last_tile(int tile, int step, int n) { return tile + (max(n - 1 - tile, 0)) / step * step; }
// Tile of this workgroup in a job that follows `before` tiles of other jobs in the same deal
__device__ __forceinline__ int next_tile(int tile, int step, int before) {
    if (tile >= before) return tile - before;
    return tile + (before - tile + step - 1) / step * step - before;
}
// Job: rows() and addr(row, bytes per row) of the matrix, what becomes of a finished row (store), and what that needs from memory (Aux, load)
template <class T, int COLS, int N, int RPW, class Job>
struct DenseSrc {
    using Sh = RowShape<T, COLS>;
    static constexpr int RPT = 8 * RPW * Sh::RS;
    static constexpr bool MASKED = false;
    struct Aux { typename Job::Aux a[RPW]; };
    const Job& job;
    const int tile, step, wave, last;   // the workgroup takes the tiles tile, tile + step, .., last
    __device__ __forceinline__ DenseSrc(const Job& j, int wave_, int tile_, int step_) : job(j), tile(tile_), step(step_), wave(wave_), last(last_tile(tile_, step_, tiles())) {}
    __device__ __forceinline__ int tiles() const { return (job.rows() + RPT - 1) / RPT; }
    __device__ __forceinline__ int row0(int g) const { return (min(tile + g * step, last) * 8 + wave) * (RPW * Sh::RS); }
    __device__ __forceinline__ bool more(int g) const { return tile + g * step < tiles(); }
    __device__ __forceinline__ unsigned mask(int) const { return ~0u; }
    __device__ __forceinline__ void bases(int g, const uint8_t PK_AS* (&b)[RPW]) const {
        const int r0 = row0(g);
#pragma unroll
        for (int i = 0; i < RPW; ++i) b[i] = job.addr(min(r0 + i * Sh::RS, job.rows() - Sh::RS), Sh::RB);
    }
    __device__ __forceinline__ void load_aux(int g, Aux& x) const {
#pragma unroll
        for (int i = 0; i < RPW; ++i) job.load(min(row0(g) + i * Sh::RS, job.rows() - 1), x.a[i]);
    }
    __device__ __forceinline__ void store(int g, int i, int rs, const float (&v)[N][1], const Aux& x) const {
        const int row = row0(g) + i * Sh::RS + rs;
        if (row < job.rows()) job.store(row, v, x.a[i]);
    }
};
// K matrices of the same type one after another, each with its own output y[n * ys + row]
struct PlainMat {
    const uint8_t PK_AS* w;
    int rows;
    float PK_AS* y;
    int ys;
};
__device__ __forceinline__ PlainMat plain_mat(const PLin& L, float PK_AS* y, int ys) { return {(const uint8_t PK_AS*)L.w, L.rows, y, ys}; }
template <int N, int K>
struct PlainJob {
    struct Aux {};
    PlainMat m[K];
    // f(matrix with this row, row in it). Not a loop: a table that is indexed at run time lies in scratch memory.
    template <int I = 0, class F>
    __device__ __forceinline__ void pick(int row, const F& f) const {
        if constexpr (I + 1 < K) if (row >= m[I].rows) { pick<I + 1>(row - m[I].rows, f); return; }
        f(m[I], row);
    }
    template <int I = 0>
    __device__ __forceinline__ int rows() const { if constexpr (I + 1 < K) return m[I].rows + rows<I + 1>(); else return m[I].rows; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const {
        const uint8_t PK_AS* a;
        pick(row, [&](const PlainMat& x, int r) { a = x.w + (size_t)r * rb; });
        return a;
    }
    __device__ __forceinline__ void load(int, Aux&) const {}
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux&) const {
        pick(row, [&](const PlainMat& x, int r) {
#pragma unroll
            for (int n = 0; n < N; ++n) x.y[(size_t)n * x.ys + r] = v[n][0];
        });
    }
};

// The first dense job of a phase, from its first weights in front of the barrier to its last row, on the workgroups that take the tiles tile, tile + step, ..; the activations stay in s_x.
// Returns the number of tiles.
template <class T, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ int dense_flow(const Job& job, const int8_t PK_AS* xq, const void PK_AS* xm, const Here& me, int tile, int step, Gate& gate) {
    using Src = DenseSrc<T, COLS, N, RPW, Job>;
    const Src src(job, me.wave, tile, step);
    const LdsX<T, COLS, N> act(me.lane);
    Flow<T, COLS, N, RPW, 1, DEP, Src> f(src, act, me.lane);
    const bool any = src.more(0);
    if (any) f.begin();
    gate.pass();
    Stage<COLS, 2 * N> x;
    x.load(me, xq, xm);
    x.store(me);
    if (any) f.run(nullptr);
    return src.tiles();
}
// A further job on the activations that are already in s_x
template <class T, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ void dense_more(const Job& job, const Here& me, int tile, int step) {
    using Src = DenseSrc<T, COLS, N, RPW, Job>;
    const Src src(job, me.wave, tile, step);
    if (!src.more(0)) return;
    const LdsX<T, COLS, N> act(me.lane);
    Flow<T, COLS, N, RPW, 1, DEP, Src> f(src, act, me.lane);
    f.begin();
    f.run(nullptr);
}
// A job with a float matrix (BF: BF16, else F32) and float activations, token n at x + n * stride. Passes the barrier if it still stands.
template <bool BF, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ void float_flow(const Job& job, const float PK_AS* x, int stride, const Here& me, int tile, int step, Gate& gate) {
    using T = PolFloat<BF>;
    using Src = DenseSrc<T, COLS, N, RPW, Job>;
    using Act = MemX<T, COLS, N>;
    const Src src(job, me.wave, tile, step);
    const Act act(x, stride, me.lane);
    Flow<T, COLS, N, RPW, 1, DEP, Src, Act> f(src, act, me.lane);
    const bool any = src.more(0);
    if (any) f.begin();
    gate.pass();
    if (any) { f.ready(); f.run(nullptr); }
}
