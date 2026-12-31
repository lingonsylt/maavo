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

#include "decode_types.h"

__host__ __device__ constexpr int min_cx(int a, int b) { return a < b ? a : b; }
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
// Activations in LDS: the planes of N vectors of COLS columns, then their records; or one of PARTS equal ranges of the columns
template <int COLS, int N, int PARTS = 1>
struct Stage {
    static constexpr int PC = COLS / PARTS, QT = PC / 16, MT = rec_bytes(PC) / 16, QW = 2 * N * QT, MW = N * MT, QN = (QW + 255) / 256, MN = (MW + 255) / 256;   // words of 16 bytes: of a plane, of the records of a vector, in all, per thread
    static_assert(N * act_bytes(PC) <= kXBytes && PC % kStagePeriod == 0 && (PARTS == 1 || QN * 256 == QW));
    u32x4 q[QN], m[MN];
    __device__ __forceinline__ void load(const Here& me, const int8_t PK_AS* xq, const void PK_AS* xm, int part = 0) {
        const int8_t PK_AS* const q0 = pin(xq + part * PC);
        const int8_t PK_AS* const m0 = pin((const int8_t PK_AS*)xm + part * MT * 16);
        // word i of the part belongs to plane i / QT and lies (PARTS - 1) parts of every plane before it further on
#pragma unroll
        for (int k = 0; k < QN; ++k) { const int i = min(me.t + 256 * k, QW - 1); q[k] = at<u32x4>(q0, (unsigned)(i + i / QT * (PARTS - 1) * QT) * 16); }
#pragma unroll
        for (int k = 0; k < MN; ++k) { const int i = min(me.t + 256 * k, MW - 1); m[k] = at<u32x4>(m0, (unsigned)(i + i / MT * (PARTS - 1) * MT) * 16); }
        issued();
    }
    // Nobody in the workgroup reads s_x any more when this is called
    __device__ __forceinline__ void store(const Here& me) {
#pragma unroll
        for (int k = 0; k < QN; ++k) if (me.t + 256 * k < QW) *reinterpret_cast<u32x4a*>(s_x + staged_word(me.t + 256 * k) * 16) = q[k];
#pragma unroll
        for (int k = 0; k < MN; ++k) if (me.t + 256 * k < MW) *reinterpret_cast<u32x4a*>(s_x + (QW + staged_record(me.t + 256 * k)) * 16) = m[k];
        lds_sync();
    }
};

// The loops below request the activations of the next token before they compute one, if these take no more than 20 registers
template <class X> __host__ __device__ constexpr bool one_ahead() { return sizeof(X) <= 80; }

// Where Flow has its activations from. Slot: registers of a step on its way; load<IT>(slot): requests step IT; get<IT>(slot, n): those of token n.
// The staged ones:
template <class T, int COLS, int N>
struct LdsX {
    using Sh = RowShape<T, COLS>;
    static constexpr int STEP = Sh::BPI * T::BE;   // columns
    static_assert(STEP % kStagePeriod == 0);
    struct Slot {};
    const XAt<T> xa;
    __device__ __forceinline__ explicit LdsX(int lane) : xa(Sh::block(lane), Sh::part(lane), true) {}
    template <int IT> __device__ __forceinline__ void load(Slot&) const {}
    template <int IT> __device__ __forceinline__ typename XAt<T>::X get(Slot&, int n) const { return xa.staged(n * 2 * COLS + IT * STEP, COLS, N * 2 * COLS + n * rec_bytes(COLS) + rec_bytes(IT * STEP)); }
};
// Floats in memory, token n at x + n * stride:
template <class T, int COLS, int N>
struct MemX {
    using Sh = RowShape<T, COLS>;
    using X = typename LaneAt<T>::X;
    static constexpr int W = T::BE / 4, BIAS = COLS * 4 > 4096 ? 4096 : 0;   // 16-byte words per lane and token
    struct Slot { X x[N]; };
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
            s.x[n].v[0] = at<u32x4, AT>(x[n], o);
            if constexpr (W == 2) s.x[n].v[1] = at<u32x4, AT + 16>(x[n], o);
        }
    }
    template <int IT> __device__ __forceinline__ X get(Slot& s, int n) const { return s.x[n]; }
};
// ---------------------------------------------------------------------------------------------
// Src: the wave's list of row groups; MASKED: some of them concern only some of the tokens. more(g): group g exists; bases(g, b): addresses of its RPW x NMAT rows (uniform; valid for any g); mask(g): tokens that need it (uniform).
//      A lane finishes one row and token: store(g, i, n, v, aux) has the results of row i for token n, v[matrix]. Aux, load_aux(g, i, n, aux): what it needs from memory for that.
//      place(g), if there is one: what store() needs and is the same on all lanes; store() gets it instead of g. Not all lanes are active there, so it must not call lane_of().
template <class T, int COLS, int N, int RPW, int NMAT, int DEP, class Src, class Act = LdsX<T, COLS, N>>
struct Flow {
    using L = LaneAt<T>;
    using X = typename L::X;
    using Sh = RowShape<T, COLS>;
    using Res = Grid<N, RPW>;
    static constexpr int NIT = Sh::NIT, UF = lcm_cx(DEP, NIT), NR = RPW * NMAT;
    static_assert(Sh::RS == 1 && Res::K <= 32);
    const Src& src;
    const int lane, tok, row;    // tok, row: what the lane finishes, of a group
    const L la;
    const Act& act;
    const uint8_t PK_AS* b[NR];
    typename L::Raw raw[DEP][NR];
    typename Act::Slot x[DEP];
    typename Src::Aux aux[DEP];
    float acc[NR * N];

    __device__ __forceinline__ Flow(const Src& s, const Act& a, int lane_) : src(s), lane(lane_), tok(Res::token(lane_ % Res::K)), row(Res::row(lane_ % Res::K)), la(Sh::lane_at(lane_)), act(a) {}

    static constexpr bool TICKETS = requires(const Src& s) { s.turn(); };
    // J counts the steps of the unrolled loop. The step belongs to group g, which is AHEAD groups behind the one that is computed (tickets)
    template <int J, int AHEAD, bool X = true>
    __device__ __forceinline__ void issue(int g) {
        constexpr int IT = J % NIT, SL = J % DEP;
        if constexpr (IT == 0) {
            if constexpr (TICKETS) src.template request<AHEAD>(b);
            else src.bases(g, b);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) raw[SL][r] = la.template load<IT * Sh::BPI * T::BB - Sh::BIAS>(b[r] + Sh::BIAS);
        if constexpr (X) act.template load<IT>(x[SL]);
        if constexpr (IT == NIT - 1) {
            if constexpr (TICKETS) src.template load_aux<AHEAD>(row, min(tok, N - 1), aux[SL]);
            else src.load_aux(g, row, min(tok, N - 1), aux[SL]);
        }
        issued();
    }
    // The products with token n, into the sums of place `to`
    __device__ __forceinline__ void add(const typename L::WU (&wu)[NR], X& a, int to) {
        a.arrive();
#pragma unroll
        for (int r = 0; r < NR; ++r) L::add(wu[r], a, acc[r * N + to]);
#pragma unroll
        for (int r = 0; r < NR; ++r) need(acc[r * N + to]);   // the sums are formed here: left alone, the compiler keeps the integer products of many steps for later
    }
    // The end of a group of which M tokens have been computed: token `only`, or all if that is negative
    template <int M>
    __device__ __forceinline__ void finish(int g, int only, const typename Src::Aux& x) {
        using Out = Grid<M, RPW>;
        float v[NMAT];
#pragma unroll
        for (int m = 0; m < NMAT; ++m) {
            Floats<Out::K> a = {};
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int n = 0; n < M; ++n) a.v[Out::index(n, i)] = acc[(i * NMAT + m) * N + n];
            v[m] = lane_sums<Sh::LL, 1, Out::have()>(a).v[0];
        }
        const int i = lane % Out::K, n = only < 0 ? Out::token(i) : only;
        const auto to = [&] { if constexpr (requires { src.place(g); }) return src.place(g); else return g; }();
        if (lane < Out::K && Out::token(i) < M) src.store(to, Out::row(i), n, v, x);
    }
    template <int J>
    __device__ __forceinline__ void compute(int g, const char* tab) {
        constexpr int IT = J % NIT, SL = J % DEP;
        if constexpr (IT == 0) {
#pragma unroll
            for (int i = 0; i < NR * N; ++i) acc[i] = 0.f;
        }
        const unsigned mask = src.mask(g);
        const bool many = !Src::MASKED || (mask & (mask - 1u));   // most experts have one token
        const int only = many ? -1 : __ffs(mask) - 1;
        X a[N];
        if constexpr (Src::MASKED) {
            if (many) {
#pragma unroll
                for (int n = 0; n < N; ++n) if ((mask >> n) & 1u) a[n] = act.template get<IT>(x[SL], n);
            } else a[0] = act.template get<IT>(x[SL], only);
        } else a[0] = act.template get<IT>(x[SL], 0);
        issued();
        typename L::WU wu[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) L::arrive(raw[SL][r]);
#pragma unroll
        for (int r = 0; r < NR; ++r) wu[r] = la.unpack(raw[SL][r], tab);
        if constexpr (Src::MASKED) {
            if (many) {
#pragma unroll
                for (int n = 0; n < N; ++n) if ((mask >> n) & 1u) add(wu, a[n], n);
            } else add(wu, a[0], 0);
        } else {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                if (one_ahead<X>() ? n + 1 < N : n > 0) a[n + one_ahead<X>()] = act.template get<IT>(x[SL], n + one_ahead<X>());
                issued();
                add(wu, a[n], n);
            }
        }
        if constexpr (IT == NIT - 1) {
            if (many) finish<N>(g, -1, aux[SL]);
            else finish<1>(g, only, aux[SL]);
            if constexpr (requires { src.done(g); }) src.done(g);
        }
    }
    template <int... J>
    __device__ __forceinline__ void begin(std::integer_sequence<int, J...>) { (issue<J, J / NIT + 1, false>(J / NIT), ...); }
    template <int... J>
    __device__ __forceinline__ void ready(std::integer_sequence<int, J...>) { (act.template load<J % NIT>(x[J]), ...); issued(); }
    // Requests the weights of the first DEP - 1 steps; ready(): their activations, once they are valid
    __device__ __forceinline__ void begin() { begin(std::make_integer_sequence<int, DEP - 1>{}); }
    __device__ __forceinline__ void ready() { ready(std::make_integer_sequence<int, DEP - 1>{}); }

    template <int J>
    __device__ __forceinline__ void step(int g0, const char* tab) {
        if constexpr (TICKETS && J % NIT == 0) src.turn();
        issue<(J + DEP - 1) % UF, (J + DEP - 1) / NIT - J / NIT>(g0 + (J + DEP - 1) / NIT);
        if constexpr (J >= NIT) if (!src.more(g0 + J / NIT)) return;
        compute<J>(g0 + J / NIT, tab);
    }
    template <int... J>
    __device__ __forceinline__ void body(std::integer_sequence<int, J...>, int g0, const char* tab) { (step<J>(g0, tab), ...); }
    __device__ __forceinline__ bool again(int g) const { if constexpr (TICKETS) return src.again(); else return src.more(g); }
    // All groups; begin() and ready() came first. For waves with at least one group.
    __device__ __forceinline__ void run(const char* tab) {
        int g0 = 0;
        do body(std::make_integer_sequence<int, UF>{}, g0, tab);
        while (again(g0 += UF / NIT));
    }
};

// ---------------------------------------------------------------------------------------------
// Rows of a matrix so long that a wave takes all it has to compute at the same time, step by step over the columns: RPW rows with DEP - 1 steps of them on their way.
// Act: the activations. load(): requests them; stage<S>(): puts into LDS what the steps from S on need; get<S>(n): those of token n at step S; SHARED: the first steps are the same for all N tokens.

// Vectors of COLS columns, in LDS at once or, when they do not fit, one half of the columns after the other
template <class T, int COLS, int N>
struct HalvesX {
    using Sh = RowShape<T, COLS>;
    static constexpr int PARTS = N * act_bytes(COLS) <= kXBytes ? 1 : 2, PC = COLS / PARTS, PIT = Sh::NIT / PARTS, SHARED = 0;
    static_assert(Sh::NIT % PARTS == 0 && RowShape<T, PC>::BPI == Sh::BPI);
    Stage<COLS, N, PARTS> x[PARTS];
    const LdsX<T, PC, N> act;
    __device__ __forceinline__ explicit HalvesX(int lane) : act(lane) {}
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
    template <int S> __device__ __forceinline__ typename LaneAt<T>::X get(int n) const {
        typename LdsX<T, PC, N>::Slot none;
        return act.template get<S % PIT>(none, n);
    }
};
template <class T, int COLS, int N, int RPW, int DEP, class Act = HalvesX<T, COLS, N>>
struct Sweep {
    using L = LaneAt<T>;
    using X = typename L::X;
    using Sh = RowShape<T, COLS>;
    static constexpr int NIT = Sh::NIT;
    static_assert(Sh::RS == 1);
    const Here& me;
    const int row;
    const L la;
    const uint8_t PK_AS* b[RPW];
    typename L::Raw raw[DEP][RPW];
    float acc[RPW * N];
    Act x;

    // rows r and up, the last ones for an r past the end
    __device__ __forceinline__ Sweep(const PLin& mat, const Here& h, int r) : me(h), row(min(r, mat.rows - RPW)), la(Sh::lane_at(h.lane)), x(h.lane) {
        const uint8_t PK_AS* const w = pin((const uint8_t PK_AS*)mat.w);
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
        X a[TOK];
        a[0] = x.template get<S>(0);
        issued();
        typename L::WU wu[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) L::arrive(raw[S % DEP][r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = la.unpack(raw[S % DEP][r], nullptr);
#pragma unroll
        for (int n = 0; n < TOK; ++n) {      // as in Flow::compute
            if (one_ahead<X>() ? n + 1 < TOK : n > 0) a[n + one_ahead<X>()] = x.template get<S>(n + one_ahead<X>());
            issued();
            a[n].arrive();
#pragma unroll
            for (int r = 0; r < RPW; ++r) L::add(wu[r], a[n], acc[r * N + n]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) need(acc[r * N + n]);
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
        using Res = Grid<N, RPW>;
        Floats<Res::K> a = {};
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int n = 0; n < N; ++n) a.v[Res::index(n, r)] = acc[r * N + n];
        const float v = lane_sums<Sh::LL, 1, Res::have()>(a).v[0];
        const int n = Res::token(me.lane), r = Res::row(me.lane);
        if (n < N && r < RPW) put(y, byte_off((unsigned)(n * ys + row + r) * 4), v);
    }
};
// A matrix of long rows from its first weights in front of the barrier to its last row. A wave takes RPW rows from `row` on, and in a small grid again every `round` rows.
// quit(): loaded behind the barrier; not 0: there is nothing to do, and the result is false.
struct Never { __device__ __forceinline__ unsigned operator()() const { return 0; } };
template <class T, int COLS, int N, int RPW, int DEP, class Act = HalvesX<T, COLS, N>, class Quit = Never>
__device__ __forceinline__ bool sweep_from(int row, int round, const PLin& L, const int8_t PK_AS* xq, const void PK_AS* xm, float PK_AS* y, int ys, const Here& me, Gate& gate, const Quit& quit = {}) {
    for (int done = 0; done < L.rows; done += round, row += round) {
        Sweep<T, COLS, N, RPW, DEP, Act> f(L, me, row);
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
// The same with RPW rows for every wave
template <class T, int COLS, int N, int RPW, int DEP, class Act = HalvesX<T, COLS, N>, class Quit = Never>
__device__ __forceinline__ bool sweep(const PLin& L, const int8_t PK_AS* xq, const void PK_AS* xm, float PK_AS* y, int ys, const Here& me, Gate& gate, const Quit& quit = {}) {
    return sweep_from<T, COLS, N, RPW, DEP, Act>((me.wg * 8 + me.wave) * RPW, me.nwg * 8 * RPW, L, xq, xm, y, ys, me, gate, quit);
}

// ---------------------------------------------------------------------------------------------
// ROWS rows of a matrix whose rows are one step long, by one wave: requested at once and computed at once
template <class T, int COLS, int N, int ROWS>
struct Shot {
    using L = LaneAt<T>;
    using Sh = RowShape<T, COLS>;
    static constexpr int RPW = ROWS / Sh::RS;
    static constexpr int PART = Grid<N, RPW>::K <= 1 << Sh::LL ? RPW : (RPW + 1) / 2;   // rows whose results the lanes of a row slot can take at once
    static_assert(Sh::NIT == 1 && RPW * Sh::RS == ROWS);
    const int lane;
    const L la;
    const XAt<T> xa;
    typename L::Raw raw[RPW];
    typename L::X x[N];
    __device__ __forceinline__ explicit Shot(int lane_) : lane(lane_), la(Sh::lane_at(lane_)), xa(Sh::block(lane_), Sh::part(lane_), false) {}
    template <int... R>
    __device__ __forceinline__ void weights(const uint8_t PK_AS* w, std::integer_sequence<int, R...>) { ((raw[R] = la.template load<R * Sh::RS * Sh::RB>(w)), ...); }
    // w: address of the first row
    __device__ __forceinline__ void weights(const uint8_t PK_AS* w) {
        weights(w, std::make_integer_sequence<int, RPW>{});
        issued();
    }
    template <int... V>
    __device__ __forceinline__ void activations(const uint8_t PK_AS* q, const uint8_t PK_AS* m, std::integer_sequence<int, V...>) { ((x[V] = xa.template load<V, COLS>(q, m)), ...); }
    __device__ __forceinline__ void activations(const void PK_AS* q, const void PK_AS* m) {
        activations(pin((const uint8_t PK_AS*)q), pin((const uint8_t PK_AS*)m), std::make_integer_sequence<int, N>{});
        issued();
    }
    // The sums of the rows from FROM on
    template <int FROM, class Store>
    __device__ __forceinline__ void finish(const float (&acc)[RPW * N], const Store& store) {
        constexpr int COUNT = min_cx(PART, RPW - FROM);
        using Res = Grid<N, COUNT>;
        static_assert(Res::K <= 1 << Sh::LL);
        Floats<Res::K> a = {};
#pragma unroll
        for (int r = 0; r < COUNT; ++r)
#pragma unroll
            for (int n = 0; n < N; ++n) a.v[Res::index(n, r)] = acc[(FROM + r) * N + n];
        const float v = lane_sums<Sh::LL, 1, Res::have()>(a).v[0];
        const int n = Res::token(Sh::place(lane)), r = Res::row(Sh::place(lane));
        if (n < N && r < COUNT) store(n, (FROM + r) * Sh::RS + Sh::slot(lane), v);
        if constexpr (FROM + COUNT < RPW) finish<FROM + COUNT>(acc, store);
    }
    // store(n, r, v): value of token n in row r of the ROWS, called by the lane that has it
    template <class Store>
    __device__ __forceinline__ void compute(const char* tab, const Store& store) {
        typename L::WU wu[RPW];
        float acc[RPW * N];
#pragma unroll
        for (int r = 0; r < RPW; ++r) L::arrive(raw[r]);
#pragma unroll
        for (int r = 0; r < RPW; ++r) wu[r] = la.unpack(raw[r], tab);
#pragma unroll
        for (int i = 0; i < RPW * N; ++i) acc[i] = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            x[n].arrive();
#pragma unroll
            for (int r = 0; r < RPW; ++r) L::add(wu[r], x[n], acc[r * N + n]);
        }
        finish<0>(acc, store);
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
// Job: rows() and addr(row, bytes per row) of the matrix, what becomes of a result (store), and what that needs from memory (Aux, load). The last two get the first row of a group, uniform, and
// the lane's row in it. A group has rows of one matrix only: the numbers of rows are multiples of RPW.
template <class T, int COLS, int N, int RPW, class Job>
struct DenseSrc {
    using Sh = RowShape<T, COLS>;
    static constexpr int RPT = 8 * RPW;
    static constexpr bool MASKED = false;
    using Aux = typename Job::Aux;
    const Job& job;
    const int tile, step, wave, last;   // the workgroup takes the tiles tile, tile + step, .., last
    __device__ __forceinline__ DenseSrc(const Job& j, int wave_, int tile_, int step_) : job(j), tile(tile_), step(step_), wave(wave_), last(last_tile(tile_, step_, tiles())) {}
    __device__ __forceinline__ int tiles() const { return (job.rows() + RPT - 1) / RPT; }
    __device__ __forceinline__ int row0(int g) const { return (min(tile + g * step, last) * 8 + wave) * RPW; }
    __device__ __forceinline__ bool more(int g) const { return tile + g * step < tiles(); }
    __device__ __forceinline__ unsigned mask(int) const { return ~0u; }
    __device__ __forceinline__ void bases(int g, const uint8_t PK_AS* (&b)[RPW]) const {
        const int r0 = row0(g);
#pragma unroll
        for (int i = 0; i < RPW; ++i) b[i] = job.addr(min(r0 + i, job.rows() - 1), Sh::RB);
    }
    __device__ __forceinline__ void load_aux(int g, int i, int n, Aux& x) const { job.load(min(row0(g), job.rows() - RPW), i, n, x); }
    __device__ __forceinline__ void store(int g, int i, int n, const float (&v)[1], const Aux& x) const {
        const int r0 = row0(g);
        if (r0 < job.rows()) job.store(r0, i, n, v[0], x);
    }
};
// Tickets. Equal shares do not end at the same time: of two workgroups that share a WGP the older one goes first whenever both could compute, and one that has a WGP for itself is faster than both. In
// long phases the last wave needed a third longer than the first. So a wave has only its first group for sure and draws a ticket for every further one, from a counter in the control block.
//
// The ticket for a group is requested together with the weights of the group before, in front of them, so that it is there when it is needed. The request must not depend on a condition (see above), and
// it is one for the whole line of the counter: lane l adds to word l, and only lane 0 adds something.
//
// Behind the groups of the first pool there may be those of a second one, with its own counter and for some of the waves only. They go over to it without a gap: the first ticket that finds the first
// pool empty stands for the wave's own group of the second.
struct Pool {
    unsigned PK_AS* line;            // the counter of the tickets
    int own, base;                   // the wave's own group; the group of ticket 0
};
constexpr int kNoEnd = 0x7fffffff;
struct Tickets {
    mutable unsigned PK_AS* line;
    mutable int base;
    mutable int group[4];            // the group that is computed and those behind it that are requested
    mutable unsigned drawn;          // lane 0: the ticket for the next one
    const int end;                   // of the groups of the first pool, if there is another one
    const Pool second;
    // job 0 or 1 of the phase. own: the wave's first group, if it is one of the `waves`
    __device__ __forceinline__ Tickets(const PGlobalW* G, unsigned tag, int job, int own, int waves)
        : Tickets({counters(G, tag, job), own, waves}, kNoEnd, {}) {}
    __device__ __forceinline__ Tickets(const Pool& first, int end_, const Pool& second_)
        : line(first.line), base(first.base), group{first.own, first.own, first.own, first.own}, drawn((unsigned)(first.own - first.base)), end(end_), second(second_) {}
    // The next group of this wave
    __device__ __forceinline__ int draw() const {
        const int lane = __lane_id();
        int g = base + uniform((int)drawn);
        if (g >= end && base != second.base) {
            g = second.own;
            base = second.base;
            line = second.line;
        }
        drawn = __hip_atomic_fetch_add((unsigned*)(line + lane), lane == 0 ? 1u : 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        issued();
        return g;
    }
};
template <class T, int COLS, int N, int RPW, class Job>
struct TicketSrc {
    using Sh = RowShape<T, COLS>;
    static constexpr bool MASKED = false;
    using Aux = typename Job::Aux;
    const Job& job;
    const Tickets& tk;
    const int groups;
    __device__ __forceinline__ TicketSrc(const Job& j, const Tickets& t) : job(j), tk(t), groups((j.rows() + RPW - 1) / RPW) {}
    __device__ __forceinline__ bool any() const { return tk.group[0] < groups; }
    // The next group is computed from here on
    __device__ __forceinline__ void turn() const {
#pragma unroll
        for (int i = 0; i < 3; ++i) tk.group[i] = tk.group[i + 1];
    }
    __device__ __forceinline__ bool more(int) const { return tk.group[0] < groups; }
    __device__ __forceinline__ bool again() const { return tk.group[1] < groups; }
    __device__ __forceinline__ unsigned mask(int) const { return ~0u; }
    // Past the end a wave requests the group again that it computes
    template <int AHEAD> __device__ __forceinline__ int row0() const { return (tk.group[AHEAD] < groups ? tk.group[AHEAD] : tk.group[0]) * RPW; }
    template <int AHEAD>
    __device__ __forceinline__ void request(const uint8_t PK_AS* (&b)[RPW]) const {
        static_assert(AHEAD < 4);
        tk.group[AHEAD] = tk.draw();
        const int r0 = row0<AHEAD>();
#pragma unroll
        for (int i = 0; i < RPW; ++i) b[i] = job.addr(r0 + i, Sh::RB);
    }
    template <int AHEAD> __device__ __forceinline__ void load_aux(int i, int n, Aux& x) const { job.load(row0<AHEAD>(), i, n, x); }
    __device__ __forceinline__ void store(int, int i, int n, const float (&v)[1], const Aux& x) const { job.store(tk.group[0] * RPW, i, n, v[0], x); }
    // Behind a group: a job may want to know when the wave goes over to the second pool
    __device__ __forceinline__ void done(int) const requires requires(const Job& j) { j.first_pool_done(); } { if (tk.group[0] < tk.end && tk.group[1] >= tk.end) job.first_pool_done(); }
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
    __device__ __forceinline__ void load(int, int, int, Aux&) const {}
    __device__ __forceinline__ void store(int row0, int i, int n, float v, const Aux&) const {
        pick(row0, [&](const PlainMat& x, int r) { put(x.y, byte_off((unsigned)(n * x.ys + r + i) * 4), v); });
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
    Stage<COLS, N> x;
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
// The same with tickets
template <class T, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ void ticket_flow(const Tickets& tk, const Job& job, const int8_t PK_AS* xq, const void PK_AS* xm, const Here& me, Gate& gate) {
    using Src = TicketSrc<T, COLS, N, RPW, Job>;
    const Src src(job, tk);
    const LdsX<T, COLS, N> act(me.lane);
    Flow<T, COLS, N, RPW, 1, DEP, Src> f(src, act, me.lane);
    const bool any = src.any();
    if (any) f.begin();
    gate.pass();
    Stage<COLS, N> x;
    x.load(me, xq, xm);
    x.store(me);
    if (any) f.run(nullptr);
}
// A further job on the activations that are already in s_x, for the waves that are the first to have done with job 0
template <class T, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ void ticket_more(const PGlobalW* G, unsigned tag, const Job& job, const Here& me) {
    using Src = TicketSrc<T, COLS, N, RPW, Job>;
    const Tickets tk(G, tag, 1, 0, 0);
    (void)tk.draw();
    tk.group[0] = uniform((int)tk.drawn);   // no group of its own: it waits for the first ticket
    const Src src(job, tk);
    if (!src.any()) return;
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
