// Software-pipelined GEMV loop of the shell build: the dense jobs and the gate / up projections of the resident experts.
//
// A wave works through a list of row groups (RPW rows per row slot, NMAT matrices at once). A group is read in NIT steps, one weight block per lane each. DEP steps are held in a ring of registers,
// so DEP - 1 of them are on their way while one is computed. Four rules make this a pipeline. The loops of gemv_v2.h break them and end up waiting for the step they have just requested:
//  * The compiler puts one number into each s_waitcnt vmcnt(n), "until at most n loads are outstanding", and takes the strictest of all paths that lead there. So no load is issued under a
//    run-time condition inside the loop (past the end of the list the last tile is requested again; another workgroup reads it at that time, so it comes from L2), and the loop has one exit.
//  * Reading a register waits for its load, so a ring slot is never copied: the loop body is unrolled over the ring.
//  * The scheduler moves arithmetic in front of loads. need() pins the wait for a step behind the request of the step that takes the freed place in the ring.
//  * The loads of a wave return in order. What the end of a group needs from memory (Src::Aux) is requested together with its last weights.
//
// The arithmetic is that of gemv_wg2, operation by operation and in the same order for every (row, token): the results are the same bit for bit.
#pragma once
#include <utility>

#ifndef FLOW_G1_RPW
#define FLOW_G1_RPW 2
#endif
#ifndef FLOW_G1_DEP
#define FLOW_G1_DEP 2
#endif

// A uniform address in global memory, computed here and not where it is used first
template <class T>
__device__ __forceinline__ T PK_AS* pin(T PK_AS* p) {
    unsigned long long v = (unsigned long long)p;
    unsigned lo = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)v), hi = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)(v >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    return (T PK_AS*)(((unsigned long long)hi << 32) | lo);
}
// Load at a uniform base, a 32-bit byte offset per lane and a constant: one address register, no address arithmetic
template <class V, int ADD = 0>
__device__ __forceinline__ V at(const void PK_AS* base, unsigned off) { return *(const V PK_AS*)((const char PK_AS*)base + (size_t)off + ADD); }
template <class V>
__device__ __forceinline__ void put(void PK_AS* base, unsigned off, V v) { *(V PK_AS*)((char PK_AS*)base + (size_t)off) = v; }
// Loads issued before this point are not moved behind it
__device__ __forceinline__ void issued() { asm volatile("" ::: "memory"); }
// The loads of these registers are complete from here on (the wait stands here)
template <class V>
__device__ __forceinline__ void need(V& v) { asm volatile("" : "+v"(v)); }
template <class V, class... Rest>
__device__ __forceinline__ void need(V& v, Rest&... rest) { need(v); need(rest...); }
// A 32-bit byte offset the optimizer does not take apart again (it would add its pieces to the 64-bit base, in vector registers)
__device__ __forceinline__ unsigned byte_off(unsigned o) { asm("" : "+v"(o)); return o; }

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
    static_assert(NIT * BPI * T::BE == COLS && NIT * BPI * T::BB <= 4096, "whole steps, and their offsets fit the instruction");
};

// Src: the wave's list of row groups. more(g): group g exists; bases(g, b): addresses of its RPW x NMAT rows (uniform; valid for any g); mask(g): tokens that need it (uniform);
//      Aux, load_aux(g, aux): memory operands of store; store(g, i, rs, v, aux): row i of row slot rs is done, v[token][matrix]
template <class T, int COLS, int N, int RPW, int NMAT, int DEP, class Src>
struct Flow {
    using V = V2<T>;
    using Sh = RowShape<T, COLS>;
    static constexpr int NIT = Sh::NIT, UF = lcm_cx(DEP, NIT), NR = RPW * NMAT;
    const Src& src;
    const int lr, rs, bslot, sub;
    const LaneAt<T> la;
    const uint8_t PK_AS* b[NR];
    typename V::Raw raw[DEP][NR];
    typename Src::Aux aux[DEP];
    float acc[NR * N];

    __device__ __forceinline__ Flow(const Src& s, int lane)
        : src(s), lr(lane & ((1 << Sh::LL) - 1)), rs(lane >> Sh::LL), bslot(lr / T::LPB), sub(lr % T::LPB), la((unsigned)(rs * Sh::RB + bslot * T::BB), sub) {}

    // J counts the steps of the unrolled loop
    template <int J>
    __device__ __forceinline__ void issue(int g) {
        constexpr int IT = J % NIT, SL = J % DEP;
        if constexpr (IT == 0) src.bases(g, b);
#pragma unroll
        for (int r = 0; r < NR; ++r) raw[SL][r] = la.template load<IT * Sh::BPI * T::BB>(b[r]);
        if constexpr (IT == NIT - 1) src.load_aux(g, aux[SL]);
        issued();
    }
    template <int J>
    __device__ __forceinline__ void compute(int g, const int8_t* xq, const XMeta* xm, const char* tab) {
        constexpr int IT = J % NIT, SL = J % DEP;
        typename V::WU wu[NR];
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
            for (int t = 0; t < 2; ++t) {
                const typename T::X x = T::load_x(xq, xm, COLS, 2 * n + t, bslot + IT * Sh::BPI, sub);
#pragma unroll
                for (int r = 0; r < NR; ++r) V::dotu(wu[r], x, acc[r * N + n]);
            }
        }
        if constexpr (IT == NIT - 1) {
            reduce_slot<NR * N>(acc, Sh::LL);
            if (lr == 0) {
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    float v[N][NMAT];
#pragma unroll
                    for (int n = 0; n < N; ++n)
#pragma unroll
                        for (int m = 0; m < NMAT; ++m) v[n][m] = acc[(i * NMAT + m) * N + n];
                    src.store(g, i, rs, v, aux[SL]);
                }
            }
        }
    }
    template <int... J>
    __device__ __forceinline__ void begin(std::integer_sequence<int, J...>) { (issue<J>(J / NIT), ...); }
    // Requests the first DEP - 1 steps
    __device__ __forceinline__ void begin() { begin(std::make_integer_sequence<int, DEP - 1>{}); }

    template <int J>
    __device__ __forceinline__ void step(int g0, const int8_t* xq, const XMeta* xm, const char* tab) {
        issue<(J + DEP - 1) % UF>(g0 + (J + DEP - 1) / NIT);
        if constexpr (J >= NIT) if (!src.more(g0 + J / NIT)) return;
        compute<J>(g0 + J / NIT, xq, xm, tab);
    }
    template <int... J>
    __device__ __forceinline__ void body(std::integer_sequence<int, J...>, int g0, const int8_t* xq, const XMeta* xm, const char* tab) { (step<J>(g0, xq, xm, tab), ...); }
    // All groups; begin() came first. For waves with at least one group.
    __device__ __forceinline__ void run(const int8_t* xq, const XMeta* xm, const char* tab) {
        int g0 = 0;
        do body(std::make_integer_sequence<int, UF>{}, g0, xq, xm, tab);
        while (src.more(g0 += UF / NIT));
    }
};

// ---------------------------------------------------------------------------------------------
// Activations in LDS: NVT virtual tokens (two terms per token) of COLS values and their block metadata, in the layout of stage_x. Nobody in the workgroup reads s_x any more when this is called.
template <int COLS, int NVT>
__device__ __forceinline__ void stage_flow(const int8_t PK_AS* xq, const void PK_AS* xm) {
    constexpr int QW = NVT * COLS / 16, MW = NVT * (COLS / 32) / 2, QN = (QW + 255) / 256, MN = (MW + 255) / 256;   // 16-byte words, words per thread
    static_assert((QW + MW) * 16 <= kXStage);
    const int t = M76_TG;
    const int8_t PK_AS* const q0 = pin(xq);
    const int8_t PK_AS* const m0 = pin((const int8_t PK_AS*)xm);
    u32x4 q[QN], m[MN];
#pragma unroll
    for (int k = 0; k < QN; ++k) q[k] = at<u32x4>(q0, (unsigned)min(t + 256 * k, QW - 1) * 16);
#pragma unroll
    for (int k = 0; k < MN; ++k) m[k] = at<u32x4>(m0, (unsigned)min(t + 256 * k, MW - 1) * 16);
    issued();
#pragma unroll
    for (int k = 0; k < QN; ++k) if (t + 256 * k < QW) *reinterpret_cast<u32x4a*>(s_x + (t + 256 * k) * 16) = q[k];
#pragma unroll
    for (int k = 0; k < MN; ++k) if (t + 256 * k < MW) *reinterpret_cast<u32x4a*>(s_x + (QW + t + 256 * k) * 16) = m[k];
    lds_sync();
}

// ---------------------------------------------------------------------------------------------
// Dense jobs. Job: rows() and addr(row, bytes per row) of the matrix, what becomes of a finished row (store), and what that needs from memory (Aux, load).
// A tile is what the 8 waves of a workgroup compute together, 8 x RPW rows per row slot; tiles are dealt round-robin.
template <class T, int COLS, int N, int RPW, class Job>
struct DenseSrc {
    using Sh = RowShape<T, COLS>;
    static constexpr int RPT = 8 * RPW * Sh::RS;
    struct Aux { typename Job::Aux a[RPW]; };
    const Job& job;
    int tile, step, wave;   // the workgroup takes the tiles tile, tile + step, ..
    __device__ __forceinline__ int tiles() const { return (job.rows() + RPT - 1) / RPT; }
    __device__ __forceinline__ int row0(int g) const { return (min(tile + g * step, tiles() - 1) * 8 + wave) * (RPW * Sh::RS); }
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
// K matrices of the same policy one after another, each with its own output y[n * ys + row]
template <int N, int K>
struct PlainJob {
    struct Aux {};
    struct Mat { const uint8_t PK_AS* w; int rows; float PK_AS* y; int ys; } m[K];
    __device__ __forceinline__ int rows() const {
        int r = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) r += m[k].rows;
        return r;
    }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const {
        const uint8_t PK_AS* w = m[0].w;
#pragma unroll
        for (int k = 1; k < K; ++k) if (row >= m[k - 1].rows) { row -= m[k - 1].rows; w = m[k].w; } else break;
        return w + (size_t)row * rb;
    }
    __device__ __forceinline__ void load(int, Aux&) const {}
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux&) const {
        float PK_AS* y = m[0].y;
        int ys = m[0].ys;
#pragma unroll
        for (int k = 1; k < K; ++k) if (row >= m[k - 1].rows) { row -= m[k - 1].rows; y = m[k].y; ys = m[k].ys; } else break;
#pragma unroll
        for (int n = 0; n < N; ++n) y[(size_t)n * ys + row] = v[n][0];
    }
};
template <int N>
__device__ __forceinline__ typename PlainJob<N, 1>::Mat plain_mat(const PLin& L, float PK_AS* y, int ys) { return {(const uint8_t PK_AS*)L.w, L.rows, y, ys}; }

// GDN input projection: rows below 8192 pass the causal convolution over the last three positions and silu, the rest is stored as it is. The state before the window comes from memory, the later
// ones are the values themselves; the state after every token goes to its slot of the ring.
template <int N>
struct ConvJob {
#if M103_MS
    static constexpr int NS = N;   // the tokens belong to several sequences, and each of them may be the first of its sequence
#else
    static constexpr int NS = 1;
#endif
    struct Aux { float4 w; float3 s[NS]; };
    const uint8_t PK_AS* m;
    int nrow, ys;
    float PK_AS *y, *u;
    const float PK_AS* cw;
    const float PK_AS* in[NS];     // state before token n
    float PK_AS* out[N];           // state after token n
    // pos0: position of the first token; several sequences: the block index
    __device__ __forceinline__ ConvJob(const PLin& L, float PK_AS* y_, int ys_, float PK_AS* u_, const float PK_AS* cw_, float PK_AS* cs, int pos0)
        : m(pin((const uint8_t PK_AS*)L.w)), nrow(L.rows), ys(ys_), y(pin(y_)), u(pin(u_)), cw(pin(cw_)) {
        const auto slot = [&](int n, int back) {
#if M103_MS
            const PSessDesc* d = ms_desc(n);
            return pin((float PK_AS*)d->L[pos0].gdn_conv + (size_t)((ms_pos(n) + d->R - back) % d->R) * kCSlot);
#else
            return pin(cs + (size_t)((pos0 + n + kRing - back) % kRing) * kCSlot);
#endif
        };
#pragma unroll
        for (int n = 0; n < NS; ++n) in[n] = slot(n, 1);
#pragma unroll
        for (int n = 0; n < N; ++n) out[n] = slot(n, 0);
    }
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int row, Aux& x) const {
        const unsigned r = byte_off(row < 8192 ? row : 0);
        x.w = at<float4>(cw, r * 16);
#pragma unroll
        for (int n = 0; n < NS; ++n) x.s[n] = at<float3>(in[n], r * 12);
    }
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux& a) const {
        const unsigned r = byte_off(row);
        if (row >= 8192) {
#pragma unroll
            for (int n = 0; n < N; ++n) put(y + (size_t)n * ys, r * 4, v[n][0]);
            return;
        }
        float s0 = a.s[0].x, s1 = a.s[0].y, s2 = a.s[0].z;
#pragma unroll
        for (int n = 0; n < N; ++n) {
#if M103_MS
            if (ms_first(n)) { s0 = a.s[n].x; s1 = a.s[n].y; s2 = a.s[n].z; }
#endif
            const float x = v[n][0];
            float sum = 0.f;
            sum += a.w.x * s0;
            sum += a.w.y * s1;
            sum += a.w.z * s2;
            sum += a.w.w * x;
            put(u + (size_t)n * 8192, r * 4, silu_f(sum));
            put(out[n], r * 12, make_float3(s1, s2, x));
            s0 = s1; s1 = s2; s2 = x;
        }
    }
};
// Output head: the logits if somebody wants them, and the running maximum per token (the lowest row on ties, whatever the order of the rows)
template <int N>
struct HeadJob {
    struct Aux {};
    const uint8_t PK_AS* m;
    int nrow;
    float PK_AS* logits;
    int vocab;
    float (&bv)[N];
    int (&bi)[N];
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int, Aux&) const {}
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux&) const {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float a = v[n][0];
            if (logits) logits[(size_t)n * vocab + row] = a;
            if (a > bv[n] || (a == bv[n] && row < bi[n])) { bv[n] = a; bi[n] = row; }
        }
    }
};

// One dense job, from its first weights in front of the barrier to its last row, on the workgroups that take the tiles tile, tile + step, ..; the activations stay in s_x. Returns the number of tiles.
template <class T, int COLS, int N, int RPW, int DEP, class Job, class Wait>
__device__ __forceinline__ int dense_flow(const Job& job, const int8_t PK_AS* xq, const void PK_AS* xm, int tile, int step, const Wait& wait) {
    using Src = DenseSrc<T, COLS, N, RPW, Job>;
    const Src src{job, tile, step, __builtin_amdgcn_readfirstlane((int)(M76_TG >> 5))};
    Flow<T, COLS, N, RPW, 1, DEP, Src> f(src, M76_TG & 31);
    const bool any = src.more(0);
    if (any) f.begin();
    wait();
    stage_flow<COLS, 2 * N>(xq, xm);
    if (any) f.run(reinterpret_cast<const int8_t*>(s_x), reinterpret_cast<const XMeta*>(s_x + 2 * N * COLS), nullptr);
    return src.tiles();
}
// A further job on the activations that are already in s_x
template <class T, int COLS, int N, int RPW, int DEP, class Job>
__device__ __forceinline__ void dense_more(const Job& job, int tile, int step) {
    using Src = DenseSrc<T, COLS, N, RPW, Job>;
    const Src src{job, tile, step, __builtin_amdgcn_readfirstlane((int)(M76_TG >> 5))};
    if (!src.more(0)) return;
    Flow<T, COLS, N, RPW, 1, DEP, Src> f(src, M76_TG & 31);
    f.begin();
    f.run(reinterpret_cast<const int8_t*>(s_x), reinterpret_cast<const XMeta*>(s_x + 2 * N * COLS), nullptr);
}
// Depth of the ring: two or three steps on their way are enough to keep the memory bus busy
template <class T, int COLS> __host__ __device__ constexpr int flow_dep() { return RowShape<T, COLS>::NIT == 1 ? 3 : 4; }
// f(policy of matrix type ty)
template <class F>
__device__ __forceinline__ void by_type(int ty, const F& f) {
    switch (ty) {
        case 0: f(PolQ8_0{}); break;
        case 1: f(PolQ5_K{}); break;
        case 2: f(PolQ6_K{}); break;
        case 3: f(PolIQ4_XS{}); break;
        default: f(PolQ4_K{}); break;
    }
}
// Tile of this workgroup in a job that follows `before` tiles of other jobs in the same round-robin deal
__device__ __forceinline__ int next_tile(int tile, int step, int before) {
    if (tile >= before) return tile - before;
    return tile + (before - tile + step - 1) / step * step - before;
}
