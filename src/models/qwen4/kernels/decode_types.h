// What the matrix products of the decode kernels multiply: activations in 16-bit fixed point, and the weight blocks of the file formats.
#pragma once
#include "decode_base.h"

#pragma clang diagnostic ignored "-Walign-mismatch"   // need(): the words of a block are unaligned in memory, in registers it does not matter

// ---------------------------------------------------------------------------------------------
// Activations: x = d q with |q| <= 32639 and a step d per 32 columns. q = 256 h + l with two signed bytes, so a sum of w q over bytes w is two runs of v_dot4 and one integer:
// (sum w h << 8) + sum w l. (One byte is not enough: it costs more accuracy than the weights of the file do, docs/reports/task_m2.4_report.md.)
//
// A vector of C columns, a multiple of 64, is the plane of the h, C bytes, the plane of the l, and apart from them C / 32 records of 16 bytes: record 2 c + p has {d, s} of the columns 64 c .. + 31
// and {d, s} of the 32 behind them, with s = -32 d sum q over the 16 columns of half p. The K-quants need that sum: their weights have an offset.
constexpr int kActMax = 127 * 256 + 127;
__host__ __device__ constexpr int rec_bytes(int cols) { return cols / 2; }
__host__ __device__ constexpr int act_bytes(int cols) { return 2 * cols + rec_bytes(cols); }

struct Quant {
    int q;
    float d, s;       // s: of the lane's half
};
// N blocks of 32 columns at once, one column per lane: every stage runs over all of them before the next, so that their latencies overlap
template <int N>
__device__ __forceinline__ void quantize(const float (&v)[N], Quant (&o)[N]) {
#pragma clang fp contract(off)
    float a[N];
    int s[N];
#pragma unroll
    for (int j = 0; j < N; ++j) a[j] = fabsf(v[j]);
    wave_max(a);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float id = a[j] > 1e-30f ? (float)kActMax * __builtin_amdgcn_rcpf(a[j]) : 0.f;
        o[j].q = s[j] = (int)rintf(v[j] * id);
        o[j].d = a[j] * (1.f / (float)kActMax);
    }
#pragma unroll
    for (int m = 8; m > 0; m >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) s[j] += xs(s[j], m);
#pragma unroll
    for (int j = 0; j < N; ++j) o[j].s = (float)s[j] * o[j].d * -32.f;
}
__device__ __forceinline__ Quant quantize(float v) {
    const float a[1] = {v};
    Quant o[1];
    quantize(a, o);
    return o[0];
}
// In LDS the words of 16 bytes of a plane have another order, and so do the records. A load of 16 bytes serves the lanes 4 q .. 4 q + 3 together with 4 (q ^ 5) .. 4 (q ^ 5) + 3 and takes a clock for them
// if they want different places in 128 bytes, a clock more for every further word that one place is wanted for. In the order of the columns the lanes of the K-quants and of the types with codebooks
// want every place twice. So every other group of eight words is stored back to front in halves, 3 2 1 0 7 6 5 4 (docs/reports/task_fourth_draft_report.md; Q6_K is the one type that still needs two clocks).
__host__ __device__ constexpr int staged_word(int u) { return u ^ (u >> 3 & 1) * 3; }
__host__ __device__ constexpr int staged_record(int r) { return r ^ (r >> 2 & 2); }
constexpr int kStagePeriod = 512;          // columns after which both orders repeat

// Stores the columns 32 block .. + 31 of vector `vec`; xq: the planes, xm: the records of all vectors. STAGED: in the order for LDS, for vectors of 256 columns (their records have the same one there)
template <bool STAGED = false, class Q, class M>
__device__ __forceinline__ void put_quant(Q* xq, M* xm, int cols, int vec, int block, const Quant& q) {
    const int lane = __lane_id();
    Q* const h = xq + (size_t)vec * 2 * cols + (STAGED ? staged_word(block * 2 + (lane >> 4)) * 16 + (lane & 15) : block * 32 + lane);
    h[0] = (int8_t)((q.q + 128) >> 8);
    h[cols] = (int8_t)q.q;
    if ((lane & 15) == 0) {
        float2* const r = (float2*)((char*)xm + (size_t)vec * rec_bytes(cols)) + (block >> 1) * 4 + (lane >> 4) * 2 + (block & 1);
        *r = make_float2(q.d, q.s);
    }
}

// A lane's activations of a step: W words of each plane, and either the R records about them or, for weights without an offset, the step of the lane's 32 columns
template <int W_, int R_>
struct Act {
    static constexpr int W = W_, R = R_;
    u32x4 h[W], l[W], r[R];
    __device__ __forceinline__ float d(int i) const { return as_f((int)(i & 1 ? r[i / 2].z : r[i / 2].x)); }
    __device__ __forceinline__ float s(int i) const { return as_f((int)(i & 1 ? r[i / 2].w : r[i / 2].y)); }
    __device__ __forceinline__ void arrive() {
#pragma unroll
        for (int k = 0; k < W; ++k) need(h[k], l[k]);
#pragma unroll
        for (int k = 0; k < R; ++k) need(r[k]);
    }
};
template <int W_>
struct Act<W_, 0> {
    static constexpr int W = W_, R = 0;
    u32x4 h[W], l[W];
    float step;
    __device__ __forceinline__ void arrive() {
#pragma unroll
        for (int k = 0; k < W; ++k) need(h[k], l[k]);
        need(step);
    }
};

// ---------------------------------------------------------------------------------------------
// Weights. LaneAt<T>: a lane's part of the blocks of type T.
//   LaneAt(o, sub)           o: byte offset of the lane's first block in a row group, sub: the lane's part of a block
//   Raw load<ADD>(row)       the words of that part, as they lie in memory, of the block ADD bytes further on; arrive(raw): they are there from here on
//   WU unpack(raw, tab)      integers and scales
//   X                        the activations that belong to them; word(sub, k), record(sub, j): their places in a block of the vector (BE columns), in 16 bytes
//   add(wu, x, acc)          acc += the products, rounded as written: TERMS terms from SUMS sums of integers, one for each word of the activations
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

__device__ __forceinline__ unsigned comp4(const u32x4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// sum of w q over W times 16 columns; the bytes of w are signed
template <int W>
__device__ __forceinline__ int dot(const u32x4 (&w)[W], const u32x4 (&h)[W], const u32x4 (&l)[W]) {
    int a = 0;
#pragma unroll
    for (int k = 0; k < W; ++k) a = dot16s(w[k], h[k], a);
    a = (int)((unsigned)a << 8);
#pragma unroll
    for (int k = 0; k < W; ++k) a = dot16s(w[k], l[k], a);
    return a;
}
__device__ __forceinline__ int dot(const u32x4& w, const u32x4& h, const u32x4& l) { return dot16s(w, l, (int)((unsigned)dot16s(w, h, 0) << 8)); }

// L::add for R rows, whose sums lie `step` apart. All sums grow in turn, so that no instruction waits for the one before it: the compiler finds this order by itself only while it has registers to spare
template <class L, int R>
__device__ __forceinline__ void add_rows(const typename L::WU (&w)[R], const typename L::X& x, float* acc, int step) {
    int a[R][L::SUMS];
    const auto plane = [&](const u32x4 (&v)[L::SUMS], bool first) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < L::SUMS; ++m) a[r][m] = sdot4(comp4(L::weights(w[r], m), k), comp4(v[m], k), k > 0 ? a[r][m] : first ? 0 : (int)((unsigned)a[r][m] << 8));
    };
    plane(x.h, true);
    plane(x.l, false);
#pragma unroll
    for (int t = 0; t < L::TERMS; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) L::term(t, w[r], x, a[r], acc[r * step]);
}

template <class T> struct LaneAt;

template <>
struct LaneAt<PolQ8_0> {
    using X = Act<1, 0>;
    struct Raw { u32x4 q; unsigned dh; };
    struct WU { u32x4 q; float d; };
    unsigned q, d;
    __device__ __forceinline__ LaneAt(unsigned o, int s) : q(byte_off(o + 2 + 16 * s)), d(byte_off(o)) {}
    __device__ __forceinline__ static int word(int s, int) { return s; }
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const { return {at<u32x4, ADD>(b, q), at<u16u, ADD>(b, d)}; }
    __device__ __forceinline__ static void arrive(Raw& r) { need(r.q, r.dh); }
    __device__ __forceinline__ WU unpack(const Raw& r, const char*) const { return {r.q, h2f(r.dh)}; }
    static constexpr int SUMS = 1, TERMS = 1;
    __device__ __forceinline__ static const u32x4& weights(const WU& w, int) { return w.q; }
    __device__ __forceinline__ static void term(int, const WU& w, const X& x, const int (&a)[SUMS], float& acc) { acc = __builtin_fmaf(w.d, (float)a[0] * x.step, acc); }
    __device__ __forceinline__ static void add(const WU& w, const X& x, float& acc) { term(0, w, x, {dot(w.q, x.h[0], x.l[0])}, acc); }
};

// A lane takes half p = sub % 2 of the 32 weights of the sub-blocks 2 c and 2 c + 1, c = sub / 2: they share the bytes
template <bool Q5>
struct LaneAt<PolK45<Q5>> {
    using X = Act<2, 1>;
    struct Raw { u32x4 hd, q, h; };
    struct WU { u32x4 q[2]; float a[2], m[2]; };     // weights; d scale and dmin minimum / 32 of the sub-blocks
    unsigned hd, q, h;
    unsigned rot, sh, sc, k6, k4;                    // where the fifth bits and the scales of the sub-blocks are
    __device__ __forceinline__ LaneAt(unsigned o, int s) : hd(byte_off(o)), q(byte_off(o + (Q5 ? 48 : 16) + 16 * s)), h(byte_off(o + 16 + 16 * (s & 1))) {
        const int c = s >> 1;
        rot = (unsigned)(2 * c - 4) & 31u;
        sh = (unsigned)(c & 1) * 16;
        sc = sh + (c < 2 ? 0 : 2);                   // six bits; from the fifth sub-block on the upper two are the top bits of another byte
        k6 = c < 2 ? 0x3f3fu : 0x3030u;
        k4 = c < 2 ? 0u : 0x0f0fu;
    }
    __device__ __forceinline__ static int word(int s, int k) { return 4 * (s >> 1) + (s & 1) + 2 * k; }
    __device__ __forceinline__ static int record(int s, int) { return s; }
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        Raw r;
        r.hd = at<u32x4, ADD>(b, hd);
        r.q = at<u32x4, ADD>(b, q);
        if constexpr (Q5) r.h = at<u32x4, ADD>(b, h);
        else r.h = r.q;
        return r;
    }
    __device__ __forceinline__ static void arrive(Raw& r) {
        need(r.hd, r.q);
        if constexpr (Q5) need(r.h);
    }
    __device__ __forceinline__ WU unpack(const Raw& r, const char*) const {
        WU w;
        const unsigned s = ((r.hd.y >> sc) & k6) | ((r.hd.w >> sh) & k4), m = ((r.hd.z >> sc) & k6) | ((r.hd.w >> (sh + 4)) & k4);
        const float d = h2f(r.hd.x & 0xFFFFu), dmin = h2f(r.hd.x >> 16) * (1.f / 32.f);
        w.a[0] = d * (float)(s & 255u);
        w.a[1] = d * (float)((s >> 8) & 255u);
        w.m[0] = dmin * (float)(m & 255u);
        w.m[1] = dmin * (float)((m >> 8) & 255u);
        const auto low = [&](unsigned v, unsigned t) { return Q5 ? (v & 0x0f0f0f0fu) | (t & 0x10101010u) : v & 0x0f0f0f0fu; };
        const auto turn = [&](unsigned v) { return Q5 ? __builtin_amdgcn_alignbit(v, v, rot) : 0u; };   // bit 2 c of every byte becomes bit 4
        const u32x4 t = {turn(r.h.x), turn(r.h.y), turn(r.h.z), turn(r.h.w)};
        w.q[0] = {low(r.q.x, t.x), low(r.q.y, t.y), low(r.q.z, t.z), low(r.q.w, t.w)};
        w.q[1] = {low(r.q.x >> 4, t.x >> 1), low(r.q.y >> 4, t.y >> 1), low(r.q.z >> 4, t.z >> 1), low(r.q.w >> 4, t.w >> 1)};
        return w;
    }
    static constexpr int SUMS = 2, TERMS = 4;
    __device__ __forceinline__ static const u32x4& weights(const WU& w, int m) { return w.q[m]; }
    __device__ __forceinline__ static void term(int t, const WU& w, const X& x, const int (&a)[SUMS], float& acc) {
        acc = t < 2 ? __builtin_fmaf(w.a[t], (float)a[t] * x.d(t), acc) : __builtin_fmaf(w.m[t - 2], x.s(t - 2), acc);
    }
    __device__ __forceinline__ static void add(const WU& w, const X& x, float& acc) {
        const int a[SUMS] = {dot(w.q[0], x.h[0], x.l[0]), dot(w.q[1], x.h[1], x.l[1])};
#pragma unroll
        for (int t = 0; t < TERMS; ++t) term(t, w, x, a, acc);
    }
};

// A lane takes half `is` of four of the eight sub-blocks of 32, those of half n of the block. The weights are q - 32.
template <>
struct LaneAt<PolQ6_K> {
    using X = Act<4, 2>;
    struct Raw { u32x4 qa, qb, qh; u32x2 s8; unsigned dh; };
    struct WU { u32x4 q[4]; float a[4]; };
    unsigned a, h, s, d, sh;
    __device__ __forceinline__ LaneAt(unsigned o, int sb)
        : a(byte_off(o + 64 * (sb >> 1) + 16 * (sb & 1))), h(byte_off(o + 128 + 32 * (sb >> 1) + 16 * (sb & 1))), s(byte_off(o + 192 + 8 * (sb >> 1))), d(byte_off(o + 208)), sh((unsigned)(sb & 1) * 8) {}
    __device__ __forceinline__ static int word(int sb, int k) { return 8 * (sb >> 1) + (sb & 1) + 2 * k; }
    __device__ __forceinline__ static int record(int sb, int j) { return 4 * (sb >> 1) + (sb & 1) + 2 * j; }
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        return {at<u32x4, ADD>(b, a), at<u32x4, ADD + 32>(b, a), at<u32x4, ADD>(b, h), at<u32x2, ADD>(b, s), at<u16u, ADD>(b, d)};
    }
    __device__ __forceinline__ static void arrive(Raw& r) { need(r.qa, r.qb, r.qh, r.s8, r.dh); }
    __device__ __forceinline__ WU unpack(const Raw& r, const char*) const {
        WU w;
        const float scale = h2f(r.dh);
#pragma unroll
        for (int m = 0; m < 4; ++m) w.a[m] = scale * (float)(int)(int8_t)((m < 2 ? r.s8.x : r.s8.y) >> (sh + 16 * (m & 1)));
        const auto join = [](unsigned low, unsigned high) { return (low & 0x0f0f0f0fu) | (high & 0x30303030u); };
        const u32x4 &qa = r.qa, &qb = r.qb, &qh = r.qh;
        w.q[0] = {join(qa.x, qh.x << 4), join(qa.y, qh.y << 4), join(qa.z, qh.z << 4), join(qa.w, qh.w << 4)};
        w.q[1] = {join(qb.x, qh.x << 2), join(qb.y, qh.y << 2), join(qb.z, qh.z << 2), join(qb.w, qh.w << 2)};
        w.q[2] = {join(qa.x >> 4, qh.x), join(qa.y >> 4, qh.y), join(qa.z >> 4, qh.z), join(qa.w >> 4, qh.w)};
        w.q[3] = {join(qb.x >> 4, qh.x >> 2), join(qb.y >> 4, qh.y >> 2), join(qb.z >> 4, qh.z >> 2), join(qb.w >> 4, qh.w >> 2)};
        return w;
    }
    static constexpr int SUMS = 4, TERMS = 4;
    __device__ __forceinline__ static const u32x4& weights(const WU& w, int m) { return w.q[m]; }
    __device__ __forceinline__ static void term(int m, const WU& w, const X& x, const int (&a)[SUMS], float& acc) { acc = __builtin_fmaf(w.a[m], __builtin_fmaf((float)a[m], x.d(m), x.s(m)), acc); }
    __device__ __forceinline__ static void add(const WU& w, const X& x, float& acc) {
        const int a[SUMS] = {dot(w.q[0], x.h[0], x.l[0]), dot(w.q[1], x.h[1], x.l[1]), dot(w.q[2], x.h[2], x.l[2]), dot(w.q[3], x.h[3], x.l[3])};
#pragma unroll
        for (int m = 0; m < TERMS; ++m) term(m, w, x, a, acc);
    }
};

// The IQ types: a lane takes the 32 weights of sub-block `sub`
struct LaneIQ {
    using X = Act<2, 0>;
    struct WU { u32x4 q[2]; float d; };
    struct WU2 { u32x4 q[2]; float d[2]; };          // a scale per 16 weights
    __device__ __forceinline__ static int word(int s, int k) { return 2 * s + k; }
    __device__ __forceinline__ static void add(const WU& w, const X& x, float& acc) { acc = __builtin_fmaf(w.d, (float)dot(w.q, x.h, x.l) * x.step, acc); }
    __device__ __forceinline__ static void add(const WU2& w, const X& x, float& acc) {
        const float a = (float)dot(w.q[1], x.h[1], x.l[1]) * w.d[1];
        acc = __builtin_fmaf(__builtin_fmaf((float)dot(w.q[0], x.h[0], x.l[0]), w.d[0], a), x.step, acc);
    }
};
template <>
struct LaneAt<PolIQ4_XS> : LaneIQ {
    struct Raw { u32x2 hd; u32x4 q; };
    unsigned hd, q, s4, s2;
    __device__ __forceinline__ LaneAt(unsigned o, int s) : hd(byte_off(o)), q(byte_off(o + 8 + 16 * s)), s4((unsigned)s * 4), s2(16 + (unsigned)s * 2) {}
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const { return {at<u32x2, ADD>(b, hd), at<u32x4, ADD>(b, q)}; }
    __device__ __forceinline__ static void arrive(Raw& r) { need(r.hd, r.q); }
    // The low nibbles of the four bytes through kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}. v_perm looks up eight values; for a selector from 8 to 15 it gives
    // 0 or 0xFF by the table's sign bits. So each half of the table holds its values with the other half's answer to their selectors already in them, and the xor of both is the value.
    __device__ __forceinline__ static unsigned decode(unsigned v) {
        const unsigned s = v & 0x0f0f0f0fu;
        return __builtin_amdgcn_perm(0x091522cfu, 0x40529881u, s) ^ __builtin_amdgcn_perm(0x8ea6ba35u, 0x26190dfeu, s ^ 0x08080808u);
    }
    __device__ __forceinline__ WU unpack(const Raw& r, const char*) const {
        WU w;
        const unsigned scale = ((r.hd.y >> s4) & 15u) | (((r.hd.x >> s2) & 3u) << 4);
        w.d = h2f(r.hd.x & 0xFFFFu) * (float)((int)scale - 32);
        w.q[0] = {decode(r.q.x), decode(r.q.y), decode(r.q.z), decode(r.q.w)};
        w.q[1] = {decode(r.q.x >> 4), decode(r.q.y >> 4), decode(r.q.z >> 4), decode(r.q.w >> 4)};
        return w;
    }
};
// The types below look up groups of eight weights in tables in LDS. Their bytes are read one load each: they are for test models, not for speed
template <class T>
struct LaneTable : LaneIQ {
    unsigned o;
    int s;
    __device__ __forceinline__ LaneTable(unsigned o_, int s_) : o(o_), s(s_) {}
    __device__ __forceinline__ static u32x4 four(const unsigned (&v)[8], int k) { return {v[k], v[k + 1], v[k + 2], v[k + 3]}; }
};
template <>
struct LaneAt<PolIQ3_XXS> : LaneTable<PolIQ3_XXS> {
    using LaneTable::LaneTable;
    struct Raw { u32x2 idx; unsigned aux, dh; };
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        const uint8_t* const p = (const uint8_t*)(b + (size_t)o + ADD);
        return {ldw8(p + 2 + 8 * s), ld4(p + 66 + 4 * s), ld2(p)};
    }
    __device__ __forceinline__ static void arrive(Raw&) {}
    __device__ __forceinline__ WU unpack(const Raw& r, const char* lds) const {
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 1024);
        unsigned v[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? r.idx.x : r.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned long long m = smask[(r.aux >> (7 * l)) & 127u];
            v[2 * l] = sign_apply(grid[(word >> sh) & 0xFFu], (unsigned)m);
            v[2 * l + 1] = sign_apply(grid[(word >> (sh + 8)) & 0xFFu], (unsigned)(m >> 32));
        }
        return {{four(v, 0), four(v, 4)}, h2f(r.dh) * (0.5f + (float)(r.aux >> 28)) * 0.5f};
    }
};
template <>
struct LaneAt<PolIQ3_S> : LaneTable<PolIQ3_S> {
    using LaneTable::LaneTable;
    struct Raw { u32x2 idx; unsigned qh, sg, sc, dh; };
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        const uint8_t* const p = (const uint8_t*)(b + (size_t)o + ADD);
        return {ldw8(p + 2 + 8 * s), p[66 + s], ld4(p + 74 + 4 * s), p[106 + (s >> 1)], ld2(p)};
    }
    __device__ __forceinline__ static void arrive(Raw&) {}
    __device__ __forceinline__ WU unpack(const Raw& r, const char* lds) const {
        const unsigned* grid = reinterpret_cast<const unsigned*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
        unsigned v[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? r.idx.x : r.idx.y;
            const int sh = 16 * (l & 1);
            const unsigned long long m = smask[(r.sg >> (8 * l)) & 255u];
            v[2 * l] = sign_apply(grid[((word >> sh) & 0xFFu) | ((r.qh << (8 - 2 * l)) & 256u)], (unsigned)m);
            v[2 * l + 1] = sign_apply(grid[((word >> (sh + 8)) & 0xFFu) | ((r.qh << (7 - 2 * l)) & 256u)], (unsigned)(m >> 32));
        }
        return {{four(v, 0), four(v, 4)}, h2f(r.dh) * (float)(1 + 2 * (int)((r.sc >> (4 * (s & 1))) & 15u))};
    }
};
template <>
struct LaneAt<PolIQ2_XXS> : LaneTable<PolIQ2_XXS> {
    using LaneTable::LaneTable;
    struct Raw { u32x2 aux; unsigned dh; };
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        const uint8_t* const p = (const uint8_t*)(b + (size_t)o + ADD);
        return {ldw8(p + 2 + 8 * s), ld2(p)};
    }
    __device__ __forceinline__ static void arrive(Raw&) {}
    __device__ __forceinline__ WU unpack(const Raw& r, const char* lds) const {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 2048);
        unsigned v[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = grid[(r.aux.x >> (8 * l)) & 0xFFu], m = smask[(r.aux.y >> (7 * l)) & 127u];
            v[2 * l] = sign_apply((unsigned)g, (unsigned)m);
            v[2 * l + 1] = sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32));
        }
        return {{four(v, 0), four(v, 4)}, h2f(r.dh) * (0.5f + (float)(r.aux.y >> 28)) * 0.25f};
    }
};
template <>
struct LaneAt<PolIQ2_XS> : LaneTable<PolIQ2_XS> {
    using LaneTable::LaneTable;
    using WU = WU2;
    struct Raw { u32x2 q; unsigned sc, dh; };
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        const uint8_t* const p = (const uint8_t*)(b + (size_t)o + ADD);
        return {ldw8(p + 2 + 8 * s), p[66 + s], ld2(p)};
    }
    __device__ __forceinline__ static void arrive(Raw&) {}
    __device__ __forceinline__ WU unpack(const Raw& r, const char* lds) const {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        const unsigned long long* smask = reinterpret_cast<const unsigned long long*>(lds + 4096);
        unsigned v[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned q = ((l < 2 ? r.q.x : r.q.y) >> (16 * (l & 1))) & 0xFFFFu;
            const unsigned long long g = grid[q & 511u], m = smask[q >> 9];
            v[2 * l] = sign_apply((unsigned)g, (unsigned)m);
            v[2 * l + 1] = sign_apply((unsigned)(g >> 32), (unsigned)(m >> 32));
        }
        const float d = h2f(r.dh) * 0.25f;
        return {{four(v, 0), four(v, 4)}, {d * (0.5f + (float)(r.sc & 15u)), d * (0.5f + (float)(r.sc >> 4))}};
    }
};
template <>
struct LaneAt<PolIQ2_S> : LaneTable<PolIQ2_S> {
    using LaneTable::LaneTable;
    using WU = WU2;
    struct Raw { unsigned qs, sg, qh, sc, dh; };
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const {
        const uint8_t* const p = (const uint8_t*)(b + (size_t)o + ADD);
        return {ld4(p + 2 + 4 * s), ld4(p + 34 + 4 * s), p[66 + s], p[74 + s], ld2(p)};
    }
    __device__ __forceinline__ static void arrive(Raw&) {}
    __device__ __forceinline__ WU unpack(const Raw& r, const char* lds) const {
        const unsigned long long* grid = reinterpret_cast<const unsigned long long*>(lds);
        unsigned v[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = grid[((r.qs >> (8 * l)) & 0xFFu) | ((r.qh << (8 - 2 * l)) & 0x300u)];
            const unsigned sb = (r.sg >> (8 * l)) & 0xFFu;
            v[2 * l] = sign_apply((unsigned)g, spread4(sb & 15u));
            v[2 * l + 1] = sign_apply((unsigned)(g >> 32), spread4(sb >> 4));
        }
        const float d = h2f(r.dh) * 0.25f;
        return {{four(v, 0), four(v, 4)}, {d * (0.5f + (float)(r.sc & 15u)), d * (0.5f + (float)(r.sc >> 4))}};
    }
};

// BF16 (BF) and F32 matrices: a lane takes 16 bytes of a row per step, eight or four elements, and multiplies them with activations that are still floats
template <bool BF>
struct PolFloat {
    static constexpr int BE = BF ? 8 : 4, BB = 16, LPB = 1;
};
template <bool BF>
struct LaneAt<PolFloat<BF>> {
    static constexpr int BE = PolFloat<BF>::BE;
    struct X {
        u32x4 v[BE / 4];
        __device__ __forceinline__ void arrive() {
#pragma unroll
            for (int k = 0; k < BE / 4; ++k) need(v[k]);
        }
    };
    using Raw = u32x4;
    using WU = u32x4;
    unsigned o;
    __device__ __forceinline__ LaneAt(unsigned o_, int) : o(byte_off(o_)) {}
    template <int ADD> __device__ __forceinline__ Raw load(const uint8_t PK_AS* b) const { return at<u32x4, ADD>(b, o); }
    __device__ __forceinline__ static void arrive(Raw& r) { need(r); }
    __device__ __forceinline__ WU unpack(const Raw& r, const char*) const { return r; }
    __device__ __forceinline__ static void add(const WU& w, const X& x, float& acc) {
#pragma unroll
        for (int k = 0; k < BE; ++k) {
            const unsigned v = comp4(w, BF ? k / 2 : k);
            acc = __builtin_fmaf(as_f((int)(BF ? k & 1 ? v & 0xFFFF0000u : v << 16 : v)), as_f((int)comp4(x.v[k / 4], k % 4)), acc);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Byte offsets of a lane's activations in a vector: the words in a plane, and the records or the step
template <class T>
struct XAt {
    using X = typename LaneAt<T>::X;
    static constexpr int W = X::W, R = X::R;
    unsigned w[W], r[R > 0 ? R : 1];
    // For part `sub` of block `block` of the vector; staged: as Stage puts them into LDS
    __device__ __forceinline__ XAt(int block, int sub, bool staged) {
#pragma unroll
        for (int k = 0; k < W; ++k) {
            const int u = block * (T::BE / 16) + LaneAt<T>::word(sub, k);
            w[k] = byte_off((unsigned)(staged ? staged_word(u) : u) * 16);
        }
        if constexpr (R > 0) {
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int u = block * (T::BE / 32) + LaneAt<T>::record(sub, j);
                r[j] = byte_off((unsigned)(staged ? staged_record(u) : u) * 16);
            }
        } else {   // the step is in the records of both halves
            const int b = T::BE == 32 ? block : block * (T::BE / 32) + sub, u = b / 2 * 2 + sub % 2;
            r[0] = byte_off((unsigned)(staged ? staged_record(u) : u) * 16 + (unsigned)(b % 2) * 8);
        }
    }
    // From LDS: the planes start `q` bytes into s_x, one `cols` behind the other, the records at m
    __device__ __forceinline__ X staged(int q, int cols, int m) const {
        X x;
#pragma unroll
        for (int k = 0; k < W; ++k) x.h[k] = *reinterpret_cast<const u32x4a*>(s_x + w[k] + q);
#pragma unroll
        for (int k = 0; k < W; ++k) x.l[k] = *reinterpret_cast<const u32x4a*>(s_x + w[k] + q + cols);
        if constexpr (R > 0) {
#pragma unroll
            for (int j = 0; j < R; ++j) x.r[j] = *reinterpret_cast<const u32x4a*>(s_x + r[j] + m);
        } else x.step = *reinterpret_cast<const float*>(s_x + r[0] + m);
        return x;
    }
    // From memory: vector VEC of those of COLS columns at q and m
    template <int VEC, int COLS>
    __device__ __forceinline__ X load(const uint8_t PK_AS* q, const uint8_t PK_AS* m) const {
        X x;
#pragma unroll
        for (int k = 0; k < W; ++k) x.h[k] = at<u32x4, VEC * 2 * COLS>(q, w[k]);
#pragma unroll
        for (int k = 0; k < W; ++k) x.l[k] = at<u32x4, VEC * 2 * COLS + COLS>(q, w[k]);
        if constexpr (R > 0) {
#pragma unroll
            for (int j = 0; j < R; ++j) x.r[j] = at<u32x4, VEC * rec_bytes(COLS)>(m, r[j]);
        } else x.step = at<float, VEC * rec_bytes(COLS)>(m, r[0]);
        return x;
    }
};
