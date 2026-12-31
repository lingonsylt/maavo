// Output head: the logits and the best row of every token; or, for a sampler that keeps only the best rows, the logits of those (the screened head).
#pragma once
#include "decode_flow.h"

// The better of two candidates: the higher logit, on ties the lower row
__device__ __forceinline__ void take_better(float& v, int& i, float v2, int i2) { if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; } }
// The best of the wave on all its lanes, or of the lanes that are a multiple of STEP apart
template <int STEP = 1>
__device__ __forceinline__ void wave_best(float& v, int& i) {
#pragma unroll
    for (int m = 16; m >= STEP; m >>= 1) take_better(v, i, xs(v, m), xs(i, m));
}
constexpr int kNoRow = 0x7fffffff;
// The best row that a thread has seen for its token, Grid<N, ..>::token(lane)
template <int N>
struct Best {
    float v = -INFINITY;
    int i = kNoRow;
    __device__ __forceinline__ void see(int row, float z) { take_better(v, i, z, row); }
    // Leaves the best row of the workgroup in PGlobalW::cand_v and cand_i, if its logit reaches floor[n]. Nobody reads s_x and s_sum any more
    __device__ __forceinline__ void leave(const PGlobalW* G, const float (&floor)[N], const Here& me) {
        lds_sync();
        float* const wv = reinterpret_cast<float*>(s_x);   // [N][8]
        int* const wi = reinterpret_cast<int*>(s_sum);
        wave_best<pow2(N)>(v, i);
        if (me.lane < N) { wv[me.lane * 8 + me.wave] = v; wi[me.lane * 8 + me.wave] = i; }
        lds_sync();
        if (me.t >= N) return;
        const int n = me.t;
        float b = wv[n * 8];
        int r = wi[n * 8];
#pragma unroll
        for (int k = 1; k < 8; ++k) take_better(b, r, wv[n * 8 + k], wi[n * 8 + k]);
        float f = floor[0];
#pragma unroll
        for (int k = 1; k < N; ++k) f = pick(n == k, floor[k], f);
        G->cand_v[n * me.nwg + me.wg] = b >= f ? b : f;
        G->cand_i[n * me.nwg + me.wg] = b >= f ? r : kNoRow;
    }
};
// The best row of the grid for token n, on all lanes of the calling wave, once cand_v and cand_i are there
__device__ __forceinline__ int grid_best(const PGlobalW* G, int n, const Here& me) {
    float v = -INFINITY;
    int i = kNoRow;
    for (int c = me.lane; c < me.nwg; c += 32) take_better(v, i, G->cand_v[n * me.nwg + c], G->cand_i[n * me.nwg + c]);
    wave_best(v, i);
    return i;
}

// ---------------------------------------------------------------------------------------------
// All logits
template <int N>
struct HeadJob {
    struct Aux {};
    const uint8_t PK_AS* m;
    int nrow;
    float PK_AS* logits;     // [n][stride]; null: nobody wants them
    int stride;
    Best<N>& best;           // of the thread
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int, int, int, Aux&) const {}
    __device__ __forceinline__ void store(int row0, int i, int n, float v, const Aux&) const {
        if (logits) logits[(size_t)n * stride + row0 + i] = v;
        best.see(row0 + i, v);
    }
};
template <int NT, class T>
__device__ __forceinline__ void phase_head(const PGlobalW* G, const uint8_t PK_AS* matrix, float PK_AS* logits, const Here& me, Gate& gate) {
    Best<NT> best;
    const HeadJob<NT> job{matrix, G->output.rows, logits, G->n_vocab, best};
    dense_flow<T, kE, NT, 2, 2>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
    float none[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) none[n] = -INFINITY;
    best.leave(G, none, me);
}

// ---------------------------------------------------------------------------------------------
// The screened head. A sampler with top_k wants the best k of 248,320 logits, and the matrix is the largest thing a pass reads. So the first phase reads its sketch, a third of the size: it gives every
// row an estimate of the logit and a bound above it. The second phase computes logits: those of rows with good estimates, whose k-th best value the k best rows of the matrix reach at least, and then
// those of all rows whose bound reaches that value.
//
// In a window pass these rows get a second look first, with a third bit per weight. It halves the errors, and more than nine out of ten rows are gone. Few enough are left to fetch them over PCIe, so
// with an expert cache the matrix stays in host memory (PGlobalW::far): its place in VRAM is worth six more experts per layer. The rows of the draft head, those of the most frequent tokens, are in VRAM
// anyway (PGlobalW::held).
//
// The bounds are statistical ones. The error of an estimate is a sum of 2048 rounding errors, each times an activation; its standard deviation would be err * |x| if they were independent. They nearly
// are: over the 20 best rows of 1536 positions it was 1.08 of that and never more than 4.4 (docs/reports/task_screened_head_report.md), for the second look over 10.7 million rows 0.98 and 4.9
// (docs/reports/task_host_head_report.md). The bounds allow kReach. Should a row ever exceed it, the sampler misses one of its k candidates.
constexpr float kReach = 7.f;

// The blocks of the sketch are dealt round-robin to the workgroups, and so are the rows. In a workgroup a row goes by its code, 8 * (block / n_wg) + row in the block.
__device__ __forceinline__ int row_of(int code, const Here& me) { return ((code >> 3) * me.nwg + me.wg) * kSketchRows + (code & 7); }

// The rows that a workgroup computes: the code, and in the upper half the place among the rows in VRAM if the matrix itself is not there
constexpr int kNoCode = 0xFFFF, kNotHeld = 0xFFFF;
#if DRAFT
constexpr int kListMax = 2048;
__device__ __forceinline__ unsigned* row_list() { return reinterpret_cast<unsigned*>(s_x + act_bytes(kE)); }   // behind the activations of the only token
static_assert(act_bytes(kE) + kListMax * 4 <= kXBytes);
#else
constexpr int kLookMax = 2048, kListMax = (sizeof s_tab - kLookMax * 2) / 4;
__device__ __forceinline__ uint16_t* look_list() { return reinterpret_cast<uint16_t*>(s_tab); }                // codes of the rows for the second look
__device__ __forceinline__ unsigned* row_list() { return reinterpret_cast<unsigned*>(s_tab + kLookMax * 2); }
#endif
__device__ __forceinline__ unsigned list_entry(int code, int held) { return (unsigned)code | min((unsigned)held, (unsigned)kNotHeld) << 16; }
// Of the row with the best estimate of a wave: the estimate, [wave][token]
__device__ __forceinline__ float* wave_estimate() { return s_sum + 16; }

// The upper plane of the activations, which the estimates are made with: the 64 columns of the lane
template <int NT>
struct Plane {
    static constexpr int NS = pow2(NT);
    u32x4 q[NT][4], m[NT];               // and the records of the lane
    float d[NT][2];                      // steps of the plane in the lane's two blocks of 32 columns,
    int sum[NT][2];                      // and the sums of the blocks
    // Straight from memory: every wave of the grid needs all of them
    __device__ __forceinline__ void load(const PGlobalW* G, const Here& me) {
        const int8_t PK_AS* const q0 = pin(G->xq_a);
        const int8_t PK_AS* const m0 = pin((const int8_t PK_AS*)G->xm_a);
        const unsigned oq = byte_off(me.lane * 64), om = byte_off(me.lane * rec_bytes(64));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) q[n][i] = at<u32x4>(q0 + n * 2 * kE + i * 16, oq);
            m[n] = at<u32x4>(m0 + n * rec_bytes(kE), om);
        }
        issued();
    }
    // Returns the allowance of a bound for token lane % NS, per unit of err
    __device__ __forceinline__ float ready(const Here& me) {
        float e[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            constexpr unsigned ONE = 0x01010101u;
            const u32x4 one = {ONE, ONE, ONE, ONE};
            d[n][0] = 256.f * as_f((int)m[n].x);
            d[n][1] = 256.f * as_f((int)m[n].z);
            sum[n][0] = dot16s(q[n][0], one, dot16s(q[n][1], one, 0));
            sum[n][1] = dot16s(q[n][2], one, dot16s(q[n][3], one, 0));
            const float a = (float)dot16s(q[n][0], q[n][0], dot16s(q[n][1], q[n][1], 0)), b = (float)dot16s(q[n][2], q[n][2], dot16s(q[n][3], q[n][3], 0));
            e[n] = __builtin_fmaf(a, d[n][0] * d[n][0], b * (d[n][1] * d[n][1]));
        }
        wave_sum(e);
        float mine = e[0];
#pragma unroll
        for (int n = 1; n < NT; ++n) mine = pick(me.lane % NS == n, e[n], mine);
        return kReach * sqrtf(mine);
    }
};

// Estimates of eight rows per wave and step, for all tokens. Lane l multiplies the columns 64 l .. 64 l + 63.
template <int NT>
struct Screen {
    static constexpr int NS = Plane<NT>::NS, M = kSketchRows * NS;         // a step has M sums, [row][NS]; lane l ends up with sum l % M
    static constexpr int PER = M > 32 ? M / 32 : 1, APART = 32 / NS;       // and with the sums l + 32 .. : those of its token APART rows further on
    struct Raw { u32x4 code[kSketchRows]; u32x2 step, row[PER]; };
    const Here& me;
    const uint8_t PK_AS* const base;
    const int first, stride, last;       // blocks of this wave
    const unsigned at_code, at_step, at_row;
    Raw raw[2];
    Plane<NT> x;
    float reach;                         // Plane::ready
    int s[NT][2];                        // -3 times the sums of the two blocks
    float bv = -INFINITY;                // best estimate of the lane's token, and the code of its row
    int bi = kNoCode;

    __device__ __forceinline__ Screen(const PGlobalW* G, const Here& h)
        : me(h), base(pin(G->sketch)), first(h.wave * h.nwg + h.wg), stride(8 * h.nwg), last(last_tile(first, stride, G->output.rows / kSketchRows)), at_code(byte_off(h.lane * 16)),
          at_step(byte_off(kSketchSteps + h.lane * 8)), at_row(byte_off(kSketchUnits + h.lane % M / NS * 8)) {}
    __device__ __forceinline__ int block(int i) const { return min(first + i * stride, last); }
    __device__ __forceinline__ bool more(int i) const { return first + i * stride <= last; }
    template <int SL, int... R, int... P>
    __device__ __forceinline__ void load(const uint8_t PK_AS* b, std::integer_sequence<int, R...>, std::integer_sequence<int, P...>) {
        ((raw[SL].code[R] = at<u32x4, R * kSketchCodes>(b, at_code)), ...);
        raw[SL].step = at<u32x2>(b, at_step);
        ((raw[SL].row[P] = at<u32x2, P * APART * 8>(b, at_row)), ...);
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void load(int i) {
        load<SL>(base + (size_t)block(i) * kSketchBlock, std::make_integer_sequence<int, kSketchRows>{}, std::make_integer_sequence<int, PER>{});
    }
    __device__ __forceinline__ void ready() {
        reach = x.ready(me);
#pragma unroll
        for (int n = 0; n < NT; ++n) { s[n][0] = -3 * x.sum[n][0]; s[n][1] = -3 * x.sum[n][1]; }
    }
    template <int SL>
    __device__ __forceinline__ void compute(int i, float PK_AS* bound, int ys) {
        Raw& w = raw[SL];
        Floats<M> v;
#pragma unroll
        for (int r = 0; r < kSketchRows; ++r) {
            need(w.code[r]);
            int a[NT][2];
#pragma unroll
            for (int n = 0; n < NT; ++n) { a[n][0] = s[n][0]; a[n][1] = s[n][1]; }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {                  // word j is the 16 columns from 16 j on
                    const unsigned c = comp4(w.code[r], j), h2 = (k == 0 ? c << 1 : c >> (2 * k - 1)) & 0x06060606u;
#pragma unroll
                    for (int n = 0; n < NT; ++n) a[n][j >> 1] = udot4(h2, comp4(x.q[n][j], k), a[n][j >> 1]);
                }
            }
            const float step = (float)(((r < 4 ? w.step.x : w.step.y) >> (8 * (r & 3))) & 255u);
#pragma unroll
            for (int n = 0; n < NS; ++n) v.v[r * NS + n] = n < NT ? __builtin_fmaf((float)a[n % NT][0], x.d[n % NT][0], (float)a[n % NT][1] * x.d[n % NT][1]) * step : 0.f;
#pragma unroll
            for (int n = 0; n < NT; ++n) need(v.v[r * NS + n]);
        }
        const auto sums = lane_sums<5, 1, Grid<NT, kSketchRows>::have()>(v);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const float z = sums.v[p] * as_f((int)w.row[p].x);
            const int r = me.lane % M / NS + p * APART, n = me.lane % NS;
            if (me.lane < M && n < NT) bound[(size_t)n * ys + (unsigned)(block(i) * kSketchRows + r)] = __builtin_fmaf(reach, as_f((int)w.row[p].y), z);
            take_better(bv, bi, z, (me.wave + 8 * i) * kSketchRows + r);
        }
    }
};
// Leaves the bound of every row in `bound`, and the row with the best estimate of every wave in row_list(), [wave][token]
template <int NT>
__device__ __forceinline__ void phase_screen(const PGlobalW* G, float PK_AS* bound, const Here& me, Gate& gate) {
    Screen<NT> s(G, me);
    const int ys = G->n_vocab;
    s.template load<0>(0);
    gate.pass();
    s.x.load(G, me);
    s.template load<1>(1);
    s.ready();
    int i = 0;
    do {
        s.template compute<0>(i, bound, ys);
        s.template load<0>(i + 2);
        if (s.more(i + 1)) s.template compute<1>(i + 1, bound, ys);
        s.template load<1>(i + 3);
    } while (s.more(i += 2));
    wave_best<Screen<NT>::NS>(s.bv, s.bi);
    if (me.lane < NT) {
        const int e = me.wave * NT + me.lane;
        int held = -1;
        if constexpr (!DRAFT) {
            if (G->held_at && s.bi != kNoCode) held = G->held_at[row_of(s.bi, me)];
            wave_estimate()[e] = s.bv;
        }
        row_list()[e] = list_entry(s.bi, held);
    }
}

#if !DRAFT
// The second look: better estimates of the rows on look_list(), a few per wave and step. The rows whose bounds still reach the floor of a token go to row_list(). The others get their new bounds, so that
// no logit but those of computed rows is above the floors.
template <int NT>
struct Look {
    static constexpr int NS = Plane<NT>::NS, R = min_cx(8, 32 / NS), M = R * NS;   // rows of a step; sums as in Screen
    struct Raw {
        u32x2 bits[R], step[R], sketch, fine;
        float bound;
        int held;
        int place[R];                    // of the rows in their blocks
    };
    const Here& me;
    const PGlobalW* const G;
    const Plane<NT>& x;
    float PK_AS* const logits;
    unsigned* const s_kept;
    const int n;                         // rows on the list,
    const bool all;                      // or all rows of the workgroup
    const int r, tok;                    // row of a step and token that the lane finishes
    const bool mine;
    const float reach;
    float floor;

    __device__ __forceinline__ Look(const PGlobalW* g, const Here& h, Plane<NT>& p, float PK_AS* z, const float (&floors)[NT], unsigned* kept, int rows, bool every)
        : me(h), G(g), x(p), logits(z), s_kept(kept), n(rows), all(every), r(h.lane % M / NS), tok(min(h.lane % NS, NT - 1)), mine(h.lane < M && h.lane % NS < NT), reach(p.ready(h)), floor(floors[0]) {
#pragma unroll
        for (int k = 1; k < NT; ++k) floor = pick(tok == k, floors[k], floor);
    }
    __device__ __forceinline__ int entry(int i, int row) const { return (i * 8 + me.wave) * R + row; }
    __device__ __forceinline__ int code(int e) const { return all ? min(e, n - 1) : (int)look_list()[min(e, n - 1)]; }
    __device__ __forceinline__ unsigned block(int c) const { return (unsigned)((c >> 3) * me.nwg + me.wg); }
    __device__ __forceinline__ bool more(int i) const { return entry(i, 0) < n; }
    __device__ __forceinline__ void load(Raw& w, int i) const {
        const unsigned o = byte_off(me.lane * 8);
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int c = uniform(code(entry(i, k)));
            w.place[k] = c & 7;
            w.bits[k] = at<u32x2>(G->fine + (size_t)block(c) * kFineBlock + (c & 7) * kFineBits, o);
            w.step[k] = at<u32x2>(G->sketch + (size_t)block(c) * kSketchBlock + kSketchSteps, o);
        }
        const int c = code(entry(i, r));
        const unsigned row = block(c) * kSketchRows + (c & 7);
        w.sketch = *(const u32x2 PK_AS*)(G->sketch + (size_t)block(c) * kSketchBlock + kSketchUnits + (c & 7) * 8);
        w.fine = *(const u32x2 PK_AS*)(G->fine + (size_t)block(c) * kFineBlock + kFineUnits + (c & 7) * 8);
        w.bound = logits[(size_t)tok * G->n_vocab + row];
        w.held = (G->held_at ? G->held_at : (const int PK_AS*)logits)[row];
        issued();
    }
    __device__ __forceinline__ void compute(const Raw& w, int i) const {
        Floats<M> v;
#pragma unroll
        for (int k = 0; k < R; ++k) {
            int a[NT][2] = {};
#pragma unroll
            for (int b = 0; b < 16; ++b) {                     // the 16 groups of four columns
                const unsigned c = ((b < 8 ? w.bits[k].x : w.bits[k].y) >> (b & 7)) & 0x01010101u;
#pragma unroll
                for (int t = 0; t < NT; ++t) a[t][b >> 3] = udot4(c, comp4(x.q[t][b >> 2], b & 3), a[t][b >> 3]);
            }
            const float step = (float)(((w.place[k] < 4 ? w.step[k].x : w.step[k].y) >> (8 * (w.place[k] & 3))) & 255u);
#pragma unroll
            for (int t = 0; t < NS; ++t)
                v.v[k * NS + t] = t < NT ? __builtin_fmaf((float)(2 * a[t % NT][0] - x.sum[t % NT][0]), x.d[t % NT][0], (float)(2 * a[t % NT][1] - x.sum[t % NT][1]) * x.d[t % NT][1]) * step : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) need(v.v[k * NS + t]);
        }
        const float bits = lane_sums<5, 1, Grid<NT, R>::have()>(v).v[0];
        // (4h + 2b - 7) = 2 (2h - 3) + (2b - 1), and the bound of the sketch gives its estimate back
        const float old = (w.bound - reach * as_f((int)w.sketch.y)) / as_f((int)w.sketch.x), z = __builtin_fmaf(2.f, old, bits) * as_f((int)w.fine.x);
        const float bound = fminf(__builtin_fmaf(reach, as_f((int)w.fine.y), z), w.bound);                          // a row of zeros has no unit: its bound stays
        const int e = entry(i, r);
        const bool valid = mine && e < n;
        const unsigned hits = (unsigned)__ballot(valid && bound >= floor);
        if (!valid) return;
        const int c = code(e);
        if (!((hits >> (r * NS)) & ((1u << NS) - 1))) logits[(size_t)tok * G->n_vocab + row_of(c, me)] = bound;
        else if (tok == 0) {
            const unsigned s = __hip_atomic_fetch_add(s_kept, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            if (s < (unsigned)kListMax) row_list()[s] = list_entry(c, G->held_at ? w.held : -1);
        }
    }
    // Mostly there is one step. So the code is there once, and a step's data move over while those of the next one are on the way
    __device__ __forceinline__ void run() const {
        Raw next;
        load(next, 0);
        int i = 0;
#pragma clang loop unroll(disable)
        do {
            const Raw w = next;
            load(next, i + 1);
            compute(w, i);
        } while (more(++i));
    }
};
#endif

// Rows of a list, two per wave and step
template <int NT, class T>
struct ListSrc {
    static constexpr int RPW = 2, RB = RowShape<T, kE>::RB;
    static constexpr bool MASKED = false;
    static_assert(RowShape<T, kE>::RS == 1);
    struct Aux {};
    const PGlobalW* const G;
    const Here& me;
    const uint8_t PK_AS *const w, *const held;       // the matrix; its rows in VRAM if it is not there
    float PK_AS* const logits;
    const int ys, n;                 // length of a logits row; rows in the list,
    const bool all, leaders;         // or all n rows of the workgroup; the list names the rows with the best estimates
    Best<NT>& best;
    __device__ __forceinline__ int entry(int g, int i) const { return (g * 8 + me.wave) * RPW + i; }
    __device__ __forceinline__ unsigned row(int e) const { return all ? list_entry(e, -1) : row_list()[e]; }
    __device__ __forceinline__ bool more(int g) const { return entry(g, 0) < n; }
    __device__ __forceinline__ unsigned mask(int) const { return ~0u; }
    __device__ __forceinline__ void bases(int g, const uint8_t PK_AS* (&b)[RPW]) const {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const unsigned x = (unsigned)uniform((int)row(min(entry(g, i), n - 1))), place = x >> 16;
            b[i] = place == kNotHeld ? w + (size_t)min(row_of(x & 0xFFFF, me), G->output.rows - 1) * RB : held + (size_t)place * RB;
        }
    }
    __device__ __forceinline__ void load_aux(int, int, int, Aux&) const {}
    __device__ __forceinline__ void store(int g, int i, int k, const float (&v)[1], const Aux&) const {
        const int e = entry(g, i);
        if (e >= n) return;
        const int c = row(e) & 0xFFFF, at = row_of(c, me);
        const bool ok = c != kNoCode;                            // no row: one that is left out, or a wave whose estimates are all NaN
        if (ok && (DRAFT || !leaders)) {                         // the second look needs the bounds of the leaders
            logits[(size_t)k * ys + at] = v[0];
            best.see(at, v[0]);
        }
        if (leaders && k == e % NT) G->lead[(k * me.nwg + me.wg) * 8 + e / NT] = ok ? v[0] : -INFINITY;
    }
};
// A value that at least k of the values p[0 .. n) reach, at most 1/256 below the k-th largest; by the calling wave, on all its lanes. Looks at no more than 512 of them.
__device__ __forceinline__ float kth_largest(const float PK_AS* p, int n, int k, int lane) {
    constexpr int R = 16;
    float v[R], top[1] = {-INFINITY};
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = p[min(32 * r + lane, n - 1)];
#pragma unroll
    for (int r = 0; r < R; ++r) { v[r] = pick(32 * r + lane < n, v[r], -INFINITY); top[0] = fmaxf(top[0], v[r]); }
    wave_max(top);
    const auto reached = [&](float x) {
        int c = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) c += __popcll(__ballot(v[r] >= x));
        return c >= k;
    };
    float hi = top[0], lo = hi - 64.f;
    if (reached(hi)) return hi;
    if (!reached(lo)) return -INFINITY;
#pragma unroll 1
    for (int i = 0; i < 14; ++i) {
        const float mid = 0.5f * (lo + hi);
        if (reached(mid)) lo = mid;
        else hi = mid;
    }
    return lo;
}
// The logits of the `top` best rows of every token, exact and in their places. A row that is not among them keeps a value below theirs.
template <int NT, class T>
__device__ __forceinline__ void phase_exact(const PGlobalW* G, float PK_AS* logits, int top, const Here& me, Gate& gate) {
    if (gate.prof) gate.pass();            // Otherwise nobody waits at the barrier in front of this phase: up to next() a workgroup reads only what it has written itself
    float* const s_floor = s_sum;          // [NT]
    unsigned* const s_n = reinterpret_cast<unsigned*>(s_sum) + 8;   // rows whose bounds reach the floors; those that the second look leaves
    const int ys = G->n_vocab, blocks = (G->output.rows / kSketchRows - me.wg + me.nwg - 1) / me.nwg;   // of this workgroup
    Stage<kE, NT> x;
    x.load(me, G->xq_a, G->xm_a);
#if !DRAFT
    // Of the leaders in host memory, only the best one of the workgroup is worth the way: with the ones in VRAM they give a floor that is nearly as high
    if (G->far && top < me.nwg && me.t < 8 * NT) {
        const float* const z = wave_estimate();
        const unsigned v = row_list()[me.t];
        bool leave = (v & 0xFFFF) == kNoCode;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float o = z[w * NT + me.t % NT];
            leave |= o > z[me.t] || (o == z[me.t] && w < me.t / NT);
        }
        if (leave && (v >> 16) == kNotHeld) row_list()[me.t] = list_entry(kNoCode, 0);
    }
#endif
    x.store(me);
    const LdsX<T, kE, NT> act(me.lane);
    Best<NT> best;
    float floor[NT];
    int n = 8 * NT;
    bool all = false;
#pragma unroll 1
    for (int pass = 0;; ++pass) {
        asm("" : "+s"(pass));              // one copy of the code below for both passes
        const ListSrc<NT, T> src{G, me, pin((const uint8_t PK_AS*)G->output.w), G->held, logits, ys, n, all, pass == 0, best};
        if (src.more(0)) {
            Flow<T, kE, NT, ListSrc<NT, T>::RPW, 1, 2, ListSrc<NT, T>> f(src, act, me.lane);
            f.begin();
            f.run(nullptr);
        }
        if (pass) break;
#if !DRAFT
        Plane<NT> plane;
        plane.load(G, me);                 // for the second look: they can come while the workgroups wait for each other
#endif
        if (!gate.next()) return;
        // what the `top` best logits of every token reach at least
        if (me.wave < NT) {
            const float f = kth_largest(G->lead + me.wave * 8 * me.nwg, 8 * me.nwg, top, me.lane);
            if (me.lane == 0) s_floor[me.wave] = f;
        }
        if (me.t < 2) s_n[me.t] = 0;
        lds_sync();
#pragma unroll
        for (int k = 0; k < NT; ++k) floor[k] = as_f(uniform(as_i(s_floor[k])));
        // the rows of this workgroup whose bounds reach that. A thread takes half a block
        constexpr int K = NT > 4 ? 4 : 5;
#pragma unroll 1
        for (int at0 = 0; at0 < 2 * blocks; at0 += 256 * K) {
            u32x4 z[K][NT];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const int h = min(at0 + 256 * j + me.t, 2 * blocks - 1);
#pragma unroll
                for (int k = 0; k < NT; ++k) z[j][k] = *(const u32x4a PK_AS*)(logits + (size_t)k * ys + (unsigned)((h >> 1) * me.nwg + me.wg) * kSketchRows + (h & 1) * 4);
            }
            issued();
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const int h = at0 + 256 * j + me.t;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bool hit = false;
#pragma unroll
                    for (int k = 0; k < NT; ++k) hit |= as_f((int)comp4(z[j][k], c)) >= floor[k];
                    if (!hit || h >= 2 * blocks) continue;
                    const unsigned s = __hip_atomic_fetch_add(s_n, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#if DRAFT
                    if (s < (unsigned)kListMax) row_list()[s] = list_entry(h * 4 + c, -1);
#else
                    if (s < (unsigned)kLookMax) look_list()[s] = (uint16_t)(h * 4 + c);
#endif
                }
            }
        }
        lds_sync();
        n = uniform((int)s_n[0]);
#if !DRAFT
        {
            const bool every = n > kLookMax;       // the model has hardly an idea what comes next
            Look<NT> look(G, me, plane, logits, floor, s_n + 1, every ? blocks * kSketchRows : n, every);
            if (look.more(0)) look.run();
            lds_sync();
            n = uniform((int)s_n[1]);
        }
#endif
        all = n > kListMax;                // the logits are so close to each other that no sketch tells them apart
        if (all) n = blocks * kSketchRows;
    }
    best.leave(G, floor, me);
}
