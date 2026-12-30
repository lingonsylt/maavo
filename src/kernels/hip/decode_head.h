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
// The best rows of a thread
template <int N>
struct Best {
    float v[N];
    int i[N];
    __device__ __forceinline__ Best() {
#pragma unroll
        for (int n = 0; n < N; ++n) { v[n] = -INFINITY; i[n] = kNoRow; }
    }
    __device__ __forceinline__ void see(int row, const float (&z)[N][1]) {
#pragma unroll
        for (int n = 0; n < N; ++n) take_better(v[n], i[n], z[n][0], row);
    }
    // Leaves the best row of the workgroup in PGlobalW::cand_v and cand_i, if its logit reaches floor[n]. Nobody reads s_x and s_sum any more
    __device__ __forceinline__ void leave(const PGlobalW* G, const float (&floor)[N], const Here& me) {
        lds_sync();
        float* const wv = reinterpret_cast<float*>(s_x);   // [N][8]
        int* const wi = reinterpret_cast<int*>(s_sum);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            wave_best(v[n], i[n]);
            if (me.lane == 0) { wv[n * 8 + me.wave] = v[n]; wi[n * 8 + me.wave] = i[n]; }
        }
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
    __device__ __forceinline__ void load(int, Aux&) const {}
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux&) const {
        if (logits) {
#pragma unroll
            for (int n = 0; n < N; ++n) logits[(size_t)n * stride + row] = v[n][0];
        }
        best.see(row, v);
    }
};
template <int NT, class T>
__device__ __forceinline__ void phase_head(const PGlobalW* G, float PK_AS* logits, const Here& me, Gate& gate) {
    Best<NT> best;
    const HeadJob<NT> job{(const uint8_t PK_AS*)G->output.w, G->output.rows, logits, G->n_vocab, best};
    dense_flow<T, kE, NT, 2, 2>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
    float none[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) none[n] = -INFINITY;
    best.leave(G, none, me);
}

// ---------------------------------------------------------------------------------------------
// The screened head. A sampler with top_k wants the best k of 248,320 logits, and the matrix is the largest thing a pass reads. So the first phase reads its sketch, a third of the size: it gives every
// row an estimate of the logit and a bound above it. The second phase computes logits: those of the rows with the best estimates, whose k-th best value the k best rows of the matrix reach at least,
// and then those of all rows whose bound reaches that value.
//
// The bound is a statistical one. The error of an estimate is a sum of 2048 rounding errors, each times an activation; its standard deviation would be err * |x| if they were independent. They nearly
// are: over the 20 best rows of 1536 positions it was 1.08 of that and never more than 4.4 (docs/reports/task_screened_head_report.md). The bound allows kReach. Should a row ever exceed it, the
// sampler misses one of its k candidates.
constexpr float kReach = 7.f;

constexpr int kNoCode = 0xFFFF;
#if DRAFT
constexpr int kListMax = 2048;
__device__ __forceinline__ uint16_t* row_list() { return reinterpret_cast<uint16_t*>(s_x + 2 * (kE + kE / 32 * 8)); }   // behind the activations of the only token
static_assert(2 * (kE + kE / 32 * 8) + kListMax * 2 <= kXBytes);
#else
constexpr int kListMax = sizeof s_tab / 2;
__device__ __forceinline__ uint16_t* row_list() { return reinterpret_cast<uint16_t*>(s_tab); }
#endif
// The blocks of the sketch are dealt round-robin to the workgroups, and so are the rows. In a workgroup a row goes by its code, 8 * (block / n_wg) + row in the block.
__device__ __forceinline__ int row_of(int code, const Here& me) { return ((code >> 3) * me.nwg + me.wg) * kSketchRows + (code & 7); }

// Estimates of eight rows per wave and step, for all tokens. Lane l multiplies the columns 64 l .. 64 l + 63.
template <int NT>
struct Screen {
    static constexpr int NS = NT == 3 ? 4 : NT, M = kSketchRows * NS;      // a step has M sums, [row][NS]; lane l ends up with sum l % M
    struct Raw { u32x4 code[kSketchRows]; u32x2 step, row; };
    const Here& me;
    const uint8_t PK_AS* const base;
    const int first, stride, last;       // blocks of this wave
    const unsigned at_code, at_step, at_row;
    Raw raw[2];
    u32x4 q[NT][4], m[NT];               // activations, first term, and their metadata
    float d[NT][2], reach;               // scales of the lane's two blocks of 32; allowance for the lane's token, per unit of err
    int s[NT][2];                        // -3 times the sums of the two blocks
    float bv = -INFINITY;                // best estimate of the lane's token, and the code of its row
    int bi = kNoCode;

    __device__ __forceinline__ Screen(const PGlobalW* G, const Here& h)
        : me(h), base(pin(G->sketch)), first(h.wave * h.nwg + h.wg), stride(8 * h.nwg), last(last_tile(first, stride, G->output.rows / kSketchRows)), at_code(byte_off(h.lane * 16)),
          at_step(byte_off(kSketchSteps + h.lane * 8)), at_row(byte_off(kSketchUnits + h.lane % M / NS * 8)) {}
    __device__ __forceinline__ int block(int i) const { return min(first + i * stride, last); }
    __device__ __forceinline__ bool more(int i) const { return first + i * stride <= last; }
    template <int SL, int... R>
    __device__ __forceinline__ void load(const uint8_t PK_AS* b, std::integer_sequence<int, R...>) { ((raw[SL].code[R] = at<u32x4, R * kSketchCodes>(b, at_code)), ...); }
    template <int SL>
    __device__ __forceinline__ void load(int i) {
        const uint8_t PK_AS* const b = base + (size_t)block(i) * kSketchBlock;
        load<SL>(b, std::make_integer_sequence<int, kSketchRows>{});
        raw[SL].step = at<u32x2>(b, at_step);
        raw[SL].row = at<u32x2>(b, at_row);
        issued();
    }
    // The activations, straight from memory: every wave of the grid needs all of them
    __device__ __forceinline__ void activations(const int8_t PK_AS* xq, const void PK_AS* xm) {
        const int8_t PK_AS* const q0 = pin(xq);
        const int8_t PK_AS* const m0 = pin((const int8_t PK_AS*)xm);
        const unsigned oq = byte_off(me.lane * 64), om = byte_off(me.lane * 16);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) q[n][i] = at<u32x4>(q0 + n * 2 * kE + i * 16, oq);
            m[n] = at<u32x4>(m0 + n * 2 * (kE / 32) * (int)sizeof(XMeta), om);
        }
        issued();
    }
    __device__ __forceinline__ void ready() {
        float e[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const auto sum = [](unsigned v) { return (int)(int16_t)(v & 0xFFFFu) + (int)(int16_t)(v >> 16); };
            d[n][0] = as_f((int)m[n].x);
            d[n][1] = as_f((int)m[n].z);
            s[n][0] = -3 * sum(m[n].y);
            s[n][1] = -3 * sum(m[n].w);
            const float a = (float)dot16s(q[n][0], q[n][0], dot16s(q[n][1], q[n][1], 0)), b = (float)dot16s(q[n][2], q[n][2], dot16s(q[n][3], q[n][3], 0));
            e[n] = __builtin_fmaf(a, d[n][0] * d[n][0], b * (d[n][1] * d[n][1]));
        }
        wave_sum(e);
        float mine = e[0];
#pragma unroll
        for (int n = 1; n < NT; ++n) mine = pick(me.lane % NS == n, e[n], mine);
        reach = kReach * sqrtf(mine);
    }
    template <int SL>
    __device__ __forceinline__ void compute(int i, float PK_AS* bound, int ys) {
        Raw& w = raw[SL];
        float v[M];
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
                    for (int n = 0; n < NT; ++n) a[n][j >> 1] = udot4(h2, comp4(q[n][j], k), a[n][j >> 1]);
                }
            }
            const float step = (float)(((r < 4 ? w.step.x : w.step.y) >> (8 * (r & 3))) & 255u);
#pragma unroll
            for (int n = 0; n < NS; ++n) v[r * NS + n] = n < NT ? __builtin_fmaf((float)a[n % NT][0], d[n % NT][0], (float)a[n % NT][1] * d[n % NT][1]) * step : 0.f;
#pragma unroll
            for (int n = 0; n < NT; ++n) need(v[r * NS + n]);
        }
        scatter_sum(v, me.lane);
        const float z = v[0] * as_f((int)w.row.x);
        const int r = me.lane % M / NS, n = me.lane % NS;
        if (me.lane < M && n < NT) bound[(size_t)n * ys + (unsigned)(block(i) * kSketchRows + r)] = __builtin_fmaf(reach, as_f((int)w.row.y), z);
        take_better(bv, bi, z, (me.wave + 8 * i) * kSketchRows + r);
    }
};
// Leaves the bound of every row in `bound`, and the codes of the rows with the best estimates in row_list(), [wave][token]
template <int NT>
__device__ __forceinline__ void phase_screen(const PGlobalW* G, float PK_AS* bound, const Here& me, Gate& gate) {
    Screen<NT> s(G, me);
    const int ys = G->n_vocab;
    s.template load<0>(0);
    gate.pass();
    s.activations(G->xq_a, G->xm_a);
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
    if (me.lane < NT) row_list()[me.wave * NT + me.lane] = (uint16_t)s.bi;
}

// Rows of a list of codes, two per wave and step
template <int NT, class T>
struct ListSrc {
    static constexpr int RPW = 2;
    static constexpr bool MASKED = false;
    static_assert(RowShape<T, kE>::RS == 1);
    struct Aux {};
    const PGlobalW* const G;
    const Here& me;
    const uint8_t PK_AS* const w;
    float PK_AS* const logits;
    const int ys, n;                 // length of a logits row; rows in the list,
    const bool all, leaders;         // or all n rows of the workgroup; the list names the rows with the best estimates
    Best<NT>& best;
    __device__ __forceinline__ int entry(int g, int i) const { return (g * 8 + me.wave) * RPW + i; }
    __device__ __forceinline__ int code(int e) const { return all ? e : (int)row_list()[e]; }
    __device__ __forceinline__ bool more(int g) const { return entry(g, 0) < n; }
    __device__ __forceinline__ unsigned mask(int) const { return ~0u; }
    __device__ __forceinline__ void bases(int g, const uint8_t PK_AS* (&b)[RPW]) const {
#pragma unroll
        for (int i = 0; i < RPW; ++i) b[i] = w + (size_t)min(row_of(uniform(code(min(entry(g, i), n - 1))), me), G->output.rows - 1) * RowShape<T, kE>::RB;
    }
    __device__ __forceinline__ void load_aux(int, Aux&) const {}
    __device__ __forceinline__ void store(int g, int i, int, const float (&v)[NT][1], const Aux&) const {
        const int e = entry(g, i);
        if (e >= n) return;
        const int c = code(e), row = row_of(c, me);
        const bool ok = c != kNoCode;                            // a wave whose estimates are all NaN names no row
        if (ok) {
#pragma unroll
            for (int k = 0; k < NT; ++k) logits[(size_t)k * ys + row] = v[k][0];
            best.see(row, v);
        }
        if (leaders) {
            const int k = e % NT;
            float z = v[0][0];
#pragma unroll
            for (int j = 1; j < NT; ++j) z = pick(k == j, v[j][0], z);
            G->lead[(k * me.nwg + me.wg) * 8 + e / NT] = ok ? z : -INFINITY;
        }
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
    unsigned* const s_n = reinterpret_cast<unsigned*>(s_sum) + 8;
    const int ys = G->n_vocab, blocks = (G->output.rows / kSketchRows - me.wg + me.nwg - 1) / me.nwg;   // of this workgroup
    Stage<kE, 2 * NT> x;
    x.load(me, G->xq_a, G->xm_a);
    x.store(me);
    const LdsX<T, kE, NT> act(me.lane);
    Best<NT> best;
    float floor[NT];
    int n = 8 * NT;
    bool all = false;
#pragma unroll 1
    for (int pass = 0;; ++pass) {
        asm("" : "+s"(pass));              // one copy of the code below for both passes
        const ListSrc<NT, T> src{G, me, pin((const uint8_t PK_AS*)G->output.w), logits, ys, n, all, pass == 0, best};
        if (src.more(0)) {
            Flow<T, kE, NT, ListSrc<NT, T>::RPW, 1, 2, ListSrc<NT, T>> f(src, act, me.lane);
            f.begin();
            f.run(nullptr);
        }
        if (pass) break;
        if (!gate.next()) return;
        // what the `top` best logits of every token reach at least
        if (me.wave < NT) {
            const float f = kth_largest(G->lead + me.wave * 8 * me.nwg, 8 * me.nwg, top, me.lane);
            if (me.lane == 0) s_floor[me.wave] = f;
        }
        if (me.t == 0) *s_n = 0;
        lds_sync();
#pragma unroll
        for (int k = 0; k < NT; ++k) floor[k] = as_f(uniform(as_i(s_floor[k])));
        // the rows of this workgroup whose bounds reach that. A thread takes half a block
        constexpr int K = 5;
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
                    if (s < (unsigned)kListMax) row_list()[s] = (uint16_t)(h * 4 + c);
                }
            }
        }
        lds_sync();
        n = uniform((int)*s_n);
        all = n > kListMax;                // the logits are so close to each other that the sketch does not tell them apart
        if (all) n = blocks * kSketchRows;
    }
    best.leave(G, floor, me);
}
