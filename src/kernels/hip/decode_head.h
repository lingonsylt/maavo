// Output head: logits and the best row of every token.
#pragma once
#include "decode_flow.h"

// The better of two candidates: the higher logit, on ties the lower row
__device__ __forceinline__ void take_better(float& v, int& i, float v2, int i2) { if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; } }
__device__ __forceinline__ void wave_best(float& v, int& i) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) take_better(v, i, xs(v, m), xs(i, m));
}
template <int N>
struct HeadJob {
    struct Aux {};
    const uint8_t PK_AS* m;
    int nrow;
    float PK_AS* logits;     // [n][stride]; null: nobody wants them
    int stride;
    float (&bv)[N];          // of the thread
    int (&bi)[N];
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int, Aux&) const {}
    __device__ __forceinline__ void store(int row, const float (&v)[N][1], const Aux&) const {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (logits) logits[(size_t)n * stride + row] = v[n][0];
            take_better(bv[n], bi[n], v[n][0], row);
        }
    }
};
// Leaves the best row of this workgroup for every token in cand_v / cand_i
template <int NT, class T>
__device__ __forceinline__ void phase_head(const PGlobalW* G, float PK_AS* logits, const Here& me, Gate& gate) {
    float bv[NT];
    int bi[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) { bv[n] = -INFINITY; bi[n] = 0x7fffffff; }
    const HeadJob<NT> job{(const uint8_t PK_AS*)G->output.w, G->output.rows, logits, G->n_vocab, bv, bi};
    dense_flow<T, kE, NT, 2, 2>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
    lds_sync();                                                          // the activations are read
    float* const v = reinterpret_cast<float*>(s_x);                      // [NT][8]
    int* const i = reinterpret_cast<int*>(s_sum);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        wave_best(bv[n], bi[n]);
        if (me.lane == 0) { v[n * 8 + me.wave] = bv[n]; i[n * 8 + me.wave] = bi[n]; }
    }
    lds_sync();
    if (me.t < NT) {
        const int n = me.t;
        float b = v[n * 8];
        int r = i[n * 8];
#pragma unroll
        for (int k = 1; k < 8; ++k) take_better(b, r, v[n * 8 + k], i[n * 8 + k]);
        G->cand_v[n * me.nwg + me.wg] = b;
        G->cand_i[n * me.nwg + me.wg] = r;
    }
}
// The best row of the grid for token n, on all lanes of the calling wave, once the candidates are there
__device__ __forceinline__ int grid_best(const PGlobalW* G, int n, const Here& me) {
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int c = me.lane; c < me.nwg; c += 32) take_better(v, i, G->cand_v[n * me.nwg + c], G->cand_i[n * me.nwg + c]);
    wave_best(v, i);
    return i;
}
