// The phases of the shell build (decode_window.hip, VP26_SHELL): one function per phase class, called with the grid barrier behind the phase before still pending.
// wait() passes that barrier; what a phase does in front of it (its first weight loads) costs nothing while the slower workgroups finish.
#pragma once
#include "gemv_flow.h"

// GDN input projection: q, k, v and the gate (causal convolution on the first 8192 rows), then beta / alpha
template <int NT, class Wait>
__device__ __forceinline__ void phase_g1(const PGlobalW* G, const PLayer* Ly, int pos0, const Wait& wait) {
    const int wg = blockIdx.x, nwg = gridDim.x;
    int before = 0;
    by_type(Ly->qkvz.type, [&](auto p) {
        using T = decltype(p);
        const ConvJob<NT> job(Ly->qkvz, G->qkvz, 12288, G->u, Ly->conv1d, Ly->gdn_conv, pos0);
        before = dense_flow<T, 2048, NT, FLOW_G1_RPW, FLOW_G1_DEP>(job, G->xq_a, G->xm_a, wg, nwg, wait);
    });
    by_type(Ly->beta_alpha.type, [&](auto p) {
        const PlainJob<NT, 1> job{{plain_mat<NT>(Ly->beta_alpha, G->ba, 64)}};
        dense_more<decltype(p), 2048, NT, 1, 2>(job, next_tile(wg, nwg, before), nwg);
    });
}
