// Where the state of a token lies: its position, the snapshots of the recurrent state, the rows of K, V and the indexer.
//
// MULTI 0: the tokens of the pass are consecutive positions of one sequence. 1: they belong to up to kWMax sequences (PTokMs); the tokens of a sequence are neighbours in the pass.
#pragma once
#include "decode_base.h"
#include "round_params.h"

#ifndef MULTI
#define MULTI 0
#endif

#if DRAFT
typedef PTokenM Token;
#else
typedef PTokenW Token;
#endif
__shared__ Token s_tok;          // argument of the launch
#if MULTI
__shared__ PTokMs s_ms;
#undef KVG                       // the guard knows the limit of one sequence only: the host checks the positions of a mixed pass
#define KVG(kind, v) ((void)0)
#endif

// The sequence of a token
struct Seq {
    const PState* st;            // its state of the block
    float PK_AS* hist;           // its PLE history
    int pos, ring;               // position of the token; snapshots in a ring
    int first;                   // first token of the sequence in the pass
    // The snapshot after the token or, with back = 1, the one in front of it
    __device__ __forceinline__ int slot(int back) const { return (pos + ring - back) % ring; }
};
__device__ __forceinline__ int token_pos(int pos0, int n) {
#if MULTI
    return uniform(s_ms.pos[n]);
#else
    return pos0 + n;
#endif
}
__device__ __forceinline__ Seq seq_of(const PGlobalW* G, const PLayer* Ly, int pos0, int n) {
#if MULTI
    const int sid = uniform(s_ms.sid[n]);
    const PSessDesc* d = CONST_MEM(PSessDesc, pin(s_ms.sess) + sid);
    int first = n;
    while (first > 0 && uniform(s_ms.sid[first - 1]) == sid) --first;
    return {CONST_MEM(PState, d->L + Ly->blk), d->ple_hist, token_pos(pos0, n), d->R, first};
#else
    return {&Ly->st, G->ple_hist, pos0 + n, kRing, 0};
#endif
}

// The sequences of a pass of NT tokens: first token and number of tokens of the r-th, base of its recurrent state
struct Run {
    int first, count, base;
    bool write;
};
__device__ __forceinline__ int runs() {
#if MULTI
    return uniform(s_ms.nrun);
#else
    return 1;
#endif
}
template <int NT>
__device__ __forceinline__ Run run_of(int r) {
#if MULTI
    return {uniform(s_ms.run_b[r]), uniform(s_ms.run_w[r]), uniform(s_ms.fold[r].base), uniform(s_ms.fold[r].write) != 0};
#elif DRAFT
    return {0, NT, 0, false};
#else
    return {0, NT, uniform(s_tok.fold.base), uniform(s_tok.fold.write) != 0};
#endif
}

// Rows of position p in K and V and among the raw indexer keys, of pooled block b among the pooled keys
__device__ __forceinline__ int paged(const PKv& v, unsigned i, unsigned page, int rows) { return MULTI && v.pt ? v.pt[i / page] * rows + (int)(i % page) : (int)i; }
__device__ __forceinline__ int kv_row(const PKv& v, int p) { return paged(v, (unsigned)p, kMsPage, v.mK); }
__device__ __forceinline__ int idx_row(const PKv& v, int p) { return paged(v, (unsigned)p, kMsPage, v.mI); }
__device__ __forceinline__ int block_row(const PKv& v, int b) { return paged(v, (unsigned)b, kMsPage / 4, v.mP); }

// Rotary position of position p, for thread t: an image position has three
__device__ __forceinline__ int rope_pos(int p, int t) { return p == uniform(s_tok.img.rank) ? s_tok.img.pos[t % 3] : p - uniform(s_tok.img.shift); }
