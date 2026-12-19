// Parameter structs of the GPU sampler (M5.3, sampler.hip), shared by the device code and src/engine/sampler.cpp. Plain C layout. The semantics are
// defined in src/core/sampling.h (CPU reference).
#pragma once
#include <stdint.h>

namespace maavo_smp {

constexpr int kMaxRows = 5;      // distributions per launch: up to 4 target rows (a verify window) or 1 draft / plain row
constexpr int kMaxWg = 64;       // workgroups per launch (partial-sum slots)
constexpr int kBins = 256;

struct Ent { int idx, count; };   // penalised logit index and its count in the history window

struct Prm {                      // one parameter set per launch (all rows of a launch share it), or per row with SmpArgs::per_row (mode 0, M10.4)
    float invT, min_p, top_p, rep;
    float pres, freq;
    int top_k, greedy;
    int tlast, has_pen;
};

// Processed distribution of one row. Written by the sampler (draft rows: kept for the verify launch).
struct State {
    const float* z;               // penalised logits the weights refer to
    int n, zarg;
    float zmax, invT;
    float min_p;
    unsigned kappa;
    int tlast, greedy;
    unsigned long long W;
};

struct RowDesc {
    float* z;                     // logits; penalised in place
    float* zcopy;                 // non-null: the penalised row is also written here and the state refers to the copy (draft rows)
    int n, n_ent;
    const Ent* ent;               // penalty entries (device memory)
    State* st;                    // non-null: the processed state is stored here
    int sample;                   // mode 0: draw a token from this row
    int pad;
    unsigned long long rng_index, rng_role;
    int* out_tok;                 // mode 0: token id (idmap applied)
    int* out_row;                 // mode 0: row index (before idmap); may be null
    const int* idmap;             // row -> token id (null: identity)
    Prm prm;                      // M10.4, mode 0 with SmpArgs::per_row: this row's parameters
    unsigned long long seed;      // M10.4, mode 0 with SmpArgs::per_row: this row's RNG seed
};

// Single pinned readback for all synchronous draws, including the barrier status.
struct Reply {
    unsigned abort;
    int values[kMaxRows];
};

struct Scr {                      // global scratch of the sampler; zero at allocation, the kernel resets its barrier counters itself
    unsigned bar_cnt; unsigned _p0[63];
    unsigned bar_exit; unsigned _p1[63];
    Reply reply; unsigned _p2[63 - kMaxRows];
    float pmax[kMaxRows][kMaxWg];
    int pidx[kMaxRows][kMaxWg];
    unsigned long long psum[kMaxRows][kMaxWg];
    unsigned long long rpart[kMaxWg];
    unsigned kap[kMaxRows];       // per row: the top-k / top-p cutoff key (every workgroup of a row computes the same value)
    unsigned cnt_hist[kMaxRows][4][kBins];
    unsigned long long mass_hist[kMaxRows][4][kBins];
    unsigned barriers;
    unsigned resid_empty;         // cumulative: rounds whose residual weights summed to 0
};

struct SmpArgs {
    int mode;                     // 0: draw from the rows flagged `sample`; 1: speculative verify
    int nrows;                    // rows in rows[]: mode 1: k + 1 target rows
    int per_row;                  // M10.4, mode 0 only: every row has its own parameters and seed (RowDesc::prm / seed); 0: prm and seed below for all rows
    Prm prm;
    RowDesc rows[kMaxRows];
    // mode 1
    int k;
    const int* dtok;              // [k] draft token ids
    const int* drow;              // [k] draft head rows
    const State* qst;             // [k] draft distributions
    const int* inv_map;           // token -> draft row or -1 (null: identity)
    unsigned long long seed, index0;
    int* out;                     // mode 1: [0] accepted drafts, [1] final token, [2] residual empty flag
    Scr* scr;
};

} // namespace maavo_smp
