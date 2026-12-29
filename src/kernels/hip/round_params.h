// Parameter structs of the sampled speculative round (task V2): the sampled draft chain inside decode_mtp.hip and the kernels of round_ops.hip. Plain C layout, shared by host and device.
#pragma once
#include <stdint.h>

#include "sampler_params.h"
#include "window_params.h"

namespace maavo_rnd {

constexpr int kCandMax = 256;     // candidates per row; more (a very flat or heavily tied row) sets the overflow flag and the host runs the general sampler
constexpr int kMaxSmallK = 48;    // largest top_k of this path; the grid must also have at least top_k workgroups

// Elements of one logits row at or above a lower bound of its top_k-th largest value.
struct CandList {
    unsigned n;
    unsigned stop;                // draft lists, gate only: the chain ends with the draft drawn from this list
    unsigned _p[62];
    int idx[kCandMax];
    float z[kCandMax];
};

// One draft token as the host sees it. `tag` is written last, as one 64-bit store: (sequence number << 32) | token id. New per-draft fields go before it.
struct DraftMail {
    unsigned long long Wq;        // total weight of the draft distribution; its most probable token has weight 2^44, so that token's probability is 2^44 / Wq
    int row, overflow;            // draft head row; overflow: the candidate list did not fit, this and the later drafts are invalid
    int last, _q;                 // 1: the kernel computes no draft after this one
    unsigned long long tag;
    unsigned long long _p[4];
};
static_assert(sizeof(DraftMail) == 64, "DraftMail is one cache line");

// Host-coherent pinned memory written by the kernels and polled by the host.
struct RoundMail {
    DraftMail draft[4];
    int mtp_routes[16 * 8];       // [step][8] routing log of the draft chain
    unsigned mtp_bad_ptr;         // Ctl::bad_ptr of the draft kernel's control block before the last draft was published
    unsigned _p0[15];
    // verify
    int accepted, token, residual_empty, overflow;
    unsigned _p1[12];
    unsigned long long verify_tag;   // written last: sequence number
    unsigned long long _p2[7];
    maavo_pk::Ctl ctl;            // control block of the window launch
    int tokens[maavo_pk::kWMax];  // argmax per window position
    int _p3[60];
    int routes[maavo_pk::kWMax * maavo_pk::kLogLayers * 8];
};

// Sampled draft chain (PTokenM::ds). mail == nullptr: off.
struct DraftSample {
    maavo_smp::Prm prm;
    unsigned long long seed, index0;
    maavo_smp::State* qst;        // [draft] processed distribution of every draft row (input of the verify step)
    float* qbuf;                  // [draft][n_rows] logits the states refer to
    CandList* cand;               // [draft]
    RoundMail* mail;
    unsigned seq;
    unsigned gate;                // 1: sampling::DraftGate with the two thresholds below decides after every draw whether the next draft is computed
    double first, second;
};

struct WindowIn {                 // host inputs of a window pass, all in pinned memory
    const float* h_emb;           // [kWMax][HC * E]: the first E floats of every row are read
    const unsigned* h_eng;        // engram rows
    float* Hb;                    // device [kWMax][HC * E]
    unsigned* eng;
    int ntok, eng_words;          // eng_words: engram bytes of the pass / 4
    const unsigned* h_sched;      // PSched of the pass, copied to the window object's g_sched
    unsigned* sched;
    const unsigned long long* table;   // table changes of the expert cache (table_write.h)
    int sched_words, ntable;      // sched_words 0: the window runs without miss lanes
};

struct Bar;
struct RoundVerify {
    maavo_smp::Prm prm;
    int k, n_vocab;
    int point, pt[3];             // point = 1: the drafts are the tokens pt[0..k), not draws from a draft distribution (dtok, drow, qst and inv_map are not read)
    const float* z;               // [k + 1][n_vocab]
    const float* cand_v;          // [k + 1][grid]: maxima of disjoint parts of every row (written by the window's head)
    const int* dtok; const int* drow;
    const maavo_smp::State* qst;
    const int* inv_map;
    CandList* cand;               // [k + 1]
    unsigned long long seed, index0;
    const maavo_pk::Ctl* ctl;     // of the window launch
    const int* out_token;
    const int* route_log;
    int route_ints;
    unsigned seq;
    Bar* bar;
    RoundMail* mail;
};

struct Bar {                      // device memory, zero at allocation
    unsigned cnt; unsigned _p0[63];
    unsigned exit; unsigned _p1[63];
    unsigned abort; unsigned _p2[63];
    int res[4][4];                // [row]: accepted, token if the chain stops at this row, residual empty
};

} // namespace maavo_rnd
