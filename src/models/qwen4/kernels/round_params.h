// Arguments of the launches of a round, the draft chain (decode_mtp.hip) and the window pass (decode_window.hip), and what they leave for the host. Plain C layout, shared by host and device.
#pragma once
#include <stdint.h>

#include "decode_params.h"
#include "kernels/hip/sampler_params.h"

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
    int mtp_routes[16 * 8];       // PTokenM::route_log
    unsigned mtp_bad_ptr;         // Ctl::bad_ptr of the draft kernel's control block before the last draft was published
    unsigned _p0[15];
    // verify
    int accepted, token, residual_empty, overflow;
    unsigned _p1[12];
    unsigned long long verify_tag;   // written last: sequence number
    unsigned long long _p2[7];
    maavo_pk::Ctl ctl;            // PGlobalW::ctl of the window pass
    int routes[maavo_pk::kWMax * maavo_pk::kLogLayers * 8];
};

// Sampled draft chain (PTokenM::ds). mail == nullptr: off, the drafts are the best rows.
struct DraftSample {
    maavo_smp::Prm prm;
    unsigned long long seed, index0;
    maavo_smp::State* qst;        // [draft] processed distribution of every draft row (input of the verify step); it refers to PTokenM::logits
    CandList* cand;               // [draft]
    RoundMail* mail;
    unsigned seq;
    unsigned gate;                // 1: sampling::DraftGate::more with the two thresholds below decides after every draw whether the next draft is computed
    double first, second;
};

// The verification at the end of a window pass whose tokens are a pending one and drafts (decode_verify.h): how many drafts are accepted, and the token behind them
struct RoundVerify {
    maavo_smp::Prm prm;
    int point, pt[3];             // point = 1: the drafts are the tokens pt[], not draws from a draft distribution (dtok, drow, qst and inv_map are not read)
    const int* dtok; const int* drow;
    const maavo_smp::State* qst;
    const int* inv_map;
    CandList* cand;               // [kWMax]
    unsigned long long seed, index0;
    unsigned seq, _p;
    RoundMail* mail;              // null: no verification
};

} // namespace maavo_rnd

namespace maavo_pk {

struct PTokenW {                     // argument of a window pass
    int pos0;                        // position of the first token (several sequences: PTokMs holds the positions, this is the largest one minus N - 1)
    int want_head, want_logits;      // run the output head (argmax of every token); store the logits too
    int prof;                        // stamp the phases
    int sched;                       // PInputs::sched describes this pass
    unsigned seq;                    // number of the launch: a different one for at least two launches in a row
    PImagePos img;
    PFold fold;
    int top;                         // > 0: the screened head. Only the `top` best logits of a token are asked for: PGlobalW::logits has them, and lower values in all rows that are not among them
    int drafts;                      // the last tokens of the pass, so many, are the first drafts of the chain before it (PMtp::d_row): the kernel knows their embeddings
    int ntable;                      // table changes of the expert cache (table_write.h), in pinned memory
    const unsigned long long PK_AS * table;
    const float PK_AS * behind;      // not null: the pass is only the output head of one token, behind these residual streams [kHD]
    const uint8_t PK_AS * matrix;    // where the head that computes all logits finds the output matrix; null: PGlobalW::output
    maavo_rnd::RoundVerify verify;
};

constexpr int kMaxCatch = 8;      // catch-up tokens per launch of the draft chain
constexpr int kMaxDraft = 4;      // drafts per launch

// Argument of a draft chain. A step runs the MTP block once: for a token and the hidden state of the position before it. The first ncatch steps take known tokens with the hidden states of the trunk
// (catch-up), the later ones the draft of the step before with the block's own hidden state.
struct PTokenM {
    int pos0;                     // position of the first token
    int ncatch, nd;               // catch-up tokens; drafts, the first one from the last catch-up token (0: only fill the caches)
    int prof;                     // stamp the phases
    int cut_catch;                // 1: a step whose hidden state nobody reads (every catch-up step in front of the first head) ends when its K, V and indexer rows are stored; it logs no experts
    int skip_out;                 // 1: d_tok and d_row are not written
    unsigned seq;                 // as PTokenW::seq
    int top;                      // as PTokenW::top. > 0: `logits` is not null
    const int PK_AS * chain_row;  // not null: the first token is row *chain_row of the draft vocabulary, and emb_cat is not read
    const float PK_AS * emb_cat;  // [kMaxCatch][kE] embeddings of the catch-up tokens
    const float PK_AS * hsrc[kMaxCatch];     // [kHD] each: their hidden states
    float PK_AS * logits;         // [nd][n_rows]; null: nobody wants them. A greedy chain has room for one row: every step overwrites it
    int PK_AS * route_log;        // [step][8] the experts of every step; null: off
    PImagePos img;
    int pad2;
    maavo_rnd::DraftSample ds;
};

} // namespace maavo_pk
