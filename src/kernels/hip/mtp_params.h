// Parameter structs of the MTP draft kernel (M5.2, decode_mtp.hip). Plain C layout, device pointers; shares PGlobalW (scratch, head, barrier control)
// with the window kernel: the MTP launch uses its OWN PGlobalW instance (own scratch, own control block), whose head_hc / output are the MTP block's
// head mixer and the reduced-vocabulary draft head.
#pragma once
#include "round_params.h"
#include "window_params.h"

namespace maavo_pk {

constexpr int kMaxCatch = 8;   // catch-up tokens per launch (MTP positions evaluated with the trunk's true hidden state)
constexpr int kMaxDraft = 4;   // draft tokens per launch

// Phase kinds that exist only in the MTP kernel (the others are PhaseKindW values).
enum PhaseKindM { M_EMB = 64, M_EH = 65 };
inline const char* phase_name_m(int k) {
    if (k == M_EMB) return "mtp: embedding norm + h norm + quantize";
    if (k == M_EH) return "mtp: eh_proj (4 streams)";
    return phase_name_w(k);
}

struct PMtp {
    PLayer layer;                          // block 40 (QSA + MoE, no PLE), own KV / indexer cache
    PLin eh_proj;                          // [4096 -> 2048], applied per stream
    const float PK_AS * enorm;             // [2048]
    const float PK_AS * hnorm;             // [8192]
    const float PK_AS * embv;              // [n_rows][2048] F32: embedding rows of the draft vocabulary (row i = token idmap[i]); null: chaining on the device is not available
    const int PK_AS * idmap;               // [n_rows] token id of every head row (ascending); null: identity (full vocabulary)
    int PK_AS * d_tok;                     // [kMaxDraft] draft token ids (output)
    int PK_AS * d_row;                     // [kMaxDraft] draft head rows (output)
    int8_t PK_AS * xq_m; void PK_AS * xm_m;   // [4][2][4096] int8, [4][2][128] XMeta: the quantized eh_proj inputs of the 4 streams
    int n_rows;
    int embq_type;                         // V7: 0: embv holds F32 rows; else embv is null and embq holds the rows in this ggml type (13 = Q5_K, 8 = Q8_0)
    const uint8_t PK_AS * embq;            // [n_rows][embq_row bytes]: the file's own rows (row i = token idmap[i]), dequantized by the kernel to the same F32 bits as on the host
    int embq_row, pad;
};

struct PTokenM {
    int pos0;            // MTP position of the first catch-up token
    int ncatch;          // 1..kMaxCatch catch-up tokens (positions pos0 .. pos0 + ncatch - 1), each with the trunk's true hidden state
    int nd;              // drafts to produce: 0 = only fill the cache (no head); the first comes from the last catch-up token, the others from chained steps
    int prof;
    int want_logits;     // M5.3: the head stores its logits (G->logits, row 0) for the GPU sampler
    int skip_draft_out;  // M5.3: the launch does not write d_tok / d_row (the GPU sampler writes the sampled draft)
    int cut_catch;       // task V2: 1: a step whose hidden state nobody reads (every catch-up step before the first head) stops after its K / V / indexer rows are stored (phase W_Q2);
                         // it writes no routing log row
    int pad_;
    const int * chain_row;   // M5.3: non-null: the embedding of catch-up token 0 is row *chain_row of the draft embedding table (the sampler's draw), emb_cat is not read
    const float * emb_cat;                 // device [kMaxCatch][2048]: embeddings of the catch-up tokens (host-dequantized)
    maavo_rnd::DraftSample ds;             // task V2: ds.mail non-null: every draft is drawn inside this launch (sampled chain) and published to the host; want_logits must be set
    const float * hsrc[kMaxCatch];         // device [8192] each: hidden state paired with catch-up token i (the trunk residual before the final mixer of the previous position)
};

} // namespace maavo_pk
