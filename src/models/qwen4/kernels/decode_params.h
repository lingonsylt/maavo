// What the engine and the decode kernels share: window passes of the trunk (decode_window.hip) and the draft chain of the MTP block (decode_mtp.hip).
// Plain C layout. Pointers are device pointers.
#pragma once
#include <stdint.h>

// In device code the pointers carry the global address space: a flat access counts as LDS traffic too, and both would wait for each other.
#if defined(__HIP_DEVICE_COMPILE__)
#define PK_AS __attribute__((address_space(1)))
#else
#define PK_AS
#endif

namespace maavo_pk {

// Model dimensions the kernels are compiled for (the engine checks them)
constexpr int kE = 2048, kHC = 4, kHD = kHC * kE, kFF = 512;   // embedding, residual streams, elements of all streams, hidden size of an expert
constexpr int kNV = 32, kGH = 128, kCD = 8192;                 // GDN: heads, channels of a head, channels of the causal convolution
constexpr int kMix = 4096;                                     // channels of a token mixer's output in front of its projection

constexpr int kWMax = 5;             // tokens per pass: a pending one and
constexpr int kMaxDraft = kWMax - 1; // drafts
constexpr int kRing = kWMax + 1;     // snapshots of the short recurrent states: the one after position p lies in slot p mod kRing
constexpr int kCSlot = kCD * 3, kHistSlot = 9 * kHD;   // floats of a snapshot: convolution of a GDN block, PLE history
// The long one, a matrix S [channel][key] per head of a GDN block. Every token takes S to decay * S + delta k^T. Writing it back after every token would cost more than all the rest of the block, so
// memory holds S as it was in front of an earlier position, the base, and the factors decay, delta and k of the tokens since. A pass takes the same steps again, in the same order: S has the same
// bits as if it had never left the registers. When the ring of factors is nearly full, a pass writes S back and becomes the base.
constexpr int kSSlot = kNV * kGH * kGH;       // floats of S
constexpr int kReplay = 12, kFactors = kReplay + kWMax;      // most tokens between the base and a pass; tokens in the ring: the factors of position p lie in slot p mod kFactors
constexpr int kKeyHeads = 16;        // heads j and j + 16 have the same key
constexpr int kFDelta = kKeyHeads * kGH, kFDecay = kFDelta + kNV * kGH, kFSlot = kFDecay + 64;   // floats of a slot: keys [kKeyHeads][spread_at(key)], deltas [kNV][kGH], decays [kNV]
constexpr int spread_at(int i) { return (i & 15) * 8 + (i >> 4); }   // a lane of the wave reads its share of a key in one piece (decode_gdn.h)
constexpr int kMaxU = 8 * kWMax;     // different experts of a block in a pass
constexpr int kSelStride = 528;      // capacity of a token's list of selected blocks (512 and some slack)
constexpr int kMaxBlocks = 33792;    // pooled blocks the top-k can hold (135168 positions)
constexpr int kLogLayers = 41;       // blocks in the routing log: trunk 0..39, MTP 40
constexpr int kHcRows = 260;         // rows of a hyper-connection down projection: 256 of the low-rank vector, one weight per stream
constexpr int kHcParts = 16;         // partial sums per row
constexpr int kAttnChunks = 24;      // the cells of a token go to the attention in so many pieces at most, for each of the two groups of heads:
constexpr int kAttnUnits = 2 * kAttnChunks * kWMax;   // units of a pass
constexpr int kAttnPart = 16 + 2048; // floats a unit leaves: maximum and sum of the weights of 8 heads, their 8 x 256 outputs

// Types of a matrix (PLin::type): the values of gpu::WType, then the float types
enum : int { kQ8_0, kQ5_K, kQ6_K, kIQ4_XS, kQ4_K, kIQ3_XXS, kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_S, kF32, kBF16 };
// Types of the experts of a block (PLayer::moe_kind): gate and up, down. The values of gpu::MoeKind, then what only the MTP block has.
enum : int { kIQ4XS_Q4K, kQ5K_Q5K, kIQ2XXS_IQ2XS, kIQ2XS_IQ2S, kIQ2S_IQ3XXS, kIQ3XXS_IQ3S, kIQ3S_IQ4XS, kQ4K_Q4K, kQ8_Q8 };
constexpr int gate_type(int kind) {
    constexpr int t[] = {kIQ4_XS, kQ5_K, kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S, kQ4_K, kQ8_0};
    return t[kind];
}
constexpr int down_type(int kind) {
    constexpr int t[] = {kQ4_K, kQ5_K, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S, kIQ4_XS, kQ4_K, kQ8_0};
    return t[kind];
}

// Sketch of an output matrix: a copy with two bits per weight, in which the head looks for the rows that matter before it computes them (decode_head.h, engine/head_sketch.h). Blocks of eight rows:
//   codes  [8 rows][32 lanes][4] words of two-bit codes h; the weight is about (2h - 3) * step * unit. Bits 2k + 8b, 2k + 8b + 1 of word m of a lane: column 64 * lane + 16 * m + 4 * k + b
//   steps  [32 lanes][8 rows] bytes: the step of the 64 columns of a lane
//   rows   [8 rows] PSketchRow
struct PSketchRow { float unit, err; };          // err: root mean square error of a weight
// For a second look at the rows that the sketch leaves over: one more bit b per weight, which is then about (4h + 2b - 7) * step * unit, with half the error. Blocks of eight rows:
//   bits   [8 rows][32 lanes][2] words; bit k + 8c of word m of a lane: column 64 * lane + 32 * m + 4 * k + c
//   rows   [8 rows] PSketchRow
constexpr int kSketchRows = 8, kSketchLanes = 32, kSketchCodes = kE / 4;    // rows of a block; steps, and bytes of codes of a row
constexpr int kSketchSteps = kSketchRows * kSketchCodes, kSketchUnits = kSketchSteps + kSketchLanes * kSketchRows, kSketchBlock = kSketchUnits + kSketchRows * 8;   // offsets in a block, its size
constexpr int kFineBits = kE / 8, kFineUnits = kSketchRows * kFineBits, kFineBlock = kFineUnits + kSketchRows * 8;   // bytes of bits of a row; offset in a block, its size
constexpr int kScreenTop = 128;      // largest number of best rows the screened head is asked for

// ---------------------------------------------------------------------------------------------
// Phases of the two programs, in the order of a pass. Between two phases stands a grid barrier.
enum Phase : int {
    P_INPUT,                                          // what the pass begins with; draft step: normalized embedding and hidden state,
    P_EH,                                             // and their projection to the residual
    P_PLE_ROWS, P_PLE_KV, P_PLE_ADD,                  // engram rows, their key and value projections, their share of the residual
    P_DOWN_A, P_UP_A,                                 // hyper-connection in front of the token mixer: low-rank vector, mixed input
    P_GDN_IN, P_GDN_STEP, P_GDN_OUT,                  // gated delta net
    P_QSA_IN, P_QSA_PREP, P_QSA_ATTN, P_QSA_OUT,      // sparse attention
    P_DOWN_F, P_UP_F,                                 // hyper-connection in front of the experts
    P_ROUTE, P_GATE_UP, P_EXPERT_DOWN,                // mixture of experts
    P_DOWN_H, P_UP_H, P_HEAD,                         // hyper-connection in front of the head, output head,
    P_SCREEN, P_EXACT,                                // or its screened form: bounds of all logits, the logits that can be among the best
    P_CAND, P_DRAW,                                   // sampled round: candidates of the sampler; the last draft, or the verification of the drafts
    P_END
};
constexpr int kPhases = P_END;
inline const char* phase_name(int p) {
    static const char* n[] = {"inputs", "draft: input projection", "ple: engram rows", "ple: key + value", "ple: add", "hc mixer: down", "hc mixer: up", "gdn: q/k/v/gate",
                              "gdn: step", "gdn: out", "qsa: q/k/v + indexer", "qsa: norm + rope", "qsa: attention", "qsa: out", "hc experts: down", "hc experts: up",
                              "moe: router + shared gate/up", "moe: gate/up", "moe: down", "hc head: down", "hc head: up", "head", "head: bounds", "head: best rows", "candidates", "draw"};
    static_assert(sizeof n / sizeof *n == kPhases);
    return p >= 0 && p < kPhases ? n[p] : "?";
}
// The phases that share a function (decode_shell.h) go by the first of them
constexpr int phase_class(int p) {
    switch (p) {
        case P_DOWN_F: case P_DOWN_H: return P_DOWN_A;
        case P_UP_F: case P_UP_H: return P_UP_A;
        case P_QSA_OUT: return P_GDN_OUT;
        default: return p;
    }
}
// The function that runs a phase is chosen by its class and by a variant, the type of its matrix. Slots of the code table: one per phase, and one per expert kind for the two phases whose
// variant differs from block to block.
constexpr int kKinds = 9, kSlots = kPhases + 2 * kKinds;
constexpr int code_slot(int p, int expert_kind) { return p == P_GATE_UP ? kPhases + expert_kind : p == P_EXPERT_DOWN ? kPhases + kKinds + expert_kind : p; }
struct PCode {
    int at;             // of the function, in bytes from the table
    int lines;          // its length in lines of 128 bytes
};

// What the streamers of a window pass read ahead (decode_stream.h): the matrices that do not depend on the routing, in the order of the phases. In pages of 4 KB
struct PStream {
    const void PK_AS * w;            // on a line of 128 bytes
    int pages, first;                // of the matrix; in front of it
    int last;                        // byte offset of the last line
    int code;                        // of the phase that reads it
};
constexpr int phase_code(int il, int phase) { return il * 64 + phase; }   // grows along a pass
constexpr int kWgps = 30;            // of the card: workgroups i and i + kWgps of a launch share one
constexpr int kMinWg = 24;           // fewest workgroups that compute: with a quarter of them as miss lanes, the partial sums of the experts still fit into the LDS of the others

// Stamps of a profiled launch, in ticks of the wall clock
constexpr int kProfPairs = 8192;     // workgroup 0: (time, phase that ended then); phase kProfStart in front of the first, kProfEnd behind the last
constexpr int kProfBar = 1024, kProfWg = 128;   // behind them, per phase and workgroup: own work done, barrier seen open
constexpr int kProfWords = 2 * kProfPairs + kProfBar * kProfWg * 2;
constexpr unsigned long long kProfStart = 0xFFFF, kProfEnd = 0xFFFE;

// ---------------------------------------------------------------------------------------------
struct PLin {
    const void PK_AS * w;
    int type, rows, cols;
};
struct PHc {                         // hyper-connection of a half layer
    const float PK_AS * norm;        // [kHD]
    PLin down, up;                   // [kHcRows or 256][kHD], [kHD][256]
};
struct PExpert {                     // == gpu::ExpertPtrsHost
    const void PK_AS *gate, *up, *down;
};
// Where the pointers of a block's expert table may lead when the experts are cached (host_lo == 0: not checked): into one of three ranges
struct PCacheRng {
    unsigned long long host_lo, host_hi;     // host store [256][stride], as the device sees it
    unsigned long long arena_lo, arena_hi;   // rows of the VRAM arena in use
    unsigned long long loose_lo, loose_hi;   // from the lowest row outside of it to the highest
    unsigned long long stride;
    unsigned off[3];                         // gate, up, down inside an expert
    unsigned pad;
};
static_assert(sizeof(PCacheRng) == 72);

// K, V and indexer rows of one block. The row of position p is p, or, for a paged sequence, pt[p / kMsPage] * mK + p % kMsPage; indexer rows and pooled blocks have their own multipliers.
struct PKv {
    const int PK_AS * pt;            // null: one flat region
    void PK_AS *K, *V;               // [row][2][256] int8, or F16 (PLayer::kv_i8 = 0)
    uint16_t PK_AS *Ks, *Vs;         // [row][2] F16 scales of the int8 rows
    uint16_t PK_AS *idx, *pooled;    // [row][128] F16: raw indexer keys; pooled keys of blocks of four positions
    int mK, mI, mP, pad;
};
// State of one block in one sequence
struct PState {
    float PK_AS *gdn_S, *gdn_F;      // [kSSlot], [kFactors][kFSlot]
    float PK_AS *gdn_conv;           // [ring][kCSlot]
    PKv kv;
};
// How far S is behind a pass
struct PFold {
    int base;                        // S holds the tokens in front of this position,
    int write;                       // 1: and those in front of the pass when it has ended
};

// Argument of gdn_fold (gdn_fold.hip): the matrices S of the GDN blocks in front of position `to`, from those in front of `from` and the factors of the tokens between
struct PFoldJob {
    const float *S, *F;              // [block][kSSlot], [block][kFactors][kFSlot]
    float* out_S;                    // [block * out_S_step]; may be S
    const float* conv;               // [block * conv_step]: snapshots that are copied along,
    float* out_conv;                 // [block * out_conv_step]: to here; null: they are not
    size_t out_S_step, conv_step, out_conv_step;
    int from, to;
};

struct PLayer {
    PHc hc_attn, hc_ffn;
    int gdn, has_ple, moe_kind, blk;                                     // blk: number of the block (error reports)
    PLin qkvz, beta_alpha, ssm_out;                                      // GDN
    const float PK_AS *conv1d, *dt, *A, *ssm_norm;
    PLin q, k, v, o, idx_q, idx_k;                                       // QSA
    const float PK_AS *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
    PState st;                                                           // of the only sequence of a decode_window or decode_mtp launch
    int kv_i8, pad;
    PLin router, sh_gate, sh_up, sh_down;                                // experts
    const float PK_AS * shexp_gate;
    const PExpert PK_AS * experts;
    const PCacheRng PK_AS * xrng;
    PLin ple_key, ple_value;                                             // PLE
    const float PK_AS *ple_nk, *ple_nq, *ple_nc, *ple_conv;
};

struct PMtp {                        // what the draft chain has beside its block
    PLayer layer;                    // QSA and experts, with its own K, V and indexer rows
    PLin eh_proj;                    // [kE][2 kE]: embedding and one stream of the hidden state
    const float PK_AS *enorm, *hnorm;        // [kE], [kHD]
    const uint8_t PK_AS * emb;       // host memory: [n_rows][emb_row] embeddings of the draft vocabulary, in the type of the file
    int emb_type, emb_row;           // ggml type id (13 Q5_K, 8 Q8_0, 20 IQ4_NL), bytes per row
    const int PK_AS * idmap;         // [n_rows] token of every row, ascending
    int PK_AS *d_tok, *d_row;        // [kMaxDraft] the drafts: token, row
    int8_t PK_AS * xq; void PK_AS * xm;      // activations: the embedding and the four streams of the hidden state
    int n_rows, pad;
};

// A word per 256 bytes for what the workgroups of a launch do together
struct Ctl {
    unsigned count;  unsigned _p0[63];       // grid barrier: arrivals
    unsigned gen;    unsigned _p1[63];       // workgroups that have left
    unsigned abort;  unsigned _p2[63];       // a workgroup gave up at a barrier
    int at;          unsigned _p5[63];       // code of the phase that worker 0 has begun
    unsigned barriers;                       // passed in the launch
    unsigned usum, ucnt;                     // experts of all blocks, blocks: running sums over the passes
    unsigned bad_ptr;                        // pointers of the expert table outside PCacheRng (running sum; they were not followed)
    unsigned bad_blk, bad_id, bad_k;         // the last one: block, expert, 0..2 = gate, up, down
    unsigned streamed;                       // pages the streamers have read (running sum)
    unsigned long long bad_val;              // and its value
    unsigned missed;                         // of the experts in usum, those that PSched does not call resident (running sum)
    unsigned _p4[53];
    unsigned ticket[8][2][32];               // [phase of the launch % 8]: two lines of counters, zero when the phase begins (decode_flow.h: Tickets, decode_gdn.h: GdnReady)
};
static_assert(sizeof(Ctl) == 1280 + 2048);

// The expert cache as the engine saw it just before the pass. It only decides which workgroup computes what, and where a missing expert is kept: the weights are read through the expert table.
constexpr int kLandMax = 256;          // the first passes of a reply miss up to 200, and the rows that the prompt had borrowed are empty
constexpr int kLaneMinWg = 24;       // smallest grid with miss lanes: at least 18 workgroups are left for the resident experts
struct PSched {
    unsigned long long res[kLogLayers][4];   // bit x of block il: expert x is in VRAM
    unsigned long long cells;                // address of the lowest row
    int lanes;                               // workgroups that take the missing experts of a block
    int nland;                               // used entries of land
    unsigned land[kLandMax];                 // free cells for the missing experts of the pass, in the order of (block, first route): (address - cells) / 256
};

// Rotary positions of a sequence with images that all end in front of the tokens of the pass: position r has the rotary position r - shift. The pooled key of a block takes the position of its
// first member; when the last image ends inside a block, that member belongs to the image.
struct PImagePos {
    int shift;
    int rank;                        // first position of the block in which the last image ends; -1: none
    int pos[3];                      // its rotary position (t, h, w)
};
constexpr PImagePos kNoImages = {0, -1, {0, 0, 0}};

// What the host gives a window pass, in pinned memory that both see at once. A pass starts without its engram rows: they come from the disk, and it does not need them before the second block.
constexpr int kEngramBytes = 16 * 80;    // of the rows of a token, one behind the other (IQ4_NL: 72 bytes each, Q4_1: 80)
constexpr unsigned kNoEngram = ~0u;
struct PInputs {
    float emb[kWMax][kE];                // embeddings of the tokens, except of those that are drafts (PTokenW::drafts)
    unsigned engram[kWMax][kEngramBytes / 4];
    PSched sched;                        // for PGlobalW::sched
    unsigned _p0[32];
    unsigned engram_of;                  // PTokenW::seq of the pass whose engram rows are there; kNoEngram: they will not come
    unsigned _p1[31];
};

// Activations (xq_*, xm_*) are vectors in fixed point: two bytes per column, and 16 bytes of scales and sums per 32 columns (decode_types.h). W = kWMax.
struct PGlobalW {
    const PLayer PK_AS * layers;     // [n_layer]
    const PMtp PK_AS * mtp;          // null: no draft chain
    int n_layer, n_wg;               // n_wg: workgroups that compute, the workers
    int stream_from, streamers;      // the others read ahead: they are the ones on the WGPs from stream_from on; their number
    const PStream PK_AS * stream;    // [n_stream] what they read
    int n_stream;
    int stream_ahead, stream_depth;  // pages: most between the pass and what they read; of a wave on their way
    int grid;                        // all workgroups of a launch: workers and streamers, or workers and the watch (decode_stream.h)
    const unsigned PK_AS * bus;      // a word of host memory
    const PInputs PK_AS * in;        // window passes only
    PHc head_hc;
    PLin output;
    const uint8_t PK_AS * sketch;    // [output.rows / 8][kSketchBlock] of the output matrix; null: no screened head
    const uint8_t PK_AS * fine;      // [output.rows / 8][kFineBlock], for the second look of a window pass
    int far;                         // 1: `output` is in host memory,
    const uint8_t PK_AS * held;      // but these rows of it are in VRAM (those of the draft head),
    const int PK_AS * held_at;       // [output.rows] each at its place among them, the others at -1. Null: no row is, and `held` is any place in VRAM as long as a row
    float rms_eps, theta_scale;
    int n_rot, idx_top_blocks;       // idx_top_blocks: pooled blocks a token attends to at most
    int n_vocab, score_stride;       // length of a logits row, of a scores row
    int engram_row_bytes, engram_type;       // ggml type id: 20 IQ4_NL, 3 Q4_1
    unsigned long long gdn_layers, ple_layers, expert_kind[4];   // bit il: block il is a GDN block, has the PLE phases, bit b of its expert kind
    int variant[kPhases];            // of the function that runs a phase
    PSched PK_AS * sched;
    Ctl PK_AS * ctl;
    unsigned long long PK_AS * prof; // [kProfWords]
    int PK_AS * route_log;           // [W][kLogLayers][8] the experts of every block and token (trunk), [step][8] (draft); null: off

    float PK_AS * Hb;                // [2][W][kHD] residual streams: every update reads one half and writes the other
    float PK_AS * hc_part;           // [W][kHcRows][kHcParts] partial sums of a down projection
    unsigned long long PK_AS * hc_sq;        // [W][kHC][kHcParts] partial sums of squares, tagged
    float PK_AS *hc_scl, *hc_inj;    // [W][kHC] scales of the streams; [2][W][kHC] weight of the mixer's (0) and the experts' (1) output in every stream
    float PK_AS * a_f32;             // [W][kE] input of the mixer or the experts,
    int8_t PK_AS * xq_a; void PK_AS * xm_a;  // as activations
    int8_t PK_AS * xq_b; void PK_AS * xm_b;  // [W], of kMix columns: input of the mixer's output projection
    float PK_AS * ybuf;              // [W][kE] output of the mixer
    float PK_AS *z, *ba, *u;         // GDN: [W][kMix] gate, [W][64] beta and alpha, [W][kCD] q, k and v
    float PK_AS *Qf, *Kp, *Vp, *Ik, *Iq, *Qn, *IQn;   // QSA: [W][8192] queries and gate, [W][512] keys, [W][512] values, [W][128] and [W][512] indexer key and queries; normalized queries [W][kMix], [W][512]
    int PK_AS *sel, *nsel;           // [W][kSelStride] selected pooled blocks, [W] their number
    float PK_AS *scores, *apart;     // [W][score_stride] scores of the blocks; [kAttnUnits][kAttnPart]
    float PK_AS *rlog, *shg, *shu, *sgv;     // [W][256] router logits; shared expert: [W][kFF] gate and up, [W] its weight
    float PK_AS * moe_h;             // [kMaxU][W][kFF] hidden vectors of the routed experts,
    int8_t PK_AS * xq_h; void PK_AS * xm_h;  // as activations
    int8_t PK_AS * xq_s; void PK_AS * xm_s;  // [W], of kFF columns: those of the shared expert
    float PK_AS *routed, *shout;     // [W][kE] outputs of the routed experts and of the shared one
    float PK_AS *ple_eg, *ple_k, *ple_v;     // PLE: [W][kE] values of the engram rows, [W][kHD] and [W][kE] their projections
    float PK_AS * ple_hist;          // [kRing][9][kHD]
    float PK_AS * logits;            // [W][n_vocab]
    float PK_AS * cand_v; int PK_AS * cand_i;   // [W][n_wg] best logit of every workgroup and its row; screened head: at least the bound of the pass, and no row (INT_MAX) where the workgroup has none that reaches it
    float PK_AS * lead;              // [W][8 n_wg] screened head: logit of the row with the best estimate of every wave
    int PK_AS * out_token;           // [W]
    int PK_AS * verdict;             // [W][4] verification: draft accepted, token if the pass ends here, no mass left for it, too many candidates
};

// ---- a pass over tokens of several sequences (decode_window_ms*.hip) ------------------------------------------------------------------------------------------------
// The tokens of a sequence are neighbours in the window and have consecutive positions. Only the addresses of the state differ from a pass over one sequence.
constexpr int kMsTokens = 4;         // tokens per pass
constexpr int kMsSlots = 8;          // sequences per engine (0: the primary one, whose K and V are flat)
constexpr int kMsPage = 1024;        // positions per page
// A page of the pool: 1024 rows of K, 1024 of V, 1024 indexer rows, 256 pooled blocks. mK = bytes of a page / bytes of a K row, mI = mP = bytes of a page / 256. The scales lie apart.
struct PSessDesc {
    int R, pad0, pad1, pad2;         // snapshots in the rings of the short states
    float PK_AS * ple_hist;          // [R][9][kHD]
    const PState PK_AS * L;          // [n_layer + 1], the MTP block last
};
struct PTokMs {
    int pos[kMsTokens], sid[kMsTokens];      // of token n: position, sequence
    int nrun, pad0, pad1, pad2;      // sequences in the pass
    int run_b[kMsTokens], run_w[kMsTokens];  // of run r: first token, tokens
    PFold fold[kMsTokens];           // (PTokenW::fold is not used)
    const PSessDesc PK_AS * sess;    // [kMsSlots]
};

} // namespace maavo_pk
