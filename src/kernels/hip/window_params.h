// Parameter structs of the persistent window kernel (M3.4): one launch evaluates ntok = 1..4 consecutive token positions
// (a speculative verify window). Shares PLin / PHc / PLayer / Ctl with persistent_params.h (the N = 1 kernel of M3.2/M3.3).
// Plain C layout, device pointers.
#pragma once
#include "persistent_params.h"

#ifndef M73_THR
#define M73_THR 256      // tokens with fewer cells use the per-head path (qsa_attn_head): its cost grows with the cells, split-K has a fixed floor
#endif                   // (extra barrier + merge), so short contexts were slower. A function of the token's own position only (window invariance)

namespace maavo_pk {

constexpr int kWMax = 4;      // tokens per pass (scratch capacity)
constexpr int kRing = 5;      // recurrent-state snapshots: the state after position p lives in slot p mod kRing (kWMax + 1 slots)
constexpr int kSSlot = kNV * 128 * 128;   // floats of the GDN delta-rule state of one layer
constexpr int kCSlot = kCD * 3;           // floats of the conv state of one layer
constexpr int kHistSlot = 9 * 8192;       // floats of the PLE history of one snapshot
constexpr int kQsaTopkMaxBlocks = 33792;   // M7.7: the top-k bitmaps hold this many pooled blocks (135168 positions); the engine refuses a larger max_ctx
constexpr int kSelStride = 528;   // selected-block list capacity per token (512 + slack)
constexpr int kMaxU = 8 * kWMax;          // distinct experts of a window layer
constexpr int kProfPairs = 8192;          // WG 0 marks: [2][kProfPairs] u64
constexpr int kProfBar = 1024;            // per-workgroup timeline capacity (barriers)
constexpr int kProfWg = 128;
constexpr int kProf78 = kProfBar * kProfWg * 4;   // M7.8 (-DM78_STAMP=1): 4 stamps per (barrier, workgroup), after the 8 words of the single stamps
constexpr int kProfWords = 2 * kProfPairs + kProfBar * kProfWg * 2 + 8 + kProf78;
constexpr int kAttnMaxUnits = 256;        // M7.3: split-K attention units per pass (<= 2 x kWMax x chunks per token) and the partial buffer PGlobalW::apart
constexpr int kAttnMlFloats = kAttnMaxUnits * 16;
constexpr int kAttnPartFloats = kAttnMlFloats + kAttnMaxUnits * 2048;
constexpr int kAttnDbgFloats = 64;   // M7.3 debug record after the partials (written only by -DM73_DBGREC=1 builds, read by MAAVO_M73_DBG=1)
// M7.6: cells of a token at position pos, as the kernel's qsa_ncell_max computes them (a function of the position only; host and device must agree)
constexpr int qsa_ncell_max_pos(int pos, int idx_top_blocks) {
    const int nv = (pos + 1) >> 2;
    return (nv < idx_top_blocks ? nv : idx_top_blocks) * 4 + (pos + 1 - nv * 4);
}
constexpr int kLogLayers = 41;            // M4.1: routing log capacity per token: block index 0..40 (window kernel: [token][block][8]; MTP kernel: [step][8], steps <= 12)

// The expert cache as the host saw it just before a window launch: the device global g_sched of the code objects with miss lanes (moe_lanes.h). It only decides which workgroup computes what
// and where a missing expert is kept; the weights are always read through the pointers of the expert table.
constexpr int kLandMax = 96;
constexpr int kLaneMinWg = 24;   // smallest grid of a code object with lanes: at least 18 workgroups are left for the resident experts (kDnTiles)
struct PSched {
    unsigned long long res[kLogLayers][4];   // bit x of layer il: expert x is in VRAM
    unsigned long long arena;                // address of slot row 0
    int lanes;                               // workgroups that take the missing experts of a layer
    int nland;                               // used entries of land
    unsigned land[kLandMax];                 // free cells the missing experts of the pass are written to, in the order of (layer, first route): (address - arena) / 256
};

struct PGlobalW {
    const PLayer PK_AS * layers;
    int n_layer, n_wg;
    PHc head_hc;
    PLin output;
    float rms_eps, theta_scale;
    int n_rot, idx_top_blocks;
    int n_vocab, pad0;
    Ctl PK_AS * ctl;
    float PK_AS * Hb;                    // [2][W][8192] residual ping-pong
    int8_t PK_AS * xq_h; void PK_AS * xm_h;   // [W][2][8192] int8, [W][2][256] XMeta: quantized, normalized streams (hc down input)
    float PK_AS * zb;                    // [3][W][272]
    float PK_AS * scl;                   // [3][W][4]
    float PK_AS * sgv;                   // [W] shared-expert gate of the last FFN half
    float PK_AS * a_f32;                 // [W][2048]
    int8_t PK_AS * xq_a; void PK_AS * xm_a;   // [W][2][2048], [W][2][64]
    float PK_AS *ybuf, *routed, *shout;  // [W][2048]
    float PK_AS *qkvz, *ba, *u;          // [W][12288], [W][64], [W][8192]
    int8_t PK_AS * xq_og; void PK_AS * xm_og; // [W][2][4096], [W][2][128]
    float PK_AS *Qf, *Kp, *Vp, *Ik, *Iq, *Qn, *IQn;   // [W][8192], [W][512], [W][512], [W][128], [W][512], [W][4096], [W][512]
    int PK_AS *sel, *nsel;               // sel[W][kSelStride] selected pooled blocks per token, nsel[W]
    float PK_AS * scores;                // [W][score_stride] indexer block scores (positions >= 2048 only)
    int score_stride, pad2;
    int8_t PK_AS * xq_O; void PK_AS * xm_O;   // [W][2][4096], [W][2][128]
    float PK_AS *rlog, *shg, *shu;       // [W][256], [W][512], [W][512]
    float PK_AS * moe_h;                 // [kMaxU][W][512]
    int8_t PK_AS * xq_hq; void PK_AS * xm_hq; // [kMaxU][W][2][512], [kMaxU][W][2][16]
    int8_t PK_AS * xq_sh; void PK_AS * xm_sh; // [W][2][512], [W][2][16]
    float PK_AS * wts;                   // [W][8]
    int PK_AS * ids;                     // [W][8]
    float PK_AS * ple_eg;                // [W][2048]
    float PK_AS *ple_key_out, *ple_val_out;   // [W][8192], [W][2048]
    const uint8_t PK_AS * eng_dev;       // [W][16] IQ4_NL rows
    int engram_row_bytes, engram_type;   // engram_type: ggml type id of the rows (20 IQ4_NL, 3 Q4_1), read only by the M121_VAR kernels (M12.1)
    float PK_AS * ple_hist;              // [kRing][9][8192]
    float PK_AS * logits;                // [W][n_vocab]
    int PK_AS * cand_i; float PK_AS * cand_v; // [W][n_wg]
    int PK_AS * out_token;               // [W]
    unsigned long long PK_AS * prof;     // kProfWords u64
    float PK_AS * apart;                 // M7.3: split-K attention partials (kAttnPartFloats floats, window_common.h)
    int PK_AS * route_log;               // M4.1: [kWMax][kLogLayers][8] router top-8 ids of every MoE layer and token of the pass (window kernel) / [step][8] (MTP kernel); null = off
    unsigned long long gdn_layers, ple_layers;   // bit il: block il is a GDN block / has the PLE phases
};

struct PTokenW {
    int pos0;           // position of the first token of the window
    int ntok;           // 1..kWMax
    int want_head;      // run the output head (argmax for every token)
    int want_logits;    // also store the logits of every token
    int prof;
    int sched;          // 1: g_sched describes this pass
    int pad[2];
};

// M11.3b: kernel argument of the image variants (beside PTokenW / PTokenM): rotary positions of a sequence whose images all end before the tokens of the pass. The rotary position of rank r
// is r - shift. The pooled key of a block takes the position of the block's first member; when the last image ends inside a block, that member is an image token.
struct PImagePos {
    int shift;
    int rank;           // first rank of the block in which the last image ends; -1: the image ends at a block boundary
    int pos[3];         // its position (t, h, w)
};

// ---- M10.3: multi-session window (decode_window_ms.hip, docs/design/m10_concurrency.md section 2.2) ------------------------------------------------------------
// One pass evaluates tokens of up to kWMax sessions. The tokens of a session form one contiguous run of the window at consecutive positions. Every per-token
// computation is that of the single-sequence window kernel; only the addresses of the per-session state change: recurrent state (GDN S, conv, PLE history) in a
// ring of R snapshots per session (the state after position p in slot p mod R), and the KV / indexer rows of the QSA layers either flat (the primary session: the
// engine's per-layer regions, row = position) or paged (secondary sessions: pages of kMsPage positions of one layer in a page pool).
constexpr int kMsSlots = 8;       // session descriptors per engine (slot 0: the primary)
constexpr int kMsPage = 1024;     // positions per KV page
// KV / indexer view of one (session, QSA layer). Row index ("vrow") of position p: flat p; paged pt[p >> 10] * mK + (p & 1023). K row at K + vrow * 512 * esz (esz 1 for int8,
// 2 for F16), V row at V + vrow * 512 * esz, the F16 scales of (vrow, group g) at Ks / Vs [2 vrow + g] (int8 only). Indexer key of p at idx + (flat p, paged pt[p >> 10] * mI + (p & 1023)) * 128
// halfs; pooled key of block b at pooled + (flat b, paged pt[b >> 8] * mP + (b & 255)) * 128 halfs. A page of the pool is [K 1024 rows | V 1024 rows | idx 1024 x 256 B | pooled 256 x 256 B],
// so with the pool base as K, mK = page bytes / (512 esz), V = K + 1024 rows, idx = K + 2048 rows (mI = page bytes / 256), pooled = idx + 1024 x 256 B (mP = mI); the scales live
// in two side arrays indexed by vrow.
struct PSessKv {
    const int PK_AS * pt;              // paged: pool page of every kMsPage positions; nullptr: flat
    uint16_t PK_AS *K, *V, *Ks, *Vs, *idx, *pooled;
    int mK, mI, mP, pad;
};
struct PSessLayer {                    // per (session, block): GDN blocks use the rings, QSA blocks the KV view
    float PK_AS *gdn_S, *gdn_conv;     // [R][32][128][128], [R][8192 x 3]
    PSessKv kv;
};
struct PSessDesc {
    int R, pad0, pad1, pad2;           // ring slots
    float PK_AS * ple_hist;            // [R][9][8192]
    const PSessLayer PK_AS * L;        // [n_layer + 1] (the MTP block last)
};
struct PTokMs {                        // kernel argument of decode_window_ms<N> (beside PTokenW: ntok, want_head, want_logits, prof; its pos0 is max(pos + 1) - ntok)
    int pos[kWMax];                    // position of token n in its session
    int sid[kWMax];                    // session descriptor of token n
    int nrun, pad0, pad1, pad2;        // runs (sessions) of the pass
    int run_b[kWMax], run_w[kWMax];    // first token and length of run r
    const PSessDesc PK_AS * sess;      // [kMsSlots]
};

// M3.8: parameters of the isolated-phase benchmark kernel (phase_bench.hip, launched by Engine::phase_bench). The kernel loops `reps` times over one phase of
// the window kernel (same code, same buffers and weights as the real pass) with a grid barrier after every repetition.
enum PhaseBenchMode {
    PB_QKVZ, PB_SSMOUT, PB_QSA_QKV, PB_QSA_O, PB_HCDOWN, PB_HCUP, PB_ROUTER, PB_TSH, PB_GU, PB_GQ, PB_DN, PB_GU_GROUPED, PB_A0, PB_GDN, PB_COUNT   // M7.14: PB_GDN = the GDN step (step + norm + quant) over all V heads
};
struct PBench {
    int mode, reps, hot, U;      // hot: same layer / experts every repetition; 0 = rotate through all layers (and a new expert window per repetition)
    int flush_units;             // > 0: before every repetition the whole grid reads flush_units x 16 bytes of `flush` (outside the timed interval)
    int pad0, pad1, pad2;
    unsigned long long PK_AS * out;    // [reps] ticks (100 MHz wall clock) from the end of barrier r-1 to the end of barrier r, as seen by WG 0
    const void PK_AS * flush;           // [flush_units] x 16 bytes
    int PK_AS * ids_dev;               // the pass' [W][8] expert ids (the kernel rewrites them for the next repetition)
    const unsigned char PK_AS * rmap;  // M7.14, cache mode: [n_layer][256] ring position -> resident expert id of that layer (nullptr: the position is the id)
};

// Phase kinds of the window kernel. A0 = stream preparation (pending residual update, RMSNorm, two-term int8 quantization;
// one workgroup per (token, stream)), A1 = hc down GEMV, A2 = hc up + mix + quantization, R = router, T = router top-8 and
// shared-expert gate (one workgroup per token) beside the shared gate/up GEMVs, GU / GQ / DN = routed gate-up, hidden-state
// quantization and down (+ shared down).
enum PhaseKindW {
    W_PLE0, W_PLE1, W_PLE2, W_A0A, W_A1A, W_A2A, W_G1, W_G2, W_G3, W_Q1, W_Q2, W_Q3, W_Q4, W_Q5, W_Q6, W_A0F, W_A1F, W_A2F,
    W_R, W_T, W_GU, W_GQ, W_DN, W_A0H, W_A1H, W_A2H, W_HEAD, W_FIN, W_MARK0, W_MARK1, W_MARK2, W_MARK3, W_COUNT
};
// The function that holds a phase kind in the code objects made of phase functions (window_shell.h)
constexpr int phase_class(int kind) {
    switch (kind) {
        case W_PLE0: case W_PLE1: case W_PLE2: return 0;
        case W_A0A: case W_A0F: case W_A0H: return 1;
        case W_A1A: case W_A1F: case W_A1H: return 2;
        case W_A2A: case W_A2F: case W_A2H: return 3;
        case W_G1: return 4;
        case W_G2: return 5;
        case W_G3: case W_Q6: return 6;
        case W_Q1: return 7;
        case W_Q2: return 8;
        case W_Q3: case W_Q4: return 9;
        case W_Q5: return 10;
        case W_R: return 11;
        case W_T: return 12;
        case W_GU: return 13;
        case W_GQ: return 14;
        case W_DN: return 15;
        default: return 16;
    }
}
// Entry [N - 1][s][kind] of the device global g_code of such an object: the function of a phase in the kernels for windows of N tokens, without (s = 0) or with (s = 1) split-K attention.
// The host fills it when it loads the object.
struct PCode {
    int at;             // bytes from g_code
    int lines;          // length in lines of 128 bytes; 0: the object has no such function
};
inline const char* phase_name_w(int k) {
    static const char* n[] = {"ple: engram dequant", "ple: key/value gemv", "ple: inject", "hc attn: prep streams", "hc attn: down", "hc attn: up+mix+quant",
                              "gdn: qkvz/beta gemv+conv", "gdn: step+norm+quant", "gdn: ssm_out gemv", "qsa: q/k/v/idx gemv", "qsa: prep+pool", "qsa: indexer scores", "qsa: top-k blocks",
                              "qsa: attention", "qsa: o gemv", "hc ffn: prep streams", "hc ffn: down", "hc ffn: up+mix+quant", "moe: router",
                              "moe: top-8 + shared gate/up", "moe: gate/up+swiglu", "moe: quantize hidden", "moe: down+combine (+shared down)",
                              "head: prep streams", "head: hc down", "head: hc up+mix+quant", "head: output gemv", "head: argmax", "mark0", "mark1", "mark2", "mark3"};
    return k >= 0 && k < W_COUNT ? n[k] : "?";
}

} // namespace maavo_pk
