// Parameter structs of the persistent decode kernel (M3.2), shared by the host (src/engine) and the device code
// (decode_persistent.hip). Plain C layout: no HIP types, no host-only types. Pointers are device pointers.
#pragma once
#include <stdint.h>

// Device-side pointers into global memory carry the global address space, so that loads and stores compile to global (not
// flat) instructions. Flat accesses share the vmem and LDS counters and serialise global traffic with LDS traffic.
#if defined(__HIP_DEVICE_COMPILE__)
#define PK_AS __attribute__((address_space(1)))
#else
#define PK_AS
#endif

namespace maavo_pk {

// PLin::type: 0..8 = gpu::WType (Q8_0, Q5_K, Q6_K, IQ4_XS, Q4_K, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S), then:
constexpr int kF32 = 9, kBF16 = 10;
// moe_kind: gpu::MoeKind (IQ4XS_Q4K, Q5K_Q5K, IQ2XXS_IQ2XS, IQ2XS_IQ2S, IQ2S_IQ3XXS)

struct PLin {
    const void PK_AS * w;
    int type, rows, cols;
};
struct PHc {
    const float PK_AS * norm;
    PLin down, up;
};
struct PExpert {   // == gpu::ExpertPtrsHost
    const void PK_AS * gate;
    const void PK_AS * up;
    const void PK_AS * down;
};
// M4.1c: address ranges the expert table pointers of one layer must fall in (cache mode only; host_lo == 0: no check). Written by the cache controller
// (expert_cache.cpp RngRec: same layout, 64 bytes).
struct PCacheRng {
    unsigned long long host_lo, host_hi;     // pinned host store [256][stride] (device-visible addresses)
    unsigned long long arena_lo, arena_hi;   // VRAM slots [slots][stride]
    unsigned long long stride;
    unsigned off[3];                         // gate / up / down offset inside an expert record
    unsigned pad[3];
};
static_assert(sizeof(PCacheRng) == 64, "PCacheRng layout is shared with expert_cache.cpp");

struct PLayer {
    PHc hc_attn, hc_ffn;
    int gdn, has_ple, moe_kind, blk;   // blk: block index (error reports)
    PLin qkvz, beta_alpha, ssm_out;
    const float PK_AS *conv1d, *dt, *A, *ssm_norm;
    float PK_AS *gdn_S, *gdn_conv;
    PLin q, k, v, o, idx_q, idx_k;
    const float PK_AS *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
    uint16_t PK_AS *Kc, *Vc, *idxraw, *pooled;   // F16 caches
    PLin router, sh_gate, sh_up, sh_down;
    const float PK_AS * shexp_gate;
    const PExpert PK_AS * experts;
    PLin ple_key, ple_value;
    const float PK_AS *ple_nk, *ple_nq, *ple_nc, *ple_conv;
    const PCacheRng PK_AS * xrng;      // M4.1c: table pointer range check (null: off)
    // M7.1 int8 K / V cache (window kernel and MTP kernel only): Kc / Vc then hold int8 [pos][512] and Ks / Vs the F16 scale of every (position, KV group) row [pos][2]
    uint16_t PK_AS *Ks, *Vs;
    int kv_i8;
};

// Fixed model dimensions (checked on the host).
constexpr int kE = 2048, kHC = 4, kHD = 8192, kNV = 32, kCD = 8192, kFF = 512;

// Barrier / control block: every word on its own 256-byte line.
struct Ctl {
    unsigned count;  unsigned _p0[63];
    unsigned gen;    unsigned _p1[63];
    unsigned abort;  unsigned _p2[63];
    unsigned barriers;  // number of barriers passed in the last launch (written by WG 0)
    unsigned usum, ucnt;   // M3.6 diagnostic: sum of the expert-union sizes and number of MoE layers evaluated by the window kernel (cumulative, WG 0 only)
    unsigned head_next;    // M3.6: next unassigned tile of the output head (dynamic tile scheduling; reset by WG 0 at the start of every launch)
    unsigned bad_ptr;      // M4.1c: expert table pointers outside the allowed ranges (cumulative; the pointer was not dereferenced, the host copy was read instead)
    unsigned bad_blk, bad_id, bad_k;   // the last one: block, expert id, 0..2 = gate / up / down
    unsigned long long bad_val;        // its value
    unsigned _p3[54];
};
static_assert(sizeof(Ctl) == 1024, "Ctl is 1024 bytes");

struct PGlobal {
    const PLayer PK_AS * layers;
    int n_layer, n_wg;
    PHc head_hc;
    PLin output;
    float rms_eps, theta_scale;
    int n_rot, kpool_dummy;
    int idx_top_blocks;          // idx_top_k / kpool (512)
    int pad1;
    Ctl PK_AS * ctl;
    // residual ping-pong and hyper-connection scratch
    float PK_AS * Hb;                   // [2][8192]
    float PK_AS * zb;                   // [3][272]: attn half, ffn half, head
    float PK_AS * scl;                  // [3][4]: rmsnorm scales of the 3 hc_mix kinds
    float PK_AS * a_f32;                // [2048]
    int8_t PK_AS * xq_a;  void PK_AS * xm_a;   // two-term int8 of a: [2][2048], [2][64] x 8 B
    float PK_AS * ybuf;                 // [2048] mixer output
    float PK_AS *routed, *shout;       // [2048] each
    // GDN
    float PK_AS *qkvz, *ba, *u;        // [12288] (only z part used), [64], [8192]
    int8_t PK_AS * xq_og;  void PK_AS * xm_og; // [2][4096]
    // QSA
    float PK_AS *Qf, *Kp, *Vp, *Ik, *Iq, *Qn, *IQn, *scores, *O;
    int PK_AS *sel, *nsel;
    int8_t PK_AS * xq_O;  void PK_AS * xm_O;   // [2][4096]
    // MoE
    float PK_AS *rlog, *shg, *shu, *moe_h, *wts;
    int PK_AS * ids;
    // PLE
    float PK_AS *ple_key_out, *ple_val_out;   // [8192], [2048]
    const uint8_t PK_AS * eng_dev;      // 16 IQ4_NL rows
    int engram_row_bytes;
    float PK_AS * ple_hist;
    // head
    float PK_AS * logits;
    int PK_AS * cand_i;  float PK_AS * cand_v; // [n_wg]
    int PK_AS * out_token;
    // profiling: [2][4096] ulonglong (timestamp, label) written by WG 0 when tk.prof != 0
    unsigned long long PK_AS * prof;
};

struct PToken {
    int pos;
    int want_head;      // run the output head (argmax / logits)
    int want_logits;    // also store the logits
    int dbg_layer;      // >= 0: stop after this layer and store H to dbg_h (or, with dbg_stop, see below)
    float PK_AS * dbg_h;
    int prof;
    int dbg_stop;       // >= 0 with dbg_layer: stop after phase kind dbg_stop of that layer; G3/Q6: dbg_h = mixer output y (2048), DN: dbg_h = routed + shared * gate (2048)
};

// Phase kinds (also the profile labels): A1 = hyper-connection down projection, A2 = up projection + mix + quantize,
// G* = Gated DeltaNet, Q* = QSA, R = router + shared gate/up, GU / DN = routed expert gate-up / down (+ shared down).
enum PhaseKind {
    K_PLE1, K_PLE2, K_A1A, K_A2A, K_G1, K_G2, K_G3, K_Q1, K_Q2, K_Q3, K_Q4, K_Q5, K_Q6, K_A1F, K_A2F, K_R, K_GU, K_DN,
    K_A1H, K_A2H, K_HEAD, K_FIN, K_MARK0, K_MARK1, K_MARK2, K_MARK3, K_MARK4, K_MARK5, K_MARK6, K_MARK7, K_MARK8, K_COUNT
};
inline const char* phase_name(int k) {
    static const char* n[] = {"ple: key/value gemv", "ple: inject", "hc attn: down", "hc attn: up+mix+quant", "gdn: qkvz/beta gemv+conv",
                              "gdn: step+norm+quant", "gdn: ssm_out gemv", "qsa: q/k/v/idx gemv", "qsa: prep+pool", "qsa: score",
                              "qsa: topk", "qsa: attention", "qsa: o gemv", "hc ffn: down", "hc ffn: up+mix+quant",
                              "moe: router+shared gate/up", "moe: gate/up+swiglu", "moe: down+combine (+shared down)", "head: hc down",
                              "head: hc up+mix+quant", "head: output gemv", "head: argmax", "mark0 (a1: loads)", "mark1 (a1: rms)", "mark2 (a1: quant)", "mark3 (wg0 done)", "mark4 (gu: top8)", "mark5 (gu: table)", "mark6 (dn: quant h)", "mark7 (dn: table)", "mark8 (dn: routed)"};
    return k >= 0 && k < K_COUNT ? n[k] : "?";
}

} // namespace maavo_pk
