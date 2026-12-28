// (standard headers first: the HIP headers define __noinline__, which breaks <chrono> / <format> included after them)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen4/engine/prefill.h"

#include "platform/platform.h"

#include "core/image_ids.h"
#include "models/qwen4/ref/layers.h"
#include "models/qwen4/engine/expert_cache.h"
#include "gpu/device.h"
#include "gpu/prefill_launch.h"

namespace maavo::engine {

using gpu::DeviceBuffer;
using gpu::PfLauncher;
using gpu::WType;
using maavo::model::ModelConfig;

namespace {

constexpr int E = 2048, HC = 4, HD = 8192, NV = 32, CD = 8192, FF = 512;
constexpr int kTop = 512;            // selected pooled blocks per token (idx_top_k / kpool)
constexpr int kSelStride = 528;
constexpr int kRouteKeep = 128;      // routing records reported to the cache policy: the last 128 prompt tokens
constexpr int kHeadRows = 64;        // positions per head sub-chunk when logits of a range are requested

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

// Bump allocator over one device allocation; with base == nullptr it only measures.
struct Arena {
    std::uint8_t* base = nullptr;
    std::size_t off = 0, peak = 0;
    template <class T>
    T* take(std::size_t n) {
        T* r = reinterpret_cast<T*>(base ? base + off : nullptr);
        off += align_up(n * sizeof(T), 256);
        peak = std::max(peak, off);
        return r;
    }
};

const char* gu_name(gpu::MoeKind k) {
    switch (k) {
        case gpu::MoeKind::IQ4XS_Q4K: return "iq4_xs";
        case gpu::MoeKind::Q5K_Q5K: return "q5_k";
        case gpu::MoeKind::IQ2XXS_IQ2XS: return "iq2_xxs";
        case gpu::MoeKind::IQ2XS_IQ2S: return "iq2_xs";
        case gpu::MoeKind::IQ2S_IQ3XXS: return "iq2_s";
        case gpu::MoeKind::IQ3XXS_IQ3S: return "iq3_xxs";
        case gpu::MoeKind::IQ3S_IQ4XS: return "iq3_s";
    }
    return "";
}
const char* dn_name(gpu::MoeKind k) {
    switch (k) {
        case gpu::MoeKind::IQ4XS_Q4K: return "q4_k";
        case gpu::MoeKind::Q5K_Q5K: return "q5_k";
        case gpu::MoeKind::IQ2XXS_IQ2XS: return "iq2_xs";
        case gpu::MoeKind::IQ2XS_IQ2S: return "iq2_s";
        case gpu::MoeKind::IQ2S_IQ3XXS: return "iq3_xxs";
        case gpu::MoeKind::IQ3XXS_IQ3S: return "iq3_s";
        case gpu::MoeKind::IQ3S_IQ4XS: return "iq4_xs";
    }
    return "";
}

} // namespace

struct Prefiller::Impl {
    PrefillBinding b;
    const ModelConfig& cfg;
    int C;
    bool prof;
    hipStream_t st;
    PfLauncher G{"prefill_gemm"}, O{"prefill_ops"};
    std::unique_ptr<PfLauncher> EV;           // engram_var.co (M12.1), loaded only for a Q4_1 engram table or quantized PLE projections
    float eps;
    int n_layer;

    DeviceBuffer scratch, stage_mem;
    hipStream_t cst = nullptr;                // copy stream (staging)
    hipEvent_t ev_copy[2] = {nullptr, nullptr}, ev_used[2] = {nullptr, nullptr};
    int* h_stage_idx = nullptr;               // pinned [n_layer][256]
    int* h_stage_list = nullptr;              // pinned [n_layer][256]: experts copied into the staging buffer, in staging order
    const int *d_stage_idx = nullptr, *d_stage_list = nullptr;   // device-visible addresses of the two
    int* h_rs_n = nullptr;                    // pinned [n_layer]: M6.6a rstage 3: staged experts of the layer (pf_stage_plan writes it and the list into h_stage_list)
    int* d_rs_n = nullptr;
    float* d_H = nullptr;                     // device-visible address of h_H
    std::uint8_t* d_eng = nullptr;           // device-visible address of h_eng
    std::size_t stage_stride = 0;
    bool stage_on = false;
    int stage_blocks = 24;                    // grid of the staging copy kernel (MAAVO_PF_STAGE_BLOCKS)
    bool packed_topk = true, score2 = true;
    bool score_w = true, topk2 = true;        // WMMA indexer scores, histogram top-k (MAAVO_PF_SCORE=fma, MAAVO_PF_TOPK=bit select the M6.1 kernels for A/B tests)
    bool small_tiles = true;                  // 64-row GEMM tiles when 128-row tiles would fill fewer than 200 blocks (MAAVO_PF_SMALLTILE=0: off)
    bool attn_w = true;                       // WMMA attention (MAAVO_PF_ATTN=fma selects the FMA kernel for A/B tests)
    bool hcfuse = true;                       // M6.3: split-K down GEMM and combine fused with the next norm (MAAVO_PF_HCFUSE=0: the M6.2 kernels)
    bool xn_ready = false;                    // xn16 / rs hold the norm of the current H for the next hc_mix (written by pf_combine_norm)
    // M6.4 switches, re-read at the start of every run() (in-process A/B, maavo-run --prefill-ab): logged once per value change
    bool scan2 = true;                        // pf_gdn_scan2: batch loads software-pipelined, bit-identical (MAAVO_PF_SCAN2=0: pf_gdn_scan)
    bool upmix = true;                        // pf_hc_upmix_<up>: hyper-connection up GEMM with the mix as epilogue (MAAVO_PF_UPMIX=0: pf_gemm_<up> + pf_hc_mix)
    bool defer = true;                        // GEMM kernels with deferred dequantisation (<type>d), bit-identical (MAAVO_PF_DEFER=0: the M6.3 main loop)
    bool nskip = true;                        // pf_gemm_<type>n_sk: hyper-connection down GEMM without the WMMAs of the padding columns, bit-identical (MAAVO_PF_NSKIP=0)
    bool sgemmv = true;                       // pf_sgemm_f32v: router F32 GEMM with 16-byte LDS reads, bit-identical (MAAVO_PF_SGEMMV=0: pf_sgemm_f32)
    // M6.5 switches (same rules as the M6.4 ones; MAAVO_PF_M65=0 turns all of them off)
    bool hcx = true;                          // pf_gemm_<type>n_skx: hc down split-K GEMM with the column tiles fastest in the grid, bit-identical (MAAVO_PF_HCX=0: n_sk)
    bool scan3 = true;                        // pf_gdn_scan3_k4: GDN scan with the keys of a state row split over 4 lanes, other summation order (MAAVO_PF_SCAN3=0: pf_gdn_scan2)
    bool attns = true;                        // pf_qsa_attn_q2s: wave-split pair attention, no workgroup barrier in the main loop (MAAVO_PF_ATTNS=0: pf_qsa_attn_q2)
    bool run_grid = true;                     // M9.17: MAAVO_PF_RUNGRID: chunk ends at base + k * G with base = the run's start rounded down to 64 (0: at absolute multiples of G)
    bool gdnc = false;                        // M6.6b: chunked GDN scan pf_gdn_c1 + pf_gdn_c2 (WMMA, 64-position sub-chunks aligned to absolute positions), opt-in with MAAVO_PF_GDNC=1:
                                              // bit-identical only across cuts at multiples of 64, so prefix resumes and prefill() splits elsewhere round differently (M6.6b report)
    // M6.7 switches (MAAVO_PF_M67=0 turns g2d, g2h, g2g, g2n off: the M6.6c kernels; g2x is opt-in on its own). All are bit-identical to the kernels they replace (unit tests).
    bool g2d = true;    // dense quantised / BF16 GEMMs on mainloop2 (pf_gemm_<type>2, 2_s; MAAVO_PF_G2D=0: pf_gemm_<type>, _s)
    bool g2h = true;    // hc up+mix with deferred dequantisation (pf_hc_upmix_<type>d; MAAVO_PF_G2H=0: pf_hc_upmix_<type>)
    bool g2x = false;   // hc down split-K on mainloop2 (pf_gemm_<type>n_skx2), opt-in (MAAVO_PF_G2X=1): faster alone in prefill_perf_dense, slower in the engine
    bool g2g = true;    // MoE gate/up on mainloop2 (pf_moe_gu_<type>2; MAAVO_PF_G2G=0: pf_moe_gu_<type>d)
    bool g2n = true;    // MoE down on mainloop2 (pf_moe_dn_<type>2; MAAVO_PF_G2N=0: pf_moe_dn_<type>d). Slower than _d in prefill_perf_moe (2048 tokens,
                        // synthetic routing) but faster in the engine at 4K..32K (M6.7 report)
    // M6.8 switches (same rules; MAAVO_PF_M68=0 turns all of them off)
    bool router = true;                       // pf_router_topk<TM> (router GEMM + softmax / top-8 / shared gate in one kernel) or pf_router_lg16 + pf_route_w, bit-identical (MAAVO_PF_ROUTER=0: pf_sgemm_f32v + pf_route)
    int router_tm = 0;                        // MAAVO_PF_RTM=32|16: fused kernel with that token tile, 1: pf_router_lg16 + pf_route_w (0: by chunk size: 32 from 1536 tokens, 16 from 900, else 1)
    bool sort2 = true;                        // pf_sort_hist + pf_sort_prefix2 + pf_sort_scatter2: bucketed stable sort, identical outputs (MAAVO_PF_SORT2=0: count + prefix + scatter)
    bool convn = true;                        // pf_gdn_convn: GDN conv with the q / k L2 norm fused, bit-identical (MAAVO_PF_CONVN=0: pf_gdn_conv + pf_gdn_norm)
    bool attnp = true;                        // pf_qsa_attn_q2p / q2p8: q2s with pipelined K loads and less LDS, bit-identical (MAAVO_PF_ATTNP=0: pf_qsa_attn_q2s); needs attns
    std::string env_note;
    float* rs = nullptr;                      // RMS scale of every (token, stream) row of H [T][4]
    int attn_qt = 2;                          // M6.3: tokens per attention block (union of selections): 4, 2, or 1 = per-token pf_qsa_attn_w (MAAVO_PF_ATTN=q4|q2|w|fma)
    unsigned* ub = nullptr;                   // union lists [ceil(C / qt)][qt * 513] and their sizes
    int* nub = nullptr;
    std::uint64_t n_staged = 0, n_zero_copy = 0;
    int gather_threads = 16;                 // MAAVO_PF_GATHER_THREADS
    const std::int32_t* nxt_tokens = nullptr;   // next chunk of the run (for touch_next), history of the run
    int nxt_T = 0, nxt_pos0 = 0;
    const std::vector<std::int32_t>* hist_ref = nullptr;
    double touch_ms = 0;
    double prep_ms = 0;                      // host time of the embedding / engram row gathers (chunk(), before the first launch)
    double enqueue_ms = 0, sync_ms = 0, head_ms = 0;   // M9.3: per call: host time enqueueing the layers, waiting at the end of each chunk, reading logits / argmax
    unsigned long long prep_major = 0, prep_minor = 0, touch_major = 0, touch_minor = 0;   // M9.3: process page faults during the gathers / the page-in
    std::size_t total = 0, stage_bytes = 0;
    std::uint8_t* ext_mem = nullptr;           // defer_mem: the attached memory (scratch, then staging)
    std::size_t ext_bytes = 0;
    // Unless disabled by MAAVO_PF_SHORT_LEND=0, a call that is a whole run of one chunk of at most kShortTokens tokens lays its scratch out for that many tokens and borrows only
    // the top slot rows that it needs. The chunk grid, the kernels and their launch grids, and the staging area (2 x stage_cap experts) are those of the full layout.
    static constexpr int kShortTokens = 1024;
    bool short_lend = true;
    std::optional<bool> short_lend_override;   // engine-local parity tests
    std::size_t short_total = 0;               // scratch bytes of the short layout (0: the configured chunk is not larger than kShortTokens)
    bool lending = false;
    bool fail_gather = false;
    // common
    float *H, *gate32, *z, *inj, *a32, *y, *hist_tmp, *conv_tmp, *emb_dev, *hprev_mid;
    int mid_rows = 0, mid_slot = 0;   // M6.6c: rows of the running chunk before the aligned checkpoint position that lies inside it (0: none) and the ring slot that receives the recurrent state there
    std::uint16_t *xn16, *lo16, *a16, *abf;
    std::uint8_t* eng_dev;
    int* route_log;                // [n_layer][kRouteKeep][8]
    unsigned* bad;                 // [8]
    unsigned long long* eptr;      // [256][3]
    int* head_tok;                 // [kHeadRows]
    int* stage_idx_dev;            // [n_layer][256]: staging slot of an expert of this layer, -1: read through the table
    std::uint8_t* stage_buf = nullptr;   // 2 x stage_cap x stride bytes (separate allocation)
    // union region views (PLE, GDN, QSA, MoE)
    float *Eg, *key, *value, *Gp, *Nn;
    std::uint16_t* Ebf;
    float *qkvz, *ba, *u, *beta, *gdec, *os;
    std::uint16_t* og16;
    std::uint16_t *gc_kh = nullptr, *gc_kt = nullptr, *gc_qh = nullptr, *gc_t = nullptr, *gc_p = nullptr;   // M6.6b chunked GDN scratch (pf_gdn_c1 -> pf_gdn_c2)
    float* gc_g = nullptr;
    float *Qf, *Kp, *Vp, *Ik, *Iq, *Qn, *IQn, *scores;
    std::uint16_t* O16;
    int *sel, *nsel;
    float *rlog, *wts, *sgate, *shg, *shu, *shout;
    std::uint16_t* ypair;   // F16, y / 8, one column pass (M6.3)
    int dn_split = 4;       // column passes of the down projection + combine (env MAAVO_PF_DNSPLIT, 1 / 2 / 4 / 8 / 16)
    int *sort_bh = nullptr, *sort_boff = nullptr;   // M6.8 sort2: per block of 1024 pairs, the expert counts and their exclusive prefix over the blocks
    int *ids, *counts, *offsets, *tile_e, *tile_r0, *tile_cnt, *ntiles, *pair_tok, *slot_pos;
    // M6.6a route-aware staging: tile lists of the experts that are not staged (A) and staged (B), their counts, the staging list of the layer and its length
    int *tA_e, *tA_r0, *tA_cnt, *tB_e, *tB_r0, *tB_cnt, *ntAB, *rs_list, *rs_n;
    int* rs_acc = nullptr;   // [2]: staged experts, routed non-resident experts left to zero-copy (sums over the run)
    int rstage = 1;          // MAAVO_PF_RSTAGE: 0 = stage every non-resident expert one layer ahead (M6.2..M9.3); 1 = route-aware, gate/up split; 2 = route-aware, no split;
                             // 3 = as 1 with DMA copies issued by the host after the plan (experiment: DMA writes into lent slots, see the M6.6a report)
    int rstage_min = 0, rstage_max = 0;   // MAAVO_PF_RSTAGE_MIN / _MAX: chunk sizes (tokens) that use the route-aware path (min 0: stage_min)
    bool rs_used = false;
    bool stage_sdma = false;   // MAAVO_PF_STAGE_SDMA=1: the old path's staging copies by hipMemcpyAsync (experiment, M6.6a item 2)
    std::FILE* touch_f = nullptr;         // MAAVO_PF_TOUCHSTAT=<file>: per chunk and layer, the routed non-resident experts and their token counts (debug, synchronises)
    hipEvent_t ev_plan = nullptr;
    std::uint16_t *h16, *shh16;
    int score_stride = 0, max_tiles = 0;
    // host staging (pinned)
    float* h_H = nullptr;
    std::uint8_t* h_eng = nullptr;
    unsigned* h_bad = nullptr;
    int* h_route = nullptr;
    int* h_tok = nullptr;
    float* h_logits = nullptr;
    DeviceBuffer head_logits;
    int head_rows = 0;
    // profiling
    std::vector<hipEvent_t> events;
    std::vector<std::pair<std::string, int>> marks;
    std::map<std::string, double> phase;
    std::vector<std::string> phase_order;
    std::uint64_t launches_at_start = 0;
    std::function<void(int, int, int, const float*)> tap;
    std::function<bool()> cancel;
    std::function<void(int)> progress;   // M13.1
    std::function<void(int, const float*, int)> chunk_hook;   // M7.1; M6.6c: (position, hidden state of its last row, ring slot of its recurrent state) for a checkpoint taken inside the last chunk, (pos, nullptr, -1) at a chunk end
    std::vector<float> tap_buf;

    Impl(PrefillBinding bb, int chunk, bool profile) : b(std::move(bb)), cfg(*b.cfg), C(chunk), prof(profile), st(b.stream) {
        eps = cfg.rms_eps;
        if (const char* e = std::getenv("MAAVO_PF_HCFUSE")) hcfuse = std::string(e) != "0";
        if (const char* e = std::getenv("MAAVO_PF_DNSPLIT")) { dn_split = std::atoi(e); if (dn_split < 1 || E % (dn_split * 128) != 0) throw std::runtime_error("prefill: MAAVO_PF_DNSPLIT must divide E / 128"); }
        if (const char* e = std::getenv("MAAVO_PF_ATTN")) {
            const std::string v = e;
            attn_w = v != "fma";
            attn_qt = v == "q2" ? 2 : v == "q4" ? 4 : 1;
        }
        if (attn_qt > 1 && b.max_ctx / 4 + 1 >= 32 * 1056)
            throw std::runtime_error("prefill: the multi-token attention kernels support contexts up to 135,000 positions (max_ctx " + std::to_string(b.max_ctx) + "); set MAAVO_PF_ATTN=w for the per-token kernel");
        if (const char* e = std::getenv("MAAVO_PF_SCORE")) score_w = std::string(e) != "fma";
        if (const char* e = std::getenv("MAAVO_PF_TOPK")) topk2 = std::string(e) != "bit";
        if (const char* e = std::getenv("MAAVO_PF_SMALLTILE")) small_tiles = std::string(e) != "0";
        if (const char* e = std::getenv("MAAVO_PF_STAGE_BLOCKS")) stage_blocks = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("MAAVO_PF_GATHER_THREADS")) gather_threads = std::max(1, std::atoi(e));
        n_layer = static_cast<int>(b.layers.size());
        if (C < 1 || C > 8192) throw std::runtime_error("prefill: chunk size " + std::to_string(C) + " outside 1..8192");
        score_stride = b.max_ctx / 4 + 16;
        max_tiles = C * 8 / 128 + 256;
        int n_ple = 0;
        for (const PfLayer& L : b.layers) {
            n_ple += L.has_ple;
            if (!L.gdn && L.kpool != 4) throw std::runtime_error("unsupported: batched prefill needs the indexer pooling ratio 4 (layer has " + std::to_string(L.kpool) + ")");
        }
        if (n_ple > 1) throw std::runtime_error("unsupported: batched prefill supports one PLE block (the model has " + std::to_string(n_ple) + ")");
        if (b.engram_type != 20 && b.engram_type != 3) throw std::runtime_error("unsupported: batched prefill reads IQ4_NL and Q4_1 engram rows (ggml type id " + std::to_string(b.engram_type) + ")");
        for (const PfLayer& L : b.layers) {
            if (!L.has_ple) continue;
            if (L.ple_key.kind == PfLin::F32 || L.ple_key.kind != L.ple_value.kind) throw std::runtime_error("unsupported: batched prefill needs both PLE projections in BF16 or both quantized");
            if (b.engram_type == 3 || L.ple_key.kind == PfLin::Quant) EV = std::make_unique<PfLauncher>("engram_var");
        }
        Arena m;
        layout(m, C);
        total = align_up(m.peak, 256);
        if (b.defer_mem && C > kShortTokens) {
            Arena s;
            layout(s, kShortTokens);
            short_total = align_up(s.peak, 256);
        }
        if (!b.defer_mem) {
            scratch.alloc(total + 4096);
            Arena a;
            a.base = scratch.as<std::uint8_t>();
            layout(a, C);
            MAAVO_HIP(hipMemset(scratch.data(), 0, total));
        }
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_H), std::size_t(C) * HD * 4, hipHostMallocDefault));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_eng), std::size_t(C) * 16 * b.engram_row_bytes, hipHostMallocDefault));
        {
            void* p = nullptr;
            MAAVO_HIP(hipHostGetDevicePointer(&p, h_H, 0));
            d_H = static_cast<float*>(p);
            MAAVO_HIP(hipHostGetDevicePointer(&p, h_eng, 0));
            d_eng = static_cast<std::uint8_t*>(p);
        }
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_bad), 8 * 4, hipHostMallocDefault));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_route), std::size_t(n_layer) * kRouteKeep * 8 * 4, hipHostMallocDefault));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_tok), kHeadRows * 4, hipHostMallocDefault));
        if (b.stage_cap > 0 && b.cache_rng) {
            if (b.geom.size() < static_cast<std::size_t>(n_layer) || b.host_store.size() < static_cast<std::size_t>(n_layer)) throw std::runtime_error("prefill: staging needs the expert store geometry of every layer");
            // M12.1: the expert record size may differ per layer (AD-IQ4_XS: Q5_K layers beside IQ4_XS ones). The two buffers are sized and spaced for the largest record
            // (stage_stride); inside a buffer the records of layer il are b.geom[il].stride apart. With one record size for every layer nothing changes.
            stage_stride = 0;
            for (int il = 0; il < n_layer; ++il) stage_stride = std::max(stage_stride, static_cast<std::size_t>(b.geom[il].stride));
            stage_bytes = std::size_t(2) * b.stage_cap * stage_stride;
            if (!b.defer_mem) {
                stage_mem.alloc(stage_bytes + 4096);
                stage_buf = stage_mem.as<std::uint8_t>();
            }
            {   // lowest priority: the staging copy is PCIe bound and must not take CUs from the compute kernels of the main stream
                int lo_prio = 0, hi_prio = 0;
                MAAVO_HIP(hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
                MAAVO_HIP(hipStreamCreateWithPriority(&cst, hipStreamNonBlocking, lo_prio));
            }
            for (int k = 0; k < 2; ++k) {
                MAAVO_HIP(hipEventCreateWithFlags(&ev_copy[k], hipEventDisableTiming));
                MAAVO_HIP(hipEventCreateWithFlags(&ev_used[k], hipEventDisableTiming));
            MAAVO_HIP(hipEventCreateWithFlags(&ev_plan, hipEventDisableTiming));
            }
            MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_stage_idx), std::size_t(n_layer) * 256 * 4, hipHostMallocDefault));
            MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_stage_list), std::size_t(n_layer) * 256 * 4, hipHostMallocDefault));
            if (b.host_dev.size() < static_cast<std::size_t>(n_layer)) throw std::runtime_error("prefill: staging needs the device-visible address of every layer's expert store");
            void* p = nullptr;
            MAAVO_HIP(hipHostGetDevicePointer(&p, h_stage_idx, 0));
            d_stage_idx = static_cast<const int*>(p);
            MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_rs_n), std::size_t(n_layer) * 4, hipHostMallocDefault));
            MAAVO_HIP(hipHostGetDevicePointer(&p, h_rs_n, 0));
            d_rs_n = static_cast<int*>(p);
            MAAVO_HIP(hipHostGetDevicePointer(&p, h_stage_list, 0));
            d_stage_list = static_cast<const int*>(p);
            stage_on = true;
        }
    }
    ~Impl() {
        (void)hipStreamSynchronize(st);
        if (cst) (void)hipStreamSynchronize(cst);
        for (hipEvent_t e : events) (void)hipEventDestroy(e);
        for (int k = 0; k < 2; ++k) { if (ev_copy[k]) (void)hipEventDestroy(ev_copy[k]); if (ev_used[k]) (void)hipEventDestroy(ev_used[k]); }
        if (ev_plan) (void)hipEventDestroy(ev_plan);
        if (touch_f) std::fclose(touch_f);
        if (cst) (void)hipStreamDestroy(cst);
        if (h_stage_idx) (void)hipHostFree(h_stage_idx);
        if (h_stage_list) (void)hipHostFree(h_stage_list);
        if (h_rs_n) (void)hipHostFree(h_rs_n);
        if (h_H) (void)hipHostFree(h_H);
        if (h_mrope) (void)hipHostFree(h_mrope);
        if (h_eng) (void)hipHostFree(h_eng);
        if (h_bad) (void)hipHostFree(h_bad);
        if (h_route) (void)hipHostFree(h_route);
        if (h_tok) (void)hipHostFree(h_tok);
        if (h_logits) (void)hipHostFree(h_logits);
    }

    // M6.4: switches that may change between runs (paired A/B in one process). Printed to stderr when their combination changes.
    int cut_grid_() const { return C >= 64 ? (C / 64) * 64 : 0; }   // M6.6c: grid of the chunk ends (0: chunks shorter than a sub-chunk, no alignment possible)
    void read_env() {
        auto flag = [](const char* n, bool def) { const char* e = std::getenv(n); return e ? std::string(e) != "0" : def; };
        const bool m64 = flag("MAAVO_PF_M64", true);   // MAAVO_PF_M64=0: every M6.4 mode off by default (the M6.3 kernels; for the paired before / after A/B)
        scan2 = flag("MAAVO_PF_SCAN2", m64);
        upmix = flag("MAAVO_PF_UPMIX", m64);
        sgemmv = flag("MAAVO_PF_SGEMMV", m64);
        defer = flag("MAAVO_PF_DEFER", m64);
        nskip = flag("MAAVO_PF_NSKIP", m64);
        const bool m65 = flag("MAAVO_PF_M65", true);   // MAAVO_PF_M65=0: every M6.5 mode off by default (the M6.4 kernels)
        attns = flag("MAAVO_PF_ATTNS", m65);
        hcx = flag("MAAVO_PF_HCX", m65);
        scan3 = flag("MAAVO_PF_SCAN3", m65);
        rstage = 1;
        if (const char* e = std::getenv("MAAVO_PF_RSTAGE")) rstage = std::atoi(e);
        stage_sdma = flag("MAAVO_PF_STAGE_SDMA", false);
        rstage_min = 0;
        if (const char* e = std::getenv("MAAVO_PF_RSTAGE_MIN")) rstage_min = std::atoi(e);
        rstage_max = 1 << 30;
        if (const char* e = std::getenv("MAAVO_PF_RSTAGE_MAX")) rstage_max = std::atoi(e);
        if (!touch_f) {
            if (const char* e = std::getenv("MAAVO_PF_TOUCHSTAT"); e && *e) {
                touch_f = std::fopen(e, "a");
                if (!touch_f) throw std::runtime_error(std::string("prefill: cannot open MAAVO_PF_TOUCHSTAT file ") + e);
            }
        }
        run_grid = flag("MAAVO_PF_RUNGRID", true);   // M9.17
        gdnc = flag("MAAVO_PF_GDNC", true);   // M6.6c: default on; MAAVO_PF_GDNC=0 selects the per-token scan
        const bool m67 = flag("MAAVO_PF_M67", true);
        g2d = flag("MAAVO_PF_G2D", m67);
        g2h = flag("MAAVO_PF_G2H", m67);
        g2g = flag("MAAVO_PF_G2G", m67);
        g2n = flag("MAAVO_PF_G2N", m67);
        g2x = flag("MAAVO_PF_G2X", false);
        score2 = flag("MAAVO_PF_SCORE2", true);
        packed_topk = flag("MAAVO_PF_PACKED_TOPK", true);
        short_lend = short_lend_override.value_or(flag("MAAVO_PF_SHORT_LEND", true));
        const bool m68 = flag("MAAVO_PF_M68", true);
        router = flag("MAAVO_PF_ROUTER", m68);
        sort2 = flag("MAAVO_PF_SORT2", m68);
        convn = flag("MAAVO_PF_CONVN", m68);
        attnp = flag("MAAVO_PF_ATTNP", m68);
        router_tm = 0;
        if (const char* e = std::getenv("MAAVO_PF_RTM")) router_tm = std::atoi(e);
        if (router_tm != 0 && router_tm != 1 && router_tm != 16 && router_tm != 32) throw std::runtime_error("prefill: MAAVO_PF_RTM must be 1 (sliced + tail kernel), 16 or 32");
        char note[520];
        std::snprintf(note, sizeof note, "prefill M6.4 modes: scan2 %d upmix %d sgemmv %d defer %d nskip %d; M6.5 modes: attns %d hcx %d scan3 %d; M6.6a rstage %d (chunks %d..%d tokens) stage_sdma %d; M6.6b gdnc %d", int(scan2), int(upmix), int(sgemmv), int(defer),
                      int(nskip), int(attns), int(hcx), int(scan3), rstage, rstage_min, rstage_max, int(stage_sdma), int(gdnc));
        std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note), "; M6.7 g2d %d g2h %d g2g %d g2n %d g2x %d", int(g2d), int(g2h), int(g2g), int(g2n), int(g2x));
        std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note), "; M6.8 router %d rtm %d sort2 %d convn %d attnp %d", int(router), router_tm, int(sort2), int(convn), int(attnp && attns));
        std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note), "; packed_topk %d score2 %d", int(topk2 && packed_topk), int(score_w && score2));
        std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note), "; short_lend %d", int(short_lend));
        if (env_note != note) { std::fprintf(stderr, "%s\n", note); env_note = note; }
    }

    // ---- memory layout (spec section 5) --------------------------------------------------------------------------------------------------------------
    // cap: tokens of the largest chunk the buffers hold (C, or kShortTokens for a short call). max_tiles and score_stride do not depend on it.
    void layout(Arena& m, int cap) {
        const std::size_t T = cap;
        H = m.take<float>(T * HD);
        xn16 = m.take<std::uint16_t>(T * HD);
        gate32 = m.take<float>(T * HD);
        z = m.take<float>(std::size_t(4) * T * 272);   // up to 4 split-K partial sums [4][T][272]
        rs = m.take<float>(T * 4);
        lo16 = m.take<std::uint16_t>(T * 256);
        inj = m.take<float>(T * 4);
        a32 = m.take<float>(T * E);
        a16 = m.take<std::uint16_t>(T * E);
        abf = m.take<std::uint16_t>(T * E);
        y = m.take<float>(T * E);
        hist_tmp = m.take<float>(9 * HD);
        conv_tmp = m.take<float>(std::size_t(CD) * 3);
        hprev_mid = m.take<float>(HD);
        emb_dev = b.mtp_hprev ? m.take<float>(T * E) : nullptr;
        eng_dev = m.take<std::uint8_t>(T * 16 * b.engram_row_bytes);   // 72 (IQ4_NL) or 80 (Q4_1, M12.1) bytes per row
        route_log = m.take<int>(std::size_t(n_layer) * kRouteKeep * 8);
        bad = m.take<unsigned>(8);
        eptr = m.take<unsigned long long>(256 * 3);
        head_tok = m.take<int>(kHeadRows);
        stage_idx_dev = m.take<int>(std::size_t(n_layer) * 256);
        rs_acc = m.take<int>(4);
        const std::size_t mark = m.off;
        std::size_t peak = 0;
        auto fin = [&] { peak = std::max(peak, m.off); m.off = mark; };
        {   // PLE
            Eg = m.take<float>(T * E);
            Ebf = m.take<std::uint16_t>(T * E);
            key = m.take<float>(T * HD);
            value = m.take<float>(T * E);
            Gp = m.take<float>(T * HD);
            Nn = m.take<float>(T * HD);
            fin();
        }
        {   // GDN
            qkvz = m.take<float>(T * 12288);
            ba = m.take<float>(T * 64);
            u = m.take<float>(T * CD);
            beta = m.take<float>(T * NV);
            gdec = m.take<float>(T * NV);
            os = m.take<float>(T * 4096);
            og16 = m.take<std::uint16_t>(T * 4096);
            const std::size_t nch = (T + 63 + 63) / 64;   // sub-chunks of 64 positions at any alignment of pos0
            gc_kh = m.take<std::uint16_t>(nch * 16 * 64 * 128);
            gc_kt = m.take<std::uint16_t>(nch * 16 * 64 * 128);
            gc_qh = m.take<std::uint16_t>(nch * 16 * 64 * 128);
            gc_t = m.take<std::uint16_t>(nch * NV * 10 * 256);
            gc_p = m.take<std::uint16_t>(nch * NV * 10 * 256);
            gc_g = m.take<float>(nch * NV * 192);
            fin();
        }
        {   // QSA
            Qf = m.take<float>(T * 8192);
            Kp = m.take<float>(T * 512);
            Vp = m.take<float>(T * 512);
            Ik = m.take<float>(T * 128);
            Iq = m.take<float>(T * 512);
            Qn = m.take<float>(T * 4096);
            IQn = m.take<float>(T * 512);
            scores = m.take<float>(T * score_stride);
            sel = m.take<int>(T * kSelStride);
            nsel = m.take<int>(T);
            ub = m.take<unsigned>(std::size_t(T + 4) * 513);   // ceil(T / qt) tiles of qt * 513 entries
            nub = m.take<int>(T / 2 + 2);
            O16 = m.take<std::uint16_t>(T * 4096);
            fin();
        }
        {   // MoE
            rlog = m.take<float>(T * 256);
            ids = m.take<int>(T * 8);
            wts = m.take<float>(T * 8);
            sgate = m.take<float>(T);
            counts = m.take<int>(256);
            offsets = m.take<int>(257);
            sort_bh = m.take<int>(std::size_t((T * 8 + 1023) / 1024) * 256);
            sort_boff = m.take<int>(std::size_t((T * 8 + 1023) / 1024) * 256);
            tile_e = m.take<int>(max_tiles);
            tile_r0 = m.take<int>(max_tiles);
            tile_cnt = m.take<int>(max_tiles);
            ntiles = m.take<int>(1);
            tA_e = m.take<int>(max_tiles);
            tA_r0 = m.take<int>(max_tiles);
            tA_cnt = m.take<int>(max_tiles);
            tB_e = m.take<int>(max_tiles);
            tB_r0 = m.take<int>(max_tiles);
            tB_cnt = m.take<int>(max_tiles);
            ntAB = m.take<int>(2);
            rs_list = m.take<int>(256);
            rs_n = m.take<int>(1);
            pair_tok = m.take<int>(T * 8);
            slot_pos = m.take<int>(T * 8);
            h16 = m.take<std::uint16_t>(T * 8 * FF);
            ypair = m.take<std::uint16_t>(std::size_t(T) * 8 * (E / dn_split));
            shg = m.take<float>(T * FF);
            shu = m.take<float>(T * FF);
            shh16 = m.take<std::uint16_t>(T * FF);
            shout = m.take<float>(T * E);
            fin();
        }
        m.off = mark + align_up(peak - mark, 256);
        m.peak = std::max(m.peak, m.off);
    }

    // defer_mem: points every buffer into the memory at `base`: the scratch of a layout for `cap` tokens (`bytes` = its size), then the staging area
    void place(std::uint8_t* base, int cap, std::size_t bytes) {
        Arena a;
        a.base = base;
        layout(a, cap);
        if (stage_bytes) stage_buf = base + bytes;
    }
    // Slot rows a short call borrows; 0: it gains nothing over the full block (or the short layout is unavailable)
    int short_rows() const {
        if (!short_total || !b.cache) return 0;
        const std::size_t pitch = b.cache->layer_info(0).pitch;
        const std::size_t rows = (short_total + stage_bytes + pitch - 1) / pitch;
        return rows < static_cast<std::size_t>(b.cache->lend_slots()) ? static_cast<int>(rows) : 0;
    }
    // The top `rows` rows of the attached block, which is what ExpertCache::lend(rows) hands out. The block must be the cache's current lendable block: KV growth and reset() move it and
    // attach() it again; anything else would put the scratch on live expert slots or on KV rows.
    std::uint8_t* short_base(int rows) const {
        const ExpertCacheLayer& L = b.cache->layer_info(0);
        const std::uint8_t* top = L.arena_base + std::size_t(b.cache->active_slots()) * L.pitch;
        if (ext_mem + ext_bytes != top || ext_bytes != std::size_t(b.cache->lend_slots()) * L.pitch)
            throw std::logic_error("prefill: the attached memory is not the lendable block of the expert cache");
        return ext_mem + (ext_bytes - std::size_t(rows) * L.pitch);
    }

    // ---- profiling -------------------------------------------------------------------------------------------------------------------------------------
    void tick(const char* label) {
        if (!prof) return;
        const std::size_t i = marks.size();
        if (i >= events.size()) { hipEvent_t e; MAAVO_HIP(hipEventCreate(&e)); events.push_back(e); }
        MAAVO_HIP(hipEventRecord(events[i], st));
        marks.emplace_back(label, 0);
    }
    void collect() {
        if (!prof || marks.size() < 2) { marks.clear(); return; }
        for (std::size_t i = 1; i < marks.size(); ++i) {
            float ms = 0;
            MAAVO_HIP(hipEventElapsedTime(&ms, events[i - 1], events[i]));
            auto it = phase.find(marks[i].first);
            if (it == phase.end()) { phase_order.push_back(marks[i].first); phase[marks[i].first] = 0; }
            phase[marks[i].first] += ms;
        }
        marks.clear();
    }

    // ---- building blocks ---------------------------------------------------------------------------------------------------------------------------------
    template <class... A>
    void lo(const char* k, dim3 grid, unsigned block, A... a) { O.launch(k, grid, block, st, a...); }

    // ---- images (M11.3b) -----------------------------------------------------------------------------------------------------------------------------------
    PrefillImages* img = nullptr;             // of the running call; null: no image in the sequence
    bool mrope_on = false;                    // the running chunk holds or follows an image: its rotary positions come from the table
    std::unique_ptr<PfLauncher> OI;           // prefill_image.co, loaded with the first image
    DeviceBuffer mrope;                       // [C + 3][3] int: positions (t, h, w) of the ranks from pos0 & ~3 (first member of the first pooled block) to the end of the chunk
    int* h_mrope = nullptr;
    int kvg_limit = 0;

    const ImageSpan* image_at(int pos) const {
        if (img) for (const ImageSpan& s : img->spans) if (pos >= s.first && pos < s.end()) return &s;
        return nullptr;
    }
    const float* image_row(int pos) const {
        const ImageSpan* s = image_at(pos);
        const auto& r = s ? img->rows.at(static_cast<std::size_t>(s - img->spans.data())) : nullptr;
        if (!r) throw std::runtime_error("prefill: no image rows for position " + std::to_string(pos));
        return r->data() + std::size_t(pos - s->first) * E;
    }
    // Positions of the chunk [pos0, pos0 + T) for pf_qsa_prep / pf_qsa_pool
    void load_positions(int T, int pos0) {
        mrope_on = img && !img->spans.empty() && img->spans.front().first < pos0 + T;
        if (!mrope_on) return;
        const std::size_t bytes = (std::size_t(C) + 3) * 12;
        if (!OI) {
            OI = std::make_unique<PfLauncher>("prefill_image");
            gpu::kv_guard_set_limit(OI->module(), kvg_limit);
            mrope.alloc(bytes);
            MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_mrope), bytes, hipHostMallocDefault));
        }
        const int r0 = pos0 & ~3;
        for (int r = r0; r < pos0 + T; ++r) {
            const RopePos p = rope_position(img->spans, r);
            int* o = h_mrope + std::size_t(r - r0) * 3;
            o[0] = p.t; o[1] = p.h; o[2] = p.w;
        }
        MAAVO_HIP(hipMemcpyAsync(mrope.data(), h_mrope, std::size_t(pos0 + T - r0) * 12, hipMemcpyHostToDevice, st));
    }
    // K / V / indexer rows of the chunk and the pooled keys of the blocks it completes. kv_only: the MTP cache fill
    void qsa_prep(const PfLayer& L, int T, int pos0, int kv_only) {
        const int nrot = static_cast<int>(cfg.n_rot);
        const int bl0 = pos0 / 4, bl1 = (pos0 + T) / 4;
        auto run = [&](const PfLauncher& P, auto... pos) {
            P.launch("pf_qsa_prep", dim3(23, T), 256, st, static_cast<const float*>(Qf), static_cast<const float*>(Kp), static_cast<const float*>(Vp), static_cast<const float*>(Ik),
                     static_cast<const float*>(Iq), L.q_norm, L.k_norm, L.idx_q_norm, Qn, IQn, L.Kc, L.Vc, L.idxraw, pos0, b.theta_scale, nrot, eps, kv_only, L.Ks, L.Vs, static_cast<int>(b.kv_i8), pos...);
            if (bl1 > bl0) P.launch("pf_qsa_pool", dim3(bl1 - bl0), 128, st, static_cast<const void*>(L.idxraw), L.pooled, L.idx_k_norm, bl0, b.theta_scale, nrot, eps, pos...);
        };
        if (mrope_on) run(*OI, static_cast<const int*>(mrope.as<int>()), pos0 & ~3);
        else run(O);
    }

    // M6.4: kernel name suffix of the deferred dequantisation variant of a dense GEMM: none, the Q5_K / Q8_0 / Q6_K variants were slower in prefill_perf_dense
    const char* dsuf(WType) const { return ""; }

    // C[T][l.rows] = A[T][l.cols] x W^T
    void gemm(const PfLin& l, const void* A, int lda, int M, float* Cm, int ldc) {
        switch (l.kind) {
            case PfLin::Quant: {
                const bool small = small_tiles && ((M + 127) / 128) * ((l.rows + 127) / 128) < 200;
                const std::string k = std::string("pf_gemm_") + gpu::wtype_info(l.wt).name + (g2d ? "2" : dsuf(l.wt)) + (small ? "_s" : "");
                G.launch(k.c_str(), dim3((M + (small ? 63 : 127)) / (small ? 64 : 128), (l.rows + 127) / 128), 256, st, A, lda, l.w, M, l.rows, l.cols, Cm, ldc);
                break;
            }
            case PfLin::BF16: {
                const bool small = small_tiles && ((M + 127) / 128) * ((l.rows + 127) / 128) < 200;
                G.launch(g2d ? (small ? "pf_gemm_bf162_s" : "pf_gemm_bf162") : (small ? "pf_gemm_bf16_s" : "pf_gemm_bf16"), dim3((M + (small ? 63 : 127)) / (small ? 64 : 128), (l.rows + 127) / 128), 256, st, A, lda, l.w, M, l.rows, l.cols, Cm, ldc);
                break;
            }
            case PfLin::F32:
                if (lda != l.cols) throw std::logic_error("prefill: F32 GEMM needs a dense A");
                G.launch(sgemmv && l.cols % 32 == 0 ? "pf_sgemm_f32v" : "pf_sgemm_f32", dim3((M + 63) / 64, (l.rows + 63) / 64), 256, st, A, l.w, M, l.rows, l.cols, Cm, ldc);
                break;
        }
    }

    // a = hyper-connection mix of the rows Hs[T][8192]; inj [T][4] when the down projection has inject rows. abf may be null.
    void hc_mix(const PfHc& w, const float* Hs, int T, std::uint16_t* a16_, std::uint16_t* abf_) {
        if (!xn_ready) {
            lo("pf_hc_norm", dim3((T * HC + 7) / 8), 256, Hs, w.norm, xn16, eps, T * HC, rs);
            tick("hc norm");
        }
        xn_ready = false;
        const bool sk = hcfuse && w.down.kind == PfLin::Quant && w.down.cols % 1024 == 0;
        const unsigned long long pstride = static_cast<unsigned long long>(T) * 272;
        if (sk) {   // split-K: 4 slices of K / 4 (the 260-column GEMM alone fills fewer than 100 tiles)
            const bool nq = nskip && (w.down.wt == WType::Q8_0 || w.down.wt == WType::Q5_K), x = nq && hcx;
            const std::string k = std::string("pf_gemm_") + gpu::wtype_info(w.down.wt).name + (nq ? "n" : "") + (x ? (g2x ? "_skx2" : "_skx") : "_sk");
            const dim3 grid = x ? dim3((w.down.rows + 127) / 128, (T + 63) / 64, 4) : dim3((T + 63) / 64, (w.down.rows + 127) / 128, 4);
            G.launch(k.c_str(), grid, 256, st, static_cast<const void*>(xn16), HD, w.down.w, T, w.down.rows, w.down.cols, z, 272, w.down.cols / 4, pstride);
        } else {
            gemm(w.down, xn16, HD, T, z, 272);
        }
        tick("hc down gemm");
        lo("pf_hc_lo", dim3(T), 256, static_cast<const float*>(z), 272, w.down.rows, lo16, inj, sk ? 4 : 1, pstride);
        if (upmix && w.up.kind == PfLin::Quant && w.up.cols == 256 && w.up.rows == HD && (w.up.wt == WType::Q6_K || w.up.wt == WType::Q8_0 || w.up.wt == WType::Q5_K)) {
            const std::string k = std::string("pf_hc_upmix_") + gpu::wtype_info(w.up.wt).name + (g2h ? "d" : "");
            G.launch(k.c_str(), dim3(E / 32, (T + 127) / 128), 256, st, static_cast<const void*>(lo16), w.up.w, T, Hs, w.norm, static_cast<const float*>(rs), a32, a16_, abf_);
            tick("hc up+mix");
            return;
        }
        gemm(w.up, lo16, 256, T, gate32, HD);
        tick("hc up gemm");
        lo("pf_hc_mix", dim3(T), 256, Hs, w.norm, static_cast<const float*>(gate32), eps, a32, a16_, abf_);
        tick("hc mix out");
    }

    int slot(long p) const { return b.ring == 1 ? 0 : static_cast<int>(((p % b.ring) + b.ring) % b.ring); }

    void ple_layer(const PfLayer& L, int T, int pos0) {
        const std::size_t hist_slot = std::size_t(9) * HD;
        float* hin = b.ple_hist + slot(pos0 - 1) * hist_slot;
        float* hout = b.ple_hist + slot(pos0 + T - 1) * hist_slot;
        MAAVO_HIP(hipMemcpyAsync(hist_tmp, hin, hist_slot * 4, hipMemcpyDeviceToDevice, st));
        // Ebf: the engram values as the A operand of the key / value GEMMs: BF16 for BF16 weights, F16 for quantized ones (M12.1; engram_var.co, loaded only for such files)
        const bool pq = L.ple_key.kind == PfLin::Quant;
        const std::uint8_t* er = eng_dev;
        const int erb = static_cast<int>(b.engram_row_bytes);
        if (b.engram_type == 3) EV->launch("pf_engram_deq_q4_1", dim3(T * 8), 256, st, er, erb, Eg, Ebf, pq ? 1 : 0);
        else if (pq) EV->launch("pf_engram_deq_f16", dim3(T * 8), 256, st, er, erb, Eg, Ebf);
        else lo("pf_engram_deq", dim3(T * 8), 256, er, erb, Eg, Ebf);
        gemm(L.ple_key, Ebf, E, T, key, HD);
        gemm(L.ple_value, Ebf, E, T, value, E);
        lo("pf_ple_gate", dim3(T * HC), 256, static_cast<const float*>(key), static_cast<const float*>(value), static_cast<const float*>(H), L.ple_nk, L.ple_nq, L.ple_nc, eps, Gp, Nn);
        lo("pf_ple_conv", dim3(HD / 256, T), 256, H, static_cast<const float*>(Gp), static_cast<const float*>(Nn), static_cast<const float*>(hist_tmp), L.ple_conv);
        lo("pf_ple_hist", dim3(HD / 256, 9), 256, static_cast<const float*>(Nn), static_cast<const float*>(hist_tmp), hout, T);
        if (mid_rows > 0) lo("pf_ple_hist", dim3(HD / 256, 9), 256, static_cast<const float*>(Nn), static_cast<const float*>(hist_tmp), b.ple_hist + std::size_t(mid_slot) * hist_slot, mid_rows);
        tick("ple");
    }

    void gdn_layer(const PfLayer& L, int T, int pos0) {
        const std::size_t sS = std::size_t(NV) * 128 * 128, sC = std::size_t(CD) * 3;
        float* S_in = L.gdn_S + slot(pos0 - 1) * sS;
        float* S_out = L.gdn_S + slot(pos0 + T - 1) * sS;
        float* c_in = L.gdn_conv + slot(pos0 - 1) * sC;
        float* c_out = L.gdn_conv + slot(pos0 + T - 1) * sC;
        gemm(L.qkvz, a16, E, T, qkvz, 12288);
        gemm(L.beta_alpha, a16, E, T, ba, 64);
        tick("gdn gemm in");
        MAAVO_HIP(hipMemcpyAsync(conv_tmp, c_in, sC * 4, hipMemcpyDeviceToDevice, st));
        if (convn)
            lo("pf_gdn_convn", dim3(CD / 256, T), 256, static_cast<const float*>(qkvz), L.conv1d, static_cast<const float*>(conv_tmp), c_out, u, static_cast<const float*>(ba), L.dt, L.A,
               beta, gdec, T, eps);
        else
            lo("pf_gdn_conv", dim3(CD / 256, T), 256, static_cast<const float*>(qkvz), L.conv1d, static_cast<const float*>(conv_tmp), c_out, u, static_cast<const float*>(ba), L.dt, L.A,
               beta, gdec, T);
        if (mid_rows > 0) lo("pf_gdn_convstate", dim3(CD / 256), 256, static_cast<const float*>(qkvz), static_cast<const float*>(conv_tmp), L.gdn_conv + std::size_t(mid_slot) * sC, mid_rows);
        if (!convn) lo("pf_gdn_norm", dim3(T * 32), 128, u, eps);
        tick("gdn conv+norm");
        if (gdnc) {   // M6.6b: sub-chunk c covers the positions pos0 - a0 + 64 c .. + 63 (a0 = pos0 mod 64: padding rows in front of the first)
            const int a0 = pos0 & 63, nch = (a0 + T + 63) >> 6;
            lo("pf_gdn_c1", dim3(16, nch), 256, static_cast<const float*>(u), static_cast<const float*>(beta), static_cast<const float*>(gdec), T, a0, gc_kh, gc_kt, gc_qh, gc_t, gc_p, gc_g);
            lo("pf_gdn_c2", dim3(NV * 4), 128, static_cast<const float*>(u), static_cast<const std::uint16_t*>(gc_kh), static_cast<const std::uint16_t*>(gc_kt), static_cast<const std::uint16_t*>(gc_qh),
               static_cast<const std::uint16_t*>(gc_t), static_cast<const std::uint16_t*>(gc_p), static_cast<const float*>(gc_g), static_cast<const float*>(S_in), S_out, os, T, a0, nch,
               mid_rows > 0 ? L.gdn_S + std::size_t(mid_slot) * sS : nullptr, mid_rows > 0 ? (a0 + mid_rows - 1) >> 6 : -1);
        } else if (scan3)
            lo("pf_gdn_scan3_k4", dim3(64), 256, static_cast<const float*>(u), static_cast<const float*>(beta), static_cast<const float*>(gdec), static_cast<const float*>(S_in), S_out, os, T);
        else
            lo(scan2 ? "pf_gdn_scan2" : "pf_gdn_scan", dim3(64), 128, static_cast<const float*>(u), static_cast<const float*>(beta), static_cast<const float*>(gdec), static_cast<const float*>(S_in), S_out, os, T);
        tick("gdn scan");
        lo("pf_gdn_out", dim3(T * 32), 128, static_cast<const float*>(os), static_cast<const float*>(qkvz), L.ssm_norm, eps, og16);
        gemm(L.ssm_out, og16, 4096, T, y, E);
        tick("gdn gemm out");
    }

    void qsa_layer(const PfLayer& L, int T, int pos0) {
        gemm(L.q, a16, E, T, Qf, 8192);
        gemm(L.k, a16, E, T, Kp, 512);
        gemm(L.v, a16, E, T, Vp, 512);
        gemm(L.idx_k, abf, E, T, Ik, 128);
        gemm(L.idx_q, abf, E, T, Iq, 512);
        tick("qsa gemm in");
        qsa_prep(L, T, pos0, 0);
        tick("qsa prep+pool");
        if ((pos0 + T) / 4 > kTop) {
            const int nbmax = (pos0 + T) / 4;
            if (score_w) {
                const int tile = score2 ? 256 : 128;
                lo(score2 ? "pf_qsa_score_w2" : "pf_qsa_score_w", dim3((nbmax + tile - 1) / tile, (T + 15) / 16), 256,
                   static_cast<const float*>(IQn), static_cast<const void*>(L.pooled), scores, score_stride, pos0, kTop, T);
            } else lo("pf_qsa_score", dim3((nbmax + 7) / 8, T), 256, static_cast<const float*>(IQn), static_cast<const void*>(L.pooled), scores, score_stride, pos0, kTop);
        }
        tick("qsa score");
        lo(!topk2 ? "pf_qsa_topk" : packed_topk ? "pf_qsa_topk3" : "pf_qsa_topk2", dim3(T), 1024, static_cast<const float*>(scores), score_stride, pos0, kTop, sel, kSelStride, nsel);
        tick("qsa topk");
        {   // M10.1 debug (MAAVO_M101_SEL=file, off by default): the selected pooled blocks of every token of this chunk, per QSA layer, for the decode-churn study.
            // Record: int32 layer, pos0, T, then per token int32 nsel and nsel x int32 block ids (the topk order, unsorted). The file is appended; every record is flushed.
            static std::FILE* m101_f = [] { const char* pth = std::getenv("MAAVO_M101_SEL"); return (pth && *pth) ? std::fopen(pth, "wb") : static_cast<std::FILE*>(nullptr); }();
            if (m101_f && (pos0 + T) / 4 > kTop) {
                MAAVO_HIP(hipStreamSynchronize(st));
                std::vector<int> hs(std::size_t(T) * kSelStride), hn(T);
                MAAVO_HIP(hipMemcpy(hs.data(), sel, hs.size() * 4, hipMemcpyDeviceToHost));
                MAAVO_HIP(hipMemcpy(hn.data(), nsel, T * 4, hipMemcpyDeviceToHost));
                const std::int32_t hdr[3] = {static_cast<std::int32_t>(&L - &b.layers[0]), pos0, T};
                std::fwrite(hdr, 4, 3, m101_f);
                for (int t = 0; t < T; ++t) {
                    std::fwrite(&hn[t], 4, 1, m101_f);
                    std::fwrite(hs.data() + std::size_t(t) * kSelStride, 4, hn[t], m101_f);
                }
                std::fflush(m101_f);
            }
        }
        if (std::getenv("MAAVO_PF_SELSTAT") && pos0 >= 12000 && (pos0 + T) / 4 > kTop) {   // debug: overlap of the selected blocks of consecutive tokens
            MAAVO_HIP(hipStreamSynchronize(st));
            std::vector<int> hs(std::size_t(T) * kSelStride), hn(T);
            MAAVO_HIP(hipMemcpy(hs.data(), sel, hs.size() * 4, hipMemcpyDeviceToHost));
            MAAVO_HIP(hipMemcpy(hn.data(), nsel, T * 4, hipMemcpyDeviceToHost));
            for (int G : {4, 8, 16, 32}) {
                double sum = 0; int cnt = 0;
                for (int t0 = 0; t0 + G <= T; t0 += G) {
                    std::vector<int> all;
                    for (int t = t0; t < t0 + G; ++t) all.insert(all.end(), hs.begin() + std::size_t(t) * kSelStride, hs.begin() + std::size_t(t) * kSelStride + hn[t]);
                    std::sort(all.begin(), all.end());
                    all.erase(std::unique(all.begin(), all.end()), all.end());
                    sum += double(all.size()) / hn[t0]; ++cnt;
                }
                std::fprintf(stderr, "selstat pos0 %d G=%d: mean union / own-count %.3f (nsel[0]=%d)\n", pos0, G, sum / cnt, hn[0]);
            }
        }
        if (attn_qt > 1) {
            const int ntile = (T + attn_qt - 1) / attn_qt, ubs = attn_qt * 513;
            const char* ku = attn_qt == 2 ? "pf_qsa_union_q2" : "pf_qsa_union_q4";
            const char* ka = attn_qt == 2 ? (attns ? (attnp ? (b.kv_i8 ? "pf_qsa_attn_q2p8" : "pf_qsa_attn_q2p") : "pf_qsa_attn_q2s") : "pf_qsa_attn_q2") : "pf_qsa_attn_q4";
            lo(ku, dim3(ntile), 256, static_cast<const int*>(sel), kSelStride, static_cast<const int*>(nsel), T, pos0, ub, ubs, nub);
            lo(ka, dim3(ntile, 2), 256, static_cast<const float*>(Qn), static_cast<const float*>(Qf), static_cast<const void*>(L.Kc), static_cast<const void*>(L.Vc), static_cast<const unsigned*>(ub), ubs,
               static_cast<const int*>(nub), O16, T, pos0, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), static_cast<const void*>(L.Ks), static_cast<const void*>(L.Vs), static_cast<int>(b.kv_i8));
        } else
            lo(attn_w ? "pf_qsa_attn_w" : "pf_qsa_attn", dim3(T, 2), 256, static_cast<const float*>(Qn), static_cast<const float*>(Qf), static_cast<const void*>(L.Kc), static_cast<const void*>(L.Vc),
               static_cast<const int*>(sel), kSelStride, static_cast<const int*>(nsel), O16, pos0, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), static_cast<const void*>(L.Ks),
               static_cast<const void*>(L.Vs), static_cast<int>(b.kv_i8));
        tick("qsa attn");
        gemm(L.o, O16, 4096, T, y, E);
        tick("qsa gemm out");
    }

    // Copies the experts of layer il that are not resident in the VRAM slots (policy view now) into staging buffer il % 2 on the copy stream. The copy waits until the
    // kernels of layer il - 2 (the previous users of that buffer) are done; the main stream waits for the copy before it resolves the layer's expert pointers.
    // M6.6a: route_for(T): the chunk stages only the non-resident experts it routes to, after the router of each layer (pf_stage_plan); staging_for(T): the old path
    // (every non-resident expert, one layer ahead).
    bool route_for(int T) const { return stage_on && b.cache && rstage > 0 && T >= (rstage_min > 0 ? rstage_min : std::max(1, b.stage_min)) && T <= rstage_max; }
    // M6.13b: the route-aware copy of layer il starts only after every kernel of layer il - 1 (ev_plan), so it never writes under a reader and the two halves of the area are one
    // buffer of 2 x stage_cap experts. The old path copies one layer ahead and needs the halves.
    int route_cap() const { return std::min(256, 2 * b.stage_cap); }
    std::uint8_t* stage_at(int il, bool route) const { return stage_buf + (route ? 0 : std::size_t(il & 1) * b.stage_cap * stage_stride); }
    bool staging_for(int T) const { return stage_on && b.cache && T >= std::max(1, b.stage_min) && !route_for(T); }
    void prefetch(int il, int T) {
        if (!staging_for(T) || il >= n_layer) return;
        const int buf = il & 1;
        MAAVO_HIP(hipStreamWaitEvent(cst, ev_used[buf], 0));
        int* idx = h_stage_idx + std::size_t(il) * 256;
        int* list = h_stage_list + std::size_t(il) * 256;
        const ExpertGeom& g = b.geom[il];
        int k = 0;
        for (int e = 0; e < 256; ++e) {
            if (b.cache->resident(il, e) || k >= b.stage_cap) {
                idx[e] = -1;
                if (!b.cache->resident(il, e)) ++n_zero_copy;
                continue;
            }
            idx[e] = k;
            list[k] = e;
            ++k;
        }
        n_staged += k;
        // shader copies on the copy stream (the staging buffers are lent expert cache slots: shader writes only, as for every slot refill)
        if (k > 0 && stage_sdma) {   // M6.6a experiment (MAAVO_PF_STAGE_SDMA=1): hipMemcpyAsync H2D per run of consecutive experts (DMA writes into lent slots: NOT the cache's shader-only rule)
            for (int i = 0; i < k;) {
                int j = i + 1;
                while (j < k && list[j] == list[j - 1] + 1) ++j;
                MAAVO_HIP(hipMemcpyAsync(stage_buf + std::size_t(buf) * b.stage_cap * stage_stride + std::size_t(i) * g.stride, b.host_store[il] + std::size_t(list[i]) * g.stride,
                                         std::size_t(j - i) * g.stride, hipMemcpyHostToDevice, cst));
                i = j;
            }
        } else if (k > 0)
            O.launch("pf_stage_gather", dim3(stage_blocks), 256, cst, stage_buf + std::size_t(buf) * b.stage_cap * stage_stride, b.host_dev[il], static_cast<const int*>(d_stage_list + std::size_t(il) * 256),
                     static_cast<unsigned long long>(g.stride), static_cast<unsigned long long>(g.off[2] + g.len[2]), k);
        O.launch("pf_copy_rows", dim3(1, 1), 256, cst, reinterpret_cast<std::uint8_t*>(stage_idx_dev + std::size_t(il) * 256), reinterpret_cast<const std::uint8_t*>(d_stage_idx + std::size_t(il) * 256),
                 1024ull, 1024ull, 1024ull);
        MAAVO_HIP(hipEventRecord(ev_copy[buf], cst));
    }

    // M6.6a counter (MAAVO_PF_TOUCHSTAT): after the sort of layer il, the experts the chunk routes to that are not resident in the policy's view, with their token counts.
    // One line per (chunk, layer): T pos0 il routed nonres_routed nonres_all  then the token counts of the routed non-resident experts. Synchronises the stream (debug only).
    void touch_stat(int il, int T, int pos0) {
        MAAVO_HIP(hipStreamSynchronize(st));
        int hc[256];
        MAAVO_HIP(hipMemcpy(hc, counts, 256 * 4, hipMemcpyDeviceToHost));
        int routed = 0, nr = 0, nall = 0;
        std::string toks;
        for (int e = 0; e < 256; ++e) {
            const bool res = b.cache->resident(il, e);
            if (!res) ++nall;
            if (hc[e] <= 0) continue;
            ++routed;
            if (!res) { ++nr; toks += ' '; toks += std::to_string(hc[e]); }
        }
        std::fprintf(touch_f, "%d %d %d %d %d %d%s\n", T, pos0, il, routed, nr, nall, toks.c_str());
    }

    void moe_layer(const PfLayer& L, int il, int T, int pos0, bool last_chunk) {
        const int NP = T * 8;
        const bool rt = router && L.router.kind == PfLin::F32 && L.router.rows == 256 && L.router.cols == E;
        if (rt) {   // M6.8 (bit-identical): long chunks: router GEMM and tail in one kernel; short chunks: 4 expert slices per token tile, then the tail per wave
            const int tm = router_tm ? router_tm : (T >= 1536 ? 32 : T >= 900 ? 16 : 1);
            if (tm == 1) {
                lo("pf_router_lg16", dim3((T + 15) / 16, 4), 256, static_cast<const float*>(a32), static_cast<const float*>(L.router.w), T, rlog);
                tick("moe router gemm");
                lo("pf_route_w", dim3((T + 7) / 8), 256, static_cast<const float*>(rlog), L.shexp_gate, static_cast<const float*>(a32), T, ids, wts, sgate);
            } else {
                lo(tm == 32 ? "pf_router_topk32" : "pf_router_topk16", dim3((T + tm - 1) / tm), 256, static_cast<const float*>(a32), static_cast<const float*>(L.router.w), L.shexp_gate, T, ids, wts,
                   sgate, static_cast<float*>(nullptr));
                tick("moe router gemm");
            }
        } else {
            gemm(L.router, a32, E, T, rlog, 256);
            tick("moe router gemm");
            lo("pf_route", dim3(T), 256, static_cast<const float*>(rlog), L.shexp_gate, static_cast<const float*>(a32), ids, wts, sgate);
        }
        {   // routing records: ids of the last <= 128 tokens of this chunk, ring-indexed by absolute position
            const int m = std::min(T, kRouteKeep);
            for (int p = pos0 + T - m; p < pos0 + T;) {
                const int s = p % kRouteKeep, run = std::min(pos0 + T - p, kRouteKeep - s);
                MAAVO_HIP(hipMemcpyAsync(route_log + (std::size_t(il) * kRouteKeep + s) * 8, ids + std::size_t(p - pos0) * 8, std::size_t(run) * 8 * 4, hipMemcpyDeviceToDevice, st));
                p += run;
            }
        }
        (void)last_chunk;
        tick("moe route");
        if (sort2) {   // M6.8: bucketed stable sort (same outputs)
            const int nb = (NP + 1023) / 1024;
            lo("pf_sort_hist", dim3(nb), 256, static_cast<const int*>(ids), NP, sort_bh);
            lo("pf_sort_prefix2", dim3(1), 256, static_cast<const int*>(sort_bh), nb, counts, sort_boff, offsets, tile_e, tile_r0, tile_cnt, ntiles);
            lo("pf_sort_scatter2", dim3(nb), 256, static_cast<const int*>(ids), NP, static_cast<const int*>(offsets), static_cast<const int*>(sort_boff), pair_tok, slot_pos);
        } else {
            MAAVO_HIP(hipMemsetAsync(counts, 0, 256 * 4, st));
            lo("pf_sort_count", dim3((NP + 255) / 256), 256, static_cast<const int*>(ids), NP, counts);
            lo("pf_sort_prefix", dim3(1), 256, static_cast<const int*>(counts), offsets, tile_e, tile_r0, tile_cnt, ntiles);
            lo("pf_sort_scatter", dim3(256), 256, static_cast<const int*>(ids), NP, static_cast<const int*>(offsets), pair_tok, slot_pos);
        }
        if (touch_f && b.cache) touch_stat(il, T, pos0);
        const bool staged = staging_for(T), rs = route_for(T);
        if (staged) MAAVO_HIP(hipStreamWaitEvent(st, ev_copy[il & 1], 0));
        const ExpertGeom* gm = b.geom.empty() ? nullptr : &b.geom[il];
        const void* rng_il = b.cache_rng ? static_cast<const std::uint8_t*>(b.cache_rng) + std::size_t(il) * 64 : nullptr;
        if (rs) {   // M6.6a: list the routed non-resident experts on the device, copy exactly those on the copy stream while the rest of the layer's MoE starts
            // rstage 3: the list goes to pinned host memory; the host issues DMA copies (hipMemcpyAsync) once the plan is done (below, after the not-staged work is enqueued)
            int* lst = rstage == 3 ? const_cast<int*>(d_stage_list) + std::size_t(il) * 256 : rs_list;
            int* nl = rstage == 3 ? d_rs_n + il : rs_n;
            lo("pf_stage_plan", dim3(1), 256, L.experts, rng_il, static_cast<const int*>(counts), static_cast<const int*>(offsets), route_cap(), stage_idx_dev + std::size_t(il) * 256,
               lst, nl, tA_e, tA_r0, tA_cnt, tB_e, tB_r0, tB_cnt, ntAB, rs_acc);
            MAAVO_HIP(hipEventRecord(ev_plan, st));
            if (rstage != 3) {
                MAAVO_HIP(hipStreamWaitEvent(cst, ev_plan, 0));
                O.launch("pf_stage_gather_n", dim3(stage_blocks), 256, cst, stage_at(il, true), b.host_dev[il], static_cast<const int*>(rs_list),
                         static_cast<unsigned long long>(gm->stride), static_cast<unsigned long long>(gm->off[2] + gm->len[2]), static_cast<const int*>(rs_n));
                if (fail_gather) {
                    fail_gather = false;
                    throw std::runtime_error("injected failure after prefill gather");
                }
                MAAVO_HIP(hipEventRecord(ev_copy[il & 1], cst));
            }
            rs_used = true;
        }
        lo("pf_resolve", dim3(1), 256, L.experts, rng_il, il,
           (staged || rs) ? static_cast<const int*>(stage_idx_dev + std::size_t(il) * 256) : nullptr,
           static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(stage_at(il, rs))), static_cast<unsigned long long>(gm ? gm->stride : 0),
           static_cast<unsigned>(gm ? gm->off[0] : 0), static_cast<unsigned>(gm ? gm->off[1] : 0), static_cast<unsigned>(gm ? gm->off[2] : 0), eptr, bad);
        tick("moe route+sort");
        if (const char* ts = std::getenv("MAAVO_PF_TILESTAT")) {   // debug: expert row-count histogram of this layer and chunk
            (void)ts;
            MAAVO_HIP(hipStreamSynchronize(st));
            int hc[256], hn = 0;
            MAAVO_HIP(hipMemcpy(hc, counts, 256 * 4, hipMemcpyDeviceToHost));
            MAAVO_HIP(hipMemcpy(&hn, ntiles, 4, hipMemcpyDeviceToHost));
            static long long sp = 0, st64 = 0, st32 = 0, st16 = 0, n = 0, big = 0, mx = 0;
            for (int e = 0; e < 256; ++e) { sp += hc[e]; st64 += (hc[e] + 63) / 64; st32 += (hc[e] + 31) / 32; st16 += (hc[e] + 15) / 16; if (hc[e] > 64) ++big; if (hc[e] > mx) mx = hc[e]; }
            if (++n % 40 == 0) std::fprintf(stderr, "tilestat T=%d: pairs/layer %.0f, tiles64 %.1f (fill %.3f), tiles32-eq fill %.3f, tiles16 fill %.3f, experts >64 rows %.1f, max rows %lld\n", T, double(sp) / n, double(st64) / n, double(sp) / (st64 * 64.0), double(sp) / (st32 * 32.0), double(sp) / (st16 * 16.0), double(big) / n, mx);
        }
        std::string kgu = std::string("pf_moe_gu_") + gu_name(L.moe_kind), kdn = std::string("pf_moe_dn_") + dn_name(L.moe_kind);
        {   // M6.4: deferred dequantisation (iq4_xsd, q4_kd, q5_kd), bit-identical
            auto ends = [](const std::string& a, const char* b) { const std::size_t n = std::strlen(b); return a.size() > n && a.compare(a.size() - n, n, b) == 0; };
            for (std::string* k : {&kgu, &kdn}) {
                if ((k == &kgu ? g2g : g2n)) *k += "2";   // M6.7: mainloop2 (every type has a 2 variant)
                else if (defer && (ends(*k, "iq4_xs") || ends(*k, "q4_k") || ends(*k, "q5_k"))) *k += "d";
            }
        }
        auto gu = [&](const int* te, const int* tr, const int* tc, const int* nt, int grid) {
            G.launch(kgu.c_str(), dim3(grid, FF / 64), 256, st, static_cast<const void*>(a16), static_cast<const int*>(pair_tok), te, tr, tc, nt, static_cast<const unsigned long long*>(eptr), h16);
        };
        auto shared = [&] {
            gemm(L.sh_gate, a16, E, T, shg, FF);
            gemm(L.sh_up, a16, E, T, shu, FF);
            lo("pf_swiglu", dim3((T * FF + 255) / 256), 256, static_cast<const float*>(shg), static_cast<const float*>(shu), shh16, T * FF);
            gemm(L.sh_down, shh16, FF, T, shout, E);
        };
        if (!rs) {
            gu(tile_e, tile_r0, tile_cnt, ntiles, max_tiles);
            tick("moe gate/up");
            shared();
            tick("moe shared gemms");
        } else {
            // The shared expert and (rstage 1) the gate/up tiles of the experts that are not staged run while the copy is in flight; then the staged experts' tiles.
            // Tiles are independent blocks, so the order changes no result. Staged tiles: at most cap experts, each with ceil(count / 128) tiles.
            const int gridB = std::min(max_tiles, route_cap() + NP / 128 + 1);
            if (rstage != 2) gu(tA_e, tA_r0, tA_cnt, ntAB, max_tiles);
            tick("moe gate/up");
            shared();
            tick("moe shared gemms");
            if (rstage == 3) {   // DMA copies of the listed runs of consecutive experts (the host waits for the plan; the GPU meanwhile runs the work enqueued above)
                MAAVO_HIP(hipEventSynchronize(ev_plan));
                const int n = h_rs_n[il];
                const int* list = h_stage_list + std::size_t(il) * 256;
                for (int i = 0; i < n;) {
                    int j = i + 1;
                    while (j < n && list[j] == list[j - 1] + 1) ++j;
                    MAAVO_HIP(hipMemcpyAsync(stage_at(il, true) + std::size_t(i) * gm->stride, b.host_store[il] + std::size_t(list[i]) * gm->stride,
                                             std::size_t(j - i) * gm->stride, hipMemcpyHostToDevice, cst));
                    i = j;
                }
                if (fail_gather) {
                    fail_gather = false;
                    throw std::runtime_error("injected failure after prefill gather");
                }
                MAAVO_HIP(hipEventRecord(ev_copy[il & 1], cst));
            }
            MAAVO_HIP(hipStreamWaitEvent(st, ev_copy[il & 1], 0));
            if (rstage != 2) gu(tB_e, tB_r0, tB_cnt, ntAB + 1, gridB);
            else gu(tile_e, tile_r0, tile_cnt, ntiles, max_tiles);
            tick("moe gate/up staged");
        }
        // M6.3: down projection + combine in dn_split column passes, so that the F16 pair outputs of one pass (T * 8 * E / dn_split * 2 bytes) stay inside the 64 MB MALL
        const int nc = E / dn_split;
        for (int ps = 0; ps < dn_split; ++ps) {
            G.launch(kdn.c_str(), dim3(max_tiles, nc / 128), 256, st, static_cast<const void*>(h16), static_cast<const int*>(tile_e), static_cast<const int*>(tile_r0),
                     static_cast<const int*>(tile_cnt), static_cast<const int*>(ntiles), static_cast<const unsigned long long*>(eptr), ypair, ps * nc, nc);
            tick("moe down");
            if (staged && ps == dn_split - 1) MAAVO_HIP(hipEventRecord(ev_used[il & 1], st));
            lo("pf_moe_combine", dim3(T), 256, static_cast<const void*>(ypair), static_cast<const int*>(slot_pos), static_cast<const float*>(wts), static_cast<const float*>(shout),
               static_cast<const float*>(sgate), y, ps * nc, nc);
        }
        tick("moe combine");
    }

    // H += y * 2 sigmoid(inj); with `next_norm` (the gamma of the hyper-connection op that follows) the RMS norm of the new H is produced in the same pass (M6.3)
    void combine(const float* next_norm, int T) {
        if (hcfuse && next_norm) {
            lo("pf_combine_norm", dim3(T), 256, H, static_cast<const float*>(y), static_cast<const float*>(inj), next_norm, xn16, rs, eps);
            xn_ready = true;
        } else {
            lo("pf_combine", dim3(T), 256, H, static_cast<const float*>(y), static_cast<const float*>(inj));
        }
    }

    void layer(int il, int T, int pos0, bool last_chunk) {
        const PfLayer& L = b.layers[il];
        if (il == 0) prefetch(0, T);
        prefetch(il + 1, T);
        if (L.has_ple) { ple_layer(L, T, pos0); xn_ready = false; }
        hc_mix(L.hc_attn, H, T, a16, L.gdn ? nullptr : abf);   // the BF16 copy feeds only the QSA indexer projections
        if (L.gdn) gdn_layer(L, T, pos0);
        else qsa_layer(L, T, pos0);
        combine(L.hc_ffn.norm, T);
        hc_mix(L.hc_ffn, H, T, a16, nullptr);
        moe_layer(L, il, T, pos0, last_chunk);
        combine(il + 1 < n_layer && !b.layers[il + 1].has_ple ? b.layers[il + 1].hc_attn.norm : nullptr, T);
        tick("combine");
        if (tap) {
            tap_buf.resize(std::size_t(T) * HD);
            MAAVO_HIP(hipMemcpyAsync(tap_buf.data(), H, tap_buf.size() * 4, hipMemcpyDeviceToHost, st));
            MAAVO_HIP(hipStreamSynchronize(st));
            tap(il, T, pos0, tap_buf.data());
        }
    }

    // Head on `R` rows of the residual starting at Hrow: logits [R][n_vocab] in head_logits, argmax per row in head_tok.
    void head(const float* Hrow, int R) {
        hc_mix(b.head_hc, Hrow, R, a16, nullptr);
        gemm(b.output, a16, E, R, head_logits.as<float>(), static_cast<int>(cfg.n_vocab));
        lo("pf_argmax_rows", dim3(R), 1024, static_cast<const float*>(head_logits.as<float>()), static_cast<int>(cfg.n_vocab), head_tok);
        tick("head");
    }

    void ensure_head(int rows) {
        if (head_rows >= rows) return;
        head_logits.alloc(std::size_t(rows) * cfg.n_vocab * 4);
        head_rows = rows;
        if (rows > 1 && !h_logits) MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_logits), std::size_t(kHeadRows) * cfg.n_vocab * 4, hipHostMallocDefault));
    }

    // MTP block 40 cache fill for the chunk (after the head: H is free once pf_mtp_prep has read it): X = [enorm(emb) | hnorm(h_{t-1})] -> eh_proj -> H0 (written into H) ->
    // attention-side hyper-connection mix -> K, V, raw indexer key projections -> cache rows and pooled keys.
    void mtp_fill(int T, int pos0) {
        const PfLayer& L = b.mtp_layer;
        std::uint16_t* X = reinterpret_cast<std::uint16_t*>(gate32);
        lo("pf_mtp_prep", dim3(T), 256, static_cast<const float*>(emb_dev), static_cast<const float*>(H), static_cast<const float*>(b.mtp_hprev), b.mtp_enorm, b.mtp_hnorm, eps, X);
        if (mid_rows > 0) MAAVO_HIP(hipMemcpyAsync(hprev_mid, H + std::size_t(mid_rows - 1) * HD, HD * 4, hipMemcpyDeviceToDevice, st));
        MAAVO_HIP(hipMemcpyAsync(b.mtp_hprev, H + std::size_t(T - 1) * HD, HD * 4, hipMemcpyDeviceToDevice, st));
        gemm(b.mtp_eh, X, 4096, T * 4, H, E);
        hc_mix(L.hc_attn, H, T, a16, abf);
        gemm(L.k, a16, E, T, Kp, 512);
        gemm(L.v, a16, E, T, Vp, 512);
        gemm(L.idx_k, abf, E, T, Ik, 128);
        qsa_prep(L, T, pos0, 1);
        tick("mtp cache fill");
    }

    // Runs f(i0, i1) over [0, n) split into contiguous ranges on up to gather_threads threads (n < min_n: on the calling thread). The first exception is rethrown after the join.
    template <class F> void parallel_for(int n, int min_n, F&& f) {
        const int nt = n < min_n ? 1 : std::min(gather_threads, n);
        if (nt <= 1) { f(0, n); return; }
        std::vector<std::thread> th;
        std::vector<std::exception_ptr> ex(nt);
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                try { f(int(std::int64_t(n) * t / nt), int(std::int64_t(n) * (t + 1) / nt)); } catch (...) { ex[t] = std::current_exception(); }
            });
        for (auto& x : th) x.join();
        for (auto& e : ex) if (e) std::rethrow_exception(e);
    }
    // M9.3: starts the reads of the engram rows of tokens[i0..i1) (positions pos0 + i) in one go, so that the copies that follow wait for about one read time instead of one per
    // row (the OS queues them all). A hint: the copies read the same bytes either way.
    template <class TokAt> void prefetch_rows(const std::int32_t* toks, int i0, int i1, int pos0_, TokAt&& tok_at) {
        if (!b.engram_prefetch || !b.engram || i1 <= i0 || (!b.engram_rd && !b.engram_map)) return;
        std::vector<const void*> ptrs;
        std::vector<std::uint64_t> offs;
        for (int i = i0; i < i1; ++i) {
            const int pos = pos0_ + i;
            std::int64_t rows[16];
            cpu::ref::ple_rows(cfg, toks[i], tok_at(pos - 1), tok_at(pos - 2), rows);
            for (int hh = 0; hh < 16; ++hh) {
                if (rows[hh] < 0 || static_cast<std::uint64_t>(rows[hh]) >= b.engram_rows) continue;
                if (b.engram_rd) offs.push_back(b.engram_foff + std::uint64_t(rows[hh]) * b.engram_row_bytes);
                else ptrs.push_back(b.engram + std::size_t(rows[hh]) * b.engram_row_bytes);
            }
        }
        if (b.engram_rd) platform::prefetch_at(*b.engram_rd, offs.data(), static_cast<int>(offs.size()), b.engram_row_bytes);
        else platform::prefetch_mapped(*b.engram_map, ptrs.data(), static_cast<int>(ptrs.size()), b.engram_row_bytes);
    }
    // Page-in of the engram rows of the next chunk (positions npos0 .. npos0 + nT - 1 of the run) while the GPU works.
    void touch_next() {
        if (!nxt_tokens || nxt_T <= 0 || !b.engram) return;
        const auto t0 = std::chrono::steady_clock::now();
        const platform::FaultCounts f0 = platform::process_faults();
        std::atomic<std::uint64_t> sink{0};
        parallel_for(nxt_T, 64, [&](int i0, int i1) {
            std::uint64_t acc = 0;
            prefetch_rows(nxt_tokens, i0, i1, nxt_pos0, [&](int p) -> std::int32_t { return p < 0 ? -1 : p >= nxt_pos0 ? nxt_tokens[p - nxt_pos0] : hist_ref->at(p); });
            for (int i = i0; i < i1; ++i) {
                const int pos = nxt_pos0 + i;
                auto tok_at = [&](int p) -> std::int32_t { return p < 0 ? -1 : p >= nxt_pos0 ? nxt_tokens[p - nxt_pos0] : hist_ref->at(p); };
                std::int64_t rows[16];
                cpu::ref::ple_rows(cfg, nxt_tokens[i], tok_at(pos - 1), tok_at(pos - 2), rows);
                for (int hh = 0; hh < 16; ++hh) {
                    if (rows[hh] < 0 || static_cast<std::uint64_t>(rows[hh]) >= b.engram_rows) continue;
                    if (!b.engram_rd) acc += b.engram[std::size_t(rows[hh]) * b.engram_row_bytes];
                    else if (!b.engram_prefetch) {   // read path without the prefetch hint: page the row in with a 1-byte read (the prefetch above already started the reads otherwise)
                        std::uint8_t one = 0;
                        std::string err;
                        if (platform::read_at(*b.engram_rd, b.engram_foff + std::uint64_t(rows[hh]) * b.engram_row_bytes, &one, 1, err)) acc += one;
                    }
                }
                if (nxt_tokens[i] >= 0) acc += b.tok_embd[std::size_t(nxt_tokens[i]) * b.embd_row_bytes];
            }
            sink += acc;
        });
        touch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const platform::FaultCounts f1 = platform::process_faults();
        if (f0.ok && f1.ok) { touch_major += f1.major - f0.major; touch_minor += f1.minor - f0.minor; }
    }

    // ---- one chunk ----------------------------------------------------------------------------------------------------------------------------------------
    void chunk(const std::int32_t* tokens, int T, int pos0, std::vector<std::int32_t>& history, bool last, std::int32_t* argmax_last, const PrefillLogits* want, int total_n,
               int pos_first) {
        history.resize(pos0);
        history.insert(history.end(), tokens, tokens + T);
        const auto tp0 = std::chrono::steady_clock::now();
        const platform::FaultCounts pf0 = platform::process_faults();
        // The engram table is an 11.5 GB file mapping that cannot stay in the page cache next to the pinned expert store (31 GB host RAM): a cold row is a 4 KiB random read, so the
        // gather runs on several threads (deep I/O queue) and the rows of the next chunk are touched while the GPU works on this one.
        auto gather = [&](int i0, int i1) {
            prefetch_rows(tokens, i0, i1, pos0, [&](int p) -> std::int32_t { return p < 0 ? -1 : history[p]; });
            for (int i = i0; i < i1; ++i) {
                float* h = h_H + std::size_t(i) * HD;
                if (tokens[i] < 0) std::memcpy(h, image_row(pos0 + i), sizeof(float) * E);
                else b.embd_deq(b.tok_embd + std::size_t(tokens[i]) * b.embd_row_bytes, h, E);
                for (int s = 1; s < HC; ++s) std::memcpy(h + s * E, h, sizeof(float) * E);
                const int pos = pos0 + i;
                std::int64_t rows[16];
                const std::int32_t p1 = pos >= 1 ? history[pos - 1] : -1, p2 = pos >= 2 ? history[pos - 2] : -1;
                cpu::ref::ple_rows(cfg, tokens[i], p1, p2, rows);
                for (int hh = 0; hh < 16; ++hh) {
                    if (rows[hh] < 0 || static_cast<std::uint64_t>(rows[hh]) >= b.engram_rows) throw std::runtime_error("engram row out of range");
                    std::uint8_t* dst = h_eng + (std::size_t(i) * 16 + hh) * b.engram_row_bytes;
                    if (b.engram_rd) {
                        std::string err;
                        if (!platform::read_at(*b.engram_rd, b.engram_foff + std::uint64_t(rows[hh]) * b.engram_row_bytes, dst, b.engram_row_bytes, err))
                            throw std::runtime_error("engram row read: " + err);
                    } else {
                        std::memcpy(dst, b.engram + std::size_t(rows[hh]) * b.engram_row_bytes, b.engram_row_bytes);
                    }
                }
            }
        };
        parallel_for(T, 64, gather);
        prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        { const platform::FaultCounts pf1 = platform::process_faults(); if (pf0.ok && pf1.ok) { prep_major += pf1.major - pf0.major; prep_minor += pf1.minor - pf0.minor; } }
        // shader copies from the pinned staging into the scratch (which may be lent cache slots: no DMA write into memory kernels read)
        lo("pf_copy_rows", dim3(32, T), 256, reinterpret_cast<std::uint8_t*>(H), reinterpret_cast<const std::uint8_t*>(d_H), std::size_t(HD) * 4, std::size_t(HD) * 4, std::size_t(HD) * 4);
        if (b.mtp_hprev) lo("pf_copy_rows", dim3(8, T), 256, reinterpret_cast<std::uint8_t*>(emb_dev), reinterpret_cast<const std::uint8_t*>(d_H), std::size_t(E) * 4, std::size_t(E) * 4, std::size_t(HD) * 4);
        lo("pf_copy_rows", dim3(4, T), 256, eng_dev, static_cast<const std::uint8_t*>(d_eng), std::size_t(16) * b.engram_row_bytes, std::size_t(16) * b.engram_row_bytes, std::size_t(16) * b.engram_row_bytes);
        MAAVO_HIP(hipMemsetAsync(bad, 0, 8 * 4, st));
        load_positions(T, pos0);
        if (b.cache) b.cache->check();
        ExpertCache::PassGuard pg(b.cache);
        tick("start");
        xn_ready = false;
        const auto te0 = std::chrono::steady_clock::now();
        for (int il = 0; il < n_layer; ++il) layer(il, T, pos0, last);
        enqueue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        touch_next();   // the GPU is busy with this chunk for most of a second: page in the next chunk's rows meanwhile
        // logits of the requested range inside this chunk, then the argmax of the last position
        const int lo_pos = want ? std::max(want->lo, pos0) : 0, hi_pos = want ? std::min(want->hi, pos0 + T) : 0;
        const bool need_last = last && argmax_last;
        struct Piece { int row0, rows; };
        std::vector<Piece> pieces;
        if (want && hi_pos > lo_pos)
            for (int r = lo_pos; r < hi_pos; r += kHeadRows) pieces.push_back({r - pos0, std::min(kHeadRows, hi_pos - r)});
        const auto th0 = std::chrono::steady_clock::now();
        if (!pieces.empty() || need_last) {
            ensure_head(pieces.empty() ? 1 : kHeadRows);
        }
        for (const Piece& pc : pieces) {
            head(H + std::size_t(pc.row0) * HD, pc.rows);
            MAAVO_HIP(hipMemcpyAsync(h_logits, head_logits.data(), std::size_t(pc.rows) * cfg.n_vocab * 4, hipMemcpyDeviceToHost, st));
            MAAVO_HIP(hipStreamSynchronize(st));   // the callback reads h_logits before the next piece overwrites it
            for (int r = 0; r < pc.rows; ++r) want->fn(pos0 + pc.row0 + r, h_logits + std::size_t(r) * cfg.n_vocab);
            if (need_last && pos0 + pc.row0 + pc.rows == pos0 + T) {   // the last row of the chunk is the last row of this piece
                MAAVO_HIP(hipMemcpyAsync(h_tok, head_tok, std::size_t(pc.rows) * 4, hipMemcpyDeviceToHost, st));
                MAAVO_HIP(hipStreamSynchronize(st));
                *argmax_last = h_tok[pc.rows - 1];
            }
        }
        if (need_last && !(want && hi_pos == pos0 + T && hi_pos > lo_pos)) {
            head(H + std::size_t(T - 1) * HD, 1);
            MAAVO_HIP(hipMemcpyAsync(h_tok, head_tok, 4, hipMemcpyDeviceToHost, st));
        }
        head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
        if (b.mtp_hprev) mtp_fill(T, pos0);
        MAAVO_HIP(hipMemcpyAsync(h_bad, bad, 8 * 4, hipMemcpyDeviceToHost, st));
        if (last && b.cache) MAAVO_HIP(hipMemcpyAsync(h_route, route_log, std::size_t(n_layer) * kRouteKeep * 8 * 4, hipMemcpyDeviceToHost, st));
        tick("end");
        const auto ts0 = std::chrono::steady_clock::now();
        MAAVO_HIP(hipStreamSynchronize(st));
        if (cst) MAAVO_HIP(hipStreamSynchronize(cst));
        sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        collect();
        if (b.cache && h_bad[0]) {
            char msg[160];
            std::snprintf(msg, sizeof msg, "last: block %u expert %u %s pointer (batched prefill)", h_bad[1], h_bad[2], h_bad[3] == 0 ? "gate" : h_bad[3] == 1 ? "up" : "down");
            b.cache->device_errors(h_bad[0], msg);
        }
        if (need_last && !(want && hi_pos == pos0 + T && hi_pos > lo_pos)) *argmax_last = h_tok[0];
        if (last && b.cache) {   // routing records of the last min(total_n, 128) prompt tokens, in position order, layer by layer
            const int n_rec = std::min(total_n, kRouteKeep);
            std::vector<int> blk, rid;
            blk.reserve(std::size_t(n_rec) * n_layer);
            rid.reserve(std::size_t(n_rec) * n_layer * 8);
            for (int p = pos_first + total_n - n_rec; p < pos_first + total_n; ++p)
                for (int il = 0; il < n_layer; ++il) {
                    blk.push_back(il);
                    const int* r = h_route + (std::size_t(il) * kRouteKeep + p % kRouteKeep) * 8;
                    rid.insert(rid.end(), r, r + 8);
                }
            pg.end(blk.data(), rid.data(), static_cast<int>(blk.size()));
        } else {
            pg.end(nullptr, nullptr, 0);
        }
    }
};

Prefiller::Prefiller(PrefillBinding b, int chunk, bool profile) : p_(std::make_unique<Impl>(std::move(b), chunk, profile)) {}
Prefiller::~Prefiller() = default;
std::size_t Prefiller::scratch_bytes() const { return p_->total; }
std::size_t Prefiller::required_bytes() const { return p_->total + p_->stage_bytes; }
void Prefiller::attach(void* mem, std::size_t bytes) {
    Impl& I = *p_;
    if (!I.b.defer_mem) throw std::logic_error("prefill: attach() on a prefiller that owns its memory");
    if (bytes < I.total + I.stage_bytes) throw std::runtime_error("prefill: attached memory of " + std::to_string(bytes >> 20) + " MiB is smaller than the " + std::to_string((I.total + I.stage_bytes) >> 20) + " MiB needed");
    I.ext_mem = static_cast<std::uint8_t*>(mem);
    I.ext_bytes = bytes;
    I.place(I.ext_mem, I.C, I.total);
    I.lending = true;
}
void Prefiller::bind_cache(ExpertCache* c) { p_->b.cache = c; }
int Prefiller::cut_grid() const {
    p_->read_env();
    return p_->gdnc ? p_->cut_grid_() : 0;
}

bool Prefiller::run_grid() const { return p_->gdnc && p_->run_grid; }
int Prefiller::cut_base(int run0) const { return run_grid() ? run0 & ~63 : 0; }
void Prefiller::set_short_lend(bool on) { p_->short_lend_override = on; }
void Prefiller::debug_fail_gather() { p_->fail_gather = true; }
bool Prefiller::poll_cancel() const { return p_->cancel && p_->cancel(); }
void Prefiller::set_cancel(std::function<bool()> f) { p_->cancel = std::move(f); }
void Prefiller::set_progress(std::function<void(int)> f) { p_->progress = std::move(f); }
void Prefiller::set_chunk_hook(std::function<void(int, const float*, int)> f) { p_->chunk_hook = std::move(f); }
void Prefiller::set_tap(std::function<void(int, int, int, const float*)> f) { p_->tap = std::move(f); }
void Prefiller::kv_guard_set_limit(int positions) {
    p_->kvg_limit = positions;
    gpu::kv_guard_set_limit(p_->O.module(), positions);
    if (p_->OI) gpu::kv_guard_set_limit(p_->OI->module(), positions);
}
gpu::KvGuardHit Prefiller::kv_guard_take() {
    const gpu::KvGuardHit h = gpu::kv_guard_take(p_->O.module());
    return h.count || !p_->OI ? h : gpu::kv_guard_take(p_->OI->module());
}
std::size_t Prefiller::image_bytes() const { return p_->b.defer_mem ? p_->total + p_->stage_bytes : p_->total; }

void Prefiller::run(const std::int32_t* tokens, int n, int pos0, std::vector<std::int32_t>& history, std::int32_t* argmax_last, const PrefillLogits* want, PrefillStats& st, bool final_piece, int run0,
                    PrefillImages* images) {
    Impl& I = *p_;
    if (n < 1) throw std::runtime_error("prefill: no tokens");
    if (pos0 + n > I.b.max_ctx) throw std::runtime_error("prefill: positions up to " + std::to_string(pos0 + n - 1) + " exceed max_ctx " + std::to_string(I.b.max_ctx));
    I.img = images;
    for (int i = 0; i < n; ++i) {
        const ImageSpan* s = I.image_at(pos0 + i);
        if (s ? tokens[i] != image_token_id(s->hash, pos0 + i - s->first) : tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= I.cfg.n_vocab)
            throw std::runtime_error("prefill: token id " + std::to_string(tokens[i]) + " at position " + std::to_string(pos0 + i) + (s ? " is not the image token that belongs there" : " is outside the vocabulary"));
    }
    const auto t0 = std::chrono::steady_clock::now();
    I.read_env();
    I.n_staged = I.n_zero_copy = 0;
    I.rs_used = false;
    I.prep_ms = 0;
    I.touch_ms = 0;
    I.enqueue_ms = I.sync_ms = I.head_ms = 0;
    I.prep_major = I.prep_minor = I.touch_major = I.touch_minor = 0;
    I.phase.clear();
    I.phase_order.clear();
    st = PrefillStats{};
    I.O.launches = 0;
    I.G.launches = 0;
    if (I.EV) I.EV->launches = 0;
    if (I.OI) I.OI->launches = 0;
    if (I.b.defer_mem && !I.lending) throw std::logic_error("prefill: memory not attached");
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    // The cuts of the run
    const int G = I.gdnc ? I.cut_grid_() : 0;   // M6.6c: chunk ends on a grid (base + multiples of G, G a multiple of 64)
    const int base = cut_base(run0 < 0 ? pos0 : run0);   // M9.17: a follow-up is not cut where it happens to cross an absolute multiple of G (each chunk copies its missing experts again)
    const int pos_end = pos0 + n;
    // The aligned checkpoint position A = the last multiple of 64 of an unaligned run end: when it lies inside the last chunk (p = its start) the chunk records the recurrent state there
    // on the way (mid_M, into a spare ring slot) instead of splitting off a tail chunk; without ring slots to spare (ring 1) the tail chunk is split off (split, tail_cut = A).
    int mid_M = -1, tail_cut = pos_end;
    if (G > 0 && final_piece && I.chunk_hook && (pos_end & 63) != 0 && (pos_end & ~63) > pos0) {
        const int A = pos_end & ~63, p = std::max(pos0, base + ((pos_end - 1 - base) / G) * G);
        if (A > p) { if (I.b.ring > 1) mid_M = A; else tail_cut = A; }
    }
    auto grid_end = [&](int p) { return std::min(pos_end, p < tail_cut ? std::min(tail_cut, base + ((p - base) / G + 1) * G) : pos_end); };
    // M6.3: the attention kernels evaluate tokens in pairs (2k, 2k + 1 of the chunk) that share their K/V tiles, so the rounding of a token depends on its partner. With the
    // prefix cache on, a run that ends on an odd position evaluates its last token as a chunk of its own: the chunk hook (the engine's checkpoint) then sees the even position
    // n - 1, and a later run resumed from that checkpoint pairs the tokens exactly as one uninterrupted run does.
    const bool lone_last = G == 0 && final_piece && I.chunk_hook && ((pos0 + n) & 1) != 0 && n > 1;   // M10.4: not for a piece that a later call continues
    // MAAVO_PF_SHORT_LEND: only a call that is a whole run (no piece of prefill_part), is evaluated as one chunk and does not run the image encoder.
    // Cached image rows and rotary positions live outside the loan. The encoder, when needed, still gets the entire original block.
    const bool one_chunk = (G > 0 ? grid_end(pos0) - pos0 : std::min(I.C, n)) == n && !lone_last;
    const bool whole_run = final_piece && (run0 < 0 || run0 == pos0);
    const int short_rows = I.short_lend && I.lending && (!images || !images->encode) && whole_run && one_chunk && n <= Impl::kShortTokens ? I.short_rows() : 0;
    std::uint8_t* const mem = short_rows > 0 ? I.short_base(short_rows) : I.ext_mem;
    const std::size_t mem_total = short_rows > 0 ? I.short_total : I.total;
    st.scratch_bytes = mem_total;
    struct FullLayout {   // the full layout is back in place however the call ends
        Impl* i = nullptr;
        ~FullLayout() { if (i) i->place(i->ext_mem, i->C, i->total); }
    } full_layout;
    if (short_rows > 0) {
        full_layout.i = &I;
        I.place(mem, Impl::kShortTokens, mem_total);
    }
    bool lent = false;
    auto work = [&] {
        if (I.lending) {   // M6.2: the scratch lives in lent expert cache slots
            if (!I.b.cache) throw std::logic_error("prefill: lent memory needs the expert cache");
            auto t = Clock::now();
            I.b.cache->lend(short_rows);   // 0: the whole block
            st.lend_ms = since(t);
            st.lend_sync_ms = I.b.cache->last_lend_sync_ms();
            lent = true;
        }
        if (images && images->encode) {   // M11.3b: the encoder works in the same loan, before the scratch is laid out
            MAAVO_HIP(hipStreamSynchronize(I.st));
            if (!images->encode(*images, I.lending ? I.ext_mem : I.scratch.as<std::uint8_t>(), image_bytes())) { st.cancelled = true; return; }
        }
        if (I.lending) {
            const auto t = Clock::now();
            MAAVO_HIP(hipMemsetAsync(mem, 0, mem_total, I.st));
            st.zero_ms = since(t);
        }
        if (I.stage_on) MAAVO_HIP(hipMemsetAsync(I.rs_acc, 0, 4 * sizeof(int), I.st));   // (after lend(): in lending mode rs_acc lives in lent slots)
        for (int c0 = 0, T = 0; c0 < n; c0 += T) {
            if (c0 > 0 && poll_cancel()) { st.cancelled = true; break; }
            T = G > 0 ? grid_end(pos0 + c0) - (pos0 + c0) : std::min(I.C, n - c0);
            if (lone_last && c0 + T == n && T > 1) --T;
            I.hist_ref = &history;
            I.mid_rows = mid_M > 0 && c0 + T >= n ? mid_M - (pos0 + c0) : 0;
            I.mid_slot = I.b.ring > 1 ? static_cast<int>((((pos_end - 2) % I.b.ring) + I.b.ring) % I.b.ring) : 0;
            I.nxt_T = G > 0 && c0 + T < n ? grid_end(pos0 + c0 + T) - (pos0 + c0 + T) : std::min(I.C, n - c0 - T);
            I.nxt_tokens = I.nxt_T > 0 ? tokens + c0 + T : nullptr;
            I.nxt_pos0 = pos0 + c0 + T;
            I.chunk(tokens + c0, T, pos0 + c0, history, c0 + T >= n, argmax_last, want, n, pos0);
            ++st.chunks;
            st.tokens_done = c0 + T;
            if (I.progress) I.progress(pos0 + c0 + T);
            if (I.mid_rows > 0) {   // M6.6c: the aligned checkpoint inside this last chunk: its state is in the spare ring slot, the hidden state of its last row in hprev_mid
                const auto tk = Clock::now();
                I.chunk_hook(mid_M, I.hprev_mid, I.mid_slot);
                st.hook_ms += since(tk);
            }
            I.mid_rows = 0;
            if (I.chunk_hook && c0 + T < n) {   // the end of the run is handled by the caller
                const auto tk = Clock::now();
                I.chunk_hook(pos0 + c0 + T, nullptr, -1);
                st.hook_ms += since(tk);
            }
        }
        if (I.rs_used) {   // M6.6a: device counters of the route-aware path (one extra stream sync at the end of the call)
            int acc[2] = {0, 0};
            MAAVO_HIP(hipMemcpyAsync(acc, I.rs_acc, sizeof acc, hipMemcpyDeviceToHost, I.st));
            MAAVO_HIP(hipStreamSynchronize(I.st));
            I.n_staged += static_cast<std::uint64_t>(acc[0]);
            I.n_zero_copy += static_cast<std::uint64_t>(acc[1]);
        }
        if (I.touch_f) std::fflush(I.touch_f);
    };
    std::exception_ptr failure;
    try { work(); } catch (...) { failure = std::current_exception(); }
    if (lent) {
        const auto t = Clock::now();
        // Completed chunks already drain both streams. On abort a copy can precede
        // its event record, so neither the main stream nor the policy fence suffices.
        try {
            if (failure || st.cancelled) {
                const auto main_rc = hipStreamSynchronize(I.st);
                const auto copy_rc = I.cst ? hipStreamSynchronize(I.cst) : hipSuccess;
                MAAVO_HIP(main_rc);
                MAAVO_HIP(copy_rc);
                // A failed HIP call may have reported an asynchronous device error.
                if (failure) {
                    try { std::rethrow_exception(failure); }
                    catch (const gpu::HipError& ex) { I.b.cache->poison(ex.what()); }
                    catch (...) {}  // the original exception is propagated below
                }
            }
            I.b.cache->unlend();
        } catch (const std::exception& ex) {
            std::string why = std::string("prefill scratch recovery failed: ") + ex.what();
            if (failure) {
                try { std::rethrow_exception(failure); }
                catch (const std::exception& original) { why += std::string(" after ") + original.what(); }
                catch (...) { why += " after unknown exception"; }
            }
            I.b.cache->poison(why);
            throw std::runtime_error(why);
        }
        st.unlend_ms = since(t);
    }
    if (failure) std::rethrow_exception(failure);
    st.launches = I.O.launches + I.G.launches + (I.EV ? I.EV->launches : 0) + (I.OI ? I.OI->launches : 0);
    st.staged_experts = I.n_staged;
    st.zero_copy_experts = I.n_zero_copy;
    st.prep_ms = I.prep_ms;
    st.touch_ms = I.touch_ms;
    st.enqueue_ms = I.enqueue_ms;
    st.sync_ms = I.sync_ms;
    st.head_ms = I.head_ms;
    st.prep_major = I.prep_major;
    st.prep_minor = I.prep_minor;
    st.touch_major = I.touch_major;
    st.touch_minor = I.touch_minor;
    for (const std::string& k : I.phase_order) st.phase_ms.emplace_back(k, I.phase[k]);
    st.ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace maavo::engine
