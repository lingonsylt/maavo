#pragma once
// Batched prefill (M6.1, docs/spec/prefill_design.md): evaluates chunks of T prompt tokens through the 40 layers with WMMA GEMMs (src/models/qwen4/kernels/prefill_gemm.hip)
// and batched elementwise / scan / attention kernels (prefill_ops.hip). Engine::Impl is private to engine.cpp, so the engine hands this class a plain binding of
// its device pointers (PrefillBinding); the class owns its scratch and nothing else.
#include "platform/platform.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/qwen4/engine/expert_cache.h"   // (before the HIP header: its macros break later standard includes)

#include <hip/hip_runtime.h>

#include "core/image_span.h"
#include "models/qwen4/config.h"
#include "core/quant/dequant.h"
#include "gpu/gemv.h"
#include "models/qwen4/engine/moe.h"
#include "gpu/module.h"

namespace maavo::engine {

struct PfLin {
    enum Kind { Quant, F32, BF16 } kind = Quant;
    gpu::WType wt = gpu::WType::Q8_0;
    const void* w = nullptr;
    int rows = 0, cols = 0;
};
struct PfHc {
    const float* norm = nullptr;
    PfLin down, up;
};
struct PfLayer {
    PfHc hc_attn, hc_ffn;
    bool gdn = false, has_ple = false;
    PfLin qkvz, beta_alpha, ssm_out;
    const float *conv1d = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr;
    PfLin q, k, v, o, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    PfLin router, sh_gate, sh_up, sh_down;
    const float* shexp_gate = nullptr;
    gpu::MoeKind moe_kind = gpu::MoeKind::IQ4XS_Q4K;
    const void* experts = nullptr;           // device table [256] of {gate, up, down} pointers
    PfLin ple_key, ple_value;
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
    float* gdn_S = nullptr;                  // [ring][32][128][128]
    float* gdn_conv = nullptr;               // [ring][8192][3]
    void *Kc = nullptr, *Vc = nullptr, *idxraw = nullptr, *pooled = nullptr;   // F16 (Kc / Vc: int8 rows with the F16 scales Ks / Vs [pos][2] when PfBinding::kv_i8)
    void *Ks = nullptr, *Vs = nullptr;
    int kpool = 0;
};

struct PrefillBinding {
    const model::ModelConfig* cfg = nullptr;
    std::vector<PfLayer> layers;             // trunk layers (the MTP block is handled separately)
    PfHc head_hc;
    PfLin output;
    hipStream_t stream = nullptr;
    float theta_scale = 0;
    int max_ctx = 0;
    bool kv_i8 = false;                      // M7.1: int8 K / V caches (PfLayer::Ks / Vs hold the scales)
    int ring = 1;                            // recurrent-state snapshots per layer (kRing in window mode, else 1)
    float* ple_hist = nullptr;               // [ring][9][8192]
    const std::uint8_t* tok_embd = nullptr;
    std::size_t embd_row_bytes = 0;
    quant::DequantFn embd_deq = nullptr;
    const std::uint8_t* engram = nullptr;
    std::uint64_t engram_rows = 0;
    std::size_t engram_row_bytes = 0;
    std::uint32_t engram_type = 20;    // ggml type id of the rows: 20 IQ4_NL, 3 Q4_1 (M12.1)
    const platform::MappedFile* engram_map = nullptr;   // M9.3: the mapping that holds the engram table: the gathers start the reads of a range's rows together (prefetch hint); null: no hint
    const platform::RandomReader* engram_rd = nullptr;  // M9.3: non-null: rows are read with platform::read_at at engram_foff + row * engram_row_bytes instead of copied from the mapping
    std::uint64_t engram_foff = 0;
    bool engram_prefetch = false;                       // M9.3: start the reads of a gather's rows together (prefetch_at / prefetch_mapped)
    ExpertCache* cache = nullptr;            // non-null in cache mode: the chunk is one cache pass
    const void* cache_rng = nullptr;         // device PCacheRng records [n_layer] (cache mode)
    // Cache mode: experts missing from the VRAM slots are copied (DMA, one layer ahead, on a second stream) into a double-buffered VRAM staging area instead of being read
    // over PCIe by the GEMM kernels. stage_cap = experts per half of the area (0: off, every miss is read zero-copy).
    // MTP block 40 (EngineOptions::mtp): the prefill fills its K / V / indexer cache for every position (spec 7); null mtp_hprev: off
    PfLayer mtp_layer;
    PfLin mtp_eh;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr;
    float* mtp_hprev = nullptr;              // device [8192]: hidden state of the last position of the previous call (the prefill leaves h_{n-1} here)
    int stage_cap = 0;
    int stage_min = 1;    // M9.17 (48 before), M9.3: chunks of fewer tokens read their non-resident experts zero-copy instead of staging them
    // M6.2: true (cache mode): the scratch and the staging area are not allocated by the Prefiller; Engine::open gives it memory with attach() (the lendable top slots of the expert
    // cache). run() then brackets the whole call with ExpertCache::lend() / unlend().
    bool defer_mem = false;
    std::vector<ExpertGeom> geom;                          // per trunk layer: record layout of the pinned store
    std::vector<const std::uint8_t*> host_store;           // per trunk layer: CPU address of the pinned store [256][stride]
    std::vector<const std::uint8_t*> host_dev;             // per trunk layer: device-visible address of the same store (the staging copies are shaders)
};

// Logits of the positions [lo, hi) (absolute) are delivered to `fn` in order, one position at a time (n_vocab floats, valid during the call).
struct PrefillLogits {
    int lo = 0, hi = 0;
    std::function<void(int pos, const float* logits)> fn;
};

// M11.3b: the images of a run. Image tokens have ids below -1 (core/image_ids.h); their input rows are found by position, never by id.
struct PrefillImages {
    std::vector<ImageSpan> spans;                                  // every image of the sequence up to the end of the run, by ascending `first`
    std::vector<std::shared_ptr<const std::vector<float>>> rows;   // per span its rows [count][n_embd]; null for an image that ends before the run
    // Called once, inside the loan and before the scratch is used: `mem` (Prefiller::image_bytes()) is free for the encoder, which must write it with shaders only. Fills the
    // missing rows. False: cancelled, the run ends without having evaluated anything.
    std::function<bool(PrefillImages& self, void* mem, std::size_t bytes)> encode;
};

struct PrefillStats {
    int chunks = 0;
    double ms_total = 0;                     // host wall time of the call
    std::size_t scratch_bytes = 0;           // of the layout this call used (MAAVO_PF_SHORT_LEND: smaller for a short call)
    std::vector<std::pair<std::string, double>> phase_ms;   // GPU time per phase label (only with profiling)
    std::uint64_t launches = 0;
    std::uint64_t staged_experts = 0, zero_copy_experts = 0;   // MoE (layer, chunk) expert records copied to the staging area / left to the zero-copy path (cache mode)
    double lend_ms = 0, unlend_ms = 0, zero_ms = 0;            // host wall time of ExpertCache::lend(), unlend() and the scratch memset (cache mode)
    double lend_sync_ms = 0;                 // part of lend_ms spent waiting for the cache policy thread
    double touch_ms = 0;                     // host time of the page-in of the next chunk's rows (overlaps the GPU)
    double prep_ms = 0;                      // host time of the embedding / engram gathers
    int tokens_done = 0;                     // tokens evaluated (less than n when cancelled between chunks)
    bool cancelled = false;
    // M9.3: where the host time of a call goes (sums over the chunks): enqueueing the layer launches (includes the host side of expert staging), the final wait of each chunk for
    // the GPU, the head / logits readback, the chunk hook (the engine's prefix checkpoints); process page faults during the gathers (prep) and the page-in of the next chunk (touch)
    double enqueue_ms = 0, sync_ms = 0, head_ms = 0, hook_ms = 0;
    unsigned long long prep_major = 0, prep_minor = 0, touch_major = 0, touch_minor = 0;
};

class Prefiller {
public:
    Prefiller(PrefillBinding b, int chunk, bool profile);
    ~Prefiller();
    std::size_t scratch_bytes() const;
    std::size_t required_bytes() const;                     // scratch + staging (what attach() must be given)
    void attach(void* mem, std::size_t bytes);              // defer_mem only; `mem` is the whole lendable block of the expert cache (run() may borrow only its top rows, MAAVO_PF_SHORT_LEND)
    void bind_cache(ExpertCache* c);
    // Checked before every chunk (not inside one): true stops run() after the chunks done so far (PrefillStats::cancelled, tokens_done).
    void set_short_lend(bool on);
    void debug_fail_gather();
    bool poll_cancel() const;
    void set_cancel(std::function<bool()> f);
    // M13.1: called after every finished chunk (its streams are drained) with the position after it. Display only.
    void set_progress(std::function<void(int pos_end)> f);
    // M7.1: called after every chunk with the position after it (the chunk's kernels are enqueued, not necessarily finished); the engine takes prefix checkpoints there.
    // M6.6c: with the chunked GDN scan, chunk ends sit at cut_base + multiples of the returned grid (a multiple of 64; before M9.17 at absolute multiples) and a run ends with a tail chunk that starts at the
    // last multiple of 64: the GDN state at an aligned position is then the same whatever the call cuts. 0: per-token scan (MAAVO_PF_GDNC=0), no alignment rule.
    int cut_grid() const;
    bool run_grid() const;          // M9.17: MAAVO_PF_RUNGRID: chunk ends counted from the run's start (rounded down to 64) instead of from position 0
    int cut_base(int run0) const;   // M9.17: the chunk ends of a run that starts at run0 are cut_base + k * cut_grid
    void set_chunk_hook(std::function<void(int pos_end, const float* hprev, int ring_slot)> f);   // M6.6c: hprev / ring_slot are set (non-null / >= 0) for a checkpoint inside the last chunk of a run: its state is in that ring slot and the hidden state of the position before it is *hprev (device)
    // M7.11: KV overrun guard of the prefill code object (a no-op when it was built without MAAVO_KV_GUARD=1): the limit is the number of addressable KV positions.
    void kv_guard_set_limit(int positions);
    gpu::KvGuardHit kv_guard_take();
    // Debug: called after every layer of every chunk with the residual H [T][8192] on the host (the stream is synchronised first: slow).
    void set_tap(std::function<void(int il, int T, int pos0, const float* H)> f);   // the cache is created after the scratch; set before run()
    // Evaluates tokens[0..n) at positions pos0 .. pos0 + n - 1. `history` holds the tokens of positions < pos0 on entry and every token on return. The greedy token of
    // the last position goes to *argmax_last (if non-null). Throws on error.
    // M10.4: final_piece = false: the call is a piece of a longer run that continues at pos0 + n (Engine::prefill_part); the odd-end rule (a lone last token) is not applied.
    void run(const std::int32_t* tokens, int n, int pos0, std::vector<std::int32_t>& history, std::int32_t* argmax_last, const PrefillLogits* want, PrefillStats& st,
             bool final_piece = true, int run0 = -1,    // run0: start of the run the call is a piece of (-1: the call is the run)
             PrefillImages* images = nullptr);          // null: no image in the sequence
    std::size_t image_bytes() const;                    // bytes PrefillImages::encode gets

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace maavo::engine
