#pragma once
// Engine: the first correct GPU forward pass of Qwen4-35B-A3B (M2.2). Simple and launch-per-op on purpose.
// Decode / teacher-forced sequential prefill: one token at a time (N = 1). Dense weights live in one VRAM arena;
// routed experts are either all resident in VRAM or in pinned host memory read zero-copy by the MoE kernel.
// KV and indexer caches are F16 (int8 KV is later work). State is for one sequence.
// Spec: docs/spec/qwen4exp_model.md; CPU oracle: src/cpu/ref.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/image_span.h"
#include "core/model/config.h"
#include "core/sampling.h"
#include "engine/expert_cache.h"

namespace maavo::cpu::ref { struct PreprocessedImage; struct VisionConfig; }

namespace maavo::engine {

// Cache (M4.1, window mode only): every expert in pinned host memory, a VRAM arena of S slots per layer, a device table expert -> slot or host copy that
// the window and MTP kernels read, and a policy thread that refills the slots (src/engine/expert_cache.h). Auto: Vram when all experts fit, else Cache in
// window mode, else HostPinned (everything read zero-copy).
enum class ExpertMode { Auto, Vram, HostPinned, Cache };
// Execution model of one decode step. Ops: one kernel launch per op (the M2.2 path). Persistent: one persistent kernel
// launch per token (M3.2, decision D4); every op is a phase over a co-resident grid. Selected explicitly, never silently.
// Window: the persistent kernel of M3.4 evaluating 1..4 consecutive positions per launch (decode_window.hip) with a ring of recurrent-state
// snapshots, so that a speculative window can be rolled back.
enum class ExecMode { Ops, Persistent, Window };

struct EngineOptions {
    int max_ctx = 4096;                 // positions of KV / indexer storage per QSA layer
    ExpertMode experts = ExpertMode::Auto;
    bool verbose = true;                // load summary on stderr
    ExecMode exec = ExecMode::Ops;
    int persistent_wgs = 0;             // workgroups of the persistent grid (0: 60, one per CU)
    bool persistent_coop = false;       // launch the persistent grid with hipModuleLaunchCooperativeKernel (runtime-checked co-residency)
    bool persistent_prof = false;       // record per-phase timestamps (persistent mode)
    // M5.2: native MTP draft (window mode only). Loads block 40 (own experts, own KV / indexer cache), the eh_proj / enorm / hnorm / hc_head tensors and a
    // reduced-vocabulary draft head (the mtp_vocab most frequent tokens, gathered rows of the output head, built at load time).
    bool mtp = false;
    int mtp_vocab = 32768;              // rows (M5.2: 32768 measured best) of the draft head; 0 or >= n_vocab: the full output head (no device-side chaining: each draft step is its own launch)
    std::string mtp_file;               // M5.4: GGUF holding block 40 (dense weights, experts, nextn tensors) used instead of the main model's MTP block; empty: the main model's. Checked tensor by tensor (shape, type), nothing is rewritten
    std::string mmproj;                 // M11.3b: GGUF of the vision encoder (mmproj-BF16.gguf); empty: no images. Read at open; device and pinned memory of the encoder are taken with the first image
    std::string mtp_vocab_list;         // little-endian int32 token ids, most frequent first (config/draft_vocab_*.i32); required unless the full head is used
    int mtp_request_rows = 0;           // V7: of the mtp_vocab rows, this many follow the request: decode() gives them to tokens of its prompt that are not among the first
                                        // mtp_vocab - mtp_request_rows entries of the list (see Engine::mtp_request_rows). 0: the whole head is the list. Multiple of 4 not required
    bool mtp_quant_emb = false;         // V7: keep the draft vocabulary's embedding rows in the file's type (Q5_K, Q8_0) and dequantize them in the kernel to the same F32 bits
                                        // (32768 rows: 44 or 68 MiB instead of 256 MiB). Throws for any other type
    // M4.1 expert cache (ExpertMode::Cache)
    int cache_slots = 0;                // slots per layer; 0: as many as the free VRAM allows after everything else (minus cache_reserve_mib)
    int cache_reserve_mib = 512;        // VRAM left free for the driver, the desktop and the engram / logits staging
    double cache_halflife = 125.0;      // LFU decay half-life in tokens (M2.3)
    std::string cache_profile;          // expert usage profile (config/expert_profile_iq4xs.bin); empty: slots fill on demand
    double cache_admit_margin = 1.0;    // ExpertCacheCfg::admit_margin
    bool cache_audit = false;           // debug: compare the device tables with the policy's view after every pass (slow; off by default)
    // M6.1 / M6.2 batched prefill (Engine::prefill): prompt tokens per chunk (default 4096 since M6.3; 0: no prefill scratch, prefill() throws and the caller evaluates teacher-forced). The scratch
    // is about 450 MiB at 2048 tokens plus the expert staging area. In cache mode (prefill_lend) both live in the top slots of the expert cache, lent for the duration of a prefill()
    // call and returned afterwards (ExpertCache::lend / unlend), so decode keeps every slot; otherwise they are allocated in open() before the cache arena is sized.
    int prefill_chunk = 4096;
    bool prefill_lend = true;           // cache mode: lend cache slots for the scratch (false: allocate it separately, costing slots for good: A/B)
    int prefill_stage_min = 1;          // M9.17 (48 before), M9.3: smallest batched-prefill chunk (tokens) that stages its non-resident experts; smaller chunks read them zero-copy (was fixed at 128; 55..131-token chunks measured about 2x faster staged, below 55 not measured)
    int prefill_stage_experts = 96;     // cache mode: half the size, in experts, of the VRAM staging area that batched prefill copies the non-resident experts of a layer into. M6.13b: the route-aware path uses both halves as one buffer (192 experts); 0: read misses zero-copy over PCIe
    bool prefill_prof = false;          // GPU time per phase (hipEvents between the phases; adds a few hundred events per chunk)
    // M7.1
    int kv_int8 = -1;                   // M7.2: K / V caches as int8 with one F16 scale per row (window exec mode only): 1 on, 0 F16, -1 auto = on iff max_ctx > kv_int8_auto_ctx (logged at open)
    int kv_int8_auto_ctx = 65536;
    // M7.2 / M7.4c growable KV / indexer storage (expert cache mode). Every KV region has its VA range for max_ctx and ALL of it is mapped once at open (no driver map / unmap at runtime):
    // the first part (kv_initial_positions, plus whatever free VRAM above cache_reserve_mib is left once the arena is sized) to dedicated chunks, the rest to the same physical chunks as the
    // top slot rows of the expert-cache arena, assigned in the order the KV grows. Growth is logical: the slot rows under the chunks that come into use are retired (ExpertCache::retire) and the
    // chunks are zeroed by a shader; reset() gives the rows back. Other modes map the whole max_ctx to dedicated chunks. kv_grow_step: positions made addressable at least per growth.
    int kv_initial_positions = 8192;
    int kv_grow_step = 2048;
    // M7.1 prefix cache (window mode): host snapshots of the recurrent state (GDN S / conv, PLE history, MTP hidden state) at prefill chunk boundaries that are multiples of
    // prefix_interval positions, and at the end of every prefill() call. prefix_cache_mib is the host RAM budget (0: off). See Engine::prefix_restore().
    int prefix_cache_mib = 0;
    int prefix_interval = 2048;
    // M9.3 production path
    // Read advice for the engram table (per_layer_token_embd, 11.5 GB, rows of 72 bytes at hashed n-gram positions): 2 random (a page fault reads only its page), 1 normal (the OS
    // reads around every fault: up to read_ahead_kb per 72-byte row), 0 leave the mapping as it is. Logged at open; a failure to apply it is an open error.
    // Default normal (M9.3): with MADV_RANDOM the kernel's multi-gen LRU ignores the accessed bits of the mapping, so the engram pages are evicted first and a second agent session
    // re-read most of its rows (agent replay, bench/results/m9.3/ab1).
    int engram_advice = 1;
    // Open drops the page cache of the model files before it pins the expert store (M7.5). M10.2b: false keeps the shard with the engram table (a restarted server starts with a
    // partly warm table). Default true (M7.5): the kernel reclaimed 5-6 of the 6.4 GB anyway while the store was pinned, open took 0.6-1.0 s longer, and no prefill gain was measured.
    bool evict_engram_cache = true;
    // Decode: gather the embedding and engram rows of the first token of the next window on a host thread while the GPU runs the MTP draft (Engine::prestage_window). Same bytes either way.
    // Default off: with engram_prefetch on it gave no measurable gain in the agent replay (M9.3 report, ab5).
    bool engram_prestage = false;
    // Window passes and batched prefill: start the reads of all engram rows of a gather together (platform::prefetch_mapped) before copying them, so cold rows cost about one read
    // time per gather instead of one per row. Same bytes either way.
    bool engram_prefetch = true;
    // How the host reads engram rows: 0 copies them out of the model file's mapping, 1 reads them with positional reads on a descriptor with the OS read-ahead off
    // (platform::read_at). Same bytes either way. Logged at open; a failure to open the reader is an open error.
    int engram_read = 0;
    // HIP device schedule flag set at open (hipSetDeviceFlags): 0 leave the runtime default, 1 spin, 2 yield, 3 blocking sync, 4 auto (explicit). Logged at open; a failure is an open error.
    int hip_sched = 0;
    // Task V2, sampled speculative rounds: bit mask of the round-path changes (kRound* below). 0: off. MAAVO_ROUND_OPTS=<mask> in the environment overrides it at open (logged).
    // Supported: 0, 4, 8, 12, 20, and 1036 for tests. Any other value, or one that is not a whole decimal number, is an open error.
    unsigned round_opts = 0;
};
constexpr unsigned kRoundCutCatch = 4;      // MTP catch-up steps before the first head stop once their K / V / indexer rows are stored
constexpr unsigned kRoundChain = 8;         // sampled drafts are drawn inside one MTP launch and published to the host one by one; the host gathers the window's rows meanwhile; inputs and
                                            // replies go through pinned memory without the DMA engine; the verification runs behind the window from candidate lists
                                            // (no penalties, 1 <= top_k <= grid; other requests use the ordinary path)
constexpr unsigned kRoundPlainDraft = 16;   // the draft's MTP and sampler kernels use the plain launch call (no co-residency check by the runtime); the window keeps the cooperative one
constexpr unsigned kRoundDbgOverflow = 1024; // test: every fifth fused round behaves as if the draft's candidate list had overflowed, the next one as if the verification's had

struct EngineStats {
    std::uint64_t launches_last_eval = 0;   // kernel launches of the last eval()
    double ms_last_eval = 0;                // host wall time of the last eval() including the final sync
    std::size_t vram_dense_bytes = 0, vram_expert_bytes = 0, vram_state_bytes = 0, vram_scratch_bytes = 0;
    std::size_t host_pinned_bytes = 0;
    // persistent mode (last eval)
    unsigned barriers_last_eval = 0;
    unsigned long long moe_union_sum = 0, moe_union_cnt = 0;   // M3.6: cumulative expert-union sizes of the window kernel (sum, number of MoE layers)
    int persistent_wgs = 0;
    bool persistent_coop = false;
    int persistent_occupancy = 0;       // workgroups per WGP the compiler allows (queried)
    std::vector<double> wg_timeline_us;       // [barrier][wg][2]: end of the workgroup's own work / barrier released, us since kernel start (--prof)
    int wg_timeline_wgs = 0;
    std::vector<double> wg_stamp78_us;        // M7.8 (-DM78_STAMP=1 builds, --prof): [barrier][wg][4] in-phase stamps, us since kernel start, negative = not written

    double stamp_us_last_eval[8] = {};   // M3.6: in-kernel stamps of WG 0 (microseconds after stamp 0), written by the last GDN layer (--prof only; 0 = unused)
    std::vector<std::pair<int, double>> phase_us_last_eval;   // (phase kind, microseconds until its barrier completed)
    // MTP draft (last mtp_draft call): host wall time (launch to result), kernel barriers, steps run, per-phase times of WG 0 (--prof)
    double mtp_ms_last = 0;
    unsigned mtp_barriers_last = 0;
    int mtp_steps_last = 0;
    std::vector<std::pair<int, double>> mtp_phase_us_last;
    long mtp_rows_calls = 0;                         // V7: mtp_request_rows calls that did something (0 with the switch off)
    int mtp_rows_prompt = 0, mtp_rows_changed = 0;   // V7, last mtp_request_rows call: rows given to prompt tokens, rows rewritten
    double mtp_rows_ms = 0;                          // its host time (the copy itself runs on the stream)
    std::size_t vram_mtp_bytes = 0;     // dense MTP weights + experts + draft head + embedding rows + scratch
    std::size_t vram_cache_bytes = 0;   // M4.1: slot arena
    int cache_slots = 0;                // M4.1: slots per layer
    std::size_t vram_free_before_cache = 0;   // M4.1: free VRAM when the arena was sized
    // M7.2
    int cache_slots_initial = 0;        // slots per layer at open
    int cache_slots_retired = 0;        // slot rows handed to the KV cache so far (cache_slots = initial - retired)
    std::size_t kv_mapped_bytes = 0;    // addressable (handed over) KV / indexer memory, chunk-rounded (all QSA layers incl. the MTP block)
    int kv_positions = 0;               // positions currently addressable
    int kv_capacity_positions = 0;      // M7.4c: positions the static mapping can address (max_ctx unless the arena has too few chunks above the minimum slot rows)
    std::size_t kv_dedicated_bytes = 0; // M7.4c: KV memory backed by its own physical chunks
    std::size_t kv_aliased_bytes = 0;   // M7.4c: KV VA mapped to the physical chunks of the arena's top slot rows
    int cache_slots_returned = 0;       // M7.4: slot rows given back to the cache by reset() so far
    bool kv_int8_resolved = false;
    // M7.5: wall time of the phases of Engine::open (name, ms), in order
    std::vector<std::pair<std::string, double>> open_phases_ms;
    double open_total_ms = 0;
    bool shared_store_reused = false;   // M7.5: the pinned expert store (cache mode) came from another engine of this process (Engine::expert_store_handle)
    // M9.3: window passes (eval_window), cumulative since open. gather: host gathers of the embedding / engram rows on the calling thread (critical path); its page faults are the
    // calling thread's (getrusage per thread). prestage: slot-0 rows gathered ahead on the helper thread (hits: used by the next window, wait_ms: time the window waited for the helper).
    // wait_ms: launch to the end of the final stream synchronize (the GPU time as the host sees it); post_ms: route report after the sync.
    // task V2: a fused round gathers while its draft runs, so its gather time lies inside the draft time and not inside win_total_ms.
    std::uint64_t win_calls = 0, win_rows = 0;
    // task V2, counted while kRoundChain is on: sampled rounds that ran fused; of these, rounds that needed the ordinary path after all (candidate list overflow); sampled rounds that ran on
    // the ordinary path because the request or the engine does not allow the fused one (Engine::round_blocker; every reason is logged once)
    std::uint64_t round_fused = 0, round_fallbacks = 0, round_ordinary = 0;
    double win_gather_ms = 0, win_wait_ms = 0, win_post_ms = 0, win_total_ms = 0;
    unsigned long long win_gather_major = 0, win_gather_minor = 0;
    std::uint64_t prestage_jobs = 0, prestage_hits = 0;
    double prestage_ms = 0, prestage_wait_ms = 0;
    unsigned long long prestage_major = 0, prestage_minor = 0;
    std::string engram_advice_applied;   // what open did with the engram mapping (logged)
    std::string hip_sched_applied;       // what open did with the HIP schedule flag (logged)
};

class Engine {
public:
    // The GgufFile must outlive the engine. Fails (nullptr, error set) on any missing, mis-shaped or unsupported
    // tensor, or when VRAM / host RAM do not suffice.
    static std::unique_ptr<Engine> open(const gguf::GgufFile& f, const EngineOptions& opt, std::string& error);
    ~Engine();

    const model::ModelConfig& config() const;
    ExpertMode expert_mode() const;      // the mode in use (never Auto)
    const EngineStats& stats() const;
    // M7.5: cache mode: the pinned expert store (17 GB for UD-IQ4_XS), shared by every engine of this process that runs the same model files. The store lives as long as any engine or any copy of
    // this handle does, so a program (or the test pool) that closes an engine and opens the next one for the same model keeps the handle in between and skips the 9 to 15 s of pinning.
    // nullptr in the other expert modes. Hold at most one at a time: two models do not fit the host memory.
    std::shared_ptr<void> expert_store_handle() const;

    // Forget the sequence (KV, indexer, GDN and conv states, PLE history).
    void reset();
    // M7.11 KV overrun guard (docs/reports/task_m7.11_report.md). The KV ranges alias the top slot rows of the expert cache, so a KV access beyond the addressable range corrupts expert slots
    // silently. Every launch path checks its position range on the host (throws std::logic_error "KV overrun guard"); code objects built with -DMAAVO_KV_GUARD=1 also check on the device.
    bool kv_guard_device() const;                 // the device checks are compiled into the window code object
    void debug_skip_kv_ensure(bool on);           // test hook: kv_ensure does nothing (simulates a path that forgot the range check)
    bool debug_kv_guard_limit(int positions);     // test hook: the device limit is `positions` instead of the addressable range; false without device checks (-1 restores)
    void debug_kv_check(int first, int n) const;  // test hook: the host check for the positions [first, first + n)
    int n_past() const;

    // Evaluates `token` at position `pos` (must equal n_past()). If host_logits != nullptr it receives n_vocab floats;
    // if argmax != nullptr it receives the greedy token (lower id on ties). With both null the final head is skipped
    // (state update only, used for teacher-forced prefill). Throws on error.
    void eval(std::int32_t token, int pos, float* host_logits = nullptr, std::int32_t* argmax = nullptr);

    ExecMode exec_mode() const;
    // ---- batched prefill (M6.1, docs/spec/prefill_design.md) ------------------------------------------------------------------------------------
    // Evaluates tokens[0..n) at positions n_past() .. n_past() + n - 1 in chunks of EngineOptions::prefill_chunk with batched GEMM kernels. Afterwards the engine
    // state (recurrent states, KV, indexer, pooled keys, history, n_past) is that of n teacher-forced eval() calls (up to rounding) and decode continues with
    // eval() / eval_window(). *argmax_last (if non-null) receives the greedy token after the last position. `want` (if non-null) asks for the logits of the
    // positions [lo, hi) (absolute, in order, one callback per position). Throws on error; there is no fallback to teacher-forced evaluation.
    struct PrefillLogits {
        int lo = 0, hi = 0;
        std::function<void(int pos, const float* logits)> fn;
    };
    // Returns the number of tokens evaluated: n, or fewer when the callback of set_prefill_cancel() returned true before a chunk (checked between chunks only; a chunk of
    // prefill_chunk tokens takes about 0.8 s at 16K context). After a cancelled call the engine state is that of the returned count of tokens (n_past advanced by it), *argmax_last
    // and `want` are incomplete, and the caller is expected to discard or rewind the sequence.
    // M11.3b: `images` (EngineOptions::mmproj) are the images of the whole prompt, by position. The tokens of an image have the ids image_token_id(hash, i) (core/image_ids.h) and take their
    // input rows from the encoder, which runs in the prefill's borrowed slots; the rows of recent images are kept in host memory (kImageRowBytes). Images already in the sequence are only
    // compared: an image before n_past() that is not the evaluated one is an error, and so is an image token outside an image. The cancel callback is also asked after every encoded image.
    struct ImageInput {
        std::shared_ptr<const cpu::ref::PreprocessedImage> image;
        ImageSpan span;                 // span.first is a position of the sequence
    };
    static constexpr std::size_t kImageRowBytes = 64u << 20;
    const cpu::ref::VisionConfig* vision_config() const;    // null: no encoder loaded
    std::vector<ImageSpan> sequence_images() const;         // images of the live sequence
    int prefill(const std::int32_t* tokens, int n, std::int32_t* argmax_last = nullptr, const PrefillLogits* want = nullptr, const std::vector<ImageInput>* images = nullptr);
    void debug_set_round_opts(unsigned mask);   // task V2: see EngineOptions::round_opts (A/B of both arms on one engine)
    // Workgroups that serve missing experts in window passes (moe_lanes.h); 0: off, or the window kernels have no lanes. Default 8, environment MAAVO_MISS_LANES
    int miss_lanes() const;
    void debug_set_miss_lanes(int lanes);        // A/B on one engine. Throws when the window kernels have no lanes
    // A/B of window kernels on one engine (maavo-long --mode ab): loads another build of the object of the N = 2..4 windows and returns its number (1, 2, ..); debug_select_window: the
    // passes from now on run it (0: the engine's own). Both builds must agree on window_params.h
    int debug_add_window(const std::string& file);
    void debug_select_window(int arm);
    void debug_set_short_lend(bool on);   // test both layouts on one engine without changing the process environment
    void debug_fail_prefill_gather();
    // test: after `skip` passes of the same place, a fused round fails there once, after its kernels have ended: 1 the host's gather, 2 the wait for a draft, 3 the wait for the window
    // 4: any window pass, fused or not, starts with its abort flag set, as if a grid barrier had timed out
    void debug_fail_round(int where, int skip);
    int debug_hc_records() const;   // test: words of the record area of the fused hyper-connection phases that are not 0
    void set_prefill_cancel(std::function<bool()> f);
    // M13.1: f(position after the chunk) after every finished prefill chunk, on the calling thread. Empty: off.
    void set_prefill_progress(std::function<void(int)> f);
    struct PrefillInfo {
        int chunks = 0;
        double ms = 0;                                   // host wall time of the last prefill() call
        std::size_t scratch_bytes = 0;
        std::uint64_t launches = 0;
        std::vector<std::pair<std::string, double>> phase_ms;   // GPU ms per phase (EngineOptions::prefill_prof)
        std::uint64_t staged_experts = 0, zero_copy_experts = 0;   // cache mode: expert records staged / left to zero-copy (per layer and chunk)
        double lend_ms = 0, unlend_ms = 0, zero_ms = 0;            // cache mode: host wall time of lending the slots, returning them and zeroing the scratch
        double touch_ms = 0;
        double prep_ms = 0;                                        // host time of the embedding / engram row gathers (all chunks)
        int tokens_done = 0;
        bool cancelled = false;
        int rerun_tokens = 0;                                      // M6.6c: tokens re-evaluated from the aligned checkpoint before the call's own (rollback of an unaligned prefill tail)
        bool resume_inexact = false;                               // M6.6c: the call resumed from an unaligned prefill tail without an aligned checkpoint to roll back to (rounding differs from one uninterrupted run)
        // M9.3: see PrefillStats (prefill.h)
        double enqueue_ms = 0, sync_ms = 0, head_ms = 0, hook_ms = 0;
        unsigned long long prep_major = 0, prep_minor = 0, touch_major = 0, touch_minor = 0;
        double end_ckpt_ms = 0;   // the end-of-prompt checkpoint taken after the last chunk (inside prefill())
        double encode_ms = 0;                     // M11.3b: vision encoder (in ms); the first image includes loading its kernels
        int images_encoded = 0, image_tokens_encoded = 0;
    };
    const PrefillInfo& prefill_info() const;

    // ---- prefix cache (M7.1, EngineOptions::prefix_cache_mib > 0) -------------------------------------------------------------------------------
    // KV, indexer and MTP caches are append-only, so keeping the first p positions only needs the recurrent state after position p - 1 (GDN S and conv of the 30 GDN layers,
    // the PLE history, and with the MTP draft its kept hidden state). The engine stores such host snapshots ("checkpoints") at every prefill chunk end whose position is a
    // multiple of prefix_interval, at the end of every prefill() call, and on request (prefix_checkpoint). They always belong to the current timeline (the evaluated tokens,
    // history): reset(), rollback() and prefix_restore() drop the ones beyond the position they return to.
    // prefix_restore(tokens, n): positions the engine so that evaluating tokens[kept..n) continues the sequence tokens[0..n): kept = the longest usable common prefix, at most
    // n - 1 (one token is always left for the caller). Either the live state already is at `kept` (the whole timeline is a prefix and the MTP cache is in step), or the newest
    // checkpoint at a position <= the common prefix is loaded. Returns kept; 0 means nothing was reusable and the engine has been reset(). Call prefill() with tokens + kept.
    bool prefix_cache_enabled() const;
    void limit_session_checkpoints(int keep);  // same resume candidates for live, park and spill
    // M6.6c: grid of the chunk ends of the chunked GDN prefill scan (a multiple of 64; 0 when the per-token scan is selected). With it, every chunk end is a multiple of the grid, a
    // run ends with a tail chunk starting at the last multiple of 64, checkpoints sit only at multiples of 64, and a prefill() that starts at the (unaligned) end of a previous
    // prefill() rolls back to the checkpoint at the last multiple of 64 (prefix cache on) and re-evaluates up to 63 tokens.
    // M9.17: the grid is counted from the start of the run, rounded down to 64, not from position 0: a follow-up of at most one chunk is one chunk. (A follow-up that starts on an odd
    // position therefore pairs its tokens from there to its first chunk end; cuts at even multiples of 64 stay bit-identical.)
    int prefill_cut_grid() const;
    // M6.6c: length of a non-final piece of a run (prefill_part) starting at position pos with `rem` positions left in the run: n, shortened or extended (at most to the next multiple of 64) so
    // that the piece ends on a multiple of 64 when the chunked scan is on (a run that starts on an odd position, run_pos0, is not split inside its first chunk); n unchanged otherwise.
    int prefill_piece_len(int pos, int n, int rem, int run_pos0) const;
    int prefix_restore(const std::int32_t* tokens, int n);
    // Snapshot of the state now (end of a turn). False when it cannot be taken: nothing evaluated, no cache, or the MTP cache is not in step with n_past (speculative decoding
    // leaves it behind by the pending positions).
    bool prefix_checkpoint();
    struct PrefixInfo {
        int n_ckpt = 0;                     // checkpoints held
        std::size_t ckpt_bytes = 0;         // size of one
        std::size_t bytes = 0;              // all of them (host RAM)
        std::vector<int> positions;         // sorted
        int lcp = 0;                        // last prefix_restore: common prefix with the previous timeline (before the cap n - 1)
        int kept = 0;
        const char* how = "none";           // "continue", "checkpoint" or "reset"
        double restore_ms = 0;
        double take_ms_total = 0;           // host time spent taking snapshots since open (includes alloc_ms_total)
        double alloc_ms_total = 0;          // of which buffer allocation
        long taken = 0, evicted = 0;
    };
    PrefixInfo prefix_info() const;

    // ---- save / restore of a prefilled sequence (M7.5) ------------------------------------------------------------------------------------------
    // save_state() writes everything a later decode needs after n_past() tokens to `path`: the token history, the recurrent state after the last position (GDN S / conv of every GDN layer,
    // PLE history, the MTP hidden state), and the KV / indexer / pooled-key rows [0, n_past) of every QSA layer (the MTP block's: [0, MTP positions), which is n_past after a prefill and less after plain window passes). `note` is an int32 payload of the caller (the
    // greedy token after the prefill, for example). load_state() does reset() and then restores exactly that; the logits of the next evaluation are bit-identical to those of an engine that
    // evaluated the same tokens (checked by `maavo-long --mode statecheck`). The file is valid for the same model file, the same KV type (int8 / F16) and MTP on / off; a fingerprint of the
    // model shapes and the options is checked, a mismatch fails with a reason. Not available without the window exec mode.
    // sequence(): the token history of the live state. A sequence with images cannot be saved (M11.3b: unavailable; park and spill can).
    bool save_state(const std::string& path, const std::vector<std::int32_t>& note, std::string& error);
    bool load_state(const std::string& path, std::vector<std::int32_t>& note, std::string& error);
    std::vector<std::int32_t> sequence() const;

    // ---- sessions: park / unpark of a sequence to pinned host memory (M10.2, docs/design/m10_concurrency.md section 4.1) -----------------------------------------------------
    // park() copies everything the sequence needs into a park image in a pinned host pool (the same set as save_state: history, recurrent state after the last position, PLE history,
    // MTP hidden state, the KV / indexer / pooled rows [0, n_past) of every QSA layer and the MTP block's rows [0, mtp_past)) and takes the session's prefix checkpoints along (at
    // most keep_ckpts, the highest positions). keep_live = false: the checkpoints are moved into the image and the engine is reset afterwards; true: they are copied and the engine
    // keeps running the sequence (a fork). unpark() does reset() and then restores the image exactly; with keep_image the image stays valid (its checkpoints are copied), otherwise
    // they are moved back and the caller drops the image. The pool is pinned memory allocated in blocks on demand up to the budget of park_configure() and never given back.
    // Failures (budget, nothing to park, allocation) come back as false / nullptr with a reason; nothing is skipped silently.
    struct ParkedState;   // defined in engine.cpp; hold it through ParkedPtr (shared_ptr: destroyable where the type is incomplete). It must not outlive the engine's pool (it holds a reference).
    using ParkedPtr = std::shared_ptr<ParkedState>;
    struct ParkIo {
        std::size_t bytes = 0;          // image bytes copied
        std::size_t pinned_bytes = 0;   // pool bytes the image occupies (whole pages)
        double ms = 0;                  // host wall time of the whole call
        double copy_ms = 0;             // of which the device copies (enqueue + sync)
        double alloc_ms = 0;            // of which pinned pool growth (park only)
        double kv_ms = 0;               // of which reset + KV growth before the copies (unpark only)
        int n_past = 0, n_ckpt = 0;
        bool incremental = false;       // park only: the rows already in the image were kept and only the rows written since (plus the fixed-size state) were copied (M10.2b)
    };
    struct ParkPoolInfo { std::size_t budget = 0, page = 0, allocated = 0, used = 0; int images = 0; double alloc_ms_total = 0; };
    bool park_configure(std::size_t budget_bytes, bool prealloc, std::string& error);
    ParkPoolInfo park_pool_info() const;
    // M10.2b incremental park: unpark(.., link = true) leaves the image in the pool and remembers that the live sequence started from it, and tracks the lowest position written
    // since. park(.., prev) with that image copies only the KV / indexer rows from there on plus the fixed-size state into it (prev is returned); anything else (another sequence ran,
    // the engine was reset, too many segments or dead bytes) makes a full park into a new image and frees prev. park_need(prev) is the pool bytes (whole pages) the call takes:
    // the extra pages of an incremental park, or those of a full image (prev is then given back by park(), count it as free).
    std::size_t park_need(const ParkedState* prev = nullptr) const;   // 0 when there is nothing to park
    bool park_is_incremental(const ParkedState* prev) const;
    ParkedPtr park(bool keep_live, int keep_ckpts, ParkIo& io, std::string& error, ParkedPtr prev = nullptr);
    bool unpark(ParkedState& s, bool keep_image, ParkIo& io, std::string& error, bool link = false);
    // What prefix_restore(tokens, n) would keep on the live state, or on the image after unpark (read only). lcp (optional) receives the common prefix with that history.
    int prefix_probe(const std::int32_t* tokens, int n, int* lcp = nullptr) const;
    int park_probe(const ParkedState& s, const std::int32_t* tokens, int n, int* lcp = nullptr) const;
    static const std::vector<std::int32_t>& parked_history(const ParkedState& s);
    static std::size_t parked_pinned_bytes(const ParkedState& s);
    static int parked_ckpts(const ParkedState& s);

    // ---- M10.6a: NVMe tier of parked sessions (spill files; platform_spill.h does the direct I/O) --------------------------------------------------------------
    // A spill file holds a park image stream as it is (fixed part + KV segments, dead bytes included), the chosen prefix checkpoints, and a header with the history, the segment table,
    // a hash per 16 MiB chunk and the identity of the writer (format version, build, model and layout fingerprints, and a caller tag). spill_configure() allocates the pinned staging
    // buffers (2 x kSpillSlots x 16 MiB) and needs the park pool. spill_write() writes the parked image `img` from its pool pages, or with img == nullptr the live sequence, streamed from
    // VRAM through the staging buffers (the engine keeps running it). Checkpoints: the highest `max_ckpts`, including settled decode. Nothing is skipped silently: any failure
    // (the file system, a full disk, a short transfer) returns false with the reason and removes the partial file.
    // Restoring is split so that the reads can start before the live session is parked: spill_restore_begin() reads and checks the header (a file of another build, model, layout or
    // tag fails here) and starts the reader threads, into new pool pages when `into_pool` and the pool has room (the image then stays in the pool, linked for an incremental park,
    // as unpark(.., link = true) does) or else into the staging slots. spill_restore_finish() does reset(), the KV growth and the device copies of each chunk as soon as it is read
    // and its hash matches. A failure leaves the engine reset (as a failed unpark does). Destroying a SpillRestore that was not finished stops its readers.
    struct SpillIo {
        std::size_t bytes = 0;          // file bytes moved (header, image stream with its dead bytes, checkpoints)
        std::size_t image_bytes = 0;    // of which the live bytes of the image (what an unpark copies)
        double ms = 0;                  // host wall time of the call (restore: begin + finish)
        double io_ms = 0;               // from the first disk request to the last completion
        double kv_ms = 0;               // restore: reset + KV growth
        double wait_ms = 0;             // restore: time the finish waited for reads
        double begin_ms = 0;            // restore: from begin to the start of finish (reads ran meanwhile)
        int n_past = 0, n_ckpt = 0;
        bool from_device = false;       // write: the live sequence was streamed from VRAM
        bool into_pool = false;         // restore: the image was read into the pool
    };
    struct SpillRestore;                // defined in engine.cpp
    using SpillRestorePtr = std::unique_ptr<SpillRestore, void (*)(SpillRestore*)>;
    static constexpr int kSpillSlots = 4;
    bool spill_configure(int threads, std::string& error);
    bool spill_write(const ParkedState* img, const std::string& path, std::uint64_t tag, int max_ckpts, SpillIo& io, std::string& error);
    SpillRestorePtr spill_restore_begin(const std::string& path, std::uint64_t tag, bool into_pool, std::string& error);
    // image: the pool image when it was read into the pool (linked to the live sequence), else nullptr
    bool spill_restore_finish(SpillRestorePtr job, ParkedPtr& image, SpillIo& io, std::string& error);
    // test hook: the next spill_write fails at its first write (1, as a full disk), the next restore fails at its first read (2, as an I/O error) or sees chunk 0 corrupted (3), or the producer throws after a copy (4)
    void debug_spill_fault(int kind);
    // Debug: called after every layer of every prefill chunk with the residual H [T][8192] (host copy; slow). Needs prefill_chunk > 0.
    void set_prefill_tap(std::function<void(int il, int T, int pos0, const float* H)> f);
    bool prefill_available() const;
    // M6.2 debug: the recurrent and cached state after n_past() tokens, as host floats: "gdn_S" (32 x 128 x 128) and "gdn_conv" (8192 x 3) of every GDN layer (ring slot of the last
    // position), "K", "V" ([n_past][512]), "idxraw" ([n_past][128]) and "pooled" ([n_past / 4][128]) of every QSA layer (F16 widened), "ple_hist" (9 x 8192, layer -1). Synchronises the stream.
    struct StateTensor { std::string name; int layer = -1; std::vector<float> data; };
    std::vector<StateTensor> state_snapshot(bool mtp = false) const;   // mtp: also the K / V / indexer rows of the MTP block, as layer n_layer, [mtp_past()] rows
    // Persistent mode debugging: after eval of the first `layer + 1` layers of the token (pending update applied) copy H
    // (8192 floats) to `h`. Runs the persistent kernel for that token only up to that layer (state is updated as usual).
    // Window mode (ExecMode::Window): evaluates tokens[0..n) at positions start_pos .. start_pos + n - 1 (start_pos must equal n_past(),
    // n = 1..4, start_pos + n <= 2048: the indexer top-k path is not part of the window kernel). Writes the greedy token after every
    // position to argmax[0..n) (lower id on ties) and, if logits != nullptr, n_vocab floats per position. Throws on error.
    void eval_window(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax, float* logits = nullptr);
    // Window mode: discards the positions >= to_pos (KV length and the recurrent states are those after position to_pos - 1).
    // Valid for start of the last window <= to_pos <= n_past(); anything older throws.
    void rollback(int to_pos);
    int window_start() const;            // first position of the last window (rollback limit)

    // ---- multi-session window (M10.3, docs/design/m10_concurrency.md section 2; window mode, expert kinds of decode_window.co) ------------------------------------------
    // Session 0 is the live sequence (the primary: its KV stays in the engine's per-layer regions). Sessions 1..S are secondaries: resident copies of a sequence, each with its own
    // recurrent-state ring of R snapshots and its KV / indexer rows (all QSA layers, the MTP block's included) in pages of kMsPage positions of a page pool, plus its history, its
    // MTP position count and kept MTP hidden state. eval_ms() evaluates tokens of up to four sessions in ONE pass of the decode_window_ms kernel (a separate code object; the C=1
    // kernels are unchanged); every token's logits and argmax are bit-identical to that session's own eval_window passes.
    // ms_configure: allocates the S rings (S x R x 63.1 MiB) and the page pool (pool_bytes, whole pages) from free VRAM with hipMalloc (in cache mode leave room with
    // cache_reserve_mib or cache_slots: the expert arena takes the free VRAM at open). R = 2..kRing (a secondary takes at most R - 1 tokens per pass). Fails with a reason; repeated
    // calls with the same S / R / pool keep everything, other values need every secondary dropped.
    bool ms_configure(int sessions, int ring, std::size_t pool_bytes, std::string& error);
    void ms_release();                                  // drops every secondary and frees the rings, the pool and the module's buffers (ms_configure again to use it)
    struct MsInfo {
        bool on = false;
        int sessions = 0, ring = 0;
        std::size_t page_bytes = 0, ring_bytes = 0, pool_bytes = 0;   // one page; all rings; the pool
        int pages = 0, pages_free = 0;
        bool int8 = false;
        std::uint64_t passes = 0;
        double copy_ms_last = 0;          // last ms_store / ms_load (host wall time)
    };
    MsInfo ms_info() const;
    int ms_append_pages(int sid, int n) const;  // additional pool pages for an eval_ms run, including retained pages after rollback
    // ms_store(sid): copies the live sequence (history, recurrent state of its last position, KV rows [0, n_past) of the trunk QSA layers and [0, mtp_past) of the MTP block, the
    // kept MTP hidden state) into secondary sid, replacing what it held (not for a sequence with images: M11.3b). The live sequence is unchanged. ms_load(sid): reset(), then the live sequence becomes an exact copy of
    // secondary sid (which keeps its copy). The rollback limit of the copy is its n_past. ms_drop(sid): gives its pages back.
    bool ms_store(int sid, std::string& error);
    bool ms_load(int sid, std::string& error);
    void ms_drop(int sid);
    int ms_n_past(int sid) const;                       // sid 0: n_past()
    std::vector<std::int32_t> ms_sequence(int sid) const;
    // One run per session: `n` tokens continuing session sid (its n_past is the start). At most 4 tokens in all, each session at most once, secondary runs at most ring - 1 tokens.
    struct MsRun { int sid = 0; const std::int32_t* tokens = nullptr; int n = 0; };
    // Writes the greedy token after every evaluated position to argmax[0..N) and, if logits != nullptr, n_vocab floats per position, in run order (pass rows). The window hidden
    // states of the pass rows (mtp_keep_hidden / mtp_draft hsel) are the pass rows too. Throws on error.
    void eval_ms(const MsRun* runs, int nruns, std::int32_t* argmax, float* logits = nullptr);
    // As eval_window_keep: the logits of every pass row stay on the device; sample_row(row, ...) then samples any session's row (pass the session's own history and RNG
    // index). spec_verify refuses after a multi-session pass (not implemented for pass rows); mtp_draft / mtp_keep_hidden concern the live sequence (its pass rows).
    void eval_ms_keep(const MsRun* runs, int nruns, std::int32_t* argmax);
    // As rollback(), for session sid (0: rollback()): positions >= to_pos are discarded; to_pos must lie in [first position of its last run, n_past].
    void ms_rollback(int sid, int to_pos);

    // ---- M10.4 scheduler support (docs/reports/task_m10.4_report.md) -----------------------------------------------------------------------------------------------
    // prefill_part: evaluates tokens[0..n) at n_past() .. as ONE PIECE of the prefill run [run.pos0, run.end) (run.pos0 <= n_past(), n_past() + n <= run.end). Pieces that
    // follow each other give the state, logits and prefix checkpoints of one uninterrupted prefill() of the run, provided every piece boundary is an even number of positions
    // after run.pos0 (the paired attention of M6.3): checkpoints are taken only where the uninterrupted call takes them, and the odd-end rule (a lone last token) applies only
    // to the piece that ends the run. A piece cut short by the prefill cancel callback is a piece too (it ends at a chunk boundary of the call). Same return value as prefill().
    struct PrefillRun { int pos0 = 0, end = 0; };
    int prefill_part(const std::int32_t* tokens, int n, const PrefillRun& run, std::int32_t* argmax_last = nullptr, const PrefillLogits* want = nullptr,
                     const std::vector<ImageInput>* images = nullptr);
    // ms_load_extend(sid): the live sequence (whose history must be a prefix of secondary sid's, e.g. the same session unparked at an earlier position) becomes secondary sid's
    // sequence WITHOUT a reset: only the KV rows the secondary added are copied, and the prefix checkpoints and the M10.2b park link of the live sequence stay. With an empty live
    // sequence it is ms_load(). The secondary keeps its copy.
    bool ms_load_extend(int sid, std::string& error);
    // Hidden state (the MTP's conditioning, hidden_size() floats) of row `row` of the last window / multi-session pass, copied to host memory (synchronous).
    int hidden_size() const;
    void window_hidden_to_host(int row, float* dst);
    // MTP catch-up of the live sequence from mtp_past() to n_past() with hidden states the caller kept: rows[i] = h_{mtp_past() + i}, n = n_past() - mtp_past() rows (each
    // hidden_size() floats, host memory). Position p is evaluated with token history[p] and h_{p-1} (the kept hidden state for the first). Afterwards mtp_past() == n_past() and the
    // kept hidden state is h_{n_past() - 1}, as after a speculative round that settled there.
    void mtp_catchup(const float* const* rows, int n);

    void eval_debug_layer(std::int32_t token, int pos, int layer, float* h, int stop_kind = -1);

    // M3.8 attribution harness (window mode, resident experts): loops one phase of the window kernel `reps` times in its own cooperative launch
    // (phase_bench.hip) over the real buffers and weights and returns the per-repetition time in microseconds (WG 0, barrier included).
    // mode = maavo_pk::PhaseBenchMode; hot: same layer / experts every repetition; U: expert union size of the MoE modes; flush_mb > 0 streams that many
    // MiB through the caches before each repetition (not timed). The engine state (recurrent states, scratch) is NOT preserved: use it last, in its own run.
    std::vector<double> phase_bench(int mode, int ntok, int reps, bool hot, int U, int flush_mb);

    // ---- expert cache (ExpertMode::Cache) ---------------------------------------------------------------------------------------------------------
    bool has_expert_cache() const;
    ExpertCacheStats cache_stats() const;      // counters since the last cache_reset_stats()
    void cache_reset_stats();
    void cache_sync();                          // between passes: digest every routing record, finish every refill copy and write every table change

    // ---- MTP draft (EngineOptions::mtp, window mode) ------------------------------------------------------------------------------------------
    // The trunk residual before the final mixer of every position of the last eval_window pass (the one with argmax or logits) stays on the device
    // (window pass hidden state); it is what the MTP block is conditioned on. Position p's MTP step takes the token x_p and the hidden state h_{p-1}
    // of the position before it (zeros at position 0).
    bool mtp_enabled() const;
    int n_vocab() const;                 // rows of the output head (M9.2)
    int mtp_head_rows() const;           // rows of the draft head (= mtp_vocab, or n_vocab for the full head)
    int mtp_past() const;                // MTP cache positions evaluated with true hidden states (the next mtp_draft starts there)
    // Copy the hidden state of window position i of the last eval_window pass into the "previous hidden" buffer (hsel = -1 below).
    void mtp_keep_hidden(int i);
    // Evaluates the MTP block for ncatch (1..8) tokens at positions pos0 .. pos0 + ncatch - 1 (pos0 <= mtp_past(): positions from pos0 on are recomputed); hsel[i] selects the hidden
    // state paired with ctoks[i]: >= 0 position hsel[i] of the last window pass, -1 the kept hidden state. Then nd (0..4) drafts: nd = 0 only fills the
    // cache; otherwise drafts[0] is the greedy token of the draft head after the last catch-up token and drafts[1..nd) come from further steps chained
    // on the device (no host round trip; with the full head each chained step is a separate launch). mtp_past() becomes pos0 + ncatch.
    void mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts);

    // V7 (EngineOptions::mtp_request_rows > 0, otherwise a no-op): gives the request rows of the draft head to the tokens of prompt[0..n) that have no row of their own yet,
    // latest use first; rows that are left keep the next entries of the list. The rows are a function of the list and of these tokens only, not of what the head held before.
    // decode() calls it once, before its first draft. Drafts of an earlier call cannot be verified afterwards: spec_verify throws.
    void mtp_request_rows(const std::int32_t* prompt, int n);
    std::vector<std::int32_t> mtp_row_tokens() const;   // token id of every row of the reduced draft head
    // Debug: compares every row of the reduced draft head on the device (head, embedding, both token maps) with the model file. Returns the number of wrong rows or map entries.
    long mtp_rows_audit();

    // ---- sampling (M5.3, window mode; semantics: core/sampling.h, kernels/hip/sampler.hip) ------------------------------------------------------------
    // The window logits of the last eval_window_keep pass stay on the device (row i = the distribution of the token after position start_pos + i).
    // hist[0..n_hist) is what the penalties look at (prompt + generated tokens including the token just fed); index / seed select the RNG draw (core/sampling.h: role 0).
    void eval_window_keep(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax);
    // M9.3: the next window pass will start at position `pos` with `token` (pos must be n_past(): positions pos - 1 and pos - 2 are evaluated). Gathers that token's embedding and
    // engram rows on a host thread now, while the caller runs other GPU work (the MTP draft); the next eval_window / eval_window_keep uses them when its first token and position match
    // and gathers them itself otherwise. A no-op unless EngineOptions::engram_prestage. Output is identical either way.
    void prestage_window(std::int32_t token, int pos);
    // M9.5b debug: top-2 logits (ids, values) and the FNV-1a hash of a stored window row (host copy; only used by MAAVO_M95B_TRACE)
    void debug_row(int row, std::int32_t id[2], float val[2], std::uint64_t* hash);
    std::int32_t sample_row(int row, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index);
    // M10.4: sample_row for n (1..4) rows of the last eval_ms_keep / eval_window_keep pass in one sampler launch, each with its own parameters, history, seed and index;
    // out[i] equals sample_row(rows[i], sp[i], hist[i], n_hist[i], seed[i], index[i]).
    void sample_rows(const int* rows, int n, const sampling::Params* const* sp, const std::int32_t* const* hist, const int* n_hist, const std::uint64_t* seed, const std::uint64_t* index,
                     std::int32_t* out);
    // Like mtp_draft, but the drafts are drawn from the draft distribution q (temperature, filters and penalties of `sp` applied to the reduced head's logits) by the
    // GPU sampler. nd = 1..3, reduced draft head only. hist includes the pending token; draft j sees hist + the drafts before it. The draw of draft j uses RNG index
    // index0 + j (role 1). The chain runs without host round trips (with penalties: one per step, the next history needs the previous draft).
    void mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                           std::uint64_t seed, std::uint64_t index0, std::int32_t* drafts);
    // V1: the same chain with a confidence gate: at most nd drafts, one host synchronisation between two steps. Returns the number of drafts to verify (drafts[0..return) are
    // valid, the RNG draws equal those of mtp_draft_sampled); *steps (optional) receives the number computed.
    int mtp_draft_gated(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                        std::uint64_t index0, const sampling::DraftGate& gate, std::int32_t* drafts, int* steps = nullptr);
    struct VerifyResult { int accepted = 0; std::int32_t token = 0; bool residual_empty = false; };
    // Exact speculative rejection sampling of the last eval_window_keep pass (window [pending, drafts[0..k)], k + 1 rows) against the drafts of the last
    // mtp_draft_sampled call: accepts the longest prefix, then draws the residual (accepted < k) or the bonus token. index0 = index of the first token of the round.
    VerifyResult spec_verify(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0);
    unsigned round_opts() const;
    // Task V2: one whole sampled round (mtp_draft_sampled or mtp_draft_gated, eval_window_keep, spec_verify) with overlapped host work; same tokens as the three calls. round_ready():
    // kRoundChain is set and the engine and the sampling parameters allow it. The window is [pend, drafts[0..k)] at start_pos. gate: k is the most drafts the round may use; the kernel
    // decides after every draw whether it computes the next one (the host checks the decision against DraftGate).
    struct RoundResult {
        VerifyResult v;
        double draft_ms = 0;        // call to last draft received
        int k = 0;                  // drafts verified (without a gate: the k asked for)
        int steps = 0;              // drafts computed
        bool fallback = false;      // a candidate list overflowed: (part of) the round ran on the ordinary path
    };
    bool round_ready(const sampling::Params& sp) const;
    const char* round_blocker(const sampling::Params& sp) const;   // why a sampled round cannot run fused (null: it can, or kRoundChain is off)
    void note_round_ordinary(const char* why);                     // counts such a round; logs each reason once
    RoundResult sampled_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                              std::uint64_t index0, std::int32_t pend, int start_pos, std::int32_t* drafts, std::int32_t* argmax, const sampling::DraftGate* gate = nullptr);
    // A round whose k (1..3) drafts are given: tokens copied from the text (core/copy_draft.h) instead of drafts of the MTP block, which only catches up. A draft is accepted when it equals the
    // token that plain sampling draws from its row (RNG role 0, index0 + row), so the tokens are those of plain sampling with the same seed. Needs round_ready(sp).
    RoundResult copy_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                           std::uint64_t index0, std::int32_t pend, int start_pos, const std::int32_t* drafts, std::int32_t* argmax);
    // The same decision for the last eval_window_keep pass (window [pending, drafts[0..k)]), for every sampling setting: one sampler launch per row until a draft is rejected.
    VerifyResult verify_copied(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0);
    unsigned long long sampler_residual_empty() const;   // rounds whose residual weights summed to 0 (expected 0)

    // Debug taps (host copies after a sync). Names follow the CPU reference hooks: "inp_hc" (il = -1, 8192),
    // "mixer_out" (2048), "ffn_out" (2048), "l_last" (8192), "result_norm" (il = -1, 2048). When set, every eval syncs
    // after each layer, so it is slow.
    using DebugHook = std::function<void(const char* name, int il, const float* data, int n)>;
    void set_debug_hook(DebugHook hook);

private:
    Engine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maavo::engine
