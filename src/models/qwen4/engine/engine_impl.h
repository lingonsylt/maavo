#pragma once
// The inside of Engine, for its source files engine_*.cpp only.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <stdexcept>

#include "core/clock.h"
#include "core/quant/dequant.h"
#include "core/threads.h"
#include "gpu/device.h"
#include "gpu/gemv.h"
#include "gpu/module.h"
#include "gpu/sampler.h"
#include "gpu/vmm.h"
#include "models/qwen4/engine/decode_program.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/file_variant.h"
#include "models/qwen4/engine/head_sketch.h"
#include "models/qwen4/engine/moe.h"
#include "models/qwen4/engine/prefill.h"
#include "models/qwen4/engine/recurrent.h"
#include "models/qwen4/engine/vision_gpu.h"
#include "models/qwen4/engine/weights.h"
#include "platform/platform.h"

namespace maavo::engine {

static_assert(kMaxWindow == maavo_pk::kWMax && kMaxDrafts == maavo_pk::kMaxDraft);

using gpu::DeviceBuffer;
using gpu::ExpertPtrsHost;
using gpu::MoeKind;
using gpu::WType;
using model::ModelConfig;

constexpr int E = 2048, HC = 4, HD = 8192, NV = 32, CD = 8192, FF = 512;

inline std::string blk(int il, const char* s) { return "blk." + std::to_string(il) + "." + s; }

inline std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct Slot {
    const void* src;
    std::size_t bytes;
    const void** dst;
};

// The pinned host memory of parked sessions: pages of kPage bytes in blocks of kBlock bytes, which are allocated when they are needed, up to the budget, and kept until the engine closes. A block
// takes some tens of milliseconds, so Engine::park_reserve allocates ahead.
struct ParkPool {
    static constexpr std::size_t kPage = std::size_t(16) << 20;
    static constexpr std::size_t kBlock = std::size_t(64) << 20;
    std::size_t budget = 0;
    std::vector<std::uint8_t*> blocks;
    std::vector<std::uint8_t*> free_pages;
    std::size_t allocated = 0, used = 0;
    int images = 0;
    double alloc_ms_total = 0;
    ~ParkPool() { for (std::uint8_t* b : blocks) (void)hipHostFree(b); }
    std::size_t can_take() const { return free_pages.size() * kPage + (budget > allocated ? (budget - allocated) / kBlock * kBlock : 0); }
    bool can_grow() const { return allocated + kBlock <= budget; }
    // One more block
    void grow() {
        const auto t0 = std::chrono::steady_clock::now();
        void* b = nullptr;
        const hipError_t e = hipHostMalloc(&b, kBlock, hipHostMallocDefault);
        if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: hipHostMalloc of a park pool block failed: ") + hipGetErrorString(e));
        blocks.push_back(static_cast<std::uint8_t*>(b));
        allocated += kBlock;
        for (std::size_t o = 0; o < kBlock; o += kPage) free_pages.push_back(static_cast<std::uint8_t*>(b) + o);
        alloc_ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // Pages for `bytes`; grows the pool when it has too few. Throws with the reason.
    std::vector<std::uint8_t*> take(std::size_t bytes, double& alloc_ms, bool new_image = true) {
        const std::size_t np = (bytes + kPage - 1) / kPage;
        const double before = alloc_ms_total;
        while (free_pages.size() < np) {
            if (!can_grow())
                throw std::runtime_error("park pool budget: the image needs " + std::to_string(np * kPage >> 20) + " MiB, " + std::to_string(free_pages.size() * kPage >> 20) +
                                         " MiB free and " + std::to_string((budget - std::min(budget, allocated)) >> 20) + " MiB not yet allocated of a " + std::to_string(budget >> 20) + " MiB budget");
            grow();
        }
        alloc_ms += alloc_ms_total - before;
        std::vector<std::uint8_t*> out(free_pages.end() - static_cast<std::ptrdiff_t>(np), free_pages.end());
        free_pages.resize(free_pages.size() - np);
        used += np * kPage;
        if (new_image) ++images;   // false: more pages for an image that already exists (incremental park)
        return out;
    }
    void give(std::vector<std::uint8_t*>& pages) {
        used -= pages.size() * kPage;
        free_pages.insert(free_pages.end(), pages.begin(), pages.end());
        pages.clear();
        --images;
    }
};

struct PrefixInfoState {
    int lcp = 0, kept = 0;
    const char* how = "none";
    double restore_ms = 0, take_ms = 0, alloc_ms = 0;
    long taken = 0, evicted = 0;
};

struct SpillStaging;  // pinned staging slots of the park spill tier (defined with Engine::spill_write)

struct Engine::Impl {
    std::function<void(const char*)> ph_cb;   // open-phase timer, set only during Engine::open
    void ph(const char* n) { if (ph_cb) ph_cb(n); }
    const gguf::GgufFile* file = nullptr;
    std::unique_ptr<gguf::GgufFile> mtp_gguf;   // --mtp-file: source of the "blk.<n_layer>." tensors (kept open: tensors are mmap views)
    ModelConfig cfg;
    EngineOptions opt;
    EngineStats st;
    ExpertMode mode = ExpertMode::Vram;
    DebugHook hook;
    int device = 0;                     // HIP ordinal
    hipStream_t stream = nullptr;

    std::unique_ptr<gpu::GemvKernels> gemv;
    std::unique_ptr<gpu::MoeKernels> moe;
    std::unique_ptr<gpu::Launcher> ops;
    std::uint64_t nl = 0;   // launches outside ops (GEMV, quantize, MoE)

    // weights
    std::vector<LayerW> layers;
    HcW head_hc;
    Lin output;
    const gguf::TensorInfo* tok_embd = nullptr;
    const gguf::TensorInfo* engram = nullptr;
    quant::DequantFn embd_deq = nullptr, engram_deq = nullptr;
    std::size_t embd_row_bytes = 0, engram_row_bytes = 0;
    bool ple_quant = false;     // the PLE projections are quantized (AD-IQ4_XS), not BF16
    std::unique_ptr<gpu::Launcher> evar;   // engram_var.co: the op of ExecMode::Ops that reads a Q4_1 engram table
    DeviceBuffer dense_arena, expert_vram, state, scratch, expert_tables;
    std::vector<gpu::Pinned<std::uint8_t>> pinned;   // the experts of every block, unless they are in VRAM, and behind them the output matrix if that is in host memory too (head_far)
    struct ExpertStore { ExpertGeom g; const std::uint8_t* at = nullptr; };
    std::vector<ExpertStore> experts;   // of every block: where its 256 records are, in pinned memory or VRAM, and their layout
    // Expert cache (ExpertMode::Cache)
    gpu::VmmRegion slot_vmm;            // the slot-major arena (2 MiB chunks, all mapped at open); its top chunks are also mapped into KV ranges
    std::size_t cache_pitch = 0;        // bytes of one slot row
    std::size_t cache_head = 0;         // bytes of the MTP block's cells, in front of the rows
    int cache_lend = 0;                 // slots lent to the batched prefill
    // EngineOptions::vram_room_mib: the arena has only the rows that the KV cache and the prefill can ask for. The others lie in memory of their own and come and go
    std::function<std::size_t()> free_vram;   // null: the cache keeps its size
    std::vector<DeviceBuffer> more_rows;
    double vram_look = 0, vram_grow = 0;      // no look at the counter, no growth before these times
    std::function<void(int)> on_progress;     // set_prefill_progress()
    void follow_vram();
    int grow_cache(int rows);
    void cache_changed();                     // the stats
    // Per QSA layer six regions (K, V, Ks, Vs, raw and pooled keys of the indexer), all mapped at open (see EngineOptions::kv_initial_positions). The arena is declared above kvr: the KV
    // ranges alias its handles and are released first.
    // The raw keys of four positions make one pooled key and are never read again. So all chunks of their region share the memory of the first raw_ring ones, which hold what a pass writes.
    static constexpr int kRawKeys = 4;
    std::vector<gpu::VmmRegion> kvr;
    std::vector<int> kv_layer;          // layer index of every kvr group
    bool kv_grow = false;
    int kv_pos = 0;                     // positions addressable in every region (handed over: dedicated, or aliased with its slot rows retired and the chunk zeroed)
    int kv_cap_pos = 0;                 // positions the static mapping can address at most
    std::vector<int> kv_nded;           // per region: leading chunks backed by dedicated physical memory
    std::vector<int> kv_alias_first;    // sorted: the first position count at which each aliased chunk (in hand-over order) comes into use; alias a = arena chunk (A - 1 - a)
    std::size_t kv_buf_bytes(int b, std::size_t n) const;
    int raw_ring() const;
    int kv_chunks_for(int b, int n) const;                  // chunks of memory that buffer b needs for n positions
    int kv_first_pos(int b, int c) const;                   // smallest n with kv_chunks_for(b, n) > c
    std::unique_ptr<gpu::Launcher> cache_ops;
    void dev_zero(void* p, std::size_t n);   // shader zero fill (n multiple of 16)
    std::vector<std::size_t> kv_zeroed;      // per region: bytes already zeroed
    void kv_map_dedicated(int target);       // allocate(): reserve done; map the first chunks of every region to its own physical memory
    void kv_static_map();                    // open, after setup_cache(): extra dedicated chunks from the free VRAM, the rest aliased to the arena's top chunks
    void kv_ensure(int npos);                // the range check before any kernel touches KV: makes positions [0, npos) addressable (logical growth)
    // KV overrun guard. The KV ranges alias the top slot rows of the expert arena, so a position beyond kv_pos does not fault, it corrupts expert slots.
    //  - kv_check: host assert at every launch site, independent of kv_ensure: the positions [first, first + n) must be addressable, and every arena chunk that an addressable KV chunk
    //    aliases must lie in a retired slot row. Always on (a few integer compares per pass).
    //  - device check: code objects built with MAAVO_KV_GUARD=1 compare every KV access with the limit kvg_push() keeps in their g_kvg; kvg_poll() throws after the pass.
    void kv_check(int first, int n, const char* who) const;
    void kvg_push();                         // limit of the device guard := kv_pos (every module that has the guard)
    void kvg_poll(const char* who);          // after a pass: throws when a guarded kernel reported a KV access beyond the limit
    bool kvg_device = false;                 // the window code object carries the device guard
    bool dbg_skip_kv_ensure = false;         // test hook (Engine::debug_skip_kv_ensure): kv_ensure does nothing, as if a path forgot it
    int dbg_kvg_limit = -1;                  // test hook (Engine::debug_kv_guard_limit): limit pushed to the device guard instead of kv_pos
    void kv_grow_to(int target);
    void kv_zero_active();                   // zero the addressable bytes that were not zeroed yet
    void kv_shrink();                        // reset(): the KV above the initial positions is handed back and the retired slot rows return to the cache
    void kv_update_stats();
    int kv_alias_count(int n) const { return int(std::upper_bound(kv_alias_first.begin(), kv_alias_first.end(), n) - kv_alias_first.begin()); }
    int kv_rows_for(int alias_chunks) const;                // slot rows that must be retired so that the top `alias_chunks` arena chunks lie entirely in retired rows
    std::size_t kv_bytes_for(int target) const;
    DeviceBuffer cache_rng;             // [n_bind] PCacheRng records (table pointer ranges), filled by the cache controller
    std::unique_ptr<ExpertCache> cache;
    std::vector<std::vector<float>> converted;
    std::vector<std::vector<std::uint16_t>> routers;
    Recurrent rec;                      // of the live sequence, in `state`
    gpu::Pinned<float> h_image;         // [fixed_bytes()]: a state image on its way to a checkpoint (image_buffer())
    // Batched prefill
    std::unique_ptr<Prefiller> pf;
    Engine::PrefillInfo pf_info;
    void setup_prefill();

    // scratch (device)
    float *H, *xn, *lo, *z, *gate, *a, *inj, *y, *Eg, *key, *value, *qkvz, *ba, *u, *beta, *gdec, *og, *Qf, *Kp, *Vp,
        *Ik, *Iq, *Qn, *IQn, *scores, *O, *rlog, *wts, *moe_h, *moe_part, *moe_out, *shg, *shu, *shh, *shout, *logits,
        *yffn;
    int *sel, *nsel, *ids, *amax;
    std::int8_t* xq;
    void* xm;
    std::uint8_t* eng_dev;
    // pinned host staging
    gpu::Pinned<float> h_H;
    gpu::Pinned<std::uint8_t> h_eng;

    std::vector<std::int32_t> history;
    int n_past = 0;
    float theta_scale = 0;

    // ---- images --------------------------------------------------------------------------
    std::unique_ptr<gguf::GgufFile> vision_file;
    std::unique_ptr<VisionGpu> vision;             // null: no images
    std::vector<ImageSpan> images;                 // of the live sequence: every image that starts before n_past
    using ImageRows = std::shared_ptr<const std::vector<float>>;
    std::vector<std::pair<std::uint64_t, ImageRows>> image_rows;   // encoder output by image hash, latest use last, at most kImageRowBytes
    void open_vision();
    ImageRows find_image_rows(std::uint64_t hash);
    std::vector<ImageSpan> merge_images(const std::vector<ImageInput>* in, int end) const;
    PrefillImages prefill_images(std::vector<ImageSpan> spans, const std::vector<ImageInput>* in, int first);
    // Rotary positions of a pass that starts at rank `first`
    maavo_pk::PImagePos image_pos(int first, const char* who) const;

    // ---- decode kernels (decode_program.h) ----------------------------------------------------
    int wgs = 0;                                   // workgroups of every decode launch
    int wall_khz = 0;                              // the device's wall clock: ticks per millisecond
    unsigned launches = 0;                         // of decode kernels
    DecodeProgram trunk;                           // the window pass
    DeviceBuffer trunk_layers;                     // its PLayer [n_layer]
    // The output matrix on the host: the pinned copy next to the experts, which the kernels read (head_far), or the model file. In VRAM: its sketch, with the bits for the second look (head_sketch.h,
    // decode_head.h; null: no screened head), and all of it unless head_far
    const std::uint8_t *output_host = nullptr, *head_sketch = nullptr, *head_fine = nullptr;
    bool head_far = false;
    struct Kernels { std::unique_ptr<DecodeObject> window[maavo_pk::kWMax], draft; };
    std::vector<Kernels> kernels;                  // [0]: the engine's own; the others: Engine::debug_add_kernels, null for an object that the directory did not have
    std::size_t kernels_used = 0;                  // Engine::debug_select_kernels
    const DecodeObject& window_kernel(int n) const { const auto& k = kernels[kernels_used].window[n - 1]; return k ? *k : *kernels[0].window[n - 1]; }
    const DecodeObject& draft_kernel() const { const auto& k = kernels[kernels_used].draft; return k ? *k : *kernels[0].draft; }
    gpu::Pinned<maavo_pk::PInputs> in;             // what the host gives a window pass
    maavo_pk::PSched* h_sched = nullptr;           // in->sched: the expert cache as a pass finds it, and the miss lanes; null without the cache
    std::unique_ptr<gpu::Module> fold_mod;         // gdn_fold
    gpu::Kernel f_fold;
    template <class F>
    void each_decode_module(F f) const {
        for (const Kernels& k : kernels) {
            for (const auto& w : k.window) if (w) f(w->module());
            if (k.draft) f(k.draft->module());
        }
    }
    void setup_decode();
    maavo_pk::PLayer decode_layer(int il) const;
    void decode_dimensions(maavo_pk::PGlobalW& g) const;
    // Throws instead of taking fewer than asked for: the workgroups that compute must stay at least kMinWg
    void set_streamers(const Streamers& s);
    // One launch. Its number tells the records it leaves in the scratch memory from those of the launch before
    template <class Token, class... A>
    void launch(const DecodeObject& k, const DecodeProgram& p, Token& tk, const A&... more) {
        launches = launches % (maavo_pk::kNoEngram - 1) + 1;   // neither 0 nor kNoEngram: PInputs::engram_of
        tk.seq = launches;
        k.launch(stream, p, tk, more...);
    }
    unsigned missed_before = 0;                    // Ctl::missed of the trunk after the last window pass
    // Receives the state of the cache for a pass whose missing experts go to lanes of their own (decode_moe.h); null: they are computed by whoever comes across them
    maavo_pk::PSched* pass_sched() const { return h_sched && h_sched->lanes > 0 ? h_sched : nullptr; }
    void end_window(int n, ExpertCache::PassGuard& pg, const char* who);
    void abandon(ExpertCache::PassGuard& pg, const DecodeProgram& p) noexcept;
    // ---- the host's inputs of a window pass (PInputs) -----------------------------------------------------------------------------------
    const platform::MappedFile* engram_map = nullptr;   // the mapping of the shard that holds the engram table
    void engram_row(std::int64_t row, std::uint8_t* dst) const { std::memcpy(dst, engram->data + std::size_t(row) * engram_row_bytes, engram_row_bytes); }
    // Starts the reads of the given rows together (a hint): rows that are not in memory then cost the time of one read, not of one each
    void engram_prefetch_rows(const std::int64_t* rows, int n) const;
    struct Position { std::int32_t tok, p1, p2; };   // a token and the two before it (-1: none): they choose its engram rows
    static Position before(const std::vector<std::int32_t>& sequence, int pos) {   // the one in front of position pos
        const auto at = [&](int i) { return i >= 0 ? sequence[static_cast<std::size_t>(i)] : -1; };
        return {at(pos - 1), at(pos - 2), at(pos - 3)};
    }
    static Position behind(const Position& p, std::int32_t tok) { return {tok, p.tok, p.p1}; }
    void put_embedding(int slot, std::int32_t tok) { embd_deq(embedding_row(tok), in->emb[slot], E); }
    void put_engram(int slot, const Position* t, int n);
    void give_engram(unsigned of) { std::atomic_ref<unsigned>(in->engram_of).store(of, std::memory_order_release); }
    int win_start = 0, win_n = 0;
    bool win_head_valid = false;                  // the last window pass left the final residual of its positions in Hb (it ran the head phases)
    int win_hcur = 0;                             // residual ping-pong buffer holding the final residual after a pass (parity of the A0 phases)
    bool use_ring() const { return opt.exec == ExecMode::Window; }
    // ---- MTP draft --------------------------------------------------------------------------------------------------------------------------
    struct Mtp {
        bool on = false;
        int rows = 0;                              // of the draft head
        int expert_kind = 0;                       // of its block (mtp_expert_kind_of)
        Lin eh_proj;
        const float *enorm = nullptr, *hnorm = nullptr;
        HcW head_hc;
        DecodeProgram chain;
        DeviceBuffer table;                        // PMtp
        DeviceBuffer memory;                       // the arrays below and the input vectors of PMtp
        float* hprev = nullptr;                    // [HD]: kept hidden state
        float* logits = nullptr;                   // [rows]: of a draft that the general sampler draws
        int *d_tok = nullptr, *d_row = nullptr;    // [kMaxDraft]: the drafts
        gpu::Pinned<float> h_emb;                  // [kMaxCatch][E]: embeddings of the catch-up tokens
        DeviceBuffer head_rows, idmap;             // of every row: the row of the output matrix, as in the file; the token
        gpu::Pinned<std::uint8_t> emb;             // of every row, the row of token_embd, as in the file
        DeviceBuffer sketch;                       // of head_rows (head_sketch.h); empty: the drafts have no screened head
        std::vector<std::int32_t> idmap_h;
        // rows [rows - req_rows, rows) follow the request (Engine::mtp_request_rows)
        int req_rows = 0;
        int head_row = 0;                          // bytes of a row of head_rows
        std::vector<std::int32_t> fill;            // list entries for request rows the prompt does not need, best first
        std::vector<std::uint8_t> fixed;           // [n_vocab] 1: the token has a permanent row
        std::vector<std::uint32_t> mark;           // [n_vocab] stamp of the last call that saw the token
        std::uint32_t stamp = 0;
        std::unique_ptr<gpu::Module> rows_mod;
        gpu::Kernel rows_fn;
        gpu::Pinned<int> h_rows;                   // arguments of draft_rows
        std::uint64_t rows_epoch = 0, draft_epoch = 0;   // spec_verify: the drafts were drawn with the rows the head has now
        int n = 0;                                 // MTP positions evaluated with true hidden states
        std::size_t dense_bytes = 0;
    } mtp;
    const std::uint8_t* embedding_row(std::int32_t id) const { return tok_embd->data + static_cast<std::size_t>(id) * embd_row_bytes; }
    void mtp_request_rows(const std::int32_t* prompt, int n);
    // ---- sampling ----
    std::unique_ptr<GpuSampler> smp;
    RoundMode rounds = RoundMode::Fused;
    // Buffers of the fused sampled round
    struct Round {
        DeviceBuffer lists;                           // [kMaxDraft] of the drafts, [kWMax] of the verification
        maavo_rnd::CandList *cd = nullptr, *cv = nullptr;
        gpu::Pinned<maavo_rnd::RoundMail> mail;       // coherent
        unsigned seq = 0;
        std::vector<const char*> said;                // round_blocker reasons already logged
        double wait_ms[maavo_pk::kWMax + 1] = {};     // per window size: estimate of the time from its launch to the mail (0: none yet), see round_wait
        int fail_at = 0, fail_skip = 0;               // Engine::debug_fail_round
        bool fail(int where) {
            if (fail_at != where || fail_skip-- > 0) return false;
            fail_at = 0;
            return true;
        }
    } rnd;
    void setup_round();
    maavo_rnd::RoundVerify verification(const sampling::Params& sp, std::uint64_t seed, std::uint64_t index0) const;
    bool round_wait(const unsigned long long* tag, int shift, const char* kernel, double sleep_ms);
    // What the last window pass has left in trunk.g.logits: of every row all logits, or as many of the best ones. The others are lower then, but not right: the screened head does not compute them.
    static constexpr int kNoLogits = -1, kAllLogits = 0;
    int win_logits = kNoLogits, win_rows = 0;      // win_rows: number of rows
    bool full_head = false;                        // Engine::debug_full_head
    const std::uint8_t* matrix_copy = nullptr;     // of a matrix in host memory, for passes that compute all logits (place_matrix)
    float* end_hidden = nullptr;                   // device [HD]: after a prefill the residual streams behind its last position. Mtp::hprev, or without an MTP block
    DeviceBuffer own_hidden;                       // this
    bool prefill_end = false;                      // the sequence ends where a prefill has ended: end_hidden is valid
    void head_pass(std::int32_t* argmax, int keep);
    void ops_head(float* host_logits, std::int32_t* argmax);
    const char* sketch_blocker(std::size_t rows) const;
    static int best_needed(const sampling::Params& sp);
    int screened(const std::uint8_t* sketch, int keep) const;
    void head_args(maavo_pk::PTokenW& tk, bool argmax, int keep) const;
    void place_matrix(maavo_pk::PTokenW& tk);
    void drop_matrix();
    void check_logits(const char* who, int row, const sampling::Params& sp) const;
    bool win_was_ms = false;                       // the last window pass was an eval_ms pass (rows are pass rows of several sessions: spec_verify refuses)
    GpuSampler& sampler();
    int mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                           std::uint64_t seed, std::uint64_t index0, std::int32_t* drafts, const sampling::DraftGate* gate = nullptr, int* n_steps = nullptr);
    void setup_mtp();
    maavo_pk::PTokenM chain_args(const char* who, int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd);
    void end_chain(const int* routes, int steps, ExpertCache::PassGuard& pg, const char* who);
    void mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts);
    const float* win_hidden(int i) const { return trunk.g.Hb + (static_cast<std::size_t>(win_hcur) * maavo_pk::kWMax + i) * HD; }
    struct WindowJob {
        const std::int32_t* tokens = nullptr;
        int n = 0, start_pos = 0;
        std::int32_t* argmax = nullptr;            // [n]: the best token of every row
        float* logits = nullptr;                   // [n][n_vocab]
        int keep = kNoLogits;                      // the logits that the caller will look for in trunk.g.logits, as in win_logits
        int staged = 0;                            // the inputs of so many tokens are in place already
        int drafts = 0;                            // PTokenW::drafts
        maavo_rnd::RoundVerify verify{};           // with a mail: the pass verifies its drafts, and the host waits for the mail instead of the stream
    };
    void eval_window(const WindowJob& w);
    void run_window(const char* who, const DecodeObject& kernel, maavo_pk::PTokenW& tk, const Position* t, int n, int staged, float* logits, const maavo_pk::PTokMs* sessions = nullptr);
    void setup_cache();
    void check_bad_ptr(const maavo_pk::Ctl& c);

    // ---- multi-session window (Engine::ms_configure, eval_ms; definitions at the end of this file) --------------------------------------------------------
    struct MsSess {
        bool used = false, pt_dirty = false;
        int n_past = 0, win_start = 0, mtp_n = 0;
        std::vector<std::int32_t> history;
        std::vector<std::vector<int>> pages;      // [QSA layer index qi][page] pool page of positions [1024 page, 1024 page + 1024)
        Recurrent rec;                            // in Ms::rings
    };
    struct Ms {
        bool on = false;
        int S = 0, R = 0;                          // secondaries (descriptor slots 1..S), their ring slots
        std::unique_ptr<DecodeObject> window[maavo_pk::kMsTokens];
        DeviceBuffer rings, pool, scales, pt, desc, hprev;
        std::size_t page_bytes = 0, ring_bytes = 0, rowb = 0;
        int npages = 0, maxpg = 0, nq = 0;
        std::vector<int> free_pages;
        std::vector<int> pt_host;                  // [kMsSlots][nq][maxpg] mirror of pt
        std::vector<MsSess> sess;                  // [kMsSlots]; slot 0 is the live sequence (its fields unused)
        std::uint64_t passes = 0;
        double copy_ms = 0;
        maavo_pk::PSessDesc* desc_dev() const { return desc.as<maavo_pk::PSessDesc>(); }
    } ms;
    void ms_setup(int S, int R, std::size_t pool_bytes);
    void ms_desc_upload();
    int ms_append_pages(int sid, int n) const;
    void ms_pages_ensure(int sid, int qi, int npos);
    void ms_pt_upload(int sid);
    void ms_copy_kv(int sid, int qi, int rows, bool to_sess);
    void ms_free_pages(int sid);
    // Rows [r0, r1) of QSA layer qi between the live sequence's flat KV and secondary sid's pages (pooled keys: the groups of 4 those rows touch)
    void ms_copy_kv_range(int sid, int qi, int r0, int r1, bool to_sess);
    const float* const* hsrc_ovr = nullptr;        // mtp_catchup: hidden-state pointers of the catch-up rows (instead of hsel)
    DeviceBuffer catch_h;                          // mtp_catchup: device staging of kMaxCatch hidden rows
    void eval_ms(const Engine::MsRun* runs, int nruns, std::int32_t* argmax, float* host_logits, int keep = kNoLogits);

    ~Impl();

    // ---- binding -------------------------------------------------------------------------------
    const gguf::TensorInfo* find(const std::string& name);
    void shape(const gguf::TensorInfo* t, std::uint64_t a, std::uint64_t b, std::uint64_t c);
    std::vector<Slot> plan;
    // Pages of a model tensor that has been copied away are dropped from this process's mapping and from the page cache
    void evict_range_any(const void* p, std::uint64_t n) const;
    void evict_source(const gguf::TensorInfo* t) const { evict_range_any(t->data, t->n_bytes); }
    void bind_lin(Lin& L, const std::string& name, std::uint64_t n_in, std::uint64_t n_out);
    void bind_f32(const float*& dst, const std::string& name, std::uint64_t n);

    // The router of a block, in BF16. The files store it as F32, but the model was published in BF16, so that half of the bytes are zero: every pass would read them for nothing.
    void bind_router(Lin& L, const std::string& name);

    struct ExpertSrc {
        const gguf::TensorInfo *g, *u, *d;
    };
    std::vector<ExpertSrc> expert_src;

    void bind_all();

    // ---- ops -----------------------------------------------------------------------------------
    template <class... A>
    void L(const char* k, unsigned grid, unsigned block, A... a) {
        ops->launch(k, grid, block, stream, a...);
    }
    void quantize(const float* x, int cols);
    // y = W x. For quantized weights x must have been passed to quantize() just before (xq / xm).
    void lin(const Lin& l, const float* x, float* y);
    void tap(const char* name, int il, const float* dev, int n);

    // a = hyper-connection mix of H (spec 3.4); inj (hc floats) is written when the down projection has inject rows.
    void hc_mix(const float* Hs, const HcW& w, float* a_out, float* inj_out);

    void ple(const LayerW& Lw);

    void gdn_layer(const LayerW& Lw);

    void qsa_layer(const LayerW& Lw, int il, int pos);

    // Tests: `chooser` replaces the router's choice. The weights are the router's probabilities of the experts it takes, scaled to a sum of 1.
    RouteHook chooser;
    void choose_experts();
    void moe_layer(const LayerW& Lw);

    int cur_il = 0;
    bool hc_attn_half = false;
    void layer(int il, int pos);

    // ---- memory --------------------------------------------------------------------------------
    void allocate(std::string& why);
    void reset_state();

    // ---- recurrent state (recurrent.h) ---------------------------------------------------------------------------------------------------------
    void launch_fold(maavo_pk::PFoldJob f) {
        f_fold.launch(static_cast<unsigned>(rec.blocks() * NV), maavo_pk::kGH, stream, f);
    }
    // S of the live sequence takes the steps of the tokens evaluated so far. They cannot be taken back afterwards.
    void settle();
    // There is no pass any more whose tokens could be taken back or whose rows could be read
    void no_window();
    // The sequence ends in front of position pos from now on. The recurrent state stands there already.
    void stand_at(int pos);
    // The state in front of position pos, from one sequence to another (async)
    void copy_state(const Recurrent& from, Recurrent& to, int pos);
    // A state image as checkpoints, parked images and state files hold it: StateImage, then the kept hidden state of the MTP block
    std::size_t image_bytes() const { return StateImage::size(rec.blocks()) * 4 + (mtp.on ? std::size_t(HD) * 4 : 0); }
    float* image_buffer();
    // Writes the image of the state in front of position pos into image_buffer() (async). The sequence stays as it is.
    void write_image(int pos);
    // Where the parts of an image lie on the device, for a sequence of pos positions: to read them (after settle()) or to write them (the caller sets the base)
    using Ranges = std::vector<std::pair<std::uint8_t*, std::size_t>>;
    Ranges state_ranges(int pos) const;

    int rows_of(std::size_t qi, int np, int mtp_n) const { return kv_layer[qi] == static_cast<int>(cfg.n_layer) ? mtp_n : np; }
    // Per QSA layer the raw keys of four positions, among them those of an incomplete last block (kRawKeys)
    Ranges raw_ranges(int np, int mtp_n) const;
    // What a checkpoint holds, and a saved session besides the rows of its KV cache
    Ranges fixed_ranges(int np, int mtp_n) const;
    std::size_t fixed_bytes() const { return image_bytes() + kv_layer.size() * kv_buf_bytes(kRawKeys, 4); }

    // ---- prefix cache -------------------------------------------------------------------------------------------------------------------
    struct Ckpt {
        int pos = 0;                                   // tokens evaluated; the snapshot is the recurrent state after position pos - 1
        std::uint64_t hash = 0;                        // FNV-1a of tokens[0..pos)
        std::unique_ptr<std::uint8_t[]> blob;
    };
    std::vector<Ckpt> ckpts;                           // sorted by pos
    std::shared_ptr<ParkPool> park_pool;               // Engine::park_configure; null: parking unavailable
    std::shared_ptr<SpillStaging> spill;               // Engine::spill_configure; null: no spill tier
    // A prefill can go on from the live sequence: the MTP block has all its tokens, and no failed evaluation has lost its recurrent state
    bool can_continue() const { return (!mtp.on || mtp.n == n_past) && !rec.lost(); }
    // The decision of prefix_restore on any (history, n_past, can continue, checkpoints) set: returns kept, *best = the checkpoint to load (nullptr: continue or reset)
    static int restore_plan(const std::vector<std::int32_t>& hist, int np, bool can_go_on, const std::vector<Ckpt>& ck, const std::int32_t* tokens, int n, const Ckpt** best,
                            const char** how, int* lcp_out);
    // Lowest position written since the live sequence was unpark-linked to an image (rows below it are the image's rows); lw_np for the main layers, lw_mtp for the MTP block
    std::uint64_t link_uid = 0;
    int lw_np = 0, lw_mtp = 0;
    // What a park of the live sequence does with a previous image: per region the bytes that stay (keep), the bytes of the sequence now, and the stream size afterwards.
    struct ParkPlan {
        bool incr = false;
        std::size_t fixed = 0, total = 0;             // total: bytes of the full image
        std::vector<std::size_t> keep, now;
        std::size_t delta = 0;                        // bytes an incremental park copies (without the fixed part)
        std::size_t tail = 0;                         // stream end after the park
        std::size_t extra_pages = 0;                  // pages to add to prev (incremental) or the pages of the full image (otherwise)
    };
    ParkPlan park_plan(const Engine::ParkedState* prev) const;
    void note_write(int from) { if (link_uid) { lw_np = std::min(lw_np, from); lw_mtp = std::min(lw_mtp, from); } }
    // KV region index r = qi * 6 + b; the device bytes that a sequence of np positions (mtp_n for the MTP layer) has to save of it; 0 when the region does not exist
    std::size_t park_kv_bytes(std::size_t r, int np, int mtp_n) const;
    // bytes of region r that stay valid when the rows from position L on may have changed (the pooled keys: the row of a partly filled group of 4 is not)
    std::size_t park_kv_valid(std::size_t r, int L) const;
    // copies one host span of the image (byte offset `off` across the pages) from / to a device range, async on the stream (the caller syncs)
    void park_span(const std::vector<std::uint8_t*>& pages, std::size_t off, std::uint8_t* dev, std::size_t len, bool to_host);
    Ckpt ckpt_dup(const Ckpt& c);
    void blob_pool_trim();   // the live checkpoints plus the recycled buffers stay within the prefix cache budget
    std::size_t ckpt_bytes_one = 0;
    PrefixInfoState pfx;
    static std::uint64_t fnv(const std::int32_t* t, int n);
    // Identifies the model shapes and the quantization of a few tensors, so that a state file is not loaded into an engine of another model (a guard against mix-ups, not a hash of the weights)
    std::uint64_t state_fingerprint() const;
    std::size_t ring_n() const { return use_ring() ? maavo_pk::kRing : 1; }
    std::vector<std::unique_ptr<std::uint8_t[]>> blob_pool;
    // One spare snapshot buffer, allocated and touched on a background thread after a take that found the pool empty, so that the first touch of fresh pages (7 ms to 288 ms
    // per 66 MiB measured in the agent replay, more under memory pressure) is not paid inside a request
    std::future<std::uint8_t*> blob_spare;
    std::unique_ptr<std::uint8_t[]> blob_take_fresh();
    void blob_refill();
    void ckpt_drop_after(int pos);   // drops the checkpoints at positions > pos (pos < 0: all)
    // The prefill run that the running call belongs to
    PrefillCuts pf_cuts;                // where its chunks end
    int pf_end = 0;
    int tail_pos = -1;                  // n_past at the end of the last prefill() when it was not a multiple of 64 (-1: none); tail_hash identifies the timeline
    std::uint64_t tail_hash = 0;
    bool tail_dirty() const;   // the live state is the end of a prefill run at an unaligned position (no decode since): a prefill() resumed from it would round differently
    // Whether the run takes a checkpoint at `pos`. The state can be saved at multiples of 64 only: at the first cut at or after each multiple of prefix_interval, and at the last multiple of 64 in front
    // of an end that is none itself
    bool pf_ckpt_due(int pos) const;
    // in_image: a position inside the last chunk of a prefill run. The run has left its state in image_buffer(), and history holds the whole run.
    void ckpt_take(int pos, bool in_image = false);
    void ckpt_load(const Ckpt& c);
};

// The image of a parked session
struct Engine::ParkedState {
    // image stream (bytes across `pages`): [fixed part, rewritten at every park][segments of KV rows, appended as parks add rows]. A segment is rows [dev_off, dev_off + len) of KV region reg,
    // stored at host_off; the live segments of a region are contiguous from 0 and cover its n_past (mtp_n) rows.
    struct Seg { std::size_t dev_off, len, host_off; };
    std::shared_ptr<ParkPool> pool;
    std::vector<std::uint8_t*> pages;
    std::size_t bytes = 0;              // bytes of the live image: fixed part + segments (what an unpark copies)
    std::size_t fixed = 0;              // bytes of the fixed part
    std::size_t tail = 0;               // end of the stream
    std::size_t dead = 0;               // stream bytes of segments that were cut off
    std::vector<std::vector<Seg>> segs; // per KV region (qi * 6 + b)
    std::uint64_t uid = 0;
    std::vector<std::int32_t> history;
    std::vector<ImageSpan> images;
    int n_past = 0, mtp_n = 0;
    bool dirty_tail = false;
    std::vector<Impl::Ckpt> ckpts;   // sorted by pos
    const void* owner = nullptr;     // the Impl that parked it
    ~ParkedState() { if (pool && !pages.empty()) pool->give(pages); }
};
inline std::atomic<std::uint64_t> g_park_uid{1};   // names every image

inline maavo_pk::PLin table_of(const Lin& l) {
    return {l.w, l.kind == Lin::F32 ? static_cast<int>(maavo_pk::kF32) : l.kind == Lin::BF16 ? static_cast<int>(maavo_pk::kBF16) : static_cast<int>(l.wt), l.rows, l.cols};
}
inline maavo_pk::PHc table_of(const HcW& h) { return {h.norm, table_of(h.down), table_of(h.up)}; }

inline maavo_pk::PKv flat_kv(const LayerW& L) {
    const auto u16 = [](_Float16* p) { return reinterpret_cast<std::uint16_t*>(p); };
    return {nullptr, L.Kc, L.Vc, u16(L.Ks), u16(L.Vs), u16(L.idxraw), u16(L.pooled), 0, 0, 0, 0};
}

inline std::runtime_error refused_drafts(const char* who, int n) {
    return std::runtime_error(std::string(who) + ": " + std::to_string(n) + " drafts (1.." + std::to_string(maavo_pk::kMaxDraft) + " supported)");
}
// Steps of a chain that end before the experts and log none
inline int unlogged_steps(const maavo_pk::PTokenM& tk) { return tk.ncatch - (tk.nd > 0 ? 1 : 0); }

} // namespace maavo::engine
