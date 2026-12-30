#include "engine/engine.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <immintrin.h>

#include "core/quant/dequant.h"
#include "cpu/ref/layers.h"
#include "engine/decode_program.h"
#include "engine/file_variant.h"
#include "engine/head_sketch.h"
#include "engine/prefill.h"
#include "engine/recurrent.h"
#include "engine/sampler.h"
#include "engine/sampler_history.h"
#include "engine/vision_gpu.h"
#include "gpu/device.h"
#include "platform/platform.h"
#include "platform/platform_spill.h"
#include "gpu/vmm.h"
#include "gpu/gemv.h"
#include "gpu/module.h"
#include "gpu/moe.h"
#include "gpu/ops.h"
#include "kernels/hip/draft_rows_params.h"

namespace maavo::engine {

using gpu::DeviceBuffer;
using gpu::ExpertPtrsHost;
using gpu::MoeKind;
using gpu::WType;
using model::ModelConfig;

namespace {

constexpr int E = 2048, HC = 4, HD = 8192, NV = 32, CD = 8192, FF = 512;

// A linear map [cols -> rows] on the device.
struct Lin {
    enum Kind { Quant, F32, BF16 } kind = Quant;
    WType wt = WType::Q8_0;
    const void* w = nullptr;
    int rows = 0, cols = 0;
};
struct HcW {
    const float* norm = nullptr;
    Lin down, up;
};
struct LayerW {
    HcW hc_attn, hc_ffn;
    bool gdn = false;
    Lin qkvz, beta_alpha, ssm_out;
    const float *conv1d = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr;
    Lin q, k, v, o, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    Lin router, sh_gate, sh_up, sh_down;
    const float* shexp_gate = nullptr;
    MoeKind moe_kind = MoeKind::IQ4XS_Q4K;
    const ExpertPtrsHost* experts = nullptr;   // device table [256]
    bool has_ple = false;
    Lin ple_key, ple_value;
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
    // state
    int gdn_index = -1;   // place among the GDN blocks (Recurrent)
    _Float16 *Kc = nullptr, *Vc = nullptr, *idxraw = nullptr, *pooled = nullptr;   // kv_int8: Kc / Vc are int8 [pos][512]
    _Float16 *Ks = nullptr, *Vs = nullptr;                                          // kv_int8: F16 scales [pos][2]
};

std::string blk(int il, const char* s) { return "blk." + std::to_string(il) + "." + s; }

std::size_t mem_available_kb() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    std::size_t v;
    while (f >> k >> v >> unit)
        if (k == "MemAvailable:") return v;
    return 0;
}

// M7.11: MemAvailable headroom above the pinned store (plus the refusal floor of 4 GiB) below which open() prints a warning; value justified in docs/reports/task_m7.11_report.md
constexpr std::size_t kOpenWarnHeadroom = 5ull << 30;   // 6 GiB in the M7.11 report; lowered so an idle target machine (22.7-23.1 GiB available) does not warn on every run

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct Slot {
    const void* src;
    std::size_t bytes;
    const void** dst;
};

} // namespace

// M10.2: pinned host pool of the park images. Pages of kPage bytes carved from blocks of kBlock bytes, allocated on demand up to the budget and kept until the engine closes.
struct ParkPool {
    static constexpr std::size_t kPage = std::size_t(16) << 20;
    static constexpr std::size_t kBlock = std::size_t(256) << 20;
    std::size_t budget = 0;
    std::vector<std::uint8_t*> blocks;
    std::vector<std::uint8_t*> free_pages;
    std::size_t allocated = 0, used = 0;
    int images = 0;
    double alloc_ms_total = 0;
    ~ParkPool() { for (std::uint8_t* b : blocks) (void)hipHostFree(b); }
    std::size_t can_take() const { return free_pages.size() * kPage + (budget > allocated ? (budget - allocated) / kBlock * kBlock : 0); }
    // pages for `bytes`; grows the pool by whole blocks. Throws with the reason.
    std::vector<std::uint8_t*> take(std::size_t bytes, double& alloc_ms, bool new_image = true) {
        const std::size_t np = (bytes + kPage - 1) / kPage;
        const auto t0 = std::chrono::steady_clock::now();
        while (free_pages.size() < np) {
            if (allocated + kBlock > budget)
                throw std::runtime_error("park pool budget: the image needs " + std::to_string(np * kPage >> 20) + " MiB, " + std::to_string(free_pages.size() * kPage >> 20) +
                                         " MiB free and " + std::to_string((budget - std::min(budget, allocated)) >> 20) + " MiB not yet allocated of a " + std::to_string(budget >> 20) + " MiB budget");
            void* b = nullptr;
            const hipError_t e = hipHostMalloc(&b, kBlock, hipHostMallocDefault);
            if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: hipHostMalloc of a park pool block failed: ") + hipGetErrorString(e));
            blocks.push_back(static_cast<std::uint8_t*>(b));
            allocated += kBlock;
            for (std::size_t o = 0; o < kBlock; o += kPage) free_pages.push_back(static_cast<std::uint8_t*>(b) + o);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        alloc_ms += ms;
        alloc_ms_total += ms;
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

struct SpillStaging;  // M10.6a: pinned staging slots of the park spill tier (defined with Engine::spill_write)
struct PinnedStore;   // M7.5: the pinned expert store of the cache mode, shared by the engines of one process that run the same model (defined below Impl)

struct Engine::Impl {
    std::function<void(const char*)> ph_cb;   // M7.5: open-phase timer, set only during Engine::open
    void ph(const char* n) { if (ph_cb) ph_cb(n); }
    const gguf::GgufFile* file = nullptr;
    std::unique_ptr<gguf::GgufFile> mtp_gguf;   // M5.4: --mtp-file: source of the "blk.<n_layer>." tensors (kept open: tensors are mmap views)
    ModelConfig cfg;
    EngineOptions opt;
    EngineStats st;
    ExpertMode mode = ExpertMode::Vram;
    DebugHook hook;
    hipStream_t stream = nullptr;

    std::unique_ptr<gpu::GemvKernels> gemv;
    std::unique_ptr<gpu::MoeKernels> moe;
    std::unique_ptr<gpu::OpsLauncher> ops;
    std::uint64_t nl = 0;   // launches outside ops (GEMV, quantize, MoE)

    // weights
    std::vector<LayerW> layers;
    HcW head_hc;
    Lin output;
    const gguf::TensorInfo* tok_embd = nullptr;
    const gguf::TensorInfo* engram = nullptr;
    quant::DequantFn embd_deq = nullptr, engram_deq = nullptr;
    std::size_t embd_row_bytes = 0, engram_row_bytes = 0;
    bool ple_quant = false;     // M12.1: the PLE projections are quantized (AD-IQ4_XS), not BF16
    std::unique_ptr<gpu::OpsLauncher> evar;   // engram_var.co: the op of ExecMode::Ops that reads a Q4_1 engram table
    DeviceBuffer dense_arena, expert_vram, state, scratch, expert_tables;
    std::vector<void*> pinned;           // hipHostMalloc'd expert buffers (host-pinned mode; the cache mode's store is `store`)
    std::shared_ptr<PinnedStore> store;  // M7.5: cache mode: the pinned store, shared with other engines of this process that run the same model
    // M4.1 expert cache (ExpertMode::Cache)
    struct CacheGeom { ExpertGeom g; void* host_cpu = nullptr; const std::uint8_t* host_dev = nullptr; };
    std::vector<CacheGeom> cgeom;        // per bound block: layout of the pinned expert-major store (one record per expert: gate | up | down)
    gpu::VmmRegion slot_vmm;            // M7.2: the slot-major arena (2 MiB chunks, all mapped at open); its top chunks are also mapped into KV ranges (M7.4c)
    std::size_t cache_pitch = 0;        // bytes of one slot row
    std::size_t cache_head = 0;         // bytes of the MTP block's cells, in front of the rows
    int cache_lend = 0;                 // slots lent to the batched prefill
    // M7.4c static KV mapping: per QSA layer six regions (K, V, Ks, Vs, idxraw, pooled), all mapped at open (see EngineOptions::kv_initial_positions). The arena is declared above kvr: the KV
    // ranges alias its handles and are released first.
    std::vector<gpu::VmmRegion> kvr;
    std::vector<int> kv_layer;          // layer index of every kvr group
    bool kv_grow = false;
    int kv_pos = 0;                     // positions addressable in every region (handed over: dedicated, or aliased with its slot rows retired and the chunk zeroed)
    int kv_cap_pos = 0;                 // positions the static mapping can address at most
    std::vector<int> kv_nded;           // per region: leading chunks backed by dedicated physical memory
    std::vector<int> kv_alias_first;    // sorted: the first position count at which each aliased chunk (in hand-over order) comes into use; alias a = arena chunk (A - 1 - a)
    std::size_t kv_buf_bytes(int b, std::size_t n) const;
    int kv_chunks_for(int b, int n) const;                  // chunks of buffer b needed for n positions
    int kv_first_pos(int b, int c) const;                   // smallest n with kv_chunks_for(b, n) > c
    std::unique_ptr<gpu::Module> zero_mod;
    void dev_zero(void* p, std::size_t n);   // shader zero fill (n multiple of 16)
    std::vector<std::size_t> kv_zeroed;      // per region: bytes already zeroed
    void kv_map_dedicated(int target);       // allocate(): reserve done; map the first chunks of every region to its own physical memory
    void kv_static_map();                    // open, after setup_cache(): extra dedicated chunks from the free VRAM, the rest aliased to the arena's top chunks
    void kv_ensure(int npos);                // the range check before any kernel touches KV: makes positions [0, npos) addressable (logical growth)
    // M7.11 KV overrun guard. The KV ranges alias the top slot rows of the expert arena, so a position beyond kv_pos does not fault, it corrupts expert slots.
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
    DeviceBuffer cache_rng;             // M4.1c: [n_bind] PCacheRng records (table pointer ranges), filled by the cache controller
    std::unique_ptr<ExpertCache> cache;
    std::vector<std::vector<float>> converted;
    std::vector<std::vector<std::uint16_t>> routers;
    Recurrent rec;                      // of the live sequence, in `state`
    float* h_image = nullptr;           // pinned [image_bytes()]: a state image on its way to a checkpoint (image_buffer())
    // M6.1 batched prefill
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
    float* h_H = nullptr;
    std::uint8_t* h_eng = nullptr;

    std::vector<std::int32_t> history;
    int n_past = 0;
    float theta_scale = 0;

    // ---- images (M11.3b) --------------------------------------------------------------------------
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
    const std::uint8_t* head_sketch = nullptr;     // sketch of the output matrix (head_sketch.h), in the dense arena; null: no screened head
    struct Kernels { std::unique_ptr<DecodeObject> window[maavo_pk::kWMax], draft; };
    std::vector<Kernels> kernels;                  // [0]: the engine's own; the others: Engine::debug_add_kernels, null for an object that the directory did not have
    std::size_t kernels_used = 0;                  // Engine::debug_select_kernels
    const DecodeObject& window_kernel(int n) const { const auto& k = kernels[kernels_used].window[n - 1]; return k ? *k : *kernels[0].window[n - 1]; }
    const DecodeObject& draft_kernel() const { const auto& k = kernels[kernels_used].draft; return k ? *k : *kernels[0].draft; }
    float* h_emb = nullptr;                        // pinned [kWMax][E]: embeddings of the tokens of a window pass
    std::uint8_t* h_engw = nullptr;                // pinned [kWMax][16]: their engram rows
    maavo_pk::PSched* h_sched = nullptr;           // pinned: the expert cache as a pass finds it, and the miss lanes; null without the cache
    std::unique_ptr<gpu::Module> ops_mod;          // round_ops
    hipFunction_t f_window_in = nullptr, f_fold = nullptr;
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
    void set_streamers(const Streamers& s) {
        constexpr int kMost = 8, kGrid = 40;
        static_assert(kGrid - kMost >= maavo_pk::kMinWg);
        if (s.workgroups < -1 || s.workgroups > kMost || (s.workgroups > 0 && wgs < kGrid))
            throw std::invalid_argument("unsupported: " + std::to_string(s.workgroups) + " streamers on a grid of " + std::to_string(wgs) + " workgroups (at most " + std::to_string(kMost) + ", and none below " + std::to_string(kGrid) + ")");
        if ((s.depth != 4 && s.depth != 8) || s.mib < 1 || s.mib > 64)
            throw std::invalid_argument("unsupported: streamers with a depth of " + std::to_string(s.depth) + " pages, " + std::to_string(s.mib) + " MiB ahead (4 or 8 pages, 1 to 64 MiB)");
        trunk.split_grid(wgs, s.workgroups >= 0 ? s.workgroups : wgs >= kGrid && wgs <= 56 ? 2 : 0, s.depth, s.mib);
        st.workers = trunk.g.n_wg;
    }
    // One launch. Its number tells the records it leaves in the scratch memory from those of the launch before
    template <class Token, class... A>
    void launch(const DecodeObject& k, const DecodeProgram& p, Token& tk, const A&... more) {
        tk.seq = ++launches;
        k.launch(stream, p, tk, more...);
    }
    unsigned missed_before = 0;                    // Ctl::missed of the trunk after the last window pass
    // Receives the state of the cache for a pass whose missing experts go to lanes of their own (decode_moe.h); null: they are computed by whoever comes across them
    maavo_pk::PSched* pass_sched() const { return h_sched && h_sched->lanes > 0 ? h_sched : nullptr; }
    void window_inputs(int n, const ExpertCache::Updates& table);
    void end_window(int n, ExpertCache::PassGuard& pg, const char* who);
    // ---- M9.3: host gathers of a window token ------------------------------------------------------------------------------------------
    const platform::MappedFile* engram_map = nullptr;   // the shard mapping that holds the engram table (prefetch hints)
    platform::RandomReader engram_rd;                    // engram_read = 1: positional reads of the shard that holds the table
    std::uint64_t engram_foff = 0;                       // file offset of the table in that shard
    void engram_row(std::int64_t row, std::uint8_t* dst) const {
        if (engram_rd.handle) {
            std::string err;
            if (!platform::read_at(engram_rd, engram_foff + std::uint64_t(row) * engram_row_bytes, dst, engram_row_bytes, err)) throw std::runtime_error("engram row read: " + err);
        } else {
            std::memcpy(dst, engram->data + std::size_t(row) * engram_row_bytes, engram_row_bytes);
        }
    }
    // starts the reads of the given rows together (a hint): read path or mapping
    void engram_prefetch_rows(const std::int64_t* rows, int n) const {
        if (n <= 0) return;
        if (engram_rd.handle) {
            std::uint64_t offs[16 * maavo_pk::kWMax];
            const int m = std::min(n, 16 * maavo_pk::kWMax);
            for (int i = 0; i < m; ++i) offs[i] = engram_foff + std::uint64_t(rows[i]) * engram_row_bytes;
            platform::prefetch_at(engram_rd, offs, m, engram_row_bytes);
        } else if (engram_map) {
            const void* ptrs[16 * maavo_pk::kWMax];
            const int m = std::min(n, 16 * maavo_pk::kWMax);
            for (int i = 0; i < m; ++i) ptrs[i] = engram->data + std::size_t(rows[i]) * engram_row_bytes;
            platform::prefetch_mapped(*engram_map, ptrs, m, engram_row_bytes);
        }
    }
    // Host inputs of n window positions, into the staging buffers from `slot` on: the dequantized embedding and the 16 engram rows
    struct Position { std::int32_t tok, p1, p2; };   // a token and the two before it (-1: none)
    static Position before(const std::vector<std::int32_t>& sequence, int pos) {   // the one in front of position pos
        const auto at = [&](int i) { return i >= 0 ? sequence[static_cast<std::size_t>(i)] : -1; };
        return {at(pos - 1), at(pos - 2), at(pos - 3)};
    }
    void gather(const Position* t, int slot, int n);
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
        float* h_emb = nullptr;                    // pinned [kMaxCatch][E]: embeddings of the catch-up tokens
        DeviceBuffer head_rows, emb, idmap;        // of every row: the row of the output head, the row of token_embd (both as in the file), the token id
        DeviceBuffer sketch;                       // of head_rows (head_sketch.h); empty: the drafts have no screened head
        std::vector<std::int32_t> idmap_h;
        // rows [rows - req_rows, rows) follow the request (Engine::mtp_request_rows)
        int req_rows = 0;
        int head_row = 0;                          // bytes of a row of head_rows
        const std::uint8_t* head_src = nullptr;    // the full output head on the device
        std::vector<std::int32_t> fill;            // list entries for request rows the prompt does not need, best first
        std::vector<std::uint8_t> fixed;           // [n_vocab] 1: the token has a permanent row
        std::vector<std::uint32_t> mark;           // [n_vocab] stamp of the last call that saw the token
        std::uint32_t stamp = 0;
        std::unique_ptr<gpu::Module> rows_mod;
        hipFunction_t rows_fn = nullptr;
        std::uint8_t* h_rows = nullptr;            // pinned staging: ids, rows, gone, embedding rows
        std::uint64_t rows_epoch = 0, draft_epoch = 0;   // spec_verify: the drafts were drawn with the rows the head has now
        int n = 0;                                 // MTP positions evaluated with true hidden states
        std::size_t dense_bytes = 0;
        ~Mtp() {
            if (h_emb) (void)hipHostFree(h_emb);
            if (h_rows) (void)hipHostFree(h_rows);
        }
    } mtp;
    const std::uint8_t* embedding_row(std::int32_t id) const { return tok_embd->data + static_cast<std::size_t>(id) * embd_row_bytes; }
    void mtp_request_rows(const std::int32_t* prompt, int n);
    // ---- sampling (M5.3) ----
    std::unique_ptr<GpuSampler> smp;
    unsigned round_opts = 0;                       // task V2 (EngineOptions::round_opts)
    // Task V2 (kRoundChain): kernels and buffers of the fused sampled round, made at its first use
    struct Round {
        hipFunction_t fver = nullptr;
        DeviceBuffer buf;                             // [4] draft lists, [4] target lists, Bar
        maavo_rnd::CandList *cd = nullptr, *cv = nullptr;
        maavo_rnd::Bar* bar = nullptr;
        maavo_rnd::RoundMail* mail = nullptr;         // coherent pinned memory
        unsigned seq = 0;
        const std::function<void()>* verify = nullptr;   // set while eval_window runs a fused round: launches round_verify
        std::vector<const char*> said;                // round_blocker reasons already logged
        double wait_ms[maavo_pk::kWMax + 1] = {};     // per window size: estimate of the time from the window's submission to the verify mail (0: none yet), see round_wait
        int fail_at = 0, fail_skip = 0;               // Engine::debug_fail_round
        bool fail(int where) {
            if (fail_at != where || fail_skip-- > 0) return false;
            fail_at = 0;
            return true;
        }
        ~Round() { if (mail) (void)hipHostFree(mail); }
    } rnd;
    void setup_round();
    void round_gather(int slot, std::int32_t tok, Position& at);
    maavo_rnd::RoundVerify round_verify_args(int k, std::uint64_t seed, std::uint64_t index0);
    void round_window(maavo_rnd::RoundVerify a, const std::int32_t* win, int start_pos, std::int32_t* argmax);
    bool round_wait(const unsigned long long* tag, int shift, const char* what, double sleep_ms);
    void round_abandon(ExpertCache::PassGuard& pg, const DecodeProgram& p) noexcept;
    // What the last window pass has left in trunk.g.logits: of every row all logits, or as many of the best ones. The others are lower then, but not right: the screened head does not compute them.
    static constexpr int kNoLogits = -1, kAllLogits = 0;
    int win_logits = kNoLogits;
    bool full_head = false;                        // Engine::debug_full_head
    const char* sketch_blocker(std::size_t rows) const;
    int screened(const std::uint8_t* sketch, int keep) const;
    void head_args(maavo_pk::PTokenW& tk, bool argmax, int keep) const;
    void check_logits(const char* who, int row, const sampling::Params& sp) const;
    bool win_was_ms = false;                       // M10.3: the last window pass was an eval_ms pass (rows are pass rows of several sessions: spec_verify refuses)
    GpuSampler& sampler();
    int mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                           std::uint64_t seed, std::uint64_t index0, std::int32_t* drafts, const sampling::DraftGate* gate = nullptr, int* n_steps = nullptr);
    void setup_mtp();
    maavo_pk::PTokenM chain_args(const char* who, int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd);
    void end_chain(const int* routes, int steps, ExpertCache::PassGuard& pg, const char* who);
    void mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts);
    const float* win_hidden(int i) const { return trunk.g.Hb + (static_cast<std::size_t>(win_hcur) * maavo_pk::kWMax + i) * HD; }
    // keep: the logits that the caller will look for in trunk.g.logits, as in win_logits
    void eval_window(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax, float* host_logits, int keep = kNoLogits);
    void setup_cache();
    void check_bad_ptr(const maavo_pk::Ctl& c);

    // ---- M10.3 multi-session window (Engine::ms_configure, eval_ms; definitions at the end of this file) --------------------------------------------------------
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
        std::unique_ptr<DecodeObject> window[maavo_pk::kWMax];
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
    // M10.4: rows [r0, r1) of QSA layer qi between the live sequence's flat KV and secondary sid's pages (pooled keys: the groups of 4 those rows touch)
    void ms_copy_kv_range(int sid, int qi, int r0, int r1, bool to_sess);
    const float* const* hsrc_ovr = nullptr;        // M10.4 mtp_catchup: hidden-state pointers of the catch-up rows (instead of hsel)
    DeviceBuffer catch_h;                          // M10.4 mtp_catchup: device staging of kMaxCatch hidden rows
    void eval_ms(const Engine::MsRun* runs, int nruns, std::int32_t* argmax, float* host_logits, int keep = kNoLogits);

    ~Impl() {
        platform::close_random_reader(engram_rd);
        if (blob_spare.valid()) delete[] blob_spare.get();
        cache.reset();   // stops the policy thread before the memory it edits goes away
        if (stream) {
            (void)hipStreamSynchronize(stream);
        }
        for (void* p : pinned) (void)hipHostFree(p);
        if (h_H) (void)hipHostFree(h_H);
        if (h_eng) (void)hipHostFree(h_eng);
        if (h_emb) (void)hipHostFree(h_emb);
        if (h_engw) (void)hipHostFree(h_engw);
        if (h_sched) (void)hipHostFree(h_sched);
        if (stream) (void)hipStreamDestroy(stream);
    }

    // ---- binding -------------------------------------------------------------------------------
    const gguf::TensorInfo* find(const std::string& name) {
        const gguf::GgufFile* src = file;
        if (mtp_gguf && name.rfind(blk(static_cast<int>(cfg.n_layer), ""), 0) == 0) src = mtp_gguf.get();   // block 40 comes from --mtp-file
        const gguf::TensorInfo* t = src->find_tensor(name);
        if (!t) throw std::runtime_error("tensor not found: " + name + (src == file ? "" : " (in the --mtp-file " + opt.mtp_file + ")"));
        if (t->unknown_type() || !t->data) throw std::runtime_error("unsupported: tensor " + name + " has an unknown ggml type");
        return t;
    }
    void shape(const gguf::TensorInfo* t, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
        if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1)
            throw std::runtime_error("tensor " + t->name + " has an unexpected shape");
    }
    std::vector<Slot> plan;
    // M7.11: pages of a model tensor that has been copied away are dropped from this process's mapping and from the page cache (MAAVO_KEEP_SOURCE_PAGES=1 keeps them, for A/B measurements)
    static bool keep_source_pages() { static const bool k = [] { const char* e = std::getenv("MAAVO_KEEP_SOURCE_PAGES"); return e && *e && *e != '0'; }(); return k; }
    void evict_range_any(const void* p, std::uint64_t n) const {
        if (keep_source_pages()) return;
        file->evict_range(p, n);
        if (mtp_gguf) mtp_gguf->evict_range(p, n);
    }
    void evict_source(const gguf::TensorInfo* t) const { evict_range_any(t->data, t->n_bytes); }
    void bind_lin(Lin& L, const std::string& name, std::uint64_t n_in, std::uint64_t n_out) {
        const gguf::TensorInfo* t = find(name);
        shape(t, n_in, n_out, 1);
        L.rows = static_cast<int>(n_out);
        L.cols = static_cast<int>(n_in);
        if (t->type_id == 0) L.kind = Lin::F32;
        else if (t->type_id == 30) L.kind = Lin::BF16;
        else if (gpu::wtype_from_ggml(t->type_id, L.wt)) L.kind = Lin::Quant;
        else throw std::runtime_error("unsupported: tensor " + name + " has type " + quant::type_name(t->type_id) + ", no GPU kernel");
        plan.push_back({t->data, t->n_bytes, &L.w});
    }
    void bind_f32(const float*& dst, const std::string& name, std::uint64_t n) {
        const gguf::TensorInfo* t = find(name);
        if (t->n_elements() != n) throw std::runtime_error("tensor " + name + " has an unexpected size");
        if (t->type_id == 0) {
            plan.push_back({t->data, t->n_bytes, reinterpret_cast<const void**>(&dst)});
        } else if (t->type_id == 1 || t->type_id == 30) {  // F16, BF16 (M12.1: ple_conv1d of the abliterated file) -> F32 on the host
            converted.emplace_back(n);
            quant::dequantize(t->type_id, t->data, converted.back().data(), n);
            plan.push_back({converted.back().data(), n * 4, reinterpret_cast<const void**>(&dst)});
        } else {
            throw std::runtime_error("unsupported: vector tensor " + name + " has type " + quant::type_name(t->type_id));
        }
    }

    // The router of a block, in BF16. The files store it as F32, but the model was published in BF16, so that half of the bytes are zero: every pass would read them for nothing.
    void bind_router(Lin& L, const std::string& name) {
        const gguf::TensorInfo* t = find(name);
        if (t->type_id == 0) {
            shape(t, cfg.n_embd, cfg.n_expert, 1);
            const std::size_t n = t->n_elements();
            const auto* const from = static_cast<const std::uint32_t*>(static_cast<const void*>(t->data));
            std::vector<std::uint16_t>& to = routers.emplace_back(n);
            std::uint32_t lost = 0;
            for (std::size_t i = 0; i < n; ++i) {
                to[i] = static_cast<std::uint16_t>(from[i] >> 16);
                lost |= from[i] & 0xFFFF;
            }
            if (lost) throw std::runtime_error("unsupported: tensor " + name + " has values that BF16 cannot hold");
            L.rows = static_cast<int>(cfg.n_expert);
            L.cols = static_cast<int>(cfg.n_embd);
            L.kind = Lin::BF16;
            plan.push_back({to.data(), n * 2, &L.w});
            return;
        }
        bind_lin(L, name, cfg.n_embd, cfg.n_expert);
        if (L.kind != Lin::BF16) throw std::runtime_error("unsupported: tensor " + name + " has type " + quant::type_name(t->type_id) + ", not F32 or BF16");
    }

    struct ExpertSrc {
        const gguf::TensorInfo *g, *u, *d;
    };
    std::vector<ExpertSrc> expert_src;

    void bind_all() {
        const std::uint64_t lr = cfg.hc_lr;
        const int n_bind = static_cast<int>(cfg.n_layer) + (opt.mtp ? 1 : 0);   // + the MTP block (block 40), bound like a QSA + MoE layer
        if (opt.mtp && (cfg.n_nextn == 0 || cfg.mtp_layer() != static_cast<int>(cfg.n_layer)))
            throw std::runtime_error("unavailable: --mtp requested but the model has no MTP block");
        if (!opt.mtp_file.empty()) {
            if (!opt.mtp) throw std::runtime_error("--mtp-file given without MTP being enabled");
            std::string merr;
            mtp_gguf = gguf::GgufFile::open(opt.mtp_file, merr);
            if (!mtp_gguf) throw std::runtime_error("cannot open the --mtp-file " + opt.mtp_file + ": " + merr);
            // every tensor of the file must be a block-40 tensor and none may be silently ignored: list what the binder will not use
            const std::string pre = blk(static_cast<int>(cfg.n_layer), "");
            for (const auto& t : mtp_gguf->tensors())
                if (t.name.rfind(pre, 0) != 0) std::fprintf(stderr, "engine: --mtp-file tensor %s is not a block-%d tensor and is ignored\n", t.name.c_str(), static_cast<int>(cfg.n_layer));
        }
        layers.resize(n_bind);
        expert_src.resize(n_bind);
        for (int il = 0; il < n_bind; ++il) {
            const bool is_mtp_block = il == static_cast<int>(cfg.n_layer);
            const std::size_t plan0 = plan.size();
            LayerW& L = layers[il];
            auto hcb = [&](HcW& h, const char* n, const char* d, const char* u) {
                bind_f32(h.norm, blk(il, n), HD);
                bind_lin(h.down, blk(il, d), HD, lr + HC);
                bind_lin(h.up, blk(il, u), lr, HD);
            };
            hcb(L.hc_attn, "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight");
            hcb(L.hc_ffn, "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight");
            bind_router(L.router, blk(il, "ffn_gate_inp.weight"));
            bind_f32(L.shexp_gate, blk(il, "ffn_gate_inp_shexp.weight"), E);
            bind_lin(L.sh_gate, blk(il, "ffn_gate_shexp.weight"), E, FF);
            bind_lin(L.sh_up, blk(il, "ffn_up_shexp.weight"), E, FF);
            bind_lin(L.sh_down, blk(il, "ffn_down_shexp.weight"), FF, E);
            for (const Lin* l : {&L.sh_gate, &L.sh_up, &L.sh_down})
                if (l->kind != Lin::Quant) throw std::runtime_error("shared-expert weight of block " + std::to_string(il) + " is not quantized");
            ExpertSrc& es = expert_src[il];
            es.g = find(blk(il, "ffn_gate_exps.weight"));
            es.u = find(blk(il, "ffn_up_exps.weight"));
            es.d = find(blk(il, "ffn_down_exps.weight"));
            shape(es.g, E, FF, cfg.n_expert);
            shape(es.u, E, FF, cfg.n_expert);
            shape(es.d, FF, E, cfg.n_expert);
            if (is_mtp_block) {
                mtp.expert_kind = mtp_expert_kind_of(es.g->type_id, es.u->type_id, es.d->type_id, il);
            } else if (!gpu::moe_kind_from_ggml(es.g->type_id, es.u->type_id, es.d->type_id, L.moe_kind))
                throw std::runtime_error("unsupported: no MoE kernel for the expert types of block " + std::to_string(il) + " (gate " +
                                         quant::type_name(es.g->type_id) + ", up " + quant::type_name(es.u->type_id) + ", down " +
                                         quant::type_name(es.d->type_id) + ")");
            if (cfg.is_recurrent(il)) {
                L.gdn = true;
                bind_lin(L.qkvz, blk(il, "attn_qkv_gate.weight"), E, CD + cfg.ssm_d_inner);
                bind_lin(L.beta_alpha, blk(il, "ssm_beta_alpha.weight"), E, 2 * NV);
                bind_lin(L.ssm_out, blk(il, "ssm_out.weight"), cfg.ssm_d_inner, E);
                bind_f32(L.conv1d, blk(il, "ssm_conv1d.weight"), std::uint64_t(CD) * cfg.ssm_conv_kernel);
                bind_f32(L.dt, blk(il, "ssm_dt.bias"), NV);
                bind_f32(L.A, blk(il, "ssm_a"), NV);
                bind_f32(L.ssm_norm, blk(il, "ssm_norm.weight"), cfg.ssm_d_state);
                if (L.qkvz.kind != Lin::Quant || L.beta_alpha.kind != Lin::Quant || L.ssm_out.kind != Lin::Quant)
                    throw std::runtime_error("GDN projection of block " + std::to_string(il) + " is not quantized");
            } else {
                bind_lin(L.q, blk(il, "attn_q.weight"), E, 2ull * cfg.q_total());
                bind_lin(L.k, blk(il, "attn_k.weight"), E, cfg.kv_total());
                bind_lin(L.v, blk(il, "attn_v.weight"), E, cfg.kv_total());
                bind_lin(L.o, blk(il, "attn_output.weight"), cfg.q_total(), E);
                bind_f32(L.q_norm, blk(il, "attn_q_norm.weight"), cfg.head_dim);
                bind_f32(L.k_norm, blk(il, "attn_k_norm.weight"), cfg.head_dim);
                bind_lin(L.idx_q, blk(il, "indexer.q_proj.weight"), E, std::uint64_t(cfg.idx_n_head) * cfg.idx_head_dim);
                bind_lin(L.idx_k, blk(il, "indexer.k_proj.weight"), E, cfg.idx_head_dim);
                bind_f32(L.idx_q_norm, blk(il, "indexer.q_norm.weight"), cfg.idx_head_dim);
                bind_f32(L.idx_k_norm, blk(il, "indexer.k_norm.weight"), cfg.idx_head_dim);
                for (const Lin* l : {&L.q, &L.k, &L.v, &L.o})
                    if (l->kind != Lin::Quant) throw std::runtime_error("QSA projection of block " + std::to_string(il) + " is not quantized");
                if (L.idx_q.kind != Lin::BF16 || L.idx_k.kind != Lin::BF16)
                    throw std::runtime_error("indexer projections of block " + std::to_string(il) + " are not BF16");
            }
            if (cfg.is_ple(il)) {
                L.has_ple = true;
                bind_lin(L.ple_key, blk(il, "ple_key.weight"), E, HD);
                bind_lin(L.ple_value, blk(il, "ple_value.weight"), E, E);
                bind_f32(L.ple_nk, blk(il, "ple_norm_key.weight"), HD);
                bind_f32(L.ple_nq, blk(il, "ple_norm_query.weight"), HD);
                bind_f32(L.ple_nc, blk(il, "ple_norm_conv.weight"), HD);
                bind_f32(L.ple_conv, blk(il, "ple_conv1d.weight"), std::uint64_t(HD) * cfg.ple_conv_kernel);
                const bool q = ple_is_quantized(find(blk(il, "ple_key.weight"))->type_id, find(blk(il, "ple_value.weight"))->type_id);   // throws for a type without a kernel
                if (q != (L.ple_key.kind == Lin::Quant) || q != (L.ple_value.kind == Lin::Quant)) throw std::logic_error("PLE projection kinds disagree with their types");
                ple_quant = ple_quant || q;
            }
            if (is_mtp_block) {
                if (L.has_ple || L.gdn) throw std::runtime_error("the MTP block is expected to be a QSA block without PLE");
                bind_lin(mtp.eh_proj, blk(il, "nextn.eh_proj.weight"), 2ull * E, E);
                bind_f32(mtp.enorm, blk(il, "nextn.enorm.weight"), E);
                bind_f32(mtp.hnorm, blk(il, "nextn.hnorm.weight"), HD);
                bind_f32(mtp.head_hc.norm, blk(il, "nextn.hc_head_norm.weight"), HD);
                bind_lin(mtp.head_hc.down, blk(il, "nextn.hc_head_down.weight"), HD, lr);
                bind_lin(mtp.head_hc.up, blk(il, "nextn.hc_head_up.weight"), lr, HD);
                for (std::size_t k = plan0; k < plan.size(); ++k) mtp.dense_bytes += align_up(plan[k].bytes, 256);
            }
        }
        bind_f32(head_hc.norm, "output_hc_norm.weight", HD);
        bind_lin(head_hc.down, "output_hc_down.weight", HD, lr);
        bind_lin(head_hc.up, "output_hc_up.weight", lr, HD);
        bind_lin(output, "output.weight", E, cfg.n_vocab);
        if (output.kind != Lin::Quant) throw std::runtime_error("output.weight is not quantized");

        tok_embd = find("token_embd.weight");
        shape(tok_embd, E, cfg.n_vocab, 1);
        embd_deq = quant::dequant_fn(tok_embd->type_id);
        if (!embd_deq) throw std::runtime_error("unsupported: token_embd type " + quant::type_name(tok_embd->type_id));
        embd_row_bytes = (E / tok_embd->type->block_elems) * tok_embd->type->block_bytes;
        engram = find("per_layer_token_embd.weight");
        if (engram->ne[0] != cfg.ple_head_dim || engram->n_dims != 2)
            throw std::runtime_error("per_layer_token_embd.weight has an unexpected shape");
        engram_deq = quant::dequant_fn(engram->type_id);
        const std::size_t want_row = engram_row_bytes_of(engram->type_id, engram->ne[0]);   // IQ4_NL or Q4_1; throws for every other type
        if (!engram_deq) throw std::runtime_error("unsupported: per_layer_token_embd type " + quant::type_name(engram->type_id) + " has no CPU dequantizer");
        engram_row_bytes = (engram->ne[0] / engram->type->block_elems) * engram->type->block_bytes;
        if (engram_row_bytes != want_row) throw std::runtime_error("unexpected engram row size");
    }

    // ---- ops -----------------------------------------------------------------------------------
    template <class... A>
    void L(const char* k, unsigned grid, unsigned block, A... a) {
        ops->launch(k, grid, block, stream, a...);
    }
    void quantize(const float* x, int cols) {
        gemv->quantize_x(x, xq, xm, cols, 1, stream);
        ++nl;
    }
    // y = W x. For quantized weights x must have been passed to quantize() just before (xq / xm).
    void lin(const Lin& l, const float* x, float* y) {
        switch (l.kind) {
            case Lin::Quant:
                gemv->gemv(l.wt, l.w, l.rows, l.cols, xq, xm, y, 1, stream);
                ++nl;
                break;
            case Lin::F32:
                L("gemv_f32x", (l.rows + 7) / 8, 256, static_cast<const float*>(l.w), x, y, l.rows, l.cols);
                break;
            case Lin::BF16:
                L("gemv_bf16x", (l.rows + 7) / 8, 256, static_cast<const std::uint16_t*>(l.w), x, y, l.rows, l.cols);
                break;
        }
    }
    void tap(const char* name, int il, const float* dev, int n) {
        if (!hook) return;
        MAAVO_HIP(hipStreamSynchronize(stream));
        std::vector<float> h(n);
        MAAVO_HIP(hipMemcpy(h.data(), dev, sizeof(float) * n, hipMemcpyDeviceToHost));
        hook(name, il, h.data(), n);
    }

    // a = hyper-connection mix of H (spec 3.4); inj (hc floats) is written when the down projection has inject rows.
    void hc_mix(const float* Hs, const HcW& w, float* a_out, float* inj_out) {
        L("rmsnorm_rows", HC, 256, Hs, w.norm, xn, E, E, cfg.rms_eps);
        quantize(xn, HD);
        if (hc_attn_half) { tap("xq_attn", cur_il, reinterpret_cast<const float*>(xq), 4096); tap("xm_attn", cur_il, reinterpret_cast<const float*>(xm), 1024); }
        lin(w.down, xn, z);
        L("hc_lo", 1, 256, static_cast<const float*>(z), lo, inj_out, static_cast<int>(cfg.hc_lr), w.down.rows, 0.25f);
        quantize(lo, static_cast<int>(cfg.hc_lr));
        lin(w.up, lo, gate);
        L("hc_mix_out", E / 256, 256, static_cast<const float*>(xn), static_cast<const float*>(gate), a_out, E, HC, 0.25f);
    }

    void ple(const LayerW& Lw) {
        if (engram->type_id == quant::GGML_Q4_1) evar->launch("engram_dequant_q4_1", E / 256, 256, stream, static_cast<const std::uint8_t*>(eng_dev), Eg, static_cast<int>(engram_row_bytes));
        else L("engram_dequant", E / 256, 256, static_cast<const std::uint8_t*>(eng_dev), Eg, static_cast<int>(engram_row_bytes));
        if (ple_quant) quantize(Eg, E);
        lin(Lw.ple_key, Eg, key);
        lin(Lw.ple_value, Eg, value);
        L("ple_inject", HC, 256, static_cast<const float*>(key), static_cast<const float*>(value), H, rec.history(), Lw.ple_nk,
          Lw.ple_nq, Lw.ple_nc, Lw.ple_conv, cfg.rms_eps);
    }

    void gdn_layer(const LayerW& Lw) {
        lin(Lw.qkvz, a, qkvz);
        lin(Lw.beta_alpha, a, ba);
        L("gdn_conv", CD / 256, 256, static_cast<const float*>(qkvz), Lw.conv1d, rec.conv(Lw.gdn_index), u, static_cast<const float*>(ba), Lw.dt,
          Lw.A, beta, gdec, CD, NV);
        L("gdn_step", NV, 128, static_cast<const float*>(u), static_cast<const float*>(qkvz), static_cast<const float*>(beta),
          static_cast<const float*>(gdec), Lw.ssm_norm, rec.S(Lw.gdn_index), og, cfg.rms_eps);
        quantize(og, static_cast<int>(cfg.ssm_d_inner));
        lin(Lw.ssm_out, og, y);
    }

    void qsa_layer(const LayerW& Lw, int il, int pos) {
        const int KP = cfg.kpool(il);
        const int nrot = static_cast<int>(cfg.n_rot);
        lin(Lw.q, a, Qf);
        lin(Lw.k, a, Kp);
        lin(Lw.v, a, Vp);
        lin(Lw.idx_k, a, Ik);
        lin(Lw.idx_q, a, Iq);
        L("qsa_prep", 23, 256, static_cast<const float*>(Qf), static_cast<const float*>(Kp), static_cast<const float*>(Vp),
          static_cast<const float*>(Ik), static_cast<const float*>(Iq), Lw.q_norm, Lw.k_norm, Lw.idx_q_norm, Qn, IQn, Lw.Kc,
          Lw.Vc, Lw.idxraw, pos, theta_scale, nrot, cfg.rms_eps);
        if ((pos + 1) % KP == 0)
            L("qsa_pool", 1, 128, static_cast<const _Float16*>(Lw.idxraw), Lw.pooled, Lw.idx_k_norm, pos, theta_scale, nrot,
              cfg.rms_eps);
        const int nv = (pos + 1) / KP;
        if (nv > 0) L("qsa_score", (nv + 7) / 8, 256, static_cast<const float*>(IQn), static_cast<const _Float16*>(Lw.pooled), scores, nv);
        L("qsa_topk", 1, 1024, static_cast<const float*>(scores), nv, static_cast<int>(cfg.idx_top_k) / KP, sel, nsel);
        L("qsa_attn", cfg.n_head, 256, static_cast<const float*>(Qn), static_cast<const float*>(Qf), static_cast<const _Float16*>(Lw.Kc),
          static_cast<const _Float16*>(Lw.Vc), static_cast<const int*>(sel), static_cast<const int*>(nsel), O, pos,
          1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
        quantize(O, static_cast<int>(cfg.q_total()));
        lin(Lw.o, O, y);
    }

    // Tests: `chooser` replaces the router's choice. The weights are the router's probabilities of the experts it takes, scaled to a sum of 1.
    RouteHook chooser;
    void choose_experts() {
        float l[256], w[8];
        int id[8];
        MAAVO_HIP(hipMemcpyAsync(l, rlog, sizeof l, hipMemcpyDeviceToHost, stream));
        MAAVO_HIP(hipStreamSynchronize(stream));
        chooser(cur_il, l, id);
        double sum = 0;
        for (const int e : id) sum += std::exp(double(l[e]) - l[id[0]]);
        for (int r = 0; r < 8; ++r) w[r] = static_cast<float>(std::exp(double(l[id[r]]) - l[id[0]]) / sum);
        MAAVO_HIP(hipMemcpyAsync(ids, id, sizeof id, hipMemcpyHostToDevice, stream));
        MAAVO_HIP(hipMemcpyAsync(wts, w, sizeof w, hipMemcpyHostToDevice, stream));
        MAAVO_HIP(hipStreamSynchronize(stream));
    }
    void moe_layer(const LayerW& Lw) {
        lin(Lw.router, a, rlog);
        tap("router_logits", cur_il, rlog, 256);
        L("moe_route_k", 1, 256, static_cast<const float*>(rlog), ids, wts);
        if (chooser) choose_experts();
        moe->run(Lw.moe_kind, Lw.experts, ids, wts, xq, xm, moe_h, moe_part, moe_out, 1, stream);
        nl += 3;
        lin(Lw.sh_gate, a, shg);
        lin(Lw.sh_up, a, shu);
        L("swiglu_k", FF / 256, 256, static_cast<const float*>(shg), static_cast<const float*>(shu), shh, FF);
        quantize(shh, FF);
        lin(Lw.sh_down, shh, shout);
        L("moe_finish", E / 256, 256, H, static_cast<const float*>(moe_out), static_cast<const float*>(shout), Lw.shexp_gate,
          static_cast<const float*>(a), static_cast<const float*>(inj), yffn, E, HC);
    }

    int cur_il = 0;
    bool hc_attn_half = false;
    void layer(int il, int pos) {
        cur_il = il;
        const LayerW& Lw = layers[il];
        if (Lw.has_ple) ple(Lw);
        hc_attn_half = true;
        hc_mix(H, Lw.hc_attn, a, inj);
        hc_attn_half = false;
        tap("a_attn", il, a, E);
        tap("z_attn", il, z, 272);
        quantize(a, E);
        if (Lw.gdn) gdn_layer(Lw);
        else qsa_layer(Lw, il, pos);
        tap("mixer_out", il, y, E);
        L("hc_combine", E / 256, 256, H, static_cast<const float*>(y), static_cast<const float*>(inj), E, HC);
        hc_mix(H, Lw.hc_ffn, a, inj);
        tap("a_ffn", il, a, E);
        tap("z_ffn", il, z, 272);
        quantize(a, E);
        moe_layer(Lw);
        tap("ffn_out", il, yffn, E);
        tap("l_last", il, H, HD);
    }

    // ---- memory --------------------------------------------------------------------------------
    void allocate(std::string& why);
    void reset_state() {
        tail_pos = -1;
        tail_hash = 0;
        kv_shrink();   // M7.4: a new context starts with the initial KV mapping and gets the retired slot rows back
        MAAVO_HIP(hipMemsetAsync(state.data(), 0, state.size(), stream));
        MAAVO_HIP(hipStreamSynchronize(stream));
        rec.rebase(0);
        history.clear();
        images.clear();
        link_uid = 0;
        n_past = 0;
        win_start = 0;
        win_n = 0;
        win_head_valid = false;
        mtp.n = 0;
        if (mtp.on) {
            MAAVO_HIP(hipMemsetAsync(mtp.hprev, 0, HD * 4, stream));   // position 0 of the MTP is paired with a zero hidden state
            MAAVO_HIP(hipStreamSynchronize(stream));
        }
        ckpt_drop_after(-1);
    }

    // ---- recurrent state (recurrent.h) ---------------------------------------------------------------------------------------------------------
    void launch_fold(maavo_rnd::Fold f) {
        void* args[] = {&f};
        MAAVO_HIP(hipModuleLaunchKernel(f_fold, rec.blocks() * NV, 1, 1, maavo_pk::kGH, 1, 1, 0, stream, args, nullptr));
    }
    // S of the live sequence takes the steps of the tokens evaluated so far. They cannot be taken back afterwards.
    void settle() {
        if (rec.behind(n_past) == 0) return;
        launch_fold(rec.fold(n_past));
        rec.rebase(n_past);
    }
    // The state in front of position pos, from one sequence to another (async)
    void copy_state(const Recurrent& from, Recurrent& to, int pos) {
        const maavo_rnd::Fold f = from.fold(pos, to);
        to.lose();
        launch_fold(f);
        MAAVO_HIP(hipMemcpyAsync(to.history(to.slot(pos - 1)), from.history(from.slot(pos - 1)), std::size_t(maavo_pk::kHistSlot) * 4, hipMemcpyDeviceToDevice, stream));
        to.rebase(pos);
    }
    // A state image as checkpoints, parked images and state files hold it: StateImage, then the kept hidden state of the MTP block
    std::size_t image_bytes() const { return StateImage::size(rec.blocks()) * 4 + (mtp.on ? std::size_t(HD) * 4 : 0); }
    float* image_buffer() {
        if (!h_image) {
            MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_image), image_bytes(), hipHostMallocDefault));
            pinned.push_back(h_image);
        }
        return h_image;
    }
    // Writes the image of the state in front of position pos into image_buffer() (async). The sequence stays as it is.
    void write_image(int pos) {
        launch_fold(rec.fold(pos, image_buffer()));
        float* const history = h_image + StateImage::history(rec.blocks());
        MAAVO_HIP(hipMemcpyAsync(history, rec.history(rec.slot(pos - 1)), std::size_t(maavo_pk::kHistSlot) * 4, hipMemcpyDeviceToHost, stream));
        if (mtp.on) MAAVO_HIP(hipMemcpyAsync(history + maavo_pk::kHistSlot, mtp.hprev, std::size_t(HD) * 4, hipMemcpyDeviceToHost, stream));
    }
    // Where the parts of an image lie on the device, for a sequence of pos positions: to read them (after settle()) or to write them (the caller sets the base)
    using Ranges = std::vector<std::pair<std::uint8_t*, std::size_t>>;
    Ranges state_ranges(int pos) const {
        Ranges r;
        const auto add = [&](float* p, std::size_t n) { r.emplace_back(reinterpret_cast<std::uint8_t*>(p), n * 4); };
        const int slot = rec.slot(pos - 1);
        for (int g = 0; g < rec.blocks(); ++g) {
            add(rec.S(g), maavo_pk::kSSlot);
            add(rec.conv(g, slot), maavo_pk::kCSlot);
        }
        add(rec.history(slot), maavo_pk::kHistSlot);
        if (mtp.on) add(mtp.hprev, HD);
        return r;
    }

    // ---- prefix cache (M7.1) -------------------------------------------------------------------------------------------------------------------
    struct Ckpt {
        int pos = 0;                                   // tokens evaluated; the snapshot is the recurrent state after position pos - 1
        std::uint64_t hash = 0;                        // FNV-1a of tokens[0..pos)
        std::unique_ptr<std::uint8_t[]> blob;
    };
    std::vector<Ckpt> ckpts;                           // sorted by pos
    std::shared_ptr<ParkPool> park_pool;               // M10.2 (Engine::park_configure); null: parking unavailable
    std::shared_ptr<SpillStaging> spill;               // M10.6a (Engine::spill_configure); null: no spill tier
    // A prefill can go on from the live sequence: the MTP block has all its tokens, and no failed evaluation has lost its recurrent state
    bool can_continue() const { return (!mtp.on || mtp.n == n_past) && !rec.lost(); }
    // M10.2: the decision of prefix_restore on any (history, n_past, can continue, checkpoints) set: returns kept, *best = the checkpoint to load (nullptr: continue or reset)
    static int restore_plan(const std::vector<std::int32_t>& hist, int np, bool can_go_on, const std::vector<Ckpt>& ck, const std::int32_t* tokens, int n, const Ckpt** best,
                            const char** how, int* lcp_out) {
        const int cap = n - 1;
        const int hs = static_cast<int>(hist.size());
        int lcp = 0;
        while (lcp < hs && lcp < n && hist[lcp] == tokens[lcp]) ++lcp;
        if (lcp_out) *lcp_out = lcp;
        *best = nullptr;
        *how = "reset";
        // the whole timeline is a prefix of the prompt: continue it. Only from an even position (M6.3): the paired attention kernels make a run that starts on an odd position round
        // differently from one uninterrupted run; the checkpoint one token earlier (taken at the end of an odd-length prefill) serves instead.
        if (lcp == hs && hs == np && hs >= 1 && hs <= cap && (hs & 1) == 0 && can_go_on) { *how = "continue"; return hs; }
        const int lim = std::min(lcp, cap);
        for (const Ckpt& c : ck)
            if (c.pos <= lim && (!*best || c.pos > (*best)->pos) && c.hash == fnv(tokens, c.pos)) *best = &c;
        if (*best) { *how = "checkpoint"; return (*best)->pos; }
        return 0;
    }
    // M10.2b: lowest position written since the live sequence was unpark-linked to an image (rows below it are the image's rows); lw_np for the main layers, lw_mtp for the MTP block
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
    // KV region index r = qi * 6 + b; its device bytes for a sequence of np positions (mtp_n for the MTP layer); 0 when the region does not exist
    std::size_t park_kv_bytes(std::size_t r, int np, int mtp_n) const {
        const std::size_t qi = r / 6;
        const int b = static_cast<int>(r % 6);
        if (!kvr[r].reserved()) return 0;
        return kv_buf_bytes(b, std::size_t(kv_layer[qi] == static_cast<int>(cfg.n_layer) ? mtp_n : np));
    }
    // bytes of region r that stay valid when the rows from position L on may have changed (the pooled keys: the row of a partly filled group of 4 is not)
    std::size_t park_kv_valid(std::size_t r, int L) const {
        const int b = static_cast<int>(r % 6);
        return b == 5 ? std::size_t(L / 4) * 128 * 2 : kv_buf_bytes(b, std::size_t(L));
    }
    // copies one host span of the image (byte offset `off` across the pages) from / to a device range, async on the stream (the caller syncs)
    void park_span(const std::vector<std::uint8_t*>& pages, std::size_t off, std::uint8_t* dev, std::size_t len, bool to_host) {
        std::size_t o = 0;
        while (o < len) {
            const std::size_t pg = (off + o) / ParkPool::kPage, in = (off + o) % ParkPool::kPage;
            if (pg >= pages.size()) throw std::logic_error("park_span: image larger than its pages");
            const std::size_t n = std::min(len - o, ParkPool::kPage - in);
            if (to_host) MAAVO_HIP(hipMemcpyAsync(pages[pg] + in, dev + o, n, hipMemcpyDeviceToHost, stream));
            else MAAVO_HIP(hipMemcpyAsync(dev + o, pages[pg] + in, n, hipMemcpyHostToDevice, stream));
            o += n;
        }
    }
    Ckpt ckpt_dup(const Ckpt& c) {
        Ckpt d;
        d.pos = c.pos;
        d.hash = c.hash;
        if (!blob_pool.empty()) { d.blob = std::move(blob_pool.back()); blob_pool.pop_back(); }
        else d.blob = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[ckpt_bytes_one]);
        std::memcpy(d.blob.get(), c.blob.get(), ckpt_bytes_one);
        return d;
    }
    void blob_pool_trim() {   // the live checkpoints plus the recycled buffers stay within the prefix cache budget
        if (ckpt_bytes_one == 0) return;
        const std::size_t cap = std::size_t(opt.prefix_cache_mib) << 20;
        while (!blob_pool.empty() && (ckpts.size() + blob_pool.size()) * ckpt_bytes_one > cap) blob_pool.pop_back();
    }
    std::size_t ckpt_bytes_one = 0;
    PrefixInfoState pfx;
    static std::uint64_t fnv(const std::int32_t* t, int n) {
        std::uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; ++i) { h ^= static_cast<std::uint32_t>(t[i]); h *= 1099511628211ull; }
        return h;
    }
    // M7.5: identifies the model shapes and the quantization of a few tensors, so that a state file is not loaded into an engine of another model (a guard against mix-ups, not a hash of the weights)
    std::uint64_t state_fingerprint() const {
        std::uint64_t h = 1469598103934665603ull;
        auto mix = [&](std::uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(cfg.n_layer); mix(cfg.n_vocab); mix(cfg.n_embd); mix(cfg.n_expert); mix(cfg.kv_total());
        mix(tok_embd->type_id); mix(tok_embd->n_bytes);
        for (const ExpertSrc& e : expert_src) { mix(e.g->type_id); mix(e.g->n_bytes); mix(e.d->type_id); }
        for (const LayerW& L : layers) mix(L.gdn ? 1 : 2);
        return h;
    }
    std::size_t ring_n() const { return use_ring() ? maavo_pk::kRing : 1; }
    std::vector<std::unique_ptr<std::uint8_t[]>> blob_pool;
    // M9.3: one spare snapshot buffer, allocated and touched on a background thread after a take that found the pool empty, so that the first touch of fresh pages (7 ms to 288 ms
    // per 66 MiB measured in the agent replay, more under memory pressure) is not paid inside a request
    std::future<std::uint8_t*> blob_spare;
    std::unique_ptr<std::uint8_t[]> blob_take_fresh() {
        if (blob_spare.valid()) return std::unique_ptr<std::uint8_t[]>(blob_spare.get());
        return std::unique_ptr<std::uint8_t[]>(new std::uint8_t[ckpt_bytes_one]);
    }
    void blob_refill() {
        if (!blob_pool.empty() || blob_spare.valid()) return;
        if ((ckpts.size() + 1) * ckpt_bytes_one > (std::size_t(opt.prefix_cache_mib) << 20)) return;   // the next take evicts and recycles a buffer
        const std::size_t n = ckpt_bytes_one;
        blob_spare = std::async(std::launch::async, [n] { auto* p = new std::uint8_t[n]; std::memset(p, 0, n); return p; });
    }   // recycled snapshot buffers: first touch of fresh pages is slow on a loaded host (measured 450 ms per 63 MiB), reuse is not
    void ckpt_drop_after(int pos) {   // drops the checkpoints at positions > pos (pos < 0: all)
        std::size_t k = 0;
        while (k < ckpts.size() && ckpts[k].pos <= pos) ++k;
        for (std::size_t i = k; i < ckpts.size(); ++i) blob_pool.push_back(std::move(ckpts[i].blob));
        ckpts.resize(k);
    }
    // Takes the snapshot of the current state at position `pos` (= history.size()). protect: end-of-run snapshots are never the eviction victim of a grid snapshot.
    int pf_end = 0;   // end position of the running prefill() call (M10.4: of the whole run when the call is a piece of it)
    // M10.4 prefill_part: first position of the run the running call is a piece of (-1: the call is the whole run, the rule before M10.4). Checkpoints are taken where one
    // uninterrupted prefill() of the run would take them: at its chunk ends (multiples of prefill_chunk from the run start) that are multiples of prefix_interval, and one
    // token before an odd run end.
    int pf_run0 = -1;
    int pf_base = 0;   // M9.17: Prefiller::cut_base of the running run
    bool pf_part_on = false;
    int pf_part_run0 = 0, pf_part_end = 0;
    // M6.6c (chunked GDN scan, pf_G > 0): checkpoints only at multiples of 64: at the grid chunk ends that are multiples of prefix_interval, and at the tail cut of the run (the last multiple
    // of 64 before an unaligned run end). The unaligned end itself is never checkpointed: the state there is a partial sub-chunk (see tail_pos).
    int pf_G = 0;
    int tail_pos = -1;                  // M6.6c: n_past at the end of the last prefill() when it was not a multiple of 64 (-1: none); tail_hash identifies the timeline
    std::uint64_t tail_hash = 0;
    bool tail_dirty() const {   // the live state is the end of a prefill run at an unaligned position (no decode since): a prefill() resumed from it would round differently
        return tail_pos > 0 && tail_pos == n_past && (n_past & 63) != 0 && static_cast<int>(history.size()) == n_past && tail_hash == fnv(history.data(), n_past);
    }
    bool pf_ckpt_due(int pos_end) const {
        if (pf_G > 0) {
            if ((pos_end & 63) != 0) return false;
            if ((pf_end & 63) != 0 && pos_end == (pf_end & ~63)) return true;
            if (pf_base == 0) return pos_end % opt.prefix_interval == 0 && pos_end % pf_G == 0;
            if ((pos_end - pf_base) % pf_G != 0) return false;
            return pos_end / opt.prefix_interval > (pos_end - pf_G) / opt.prefix_interval;   // the first chunk end at or after each multiple of the interval
        }
        if (pos_end + 1 == pf_end) return true;
        if (pos_end % opt.prefix_interval != 0) return false;
        return pf_run0 < 0 || (pos_end - pf_run0) % opt.prefill_chunk == 0;
    }
    // in_image: a position inside the last chunk of a prefill run. The run has left its state in image_buffer(), and history holds the whole run.
    void ckpt_take(int pos, bool in_image = false) {
        if (opt.prefix_cache_mib <= 0) return;
        if (pos < 1 || (in_image ? pos > static_cast<int>(history.size()) : pos != static_cast<int>(history.size()))) return;
        for (const Ckpt& c : ckpts) if (c.pos == pos) return;
        const auto t0 = std::chrono::steady_clock::now();
        if (ckpt_bytes_one == 0) ckpt_bytes_one = image_bytes();
        const std::size_t cap = std::size_t(opt.prefix_cache_mib) << 20;
        if (ckpt_bytes_one > cap) return;
        // evict until one more fits: the checkpoint closest to its lower neighbour goes first (cheapest to lose); the newest one and the one at the largest position stay
        while ((ckpts.size() + 1) * ckpt_bytes_one > cap) {
            if (ckpts.empty()) return;
            std::size_t v = 0;
            int best = 1 << 30;
            for (std::size_t i = 0; i < ckpts.size(); ++i) {
                if (i + 1 == ckpts.size()) continue;   // keep the highest position
                const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
                if (gap < best) { best = gap; v = i; }
            }
            if (best == (1 << 30)) v = 0;
            blob_pool.push_back(std::move(ckpts[v].blob));
            ckpts.erase(ckpts.begin() + static_cast<std::ptrdiff_t>(v));
            ++pfx.evicted;
        }
        if (!in_image) write_image(pos);
        Ckpt c;
        c.pos = pos;
        c.hash = fnv(history.data(), pos);
        const auto ta = std::chrono::steady_clock::now();
        if (!blob_pool.empty()) { c.blob = std::move(blob_pool.back()); blob_pool.pop_back(); }
        else c.blob = blob_take_fresh();
        pfx.alloc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
        MAAVO_HIP(hipStreamSynchronize(stream));
        std::memcpy(c.blob.get(), h_image, ckpt_bytes_one);
        auto it = ckpts.begin();
        while (it != ckpts.end() && it->pos < pos) ++it;
        ckpts.insert(it, std::move(c));
        ++pfx.taken;
        pfx.take_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        blob_refill();
    }
    void ckpt_load(const Ckpt& c) {
        const std::uint8_t* d = c.blob.get();
        rec.lose();
        for (const auto& [dev, n] : state_ranges(c.pos)) {
            MAAVO_HIP(hipMemcpyAsync(dev, d, n, hipMemcpyHostToDevice, stream));
            d += n;
        }
        MAAVO_HIP(hipStreamSynchronize(stream));   // the pageable source must stay valid until the copies are done
        rec.rebase(c.pos);
    }
};

// M7.5: the pinned expert store of the cache mode. Read-only after it is built (the cache's seed and refills only read from it), so engines of one process that run the same model share one:
// the registry holds weak references, an engine (or a test that keeps Engine::expert_store_handle()) keeps it alive. A store of another model is not found, a stale one is never returned.
struct PinnedStore {
    std::vector<void*> bufs;
    std::vector<ExpertGeom> geom;
    std::vector<void*> host_cpu;
    std::vector<const std::uint8_t*> host_dev;
    ~PinnedStore() { for (void* p : bufs) if (p) (void)hipHostFree(p); }
};
namespace {
std::mutex g_store_mu;
std::map<std::string, std::weak_ptr<PinnedStore>> g_stores;
}
std::shared_ptr<PinnedStore> find_pinned_store(const std::string& key) {
    // Sharing a pinned store between live engines hung in the KFD map step (reproduced with
    // cache_miss_lane_bit_exact: third engine reuses the store, then amdgpu_amdkfd_gpuvm_map_memory_to_gpu
    // blocks forever). Opt-in only until understood.
    { const char* e = std::getenv("MAAVO_STORE_SHARE"); if (!(e && *e && *e != '0')) return nullptr; }
    std::lock_guard<std::mutex> lk(g_store_mu);
    const auto it = g_stores.find(key);
    return it == g_stores.end() ? nullptr : it->second.lock();
}
void register_pinned_store(const std::string& key, const std::shared_ptr<PinnedStore>& s) {
    std::lock_guard<std::mutex> lk(g_store_mu);
    g_stores[key] = s;
}

Engine::Engine() = default;
Engine::~Engine() = default;

// ---- static KV / indexer storage (M7.2, M7.4c) ----------------------------------------------------------------------------------------------------
// Buffer b of one QSA layer: 0 K, 1 V, 2 Ks, 3 Vs (int8 scales), 4 idxraw, 5 pooled keys. n positions.
std::size_t Engine::Impl::kv_buf_bytes(int b, std::size_t n) const {
    switch (b) {
        case 0: case 1: return n * 512 * (opt.kv_int8 ? 1 : 2);
        case 2: case 3: return opt.kv_int8 ? n * 2 * 2 : 0;
        case 4: return n * 128 * 2;
        default: return (n / 4 + 4) * 128 * 2;
    }
}
int Engine::Impl::kv_chunks_for(int b, int n) const {
    static const std::size_t g = gpu::VmmRegion::granularity();
    return int((std::min(kv_buf_bytes(b, std::size_t(n)), kv_buf_bytes(b, std::size_t(opt.max_ctx))) + g - 1) / g);
}
int Engine::Impl::kv_first_pos(int b, int c) const {
    int lo = 0, hi = opt.max_ctx;   // kv_chunks_for(b, hi) > c is the caller's precondition
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (kv_chunks_for(b, mid) > c) hi = mid; else lo = mid + 1;
    }
    return lo;
}
std::size_t Engine::Impl::kv_bytes_for(int target) const {   // physical bytes (chunk-rounded) of all QSA layers for `target` positions
    const std::size_t g = gpu::VmmRegion::granularity();
    int n_qsa = 0;
    for (const LayerW& L : layers) n_qsa += L.gdn ? 0 : 1;
    std::size_t t = 0;
    for (int b = 0; b < 6; ++b) t += (kv_buf_bytes(b, target) + g - 1) / g * g;
    return t * std::size_t(n_qsa);
}
void Engine::Impl::dev_zero(void* p, std::size_t n) {
    if (!zero_mod) zero_mod = std::make_unique<gpu::Module>("cache_ops");
    unsigned long long n16 = n / 16;
    void* args[2] = {&p, &n16};
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(1024, (n + 4095) / 4096));
    MAAVO_HIP(hipModuleLaunchKernel(zero_mod->function("cache_zero"), grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
}
void Engine::Impl::kv_update_stats() {
    std::size_t t = 0;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b)
            if (kvr[qi * 6 + b].reserved()) t += std::size_t(kv_chunks_for(b, kv_pos)) * kvr[qi * 6 + b].chunk();
    st.kv_mapped_bytes = t;
    st.kv_positions = kv_pos;
}
// allocate(): maps the first chunks of every region (positions [0, target)) to the region's own physical memory.
void Engine::Impl::kv_map_dedicated(int target) {
    kv_zeroed.assign(kvr.size(), 0);
    kv_nded.assign(kvr.size(), 0);
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            if (!kvr[i].reserved()) continue;
            const int n = kv_chunks_for(b, target);
            kvr[i].map_new(0, std::size_t(n));
            kv_nded[i] = n;
        }
    kv_pos = target;
    kv_cap_pos = target;
    st.kv_capacity_positions = target;
    st.kv_dedicated_bytes = 0;
    for (std::size_t i = 0; i < kvr.size(); ++i) st.kv_dedicated_bytes += std::size_t(kv_nded[i]) * kvr[i].chunk();
    kv_update_stats();
}
// Open, cache mode, after setup_cache(): the rest of every KV range is mapped now. In the order the KV grows (the position at which each chunk is first needed, ties by region), the first
// chunks go to dedicated memory as far as the free VRAM above cache_reserve_mib reaches, all later ones to the physical chunks of the arena's top end (the first aliased chunk to the very last
// arena chunk, and so on downwards). hipMemMap of one handle into two ranges is legal. A chunk past the number the arena can give (the
// slot rows below lend + 4 are never retired) stays unmapped: kv_cap_pos is the last position count that needs none of them.
void Engine::Impl::kv_static_map() {
    const std::size_t g = slot_vmm.chunk();
    struct Ent { int first, region, chunk; };
    std::vector<Ent> sched;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            if (!kvr[i].reserved()) continue;
            for (int c = kv_nded[i]; c < int(kvr[i].chunks()); ++c) sched.push_back({kv_first_pos(b, c), int(i), c});
        }
    std::sort(sched.begin(), sched.end(), [](const Ent& x, const Ent& y) { return x.first != y.first ? x.first < y.first : x.region != y.region ? x.region < y.region : x.chunk < y.chunk; });
    // dedicated extras from the free VRAM above the reserve
    std::size_t free_b = 0, tot = 0;
    gpu::vram_info(free_b, tot);
    const std::size_t reserve = std::size_t(opt.cache_reserve_mib) << 20;
    const std::size_t extra = std::min<std::size_t>(sched.size(), free_b > reserve ? (free_b - reserve) / g : 0);
    {
        std::vector<int> add(kvr.size(), 0);
        for (std::size_t k = 0; k < extra; ++k) ++add[sched[k].region];
        for (std::size_t i = 0; i < kvr.size(); ++i)
            if (add[i]) { kvr[i].map_new(std::size_t(kv_nded[i]), std::size_t(add[i])); kv_nded[i] += add[i]; }
    }
    // the rest: arena chunks from the top
    const std::size_t A = slot_vmm.chunks();
    const std::size_t keep_rows = std::size_t(cache_lend) + 4;   // ExpertCache::retire keeps at least lend + 4 slot rows
    const std::size_t first_ok = (cache_head + keep_rows * cache_pitch + g - 1) / g;   // lowest arena chunk that lies entirely above the kept rows
    const std::size_t k_cap = A > first_ok ? A - first_ok : 0;
    const std::size_t n_alias = sched.size() - extra, k_map = std::min(n_alias, k_cap);
    kv_alias_first.clear();
    std::vector<int> first_c(kvr.size(), -1), cnt(kvr.size(), 0);
    for (std::size_t a = 0; a < k_map; ++a) {
        const Ent& e = sched[extra + a];
        if (first_c[e.region] < 0) first_c[e.region] = e.chunk;
        if (e.chunk != first_c[e.region] + cnt[e.region]) throw std::logic_error("kv_static_map: the chunks of a region are not handed over in order");
        kvr[e.region].map_alias(std::size_t(e.chunk), slot_vmm.handle(A - 1 - a));
        ++cnt[e.region];
        kv_alias_first.push_back(e.first);
    }
    for (std::size_t i = 0; i < kvr.size(); ++i) if (cnt[i]) kvr[i].set_access(std::size_t(first_c[i]), std::size_t(cnt[i]));
    kv_cap_pos = k_map == n_alias ? opt.max_ctx : sched[extra + k_map].first - 1;
    st.kv_capacity_positions = kv_cap_pos;
    st.kv_dedicated_bytes = 0;
    for (std::size_t i = 0; i < kvr.size(); ++i) st.kv_dedicated_bytes += std::size_t(kv_nded[i]) * g;
    st.kv_aliased_bytes = k_map * g;
    if (opt.verbose)
        std::fprintf(stderr, "engine: KV mapped for %d positions: %.0f MiB dedicated (%zu chunks beyond the initial %d positions from free VRAM), %.0f MiB aliased to the top of the expert cache arena%s\n",
                     opt.max_ctx, st.kv_dedicated_bytes / 1048576.0, extra, std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)), st.kv_aliased_bytes / 1048576.0,
                     kv_cap_pos < opt.max_ctx ? (", capacity limited to " + std::to_string(kv_cap_pos) + " positions").c_str() : "");
}
int Engine::Impl::kv_rows_for(int alias_chunks) const {
    if (alias_chunks <= 0) return 0;
    const std::size_t g = slot_vmm.chunk();
    const std::size_t j = slot_vmm.chunks() - std::size_t(alias_chunks);   // lowest arena chunk in use
    const int keep = j * g > cache_head ? int((j * g - cache_head) / cache_pitch) : 0;   // rows that lie entirely below it stay active
    return std::max(0, st.cache_slots_initial - keep);
}
// Zeroes (shader fill) the addressable bytes of every region that were not zeroed yet (chunk-rounded) and waits for it.
void Engine::Impl::kv_zero_active() {
    bool any = false;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            const gpu::VmmRegion& r = kvr[i];
            if (!r.reserved()) continue;
            const std::size_t want = std::size_t(kv_chunks_for(b, kv_pos)) * r.chunk();
            if (want > kv_zeroed[i]) { dev_zero(r.base() + kv_zeroed[i], want - kv_zeroed[i]); kv_zeroed[i] = want; any = true; }
        }
    if (any) MAAVO_HIP(hipStreamSynchronize(stream));
}
// Makes positions [0, npos) addressable in every KV / indexer region; the one range check before any kernel touches a KV address (throws beyond max_ctx). Purely logical since M7.4c: the
// memory is mapped. Growing hands slot rows to the KV (retire) and zeroes the chunks that come into use.
void Engine::Impl::kv_ensure(int npos) {
    if (npos > opt.max_ctx) throw std::runtime_error("positions up to " + std::to_string(npos - 1) + " exceed max_ctx " + std::to_string(opt.max_ctx));
    if (dbg_skip_kv_ensure) return;
    if (npos <= kv_pos) return;
    if (!kv_grow) throw std::logic_error("kv_ensure: positions beyond the mapped range without a growable KV cache");
    if (npos > kv_cap_pos)
        throw std::runtime_error("unavailable: " + std::to_string(npos) + " positions need more KV memory than the expert cache can give (capacity " + std::to_string(kv_cap_pos) + " positions, at least " +
                                 std::to_string(cache_lend + 4) + " slot rows stay in the cache)");
    kv_grow_to(std::min(kv_cap_pos, std::max(npos, kv_pos + std::max(opt.kv_grow_step, 1))));
}

void Engine::Impl::kv_check(int first, int n, const char* who) const {
    if (first < 0 || n < 0 || first + n > kv_pos || kv_pos > opt.max_ctx)
        throw std::logic_error(std::string("KV overrun guard: ") + who + " uses KV positions [" + std::to_string(first) + ", " + std::to_string(first + n) + ") but only " + std::to_string(kv_pos) +
                               " are addressable (max_ctx " + std::to_string(opt.max_ctx) + "): beyond that the KV range aliases live expert slots");
    if (kv_grow && cache) {
        const int need = kv_rows_for(kv_alias_count(kv_pos));
        if (cache->retired_slots() < need)
            throw std::logic_error(std::string("KV overrun guard: ") + who + ": " + std::to_string(kv_pos) + " KV positions are addressable but only " + std::to_string(cache->retired_slots()) +
                                   " slot rows are retired (" + std::to_string(need) + " needed): the KV would overlap live expert slots");
    }
}

void Engine::Impl::kvg_push() {
    if (!kvg_device) return;
    const int lim = dbg_kvg_limit >= 0 ? dbg_kvg_limit : kv_pos;
    each_decode_module([&](const gpu::Module& m) { gpu::kv_guard_set_limit(m, lim); });
    if (pf) pf->kv_guard_set_limit(lim);
}

void Engine::Impl::kvg_poll(const char* who) {
    if (!kvg_device) return;
    gpu::KvGuardHit h;
    each_decode_module([&](const gpu::Module& m) { if (!h.count) h = gpu::kv_guard_take(m); });
    if (!h.count && pf) h = pf->kv_guard_take();
    if (h.count)
        throw std::logic_error(std::string("KV overrun guard (device): ") + who + ": " + std::to_string(h.count) + " KV access(es) beyond the addressable range; first: kind " + std::to_string(h.kind) +
                               " (1 K/V write, 2 idx key write, 3 pooled write, 4 K/V read, 5 pooled read, 6 idx key read), position " + std::to_string(h.value) + ", limit " + std::to_string(h.limit) +
                               ", workgroup " + std::to_string(h.block));
}

void Engine::Impl::kv_grow_to(int target) {
    const int slots_before = cache ? cache->active_slots() : 0;
    const int rows = kv_rows_for(kv_alias_count(target));
    if (rows > cache->retired_slots()) {
        MAAVO_HIP(hipStreamSynchronize(stream));
        const int act = cache->retire(rows - cache->retired_slots());   // logical: drain, demote, range-check records. Throws "unavailable" when too few slots would remain
        st.cache_slots = act;
        st.cache_slots_retired = st.cache_slots_initial - act;
        if (pf && cache_lend > 0)   // the lendable block moved down below the retired rows
            pf->attach(cache->row(cache->lend_first()), std::size_t(cache_lend) * cache_pitch);
    }
    kv_pos = target;
    kv_zero_active();   // hand-over: the chunks that come into use hold expert slots (or stale KV) and are zeroed before any kernel reads them
    kv_update_stats();
    kvg_push();
    if (opt.verbose)
        std::fprintf(stderr, "engine: KV addressable for %d positions (%.0f MiB), expert cache slots per layer %d -> %d\n", target, st.kv_mapped_bytes / 1048576.0, slots_before, cache->active_slots());
}

// reset(): the context is gone, so the KV above the initial positions is handed back and every retired slot row returns to the cache. Purely logical (M7.4c). Nothing is in flight (the
// engine is between passes) and nothing is lent.
void Engine::Impl::kv_shrink() {
    if (!kv_grow) return;
    const int keep = std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1));
    const int retired = cache ? cache->retired_slots() : 0;
    if (kv_pos <= keep && retired == 0) return;
    MAAVO_HIP(hipStreamSynchronize(stream));
    if (kv_pos > keep) {
        kv_pos = keep;
        // chunks backed by the arena hold other data from now on: they are zeroed again when they next come into use
        for (std::size_t i = 0; i < kvr.size(); ++i) kv_zeroed[i] = std::min(kv_zeroed[i], std::size_t(kv_nded[i]) * kvr[i].chunk());
        kv_update_stats();
        kvg_push();
    }
    if (retired > 0) {
        const int s0 = cache->active_slots();
        dev_zero(cache->row(s0), std::size_t(retired) * cache_pitch);   // the rows held KV: zeroed before the cache refills them
        MAAVO_HIP(hipStreamSynchronize(stream));
        const int act = cache->unretire(retired);
        st.cache_slots = act;
        st.cache_slots_retired = st.cache_slots_initial - act;
        st.cache_slots_returned += retired;
        if (pf && cache_lend > 0) pf->attach(cache->row(cache->lend_first()), std::size_t(cache_lend) * cache_pitch);
        if (opt.verbose) std::fprintf(stderr, "engine: reset gave back %d slot rows, expert cache slots per layer %d\n", retired, act);
    }
}

void Engine::Impl::allocate(std::string&) {
    const int n_bind = static_cast<int>(layers.size());   // trunk layers (+ the MTP block)
    const int n_gdn = [&] { int n = 0; for (int il = 0; il < n_bind; ++il) n += layers[il].gdn; return n; }();
    const int n_qsa = n_bind - n_gdn;
    // dense arena
    std::size_t dense = 0;
    for (const Slot& s : plan) dense += align_up(s.bytes, 256);
    const char* const no_sketch = opt.screened_head ? sketch_blocker(cfg.n_vocab) : "switched off";
    const std::size_t sketch_b = no_sketch ? 0 : sketch_bytes(cfg.n_vocab);   // behind the weights
    if (no_sketch && opt.exec == ExecMode::Window) std::fprintf(stderr, "engine: screened output head %s%s; every pass computes all logits\n", opt.screened_head ? "unavailable: " : "", no_sketch);
    dense += sketch_b;
    // experts
    std::size_t exp_bytes = 0;
    for (const ExpertSrc& e : expert_src) exp_bytes += e.g->n_bytes + e.u->n_bytes + e.d->n_bytes;
    // state
    const int ring = static_cast<int>(ring_n());
    const std::size_t state_b = Recurrent::bytes(n_gdn, ring, use_ring());   // the KV / indexer storage is separate (M7.2: VMM regions)
    st.vram_dense_bytes = dense;
    st.vram_state_bytes = state_b;   // + the mapped KV (EngineStats::kv_mapped_bytes)

    std::size_t free_b = 0, total_b = 0;
    gpu::vram_info(free_b, total_b);
    const std::size_t kv_full = kv_bytes_for(opt.max_ctx), kv_init = kv_bytes_for(std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)));
    const std::size_t other_nokv = dense + state_b + (96ull << 20);   // + scratch, logits, modules
    const std::size_t head_room = 768ull << 20;
    if (mode == ExpertMode::Auto) {
        mode = (other_nokv + kv_full + exp_bytes + head_room <= free_b) ? ExpertMode::Vram : (opt.exec == ExecMode::Window ? ExpertMode::Cache : ExpertMode::HostPinned);
    }
    kv_grow = mode == ExpertMode::Cache;   // only the cache can give memory back: the other modes map the whole max_ctx now
    const std::size_t other = other_nokv + (kv_grow ? kv_init : kv_full);
    if (mode == ExpertMode::Cache && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the expert cache needs the window exec mode");
    if (mode == ExpertMode::Vram && other + exp_bytes + head_room > free_b)
        throw std::runtime_error("unavailable: experts do not fit in VRAM (" + std::to_string((other + exp_bytes) >> 20) + " MiB needed, " +
                                 std::to_string(free_b >> 20) + " MiB free)");
    // M7.5: an engine of this process that runs the same model and holds the (read-only) pinned store of the cache mode shares it: no allocation, no copy (9 to 15 s of pinning per open otherwise)
    std::string store_key;
    std::shared_ptr<PinnedStore> reuse;
    if (mode == ExpertMode::Cache) {
        auto add = [&](const gguf::GgufFile& f) { for (const gguf::ShardInfo& sh : f.shards()) store_key += sh.path + ":" + std::to_string(sh.file_size) + ";"; };
        add(*file);
        if (mtp_gguf) { store_key += "mtp="; add(*mtp_gguf); }
        store_key += "blocks=" + std::to_string(n_bind);
        reuse = find_pinned_store(store_key);
    }
    if ((mode == ExpertMode::HostPinned || mode == ExpertMode::Cache)) {
        if (other + head_room > free_b) throw std::runtime_error("unavailable: dense weights and state do not fit in VRAM");
        const std::size_t avail = mem_available_kb() * 1024;
        if (!reuse && avail < exp_bytes + (4ull << 30))
            throw std::runtime_error("unavailable: pinning " + std::to_string(exp_bytes >> 20) + " MiB of experts would leave less than 4 GiB of RAM (MemAvailable " +
                                     std::to_string(avail >> 20) + " MiB)");
        // M7.11: between the refusal above and this level the engine opens, but the kernel has to push other processes' pages to swap while the store is pinned and the rest of the run has
        // little page cache to work with (see docs/reports/task_m7.11_report.md; the same figure is used by scripts/memcheck.sh).
        if (!reuse && avail < exp_bytes + kOpenWarnHeadroom)
            std::fprintf(stderr, "engine: warning: MemAvailable is %zu MiB, below the %zu MiB this open wants (%zu MiB pinned expert store + %zu MiB headroom): expect swapping while the store is pinned; "
                                 "close other programs for steady timings\n", std::size_t(avail >> 20), std::size_t((exp_bytes + kOpenWarnHeadroom) >> 20), std::size_t(exp_bytes >> 20), std::size_t(kOpenWarnHeadroom >> 20));
        else if (!reuse && opt.verbose)
            std::fprintf(stderr, "engine: MemAvailable %zu MiB before pinning %zu MiB of experts\n", std::size_t(avail >> 20), std::size_t(exp_bytes >> 20));
    }

    double pin_ms = 0;
    // expert-major pinned store geometry of a layer: record x = gate_x | up_x | down_x (each part 256-byte aligned), so that one expert is one contiguous copy
    auto store_geom = [&](int il) {
        const ExpertSrc& e = expert_src[il];
        CacheGeom cg;
        cg.g.len[0] = e.g->n_bytes / 256; cg.g.len[1] = e.u->n_bytes / 256; cg.g.len[2] = e.d->n_bytes / 256;
        cg.g.off[0] = 0;
        cg.g.off[1] = align_up(cg.g.len[0], 256);
        cg.g.off[2] = align_up(cg.g.off[1] + cg.g.len[1], 256);
        cg.g.stride = align_up(cg.g.off[2] + cg.g.len[2], 256);
        return cg;
    };
    // M7.5: in cache mode EVERY pinned buffer is allocated before the first byte of the model is read. hipHostMalloc gets slow (350 MB/s instead of 17 GB/s, measured)
    // once the page cache of the model file competes for the memory, which it does when the allocation of layer i follows the reads of layer i - 1.
    std::vector<void*> pre_pin;
    // Whatever touched the model before (a reference run, an earlier engine, an earlier process) leaves page-table entries and clean page cache that make the reclaim for the allocation below slow
    // (pinning took 28 to 37 s instead of 9 to 15 s); the pinned copy replaces the page cache copy anyway, so both go.
    if (!reuse && (mode == ExpertMode::Cache || mode == ExpertMode::HostPinned)) {
        // M10.2b: the shard that holds the engram table (11.5 GB, not part of the pinned store) keeps its page cache, so a restarted server does not begin with a cold table
        // (M9.3: 578K major faults in the first session). EngineOptions::evict_engram_cache (default true) keeps the M7.5 behaviour.
        if (opt.evict_engram_cache || !engram) file->evict_cache();
        else if (file->shards().size() == 1) {   // M12.1: a single-file model: "keep the engram table's shard" would keep the experts' page cache too, so drop everything around the table
            const gguf::ShardInfo& sh = file->shards()[0];
            const auto* m = static_cast<const std::uint8_t*>(sh.map.data);
            const auto* eb = engram->data;
            const auto* ee = engram->data + engram->n_bytes;
            if (eb > m) file->evict_range(m, static_cast<std::uint64_t>(eb - m));
            if (ee < m + sh.map.size) file->evict_range(ee, static_cast<std::uint64_t>(m + sh.map.size - ee));
        } else file->evict_cache_except(engram->shard);
        if (mtp_gguf) mtp_gguf->evict_cache();
    }
    auto store_bytes = [&](int il) { return mode == ExpertMode::Cache ? 256 * store_geom(il).g.stride : expert_src[il].g->n_bytes + expert_src[il].u->n_bytes + expert_src[il].d->n_bytes; };
    if (reuse) {
        store = reuse;
        st.shared_store_reused = true;
        ph("allocate: expert store shared with an open engine (no pinning, no copy)");
    } else if (mode == ExpertMode::Cache || mode == ExpertMode::HostPinned) {
        pre_pin.assign(n_bind, nullptr);
        const auto tp0 = std::chrono::steady_clock::now();
        // 4 threads: measured 8.5 s against 12.8 s for 17 GB with one
        std::vector<hipError_t> perr(4, hipSuccess);
        {
            std::vector<std::thread> th;
            for (int t = 0; t < 4; ++t)
                th.emplace_back([&, t] {
                    for (int il = t; il < n_bind && perr[t] == hipSuccess; il += 4) perr[t] = hipHostMalloc(&pre_pin[il], store_bytes(il), hipHostMallocDefault);
                });
            for (auto& t : th) t.join();
        }
        if (mode == ExpertMode::Cache) {   // owned by the store object (freed with it, even if a later layer failed)
            store = std::make_shared<PinnedStore>();
            store->bufs = pre_pin;
        } else {
            for (int il = 0; il < n_bind; ++il) if (pre_pin[il]) pinned.push_back(pre_pin[il]);
        }
        for (hipError_t e : perr) if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: hipHostMalloc of the expert store failed: ") + hipGetErrorString(e));
        pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        ph("allocate: expert store, hipHostMalloc of every layer (pinning)");
    }
    // dense weights
    ph("allocate: checks");
    dense_arena.alloc(dense + 4096);
    {
        // M7.11: through a small pinned staging buffer, not hipMemcpy straight from the mapped model file. A hipMemcpy from pageable memory makes the HIP runtime pin the source pages for the
        // GPU (a userptr registration that outlives the copy): the 2 GB of dense tensors in the model file then stayed resident in this process, and the driver faulted them back in
        // within 0.5 s whenever they were dropped (measured: RssFile 344 MiB right after madvise, 2272 MiB 0.5 s later, docs/reports/task_m7.11_report.md). The bytes are the same.
        constexpr std::size_t kStage = std::size_t(32) << 20;
        void* stg = nullptr;
        MAAVO_HIP(hipHostMalloc(&stg, kStage, hipHostMallocDefault));
        std::size_t off = 0;
        const auto upload = [&](const void* src, std::size_t bytes) {
            std::uint8_t* const at = dense_arena.as<std::uint8_t>() + off;
            for (std::size_t o = 0; o < bytes; o += kStage) {
                const std::size_t n = std::min(kStage, bytes - o);
                std::memcpy(stg, static_cast<const std::uint8_t*>(src) + o, n);
                MAAVO_HIP(hipMemcpy(at + o, stg, n, hipMemcpyHostToDevice));
            }
            off += align_up(bytes, 256);
            return at;
        };
        try {
            for (const Slot& s : plan) *s.dst = upload(s.src, s.bytes);
            if (sketch_b) {
                const auto t0 = std::chrono::steady_clock::now();
                const gguf::TensorInfo* t = find("output.weight");
                head_sketch = upload(sketch_matrix(t->data, t->n_bytes / cfg.n_vocab, cfg.n_vocab, quant::dequant_fn(t->type_id)).get(), sketch_b);
                if (opt.verbose)
                    std::fprintf(stderr, "engine: sketch of the output matrix: %.0f MiB, made in %.0f ms\n", sketch_b / 1048576.0,
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        } catch (...) { (void)hipHostFree(stg); throw; }
        MAAVO_HIP(hipHostFree(stg));
    }
    // The Lin.w pointers were stored through the slots (dst points into LayerW / HcW / Lin members).

    ph("allocate: dense weights upload (page-in of the dense tensors)");
    // experts
    expert_tables.alloc(std::size_t(n_bind) * 256 * sizeof(ExpertPtrsHost));
    if (mode == ExpertMode::Cache) cache_rng.alloc(std::size_t(n_bind) * sizeof(maavo_pk::PCacheRng));
    if (mode == ExpertMode::Vram) expert_vram.alloc(exp_bytes);
    std::size_t voff = 0;
    for (int il = 0; il < n_bind; ++il) {
        const ExpertSrc& e = expert_src[il];
        const std::size_t sz[3] = {e.g->n_bytes, e.u->n_bytes, e.d->n_bytes};
        const std::uint8_t* src[3] = {e.g->data, e.u->data, e.d->data};
        std::uint8_t* base;
        if (mode == ExpertMode::Vram) {
            base = expert_vram.as<std::uint8_t>() + voff;
            voff += sz[0] + sz[1] + sz[2];
            std::size_t o = 0;
            for (int k = 0; k < 3; ++k) {
                MAAVO_HIP(hipMemcpy(base + o, src[k], sz[k], hipMemcpyHostToDevice));
                o += sz[k];
            }
        } else if (mode == ExpertMode::Cache) {
            // expert-major pinned store: record x = gate_x | up_x | down_x (each part 256-byte aligned), so that one expert is one contiguous copy
            CacheGeom cg = store_geom(il);
            st.host_pinned_bytes += 256 * cg.g.stride;
            if (reuse) {
                { CacheGeom c; c.g = store->geom[il]; c.host_cpu = store->host_cpu[il]; c.host_dev = store->host_dev[il]; cgeom.push_back(c); }
            } else {
                void* p = pre_pin[il];
                const unsigned nth = 8;
                std::vector<std::thread> th;
                for (unsigned t = 0; t < nth; ++t)
                    th.emplace_back([&, t] {
                        for (int x = static_cast<int>(t) * 256 / static_cast<int>(nth); x < static_cast<int>(t + 1) * 256 / static_cast<int>(nth); ++x)
                            for (int k = 0; k < 3; ++k)
                                std::memcpy(static_cast<std::uint8_t*>(p) + std::size_t(x) * cg.g.stride + cg.g.off[k], src[k] + std::size_t(x) * cg.g.len[k], cg.g.len[k]);
                    });
                for (auto& t : th) t.join();
                void* dp = nullptr;
                MAAVO_HIP(hipHostGetDevicePointer(&dp, p, 0));
                cg.host_cpu = p;
                cg.host_dev = static_cast<const std::uint8_t*>(dp);
                cgeom.push_back(cg);
            }
            base = nullptr;
        } else {
            void* p = pre_pin[il];   // (M7.5: allocated up front like the cache mode's store)
            st.host_pinned_bytes += sz[0] + sz[1] + sz[2];
            std::vector<std::thread> th;
            const std::size_t off3[3] = {0, sz[0], sz[0] + sz[1]};
            for (unsigned t = 0; t < 8; ++t)   // 8 threads, each an eighth of the three tensors
                th.emplace_back([&, t] {
                    for (int k = 0; k < 3; ++k) {
                        const std::size_t a = sz[k] / 8 * t, b = t == 7 ? sz[k] : sz[k] / 8 * (t + 1);
                        std::memcpy(static_cast<std::uint8_t*>(p) + off3[k] + a, src[k] + a, b - a);
                    }
                });
            for (auto& t : th) t.join();
            void* dp = nullptr;
            MAAVO_HIP(hipHostGetDevicePointer(&dp, p, 0));
            base = static_cast<std::uint8_t*>(dp);
        }
        std::vector<ExpertPtrsHost> tab(256);
        for (int x = 0; x < 256; ++x) {
            if (mode == ExpertMode::Cache) {
                const CacheGeom& cg = cgeom.back();
                const std::uint8_t* r = cg.host_dev + std::size_t(x) * cg.g.stride;
                tab[x].gate = r + cg.g.off[0];
                tab[x].up = r + cg.g.off[1];
                tab[x].down = r + cg.g.off[2];
                continue;
            }
            tab[x].gate = base + std::size_t(x) * (sz[0] / 256);
            tab[x].up = base + sz[0] + std::size_t(x) * (sz[1] / 256);
            tab[x].down = base + sz[0] + sz[1] + std::size_t(x) * (sz[2] / 256);
        }
        // Cache mode: the cache controller zeroes and then writes every table with shader stores (ExpertCache ctor / seed); no DMA write to a table.
        if (mode != ExpertMode::Cache)
            MAAVO_HIP(hipMemcpy(expert_tables.as<std::uint8_t>() + std::size_t(il) * 256 * sizeof(ExpertPtrsHost), tab.data(),
                                256 * sizeof(ExpertPtrsHost), hipMemcpyHostToDevice));
        layers[il].experts = reinterpret_cast<const ExpertPtrsHost*>(expert_tables.as<std::uint8_t>() + std::size_t(il) * 256 * sizeof(ExpertPtrsHost));
        // M7.11: the source bytes of this layer's experts are copied (pinned store or VRAM) and never read again: drop their pages now, so the page cache of the model file does not grow to
        // the size of the experts (17 GB) while the pinned store of the same size is being filled. Not for a shared store (nothing was read).
        if (!(mode == ExpertMode::Cache && reuse)) evict_source(e.g), evict_source(e.u), evict_source(e.d);
    }
    st.vram_expert_bytes = mode == ExpertMode::Vram ? exp_bytes : 0;
    if (mode == ExpertMode::Cache && !reuse) {
        for (const CacheGeom& c : cgeom) { store->geom.push_back(c.g); store->host_cpu.push_back(c.host_cpu); store->host_dev.push_back(c.host_dev); }
        register_pinned_store(store_key, store);
    }
    { char b[96]; std::snprintf(b, sizeof b, "allocate: expert store (copy from the model file%s)", mode == ExpertMode::Cache || mode == ExpertMode::HostPinned ? "" : ", no pinned store"); ph(b); (void)pin_ms; }

    // state
    state.alloc(state_b);
    rec.place(state.data(), n_gdn, ring, use_ring());
    for (int il = 0, g = 0; il < n_bind; ++il) if (layers[il].gdn) layers[il].gdn_index = g++;
    // KV / indexer regions (M7.2): virtual ranges for max_ctx positions, physical memory mapped for the first kv_init positions (all of max_ctx unless the cache can give memory back)
    {
        const std::size_t g = gpu::VmmRegion::granularity();
        kvr.resize(std::size_t(n_qsa) * 6);
        int qi = 0;
        for (int il = 0; il < n_bind; ++il) {
            if (layers[il].gdn) continue;
            kv_layer.push_back(il);
            LayerW& Lw = layers[il];
            for (int b = 0; b < 6; ++b) {
                const std::size_t full = kv_buf_bytes(b, opt.max_ctx);
                if (full == 0) continue;
                kvr[std::size_t(qi) * 6 + b].reserve(full, g);
            }
            auto P = [&](int b) { return reinterpret_cast<_Float16*>(kvr[std::size_t(qi) * 6 + b].base()); };
            Lw.Kc = P(0); Lw.Vc = P(1);
            if (opt.kv_int8) { Lw.Ks = P(2); Lw.Vs = P(3); }
            Lw.idxraw = P(4); Lw.pooled = P(5);
            ++qi;
        }
        kv_map_dedicated(kv_grow ? std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)) : opt.max_ctx);
    }
    st.kv_int8_resolved = opt.kv_int8 != 0;
    // scratch
    const std::size_t nblk = std::size_t(opt.max_ctx) / 4 + 16;
    const std::size_t scratch_b = (std::size_t(cfg.n_vocab) + 140000) * 4 + nblk * 4 + (2 << 20);
    scratch.alloc(scratch_b);
    st.vram_scratch_bytes = scratch_b;
    {
        std::uint8_t* p = scratch.as<std::uint8_t>();
        auto fl = [&](std::size_t n) { float* r = reinterpret_cast<float*>(p); p += align_up(n * 4, 256); return r; };
        auto in = [&](std::size_t n) { int* r = reinterpret_cast<int*>(p); p += align_up(n * 4, 256); return r; };
        H = fl(HD); xn = fl(HD); lo = fl(256); z = fl(272); gate = fl(HD); a = fl(E); inj = fl(8); y = fl(E); Eg = fl(E);
        key = fl(HD); value = fl(E); qkvz = fl(12288); ba = fl(64); u = fl(CD); beta = fl(NV); gdec = fl(NV); og = fl(4096);
        Qf = fl(8192); Kp = fl(512); Vp = fl(512); Ik = fl(128); Iq = fl(512); Qn = fl(4096); IQn = fl(512);
        scores = fl(nblk); O = fl(4096); rlog = fl(256); wts = fl(8); moe_h = fl(gpu::MoeKernels::h_bytes(1) / 4);
        moe_part = fl(gpu::MoeKernels::part_bytes(1) / 4); moe_out = fl(E); shg = fl(FF); shu = fl(FF); shh = fl(FF);
        shout = fl(E); yffn = fl(E); logits = fl(cfg.n_vocab);
        sel = in(512 + 16); nsel = in(4); ids = in(8); amax = in(4);
        xq = reinterpret_cast<std::int8_t*>(p); p += align_up(gpu::xq_bytes(1, HD), 256);
        xm = p; p += align_up(gpu::xmeta_bytes(1, HD), 256);
        eng_dev = p; p += align_up(16 * engram_row_bytes, 256);
        if (static_cast<std::size_t>(p - scratch.as<std::uint8_t>()) > scratch_b) throw std::logic_error("scratch overflow");
    }
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_H), HD * 4, hipHostMallocDefault));
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_eng), 16 * engram_row_bytes, hipHostMallocDefault));
}

// Task V2: the masks that quick_spec_round_opts covers. Any other combination of the bits is refused.
constexpr const char* kRoundMasks = "supported: 0, 4 cut catch-up, 8 fused round, 12 both, 1036 = 12 with forced overflows, for tests only";
constexpr bool round_opts_ok(unsigned m) { return m == 0 || m == 4 || m == 8 || m == 12 || m == (12 | kRoundDbgOverflow); }

std::unique_ptr<Engine> Engine::open(const gguf::GgufFile& f, const EngineOptions& opt, std::string& error) {
    std::unique_ptr<Engine> m(new Engine());
    m->impl_ = std::make_unique<Impl>();
    Impl& I = *m->impl_;
    I.file = &f;
    I.opt = opt;
    I.mode = opt.experts;
    // M7.2: int8 KV is explicit: on when asked for, off when forbidden, otherwise on iff the allocated context exceeds kv_int8_auto_ctx (window exec mode only)
    if (opt.kv_int8 < 0) {
        I.opt.kv_int8 = (opt.exec == ExecMode::Window && opt.max_ctx > opt.kv_int8_auto_ctx) ? 1 : 0;
        if (opt.verbose) std::fprintf(stderr, "engine: KV cache %s (auto: max_ctx %d %s %d%s)\n", I.opt.kv_int8 ? "int8" : "F16", opt.max_ctx, I.opt.kv_int8 ? ">" : "<=", opt.kv_int8_auto_ctx,
                                      opt.exec == ExecMode::Window ? "" : ", int8 needs the window exec mode");
    } else {
        I.opt.kv_int8 = opt.kv_int8 ? 1 : 0;
        if (opt.verbose) std::fprintf(stderr, "engine: KV cache %s (forced by the option)\n", I.opt.kv_int8 ? "int8" : "F16");
    }
    I.round_opts = opt.round_opts;   // task V2
    if (const char* ev = std::getenv("MAAVO_ROUND_OPTS"); ev && *ev) {
        const char* const end = ev + std::strlen(ev);
        const auto r = std::from_chars(ev, end, I.round_opts);
        if (r.ec != std::errc() || r.ptr != end) { error = std::string("MAAVO_ROUND_OPTS: expected a whole decimal number, got '") + ev + "'"; return nullptr; }
    }
    if (!round_opts_ok(I.round_opts)) { error = "MAAVO_ROUND_OPTS / EngineOptions::round_opts: unsupported mask " + std::to_string(I.round_opts) + " (" + kRoundMasks + ")"; return nullptr; }
    if (I.round_opts && opt.verbose) std::fprintf(stderr, "engine: sampled round options 0x%x\n", I.round_opts);
    const auto t_open0 = std::chrono::steady_clock::now();
    auto t_ph = t_open0;
    const bool open_mem = [] { const char* e = std::getenv("MAAVO_OPEN_PROFILE"); return e && e[0] == '2'; }();
    auto phase = [&](const char* name) {   // M7.5: open-phase timer (EngineStats::open_phases_ms; printed with verbose or MAAVO_OPEN_PROFILE=1)
        const auto t = std::chrono::steady_clock::now();
        I.st.open_phases_ms.emplace_back(name, std::chrono::duration<double, std::milli>(t - t_ph).count());
        t_ph = t;
        if (open_mem) {   // M7.11: host memory of the process after every open phase (MAAVO_OPEN_PROFILE=2)
            const platform::ProcessMemory pm = platform::process_memory();
            if (pm.ok)
                std::fprintf(stderr, "engine: mem after \"%s\": anon %.0f MiB, file %.0f MiB, shmem (pinned) %.0f MiB, swapped %.0f MiB\n", name, pm.rss_anon / 1048576.0, pm.rss_file / 1048576.0,
                             pm.rss_shmem / 1048576.0, pm.swap_bytes / 1048576.0);
            else
                std::fprintf(stderr, "engine: mem after \"%s\": %s\n", name, pm.error.c_str());
        }
    };
    I.ph_cb = phase;
    try {
        if (!ModelConfig::from_gguf(f, I.cfg, error)) return nullptr;
        if (!I.cfg.validate(error)) return nullptr;
        if (I.cfg.n_expert != 256 || I.cfg.n_expert_used != 8 || I.cfg.n_embd != E || I.cfg.hc != HC || I.cfg.ssm_dt_rank != NV ||
            I.cfg.n_ff_exp != FF || I.cfg.ssm_d_state != 128 || I.cfg.head_dim != 256 || I.cfg.idx_head_dim != 128)
            throw std::runtime_error("unsupported: the engine kernels are fixed to the Qwen4-35B-A3B shapes");
        gpu::select_gfx1101();
        {   // M9.3: HIP device schedule flag (before the first stream of this engine)
            static const unsigned kFlag[5] = {0, hipDeviceScheduleSpin, hipDeviceScheduleYield, hipDeviceScheduleBlockingSync, hipDeviceScheduleAuto};
            static const char* kName[5] = {"default", "spin", "yield", "blocking-sync", "auto"};
            if (opt.hip_sched < 0 || opt.hip_sched > 4) throw std::runtime_error("hip_sched must be 0..4");
            if (opt.hip_sched == 0) I.st.hip_sched_applied = "runtime default (hipSetDeviceFlags not called)";
            else {
                const hipError_t e = hipSetDeviceFlags(kFlag[opt.hip_sched]);
                if (e != hipSuccess) throw std::runtime_error(std::string("hipSetDeviceFlags(") + kName[opt.hip_sched] + ") failed: " + hipGetErrorString(e));
                unsigned got = 0;
                const hipError_t e2 = hipGetDeviceFlags(&got);
                I.st.hip_sched_applied = std::string(kName[opt.hip_sched]) + " (hipGetDeviceFlags " + (e2 == hipSuccess ? std::to_string(got) : std::string("unavailable: ") + hipGetErrorString(e2)) + ")";
            }
            if (opt.verbose) std::fprintf(stderr, "engine: HIP device schedule: %s\n", I.st.hip_sched_applied.c_str());
        }
        MAAVO_HIP(hipStreamCreate(&I.stream));
        phase("config + device init");
        I.bind_all();
        phase("bind tensors");
        {   // M9.3: read advice for the engram mapping
            for (const gguf::ShardInfo& sh : f.shards()) {
                const auto* m = static_cast<const std::uint8_t*>(sh.map.data);
                if (m && I.engram->data >= m && I.engram->data + I.engram->n_bytes <= m + sh.map.size) I.engram_map = &sh.map;
            }
            if (opt.engram_advice < 0 || opt.engram_advice > 2) throw std::runtime_error("engram_advice must be 0..2");
            if (opt.engram_read == 1) {
                const gguf::ShardInfo* sh = nullptr;
                for (const gguf::ShardInfo& s : f.shards()) if (&s.map == I.engram_map) sh = &s;
                if (!sh || I.engram->file_offset == 0) throw std::runtime_error("engram read path: cannot locate the engram table in a shard file");
                std::string err;
                if (!platform::open_random_reader(sh->path, I.engram_rd, err)) throw std::runtime_error("engram read path: " + err);
                I.engram_foff = I.engram->file_offset;
            } else if (opt.engram_read != 0) throw std::runtime_error("engram_read must be 0 or 1");
            if (opt.engram_advice == 0) I.st.engram_advice_applied = "unchanged (the mapping's own advice)";
            else {
                if (!I.engram_map) throw std::runtime_error("engram advice: the engram table is not inside a mapping of the model file");
                std::string err;
                if (!platform::advise_mapped_range(*I.engram_map, I.engram->data, I.engram->n_bytes, opt.engram_advice == 2 ? platform::MapAdvice::Random : platform::MapAdvice::Normal, err))
                    throw std::runtime_error("engram advice: " + err);
                I.st.engram_advice_applied = opt.engram_advice == 2 ? "random" : "normal";
            }
            if (opt.verbose) std::fprintf(stderr, "engine: engram table %.0f MiB, rows read by %s, mapping advice %s, row prefetch %s\n", I.engram->n_bytes / 1048576.0,
                                          opt.engram_read == 1 ? "positional reads (no read-ahead)" : "copies from the mapping", I.st.engram_advice_applied.c_str(),
                                          opt.engram_prefetch ? "on" : "off");
        }
        I.gemv = std::make_unique<gpu::GemvKernels>();
        I.moe = std::make_unique<gpu::MoeKernels>();
        I.ops = std::make_unique<gpu::OpsLauncher>();
        if (opt.exec == ExecMode::Ops && I.engram->type_id == quant::GGML_Q4_1) I.evar = std::make_unique<gpu::OpsLauncher>("engram_var");
        I.ops_mod = std::make_unique<gpu::Module>("round_ops");
        I.f_fold = I.ops_mod->function("gdn_fold");
        phase("module load (gemv, moe, ops)");
        I.theta_scale = std::pow(I.cfg.rope_freq_base, -2.0f / static_cast<float>(I.cfg.n_rot));
        I.wgs = opt.wgs > 0 ? opt.wgs : 60;
        std::string why;
        I.allocate(why);
        phase("allocate: remainder (state, KV VA, scratch)");
        if (I.opt.kv_int8 && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the int8 KV cache is implemented for the window exec mode (and its batched prefill, MTP draft) only");
        if (opt.mtp && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the MTP draft needs the window exec mode");
        if (opt.exec == ExecMode::Window) I.setup_decode();
        phase("setup decode kernels + MTP");
        if (opt.prefill_chunk > 0) I.setup_prefill();   // before the cache arena takes the free VRAM
        if (!opt.mmproj.empty()) I.open_vision();
        phase("setup prefill");
        if (I.mode == ExpertMode::Cache) { I.setup_cache(); I.kv_static_map(); }
        phase("setup cache + seed + KV static map");
        I.kv_zero_active();   // the KV positions that are addressable from the start
        I.reset_state();
        phase("zero KV + reset");
        I.kvg_device = !I.kernels.empty() && gpu::kv_guard_present(I.window_kernel(1).module());   // built with MAAVO_KV_GUARD=1
        I.kvg_push();
        if (I.kvg_device && opt.verbose) std::fprintf(stderr, "engine: KV overrun guard: device checks are compiled in (MAAVO_KV_GUARD=1)\n");
        for (const Slot& sl : I.plan) I.evict_range_any(sl.src, sl.bytes);   // M7.11: the dense tensors are on the GPU (and the rows of the draft head were copied by setup_mtp)
        I.converted.clear();
        I.converted.shrink_to_fit();
        I.routers.clear();
        I.routers.shrink_to_fit();
        phase("release dense source pages");
        if (opt.verbose)
            std::fprintf(stderr, "engine: experts %s, VRAM dense %.0f MiB + experts %.0f MiB + state %.0f MiB + scratch %.0f MiB, pinned host %.0f MiB, max_ctx %d\n",
                         I.mode == ExpertMode::Vram ? "all resident in VRAM" : I.mode == ExpertMode::Cache ? "in pinned host memory + VRAM slot cache" : "in pinned host memory (zero-copy)", I.st.vram_dense_bytes / 1048576.0,
                         I.st.vram_expert_bytes / 1048576.0, I.st.vram_state_bytes / 1048576.0, I.st.vram_scratch_bytes / 1048576.0,
                         I.st.host_pinned_bytes / 1048576.0, opt.max_ctx);
        I.st.open_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open0).count();
        const char* ep = std::getenv("MAAVO_OPEN_PROFILE");
        if (opt.verbose || (ep && *ep && *ep != '0')) {
            std::fprintf(stderr, "engine: open took %.0f ms:\n", I.st.open_total_ms);
            for (const auto& p : I.st.open_phases_ms) std::fprintf(stderr, "engine:   %8.0f ms  %s\n", p.second, p.first.c_str());
        }
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    I.ph_cb = nullptr;
    return m;
}

ExecMode Engine::exec_mode() const { return impl_->opt.exec; }
const ModelConfig& Engine::config() const { return impl_->cfg; }
ExpertMode Engine::expert_mode() const { return impl_->mode; }
const EngineStats& Engine::stats() const { return impl_->st; }
void Engine::set_debug_hook(DebugHook hook) { impl_->hook = std::move(hook); }
int Engine::n_past() const { return impl_->n_past; }
void Engine::reset() { impl_->reset_state(); }
bool Engine::kv_guard_device() const { return impl_->kvg_device; }
void Engine::debug_skip_kv_ensure(bool on) { impl_->dbg_skip_kv_ensure = on; }
bool Engine::debug_kv_guard_limit(int positions) {
    if (!impl_->kvg_device) return false;
    impl_->dbg_kvg_limit = positions;
    impl_->kvg_push();
    return true;
}
void Engine::debug_kv_check(int first, int n) const { impl_->kv_check(first, n, "debug_kv_check"); }

void Engine::eval(std::int32_t token, int pos, float* host_logits, std::int32_t* argmax) {
    Impl& I = *impl_;
    const ModelConfig& cfg = I.cfg;
    if (pos != I.n_past) throw std::runtime_error("eval: position " + std::to_string(pos) + " does not continue the sequence (expected " + std::to_string(I.n_past) + ")");
    try { I.kv_ensure(pos + 1); } catch (const std::runtime_error& e) { throw std::runtime_error("eval: " + std::string(e.what())); }
    if (token < 0 || static_cast<std::uint32_t>(token) >= cfg.n_vocab) throw std::runtime_error("eval: token id outside the vocabulary");
    if (I.opt.exec == ExecMode::Window) {
        if (I.hook) throw std::runtime_error("unsupported: debug taps need --exec=ops (the window kernel has no per-op taps)");
        std::int32_t am = 0;
        I.eval_window(&token, 1, pos, &am, host_logits);
        if (argmax) *argmax = am;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t l0 = I.nl + I.ops->launches;
    I.history.push_back(token);

    // token embedding on the host, replicated into the 4 streams
    I.embd_deq(I.tok_embd->data + std::size_t(token) * I.embd_row_bytes, I.h_H, E);
    for (int s = 1; s < HC; ++s) std::memcpy(I.h_H + s * E, I.h_H, sizeof(float) * E);
    MAAVO_HIP(hipMemcpyAsync(I.H, I.h_H, HD * 4, hipMemcpyHostToDevice, I.stream));
    // engram rows (16 x IQ4_NL rows, gathered from the mmap into pinned staging)
    {
        std::int64_t rows[16];
        const std::int32_t p1 = pos >= 1 ? I.history[pos - 1] : -1, p2 = pos >= 2 ? I.history[pos - 2] : -1;
        cpu::ref::ple_rows(cfg, token, p1, p2, rows);
        for (int h = 0; h < 16; ++h) {
            if (rows[h] < 0 || static_cast<std::uint64_t>(rows[h]) >= I.engram->ne[1]) throw std::runtime_error("engram row out of range");
            std::memcpy(I.h_eng + h * I.engram_row_bytes, I.engram->data + std::size_t(rows[h]) * I.engram_row_bytes, I.engram_row_bytes);
        }
        MAAVO_HIP(hipMemcpyAsync(I.eng_dev, I.h_eng, 16 * I.engram_row_bytes, hipMemcpyHostToDevice, I.stream));
    }
    I.tap("inp_hc", -1, I.H, HD);
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) I.layer(il, pos);
    I.note_write(pos);
    I.n_past = pos + 1;

    if (host_logits || argmax) {
        I.hc_mix(I.H, I.head_hc, I.a, I.inj);
        I.tap("result_norm", -1, I.a, E);
        I.quantize(I.a, E);
        I.lin(I.output, I.a, I.logits);
        if (argmax) I.L("argmax_k", 1, 1024, static_cast<const float*>(I.logits), static_cast<int>(cfg.n_vocab), I.amax);
        if (host_logits) MAAVO_HIP(hipMemcpyAsync(host_logits, I.logits, std::size_t(cfg.n_vocab) * 4, hipMemcpyDeviceToHost, I.stream));
        if (argmax) MAAVO_HIP(hipMemcpyAsync(argmax, I.amax, 4, hipMemcpyDeviceToHost, I.stream));
    }
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    I.st.launches_last_eval = I.nl + I.ops->launches - l0;
    I.st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---- decode kernels -----------------------------------------------------------------------------------------------------------------------------
static maavo_pk::PLin table_of(const Lin& l) {
    return {l.w, l.kind == Lin::F32 ? static_cast<int>(maavo_pk::kF32) : l.kind == Lin::BF16 ? static_cast<int>(maavo_pk::kBF16) : static_cast<int>(l.wt), l.rows, l.cols};
}
static maavo_pk::PHc table_of(const HcW& h) { return {h.norm, table_of(h.down), table_of(h.up)}; }
// K, V and indexer rows of the live sequence: row = position
static maavo_pk::PKv flat_kv(const LayerW& L) {
    const auto u16 = [](_Float16* p) { return reinterpret_cast<std::uint16_t*>(p); };
    return {nullptr, L.Kc, L.Vc, u16(L.Ks), u16(L.Vs), u16(L.idxraw), u16(L.pooled), 0, 0, 0, 0};
}

maavo_pk::PLayer Engine::Impl::decode_layer(int il) const {
    const LayerW& L = layers[il];
    maavo_pk::PLayer o{};
    o.hc_attn = table_of(L.hc_attn);
    o.hc_ffn = table_of(L.hc_ffn);
    o.gdn = L.gdn;
    o.has_ple = L.has_ple;
    o.moe_kind = il == static_cast<int>(cfg.n_layer) ? mtp.expert_kind : static_cast<int>(L.moe_kind);
    o.blk = il;
    if (L.gdn) {
        o.qkvz = table_of(L.qkvz);
        o.beta_alpha = table_of(L.beta_alpha);
        o.ssm_out = table_of(L.ssm_out);
        o.conv1d = L.conv1d; o.dt = L.dt; o.A = L.A; o.ssm_norm = L.ssm_norm;
        o.st = rec.of_block(L.gdn_index);
    } else {
        o.q = table_of(L.q);
        o.k = table_of(L.k);
        o.v = table_of(L.v);
        o.o = table_of(L.o);
        o.idx_q = table_of(L.idx_q);
        o.idx_k = table_of(L.idx_k);
        o.q_norm = L.q_norm; o.k_norm = L.k_norm; o.idx_q_norm = L.idx_q_norm; o.idx_k_norm = L.idx_k_norm;
        o.st.kv = flat_kv(L);
        o.kv_i8 = opt.kv_int8 ? 1 : 0;
    }
    o.router = table_of(L.router);
    o.sh_gate = table_of(L.sh_gate);
    o.sh_up = table_of(L.sh_up);
    o.sh_down = table_of(L.sh_down);
    o.shexp_gate = L.shexp_gate;
    o.experts = reinterpret_cast<const maavo_pk::PExpert*>(L.experts);
    if (mode == ExpertMode::Cache) o.xrng = cache_rng.as<maavo_pk::PCacheRng>() + il;
    if (L.has_ple) {
        o.ple_key = table_of(L.ple_key);
        o.ple_value = table_of(L.ple_value);
        o.ple_nk = L.ple_nk; o.ple_nq = L.ple_nq; o.ple_nc = L.ple_nc; o.ple_conv = L.ple_conv;
    }
    return o;
}

// What the window pass and the draft chain have in common
void Engine::Impl::decode_dimensions(maavo_pk::PGlobalW& g) const {
    g.rms_eps = cfg.rms_eps;
    g.theta_scale = theta_scale;
    g.n_rot = static_cast<int>(cfg.n_rot);
    g.idx_top_blocks = static_cast<int>(cfg.idx_top_k) / 4;   // ModelConfig: the indexer pools four positions
    g.score_stride = opt.max_ctx / 4 + 16;
}

void Engine::Impl::setup_decode() {
    using namespace maavo_pk;
    if (opt.max_ctx / 4 > kMaxBlocks) throw std::runtime_error("unavailable: max_ctx " + std::to_string(opt.max_ctx) + " exceeds the " + std::to_string(4 * kMaxBlocks) + " positions of the decode kernels");
    int dev = 0, coop = 0;
    MAAVO_HIP(hipGetDevice(&dev));
    MAAVO_HIP(hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, dev));
    MAAVO_HIP(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev));
    if (!coop) throw std::runtime_error("unavailable: the device has no cooperative launch, which the decode kernels need");
    if (wgs < kMinWg || wgs > kProfWg)
        throw std::runtime_error("unsupported: decode kernels on " + std::to_string(wgs) + " workgroups (" + std::to_string(kMinWg) + " to " + std::to_string(kProfWg) + ")");

    std::vector<PLayer> table;
    int flips = 1;   // of the residual's two buffers: one per hyper-connection, one per PLE block
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
        table.push_back(decode_layer(il));
        flips += layers[il].has_ple ? 3 : 2;
    }
    win_hcur = flips & 1;
    trunk_layers.alloc(table.size() * sizeof(PLayer));
    trunk_layers.upload(table.data(), trunk_layers.size());
    PGlobalW& g = trunk.g;
    decode_dimensions(g);
    set_streamers(opt.streamers);
    g.layers = trunk_layers.as<PLayer>();
    g.n_layer = static_cast<int>(cfg.n_layer);
    g.head_hc = table_of(head_hc);
    g.output = table_of(output);
    g.sketch = head_sketch;
    g.n_vocab = static_cast<int>(cfg.n_vocab);
    g.engram_row_bytes = static_cast<int>(engram_row_bytes);
    g.engram_type = static_cast<int>(engram->type_id);
    g.ple_hist = rec.history();
    trunk.open(table.data(), nullptr, mode == ExpertMode::Cache, opt.prof);
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_emb), std::size_t(kWMax) * E * 4, hipHostMallocDefault));
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_engw), std::size_t(kWMax) * 16 * engram_row_bytes, hipHostMallocDefault));
    if (mode == ExpertMode::Cache) {
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_sched), sizeof(PSched), hipHostMallocDefault));
        *h_sched = {};
        h_sched->lanes = g.n_wg < kLaneMinWg ? 0 : std::clamp(opt.miss_lanes, 0, g.n_wg / 4);
    }
    f_window_in = ops_mod->function("window_in");
    kernels.emplace_back();
    for (int n = 1; n <= kWMax; ++n) kernels[0].window[n - 1] = std::make_unique<DecodeObject>("decode_window_n" + std::to_string(n), "decode_window", g);
    if (opt.mtp) {
        setup_mtp();
        if (round_opts & kRoundChain) setup_round();
    }
    st.wgs = wgs;
    st.stream_pages_pass = trunk.static_pages();
    if (opt.verbose)
        std::fprintf(stderr, "engine: decode kernels for 1..%d tokens per pass, %d workgroups, %d of them read weights ahead, %.1f MiB of working memory\n", kWMax, wgs, g.streamers, trunk.bytes() / 1048576.0);
}

// How many of the best logits of a row a draw with these parameters depends on; Impl::kAllLogits: on all of them
static int best_needed(const sampling::Params& sp) { return sp.has_penalties() ? 0 : sp.greedy() ? 1 : std::max(sp.top_k, 0); }

// ---- MTP draft ---------------------------------------------------------------------------------------------------------------------------------
void Engine::Impl::setup_mtp() {
    using namespace maavo_pk;
    Mtp& M = mtp;
    M.on = true;
    const std::size_t V = cfg.n_vocab;
    if (opt.mtp_vocab < 4 || opt.mtp_vocab % 4 || static_cast<std::size_t>(opt.mtp_vocab) > V)
        throw std::runtime_error("mtp_vocab must be a multiple of 4, at most " + std::to_string(V) + " (it is " + std::to_string(opt.mtp_vocab) + ")");
    M.rows = opt.mtp_vocab;
    if (opt.mtp_request_rows < 0 || opt.mtp_request_rows > M.rows) throw std::runtime_error("mtp_request_rows must be 0.." + std::to_string(M.rows));
    M.req_rows = opt.mtp_request_rows;
    if (tok_embd->type_id != quant::GGML_Q5_K && tok_embd->type_id != quant::GGML_Q8_0 && tok_embd->type_id != quant::GGML_IQ4_NL)
        throw std::runtime_error("unsupported: the draft kernel reads token embeddings in Q5_K, Q8_0 or IQ4_NL, this model has " + quant::type_name(tok_embd->type_id));
    // the draft vocabulary: the first tokens of the list. In ascending order, so that of two equal logits the lower row is the lower token, as with the full head
    if (opt.mtp_vocab_list.empty()) throw std::runtime_error("unavailable: the draft head needs a token frequency list (EngineOptions::mtp_vocab_list)");
    std::ifstream f(opt.mtp_vocab_list, std::ios::binary);
    if (!f) throw std::runtime_error("unavailable: cannot open the draft vocabulary list " + opt.mtp_vocab_list);
    std::vector<std::int32_t> ids(M.rows);
    f.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
    if (static_cast<std::size_t>(f.gcount()) != ids.size() * 4)
        throw std::runtime_error("unavailable: the draft vocabulary list " + opt.mtp_vocab_list + " has fewer than " + std::to_string(M.rows) + " entries");
    M.fixed.assign(V, 0);
    for (std::int32_t t : ids) {
        if (t < 0 || static_cast<std::size_t>(t) >= V || M.fixed[static_cast<std::size_t>(t)])
            throw std::runtime_error("unavailable: the draft vocabulary list has an out-of-range or duplicate token id");
        M.fixed[static_cast<std::size_t>(t)] = 1;
    }
    M.fill.assign(ids.end() - M.req_rows, ids.end());
    for (std::int32_t t : M.fill) M.fixed[static_cast<std::size_t>(t)] = 0;
    std::sort(ids.begin(), ids.end() - M.req_rows);
    std::sort(ids.end() - M.req_rows, ids.end());
    const gguf::TensorInfo* ot = find("output.weight");
    M.head_row = static_cast<int>((E / ot->type->block_elems) * ot->type->block_bytes);
    M.head_src = static_cast<const std::uint8_t*>(output.w);
    const auto rows_of = [&](DeviceBuffer& buf, std::size_t row, auto source) {
        std::vector<std::uint8_t> r(ids.size() * row);
        for (std::size_t i = 0; i < ids.size(); ++i) std::memcpy(r.data() + i * row, source(ids[i]), row);
        buf.alloc(r.size());
        buf.upload(r.data(), r.size());
        return r;
    };
    const std::vector<std::uint8_t> head = rows_of(M.head_rows, static_cast<std::size_t>(M.head_row), [&](std::int32_t t) { return ot->data + static_cast<std::size_t>(t) * M.head_row; });
    if (const char* const no_sketch = head_sketch ? sketch_blocker(ids.size()) : nullptr) std::fprintf(stderr, "engine: screened draft head unavailable: %s\n", no_sketch);
    else if (head_sketch) {
        M.sketch.alloc(sketch_bytes(ids.size()));
        M.sketch.upload(sketch_matrix(head.data(), static_cast<std::size_t>(M.head_row), ids.size(), quant::dequant_fn(ot->type_id)).get(), M.sketch.size());
    }
    rows_of(M.emb, embd_row_bytes, [&](std::int32_t t) { return embedding_row(t); });
    M.idmap.alloc(ids.size() * 4);
    M.idmap.upload(ids.data(), ids.size() * 4);
    M.idmap_h = ids;
    if (M.req_rows > 0) {
        if (M.head_row % 16 || embd_row_bytes % 16) throw std::runtime_error("unsupported: request rows of the draft head need row sizes that are multiples of 16 bytes");
        M.mark.assign(V, 0);
        M.rows_mod = std::make_unique<gpu::Module>("draft_rows");
        M.rows_fn = M.rows_mod->function("draft_rows");
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&M.h_rows), std::size_t(M.req_rows) * (12 + embd_row_bytes) + 64, hipHostMallocDefault));
    }
    // the chain: one block, and a head with the rows of the draft vocabulary
    PMtp t{};
    t.layer = decode_layer(static_cast<int>(cfg.n_layer));
    t.eh_proj = table_of(M.eh_proj);
    t.enorm = M.enorm;
    t.hnorm = M.hnorm;
    t.emb = M.emb.as<std::uint8_t>();
    t.emb_type = static_cast<int>(tok_embd->type_id);
    t.emb_row = static_cast<int>(embd_row_bytes);
    t.idmap = M.idmap.as<int>();
    t.n_rows = M.rows;
    ArrayPlan a;
    a.add(M.hprev, HD * 4);
    a.add(M.logits, std::size_t(M.rows) * 4);
    a.add(M.d_row, kMaxDraft * 4);
    a.add(t.xq, 5 * 2 * E);
    a.add(t.xm, 5 * 2 * E / 32 * 8);
    a.place(M.memory);
    M.table.alloc(sizeof t);
    PGlobalW& g = M.chain.g;
    decode_dimensions(g);
    M.chain.split_grid(wgs, 0, 8, 0);
    g.mtp = M.table.as<PMtp>();
    g.layers = &g.mtp->layer;
    g.n_layer = 1;
    g.head_hc = table_of(M.head_hc);
    g.output = table_of(output);
    g.output.w = M.head_rows.data();
    g.output.rows = M.rows;
    g.sketch = M.sketch.size() ? M.sketch.as<std::uint8_t>() : nullptr;
    g.n_vocab = M.rows;
    M.chain.open(&t.layer, &t, mode == ExpertMode::Cache, opt.prof);
    t.d_tok = M.d_tok = g.out_token;
    t.d_row = M.d_row;
    M.table.upload(&t, sizeof t);
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&M.h_emb), std::size_t(kMaxCatch) * E * 4, hipHostMallocDefault));
    kernels[0].draft = std::make_unique<DecodeObject>("decode_mtp", "decode_mtp", g);
    st.vram_mtp_bytes = M.dense_bytes + M.head_rows.size() + M.sketch.size() + M.emb.size() + M.idmap.size() + M.memory.size() + M.chain.bytes();
    if (mode == ExpertMode::Vram) {
        const ExpertSrc& e = expert_src[cfg.n_layer];
        st.vram_mtp_bytes += e.g->n_bytes + e.u->n_bytes + e.d->n_bytes;
    }
    if (opt.verbose)
        std::fprintf(stderr, "engine: MTP draft chain, head of %d rows (%d follow the request), %.0f MiB of VRAM without cached experts\n", M.rows, M.req_rows, st.vram_mtp_bytes / 1048576.0);
}

void Engine::Impl::mtp_request_rows(const std::int32_t* prompt, int n) {
    Mtp& M = mtp;
    if (!M.on || M.req_rows == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t R = static_cast<std::size_t>(M.req_rows), S = static_cast<std::size_t>(M.rows) - R;
    if (++M.stamp == 0) { std::fill(M.mark.begin(), M.mark.end(), 0u); M.stamp = 1; }
    std::vector<std::int32_t> want;
    want.reserve(R);
    auto take = [&](std::int32_t t) {
        if (t < 0 || static_cast<std::uint32_t>(t) >= cfg.n_vocab) return;   // image positions have no vocabulary id
        const std::size_t u = static_cast<std::size_t>(t);
        if (M.fixed[u] || M.mark[u] == M.stamp) return;
        M.mark[u] = M.stamp;
        want.push_back(t);
    };
    for (int i = n - 1; i >= 0 && want.size() < R; --i) take(prompt[i]);
    ++st.mtp_rows_calls;
    st.mtp_rows_prompt = static_cast<int>(want.size());
    for (std::size_t i = 0; i < R && want.size() < R; ++i) take(M.fill[i]);   // R entries, so the rows always fill up
    std::sort(want.begin(), want.end());   // the row order decides ties and the sampler's draws: it must not depend on what the rows held before
    MAAVO_HIP(hipStreamSynchronize(stream));   // the staging of the previous call and the host maps are free
    int* ids = reinterpret_cast<int*>(M.h_rows);
    int *row = ids + R, *gone = row + R;
    std::uint8_t* emb = M.h_rows + align_up(R * 12, 16);
    int k = 0, ng = 0;
    for (std::size_t i = 0; i < R; ++i) {
        const std::int32_t old = M.idmap_h[S + i];
        if (old == want[i]) continue;
        if (!std::binary_search(want.begin(), want.end(), old)) gone[ng++] = old;
        ids[k] = want[i];
        row[k] = static_cast<int>(S + i);
        std::memcpy(emb + std::size_t(k) * embd_row_bytes, embedding_row(want[i]), embd_row_bytes);
        ++k;
    }
    if (k) {
        ++M.rows_epoch;
        for (int i = 0; i < k; ++i) M.idmap_h[static_cast<std::size_t>(row[i])] = ids[i];
        maavo_dr::RowFill a{};
        a.head_src = M.head_src;
        a.head_dst = M.head_rows.as<std::uint8_t>();
        a.sketch_src = head_sketch;
        a.sketch_dst = M.sketch.size() ? M.sketch.as<std::uint8_t>() : nullptr;
        a.emb_src = emb;
        a.emb_dst = M.emb.as<std::uint8_t>();
        a.idmap = M.idmap.as<int>();
        a.inv = smp ? smp->remap_rows(gone, ng, ids, row, k) : nullptr;   // a sampler made later reads idmap_h
        a.ids = ids;
        a.row = row;
        a.gone = gone;
        a.n = k;
        a.n_gone = ng;
        a.head_row = M.head_row;
        a.emb_row = static_cast<int>(embd_row_bytes);
        void* argv[1] = {&a};
        MAAVO_HIP(hipModuleLaunchKernel(M.rows_fn, static_cast<unsigned>(std::min(k, 480)), 1, 1, 256, 1, 1, 0, stream, argv, nullptr));
    }
    st.mtp_rows_changed = k;
    st.mtp_rows_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Steps of a chain that end before the experts and log none
static int unlogged_steps(const maavo_pk::PTokenM& tk) { return tk.cut_catch ? tk.ncatch - (tk.nd > 0 ? 1 : 0) : 0; }

// Checks what a draft chain is asked for and fills in the part of the kernel's argument that every use of it has. The embeddings of the catch-up tokens stay in pinned memory, where the kernel reads
// them: no chain may be running.
maavo_pk::PTokenM Engine::Impl::chain_args(const char* who, int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd) {
    using namespace maavo_pk;
    const auto refuse = [&](const std::string& why) { return std::runtime_error(std::string(who) + ": " + why); };
    if (!mtp.on) throw refuse("the engine was opened without EngineOptions::mtp");
    if (ncatch < 1 || ncatch > kMaxCatch) throw refuse(std::to_string(ncatch) + " catch-up tokens (1.." + std::to_string(kMaxCatch) + " supported)");
    if (nd < 0 || nd > kMaxDraft) throw refuse(std::to_string(nd) + " drafts (0.." + std::to_string(kMaxDraft) + " supported)");
    // Positions below mtp_past() may be evaluated again: the speculative loop redoes those that were drafted with the block's own hidden state. Rows behind the current position are never read.
    if (pos0 < 0 || pos0 > mtp.n) throw refuse("position " + std::to_string(pos0) + " leaves a gap in the MTP cache (mtp_past = " + std::to_string(mtp.n) + ")");
    const int positions = ncatch + std::max(nd - 1, 0);
    try { kv_ensure(pos0 + positions); } catch (const std::runtime_error& e) { throw refuse(e.what()); }
    kv_check(pos0, positions, who);
    PTokenM tk{};
    tk.pos0 = pos0;
    tk.ncatch = ncatch;
    tk.nd = nd;
    tk.prof = opt.prof;
    tk.cut_catch = (round_opts & kRoundCutCatch) ? 1 : 0;
    tk.emb_cat = mtp.h_emb;
    tk.route_log = mtp.chain.g.route_log;
    tk.img = image_pos(pos0, who);
    for (int i = 0; i < ncatch; ++i) {
        if (ctoks[i] < 0 || static_cast<std::uint32_t>(ctoks[i]) >= cfg.n_vocab) throw refuse("token id outside the vocabulary");
        if (!hsrc_ovr && (hsel[i] < -1 || hsel[i] >= win_n || (hsel[i] >= 0 && !win_head_valid)))
            throw refuse("hidden state selector " + std::to_string(hsel[i]) + " is not available (last window pass: " + std::to_string(win_n) + " positions, " + (win_head_valid ? "head run" : "no head run") + ")");
        tk.hsrc[i] = hsrc_ovr ? hsrc_ovr[i] : hsel[i] < 0 ? mtp.hprev : win_hidden(hsel[i]);
        embd_deq(embedding_row(ctoks[i]), mtp.h_emb + std::size_t(i) * E, E);
    }
    return tk;
}

// The chain has ended and its reply is on the host. routes: the experts of `steps` steps
void Engine::Impl::end_chain(const int* routes, int steps, ExpertCache::PassGuard& pg, const char* who) {
    const maavo_pk::Ctl& c = mtp.chain.reply->ctl;
    if (c.abort) {
        pg.end();
        mtp.chain.clear_control();
        throw std::runtime_error(std::string(who) + ": a grid barrier of the draft kernel timed out");
    }
    if (cache) {
        pg.end({routes, steps, static_cast<int>(cfg.n_layer), 1, 1});
        if (opt.cache_audit) cache->audit();
        check_bad_ptr(c);
    }
    kvg_poll(who);
}

void Engine::Impl::mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts) {
    const auto t0 = std::chrono::steady_clock::now();
    maavo_pk::PTokenM tk = chain_args("mtp_draft", pos0, ctoks, hsel, ncatch, nd);
    tk.top = screened(mtp.chain.g.sketch, 1);
    if (tk.top) tk.logits = mtp.logits;
    if (cache) cache->check();
    ExpertCache::PassGuard pg(cache.get());
    launch(draft_kernel(), mtp.chain, tk);
    const int steps = ncatch + std::max(nd - 1, 0), cut = unlogged_steps(tk);
    mtp.chain.read(stream, nd, cache ? steps : 0);
    MAAVO_HIP(hipStreamSynchronize(stream));
    const DecodeReply& r = *mtp.chain.reply;
    end_chain(r.routes + std::size_t(cut) * 8, steps - cut, pg, "mtp_draft");
    if (nd) std::copy_n(r.tokens, nd, drafts);
    mtp.n = pos0 + ncatch;
    st.mtp_barriers_last = r.ctl.barriers;
    st.mtp_steps_last = steps;
    st.mtp_phase_us_last = mtp.chain.phase_times(wall_khz);
    st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::Impl::check_bad_ptr(const maavo_pk::Ctl& c) {
    if (!cache || c.bad_ptr == 0) return;
    char b[160];
    std::snprintf(b, sizeof b, "last: block %u expert %u %s pointer 0x%llx", c.bad_blk, c.bad_id, c.bad_k == 0 ? "gate" : c.bad_k == 1 ? "up" : "down", static_cast<unsigned long long>(c.bad_val));
    cache->device_errors(c.bad_ptr, b);
}

// The expert cache takes the VRAM that is left after everything else is allocated; seeds it from the usage profile.
void Engine::Impl::setup_cache() {
    // a row: one cell per trunk layer. They share their cells, so each of these holds the largest trunk expert.
    std::size_t cell = 0;
    for (std::size_t il = 0; il < cfg.n_layer; ++il) cell = std::max(cell, cgeom[il].g.stride);
    const std::size_t pitch = cfg.n_layer * cell, mtp_cell = cgeom.size() > cfg.n_layer ? cgeom[cfg.n_layer].g.stride : 0;
    std::size_t free_b = 0, total_b = 0;
    gpu::vram_info(free_b, total_b);
    const std::size_t reserve = std::size_t(opt.cache_reserve_mib) << 20;
    if (free_b <= reserve) throw std::runtime_error("unavailable: no VRAM left for the expert cache (" + std::to_string(free_b >> 20) + " MiB free, reserve " + std::to_string(reserve >> 20) + " MiB)");
    const auto rows_in = [&](std::size_t bytes, std::size_t row) { return static_cast<int>(std::min<std::size_t>(256, bytes / row)); };
    int slots = opt.cache_slots > 0 ? std::min(opt.cache_slots, 256) : rows_in(free_b - reserve, pitch + mtp_cell);
    // The MTP block gets more cells than a trunk layer: its experts are missed three times as dearly (0.12 ms each: every step of the draft chain waits for the whole of them), and the gain per cell
    // falls to that of the trunk's at about 160 (docs/reports/task_read_ahead_report.md)
    const int mtp_slots = mtp_cell == 0 ? 0 : opt.mtp_slots > 0 ? std::min(opt.mtp_slots, 256) : opt.cache_slots > 0 ? slots : std::max(slots, std::min(160, 2 * slots));
    if (opt.cache_slots <= 0) slots = rows_in(free_b - reserve - std::min(free_b - reserve, std::size_t(mtp_slots) * mtp_cell), pitch);
    if (slots < 4) throw std::runtime_error("unavailable: the expert cache would get fewer than 4 slots per layer (" + std::to_string(free_b >> 20) + " MiB free)");
    cache_head = std::size_t(mtp_slots) * mtp_cell;
    cache_pitch = pitch;
    const std::size_t arena_b = cache_head + std::size_t(slots) * pitch;
    if (arena_b + reserve > free_b && opt.cache_slots > 0) throw std::runtime_error("unavailable: " + std::to_string(slots) + " slots per layer need " + std::to_string(arena_b >> 20) + " MiB, only " + std::to_string(free_b >> 20) + " MiB free");
    // M6.2: the top `lend` slots of every layer form one contiguous block (slot-major: slot row k holds slot (slots - lend + k) of layer 0, 1, ...) that the batched prefill uses as
    // scratch and staging memory while the slots are lent (ExpertCache::lend)
    int lend = 0;
    if (pf && opt.prefill_lend) {
        lend = static_cast<int>((pf->required_bytes() + pitch - 1) / pitch);
        if (lend > slots - 4) throw std::runtime_error("unavailable: the batched prefill scratch (" + std::to_string(pf->required_bytes() >> 20) + " MiB) needs " + std::to_string(lend) + " of the " + std::to_string(slots) + " slots per layer; lower --prefill-chunk or the staging size");
    }
    cache_lend = lend;
    ph("cache: sizing");
    slot_vmm.reserve(arena_b, gpu::VmmRegion::granularity());   // 2 MiB chunks, the same size as the KV chunks that alias the top ones
    slot_vmm.map_new(0, slot_vmm.chunks());                       // mapped once, here; retire / unretire never touch the driver
    ph("cache: VMM arena create + map");
    std::vector<ExpertCacheLayer> cl;
    for (std::size_t il = 0; il < cgeom.size(); ++il) {
        ExpertCacheLayer L;
        L.host_dev = cgeom[il].host_dev;
        L.table = const_cast<ExpertPtrsHost*>(layers[il].experts);
        L.rng_dev = cache_rng.as<std::uint8_t>() + il * sizeof(maavo_pk::PCacheRng);
        L.geom = cgeom[il].g;
        L.pool = il < cfg.n_layer ? 0 : 1;
        cl.push_back(L);
    }
    ExpertCacheCfg cc;
    cc.arena = slot_vmm.base();
    cc.mtp_slots = mtp_slots;
    cc.pitch = pitch;
    cc.slots = slots;
    cc.lend_slots = lend;
    cc.halflife = opt.cache_halflife;
    cc.admit_margin = opt.cache_admit_margin;
    if (h_sched && h_sched->lanes > 0) cc.land_cells = 80;   // a window misses about 30 distinct experts, after a prefill more; every free cell is one resident expert less
    cc.audit = opt.cache_audit;
    cc.profile = opt.cache_profile;
    cc.verbose = opt.verbose;
    cache = std::make_unique<ExpertCache>(cc, std::move(cl));
    ph("cache: controller ctor (module, zero arena)");
    cache->seed();
    ph("cache: seed (shader copy of resident experts)");
    if (lend > 0) {
        pf->attach(cache->row(cache->lend_first()), std::size_t(lend) * pitch);
        pf->bind_cache(cache.get());
    }
    st.vram_cache_bytes = arena_b;
    st.cache_slots = slots;
    st.cache_slots_initial = slots;
    st.mtp_slots = mtp_slots;
    st.vram_free_before_cache = free_b;
    if (opt.verbose)
        std::fprintf(stderr, "engine: expert cache arena %.0f MiB = %d slots x %d layers + %d for the MTP block (free VRAM was %.0f MiB, reserve %d MiB, %.1f%% of the trunk's experts resident)%s\n", arena_b / 1048576.0,
                     slots, static_cast<int>(cfg.n_layer), mtp_slots, free_b / 1048576.0, opt.cache_reserve_mib, 100.0 * slots / 256.0,
                     lend > 0 ? (", top " + std::to_string(lend) + " slots per layer lent to the batched prefill scratch (" + std::to_string(std::size_t(lend) * pitch >> 20) + " MiB)").c_str() : "");
}

bool Engine::has_expert_cache() const { return impl_->cache != nullptr; }
ExpertCacheStats Engine::cache_stats() const {
    if (!impl_->cache) throw std::runtime_error("cache_stats: the engine runs without the expert cache");
    return impl_->cache->stats();
}
void Engine::cache_reset_stats() { if (impl_->cache) impl_->cache->reset_stats(); }
void Engine::cache_sync() { if (impl_->cache) impl_->cache->sync(); }

bool Engine::mtp_enabled() const { return impl_->mtp.on; }
int Engine::n_vocab() const { return impl_->cfg.n_vocab; }
int Engine::mtp_head_rows() const { return impl_->mtp.rows; }
void Engine::mtp_request_rows(const std::int32_t* prompt, int n) { impl_->mtp_request_rows(prompt, n); }
std::vector<std::int32_t> Engine::mtp_row_tokens() const { return impl_->mtp.idmap_h; }
int Engine::cache_verify() { return impl_->cache ? impl_->cache->verify() : 0; }
long Engine::mtp_rows_audit() {
    Impl& I = *impl_;
    auto& M = I.mtp;
    if (!M.on) throw std::runtime_error("mtp_rows_audit: no draft head");
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    const std::size_t R = static_cast<std::size_t>(M.rows), hb = static_cast<std::size_t>(M.head_row), eb = I.embd_row_bytes;
    std::vector<std::uint8_t> head(R * hb), emb(R * eb);
    std::vector<std::int32_t> ids(R);
    M.head_rows.download(head.data(), head.size());
    M.emb.download(emb.data(), emb.size());
    M.idmap.download(ids.data(), R * 4);
    const gguf::TensorInfo* ot = I.find("output.weight");
    long bad = 0;
    if (M.sketch.size()) {
        std::vector<std::uint8_t> sketch(M.sketch.size());
        M.sketch.download(sketch.data(), sketch.size());
        bad += std::memcmp(sketch.data(), sketch_matrix(head.data(), hb, R, quant::dequant_fn(ot->type_id)).get(), sketch.size()) != 0;
    }
    std::vector<std::int32_t> inv(I.cfg.n_vocab, -1);
    for (std::size_t i = 0; i < R; ++i) {
        const std::int32_t t = M.idmap_h[i];
        if (inv[static_cast<std::size_t>(t)] >= 0) ++bad;   // a token with two rows
        inv[static_cast<std::size_t>(t)] = static_cast<std::int32_t>(i);
        bad += ids[i] != t || std::memcmp(head.data() + i * hb, ot->data + static_cast<std::size_t>(t) * hb, hb) || std::memcmp(emb.data() + i * eb, I.embedding_row(t), eb);
    }
    if (I.smp) bad += I.smp->audit_rows(inv.data());
    return bad;
}
int Engine::mtp_past() const { return impl_->mtp.n; }
void Engine::mtp_keep_hidden(int i) {
    Impl& I = *impl_;
    if (!I.mtp.on) throw std::runtime_error("mtp_keep_hidden: the engine was opened without EngineOptions::mtp");
    if (!I.win_head_valid || i < 0 || i >= I.win_n) throw std::runtime_error("mtp_keep_hidden: window position " + std::to_string(i) + " has no hidden state");
    MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.win_hidden(i), HD * 4, hipMemcpyDeviceToDevice, I.stream));
}
void Engine::mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts) { impl_->mtp_draft(pos0, ctoks, hsel, ncatch, nd, drafts); }

// ---- sampling (M5.3) -----------------------------------------------------------------------------------------------------------------------------
GpuSampler& Engine::Impl::sampler() {
    if (smp) return *smp;
    if (opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: the GPU sampler needs the window exec mode");
    GpuSampler::Config c;
    c.n_vocab = static_cast<int>(cfg.n_vocab);
    c.max_ctx = opt.max_ctx;
    c.wgs = std::min(wgs, maavo_smp::kMaxWg);
    c.stream = stream;
    if (mtp.on) {
        c.d_tok = mtp.d_tok;
        c.d_row = mtp.d_row;
        c.draft_rows = mtp.rows;
        c.idmap = mtp.idmap_h.data();
        c.idmap_dev = mtp.idmap.as<std::int32_t>();
    }
    smp = std::make_unique<GpuSampler>(c);
    return *smp;
}

// Every draft is a launch of its own, with the general sampler behind it. The next one starts from the row that was drawn and from the hidden state that the launch before has left.
int Engine::Impl::mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                    std::uint64_t seed, std::uint64_t index0, std::int32_t* drafts, const sampling::DraftGate* gate, int* n_steps) {
    using namespace maavo_pk;
    Mtp& M = mtp;
    if (nd < 1 || nd > 3) throw std::runtime_error("mtp_draft_sampled: " + std::to_string(nd) + " drafts (1..3 supported)");
    const auto t0 = std::chrono::steady_clock::now();
    PTokenM first = chain_args("mtp_draft_sampled", pos0, ctoks, hsel, ncatch, nd);
    first.nd = 1;
    first.skip_out = 1;   // the sampler writes d_tok and d_row
    first.logits = M.logits;
    first.top = screened(M.chain.g.sketch, best_needed(sp));
    GpuSampler& S = sampler();
    M.draft_epoch = M.rows_epoch;
    if (cache) cache->check();
    ExpertCache::PassGuard pg(cache.get());
    int rows = 0;
    const auto run = [&](PTokenM& tk) {
        launch(draft_kernel(), M.chain, tk);
        if (!cache) return;   // the launches overwrite each other's log: every one goes to a place of its own on the host
        const int cut = unlogged_steps(tk), steps = tk.ncatch - cut;
        MAAVO_HIP(hipMemcpyAsync(M.chain.reply->routes + std::size_t(rows) * 8, tk.route_log + std::size_t(cut) * 8, std::size_t(steps) * 8 * 4, hipMemcpyDeviceToHost, stream));
        rows += steps;
    };
    run(first);
    S.draft_step(0, M.logits, sp, hist, n_hist, seed, index0);
    std::vector<std::int32_t> h;
    if (nd > 1) prepare_penalty_history(h, sp, hist, n_hist, nd - 1);
    PTokenM next = first;
    next.ncatch = 1;
    next.hsrc[0] = M.chain.g.Hb + std::size_t(kWMax) * HD;
    double qmax[3] = {};   // largest probability of every draft distribution, for the gate
    for (int j = 1; j < nd; ++j) {
        const bool pen = sp.has_penalties();   // the history of draft j contains draft j - 1: one host round trip per step
        if (pen) MAAVO_HIP(hipMemcpyAsync(M.chain.reply->tokens + (j - 1), M.d_tok + (j - 1), sizeof(*M.d_tok), hipMemcpyDeviceToHost, stream));
        if (gate) S.read_draft_weight(j - 1);
        if (pen || gate) MAAVO_HIP(hipStreamSynchronize(stream));
        if (gate) {
            qmax[j - 1] = S.draft_max_prob(j - 1);
            if (!gate->more(j, qmax)) { nd = j; break; }   // the chain ends with j drafts computed
        }
        if (pen) h.push_back(M.chain.reply->tokens[j - 1]);
        next.pos0 = pos0 + ncatch + j - 1;
        next.chain_row = M.d_row + (j - 1);
        run(next);
        S.draft_step(j, M.logits, sp, h.data(), static_cast<int>(h.size()), seed, index0 + static_cast<std::uint64_t>(j));
    }
    const bool open = gate && nd > 1 && qmax[nd - 1] == 0;   // whether the last draft is verified depends on its own weight too
    if (open) S.read_draft_weight(nd - 1);
    M.chain.read(stream, nd, 0);   // the routes are there already
    MAAVO_HIP(hipStreamSynchronize(stream));
    if (open) qmax[nd - 1] = S.draft_max_prob(nd - 1);
    end_chain(M.chain.reply->routes, rows, pg, "mtp_draft_sampled");
    for (int i = 0; i < nd; ++i) {
        drafts[i] = M.chain.reply->tokens[i];
        if (drafts[i] < 0 || static_cast<std::uint32_t>(drafts[i]) >= cfg.n_vocab) throw std::runtime_error("mtp_draft_sampled: sampler returned token id " + std::to_string(drafts[i]));
    }
    M.n = pos0 + ncatch;
    st.mtp_barriers_last = 0;   // of several launches: not collected
    st.mtp_steps_last = ncatch + nd - 1;
    st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (n_steps) *n_steps = nd;
    return gate ? gate->keep(nd, qmax) : nd;
}

// ---- the output head -----------------------------------------------------------------------------------------------------------------------------
// Why the decode kernels cannot look for the best logits of a head in a sketch of its matrix (decode_head.h); null: they can
const char* Engine::Impl::sketch_blocker(std::size_t rows) const {
    using namespace maavo_pk;
    if (opt.exec != ExecMode::Window) return "it is a part of the window kernel";
    if (rows % kSketchRows) return "the number of its rows is not a multiple of 8";
    if (rows / kSketchRows < 8 * static_cast<std::size_t>(wgs)) return "it has fewer than 64 rows per workgroup";
    return nullptr;
}
// For a caller who needs `keep` of the best logits of a head: how many of them the kernel looks for in the sketch. 0: it computes all logits
int Engine::Impl::screened(const std::uint8_t* sketch, int keep) const {
    return sketch && !full_head && keep != kAllLogits && keep <= maavo_pk::kScreenTop ? std::max(keep, 1) : 0;
}
void Engine::Impl::head_args(maavo_pk::PTokenW& tk, bool argmax, int keep) const {
    const int top = screened(trunk.g.sketch, keep);
    tk.want_head = argmax || keep != kNoLogits;
    tk.want_logits = tk.want_head && (top || keep != kNoLogits);
    tk.top = tk.want_head ? top : 0;
}
void Engine::Impl::check_logits(const char* who, int row, const sampling::Params& sp) const {
    if (win_logits == kNoLogits || row < 0 || row >= win_n)
        throw std::runtime_error(std::string(who) + ": window position " + std::to_string(row) + " has no stored logits (eval_window_keep or eval_ms_keep first)");
    const int need = best_needed(sp);
    if (win_logits != kAllLogits && (need == kAllLogits || need > win_logits))
        throw std::runtime_error(std::string(who) + ": the last pass has kept the " + std::to_string(win_logits) + " best logits of a row, these sampling parameters need " +
                                 (need == kAllLogits ? "all" : std::to_string(need)));
}
void Engine::eval_window_keep(const std::int32_t* tokens, int n, int start_pos, const sampling::Params& sp, std::int32_t* argmax) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("eval_window_keep needs the window exec mode");
    I.eval_window(tokens, n, start_pos, argmax, nullptr, best_needed(sp));
}
int Engine::debug_window_logits(int row, float* z) {
    Impl& I = *impl_;
    if (I.win_logits == Impl::kNoLogits || row < 0 || row >= I.win_n) throw std::runtime_error("debug_window_logits: window position " + std::to_string(row) + " has no stored logits");
    MAAVO_HIP(hipMemcpyAsync(z, I.trunk.g.logits + std::size_t(row) * I.cfg.n_vocab, std::size_t(I.cfg.n_vocab) * 4, hipMemcpyDeviceToHost, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    return I.win_logits;
}
void Engine::debug_full_head(bool on) { impl_->full_head = on; }
void Engine::debug_routes(int row, int* experts) const {
    const Impl& I = *impl_;
    if (!I.trunk.g.route_log || row < 0 || row >= I.win_n) throw std::runtime_error("debug_routes: window position " + std::to_string(row) + " has no list of experts");
    for (int il = 0; il < static_cast<int>(I.cfg.n_layer); ++il) std::copy_n(I.trunk.reply->routes + (std::size_t(row) * maavo_pk::kLogLayers + il) * 8, 8, experts + std::size_t(il) * 8);
}
void Engine::debug_set_routes(RouteHook choose) {
    if (impl_->opt.exec != ExecMode::Ops) throw std::runtime_error("debug_set_routes needs the ops exec mode");
    impl_->chooser = std::move(choose);
}

std::int32_t Engine::sample_row(int row, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    I.check_logits("sample_row", row, sp);
    return I.sampler().sample_row(I.trunk.g.logits + std::size_t(row) * I.cfg.n_vocab, sp, hist, n_hist, seed, index);
}
void Engine::sample_rows(const int* rows, int n, const sampling::Params* const* sp, const std::int32_t* const* hist, const int* n_hist, const std::uint64_t* seed,
                         const std::uint64_t* index, std::int32_t* out) {
    Impl& I = *impl_;
    if (n < 1 || n > 4) throw std::runtime_error("sample_rows: 1..4 rows");
    GpuSampler::Row r[4];
    for (int i = 0; i < n; ++i) {
        I.check_logits("sample_rows", rows[i], *sp[i]);
        for (int j = 0; j < i; ++j)
            if (rows[j] == rows[i]) throw std::runtime_error("sample_rows: a row may appear once (the penalties are applied to it in place)");
        r[i].z = I.trunk.g.logits + std::size_t(rows[i]) * I.cfg.n_vocab;
        r[i].p = sp[i];
        r[i].hist = hist[i];
        r[i].n_hist = n_hist[i];
        r[i].seed = seed[i];
        r[i].index = index[i];
    }
    I.sampler().sample_rows(r, n, out);
}
void Engine::mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                               std::uint64_t index0, std::int32_t* drafts) {
    impl_->mtp_draft_sampled(pos0, ctoks, hsel, ncatch, nd, sp, hist, n_hist, seed, index0, drafts);
}
int Engine::mtp_draft_gated(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                            std::uint64_t index0, const sampling::DraftGate& gate, std::int32_t* drafts, int* steps) {
    return impl_->mtp_draft_sampled(pos0, ctoks, hsel, ncatch, nd, sp, hist, n_hist, seed, index0, drafts, &gate, steps);
}
Engine::VerifyResult Engine::spec_verify(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    Impl& I = *impl_;
    if (I.win_n != k + 1) throw std::runtime_error("spec_verify: the last window pass must be an eval_window_keep of " + std::to_string(k + 1) + " positions");
    I.check_logits("spec_verify", k, sp);
    if (k > 0 && I.mtp.draft_epoch != I.mtp.rows_epoch) throw std::runtime_error("spec_verify: the rows of the draft head changed after the drafts were drawn (mtp_request_rows)");
    if (I.win_was_ms) throw std::runtime_error("spec_verify: the last window pass was a multi-session pass (eval_ms); verification of its rows is not implemented");
    const GpuSampler::Verify v = I.sampler().verify(k, I.trunk.g.logits, sp, hist, n_hist, drafts, seed, index0);
    return {v.accepted, v.token, v.residual_empty};
}
unsigned Engine::round_opts() const { return impl_->round_opts; }

// ---- fused sampled round (task V2, kRoundChain) ----------------------------------------------------------------------------------------
void Engine::Impl::setup_round() {
    using namespace maavo_rnd;
    if (rnd.fver) return;
    rnd.buf.alloc(8 * sizeof(CandList) + sizeof(Bar));
    rnd.buf.zero();
    rnd.cd = rnd.buf.as<CandList>();
    rnd.cv = rnd.cd + 4;
    rnd.bar = reinterpret_cast<Bar*>(rnd.cd + 8);
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&rnd.mail), sizeof(RoundMail), hipHostMallocCoherent));
    std::memset(static_cast<void*>(rnd.mail), 0, sizeof(RoundMail));
    rnd.fver = ops_mod->function("round_verify");
}
// Waits until (*tag >> shift) is the current sequence number. The kernels publish it with a system-scope release after everything the host reads. sleep_ms: the first part of a long wait
// sleeps instead of spinning; returns false when the result was already there after the sleep (it was too long). A kernel that never publishes (its grid barrier timed out) is detected through the stream: once it is idle the tag must be there.
bool Engine::Impl::round_wait(const unsigned long long* tag, int shift, const char* what, double sleep_ms) {
    const auto no_result = [&] { return std::runtime_error(std::string(what) + " kernel of a fused round ended without a result: a grid barrier timed out"); };
    if (rnd.fail(shift ? 2 : 3)) {   // test: as if the draft's (2) or the window's (3) tag had never come
        MAAVO_HIP(hipStreamSynchronize(stream));
        throw no_result();
    }
    auto done = [&] { return (std::atomic_ref<const unsigned long long>(*tag).load(std::memory_order_acquire) >> shift) == rnd.seq; };
    if (sleep_ms > 0.2 && !done()) {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
        if (done()) return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1; !done(); ++i) {
        _mm_pause();
        if ((i & 0xffff) || std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200)) continue;
        const hipError_t q = hipStreamQuery(stream);
        if (q == hipErrorNotReady) continue;
        MAAVO_HIP(q);
        if (done()) break;
        throw no_result();   // the callers run round_abandon
    }
    return true;
}
// An error on the host's side of a fused round, or a kernel that gave up at a barrier: waits for the kernels, clears their control blocks and closes the cache's pass without routing records,
// as the ordinary path does before it throws. The next request can then run after reset(). When the stream itself fails the pass stays open, and its guard poisons the cache as for any HIP error.
void Engine::Impl::round_abandon(ExpertCache::PassGuard& pg, const DecodeProgram& p) noexcept {
    if (hipStreamSynchronize(stream) != hipSuccess || hipMemset(p.g.ctl, 0, sizeof(maavo_pk::Ctl)) != hipSuccess || hipMemset(rnd.buf.data(), 0, rnd.buf.size()) != hipSuccess) return;
    if (&p == &trunk) missed_before = 0;
    try { pg.end(); } catch (...) {}   // it throws only when the cache has already failed, and every later use reports that
}
// Host inputs of one window position of a fused round: the token behind the last position that was gathered, `at`
void Engine::Impl::round_gather(int slot, std::int32_t tok, Position& at) {
    if (rnd.fail(1)) {
        MAAVO_HIP(hipStreamSynchronize(stream));
        throw std::runtime_error("injected failure in a fused round's gather");
    }
    at = {tok, at.tok, at.p1};
    gather(&at, slot, 1);
}
// Everything of the verify kernel's arguments that does not depend on where the drafts come from.
maavo_rnd::RoundVerify Engine::Impl::round_verify_args(int k, std::uint64_t seed, std::uint64_t index0) {
    maavo_rnd::RoundVerify a{};
    a.k = k;
    a.n_vocab = static_cast<int>(cfg.n_vocab);
    a.z = trunk.g.logits;
    a.cand_v = trunk.g.cand_v;
    a.parts = trunk.g.n_wg;
    a.cand = rnd.cv;
    a.seed = seed;
    a.index0 = index0;
    a.ctl = trunk.g.ctl;
    a.out_token = trunk.g.out_token;
    a.route_log = trunk.g.route_log;
    a.route_ints = cache ? (k + 1) * maavo_pk::kLogLayers * 8 : 0;
    a.seq = rnd.seq;
    a.bar = rnd.bar;
    a.mail = rnd.mail;
    return a;
}
// The window pass of a fused round with the verify kernel behind it. The host rows are in the staging buffers (round_gather).
void Engine::Impl::round_window(maavo_rnd::RoundVerify a, const std::int32_t* win, int start_pos, std::int32_t* argmax) {
    const std::function<void()> verify = [&] {
        void* va[1] = {&a};
        MAAVO_HIP(hipModuleLaunchCooperativeKernel(rnd.fver, static_cast<unsigned>(wgs), 1, 1, 256, 1, 1, 0, stream, va));
    };
    struct Reset { Impl& I; ~Reset() { I.rnd.verify = nullptr; } } r{*this};
    rnd.verify = &verify;
    eval_window(win, a.k + 1, start_pos, argmax, nullptr, a.prm.top_k);   // round_blocker: the request has top_k and no penalties
}
bool Engine::round_ready(const sampling::Params& sp) const {
    return (impl_->round_opts & kRoundChain) && !round_blocker(sp);
}
const char* Engine::round_blocker(const sampling::Params& sp) const {
    const Impl& I = *impl_;
    if (!(I.round_opts & kRoundChain)) return nullptr;
    if (I.opt.exec != ExecMode::Window || !I.mtp.on) return "it needs the window kernel and the MTP block";
    if (I.opt.cache_audit || I.opt.prof) return "cache audit or kernel profiling is on";
    if (!I.images.empty()) return "the sequence has images";
    if (sp.greedy()) return "the request is greedy";
    if (sp.has_penalties()) return "the request has penalties";
    if (sp.top_k < 1 || sp.top_k > std::min(I.trunk.g.n_wg, maavo_rnd::kMaxSmallK)) return "top_k is off or larger than 48 or the number of workgroups that compute";
    return nullptr;
}
void Engine::note_round_ordinary(const char* why) {
    Impl& I = *impl_;
    ++I.st.round_ordinary;
    if (std::find(I.rnd.said.begin(), I.rnd.said.end(), why) != I.rnd.said.end()) return;
    I.rnd.said.push_back(why);
    std::fprintf(stderr, "engine: fused sampled round unavailable: %s; such rounds use the ordinary path (logged once)\n", why);
}
Engine::RoundResult Engine::sampled_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                          std::uint64_t seed, std::uint64_t index0, std::int32_t pend, int start_pos, std::int32_t* drafts, std::int32_t* argmax, const sampling::DraftGate* gate) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    Impl::Mtp& M = I.mtp;
    if (!round_ready(sp)) throw std::logic_error("sampled_round: not available for this engine or these sampling parameters");
    if (k < 1 || k > 3) throw std::runtime_error("sampled_round: 1..3 drafts");
    if (start_pos != I.n_past || cpos0 + ncatch != start_pos + 1) throw std::runtime_error("sampled_round: the draft does not end at the window's first position");
    const auto t0 = std::chrono::steady_clock::now();
    PTokenM tk = I.chain_args("sampled_round", cpos0, ctoks, hsel, ncatch, k);
    GpuSampler& S = I.sampler();
    I.setup_round();
    M.draft_epoch = M.rows_epoch;   // the fallbacks verify with spec_verify, which refuses drafts drawn with other head rows
    RoundResult out;
    maavo_rnd::RoundMail& mail = *I.rnd.mail;
    const GpuSampler::DraftBuffers db = S.draft_buffers();
    ++I.rnd.seq;
    tk.logits = db.qbuf;
    tk.top = I.screened(M.chain.g.sketch, best_needed(sp));
    tk.route_log = mail.mtp_routes;
    GpuSampler::fill_params(sp, tk.ds.prm);
    tk.ds.seed = seed;
    tk.ds.index0 = index0;
    tk.ds.qst = db.qst;
    tk.ds.cand = I.rnd.cd;
    tk.ds.mail = &mail;
    tk.ds.seq = I.rnd.seq;
    tk.ds.gate = gate ? 1 : 0;
    if (gate) { tk.ds.first = gate->first; tk.ds.second = gate->second; }
    ++I.st.round_fused;
    int steps = k, keep = k;   // drafts computed, drafts verified
    double qmax[3] = {};
    if (I.cache) I.cache->check();
    bool over = false;
    {
        ExpertCache::PassGuard pg(I.cache.get());
        I.launch(I.draft_kernel(), M.chain, tk);
        try {
        // the window's host rows: the pending token now, every draft as soon as it is published
        Impl::Position at = Impl::before(I.history, start_pos);
        if (I.cache) I.cache->poll();   // the routes of the last window pass, while the draft runs
        I.round_gather(0, pend, at);
        for (int j = 0; j < k; ++j) {
            I.round_wait(&mail.draft[j].tag, 32, "MTP", 0);
            drafts[j] = static_cast<std::int32_t>(mail.draft[j].tag & 0xffffffffu);
            if (drafts[j] < 0 || static_cast<std::uint32_t>(drafts[j]) >= I.cfg.n_vocab) throw std::runtime_error("sampled_round: the draft kernel returned token id " + std::to_string(drafts[j]));
            over = over || mail.draft[j].overflow || ((I.round_opts & kRoundDbgOverflow) && I.rnd.seq % 5 == 0);
            const bool last = mail.draft[j].last != 0;
            if (gate) {
                const unsigned long long w = mail.draft[j].Wq;
                qmax[j] = w <= 1 ? 1.0 : static_cast<double>(sampling::weight_of(1.f)) / static_cast<double>(w);
                if (j < k - 1 && last == gate->more(j + 1, qmax)) throw std::logic_error("sampled_round: the kernel's gate decision differs from DraftGate");
                keep = last ? gate->keep(j + 1, qmax) : j + 1;
            }
            if (last != (j == k - 1) && !(gate && last)) throw std::logic_error("sampled_round: the draft kernel did not end the chain where it should");
            if (last) {
                steps = j + 1;
                out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (I.cache) {   // the last draft is published after the kernel's last expert read, so the pass is over for the cache
                    const int ncut = unlogged_steps(tk);
                    pg.end({mail.mtp_routes + ncut * 8, ncatch + steps - 1 - ncut, static_cast<int>(I.cfg.n_layer), 1, 1});
                    if (mail.mtp_bad_ptr) {
                        MAAVO_HIP(hipStreamSynchronize(I.stream));
                        MAAVO_HIP(hipMemcpy(&M.chain.reply->ctl, M.chain.g.ctl, sizeof(Ctl), hipMemcpyDeviceToHost));
                        I.check_bad_ptr(M.chain.reply->ctl);
                    }
                }
            }
            if (!over && j < keep) I.round_gather(j + 1, drafts[j], at);
            if (last) break;
        }
        } catch (const gpu::HipError&) {
            throw;
        } catch (...) {
            I.round_abandon(pg, M.chain);
            throw;
        }
    }
    I.kvg_poll("sampled_round");
    M.n = cpos0 + ncatch;
    I.st.mtp_barriers_last = 0;
    I.st.mtp_steps_last = ncatch + steps - 1;
    I.st.mtp_ms_last = out.draft_ms;
    if (over) {   // the ordinary path repeats the draft (same positions, same draws)
        out.fallback = true;
        ++I.st.round_fallbacks;
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        keep = I.mtp_draft_sampled(cpos0, ctoks, hsel, ncatch, k, sp, hist, n_hist, seed, index0, drafts, gate, &steps);
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    k = keep;   // from here on: the drafts to verify
    out.k = keep;
    out.steps = steps;
    std::int32_t win[4] = {pend, drafts[0], k > 1 ? drafts[1] : 0, k > 2 ? drafts[2] : 0};
    if (over) {
        eval_window_keep(win, k + 1, start_pos, sp, argmax);
        out.v = spec_verify(k, sp, hist, n_hist, drafts, seed, index0);
        return out;
    }
    maavo_rnd::RoundVerify a = I.round_verify_args(k, seed, index0);
    a.prm = tk.ds.prm;
    a.dtok = M.d_tok;
    a.drow = M.d_row;
    a.qst = db.qst;
    a.inv_map = db.inv;
    I.round_window(a, win, start_pos, argmax);
    if (mail.overflow || ((I.round_opts & kRoundDbgOverflow) && I.rnd.seq % 5 == 1)) {   // the window's logits are untouched: the general sampler repeats the verification
        out.fallback = true;
        ++I.st.round_fallbacks;
        out.v = spec_verify(k, sp, hist, n_hist, drafts, seed, index0);
    } else {
        out.v = {mail.accepted, mail.token, mail.residual_empty != 0};
        if (out.v.residual_empty) S.count_residual_empty();
    }
    return out;
}
Engine::RoundResult Engine::copy_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                       std::uint64_t seed, std::uint64_t index0, std::int32_t pend, int start_pos, const std::int32_t* drafts, std::int32_t* argmax) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    Impl::Mtp& M = I.mtp;
    if (!round_ready(sp)) throw std::logic_error("copy_round: not available for this engine or these sampling parameters");
    if (k < 1 || k > 3) throw std::runtime_error("copy_round: 1..3 drafts");
    if (start_pos != I.n_past || cpos0 + ncatch != start_pos + 1) throw std::runtime_error("copy_round: the catch-up does not end at the window's first position");
    std::int32_t win[4] = {pend};
    for (int j = 0; j < k; ++j) win[1 + j] = drafts[j];
    for (int i = 0; i <= k; ++i)
        if (win[i] < 0 || static_cast<std::uint32_t>(win[i]) >= I.cfg.n_vocab) throw std::runtime_error("copy_round: token id outside the vocabulary");
    I.kv_ensure(start_pos + k + 1);
    const auto t0 = std::chrono::steady_clock::now();
    // The MTP block takes the new tokens into its cache. Every step stops once its K, V and indexer rows are stored: no expert is read, so this is no pass of the expert cache.
    // A grid barrier that times out here leaves the abort flag set, and the next draft fails on it.
    PTokenM tk = I.chain_args("copy_round", cpos0, ctoks, hsel, ncatch, 0);
    tk.cut_catch = 1;
    I.sampler();
    I.setup_round();
    RoundResult out;
    out.k = k;
    ++I.rnd.seq;
    ++I.st.round_fused;
    I.launch(I.draft_kernel(), M.chain, tk);
    M.n = cpos0 + ncatch;
    I.st.mtp_barriers_last = 0;
    I.st.mtp_steps_last = ncatch;
    try {
        Impl::Position at = Impl::before(I.history, start_pos);
        for (int i = 0; i <= k; ++i) I.round_gather(i, win[i], at);
    } catch (...) {
        (void)hipStreamSynchronize(I.stream);   // the kernel reads the staged embedding rows
        throw;
    }
    if (I.cache) I.cache->poll();   // the routes of the last window pass, while the MTP block runs
    MAAVO_HIP(hipStreamSynchronize(I.stream));   // nothing below needs the result, but a window queued behind the running kernel made the round 0.4 ms slower (docs/reports/drafting_2026-12.md)
    out.draft_ms = I.st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    maavo_rnd::RoundVerify a = I.round_verify_args(k, seed, index0);
    GpuSampler::fill_params(sp, a.prm);
    a.point = 1;
    for (int j = 0; j < k; ++j) a.pt[j] = drafts[j];
    I.round_window(a, win, start_pos, argmax);
    const maavo_rnd::RoundMail& mail = *I.rnd.mail;
    if (mail.overflow || ((I.round_opts & kRoundDbgOverflow) && I.rnd.seq % 5 == 1)) {
        out.fallback = true;
        ++I.st.round_fallbacks;
        out.v = verify_copied(k, sp, hist, n_hist, drafts, seed, index0);
    } else
        out.v = {mail.accepted, mail.token, false};
    return out;
}
Engine::VerifyResult Engine::verify_copied(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    if (k < 1 || k > 3 || impl_->win_n != k + 1) throw std::runtime_error("verify_copied: the last window pass must be an eval_window_keep of the pending token and 1..3 drafts");
    std::vector<std::int32_t> h;   // the penalties' view; row j sees the drafts before it
    prepare_penalty_history(h, sp, hist, n_hist, k);
    VerifyResult v;
    for (int j = 0;; ++j) {
        v.token = sample_row(j, sp, h.data(), static_cast<int>(h.size()), seed, index0 + static_cast<std::uint64_t>(j));
        if (j == k || v.token != drafts[j]) return v;
        ++v.accepted;
        if (sp.has_penalties()) h.push_back(drafts[j]);
    }
}
unsigned long long Engine::sampler_residual_empty() const { return impl_->smp ? impl_->smp->residual_empty_total() : 0; }

void Engine::Impl::gather(const Position* t, int slot, int n) {
    const auto t0 = std::chrono::steady_clock::now();
    const platform::FaultCounts f0 = platform::thread_faults();
    std::int64_t rows[maavo_pk::kWMax][16];
    for (int i = 0; i < n; ++i) {
        cpu::ref::ple_rows(cfg, t[i].tok, t[i].p1, t[i].p2, rows[i]);
        for (std::int64_t r : rows[i])
            if (r < 0 || static_cast<std::uint64_t>(r) >= engram->ne[1]) throw std::runtime_error("engram row out of range");
    }
    if (opt.engram_prefetch) engram_prefetch_rows(rows[0], n * 16);   // starts all reads together: the copies wait for one read time, not one per row, and the embeddings overlap it
    for (int i = 0; i < n; ++i) embd_deq(embedding_row(t[i].tok), h_emb + std::size_t(slot + i) * E, E);
    for (int i = 0; i < n * 16; ++i) engram_row(rows[0][i], h_engw + (std::size_t(slot) * 16 + i) * engram_row_bytes);
    const platform::FaultCounts f1 = platform::thread_faults();
    if (f0.ok && f1.ok) { st.win_gather_major += f1.major - f0.major; st.win_gather_minor += f1.minor - f0.minor; }
    st.win_gather_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_rows += static_cast<std::uint64_t>(n) * 16;
}

// Launches the copy of the host's inputs of a window pass: the embedding and engram rows of h_emb and h_engw, the table changes of the expert cache and, with miss lanes, its state (h_sched)
void Engine::Impl::window_inputs(int n, const ExpertCache::Updates& table) {
    const maavo_pk::PGlobalW& g = trunk.g;
    maavo_rnd::WindowIn in{};
    in.h_emb = h_emb;
    in.h_eng = reinterpret_cast<const unsigned*>(h_engw);
    in.Hb = g.Hb;   // buffer 0, token-major
    in.eng = reinterpret_cast<unsigned*>(const_cast<std::uint8_t*>(g.eng_dev));
    in.ntok = n;
    in.eng_words = static_cast<int>((std::size_t(n) * 16 * engram_row_bytes + 3) / 4);
    in.h_sched = reinterpret_cast<const unsigned*>(h_sched);
    in.sched = reinterpret_cast<unsigned*>(const_cast<maavo_pk::PSched*>(g.sched));
    in.sched_words = pass_sched() ? static_cast<int>(sizeof(maavo_pk::PSched) / 4) : 0;
    in.table = table.list;
    in.ntable = table.n;
    void* args[] = {&in};
    MAAVO_HIP(hipModuleLaunchKernel(f_window_in, 16, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
}

// The pass has ended and its reply is on the host: the routes go to the cache, and errors of the kernel are thrown
void Engine::Impl::end_window(int n, ExpertCache::PassGuard& pg, const char* who) {
    const DecodeReply& r = *trunk.reply;
    if (r.ctl.abort) {
        pg.end();   // nothing it landed counts
        trunk.clear_control();
        missed_before = 0;
        throw std::runtime_error(std::string(who) + ": a grid barrier of the window kernel timed out");
    }
    if (cache) {
        pg.end({r.routes, n, 0, static_cast<int>(cfg.n_layer), maavo_pk::kLogLayers, pass_sched() ? static_cast<int>(r.ctl.missed - missed_before) : -1});
        missed_before = r.ctl.missed;
        if (opt.cache_audit) cache->audit();
        check_bad_ptr(r.ctl);
    }
    kvg_poll(who);
    st.launches_last_eval = 1;
    st.barriers_last_eval = r.ctl.barriers;
    st.moe_union_sum = r.ctl.usum;
    st.moe_union_cnt = r.ctl.ucnt;
    st.stream_pages = r.ctl.streamed;
    if (opt.prof) {
        st.phase_us_last_eval = trunk.phase_times(wall_khz);
        st.wg_timeline_us = trunk.workgroup_times(wall_khz);
    }
}

void Engine::Impl::eval_window(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax, float* host_logits, int keep) {
    using namespace maavo_pk;
    if (n < 1 || n > kWMax) throw std::runtime_error("eval_window: window of " + std::to_string(n) + " tokens (1.." + std::to_string(kWMax) + " supported)");
    if (start_pos != n_past)
        throw std::runtime_error("eval_window: position " + std::to_string(start_pos) + " does not continue the sequence (expected " + std::to_string(n_past) + ")");
    try { kv_ensure(start_pos + n); } catch (const std::runtime_error& e) { throw std::runtime_error("eval_window: " + std::string(e.what())); }
    kv_check(start_pos, n, "eval_window");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= cfg.n_vocab) throw std::runtime_error("eval_window: token id outside the vocabulary");
    PTokenW tk{};
    tk.pos0 = start_pos;
    head_args(tk, argmax != nullptr, host_logits ? kAllLogits : keep);
    tk.prof = opt.prof;
    tk.sched = pass_sched() != nullptr;
    tk.img = image_pos(start_pos, "eval_window");
    tk.fold = rec.pass(start_pos, n);
    const auto t0 = std::chrono::steady_clock::now();
    if (!rnd.verify) {   // a fused round has gathered them already
        Position t[kWMax], at = before(history, start_pos);
        for (int i = 0; i < n; ++i) t[i] = at = {tokens[i], at.tok, at.p1};
        gather(t, 0, n);
    }
    ++st.win_calls;
    if (cache) cache->check();
    ExpertCache::Updates table;
    ExpertCache::PassGuard pg(cache.get(), table, pass_sched());
    window_inputs(n, table);
    if (rnd.fail(4)) MAAVO_HIP(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(&trunk.g.ctl->abort), 1, 1, stream));   // test: every workgroup gives up at its first barrier
    rec.begin(tk.fold);
    launch(window_kernel(n), trunk, tk);
    if (rnd.verify) (*rnd.verify)();
    if (host_logits) MAAVO_HIP(hipMemcpyAsync(host_logits, trunk.g.logits, std::size_t(n) * cfg.n_vocab * 4, hipMemcpyDeviceToHost, stream));
    win_logits = kNoLogits;
    DecodeReply& r = *trunk.reply;
    const int rows = cache ? n * kLogLayers : 0;
    if (!rnd.verify) trunk.read(stream, tk.want_head ? n : 0, rows);
    const auto tw0 = std::chrono::steady_clock::now();
    if (rnd.verify) {
        // Sleep through the first part of the wait. The estimate must not learn from its own sleep: a wait that overslept says nothing about the window's time, so it only halves the estimate.
        // It follows a faster window at once and a slower one slowly, and no sleep is longer than 8 ms, so one long round (the first after a prefill) cannot slow the rounds after it.
        double& est = rnd.wait_ms[n];
        bool in_time = true;
        try {
            in_time = round_wait(&rnd.mail->verify_tag, 0, "window", std::min(0.6 * est, 8.0));
        } catch (const gpu::HipError&) {
            throw;
        } catch (...) {
            round_abandon(pg, trunk);
            throw;
        }
        const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        est = !in_time ? 0.5 * est : est <= 0 || w < est ? w : est + 0.1 * (w - est);
        r.ctl = rnd.mail->ctl;
        std::copy_n(rnd.mail->tokens, n, r.tokens);
        std::copy_n(rnd.mail->routes, std::size_t(rows) * 8, r.routes);
    } else
        MAAVO_HIP(hipStreamSynchronize(stream));
    const auto tw1 = std::chrono::steady_clock::now();
    end_window(n, pg, "eval_window");
    st.win_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    st.win_post_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw1).count();
    if (argmax) std::copy_n(r.tokens, n, argmax);
    rec.end(tk.fold, start_pos);
    note_write(start_pos);
    history.resize(static_cast<std::size_t>(start_pos));
    history.insert(history.end(), tokens, tokens + n);
    n_past = start_pos + n;
    win_start = start_pos;
    win_n = n;
    win_head_valid = tk.want_head != 0;
    win_logits = tk.want_logits ? tk.top : kNoLogits;
    win_was_ms = false;
    st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_total_ms += st.ms_last_eval;
}

void Engine::eval_window(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax, float* logits) {
    if (impl_->opt.exec != ExecMode::Window) throw std::runtime_error("eval_window needs the window exec mode");
    impl_->eval_window(tokens, n, start_pos, argmax, logits);
}

int Engine::window_start() const { return std::max(impl_->win_start, impl_->rec.base()); }

void Engine::rollback(int to_pos) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("rollback needs the window exec mode");
    (void)I.rec.behind(I.n_past);   // throws when the state is lost
    if (to_pos < window_start() || to_pos > I.n_past)
        throw std::runtime_error("rollback: position " + std::to_string(to_pos) + " is outside the last window [" + std::to_string(window_start()) + ", " +
                                 std::to_string(I.n_past) + "]; older recurrent-state snapshots are gone");
    // The short states after position p live in ring slot p mod kRing, and the window just evaluated overwrote only the slots of its own positions, so every position in [win_start - 1, n_past - 1]
    // still has an intact snapshot. S stands in front of that window or earlier. KV entries >= to_pos are rewritten by the next evaluation (and are never read before: attention is bounded by the
    // position).
    I.note_write(to_pos);
    I.n_past = to_pos;
    I.history.resize(to_pos);
    trim_images(I.images, to_pos);
    I.win_n = to_pos - I.win_start;
    I.ckpt_drop_after(to_pos);
}

// ---- batched prefill (M6.1) ---------------------------------------------------------------------------------------------------------------------
void Engine::Impl::setup_prefill() {
    PrefillBinding pb;
    pb.cfg = &cfg;
    auto lin = [](const Lin& l) {
        PfLin r;
        r.kind = l.kind == Lin::Quant ? PfLin::Quant : l.kind == Lin::F32 ? PfLin::F32 : PfLin::BF16;
        r.wt = l.wt;
        r.w = l.w;
        r.rows = l.rows;
        r.cols = l.cols;
        return r;
    };
    auto hc = [&](const HcW& h) {
        PfHc r;
        r.norm = h.norm;
        r.down = lin(h.down);
        r.up = lin(h.up);
        return r;
    };
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
        const LayerW& L = layers[il];
        PfLayer p;
        p.hc_attn = hc(L.hc_attn);
        p.hc_ffn = hc(L.hc_ffn);
        p.gdn = L.gdn;
        p.has_ple = L.has_ple;
        p.qkvz = lin(L.qkvz); p.beta_alpha = lin(L.beta_alpha); p.ssm_out = lin(L.ssm_out);
        p.conv1d = L.conv1d; p.dt = L.dt; p.A = L.A; p.ssm_norm = L.ssm_norm;
        p.q = lin(L.q); p.k = lin(L.k); p.v = lin(L.v); p.o = lin(L.o); p.idx_q = lin(L.idx_q); p.idx_k = lin(L.idx_k);
        p.q_norm = L.q_norm; p.k_norm = L.k_norm; p.idx_q_norm = L.idx_q_norm; p.idx_k_norm = L.idx_k_norm;
        p.router = lin(L.router); p.sh_gate = lin(L.sh_gate); p.sh_up = lin(L.sh_up); p.sh_down = lin(L.sh_down);
        p.shexp_gate = L.shexp_gate;
        p.moe_kind = L.moe_kind;
        p.experts = L.experts;
        p.ple_key = lin(L.ple_key); p.ple_value = lin(L.ple_value);
        p.ple_nk = L.ple_nk; p.ple_nq = L.ple_nq; p.ple_nc = L.ple_nc; p.ple_conv = L.ple_conv;
        p.gdn_index = L.gdn_index;
        p.Kc = L.Kc; p.Vc = L.Vc; p.Ks = L.Ks; p.Vs = L.Vs; p.idxraw = L.idxraw; p.pooled = L.pooled;
        p.kpool = cfg.kpool(il);
        pb.layers.push_back(p);
    }
    pb.head_hc = hc(head_hc);
    pb.output = lin(output);
    pb.stream = stream;
    pb.theta_scale = theta_scale;
    pb.max_ctx = opt.max_ctx;
    pb.kv_i8 = opt.kv_int8;
    pb.state = &rec;
    pb.tok_embd = tok_embd->data;
    pb.embd_row_bytes = embd_row_bytes;
    pb.embd_deq = embd_deq;
    pb.engram = engram->data;
    pb.engram_rows = engram->ne[1];
    pb.engram_row_bytes = engram_row_bytes;
    pb.engram_type = engram->type_id;
    pb.engram_map = opt.engram_prefetch ? engram_map : nullptr;   // M9.3
    pb.engram_rd = engram_rd.handle ? &engram_rd : nullptr;
    pb.engram_foff = engram_foff;
    pb.engram_prefetch = opt.engram_prefetch;
    if (mtp.on) {
        const LayerW& L = layers[cfg.n_layer];
        PfLayer p;
        p.hc_attn = hc(L.hc_attn);
        p.k = lin(L.k); p.v = lin(L.v); p.idx_k = lin(L.idx_k);
        p.q_norm = L.q_norm; p.k_norm = L.k_norm; p.idx_q_norm = L.idx_q_norm; p.idx_k_norm = L.idx_k_norm;
        p.Kc = L.Kc; p.Vc = L.Vc; p.Ks = L.Ks; p.Vs = L.Vs; p.idxraw = L.idxraw; p.pooled = L.pooled;
        p.kpool = cfg.kpool(static_cast<int>(cfg.n_layer));
        if (p.kpool != 4) throw std::runtime_error("unsupported: batched prefill needs the MTP block's indexer pooling ratio 4");
        pb.mtp_layer = p;
        pb.mtp_eh = lin(mtp.eh_proj);
        pb.mtp_enorm = mtp.enorm;
        pb.mtp_hnorm = mtp.hnorm;
        pb.mtp_hprev = mtp.hprev;
    }
    pb.cache = cache.get();   // null here: the cache is created after this call; run() passes the live pointer through bind_cache()
    pb.cache_rng = mode == ExpertMode::Cache ? cache_rng.data() : nullptr;
    if (mode == ExpertMode::Cache && opt.prefill_stage_experts > 0) {
        pb.stage_cap = opt.prefill_stage_experts;
        pb.stage_min = opt.prefill_stage_min;
        for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
            pb.geom.push_back(cgeom[il].g);
            pb.host_store.push_back(static_cast<const std::uint8_t*>(cgeom[il].host_cpu));
            pb.host_dev.push_back(cgeom[il].host_dev);
        }
    }
    pb.defer_mem = mode == ExpertMode::Cache && opt.prefill_lend;
    const bool checkpoints = opt.prefix_cache_mib > 0 && opt.prefix_interval > 0;
    if (checkpoints) pb.image = image_buffer();
    const int pb_stage = pb.stage_cap;
    pf = std::make_unique<Prefiller>(std::move(pb), opt.prefill_chunk, opt.prefill_prof);
    if (checkpoints) pf->set_chunk_hook([this](int pos_end, bool in_image) { if (in_image || pf_ckpt_due(pos_end)) ckpt_take(pos_end, in_image); });   // pf_end: an odd end of the run is cut off one token early (M6.3)
    if (opt.verbose)
        std::fprintf(stderr, "engine: batched prefill, chunk %d tokens, scratch %.0f MiB%s\n", opt.prefill_chunk, pf->scratch_bytes() / 1048576.0,
                     pb_stage ? (", expert staging " + std::to_string(2 * pb_stage) + " x " + std::to_string(cgeom[0].g.stride >> 20) + " MiB").c_str() : "");
}

bool Engine::prefill_available() const { return impl_->pf != nullptr; }
void Engine::set_prefill_tap(std::function<void(int, int, int, const float*)> f) {
    if (!impl_->pf) throw std::runtime_error("set_prefill_tap: the engine was opened without a prefill scratch");
    impl_->pf->set_tap(std::move(f));
}
const Engine::PrefillInfo& Engine::prefill_info() const { return impl_->pf_info; }

void Engine::debug_set_round_opts(unsigned mask) {
    Impl& I = *impl_;
    if (!round_opts_ok(mask)) throw std::invalid_argument("debug_set_round_opts: unsupported mask " + std::to_string(mask) + " (" + kRoundMasks + ")");
    I.round_opts = mask;
    if ((mask & kRoundChain) && I.mtp.on) I.setup_round();
}
int Engine::miss_lanes() const { return impl_->h_sched ? impl_->h_sched->lanes : 0; }
void Engine::debug_set_miss_lanes(int lanes) {
    Impl& I = *impl_;
    if (!I.h_sched) throw std::runtime_error("debug_set_miss_lanes: the engine has no expert cache");
    const int most = I.trunk.g.n_wg < maavo_pk::kLaneMinWg ? 0 : I.trunk.g.n_wg / 4;
    if (lanes < 0 || lanes > most) throw std::invalid_argument("debug_set_miss_lanes: expected 0 to " + std::to_string(most));
    I.h_sched->lanes = lanes;
}
void Engine::debug_set_streamers(const Streamers& s) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("debug_set_streamers needs the window exec mode");
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    I.set_streamers(s);
}
int Engine::debug_add_kernels(const std::string& dir) {
    Impl& I = *impl_;
    if (I.kernels.empty()) throw std::runtime_error("debug_add_kernels needs the window exec mode");
    Impl::Kernels k;
    bool any = false;
    const auto load = [&](const std::string& name, const char* kernel, const maavo_pk::PGlobalW& g) -> std::unique_ptr<DecodeObject> {
        const std::string file = dir + "/" + name + ".co";
        if (!std::ifstream(file)) return nullptr;
        any = true;
        return std::make_unique<DecodeObject>(name, kernel, g, file);
    };
    for (int n = 1; n <= maavo_pk::kWMax; ++n) k.window[n - 1] = load("decode_window_n" + std::to_string(n), "decode_window", I.trunk.g);
    if (I.mtp.on) k.draft = load("decode_mtp", "decode_mtp", I.mtp.chain.g);
    if (!any) throw std::runtime_error("debug_add_kernels: " + dir + " has no decode_window_n1.co .. n4.co or decode_mtp.co");
    I.kernels.push_back(std::move(k));
    I.kvg_push();
    return static_cast<int>(I.kernels.size()) - 1;
}
void Engine::debug_select_kernels(int build) {
    if (build < 0 || static_cast<std::size_t>(build) >= std::max<std::size_t>(impl_->kernels.size(), 1)) throw std::invalid_argument("debug_select_kernels: no build " + std::to_string(build));
    impl_->kernels_used = static_cast<std::size_t>(build);
}
void Engine::debug_fail_round(int where, int skip) { impl_->rnd.fail_at = where; impl_->rnd.fail_skip = skip; }
void Engine::debug_set_short_lend(bool on) {
    if (!impl_->pf) throw std::logic_error("prefill unavailable");
    impl_->pf->set_short_lend(on);
}

void Engine::debug_fail_prefill_gather() {
    if (!impl_->pf) throw std::logic_error("prefill unavailable");
    impl_->pf->debug_fail_gather();
}

void Engine::set_prefill_cancel(std::function<bool()> f) {
    if (impl_->pf) impl_->pf->set_cancel(std::move(f));
}
void Engine::set_prefill_progress(std::function<void(int)> f) {
    if (impl_->pf) impl_->pf->set_progress(std::move(f));
}

// ---- images (M11.3b) -----------------------------------------------------------------------------------------------------------------------------
// Checks everything an image will need, so that a server that starts can also take one. Uses no device memory.
void Engine::Impl::open_vision() {
    const std::string what = "unavailable: images (" + opt.mmproj + "): ";
    if (opt.exec != ExecMode::Window || !pf) throw std::runtime_error(what + "they need the window exec mode and the batched prefill");
    std::string why;
    vision_file = gguf::GgufFile::open(opt.mmproj, why);
    if (!vision_file) throw std::runtime_error(what + why);
    vision = VisionGpu::open(*vision_file, {}, why);
    if (!vision) throw std::runtime_error(what + why);
    const cpu::ref::VisionConfig& vc = vision->config();
    if (static_cast<std::uint32_t>(vc.n_out) != cfg.n_embd) throw std::runtime_error(what + "the encoder writes rows of " + std::to_string(vc.n_out) + " values, the model reads " + std::to_string(cfg.n_embd));
    const int most = static_cast<int>(cpu::ref::PixelLimits::product(vc).max_pixels / (std::int64_t(vc.align()) * vc.align()));
    const std::size_t need = vision->required_bytes(most), have = pf->image_bytes();
    if (have < need)
        throw std::runtime_error(what + "an image of " + std::to_string(most) + " tokens needs " + std::to_string(need) + " bytes, the memory of the prefill has " + std::to_string(have) + " (--prefill-chunk is too small)");
    if (opt.verbose) std::fprintf(stderr, "engine: images on, up to %d tokens each, encoder in the memory of the prefill (%.0f of %.0f MiB)\n", most, need / 1048576.0, have / 1048576.0);
}

maavo_pk::PImagePos Engine::Impl::image_pos(int first, const char* who) const {
    if (images.empty()) return maavo_pk::kNoImages;
    const int end = images.back().end();
    if (first < end) throw std::runtime_error(std::string(who) + ": position " + std::to_string(first) + " lies before the end of an image (" + std::to_string(end) + "): only the batched prefill evaluates images");
    const RopePos r = rope_position(images, end & ~3);
    return {first - rope_position(images, first).t, end & 3 ? end & ~3 : -1, {r.t, r.h, r.w}};
}

Engine::Impl::ImageRows Engine::Impl::find_image_rows(std::uint64_t hash) {
    const auto it = std::find_if(image_rows.begin(), image_rows.end(), [&](const auto& e) { return e.first == hash; });
    if (it == image_rows.end()) return nullptr;
    std::rotate(it, it + 1, image_rows.end());
    return image_rows.back().second;
}

// The images of the sequence up to position `end`: those already evaluated and the new ones of `in`
std::vector<ImageSpan> Engine::Impl::merge_images(const std::vector<ImageInput>* in, int end) const {
    std::vector<ImageSpan> out = images;
    if (in)
        for (const ImageInput& x : *in) {
            const ImageSpan& s = x.span;
            if (s.first >= end) break;
            if (std::find(out.begin(), out.end(), s) != out.end()) continue;
            if (s.first < n_past) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " is not the one that was evaluated there");
            if (s.nx < 1 || s.ny < 1 || (!out.empty() && s.first < out.back().end())) throw std::runtime_error("prefill: bad image span at position " + std::to_string(s.first));
            out.push_back(s);
        }
    return out;
}

// What the prefill of the positions from `first` on needs: the rows of every image that is not completely evaluated, known ones or from the encoder
PrefillImages Engine::Impl::prefill_images(std::vector<ImageSpan> spans, const std::vector<ImageInput>* in, int first) {
    PrefillImages r;
    r.spans = std::move(spans);
    r.rows.resize(r.spans.size());
    std::vector<std::shared_ptr<const cpu::ref::PreprocessedImage>> todo(r.spans.size());
    bool encode = false;
    for (std::size_t k = 0; k < r.spans.size(); ++k) {
        const ImageSpan& s = r.spans[k];
        if (s.end() <= first || (r.rows[k] = find_image_rows(s.hash))) continue;
        if (in) for (const ImageInput& x : *in) if (x.span == s) todo[k] = x.image;
        if (!vision) throw std::runtime_error("unavailable: prefill: images need a vision file (EngineOptions::mmproj)");
        if (!todo[k]) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " was not given");
        if (todo[k]->grid_w != s.nx || todo[k]->grid_h != s.ny) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " does not have the size of its tokens");
        encode = true;
    }
    if (encode)
        r.encode = [this, todo = std::move(todo)](PrefillImages& r, void* mem, std::size_t bytes) {
            for (std::size_t k = 0; k < todo.size(); ++k) {
                if (!todo[k] || (r.rows[k] = find_image_rows(r.spans[k].hash))) continue;   // the same image twice
                const auto t = std::chrono::steady_clock::now();
                const float* rows = vision->encode(*todo[k], mem, bytes);
                r.rows[k] = std::make_shared<const std::vector<float>>(rows, rows + std::size_t(r.spans[k].count()) * E);
                image_rows.emplace_back(r.spans[k].hash, r.rows[k]);
                std::size_t held = 0;
                for (const auto& e : image_rows) held += e.second->size() * 4;
                while (held > kImageRowBytes) { held -= image_rows.front().second->size() * 4; image_rows.erase(image_rows.begin()); }
                pf_info.encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                ++pf_info.images_encoded;
                pf_info.image_tokens_encoded += r.spans[k].count();
                if (pf->poll_cancel()) return false;
            }
            return true;
        };
    return r;
}

const cpu::ref::VisionConfig* Engine::vision_config() const { return impl_->vision ? &impl_->vision->config() : nullptr; }
std::vector<ImageSpan> Engine::sequence_images() const { return impl_->images; }

int Engine::prefill(const std::int32_t* tokens, int n, std::int32_t* argmax_last, const PrefillLogits* want, const std::vector<ImageInput>* images) {
    Impl& I = *impl_;
    if (!I.pf) throw std::runtime_error("prefill: the engine was opened without a prefill scratch (EngineOptions::prefill_chunk = 0)");
    if (I.mtp.on && I.mtp.n != I.n_past)
        throw std::runtime_error("prefill: the MTP cache (" + std::to_string(I.mtp.n) + " positions) does not match n_past (" + std::to_string(I.n_past) + "); the batched prefill fills it contiguously");
    if (I.hook) throw std::runtime_error("unsupported: debug taps need teacher-forced evaluation (--prefill teacher)");
    maavo::engine::PrefillLogits w;   // the prefill.h type (Engine::PrefillLogits is the HIP-free public mirror)
    if (want) { w.lo = want->lo; w.hi = want->hi; w.fn = want->fn; }
    // First poll precedes any rewind. Prefiller polls only at subsequent chunk boundaries.
    if (n > 0 && I.pf->poll_cancel()) {
        I.pf_part_on = false;
        I.pf_info = {};
        I.pf_info.cancelled = true;
        return 0;
    }
    PrefillStats ps;
    std::vector<ImageSpan> spans = I.merge_images(images, I.n_past + n);
    // M6.6c: a call that starts at the unaligned end of a previous prefill run rolls back to the checkpoint at the last multiple of 64 and re-evaluates the (at most 63) tokens in between, so
    // that its sub-chunks are those of one uninterrupted run. Without that checkpoint (prefix cache off or too small) it continues in place and says so (resume_inexact).
    I.pf_G = I.pf->cut_grid();
    std::vector<std::int32_t> merged;
    int rerun = 0;
    bool inexact = false;
    if (I.pf_G > 0 && n > 0 && I.tail_dirty()) {
        const int A = I.n_past & ~63;
        const std::uint64_t ha = Impl::fnv(I.history.data(), A);
        const Impl::Ckpt* ck = nullptr;
        for (const Impl::Ckpt& c : I.ckpts) if (c.pos == A && c.hash == ha) ck = &c;
        if (ck || A == 0) {
            rerun = I.n_past - A;
            merged.assign(I.history.begin() + A, I.history.end());
            merged.insert(merged.end(), tokens, tokens + n);
            I.note_write(A);
            if (A == 0) {
                I.reset_state();
            } else {
                I.ckpt_load(*ck);
                I.n_past = A;
                I.history.resize(static_cast<std::size_t>(A));
                trim_images(I.images, A);
                if (I.mtp.on) I.mtp.n = A;
                I.win_start = A;
                I.win_n = 0;
                I.win_head_valid = false;
                I.win_logits = Impl::kNoLogits;
                I.ckpt_drop_after(A);
            }
            tokens = merged.data();
            n = static_cast<int>(merged.size());
        } else {
            inexact = true;
        }
    }
    I.tail_pos = -1;
    if (n > 0) { try { I.kv_ensure(I.n_past + n); } catch (const std::runtime_error& e) { throw std::runtime_error("prefill: " + std::string(e.what())); } }
    I.pf->bind_cache(I.cache.get());
    // M10.4: a piece of a longer run (prefill_part) keeps the run's checkpoint positions and token pairing; otherwise the call is the whole run
    const bool part = I.pf_part_on;
    I.pf_part_on = false;
    const int run_end = part ? I.pf_part_end : I.n_past + n;
    const bool final_piece = I.n_past + n >= run_end;
    I.pf_run0 = part ? I.pf_part_run0 : -1;
    const int run0 = part ? I.pf_part_run0 : I.n_past;
    I.pf_base = I.pf->cut_base(run0);
    I.pf_end = run_end;
    I.note_write(I.n_past);
    if (n > 0) I.kv_check(I.n_past, n, "prefill");
    I.pf_info.encode_ms = 0;
    I.pf_info.images_encoded = I.pf_info.image_tokens_encoded = 0;
    PrefillImages pi;
    if (!spans.empty()) pi = I.prefill_images(spans, images, I.n_past);
    I.settle();
    I.pf->run(tokens, n, I.n_past, I.history, argmax_last, want ? &w : nullptr, ps, final_piece, run0, spans.empty() ? nullptr : &pi);
    I.kvg_poll("prefill");
    const int done = ps.tokens_done;
    I.n_past += done;
    I.images = std::move(spans);
    trim_images(I.images, I.n_past);
    if (I.mtp.on) I.mtp.n = I.n_past;   // the prefill filled block 40's cache for every position and left h_{n-1} in the kept-hidden buffer
    I.win_start = I.n_past;
    I.win_n = 0;
    I.win_head_valid = false;
    I.win_logits = Impl::kNoLogits;
    I.pf_info.chunks = ps.chunks;
    I.pf_info.ms = ps.ms_total;
    I.pf_info.scratch_bytes = ps.scratch_bytes;
    I.pf_info.launches = ps.launches;
    I.pf_info.phase_ms = ps.phase_ms;
    I.pf_info.staged_experts = ps.staged_experts;
    I.pf_info.zero_copy_experts = ps.zero_copy_experts;
    I.pf_info.lend_ms = ps.lend_ms;
    I.pf_info.unlend_ms = ps.unlend_ms;
    I.pf_info.zero_ms = ps.zero_ms;
    I.pf_info.prep_ms = ps.prep_ms;
    I.pf_info.touch_ms = ps.touch_ms;
    I.pf_info.tokens_done = std::max(0, done - rerun);
    I.pf_info.rerun_tokens = rerun;
    I.pf_info.resume_inexact = inexact;
    I.pf_info.cancelled = ps.cancelled;
    I.pf_info.enqueue_ms = ps.enqueue_ms;
    I.pf_info.sync_ms = ps.sync_ms;
    I.pf_info.head_ms = ps.head_ms;
    I.pf_info.hook_ms = ps.hook_ms;
    I.pf_info.prep_major = ps.prep_major;
    I.pf_info.prep_minor = ps.prep_minor;
    I.pf_info.touch_major = ps.touch_major;
    I.pf_info.touch_minor = ps.touch_minor;
    I.pf_info.end_ckpt_ms = 0;
    // end of the prompt: the checkpoint the next turn of a conversation resumes from. Not at an odd position (M6.3): the paired attention kernels make a run that starts there round
    // differently from one uninterrupted run; the chunk hook took the checkpoint one token earlier.
    // M10.4: a piece that a later call continues (or a paused piece) ends where the uninterrupted run would have a chunk end at most: the run's rule decides.
    const bool run_done = !part || (final_piece && done == n);
    if (I.opt.prefix_cache_mib > 0 && done > 0 && (run_done ? (I.pf_G > 0 ? (I.n_past & 63) == 0 : (I.n_past & 1) == 0) : (I.opt.prefix_interval > 0 && I.pf_ckpt_due(I.n_past)))) {
        const auto tc = std::chrono::steady_clock::now();
        I.ckpt_take(I.n_past);
        I.pf_info.end_ckpt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    I.pf_run0 = -1;
    if (I.pf_G > 0 && done > 0 && (I.n_past & 63) != 0 && static_cast<int>(I.history.size()) == I.n_past) {
        I.tail_pos = I.n_past;
        I.tail_hash = Impl::fnv(I.history.data(), I.n_past);
    }
    return std::max(0, done - rerun);
}

int Engine::prefill_cut_grid() const { return impl_->pf ? impl_->pf->cut_grid() : 0; }

int Engine::prefill_piece_len(int pos, int n, int rem, int run_pos0) const {
    const int G = prefill_cut_grid();
    if (G == 0 || n >= rem) return n;
    // a run that starts on an odd position pairs its first chunk (up to the next multiple of G) from that position: no piece may end inside it
    const int g1 = impl_->pf->cut_base(run_pos0) + ((run_pos0 - impl_->pf->cut_base(run_pos0)) / G + 1) * G;
    if ((run_pos0 & 1) != 0 && pos < g1 && pos + n < g1) return std::min(rem, g1 - pos);
    const int e = (pos + n) & ~63;
    if (e > pos) return e - pos;
    return std::min(rem, ((pos >> 6) + 1) * 64 - pos);
}

// ---- prefix cache (M7.1) -------------------------------------------------------------------------------------------------------------------------
bool Engine::prefix_cache_enabled() const { return impl_->opt.prefix_cache_mib > 0; }

void Engine::limit_session_checkpoints(int keep) {
    auto& cs = impl_->ckpts;
    if (keep < 2) throw std::runtime_error("sessions need at least two checkpoints");
    if (cs.size() > static_cast<std::size_t>(keep)) cs.erase(cs.begin(), cs.end() - keep);
}

bool Engine::prefix_checkpoint() {
    Impl& I = *impl_;
    if (I.opt.prefix_cache_mib <= 0 || I.n_past < 1) return false;
    if (I.mtp.on && I.mtp.n != I.n_past) return false;
    if (static_cast<int>(I.history.size()) != I.n_past) return false;
    if (I.tail_dirty()) return false;   // M6.6c: the unaligned end of a prefill run is not a resume point (the checkpoint at the last multiple of 64 serves)
    I.ckpt_take(I.n_past);
    return true;
}

int Engine::prefix_restore(const std::int32_t* tokens, int n) {
    Impl& I = *impl_;
    if (I.opt.prefix_cache_mib <= 0) throw std::runtime_error("prefix_restore: the engine was opened without a prefix cache (EngineOptions::prefix_cache_mib = 0)");
    if (n < 1) throw std::runtime_error("prefix_restore: empty prompt");
    const auto t0 = std::chrono::steady_clock::now();
    const Impl::Ckpt* best = nullptr;
    const char* how = "reset";
    int lcp = 0;
    int kept = Impl::restore_plan(I.history, I.n_past, I.can_continue(), I.ckpts, tokens, n, &best, &how, &lcp);
    I.pfx.lcp = lcp;
    if (best) { I.tail_pos = -1; I.tail_hash = 0; I.ckpt_load(*best); }
    if (kept == 0) {
        I.reset_state();
    } else {
        I.note_write(kept);
        I.n_past = kept;
        I.history.resize(static_cast<std::size_t>(kept));
        trim_images(I.images, kept);
        if (I.mtp.on) I.mtp.n = kept;
        I.win_start = kept;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        I.ckpt_drop_after(kept);
    }
    I.pfx.kept = kept;
    I.pfx.how = how;
    I.pfx.restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return kept;
}

Engine::PrefixInfo Engine::prefix_info() const {
    const Impl& I = *impl_;
    PrefixInfo r;
    r.n_ckpt = static_cast<int>(I.ckpts.size());
    r.ckpt_bytes = I.image_bytes();
    r.bytes = r.n_ckpt * r.ckpt_bytes;
    for (const Impl::Ckpt& c : I.ckpts) r.positions.push_back(c.pos);
    r.lcp = I.pfx.lcp;
    r.kept = I.pfx.kept;
    r.how = I.pfx.how;
    r.restore_ms = I.pfx.restore_ms;
    r.take_ms_total = I.pfx.take_ms;
    r.alloc_ms_total = I.pfx.alloc_ms;
    r.taken = I.pfx.taken;
    r.evicted = I.pfx.evicted;
    return r;
}


std::vector<Engine::StateTensor> Engine::state_snapshot(bool mtp) const {
    Impl& I = *impl_;
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    if (I.n_past < 1) throw std::runtime_error("state_snapshot: no tokens evaluated");
    int n = I.n_past;
    I.write_image(n);
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    std::vector<StateTensor> out;
    const auto of_image = [&](std::size_t at, std::size_t cnt) { return std::vector<float>(I.h_image + at, I.h_image + at + cnt); };
    auto dl_f16 = [&](const void* dev, std::size_t cnt) {
        std::vector<_Float16> h(cnt);
        MAAVO_HIP(hipMemcpy(h.data(), dev, cnt * 2, hipMemcpyDeviceToHost));
        std::vector<float> v(cnt);
        for (std::size_t i = 0; i < cnt; ++i) v[i] = static_cast<float>(h[i]);
        return v;
    };
    for (int il = 0; il < static_cast<int>(I.cfg.n_layer) + (mtp && I.mtp.on ? 1 : 0); ++il) {
        const LayerW& L = I.layers[il];
        if (il == static_cast<int>(I.cfg.n_layer)) n = I.mtp.n;
        if (L.gdn) {
            out.push_back({"gdn_S", il, of_image(L.gdn_index * StateImage::kBlock, maavo_pk::kSSlot)});
            out.push_back({"gdn_conv", il, of_image(StateImage::conv(L.gdn_index), maavo_pk::kCSlot)});
        } else {
            if (I.opt.kv_int8) {   // dequantized: int8 x F16 scale per (position, group)
                auto dl_q = [&](const void* q, const void* sc) {
                    std::vector<std::int8_t> qq(std::size_t(n) * 512);
                    MAAVO_HIP(hipMemcpy(qq.data(), q, qq.size(), hipMemcpyDeviceToHost));
                    std::vector<_Float16> ss(std::size_t(n) * 2);
                    MAAVO_HIP(hipMemcpy(ss.data(), sc, ss.size() * 2, hipMemcpyDeviceToHost));
                    std::vector<float> v(qq.size());
                    for (std::size_t i = 0; i < qq.size(); ++i) v[i] = float(qq[i]) * float(ss[(i / 512) * 2 + (i % 512) / 256]);
                    return v;
                };
                out.push_back({"K", il, dl_q(L.Kc, L.Ks)});
                out.push_back({"V", il, dl_q(L.Vc, L.Vs)});
            } else {
            out.push_back({"K", il, dl_f16(L.Kc, std::size_t(n) * 512)});
            out.push_back({"V", il, dl_f16(L.Vc, std::size_t(n) * 512)});
            }
            out.push_back({"idxraw", il, dl_f16(L.idxraw, std::size_t(n) * 128)});
            out.push_back({"pooled", il, dl_f16(L.pooled, std::size_t(n / 4) * 128)});
        }
    }
    out.push_back({"ple_hist", -1, of_image(StateImage::history(I.rec.blocks()), maavo_pk::kHistSlot)});
    return out;
}

// ---- save / restore of a prefilled sequence (M7.5) -------------------------------------------------------------------------------------------------------
namespace {
constexpr char kStateMagic[8] = {'M', 'A', 'A', 'V', 'O', 'S', 'T', '1'};
struct StateHeader {
    char magic[8];
    std::uint32_t version, n_past, kv_int8, mtp_on, n_gdn, n_qsa, ring, n_note, mtp_n;
    std::uint64_t fingerprint;
};
}   // namespace

std::shared_ptr<void> Engine::expert_store_handle() const { return impl_->store; }

std::vector<std::int32_t> Engine::sequence() const { return impl_->history; }

bool Engine::save_state(const std::string& path, const std::vector<std::int32_t>& note, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: save_state needs the window exec mode");
        if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("unavailable: save_state: no sequence (n_past " + std::to_string(I.n_past) + ", history " + std::to_string(I.history.size()) + ")");
        if (!I.images.empty()) throw std::runtime_error("unavailable: save_state: a sequence with images");
        I.settle();
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + path);
        StateHeader h{};
        std::memcpy(h.magic, kStateMagic, 8);
        h.version = 1;
        h.n_past = static_cast<std::uint32_t>(I.n_past);
        h.kv_int8 = I.opt.kv_int8 ? 1 : 0;
        h.mtp_on = I.mtp.on ? 1 : 0;
        h.mtp_n = static_cast<std::uint32_t>(I.mtp.on ? I.mtp.n : 0);   // the MTP block's KV holds positions [0, mtp_n) (= n_past after a prefill, less after plain window passes)
        h.n_gdn = static_cast<std::uint32_t>(I.rec.blocks());
        h.n_qsa = static_cast<std::uint32_t>(I.kv_layer.size());
        h.ring = static_cast<std::uint32_t>(I.ring_n());
        h.n_note = static_cast<std::uint32_t>(note.size());
        h.fingerprint = I.state_fingerprint();
        f.write(reinterpret_cast<const char*>(&h), sizeof h);
        f.write(reinterpret_cast<const char*>(note.data()), static_cast<std::streamsize>(note.size() * 4));
        f.write(reinterpret_cast<const char*>(I.history.data()), static_cast<std::streamsize>(I.history.size() * 4));
        std::vector<std::uint8_t> buf;
        auto put = [&](const void* dev, std::size_t bytes) {   // device -> file in 64 MiB pieces
            constexpr std::size_t kPiece = 64u << 20;
            for (std::size_t o = 0; o < bytes; o += kPiece) {
                const std::size_t n = std::min(kPiece, bytes - o);
                buf.resize(n);
                MAAVO_HIP(hipMemcpy(buf.data(), static_cast<const std::uint8_t*>(dev) + o, n, hipMemcpyDeviceToHost));
                f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
            }
        };
        for (const auto& [dev, bytes] : I.state_ranges(I.n_past)) put(dev, bytes);
        for (std::size_t qi = 0; qi < I.kv_layer.size(); ++qi)
            for (int b = 0; b < 6; ++b) {
                const gpu::VmmRegion& r = I.kvr[qi * 6 + b];
                if (!r.reserved()) continue;
                put(r.base(), I.kv_buf_bytes(b, std::size_t(I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? I.mtp.n : I.n_past)));
            }
        f.flush();
        if (!f) throw std::runtime_error("write error on " + path);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool Engine::load_state(const std::string& path, std::vector<std::int32_t>& note, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: load_state needs the window exec mode");
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + path);
        StateHeader h{};
        f.read(reinterpret_cast<char*>(&h), sizeof h);
        if (!f || std::memcmp(h.magic, kStateMagic, 8) != 0 || h.version != 1) throw std::runtime_error(path + " is not a maavo state file (version 1)");
        if (h.kv_int8 != (I.opt.kv_int8 ? 1u : 0u)) throw std::runtime_error("state file was saved with kv_int8 " + std::to_string(h.kv_int8) + ", this engine runs " + std::to_string(I.opt.kv_int8));
        if (h.mtp_on != (I.mtp.on ? 1u : 0u)) throw std::runtime_error("state file was saved with MTP " + std::string(h.mtp_on ? "on" : "off") + ", this engine runs it " + (I.mtp.on ? "on" : "off"));
        if (h.n_gdn != static_cast<std::uint32_t>(I.rec.blocks()) || h.n_qsa != I.kv_layer.size() || h.ring != I.ring_n() || h.fingerprint != I.state_fingerprint())
            throw std::runtime_error("state file was saved by an engine with a different model or layer layout (fingerprint mismatch)");
        if (h.mtp_n > h.n_past) throw std::runtime_error("state file is corrupt (mtp_n > n_past)");
        if (h.n_past < 1 || static_cast<int>(h.n_past) > I.opt.max_ctx) throw std::runtime_error("state file holds " + std::to_string(h.n_past) + " positions, this engine's max_ctx is " + std::to_string(I.opt.max_ctx));
        note.assign(h.n_note, 0);
        f.read(reinterpret_cast<char*>(note.data()), static_cast<std::streamsize>(h.n_note * 4));
        std::vector<std::int32_t> hist(h.n_past);
        f.read(reinterpret_cast<char*>(hist.data()), static_cast<std::streamsize>(hist.size() * 4));
        if (!f) throw std::runtime_error("state file is truncated");
        I.reset_state();
        I.kv_ensure(static_cast<int>(h.n_past) + 1);   // addressable (and zeroed by the hand-over) before the rows are written
        std::vector<std::uint8_t> buf;
        auto get = [&](void* dev, std::size_t bytes) {   // file -> device in 64 MiB pieces
            constexpr std::size_t kPiece = 64u << 20;
            for (std::size_t o = 0; o < bytes; o += kPiece) {
                const std::size_t n = std::min(kPiece, bytes - o);
                buf.resize(n);
                f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
                if (!f) throw std::runtime_error("state file is truncated");
                MAAVO_HIP(hipMemcpy(static_cast<std::uint8_t*>(dev) + o, buf.data(), n, hipMemcpyHostToDevice));
            }
        };
        for (const auto& [dev, bytes] : I.state_ranges(static_cast<int>(h.n_past))) get(dev, bytes);
        for (std::size_t qi = 0; qi < I.kv_layer.size(); ++qi)
            for (int b = 0; b < 6; ++b) {
                gpu::VmmRegion& r = I.kvr[qi * 6 + b];
                if (!r.reserved()) continue;
                get(r.base(), I.kv_buf_bytes(b, std::size_t(I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? h.mtp_n : h.n_past)));
            }
        f.peek();
        if (!f.eof()) throw std::runtime_error("state file has trailing bytes");
        I.n_past = static_cast<int>(h.n_past);
        I.rec.rebase(I.n_past);
        I.history = std::move(hist);
        if (I.mtp.on) I.mtp.n = static_cast<int>(h.mtp_n);
        I.win_start = I.n_past;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.reset_state();   // never leave a half-loaded sequence behind
        return false;
    }
}

// ---- sessions: park / unpark (M10.2) ---------------------------------------------------------------------------------------------------------------------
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

namespace {
std::atomic<std::uint64_t> g_park_uid{1};
constexpr int kParkMaxSegs = 8;   // a region with more segments than this is rebuilt by a full park (unpark issues one copy per segment)
}

const std::vector<std::int32_t>& Engine::parked_history(const ParkedState& s) { return s.history; }
std::size_t Engine::parked_pinned_bytes(const ParkedState& s) { return s.pages.size() * ParkPool::kPage; }
int Engine::parked_ckpts(const ParkedState& s) { return static_cast<int>(s.ckpts.size()); }

bool Engine::park_configure(std::size_t budget_bytes, bool prealloc, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: parking needs the window exec mode");
        if (I.opt.prefix_cache_mib <= 0) throw std::runtime_error("unavailable: parking needs the prefix cache (EngineOptions::prefix_cache_mib > 0)");
        if (I.park_pool && I.park_pool->images > 0) throw std::runtime_error("park_configure: images are still parked");
        // The layout fingerprint must be stable even if the first spill predates any checkpoint.
        I.ckpt_bytes_one = I.image_bytes();
        if ((std::size_t(I.opt.prefix_cache_mib) << 20) < 2 * I.ckpt_bytes_one)
            throw std::runtime_error("unavailable: prefix cache must hold both prompt and decode checkpoints");
        if (budget_bytes < ParkPool::kBlock) throw std::runtime_error("park budget " + std::to_string(budget_bytes >> 20) + " MiB is below one block (" + std::to_string(ParkPool::kBlock >> 20) + " MiB)");
        I.park_pool = std::make_shared<ParkPool>();
        I.park_pool->budget = budget_bytes / ParkPool::kBlock * ParkPool::kBlock;
        if (prealloc) {
            double ms = 0;
            auto pages = I.park_pool->take(I.park_pool->budget, ms);
            I.park_pool->give(pages);
        }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.park_pool.reset();
        return false;
    }
}

Engine::ParkPoolInfo Engine::park_pool_info() const {
    ParkPoolInfo r;
    const auto& P = impl_->park_pool;
    if (!P) return r;
    r.budget = P->budget;
    r.page = ParkPool::kPage;
    r.allocated = P->allocated;
    r.used = P->used;
    r.images = P->images;
    r.alloc_ms_total = P->alloc_ms_total;
    return r;
}

Engine::Impl::ParkPlan Engine::Impl::park_plan(const Engine::ParkedState* prev) const {
    Impl& I = const_cast<Impl&>(*this);
    const void* self = this;
    ParkPlan P;
    P.fixed = I.image_bytes();
    const int mtp_n = I.mtp.on ? I.mtp.n : 0;
    const std::size_t nr = I.kv_layer.size() * 6;
    P.now.assign(nr, 0);
    P.keep.assign(nr, 0);
    for (std::size_t r = 0; r < nr; ++r) { P.now[r] = I.park_kv_bytes(r, I.n_past, mtp_n); P.total += P.now[r]; }
    P.total += P.fixed;
    P.tail = P.total;
    P.extra_pages = (P.total + ParkPool::kPage - 1) / ParkPool::kPage;
    if (prev && prev->owner == self && I.link_uid != 0 && prev->uid == I.link_uid && prev->segs.size() == nr && prev->fixed == P.fixed) {
        std::size_t dead = prev->dead, delta = 0;
        bool ok = true;
        for (std::size_t r = 0; r < nr && ok; ++r) {
            std::size_t have = 0;
            for (const auto& g : prev->segs[r]) have += g.len;
            const bool mtp_r = I.kv_layer[r / 6] == static_cast<int>(I.cfg.n_layer);
            const int img_n = mtp_r ? prev->mtp_n : prev->n_past;
            const int L = std::min({mtp_r ? I.lw_mtp : I.lw_np, img_n, mtp_r ? mtp_n : I.n_past});
            std::size_t v = std::min({I.park_kv_valid(r, L), have, P.now[r]});
            if (have != I.park_kv_bytes(r, prev->n_past, prev->mtp_n)) ok = false;   // the image does not hold what it says
            P.keep[r] = v;
            dead += have - v;
            delta += P.now[r] - v;
            std::size_t nseg = 0;   // segments left after the cut, plus the new one
            for (const auto& g : prev->segs[r]) if (g.dev_off < v) ++nseg;
            if (nseg + (P.now[r] > v ? 1 : 0) > std::size_t(kParkMaxSegs)) ok = false;
        }
        const std::size_t tail = prev->tail + delta;
        if (ok && dead * 4 <= tail) {
            P.incr = true;
            P.delta = delta;
            P.tail = tail;
            const std::size_t np = (tail + ParkPool::kPage - 1) / ParkPool::kPage;
            P.extra_pages = np > prev->pages.size() ? np - prev->pages.size() : 0;
        }
    }
    return P;
}

std::size_t Engine::park_need(const ParkedState* prev) const {
    Impl& I = *impl_;
    if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) return 0;
    return I.park_plan(prev).extra_pages * ParkPool::kPage;
}

bool Engine::park_is_incremental(const ParkedState* prev) const {
    Impl& I = *impl_;
    if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) return false;
    return I.park_plan(prev).incr;
}

Engine::ParkedPtr Engine::park(bool keep_live, int keep_ckpts, ParkIo& io, std::string& error, ParkedPtr prev) {
    Impl& I = *impl_;
    io = ParkIo{};
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (!I.park_pool) throw std::runtime_error("unavailable: no park pool (park_configure was not called or failed)");
        if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("nothing to park (n_past " + std::to_string(I.n_past) + ", history " + std::to_string(I.history.size()) + ")");
        I.settle();
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        const int mtp_n = I.mtp.on ? I.mtp.n : 0;
        const Impl::ParkPlan P = I.park_plan(prev.get());
        std::shared_ptr<ParkedState> st;
        const std::size_t nr = I.kv_layer.size() * 6;
        const auto tc = std::chrono::steady_clock::now();
        if (P.incr) {
            st = prev;
            // the pages first: a budget failure leaves the image as it was (the caller drops it)
            if (P.extra_pages) { auto more = I.park_pool->take(P.extra_pages * ParkPool::kPage, io.alloc_ms, false); st->pages.insert(st->pages.end(), more.begin(), more.end()); }
            std::size_t host = st->tail;
            for (std::size_t r = 0; r < nr; ++r) {
                auto& sg = st->segs[r];
                while (!sg.empty() && sg.back().dev_off >= P.keep[r]) { st->dead += sg.back().len; sg.pop_back(); }
                if (!sg.empty() && sg.back().dev_off + sg.back().len > P.keep[r]) {
                    const std::size_t cut = sg.back().dev_off + sg.back().len - P.keep[r];
                    st->dead += cut;
                    sg.back().len -= cut;
                }
                if (P.now[r] > P.keep[r]) {
                    const std::size_t len = P.now[r] - P.keep[r];
                    I.park_span(st->pages, host, static_cast<std::uint8_t*>(I.kvr[r].base()) + P.keep[r], len, true);
                    sg.push_back({P.keep[r], len, host});
                    host += len;
                }
            }
            st->tail = host;
        } else {
            prev.reset();   // a full park replaces it (its pages go back to the pool first)
            st = std::make_shared<ParkedState>();
            st->pages = I.park_pool->take(P.total, io.alloc_ms);
            st->pool = I.park_pool;
            st->fixed = P.fixed;
            st->segs.assign(nr, {});
            std::size_t host = P.fixed;
            for (std::size_t r = 0; r < nr; ++r)
                if (P.now[r]) {
                    I.park_span(st->pages, host, static_cast<std::uint8_t*>(I.kvr[r].base()), P.now[r], true);
                    st->segs[r].push_back({0, P.now[r], host});
                    host += P.now[r];
                }
            st->tail = host;
            st->dead = 0;
        }
        {   // the fixed part, in place
            std::size_t host = 0;
            for (const auto& [dev, n] : I.state_ranges(I.n_past)) { I.park_span(st->pages, host, dev, n, true); host += n; }
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        io.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        io.incremental = P.incr;
        st->bytes = P.total;
        st->uid = g_park_uid++;
        st->history = I.history;
        st->images = I.images;
        st->dirty_tail = I.tail_dirty();
        st->n_past = I.n_past;
        st->mtp_n = mtp_n;
        st->owner = &I;
        st->ckpts.clear();
        const std::size_t keep = static_cast<std::size_t>(std::max(0, keep_ckpts));
        const std::size_t first = I.ckpts.size() > keep ? I.ckpts.size() - keep : 0;   // the highest positions
        for (std::size_t k = first; k < I.ckpts.size(); ++k) st->ckpts.push_back(keep_live ? I.ckpt_dup(I.ckpts[k]) : std::move(I.ckpts[k]));
        if (!keep_live) {
            I.ckpts.resize(first);
            I.reset_state();   // also unlinks
        } else {
            I.link_uid = 0;    // the engine goes on as another session than the one the image belongs to
        }
        io.bytes = P.incr ? P.delta + P.fixed : P.total;
        io.pinned_bytes = st->pages.size() * ParkPool::kPage;
        io.n_past = st->n_past;
        io.n_ckpt = static_cast<int>(st->ckpts.size());
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return st;
    } catch (const std::exception& e) {
        error = e.what();
        I.link_uid = 0;
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return nullptr;
    }
}

bool Engine::unpark(ParkedState& s, bool keep_image, ParkIo& io, std::string& error, bool link) {
    Impl& I = *impl_;
    io = ParkIo{};
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (s.owner != &I) throw std::runtime_error("unpark: the image was parked by another engine");
        if (s.pages.empty() || s.n_past < 1) throw std::runtime_error("unpark: empty image (already moved back?)");
        if (link && keep_image) throw std::logic_error("unpark: link and keep_image are exclusive (a fork's rows belong to a new session)");
        I.reset_state();
        I.kv_ensure(s.n_past + 1);   // addressable (and zeroed by the hand-over) before the rows are written
        const auto tc = std::chrono::steady_clock::now();
        io.kv_ms = std::chrono::duration<double, std::milli>(tc - t0).count();
        std::size_t host = 0, bytes = 0;
        for (const auto& [dev, n] : I.state_ranges(s.n_past)) { I.park_span(s.pages, host, dev, n, false); host += n; bytes += n; }
        if (bytes != s.fixed) throw std::logic_error("unpark: image layout mismatch");
        for (std::size_t r = 0; r < s.segs.size(); ++r) {
            std::size_t have = 0;
            for (const auto& g : s.segs[r]) {
                I.park_span(s.pages, g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len, false);
                have += g.len;
            }
            if (have != I.park_kv_bytes(r, s.n_past, s.mtp_n)) throw std::logic_error("unpark: image layout mismatch");
            bytes += have;
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        io.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        I.n_past = s.n_past;
        I.rec.rebase(I.n_past);
        I.history = s.history;
        I.images = s.images;
        if (s.dirty_tail) { I.tail_pos = s.n_past; I.tail_hash = Impl::fnv(I.history.data(), s.n_past); }
        if (I.mtp.on) I.mtp.n = s.mtp_n;
        I.win_start = I.n_past;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        for (Impl::Ckpt& c : s.ckpts) I.ckpts.push_back(keep_image ? I.ckpt_dup(c) : std::move(c));
        if (!keep_image) s.ckpts.clear();
        I.blob_pool_trim();
        if (link) { I.link_uid = s.uid; I.lw_np = s.n_past; I.lw_mtp = s.mtp_n; }
        io.bytes = bytes;
        io.pinned_bytes = s.pages.size() * ParkPool::kPage;
        io.n_past = s.n_past;
        io.n_ckpt = static_cast<int>(I.ckpts.size());
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        try { I.reset_state(); } catch (...) {}   // never leave a half-restored sequence behind
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }
}

int Engine::prefix_probe(const std::int32_t* tokens, int n, int* lcp) const {
    const Impl& I = *impl_;
    if (n < 1) return 0;
    const Impl::Ckpt* best = nullptr;
    const char* how = nullptr;
    return Impl::restore_plan(I.history, I.n_past, I.can_continue(), I.ckpts, tokens, n, &best, &how, lcp);
}

int Engine::park_probe(const ParkedState& s, const std::int32_t* tokens, int n, int* lcp) const {
    const Impl& I = *impl_;
    if (n < 1) return 0;
    const Impl::Ckpt* best = nullptr;
    const char* how = nullptr;
    return Impl::restore_plan(s.history, s.n_past, !I.mtp.on || s.mtp_n == s.n_past, s.ckpts, tokens, n, &best, &how, lcp);
}

// ---- M10.6a: NVMe tier of parked sessions ------------------------------------------------------------------------------------------------------------------
// File: [header, padded to 4 KiB][image stream, chunks of 16 MiB (chunk k = pool page k), the last one padded to 4 KiB][checkpoints, each padded to 4 KiB, in pieces of 16 MiB].
// Header: SpillHeader, then int32 history[n_hist], uint32 segs per region[n_regions], {dev_off, len, host_off} u64 x 3 [n_segs], {pos, hash} u64 x 2 [n_ckpt], {first, nx << 32 | ny, hash} u64 x 3
// [n_images], u64 chunk hash[n_chunks].
namespace {
constexpr char kSpillMagic[8] = {'M', 'A', 'A', 'V', 'O', 'P', 'K', '1'};
constexpr std::uint32_t kSpillVersion = 3;   // 3: images (M11.3b)
constexpr std::size_t kSpillChunk = ParkPool::kPage;
constexpr std::size_t kSpillAl = platform::kSpillAlignment;
struct SpillHeader {
    char magic[8];
    std::uint32_t version, n_past, mtp_n, n_hist, n_regions, n_segs, n_ckpt, n_chunks;
    std::uint64_t build, model_fp, layout_fp, tag;
    std::uint64_t header_bytes, tail, image_bytes, fixed, dead, ckpt_bytes, ckpt_off, file_bytes;
    std::uint64_t dirty_tail;  // position and hash reconstructed from checked history
    std::uint64_t n_images;
    std::uint64_t header_hash;   // spill_hash of the header bytes with this field 0
};
std::uint64_t spill_hash(const void* p, std::size_t n) {   // 4 independent multiply chains over 64-bit words (n: multiple of 32 bytes), then the tail; not cryptographic
    const auto* w = static_cast<const std::uint64_t*>(p);
    std::uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, c = 0x165667B19E3779F9ull, d = 0x27D4EB2F165667C5ull;
    constexpr std::uint64_t K = 0x100000001B3ull * 0x9E3779B1ull | 1;
    const std::size_t nw = n / 8, n4 = nw / 4 * 4;
    for (std::size_t i = 0; i < n4; i += 4) { a = (a ^ w[i]) * K; b = (b ^ w[i + 1]) * K; c = (c ^ w[i + 2]) * K; d = (d ^ w[i + 3]) * K; }
    for (std::size_t i = n4; i < nw; ++i) a = (a ^ w[i]) * K;
    const auto* t = static_cast<const std::uint8_t*>(p) + nw * 8;
    for (std::size_t i = 0; i < n % 8; ++i) b = (b ^ t[i]) * K;
    std::uint64_t h = a ^ (b << 1 | b >> 63) ^ (c << 7 | c >> 57) ^ (d << 17 | d >> 47) ^ n;
    h ^= h >> 33; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 33;
    return h;
}
std::uint64_t spill_build_id() {
    static const std::uint64_t id = [] {
        const char* s = __DATE__ " " __TIME__;   // this file's build: a file of another build is stale
        std::uint64_t h = 1469598103934665603ull;
        for (; *s; ++s) { h ^= static_cast<unsigned char>(*s); h *= 1099511628211ull; }
        return h;
    }();
    return id;
}
struct SpillChunk {
    std::uint64_t file_off = 0;
    std::size_t len = 0;        // bytes moved (multiple of 4 KiB)
    std::size_t valid = 0;      // of which data (the rest is padding)
    int stream = -1;            // stream chunk index, or -1
    int ckpt = -1;              // checkpoint index, or -1
    std::size_t ck_off = 0;     // offset inside that checkpoint
};
std::vector<SpillChunk> spill_chunks(std::uint64_t header_bytes, std::size_t tail, std::size_t ckpt_bytes, int n_ckpt, std::uint64_t& ckpt_off, std::uint64_t& file_bytes) {
    std::vector<SpillChunk> out;
    const std::size_t st = align_up(tail, kSpillAl);
    for (std::size_t o = 0, k = 0; o < st; o += kSpillChunk, ++k) {
        SpillChunk c;
        c.file_off = header_bytes + o;
        c.len = std::min(kSpillChunk, st - o);
        c.valid = std::min(kSpillChunk, tail - o);
        c.stream = static_cast<int>(k);
        out.push_back(c);
    }
    ckpt_off = header_bytes + st;
    const std::size_t cb = align_up(ckpt_bytes, kSpillAl);
    for (int j = 0; j < n_ckpt; ++j)
        for (std::size_t o = 0; o < cb; o += kSpillChunk) {
            SpillChunk c;
            c.file_off = ckpt_off + static_cast<std::uint64_t>(j) * cb + o;
            c.len = std::min(kSpillChunk, cb - o);
            c.valid = std::min(kSpillChunk, ckpt_bytes - o);
            c.ckpt = j;
            c.ck_off = o;
            out.push_back(c);
        }
    file_bytes = ckpt_off + static_cast<std::uint64_t>(n_ckpt) * cb;
    return out;
}
}   // namespace

struct SpillStaging {
    std::uint8_t* slot[2 * Engine::kSpillSlots] = {};   // [0, kSpillSlots): writes, [kSpillSlots, 2 kSpillSlots): restores (a restore may read while a write runs)
    hipEvent_t ev[2 * Engine::kSpillSlots] = {};
    int threads = 4;
    std::atomic<int> fault{0};
    ~SpillStaging() {
        for (auto* p : slot) if (p) (void)hipHostFree(p);
        for (auto e : ev) if (e) (void)hipEventDestroy(e);
    }
};

void Engine::debug_spill_fault(int kind) { if (impl_->spill) impl_->spill->fault = kind; }

bool Engine::spill_configure(int threads, std::string& error) {
    Impl& I = *impl_;
    try {
        if (!I.park_pool) throw std::runtime_error("unavailable: the spill tier needs the park pool (park_configure)");
        if (threads < 1 || threads > 16) throw std::runtime_error("spill threads must be 1..16");
        if (!I.spill) {
            auto s = std::make_shared<SpillStaging>();
            for (int i = 0; i < 2 * kSpillSlots; ++i) {
                void* p = nullptr;
                const hipError_t e = hipHostMalloc(&p, kSpillChunk, hipHostMallocDefault);
                if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: hipHostMalloc of a spill staging slot failed: ") + hipGetErrorString(e));
                s->slot[i] = static_cast<std::uint8_t*>(p);
                MAAVO_HIP(hipEventCreateWithFlags(&s->ev[i], hipEventDisableTiming));
            }
            I.spill = std::move(s);
        }
        I.spill->threads = threads;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.spill.reset();
        return false;
    }
}

namespace {
// identity of the image layout: a file written by an engine with other KV / MTP / ring options or other region sizes is not loaded
std::uint64_t spill_layout_fp(bool kv_int8, bool mtp_on, std::size_t ring, std::size_t fixed, std::size_t nr, std::size_t ckpt_bytes) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::uint64_t v : {std::uint64_t(kv_int8), std::uint64_t(mtp_on), std::uint64_t(ring), std::uint64_t(fixed), std::uint64_t(nr), std::uint64_t(ckpt_bytes)}) { h ^= v; h *= 1099511628211ull; }
    return h;
}
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
}   // namespace

bool Engine::spill_write(const ParkedState* img, const std::string& path, std::uint64_t tag, int max_ckpts, SpillIo& io, std::string& error) {
    Impl& I = *impl_;
    io = SpillIo{};
    const auto t0 = std::chrono::steady_clock::now();
    platform::SpillFile f;
    bool created = false;
    hipError_t drained = hipSuccess;
    std::uint8_t* hbuf = nullptr;
    try {
        SpillStaging* S = I.spill.get();
        if (!S) throw std::runtime_error("unavailable: no spill tier (spill_configure was not called or failed)");
        // the source: a parked image (pool pages) or the live sequence (device ranges in the order of a full park)
        using Seg = ParkedState::Seg;
        std::vector<std::vector<Seg>> segs;
        std::vector<std::int32_t> hist;
        std::vector<ImageSpan> images;
        std::vector<const Impl::Ckpt*> ck_all;
        Impl::Ranges fx;
        std::size_t fixed = 0, tail = 0, dead = 0, image_bytes = 0;
        int np = 0, mtp_n = 0;
        const std::size_t nr = I.kv_layer.size() * 6;
        if (img) {
            if (img->owner != &I) throw std::runtime_error("spill_write: the image was parked by another engine");
            if (img->pages.empty() || img->n_past < 1) throw std::runtime_error("spill_write: empty image");
            segs = img->segs;
            hist = img->history;
            images = img->images;
            np = img->n_past;
            mtp_n = img->mtp_n;
            fixed = img->fixed;
            tail = img->tail;
            dead = img->dead;
            image_bytes = img->bytes;
            for (const auto& c : img->ckpts) ck_all.push_back(&c);
        } else {
            if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("nothing to spill (n_past " + std::to_string(I.n_past) + ")");
            I.settle();
            MAAVO_HIP(hipStreamSynchronize(I.stream));
            const Impl::ParkPlan P = I.park_plan(nullptr);
            fx = I.state_ranges(I.n_past);
            segs.assign(nr, {});
            std::size_t host = P.fixed;
            for (std::size_t r = 0; r < nr; ++r)
                if (P.now[r]) { segs[r].push_back({0, P.now[r], host}); host += P.now[r]; }
            hist = I.history;
            images = I.images;
            np = I.n_past;
            mtp_n = I.mtp.on ? I.mtp.n : 0;
            fixed = P.fixed;
            tail = host;
            image_bytes = P.total;
            for (const auto& c : I.ckpts) ck_all.push_back(&c);
            io.from_device = true;
        }
        // Same ascending suffix as park(). The routing anchor is not a checkpoint cutoff.
        if (max_ckpts < 0) throw std::runtime_error("negative spill checkpoint count");
        if (ck_all.size() > static_cast<std::size_t>(max_ckpts)) ck_all.erase(ck_all.begin(), ck_all.end() - max_ckpts);
        const auto& ck = ck_all;
        std::size_t nseg = 0;
        for (const auto& v : segs) nseg += v.size();
        // header (its size first: the chunk table is part of it)
        const std::size_t meta = sizeof(SpillHeader) + hist.size() * 4 + nr * 4 + nseg * 24 + ck.size() * 16 + images.size() * 24;
        std::size_t n_chunks = 0;
        {
            std::uint64_t co = 0, fb = 0;
            n_chunks = spill_chunks(0, tail, I.ckpt_bytes_one, static_cast<int>(ck.size()), co, fb).size();
        }
        const std::size_t hb = align_up(meta + n_chunks * 8, kSpillAl);
        std::uint64_t ckpt_off = 0, file_bytes = 0;
        const std::vector<SpillChunk> chunks = spill_chunks(hb, tail, I.ckpt_bytes_one, static_cast<int>(ck.size()), ckpt_off, file_bytes);
        hbuf = static_cast<std::uint8_t*>(platform::aligned_alloc(hb));
        if (!hbuf) throw std::runtime_error("spill_write: cannot allocate the header buffer");
        std::memset(hbuf, 0, hb);
        if (!platform::spill_create(path, file_bytes, f, error)) throw std::runtime_error(error);
        created = true;
        // the chunks: writer threads take them from a queue; a chunk of a parked image is written straight from its pool page, the others go through a staging slot (filled by
        // device copies of the live sequence, or a copy of a checkpoint), freed when its write is done
        std::vector<std::uint64_t> hashes(chunks.size(), 0);
        struct Job { std::size_t ci; const std::uint8_t* buf; int slot; bool ev; };
        std::mutex m;
        std::condition_variable cv;
        std::deque<Job> q;
        bool closing = false;
        bool slot_busy[kSpillSlots] = {};
        std::atomic<bool> fail{false};
        std::string ferr;
        const bool inject = S->fault.load() == 1;
        if (inject) S->fault = 0;
        std::atomic<bool> injected{false};
        const auto tio = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        auto finish = [&] {
            if (closing) return;
            {
                std::lock_guard<std::mutex> lk(m);
                closing = true;
            }
            cv.notify_all();
            for (auto& t : th) t.join();
            // Includes DMA submitted before a failed event record or queue insertion.
            if (!img) drained = hipStreamSynchronize(I.stream);
        };
        struct WriterGuard {
            decltype(finish)& close;
            ~WriterGuard() { close(); }
        };
        std::exception_ptr worker_error;
        WriterGuard guard{finish};
        for (int t = 0; t < S->threads; ++t)
            th.emplace_back([&] { try {
                for (;;) {
                    Job j;
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cv.wait(lk, [&] { return !q.empty() || closing; });
                        if (q.empty()) return;
                        j = q.front();
                        q.pop_front();
                    }
                    std::string e;
                    bool ok = true;
                    if (j.ev && hipEventSynchronize(S->ev[j.slot]) != hipSuccess) { ok = false; e = "hipEventSynchronize failed"; }
                    if (ok && !fail) {
                        hashes[j.ci] = spill_hash(j.buf, chunks[j.ci].len);
                        if (inject && !injected.exchange(true)) { ok = false; e = "pwrite: No space left on device (injected by debug_spill_fault)"; }
                        else ok = platform::spill_pwrite(f, chunks[j.ci].file_off, j.buf, chunks[j.ci].len, e);
                    }
                    std::lock_guard<std::mutex> lk(m);
                    if (!ok && !fail.exchange(true)) ferr = e;
                    if (j.slot >= 0) slot_busy[j.slot] = false;
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(m);
                if (!fail.exchange(true)) worker_error = std::current_exception();
                cv.notify_all();
            } });
        // device ranges of the live stream, in stream order
        struct Span { std::size_t host; std::uint8_t* dev; std::size_t len; };
        std::vector<Span> spans;
        if (!img) {
            std::size_t h = 0;
            for (const auto& r : fx) { spans.push_back({h, r.first, r.second}); h += r.second; }
            for (std::size_t r = 0; r < nr; ++r)
                for (const auto& g : segs[r]) spans.push_back({g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len});
        }
        int next_slot = 0;
        for (std::size_t ci = 0; ci < chunks.size() && !fail; ++ci) {
            const SpillChunk& c = chunks[ci];
            Job j{ci, nullptr, -1, false};
            if (c.stream >= 0 && img) {
                j.buf = img->pages.at(static_cast<std::size_t>(c.stream));
            } else {
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return !slot_busy[next_slot] || fail; });
                    if (fail) break;
                    slot_busy[next_slot] = true;
                }
                j.slot = next_slot;
                std::uint8_t* buf = S->slot[next_slot];
                next_slot = (next_slot + 1) % kSpillSlots;
                if (c.stream >= 0) {
                    const std::size_t a = static_cast<std::size_t>(c.stream) * kSpillChunk, b = a + c.valid;
                    for (const Span& s : spans) {
                        const std::size_t lo = std::max(a, s.host), hi = std::min(b, s.host + s.len);
                        if (lo < hi) MAAVO_HIP(hipMemcpyAsync(buf + (lo - a), s.dev + (lo - s.host), hi - lo, hipMemcpyDeviceToHost, I.stream));
                    }
                    if (S->fault.load() == 4) {
                        S->fault = 0;
                        throw std::runtime_error("spill producer failure after DMA submission (injected)");
                    }
                    MAAVO_HIP(hipEventRecord(S->ev[j.slot], I.stream));
                    j.ev = true;
                } else {
                    std::memcpy(buf, ck[static_cast<std::size_t>(c.ckpt)]->blob.get() + c.ck_off, c.valid);
                    if (c.len > c.valid) std::memset(buf + c.valid, 0, c.len - c.valid);
                }
                j.buf = buf;
            }
            std::lock_guard<std::mutex> lk(m);
            q.push_back(j);
            cv.notify_all();
        }
        finish();
        MAAVO_HIP(drained);
        if (worker_error) std::rethrow_exception(worker_error);
        if (fail) throw std::runtime_error(ferr);
        // the header, last
        SpillHeader h{};
        std::memcpy(h.magic, kSpillMagic, 8);
        h.version = kSpillVersion;
        h.dirty_tail = img ? img->dirty_tail : I.tail_dirty();
        h.n_images = images.size();
        h.n_past = static_cast<std::uint32_t>(np);
        h.mtp_n = static_cast<std::uint32_t>(mtp_n);
        h.n_hist = static_cast<std::uint32_t>(hist.size());
        h.n_regions = static_cast<std::uint32_t>(nr);
        h.n_segs = static_cast<std::uint32_t>(nseg);
        h.n_ckpt = static_cast<std::uint32_t>(ck.size());
        h.n_chunks = static_cast<std::uint32_t>(chunks.size());
        h.build = spill_build_id();
        h.model_fp = I.state_fingerprint();
        h.layout_fp = spill_layout_fp(I.opt.kv_int8, I.mtp.on, I.ring_n(), fixed, nr, I.ckpt_bytes_one);
        h.tag = tag;
        h.header_bytes = hb;
        h.tail = tail;
        h.image_bytes = image_bytes;
        h.fixed = fixed;
        h.dead = dead;
        h.ckpt_bytes = I.ckpt_bytes_one;
        h.ckpt_off = ckpt_off;
        h.file_bytes = file_bytes;
        std::uint8_t* w = hbuf + sizeof(SpillHeader);
        auto put = [&](const void* p, std::size_t n) { std::memcpy(w, p, n); w += n; };
        put(hist.data(), hist.size() * 4);
        for (const auto& v : segs) { const std::uint32_t n = static_cast<std::uint32_t>(v.size()); put(&n, 4); }
        for (const auto& v : segs) for (const auto& g : v) { const std::uint64_t x[3] = {g.dev_off, g.len, g.host_off}; put(x, 24); }
        for (const auto* c : ck) { const std::uint64_t x[2] = {static_cast<std::uint64_t>(c->pos), c->hash}; put(x, 16); }
        for (const ImageSpan& s : images) { const std::uint64_t x[3] = {static_cast<std::uint64_t>(s.first), static_cast<std::uint64_t>(s.nx) << 32 | static_cast<std::uint32_t>(s.ny), s.hash}; put(x, 24); }
        put(hashes.data(), hashes.size() * 8);
        std::memcpy(hbuf, &h, sizeof h);
        h.header_hash = spill_hash(hbuf, hb);
        std::memcpy(hbuf, &h, sizeof h);
        if (!platform::spill_pwrite(f, 0, hbuf, hb, error)) throw std::runtime_error(error);
        io.io_ms = ms_since(tio);
        platform::spill_close(f);
        platform::aligned_free(hbuf);
        io.bytes = file_bytes;
        io.image_bytes = image_bytes;
        io.n_past = np;
        io.n_ckpt = static_cast<int>(ck.size());
        io.ms = ms_since(t0);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        platform::spill_close(f);
        if (hbuf) platform::aligned_free(hbuf);
        std::string e2;
        if (drained != hipSuccess) error += std::string("; spill drain: ") + hipGetErrorString(drained);
        if (created && !platform::spill_remove(path, e2)) error += "; partial file cleanup: " + e2;
        io.ms = ms_since(t0);
        return false;
    }
}

struct Engine::SpillRestore {
    Impl* I = nullptr;
    SpillStaging* S = nullptr;
    platform::SpillFile f;
    SpillHeader h{};
    std::vector<std::int32_t> hist;
    std::vector<ImageSpan> images;
    std::vector<std::vector<ParkedState::Seg>> segs;
    std::vector<std::pair<int, std::uint64_t>> ck;   // pos, hash
    std::vector<std::uint64_t> hashes;
    std::vector<SpillChunk> chunks;
    std::vector<int> slot_of, prev_of;               // per chunk: staging slot (-1: a pool page) and the chunk that used the slot before (-1: none)
    bool into_pool = false;
    std::shared_ptr<ParkPool> pool;
    std::vector<std::uint8_t*> pages;                // into_pool: the image's pages (given back unless handed over)
    std::mutex m;
    std::condition_variable cv;
    std::vector<int> state;                          // 0 pending, 1 read and checked, 2 failed
    std::vector<char> issued, ev_used;
    std::string ferr;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> th;
    int fault = 0;
    std::chrono::steady_clock::time_point t_begin, t_io0, t_io1;
    std::mutex tm;
    double alloc_ms = 0;
    std::uint8_t* buf_of(std::size_t ci) const {
        return slot_of[ci] < 0 ? pages.at(static_cast<std::size_t>(chunks[ci].stream)) : S->slot[Engine::kSpillSlots + slot_of[ci]];
    }
    void reader() {
        for (;;) {
            const std::size_t ci = next++;
            if (ci >= chunks.size() || stop) return;
            std::string e;
            bool ok = true;
            if (prev_of[ci] >= 0) {   // the slot is free once the previous chunk's device copies are done
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return issued[static_cast<std::size_t>(prev_of[ci])] || stop; });
                if (stop) return;
                const bool ev = ev_used[static_cast<std::size_t>(prev_of[ci])];
                lk.unlock();
                if (ev && hipEventSynchronize(S->ev[Engine::kSpillSlots + slot_of[ci]]) != hipSuccess) { ok = false; e = "hipEventSynchronize failed"; }
            }
            std::uint8_t* buf = buf_of(ci);
            if (ok) {
                if (fault == 2 && ci == 0) { ok = false; e = "pread: Input/output error (injected by debug_spill_fault)"; }
                else ok = platform::spill_pread(f, chunks[ci].file_off, buf, chunks[ci].len, e);
            }
            {
                std::lock_guard<std::mutex> lk(tm);
                t_io1 = std::chrono::steady_clock::now();
            }
            if (ok) {
                if (fault == 3 && ci == 0) buf[100] ^= 0x5A;
                if (spill_hash(buf, chunks[ci].len) != hashes[ci]) { ok = false; e = "checksum mismatch in chunk " + std::to_string(ci) + " (file offset " + std::to_string(chunks[ci].file_off) + ")"; }
            }
            std::lock_guard<std::mutex> lk(m);
            state[ci] = ok ? 1 : 2;
            if (!ok && ferr.empty()) ferr = e;
            cv.notify_all();
        }
    }
    void halt() {
        stop = true;
        { std::lock_guard<std::mutex> lk(m); cv.notify_all(); }
        for (auto& t : th) t.join();
        th.clear();
        platform::spill_close(f);
        if (pool && !pages.empty()) pool->give(pages);
    }
    ~SpillRestore() { halt(); }
};

Engine::SpillRestorePtr Engine::spill_restore_begin(const std::string& path, std::uint64_t tag, bool into_pool, std::string& error) {
    Impl& I = *impl_;
    auto del = [](SpillRestore* p) { delete p; };
    SpillRestorePtr job(nullptr, del);
    std::uint8_t* hbuf = nullptr;
    try {
        if (!I.spill) throw std::runtime_error("unavailable: no spill tier (spill_configure was not called or failed)");
        job.reset(new SpillRestore());
        SpillRestore& J = *job;
        J.I = &I;
        J.S = I.spill.get();
        J.t_begin = std::chrono::steady_clock::now();
        J.fault = J.S->fault.exchange(0);
        if (J.fault == 1 || J.fault == 4) J.S->fault = J.fault;   // a write fault waits for the next write
        std::uint64_t fsize = 0;
        if (!platform::spill_open_read(path, J.f, fsize, error)) throw std::runtime_error(error);
        // header: the first 4 KiB, then the rest
        hbuf = static_cast<std::uint8_t*>(platform::aligned_alloc(kSpillAl));
        if (!hbuf) throw std::runtime_error("cannot allocate the header buffer");
        if (!platform::spill_pread(J.f, 0, hbuf, kSpillAl, error)) throw std::runtime_error(error);
        std::memcpy(&J.h, hbuf, sizeof J.h);
        const SpillHeader& h = J.h;
        auto stale = [&](const std::string& why) { return std::runtime_error("stale spill file (" + why + ")"); };
        if (std::memcmp(h.magic, kSpillMagic, 8) != 0) throw stale("not a spill file");
        if (h.version != kSpillVersion) throw stale("format version " + std::to_string(h.version) + ", this build reads " + std::to_string(kSpillVersion));
        if (h.build != spill_build_id()) throw stale("written by another build");
        if (h.model_fp != I.state_fingerprint()) throw stale("written for another model");
        const std::size_t nr = I.kv_layer.size() * 6;
        if (h.layout_fp != spill_layout_fp(I.opt.kv_int8, I.mtp.on, I.ring_n(), h.fixed, nr, I.ckpt_bytes_one) || h.n_regions != nr) throw stale("written with another KV / MTP / ring layout");
        if (h.tag != tag) throw stale("tag " + std::to_string(h.tag) + ", expected " + std::to_string(tag) + ": another session's file");
        if (h.file_bytes != fsize || h.header_bytes < kSpillAl || h.header_bytes % kSpillAl || h.header_bytes > fsize) throw stale("size " + std::to_string(fsize) + " does not match the header");
        if (h.n_past < 1 || h.n_hist != h.n_past || h.n_past > static_cast<std::uint32_t>(I.opt.max_ctx)) throw stale("n_past " + std::to_string(h.n_past));
        if (h.header_bytes > kSpillAl) {
            std::uint8_t* big = static_cast<std::uint8_t*>(platform::aligned_alloc(h.header_bytes));
            if (!big) throw std::runtime_error("cannot allocate the header buffer");
            std::memcpy(big, hbuf, kSpillAl);
            platform::aligned_free(hbuf);
            hbuf = big;
            if (!platform::spill_pread(J.f, kSpillAl, hbuf + kSpillAl, h.header_bytes - kSpillAl, error)) throw std::runtime_error(error);
        }
        {
            SpillHeader z = h;
            z.header_hash = 0;
            std::memcpy(hbuf, &z, sizeof z);
            if (spill_hash(hbuf, h.header_bytes) != h.header_hash) throw std::runtime_error("checksum mismatch in the spill file header");
        }
        if (h.n_images > h.n_past) throw stale("image table");
        const std::size_t meta = sizeof(SpillHeader) + std::size_t(h.n_hist) * 4 + nr * 4 + std::size_t(h.n_segs) * 24 + std::size_t(h.n_ckpt) * 16 + h.n_images * 24 + std::size_t(h.n_chunks) * 8;
        if (meta > h.header_bytes) throw stale("header tables larger than the header");
        const std::uint8_t* rp = hbuf + sizeof(SpillHeader);
        auto get = [&](void* p, std::size_t n) { std::memcpy(p, rp, n); rp += n; };
        J.hist.resize(h.n_hist);
        get(J.hist.data(), J.hist.size() * 4);
        std::vector<std::uint32_t> cnt(nr);
        get(cnt.data(), nr * 4);
        J.segs.assign(nr, {});
        std::size_t nseg = 0;
        for (std::size_t r = 0; r < nr; ++r) {
            nseg += cnt[r];
            if (nseg > h.n_segs) throw stale("segment table");
            for (std::uint32_t k = 0; k < cnt[r]; ++k) {
                std::uint64_t x[3];
                get(x, 24);
                if (x[2] + x[1] > h.tail) throw stale("segment beyond the stream");
                J.segs[r].push_back({x[0], x[1], x[2]});
            }
        }
        if (nseg != h.n_segs) throw stale("segment count");
        for (std::uint32_t k = 0; k < h.n_ckpt; ++k) {
            std::uint64_t x[2];
            get(x, 16);
            if (x[0] < 1 || x[0] > h.n_past || x[1] != Impl::fnv(J.hist.data(), static_cast<int>(x[0]))) throw stale("checkpoint " + std::to_string(k) + " does not belong to the history");
            J.ck.emplace_back(static_cast<int>(x[0]), x[1]);
        }
        for (std::uint64_t k = 0; k < h.n_images; ++k) {
            std::uint64_t x[3];
            get(x, 24);
            J.images.push_back({static_cast<int>(x[0]), static_cast<int>(x[1] >> 32), static_cast<int>(x[1] & 0xFFFFFFFFu), x[2]});
        }
        for (int p = 0; p < static_cast<int>(h.n_hist); ++p)
            if (!image_token_fits(J.images, p, J.hist[p])) throw stale("the images do not belong to the history");
        J.hashes.resize(h.n_chunks);
        get(J.hashes.data(), J.hashes.size() * 8);
        std::uint64_t co = 0, fb = 0;
        J.chunks = spill_chunks(h.header_bytes, h.tail, h.ckpt_bytes, static_cast<int>(h.n_ckpt), co, fb);
        if (J.chunks.size() != h.n_chunks || co != h.ckpt_off || fb != h.file_bytes) throw stale("chunk table");
        platform::aligned_free(hbuf);
        hbuf = nullptr;
        // destination: new pool pages for the stream when asked and the pool has room, staging slots otherwise (and for the checkpoints)
        const std::size_t n_stream = (h.tail + kSpillChunk - 1) / kSpillChunk;
        if (into_pool && I.park_pool && I.park_pool->can_take() >= n_stream * kSpillChunk) {
            J.pages = I.park_pool->take(n_stream * kSpillChunk, J.alloc_ms);
            J.pool = I.park_pool;
            J.into_pool = true;
        }
        J.slot_of.assign(J.chunks.size(), -1);
        J.prev_of.assign(J.chunks.size(), -1);
        int ring = 0;
        std::vector<int> last(kSpillSlots, -1);
        for (std::size_t ci = 0; ci < J.chunks.size(); ++ci) {
            if (J.into_pool && J.chunks[ci].stream >= 0) continue;
            const int s = ring++ % kSpillSlots;
            J.slot_of[ci] = s;
            J.prev_of[ci] = last[static_cast<std::size_t>(s)];
            last[static_cast<std::size_t>(s)] = static_cast<int>(ci);
        }
        J.state.assign(J.chunks.size(), 0);
        J.issued.assign(J.chunks.size(), 0);
        J.ev_used.assign(J.chunks.size(), 0);
        J.t_io0 = J.t_io1 = std::chrono::steady_clock::now();
        for (int t = 0; t < J.S->threads; ++t) J.th.emplace_back([&J] { J.reader(); });
        return job;
    } catch (const std::exception& e) {
        error = e.what();
        if (hbuf) platform::aligned_free(hbuf);
        return SpillRestorePtr(nullptr, del);
    }
}

bool Engine::spill_restore_finish(SpillRestorePtr job, ParkedPtr& image, SpillIo& io, std::string& error) {
    Impl& I = *impl_;
    io = SpillIo{};
    image.reset();
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (!job) throw std::logic_error("spill_restore_finish: no job");
        SpillRestore& J = *job;
        if (J.I != &I) throw std::logic_error("spill_restore_finish: the job belongs to another engine");
        const SpillHeader& h = J.h;
        io.begin_ms = std::chrono::duration<double, std::milli>(t0 - J.t_begin).count();
        I.reset_state();
        I.kv_ensure(static_cast<int>(h.n_past) + 1);
        io.kv_ms = ms_since(t0);
        // device ranges in stream order: the fixed part, then every segment
        struct Span { std::size_t host; std::uint8_t* dev; std::size_t len; };
        std::vector<Span> spans;
        std::size_t hpos = 0, live = 0;
        for (const auto& [dev, n] : I.state_ranges(static_cast<int>(h.n_past))) { spans.push_back({hpos, dev, n}); hpos += n; }
        if (hpos != h.fixed) throw std::logic_error("spill restore: image layout mismatch (fixed part)");
        live = hpos;
        for (std::size_t r = 0; r < J.segs.size(); ++r) {
            std::size_t have = 0;
            for (const auto& g : J.segs[r]) { spans.push_back({g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len}); have += g.len; }
            if (have != I.park_kv_bytes(r, static_cast<int>(h.n_past), static_cast<int>(h.mtp_n))) throw std::logic_error("spill restore: image layout mismatch (region " + std::to_string(r) + ")");
            live += have;
        }
        if (live != h.image_bytes) throw std::logic_error("spill restore: image size mismatch");
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.host < b.host; });
        std::vector<Impl::Ckpt> cks(J.ck.size());
        for (std::size_t j = 0; j < cks.size(); ++j) {
            cks[j].pos = J.ck[j].first;
            cks[j].hash = J.ck[j].second;
            if (!I.blob_pool.empty()) { cks[j].blob = std::move(I.blob_pool.back()); I.blob_pool.pop_back(); }
            else cks[j].blob = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[I.ckpt_bytes_one]);
        }
        std::size_t sp = 0;   // first span that can still overlap the next stream chunk
        for (std::size_t ci = 0; ci < J.chunks.size(); ++ci) {
            const SpillChunk& c = J.chunks[ci];
            {
                const auto tw = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> lk(J.m);
                J.cv.wait(lk, [&] { return J.state[ci] != 0; });
                io.wait_ms += ms_since(tw);
                if (J.state[ci] == 2) throw std::runtime_error(J.ferr.empty() ? std::string("spill read failed") : J.ferr);
            }
            std::uint8_t* buf = J.buf_of(ci);
            bool ev = false;
            if (c.stream >= 0) {
                const std::size_t a = static_cast<std::size_t>(c.stream) * kSpillChunk, b = a + c.valid;
                while (sp < spans.size() && spans[sp].host + spans[sp].len <= a) ++sp;
                for (std::size_t k = sp; k < spans.size() && spans[k].host < b; ++k) {
                    const Span& s = spans[k];
                    const std::size_t lo = std::max(a, s.host), hi = std::min(b, s.host + s.len);
                    if (lo < hi) MAAVO_HIP(hipMemcpyAsync(s.dev + (lo - s.host), buf + (lo - a), hi - lo, hipMemcpyHostToDevice, I.stream));
                }
                if (J.slot_of[ci] >= 0) { MAAVO_HIP(hipEventRecord(J.S->ev[kSpillSlots + J.slot_of[ci]], I.stream)); ev = true; }
            } else {
                std::memcpy(cks[static_cast<std::size_t>(c.ckpt)].blob.get() + c.ck_off, buf, c.valid);
            }
            std::lock_guard<std::mutex> lk(J.m);
            J.ev_used[ci] = ev;
            J.issued[ci] = 1;
            J.cv.notify_all();
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        for (auto& t : J.th) t.join();
        J.th.clear();
        io.io_ms = std::chrono::duration<double, std::milli>(J.t_io1 - J.t_io0).count();
        // the sequence is live (as after unpark)
        I.n_past = static_cast<int>(h.n_past);
        I.rec.rebase(I.n_past);
        I.history = J.hist;
        I.images = J.images;
        if (h.dirty_tail) { I.tail_pos = I.n_past; I.tail_hash = Impl::fnv(I.history.data(), I.n_past); }
        if (I.mtp.on) I.mtp.n = static_cast<int>(h.mtp_n);
        I.win_start = I.n_past;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        for (auto& c : cks) I.ckpts.push_back(std::move(c));
        I.blob_pool_trim();
        if (J.into_pool) {
            auto st = std::make_shared<ParkedState>();
            st->pool = J.pool;
            st->pages = std::move(J.pages);
            J.pages.clear();
            st->bytes = h.image_bytes;
            st->fixed = h.fixed;
            st->tail = h.tail;
            st->dead = h.dead;
            st->segs = std::move(J.segs);
            st->uid = g_park_uid++;
            st->history = I.history;
            st->images = I.images;
            st->dirty_tail = I.tail_dirty();
            st->n_past = I.n_past;
            st->mtp_n = static_cast<int>(h.mtp_n);
            st->owner = &I;
            I.link_uid = st->uid;
            I.lw_np = st->n_past;
            I.lw_mtp = st->mtp_n;
            image = std::move(st);
            io.into_pool = true;
        }
        io.bytes = h.file_bytes;
        io.image_bytes = h.image_bytes;
        io.n_past = I.n_past;
        io.n_ckpt = static_cast<int>(J.ck.size());
        io.ms = io.begin_ms + ms_since(t0);
        J.halt();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        if (job) job->halt();
        try { I.reset_state(); } catch (...) {}
        io.ms = ms_since(t0);
        return false;
    }
}

// ---- M10.3: multi-session window ------------------------------------------------------------------------------------------------------------------------------------
// Descriptor slot 0 is the live sequence: its recurrent state is the engine's (kRing slots) and its KV view is flat (the per-layer regions, row = position). Slots 1..S are the
// secondaries: recurrent states with R slots in ms.rings, KV in pages of the pool. A page is [K 1024 rows | V 1024 rows | idx 1024 x 256 B | pooled 256 x 256 B] (rows of 512 x esz bytes;
// the page size is a whole number of rows), the int8 scales of a K / V row live in two side arrays indexed by the row's pool-wide index (decode_params.h, PKv).
void Engine::Impl::ms_setup(int S, int R, std::size_t pool_bytes) {
    using namespace maavo_pk;
    const int n_bind = static_cast<int>(layers.size());
    const bool i8 = opt.kv_int8 != 0;
    const std::size_t esz = i8 ? 1 : 2;
    ms.rowb = 512 * esz;
    ms.page_bytes = 2048 * ms.rowb + std::size_t(kMsPage) * 256 + std::size_t(kMsPage / 4) * 256;
    ms.page_bytes = (ms.page_bytes + ms.rowb - 1) / ms.rowb * ms.rowb;
    ms.npages = static_cast<int>(pool_bytes / ms.page_bytes);
    if (ms.npages < 1) throw std::runtime_error("unavailable: ms_configure: the pool holds no page (" + std::to_string(ms.page_bytes) + " bytes per page)");
    ms.nq = static_cast<int>(kv_layer.size());
    ms.maxpg = (opt.max_ctx + kMsPage - 1) / kMsPage;
    const std::size_t rec_bytes = Recurrent::bytes(rec.blocks(), R, true);   // of a session
    ms.ring_bytes = S * rec_bytes;
    const std::size_t mK = ms.page_bytes / ms.rowb;
    std::size_t free_b = 0, tot = 0;
    gpu::vram_info(free_b, tot);
    const std::size_t need = ms.ring_bytes + std::size_t(ms.npages) * ms.page_bytes + (i8 ? std::size_t(ms.npages) * mK * 8 : 0) + (64ull << 20);
    if (need > free_b)
        throw std::runtime_error("unavailable: ms_configure needs " + std::to_string(need >> 20) + " MiB of VRAM (rings " + std::to_string(ms.ring_bytes >> 20) + " MiB, pool " +
                                 std::to_string((std::size_t(ms.npages) * ms.page_bytes) >> 20) + " MiB), " + std::to_string(free_b >> 20) + " MiB free");
    for (int n = 1; n <= kWMax; ++n)
        if (!ms.window[n - 1]) ms.window[n - 1] = std::make_unique<DecodeObject>("decode_window_ms" + std::to_string(n), "decode_window_ms", trunk.g);
    ms.rings.alloc(ms.ring_bytes);
    MAAVO_HIP(hipMemset(ms.rings.data(), 0, ms.ring_bytes));
    ms.pool.alloc(std::size_t(ms.npages) * ms.page_bytes);
    MAAVO_HIP(hipMemset(ms.pool.data(), 0, ms.pool.size()));
    if (i8) {
        ms.scales.alloc(std::size_t(ms.npages) * mK * 8);   // Ks then Vs: [rows][2] F16 each
        MAAVO_HIP(hipMemset(ms.scales.data(), 0, ms.scales.size()));
    } else {
        ms.scales.release();
    }
    ms.pt_host.assign(std::size_t(kMsSlots) * ms.nq * ms.maxpg, 0);
    ms.pt.alloc(ms.pt_host.size() * 4);
    MAAVO_HIP(hipMemset(ms.pt.data(), 0, ms.pt.size()));
    ms.hprev.alloc(std::size_t(kMsSlots) * HD * 4);
    MAAVO_HIP(hipMemset(ms.hprev.data(), 0, ms.hprev.size()));
    ms.desc.alloc(sizeof(PSessDesc) * kMsSlots + sizeof(PState) * std::size_t(kMsSlots) * n_bind);
    ms.free_pages.clear();
    for (int p = ms.npages - 1; p >= 0; --p) ms.free_pages.push_back(p);
    ms.sess.assign(kMsSlots, MsSess{});
    for (MsSess& m : ms.sess) m.pages.assign(ms.nq, {});
    for (int s = 1; s <= S; ++s) ms.sess[s].rec.place(ms.rings.as<std::uint8_t>() + (s - 1) * rec_bytes, rec.blocks(), R, true);
    ms.S = S;
    ms.R = R;
    ms.on = true;
    ms_desc_upload();
    if (opt.verbose)
        std::fprintf(stderr, "engine: multi-session window: %d secondaries, ring %d (%.1f MiB), page pool %d pages of %zu B (%.1f MiB, %s KV)\n", S, R, ms.ring_bytes / 1048576.0, ms.npages,
                     ms.page_bytes, std::size_t(ms.npages) * ms.page_bytes / 1048576.0, i8 ? "int8" : "F16");
}
void Engine::Impl::ms_desc_upload() {
    using namespace maavo_pk;
    const int n_bind = static_cast<int>(layers.size());
    std::vector<std::uint8_t> blob(ms.desc.size(), 0);
    PSessDesc* d = reinterpret_cast<PSessDesc*>(blob.data());
    PState* sl = reinterpret_cast<PState*>(blob.data() + sizeof(PSessDesc) * kMsSlots);
    PState* sl_dev = reinterpret_cast<PState*>(ms.desc.as<std::uint8_t>() + sizeof(PSessDesc) * kMsSlots);
    std::uint8_t* pool = ms.pool.as<std::uint8_t>();
    const std::size_t mK = ms.page_bytes / ms.rowb, mI = ms.page_bytes / 256;
    for (int s = 0; s <= ms.S; ++s) {
        const Recurrent& r = s == 0 ? rec : ms.sess[s].rec;
        d[s].R = s == 0 ? kRing : ms.R;
        d[s].ple_hist = r.history();
        d[s].L = sl_dev + std::size_t(s) * n_bind;
        int qi = 0;
        for (int il = 0; il < n_bind; ++il) {
            const LayerW& Lw = layers[il];
            PState& e = sl[std::size_t(s) * n_bind + il];
            if (Lw.gdn) {
                e = r.of_block(Lw.gdn_index);
                continue;
            }
            PKv& v = e.kv;
            if (s == 0) {
                v = flat_kv(Lw);
            } else {
                v.pt = ms.pt.as<int>() + (std::size_t(s) * ms.nq + qi) * ms.maxpg;
                v.K = pool;
                v.V = pool + 1024 * ms.rowb;
                v.idx = reinterpret_cast<std::uint16_t*>(pool + 2048 * ms.rowb);
                v.pooled = reinterpret_cast<std::uint16_t*>(pool + 2048 * ms.rowb + std::size_t(kMsPage) * 256);
                if (ms.scales.data()) {
                    v.Ks = ms.scales.as<std::uint16_t>();
                    v.Vs = ms.scales.as<std::uint16_t>() + std::size_t(ms.npages) * mK * 2;
                }
                v.mK = static_cast<int>(mK);
                v.mI = static_cast<int>(mI);
                v.mP = static_cast<int>(mI);
            }
            ++qi;
        }
    }
    MAAVO_HIP(hipMemcpy(ms.desc.data(), blob.data(), blob.size(), hipMemcpyHostToDevice));
}
int Engine::ms_append_pages(int sid, int n) const {
    return impl_->ms_append_pages(sid, n);
}

int Engine::Impl::ms_append_pages(int sid, int n) const {
    if (!ms.on || sid < 0 || sid > ms.S || (sid && !ms.sess[sid].used))
        throw std::runtime_error("eval_ms: invalid session");
    const int start = sid ? ms.sess[sid].n_past : n_past;
    if (n < 1 || n > opt.max_ctx - start) throw std::runtime_error("eval_ms: run exceeds max_ctx " + std::to_string(opt.max_ctx));
    if (!sid) return 0;
    const int want = (start + n + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
    int pages = 0;
    for (int qi = 0; qi < ms.nq; ++qi)
        if (kv_layer[qi] != static_cast<int>(cfg.n_layer))
            pages += std::max(0, want - static_cast<int>(ms.sess[sid].pages[qi].size()));
    return pages;
}

// pages of KV layer qi of session sid for positions [0, npos): taken from the free list and zeroed (the attention pads a tile with a written cell, but nothing reads stale bytes this way)
void Engine::Impl::ms_pages_ensure(int sid, int qi, int npos) {
    std::vector<int>& pg = ms.sess[sid].pages[qi];
    const int want = (npos + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
    if (want > ms.maxpg) throw std::runtime_error("positions up to " + std::to_string(npos - 1) + " exceed max_ctx " + std::to_string(opt.max_ctx));
    while (static_cast<int>(pg.size()) < want) {
        if (ms.free_pages.empty())
            throw std::runtime_error("unavailable: the multi-session page pool is full (" + std::to_string(ms.npages) + " pages of " + std::to_string(ms.page_bytes) + " bytes)");
        const int p = ms.free_pages.back();
        dev_zero(ms.pool.as<std::uint8_t>() + std::size_t(p) * ms.page_bytes, ms.page_bytes);
        if (ms.scales.data()) {
            const std::size_t mK = ms.page_bytes / ms.rowb;
            MAAVO_HIP(hipMemsetAsync(ms.scales.as<std::uint16_t>() + std::size_t(p) * mK * 2, 0, mK * 4, stream));
            MAAVO_HIP(hipMemsetAsync(ms.scales.as<std::uint16_t>() + (std::size_t(ms.npages) + std::size_t(p)) * mK * 2, 0, mK * 4, stream));
        }
        pg.push_back(p);
        ms.free_pages.pop_back();
        ms.pt_host[(std::size_t(sid) * ms.nq + qi) * ms.maxpg + pg.size() - 1] = p;
        ms.sess[sid].pt_dirty = true;
    }
}
void Engine::Impl::ms_pt_upload(int sid) {
    const std::size_t off = std::size_t(sid) * ms.nq * ms.maxpg;
    MAAVO_HIP(hipMemcpy(ms.pt.as<int>() + off, ms.pt_host.data() + off, std::size_t(ms.nq) * ms.maxpg * 4, hipMemcpyHostToDevice));
    ms.sess[sid].pt_dirty = false;
}
void Engine::Impl::ms_free_pages(int sid) {
    MsSess& m = ms.sess[sid];
    for (std::vector<int>& pg : m.pages) {
        for (int p : pg) ms.free_pages.push_back(p);
        pg.clear();
    }
    std::fill(ms.pt_host.begin() + std::ptrdiff_t(sid) * ms.nq * ms.maxpg, ms.pt_host.begin() + std::ptrdiff_t(sid + 1) * ms.nq * ms.maxpg, 0);
}
// rows [0, rows) of KV layer qi between the live sequence's flat regions and the pages of session sid (async on the stream; the caller syncs). Pooled keys: the complete blocks only.
void Engine::Impl::ms_copy_kv(int sid, int qi, int rows, bool to_sess) {
    using namespace maavo_pk;
    const LayerW& Lw = layers[kv_layer[qi]];
    const std::vector<int>& pg = ms.sess[sid].pages[qi];
    const std::size_t mK = ms.page_bytes / ms.rowb;
    auto cp = [&](void* flat, std::uint8_t* paged, std::size_t n) {
        if (n == 0) return;
        if (to_sess) MAAVO_HIP(hipMemcpyAsync(paged, flat, n, hipMemcpyDeviceToDevice, stream));
        else MAAVO_HIP(hipMemcpyAsync(flat, paged, n, hipMemcpyDeviceToDevice, stream));
    };
    for (int k = 0; k * kMsPage < rows; ++k) {
        if (k >= static_cast<int>(pg.size())) throw std::logic_error("ms_copy_kv: page missing");
        const int r0 = k * kMsPage, nr = std::min(kMsPage, rows - r0);
        std::uint8_t* P = ms.pool.as<std::uint8_t>() + std::size_t(pg[k]) * ms.page_bytes;
        cp(reinterpret_cast<std::uint8_t*>(Lw.Kc) + std::size_t(r0) * ms.rowb, P, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.Vc) + std::size_t(r0) * ms.rowb, P + 1024 * ms.rowb, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.idxraw) + std::size_t(r0) * 256, P + 2048 * ms.rowb, std::size_t(nr) * 256);
        const int b0 = r0 / 4, b1 = (r0 + nr) / 4;   // complete pooled blocks of this page
        cp(reinterpret_cast<std::uint8_t*>(Lw.pooled) + std::size_t(b0) * 256, P + 2048 * ms.rowb + std::size_t(kMsPage) * 256, std::size_t(b1 - b0) * 256);
        if (ms.scales.data()) {
            std::uint8_t* ks = ms.scales.as<std::uint8_t>() + std::size_t(pg[k]) * mK * 4;
            std::uint8_t* vs = ms.scales.as<std::uint8_t>() + (std::size_t(ms.npages) * mK + std::size_t(pg[k]) * mK) * 4;
            cp(reinterpret_cast<std::uint8_t*>(Lw.Ks) + std::size_t(r0) * 4, ks, std::size_t(nr) * 4);
            cp(reinterpret_cast<std::uint8_t*>(Lw.Vs) + std::size_t(r0) * 4, vs, std::size_t(nr) * 4);
        }
    }
}

bool Engine::ms_configure(int sessions, int ring, std::size_t pool_bytes, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: the multi-session window needs the window exec mode");
        if (sessions < 1 || sessions >= maavo_pk::kMsSlots) throw std::runtime_error("ms_configure: sessions 1.." + std::to_string(maavo_pk::kMsSlots - 1));
        if (ring < 2 || ring > maavo_pk::kRing) throw std::runtime_error("ms_configure: ring 2.." + std::to_string(maavo_pk::kRing));
        if (I.ms.on && I.ms.S == sessions && I.ms.R == ring && std::size_t(I.ms.npages) * I.ms.page_bytes == pool_bytes / I.ms.page_bytes * I.ms.page_bytes) return true;
        if (I.ms.on)
            for (int s = 1; s <= I.ms.S; ++s)
                if (I.ms.sess[s].used) throw std::runtime_error("ms_configure: secondary " + std::to_string(s) + " is in use (ms_drop it first)");
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.ms.on = false;
        I.ms.rings.release(); I.ms.pool.release(); I.ms.scales.release();
        I.ms_setup(sessions, ring, pool_bytes);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

void Engine::ms_release() {
    Impl& I = *impl_;
    if (!I.ms.on) return;
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    for (int s = 1; s <= I.ms.S; ++s) I.ms.sess[s] = Impl::MsSess{};
    I.ms.on = false;
    I.ms.rings.release(); I.ms.pool.release(); I.ms.scales.release(); I.ms.pt.release(); I.ms.desc.release(); I.ms.hprev.release();
    I.ms.free_pages.clear();
    I.ms.npages = 0;
    I.ms.S = 0;
    I.ms.R = 0;
}

Engine::MsInfo Engine::ms_info() const {
    const Impl& I = *impl_;
    MsInfo r;
    r.on = I.ms.on;
    r.sessions = I.ms.S;
    r.ring = I.ms.R;
    r.page_bytes = I.ms.page_bytes;
    r.ring_bytes = I.ms.ring_bytes;
    r.pool_bytes = std::size_t(I.ms.npages) * I.ms.page_bytes;
    r.pages = I.ms.npages;
    r.pages_free = static_cast<int>(I.ms.free_pages.size());
    r.int8 = I.opt.kv_int8 != 0;
    r.passes = I.ms.passes;
    r.copy_ms_last = I.ms.copy_ms;
    return r;
}

bool Engine::ms_store(int sid, std::string& error) {
    Impl& I = *impl_;
    bool replacing = false;
    try {
        if (!I.ms.on) throw std::runtime_error("ms_store: ms_configure first");
        if (sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_store: session " + std::to_string(sid) + " outside 1.." + std::to_string(I.ms.S));
        const int np = I.n_past;
        if (np < 1 || static_cast<int>(I.history.size()) != np) throw std::runtime_error("ms_store: no live sequence");
        if (!I.images.empty()) throw std::runtime_error("unavailable: ms_store: a sequence with images");
        const auto t0 = std::chrono::steady_clock::now();
        Impl::MsSess& m = I.ms.sess[sid];
        const int mtp_n = I.mtp.on ? I.mtp.n : 0;
        int available = static_cast<int>(I.ms.free_pages.size());
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const int rows = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? mtp_n : np;
            available += static_cast<int>(m.pages[qi].size()) - (rows + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
        }
        if (available < 0) throw std::runtime_error("unavailable: ms_store: insufficient multi-session pages");
        replacing = true;
        I.ms_free_pages(sid);
        m.used = false;
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const int rows = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? mtp_n : np;
            if (rows > 0) I.ms_pages_ensure(sid, qi, rows);
            I.ms_copy_kv(sid, qi, rows, true);
        }
        I.ms_pt_upload(sid);
        I.copy_state(I.rec, m.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.ms.hprev.as<float>() + std::size_t(sid) * HD, I.mtp.hprev, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        m.used = true;
        m.n_past = np;
        m.win_start = np;
        m.mtp_n = mtp_n;
        m.history = I.history;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        if (replacing) {
            I.ms_free_pages(sid);
            I.ms.sess[sid].used = false;
        }
        error = e.what();
        return false;
    }
}

bool Engine::ms_load(int sid, std::string& error) {
    Impl& I = *impl_;
    bool replacing = false;
    try {
        if (!I.ms.on) throw std::runtime_error("ms_load: ms_configure first");
        if (sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_load: session " + std::to_string(sid) + " holds no sequence");
        const auto t0 = std::chrono::steady_clock::now();
        const Impl::MsSess& m = I.ms.sess[sid];
        const int np = m.n_past;
        replacing = true;
        I.reset_state();
        I.kv_ensure(np);
        I.kv_check(0, np, "ms_load");
        for (int qi = 0; qi < I.ms.nq; ++qi) I.ms_copy_kv(sid, qi, I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? m.mtp_n : np, false);
        I.copy_state(m.rec, I.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.ms.hprev.as<float>() + std::size_t(sid) * HD, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.history = m.history;
        I.n_past = np;
        I.win_start = np;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        I.mtp.n = I.mtp.on ? m.mtp_n : 0;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        if (replacing) try { I.reset_state(); } catch (...) {}   // never leave a half-loaded sequence behind
        return false;
    }
}

void Engine::ms_drop(int sid) {
    Impl& I = *impl_;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) return;
    I.ms_free_pages(sid);
    I.ms_pt_upload(sid);
    Impl::MsSess& m = I.ms.sess[sid];
    m.used = false;
    m.n_past = m.win_start = m.mtp_n = 0;
    m.history.clear();
}

int Engine::ms_n_past(int sid) const {
    const Impl& I = *impl_;
    if (sid == 0) return I.n_past;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_n_past: no session " + std::to_string(sid));
    return I.ms.sess[sid].n_past;
}
std::vector<std::int32_t> Engine::ms_sequence(int sid) const {
    const Impl& I = *impl_;
    if (sid == 0) return I.history;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_sequence: no session " + std::to_string(sid));
    return I.ms.sess[sid].history;
}

void Engine::ms_rollback(int sid, int to_pos) {
    Impl& I = *impl_;
    if (sid == 0) { rollback(to_pos); return; }
    if (!I.ms.on || sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_rollback: no session " + std::to_string(sid));
    Impl::MsSess& m = I.ms.sess[sid];
    const int lowest = std::max(m.win_start, m.rec.base());
    if (to_pos < lowest || to_pos > m.n_past)
        throw std::runtime_error("ms_rollback: position " + std::to_string(to_pos) + " is outside the last run [" + std::to_string(lowest) + ", " + std::to_string(m.n_past) +
                                 "] of session " + std::to_string(sid) + "; older recurrent-state snapshots are gone");
    m.n_past = to_pos;
    m.history.resize(to_pos);
}

void Engine::eval_ms(const MsRun* runs, int nruns, std::int32_t* argmax, float* logits) {
    if (impl_->opt.exec != ExecMode::Window) throw std::runtime_error("eval_ms needs the window exec mode");
    impl_->eval_ms(runs, nruns, argmax, logits);
}
void Engine::eval_ms_keep(const MsRun* runs, int nruns, std::int32_t* argmax) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("eval_ms_keep needs the window exec mode");
    int keep = 1;   // as many as the run that needs most
    for (int r = 0; r < nruns; ++r) {
        const int k = runs[r].sampling ? best_needed(*runs[r].sampling) : 1;
        keep = keep == Impl::kAllLogits || k == Impl::kAllLogits ? Impl::kAllLogits : std::max(keep, k);
    }
    I.eval_ms(runs, nruns, argmax, nullptr, keep);
}

void Engine::Impl::eval_ms(const Engine::MsRun* runs, int nruns, std::int32_t* argmax, float* host_logits, int keep) {
    using namespace maavo_pk;
    if (!ms.on) throw std::runtime_error("eval_ms: ms_configure first");
    if (nruns < 1 || nruns > kWMax) throw std::runtime_error("eval_ms: 1.." + std::to_string(kWMax) + " runs");
    int N = 0;
    int needed = 0;
    bool seen[kMsSlots] = {};
    for (int r = 0; r < nruns; ++r) {
        const MsRun& x = runs[r];
        if (x.sid < 0 || x.sid > ms.S) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " outside 0.." + std::to_string(ms.S));
        if (x.sid == 0 && !images.empty()) throw std::runtime_error("unavailable: eval_ms: a sequence with images");
        if (seen[x.sid]) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " appears twice");
        seen[x.sid] = true;
        if (x.sid > 0 && !ms.sess[x.sid].used) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " holds no sequence");
        if (x.n < 1 || !x.tokens) throw std::runtime_error("eval_ms: empty run");
        needed += ms_append_pages(x.sid, x.n);
        if (x.sid > 0 && x.n > ms.R - 1) throw std::runtime_error("eval_ms: a secondary run takes at most ring - 1 = " + std::to_string(ms.R - 1) + " tokens");
        for (int i = 0; i < x.n; ++i)
            if (x.tokens[i] < 0 || static_cast<std::uint32_t>(x.tokens[i]) >= cfg.n_vocab) throw std::runtime_error("eval_ms: token id outside the vocabulary");
        N += x.n;
    }
    if (N > kWMax) throw std::runtime_error("eval_ms: " + std::to_string(N) + " tokens (at most " + std::to_string(kWMax) + " per pass)");
    if (needed > static_cast<int>(ms.free_pages.size()))
        throw std::runtime_error("unavailable: eval_ms: insufficient multi-session pages");
    // Reserve the entire pass before uploading any new page table. A failed
    // zero or upload returns every new page and forces a refresh on retry.
    struct Growth { int sid, qi; std::size_t old; };
    std::vector<Growth> growth;
    growth.reserve(static_cast<std::size_t>(needed));
    const auto t0 = std::chrono::steady_clock::now();
    // capacity: the live sequence through kv_ensure / kv_check, the secondaries through their pages (every trunk QSA layer; the MTP block's pages grow with its own positions)
    PTokMs tm{};
    int maxp1 = 0;
    const auto state_of = [&](int sid) -> Recurrent& { return sid == 0 ? rec : ms.sess[sid].rec; };
    try {
        for (int r = 0, i = 0; r < nruns; ++r) {
            const MsRun& x = runs[r];
            const int start = x.sid == 0 ? n_past : ms.sess[x.sid].n_past;
            if (x.sid == 0) {
                try { kv_ensure(start + x.n); } catch (const std::runtime_error& e) { throw std::runtime_error("eval_ms: " + std::string(e.what())); }
                kv_check(start, x.n, "eval_ms");
            } else {
                for (int qi = 0; qi < ms.nq; ++qi) {
                    if (kv_layer[qi] == static_cast<int>(cfg.n_layer)) continue;
                    const auto old = ms.sess[x.sid].pages[qi].size();
                    if (start + x.n <= static_cast<int>(old) * kMsPage) continue;
                    growth.push_back({x.sid, qi, old});
                    ms_pages_ensure(x.sid, qi, start + x.n);
                }
                if (ms.sess[x.sid].pt_dirty) ms_pt_upload(x.sid);
            }
            tm.run_b[r] = i;
            tm.run_w[r] = x.n;
            tm.fold[r] = state_of(x.sid).pass(start, x.n);
            for (int j = 0; j < x.n; ++j, ++i) {
                tm.pos[i] = start + j;
                tm.sid[i] = x.sid;
            }
            maxp1 = std::max(maxp1, start + x.n);
        }
    } catch (...) {
        for (const auto& g : growth) {
            auto& pg = ms.sess[g.sid].pages[g.qi];
            while (pg.size() > g.old) {
                ms.free_pages.push_back(pg.back());
                pg.pop_back();
                ms.pt_host[(std::size_t(g.sid) * ms.nq + g.qi) * ms.maxpg + pg.size()] = 0;
            }
            ms.sess[g.sid].pt_dirty = true;
        }
        throw;
    }
    tm.nrun = nruns;
    tm.sess = ms.desc_dev();
    {   // the predecessors of a token are those of its own session
        Position t[kWMax];
        for (int r = 0, i = 0; r < nruns; ++r) {
            const MsRun& x = runs[r];
            Position at = before(x.sid == 0 ? history : ms.sess[x.sid].history, tm.pos[i]);
            for (int j = 0; j < x.n; ++j, ++i) t[i] = at = {x.tokens[j], at.tok, at.p1};
        }
        gather(t, 0, N);
    }
    ++st.win_calls;
    if (cache) cache->check();
    ExpertCache::Updates table;
    ExpertCache::PassGuard pg(cache.get(), table, pass_sched());
    window_inputs(N, table);
    PTokenW tk{};
    tk.pos0 = maxp1 - N;   // decides whether a token has more blocks than it attends to: the kernel looks at the last position, pos0 + N - 1
    head_args(tk, argmax != nullptr, host_logits ? kAllLogits : keep);
    tk.prof = opt.prof;
    tk.sched = pass_sched() != nullptr;
    tk.img = kNoImages;
    for (int r = 0; r < nruns; ++r) state_of(runs[r].sid).begin(tm.fold[r]);
    launch(*ms.window[N - 1], trunk, tk, tm);
    if (host_logits) MAAVO_HIP(hipMemcpyAsync(host_logits, trunk.g.logits, std::size_t(N) * cfg.n_vocab * 4, hipMemcpyDeviceToHost, stream));
    win_logits = kNoLogits;
    trunk.read(stream, tk.want_head ? N : 0, cache ? N * kLogLayers : 0);
    const auto tw0 = std::chrono::steady_clock::now();
    MAAVO_HIP(hipStreamSynchronize(stream));
    const auto tw1 = std::chrono::steady_clock::now();
    end_window(N, pg, "eval_ms");
    st.win_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    st.win_post_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw1).count();
    if (argmax) std::copy_n(trunk.reply->tokens, N, argmax);
    bool primary = false;
    for (int r = 0; r < nruns; ++r) {
        const MsRun& x = runs[r];
        state_of(x.sid).end(tm.fold[r], tm.pos[tm.run_b[r]]);
        if (x.sid == 0) {
            primary = true;
            const int start = n_past;
            history.resize(start);
            history.insert(history.end(), x.tokens, x.tokens + x.n);
            note_write(start);
            n_past = start + x.n;
            win_start = start;
        } else {
            MsSess& m = ms.sess[x.sid];
            m.history.resize(m.n_past);
            m.history.insert(m.history.end(), x.tokens, x.tokens + x.n);
            m.win_start = m.n_past;
            m.n_past += x.n;
        }
    }
    // the hidden states and logits rows of the pass belong to the pass rows; the live sequence's MTP / sampler calls may use them only after a pass that contains it
    win_n = N;
    win_head_valid = primary && tk.want_head != 0;   // the MTP calls of the live sequence (hsel, mtp_keep_hidden) may read the hidden states of its pass rows
    win_logits = tk.want_logits ? tk.top : kNoLogits;   // of every pass row: sample_row(row) samples any session's row
    win_was_ms = true;
    ++ms.passes;
    st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_total_ms += st.ms_last_eval;
}


// ---- M10.4 scheduler support ----------------------------------------------------------------------------------------------------------------------------------
int Engine::prefill_part(const std::int32_t* tokens, int n, const PrefillRun& run, std::int32_t* argmax_last, const PrefillLogits* want, const std::vector<ImageInput>* images) {
    Impl& I = *impl_;
    if (run.pos0 < 0 || run.pos0 > I.n_past || I.n_past + n > run.end)
        throw std::runtime_error("prefill_part: piece [" + std::to_string(I.n_past) + ", " + std::to_string(I.n_past + n) + ") is not inside the run [" + std::to_string(run.pos0) + ", " +
                                 std::to_string(run.end) + ")");
    const int G0 = I.pf ? I.pf->cut_grid() : 0;   // M6.6c: with the absolute chunk grid the pairing restarts at every multiple of G
    const int base = I.pf ? I.pf->cut_base(run.pos0) : 0;   // M9.17: ... at every base + k * G
    if (((I.n_past - (G0 > 0 ? std::max(run.pos0, base + ((I.n_past - base) / G0) * G0) : run.pos0)) & 1) != 0) throw std::runtime_error("prefill_part: a piece must start an even number of positions after the run start (paired attention)");
    // The uninterrupted call cuts the run into chunks of prefill_chunk positions from run.pos0, and its checkpoints sit at chunk ends: a piece that crosses a chunk end of that
    // grid is evaluated as sub-pieces split there, so that its own chunks end where the run's do (the state does not depend on the cuts, the checkpoint positions do).
    const int C = I.opt.prefill_chunk;
    int done = 0;
    while (done < n) {
        const int off = I.n_past - run.pos0;
        const int G = I.pf ? I.pf->cut_grid() : 0;   // M6.6c: the chunk grid is absolute
        const int m = G > 0 ? ((I.n_past - base) % G != 0 && !I.pf->run_grid() ? std::min(n - done, G - (I.n_past - base) % G) : n - done) : C > 0 && off % C != 0 ? std::min(n - done, C - off % C) : n - done;   // a call starting on the grid cuts its chunks on it (separate calls cost a setup each)
        const bool last = done + m == n;
        I.pf_part_on = true;
        I.pf_part_run0 = run.pos0;
        I.pf_part_end = run.end;
        int got = 0;
        try {
            got = prefill(tokens + done, m, last ? argmax_last : nullptr, want, images);
        } catch (...) {
            I.pf_part_on = false;
            throw;
        }
        done += got;
        if (got < m) break;   // cancelled
    }
    return done;
}

void Engine::Impl::ms_copy_kv_range(int sid, int qi, int r0, int r1, bool to_sess) {
    using namespace maavo_pk;
    if (r1 <= r0) return;
    const LayerW& Lw = layers[kv_layer[qi]];
    const std::vector<int>& pg = ms.sess[sid].pages[qi];
    const std::size_t mK = ms.page_bytes / ms.rowb;
    auto cp = [&](void* flat, std::uint8_t* paged, std::size_t n) {
        if (n == 0) return;
        if (to_sess) MAAVO_HIP(hipMemcpyAsync(paged, flat, n, hipMemcpyDeviceToDevice, stream));
        else MAAVO_HIP(hipMemcpyAsync(flat, paged, n, hipMemcpyDeviceToDevice, stream));
    };
    for (int k = r0 / kMsPage; k * kMsPage < r1; ++k) {
        if (k >= static_cast<int>(pg.size())) throw std::logic_error("ms_copy_kv_range: page missing");
        const int a = std::max(r0, k * kMsPage), b = std::min(r1, (k + 1) * kMsPage);   // absolute rows of this page
        const int o = a - k * kMsPage, nr = b - a;
        std::uint8_t* P = ms.pool.as<std::uint8_t>() + std::size_t(pg[k]) * ms.page_bytes;
        cp(reinterpret_cast<std::uint8_t*>(Lw.Kc) + std::size_t(a) * ms.rowb, P + std::size_t(o) * ms.rowb, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.Vc) + std::size_t(a) * ms.rowb, P + (1024 + std::size_t(o)) * ms.rowb, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.idxraw) + std::size_t(a) * 256, P + 2048 * ms.rowb + std::size_t(o) * 256, std::size_t(nr) * 256);
        const int g0 = a / 4, g1 = b / 4;   // pooled groups complete within [.., b) that contain a row >= a: the group of a (it may have been partial before) up to the last complete one
        if (g1 > g0) cp(reinterpret_cast<std::uint8_t*>(Lw.pooled) + std::size_t(g0) * 256, P + 2048 * ms.rowb + std::size_t(kMsPage) * 256 + std::size_t(g0 - k * (kMsPage / 4)) * 256,
                        std::size_t(g1 - g0) * 256);
        if (ms.scales.data()) {
            std::uint8_t* ks = ms.scales.as<std::uint8_t>() + (std::size_t(pg[k]) * mK + std::size_t(o)) * 4;
            std::uint8_t* vs = ms.scales.as<std::uint8_t>() + (std::size_t(ms.npages) * mK + std::size_t(pg[k]) * mK + std::size_t(o)) * 4;
            cp(reinterpret_cast<std::uint8_t*>(Lw.Ks) + std::size_t(a) * 4, ks, std::size_t(nr) * 4);
            cp(reinterpret_cast<std::uint8_t*>(Lw.Vs) + std::size_t(a) * 4, vs, std::size_t(nr) * 4);
        }
    }
}

bool Engine::ms_load_extend(int sid, std::string& error) {
    Impl& I = *impl_;
    if (I.n_past == 0) return ms_load(sid, error);
    try {
        if (!I.ms.on) throw std::runtime_error("ms_load_extend: ms_configure first");
        if (sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_load_extend: session " + std::to_string(sid) + " holds no sequence");
        const Impl::MsSess& m = I.ms.sess[sid];
        const int n0 = I.n_past, np = m.n_past;
        if (np < n0 || static_cast<int>(I.history.size()) != n0 || !std::equal(I.history.begin(), I.history.end(), m.history.begin()))
            throw std::runtime_error("ms_load_extend: the live sequence (" + std::to_string(n0) + " positions) is not a prefix of secondary " + std::to_string(sid) + " (" + std::to_string(np) + ")");
        const int mtp0 = I.mtp.on ? I.mtp.n : 0;
        if (I.mtp.on && m.mtp_n < std::min(mtp0, n0)) throw std::runtime_error("ms_load_extend: the secondary's MTP cache is behind the live sequence's");
        const auto t0 = std::chrono::steady_clock::now();
        I.kv_ensure(np);
        I.kv_check(0, np, "ms_load_extend");
        I.note_write(n0);
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const bool mtp_layer = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer);
            if (mtp_layer) I.ms_copy_kv_range(sid, qi, std::min(mtp0, m.mtp_n), m.mtp_n, false);
            else I.ms_copy_kv_range(sid, qi, n0, np, false);
        }
        I.copy_state(m.rec, I.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.ms.hprev.as<float>() + std::size_t(sid) * HD, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.history = m.history;
        I.n_past = np;
        I.win_start = np;
        I.win_n = 0;
        I.win_head_valid = false;
        I.win_logits = Impl::kNoLogits;
        I.mtp.n = I.mtp.on ? m.mtp_n : 0;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

int Engine::hidden_size() const { return HD; }

void Engine::window_hidden_to_host(int row, float* dst) {
    Impl& I = *impl_;
    if (row < 0 || row >= I.win_n || !(I.win_head_valid || I.win_was_ms)) throw std::runtime_error("window_hidden_to_host: row " + std::to_string(row) + " of the last pass has no hidden state");
    MAAVO_HIP(hipMemcpyAsync(dst, I.win_hidden(row), std::size_t(HD) * 4, hipMemcpyDeviceToHost, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
}

void Engine::mtp_catchup(const float* const* rows, int n) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    if (!I.mtp.on) throw std::runtime_error("mtp_catchup: the engine was opened without EngineOptions::mtp");
    const int p0 = I.mtp.n;
    if (n != I.n_past - p0 || n < 0) throw std::runtime_error("mtp_catchup: " + std::to_string(n) + " rows for MTP positions " + std::to_string(p0) + ".." + std::to_string(I.n_past));
    if (n == 0) return;
    if (!I.catch_h.data()) I.catch_h.alloc(std::size_t(kMaxCatch) * HD * 4);
    float* stage = I.catch_h.as<float>();
    const float* hs[kMaxCatch];
    struct Clear { const float* const*& p; ~Clear() { p = nullptr; } } clear{I.hsrc_ovr};
    for (int b = 0; b < n; b += kMaxCatch) {
        const int c = std::min(kMaxCatch, n - b);
        for (int i = 0; i < c; ++i) {   // position p0 + b + i takes h_{p0 + b + i - 1}
            const int j = b + i - 1;
            if (j < 0) { hs[i] = I.mtp.hprev; continue; }
            MAAVO_HIP(hipMemcpyAsync(stage + std::size_t(i) * HD, rows[j], std::size_t(HD) * 4, hipMemcpyHostToDevice, I.stream));
            hs[i] = stage + std::size_t(i) * HD;
        }
        I.hsrc_ovr = hs;
        int hsel[kMaxCatch] = {};
        I.mtp_draft(p0 + b, I.history.data() + p0 + b, hsel, c, 0, nullptr);   // synchronises the stream (the staging rows are free again)
    }
    I.hsrc_ovr = nullptr;
    MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, rows[n - 1], std::size_t(HD) * 4, hipMemcpyHostToDevice, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
}

} // namespace maavo::engine
