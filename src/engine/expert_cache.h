#pragma once
// Expert cache controller (M4.1, decision D5): all routed experts live in pinned host memory; a VRAM arena holds S slots per layer. The device-side
// table of every layer (expert id -> {gate, up, down} pointers, read by the window and MTP kernels) points either at a slot (hit) or at the expert's
// place in the pinned host store (miss: the kernel then reads it over PCIe, zero-copy, no host round trip). The cache policy runs on its own thread
// and only edits that table and the slots; the decode thread never waits for it.
//
// Policy: LFU with decay (M2.3: 99.38% hit at 180 slots, half-life 125 tokens), per layer, seeded from a static usage profile. A miss is admitted only
// when its score beats the weakest resident expert's.
//
// Publication scheme (generation / epoch), see docs/reports/task_m4.1_report.md:
//   * Every kernel launch that can read experts is bracketed by pass_begin() (launch_seq++, BEFORE the launch call) and pass_end() (pass_done =
//     launch_seq, AFTER the stream synchronised). A kernel launched at sequence number n can only read slot memory through table values that were
//     visible when it started.
//   * Promote (host -> slot): the slot is filled by a copy on the cache's own stream; only after that copy completed (event) the table entry is
//     rewritten. A running pass sees the old (host) or the new (slot) pointer; both hold identical bytes (host store is immutable), so a torn or
//     stale read is harmless.
//   * Demote (slot -> host) and reuse of the slot: (1) the table entry of the victim is rewritten to the host pointer and the write completes;
//     (2) epoch E = launch_seq at that moment; passes numbered <= E may still hold the old slot pointer, passes numbered > E were launched after the
//     table write was complete; (3) the slot is overwritten only when pass_done >= E, i.e. when every pass that could have read the old pointer is
//     finished; (4) then the new expert is copied in, and promoted as above.
//
// Preconditions (M4.1c, review_m4.1_cache.md), each one enforced or checked:
//   * AT MOST ONE expert-reading kernel is in flight: pass_begin() throws if a pass is open, pass_end() if none is; PassGuard brackets a pass and poisons the
//     cache when the pass is left by an exception (the stream state is then unknown, so no slot is ever reused again).
//   * "A torn entry is harmless" holds at 8-byte granularity only: every table pointer is written by ONE 64-bit atomic store (cache_ops.hip) and read by ONE
//     64-bit atomic load (ld_expert in window_common.h), never by a wider or narrower access. The argument does not cover a pointer that is half old, half new.
//   * No write by the DMA engine to any memory a kernel may have read in the lifetime of its address: the tables, the slots and the initial upload are
//     written by shaders (a zeroing shader runs over every fresh table / arena first). The DMA path (cfg.dma) exists for the coherence A/B only.
//   * Every table pointer a kernel reads is range-checked on the device (PCacheRng); a pointer outside the host store / the arena is not dereferenced, it is
//     counted (Ctl::bad_ptr) and the engine throws after the pass. EngineOptions::cache_audit additionally compares the whole table with the policy's view.
//   * Any HIP error in the policy thread, any exception in a pass and any device error poisons the cache (error_ set, thread stopped): it never issues another copy.
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// No HIP header here: the HIP headers define macros (__noinline__) that break the standard headers included after them.
namespace maavo::gpu { struct ExpertPtrsHost; class Module; }

namespace maavo::engine {

struct ExpertGeom {
    std::size_t off[3] = {0, 0, 0};   // gate / up / down offset inside an expert record
    std::size_t len[3] = {0, 0, 0};   // gate / up / down bytes
    std::size_t stride = 0;           // bytes of one expert record (host store and slot), multiple of 256
    std::size_t used() const { return len[0] + len[1] + len[2]; }
};

struct ExpertCacheLayer {
    const std::uint8_t* host_dev = nullptr;      // device-visible address of the pinned store [256][stride]
    const std::uint8_t* host_cpu = nullptr;      // CPU address of the same store (source of the refill copies)
    std::uint8_t* arena = nullptr;               // M7.2: slot-major arena: slot s of this layer lives at arena + s * pitch (the other layers' slots are interleaved: slot row s is one contiguous block, so
                                                 // the top rows can be lent (M6.2) or retired (M7.2) as contiguous memory)
    std::size_t pitch = 0;                       // bytes of one slot row (all layers)
    const std::uint8_t* arena_base = nullptr;    // start of slot row 0 (range check lower bound base; the same for every layer)
    gpu::ExpertPtrsHost* table = nullptr;        // device table [256] (read by the kernels)
    ExpertGeom geom;
    bool has_profile = true;                     // false: no usage profile for this layer (the MTP block), slots fill on demand
    void* rng_dev = nullptr;                     // device record (64 bytes, PCacheRng) the kernels range-check this layer's table pointers against; null: not written
};

struct ExpertCacheCfg {
    int slots = 0;                // per layer
    int lend_slots = 0;           // M6.2: the top `lend_slots` active slots of every layer can be lent as scratch memory to the batched prefill (lend() / unlend())
    std::uint8_t* arena_base = nullptr;   // M7.2: start of slot row 0; the arena [arena_base, arena_base + slots * pitch) is zeroed once by the constructor
    int n_experts = 256;
    double halflife = 125.0;      // tokens (records of the layer)
    bool thread = true;           // false: the policy runs inside sync() on the caller's thread (deterministic tests)
    int max_inflight = 64;        // concurrent refill operations
    bool dma = false;             // refill copies and table writes by hipMemcpyAsync (DMA engine) instead of by a shader kernel; kept for the coherence A/B (see the report)
    bool dma_quiesce = false;     // with dma: a table write is issued only while no pass is in flight and completes before the next pass starts (torn-pointer A/B)
    int refill_wgs = 0;           // workgroups of one runtime refill copy; 0: up to 64. Every copy that runs beside a pass slows the pass down, a wide one more than a narrow one (task V3).
                                  // The restores after unlend() always use the wide copy
    double admit_margin = 0;      // a miss replaces the weakest resident only if its score is higher by this many current selections (0: any higher score)
    bool audit = false;           // debug: audit() after every pass (also done once at the end of seed())
    std::string profile;          // M2.3 expert profile (counts + ranks); empty: no seeding
    bool verbose = true;
};

struct ExpertCacheStats {
    std::uint64_t passes = 0;                 // kernel launches that read experts
    std::uint64_t records = 0;                // (layer, token) routing records
    std::uint64_t selections = 0, hits = 0, misses = 0;           // 8 per record, by residency when the pass was launched
    std::uint64_t trunk_records = 0, trunk_selections = 0, trunk_hits = 0, trunk_misses = 0;   // blocks 0..39 only
    std::uint64_t union_hits = 0, union_misses = 0;               // distinct (pass, layer, expert) triples
    std::uint64_t zero_copy_bytes = 0;        // bytes the kernels read over PCIe: distinct missing experts x expert bytes
    std::uint64_t vram_expert_bytes = 0;      // bytes read from slots (distinct hit experts x expert bytes)
    std::uint64_t refills = 0, refill_bytes = 0, evictions = 0, table_writes = 0;
    std::uint64_t rejected = 0, dropped = 0, ops_done = 0;
    double op_ms_sum = 0, op_ms_max = 0;      // time from the start of a refill operation to its completion (host wall)
    double epoch_wait_ms = 0;                 // total time operations waited for the epoch (pass_done >= retire)
    std::vector<std::uint64_t> layer_sel, layer_miss;   // per block
    std::uint64_t seed_bytes = 0;
    double seed_ms = 0;
    std::uint64_t audit_runs = 0, audit_bad = 0;   // table audits and table entries that differed from the policy's view
    std::uint64_t device_bad_ptr = 0;              // table pointers the kernels found outside the allowed ranges (Ctl::bad_ptr, cumulative)
};

class ExpertCache {
public:
    ExpertCache(const ExpertCacheCfg& cfg, std::vector<ExpertCacheLayer> layers, int device);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    int slots() const { return cfg_.slots; }
    int layers() const { return static_cast<int>(L_.size()); }
    const ExpertCacheLayer& layer_info(int il) const { return L_[il]; }   // M6.1: the batched prefill stages missing experts from the pinned store

    // M6.2 slot lending. lend(): between two passes (none in flight), drains the policy, demotes the experts held by the top `lend_slots` slots of every layer (table entry back to
    // the pinned host copy, written by a shader and completed before return; no pass is in flight, so the epoch condition holds trivially) and excludes those slots from the
    // policy. The caller may then use the memory. unlend(): drains the policy (it processes the routing records of the lending period with the reduced slot count), returns the
    // slots to the policy and asks it to refill them with the experts they held before (a promote needs no epoch: the slot was not referenced by any table entry).
    // lend(rows): only the topmost `rows` active slot rows (1..lend_slots; 0: the whole lendable block), so the loan covers [arena row active_slots() - rows, active_slots()). The rows
    // of the block below keep their experts. A slot below a partial loan that still waits for its expert from an earlier loan stays reserved for it until unlend().
    void lend(int rows = 0);
    void unlend();
    double last_lend_sync_ms() const { return lend_sync_ms_; }
    bool lent() const { return lent_.load(); }
    int lend_slots() const { return cfg_.lend_slots; }
    // M7.2 / M7.4c: retires the top `n` active slot rows of every layer (their memory is handed to the caller, e.g. for the KV cache; until unretire()). Purely logical, no driver call: drains the policy, demotes the experts they
    // hold (shader table write, completed before return), excludes the slots from the policy for good and shrinks the range-check record. Only between passes and while nothing is
    // lent. The lendable block moves down below the retired rows (lend_first()). Returns the number of slots now active per layer.
    int retire(int n);
    // M7.4 / M7.4c: gives the top `n` retired slot rows back to the policy (reset(): the KV that took them is gone). Purely logical; the caller zeroes the rows first. The rows start empty
    // (a slot is only read through a table entry, and every entry is written after the slot's first fill), the range-check records grow back and the lendable block
    // moves up (lend_first()). Same conditions as retire(): between passes, nothing lent. Returns the number of slots now active per layer.
    int unretire(int n);
    int active_slots() const { return cfg_.slots - retired_; }
    int retired_slots() const { return retired_; }
    int lend_first() const { return cfg_.slots - retired_ - cfg_.lend_slots; }   // first slot row of the lendable block

    // Fills the slots of every layer with the profile's most used experts (layers without a profile start empty) and rewrites the tables. Synchronous.
    void seed();

    // Open pass; RAII. Constructing it is pass_begin(), end() is pass_end(); leaving the scope without end() (an exception between the launch and the end of
    // the pass) poisons the cache. A null cache makes it a no-op.
    class PassGuard {
    public:
        explicit PassGuard(ExpertCache* c) : c_(c) { if (c_) { c_->pass_begin(); open_ = true; } }
        PassGuard(const PassGuard&) = delete;
        PassGuard& operator=(const PassGuard&) = delete;
        ~PassGuard() { if (c_ && open_) c_->pass_abort(); }
        void end(const int* block, const int* ids, int nrec) { if (c_ && open_) { open_ = false; c_->pass_end(block, ids, nrec); } }
    private:
        ExpertCache* c_;
        bool open_ = false;
    };

    // Decode thread. pass_begin: BEFORE the kernel launch. pass_end: AFTER the stream synchronised. `rec` holds, for every routed token (or MTP step) of
    // the pass, the block index and its 8 selected experts: ids[8 * i + k], block[i].

    // Blocks until the queued routing records are processed and no refill operation is in flight. Throws on a policy-thread failure.
    void sync();
    // Throws if the policy thread failed.
    void check() const;
    // Poison: records `why` as the failure, stops the policy thread (no further copy or table write is issued). Idempotent; the first reason is kept.
    void poison(const std::string& why);
    // The kernels reported n table pointers outside the allowed ranges: poisons the cache and throws (n, and the last one's description in `what`).
    [[noreturn]] void device_errors(std::uint64_t n, const std::string& what);
    // Debug table audit: waits until the policy is idle, copies every table back with a shader, compares it with the policy's view; a mismatch poisons the
    // cache and throws. Call from the decode thread when no pass is in flight.
    void audit();
    // Shader upload of host bytes to a device address through pinned staging (64-bit atomic stores, n <= 64 KiB, multiple of 8); synchronous.
    void upload_words(void* dst, const void* src, std::size_t n);

    ExpertCacheStats stats() const;
    void reset_stats();
    // number of experts resident in layer il (policy view)
    int resident_count(int il) const;
    bool resident(int il, int expert) const;

private:
    struct Op;
    struct LayerState;
    void run_thread();
    void process_batch(std::vector<std::pair<int, std::array<int, 8>>>& batch);
    bool advance_ops();
    void start_op(int il, int expert, int slot, int victim, bool restore = false);
    void fail(const std::string& what);
    void ensure_ok();
    void pass_begin();
    void pass_end(const int* block, const int* ids, int nrec);
    void pass_abort();
    void zero_dev(void* p, std::size_t n);
    void copy_shader(void* dst, const void* src, std::size_t n, int wgs = 64);
    std::uint8_t* slot_ptr(const ExpertCacheLayer& L, int s) const { return L.arena + static_cast<std::size_t>(s) * L.pitch; }
    void write_rng();
    int retired_ = 0;
    bool pump_restore();
    struct Restore { int layer, slot, expert; };
    std::vector<Restore> restore_in_, restore_;   // restore_in_: handed over by unlend() (under mu_); restore_: owned by the policy thread
    std::atomic<int> restore_n_{0};
    std::vector<std::vector<std::pair<int, int>>> lent_saved_;   // per layer: (slot, expert) pairs held when lend() ran
    std::atomic<bool> lent_{false};
    int lent_rows_ = 0;                                          // rows of the running loan
    std::vector<std::pair<int, int>> lent_reserved_;             // (layer, slot) below a partial loan that lend() reserved for a carried restore
    void table_write_dma(gpu::ExpertPtrsHost* e, const void* g, const void* u, const void* d, int stage);

    ExpertCacheCfg cfg_;
    std::vector<ExpertCacheLayer> L_;
    std::vector<std::unique_ptr<LayerState>> S_;
    int device_ = 0;
    void* copy_stream_ = nullptr;   // hipStream_t
    gpu::ExpertPtrsHost* stage_ = nullptr;   // dma mode: pinned staging of table writes (2 per operation)
    std::unique_ptr<gpu::Module> ops_mod_;   // cache_ops: shader copy and table write
    void* fn_copy_ = nullptr;                // hipFunction_t
    void* fn_set_ = nullptr;
    void* fn_set_many_ = nullptr;
    unsigned long long* lend_list_ = nullptr;      // pinned host: the demotion list of lend() (4 words per entry), read by cache_set_entries
    void* lend_list_dev_ = nullptr;
    std::size_t lend_list_n_ = 0;
    std::atomic<bool> drop_restore_{false};        // lend(): pump_restore() moves queued restores to restore_carry_ instead of starting them (guarded by mu_)
    std::vector<Restore> restore_carry_;
    double lend_sync_ms_ = 0;                      // part of the last lend() spent waiting for the policy thread to go idle
    void* fn_zero_ = nullptr;
    void* fn_words_ = nullptr;
    gpu::ExpertPtrsHost* seed_stage_ = nullptr;   // pinned staging of the shader uploads (host side) and of the audit copies
    void* seed_stage_dev_ = nullptr;              // device-visible address of the same memory
    std::size_t seed_stage_bytes_ = 0;
    std::atomic<bool> in_pass_{false}, poisoned_{false};
    std::mutex tw_mu_;                            // dma_quiesce: serialises pass_begin with a DMA table write
    void copy_bytes(void* dst, const void* src, std::size_t n, bool restore = false);
    void set_entry(gpu::ExpertPtrsHost* e, const void* g, const void* u, const void* d, int stage);
    std::vector<std::unique_ptr<Op>> ops_;
    std::atomic<int> ops_n_{0};
    std::vector<int> free_stage_;

    std::atomic<std::uint64_t> launch_seq_{0}, pass_done_{0};
    std::vector<std::atomic<std::uint64_t>> resident_bits_;   // [layer][4]: policy view of the table, read lock-free by pass_begin
    std::vector<std::uint64_t> snap_;                         // residency at the last pass_begin

    mutable std::mutex mu_;                  // queue, stats, flags
    std::condition_variable cv_, idle_cv_;
    std::deque<std::pair<int, std::array<int, 8>>> queue_;
    ExpertCacheStats st_;
    bool stop_ = false, busy_ = false;
    std::string error_;
    std::thread th_;
};

} // namespace maavo::engine
