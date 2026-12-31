#pragma once
// Expert cache: which routed experts are in VRAM.
//
// All experts live in pinned host memory (the store). A VRAM arena holds as many as fit, one per cell. A device table per layer (expert -> {gate, up, down} pointers) points at the expert's
// cell (hit) or into the store (miss: the kernel then reads the expert over PCIe, without a host round trip).
//
// Cells. The trunk layers share theirs: the policy is global and a layer has as many experts in VRAM as it earns. Their cells form rows of one per layer, and whole rows can be lent to the batched
// prefill as scratch memory (lend) or handed to the growing KV cache (retire). The MTP block has experts of another size and cells of its own, in front of the rows: they are never lent or retired.
// Further rows can lie outside of the arena, each in memory of its own, and come and go between two passes (Engine::follow_vram).
//
// How an expert gets into a cell:
//   * Landing. A window kernel with miss lanes (decode_moe.h) copies every expert it misses into a free cell it was given and computes from the copy. The expert crosses the link once, and after
//     the pass it only has to be published. Every landed expert is kept until its cell is needed.
//   * A refill copy beside the next passes, after a miss of a pass without lanes (the draft, the prefill, or every pass when the lanes are off). It slows those passes down, so an expert replaces another
//     one only when its score is clearly higher (admit_margin).
//
// Policy: LFU with decay. The score of an expert is the number of its selections, each of them worth half after `halflife` tokens. The weakest experts of the pool leave when cells are needed.
//
// Everything runs on the thread that launches the passes. What makes it safe:
//   * One pass at a time reads experts (PassGuard).
//   * The table changes only between two passes. The changes decided since the last update are a list that a kernel applies on the stream of the pass, in front of it. So a running pass sees one
//     table, the one resident() describes.
//   * A cell is written only when neither the running pass nor a later one can find a pointer to it: a pass may land experts in cells that its own table update released, a refill copy takes
//     only cells that an earlier update released.
//   * Only shaders write tables and cells. A DMA engine would write behind the back of the GPU's caches.
//   * The kernels check every table pointer against the store and the arena (PCacheRng). A wrong one is not followed but counted, and the engine throws after the pass (device_errors).
//   * After any error (HIP, a pass left by an exception, a wrong pointer) the cache is poisoned: every later use throws.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// No HIP header here: the HIP headers define macros (__noinline__) that break the standard headers included after them.
namespace maavo::gpu { struct ExpertPtrsHost; class Launcher; }
namespace maavo_pk { struct PSched; }

namespace maavo::engine {

struct ExpertGeom {
    std::size_t off[3] = {0, 0, 0};   // gate / up / down offset inside an expert record
    std::size_t len[3] = {0, 0, 0};   // gate / up / down bytes
    std::size_t stride = 0;           // bytes of one expert record in the store, multiple of 256
    std::size_t used() const { return len[0] + len[1] + len[2]; }
};

struct ExpertCacheLayer {
    const std::uint8_t* host_dev = nullptr;      // device-visible address of the pinned store [256][stride]
    gpu::ExpertPtrsHost* table = nullptr;        // device table [256] (read by the kernels)
    void* rng_dev = nullptr;                     // device record (PCacheRng) the kernels check this layer's table pointers against
    ExpertGeom geom;
    int pool = 0;                                // 0: the trunk, whose layers come first; 1: the MTP block
};

struct ExpertCacheCfg {
    std::uint8_t* arena = nullptr;    // the cells of the MTP block, then the rows
    int mtp_slots = 0;                // cells of the MTP block, each of the size of its expert
    std::size_t pitch = 0;            // bytes of a row, a multiple of the number of trunk layers
    int slots = 0;                    // rows, i.e. cells per trunk layer
    int lend_slots = 0;               // the topmost active rows that can be lent
    double halflife = 125.0;          // tokens
    double admit_margin = 1.0;        // selections of now an expert must be ahead of the weakest resident before a refill copy replaces it
    int land_cells = 0;               // free cells of the trunk that a window pass can land experts in; 0: no window kernel has lanes
    bool audit = false;               // debug: audit() at the end of seed() (the engine calls it after every pass)
    std::string profile;              // usage profile (counts per layer and expert); empty: the cache starts empty
    bool verbose = true;
};

struct ExpertCacheStats {
    std::uint64_t passes = 0;                             // kernel launches that read experts
    std::uint64_t records = 0;                            // (layer, token) routing records
    std::uint64_t selections = 0, hits = 0, misses = 0;   // 8 per record
    std::uint64_t trunk_records = 0, trunk_selections = 0, trunk_hits = 0, trunk_misses = 0;   // the same without the MTP block
    std::uint64_t union_hits = 0, union_misses = 0;       // distinct (pass, layer, expert) triples
    std::uint64_t zero_copy_bytes = 0;                    // expert bytes the kernels read over PCIe: distinct missing experts x expert bytes
    std::uint64_t vram_expert_bytes = 0;                  // expert bytes they read from cells
    std::uint64_t landed = 0;                             // experts the kernels left in a cell
    std::uint64_t refills = 0, refill_bytes = 0;          // refill copies
    std::uint64_t evictions = 0, moved = 0, table_writes = 0;   // moved: out of rows that something else needed
    std::uint64_t rejected = 0, dropped = 0;              // missed experts without a copy: score too low; no free cell or too many copies at once
    std::vector<std::uint64_t> layer_sel, layer_miss;     // per layer
    std::uint64_t seed_bytes = 0;
    double seed_ms = 0;
    std::uint64_t audit_runs = 0, audit_bad = 0;          // table audits and table pointers that differed from the policy's view
    std::uint64_t device_bad_ptr = 0;                     // table pointers the kernels found outside the allowed ranges
};

class ExpertCache {
public:
    ExpertCache(const ExpertCacheCfg& cfg, std::vector<ExpertCacheLayer> layers);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    int layers() const { return static_cast<int>(L_.size()); }
    int slots() const { return cfg_.slots; }
    std::uint8_t* row(int r) const { return rows_ + static_cast<std::size_t>(r) * cfg_.pitch; }
    std::size_t pitch() const { return cfg_.pitch; }

    // Fills the cells with the profile's most used experts and writes the tables. Synchronous.
    void seed();

    // Table changes for a kernel of the caller (decode_input.h): n x {entry address, gate, up, down}, 64-bit words in pinned memory that stay valid until the pass has ended
    struct Updates { const unsigned long long* list = nullptr; int n = 0; };
    // Routing log of a pass: the 8 experts of token t in layer layer0 + l are ids[(t * stride + l) * 8 ...]
    // missed: how many experts the kernel took for missing, -1 for a pass without lanes. The record must name as many, or an expert would be looked for in the cell of another
    // refill: the experts it missed are worth a copy. Those of a prompt are not: the reply needs few of them, and lands these itself (docs/reports/task_elastic_cache_report.md)
    struct Routes { const int* ids = nullptr; int ntok = 0, layer0 = 0, nlayer = 0, stride = 0, missed = -1; bool refill = true; };

    // Brackets a pass, from before its launch until its stream has synchronised. end() without routes: the pass failed, nothing it landed is kept. Leaving the scope without end(), by an
    // exception, poisons the cache: whether the kernel still runs is unknown. A null cache makes it a no-op.
    class PassGuard {
    public:
        // The table stays as it is: for draft passes, the window pass after them brings the changes
        explicit PassGuard(ExpertCache* c) : c_(c) { if (c_) c_->begin(nullptr, nullptr, nullptr); }
        // A kernel on `stream` (hipStream_t), the stream of the pass, applies the table changes
        PassGuard(ExpertCache* c, void* stream) : c_(c) { if (c_) c_->begin(stream, nullptr, nullptr); }
        // The caller launches a kernel that applies them. sched (may be null): receives the state of the cache and the free cells for a window kernel with miss lanes
        PassGuard(ExpertCache* c, Updates& changes, maavo_pk::PSched* sched) : c_(c) { if (c_) c_->begin(nullptr, &changes, sched); }
        PassGuard(const PassGuard&) = delete;
        PassGuard& operator=(const PassGuard&) = delete;
        ~PassGuard() { if (c_) c_->poison("a pass was left by an exception before it finished (the state of its stream is unknown)"); }
        void end(const Routes& r) { if (ExpertCache* c = std::exchange(c_, nullptr)) c->end(r); }
        void end() { end(Routes{}); }
    private:
        ExpertCache* c_;
    };

    // The policy's work on the passes that have ended. A pass does what it depends on when it begins: a call while the host waits for the GPU anyway makes that pass start sooner. The refill copies of
    // the MTP block start only here.
    void poll();
    // Between two passes: finishes the work of poll(), every refill copy and every table change
    void sync();

    // Lending, between two passes: the experts in the topmost `rows` active rows (0: all lend_slots) leave the cache and the caller may use the memory until unlend()
    void lend(int rows = 0);
    void unlend();
    // Lends as many rows as `bytes` take and has them hold a copy of `from`, host memory, until unlend(). Returns its address once it is complete
    const std::uint8_t* lend_copy(const void* from, std::size_t bytes);
    int lend_slots() const { return cfg_.lend_slots; }
    int lend_first() const { return active_slots() - cfg_.lend_slots; }   // first row of the lendable block
    // Between two passes and with nothing lent: hands the topmost n active rows to the caller, or takes n of them back. The lendable block moves with them. Both return the number of active rows.
    int retire(int n);
    int unretire(int n);
    int active_slots() const { return cfg_.slots - retired_; }
    int retired_slots() const { return retired_; }

    // Rows outside of the arena, pitch() bytes each, between two passes. add_rows() fills them with the best experts that are away; false: they lie too far from the others and are not used.
    // drop_rows() empties the last n: nothing points there any more.
    bool add_rows(const std::vector<std::uint8_t*>& at);
    void drop_rows(int n);
    int loose_rows() const { return static_cast<int>(loose_.size()); }

    // In VRAM according to the device table of the running (or the last) pass
    bool resident(int il, int expert) const { return (bits_[static_cast<std::size_t>(il) * 4 + (expert >> 6)] >> (expert & 63)) & 1; }
    // The experts of a layer that are not, the one with the highest score first. Returns their number (out: up to 256 ids)
    int away(int il, std::uint8_t* out) const;

    // The stream (hipStream_t) of the copies that run beside a pass. Its priority is high, which gives it a queue of its own: the few workgroups of a copy get their places before the next kernel of the
    // pass. The prefill's feeds use it as well.
    void* copy_stream() const { return stream_; }

    void check() const;                             // throws when the cache is poisoned
    void poison(const std::string& why) noexcept;   // the first reason is kept
    // The kernels reported n table pointers outside the allowed ranges: poisons the cache and throws (what: the last one)
    [[noreturn]] void device_errors(std::uint64_t n, const std::string& what);
    // Debug, between two passes: compares the device tables with the policy's view; a difference poisons the cache and throws
    void audit();
    // Debug, between two passes: compares every expert in VRAM with the store. Returns the number of wrong ones and prints the first few (some seconds)
    int verify();

    const ExpertCacheStats& stats() const { return st_; }
    void reset_stats();

private:
    struct Pool {
        int first = 0, n = 0;       // its layers
        int spare = 0;              // cells the policy keeps free
        double w = 1.0;             // score of a selection made now; it grows by 2^(1 / halflife) per token instead of every score shrinking
        std::vector<int> free{};    // cells without an expert, taken from the back
        std::vector<int> fresh{};   // the same, but the device table may still point at them: free after the next table update
        std::vector<std::pair<double, int>> missed{};   // (score, key): candidates for a refill copy
        int n_free() const { return static_cast<int>(free.size() + fresh.size()); }
    };
    struct Copy { int key, cell; void* ev; };   // refill copy in flight; ev: hipEvent_t
    struct Pass {                   // a pass that has ended, for poll()
        std::vector<int> ids;       // [ntok][nlayer][8]
        int ntok = 0, layer0 = 0, nlayer = 0;
        int landing = -1;           // cells it could land experts in; -1: a pass without lanes
        int missed = -1;            // Routes::missed
        bool refill = true;         // Routes::refill
    };

    void begin(void* stream, Updates* changes, maavo_pk::PSched* sched);
    void end(const Routes& r);
    void digest_ended();
    void digest(const Pass& p);
    void refill(Pool& P, int spare);
    void weakest(const Pool& P, int n);
    void finish_copies(bool wait);
    void place(int key, int cell);
    void evict(int key);
    void mark(int key);
    int collect_updates();
    void write_table(void* stream, int n);
    void apply_updates();
    void take_cells(int first, int last);
    void take_rows(int first, int last) { take_cells(first * n_trunk_, last * n_trunk_); }
    void return_rows(int first, int last);
    void write_rng();
    void zero_dev(void* p, std::size_t n);
    void copy_dev(void* dst, const void* src, std::size_t n, int wgs);
    void idle(const char* who) const;
    template <class F> void guarded(F&& f);
    std::size_t cell_bytes() const { return cfg_.pitch / static_cast<std::size_t>(n_trunk_); }
    std::uint8_t* cell_ptr(int cell) const;
    const std::uint8_t* lowest() const;    // row, by address
    std::uint64_t fill(Pool& P);
    const std::uint8_t* store_ptr(int key) const;
    Pool& pool_of(int layer) { return pools_[static_cast<std::size_t>(L_[static_cast<std::size_t>(layer)].pool)]; }

    // An expert is a key, layer * 256 + id. The cells are numbered row by row, those of the MTP block follow the ones of the arena's rows, and the rows outside of it come last.
    ExpertCacheCfg cfg_;
    std::uint8_t* rows_ = nullptr;         // row 0
    int n_trunk_ = 0;                      // trunk layers: cells per row
    int fixed_ = 0;                        // cells of the arena
    std::vector<std::uint8_t*> loose_;     // the rows outside of it
    std::vector<ExpertCacheLayer> L_;
    std::vector<Pool> pools_;
    std::vector<double> score_;            // [key]
    std::vector<int> where_;               // [key] cell of the expert; -1: not in VRAM
    std::vector<int> owner_;               // [cell] the expert that is in the cell or being copied into it, or kFree, kOff
    std::vector<std::uint64_t> bits_;      // [layer][4] experts in VRAM according to the device table
    std::vector<int> dirty_;               // experts that came or left since the last table update
    std::vector<char> is_dirty_;           // [key]
    std::vector<Pass> todo_;               // reused; the first n_todo_ wait for poll()
    std::size_t n_todo_ = 0;
    std::vector<int> land_;                // cells given to the running (or last) window pass
    int landing_ = -1;                     // Pass::landing of the running pass
    std::vector<std::pair<double, int>> weak_;   // (score, key): the weakest experts
    std::vector<Copy> copies_;
    std::vector<void*> events_;            // idle events
    int retired_ = 0, lent_ = 0;           // rows
    bool in_pass_ = false;
    std::string error_;
    ExpertCacheStats st_;

    void* stream_ = nullptr;               // copy_stream(); also for the work between passes
    std::unique_ptr<gpu::Launcher> ops_;   // cache_ops
    unsigned long long* list_[2] = {nullptr, nullptr};   // pinned lists of table changes: one is filled while a kernel may still read the other
    int cur_ = 0;
    std::uint8_t* stage_ = nullptr;        // pinned staging of the uploads and of the audit
};

} // namespace maavo::engine
