#pragma once
// GenerateBackend over the real GPU engine (task M9.1). Only public Engine / spec APIs are used. Built only when the GPU
// build is enabled (MAAVO_GPU); the CPU-only test build never compiles it.
//
// Decode modes:
//   plain        one token per engine pass (window N = 1 in window mode)
//   speculative  MTP draft of k tokens verified by one window pass (needs ExecMode::Window and EngineOptions::mtp); k fixed or adaptive.
// Both modes run engine::decode (M5.3: the one generation loop, per-token callback and cancellation). Greedy requests give the same tokens in
// both modes (M5.2 exactness); sampled requests (temperature > 0 / penalties, seeded) use exact speculative rejection sampling in the speculative mode, so
// the token distribution equals plain sampling. Sampling needs ExecMode::Window (the sampler reads the window pass's head logits).
// Prefill: ONE function, EngineBackend::prefill(). Default (M9.2): batched Engine::prefill (needs EngineOptions::prefill_chunk > 0); a sampled request draws the first
// token on the host from the last position's logits with the CPU reference sampler (same distribution and RNG as the GPU sampler). Selectable: teacher-forced
// windows of 4 positions (eval_window) in window mode, token by token otherwise.
// Prefix reuse: see prefix_plan.h; only without the MTP draft (the MTP cache would need the matching hidden states), and only
// when enabled explicitly. Default: every request resets the engine and prefills the whole prompt.
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/chat_format.h"
#include "server/backend.h"

namespace maavo::server {

struct EngineBackendOptions {
    std::string model_name = "qwen4-35b-a3b";
    int ctx = 4096;               // = EngineOptions::max_ctx the engine was opened with
    bool speculative = false;     // MTP draft + verify (engine opened with mtp = true, ExecMode::Window)
    int spec_k = 3;               // draft length 1..3 (fixed), the maximum when spec_adaptive
    bool spec_static_cost = false;   // M9.5b: adaptive controller with a static cost table (deterministic k), and a sampled request never shares its passes: reproducible output
    bool spec_table_cost = true;     // M7.21b: the adaptive controller uses the static cost table; false: measured times (one slow first round then fixes the draft length)
    int spec_sampled_k = 0;       // M9.5: > 0: sampled requests use this fixed draft length instead of the adaptive controller (a sampled request then never shares its passes, and its output is reproducible)
    bool spec_adaptive = false;   // adaptive draft length (engine::DraftController), 1..spec_k
    bool batched_prefill = true;  // M9.2: Engine::prefill (the engine must be opened with prefill_chunk > 0); false: teacher-forced windows
    bool prefix_reuse = false;    // experimental, see prefix_plan.h
    // M10.2 sessions (needs prefix_reuse with the engine's prefix cache, window mode): several conversation histories, one live in the engine, the others parked in a pinned
    // host pool (Engine::park). Requests are routed by longest prefix match or the X-Maavo-Session header (docs/design/m10_concurrency.md section 5.1). max_sessions <= 1: off
    // (one timeline, the behaviour before M10.2).
    int max_sessions = 1;
    std::size_t park_mib = 4096;  // pinned budget of the park pool, allocated in 256 MiB blocks on the first parks (park_prealloc: at startup)
    bool park_prealloc = false;
    bool park_incremental = true; // keep a parked session's image after its unpark and top it up at the next park (M10.2b); false: every park is a full copy (M10.2)
    bool evict_lru = false;       // eviction policy: false = predicted next use (session inter-arrival history), true = least recently used (the M10.2 policy)
    int park_ckpts = 3;           // prefix checkpoints a parked session keeps (the highest positions; pageable host RAM, about 63 MiB each)
    // M10.6a NVMe tier: a session evicted from the park pool (or the live session the policy drops) is written to a spill file instead of being lost, and read back when a request
    // routes to it. spill_gib = 0: off. spill_dir "": <user cache dir>/maavo/park. Each server run uses its own subdirectory run-<pid>-<nonce> (removed at exit; those of dead
    // processes are removed at start). spill_required: a spill tier that cannot be set up refuses the backend (true when the options were given explicitly); otherwise it is
    // reported as "unavailable: <reason>" in describe() and sessions run without it.
    std::size_t spill_gib = 0;
    std::string spill_dir;
    bool spill_required = false;
    int spill_threads = 4;        // reader / writer threads (requests in flight)
};

class EngineBackend final : public GenerateBackend {
public:
    // `engine` and `tokenizer` must outlive the backend. Returns nullptr + error when the options do not match the engine
    // (speculative without MTP or window mode, spec_k out of range).
    static std::unique_ptr<EngineBackend> create(engine::Engine& engine, const tok::Tokenizer& tokenizer, const EngineBackendOptions& opt, std::string& error);

    std::string model_name() const override { return opt_.model_name; }
    int context_length() const override { return opt_.ctx; }
    const ChatFormat& chat_format() const override { return qwen4::chat_format(); }
    std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const override { return tk_.encode(text, parse_special, false); }
    std::string piece(std::int32_t id) const override;
    bool is_eog(std::int32_t id) const override { return tk_.is_eog(id); }
    GenResult generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) override;
    bool supports_sampling() const override { return e_.exec_mode() == engine::ExecMode::Window; }
    bool supports_images() const override { return e_.vision_config() && opt_.batched_prefill; }   // M11.3b: create() has compared the vision file with image_preprocessing()
    std::string describe() const override;
    ~EngineBackend() override;
    // M10.6a: the spill tier as set up (empty when off) and its note (file system, NOCOW, or the reason it is unavailable)
    const std::string& spill_dir() const { return spill_run_dir_; }
    const std::string& spill_note() const { return spill_note_; }
    // test hook: the next spill write / restore fails (Engine::debug_spill_fault)
    void debug_freeze_spill_budget() { debug_spill_budget_ = spill_used_; }
    void debug_spill_fault(int kind) { e_.debug_spill_fault(kind); }

private:
    friend class ConcurrentBackend;   // M10.4: the concurrent scheduler (models/qwen4/server/scheduler.h) drives the engine, the sessions and the prefix cache of this backend
    EngineBackend(engine::Engine& e, const tok::Tokenizer& t, const EngineBackendOptions& o) : e_(e), tk_(t), opt_(o) {}
    // Evaluates prompt[start..) on top of the first `start` positions already in the engine; returns the token after the last one (greedy, or a draw
    // with RNG index 0 when sampling is on).
    std::int32_t prefill(const std::vector<std::int32_t>& prompt, int start, const GenOptions& opt, const CancelFn& cancel, bool& cancelled);

    engine::Engine& e_;
    const tok::Tokenizer& tk_;
    EngineBackendOptions opt_;
    std::vector<std::int32_t> fed_;   // tokens the engine has evaluated, in order (what prefix reuse compares against)
    // ---- M10.2 sessions ----
    struct Session {
        std::string id;
        engine::Engine::ParkedPtr park;   // null: the live session (its history is the engine's)
        int anchor = 0;                   // prompt length of its last request: a prompt that keeps this whole prefix continues the session
        std::uint64_t last_used = 0;
        double last_t = -1, gap = 0; int gaps = 0;   // arrival time (ms) of its last request and the moving average of its inter-arrival gaps (eviction prediction)
        int requests = 0;
        struct Spilled { std::string path; std::vector<std::int32_t> history; std::uint64_t tag = 0; std::size_t bytes = 0; };
        std::shared_ptr<Spilled> spill;   // M10.6a: set while the session lives in a spill file (park is null then)
    };
    bool sessions_on() const { return opt_.max_sessions > 1 && park_ok_; }
    // picks or creates the session of `prompt` and makes it live in the engine; appends the log fields to r. Throws on engine failures.
    void route(const std::vector<std::int32_t>& prompt, const std::string& hint, GenResult& r);
    // parks the live session (detach) to make room for another; evicts LRU parked sessions when the pool is full; drops it (logged) when it cannot be parked.
    void park_active(GenResult& r, bool keep_live, const std::string& protect);
    bool evict_lru(GenResult& r, const char* why, const std::string& protect);   // false: nothing parked to evict (the policy is opt_.evict_lru)
    // the session whose next request is expected furthest away (or, with opt_.evict_lru, the least recently used); "" when none qualifies. The live session is a candidate only with include_active.
    void evict_session(GenResult& r, const char* why, const std::string& id, const std::string& protect);
    // kind: 0 any session, 1 only sessions holding pool pages (a pool eviction), 2 only spilled sessions (the spill budget)
    std::string pick_victim(const std::string& protect, bool include_active, int kind = 1) const;
    // M10.6a: writes session s (its parked image img, or the live sequence when img is null) to a spill file; false (logged, counted) when it cannot
    bool spill_session(GenResult& r, Session& s, const engine::Engine::ParkedState* img, const std::string& protect);
    void spill_drop_file(Session& s);
    bool spill_setup(std::string& why);
    bool spill_on_ = false;
    std::string spill_run_dir_, spill_note_;
    std::uint64_t spill_nonce_ = 0, spill_seq_ = 0;
    std::size_t debug_spill_budget_ = 0;
    std::size_t spill_used_ = 0;
    long spill_n_ = 0, spill_fail_n_ = 0, restore_n_ = 0, restore_fail_n_ = 0, spill_evict_n_ = 0;
    double global_gap_ = 0; int global_gaps_ = 0;
    std::map<std::string, Session> sessions_;
    std::string active_;              // id of the live session, "": none
    std::uint64_t use_clock_ = 0;
    int next_id_ = 1;
    bool park_ok_ = false;
    std::string park_error_;
};

} // namespace maavo::server
