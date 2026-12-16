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
#include "engine/engine.h"
#include "server/backend.h"

namespace maavo::server {

struct EngineBackendOptions {
    std::string model_name = "qwen4-35b-a3b";
    int ctx = 4096;               // = EngineOptions::max_ctx the engine was opened with
    bool speculative = false;     // MTP draft + verify (engine opened with mtp = true, ExecMode::Window)
    int spec_k = 3;               // draft length 1..3 (fixed), the maximum when spec_adaptive
    bool spec_static_cost = false;   // M9.5b: adaptive controller with a static cost table (deterministic k)
    int spec_sampled_k = 0;       // M9.5: > 0: sampled requests use this fixed draft length instead of the adaptive controller (the controller reads the clock, so its k differs between runs and a sampled output with it is not reproducible)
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
};

class EngineBackend final : public GenerateBackend {
public:
    // `engine` and `tokenizer` must outlive the backend. Returns nullptr + error when the options do not match the engine
    // (speculative without MTP or window mode, spec_k out of range).
    static std::unique_ptr<EngineBackend> create(engine::Engine& engine, const tok::Tokenizer& tokenizer, const EngineBackendOptions& opt, std::string& error);

    std::string model_name() const override { return opt_.model_name; }
    int context_length() const override { return opt_.ctx; }
    std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const override { return tk_.encode(text, parse_special, false); }
    std::string piece(std::int32_t id) const override;
    bool is_eog(std::int32_t id) const override { return tk_.is_eog(id); }
    GenResult generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) override;
    bool supports_sampling() const override { return e_.exec_mode() == engine::ExecMode::Window; }
    std::string describe() const override;

private:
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
    };
    bool sessions_on() const { return opt_.max_sessions > 1 && park_ok_; }
    // picks or creates the session of `prompt` and makes it live in the engine; appends the log fields to r. Throws on engine failures.
    void route(const std::vector<std::int32_t>& prompt, const std::string& hint, GenResult& r);
    // parks the live session (detach) to make room for another; evicts LRU parked sessions when the pool is full; drops it (logged) when it cannot be parked.
    void park_active(GenResult& r, bool keep_live, const std::string& protect);
    bool evict_lru(GenResult& r, const char* why, const std::string& protect);   // false: nothing parked to evict (the policy is opt_.evict_lru)
    // the session whose next request is expected furthest away (or, with opt_.evict_lru, the least recently used); "" when none qualifies. The live session is a candidate only with include_active.
    void evict_session(GenResult& r, const char* why, const std::string& id);
    std::string pick_victim(const std::string& protect, bool include_active) const;
    double global_gap_ = 0; int global_gaps_ = 0;
    std::map<std::string, Session> sessions_;
    std::string active_;              // id of the live session, "": none
    std::uint64_t use_clock_ = 0;
    int next_id_ = 1;
    bool park_ok_ = false;
    std::string park_error_;
};

} // namespace maavo::server
