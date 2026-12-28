#pragma once
// M10.4: concurrent scheduler of maavo-server (docs/design/m10_concurrency.md sections 2.9, 3, 5; docs/reports/task_m10.4_report.md).
//
// ConcurrentBackend wraps an EngineBackend with sessions (M10.2) and serves up to max_active generate() calls at once. One scheduler thread owns the engine; request threads
// enqueue a job and wait (their token callbacks run on the scheduler thread while they wait, as engine::decode runs them today).
//
// Model:
//   * The live sequence of the engine ("the primary", session 0 of an M10.3 pass) is where prefill runs and where the prefix checkpoints live. A request is admitted by routing it
//     exactly as EngineBackend::generate does (route: park the active session, unpark / restore / fork the request's), then its prompt is prefilled in pieces
//     (Engine::prefill_part) that together are bit-identical to one prefill() call, checkpoints included.
//   * Decoding sessions are either the primary or resident secondaries (Engine::ms_store, paged KV). While two or more requests decode, one Engine::eval_ms pass carries one token of
//     each (k = 0): continuous batching, sessions join and leave between passes. A prompt that is being prefilled owns the live sequence; its pieces alternate with the decoders'
//     passes (time share phi, 1024-token pieces while anyone decodes).
//   * One request alone takes today's path: one prefill call for the whole prompt, then engine::decode with speculation (the same code EngineBackend::generate runs); when another
//     request arrives, the decode yields at a round boundary (engine::GenHooks::yield, the state is plain decode's) and the session continues in shared passes.
//   * A session leaving the shared passes (alone again, or its next request) is made live again exactly: its park image (taken when it left the live sequence; it holds its prefix
//     checkpoints) is unparked, the rows decoded since are copied from its secondary (Engine::ms_load_extend), and the MTP cache, which shared passes do not advance, is caught up
//     from the hidden states logged after every pass (Engine::mtp_catchup). The end-of-turn checkpoint is taken then, on the same state as after a solo turn.
// Exactness: every token of a session equals serving it alone with the same build and flags, greedy, and sampled when the session decodes plain (--no-spec): a shared pass row is
// bit-identical to the session's own window pass (M10.3) and the sampled draw uses the same RNG index as plain decode. With speculation on, a sampled request that decodes in shared
// passes draws plain decode's realization from the point it joins (the distribution is exact; the realization of speculative sampling depends on k, M9.5). See the report.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "server/backend.h"
#include "models/qwen4/server/scheduler_detail.h"
#include "models/qwen4/server/engine_backend.h"

namespace maavo::server {

struct ConcurrencyOptions {
    int max_active = 4;             // requests served at once (decoding + prefilling + waiting for the GPU); 2..4
    std::size_t pool_mib = 2048;    // VRAM page pool of the resident secondaries (paged KV, 1024 positions x 1 QSA layer per page); taken at create() from the VRAM the engine left free
    double phi = 0.5;               // share of GPU time a waiting prefill gets while sessions decode
    int chunk = 1024;               // prefill piece while sessions decode (an even number)
    double prefill_wait_ms = 1000;  // bounded wait W_max (design 3.3): a new prompt waits up to this long while sessions decode (a lone decoder keeps its speculative solo decode); 0: at once
    double srpt_aging = 3.0;        // SRPT key = remaining prompt tokens - srpt_aging x wait ms (wait-time credit against starvation)
    bool batched_sampler = true;    // sampled rows of a shared pass: one sampler launch for all rows (false: one launch per row)
    std::size_t hidden_log_max = 16384;   // hidden-state rows logged per session for the MTP catch-up (32 KiB each); full logs require catch-up before another shared row
};

class ConcurrentBackend final : public GenerateBackend {
public:
    // `be` must outlive this object and must not be used by anyone else afterwards. Needs sessions (max_sessions > 1, prefix reuse with the engine's prefix cache), batched prefill
    // and the window exec mode. Allocates the M10.3 secondaries (max_active slots, ring 2) and the page pool.
    static std::unique_ptr<ConcurrentBackend> create(EngineBackend& be, const ConcurrencyOptions& opt, std::string& error);
    ~ConcurrentBackend() override;

    std::string model_name() const override { return be_.model_name(); }
    int context_length() const override { return be_.context_length(); }
    bool apply_template(const tok::ChatRequest& req, std::string& text, std::string& error, std::vector<tok::ImageSlot>& images) const override { return be_.apply_template(req, text, error, images); }
    std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const override { return be_.tokenize(text, parse_special); }
    std::string piece(std::int32_t id) const override { return be_.piece(id); }
    bool is_eog(std::int32_t id) const override { return be_.is_eog(id); }
    bool supports_sampling() const override { return be_.supports_sampling(); }
    GenResult generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) override;
    int max_concurrent() const override { return opt_.max_active; }
    std::string describe() const override;
    void status(std::vector<std::pair<std::string, double>>& out) const override;

    // test hooks
    struct Counters {
        long passes = 0, pass_rows = 0, solo_rounds_calls = 0, pieces = 0, yields = 0, vacates = 0, materializations = 0, catchup_rows = 0, admitted = 0, finished = 0, stalls = 0;
        long hidden_log_overflow = 0, ckpts_lost = 0, pages_peak = 0;
        double pass_ms = 0, piece_ms = 0, materialize_ms = 0;
    };
    Counters counters() const;
    std::size_t debug_arrivals() const { std::lock_guard<std::mutex> lk(mu_); return arrivals_.size(); }
    void debug_fail_catchup() { fail_catchup_ = true; }

private:
    struct Job;
    struct Resident;
    ConcurrentBackend(EngineBackend& be, const ConcurrencyOptions& o);
    void loop();
    void step();
    // phases
    void admit(Job& j);
    void prefill_piece(Job& j, int max_tokens, bool pause_on_arrival);
    void finish_prefill(Job& j, std::int32_t first);
    void solo_decode(Job& j, bool one_round, double deadline_ms = 0);   // one_round: yield after one speculative round (or one plain token); deadline_ms > 0: yield at that time
    bool is_bound(const Job& j) const;           // sampled with a reproducible speculative realization: never in shared passes
    void make_live(Job& j);
    int shared_pass(std::vector<Job*>& ds);       // rows evaluated (0: every decoder waits for pages, or finished before the pass)
    bool emit(Job& j, std::int32_t x);            // true: the job finished with this token
    void finish(Job& j, StopReason why);
    // live sequence and secondaries
    bool vacate_primary(const char* why);         // moves the decoding primary into a free secondary slot; false: none free
    bool materialize(const std::string& session, int slot, std::vector<std::vector<float>>& hlog, int hlog_pos0, GenResult* r);   // the session becomes the live sequence
    bool activate(const std::string& id, GenResult& r);   // park the active session, unpark / restore `id` (the target branch of EngineBackend::route)
    bool materialize_resident(std::size_t i);
    int free_slot() const;
    void log_hidden(Job& j, int row);
    long catch_up(const std::vector<std::vector<float>>& log, int start);
    void retire(Job& j);
    void publish();
    scheduler_detail::Completions<Job> completed_;
    engine::Engine::MsInfo capacity_;
    void note_pages();
    // the MTP cache is kept in step as a solo turn keeps it: only with speculation (plain decode does not advance it, and its end-of-turn checkpoint is then declined)
    bool track_mtp() const { return be_.opt_.speculative && e_.mtp_enabled(); }

    EngineBackend& be_;
    engine::Engine& e_;
    ConcurrencyOptions opt_;
    int slots_ = 0;
    std::vector<bool> slot_used_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job*> arrivals_;
    bool stop_ = false;
    std::thread th_;

    // scheduler-thread state
    std::vector<Job*> jobs_;                      // admitted or waiting, not finished
    std::vector<std::unique_ptr<Resident>> residents_;   // finished sessions whose final state is still in a secondary slot
    Job* live_job_ = nullptr;                     // the job that owns the live sequence (prefilling, or decoding as the primary); null: free
    double decode_credit_ms_ = 0;
    bool bound_turn_ = true;                      // alternation of a bound primary's rounds with the shared passes                 // time share: decode time owed to the decoders after the last prefill piece
    std::atomic<bool> fail_catchup_{false};
    std::atomic<bool> arrival_flag_{false};

    mutable std::mutex cmu_;
    Counters cnt_;
    std::atomic<int> n_jobs_{0}, n_decoding_{0}, n_prefilling_{0}, n_residents_{0};
};

} // namespace maavo::server
