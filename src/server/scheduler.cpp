#include "server/scheduler.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

#include "core/sampling.h"
#include "engine/spec.h"

namespace maavo::server {

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double mib(std::size_t b) { return static_cast<double>(b) / 1048576.0; }
int lcp_of(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}
void add_t(GenResult& r, const char* k, double v) {   // summed when recorded more than once
    for (auto& kv : r.timing) if (kv.first == k) { kv.second += v; return; }
    r.timing.emplace_back(k, v);
}
constexpr int kQsaPages = 11;   // pages a secondary takes per 1024 positions: 10 trunk QSA layers + the MTP block's (M10.3 report section 7)
}   // namespace

struct ConcurrentBackend::Job {
    const std::vector<std::int32_t>* prompt = nullptr;
    GenOptions opt;
    const TokenCallback* on_token = nullptr;
    const CancelFn* cancel = nullptr;
    GenResult r;
    bool done = false;
    enum class Phase { Queued, Prefill, Decode } phase = Phase::Queued;
    int n_prompt = 0;
    std::string session;
    engine::Engine::PrefillRun run;
    bool run_set = false;
    // decode
    std::int32_t pending = -1;
    bool pending_emitted = false;
    long n_done = 0;
    std::vector<std::int32_t> hist;           // prompt + delivered tokens
    int slot = 0;                             // 0: the live sequence (primary), else the secondary slot
    std::vector<std::vector<float>> hlog;     // hidden states h_q of q = hlog_pos0 .. (the MTP catch-up)
    int hlog_pos0 = -1;
    bool context_limited = false;
    // accounting
    double t_arrive = 0, t_admit = 0, t_admitted = 0, t_first = 0, t_end_pf = 0, t_last_piece_end = 0;
    long passes = 0, sum_c = 0, pieces = 0, chunk_waits = 0, solo_calls = 0, yields = 0, stalls = 0;
    double piece_ms = 0, pf_wait_ms = 0, callback_ms = 0, vacate_ms = 0, materialize_ms = 0, solo_ms = 0, pass_ms = 0;
    long catchup_rows = 0;
    engine::SpecStats ss;
    std::unique_ptr<engine::DraftController> ctl;
    bool client_cancel = false;
    Job* next_done = nullptr;
};

struct ConcurrentBackend::Resident {
    std::string session;
    int slot = 0;
    std::vector<std::vector<float>> hlog;
    int hlog_pos0 = -1;
};

ConcurrentBackend::ConcurrentBackend(EngineBackend& be, const ConcurrencyOptions& o) : be_(be), e_(be.e_), opt_(o) {}

std::unique_ptr<ConcurrentBackend> ConcurrentBackend::create(EngineBackend& be, const ConcurrencyOptions& opt, std::string& error) {
    if (opt.max_active < 2 || opt.max_active > 4) { error = "concurrency: max_active must be 2..4 (N <= 4 tokens per pass, one per session)"; return nullptr; }
    if (!be.sessions_on()) { error = "concurrency needs sessions (--sessions > 1 with --prefix-reuse and the engine's prefix cache)"; return nullptr; }
    if (be.opt_.max_sessions < opt.max_active) { error = "concurrency: --sessions (" + std::to_string(be.opt_.max_sessions) + ") must be at least the concurrent requests (" + std::to_string(opt.max_active) + ")"; return nullptr; }
    if (!be.opt_.batched_prefill || !be.e_.prefill_available()) { error = "concurrency needs the batched prefill"; return nullptr; }
    if (be.e_.exec_mode() != engine::ExecMode::Window) { error = "concurrency needs --exec window"; return nullptr; }
    if (opt.chunk < 2 || (opt.chunk & 1)) { error = "concurrency: the prefill piece must be an even number >= 2"; return nullptr; }
    if (!(opt.phi > 0 && opt.phi <= 1)) { error = "concurrency: phi must be in (0, 1]"; return nullptr; }
    std::unique_ptr<ConcurrentBackend> cb(new ConcurrentBackend(be, opt));
    if (!opt.hidden_log_max) { error = "concurrency: hidden_log_max must be positive"; return nullptr; }
    cb->slot_used_.assign(static_cast<std::size_t>(opt.max_active) + 1, false);
    cb->slots_ = opt.max_active;   // at most max_active - 1 decoders sit in slots while one prompt owns the live sequence; one spare for a finished session (resident)
    if (!be.e_.ms_configure(cb->slots_, 2, opt.pool_mib << 20, error)) { error = "concurrency: " + error; return nullptr; }
    cb->capacity_ = be.e_.ms_info();
    cb->th_ = std::thread([p = cb.get()] { p->loop(); });
    return cb;
}

ConcurrentBackend::~ConcurrentBackend() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    for (int s = 1; s <= slots_; ++s) if (slot_used_[static_cast<std::size_t>(s)]) e_.ms_drop(s);
}

std::string ConcurrentBackend::describe() const {
    const auto& mi = capacity_;
    char b[256];
    std::snprintf(b, sizeof b, ", concurrent: up to %d requests (shared passes k=0, %d secondary slots, page pool %.0f MiB = %d pages, rings %.0f MiB, prefill pieces %d while decoding, phi %.2f)",
                  opt_.max_active, slots_, mib(mi.pool_bytes), mi.pages, mib(mi.ring_bytes), opt_.chunk, opt_.phi);
    return be_.describe() + b;
}

ConcurrentBackend::Counters ConcurrentBackend::counters() const {
    std::lock_guard<std::mutex> lk(cmu_);
    return cnt_;
}

void ConcurrentBackend::status(std::vector<std::pair<std::string, double>>& out) const {
    const Counters c = counters();
    out.emplace_back("max_active", opt_.max_active);
    out.emplace_back("jobs", n_jobs_.load());
    out.emplace_back("decoding", n_decoding_.load());
    out.emplace_back("prefilling", n_prefilling_.load());
    out.emplace_back("residents", n_residents_.load());
    out.emplace_back("passes", static_cast<double>(c.passes));
    out.emplace_back("pass_rows", static_cast<double>(c.pass_rows));
    out.emplace_back("mean_c", c.passes ? static_cast<double>(c.pass_rows) / static_cast<double>(c.passes) : 0.0);
    out.emplace_back("pass_ms_mean", c.passes ? c.pass_ms / static_cast<double>(c.passes) : 0.0);
    out.emplace_back("prefill_pieces", static_cast<double>(c.pieces));
    out.emplace_back("solo_decode_calls", static_cast<double>(c.solo_rounds_calls));
    out.emplace_back("yields", static_cast<double>(c.yields));
    out.emplace_back("vacates", static_cast<double>(c.vacates));
    out.emplace_back("materializations", static_cast<double>(c.materializations));
    out.emplace_back("catchup_rows", static_cast<double>(c.catchup_rows));
    out.emplace_back("admitted", static_cast<double>(c.admitted));
    out.emplace_back("finished", static_cast<double>(c.finished));
    out.emplace_back("stalls", static_cast<double>(c.stalls));
    out.emplace_back("hidden_log_overflow", static_cast<double>(c.hidden_log_overflow));
    out.emplace_back("ckpts_lost", static_cast<double>(c.ckpts_lost));
    out.emplace_back("pages_peak", static_cast<double>(c.pages_peak));
    out.emplace_back("pages", static_cast<double>(capacity_.pages));
}

// ---- request side -------------------------------------------------------------------------------------------------------------------------------------------

GenResult ConcurrentBackend::generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) {
    Job j;
    j.prompt = &prompt;
    j.opt = opt;
    j.on_token = &on_token;
    j.cancel = &cancel;
    j.t_arrive = now_ms();
    j.n_prompt = static_cast<int>(prompt.size());
    j.r.n_prompt = j.n_prompt;
    // the checks of EngineBackend::generate, before the request takes a place in the scheduler
    if (opt.sampling.needs_sampler() && !supports_sampling()) { j.r.stop = StopReason::Error; j.r.error = "sampling needs the engine in window mode (--exec window)"; return j.r; }
    if (prompt.empty()) { j.r.stop = StopReason::Error; j.r.error = "empty prompt"; return j.r; }
    if (j.n_prompt >= be_.opt_.ctx) {
        j.r.stop = StopReason::Error;
        j.r.error = "prompt (" + std::to_string(j.n_prompt) + " tokens) does not fit the engine context (" + std::to_string(be_.opt_.ctx) + ")";
        return j.r;
    }
    if (opt.sampling.needs_sampler()) {
        const std::string why = opt.sampling.validate();
        if (!why.empty()) { j.r.stop = StopReason::Error; j.r.error = why; return j.r; }
    }
    std::unique_lock<std::mutex> lk(mu_);
    arrivals_.push_back(&j);
    arrival_flag_ = true;
    cv_.notify_all();
    cv_.wait(lk, [&] { return j.done; });
    return j.r;
}

// ---- scheduler thread ----------------------------------------------------------------------------------------------------------------------------------------

void ConcurrentBackend::loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (stop_) break;
            if (jobs_.empty() && arrivals_.empty() && (residents_.empty() || live_job_)) cv_.wait_for(lk, std::chrono::milliseconds(200), [&] { return stop_ || !arrivals_.empty(); });
            if (stop_) break;
        }
        try {
            step();
        } catch (const std::exception& ex) {
            // the engine state is unknown: every request in flight fails, every session that was decoding or resident loses its state (its park image is older than its history)
            std::fprintf(stderr, "concurrent scheduler: %s; failing %zu request(s), resetting the engine\n", ex.what(), jobs_.size());
            live_job_ = nullptr;
            while (!jobs_.empty()) {
                Job& j = *jobs_.back();
                if (j.phase != Job::Phase::Queued) be_.sessions_.erase(j.session);
                j.r.stop = StopReason::Error;
                j.r.n_generated = static_cast<int>(j.n_done);
                j.r.error = ex.what();
                retire(j);   // never retry catch-up, checkpointing or accounting
            }
            publish();
            for (auto& rs : residents_) { be_.sessions_.erase(rs->session); if (be_.active_ == rs->session) be_.active_.clear(); }
            residents_.clear();
            n_residents_ = 0;
            for (int s = 1; s <= slots_; ++s) if (slot_used_[static_cast<std::size_t>(s)]) { e_.ms_drop(s); slot_used_[static_cast<std::size_t>(s)] = false; }
            be_.active_.clear();
            try { e_.reset(); } catch (const std::exception& reset) { std::fprintf(stderr, "concurrent scheduler reset unavailable: %s\n", reset.what()); }
        }
        publish();
    }
    // shutdown: requests still waiting get an error
    std::vector<Job*> all = jobs_;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (Job* j : arrivals_) all.push_back(j);
        arrivals_.clear();
    }
    for (Job* j : all) { j->r.error = "server shutting down"; j->r.stop = StopReason::Error; retire(*j); }
    publish();
}

int ConcurrentBackend::free_slot() const {
    for (int s = 1; s <= slots_; ++s) if (!slot_used_[static_cast<std::size_t>(s)]) return s;
    return 0;
}

void ConcurrentBackend::step() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (!arrivals_.empty()) { jobs_.push_back(arrivals_.front()); arrivals_.pop_front(); }
        arrival_flag_ = false;
    }
    // cancelled before they started
    for (Job* j : std::vector<Job*>(jobs_))
        if (j->phase == Job::Phase::Queued && *j->cancel && (*j->cancel)()) { j->client_cancel = true; finish(*j, StopReason::Cancelled); }
    n_jobs_ = static_cast<int>(jobs_.size());
    if (jobs_.empty()) {
        n_decoding_ = 0;
        n_prefilling_ = 0;
        if (!residents_.empty() && !live_job_) materialize_resident(0);   // idle: move a finished session out of its slot (exact park of its state)
        return;
    }
    if (!live_job_ && !residents_.empty()) {   // the live sequence is free: a finished session leaves its slot first (slots and pages for the next ones)
        materialize_resident(0);
        return;
    }
    Job* pf = live_job_ && live_job_->phase == Job::Phase::Prefill ? live_job_ : nullptr;
    std::vector<Job*> dec, queued;
    for (Job* j : jobs_) {
        if (j->phase == Job::Phase::Decode) dec.push_back(j);
        else if (j->phase == Job::Phase::Queued) queued.push_back(j);
    }
    n_decoding_ = static_cast<int>(dec.size());
    n_prefilling_ = pf ? 1 : 0;
    const double t = now_ms();
    bool wait = false;            // a queued prompt is inside its bounded wait (decode first)
    double wait_deadline = 0;
    // A waiting decoder must be able to release its pages or flush its
    // hidden log even under a steady stream of new admissions.
    if (!live_job_) {
        const int free = e_.ms_info().pages_free;
        for (Job* d : dec) {
            if (d->hlog.size() >= opt_.hidden_log_max ||
                (e_.ms_n_past(d->slot) < be_.opt_.ctx && e_.ms_append_pages(d->slot, 1) > free)) {
                make_live(*d);
                return;
            }
        }
    }
    // ---- admission: the shortest remaining prompt first (SRPT), by its longest prefix match against the sessions' histories (an estimate of what routing reuses) ----
    // A session must have only one writer. Wait for its current turn before
    // routing a continuation, including an implicit match on the last anchor.
    if (!pf) std::erase_if(queued, [&](const Job* q) {
        for (const Job* d : dec) {
            if (!q->opt.session.empty()) {
                if (q->opt.session == d->session) return true;
                continue;
            }
            auto it = be_.sessions_.find(d->session);
            const int anchor = it == be_.sessions_.end() ? 0 : it->second.anchor;
            const int match = lcp_of(*q->prompt, d->hist);
            if (match >= d->n_prompt || (anchor > 0 && match >= anchor)) return true;
        }
        return false;
    });
    if (!pf && !queued.empty() && static_cast<int>(dec.size()) < opt_.max_active) {
        auto remaining = [&](const Job* j) {
            int best = 0;
            for (const auto& [id, s] : be_.sessions_) {
                const std::vector<std::int32_t>* h = nullptr;
                if (s.spill) h = &s.spill->history;
                else if (s.park) h = &engine::Engine::parked_history(*s.park);
                if (h) best = std::max(best, lcp_of(*j->prompt, *h));
            }
            if (j->run_set) best = std::max(best, j->run.pos0);
            return static_cast<double>(j->n_prompt - best) - opt_.srpt_aging * (t - j->t_arrive);
        };
        Job* q = *std::min_element(queued.begin(), queued.end(), [&](const Job* a, const Job* b) { return remaining(a) < remaining(b); });
        wait = !dec.empty() && t - q->t_arrive < opt_.prefill_wait_ms;
        if (wait) wait_deadline = q->t_arrive + opt_.prefill_wait_ms;
        if (!wait) {
            bool live_free = live_job_ == nullptr;
            if (!live_free && live_job_->phase == Job::Phase::Decode) live_free = vacate_primary("admit");
            if (!live_free) { wait = true; wait_deadline = t + 50; }   // no slot or pages to move the decoding primary out: try again shortly (it decodes meanwhile)
            if (live_free) {
                admit(*q);
                pf = live_job_ && live_job_->phase == Job::Phase::Prefill ? live_job_ : nullptr;
                queued.erase(std::find(queued.begin(), queued.end(), q));
                decode_credit_ms_ = 0;
            }
        }
        dec.clear();
        for (Job* j : jobs_) if (j->phase == Job::Phase::Decode) dec.push_back(j);
    }
    // ---- one action ----
    // Decoders that must keep their solo draft lengths (bound(): sampled with a reproducible speculative realization) never ride in shared passes: they decode as the
    // primary in solo rounds, alternating with the shared passes of the others.
    std::vector<Job*> shared, bound;
    for (Job* j : dec) (is_bound(*j) ? bound : shared).push_back(j);
    if (pf && !dec.empty()) {
        // time share: a prefill piece of `chunk` tokens, then decode passes for piece_ms * (1 - phi) / phi (bound decoders wait: the prefill owns the live sequence)
        if (decode_credit_ms_ > 0 && !shared.empty()) {
            const double t0 = now_ms();
            if (shared_pass(shared) == 0) decode_credit_ms_ = 0;   // every decoder waits for pages: the prefill goes on
            else decode_credit_ms_ -= now_ms() - t0;
            if (decode_credit_ms_ <= 0) ++pf->chunk_waits;
        } else {
            const double t0 = now_ms();
            prefill_piece(*pf, opt_.chunk, false);
            decode_credit_ms_ = shared.empty() ? 0 : (now_ms() - t0) * (1 - opt_.phi) / opt_.phi;
        }
        return;
    }
    if (pf) {
        // nobody decodes: the whole rest in one call (today's path; a prompt that arrives meanwhile waits for it, SRPT orders admissions only)
        prefill_piece(*pf, INT_MAX, false);
        return;
    }
    Job* lj = live_job_ && live_job_->phase == Job::Phase::Decode ? live_job_ : nullptr;
    if (!bound.empty()) {
        Job* b = lj && is_bound(*lj) ? lj : nullptr;
        if (!b) {
            // make one bound decoder the primary (the shared-capable primary moves into a secondary slot)
            if (lj) vacate_primary("bound");
            if (!live_job_) { make_live(*bound[0]); return; }
        } else if (shared.empty()) {
            // only bound decoders: the primary decodes alone until something arrives or a waiting prompt's bound ends (another bound decoder waits for it to finish)
            solo_decode(*b, false, wait ? wait_deadline : 0);
            return;
        } else if (bound_turn_) {
            bound_turn_ = false;
            solo_decode(*b, true);   // one speculative round
            return;
        } else {
            bound_turn_ = true;
            shared_pass(shared);
            return;
        }
    }
    if (shared.size() == 1 && (queued.empty() || wait) && bound.empty()) {
        // one decoder: today's path (speculative solo decode), until another request arrives or the bounded wait of a queued prompt ends
        Job& j = *shared[0];
        if (j.slot == 0 && live_job_ == &j) { solo_decode(j, false, wait ? wait_deadline : 0); return; }
        if (!live_job_) { make_live(j); return; }
    }
    if (!shared.empty()) {
        if (shared_pass(shared) > 0) return;
        // no row could run (pages): a decoder in a secondary slot becomes the live sequence when it is free (its pages go back to the pool)
        if (!live_job_)
            for (Job* j : jobs_)
                if (j->phase == Job::Phase::Decode && j->slot > 0) { make_live(*j); return; }
    }
    // queued work that cannot start yet (no secondary slot or pages for the decoding primary): move a finished session out of its slot if the live sequence allows it
    if (!residents_.empty() && !live_job_) { materialize_resident(0); return; }
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(5));
}

bool ConcurrentBackend::is_bound(const Job& j) const {
    const EngineBackendOptions& bo = be_.opt_;
    return bo.speculative && j.opt.sampling.needs_sampler() && (bo.spec_sampled_k > 0 || bo.spec_static_cost);
}

void ConcurrentBackend::make_live(Job& j) {
    // precondition: no job owns the live sequence; j decodes in secondary slot j.slot
    const double t0 = now_ms();
    if (!materialize(j.session, j.slot, j.hlog, j.hlog_pos0, &j.r)) throw std::runtime_error("concurrent scheduler: session " + j.session + " could not be made live");
    j.catchup_rows += static_cast<long>(j.hlog.size());
    j.hlog.clear();
    j.hlog_pos0 = -1;
    j.slot = 0;
    live_job_ = &j;
    j.materialize_ms += now_ms() - t0;
}

// ---- phases ---------------------------------------------------------------------------------------------------------------------------------------------------

void ConcurrentBackend::admit(Job& j) {
    GenResult& r = j.r;
    auto T = [&r](const char* k, double v) { add_t(r, k, v); };
    j.t_admit = now_ms();
    if (j.r.timing.empty()) T("conc_queue_ms", j.t_admit - j.t_arrive);
    try {
        // a finished session whose final state still sits in a secondary slot: make it live first if this request continues it (its park image is older than its history)
        for (std::size_t i = 0; i < residents_.size(); ++i) {
            const Resident& rs = *residents_[i];
            bool mine = !j.opt.session.empty() && j.opt.session == rs.session;
            if (!mine && j.opt.session.empty()) {
                auto it = be_.sessions_.find(rs.session);
                const int anchor = it != be_.sessions_.end() ? it->second.anchor : 0;
                mine = anchor > 0 && lcp_of(*j.prompt, e_.ms_sequence(rs.slot)) >= anchor;
            }
            if (mine) { materialize_resident(i); break; }
        }
        const bool resumed = j.run_set;
        be_.route(*j.prompt, j.opt.session, r);   // M10.2: the request's session is live afterwards
        int start = e_.prefix_restore(j.prompt->data(), j.n_prompt);
        be_.fed_.assign(j.prompt->begin(), j.prompt->begin() + start);
        const engine::Engine::PrefixInfo pi = e_.prefix_info();
        r.restore = pi.how;
        T("restore_ms", pi.restore_ms);
        T("restore_lcp", pi.lcp);
        T("restore_kept", pi.kept);
        T("ckpts", pi.n_ckpt);
        if (start == 0) be_.fed_.clear();
        if (!resumed || start < j.run.pos0 || ((start - j.run.pos0) & 1) != 0) {
            if (resumed) r.tags.emplace_back("conc_note", "\"resumed prefill restarted at " + std::to_string(start) + " (run start " + std::to_string(j.run.pos0) + ")\"");
            j.run.pos0 = start;
            r.n_prompt_reused = start;
        }
        j.run.end = j.n_prompt;
        j.run_set = true;
        j.session = be_.active_;
        j.phase = Job::Phase::Prefill;
        live_job_ = &j;
        j.t_admitted = now_ms();
        j.t_last_piece_end = j.t_admitted;
        if (!resumed) r.setup_ms = j.t_admitted - j.t_arrive;
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.admitted;
    } catch (const std::exception& ex) {
        r.error = ex.what();
        be_.fed_.clear();
        try { e_.reset(); } catch (...) {}
        if (be_.sessions_.count(be_.active_)) be_.sessions_.erase(be_.active_);
        be_.active_.clear();
        live_job_ = nullptr;
        j.slot = -1;
        finish(j, StopReason::Error);
    }
}

void ConcurrentBackend::prefill_piece(Job& j, int max_tokens, bool pause_on_arrival) {
    GenResult& r = j.r;
    auto T = [&r](const char* k, double v) { add_t(r, k, v); };
    const std::vector<std::int32_t>& prompt = *j.prompt;
    const int pos = e_.n_past();
    const int rem = j.n_prompt - pos;
    int n = std::min(rem, max_tokens);
    if (n < rem && ((pos + n - j.run.pos0) & 1) != 0) --n;   // pieces end an even number of positions after the run start (paired attention)
    if (n < 1) n = std::min(rem, 2);
    n = e_.prefill_piece_len(pos, n, rem, j.run.pos0);   // M6.6c: a non-final piece ends on a multiple of 64 with the chunked GDN scan
    const bool final_piece = pos + n == j.n_prompt;
    const bool sampled = j.opt.sampling.needs_sampler();
    bool client = false;
    struct Guard { engine::Engine& e; ~Guard() { e.set_prefill_cancel(nullptr); } } guard{e_};
    e_.set_prefill_cancel([&]() {
        if (*j.cancel && (*j.cancel)()) { client = true; return true; }
        return pause_on_arrival && arrival_flag_.load();
    });
    std::int32_t first = -1;
    std::vector<float> row;
    engine::Engine::PrefillLogits want;
    if (final_piece && sampled) {
        want.lo = j.n_prompt - 1;
        want.hi = j.n_prompt;
        want.fn = [&row, this](int, const float* lg) { row.assign(lg, lg + e_.n_vocab()); };
    }
    j.pf_wait_ms += now_ms() - j.t_last_piece_end;
    const double t0 = now_ms();
    const int done = e_.prefill_part(prompt.data() + pos, n, j.run, final_piece && !sampled ? &first : nullptr, final_piece && sampled ? &want : nullptr);
    const double t1 = now_ms();
    j.t_last_piece_end = t1;
    ++j.pieces;
    j.piece_ms += t1 - t0;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.pieces;
        cnt_.piece_ms += t1 - t0;
    }
    const engine::Engine::PrefillInfo& pf = e_.prefill_info();
    T("pf_engine_ms", pf.ms);
    T("pf_chunks", pf.chunks);
    T("pf_resume_inexact", pf.resume_inexact ? 1 : 0);
    T("pf_lend_ms", pf.lend_ms);
    T("pf_unlend_ms", pf.unlend_ms);
    T("pf_head_ms", pf.head_ms);
    T("pf_end_ckpt_ms", pf.end_ckpt_ms);
    if (client) {
        j.client_cancel = true;
        finish(j, StopReason::Cancelled);
        return;
    }
    if (done < n || pos + done < j.n_prompt) return;   // paused (another request arrived) or more pieces to go
    if (sampled) {
        if (row.empty()) throw std::runtime_error("batched prefill returned no logits for the last position");
        std::vector<sampling::Entry> ent;
        sampling::build_entries(prompt.data(), j.n_prompt, j.opt.sampling.penalty_last_n, e_.n_vocab(), ent);
        const sampling::Dist d = sampling::process(row.data(), e_.n_vocab(), j.opt.sampling, ent.data(), static_cast<int>(ent.size()));
        first = d.sample(sampling::rng64(j.opt.seed, 0, 0));
    }
    finish_prefill(j, first);
}

void ConcurrentBackend::finish_prefill(Job& j, std::int32_t first) {
    if (first < 0) throw std::runtime_error("prefill produced no token");
    j.t_end_pf = now_ms();
    j.r.prefill_ms = j.t_end_pf - j.t_admitted;
    be_.fed_.assign(j.prompt->begin(), j.prompt->end());
    if (j.opt.max_tokens <= 0) { finish(j, StopReason::MaxTokens); return; }
    j.phase = Job::Phase::Decode;
    j.pending = first;
    j.pending_emitted = false;
    j.slot = 0;
    j.hist = *j.prompt;
}

bool ConcurrentBackend::emit(Job& j, std::int32_t x) {
    if (be_.is_eog(x)) { finish(j, StopReason::Eog); return true; }
    ++j.n_done;
    j.hist.push_back(x);
    if (j.t_first == 0) j.t_first = now_ms();
    if (*j.on_token) {
        const double tc = now_ms();
        const bool go = (*j.on_token)(x);
        j.callback_ms += now_ms() - tc;
        if (!go) { finish(j, StopReason::Callback); return true; }
    }
    if (j.n_done >= j.opt.max_tokens) { finish(j, StopReason::MaxTokens); return true; }
    return false;
}

void ConcurrentBackend::solo_decode(Job& j, bool one_round, double deadline_ms) {
    // the live sequence decodes alone: engine::decode with the backend's speculation (EngineBackend::generate's decode), until it ends or another request arrives
    j.catchup_rows += catch_up(j.hlog, j.hlog_pos0);
    j.hlog.clear();
    j.hlog_pos0 = -1;
    const EngineBackendOptions& bo = be_.opt_;
    engine::GenParams gp;
    gp.max_new = j.opt.max_tokens;
    gp.sampling = j.opt.sampling;
    gp.seed = j.opt.seed;
    gp.ctx_limit = bo.ctx;
    gp.resume = j.pending_emitted;
    gp.resume_done = j.n_done;
    engine::GenHooks hooks;
    hooks.on_token = [&](std::int32_t x) {
        j.hist.push_back(x);
        if (j.t_first == 0) j.t_first = now_ms();
        return *j.on_token ? (*j.on_token)(x) : true;
    };
    hooks.cancel = [&]() { return *j.cancel && (*j.cancel)(); };
    int checks = 0;
    hooks.yield = [&]() { return one_round ? checks++ > 0 : arrival_flag_.load() || (deadline_ms > 0 && now_ms() >= deadline_ms); };   // one_round: the first check comes before the first round (spec) or token (plain resume)
    const bool sampled_now = j.opt.sampling.needs_sampler();
    engine::SpecConfig sc;
    sc.k = bo.spec_k;
    sc.kmax = bo.spec_k;
    sc.adaptive = bo.spec_adaptive;
    sc.static_cost = bo.spec_static_cost || bo.spec_table_cost;
    if (sampled_now && bo.spec_sampled_k > 0) { sc.adaptive = false; sc.k = sc.kmax = std::min(bo.spec_sampled_k, bo.spec_k); }
    if (bo.speculative && !j.ctl) j.ctl = std::make_unique<engine::DraftController>(sc);   // carried across this request's decode calls (same draft lengths as one call)
    gp.ctl = j.ctl.get();
    const std::vector<std::int32_t> prompt_ext = j.pending_emitted ? j.hist : *j.prompt;
    const double t0 = now_ms();
    const engine::GenOutcome o = engine::decode(e_, prompt_ext, j.pending, gp, [this](std::int32_t id) { return be_.is_eog(id); }, bo.speculative ? &sc : nullptr, &j.ss, hooks, nullptr);
    j.solo_ms += now_ms() - t0;
    j.callback_ms += o.callback_ms;
    ++j.solo_calls;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.solo_rounds_calls;
    }
    j.n_done = o.n_generated;
    j.context_limited = o.context_limited;
    switch (o.stop) {
        case engine::GenStop::Yield:
            j.pending = o.pending;
            j.pending_emitted = true;
            ++j.yields;
            { std::lock_guard<std::mutex> lk(cmu_); ++cnt_.yields; }
            return;
        case engine::GenStop::Eog: finish(j, StopReason::Eog); return;
        case engine::GenStop::MaxTokens: finish(j, StopReason::MaxTokens); return;
        case engine::GenStop::Callback: finish(j, StopReason::Callback); return;
        case engine::GenStop::Cancelled: j.client_cancel = true; finish(j, StopReason::Cancelled); return;
    }
}

long ConcurrentBackend::catch_up(const std::vector<std::vector<float>>& log, int start) {
    if (!track_mtp() || e_.mtp_past() >= e_.n_past()) return 0;
    auto rows = scheduler_detail::catchup_rows(log, start, e_.mtp_past(), e_.n_past());
    const int n = static_cast<int>(rows.size());
    if (fail_catchup_.exchange(false)) throw std::runtime_error("injected MTP catch-up failure");
    e_.mtp_catchup(rows.data(), n);
    std::lock_guard<std::mutex> lk(cmu_);
    cnt_.catchup_rows += n;
    return n;
}

void ConcurrentBackend::log_hidden(Job& j, int row) {
    if (!track_mtp()) return;
    j.hlog.emplace_back(static_cast<std::size_t>(e_.hidden_size()));
    e_.window_hidden_to_host(row, j.hlog.back().data());
}

int ConcurrentBackend::shared_pass(std::vector<Job*>& ds) {
    // first tokens from the prefill not delivered yet, cancellations, the context limit
    std::vector<Job*> part;
    int available = e_.ms_info().pages_free;
    for (Job* j : ds) {
        if (!j->pending_emitted) {
            j->pending_emitted = true;
            if (emit(*j, j->pending)) continue;
        }
        if (*j->cancel && (*j->cancel)()) { j->client_cancel = true; finish(*j, StopReason::Cancelled); continue; }
        const int np = j->slot > 0 ? e_.ms_n_past(j->slot) : e_.n_past();
        if (np >= be_.opt_.ctx) { j->context_limited = true; finish(*j, StopReason::MaxTokens); continue; }
        // Only the live sequence can catch up. A full secondary waits for
        // promotion just like a decoder that cannot grow its KV allocation.
        if (j->hlog.size() >= opt_.hidden_log_max && !j->slot) {
            j->catchup_rows += catch_up(j->hlog, j->hlog_pos0);
            j->hlog.clear();
            j->hlog_pos0 = -1;
        }
        if (j->hlog.size() >= opt_.hidden_log_max || !scheduler_detail::reserve_pages(available, e_.ms_append_pages(j->slot, 1))) {
            ++j->stalls;
            std::lock_guard<std::mutex> lk(cmu_);
            ++cnt_.stalls;
            continue;
        }
        part.push_back(j);
        if (part.size() == 4) break;
    }
    if (part.empty()) return 0;
    std::vector<engine::Engine::MsRun> runs;
    bool sampled = false;
    for (Job* j : part) {
        engine::Engine::MsRun x;
        x.sid = j->slot;
        x.tokens = &j->pending;
        x.n = 1;
        x.sampling = &j->opt.sampling;
        runs.push_back(x);
        if (j->opt.sampling.needs_sampler()) sampled = true;
        if (j->hlog_pos0 < 0 && track_mtp()) j->hlog_pos0 = j->slot > 0 ? e_.ms_n_past(j->slot) : e_.n_past();
    }
    std::int32_t am[4] = {-1, -1, -1, -1};
    const double t0 = now_ms();
    if (sampled) e_.eval_ms_keep(runs.data(), static_cast<int>(runs.size()), am);
    else e_.eval_ms(runs.data(), static_cast<int>(runs.size()), am, nullptr);
    std::int32_t next[4];
    int srow[4], ns = 0;
    for (std::size_t i = 0; i < part.size(); ++i) {
        Job& j = *part[i];
        log_hidden(j, static_cast<int>(i));
        next[i] = am[i];
        if (j.opt.sampling.needs_sampler()) srow[ns++] = static_cast<int>(i);
    }
    if (ns >= 2 && opt_.batched_sampler) {
        // one sampler launch for the sampled rows, each with its session's parameters, history, seed and RNG index (the draws equal per-row sample_row calls)
        const sampling::Params* sp[4];
        const std::int32_t* hp[4];
        int nh[4];
        std::uint64_t sd[4], ix[4];
        std::int32_t out[4];
        for (int k = 0; k < ns; ++k) {
            const Job& j = *part[static_cast<std::size_t>(srow[k])];
            sp[k] = &j.opt.sampling;
            hp[k] = j.hist.data();
            nh[k] = static_cast<int>(j.hist.size());
            sd[k] = j.opt.seed;
            ix[k] = static_cast<std::uint64_t>(j.n_done);
        }
        e_.sample_rows(srow, ns, sp, hp, nh, sd, ix, out);
        for (int k = 0; k < ns; ++k) next[srow[k]] = out[k];
    } else {
        for (int k = 0; k < ns; ++k) {
            const Job& j = *part[static_cast<std::size_t>(srow[k])];
            next[srow[k]] = e_.sample_row(srow[k], j.opt.sampling, j.hist.data(), static_cast<int>(j.hist.size()), j.opt.seed, static_cast<std::uint64_t>(j.n_done));
        }
    }
    const double dt = now_ms() - t0;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.passes;
        cnt_.pass_rows += static_cast<long>(part.size());
        cnt_.pass_ms += dt;
    }
    for (std::size_t i = 0; i < part.size(); ++i) {
        Job& j = *part[i];
        ++j.passes;
        j.sum_c += static_cast<long>(part.size());
        j.pass_ms += dt;
        j.pending = next[i];
        j.pending_emitted = true;
        emit(j, next[i]);
    }
    note_pages();
    return static_cast<int>(part.size());
}

void ConcurrentBackend::note_pages() {
    const engine::Engine::MsInfo mi = e_.ms_info();
    std::lock_guard<std::mutex> lk(cmu_);
    cnt_.pages_peak = std::max<long>(cnt_.pages_peak, mi.pages - mi.pages_free);
}

void ConcurrentBackend::finish(Job& j, StopReason why) {
    GenResult& r = j.r;
    auto T = [&r](const char* k, double v) { add_t(r, k, v); };
    r.stop = why;
    r.n_generated = static_cast<int>(j.n_done);
    r.context_limited = j.context_limited;
    const double tf = now_ms();
    if (j.t_end_pf > 0) r.decode_ms = tf - j.t_end_pf;
    const bool engine_ok = j.slot >= 0;
    if (engine_ok && live_job_ == &j) {
        // the live sequence: what EngineBackend::generate does after its decode (MTP in step first: the end-of-turn checkpoint needs it)
        live_job_ = nullptr;
        if (j.phase == Job::Phase::Decode) {
            j.catchup_rows += catch_up(j.hlog, j.hlog_pos0);
            const double t2 = now_ms();
            const bool took = e_.prefix_checkpoint();
            T("end_ckpt", took ? 1 : 0);
            r.end_ms = now_ms() - t2;
        }
        if (be_.sessions_.count(j.session)) be_.sessions_[j.session].anchor = std::min(j.n_prompt, e_.n_past());
    } else if (engine_ok && j.phase == Job::Phase::Decode && j.slot > 0) {
        // a secondary: its final state stays in the slot until the session is needed or the scheduler is idle (materialize_resident takes the end-of-turn checkpoint then)
        if (be_.sessions_.count(j.session)) be_.sessions_[j.session].anchor = std::min(j.n_prompt, e_.ms_n_past(j.slot));
        auto rs = std::make_unique<Resident>();
        rs->session = j.session;
        rs->slot = j.slot;
        rs->hlog = std::move(j.hlog);
        rs->hlog_pos0 = j.hlog_pos0;
        residents_.push_back(std::move(rs));
        n_residents_ = static_cast<int>(residents_.size());
    }
    // accounting (M9.3-style fields plus the scheduler's)
    T("conc_passes", static_cast<double>(j.passes));
    T("conc_mean_c", j.passes ? static_cast<double>(j.sum_c) / static_cast<double>(j.passes) : 0.0);
    T("conc_pass_ms", j.pass_ms);
    T("conc_pieces", static_cast<double>(j.pieces));
    T("conc_piece_ms", j.piece_ms);
    T("conc_chunk_waits", static_cast<double>(j.chunk_waits));
    T("conc_prefill_wait_ms", j.pf_wait_ms);
    T("conc_solo_calls", static_cast<double>(j.solo_calls));
    T("conc_solo_ms", j.solo_ms);
    T("conc_yields", static_cast<double>(j.yields));
    T("conc_stalls", static_cast<double>(j.stalls));
    T("conc_vacate_ms", j.vacate_ms);
    T("conc_materialize_ms", j.materialize_ms);
    T("conc_catchup_rows", static_cast<double>(j.catchup_rows));
    T("dec_callback_ms", j.callback_ms);
    T("dec_rounds", static_cast<double>(j.ss.rounds));
    T("dec_draft_ms", j.ss.draft_ms);
    T("dec_verify_ms", j.ss.verify_ms);
    if (j.t_first > 0) T("conc_ttft_ms", j.t_first - j.t_arrive);
    r.tags.emplace_back("conc", j.passes > 0 ? (j.solo_calls > 0 ? "mixed" : "shared") : "solo");
    retire(j);
}

void ConcurrentBackend::retire(Job& j) {
    jobs_.erase(std::remove(jobs_.begin(), jobs_.end(), &j), jobs_.end());
    n_jobs_ = static_cast<int>(jobs_.size());
    {
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.finished;
    }
    completed_.retire(j);
}

void ConcurrentBackend::publish() {
    if (completed_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    completed_.publish();
    cv_.notify_all();
}

// ---- live sequence and secondaries ----------------------------------------------------------------------------------------------------------------------------

bool ConcurrentBackend::vacate_primary(const char* why) {
    Job* j = live_job_;
    if (!j || j->phase != Job::Phase::Decode || j->hlog.size() >= opt_.hidden_log_max) return false;
    const int s = free_slot();
    if (s == 0) return false;
    const int np = e_.n_past();
    if (e_.ms_info().pages_free < kQsaPages * ((np + 1023) / 1024 + 1)) return false;
    const double t0 = now_ms();
    std::string err;
    if (!e_.ms_store(s, err)) throw std::runtime_error("concurrent scheduler: ms_store: " + err);
    slot_used_[static_cast<std::size_t>(s)] = true;
    j->slot = s;
    live_job_ = nullptr;   // the live sequence still holds the session (active in the backend); the next route parks it, with its prefix checkpoints
    j->vacate_ms += now_ms() - t0;
    (void)why;
    note_pages();
    std::lock_guard<std::mutex> lk(cmu_);
    ++cnt_.vacates;
    return true;
}

bool ConcurrentBackend::activate(const std::string& target, GenResult& r) {
    // the target branch of EngineBackend::route (unpark or spill restore of a session that is not live), without its request accounting
    const auto spill = be_.sessions_.at(target).spill;
    if (spill) {
        const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
        const engine::Engine::ParkedState* live_prev = be_.active_.empty() || !be_.sessions_.count(be_.active_) ? nullptr : be_.sessions_[be_.active_].park.get();
        const std::size_t live_need = be_.active_.empty() ? 0 : e_.park_need(live_prev);
        const bool into_pool = be_.opt_.park_incremental && pi.budget - pi.used >= spill->bytes + live_need;
        std::string err;
        engine::Engine::SpillRestorePtr job = e_.spill_restore_begin(spill->path, spill->tag, into_pool, err);
        be_.park_active(r, false, target);
        engine::Engine::SpillIo io;
        engine::Engine::ParkedPtr img;
        const bool ok = job && e_.spill_restore_finish(std::move(job), img, io, err);
        if (!ok && !job) e_.reset();
        auto& S = be_.sessions_.at(target);
        if (!ok) r.tags.emplace_back("spill_restore_error", err);
        if (ok) S.park = std::move(img);
        be_.spill_drop_file(S);
        be_.active_ = target;
        return ok;
    }
    if (!be_.sessions_.at(target).park) return false;
    be_.park_active(r, false, target);
    auto& S = be_.sessions_.at(target);
    engine::Engine::ParkIo io;
    std::string err;
    const bool ok = e_.unpark(*S.park, false, io, err, be_.opt_.park_incremental);
    if (!ok || !be_.opt_.park_incremental) S.park.reset();
    be_.active_ = target;
    return ok;
}

bool ConcurrentBackend::materialize(const std::string& session, int slot, std::vector<std::vector<float>>& hlog, int hlog_pos0, GenResult* rr) {
    // precondition: no job owns the live sequence
    const double t0 = now_ms();
    GenResult scratch;
    GenResult& r = rr ? *rr : scratch;
    std::string err;
    bool exact = true;
    if (be_.active_ != session) {
        if (be_.sessions_.count(session)) exact = activate(session, r);
        else {
            be_.park_active(r, false, "");
            EngineBackend::Session s;
            s.id = session;
            be_.sessions_[session] = std::move(s);
            be_.active_ = session;
            exact = false;
        }
    }
    // the live sequence is now the session at the point it left the live sequence (with its checkpoints), or empty when its image was lost
    bool ok = exact && e_.ms_load_extend(slot, err);
    if (!ok) {
        if (!e_.ms_load(slot, err)) throw std::runtime_error("concurrent scheduler: ms_load: " + err);
        std::lock_guard<std::mutex> lk(cmu_);
        ++cnt_.ckpts_lost;
        r.tags.emplace_back("conc_ckpts_lost", session);
    }
    e_.ms_drop(slot);
    slot_used_[static_cast<std::size_t>(slot)] = false;
    catch_up(hlog, hlog_pos0);
    std::lock_guard<std::mutex> lk(cmu_);
    ++cnt_.materializations;
    cnt_.materialize_ms += now_ms() - t0;
    return true;
}

bool ConcurrentBackend::materialize_resident(std::size_t i) {
    if (live_job_ || i >= residents_.size()) return false;
    std::unique_ptr<Resident> rs = std::move(residents_[i]);
    residents_.erase(residents_.begin() + static_cast<std::ptrdiff_t>(i));
    n_residents_ = static_cast<int>(residents_.size());
    materialize(rs->session, rs->slot, rs->hlog, rs->hlog_pos0, nullptr);
    e_.prefix_checkpoint();   // the end-of-turn checkpoint a solo turn takes right after its decode: same state
    return true;
}

} // namespace maavo::server
