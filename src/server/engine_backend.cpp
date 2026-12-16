#include "server/engine_backend.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>

#include "engine/spec.h"
#include "platform/platform.h"
#include "server/prefix_plan.h"

namespace maavo::server {

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}

std::unique_ptr<EngineBackend> EngineBackend::create(engine::Engine& engine, const tok::Tokenizer& tokenizer, const EngineBackendOptions& opt, std::string& error) {
    if (opt.speculative) {
        if (engine.exec_mode() != engine::ExecMode::Window) { error = "speculative decoding needs --exec window"; return nullptr; }
        if (!engine.mtp_enabled()) { error = "speculative decoding needs the engine to be opened with the MTP draft"; return nullptr; }
        if (opt.spec_k < 1 || opt.spec_k > 3) { error = "spec_k must be 1..3"; return nullptr; }
        if (opt.spec_sampled_k < 0 || opt.spec_sampled_k > 3) { error = "spec_sampled_k must be 0..3"; return nullptr; }
        if (opt.prefix_reuse && !engine.prefix_cache_enabled()) { error = "prefix reuse together with the MTP draft needs the engine's prefix cache (EngineOptions::prefix_cache_mib)"; return nullptr; }
    }
    // prefix reuse without window mode is allowed: Continue works in every mode, Rollback is only planned in window mode (window_start()).
    std::unique_ptr<EngineBackend> be(new EngineBackend(engine, tokenizer, opt));
    if (opt.max_sessions > 1) {   // M10.2: refused with the reason when the engine cannot park (no silent single-session fallback)
        if (!opt.prefix_reuse || !engine.prefix_cache_enabled()) { error = "sessions (max_sessions > 1) need prefix reuse with the engine's prefix cache (--prefix-reuse)"; return nullptr; }
        if (opt.park_ckpts < 0) { error = "park_ckpts must be >= 0"; return nullptr; }
        if (!engine.park_configure(opt.park_mib << 20, opt.park_prealloc, error)) { error = "sessions: " + error; return nullptr; }
        be->park_ok_ = true;
    }
    return be;
}

namespace {
int lcp_of(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}
double mib(std::size_t b) { return static_cast<double>(b) / 1048576.0; }
}   // namespace

std::string EngineBackend::pick_victim(const std::string& protect, bool include_active) const {
    const double now = now_ms();
    auto size_of = [&](const Session& s) -> std::size_t { return s.park ? engine::Engine::parked_pinned_bytes(*s.park) : 0; };
    std::string best;
    if (opt_.evict_lru) {
        for (const auto& [id, s] : sessions_)
            if (id != protect && (id != active_ || include_active) && (best.empty() || s.last_used < sessions_.at(best).last_used)) best = id;
        return best;
    }
    // Predicted next use: last arrival + the session's own mean inter-arrival gap (the mean over all sessions when it has none yet). The session expected furthest away goes first; under
    // round robin that is the one that just ran, which LRU would keep and then evict the next agent in turn. With no estimate at all, the largest image goes first.
    double best_t = 0;
    bool best_known = false;
    for (const auto& [id, s] : sessions_) {
        if (id == protect || (id == active_ && !include_active)) continue;
        double gap = s.gaps > 0 ? s.gap : (global_gaps_ > 0 ? global_gap_ : -1);
        const bool known = gap >= 0 && s.last_t >= 0;
        const double t = known ? s.last_t + gap : 0;
        bool take;
        if (best.empty()) take = true;
        else if (known != best_known) take = !known;                         // an unpredictable session goes before a predictable one
        else if (known) take = t > best_t || (t == best_t && s.last_used < sessions_.at(best).last_used);
        else take = size_of(s) > size_of(sessions_.at(best)) || (size_of(s) == size_of(sessions_.at(best)) && s.last_used < sessions_.at(best).last_used);
        if (take) { best = id; best_t = t; best_known = known; }
    }
    (void)now;
    return best;
}

bool EngineBackend::evict_lru(GenResult& r, const char* why, const std::string& protect) {
    const std::string vid = pick_victim(protect, false);
    if (vid.empty()) return false;
    evict_session(r, why, vid);
    return true;
}

void EngineBackend::evict_session(GenResult& r, const char* why, const std::string& vid) {
    auto v = sessions_.find(vid);
    const std::size_t pinned = v->second.park ? engine::Engine::parked_pinned_bytes(*v->second.park) : 0;
    const int np = v->second.park ? static_cast<int>(engine::Engine::parked_history(*v->second.park).size()) : 0;
    r.tags.emplace_back("evicted", v->first + "(" + why + "," + std::to_string(np) + "tok," + std::to_string(pinned >> 20) + "MiB)");
    sessions_.erase(v);   // its pages go back to the pool, its checkpoints are freed: the next request of that agent prefills from scratch
}

void EngineBackend::park_active(GenResult& r, bool keep_live, const std::string& protect) {
    if (active_.empty()) return;
    auto it = sessions_.find(active_);
    if (it == sessions_.end()) { active_.clear(); return; }
    // the live session may still hold the image it was unparked from: an incremental park (M10.2b) tops it up with the rows written since
    engine::Engine::ParkedPtr prev = std::move(it->second.park);
    const std::size_t need = e_.park_need(prev.get());
    if (need == 0) {   // nothing evaluated (a reset after an error, or a cancelled first prefill): nothing to keep
        r.tags.emplace_back("dropped", active_ + "(empty)");
        sessions_.erase(it);
        active_.clear();
        if (!keep_live) e_.reset();
        return;
    }
    // a full park gives the old image back first, so its pages count as free
    const std::size_t returned = (prev && !e_.park_is_incremental(prev.get())) ? engine::Engine::parked_pinned_bytes(*prev) : 0;
    it->second.park = prev;   // while sessions are compared and evicted the image stays attached to its session
    for (;;) {
        const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
        if (pi.budget - pi.used + returned >= need) break;
        // the live session is itself a candidate when it is going away (not a fork): if it is the one expected furthest away, it is dropped instead of a session that runs sooner
        const std::string vid = pick_victim(protect, !keep_live);
        if (vid.empty()) break;
        if (vid == active_) {
            r.tags.emplace_back("dropped", active_ + "(policy)");
            sessions_.erase(it);
            active_.clear();
            if (!keep_live) e_.reset();
            return;
        }
        evict_session(r, "pool", vid);
    }
    it->second.park.reset();
    engine::Engine::ParkIo io;
    std::string err;
    engine::Engine::ParkedPtr p = e_.park(keep_live, opt_.park_ckpts, io, err, std::move(prev));
    if (!p) {
        r.tags.emplace_back("park_error", "\"" + err + "\"");
        r.tags.emplace_back("dropped", active_ + "(park failed)");
        sessions_.erase(it);
        active_.clear();
        if (!keep_live) e_.reset();
        return;
    }
    it->second.park = std::move(p);
    r.tags.emplace_back("parked", active_);
    r.timing.emplace_back("park_ms", io.ms);
    r.timing.emplace_back("park_copy_ms", io.copy_ms);
    r.timing.emplace_back("park_alloc_ms", io.alloc_ms);
    r.timing.emplace_back("park_mib", mib(io.bytes));
    r.timing.emplace_back("park_tok", io.n_past);
    r.timing.emplace_back("park_ckpts", io.n_ckpt);
    r.timing.emplace_back("park_incr", io.incremental ? 1 : 0);
    active_.clear();
}

void EngineBackend::route(const std::vector<std::int32_t>& prompt, const std::string& hint, GenResult& r) {
    const double t0 = now_ms();
    const std::vector<std::int32_t> live = active_.empty() ? std::vector<std::int32_t>() : e_.sequence();
    auto hist = [&](const std::string& id, const Session& s) -> const std::vector<std::int32_t>& { return (id != active_ && s.park) ? engine::Engine::parked_history(*s.park) : live; };
    std::string target, how;
    int target_lcp = 0;
    if (!hint.empty()) {
        if (sessions_.count(hint)) { target = hint; how = "header"; target_lcp = lcp_of(prompt, hist(hint, sessions_[hint])); }
    } else {
        // a prompt that keeps the whole prompt of a session's last request continues that session (the normal agent turn); the longest such match wins, ties go to the most recent
        int best = -1;
        std::uint64_t best_used = 0;
        for (auto& [id, s] : sessions_) {
            const std::vector<std::int32_t>& h = hist(id, s);
            if (h.empty() || s.anchor <= 0) continue;
            const int L = lcp_of(prompt, h);
            if (L < s.anchor) continue;
            if (L > best || (L == best && s.last_used > best_used)) { best = L; best_used = s.last_used; target = id; }
        }
        if (!target.empty()) { how = "prefix"; target_lcp = best; }
    }
    std::string route;
    if (!target.empty()) {
        Session& S = sessions_[target];
        if (target == active_) {
            route = "live";
        } else {
            park_active(r, false, target);
            engine::Engine::ParkIo io;
            std::string err;
            if (!e_.unpark(*S.park, false, io, err, opt_.park_incremental)) {   // the engine is reset; the session continues from scratch; the image stays linked for an incremental park
                r.tags.emplace_back("unpark_error", "\"" + err + "\"");
                route = "unpark-failed";
            } else {
                route = "unpark";
                r.timing.emplace_back("unpark_ms", io.ms);
                r.timing.emplace_back("unpark_kv_ms", io.kv_ms);
                r.timing.emplace_back("unpark_copy_ms", io.copy_ms);
                r.timing.emplace_back("unpark_mib", mib(io.bytes));
                r.timing.emplace_back("unpark_tok", io.n_past);
            }
            if (route != "unpark" || !opt_.park_incremental) S.park.reset();   // a failed unpark leaves nothing to link to; otherwise the image stays (its checkpoints moved into the engine)
            active_ = target;
        }
    } else {
        // a new session (no session owns the prompt, or a new X-Maavo-Session name). It starts from the session that can give it the longest reusable prefix (a fork): the live one
        // (its state is copied out and the new session goes on with it), a parked one (unparked, its image kept), or nothing.
        std::string src;
        int best_k = 0;
        for (auto& [id, s] : sessions_) {
            const int k = (id != active_ && s.park) ? e_.park_probe(*s.park, prompt.data(), static_cast<int>(prompt.size())) : e_.prefix_probe(prompt.data(), static_cast<int>(prompt.size()));
            if (k > best_k) { best_k = k; src = id; }
        }
        const std::string id = hint.empty() ? "s" + std::to_string(next_id_++) : hint;
        if (!src.empty() && src == active_) {
            park_active(r, true, src);
            route = "fork-live";   // a failed park is in the park_error / dropped fields; the new session goes on with the live state either way
        } else if (!src.empty()) {
            park_active(r, false, src);
            engine::Engine::ParkIo io;
            std::string err;
            if (!e_.unpark(*sessions_[src].park, true, io, err)) {
                r.tags.emplace_back("unpark_error", "\"" + err + "\"");
                route = "fork-parked-failed";
            } else {
                route = "fork-parked";
                r.timing.emplace_back("unpark_ms", io.ms);
                r.timing.emplace_back("unpark_kv_ms", io.kv_ms);
                r.timing.emplace_back("unpark_copy_ms", io.copy_ms);
                r.timing.emplace_back("unpark_mib", mib(io.bytes));
                r.timing.emplace_back("unpark_tok", io.n_past);
            }
        } else {
            park_active(r, false, "");
            route = "new";
        }
        if (!src.empty()) r.tags.emplace_back("fork_from", src);
        while (static_cast<int>(sessions_.size()) + 1 > opt_.max_sessions)
            if (!evict_lru(r, "count", src)) break;
        Session s;
        s.id = id;
        sessions_[id] = std::move(s);
        active_ = id;
        target_lcp = best_k;
        how = hint.empty() ? "none" : "header";
    }
    Session& S = sessions_[active_];
    S.last_used = ++use_clock_;
    if (S.last_t >= 0) {   // inter-arrival history for the eviction prediction (moving average, weight 1/2 on the newest gap)
        const double gap = t0 - S.last_t;
        S.gap = S.gaps > 0 ? 0.5 * S.gap + 0.5 * gap : gap;
        ++S.gaps;
        global_gap_ = global_gaps_ > 0 ? 0.75 * global_gap_ + 0.25 * gap : gap;
        ++global_gaps_;
    }
    S.last_t = t0;
    ++S.requests;
    const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
    r.tags.emplace_back("session", active_);
    r.tags.emplace_back("route", route);
    r.tags.emplace_back("match", how);
    r.timing.emplace_back("route_lcp", target_lcp);
    r.timing.emplace_back("sessions", static_cast<double>(sessions_.size()));
    r.timing.emplace_back("pool_used_mib", mib(pi.used));
    r.timing.emplace_back("pool_alloc_mib", mib(pi.allocated));
    r.timing.emplace_back("route_ms", now_ms() - t0);
}

std::string EngineBackend::piece(std::int32_t id) const {
    std::string s;
    tk_.append_piece(id, true, s);
    return s;
}

std::string EngineBackend::describe() const {
    std::string d = opt_.model_name + ", ctx " + std::to_string(opt_.ctx);
    d += opt_.speculative ? ", speculative (MTP k=" + std::to_string(opt_.spec_k) + (opt_.spec_adaptive ? (opt_.spec_static_cost ? " adaptive, static cost table" : " adaptive") : "") + (opt_.spec_sampled_k > 0 ? ", sampled requests fixed k=" + std::to_string(std::min(opt_.spec_sampled_k, opt_.spec_k)) : "") + ")" : ", plain";
    d += supports_sampling() ? ", sampling on" : ", greedy only (sampling needs --exec window)";
    d += opt_.prefix_reuse ? (e_.prefix_cache_enabled() ? ", prefix reuse ON (engine checkpoints)" : ", prefix reuse ON (experimental, live state only)") : ", prefix reuse off";
    if (sessions_on()) d += ", sessions " + std::to_string(opt_.max_sessions) + " (park pool " + std::to_string(opt_.park_mib) + " MiB" + (opt_.park_prealloc ? " preallocated" : " on demand") +
                            ", " + std::to_string(opt_.park_ckpts) + " checkpoints per parked session)";
    else d += ", sessions off";
    return d;
}

std::int32_t EngineBackend::prefill(const std::vector<std::int32_t>& prompt, int start, const GenOptions& opt, const CancelFn& cancel, bool& cancelled) {
    cancelled = false;
    const int n = static_cast<int>(prompt.size());
    std::int32_t last = -1;
    if (opt_.batched_prefill) {
        // M9.2: one batched call for prompt[start..). Greedy: the engine returns the argmax after the last position. Sampled: the logits of the last position come
        // back on the host and the first token is a draw with RNG index 0 (what prefill_window does on the GPU).
        const std::int32_t* toks = prompt.data() + start;
        const int cnt = n - start;
        // M5.5: the engine polls the cancel function between chunks (about 0.8 s at 16K context); a cancelled prefill returns fewer tokens than asked
        struct CancelGuard {
            engine::Engine& e;
            ~CancelGuard() { e.set_prefill_cancel(nullptr); }
        } guard{e_};
        if (cancel) e_.set_prefill_cancel(cancel);
        if (opt.sampling.needs_sampler()) {
            std::vector<float> row;
            engine::Engine::PrefillLogits want;
            want.lo = n - 1;
            want.hi = n;
            want.fn = [&row, this](int, const float* lg) { row.assign(lg, lg + e_.n_vocab()); };
            if (e_.prefill(toks, cnt, nullptr, &want) < cnt) { cancelled = true; return -1; }
            if (row.empty()) throw std::runtime_error("batched prefill returned no logits for the last position");
            std::vector<sampling::Entry> ent;
            sampling::build_entries(prompt.data(), n, opt.sampling.penalty_last_n, e_.n_vocab(), ent);
            const sampling::Dist d = sampling::process(row.data(), e_.n_vocab(), opt.sampling, ent.data(), static_cast<int>(ent.size()));
            last = d.sample(sampling::rng64(opt.seed, 0, 0));
        } else {
            if (e_.prefill(toks, cnt, &last) < cnt) { cancelled = true; return -1; }
        }
    } else if (e_.exec_mode() == engine::ExecMode::Window) {
        // windows of 4 positions; with the MTP draft the MTP cache is caught up per window (start must be 0 then: prefix reuse is refused with MTP)
        last = engine::prefill_window(e_, prompt, opt_.speculative, &opt.sampling, opt.seed, start);
    } else {
        for (int p = start; p < n; ++p) {
            std::int32_t am = -1;
            e_.eval(prompt[static_cast<std::size_t>(p)], p, nullptr, p == n - 1 ? &am : nullptr);
            last = am;
        }
    }
    fed_.assign(prompt.begin(), prompt.end());
    return last;
}

GenResult EngineBackend::generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) {
    const double tg = now_ms();
    GenResult r;
    // M9.3: per-phase accounting. Faults are the whole process's (every thread: the gathers run on helper threads).
    auto T = [&r](const char* k, double v) { r.timing.emplace_back(k, v); };
    platform::FaultCounts fprev = platform::process_faults();
    auto faults = [&](const char* phase) {
        const platform::FaultCounts f = platform::process_faults();
        if (!f.ok || !fprev.ok) { if (r.timing_note.empty()) r.timing_note = "page faults " + (f.ok ? fprev.error : f.error); fprev = f; return; }
        r.timing.emplace_back(std::string(phase) + "_majflt", static_cast<double>(f.major - fprev.major));
        r.timing.emplace_back(std::string(phase) + "_minflt", static_cast<double>(f.minor - fprev.minor));
        fprev = f;
    };
    const engine::EngineStats st0 = e_.stats();
    r.n_prompt = static_cast<int>(prompt.size());
    if (opt.sampling.needs_sampler() && !supports_sampling()) { r.stop = StopReason::Error; r.error = "sampling needs the engine in window mode (--exec window)"; return r; }
    if (prompt.empty()) { r.stop = StopReason::Error; r.error = "empty prompt"; return r; }
    if (r.n_prompt >= opt_.ctx) {
        r.stop = StopReason::Error;
        r.error = "prompt (" + std::to_string(r.n_prompt) + " tokens) does not fit the engine context (" + std::to_string(opt_.ctx) + ")";
        return r;
    }
    try {
        if (opt_.batched_prefill && !e_.prefill_available()) throw std::runtime_error("batched prefill requested but the engine was opened without a prefill scratch");
        int start = 0;
        if (sessions_on()) route(prompt, opt.session, r);   // M10.2: the request's session is live in the engine afterwards
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) {
            // M7.1: the engine finds the longest usable common prefix (live state or a host checkpoint of the recurrent state) and resets itself when there is none
            start = e_.prefix_restore(prompt.data(), r.n_prompt);
            fed_.assign(prompt.begin(), prompt.begin() + start);
            const engine::Engine::PrefixInfo pi = e_.prefix_info();
            r.restore = pi.how;
            T("restore_ms", pi.restore_ms);
            T("restore_lcp", pi.lcp);
            T("restore_kept", pi.kept);
            T("ckpts", pi.n_ckpt);
        } else if (opt_.prefix_reuse && !opt_.speculative && static_cast<int>(fed_.size()) == e_.n_past()) {
            const bool window = e_.exec_mode() == engine::ExecMode::Window;
            const PrefixPlan plan = plan_prefix(fed_, window ? e_.window_start() : -1, prompt);
            if (plan.action == PrefixPlan::Action::Rollback) {
                e_.rollback(plan.keep);
                fed_.resize(static_cast<std::size_t>(plan.keep));
                start = plan.keep;
            } else if (plan.action == PrefixPlan::Action::Continue) {
                start = plan.keep;
            }
        }
        if (start == 0) {
            const double tr = now_ms();
            if (!(opt_.prefix_reuse && e_.prefix_cache_enabled())) e_.reset();
            fed_.clear();
            T("reset_ms", now_ms() - tr);
        }
        r.n_prompt_reused = start;
        const double t0 = now_ms();
        r.setup_ms = t0 - tg;
        faults("setup");
        const engine::Engine::PrefixInfo px0 = e_.prefix_info();
        bool cancelled = false;
        const std::int32_t first = prefill(prompt, start, opt, cancel, cancelled);
        const double t1 = now_ms();
        r.prefill_ms = t1 - t0;
        if (opt_.batched_prefill) {
            const engine::Engine::PrefillInfo& pf = e_.prefill_info();
            const engine::Engine::PrefixInfo px1 = e_.prefix_info();
            T("pf_engine_ms", pf.ms);
            T("pf_chunks", pf.chunks);
            T("pf_lend_ms", pf.lend_ms);
            T("pf_lend_sync_ms", pf.lend_sync_ms);
            T("pf_zero_ms", pf.zero_ms);
            T("pf_prep_ms", pf.prep_ms);
            T("pf_enqueue_ms", pf.enqueue_ms);
            T("pf_touch_ms", pf.touch_ms);
            T("pf_head_ms", pf.head_ms);
            T("pf_sync_ms", pf.sync_ms);
            T("pf_hook_ms", pf.hook_ms);
            T("pf_unlend_ms", pf.unlend_ms);
            T("pf_end_ckpt_ms", pf.end_ckpt_ms);
            T("pf_ckpt_taken", static_cast<double>(px1.taken - px0.taken));
            T("pf_ckpt_take_ms", px1.take_ms_total - px0.take_ms_total);
            T("pf_ckpt_alloc_ms", px1.alloc_ms_total - px0.alloc_ms_total);
            T("pf_prep_majflt", static_cast<double>(pf.prep_major));
            T("pf_touch_majflt", static_cast<double>(pf.touch_major));
            T("pf_outside_engine_ms", r.prefill_ms - pf.ms);   // host sampling of the first token, the call overhead
        }
        faults("prefill");
        if (cancelled) {   // aborted between prefill chunks: the engine holds a partial sequence, the next request starts from a reset
            r.stop = StopReason::Cancelled;
            fed_.clear();
            if (sessions_on() && sessions_.count(active_)) sessions_[active_].anchor = std::min(r.n_prompt, e_.n_past());   // M10.2: the prefix evaluated so far
            return r;
        }
        if (first < 0) throw std::runtime_error("prefill produced no token");
        if (opt.max_tokens <= 0) { r.stop = StopReason::MaxTokens; return r; }
        engine::GenParams gp;
        gp.max_new = opt.max_tokens;
        gp.sampling = opt.sampling;
        gp.seed = opt.seed;
        gp.ctx_limit = opt_.ctx;
        engine::GenHooks hooks;
        hooks.on_token = on_token;
        hooks.cancel = cancel;
        const bool sampled_now = opt.sampling.needs_sampler();
        engine::SpecConfig sc;
        sc.k = opt_.spec_k;
        sc.kmax = opt_.spec_k;
        sc.adaptive = opt_.spec_adaptive;
        sc.static_cost = opt_.spec_static_cost;
        if (sampled_now && opt_.spec_sampled_k > 0) { sc.adaptive = false; sc.k = sc.kmax = std::min(opt_.spec_sampled_k, opt_.spec_k); }   // M9.5: reproducible sampled output
        std::vector<std::int32_t> gen;
        engine::SpecStats ss;
        const engine::EngineStats sd0 = e_.stats();
        const engine::GenOutcome o = engine::decode(e_, prompt, first, gp, [this](std::int32_t id) { return tk_.is_eog(id); }, opt_.speculative ? &sc : nullptr, &ss, hooks, &gen);
        {
            const engine::EngineStats& sd1 = e_.stats();
            T("dec_callback_ms", o.callback_ms);
            T("dec_rounds", static_cast<double>(ss.rounds));
            T("dec_draft_ms", ss.draft_ms);
            T("dec_verify_ms", ss.verify_ms);
            T("dec_rollback_ms", ss.rollback_ms);
            T("dec_windows", static_cast<double>(sd1.win_calls - sd0.win_calls));
            T("dec_win_ms", sd1.win_total_ms - sd0.win_total_ms);
            T("dec_win_wait_ms", sd1.win_wait_ms - sd0.win_wait_ms);
            T("dec_win_post_ms", sd1.win_post_ms - sd0.win_post_ms);
            T("dec_gather_ms", sd1.win_gather_ms - sd0.win_gather_ms);
            T("dec_gather_rows", static_cast<double>(sd1.win_rows - sd0.win_rows));
            T("dec_gather_majflt", static_cast<double>(sd1.win_gather_major - sd0.win_gather_major));
            T("dec_gather_minflt", static_cast<double>(sd1.win_gather_minor - sd0.win_gather_minor));
            T("dec_prestage_jobs", static_cast<double>(sd1.prestage_jobs - sd0.prestage_jobs));
            T("dec_prestage_hits", static_cast<double>(sd1.prestage_hits - sd0.prestage_hits));
            T("dec_prestage_ms", sd1.prestage_ms - sd0.prestage_ms);
            T("dec_prestage_wait_ms", sd1.prestage_wait_ms - sd0.prestage_wait_ms);
            T("dec_prestage_majflt", static_cast<double>(sd1.prestage_major - sd0.prestage_major));
            if (const char* sv = std::getenv("MAAVO_M101_SPECSTATS"); sv && *sv == '1') {   // M10.1 debug: acceptance counts (reached / accepted per draft position, accepted-drafts histogram per draft length)
                T("spec_committed", static_cast<double>(ss.committed));
                for (int j = 1; j <= 3; ++j) { T(("spec_reached" + std::to_string(j)).c_str(), static_cast<double>(ss.reached[j])); T(("spec_accepted" + std::to_string(j)).c_str(), static_cast<double>(ss.accepted[j])); }
                for (int kk = 1; kk <= 3; ++kk)
                    for (int m = 0; m <= kk; ++m) T(("spec_h" + std::to_string(kk) + "_" + std::to_string(m)).c_str(), static_cast<double>(ss.accepted_hist[kk][m]));
            }
        }
        r.n_generated = static_cast<int>(o.n_generated);
        r.context_limited = o.context_limited;
        switch (o.stop) {
            case engine::GenStop::Eog: r.stop = StopReason::Eog; break;
            case engine::GenStop::MaxTokens: r.stop = StopReason::MaxTokens; break;
            case engine::GenStop::Callback: r.stop = StopReason::Callback; break;
            case engine::GenStop::Cancelled: r.stop = StopReason::Cancelled; break;
        }
        // tokens the engine has evaluated: the prompt, then the generated tokens up to the engine's position (the last delivered token is not evaluated yet)
        if (opt_.speculative) fed_.clear();
        else {
            const std::size_t extra = static_cast<std::size_t>(std::max(0, e_.n_past() - static_cast<int>(prompt.size())));
            fed_.insert(fed_.end(), gen.begin(), gen.begin() + static_cast<std::ptrdiff_t>(std::min(extra, gen.size())));
        }
        r.decode_ms = now_ms() - t1;
        faults("decode");
        const double t2 = now_ms();
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) {
            const bool took = e_.prefix_checkpoint();   // end of the turn (declined when the MTP cache lags behind: the prompt-end checkpoint stays)
            T("end_ckpt", took ? 1 : 0);
        }
        r.end_ms = now_ms() - t2;
        faults("end");
        if (sessions_on() && sessions_.count(active_)) sessions_[active_].anchor = std::min(r.n_prompt, e_.n_past());
    } catch (const std::exception& ex) {
        r.stop = StopReason::Error;
        r.error = ex.what();
        fed_.clear();   // the engine state is unknown after a failure: the next request starts from a reset
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) { try { e_.reset(); } catch (...) {} }
    }
    return r;
}

} // namespace maavo::server
