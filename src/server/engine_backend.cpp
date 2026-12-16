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
        if (opt.prefix_reuse && !engine.prefix_cache_enabled()) { error = "prefix reuse together with the MTP draft needs the engine's prefix cache (EngineOptions::prefix_cache_mib)"; return nullptr; }
    }
    // prefix reuse without window mode is allowed: Continue works in every mode, Rollback is only planned in window mode (window_start()).
    return std::unique_ptr<EngineBackend>(new EngineBackend(engine, tokenizer, opt));
}

std::string EngineBackend::piece(std::int32_t id) const {
    std::string s;
    tk_.append_piece(id, true, s);
    return s;
}

std::string EngineBackend::describe() const {
    std::string d = opt_.model_name + ", ctx " + std::to_string(opt_.ctx);
    d += opt_.speculative ? ", speculative (MTP k=" + std::to_string(opt_.spec_k) + (opt_.spec_adaptive ? " adaptive)" : ")") : ", plain";
    d += supports_sampling() ? ", sampling on" : ", greedy only (sampling needs --exec window)";
    d += opt_.prefix_reuse ? (e_.prefix_cache_enabled() ? ", prefix reuse ON (engine checkpoints)" : ", prefix reuse ON (experimental, live state only)") : ", prefix reuse off";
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
        engine::SpecConfig sc;
        sc.k = opt_.spec_k;
        sc.kmax = opt_.spec_k;
        sc.adaptive = opt_.spec_adaptive;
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
    } catch (const std::exception& ex) {
        r.stop = StopReason::Error;
        r.error = ex.what();
        fed_.clear();   // the engine state is unknown after a failure: the next request starts from a reset
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) { try { e_.reset(); } catch (...) {} }
    }
    return r;
}

} // namespace maavo::server
