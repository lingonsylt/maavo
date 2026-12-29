#include "engine/spec.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "core/copy_draft.h"

namespace maavo::engine {

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
} // namespace

double DraftController::a_k(int k, int j) const {
    if (cfg_.mode_w <= 0) return a(j);
    return (kacc_[k][j] + cfg_.mode_w * a(j)) / (kreach_[k][j] + cfg_.mode_w);
}

double DraftController::a_opt(int k, int j) const {
    const double x = a_k(k, j);
    if (cfg_.ucb <= 0) return x;
    const double n = (cfg_.mode_w > 0 ? kreach_[k][j] + cfg_.mode_w : reach_[j] + kPriorW);
    return std::min(1.0, x + cfg_.ucb * std::sqrt(x * (1 - x) / n));
}

double DraftController::score(int k) const {
    double e = 1, p = 1;
    for (int j = 1; j <= k; ++j) { p *= a_opt(k, j); e += p; }
    return e / (tv_[k + 1] + td_[k]);
}

int DraftController::choose() {
    const int kmax = std::min(3, cfg_.kmax);
    if (!cfg_.adaptive) return cfg_.k;
    ++round_;
    for (int k = kmax; k >= 1; --k)       // measure every draft length once before trusting the model
        if (!td_seen_[k]) return k;
    int best = 1;
    for (int k = 2; k <= kmax; ++k)
        if (score(k) > score(best)) best = k;
    // the deeper acceptances are only observed in rounds that draft that deep: probe the deepest length now and then
    if (cfg_.explore_every > 0 && round_ % cfg_.explore_every == 0) return kmax;
    return best;
}

void DraftController::update(int k, int m, double draft_ms, double verify_ms) {
    for (int j = 1; j <= 3; ++j) { acc_[j] *= cfg_.decay; reach_[j] *= cfg_.decay; }
    for (int kk = 1; kk <= 3; ++kk)
        for (int j = 1; j <= 3; ++j) { kacc_[kk][j] *= cfg_.decay; kreach_[kk][j] *= cfg_.decay; }
    for (int j = 1; j <= k && j <= m + 1; ++j) { kreach_[k][j] += 1; if (j <= m) kacc_[k][j] += 1; }
    for (int j = 1; j <= k && j <= m + 1; ++j) { reach_[j] += 1; if (j <= m) acc_[j] += 1; }
    if (cfg_.static_cost) return;
    if (!td_seen_[k]) { td_[k] = draft_ms; td_seen_[k] = true; } else td_[k] += 0.1 * (draft_ms - td_[k]);
    if (!tv_seen_[k + 1]) { tv_[k + 1] = verify_ms; tv_seen_[k + 1] = true; } else tv_[k + 1] += 0.1 * (verify_ms - tv_[k + 1]);
}

std::int32_t prefill_window(Engine& e, const std::vector<std::int32_t>& prompt, bool mtp, const sampling::Params* sp, std::uint64_t seed, int start) {
    if (prompt.empty()) throw std::runtime_error("prefill_window: empty prompt");
    if (mtp && start != 0) throw std::runtime_error("prefill_window: the MTP cache is only filled by a prefill from position 0");
    const bool sampled = sp && sp->needs_sampler();
    std::int32_t am[4] = {};
    std::int32_t last = -1;
    int last_w = 0;
    const int n = static_cast<int>(prompt.size());
    for (int p = start; p < n; p += 4) {
        const int w = std::min(4, n - p);
        const bool final_window = p + w >= n;
        if (sampled && final_window) e.eval_window_keep(prompt.data() + p, w, p, am);
        else e.eval_window(prompt.data() + p, w, p, am, nullptr);
        last = am[w - 1];
        last_w = w;
        if (mtp) {
            int hsel[4];
            for (int i = 0; i < w; ++i) hsel[i] = i - 1;   // position p + i takes h_{p+i-1}: window slot i - 1, or the kept hidden state of the previous window
            e.mtp_draft(p, prompt.data() + p, hsel, w, 0, nullptr);
            e.mtp_keep_hidden(w - 1);
        }
    }
    if (sampled && last_w > 0) last = e.sample_row(last_w - 1, *sp, prompt.data(), n, seed, 0);
    return last;
}

// M9.5b debug (MAAVO_M95B_TRACE=1): one line per verified row: absolute position, window size N, row, argmax, top-2 ids and logits, row hash. Greedy only.
static bool m95b_trace() {
    static const bool on = [] { const char* tv = std::getenv("MAAVO_M95B_TRACE"); return tv && *tv == '1'; }();
    return on;
}
static void m95b_row(Engine& e, int row, int pos, int n, int j, std::int32_t am) {
    std::int32_t id[2]; float v[2]; std::uint64_t h;
    e.debug_row(row, id, v, &h);
    std::fprintf(stderr, "M95B pos=%d N=%d row=%d am=%d top=%d:%.9g,%d:%.9g h=%016llx\n", pos, n, j, am, id[0], v[0], id[1], v[1], static_cast<unsigned long long>(h));
}

// V1: MAAVO_SPEC_GATE, see SpecConfig::gate
const sampling::DraftGate& env_draft_gate() {
    env_copy_min();
    static const sampling::DraftGate g = [] {
        sampling::DraftGate r;
        const char* v = std::getenv("MAAVO_SPEC_GATE");
        if (!v || !*v || std::string(v) == "0") return r;
        if (std::string(v) == "1") { r.first = 0.9; r.second = 0.7; }
        else if (std::sscanf(v, "%lf,%lf", &r.first, &r.second) != 2 || !(r.first > 0 && r.first <= 1 && r.second > 0 && r.second <= 1))
            throw std::runtime_error("MAAVO_SPEC_GATE: expected 0, 1 or <first>,<second> in (0, 1], got '" + std::string(v) + "'");
        std::fprintf(stderr, "decode: confidence gate on for sampled rounds (first %g, second %g)\n", r.first, r.second);
        return r;
    }();
    return g;
}

int env_copy_min() {
    static const int m = [] {
        const char* v = std::getenv("MAAVO_SPEC_COPY");
        if (!v || !*v || std::string(v) == "0") return 0;
        const char* end = v + std::string(v).size();
        int r = 0;
        const auto res = std::from_chars(v, end, r);
        if (res.ec != std::errc() || res.ptr != end || r < 4 || r > 1024) throw std::runtime_error("MAAVO_SPEC_COPY: expected 0 or the least number of matching tokens (4..1024), got '" + std::string(v) + "'");
        std::fprintf(stderr, "decode: drafts are copied from the text after %d matching tokens\n", r);
        return r;
    }();
    return m;
}

GenOutcome decode(Engine& e, const std::vector<std::int32_t>& prompt, std::int32_t first, const GenParams& gp, const EogFn& is_eog, const SpecConfig* spec, SpecStats* stats,
                  const GenHooks& hooks, std::vector<std::int32_t>* out) {
    GenOutcome o;
    const sampling::Params& sp = gp.sampling;
    const bool sampled = sp.needs_sampler();
    if (spec) {
        if (!e.mtp_enabled()) throw std::runtime_error("decode: the engine was opened without the MTP draft");
        if (!spec->adaptive && (spec->k < 1 || spec->k > 3)) throw std::runtime_error("decode: fixed k must be 1..3");
    }
    if (sampled) {
        const std::string why = sp.validate();
        if (!why.empty()) throw std::runtime_error("decode: " + why);
    }
    const double t_start = now_ms();
    auto finish = [&]() { o.decode_s = (now_ms() - t_start) * 1e-3; return o; };
    if (gp.max_new <= 0) { o.stop = GenStop::MaxTokens; return finish(); }
    std::optional<CopyFinder> copies;
    if (spec)
        if (const int m = spec->copy_min ? spec->copy_min : env_copy_min(); m > 0) copies.emplace(m, static_cast<std::int32_t>(e.config().n_vocab));
    std::vector<std::int32_t> hist;   // prompt + delivered tokens (the view of the penalties and of the copied drafts)
    const bool keep_hist = sampled || copies;
    if (keep_hist) hist = prompt;
    if (gp.resume) o.n_generated = gp.resume_done;   // M10.4: `first` and the tokens before it were delivered already (hist includes them: the caller passes prompt + delivered)
    bool skip_emit = gp.resume;
    // Delivers one token; returns true when the generation ends with the stop reason in o.stop.
    auto emit = [&](std::int32_t x) -> bool {
        if (is_eog(x)) { o.stop = GenStop::Eog; return true; }
        ++o.n_generated;
        if (out) out->push_back(x);
        if (keep_hist) hist.push_back(x);
        if (hooks.on_token) {
            const double tc = now_ms();
            const bool go = hooks.on_token(x);
            o.callback_ms += now_ms() - tc;
            if (!go) { o.stop = GenStop::Callback; return true; }
        }
        if (o.n_generated >= gp.max_new) { o.stop = GenStop::MaxTokens; return true; }
        return false;
    };
    auto cancelled = [&]() { return hooks.cancel && hooks.cancel(); };
    auto yielded = [&]() { return hooks.yield && hooks.yield(); };

    if (!spec) {
        std::int32_t next = first;
        for (;;) {
            if (cancelled()) { o.stop = GenStop::Cancelled; return finish(); }
            if (skip_emit) skip_emit = false;
            else if (emit(next)) return finish();
            if (yielded()) { o.stop = GenStop::Yield; o.pending = next; return finish(); }
            const int pos = e.n_past();
            if (gp.ctx_limit > 0 && pos >= gp.ctx_limit) { o.stop = GenStop::MaxTokens; o.context_limited = true; return finish(); }
            std::int32_t am = -1;
            if (sampled) {
                e.eval_window_keep(&next, 1, pos, &am);
                next = e.sample_row(0, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated));
            } else if (e.exec_mode() == ExecMode::Window) {
                if (m95b_trace()) {
                    e.eval_window_keep(&next, 1, pos, &am);
                    m95b_row(e, 0, pos, 1, 0, am);
                } else
                    e.eval_window(&next, 1, pos, &am, nullptr);   // as in M5.2: the N = 1 window pass is the greedy reference
                next = am;
            } else {
                e.eval(next, pos, nullptr, &am);   // other execution modes (no window pass)
                next = am;
            }
        }
    }

    // ---- speculative ----
    SpecStats local;
    SpecStats& st = stats ? *stats : local;
    DraftController ctl_local(*spec);
    DraftController& ctl = gp.ctl ? *gp.ctl : ctl_local;
    const sampling::DraftGate gate = !sampled || sp.greedy() || !spec->adaptive ? sampling::DraftGate{} : spec->gate.on() ? spec->gate : env_draft_gate();   // V1
    std::int32_t pend = first;
    // catch-up list of the next MTP call
    std::int32_t ctoks[8];
    int hsel[8];
    int nc = 1, cpos0 = e.n_past();
    ctoks[0] = pend;
    hsel[0] = -1;
    if (!skip_emit && emit(pend)) return finish();
    // V7: before the first draft and never again in this call. A resumed request passes prompt + delivered tokens; only its prompt counts, so it drafts as without the pause.
    e.mtp_request_rows(prompt.data(), static_cast<int>(prompt.size() - (gp.resume ? std::min<std::size_t>(prompt.size(), static_cast<std::size_t>(gp.resume_done)) : 0)));
    // M9.5b: leaves the engine where plain decode would be when the request ends at the token that sits at position tgt (that token is not evaluated), with the MTP cache in step.
    // Without this, a request ending mid-window leaves evaluated positions the plain run does not have, and the MTP cache lags: the next turn then cannot continue the live state
    // (and the end-of-turn checkpoint is declined), so it re-prefills the previous turn's tokens from an older checkpoint and sees prefill-computed KV rows where plain decode has
    // decode-computed ones. The catch-up list (cpos0, ctoks, hsel, nc) must already describe the positions [cpos0, P + 1) of the round that ended.
    auto settle = [&](int tgt) {
        if (e.n_past() > tgt) e.rollback(tgt);
        const int c = tgt - cpos0;
        if (c > 0) e.mtp_draft(cpos0, ctoks, hsel, c, 0, nullptr);
        if (c >= 0 && c < nc && hsel[c] >= 0) e.mtp_keep_hidden(hsel[c]);
    };
    for (;;) {
        if (cancelled()) { o.stop = GenStop::Cancelled; settle(e.n_past()); return finish(); }
        if (yielded()) { o.stop = GenStop::Yield; o.pending = pend; settle(e.n_past()); return finish(); }
        const int P = e.n_past();
        if (gp.ctx_limit > 0 && P >= gp.ctx_limit) {
            o.stop = GenStop::MaxTokens;
            o.context_limited = true;
            settle(P);
            return finish();
        }
        const int room = gp.ctx_limit > 0 ? gp.ctx_limit - P - 1 : 3;
        std::int32_t drafts[4] = {};
        const int copied = copies && room > 0 ? copies->find(hist, std::min({3, spec->kmax, room}), drafts) : 0;
        int k = copied ? copied : std::min(gate.on() ? std::min(3, spec->kmax) : ctl.choose(), room);   // with the gate: the most drafts this round may use
        if (k == 0) {
            // Only pend fits. Catch up before replacing the previous window's hidden rows.
            e.mtp_draft(cpos0, ctoks, hsel, nc, 0, nullptr);
            std::int32_t next;
            if (sampled) {
                e.eval_window_keep(&pend, 1, P, &next);
                next = e.sample_row(0, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated));
            } else {
                e.eval_window(&pend, 1, P, &next);
            }
            e.mtp_keep_hidden(0);
            if (!is_eog(next)) ++st.committed;
            if (!emit(next)) {
                if (cancelled()) o.stop = GenStop::Cancelled;
                else if (yielded()) { o.stop = GenStop::Yield; o.pending = next; }
                else { o.stop = GenStop::MaxTokens; o.context_limited = true; }
            }
            return finish();
        }
        static const bool k_trace = [] { const char* tv = std::getenv("MAAVO_M95_HASH"); return tv && *tv == '1'; }();
        if (k_trace && spec->adaptive && !gate.on() && !copied)   // M9.5: draft length per round (off by default)
            std::fprintf(stderr, "M95 k n_gen=%ld k=%d\n", o.n_generated, k);
        const double t0 = now_ms();
        const bool fused = sampled && e.round_ready(sp);
        if (sampled && !fused)
            if (const char* why = e.round_blocker(sp)) e.note_round_ordinary(why);
        Engine::RoundResult rr;
        std::int32_t am[4] = {};
        int steps = copied ? 0 : k;
        if (copied && fused) {
            rr = e.copy_round(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), pend, P, drafts, am);
        } else if (copied) {
            e.mtp_draft(cpos0, ctoks, hsel, nc, 0, nullptr);
        } else if (fused) {
            rr = e.sampled_round(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), pend, P, drafts, am,
                                 gate.on() ? &gate : nullptr);
            k = rr.k;
            steps = rr.steps;
        } else {
            e.prestage_window(pend, P);   // M9.3: the verify window starts with pend at P: its rows are gathered on a host thread while the MTP draft runs
            if (gate.on()) k = e.mtp_draft_gated(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), gate, drafts, &steps);
            else if (sampled) e.mtp_draft_sampled(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), drafts);
            else e.mtp_draft(cpos0, ctoks, hsel, nc, k, drafts);
        }
        const double t1 = fused ? t0 + rr.draft_ms : now_ms();
        for (int j = 0; j < k; ++j)
            if (drafts[j] < 0 || static_cast<std::uint32_t>(drafts[j]) >= e.config().n_vocab)
                throw std::runtime_error("decode: mtp_draft returned token id " + std::to_string(drafts[j]) + " for draft " + std::to_string(j + 1) + " of " + std::to_string(k) + " (round " + std::to_string(st.rounds) + ", ncatch " + std::to_string(nc) + ")");
        std::int32_t win[4];
        win[0] = pend;
        for (int j = 0; j < k; ++j) win[1 + j] = drafts[j];
        int m = 0;
        std::int32_t final_tok = 0;
        double t_s = 0;
        if (fused) {
            m = rr.v.accepted;
            final_tok = rr.v.token;
        } else if (sampled) {
            e.eval_window_keep(win, k + 1, P, am);
            const double ts0 = now_ms();
            const Engine::VerifyResult vr = copied ? e.verify_copied(k, sp, hist.data(), static_cast<int>(hist.size()), drafts, gp.seed, static_cast<std::uint64_t>(o.n_generated))
                                                   : e.spec_verify(k, sp, hist.data(), static_cast<int>(hist.size()), drafts, gp.seed, static_cast<std::uint64_t>(o.n_generated));
            t_s = now_ms() - ts0;
            m = vr.accepted;
            final_tok = vr.token;
        } else {
            if (m95b_trace()) {
                e.eval_window_keep(win, k + 1, P, am);
                for (int j = 0; j < k + 1; ++j) m95b_row(e, j, P + j, k + 1, j, am[j]);
            } else
                e.eval_window(win, k + 1, P, am, nullptr);
            while (m < k && am[m] == drafts[m]) ++m;
            final_tok = am[m];
        }
        const double t2 = now_ms();
        if (m < k) e.rollback(P + m + 1);
        const double t3 = now_ms();
        // statistics
        ++st.rounds;
        ++st.rounds_k[k];
        st.draft_steps += steps;
        if (copied) { ++st.copy_rounds; st.copy_drafted += k; st.copy_accepted += m; }
        ++st.accepted_hist[k][m];
        for (int j = 1; j <= k && j <= m + 1; ++j) { ++st.reached[j]; if (j <= m) ++st.accepted[j]; }
        st.round_ms.push_back(static_cast<float>(t3 - t0));
        st.draft_ms += t1 - t0;
        st.verify_ms += t2 - t1;
        st.sample_ms += t_s;
        st.rollback_ms += t3 - t2;
        st.mtp_barriers += e.stats().mtp_barriers_last;
        auto& ds = st.draft_by_shape[{nc, steps}];
        ds.first += t1 - t0; ++ds.second;
        auto& vs = st.verify_by_n[k + 1];
        vs.first += t2 - t1; ++vs.second;
        {
            static const bool r_trace = [] { const char* tv = std::getenv("MAAVO_M95B_ROUNDS"); return tv && *tv == '1'; }();
            if (r_trace) std::fprintf(stderr, "M95R P=%d k=%d m=%d nc=%d steps=%d draft_ms=%.4f verify_ms=%.4f\n", P, k, m, nc, steps, t1 - t0, t2 - t1);   // M9.5b: per-round cost data for the static cost table
        }
        if (!copied) ctl.update(k, m, t1 - t0, t2 - t1);   // the controller learns how good the drafts of the MTP block are
        // next MTP call: positions P + 1 .. P + m + 1 with the true hidden states of window slots 0..m (position P was done with h_{P-1} by the previous call)
        cpos0 = P + 1;
        nc = m + 1;
        for (int j = 0; j < m; ++j) { ctoks[j] = drafts[j]; hsel[j] = j; }
        ctoks[m] = final_tok;
        hsel[m] = m;
        // commit: d_1..d_m, then the final token (greedy: the bonus argmax am[m]; sampled: residual draw or bonus draw)
        for (int j = 0; j <= m; ++j) {
            const std::int32_t x = j < m ? drafts[j] : final_tok;
            const bool was_eog = is_eog(x);
            if (!was_eog) ++st.committed;
            if (emit(x)) { settle(P + j + 1); return finish(); }
        }
        pend = final_tok;
    }
}

GenOutcome generate(Engine& e, const std::vector<std::int32_t>& prompt, const GenParams& gp, const EogFn& is_eog, const SpecConfig* spec, SpecStats* stats, const GenHooks& hooks,
                    std::vector<std::int32_t>* out) {
    e.reset();
    const std::int32_t first = prefill_window(e, prompt, spec != nullptr, &gp.sampling, gp.seed);
    return decode(e, prompt, first, gp, is_eog, spec, stats, hooks, out);
}

std::vector<std::int32_t> generate_plain(Engine& e, const std::vector<std::int32_t>& prompt, int max_new, const EogFn& is_eog, double* decode_s) {
    GenParams gp;
    gp.max_new = max_new;
    std::vector<std::int32_t> out;
    const GenOutcome o = generate(e, prompt, gp, is_eog, nullptr, nullptr, {}, &out);
    if (decode_s) *decode_s = o.decode_s;
    return out;
}

std::vector<std::int32_t> generate_spec(Engine& e, const std::vector<std::int32_t>& prompt, int max_new, const EogFn& is_eog, const SpecConfig& cfg, SpecStats& stats, double* decode_s) {
    GenParams gp;
    gp.max_new = max_new;
    std::vector<std::int32_t> out;
    const GenOutcome o = generate(e, prompt, gp, is_eog, &cfg, &stats, {}, &out);
    if (decode_s) *decode_s = o.decode_s;
    return out;
}

} // namespace maavo::engine
