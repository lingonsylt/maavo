#include "models/qwen4/engine/spec.h"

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

void SpecStats::add(const SpecStats& o) {
    rounds += o.rounds;
    committed += o.committed;
    for (int k = 0; k <= kMaxDrafts; ++k) {
        reached[k] += o.reached[k];
        accepted[k] += o.accepted[k];
        rounds_k[k] += o.rounds_k[k];
        for (int m = 0; m <= kMaxDrafts; ++m) accepted_hist[k][m] += o.accepted_hist[k][m];
    }
    draft_steps += o.draft_steps;
    draft_ms += o.draft_ms;
    verify_ms += o.verify_ms;
    rollback_ms += o.rollback_ms;
    for (const auto& [shape, t] : o.draft_by_shape) { auto& d = draft_by_shape[shape]; d.first += t.first; d.second += t.second; }
    for (const auto& [n, t] : o.verify_by_n) { auto& d = verify_by_n[n]; d.first += t.first; d.second += t.second; }
    mtp_barriers += o.mtp_barriers;
    round_ms.insert(round_ms.end(), o.round_ms.begin(), o.round_ms.end());
    copy_rounds += o.copy_rounds;
    copy_drafted += o.copy_drafted;
    copy_accepted += o.copy_accepted;
    sample_ms += o.sample_ms;
}
std::string SpecStats::drafts() const {
    std::string a = "drafts accepted:", r = "; rounds with 1/2/.. drafts:";
    for (int j = 1; j <= kMaxDrafts; ++j) {
        a += (j > 1 ? ", " : " ") + std::to_string(j) + ". " + std::to_string(accepted[j]) + "/" + std::to_string(reached[j]);
        r += (j > 1 ? "/" : " ") + std::to_string(rounds_k[j]);
    }
    return a + r;
}

DraftController::DraftController(const SpecConfig& c) : cfg_(c), ms_{0, 5.98, 6.97, 7.95, 8.95} {
    if (cfg_.static_cost) std::fill(std::begin(seen_), std::end(seen_), true);
}

double DraftController::hopeful(int k, int j) const {
    const double n = kreach_[k][j] + kModeW, x = (kacc_[k][j] + kModeW * a(j)) / n;
    return std::min(1.0, x + kBonus * std::sqrt(x * (1 - x) / n));
}

double DraftController::score(int k) const {
    double e = 1, p = 1;
    for (int j = 1; j <= k; ++j) { p *= hopeful(k, j); e += p; }
    return e / ms_[k];
}

int DraftController::choose() {
    if (!cfg_.adaptive) return cfg_.k;
    const int kmax = std::min(kMaxDrafts, cfg_.kmax);
    for (int k = kmax; k >= 1; --k)       // measure every number of drafts once before trusting the model
        if (!seen_[k]) return k;
    int best = 1;
    for (int k = 2; k <= kmax; ++k)
        if (score(k) > score(best)) best = k;
    return best;
}

void DraftController::update(int k, int m, double draft_ms, double verify_ms) {
    for (int j = 1; j <= kMaxDrafts; ++j) {
        acc_[j] *= kDecay;
        reach_[j] *= kDecay;
        for (int i = 1; i <= kMaxDrafts; ++i) { kacc_[i][j] *= kDecay; kreach_[i][j] *= kDecay; }
    }
    for (int j = 1; j <= k && j <= m + 1; ++j) {
        const double ok = j <= m;
        reach_[j] += 1; acc_[j] += ok;
        kreach_[k][j] += 1; kacc_[k][j] += ok;
    }
    if (cfg_.static_cost) return;
    const double ms = draft_ms + verify_ms;
    ms_[k] = seen_[k] ? ms_[k] + 0.1 * (ms - ms_[k]) : ms;
    seen_[k] = true;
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
        if (sampled && final_window) e.eval_window_keep(prompt.data() + p, w, p, *sp, am);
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

const sampling::DraftGate& env_draft_gate() {
    env_copy_min();
    static const sampling::DraftGate g = [] {
        sampling::DraftGate r;
        const char* v = std::getenv("MAAVO_SPEC_GATE");
        if (!v || !*v || std::string(v) == "0") return r;
        if (std::string(v) == "1") r = {{0.9, 0.85, 0.7}, {0.6, 0.5, 0.6}};
        else {
            double x[6];
            int end = -1;
            const int n = std::sscanf(v, "%lf,%lf,%lf,%lf%n,%lf,%lf%n", x, x + 1, x + 2, x + 3, &end, x + 4, x + 5, &end);
            const bool ok = (n == 4 || n == 6) && v[end] == 0 && std::all_of(x, x + n, [](double t) { return t >= 0 && t <= 1; });
            const int half = n / 2;
            if (ok) { std::copy_n(x, half, r.compute); std::copy_n(x + half, half, r.verify); }
            if (ok && half == 2) r.compute[2] = 2;   // more than any probability: never a fourth
            if (!ok || !r.on()) throw std::runtime_error("MAAVO_SPEC_GATE: expected 0, 1 or probabilities c2,c3[,c4],v2,v3[,v4], got '" + std::string(v) + "'");
        }
        std::fprintf(stderr, "decode: confidence gate on for sampled rounds (computes draft 2, 3, 4 at %g, %g, %g, verifies them at %g, %g, %g)\n", r.compute[0], r.compute[1], r.compute[2],
                     r.verify[0], r.verify[1], r.verify[2]);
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
        if (!spec->adaptive && (spec->k < 1 || spec->k > kMaxDrafts)) throw std::runtime_error("decode: a round has 1.." + std::to_string(kMaxDrafts) + " drafts");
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
                e.eval_window_keep(&next, 1, pos, sp, &am);
                next = e.sample_row(0, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated));
            } else if (e.exec_mode() == ExecMode::Window) {
                e.eval_window(&next, 1, pos, &am, nullptr);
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
        const int room = gp.ctx_limit > 0 ? gp.ctx_limit - P - 1 : kMaxDrafts, most = std::min({kMaxDrafts, spec->kmax, room});
        std::int32_t drafts[kMaxDrafts] = {};
        const int copied = copies && room > 0 ? copies->find(hist, most, drafts) : 0;
        int k = copied ? copied : gate.on() ? most : std::min(ctl.choose(), room);   // with the gate: the most drafts this round may use
        if (k == 0) {
            // Only pend fits. Catch up before replacing the previous window's hidden rows.
            e.mtp_draft(cpos0, ctoks, hsel, nc, 0, nullptr);
            std::int32_t next;
            if (sampled) {
                e.eval_window_keep(&pend, 1, P, sp, &next);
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
        const double t0 = now_ms();
        const bool fused = sampled && e.round_ready(sp);
        if (sampled && !fused)
            if (const char* why = e.round_blocker(sp)) e.note_round_ordinary(why);
        Engine::RoundResult rr;
        std::int32_t am[kMaxWindow] = {};
        int steps = copied ? 0 : k;
        if (copied && fused) {
            rr = e.copy_round(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), pend, P, drafts);
        } else if (copied) {
            e.mtp_draft(cpos0, ctoks, hsel, nc, 0, nullptr);
        } else if (fused) {
            rr = e.sampled_round(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), pend, P, drafts,
                                 gate.on() ? &gate : nullptr);
            k = rr.k;
            steps = rr.steps;
        } else {
            if (gate.on()) k = e.mtp_draft_gated(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), gate, drafts, &steps);
            else if (sampled) e.mtp_draft_sampled(cpos0, ctoks, hsel, nc, k, sp, hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(o.n_generated), drafts);
            else e.mtp_draft(cpos0, ctoks, hsel, nc, k, drafts);
        }
        const double t1 = fused ? t0 + rr.draft_ms : now_ms();
        for (int j = 0; j < k; ++j)
            if (drafts[j] < 0 || static_cast<std::uint32_t>(drafts[j]) >= e.config().n_vocab)
                throw std::runtime_error("decode: mtp_draft returned token id " + std::to_string(drafts[j]) + " for draft " + std::to_string(j + 1) + " of " + std::to_string(k) + " (round " + std::to_string(st.rounds) + ", ncatch " + std::to_string(nc) + ")");
        std::int32_t win[kMaxWindow];
        win[0] = pend;
        for (int j = 0; j < k; ++j) win[1 + j] = drafts[j];
        int m = 0;
        std::int32_t final_tok = 0;
        double t_s = 0;
        if (fused) {
            m = rr.v.accepted;
            final_tok = rr.v.token;
        } else if (sampled) {
            e.eval_window_keep(win, k + 1, P, sp, am);
            const double ts0 = now_ms();
            const Engine::VerifyResult vr = copied ? e.verify_copied(k, sp, hist.data(), static_cast<int>(hist.size()), drafts, gp.seed, static_cast<std::uint64_t>(o.n_generated))
                                                   : e.spec_verify(k, sp, hist.data(), static_cast<int>(hist.size()), drafts, gp.seed, static_cast<std::uint64_t>(o.n_generated));
            t_s = now_ms() - ts0;
            m = vr.accepted;
            final_tok = vr.token;
        } else {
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
