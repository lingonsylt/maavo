// A speculative round in two launches: the draft chain, and a window pass that verifies the drafts and draws the next token.
#include "models/qwen4/engine/engine_impl.h"

#include <immintrin.h>
#include <thread>

#include "gpu/sampler_history.h"

namespace maavo::engine {

// ---- fused sampled round -------------------------------------------------------------------------------------------------
void Engine::Impl::setup_round() {
    using namespace maavo_rnd;
    rnd.lists.alloc((maavo_pk::kMaxDraft + maavo_pk::kWMax) * sizeof(CandList));
    rnd.lists.zero();
    rnd.cd = rnd.lists.as<CandList>();
    rnd.cv = rnd.cd + maavo_pk::kMaxDraft;
    rnd.mail.alloc(1, hipHostMallocCoherent);
    std::memset(static_cast<void*>(rnd.mail), 0, sizeof(RoundMail));
}
// Waits until (*tag >> shift) is the current sequence number. The kernels publish it with a system-scope release after everything the host reads. sleep_ms: the first part of a long wait
// sleeps instead of spinning; returns false when the result was already there after the sleep (it was too long). A kernel that has given up at a barrier never publishes. The stream shows that: once it
// is idle the tag must be there.
bool Engine::Impl::round_wait(const unsigned long long* tag, int shift, const char* kernel, double sleep_ms) {
    const auto no_result = [&] { return std::runtime_error(std::string("a grid barrier of the ") + kernel + " kernel timed out in a fused round"); };
    if (rnd.fail(shift ? 2 : 3)) {   // test: as if the draft's (2) or the window's (3) tag had never come
        MAAVO_HIP(hipStreamSynchronize(stream));
        throw no_result();
    }
    auto done = [&] { return (std::atomic_ref<const unsigned long long>(*tag).load(std::memory_order_acquire) >> shift) == rnd.seq; };
    if (sleep_ms > 0.2 && !done()) {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
        if (done()) return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1; !done(); ++i) {
        _mm_pause();
        if ((i & 0xffff) || std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200)) continue;
        const hipError_t q = hipStreamQuery(stream);
        if (q == hipErrorNotReady) continue;
        MAAVO_HIP(q);
        if (done()) break;
        throw no_result();
    }
    return true;
}
// The part of the verification's arguments that does not depend on where the drafts come from
maavo_rnd::RoundVerify Engine::Impl::verification(const sampling::Params& sp, std::uint64_t seed, std::uint64_t index0) const {
    maavo_rnd::RoundVerify a{};
    GpuSampler::fill_params(sp, a.prm);
    a.cand = rnd.cv;
    a.seed = seed;
    a.index0 = index0;
    a.seq = rnd.seq;
    a.mail = rnd.mail;
    return a;
}
bool Engine::round_ready(const sampling::Params& sp) const {
    return impl_->rounds != RoundMode::Stepwise && !round_blocker(sp);
}
const char* Engine::round_blocker(const sampling::Params& sp) const {
    const Impl& I = *impl_;
    if (I.rounds == RoundMode::Stepwise) return nullptr;
    if (I.opt.exec != ExecMode::Window || !I.mtp.on) return "it needs the window kernel and the MTP block";
    if (!I.images.empty()) return "the sequence has images";
    if (sp.greedy()) return "the request is greedy";
    if (sp.has_penalties()) return "the request has penalties";
    if (sp.top_k < 1 || sp.top_k > std::min(I.trunk.g.n_wg, maavo_rnd::kMaxSmallK)) return "top_k is off or larger than 48 or the number of workgroups that compute";
    return nullptr;
}
void Engine::note_round_ordinary(const char* why) {
    Impl& I = *impl_;
    ++I.st.round_ordinary;
    if (std::find(I.rnd.said.begin(), I.rnd.said.end(), why) != I.rnd.said.end()) return;
    I.rnd.said.push_back(why);
    std::fprintf(stderr, "engine: fused sampled round unavailable: %s; such rounds use the ordinary path (logged once)\n", why);
}
Engine::RoundResult Engine::sampled_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                          std::uint64_t seed, std::uint64_t index0, std::int32_t pend, int start_pos, std::int32_t* drafts, const sampling::DraftGate* gate) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    Impl::Mtp& M = I.mtp;
    if (!round_ready(sp)) throw std::logic_error("sampled_round: not available for this engine or these sampling parameters");
    if (k < 1 || k > kMaxDraft) throw refused_drafts("sampled_round", k);
    if (start_pos != I.n_past || cpos0 + ncatch != start_pos + 1) throw std::runtime_error("sampled_round: the draft does not end at the window's first position");
    if (pend < 0 || static_cast<std::uint32_t>(pend) >= I.cfg.n_vocab) throw std::runtime_error("sampled_round: token id outside the vocabulary");
    const auto t0 = std::chrono::steady_clock::now();
    PTokenM tk = I.chain_args("sampled_round", cpos0, ctoks, hsel, ncatch, k);
    GpuSampler& S = I.sampler();
    M.draft_epoch = M.rows_epoch;   // the fallbacks verify with spec_verify, which refuses drafts drawn with other head rows
    RoundResult out;
    maavo_rnd::RoundMail& mail = *I.rnd.mail;
    const GpuSampler::DraftBuffers db = S.draft_buffers();
    ++I.rnd.seq;
    tk.logits = db.qbuf;
    tk.top = I.screened(M.chain.g.sketch, Impl::best_needed(sp));
    tk.route_log = mail.mtp_routes;
    GpuSampler::fill_params(sp, tk.ds.prm);
    tk.ds.seed = seed;
    tk.ds.index0 = index0;
    tk.ds.qst = db.qst;
    tk.ds.cand = I.rnd.cd;
    tk.ds.mail = &mail;
    tk.ds.seq = I.rnd.seq;
    tk.ds.gate = gate ? 1 : 0;
    if (gate) std::copy(gate->compute.begin(), gate->compute.end(), tk.ds.compute);
    ++I.st.round_fused;
    int steps = k, keep = k;   // drafts computed, drafts verified
    double qmax[kMaxDraft] = {};
    if (I.cache) I.cache->check();
    bool over = false;
    std::int32_t win[kWMax] = {pend};
    {
        ExpertCache::PassGuard pg(I.cache.get());
        I.launch(I.draft_kernel(), M.chain, tk);
        if (I.opt.prof) M.chain.read(I.stream, 0, 0);
        try {
            if (I.cache) I.cache->poll();   // the last window pass, while the chain runs
            // the inputs of the window pass: those of the pending token now, the engram rows of a draft as soon as it is known. For those of the last one the pass does not wait
            I.put_embedding(0, pend);
            Impl::Position at = Impl::behind(Impl::before(I.history, start_pos), pend);
            I.put_engram(0, &at, 1);
            for (int j = 0; j < k; ++j) {
                I.round_wait(&mail.draft[j].tag, 32, "draft", 0);
                const std::int32_t x = drafts[j] = win[1 + j] = static_cast<std::int32_t>(mail.draft[j].tag & 0xffffffffu);
                if (x < 0 || static_cast<std::uint32_t>(x) >= I.cfg.n_vocab) throw std::runtime_error("sampled_round: the draft kernel returned token id " + std::to_string(x));
                over = over || mail.draft[j].overflow || (I.rounds == RoundMode::FusedOverflow && I.rnd.seq % 5 == 0);
                const bool last = mail.draft[j].last != 0;
                if (gate) {
                    const unsigned long long w = mail.draft[j].Wq;
                    qmax[j] = w <= 1 ? 1.0 : static_cast<double>(sampling::weight_of(1.f)) / static_cast<double>(w);
                    if (j < k - 1 && last == gate->more(j + 1, qmax)) throw std::logic_error("sampled_round: the kernel's gate decision differs from DraftGate");
                    keep = last ? gate->keep(j + 1, qmax) : j + 1;
                }
                if (last != (j == k - 1) && !(gate && last)) throw std::logic_error("sampled_round: the draft kernel did not end the chain where it should");
                if (last) { steps = j + 1; break; }
                at = Impl::behind(at, x);
                if (!over) I.put_engram(1 + j, &at, 1);
            }
            out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (I.cache) {   // the last draft is published after the kernel's last expert read, so the pass is over for the cache
                const int cut = unlogged_steps(tk);
                pg.end({mail.mtp_routes + cut * 8, ncatch + steps - 1 - cut, static_cast<int>(I.cfg.n_layer), 1, 1});
                if (mail.mtp_bad_ptr) {
                    MAAVO_HIP(hipStreamSynchronize(I.stream));
                    MAAVO_HIP(hipMemcpy(&M.chain.reply->ctl, M.chain.g.ctl, sizeof(Ctl), hipMemcpyDeviceToHost));
                    I.check_bad_ptr(M.chain.reply->ctl);
                }
            }
        } catch (...) {
            I.abandon(pg, M.chain);
            throw;
        }
    }
    I.kvg_poll("sampled_round");
    M.n = cpos0 + ncatch;
    I.st.mtp_barriers_last = 0;
    I.st.mtp_steps_last = ncatch + steps - 1;
    I.st.mtp_ms_last = out.draft_ms;
    if (over) {   // the ordinary path repeats the draft (same positions, same draws)
        out.fallback = true;
        ++I.st.round_fallbacks;
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        out.k = I.mtp_draft_sampled(cpos0, ctoks, hsel, ncatch, k, sp, hist, n_hist, seed, index0, drafts, gate, &out.steps);
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::copy_n(drafts, out.k, win + 1);
        eval_window_keep(win, out.k + 1, start_pos, sp, nullptr);
        out.v = spec_verify(out.k, sp, hist, n_hist, drafts, seed, index0);
        return out;
    }
    out.k = keep;
    out.steps = steps;
    maavo_rnd::RoundVerify a = I.verification(sp, seed, index0);
    a.dtok = M.d_tok;
    a.drow = M.d_row;
    a.qst = db.qst;
    a.inv_map = db.inv;
    I.eval_window({.tokens = win, .n = keep + 1, .start_pos = start_pos, .keep = sp.top_k, .staged = std::min(steps, keep + 1), .drafts = keep, .verify = a});
    if (I.opt.prof) I.st.mtp_phase_us_last = M.chain.phase_times(I.wall_khz);
    if (mail.overflow || (I.rounds == RoundMode::FusedOverflow && I.rnd.seq % 5 == 1)) {   // the window's logits are untouched: the general sampler repeats the verification
        out.fallback = true;
        ++I.st.round_fallbacks;
        out.v = spec_verify(keep, sp, hist, n_hist, drafts, seed, index0);
    } else {
        out.v = {mail.accepted, mail.token, mail.residual_empty != 0};
        if (out.v.residual_empty) S.count_residual_empty();
    }
    return out;
}
Engine::RoundResult Engine::copy_round(int cpos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                       std::uint64_t seed, std::uint64_t index0, std::int32_t pend, int start_pos, const std::int32_t* drafts) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    Impl::Mtp& M = I.mtp;
    if (!round_ready(sp)) throw std::logic_error("copy_round: not available for this engine or these sampling parameters");
    if (k < 1 || k > kMaxDraft) throw refused_drafts("copy_round", k);
    if (start_pos != I.n_past || cpos0 + ncatch != start_pos + 1) throw std::runtime_error("copy_round: the catch-up does not end at the window's first position");
    std::int32_t win[kWMax] = {pend};
    std::copy_n(drafts, k, win + 1);
    for (int i = 0; i <= k; ++i)
        if (win[i] < 0 || static_cast<std::uint32_t>(win[i]) >= I.cfg.n_vocab) throw std::runtime_error("copy_round: token id outside the vocabulary");
    I.kv_ensure(start_pos + k + 1);
    const auto t0 = std::chrono::steady_clock::now();
    // The MTP block takes the new tokens into its cache. Every step stops once its K, V and indexer rows are stored: no expert is read, so this is no pass of the expert cache.
    // A grid barrier that times out here leaves the abort flag set, and the next draft fails on it.
    PTokenM tk = I.chain_args("copy_round", cpos0, ctoks, hsel, ncatch, 0);
    I.sampler();
    RoundResult out;
    out.k = k;
    ++I.rnd.seq;
    ++I.st.round_fused;
    I.launch(I.draft_kernel(), M.chain, tk);
    M.n = cpos0 + ncatch;
    I.st.mtp_barriers_last = 0;
    I.st.mtp_steps_last = ncatch;
    out.draft_ms = I.st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    maavo_rnd::RoundVerify a = I.verification(sp, seed, index0);
    a.point = 1;
    std::copy_n(drafts, k, a.pt);
    try {
        I.eval_window({.tokens = win, .n = k + 1, .start_pos = start_pos, .keep = sp.top_k, .verify = a});   // behind the running chain
    } catch (...) {
        (void)hipStreamSynchronize(I.stream);   // the chain reads the staged embeddings of its tokens
        throw;
    }
    const maavo_rnd::RoundMail& mail = *I.rnd.mail;
    if (mail.overflow || (I.rounds == RoundMode::FusedOverflow && I.rnd.seq % 5 == 1)) {
        out.fallback = true;
        ++I.st.round_fallbacks;
        out.v = verify_copied(k, sp, hist, n_hist, drafts, seed, index0);
    } else
        out.v = {mail.accepted, mail.token, false};
    return out;
}
Engine::VerifyResult Engine::verify_copied(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    if (k < 1 || k > maavo_pk::kMaxDraft) throw refused_drafts("verify_copied", k);
    if (impl_->win_n != k + 1) throw std::runtime_error("verify_copied: the last window pass must be an eval_window_keep of the pending token and the drafts");
    std::vector<std::int32_t> h;   // the penalties' view; row j sees the drafts before it
    prepare_penalty_history(h, sp, hist, n_hist, k);
    VerifyResult v;
    for (int j = 0;; ++j) {
        v.token = sample_row(j, sp, h.data(), static_cast<int>(h.size()), seed, index0 + static_cast<std::uint64_t>(j));
        if (j == k || v.token != drafts[j]) return v;
        ++v.accepted;
        if (sp.has_penalties()) h.push_back(drafts[j]);
    }
}
unsigned long long Engine::sampler_residual_empty() const { return impl_->smp ? impl_->smp->residual_empty_total() : 0; }

void Engine::debug_rounds(RoundMode m) { impl_->rounds = m; }

void Engine::debug_fail_round(int where, int skip) { impl_->rnd.fail_at = where; impl_->rnd.fail_skip = skip; }

} // namespace maavo::engine
