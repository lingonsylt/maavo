#pragma once
// Decoding loops of the engine: plain and speculative (native MTP block), greedy (M5.2) and sampled (M5.3), with a per-token callback and cancellation.
//
// Greedy: the output equals plain greedy decoding token for token, because the verify pass (eval_window, N = k + 1) returns logits that are bit-identical to
// sequential N = 1 passes (M3.4/M3.5) and only matching drafts are accepted.
// Sampled (temperature > 0, or any penalty): exact speculative rejection sampling (core/sampling.h): the draft token is drawn from the draft head's
// distribution q, accepted with probability min(1, p/q), a rejected position is redrawn from norm(max(0, p - q)), a fully accepted window ends with a draw from p.
// Drafts copied from the text (SpecConfig::copy_min) need no q: such a draft is accepted when it equals the token that plain decoding takes at that position (its argmax or its draw).
// The distribution of the generated tokens equals plain sampling from p; a run is reproducible given the seed and the decode mode (speculative or not).
#include <cstdint>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "core/sampling.h"
#include "models/qwen4/engine/engine.h"

namespace maavo::engine {

struct SpecConfig {
    int k = 2;                 // fixed draft length 1..3 (window N = k + 1 <= 4); ignored when adaptive
    bool adaptive = false;     // k in 1..kmax from the running acceptance estimate and the measured costs
    int kmax = 3;
    bool static_cost = false;  // adaptive (M9.5b): the per-round cost terms come from a static table (measured medians, bench/results/m9.5b/d1_cost, d2_k3) instead of the clock,
                               // so k is a function of the acceptance history only: the same prompt and sampling seed give the same k sequence and the same output in every run
    double decay = 0.98;       // adaptive: per-round decay of the acceptance counts (window of about 50 rounds)
    int explore_every = 0;     // adaptive: > 0: every n-th round drafts kmax regardless (M5.2 behaviour); 0: exploration only through the optimism bonus
    double mode_w = 16.0;      // adaptive (M5.5): > 0: acceptance of draft position j is estimated per draft length k (the first draft is worse after rounds that drafted
                               // deeper), shrunk towards the pooled estimate with this prior weight; 0: one pooled estimate per position
    double ucb = 0.25;         // adaptive (M5.5): optimism bonus on every position's acceptance, a + ucb * sqrt(a (1 - a) / (reach + prior weight)); deeper positions are
                               // observed only in rounds that draft that deep, their reach decays, so the bonus grows back and re-probes them when it could pay off
    sampling::DraftGate gate;  // sampled rounds of an adaptive configuration: replaces the controller, the confidence of the draft distributions decides per round (up to kmax drafts).
                               // Off by default; MAAVO_SPEC_GATE=1 (the usual thresholds) or MAAVO_SPEC_GATE=<first>,<second>,<two>,<three> turns it on where the configuration leaves it off
    int copy_min = 0;          // > 0: when the last copy_min tokens occurred before in the prompt or the output, the round verifies the (up to kmax) tokens that followed them there and the MTP
                               // block drafts nothing. For output that repeats text, such as an edited file. 0: MAAVO_SPEC_COPY decides (off when unset); < 0: off
};

struct SpecStats {
    long rounds = 0;
    long committed = 0;                        // tokens produced by the rounds (accepted drafts + bonus tokens), prefill token excluded
    long reached[4] = {}, accepted[4] = {};    // per draft position j = 1..3: rounds in which d_j was compared / found equal (given d_1..d_{j-1} accepted)
    long rounds_k[4] = {};                     // rounds per draft length (verified drafts)
    long draft_steps = 0;                      // drafts computed; more than the verified ones only with SpecConfig::gate
    long accepted_hist[4][5] = {};             // [k][m] rounds with draft length k and m accepted drafts
    double draft_ms = 0, verify_ms = 0, rollback_ms = 0;
    std::map<std::pair<int, int>, std::pair<double, long>> draft_by_shape;   // (ncatch, nd) -> (sum ms, count)
    std::map<int, std::pair<double, long>> verify_by_n;                      // window N -> (sum ms, count)
    long mtp_barriers = 0;
    std::vector<float> round_ms;               // M4.1: wall time of every round (draft + verify + rollback), in order
    long copy_rounds = 0, copy_drafted = 0, copy_accepted = 0;   // rounds with drafts copied from the text (SpecConfig::copy_min); they are part of every count above, with 0 drafts computed
    double sample_ms = 0;                      // M5.3: time in the GPU sampler's verify step (sampled rounds; included in verify_ms)
};

// Adaptive draft length (M5.2), exposed in M5.3 so that servers and tools use the same controller: expected tokens per round
// E_k = 1 + sum_{j<=k} prod_{i<=j} a_i (a_i = conditional acceptance of draft position i, decayed counts with a prior) divided by the round cost
// T_verify(N = k + 1) + T_draft(k), both running measurements (host wall time around the two synchronous calls). choose() returns k for the next round,
// update() feeds back the round (k drafted, m accepted, measured milliseconds). In fixed mode (adaptive = false) choose() returns cfg.k.
class DraftController {
public:
    explicit DraftController(const SpecConfig& c) : cfg_(c) {
        if (cfg_.static_cost) {   // M9.5b: median per-round milliseconds measured at 1.8K..53K positions (the slope with depth is within the noise): window N = 2, 3, 4 and MTP draft k = 1, 2, 3
            tv_[2] = 14.045; tv_[3] = 17.556; tv_[4] = 19.910;
            td_[1] = 0.900; td_[2] = 1.633; td_[3] = 2.174;
            for (int i = 1; i <= 3; ++i) td_seen_[i] = tv_seen_[i + 1] = true;
        }
    }
    int choose();
    void update(int k, int m, double draft_ms, double verify_ms);
    double acceptance(int j) const { return a(j); }
private:
    static constexpr double kPriorW = 2.0;                   // prior: conditional acceptance per position with the updated MTP block (M5.4, reduced head, chat)
    static constexpr double kPrior[4] = {0, 0.85, 0.75, 0.65};
    double a(int j) const { return (acc_[j] + kPriorW * kPrior[j]) / (reach_[j] + kPriorW); }
    double a_k(int k, int j) const;   // acceptance of position j in rounds with draft length k
    double a_opt(int k, int j) const;
    double score(int k) const;
    SpecConfig cfg_;
    double acc_[4] = {0, 0, 0, 0}, reach_[4] = {0, 0, 0, 0};
    double kacc_[4][4] = {}, kreach_[4][4] = {};              // per draft length k, position j (cfg_.mode_w > 0)
    double tv_[5] = {0, 0, 11.036, 14.349, 17.058};     // priors: M3.7 per-pass times for N = 2..4 (ms), replaced by the first measurement
    double td_[4] = {0, 0, 0, 0};
    bool td_seen_[4] = {false, false, false, false};
    bool tv_seen_[5] = {false, false, false, false, false};
    long round_ = 0;
};

using EogFn = std::function<bool(std::int32_t)>;

struct GenParams {
    int max_new = 256;                 // tokens to generate at most (end-of-generation tokens are not counted or delivered)
    sampling::Params sampling;         // default: greedy without penalties (the M5.2 path)
    std::uint64_t seed = 0;            // RNG seed of sampled decoding
    int ctx_limit = 0;                 // > 0: stop with context_limited when the next pass would need positions beyond this
    // M10.4 resume: `first` was delivered already (by an earlier decode call or the concurrent scheduler) and is the next token to evaluate; resume_done tokens were delivered in
    // all (they count for max_new and the RNG index); `prompt` must then be the prompt plus the delivered tokens (the penalties' view). The engine is where plain decode would be.
    bool resume = false;
    long resume_done = 0;
    // M10.4: the draft controller to use (non-null: it carries its acceptance history across decode calls of one request, so that a request that yields and resumes chooses
    // the same draft lengths as one uninterrupted call; it must have been made from the same SpecConfig). Null: a controller of this call.
    DraftController* ctl = nullptr;
};
// Yield (M10.4): GenHooks::yield returned true; the engine is where plain decode would be (speculative rounds settled), GenOutcome::pending was delivered and is not evaluated yet.
enum class GenStop { Eog, MaxTokens, Callback, Cancelled, Yield };
struct GenOutcome {
    GenStop stop = GenStop::MaxTokens;
    bool context_limited = false;
    long n_generated = 0;              // tokens delivered
    double decode_s = 0;               // from the end of the prefill (the first token comes from it) to the last token
    double callback_ms = 0;            // M9.3: part of decode_s spent inside GenHooks::on_token (the caller's per-token work, e.g. the server's parsing and stream writes)
    std::int32_t pending = -1;         // M10.4: GenStop::Yield: the delivered token that is evaluated next
};
struct GenHooks {
    std::function<bool(std::int32_t)> on_token;   // every generated token in order (EOG excluded); false stops the generation (GenStop::Callback)
    std::function<bool()> cancel;                 // polled before every pass / round; true stops the generation (GenStop::Cancelled)
    std::function<bool()> yield;                  // M10.4: polled after every delivered token batch (before the next pass / round); true returns GenStop::Yield
};

// Teacher-forced prefill of prompt[start..) in windows of up to 4 positions on top of the first `start` positions already in the engine (the window pass with
// its head). With mtp (start must be 0), the MTP cache is caught up per window. Returns the token after the last prompt position: the greedy argmax, or with
// `sp` that needs the sampler a draw (RNG index 0) from the last row. The engine must be reset by the caller when start == 0.
std::int32_t prefill_window(Engine& e, const std::vector<std::int32_t>& prompt, bool mtp, const sampling::Params* sp = nullptr, std::uint64_t seed = 0, int start = 0);

// The gate of MAAVO_SPEC_GATE (off when unset). Throws on a bad value, also of MAAVO_SPEC_COPY; the server calls it at the start, so that a typing error does not fail every request later.
const sampling::DraftGate& env_draft_gate();
// MAAVO_SPEC_COPY, see SpecConfig::copy_min: 0 or unset off, otherwise 4..1024 tokens.
int env_copy_min();

// The decode loop after the prefill. `first` is the token that follows the prompt (from prefill_window). spec == nullptr: plain decoding (one pass per
// token); otherwise speculative decoding with that configuration (the engine needs the MTP draft; sampled rounds need the reduced draft head). Tokens are
// delivered to hooks.on_token (and appended to *out if given). stats (optional) receives the speculative statistics. Throws on engine errors.
GenOutcome decode(Engine& e, const std::vector<std::int32_t>& prompt, std::int32_t first, const GenParams& gp, const EogFn& is_eog, const SpecConfig* spec, SpecStats* stats,
                  const GenHooks& hooks, std::vector<std::int32_t>* out);
// reset + prefill + decode
GenOutcome generate(Engine& e, const std::vector<std::int32_t>& prompt, const GenParams& gp, const EogFn& is_eog, const SpecConfig* spec, SpecStats* stats, const GenHooks& hooks,
                    std::vector<std::int32_t>* out);

// M5.2 interfaces (greedy; thin wrappers over generate): plain greedy decoding with N = 1 window passes (the reference) and greedy speculative decoding.
// decode_s: wall time from the end of the prefill to the last token.
std::vector<std::int32_t> generate_plain(Engine& e, const std::vector<std::int32_t>& prompt, int max_new, const EogFn& is_eog, double* decode_s = nullptr);
std::vector<std::int32_t> generate_spec(Engine& e, const std::vector<std::int32_t>& prompt, int max_new, const EogFn& is_eog, const SpecConfig& cfg, SpecStats& stats,
                                        double* decode_s = nullptr);

} // namespace maavo::engine
