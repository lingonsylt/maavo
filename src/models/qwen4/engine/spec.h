#pragma once
// Decoding loops of the engine: plain and speculative (native MTP block), greedy and sampled, with a per-token callback and cancellation.
//
// Greedy: the output equals plain greedy decoding token for token, because the verify pass (eval_window, N = k + 1) returns logits that are bit-identical to
// sequential N = 1 passes and only matching drafts are accepted.
// Sampled (temperature > 0, or any penalty): exact speculative rejection sampling (core/sampling.h): the draft token is drawn from the draft head's
// distribution q, accepted with probability min(1, p/q), a rejected position is redrawn from norm(max(0, p - q)), a fully accepted window ends with a draw from p.
// Drafts copied from the text (SpecConfig::copy_min) need no q: such a draft is accepted when it equals the token that plain decoding takes at that position (its argmax or its draw).
// The distribution of the generated tokens equals plain sampling from p; a run is reproducible given the seed and the decode mode (speculative or not).
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/sampling.h"
#include "models/qwen4/engine/engine.h"

namespace maavo::engine {


struct SpecConfig {
    int k = 2;                 // drafts of a round, 1..kMaxDrafts; not used when adaptive
    bool adaptive = false;     // DraftController chooses them for every round, 1..kmax
    int kmax = kUsualDrafts;
    bool static_cost = false;  // adaptive: the costs of a round come from a table instead of the clock. The drafts of a round then depend on the acceptance so far only, and the same prompt and
                               // seed give the same output in every run
    sampling::DraftGate gate;  // sampled rounds of an adaptive configuration: replaces the controller, the confidence of the draft distributions decides per round (up to kmax drafts).
                               // Off by default; MAAVO_SPEC_GATE (env_draft_gate) turns it on where the configuration leaves it off
    int copy_min = 0;          // > 0: when the last copy_min tokens occurred before in the prompt or the output, the round verifies the (up to kmax) tokens that followed them there and the MTP
                               // block drafts nothing. For output that repeats text, such as an edited file. 0: MAAVO_SPEC_COPY decides (off when unset); < 0: off
};

struct SpecStats {
    long rounds = 0;
    long committed = 0;                        // tokens produced by the rounds (accepted drafts and the token behind them), without the one of the prefill
    long reached[kMaxDrafts + 1] = {}, accepted[kMaxDrafts + 1] = {};   // [j]: rounds in which draft j was compared, because those before it were accepted; and accepted too
    long rounds_k[kMaxDrafts + 1] = {};        // rounds with k verified drafts
    long draft_steps = 0;                      // drafts computed; more than the verified ones only with SpecConfig::gate
    long accepted_hist[kMaxDrafts + 1][kMaxDrafts + 1] = {};             // [k][m] rounds with k drafts, m of them accepted
    double draft_ms = 0, verify_ms = 0, rollback_ms = 0;
    std::map<std::pair<int, int>, std::pair<double, long>> draft_by_shape;   // (ncatch, nd) -> (sum ms, count)
    std::map<int, std::pair<double, long>> verify_by_n;                      // tokens of the window -> (sum ms, count)
    long mtp_barriers = 0;
    std::vector<float> round_ms;               // wall time of every round (draft + verify + rollback), in order
    long copy_rounds = 0, copy_drafted = 0, copy_accepted = 0;   // rounds with drafts copied from the text (SpecConfig::copy_min); they are part of every count above, with 0 drafts computed
    double sample_ms = 0;                      // time in the GPU sampler's verification of ordinary rounds (part of verify_ms)
    void add(const SpecStats& o);              // the rounds of another run
    std::string drafts() const;                // "drafts accepted: 1. 80/100, 2. ..; rounds with 1/2/.. drafts: .."
};

// Chooses the number of drafts of every round without a gate: the one with the most expected tokens, 1 + a_1 + a_1 a_2 + .., per time. a_j is the acceptance of draft j as observed, estimated for
// every number of drafts apart (the first draft is worse after rounds that drafted deeper) and shrunk towards the common estimate, plus a bonus for what has been observed rarely: a deep draft is only
// observed in rounds that draft that deep, so its bonus grows back and it is tried again when it could pay.
class DraftController {
public:
    explicit DraftController(const SpecConfig& c);
    int choose();
    void update(int k, int m, double draft_ms, double verify_ms);   // of the round: drafts, accepted ones, measured times
    double acceptance(int j) const { return a(j); }
private:
    static constexpr double kDecay = 0.98;                   // of the counts per round: a window of about 50 rounds
    static constexpr double kPriorW = 2.0, kModeW = 16.0;    // weights of the priors: of a common estimate, of one for a number of drafts
    static constexpr double kBonus = 0.25;                   // times the standard deviation of an estimate
    static constexpr double kPrior[kMaxDrafts + 1] = {0, 0.85, 0.75, 0.65, 0.6};
    double a(int j) const { return (acc_[j] + kPriorW * kPrior[j]) / (reach_[j] + kPriorW); }
    double hopeful(int k, int j) const;                      // of draft j in rounds with k drafts, with the bonus
    double score(int k) const;
    SpecConfig cfg_;
    double acc_[kMaxDrafts + 1] = {}, reach_[kMaxDrafts + 1] = {};
    double kacc_[kMaxDrafts + 1][kMaxDrafts + 1] = {}, kreach_[kMaxDrafts + 1][kMaxDrafts + 1] = {};   // [k][j]
    double ms_[kMaxDrafts + 1];                              // of a round with k drafts
    bool seen_[kMaxDrafts + 1] = {};                         // ms_[k] is a measurement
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

// Teacher-forced prefill of prompt[start..) in windows of up to 4 positions, on top of the first `start` positions already in the engine (the window pass with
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
