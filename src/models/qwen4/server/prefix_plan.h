#pragma once
// Prefix reuse across requests (task M9.1): decides what to do with the engine state left by the previous request.
// Pure logic, no engine calls, unit tested on the CPU.
//
// What the engine can do today (docs and engine.h): the sequence state (KV, indexer, GDN recurrent state, PLE history) is
// a single timeline. It can be CONTINUED (evaluate more tokens after n_past) and, in window mode, ROLLED BACK to a position
// inside the last window only (Engine::rollback: recurrent-state snapshots exist for the last <= 4 positions). It cannot be
// rewound to an arbitrary earlier position, because the Gated DeltaNet state is not invertible and no per-position
// checkpoints are stored (those arrive with M7 prefix caching). So the reusable cases are:
//   * Continue: the new prompt starts with exactly the tokens evaluated so far (an agent resending the conversation plus a new
//     turn, with the previous assistant turn rendered the same way); only the tail is prefilled.
//   * Rollback: the new prompt diverges within the last window of the previous evaluation (e.g. the previous reply's
//     last tokens re-tokenise differently); rollback(keep) then prefill of the tail.
//   * Reset: everything else (full prefill).
#include <cstdint>
#include <vector>

namespace maavo::server {

struct PrefixPlan {
    enum class Action { Reset, Continue, Rollback };
    Action action = Action::Reset;
    int keep = 0;   // tokens of the engine state that stay valid (0 for Reset)
};

// `fed`: tokens the engine has evaluated, in order (fed.size() == the engine's n_past).
// `rollback_floor`: smallest position Engine::rollback accepts (Engine::window_start()), or -1 when rollback is unavailable.
// At least one prompt token is always left to evaluate (its logits give the first generated token).
PrefixPlan plan_prefix(const std::vector<std::int32_t>& fed, int rollback_floor, const std::vector<std::int32_t>& prompt);

} // namespace maavo::server
