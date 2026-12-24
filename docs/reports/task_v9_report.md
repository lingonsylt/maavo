# Task V9: a better exact acceptance rule for one draft path

Raw data and scripts: `R9` = `bench/results/vp26/v9/`. Nothing was built, no engine code changed, no GPU time used.

## 1. Verdict

**Do not build it.** Block verification is exact and is the best possible rule for one draft path, but the gain here is too small.

| Baseline | headless, ms per token | monitors, ms per token |
|---|---|---|
| **Adaptive controller (what production runs)** | 7.967 -> 7.953, **-0.18 %** [-0.31, -0.08] | 9.348 -> 9.297, **-0.54 %** [-0.77, -0.32] |
| Best fixed k for each rule | 7.996 -> 7.996, 0 (k=1) | 9.438 -> 9.335, -1.09 % [-1.28, -0.89] (k=3) |
| Confidence stopping (the direction V1 is testing) | 7.623 -> 7.608, -0.20 % [-0.31, -0.11] | 8.846 -> 8.825, -0.25 % [-0.43, -0.07] |

- The build rule was at least 1 % in one mode and no loss in the other. The fixed-k row for monitors reaches 1 %, but its baseline (9.438) is slower than the controller we already have (9.348), so I do not count it.
- These are simulated on recorded rows, before the cost of a longer sampler kernel and of one more catch-up token per extra accepted token. With 0.33 ms per added token (V1's estimate) the first row becomes -0.14 % and -0.46 %.
- Intervals are 95 % bootstraps over requests.

## 2. What the papers say

I read the LaTeX sources (`R9/papers/`).

| Paper | Finding for one draft path |
|---|---|
| Block verification (BV), [arXiv 2403.10444](https://arxiv.org/abs/2403.10444) | Best among all valid rules that need no memory between rounds and use only the rows on the path |
| Greedy multi-path BV, [arXiv 2602.16961](https://arxiv.org/abs/2602.16961) | BV stays the best even if the rule knows every row off the path. Their gains need several drafted paths |
| Hierarchical speculative decoding, [arXiv 2601.05724](https://arxiv.org/abs/2601.05724) | Earlier versions claimed to beat BV. The v3 source corrects this: the code had a lossy test, and the lossless single-draft method **is** BV. Do not use the older numbers |
| Greedy BV, appendix of 2403.10444 | Accepts more in one round, but changes the target of later rounds. Fewer tokens per round than BV in the paper's own table |

This also covers correlated sampling of draft and residual. Any stateless rule that returns a prefix of the draft plus one token is bounded by BV, whatever randomness it shares.

## 3. Algorithm

`p_i`, `q_i`: target and draft rows after i accepted drafts, each truncated and renormalised by its own top-k and top-p. `x_1..x_k`: drafts. A token outside the kept set has probability 0.

1. `w_0 = 1`, `w_i = min(1, w_(i-1) * p_(i-1)(x_i) / q_(i-1)(x_i))`.
2. For `0 < i < k`: `A_i = sum_x max(0, w_i p_i(x) - q_i(x))`, `h_i = A_i / (A_i + 1 - w_i)`. For `i = k`: `h_k = w_k`.
3. Test every i with its own uniform number. `tau` is the **largest** i that passes, or 0. A failed test does not end the chain.
4. `tau = k`: draw the bonus token from `p_k`. Otherwise draw from `max(0, w_tau p_tau - q_tau)`, normalised.

| k | Difference from today's rule |
|---|---|
| 1 | None |
| 2 | Accept both with `w_2`; else accept one with `h_1`; else residual of row 0 |
| 3 | The same with `w_3`, `h_2`, `h_1` |

**State between rounds:** none. The next round uses the unmodified target.

**Greedy BV does need state.** It uses `R_i = prod p/q` without the minimum, and the next `k - tau - 1` positions must then be drawn from `max(0, p_joint - q_joint)`, normalised. So it must carry `R`, and it needs the *old* draft chain's `q` behind the new token Y, which means more MTP steps from the old MTP state. If `q(Y) = 0`, no change is needed.

| k | Rounds that need it | Cost of only one extra step (h / m) | Largest possible token gain over BV |
|---|---|---|---|
| 2 | 9.9 % | 0.44 % / 0.38 % of a round | 0.23 % |
| 3 | 18.4 % | 0.78 % / 0.78 % of a round | 0.52 % |

It costs more than it can give. The share of rounds uses BV's stop positions as an approximation (`final9.log`).

## 4. Proof check

`proof.py` sums over all drafts, stop positions and final tokens on random context-dependent models, over consecutive rounds, and compares the law of the next 4 to 6 tokens with plain sampling. Vocabulary 3 to 5, k 1 to 3, with and without truncated rows. `q` also depends on where the round started, as in the MTP.

| Rule | Largest total variation distance |
|---|---|
| Token verification, all three draft-length modes | 4.0e-16 |
| BV, fixed k | 3.7e-16 |
| BV, k depends on earlier rounds (the controller) | 2.7e-16 |
| BV, drafting stops depending on the tokens drafted so far | 2.7e-16 |
| Greedy BV with modified target | 3.2e-16 |
| Control: greedy BV without the modification, k >= 2 | 0.206 |
| Control: uncapped full-draft test (old HSD code), k >= 2 | 0.206 |
| Control: BV with today's residual, k >= 2 | 0.030 |

2,928 enumerations, none unexpected (`proof.log`).

**For V1:** stopping after `x_j` is exact when `x_j` itself is still verified. I did not test dropping `x_j` after looking at it.

## 5. Simulation

**Data.** V1's trace `v1/tr1/es1.bin`: 36 sampled requests, 11,038 positions, T=1, top_k 20, top_p 0.95, a fresh 3-draft chain at every position. It holds every row needed, so I added no dump tool.

**Method.** `sim9.py` computes exact expectations from the rows and moves through the trace round by round. Costs are the verify and draft medians from the task. The controller is a port of `DraftController` with those medians as a static table, 40 seeds per request.

| k | Tokens per round, token rule | BV | Gain | headless, ms per token | monitors, ms per token |
|---|---|---|---|---|---|
| 1 | 1.7695 | 1.7695 | 0 | 7.996 -> 7.996 | 9.562 -> 9.562 |
| 2 | 2.2844 | 2.2944 | +0.44 % [+0.28, +0.61] | 8.322 -> 8.285 | 9.574 -> 9.532 |
| 3 | 2.6532 | 2.6824 | +1.10 % [+0.90, +1.29] | 8.315 -> 8.224 | 9.438 -> 9.335 |

**Which k is best.** With fixed k it stays 1 headless and 3 with monitors. The controller drafts 3 a little more often: 13.3 -> 15.0 % of rounds headless, 29.4 -> 34.1 % monitors.

**Agent requests only** (24 requests, 6,250 positions): -0.20 % [-0.40, -0.05] headless, -0.66 % [-0.98, -0.32] monitors.

**Why so little.** BV gains only when one draft is less likely under the target than under the MTP and a later one is more likely. The controller uses k=1, where BV changes nothing, for 82 % of headless and 57 % of monitors rounds. Confidence stopping goes deep mostly where drafts are accepted anyway.

**Sharper draft temperature** lowers the gain further: at 0.7, +0.64 % instead of +0.88 % at k=3 (both counted from every position).

### Checks

- **Replay of the engine:** its random numbers and the recorded rows reproduce the accepted count in all 11,038 rounds. The one apparent exception in `extra9.log` (request 33) was a wrong seed guess; with seed 7008 it has no mismatch (`final9.log`).
- **Independent formula:** V1's `block_verify` gives the same tokens per round to all six printed decimals.
- **Real rounds:** V1's `randk` runs give +1.46 % [+1.03, +1.91] headless and +0.91 % [+0.70, +1.14] monitors at k=3, and +0.55 % and +0.38 % at k=2.

## 6. Not verified

- **Real traffic drafts deeper than my simulation.** The history has 2.04 drafts per round with monitors; the simulated controller has 1.71 on agent requests. Any mix of k=1, 2, 3 with mean 2.04 gives at most +0.76 % tokens per round at the fixed-k rates, still below 1 %. That bound ignores that a controller picks k=3 at easier positions.
- The controller port uses fixed medians; production uses its running measurements.
- The trace was recorded headless. The rows do not depend on the mode, the costs do.
- The confidence thresholds were fitted on the same data, separately for each rule.
- The kernel cost of BV is unknown. It needs the sum `A_i` for up to two more rows.
- Rows with penalties, and settings other than T=1.0 / 20 / 0.95, were not simulated.

## 7. When to look again

BV pays only with deep drafts: about 1.1 % at a constant k=3. Reconsider it if the engine moves to k=3 in most rounds or to longer drafts. The algorithm and the proof check can be reused as they are.

## 8. Reproduce

    cd bench/results/vp26/v9; B=<worktree>/scripts/build_run.sh
    $B python3 proof.py                                                        # proof.log
    $B python3 test_sim9.py                                                    # simulator against the enumerator: 1.3e-15
    $B python3 sim9.py sim_es1.json ../v1/tr1/es1.bin                          # sim_es1.log
    $B python3 extra9.py ../v1/tr1/es1.bin                                     # extra9.log
    $B python3 final9.py ../v1/tr1/es1.bin ../v1/tr1/rh.bin ../v1/tr1/rm.bin   # final9.log
