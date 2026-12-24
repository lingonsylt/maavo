# Task V1: verify only the drafts that pay

Raw data and scripts: `R1` = `bench/results/vp26/v1/`. Offline tables: `R1/out/`. Running log and trace format: `R1/NOTES.md`.

## 1. Result

**Build it.** A confidence gate on the draft distributions replaces the draft-length controller for sampled requests. The verify kernel and the sampler kernel are unchanged. It is in this worktree behind `MAAVO_SPEC_GATE=1`, default off.

Real server, agent replay (20K to 50K token prompts, T=1, top-k 20, top-p 0.95), same binary, gate off (a) against on (b), 8 seeds per mode:

| | headless | monitors |
|---|---|---|
| ms per token, a -> b | 8.5594 -> 8.0562 | 10.2172 -> 9.3781 |
| Change, mean over 8 seeds | **-5.89 %** [-6.98, -4.80] | **-8.17 %** [-10.82, -5.52] |
| Change, mean over 4 process pairs | -5.90 % [-7.16, -4.63] | -8.34 % [-11.63, -5.04] |
| The same, rounds 4 and later only | -6.68 % [-8.01, -5.36] | -8.05 % [-10.49, -5.62] |
| Seeds faster | 8 of 8 | 8 of 8 |
| Gain per round at the old tokens per round (process pairs) | -1.05 ms [-1.28, -0.81] | -1.77 ms [-2.45, -1.08] |
| Tokens per round, a -> b | 2.079 -> 2.202 | 2.079 -> 2.179 |

Long replies: 12 short study prompts (chat, code, math, other languages), 600 tokens each, median 258 to 263 rounds per reply, 4 process pairs per mode (`R1/ab_prompts.sh`, `R1/ab2h`, `R1/ab2m`, `out/ab2h.txt`, `out/ab2m.txt`):

| | headless | monitors |
|---|---|---|
| ms per token, a -> b | 7.4899 -> 7.2053 | 8.8308 -> 8.5322 |
| Change, mean over 4 process pairs | **-3.80 %** [-4.84, -2.76] | **-3.38 %** [-4.54, -2.21] |
| Gain per round at the old tokens per round | -0.64 ms [-0.82, -0.45] | -0.67 ms [-0.91, -0.42] |
| Tokens per round, a -> b | 2.228 -> 2.343 | 2.228 -> 2.343 |

- All 4 pairs are faster in both modes. Both modes produced the same text and the same rounds, so they are not two independent samples of the token gain.
- The simulation predicted more for these prompts: -5.05 / -4.70 % (`out/bykind.txt`).
- By prompt (4 replies each, so only a hint) the change runs from +0.03 % (Swedish, headless) to -7.78 % (Chinese, headless).
- The gain is smaller here because more drafts are accepted, so the old controller already drafts 3 in 35 % of the rounds.

A round itself does not get shorter by that much. The gate moves verify work to the rounds where drafts are accepted. "Gain per round" is the change in ms per token times arm a's tokens per round.

| Hypothesis | Outcome |
|---|---|
| 1. Gate the verify length by draft confidence | **Works**: about -6 to -8 % ms per token on agent replay, -3 to -4 % on long free text |
| 2. Refresh the cost table | Only -0.8 to -1.2 % alone. Not built: the gate does not use the table |
| 3. Another temperature, top-k or top-p for the draft | No gain: at most +0.0003 tokens per round |
| 4. Lookup drafts, longer chains | Lookup: at most -0.44 %. A 4th draft behind the gate: estimated -0.6 to -2.0 % headless and +0.03 to -1.5 % monitors on agent replay, -3.7 to -8.4 % on code edits. Needs an N=5 kernel, see section 5 |

## 2. The rule

`q_j` is the largest probability of draft distribution j after its filters.

1. Compute draft 1. It is always verified.
2. Compute draft 2 only if `q_1 >= 0.9`.
3. Keep draft 2, and compute and keep draft 3, only if `q_1 q_2 >= 0.7`. Otherwise verify draft 1 alone.

So a round verifies 1 or 3 drafts (with a maximum of 3). Two drafts were almost never the best choice: in the simulation, fixed k=2 is slower than fixed k=1 and fixed k=3 in both modes.

- **No kernel change.** The sampler gives the most likely token weight 2^44 and stores the kept weight sum `State::W`. So `q_j = 2^44 / W`. The host reads 8 bytes per draft step and synchronises once between two steps.
- **Cost of that synchronisation:** not visible. Draft ms per round for 1 / 2 / 3 computed drafts with one catch-up token, off -> on: headless 0.768 / 1.440 / 2.101 -> 0.727 / 1.389 / 2.072, monitors 1.022 / 1.805 / 2.713 -> 0.884 / 1.594 / 2.384 (`R1/draftcost.py`). The rounds of the two arms are not the same rounds, so I do not claim that the gate makes a step faster.
- **Scope:** sampled requests with the adaptive controller. Greedy requests and fixed draft lengths behave as before.

## 3. Exactness

**Claim.** The output distribution is unchanged if the decision to keep draft j is a function of the committed text, `q_1..q_j` and `x_1..x_(j-1)` only.

**Proof.** Let `h` be the committed text, `p_j`, `q_j` the target and draft distributions after `h, x_1..x_(j-1)`, and `K_j` the event "draft j is kept". Look at position j, given that drafts 1..j-1 were kept and accepted.

- `K_j` is then fixed by `h, x_1..x_(j-1)`, because `q_1..q_j` are functions of these. `x_j` has not been used.
- If `K_j` is false, the token at position j is the bonus draw from `p_j`.
- If `K_j` is true, `x_j` still has the distribution `q_j`. The rejection step (accept with `min(1, p_j(x)/q_j(x))`, else draw from `max(0, p_j - q_j)` normalised) then returns a token with distribution `p_j`.

In both cases the token has distribution `p_j`. By induction over j, and then over rounds, the text has the target distribution. If `K_j` looked at `x_j`, the draft would have the distribution `q_j` conditioned on `K_j`, and the rejection step would use the wrong `q_j`.

**The trap in this rule.** `q_2` is computed after `x_1`, so it depends on `x_1`. The rule may use `q_1 q_2` to decide about drafts 2 and 3, but must not drop draft 1 because of it. That is why draft 1 is always verified, and why drafts 2 and 3 are decided together before either is looked at.

**Random numbers.** Draws are indexed by seed, token position and role. A computed draft that is dropped (draft 2) leaves its uniform number unused in the output, and the next round may use the same number. This is safe: neither the decision to drop it nor any committed token depends on it.

**Do not extend it this way:** feeding the controller, or any state kept between rounds, with statistics of drafts that were not reached would reintroduce the dependence.

| Test | Result |
|---|---|
| CPU, `samp_gate_is_exact_and_a_peeking_gate_is_not`: exact enumeration of all drafts and draws | Gate equals plain sampling to 5.55e-17. A rule that peeks at the drawn token is off by at least 0.0017 |
| GPU, `specsmp_gate_distribution`, gated against plain decoding, set A (T=1) and set B (T=0.8, top-k 40, top-p 0.95, presence penalty) | 1,500 runs per set, 32,768 draft rows: passes. Worst z +1.23 over 10 comparisons, bound 3.5 (`R1/t4_gate_test.log`) |

### The negative control needed four attempts

The GPU test also runs a rule that peeks at the drawn token (verify only even ids). The test must reject it with z above 3.5. I never lowered that bound.

| Attempt | Runs per set | Statistic | z of the peeking rule | Log |
|---|---|---|---|---|
| 1 | 500 | Draft 2 dropped when odd, token ids at position 2 | +1.73, missed | `t1_gate_test_run1.log` |
| 2 | 500 | Draft 1 dropped when odd, token ids at position 1 | +2.16, missed | `t1_gate_test.log` |
| 3 | 500 | Even or odd ids, positions 1 to 3 pooled | +2.98, missed | `t3_gate_test.log` |
| 4 | 1,500 | Same as 3 | **+7.42, rejected** | `t4_gate_test.log` |

- In attempt 4 the gated runs give +0.35 on the same statistic. The same loop with a coin instead of the peek gives +2.09. That is below the bound, but it is not small. The coin rule is exact by the proof above, and gave +0.54 at 500 runs.
- The gated comparisons passed in all four attempts.
- **At the default 500 runs this test cannot detect a peeking rule of this size.** There it prints the control and does not check it. Use `MAAVO_SPECSMP_N=1500 MAAVO_SPECSMP_VOCAB=32768` (611 s) after any change to the rule. The CPU test always checks its control.

## 4. Method

1. **Trace** (`R1/trace.sh`, separate build, patch `R1/trace_build.patch`). Mode "every" drafts 3 and commits one token, so every position has a full record of `p`, `q` and the accept count. Mode "randk" draws k uniformly from 0..3 for unbiased costs.
2. **Costs** from randk rounds 4 and later, per mode and N.
3. **Simulation** of whole replies against a port of the shipped controller, charging 0.05 ms per synchronisation. Intervals: bootstrap over sessions.
4. **Preset rule:** build only at 3 % or more in one mode and no loss above 0.5 % in the other, on held-out data.
5. **Real A/B** (`R1/ab_gate.sh`): one server per arm and pair of seeds, order ab ba ab ba, one lock hold per mode, load at most 2.83 in the logged samples.

### Cost per round (ms, T=1 replay, mean of two randk runs per mode)

| | N=1 | N=2 | N=3 | N=4 | Draft, k drafts and nc catch-up tokens |
|---|---|---|---|---|---|
| headless (`tr1/rh.bin`, `rh2.bin`) | 10.494 | 13.292 | 17.404 | 19.123 | 0.137 + 0.649 k + 0.319 (nc - 1) |
| monitors (`tr1/rm.bin`, `rm2.bin`) | 11.273 | 14.677 | 19.301 | 21.916 | 0.569 + 0.685 k + 0.512 (nc - 1) |

- One distinct missed expert costs 0.0492 ms (headless) or 0.0474 ms (monitors). Mean distinct misses for N=1..4: headless 3.3 / 6.8 / 10.8 / 14.3, monitors 16.6 / 32.3 / 48.5 / 64.3.
- The step from N=2 to N=3 is the expensive one (4.1 / 4.6 ms). N=3 to N=4 costs 1.7 / 2.6 ms. This is why "1 or 3" beats 2.
- The simulations used the first run of each mode (`R1/costs.py`). The second runs agree within 0.1 ms.

### Simulated ms per token against the shipped controller

| Data | Mode | Refreshed table alone | Gate (0.9, 0.7) | Oracle |
|---|---|---|---|---|
| **es3, held out**: 24 requests, 3 seeds, 6,215 positions | headless | -0.78 % | **-7.50 %** [-8.67, -6.29] | -21.36 % |
| | monitors | -1.15 % | **-7.07 %** [-8.07, -5.97] | -20.90 % |
| es1 + es2: 60 requests, 16,930 positions | headless | -0.96 % | -6.38 % [-6.77, -5.74] | -19.94 % |
| | monitors | -0.89 % | -6.00 % [-6.36, -5.38] | -19.58 % |
| eg1, greedy, 9,405 positions, **offline only** | headless | -0.80 % | -6.61 % [-7.58, -4.96] | -19.59 % |
| | monitors | -0.76 % | -6.17 % [-7.13, -4.52] | -19.26 % |

- Files: `out/held_es3.txt`, `out/held_es1_es2.txt`, `out/held_eg1_greedy.txt`. Command: `R1/offline_all.sh`.
- The 12 prompts of the long-reply A/B were also in es1, with other seeds (found by the reviewer). That A/B is therefore not held out by prompt.
- Thresholds were picked on es1. es3 has other seeds but the same kind of replay, and only 3 sessions, so its interval is a rough one.
- es1 + es2: a near-identical rule (0.9, 0.7, plus a third threshold 0.3 on `q_1 q_2 q_3`) was better in 60 of 60 requests in both modes.
- The oracle knows the accept count before drafting. No real policy can reach it.
- **Thresholds are not critical.** (0.96, 0.8) gives -6.40 / -6.18 % on es1 + es2, (0.8, 0.6) gives -5.90 / -5.31 %. One pair of thresholds serves both modes.

## 5. Tried and rejected

| Idea | Result | Why not |
|---|---|---|
| Logistic models of acceptance with full-row features and stop values | es1, leave one session out, no sync charged: -6.61 / -6.28 %. With sync: -6.35 / -6.14 % | At most about 0.3 percentage points better than the two thresholds, and needs new kernel output |
| Always draft 3, gate only the verify length | -3.57 / -3.16 % | Pays for drafts that are not verified |
| Skip draft 1 when `q_1 < 0.3` (N=1) | 0.1 to 0.2 % more | Too small for another path |
| Third threshold on `q_1 q_2 q_3` | about 0.05 % more | Too small |
| Refreshed cost table with the controller | -0.8 to -1.2 % | Misses the 3 % rule |
| Other draft temperature, top-k, top-p (`study.py`) | at most +0.0003 tokens per round | The target's own settings are already best |
| Lookup drafts from the context (`lookup.py`, `out/lookup_es1.txt`) | best case -0.44 / -0.36 % on agent replay, up to +1.08 % in bad settings | 79.5 % of replay positions have no match of 4 tokens; where one exists, the MTP is good too. Costs above N=4 are assumed |
| Block verification | Left to V9 | V9 finds -0.20 / -0.25 % on top of a confidence rule |

### A fourth draft behind the gate

The trace `tr2/e4.bin` (`R1/main4.sh`) computes a real 4th draft at every position. No N=5 kernel exists, so its cost is **assumed**: N=4 plus 1.7 or 2.5 ms (headless), plus 2.5 or 3.4 ms (monitors). The lower values are about the measured step from N=3 to N=4. Output: `out/fourth.txt`.

| | Agent replay (16 requests, 3,585 positions) | Code edits (6 requests, 3,413 positions) |
|---|---|---|
| First draft accepted | 0.759 | 0.946 |
| Gate chooses 3 drafts | 0.379 of positions | 0.933 of positions |
| There: all 3 accepted / 4th accepted after that | 0.659 / 0.793 | 0.899 / 0.933 |
| Gate against the shipped controller, headless / monitors | -7.79 / -7.46 % | -1.80 / -1.87 % |
| 4th draft on top of the gate, headless | -0.60 to -1.97 % | -5.23 to -8.39 % |
| 4th draft on top of the gate, monitors | +0.03 to -1.48 % | -3.69 to -6.82 % |

- Ranges cover both assumed costs and all thresholds tried for computing draft 4.
- On code edits the gate itself gains little, because nearly every draft is accepted and 3 is the limit. There the limit is the problem. This is the place where N=5 or more would pay.
- Six edit requests of one kind are a small sample. Measure how much of the real traffic is edits before anyone builds the kernel.

## 6. The change

| File | What |
|---|---|
| `src/core/sampling.h` | `DraftGate`: the rule |
| `src/engine/sampler.{h,cpp}` | Reads `State::W` of a draft step |
| `src/engine/engine.{h,cpp}` | `mtp_draft_gated`; `mtp_draft_sampled` stops the chain when the gate says so |
| `src/engine/spec.{h,cpp}` | `SpecConfig::gate`, `MAAVO_SPEC_GATE` (`0`, `1` or `<first>,<second>`), `steps=` in the round trace |
| `src/server/engine_backend.cpp` | `dec_draft_steps` in the timings |
| `tests/` | The two tests in section 3 |

**Merging with V2.** V2 changes the same draft chain. If the chain moves into one kernel, the same two comparisons can be made there, because `W` is known on the GPU after each step. The host round trip then disappears.

### Regression

| Check | Result |
|---|---|
| CPU tests on the full build, `ctest -L quick -E gpu` | 7 of 7 passed (`R1/cpu_reg.log`) |
| GPU quick tier, gate off | 31 ran, 0 failed (`R1/reg_quick_off.log`) |
| Six speculation, scheduler and cache tests with `MAAVO_SPEC_GATE=1` | 6 ran, 0 failed (`R1/reg_gate_on.log`), but **they never used the gate**: they run greedy, plain or fixed-length requests, and the log has no "confidence gate on" line. They only show that the switch leaves such requests alone |

After the GPU runs only the test file `tests/test_gpu_spec_sampling.cpp` changed. The full GPU ctest was not run.

## 7. Not verified, and risks

- **Reply length.** The brief asks for at least 100 rounds per reply. In the agent replay the median was 66 to 97 rounds per arm, because the model ends its replies. The long-reply A/B in section 1 covers this with short prompts. Long replies after a 30K token prompt were not measured.
- **The arms produce different text**, because different draft lengths use the random numbers differently. Seeds and process pairs are the unit for that reason. `pair.py` cannot be used here.
- **Monitors gain.** It is larger than simulated (-7.07 % on held-out data), and its interval is wide. For agent work plan with about 6 to 8 %, for long free text with 3 to 4 %.
- **Several sessions at once with the gate on were not tested.** The scheduler can interrupt and resume a reply. The gate keeps no state between rounds, so I expect no problem, but no test shows it. All A/B requests ran one at a time. Before the default is switched on, add a gated case to `sched_concurrent_exact`.
- **Greedy requests** are not gated. The simulated -6.6 / -6.2 % uses the sampled chain's costs and T=1 confidence, and needs the confidence from the greedy in-kernel chain.
- **Penalties** are covered by the distribution test but were not timed.
- **Another draft vocabulary (V7) or another verify cost curve** shifts the best thresholds. The table in section 4 suggests the loss from that is small. If N=3 becomes much cheaper, re-run `R1/thr2.py` with new costs.
