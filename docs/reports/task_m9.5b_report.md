# Task M9.5b: greedy spec against greedy plain, and a deterministic draft controller

Build `build_m95b` (HEAD `781621f` plus the changes below), port 8096, one agent, `MAXTOK=384`, every run under `scripts/gpu_run.sh`. Raw data: `bench/results/m9.5b/` (batch scripts `batch1.sh` to `batch6.sh`, `ab.sh`, `repro.sh`; analysis `cmp_trace.py`, `fit_cost.py`, `ab_an.py`).

## Result in one line
Part 1: the window kernels are not the cause. Spec and plain differ because a speculative request that ends mid-window leaves the engine in a different state from plain decode. The next turn then cannot continue the live state and re-prefills the previous turn's tokens from an older checkpoint, so it sees prefill-computed KV rows where plain has decode-computed ones. A small host-side fix (`settle` in `engine::decode`) removes it: spec and plain are now identical, row by row. Part 2: a static-cost controller gives reproducible sampled output; the A/B shows no measurable throughput difference, with wide confidence intervals on a loaded machine.

## Part 1: greedy spec against greedy plain

### The first differing token
Method: `MAAVO_M95B_TRACE=1` (new, off by default) makes the greedy paths use `eval_window_keep` and print, for every verified row, the absolute position, window size N, row index, argmax, top-2 token ids with their logits, and the FNV hash of the whole logits row. `cmp_trace.py` keeps the last pass per position (rollback overwrites) and compares spec against plain by position.

The replay differed again, but at another place than in M9.5 (the trace changes timing, so the adaptive k sequence differs): spec and plain agree for turns 0 to 5 and differ in turn 6 (`c1_spec`, `c1_plain`, 8 turns, seed 9300).
- The first differing row is the very first decode row of turn 6, position 41405 (the window start, N=4 row 0 in spec, N=1 in plain). Both choose argmax 5224, but the logits differ: top-2 5224:24.3354244 / 1156:22.3949585 in spec, 5224:24.1017513 / 1156:22.7013512 in plain, row hash `d2653888b840173b` against `bfc9a5f42f1befa4`.
- All 158 common rows of turn 6 differ in hash. The first argmax difference is at position 41491 (the same kind of near-tie as the M9.5 observation). Turn 7 then differs from position 43652 on (argmax 10548 against 25499; top-2 27.23 / 19.46 against 22.04 / 20.81).
- Every row of turns 0 to 5 is bit-identical between spec and plain: 88 + 117 + 136 + 119 + 113 + 383 = 956 rows, including every N = 2..4 window row at depths 23.7K to 38.8K.

### Cause, with evidence
A hash difference on the first row of the request means the state before the request differs. The server log shows it:

| Turn 6 | restore | reused | prefill |
| --- | --- | --- | --- |
| plain | `continue` | 38902 | 2503 tokens |
| spec | `checkpoint` (lcp 38902, kept 38518) | 38518 | 2887 tokens |

Spec re-prefilled the 384 tokens it generated in turn 5 (and the tokens after the older checkpoint) with the batched prefill; plain continued from its own decode-computed KV. The two paths differ in the last bits, which is enough to flip a near-tie. Why spec could not continue (`restore_plan`: needs `hist == n_past`, even position, and `mtp.n == n_past`):
- a request that ends in the middle of a window (`max_tokens`, EOG, stop sequence) leaves the positions of the rest of the window evaluated, so n_past is larger than plain's (the last delivered token is not evaluated). Plain n_past was 38902, spec 38903: the timeline no longer equals a prefix of the next prompt, and the position is odd;
- the MTP cache lags behind n_past after every request (`mtp.n` = the start of the last catch-up), so `continue` is declined and `prefix_checkpoint()` at the end of the turn is declined too (`end_ckpt=0`). The checkpoints spec keeps are therefore at different positions from plain's.

Control experiment (`batch2.sh`, `c2_spec` / `c2_plain`): the same replay with prefix reuse off, so every turn is prefilled from scratch and the state provenance is equal. 7 turns, outputs identical, and the logits hash of every row identical: 89, 145, 191, 206, 206, 384, 242 spec rows against 88, 144, 189, 204, 205, 383, 239 plain rows (positions common to both, 1,452 rows in total, zero hash differences). So the window passes N = 2..4 give logits rows bit-identical to N = 1 at 23K to 44K depth on real prompts. This answers the candidates:
- window pass N = 2..4 not bit-identical to N = 1: ruled out at these depths (zero differences in 1,452 + 956 rows);
- spec leaves different state for the next turn: **this is the cause** (rollback itself is fine; the end-of-request state is not);
- the next turn's restore starts from a different position: **yes**, a consequence of the same thing (38518 against 38902).

Not covered: depths above 53K, and rows of rejected drafts (compared only at committed positions).

### Fix (host side, `src/engine/spec.cpp`)
`engine::decode` now ends a request the way plain decode does. `settle(tgt)`, called at every return of the speculative loop (stop mid-commit, cancel, context limit), where tgt is the position of the token the request stopped at (plain does not evaluate that token):
1. `rollback(tgt)` when the window evaluated beyond it (the rollback ring covers it);
2. one MTP catch-up call (`mtp_draft`, nd = 0, the same call `prefill_window` makes) for the positions of the last catch-up list up to tgt, and `mtp_keep_hidden` of the slot of position tgt - 1, so `mtp.n == n_past` and the kept hidden state is the true one.

The next-round catch-up list is now built before the commit loop (it depends only on the round's result), so a stop in the middle of the commit still has it.

Effect on the replay (`c3_spec` against `c1_plain`, 8 turns, same trace): outputs identical, all 8 requests' rows hash-identical (1,497 common rows, zero differences), the restore sequence equals plain's (reset, checkpoint, checkpoint, continue, checkpoint, checkpoint, continue, checkpoint), and `end_ckpt=1` on every turn (was 0). The cost is one small MTP call per request.

Sampled spec benefits too (the same state mismatch applied), but this task did not compare sampled spec against sampled plain: that equality does not hold by construction (see M9.5, the coupled sampling scheme).

### Regression test
`quick_spec_end_state` (in `tests/test_gpu_spec.cpp`, added to the quick filter in `CMakeLists.txt`, about 12 to 17 s): chat_1, `max_new` 17..28 (every offset of a 4-token window), fixed k = 3 and adaptive; after each spec run the tokens equal plain, `n_past` equals plain's, and `mtp_past == n_past`. Checked to fail without the fix: with `settle` disabled it reports mismatches such as `max_new=18 k=3: n_past 57 (plain 56), mtp_past 56` and `max_new=19: n_past 57 (plain 57), mtp_past 56` (24 runs).

## Part 2: deterministic draft controller

### Cost data (the static table)
Per-round trace `MAAVO_M95B_ROUNDS=1` (new, off by default): P, k, m, draft ms, verify ms. Data: `d1_cost` (adaptive, greedy, 12 turns at 23.7K to 53K, 2,807 rounds), `d2_k3` (fixed k = 3, 882 rounds, steady-state N = 4), `d3_short` (adaptive, 1.8K to 11.4K, 1,383 rounds). Medians (ms):

| | long (23.7K-53K) | short (1.8K-11.4K) |
| --- | --- | --- |
| verify N=2 | 14.045 | 13.572 |
| verify N=3 | 17.556 | 17.095 |
| verify N=4 | 19.910 (fixed k=3) | not measured at steady state |
| draft k=1 | 0.900 | 0.846 |
| draft k=2 | 1.633 | 1.516 |
| draft k=3 | 2.174 (fixed k=3) | not measured at steady state |

Linear fits against depth have slopes within the noise (about -0.01 to -0.08 ms per 1K positions, both signs), so the table has no depth term. The table in `DraftController` uses the long-depth medians. The 12 N=4 rounds in the adaptive data are the "measure every k once" rounds at the start of each request: they take 64 to 67 ms against 19.9 ms in steady state. The static table skips that probe, so it also saves about 40 ms per request.

### Implementation
`SpecConfig::static_cost` (default false): `DraftController` takes `tv_` / `td_` from the table above and ignores the measured times, so k is a function of the acceptance history only (the UCB bonus and decay are unchanged). Server option `--spec-static-cost` (`EngineBackend` option `spec_static_cost`, shown in the description line). The default behaviour is unchanged.

### Reproducibility (`repro.sh`, sampled T = 0.7, long depth, 8 turns)
- `--spec-static-cost`: seeds 9300 and 9301, three runs each (the A/B run plus two more): identical outputs in all 8 turns.
- Clock controller (A), seed 9300, three runs: first differing turns 3 and 4 (differs run to run, as in M9.5).

### Paired, interleaved A/B (`ab.sh`)
A = current controller, B = `--spec-static-cost`. Per seed (9300 to 9304, five replays with different prompts): one fresh server for each of A and B, the order alternating by seed. Decode tok/s of a run = all generated tokens / all decode time of the replay (8 turns at 23.7K to 52K positions, or 12 turns at 1.8K to 12K). Greedy outputs of A and B are identical for all 10 pairs.

| Config | A mean | B mean | mean B - A, 95% CI (t, n = 5) |
| --- | --- | --- | --- |
| long, greedy | 111.88 | 113.15 | +1.27 tok/s [-1.28, +3.83] |
| short, greedy | 109.44 | 115.21 | +5.77 [-12.75, +24.29] (seed 9301 A: 82.38, a load spike) |
| long, sampled T=0.7 | 111.33 | 110.19 | -1.14 [-7.51, +5.22] |
| short, sampled T=0.7 | 115.00 | 107.18 | -7.82 [-27.56, +11.93] (seed 9302 B: 78.87, a load spike) |
| all 20 pairs | | | -0.48 [-5.85, +4.90]; median +0.12; B faster in 10 of 20 |

**Caveat:** the test rule says to discard a batch run above load average 3. The load average was 2.2 to 6.6 (other agents compiling and M7.17 running) in every batch; per-run loads are in each run's `batch.log`. The two outliers are runs at load 5 to 6.6. So the intervals are wide and the result is "no measurable difference", not "equal". CI not entirely on the slow side holds in all four configs and for the pooled data; with the short-sampled config the point estimate is negative.

### Recommendation
- Keep `--spec-static-cost` as an opt-in option, and use it (with the sampled replay) for A/Bs that compare sampled outputs; it gives reproducible sampled output without fixing k to 1..3. It is not made the default, because the throughput comparison needs a quiet-machine rerun first: `scripts/gpu_run.sh bench/results/m9.5b/ab.sh NAME short|long TEMP 9300 ... 9304`, then `python3 bench/results/m9.5b/ab_an.py NAME`.
- The cost table is for this model and these targets; a different GPU or kernel set (M7.17) changes the table. Re-measure with `MAAVO_M95B_ROUNDS=1` and `fit_cost.py`.

## Tests
- `quick_spec_end_state` (new) passes, and fails without the fix.
- `ctest -L quick` in `build_m95b` after the Part 1 changes: 7/7 passed (gpu_quick 114.7 s). After the Part 2 changes (controller table, option, round trace) I ran `backend_draft_controller_settles` and `quick_spec` (quick_spec_exact, quick_spec_end_state): all passed; the full `ctest -L quick` was not repeated after Part 2 (no engine or kernel code changed in it, only the controller constructor and `update`).
- Replay comparisons as above.

## Changed files
- `src/engine/spec.cpp`: `settle` (the fix), next catch-up list built before the commit loop, `MAAVO_M95B_TRACE` (per-row top-2 and hash, greedy), `MAAVO_M95B_ROUNDS` (per-round costs), `static_cost` in `DraftController::update`.
- `src/engine/spec.h`: `SpecConfig::static_cost`, the cost table in the `DraftController` constructor.
- `src/engine/engine.{h,cpp}`: `Engine::debug_row` (debug only).
- `src/server/engine_backend.{h,cpp}`, `src/tools/server/main.cpp`: `--spec-static-cost`.
- `tests/test_gpu_spec.cpp`, `CMakeLists.txt`: `quick_spec_end_state` in the quick filter.
- No kernel, prefill, window-plan, platform or Windows file touched. `bench/results/m9.5b/` holds the data and scripts.
