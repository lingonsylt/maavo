# Task M9.5: why identical server runs give different outputs

Build `build_m95` (HEAD `9ef75a1` plus the changes below), port 8095, one agent, 8 turns, `MAXTOK=384`, prompts 23.7K to about 50K tokens, warm start, every run under `scripts/gpu_run.sh`. Raw data: `bench/results/m9.5/` (`b1_*` to `b5_*`, `cmp.py`, `hcmp.py`, `batch1.sh` to `batch5.sh`). Two runs are "identical" when every turn's reasoning, content and tool-call names and arguments are equal (tool-call ids excluded).

## Result in one line
The cause is the adaptive draft controller. It chooses k from measured milliseconds, so k differs between runs, and a sampled speculative output depends on k. It is not a numeric bug: the logits are bit-identical run to run. The engine itself is deterministic.

## Which modes are reproducible

| Mode (two cold-ish server starts each) | Result |
| --- | --- |
| Greedy (T=0), adaptive spec, prefix reuse | identical, 8 turns (`b1_greedy`, g1/g2) |
| Sampled, adaptive spec (production default) | differs: turn 5 (`b1_sampled`), turn 4 (`b4_ktrace`); the earlier runs h1/h2 turn 5, s1/s2 turn 3 |
| Sampled, adaptive spec, prefix reuse off | differs, at turn 1 (`b2_noprefix`) |
| Sampled, `--no-spec` | identical, 7 turns, and the FNV hash of every sampled logits row is identical: 1,675 rows (`b3_nospec`) |
| Sampled, `--no-spec`, prefix reuse off | identical, 3 turns, 508 logits hashes identical (`b3_noprefix`) |
| Sampled, fixed k=3 (`--spec 3`, no `--spec-adaptive`) | identical, 8 turns (`b2_fixedk`) |
| Sampled, adaptive spec, `--spec-sampled-k 2` (new) | identical in 3 runs, 8 turns (`b4_fix`); identical with `--sessions 4`, 2 runs (`b4_fix_sess`) |

Note: the server default is speculation ON. My first "no spec" batch (`b2_nospec`) did not pass `--no-spec` and is invalid; it is the default configuration. `agent_replay.sh` now uses `--no-spec` for `NOSPEC=1`.

## Cause, with evidence
- With speculation off the whole path is deterministic, with the prefix cache on or off. So the expert cache state, MoE rounding paths (slot, staged, zero-copy, deferred dequant), prefill chunking, checkpoints and the sampler RNG indexing are ruled out for the sampled case: the logits hash of every sampled token is equal in both runs.
- `DraftController::update` feeds `draft_ms` and `verify_ms` (steady_clock) into the cost terms `td_` / `tv_`, and `choose()` maximises expected tokens over that cost. The cost estimates change with run timing, so k changes.
- A sampled round draws its drafts from q with `rng64(seed, n_generated, ...)` and accepts or resamples against p. A different k gives a different draw sequence. The output is still correctly distributed but it is a different realisation. Fixed k removes the dependence.
- Direct trace (`MAAVO_M95_HASH=1`, adaptive, two runs, `b4_ktrace`): the k sequences are equal for 268 rounds and first differ at round 268 (k=1 against k=2, `n_gen=9`), which is in request 4. The first differing output turn in that pair is turn 4.
- Greedy is unaffected because greedy speculation commits the argmax of the verify window whatever k is.

## Fix
`--spec-sampled-k N` (N = 1..3, default 0 = off, behaviour unchanged): sampled requests use fixed draft length min(N, K) instead of the adaptive controller. Greedy requests keep the adaptive controller. It is opt-in; outputs of every existing configuration are unchanged. Result: reproducible across runs and with `--sessions 4`.

**[DECISION]** whether `scripts/serve.sh` (and the engine default) should set it. The own earlier measurement (plan, M9.x section 14) shows adaptive 125.56 against fixed k=2 125.75 tok/s at T=0.7, so the cost looks small; I did not measure throughput here. The alternative, a deterministic controller with constant cost tables, needs per-target constants, so I did not build it.

Not built: a coupled sampling scheme where each token is a function of (logits, u_n) only, so the output would equal plain sampled decode for any k. That would make speculation exact against plain decode for sampled output, but it changes the acceptance rule and rate. It needs a design decision.

## Separate finding: greedy spec is not equal to greedy plain decode here
Greedy, adaptive spec (`g1`) against greedy `--no-spec` (`b5_greedy_nospec`): equal for turns 0 to 4, differ in turn 5. Spec stops with "...a couple of calls." and plain continues with "...in parallel to test." So the sentence-end token was chosen differently, which suggests a near-tie between "." and " in" with N=4 window rounding against N=1 rounding. I did not look at the logits or the window kernels. This is one observation (one prompt, one pair), not a run-to-run problem: each mode is reproducible by itself. It conflicts with "spec must be exact against plain decode" if that is meant bit-exact for real prompts. Next step if wanted: log the top-2 logits of both paths at that token (the hash instrumentation here is the starting point).

## Other checks made
- Candidates ruled out by the `--no-spec` result: expert cache, MoE paths, batched prefill, prefix checkpoints, sampler indexing, uninitialised memory, atomics and reductions (all of them would show in the logits hash).
- Not ruled out for the speculative path beyond the controller: nothing else was needed to explain the divergences; fixed k is reproducible.

## Tests
- `ctest -L quick` in `build_m95`: 7/7 passed. No GPU test was added: the check is the replay comparison above.
- Replay comparisons as in the table.

## Changed files
- `src/server/engine_backend.{h,cpp}`: `spec_sampled_k` option, validation 0..3, used in `generate`, shown in the description line.
- `src/tools/server/main.cpp`: `--spec-sampled-k N`.
- `src/engine/engine.cpp`, `src/engine/spec.cpp`: `MAAVO_M95_HASH=1` debug output (per sampled token a logits FNV hash; per round the chosen k). Off by default; one static flag check.
- `scripts/bench/agent_replay.py`: `--temperature`. `scripts/bench/agent_replay.sh`: `REPLAY_ARGS`, `NOSPEC=1`, `NOPREFIX=1`, `SPECARGS` overrides.
- No Windows or platform files were touched.
