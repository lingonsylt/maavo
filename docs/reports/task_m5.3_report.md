# Task M5.3 report: sampling and exact speculative sampling

Status: implemented, tested and measured on UD-IQ4_XS (expert cache mode), Strata stopped, all GPU work through `scripts/gpu_run.sh`.
Raw outputs: `bench/results/m5.3/iq4xs_cache/` (the measurement batch, `scripts/bench/m53_run.sh`).
`bench/results/m5.3/iq4xs_cache_prefix_bug/` is a first batch measured with a bug (see section 6); **it does not count** and is kept only as a record.

## 1. Result in one paragraph

Plain and speculative generation share one loop (`engine::decode`) with a per-token callback, cancellation and the adaptive draft-length controller; the server uses it
and its copied fixed-k loop is deleted. Sampling (temperature, top_k, top_p, min_p, repeat/presence/frequency penalties, seed) runs on the GPU for plain
decoding (full 248320-entry head) and as exact speculative rejection sampling against the V = 32768 MTP head. Greedy output is unchanged (all spec/cache exactness tests
and all 12 `maavo-run` prompts report "all speculative outputs equal the plain greedy output"; tok/s at T = 0 equals the M4.1b numbers within about 1 %). The statistical test
(1000 seeded runs per set, plain vs speculative) finds the same token distribution at every position (worst z +2.15, threshold 3.5), while a negative control (T 1.0 vs T 0.8) is rejected at z +17.6.
At temperature 0.7 / top_p 0.95 adaptive speculative decoding is 1.298x plain (medians over 12 prompts); fixed k = 3 is only 1.034x.

## 2. Design

### 2.1 Generation loop (src/engine/spec.h, spec.cpp)
- `DraftController` (the M5.2 adaptive controller, now public, copies its `SpecConfig`).
- `GenParams {max_new, sampling::Params, seed, ctx_limit}`, `GenHooks {on_token, cancel}`, `GenOutcome {stop, context_limited, n_generated, decode_s}`.
- `prefill_window(e, prompt, mtp, sampling*, seed, start)`: teacher-forced windows of 4; with `start > 0` it continues on a prefix already in the engine (prefix reuse); with sampling the first token is a draw (RNG index 0) from the last window row.
- `decode(...)`: plain (spec = nullptr) or speculative; greedy or sampled. `generate(...)` = reset + prefill + decode.
- `generate_plain` / `generate_spec` (M5.2 interfaces) are thin greedy wrappers; `tests/test_gpu_spec.cpp`, `test_gpu_cache.cpp` and `maavo-run` compile and pass unchanged.
- Greedy plain still uses the N = 1 window pass (`eval_window`) as before; other exec modes use `Engine::eval`.
- Plain RNG index of token n is n (the prefill draw is 0). A speculative round starting after n delivered tokens uses indices n .. n + k for drafts (role 1), acceptance tests (role 2), residual (role 3) and bonus (role 0), so the streams of different roles never collide.

### 2.2 Sampling semantics (src/core/sampling.h, the CPU reference)
Order: penalties, temperature, top_k, top_p, min_p, draw (`temperature_last` selects llama.cpp's order; the server does not expose it). Penalties as llama.cpp
(repeat first: `z <= 0 ? z*r : z/r`; then `z -= count*frequency + (count>0)*presence`) over the last `repeat_last_n` tokens (default 64) of prompt + output.
Probabilities are integer weights `(uint64)(exp(e) * 2^44)`, so every sum is an exact integer sum: the GPU reduction order cannot change the result and runs are bit-reproducible.
top_k / top_p keep ties at the boundary. The RNG is counter based (`rng64(seed, index, role)`, splitmix-style), identical on host and device, and the draw is an unbiased `mulhi64(R, W)`.

### 2.3 GPU sampler (src/kernels/hip/sampler.hip, src/engine/sampler.{h,cpp})
One cooperative launch of 60 workgroups of 256 threads with a monotone-counter grid barrier (3 s timeout and abort flag, same style as the window kernel). Rows of a launch are
split over groups of `nwg / nrows` workgroups. Stages: penalties in place, row maxima, radix select (8-bit digits, 4 passes over a monotone float key) for the top_k count and the top_p mass,
sum of kept weights, then either the draw (owner slice walk) or the verify round: acceptance chain (`u * wq * Wp < wp * Wq`, evaluated redundantly in every workgroup so the barrier sequence is identical),
then the residual `floor(max(0, P - Q) * 2^52)` pass and draw, or the bonus draw from the target row k. A draft step stores its distribution state (`qst`) and a copy of the draft logits (`qbuf`) for the verify.
The draft chain has no host round trip (MTP launch -> sampler -> MTP launch, the next embedding is read from the sampled row); with penalties the host syncs once per step because the next history needs the previous draft.

### 2.4 Exact speculative sampling
Draft x ~ q (the same parameters applied to the draft head's logits over its V = 32768 rows; q = 0 elsewhere), accepted with probability min(1, p(x)/q(x)); on rejection the token is drawn from norm(max(0, p - q)); with all k accepted the bonus is drawn from p_k.
p comes from the verify window's kept head logits (`Engine::eval_window_keep`, `wlogits` rows). The residual treats tokens outside the draft vocabulary as q = 0.
Limits: sampled speculative decoding needs the reduced draft head (with `--mtp-vocab 0`/full head it throws "unavailable: ..."; no fallback).

### 2.5 Host round trip vs GPU (measured, `smpgpu_timing`, median of 200, wall time including launch and sync)
| parameters | GPU plain draw (us) | host: copy 248320 floats (us) | host: CPU filter and draw (us) |
| --- | --- | --- | --- |
| T 0.7 | 504.8 | 99.2 | 2313.3 |
| T 0.7 top_p 0.95 | 570.1 | 100.9 | 11255.8 |
| T 0.7 top_k 20 top_p 0.95 | 528.3 | 96.6 | 1861.8 |
| + min_p 0.05 + penalties | 542.0 | 96.7 | 1777.1 |
| greedy + repeat penalty | 76.2 | 96.6 | 110.0 |

The CPU numbers are my own reference implementation (`sampling::process`, written for clarity, not tuned: no `nth_element`, no SIMD); I did not measure an optimised CPU sampler. The copy alone (about 0.1 ms) is cheap,
the filter on 248K entries is not (1.8 ms and up on this CPU). The GPU draw wins by 3.5x to 20x against this reference and keeps the logits on the device, so I kept the GPU sampler.
Other sampler costs (same test): draft step 43-72 us, verify (k = 2) 127-167 us (the verify rows are measured inside speculative rounds as "sampler" 0.11-0.18 ms per round).
The 0.5 ms plain draw is the expensive one (four radix passes over 248K logits, each a grid barrier); I did not optimise it.

## 3. Exactness tests and statistics

| test (ctest) | what it shows | result |
| --- | --- | --- |
| `sampling_cpu` (6 tests) | CPU reference vs a naive sort-based implementation: 400 cases, 0 kept-set mismatches, worst abs(P - P_naive) 1.65e-8. Acceptance/residual math on 300 synthetic (p, q) pairs: output distribution equals p, max abs error 4.26e-15. Monte Carlo of the round: token chi2 15.2 over 13 bins, accepted 0.3530 vs 0.3536 expected, bonus chi2 3.2. Negative control (a wrong residual) is detected (0.042). RNG uniformity chi2 14.12 (15 dof), 2.65 (3 dof). | pass |
| `gpu_sampling` (`smpgpu_`) | GPU kernel vs the CPU reference: 960 draws on 120 random rows 0 differ; 150 verify rounds (random k, parameters, correlated synthetic draft head) 0 differ (accepted 18 of 292 drafts: the accept branch is exercised in only 17 rounds, the rejection branch in 133; the Monte Carlo above covers the accept path statistically). | pass |
| `specsmp_window_rows_follow_the_model` | 4000 draws from each row of a real 4-position window pass vs the model's softmax from sequential N = 1 passes: chi2 90.6/94.0 dof, 93.6/94, 65.5/60, 40.5/37 (z -0.20, +0.02, +0.55, +0.47). | pass |
| `specsmp_spec_distribution_equals_plain` (UD-IQ2_XXS) | below | pass |
| `spec_*`, `cache_spec_exact` (greedy) | 0 mismatching runs (reduced head V = 8192, full head, IQ4_XS Q5_K, cache plus speculation: 409 rounds). | pass |
| `server_api` | 21 server tests including sampling parameter parsing (CPU, FakeBackend). | pass |

**End-to-end distribution test** (`tests/test_gpu_spec_sampling.cpp`, `specsmp_spec_distribution_equals_plain`): fixed raw prompt "The best way to spend a rainy afternoon is" (9 tokens), 4 generated tokens per run,
N = 1000 seeded runs per set (plain with seeds 1000000.., speculative with 2000000..). Statistic: two-sample chi-square homogeneity per position (pooled counts below 10 merged into one bin) and on the joint of tokens 0+1,
converted to a z score with the Wilson-Hilferty approximation; **a comparison fails at z > 3.5** (p about 2e-4 each; 10 comparisons, so about 2e-3 family-wise false alarm rate).
Set A: T 1.0, fixed k = 2. Set B: T 0.8, top_k 40, top_p 0.95, min_p 0.01, presence 0.5, frequency 0.2, repeat 1.1, adaptive k <= 3 (exercises the penalty path with drafts in the history).

| comparison | pos 0 | pos 1 | pos 2 | pos 3 | tokens 0+1 |
| --- | --- | --- | --- | --- | --- |
| A spec vs plain, z | +2.15 | +1.42 | -2.01 | +0.54 | +0.15 |
| B spec vs plain, z | +0.63 | +0.24 | +0.20 | +1.80 | +0.97 |

Acceptance in the test: A 1664/3018 drafts = 0.551, 1.599 tokens/round; B 1898/3344 = 0.568, 1.568 tokens/round, i.e. many accepted and many rejected drafts are in the sample.
Position 0 is produced by the same prefill draw in both modes (only the seed differs), so its z (+2.15 in A) is a pure sampling fluctuation inside the threshold, not a mode difference.
Negative control (plain T 1.0 vs plain T 0.8, same N): chi2 613.2 on 102 dof pooled over the four positions, z +17.58; each single position has z between +7.0 and +9.8, so a wrong distribution of this size is seen at every position.
Seeded runs reproduce in both modes (checked in the test). This test needs the real model and about 6 minutes of GPU time (`MAAVO_SPECSMP_N` changes N). Speculative and plain runs with the same seed give different text by design (different RNG roles/positions); only the distribution is equal.

Limits of the evidence: the test has power for distribution errors of the size of a temperature change (control) at 4 positions of one prompt; it does not cover long contexts, other prompts or the full-vocabulary tail (rare tokens are merged into one bin).

## 4. Measurements (UD-IQ4_XS, `--exec window --coop --experts cache`, profile `bench/results/m2.3/expert_profile_iq4xs.bin`, `--n 256 --runs 3`)

### 4.1 Temperature 0: equals the earlier numbers
Per prompt the new run (`t0_*.txt`) and the M4.1b run (`bench/results/m4.1/m41b_iq4xs`), decode tok/s median of 3:

| prompt | plain new/old | k=1 new/old | k=2 new/old | k=3 new/old | adaptive new/old |
| --- | --- | --- | --- | --- | --- |
| chat_1 | 103.58 / 103.05 | 137.69 / 137.21 | 137.54 / 137.25 | 117.44 / 116.30 | 134.71 / 134.12 |
| chat_2 | 103.61 / 104.80 | 131.54 / 130.45 | 118.82 / 117.96 | 104.98 / 103.66 | 129.94 / 129.45 |
| chat_3 | 103.44 / 105.06 | 128.27 / 127.80 | 118.07 / 117.96 | 102.65 / 101.82 | 126.53 / 126.65 |
| code_1 | 102.74 / 103.32 | 134.37 / 134.00 | 124.04 / 123.91 | 111.32 / 110.24 | 133.57 / 131.86 |
| code_2 | 103.98 / 104.48 | 137.67 / 136.54 | 138.02 / 137.04 | 126.41 / 124.69 | 134.16 / 133.55 |
| code_3 | 102.57 / 103.33 | 131.69 / 131.40 | 122.40 / 121.98 | 110.50 / 109.54 | 130.35 / 129.56 |
| math_1 | 103.20 / 104.77 | 147.54 / 147.13 | 156.18 / 155.59 | 141.66 / 140.28 | 153.99 / 153.33 |
| math_2 | 104.00 / 104.73 | 145.97 / 145.71 | 149.61 / 149.54 | 135.55 / 134.25 | 147.93 / 147.82 |
| math_3 | 104.11 / 104.74 | 148.03 / 148.03 | 151.86 / 151.40 | 140.51 / 139.13 | 149.13 / 146.98 |
| ml_de | 102.84 / 104.61 | 133.24 / 132.93 | 128.57 / 128.57 | 115.00 / 113.83 | 130.45 / 130.04 |
| ml_zh | 102.20 / 102.88 | 122.02 / 121.66 | 109.69 / 109.32 | 93.38 / 92.66 | 117.20 / 116.79 |
| ml_sv | 102.72 / 103.81 | 138.27 / 139.03 | 139.54 / 139.95 | 124.01 / 123.34 | 136.66 / 136.86 |
| median over prompts | 103.32 / 104.545 | | | | **133.865 / 132.705** |

Speculative numbers are within +-1.5 % of M4.1b (new adaptive median 133.865 vs 132.705, +0.9 %); plain is 1.2 % lower in the median (103.32 vs 104.545; per-prompt range 102.20-104.11 vs 102.88-105.06). I did not find the cause of that small difference
(run-to-run/thermal state is a possibility, not verified). Every `t0_*.txt` ends with "exactness: all speculative outputs equal the plain greedy output".

### 4.2 Temperature 0.7, top_p 0.95 (seed 1 + run index; sampled plain vs sampled speculative; outputs differ by design)
Medians over the 12 prompts of each per-prompt median of 3 runs (`t07_*.txt`):

| mode | median tok/s | min .. max over prompts | speed-up of medians | tokens/round (mean over prompts) |
| --- | --- | --- | --- | --- |
| plain, sampled | 95.32 | 93.80 .. 100.33 | 1 | 1 |
| spec k = 2 | 116.61 | 93.93 .. 146.40 | 1.223 | 2.200 |
| spec k = 3 | 98.61 | 77.74 .. 134.32 | 1.034 | 2.288 |
| spec adaptive | **123.74** | 111.30 .. 146.73 | **1.298** | 1.957 |

Per prompt, adaptive vs plain: chat 1.32 / 1.20 / 1.24, code 1.32 / 1.23 / 1.19, math 1.44 / 1.38 / 1.46, ml_de 1.31, ml_zh 1.16, ml_sv 1.29 (all above 1). Fixed k = 3 is slower than plain on chat_2 (77.7 vs 94.8), ml_zh and ml_sv:
it needs the third pass width and accepts 0.59 of the draft positions. Sampled plain decoding costs about 8 % of the greedy speed (95.3 vs 103.3 tok/s: 10.5 ms vs 9.7 ms per token); the GPU draw itself is about 0.5 ms
(section 2.5); I did not separate the cost of keeping the window logits from the draw (planned check "plain N = 1 with logits kept vs without" was not run).
Sampler share of a speculative round: 0.11-0.18 ms of the verify time (`sampler` column in `t07_*.txt`).

### 4.3 Acceptance at temperature 0.7 (pooled over the 12 prompts, all timed runs)
| mode | draft positions accepted / compared | rate | first draft position |
| --- | --- | --- | --- |
| k = 2 | 4994 / 7459 | 0.670 | 0.773 |
| k = 3 | 5131 / 8683 | 0.591 | 0.747 |
| adaptive | 4426 / 6081 | 0.728 | 0.771 |

For comparison at temperature 0 (greedy), the first draft position is accepted at 0.774 (k = 2) and 0.778 (adaptive): sampling at 0.7 / 0.95 lowers the first position's acceptance by at most 0.03 (k = 3: 0.747); the 12-prompt pooled rate is the number above.
Extra rows at T = 1.0, top_p 0.95 on three prompts (`t10_*.txt`, adaptive vs plain): chat_1 119.8 vs 94.1, code_1 118.5 vs 92.1, math_1 138.9 vs 99.3 tok/s.

## 5. What changed in the server
- `GenOptions` carries `sampling::Params` and a seed instead of `greedy`; `GenerateBackend::supports_sampling()` (default true). FakeBackend ignores the sampling parameters (its output is scripted) but records them (`last_options()`) and has a switch for `supports_sampling()`.
- API (`api.cpp`, all three endpoints): `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty` / `repetition_penalty`, `repeat_last_n` / `penalty_last_n` (default 64), `seed` (integer in [0, 2^53); absent: random, reported as `maavo.seed`). Invalid values are 400 `invalid_value`, never clamped.
  An absent temperature stays greedy (documented; OpenAI's default would be 1.0). Still refused: `n > 1`, `best_of > 1`, `logprobs`, `top_logprobs`, `logit_bias`, `response_format` other than text, `echo`, `suffix`.
- The 400 for sampling is gone for backends that can sample. `--allow-greedy-fallback` is kept and still meaningful only for a backend that cannot sample (engine not in window mode): without the flag such a request is 400 `unsupported_sampling`; with it the request runs greedily and is flagged in `X-Maavo-Notes`.
- `EngineBackend`: the copied fixed-k loop and plain loop are deleted; it calls `engine::prefill_window` and `engine::decode`. New `--spec-adaptive` flag (draft length 1..K). `fed_` for prefix reuse is rebuilt from `Engine::n_past()` (prefix reuse is still plain-decode only). Banner and `describe()` state whether sampling is on.
- `docs/RUNBOOK_server.md`: sampling section rewritten, adaptive flag, sampled example request. `tests/test_server.cpp::srv_sampling_policy_is_explicit` rewritten (parameter pass-through, seed reporting, invalid values, backend without sampling, fallback flag).
- `maavo-run`: `--temp --top-p --top-k --min-p --presence --frequency --repeat --repeat-last-n --seed` (with `--spec`: sampled plain vs sampled speculative, speed and acceptance).
- Server end-to-end on the GPU: see section 7 (smoke test).

## 6. A bug found and fixed on the way (affects the first, discarded batch)
The MTP kernel writes its own greedy argmax into `d_tok[di]` / `d_row[di]` at the end of every launch. In the sampled draft chain the second launch (nd = 1) therefore overwrote the sampled first draft with the argmax of step 2.
Symptom: first-draft acceptance 9 % at k >= 2 (vs about 77 % now) and a distribution test failing at positions 1-3 (z up to +19.6). Fix: `PTokenM::skip_draft_out` (the launches of the sampled chain do not write the draft outputs; the sampler does).
Earlier a second bug was found by the GPU-vs-CPU verify test: the top_k/top_p cutoff was computed per row but shared across rows (single-row launches hid it; multi-row verify launches deadlocked on the barrier). Fixed by publishing the per-row cutoff through the scratch buffer (`Scr::kap`).
All numbers in this report were measured after both fixes.

## 7. Server smoke test on the GPU
`maavo-server` with UD-IQ2_XXS, `--exec window --coop --ctx 1024`, once plain and once with `--spec 3 --spec-adaptive --mtp-vocab 32768` (through `gpu_run.sh`, prompt "Name three colours.", `max_tokens` 24, thinking off).
Requests sent in each mode: sampled (T 0.8, top_p 0.95, top_k 40, seed 7) twice, sampled with presence + repeat penalty, greedy, and a streamed sampled request. All returned 200 with the expected `maavo.sampling` field (`sampled` with `seed` 7, `greedy`), the two seeded requests gave identical text,
the streamed response delivered 12 SSE data events, and the server log shows the per-request lines (gen 11 tokens, decode about 62 ms in the speculative run). The prompt is nearly deterministic ("1. Red 2. Blue 3. Green" in every request), so this smoke test shows that the sampled paths run through the real server
in both modes without error and reproduce under a seed; it is **not** evidence about distributions (section 3 is). I did not run pi or a long agent session against the server.

## 8. Files touched
New: `src/core/sampling.{h,cpp}`, `src/engine/sampler.{h,cpp}`, `src/kernels/hip/sampler.hip`, `src/kernels/hip/sampler_params.h`, `cmake/maavo_sampling.cmake`, `tests/test_sampling.cpp`, `tests/test_gpu_sampling.cpp`, `tests/test_gpu_spec_sampling.cpp`, `scripts/bench/m53_run.sh`, this report, `bench/results/m5.3/`.
Rewritten: `src/engine/spec.{h,cpp}` (these were untracked M5.2 files; the old loop was replaced as described in 2.1).
Modified: `CMakeLists.txt` (one `include(cmake/maavo_sampling.cmake)` line), `cmake/maavo_gpu.cmake` (`sampler` added to the kernel list), `src/engine/engine.{h,cpp}` (new sampling API, `eval_window_keep`, `sample_row`, `mtp_draft_sampled`, `spec_verify`; the logits buffer of the MTP scratch; localized, no change to `Engine::prefill` territory),
`src/server/{backend.h,engine_backend.{h,cpp},api.{h,cpp},fake_backend.{h,cpp}}`, `src/tools/server/main.cpp`, `src/tools/run/main.cpp`, `tests/test_server.cpp`, `docs/RUNBOOK_server.md`.
**Kernel files:** new `sampler.hip` and `sampler_params.h`; in the MTP part only `mtp_params.h` (`PTokenM`: `want_logits`, `skip_draft_out`, `chain_row`) and `decode_mtp.hip` (embedding source from `chain_row`; `want_logits` passed to the head instead of the literal 0; the `skip_draft_out` condition on the d_tok/d_row write).
**Not touched:** `decode_window.hip`, `window_common.h`, `gemv_v2.h`, any `src/platform` file. No OS conditionals added.

## 9. Not done / not measured
- Cost of keeping the window logits in plain decoding separately from the draw (see 4.2).
- Sampled speculative decoding with penalties was tested for exactness (set B) but not benchmarked for speed; it costs one host sync per draft step.
- No optimisation of the 0.5 ms plain draw (a candidate: fewer radix passes or a top-k prefilter) and no optimised CPU sampler as a comparison.
- Sampled speculative decoding with the full-vocabulary draft head is not supported ("unavailable" error).
- Long-context behaviour (positions beyond the tested lengths) and logprobs are not covered.
