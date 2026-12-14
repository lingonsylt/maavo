# Task M5.5 report: DraftController re-tune, server defaults, prefill cancel in the server, pf_hc_norm

Status: done and measured, with limits stated below. Strata stopped, every GPU command through `scripts/gpu_run.sh` (shared GPU lock with M7.1), build dir `build_m55`, `-j4`. Nothing committed; `docs/archive/MASTER_PLAN.md`, `src/platform/*`, Windows files untouched.
Raw output: `bench/results/m5.5/` (`screen_t0`, `screen2_t0`, `screen3_t0` = tuning, `final_t0`, `final_t07` = final, `server_smoke.log`, `gpu_backend_tests.log`, `gputests*.log`), `bench/results/m6.2/prefill_speed_iq4xs_cache_m55_*.log` (prefill).

## 1. Summary

| Item | Result |
|---|---|
| 1. DraftController re-tune | New controller (per-draft-length acceptance estimates + optimism bonus). T=0, 12 prompts, median of per-prompt medians: **adaptive 137.08 tok/s vs fixed k=2 137.09, k=1 134.64, k=3 133.56** (M5.4: 134.06 / 137.36 / 135.40 / 134.53, other session). Mean over prompts: adaptive 139.91 vs k=2 138.72. T=0.7: adaptive 125.56 vs k=2 125.75, k=3 112.25; mean 129.60 vs 126.58. **Matches the best fixed k at the median (not beats it); wins on the mean; does NOT win on math** (section 2.4). Exactness spec == plain greedy on all 12 prompts. |
| 2a. Updated MTP file by default | Done: explicit, logged lookup, `--no-mtp-file` disables. |
| 2b. `--spec adaptive` by default | Done (server, `--exec window`): adaptive k <= 3, `--no-spec` / `--spec 0` disable. Reason: section 3. |
| 2c. `Engine::set_prefill_cancel` in `EngineBackend` | Done and tested (GPU test + server smoke): section 4. |
| 3. `pf_hc_norm` | The block-per-row kernel is not in the tree (files are untracked), so no revert was possible. Retuned: gamma loaded together with the row. **hc norm 277.5 -> 260.4 ms at 16K (-17 ms, -6 %)**; total 16K prefill unchanged within noise. The ~40 ms regression is **not** recovered (only ~17 ms of it). |
| 4. ctests | CPU ctests 6/6 pass. GPU: `gpu_spec`, `gpu_spec_sampling`, `gpu_backend` pass (final rerun: section 6). **`gpu_prefill` fails (SEGFAULT) in `prefill_qsa_attn_wmma_vs_fma`, not from this task: M7.1 added arguments to `pf_qsa_attn` (`Ks, Vs, kv_i8`) and `tests/test_gpu_prefill.cpp` still launches it with the old argument list** (the same test passes with the older `build_m61` binary). Their file; not touched. |

## 2. DraftController (task 1)

### 2.1 What was wrong
The M5.2 controller already maximised expected tokens per ms, but (a) its prior (a_j = 0.62) and the "every 16th round drafts kmax" exploration were tuned to the old acceptance curve (the exploration costs a k=3 round, ~20.3 ms against 17.0 / 13.2 ms, in 1/16 of the rounds even when k=3 is clearly worse), and (b) it assumed one acceptance estimate per draft position, independent of the draft length. Measured fixed-k runs show it is not: on code_1 the acceptance of the first draft is 336/429 = 0.78 in k=1 rounds, 237/342 = 0.69 in k=2 rounds and 210/291 = 0.72 in k=3 rounds (T=0, `screen_t0/code_1.txt`). I did not investigate the cause in the engine (probably MTP-cache state left by deeper drafts after a rejection); the controller now models it.

### 2.2 New controller (`src/engine/spec.{h,cpp}`, only the controller changed)
`choose()` still maximises `E_k / (T_verify(N = k + 1) + T_draft(k))` with the running per-pass costs (EMA 0.1, every length measured once first). Changes:
* acceptance of position j is estimated **per draft length k**, `a_k(j) = (acc_k,j + w a_pooled(j)) / (reach_k,j + w)`, shrunk towards the pooled estimate (`mode_w` w = 16), decay 0.98 per round as before;
* priors per position 0.85 / 0.75 / 0.65 (M5.4 acceptance curve) instead of 0.62;
* the periodic "draft kmax" exploration is off (`explore_every = 0`); exploration comes from an optimism bonus `a + ucb * sqrt(a (1 - a) / (reach + w))` (`ucb` = 0.25), which grows back for a length that has not been drafted for a while;
* new `SpecConfig` fields `mode_w`, `ucb` (defaults 16, 0.25). `maavo-run --spec` accepts `a:<ucb>:<decay>:<explore_every>:<kmax>:<mode_w>` for tuning (plain `a` = shipped defaults).

### 2.3 Tuning (T=0, 256 tokens, 3 runs, one process per prompt with all variants interleaved; run-to-run noise about 1-3 % per prompt)
`screen_t0` (6 prompts), `screen2_t0` (12 prompts, but chat_2 / ml_zh / chat_3 k=1..3 columns show contention from another process, e.g. chat_2 k=1 75.11, so that table is partly unusable), `screen3_t0` (12 prompts, clean). Median / mean of the 12 prompts in `screen3_t0`: k=1 134.71 / 134.94, k=2 136.73 / 138.76, k=3 134.29 / 135.80; adaptive (mode_w 8, ucb 0 / 0.15 / 0.25): 137.42 / 139.44, 134.94 / 139.57, 136.67 / 139.90; (mode_w 16, ucb 0.25): 136.93 / 140.06. The variants are within noise of each other at the median; the final choice (ucb 0.25, mode_w 16) has the best mean and recovers ml_zh (118.35 vs 111.9 for fixed k=2) and is not the best at the median (a mode_w 8, ucb 0 variant was +0.4 %), i.e. the choice is made on the mean and on the math rows, and was selected on the same prompts it is then reported on (selection bias, small).

### 2.4 Final measurement (`final_t0`, `final_t07`, same binary and flags as the shipped defaults; decode tok/s median of 3, tokens/round in the files)
T=0 (`a` = shipped adaptive):

| prompt | k=1 | k=2 | k=3 | adaptive |
|---|---|---|---|---|
| chat_1 | 136.68 | 141.64 | 140.80 | 140.34 |
| chat_2 | 133.35 | 127.25 | 117.51 | 127.37 |
| chat_3 | 130.32 | 121.70 | 109.27 | 128.86 |
| code_1 | 132.64 | 130.52 | 127.75 | 130.26 |
| code_2 | 135.93 | 140.54 | 139.36 | 140.63 |
| code_3 | 130.33 | 129.54 | 126.33 | 132.36 |
| math_1 | 146.33 | 165.49 | 172.59 | 169.84 |
| math_2 | 139.86 | 158.60 | 155.80 | 156.71 |
| math_3 | 142.96 | 158.11 | 163.00 | 154.95 |
| ml_de | 132.63 | 133.64 | 127.57 | 133.82 |
| ml_sv | 136.29 | 144.83 | 143.39 | 146.16 |
| ml_zh | 120.76 | 112.73 | 99.20 | 117.59 |
| **median** | 134.64 | 137.09 | 133.56 | **137.08** |
| mean | 134.84 | 138.72 | 135.21 | 139.91 |

T=0.7 / top_p 0.95 / seed 1 (k=1 not run, as M5.3/M5.4): median k=2 125.75, k=3 112.25, adaptive 125.56; mean 126.58 / 119.04 / 129.60. Per prompt adaptive vs k=2: chat_1 118.03 vs 124.43, chat_2 113.96 vs 103.63, code_1 134.08 vs 128.62, math_1 156.62 vs 159.10, math_3 154.44 vs 153.87 (full table: `m55_summary.py bench/results/m5.5/final_t07`). Plain decode at T=0.7 in that session was 91.8-98.5 tok/s per prompt (it differs by session; see the files).

Against the M5.4 numbers (different session, plain drift about -1 %): adaptive 134.06 -> 137.08 at the median (+2.3 %), fixed k=2 137.36 -> 137.09, k=3 134.53 -> 133.56.

**Not met:** "win on math (k=3 175.35 on math_1)". Adaptive: math_1 169.84 (k=3 in the same session: 172.59), math_2 156.71 (k=2 158.60), math_3 154.95 (k=3 163.00). On math the controller picks k=3 in most but not all rounds (tokens/round 3.10 / 3.11 / 2.72 against 3.45 / 3.11 / 3.27 for fixed k=3); a variant with a larger bonus (mode_w 8, ucb 0.5) reached 174.75 on math_1 but lost 3 to 5 % on chat_3 / ml_zh. I did not find a setting that wins both within the measurement noise. On math_1 the gain over the M5.4 adaptive is nil (170.55 -> 169.84). Against M5.4 (other session) the adaptive per-prompt values are within noise on most prompts (chat_3 128.86 vs 128.13, ml_zh 117.59 vs 116.93, code_3 132.36 vs 131.95); I did not isolate where the +2.3 % median comes from.

Exactness: `exactness: all speculative outputs equal the plain greedy output` on all 12 prompts (`final_t0/*.txt`) and in `gpu_spec` (ctest, adaptive included; section 6). T=0.7 sampling is exact by construction (the controller only changes the draft length); `gpu_spec_sampling` passes.

### 2.5 Unit test
`tests/test_gpu_backend.cpp::backend_draft_controller_settles` (CPU only, synthetic rounds with the measured M5.4 costs): with acceptance 0.95/0.92/0.90 it picks k=3 in 300/300 rounds (after 100 warm-up rounds), with 0.55/0.6/0.6 it picks k=1 in 282/300 (k=2 in 17, k=3 in 1).

## 3. Server defaults (task 2)
* `maavo-server` (real engine, `--exec window`): **speculative decoding is on by default**, adaptive k <= 3, `--mtp-list config/draft_vocab_corpus.i32` (relative to the working directory; if the file is missing the server exits with an error saying so, no silent fallback), `--mtp-vocab 32768`. `--no-spec` or `--spec 0` turn it off, `--spec K` gives fixed k (or with `--spec-adaptive`, adaptive up to K). With `--fake`, `--no-spec` is refused like the other engine options. Other `--exec` modes: unchanged (spec off). Reason it is "the best default" is measured, not assumed: adaptive is +36 % over plain decode at T=0 (137.08 vs plain ~101-104 tok/s in M6.2 / M5.4) and matches the best fixed k at the median with a better mean; fixed k=3 loses 4 to 20 % on several prompt types (chat_2 117.5 vs 133.4 for k=1).
* **Updated MTP file:** with spec on and no `--mtp-file`, `~/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` is used when it exists **and** the model's own `blk.40.ffn_up_exps.weight` is not already Q4_K (the IQ2_XXS file already has the updated block). Every outcome is logged at start (`mtp-file lookup: ...`: used / not present / model block already Q4_K / HOME unset); `--no-mtp-file` disables the lookup (logged). Observed with UD-IQ4_XS (`server_smoke.log`): `mtp-file lookup: using the updated MTP block ... (model's own block 40 experts: Q5_K; --no-mtp-file disables)`. Only this one file is looked up; the check is the type of one tensor, not a metadata comparison (as in M5.4).
* Not run: the server with `--no-spec` / `--no-mtp-file` on the GPU (compiled; the parsing paths are trivial but untested), IQ2_XXS with the new defaults (the lookup rule for it, "model block already Q4_K", was not exercised on the GPU), `docs/RUNBOOK_server.md` updated.

## 4. Prefill cancel in the server (task 2)
`EngineBackend::prefill()` installs the request's cancel function with `Engine::set_prefill_cancel` for the duration of the batched prefill (RAII, removed afterwards, also on exceptions); a prefill that returns fewer tokens than asked makes `generate()` return `StopReason::Cancelled` without decoding, with `fed_` cleared (the engine holds a partial sequence; the next request resets, as every request without prefix reuse does; with prefix reuse `fed_` empty forces a full reset). Granularity: between chunks (chunk 2048, about 0.8 s at 16K).
* GPU test `backend_prefill_cancel` (`tests/test_gpu_backend.cpp`, ctest `gpu_backend`, UD-IQ2_XXS, chunk 256, a prompt of 1000-1800 tokens (size asserted, exact count not printed)): cancel after the first chunk: stop = Cancelled, 0 tokens, 2 polls, **prefill 131.4 ms against 703.4 ms for the full run**; an always-true cancel stops before chunk 0; the next uncancelled request returns the same 8 greedy tokens as the first.
* Server (UD-IQ4_XS, `scripts/bench/m55_server_smoke.sh`, `server_smoke.log`): 13,837-token prompt, full request 5,428 ms total (prefill 5,264 ms); the same request with the client disconnecting after 1.5 s: server log `client went away`, and a 38-token request sent right after took 486 ms in the server (wall 1,243 ms measured by the client, which includes waiting for the aborted chunk), i.e. the server was not busy for the rest of the 5 s prefill. Only one disconnect scenario (non-streaming, T=0) was run.
* The sampled-prefill path (host-side first token) checks the cancel before using the logits.

## 5. pf_hc_norm (task 3)
The M6.2 block-per-row kernel no longer exists anywhere in the (untracked) tree, so "revert" was not possible without rewriting it, and a block reduction would change the summation order, which violates "numerics identical". I therefore kept the wave-per-row kernel and retuned it with the same arithmetic order (per-lane sequential sum over j, xor-shuffle tree, same multiplies): variants measured interleaved in one lock batch, 16K tokens, 5 runs each (`prefill_speed_iq4xs_cache_m55_*.log`):

| variant | hc norm (profile) | prefill 16K median |
|---|---|---|
| M6.2 kernel (base, two more runs later) | 277.5 / 277.5 / 278.1 ms | 6136.6 / 6134.8 / 6161.6 ms |
| v1: gamma loaded together with the row (shipped) | 260.0 ms | 6133.3 ms |
| v2: v1 + nontemporal stores | 281.6 ms | 6205.4 ms |
| v3: v1 with 128-thread blocks | 260.6 ms | 6128.0 ms |
| shipped build (re-run after cleanup) | 260.4 ms | 6154.9 ms = 2661.9 tok/s |

Result: hc norm -17 ms (-6 %); the total is **not measurably different** (6136.6 before, 6154.9 after, base repeats 6134.8 and 6161.6: noise about +-15 ms). Greedy next token after the 16K prefill is 535 in every run, as before. Numerics: identical by construction (same operations in the same order), **not verified bit-for-bit** (the `prefill_hc_ops` test could not be run in the final state; no `--cmp-state` run). The kernel still moves 3.25 ms per call for 0.8 GB (about 250 GB/s), so it is not at the memory limit; I did not find what holds it back.

## 6. Tests
* CPU ctests (`build_m55`, `ctest -E gpu_`): 6/6 passed (server_api, sampling_cpu, ...).
* GPU, before the final controller defaults: `gpu_spec` passed (591 s), `gpu_backend` passed, `gpu_spec_sampling` passed (362 s); `gpu_prefill` SEGFAULT (cause above, M7.1's `pf_qsa_attn` signature change; confirmed with gdb: crash in `hipModuleLaunchKernel` from `prefill_qsa_attn_wmma_vs_fma`; `build_m61/maavo_gpu_tests prefill_qsa_attn` passes).
* GPU, final controller defaults and final binaries: `gpu_spec` passed (602.15 s), `gpu_backend` passed (3.95 s; includes the cancel test and the controller test), `gpu_spec_sampling` passed (364.94 s) (`bench/results/m5.5/gputests_final.log`). The other GPU suites (gemv, moe, ops, forward, persistent, window, cache) were not rerun: nothing they cover was changed except `pf_hc_norm` (covered by `gpu_prefill`, which cannot run, see above).

## 7. Files
Changed: `src/engine/spec.{h,cpp}` (controller), `src/server/engine_backend.{h,cpp}` (cancel), `src/tools/server/main.cpp` (defaults, `--no-spec`, `--no-mtp-file`), `src/tools/run/main.cpp` (`a:...` tuning syntax), `src/kernels/hip/prefill_ops.hip` (`pf_hc_norm` only), `cmake/maavo_server.cmake` (test registration), `docs/RUNBOOK_server.md`. New: `tests/test_gpu_backend.cpp`, `scripts/bench/m55_tune.sh`, `m55_summary.py`, `m55_server_smoke.sh`. No OS-specific code, no Windows file, nothing copied from Seppia. `src/engine/prefill.cpp` was not changed in the end (a temporary experiment switch was removed). Shared-tree note: M7.1 edits the same tree (`pf_qsa_attn`); my builds include their in-progress edits.

## 8. Limits
* Per-prompt differences below about 2-3 % are noise (3 runs each); the final-vs-screening choice used the same prompts.
* The controller does not beat the best fixed k at the median (tie) and loses 3 to 5 % on math_3 / math_1 to fixed k=3; it wins where k=3 is a bad choice. The first-draft acceptance dependence on the previous draft length (section 2.1) is modelled, not explained; fixing it in the engine could help more than any controller change.
* hc norm: 17 of the ~40 ms; no end-to-end prefill gain.
