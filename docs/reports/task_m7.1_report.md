# Task M7.1 report: long context, KV memory, decode at depth, prefix caching

Machine: RX 7800 XT (gfx1101), UD-IQ4_XS, expert-cache mode, MTP file `mtp-Qwen4-35B-A3B-Q4_K.gguf`, spec decode = adaptive kmax 3.
All numbers are from the logs in `bench/results/m7.1/` (named per row). Nothing here is rounded beyond what the tools print.
The GPU was shared with M5.5 jobs through `scripts/gpu_run.sh` (jobs ran one at a time, never concurrently).
Prompt for depth runs: chat template, thinking off, L tokens of `bench/long/long_corpus.txt` (about 1.05 MB, about 382K tokens, built from parity text, docs/spec and docs/reports) plus "Summarise the text above in detail". Decode 256 tokens, median of 2 runs, per-128-token windows are in the logs.

## Summary

| Item | Result |
|---|---|
| Max context that works today | 131344 tokens (the `--ctx` I used). 4K to 128K prefill and decode all ran. |
| Decode at 32K, spec adaptive | baseline 95.13 tok/s, now 106.01 (same 142 slots); 113.27 with a 33K context (179 slots). **Target 120 not met.** |
| Decode at 128K, spec adaptive | baseline 72.08, now 96.57 (F16 KV), 101.97 (int8 KV) |
| int8 KV | implemented (window mode), gives +21 expert slots at 128K; **parity KL is not clean, see section 2** |
| Prefix cache | implemented, wired to the server; outputs identical with and without reuse; TTFT 1.4x to 4.7x lower |
| Needle 32K/64K/128K | 9 of 9 found (F16), 9 of 9 found (int8); see section 5 for the first-run misses |
| GPU ctest | 18 of 18 pass (`ctest_full.log`), after fixing `tests/test_gpu_prefill.cpp` for the new kernel arguments |

## 1. Baseline measurement (before any change)

`depth_base_f16b.log`, F16 KV, ctx 131344, 142 expert slots per layer, N=256. (`depth_base_f16.log` was contaminated by my own parallel builds and is not used.)

| Depth | Prefill tok/s | Plain tok/s | Spec adaptive tok/s | KV+indexer in use (F16, 11 layers) | VRAM used after prefill |
|---|---|---|---|---|---|
| 4K | 1842.6 | 84.89 | 108.53 | 102 MiB | 15905 MiB |
| 16K | 1771.9 | 79.53 | 103.28 | 407 MiB | 16053 MiB |
| 32K | 1424.3 | 74.79 | 95.13 | 814 MiB | 16053 MiB |
| 64K | 1549.8 | 67.70 | 85.48 | 1628 MiB | 16053 MiB |
| 128K | 1466.9 | 56.89 | 72.08 | 3256 MiB | 16053 MiB |

- The state buffer is allocated for the whole max_ctx: 3579 MiB (F16, with the MTP block) at ctx 131344 against 366 MiB at ctx 2176. That is about 25.5 MiB per 1K positions. Per QSA layer and position the layout is K 1024 B + V 1024 B + raw indexer key 256 B, plus 256 B pooled key per 4 positions.
- What the expert cache keeps: 142 slots per layer (x 41 layers incl. the MTP block, 9230 MiB seeded) at ctx 131344, against 189 to 201 slots at short context. That is 55.5% of the experts resident at 128K context versus 74 to 78% at short context. Trunk hit rate during decode with 142 slots was 97.8 to 99.3% (`depth_kern1.log`), lower at larger depth.
- Why it stops: nothing in the engine limits 128K; the window kernel supports top-512 blocks at any depth (the "2048" comment in `decode_window.hip` is stale). The limit is the configured max_ctx: state VRAM grows with it and takes expert slots. Beyond 131344 I did not run anything. At 25.5 MiB per 1K positions an F16 state for 256K would be about 6.4 GiB (extrapolated from the two measured sizes, not measured directly).
- Prefill here (1.4 to 1.8K tok/s) is below M6.2's numbers. I did not isolate the cause (142 slots, host load and the expert staging are candidates). With a 33K context (179 slots) prefill of 32K ran at 2357.8 tok/s, so slot count matters for prefill too.

## 2. KV and indexer memory: int8 KV

Scheme (implemented): per (position, KV group) row of 256 values one F16 scale `f16(amax/127)`, `q = round(x/scale)` clamped to +-127, for K and V. The indexer raw keys and pooled keys stay F16. Writers: window kernel `qsa_prep_task`, prefill `pf_qsa_prep`; readers: window kernel `qsa_attn_head`, prefill `pf_qsa_attn` and `pf_qsa_attn_w`; MTP block shares the layout. Option `EngineOptions::kv_int8` / `maavo-long --kv-int8 1`; only the window exec mode supports it (throws otherwise).

Memory and what it buys (ctx 131344, same machine state):

| Config | State VRAM | Expert slots per layer | Source |
|---|---|---|---|
| F16, MTP on | 3579 MiB | 142 | depth_kern1.log |
| int8, MTP on | 2010 MiB* | 163 | depth_i8.log |
| F16, no MTP | 3283 MiB | 156 | needle2_f16.log |
| int8, no MTP | 2010 MiB | 176 | needle2_i8.log |

*the 2010 MiB is the figure printed by the no-MTP needle run; the MTP-on run printed 163 slots (+21 vs F16).
Effect on speed at 128K (new kernels): F16 142 slots plain 75.48 / spec 96.57 tok/s, int8 163 slots plain 77.65 / spec 101.97 tok/s. At 32K: F16 81.27 / 106.01, int8 83.48 / 105.54 (within run-to-run spread). Trunk hit rate in the 128K spec run: 99.195% for int8 (163 slots) against 97.896% for F16 (142 slots) (`depth_i8.log`, `depth_kern1.log`); at 32K spec 99.104% versus 98.149%.
Hit-rate cost of reserving 128K of F16 KV: 142 slots instead of 179 at a 33K context (spec 32K 113.27 tok/s with 179 slots versus 106.01 with 142).
Not done: making the raw indexer keys a ring buffer (about 369 MB at 128K, about 7 slots).

Parity F16 vs int8, last 128 positions after an L-token prompt, teacher-forced logits (`parity_*.log`, `maavo-long --mode cmp`):

| L | mean KL | median KL | top-1 agreement | max abs logit diff | logit rel L2 | greedy continuation |
|---|---|---|---|---|---|---|
| 256 | 0.237 | 0.0243 | 111/128 | 12.23 | 0.191 | first difference at token 25 |
| 1024 | 0.146 | 0.0262 | 108/128 | 8.67 | 0.180 | token 32 |
| 2048 | 0.0865 | 0.0334 | 106/128 | 9.88 | 0.162 | token 3 |
| 4096 | 0.255 | 0.0424 | 105/128 | 8.27 | 0.213 | token 0 |
| 32768 | 0.238 | 0.139 | 107/128 | 14.49 | 0.302 | token 5 |

This is **not** a clean pass and I could not reach one. What I established:

- It is not a plumbing bug. A debug path (since removed) stored int8-round-tripped values in the normal F16 cache at L=256 (`fakeq_256*.log`): K and V int8 gives mean KL 0.1325; K only 0.1252; V only 0.1925; 11-bit rows 0.0700; int8 with a scale per 32 values 0.2337; int8 with positions < 4 exact 0.2222. The int8 storage path (KL 0.237 at L=256) is in the same range as the fake-quant path.
- The metric has a noise floor of the same size. The same debug path with 15-bit rows (error far below F16 resolution) gives mean KL 0.2245, median 0.0103, p99 6.13, max 10.3, top-1 117/128 (`fakeq_256c.log`). So a perturbation of about 3e-5 relative already gives the mean KL of int8. A finer scale (block 32) did not reduce it. My reading (not verified): near-tied top-8 MoE routing decisions flip and give a heavy tail on a few positions. The medians are the more stable figure: 0.010 (15-bit) versus 0.024 to 0.139 (int8).
- The earlier prefix experiments show the same sensitivity without int8: the decode-kernel state versus the prefill-path state differ by 1.26 to 3.3 in max abs logit while keeping the same top-1.
- Per-row round-trip error is small: relative L2 of K 7.0e-3 to 7.8e-3 (scale per 256), V 7.8e-3 to 1.07e-2, amax/rms median about 3 (`kvstat_4096.log`; scale per 32 would give 5.3e-3 to 6.1e-3).
- Task-level check: needle-in-a-haystack passes with int8 KV at the same rate as F16 (section 5).

Conclusion: int8 KV works and frees 21 slots, but its KL against F16 cannot be separated from the noise floor of this setup by mean KL, and its median KL and greedy divergence are worse than F16-vs-F16 noise. I did not make it the default; `kv_int8` stays off unless asked. The open question is whether needle-level equivalence is enough. A better parity test would compare both against a higher-precision reference over a real long-context chunk set (not done).

## 3. Decode at depth

Profile (`--mode prof`, plain decode, 128 tokens, `--no-mtp`), phase time per token:

| Depth | top-k blocks before | top-k after | indexer scores before | after | attention (unchanged) | wall ms/token before | after |
|---|---|---|---|---|---|---|---|
| 4K | 255.1 us | 96.2 us | 44.8 us | 42.4 us | 1855.9 / 1863.7 us | 12.914 | 12.718 |
| 32K | 1306.1 us | 271.8 us | 198.0 us | 98.9 us | 1854.2 / 1859.6 us | 14.256 | 13.134 |
| 128K | 4967.1 us | 905.2 us | 726.0 us | 283.8 us | 1854.7 / 1862.9 us | 18.308 | 13.831 |

(`prof_f16.log` before, `prof_kern1.log` after; both runs had 156 expert slots per layer, so the wall times are comparable apart from the cache hit rate varying a little between runs.) Top-k and the indexer scores were the limiter at depth; the attention over the selected blocks is flat in depth (top-512 blocks plus tail).

Change (`src/kernels/hip/window_common.h`, used by `decode_window.hip` and `decode_mtp.hip`):
- `qsa_topk_wg`: radix select (11 + 11 + 10 bits, LDS histogram) instead of a 32-pass bit search, and a ballot-based gather with one barrier per 256 blocks instead of two Hillis-Steele scans.
- `qsa_score_loop`: the query is loaded once, each wave strides over the pooled blocks with no barriers, four blocks in flight.
Exactness: F16 logits of the last 128 positions after a 32768-token prompt are identical between the old and new binary (mean KL 0, max diff 0.0) and the 64 greedy tokens are identical (`kernelcmp_32768.log`). Selection rule unchanged (ties to the lower index).
The in-tree GPU tests (`gpu_window`, `gpu_spec`, ...) pass (`ctest_full.log`).

Decode tok/s after the change (`depth_kern1.log`, F16, 142 slots, ctx 131344):

| Depth | Plain | Spec adaptive | Change in spec vs baseline |
|---|---|---|---|
| 4K | 85.01 | 109.49 | +0.96 |
| 32K | 81.27 | 106.01 | +10.88 |
| 64K | 78.83 | 102.60 | +17.12 |
| 128K | 75.48 | 96.57 | +24.49 |

**The 120 tok/s at 32K target is not reached.** With a 33K context (179 slots, F16, `depth_ctx33k.log`) spec at 32K is 113.27 tok/s (plain 83.35). Short-context spec decode in this setup is 108 to 110 tok/s at 4K, so the depth overhead is now small (about 0.4 ms/token at 32K); the rest of the gap is the draft acceptance and the expert cache, not the attention phases. The draft controller is M5.5's area and I did not touch it.

## 4. Prefix caching

Design:
- `EngineOptions::prefix_cache_mib` (0 = off) and `prefix_interval` (2048). A checkpoint is a host snapshot (pageable memory) of the recurrent state after position pos-1: 30 GDN layers x (S 2,097,152 B + conv 98,304 B), the PLE history 294,912 B and the MTP hidden state 32,768 B = **63.1 MiB**, keyed by an FNV-1a hash of tokens[0, pos).
- Taken at chunk ends where pos is a multiple of the interval (batched prefill chunk hook) and at the end of every `prefill()`; `Engine::prefix_checkpoint()` takes one on request (the server calls it after each completed generation) and declines when the MTP cache lags n_past.
- `Engine::prefix_restore(tokens, n)`: caps the kept length at n-1; continues the live state when the whole timeline is a prefix and the MTP cache is in step, otherwise loads the newest checkpoint with pos <= min(longest common prefix, n-1) and a matching hash, else resets. KV and indexer are append-only, so truncation is free. Checkpoints beyond the restored position are dropped. Eviction: the checkpoint closest to its lower neighbour, never the highest position. Blob buffers are pooled.
- Server: `--prefix-cache-mib N` (default 1536) and `--prefix-interval N`; `EngineBackend` calls `prefix_restore` in place of `plan_prefix` when the engine has a prefix cache, and `prefix_checkpoint()` after a successful generation. Speculative decode and prefix reuse can now be used together.

Snapshot cost: 63.1 MiB each. In `prefix_large2.log` 95 snapshots took 21286.4 ms in total (224 ms each, buffer allocation 0.4 ms, with the blob pool); the earlier run without the pool took 42.8 s (450 ms each, `prefix_large.log`). In the small replays 29 snapshots took 625 ms (about 21 ms each).

Test 1, engine replay (`maavo-long --mode prefix`, greedy, 48 generated tokens, FULL = reset every turn, REUSE = restore). Large replay with tool results of 60000 characters (`prefix_large2.log`):

| Turn | Prompt tokens | Kept | TTFT full | TTFT reuse | Speed-up | Logits | Generated |
|---|---|---|---|---|---|---|---|
| 2 | 16310 | 1511 (checkpoint) | 10654.2 ms | 7705.4 ms | 1.38x | max abs diff 0, KL 0 | identical |
| 3 | 33679 | 16310 | 33120.7 ms | 9408.0 ms | 3.52x | 0, KL 0 | identical |
| 4 | 52566 | 33679 | 36192.5 ms | 10921.0 ms | 3.31x | 0, KL 0 | identical |
| 5 | 76215 | 52566 | 42450.3 ms | 14394.1 ms | 2.95x | 0, KL 0 | identical |

Turn 1 (1511 tokens, nothing to reuse) shows 1731.4 ms full versus 780.6 ms "reuse": that is a first-run warm-up effect of the FULL pass, not a reuse gain. The full-prefill times vary between runs (turn 2 was 16202.3 ms in `prefix_large.log` and 10654.2 ms here); the earlier run (`prefix_large.log`, prompts 1511/16310/33679/52566/76215, with the pool not yet in) gave 16202.3 vs 7721.6 (2.10x), 22271.7 vs 9515.7 (2.34x), 38883.6 vs 11020.8 (3.53x), 67411.5 vs 14383.4 (4.69x). Treat the speed-up as 1.4x to 4.7x, depending on the prefill speed of that run; the reuse TTFT is consistent between the two runs.
Smaller replays: `prefix_small_extend.log` (5 turns, 1.5K to 12.9K tokens, every turn from a checkpoint): TTFT 1979.0 vs 1215.1, 2846.0 vs 1235.2, 3851.7 vs 1205.9, 5253.1 vs 1318.4 ms; all logits diff exactly 0, 5 of 5 turns identical over 48 tokens. `prefix_small.log` (a scripted template where turns 3 to 5 continue the live state): all 5 turns identical over 10 generated tokens, but the first-token logits differ by max abs 1.26, 2.0 and 3.3 with the same top-1: the live state came from the decode kernel, the checkpoint state from the prefill path, and they round differently (the same size of difference as between any two correct paths here, see section 2).

Test 2, server end to end (`scripts/bench/m71_server.sh`; OpenAI API, tool_calls and tool messages, greedy, 48 max tokens, spec decode on, MTP on; `server_replay_*.json`, `server_*.log`). Prefill time as the server reports it:

| Turn | Prompt tokens | Reused | Prefill no reuse | Prefill with `--prefix-reuse` |
|---|---|---|---|---|
| 1 | 1698 | 0 | 811.4 ms | 834.5 ms |
| 2 | 4551 | 1698 | 1981.0 ms | 1366.9 ms |
| 3 | 7426 | 4551 | 2864.7 ms | 1703.7 ms |
| 4 | 10185 | 7454 | 3871.3 ms | 1413.5 ms |
| 5 | 13418 | 10213 | 5229.5 ms | 1518.2 ms |

All 5 turns return identical content, reasoning and tool-call arguments with and without reuse (only the random tool-call ids differ). Turns 3 and 4 end in a `tool_calls` finish in both runs. These server runs shared the GPU with a running M5.5 job, so the decode times in those logs are not comparable.

Limitation: when the MTP cache lags n_past (after speculative decode), the end-of-turn checkpoint is declined; the end-of-prompt checkpoint of the previous turn is used instead, so the part of the new turn between the previous prompt and the previous answer is prefilled again.

## 5. Needle in a haystack

Prompt: chat template, corpus text, one sentence "Release note: the build tag of this release is <word>-<number>." at a relative depth, question "what is the build tag". Greedy.

| L | Depth | F16 (`needle2_f16.log`, 24-token budget) | int8 (`needle2_i8.log`, 24-token budget) |
|---|---|---|---|
| 32768 | 0.1 / 0.5 / 0.9 | found / found / found | found / found / found |
| 65536 | 0.1 / 0.5 / 0.9 | found / found / found | found / found / found |
| 131072 | 0.1 / 0.5 / 0.9 | missed / found / missed | found / found / missed |

The misses printed "The user is asking about ... Let me search through the documents for ...": the model starts reasoning and my answer budget of 24 tokens cut it off before the tag. I raised the budget to `--n` (256) and re-ran the 128K misses (`needle3_f16.log`, `needle3_i8.log`, new random tags because the tag index depends on the position list): F16 depth 0.1 found, depth 0.9 found; int8 depth 0.1 found (the answer is long, it contains the tag), depth 0.9 found. So all 9 positions found for F16 and int8 when the answer budget allows. The first needle wording ("secret passphrase, do not share") produced 3 refusals as "prompt injection" in the first F16 run (`needle_f16.log`: 6 of 9); that wording was dropped.

## 6. Caveats

- The shared source tree was edited by M5.5 at the same time; M5.5 areas (draft controller, prefill hc-norm kernel) were not touched. Binary copies (`build_m71_base/_f16/_i8/_k/_p/_q/_fq/_fin/_n2`) were used so queued jobs ran fixed binaries; `build_m71` is the working build.
- The first baseline (`depth_base_f16.log`) was contaminated by my builds and a 128K run with N=512 hit max_ctx; they are not used. A raw-corpus-continuation protocol (`depth_rawcontinuation_partial.log`) gave unnaturally low spec acceptance and is not used.
- Spec acceptance (committed per round 1.7 to 2.3) differs between runs of the same depth and drives part of the spec tok/s differences between logs; the plain tok/s are the cleaner comparison.
- The depth comparisons of F16 and int8 differ in slot count (that is the point), but also in the time the cache policy had to warm up; two runs per depth only.
- int8 parity is not resolved (section 2). Prefill speed is below M6.2's (section 1). The 120 tok/s target at 32K is not reached (section 3). The idxraw ring buffer is not done. int8 KV is only supported in window exec mode. Nothing was committed and `MASTER_PLAN.md` was not edited.

## 7. Files touched and how to run

Code: `src/engine/engine.h`, `engine.cpp` (prefix cache, int8 KV, `EngineOptions`), `prefill.h`, `prefill.cpp` (chunk hook, int8 arguments), `persistent_params.h`, `src/kernels/hip/window_common.h` (top-k, score loop, int8 prep and attention), `decode_window.hip`, `decode_mtp.hip` (Q3), `prefill_ops.hip` (int8 prep and attention), `src/tools/server/main.cpp` and `src/server/engine_backend.cpp` (prefix reuse wiring), `src/tools/long/main.cpp` and `CMakeLists.txt` (new tool `maavo-long`), `tests/test_gpu_prefill.cpp` (extra kernel arguments).
Data and scripts: `bench/long/long_corpus.txt`, `bench/long/server_replay.py`, `scripts/bench/m71_*.sh`, `bench/results/m7.1/*`.
Run (through the GPU lock): `scripts/bench/m71_depth.sh <build> <tag>` (depth), `scripts/bench/m71_run.sh <build> <tag> --mode needle|prefix|prof|dump ...`, `scripts/bench/m71_parity.sh <build> <L>`, `scripts/bench/m71_kernel_cmp.sh`, `scripts/bench/m71_server.sh`, `scripts/bench/m71_final.sh`, `scripts/bench/m71_needle2.sh`.
