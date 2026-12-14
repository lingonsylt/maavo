# Task M3.4 report: fixed costs and the N-token window kernel

Status: all of step 3 is done and tested (N = 1..4 window kernel, `eval_window`, `rollback`, bit-identical to sequential evaluation, KL gate passed). Step 1 is measured, with no cheap fix found. Step 2 is only partly done: the three design changes are in the window kernel and the total win is measured against the old kernel, but there were no per-feature on/off toggles, and the head imbalance fix and dynamic head scheduling were not done (details below). Step 4 numbers are measured. Every number below comes from a run in this session; where a number is a different kind of measurement it says so.

Conditions of all timings: Strata stopped, GPU otherwise idle, UD-IQ2_XXS with all experts in VRAM, 60 workgroups, cooperative launch. The M5.1 `maavo-ref` CPU job was running at the same time the whole time (load average 6.2 to 6.8, `maavo-ref` at about 550% CPU). The GPU kernel does not depend on it, but the host launch path and `eval_window` wall times may. `bench/results/m3.4/window_times/env.txt` has the load average after each run.

## 1. Fixed-cost diagnosis (step 1)

Measured on the old N=1 kernel (`decode_persistent.hip`) with experimental macros that are off by default (`M34_EXP`):

- **I-cache hypothesis, partly confirmed.** The kernel text is 249,160 B against a 32 KB I-cache. rocprofv3 has no I-cache counters on gfx1101, so I measured it directly:
  - `s_icache_inv` at every phase start: phase total 10,489 → 10,955 us/token (+466 us, +4.4%), decode 93.02 → 89.17 tok/s in the `--prof` run. G3 went from 21.78 to 23.33 us per phase and R from 17.42 to 18.96. So the I-cache is already partly warm in normal operation, and the cold-I-cache part of a phase is about 1.1 to 1.55 us.
  - Hot re-run of an idempotent phase (the same phase run twice in a row): G3 21.78 us first run, 11.56 us hot second run, 13.09 us for a second run after `s_icache_inv`. R 17.42 / 8.55 / 10.1 us. So about half of a phase's time is "cold": about 1.5 us I-cache, and 7.4 to 8.7 us cold data and latency ramp-up (weights come from DRAM, activations from L2, first loads of every wave).
- **Tile structure** (tile stamps via `wall_clock64`, each stamp costs about 0.4 us): steady tile 3.4 us for 27 KB (7.9 GB/s per WG, about 475 GB/s over 60 WGs), first tile 5.0 to 5.3 us, release → first tile 2.9 us (including about 0.8 us of stamps). A tile is 2 sequential iterations, then reduce, then store. The loop is latency-bound, not bandwidth-bound: each wave does one short dependent chain per tile and each WG gets only 2 to 3 tile rounds per phase (tile quantisation).
- **Cheap fixes tried, none helped.** Loop unroll ×2 / ×4 of the block loop of `gemv_wg` (`MAAVO_GEMV_UNR`): 92.3 to 92.6 / 89.9 to 90.1 tok/s against 95.1 to 95.2 (worse). Baseline runs: 95.17 / 95.23 / 95.21 and later 94.94 / 95.12 / 95.16 tok/s, ids md5 4be7cac0.
- **Remaining levers for the fixed cost** (not done): software pipelining across tiles (issue the next tile's weight loads before the current tile's reduce/store), fewer and larger phases, finer work balance.

## 2. What was changed in the structure (step 2) and what it measured

The window kernel (`src/kernels/hip/decode_window.hip`, new) is a rewrite of the persistent kernel with these changes (all in at once; no per-feature switches):

1. **Distributed A1 stream preparation ("A0" phase)**: one (token, stream) per workgroup does the pending residual update, RMSNorm scale and the two-term int8 quantisation, and publishes the result in global memory. This replaces the 60× redundant prologue in front of each `hc down` GEMV. It costs one extra barrier per half layer.
2. **Router top-8 once per token** in its own workgroup (phase T, beside the shared-expert gate/up GEMVs), published with the weights, plus the shared-expert gate value. A separate distributed phase (GQ) quantises the expert hidden vectors.
3. A rank-count top-8 (selects the same experts in the same order as the 8 sequential argmax rounds).

Barriers per pass: 577 (415 in the old kernel), independent of N.

**Measured comparison, old kernel vs window kernel at N=1**, same prompt (chat_1, 64 tokens), both with `--prof`, sum of the per-phase wall times between barriers seen by WG 0. In the old profile the "mark" rows (prologue loads/rms/quant, top-8, tables, quantize hidden, routed) are additive and are put into the group they belong to.

| group | old kernel, us/token | window kernel N=1, us/pass | difference |
|---|---:|---:|---:|
| hc half layers (prologue + down + up/mix/quant, 81 half layers) | 3113.2 | 2025.3 | −1087.9 |
| MoE (router, top-8, shared gate/up, gate/up, quantize hidden, down + combine) | 3018.4 | 2688.2 | −330.2 |
| head (hc down, hc up, output GEMV) | 879.8 | 736.8 | −143.0 |
| GDN (qkvz+conv, step, ssm_out) | 2366.2 | 2510.4 | +144.2 |
| QSA | 994.1 | 986.5 | −7.6 |
| PLE | 112.4 | 100.7 | −11.7 |
| total | 10484.1 | 9047.9 | −1436.2 |

- Distributed A0 wins clearly (−1.09 ms) in spite of the 162 extra barriers. Each hc half layer is 25.0 us now against 38.4 us before (per half layer, 81 of them).
- Top-8 once + GQ: −0.33 ms in total for the MoE group. I cannot split this between T and GQ.
- **Head: −143 us, but this is not a deliberate fix.** I did not implement dynamic head scheduling (the old kernel showed 73 to 130 us of imbalance wait on the head; I did not re-measure the imbalance of the new head per workgroup). The head is faster for a reason I did not isolate. Static round-robin tile scheduling is unchanged in the new kernel. So "fix head imbalance" is **not done**.
- **GDN is 144 us slower** (step+norm+quant 459 → 611 us, 15.3 → 20.4 us per layer). Cause not isolated; the snapshot ring indexing and the two-pass row loop are the suspects. This is a leak to look at next.
- Decode tok/s, chat_1, 64 tokens, three alternating runs each: old persistent kernel 96.07 / 95.98 / 95.77, window kernel N=1 107.72 / 107.79 / 107.97 (with the M5.1 CPU load). Earlier in the session, before the top-k path was added, the first run measured 95.2 against 110.4; that was probably lighter CPU load and I did not repeat it, so use the alternating runs.

This is a comparison against the old kernel, not a toggle test. I did not build switches to turn each feature off inside the window kernel, so "keep only what wins" is answered at group level only: all three changes sit inside the groups that got faster, and none of the groups where they apply got slower.

### Per-step tok/s table (decode tok/s, chat_1, N=1)

| step | state | tok/s |
|---|---|---:|
| start (M3.3) | old persistent kernel, this session | 95.77 to 96.07 |
| step 1 | diagnosis only, unroll experiments slower, nothing kept | 95.2 (unchanged) |
| step 2 + 3 at N=1 | window kernel (distributed A0, top-8 once, GQ) | 107.72 to 107.97 |

Steps 2 and 3 are one kernel, so there is no separate number for step 2 alone.

## 3. The window kernel (step 3)

Design (all in `src/kernels/hip/decode_window.hip`, `window_params.h`):
- One cooperative launch per pass for 1..4 consecutive positions. Three instantiations: `decode_window_n1`, `_n2`, `_n4`. A window of 3 runs the N=4 instantiation (timing equals N=4 plus its own cost, see below).
- Dense GEMVs read the weights once and compute N outputs (two-term int8 activations, virtual-token layout `xq[(2n+t)*cols]`). The MoE phases walk the **union** of the experts selected by the window (up to 32); the router top-8 is per token.
- **Recurrent state ring**: GDN state S, conv state and the PLE history are kept in 5 snapshot slots, the state after position p in slot p mod 5. Token p reads slot (p−1) mod 5 and writes slot p mod 5, so GDN steps run sequentially over the tokens of the window and every intermediate state is kept. This costs 252 MiB more VRAM (state 409 MiB in window mode). KV rollback is only `n_past`.
- QSA attends causally inside the window: K/V of all window positions are written before the attention phase. Indexer top-k selection (positions ≥ 2048, more than 512 pooled blocks) is implemented per token (new phases Q3 scores and Q4 top-k), because the KL gate scores positions 2048 to 4094. An earlier version without it was refused by the host with a clear error.
- Logits / argmax for every position (`out_token[N]`, optional `logits[N][n_vocab]`).

Engine API (`src/engine/engine.h`, `ExecMode::Window`, `--exec window`):
- `eval_window(tokens, n, start_pos, argmax, logits = nullptr)`: `start_pos` must equal `n_past()`, n = 1..4.
- `rollback(to_pos)`: valid for `window_start() <= to_pos <= n_past()` (the last window only: older ring slots are overwritten). Anything else throws. Rolling back to the window start is allowed: the snapshot of the position before it is untouched.
- `eval()` in window mode is `eval_window` with n=1.

### Exactness and rollback tests (`tests/test_gpu_window.cpp`, ctest `gpu_window`, 3 tests, passing)

- Greedy ids of the window kernel at N=1 equal `--exec ops` and `--exec persistent` (md5 4be7cac0 of the 64 ids, chat_1).
- **N=2, 3, 4 vs N sequential N=1 passes: 24/24 argmax ids equal and 24/24 rows of logits bit-identical** (all 248320 floats per row), also for mixed window sizes {3,1,4,2,2,3,4,1,4}. Worst |diff| 0 (bitwise memcmp). Same result at positions 2042..2055 (14/14, 12/12, 12/12 rows), across the position 2048 boundary where the top-k selection starts.
- **Rollback**: window of 4, roll back to keep 1, window of 3 with other tokens: 0 mismatching rows against a fresh sequential run (argmax and bitwise logits). Roll back 4 → 0, then windows of 2 and 3: 0 mismatching rows. Same across position 2048 (roll back to 2048, then 3 new tokens: 0 of 3 mismatching). Errors are loud: a rollback before the window start or after `n_past`, a wrong start position and a window of 5 all throw (tested).
- The whole ctest set passes (10 of 10: gpu_gemv, gpu_moe, gpu_ops, gpu_forward, gpu_persistent, gpu_window, plus the CPU ones).
- **KL gate** (`--kl-base bench/results/m2.2/oracle_iq2xxs_10chunks.kld --exec window --coop`, N=1 path, 20470 positions, 757 s; `bench/results/m3.4/kl_window_n1.log|json`, `kld_window_n1.tsv`): **mean KLD 0.002271 (gate ≤ 0.021615), top-1 98.8617% (gate ≥ 96.590%)**, median 0.000031, p99 0.044444, p99.9 0.153379, max 0.511044, mean NLL 0.88250 against base 0.88265. These are the same numbers as the M3.2 persistent kernel at 6 digits. Since the N=2..4 outputs are bit-identical to N=1, the N-window path has the same KL (a separate KL run over windows was not done).
- Not tested: windows evaluated at positions beyond 2056 with N > 1 (the long-context test stops at 2055); `max_ctx` beyond 4096.

## 4. Per-pass times (step 4)

Raw measurement: `scripts/bench/m3_4_window.sh`. Each run generates 96 tokens greedily with the window engine at N=1, then resets and replays that sequence teacher-forced in windows of N (positions 39.. onward, short context, no top-k), checking every window argmax against the sequential id (0 mismatches in all 12 × 4 runs: 380 / 376 / 372 / 368 ids per prompt and N). Times are host wall around `eval_window` (includes the host embedding / engram gather and 2 small copies), first 3 passes excluded. 4 runs × 3 prompts (chat_1, code_1, math_1) for each N; files in `bench/results/m3.4/window_times/`.

| N | median per pass over the 12 runs (ms) | range of the 12 run-medians (ms) | min single pass (ms) | tokens/pass if all accepted |
|---|---:|---|---:|---:|
| 1 | 9.472 | 9.301 to 9.581 | 9.117 | 105.6 tok/s |
| 2 | 13.285 | 13.159 to 13.368 | 12.632 | 150.5 tok/s |
| 3 (runs the N=4 instantiation) | 18.396 | 18.201 to 18.628 | 17.521 | 163.1 tok/s |
| 4 | 21.054 | 20.827 to 21.203 | 20.036 | 190.0 tok/s |

Equivalent tok/s = accepted tokens per pass ÷ time per pass, to be combined with the acceptance rates:

| accepted per pass → | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| N=1 | 105.6 | | | |
| N=2 | 75.3 | 150.5 | | |
| N=3 | 54.4 | 108.7 | 163.1 | |
| N=4 | 47.5 | 95.0 | 142.5 | 190.0 |

Break-even against N=1 (9.472 ms/token), in accepted tokens per pass: N=2 1.40, N=3 1.94, N=4 2.22. These ignore the drafting cost, the rollback copy cost and the host work around a pass (the host time is in the numbers already, but not the draft model).

Per-phase profile, chat_1, us per pass (`bench/results/m3.4/prof/window_N*.txt`; phase time = wall time between consecutive barriers seen by WG 0; the profile run itself adds a little, totals 9393 / 13168 / 18269 / 20890 us):

| phase | N=1 | N=2 | N=3 | N=4 |
|---|---:|---:|---:|---:|
| hc prep streams (A0, 80 half layers) | 695 | 699 | 790 | 807 |
| hc down (80) | 735 | 846 | 1028 | 1035 |
| hc up+mix+quant (80) | 677 | 925 | 1326 | 1558 |
| GDN qkvz+conv+beta (30) | 1257 | 1863 | 2661 | 2920 |
| GDN step+norm+quant (30) | 624 | 953 | 1268 | 1585 |
| GDN ssm_out (30) | 666 | 829 | 1141 | 1249 |
| QSA q/k/v/idx + prep + attention + o (10) | 1094 | 1296 | 1526 | 1855 |
| MoE router (40) | 424 | 515 | 636 | 728 |
| MoE top-8 + shared gate/up (40) | 346 | 408 | 502 | 514 |
| MoE gate/up + swiglu (40) | 1026 | 2012 | 3244 | 3935 |
| MoE quantize hidden (40) | 130 | 152 | 209 | 263 |
| MoE down + shared down + combine (40) | 840 | 1488 | 2461 | 2902 |
| head GEMV | 747 | 1013 | 1258 | 1279 |
| PLE (3 phases) | 102 | 137 | 177 | 212 |
| head hc (3 phases) | 30 | 32 | 43 | 48 |

(Rows are sums of the phases of that group; per-phase detail is in the files. The QSA row includes a growing context in the 96-token generation, so its N=1 value is higher than in the 64-token profile.)

Reading:
- The dense GEMV phases are **not flat in N**: qkvz is 41.9 us/layer at N=1 and 62 us at N=2, the head 747 → 1013 us. M3.1 measured these shapes about flat standalone (head 710 → 722 us at N=2). In the persistent kernel the dense tiles are latency-bound (section 1) and each tile re-reads the activation vector from L1, so more tokens cost more per tile. Rows per wave of 2 for N ≥ 2 (macros `WRPW2_*`, `WRPW4_*`) was better than 1; 4 was better for the head at N=2 only and worse elsewhere (variants not kept).
- MoE gate/up and down roughly follow the **union of experts**: 1.0 → 2.0 → 3.2 → 3.9 ms for gate/up, 0.84 → 1.5 → 2.5 → 2.9 ms for down. This matches the M3.1 conclusion that expert-union growth eats most of the reuse at N ≥ 3. I did not instrument the mean union size U per layer, so that is inferred from time, not counted.
- N=3 is 18.4 ms, only 2.7 ms below N=4, because it runs the N=4 instantiation: a dedicated N=3 instantiation would help only slightly but could be tried.
- The N=2 and N=4 kernels have register spills (final build, `.vgpr_spill_count` / private segment): n1 37 VGPRs / 152 B, n2 82 / 332 B, n4 220 / 820 B, all at the 256 VGPR cap, 20,328 B LDS. Inside the dense GEMV hot loops of N=2 and N=4 there are scratch loads and stores (checked in the disassembly of the first version: up to 10 scratch operations per loop at N=2, up to 95 at N=4; the final build was not re-inspected). I tried a non-unrolled loop for N ≥ 2 (`MAAVO_GEMV_N2_UNR1`): no change in the time. Whether the spills cost time is not established.

## 5. Next leaks (in order of what I think they are worth, none verified except where stated)

1. Dense GEMV at N ≥ 2 (not flat in N, see the table; I did not total the excess): software pipelining across tiles / keeping x in registers across the tiles of a WG; a standalone variant per N with fewer registers (split the monolith so the GEMV loop is not spilled).
2. MoE gate/up and down at N ≥ 2 are bounded by expert bytes; only fewer distinct experts (e.g. draft tokens biased towards shared experts) or cheaper expert formats help. N=4 spends 6.8 ms of 21 ms there.
3. GDN step +144 us at N=1 against the old kernel and 1585 us at N=4: look at the ring-slot indexing and the two-pass row loop of `gdn_head`.
4. 577 barriers per pass at about 0.7 us each plus the first-tile ramp per phase (step 1): merge A0 with the preceding phase where possible, or run A0 on fewer WGs without waiting for all 60.
5. Head imbalance (not done) and dynamic head scheduling (not done).
6. A dedicated N=3 instantiation.

## 6. Plan-change proposals

- The persistent N=1 decode is 107.7 to 108.0 tok/s now (32% of the 287.77 tok/s roofline was 33% at 95.3; this is 37.5%).
- Speculative break-even is 1.40 / 1.94 / 2.22 accepted tokens per pass for N = 2 / 3 / 4 with today's kernel. N=2 is the only size that breaks even with acceptance below 2 (e.g. 1 draft token accepted 40% of the time).
- Rollback and the state ring work and are cheap (no copies); the cost is only 252 MiB of VRAM.
- The window is limited to N ≤ 4 and to positions of the last window for rollback. Rolling back further (a second rollback below the last window start) throws.

## 7. Files

New: `src/kernels/hip/decode_window.hip`, `src/kernels/hip/window_params.h`, `tests/test_gpu_window.cpp`, `scripts/bench/m3_4_window.sh`, `scripts/bench/m3_4_variant.sh`, `bench/results/m3.4/` (KL log/json/tsv, timing runs, profiles).
Modified: `cmake/maavo_gpu.cmake` (kernel list), `CMakeLists.txt` (test), `src/engine/engine.{h,cpp}` (`ExecMode::Window`, `eval_window`, `rollback`, `window_start`, state ring), `src/tools/run/main.cpp` (`--exec window`, `--bench-window N`, window profile names), `src/gpu/module.cpp` (env `MAAVO_CODE_<name>` loads a code object from a file, developer aid for variants, logged when used), `src/kernels/hip/gemv_common.h` (macros `MAAVO_GEMV_UNR`, `MAAVO_GEMV_N2_UNR1`, block loop body moved into a lambda; default behaviour unchanged, ids and tests identical), `src/kernels/hip/decode_persistent.hip` (diagnostic macros `M34_EXP`, off by default).
No change to `src/platform/windows` or to `docs/archive/MASTER_PLAN.md`. `git status` shows `src/platform/windows/windows_platform.cpp` as modified, but that change was already there before this task.
