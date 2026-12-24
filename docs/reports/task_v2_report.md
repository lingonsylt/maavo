# Task V2: the sampled decode round outside the verify window

Base 504d1bf, date 2026-12-23, except the section "Stack" (base a762d1b, 2026-12-24). Raw files are in `bench/results/vp26/v2/` of the main checkout, called `$D` here. The chronological record is `$D/NOTES.md`, the rules written before the runs are `$D/RULES.md`.

## Result

**Recommended: mask 12, the cut catch-up plus the fused sampled round.** The written rule picks it. Off by default, `MAAVO_ROUND_OPTS=12` turns it on.

| mode | ordinary round | mask 12, change per round | decode tok/s in the harness |
|---|---:|---|---|
| headless | 17.043 ms | **-0.414 ms** [-0.509, -0.320] | 120.51 to 123.44 |
| monitors | 19.322 ms | **-0.598 ms** [-0.670, -0.526] | 105.24 to 108.57 |

The tokens are identical in all 144 runs of this batch (f5: one process per mode, 8 prompts at 20K and 38K, about 2370 rounds per arm). A gain of 0.5 ms or more per round is clear in monitors mode. It is not in headless mode.

The simpler fallback is mask 20 (cut catch-up plus plain launches for the draft): -0.250 ms h, -0.414 ms m.

**Final binary in the real server, against the shipped binary, headless:** round -0.582 ms [-0.675, -0.488] over two process pairs, single pairs -0.589 and -0.574. The replies are the same.

The table shows harness numbers from the build before the final cleanup. The final binary has not been timed in monitors mode. See "Not run, not verified".

Terms used below:
- **round**: one MTP draft of 1 to 3 tokens, one verify window, one acceptance step. Round ms = draft call + verify call, as the host sees them.
- **h / m**: headless (`--wgs 60 --reserve 758`) / monitors (`--wgs 52 --reserve 5120`).
- **cut**: catch-up steps of the MTP layer that need no head stop once their K, V and indexer rows are stored.
- **plain draft**: the draft's MTP and sampler kernels use `hipModuleLaunchKernel` instead of the cooperative call. The window stays cooperative.
- **fused round**: the draws happen inside one MTP launch, drafts reach the host one by one through pinned memory, inputs go in through a small copy kernel, and the verification is already queued behind the window.

Switch: `EngineOptions::round_opts`, or `MAAVO_ROUND_OPTS=<mask>` in the environment. Default 0 is the ordinary path.

| mask | meaning |
|---:|---|
| 4 | cut |
| 20 | cut + plain draft |
| 12 | cut + fused round |
| 8 | fused round without the cut |
| 1036 | test only: 12 with forced overflow fallbacks (bit 1024) |

Any other value stops the engine at open with a message (patch f).

## Stack: V3, V1, V7 and V2 together, gate inside the fused round (2026-12-24)

Base a762d1b (contains V6). **The test rule is met: keep the combination.** The rule: with everything else on, mask 12 must save at least 0.3 ms per round in both modes, with intervals that exclude zero and identical texts.

Batch st2, one a b b a server replay per mode, two process pairs each, load 1.53 to 2.89 (`$D/st2`):

| mode | A: round without mask 12 | B: change per round | single pairs | decode tok/s A | decode tok/s B |
|---|---:|---|---|---|---|
| headless (1001 rounds) | 15.845 ms | **-0.874 ms** [-1.027, -0.722] | -0.886, -0.862 | 151.40, 151.70 | 160.36, 160.44 |
| monitors (837 rounds) | 18.619 ms | **-0.889 ms** [-1.068, -0.709] | -0.903, -0.875 | 130.78, 130.89 | 137.43, 137.35 |

- A = V3 (`MAAVO_CACHE_REFILL_WGS=8 MAAVO_CACHE_ADMIT_MARGIN=1`), V6 (`MAAVO_SHELL_KERNELS=1`), V7 (`config/draft_vocab_prior10.i32`, `--mtp-request-rows 2048`), V1 (`MAAVO_SPEC_GATE=1`). B = A plus `MAAVO_ROUND_OPTS=12`.
- Split: draft -0.678 h and -0.798 m. Verify -0.197 [-0.215, -0.179] h; -0.091 [-0.216, +0.035] m, not shown.
- Answers, reasoning and tool calls (random call ids aside) are identical in all four runs of a mode. In B every sampled round was fused and none was repeated.
- The intervals cover two process pairs of one conversation (one seed, 8 turns, one session). They say nothing about other prompts.
- A first batch (st1) **does not count**: its load reached 4.47 in the monitors half and 3.30 after the last headless run. It gave -0.851 h and -0.916 m. st2 repeats it unchanged; the reason was the load only.
- The total against the old binary is not measured here. This requires a separate run.

### How the gate works in the fused round

The GPU draws a draft, computes the gate from the same integer weight sums the host uses, and ends the chain there. So a gated round computes only the draft steps it needs. The host repeats the decision with V1's `DraftGate` and throws if the two differ. The decision uses only the distributions and the kept drafts before it. The verification reads the draft states of steps 0..k-1 (the reviewer's finding F2). `first` and `second` stay run-time parameters.

A sampled round that cannot be fused runs on the ordinary path with V1's host gate. The reason is logged once per engine and the rounds are counted: `EngineStats::round_ordinary`, and in the server's timings `dec_rounds_fused`, `dec_rounds_fused_repeated`, `dec_rounds_not_fused`. Reasons: penalties, top-k off or above 48 (or above the workgroup count), sequence with images, Q8_0 MTP experts, full draft head, cache audit or profiling. Not counted: plain greedy requests, rounds without a draft at the context limit, and passes shared by several sessions. They never try the fused round.

### Patches

`$D/stack/a.patch` to `f.patch`, each on top of the one before. Applied in order on a762d1b they give exactly the tested source tree (this report is not in them). The timing batch and tests t1 to t5 ran on a to e, test t6 on a to f.

| step | content | hunks changed against the authors' patches |
|---|---|---|
| a | V3, `merge/v3_fix1.patch` | none |
| b | V1 final, `merge/v1_fix1.patch`, `r1/r1_tests.patch` | none |
| c1 | V7 `1_static_lists` | none |
| c2 | V7 `2_request_rows` | kernel list line in `cmake/maavo_gpu.cmake` (main has V6's shell kernel); one context line in `tests/gpu_pool.h` |
| d | V2 `final_clean` | kernel list; `spec.cpp` keeps V1's gated draft beside the fused branch; the `decode_mtp.hip` prologue uses V7's quantized embedding rows in the sampled chain too; `sampled_round` updates `draft_epoch`, otherwise a repeated round throws after a row change; `round_ab.py` reads V1's `steps=` field |
| e | gate in the fused round, new tests, counters | new |
| f | fixes for review r2, `r2/r2_tests.patch` | the reviewer's tests are unchanged |

With step d alone, the fused round is off while the gate is on.

Code objects: 35 kernels have machine code identical to main (`$D/stack/textcmp.txt`). The four `decode_mtp*` objects differ, from V7's and my edits. New: `decode_mtp_smp`, `draft_rows`, `round_ops`.

### Tests on the stacked binary (`$D/stack/t1.log` to `t5.log`), all passed

| test | result |
|---|---|
| `spec_round_gate_plain`: gate in the fused round against V1's host gate | 252 runs, 6272 rounds, 1730 fused, 347 repeated, 0 mismatching |
| `spec_round_gate_rows`: the same, 512 request rows | 252 runs, 5784 rounds, 1554 fused, 310 repeated, 0 mismatching |
| `spec_round_gate_quant`: the same, quantized embedding rows | 168 runs, 4104 rounds, 1124 fused, 222 repeated, 0 mismatching |
| `spec_round_rows_edge`: first round after a row change, 0, 1 or 2 drafts or a gate nothing passes | 144 runs (36 without a drafting round), 43 repeated, 0 mismatching |
| `quick_spec_round_opts` | 504 runs, 13176 rounds, 3738 fused, 497 repeated, 0 mismatching |
| `gated_sessions_concurrent`, host gate and fused | all compared turns equal; fused run: 822 fused, 0 repeated, 0 ordinary. The T 0.8 shared case only checks completion |
| `specsmp_gate_replays_ungated` | 881 rounds, 0 rounds and 0 end states differ |
| `specsmp_gate_fused_replays_ungated` | 867 rounds, 0 rounds and 0 end states differ |
| `specsmp_gate_fused_distribution`, 1500 runs | 3040 of 3040 rounds fused; largest z of the distribution checks +1.08; parity z -0.11 (limit 3.5); the deliberately wrong rule gives +6.47 and is caught |
| `spec_request_rows_q8`, `image_session_reuse_exact` with mask 12 | passed, on the ordinary path |

V1's own `specsmp_gate_distribution` never reaches the fused round: case A has no top-k, case B has a penalty. That is why the fused variant exists (T 1, top-k 40, gate 0.15 / 0.05). V1's version was not run again.

### Notes for the merge

- V1 adds `steps=` to the `M95R` log lines. A script whose pattern expects the old line finds no rounds: `vp26/rounds.py` still does. `vp26/pair.py` and `$D/procpair2.py` read both forms.
- The Q8_0 and image tests cannot show anything about the fused round, because it is refused there. `decode_mtp_q8_img` was not run on purpose and I do not know of a test that reaches it.
- Not run: the full ctest, two agents at once under timing, any gate values other than the default in a timing batch, a real grid barrier timeout (its error path is tested with an injected failure, see below).

### Review r2: findings and what was done (patch f)

Review: `vp26/r2/REPORT.md`. Step e accepted, step d accepted after fixes. It found no case where the fused round changes a token, the distribution or the engine state.

| finding | what was done |
|---|---|
| F1 (medium): an error inside a fused round left the expert cache's pass open and disabled the engine until it was reopened | Fixed for the draft wait, the window wait, the host's engram and embedding reads, and the host's checks inside the draft pass. All go through `round_abandon`: wait for the kernels, clear their control blocks, close the pass without routing records, rethrow the original error. If the HIP stream itself fails, the cache is still poisoned, as before. |
| F2 (low): window statistics wrong for fused rounds | Fused windows and the page faults of their reads are now counted. `dec_win_ms` and `dec_win_wait_ms` were already filled. In a fused round the reads run during the draft, so `dec_gather_ms` lies inside the draft time and not inside `dec_win_ms`. The debug trace `MAAVO_M94_TRACE` still shows no gather time for fused windows. |
| F3 (low): the KV overrun guard skipped the new draft kernel | `kvg_push` and `kvg_poll` include it, and the limit is also set when the kernel is loaded later. A guard build of `decode_mtp_smp` compiles and contains the guard. No guard build was run. |
| F4 (low): `MAAVO_ROUND_OPTS` was not checked | Only a whole decimal number from the list 0, 4, 8, 12, 20, 1036 is accepted, also through `EngineOptions` and `debug_set_round_opts`. Hexadecimal no longer works. The bit 1024 is refused alone, and the untested masks 16, 24 and 28 are refused. |
| F5 (nit) | Empty residuals of fused rounds are counted. A leftover prestage job is dropped before a fused round. The list of counted reasons above is corrected. |

In `$D/st2`, `dec_windows` and the `dec_gather_*flt` fields of the B runs are therefore wrong (0). The times and round counts used above are not affected.

Tests on a to f, one GPU job (`$D/stack/t6.log`), all passed:

| test | result |
|---|---|
| `spec_round_error_recovers` (new, expert cache on) | 9 failures: 3 places (host read, draft wait, window wait), each at 3 points of the request. Each is thrown on the host after the kernels have ended. After `reset()` the same request gives the tokens and the full state of the first request on the fresh engine, 0 mismatching. 9 bad `MAAVO_ROUND_OPTS` values are refused at open. |
| `r2_stop_in_round_next_request` | 104 cases, 74 end inside a round, 544 fused, 110 repeated, 0 mismatching |
| `r2_sessions_alternate` | 24 compared, 453 switches, 382 fused, 77 repeated, 140 ordinary, 0 mismatching |
| `quick_spec_round_opts` | 504 runs, 13176 rounds, 3738 fused, 497 repeated, 0 mismatching |

- I did not run the new failure test against the code before the fix, so it is not shown that it fails there.
- The kernels are byte-identical to those of a to e. The host code of a fused round changed slightly (two page-fault queries per row read). No timing was repeated, as instructed.
- The reviewer's test gives one `-Wpedantic` compiler warning (`tests/test_gpu_scheduler.cpp:894`).

## Method

- Harness: `maavo-round-replay` (`bench/mtp_study/round_replay.cpp`). One engine, arms switched between runs in mirrored order, same seed per prompt, T = 1, top-k 20, top-p 0.95, draft length up to 3 from the unchanged static-cost controller.
- Prompts: 20K, 30K and 38K tokens, four tails each (`$D/prompts`). Each arm runs every prompt twice.
- Every arm must produce the same tokens. Rounds are therefore paired by index. Differences are averaged per prompt, and the interval is a 95% t interval over prompts.
- These intervals cover prompts, not process starts. BRIEF 16:49 puts the difference between two processes of the same binary at up to 0.046 ms (h) and 0.002 ms (m).
- The replay is not the server. It has no HTTP, no other requests, and a warm page cache.
- Rule: build only with a budget of 0.15 ms per round or more. Keep only if the interval excludes zero in one mode and the other mode shows no loss.

## Where the time goes

Base arm, rocprofv3 trace, 30K, µs per round from the end of one window to the start of the next (`$D/tr0.{h,m}.gaps.txt`, `$D/tr2.{h,m}.gaps.txt`):

| | base h | base m | fused h | fused m |
|---|---:|---:|---:|---:|
| MTP kernels | 1548 | 1658 | 1344 | 1333 |
| sampler kernels (fused: verification) | 207 | 186 | 34 | 33 |
| copies | 26 | 29 | – | – |
| idle | 461 | 486 | 260 | 268 |
| total | 2242 | 2360 | | |

The fused columns are one traced process per mode with the untuned sampled kernel. Both traced programs crashed at process exit after their CSV files were written.

First 8 rounds after a prefill against the rest (f4, base arm): draft 2.455 against 1.418 ms h, 2.855 against 1.662 ms m; verify 22.151 against 15.289 ms h, 26.291 against 17.095 ms m. The first rounds are slow mainly in the window, which this task does not touch.

## Measured gains

### f5: the decision batch

Four arms in one process, build rr8 (wait repaired), 20K and 38K, 8 prompts, 2370 rounds per arm h and 2372 m. One-minute load 2.32 at the start and 1.70 at the end h, 2.33 and 1.10 m. No run left out, 0 token mismatches. Round ms:

| comparison | h | m |
|---|---|---|
| cut + fused, tuned kernel (12) against ordinary | -0.414 [-0.509, -0.320] | -0.598 [-0.670, -0.526] |
| cut + fused, untuned kernel against ordinary | -0.404 [-0.518, -0.289] | -0.517 [-0.592, -0.443] |
| cut + plain draft (20) against ordinary | -0.250 [-0.373, -0.127] | -0.414 [-0.481, -0.347] |
| fused tuned (12) against plain draft (20) | -0.164 [-0.252, -0.076] | -0.184 [-0.204, -0.164] |
| fused tuned (12) against fused untuned | -0.010 [-0.072, +0.051] | -0.081 [-0.097, -0.065] |

What the rule says:
- **Tuned kernel: kept.** The interval excludes zero in m and h shows no loss. Its draft is faster in both modes (-0.116 h, -0.113 m), but the window after it is slower (+0.106 h, +0.033 m). In h that uses up nearly all of the gain. I have not found the cause.
- **Fused round: kept.** It beats mask 20 in both modes.
- **Slow start: gone.** The largest excess of any run over its rounds 1 to 29 is 28 ms, in an ordinary-path run. Before the repair it was 320 ms.
- Single rounds more than 5 ms too slow occur in every arm: 1, 3, 2 and 2 of 2370 in h, and 1, 0, 1 and 0 of 2372 in m, for ordinary, 12, 20 and untuned.

By call, mask 12 against ordinary: draft -0.435 h and -0.664 m, verify +0.020 [-0.025, +0.066] h and +0.066 [+0.027, +0.105] m. First 8 rounds after a prefill: round -0.466 [-0.863, -0.070] h, -0.781 [-1.004, -0.558] m.

All misses per round are about unchanged: 10.10 to 10.16 h, 43.99 to 44.19 m. The MTP layer's own fall from 0.39 to 0.26 h and from 2.35 to 1.59 m.

Sources: `$D/f5.{h,m}.{err,out,log}`.

### Server replay of the final binary, headless

Mask 12 on the final binary against bin_head, `replay_ab.sh`, order a b b a, 7 turns, one lock hold. One-minute load 1.86 to 2.53. All four servers ran the same 755 rounds and gave the same text, reasoning and tool calls (tool call ids aside).

| call | base ms per round | change, two process pairs | single pairs |
|---|---:|---|---|
| draft | 1.618 | -0.612 [-0.782, -0.441] | -0.625, -0.598 |
| verify | 16.024 | +0.030 [-0.046, +0.107] | +0.036, +0.024 |
| round | 17.641 | -0.582 [-0.675, -0.488] | -0.589, -0.574 |

The gain is larger than in the headless harness batch (-0.414). The slower state of the ordinary draft in production ("Other findings") is a likely reason, but I did not test that here. Sources: `$D/rps12h/`, `$D/rps12h.log`, `$D/procpair.py`.

### Earlier batches

Round ms against the ordinary path of the same process. All runs included, 0 token mismatches in every batch.

| batch | mode | base | cut (4) | cut + plain draft (20) | cut + fused, tuned (12) |
|---|---|---:|---|---|---|
| f1, 12 prompts | h | 16.611 | -0.212 [-0.276, -0.148] | -0.404 [-0.465, -0.343] | -0.418 [-0.634, -0.203] |
| f1 | m | 18.770 | -0.219 [-0.251, -0.188] | -0.406 [-0.447, -0.366] | -0.506 [-0.702, -0.311] |
| f4, 8 prompts | h | 17.144 | not run | -0.341 [-0.476, -0.205] | -0.537 [-0.681, -0.393] |
| f4 | m | 19.323 | not run | -0.434 [-0.499, -0.370] | -0.614 [-0.712, -0.517] |

f1 and f4 contain a fault of mine in the fused arms (next section), so their fused numbers are not the basis of the decision. Sources: `$D/f1.{h,m}.err`, `$D/f4.{h,m}.err`, evaluated with `$D/pair2.py` and `bench/mtp_study/round_ab.py`.

**Cut catch-up alone** passes the test rule (at least 0.12 ms less in monitors mode, identical output) at T = 1 (f1, above) and greedy: -0.176 [-0.208, -0.143] ms h, -0.234 [-0.289, -0.178] ms m (`$D/f3*`). It also lowers misses. MTP misses per round go from 0.38 to 0.25 h and from 2.24 to 1.43 m, all misses from 10.73 to 10.64 h and from 41.73 to 40.88 m (f1).

**Against the shipped binary** the harness gave one valid comparison, headless: an earlier fused build (rr4, untuned) against bin_head, two processes run one after the other, -0.461 [-0.558, -0.364] ms (`$D/t2b.h`, `$D/t2.h`). The monitors half of that batch ended at a one-minute load of 3.47, over the limit of 3, and does not count.

## A fault I made and fixed

The fused round slept for part of the wait for the window. The sleep was derived from a moving average that contained the sleep itself. One long round, such as the first after a prefill, therefore slowed about 15 rounds after it and cost about 300 ms in total. It hit one run per mode in t1, f1 and f4. I first blamed a cold cache and then module loading. Both explanations were wrong.

Now the estimate is kept per window size, a wait that overslept only halves it, and no sleep exceeds 8 ms. RULES.md says that the fused round is rejected if the slow start shows up in any f5 run.

## The hypotheses

1. **Sample inside the MTP kernel, one launch per chain: works.** Same tokens. See the results above.
2. **Cheaper catch-up: works**, through the cut. Batching the remaining 7 phases over positions was not built (estimate about 0.08 ms per round, under the 0.15 ms rule).
3. **Keep the MTP layer's experts resident: rejected by counts.** Monitors mode, 545 rounds per point, one run each: 104 / 108 / 112 / 113 slots per layer give 53.76 / 49.49 / 45.36 / 44.40 misses per round, of which the MTP layer has 1.96 / 1.82 / 1.67 / 1.66. Full residency would take 143 slots from the trunk. Extrapolated from that slope, it adds about 3.7 misses per round to save 1.66. The extrapolated point was not run (`$D/sl*.m.err`).
4. **Chain across the round: mostly works.** Idle time between windows fell from 461 to 260 µs h and from 486 to 268 µs m (traces above). Launching the next draft before the host knows the acceptance was not built. The remaining gain is about 0.1 to 0.15 ms by my estimate, and it needs a kernel that spins on the GPU.
5. **Refill copies slow the draft: confirmed.** I first reported this as mostly refuted, which was wrong. In the base traces, the first MTP launch of a round takes 485 + 282 (catch-up steps - 1) + 0.988 (se 0.003) x overlap µs in h (R² 0.996, n 699) and 505 + 318 (catch-up steps - 1) + 0.961 (se 0.008) x overlap in m (R² 0.970, n 731). Overlap is the time refill kernels run beside it. That is 154 µs h and 297 µs m per round. Finishing the refills first cut the profiled greedy MTP call from 1950 to 1201 µs m.
   - Holding refills back is not the fix: the window loses 1.4 to 1.6 µs h and 1.5 to 2.0 µs m per µs of overlap. Copies that do not use the shader cores (V3) are.

## Other findings

- **The ordinary sampled draft has two speeds.** At some point a process switches once, for good, to a draft that is 0.10 to 0.12 ms slower per drafted token. The window is unaffected. It hits only cooperative launches queued directly behind another one, so the fused round and plain draft launches avoid it. The headless server logs `base1/h1` and `h2` are in the slow state. What triggers it inside the runtime was not found (`$D/state.py`, `$D/flip.py`, `$D/prodstate.py`).
- **`--coop` must stay on for the window.** Plain launches for everything cost +0.824 [0.715, 0.934] ms h and +0.918 [0.822, 1.015] ms m per round (`$D/t0.*`).

## Tried and rejected, or not built

| item | outcome |
|---|---|
| cooperative launch of the input copy kernel | +0.021 [-0.004, +0.046] h, +0.021 [+0.009, +0.033] m: rejected (f2) |
| spinning instead of sleeping in the window wait | about -0.01 ms: not worth a busy host core (b3, headless half) |
| four streams per `eh_proj` read | slower than two: 1863 against 1818 µs per profiled call m |
| the tuned kernel forms in the ordinary `decode_mtp` (greedy) | +0.004 [-0.018, +0.026] h, -0.025 [-0.055, +0.006] m: not shown (f3). `decode_mtp` keeps the shipped forms. The macros `V2_TIGHT` and `V2_EH` turn them on at build time. |
| merged verification kernel without the fused draft | replaced by the fused round |
| dropping the input copy kernel | not built, estimate about 50 µs |

The rejected experiments are kept in `$D/patches/all_experiments_rr8.patch`.

## Correctness

- `quick_spec_round_opts` compares every arm with the ordinary path, token by token, over 7 sampling settings, draft lengths 1, 2, 3 and adaptive, and the forced overflow fallbacks. On the build before the wait fix and cleanup (`$D/gt6_round_opts.log`): 504 runs, 13176 rounds, 3738 fused, 497 fallbacks, 0 mismatching.
- On the final build: passed, with the same counts: 504 runs, 13176 rounds, 3738 fused, 497 fallbacks, 0 mismatching (`$D/final_round_opts.log`).
- The ordinary path is used for greedy requests, penalties, top-k 0 or above 48 (or above the workgroup count), sequences with images, Q8_0 MTP experts, the full head, cache audit and profiling. If a candidate list overflows (more than 256 entries), that round repeats the affected part on the ordinary path. `EngineStats::round_fallbacks` counts these.
- `sampler.hip` only had its helper functions moved to a header. Its machine code is instruction-identical to the shipped one.

## What is in the diff

- New: `src/kernels/hip/decode_mtp_smp.hip`, `round_ops.hip`, `round_params.h`, `sampler_math.h`, `small_sampler.h`; `bench/mtp_study/round_replay.cpp`, `round_prompts.py`, `round_ab.py`.
- Changed: `engine.{cpp,h}`, `sampler.{cpp,h}`, `spec.cpp` (one branch; `DraftController` untouched), `decode_mtp.hip`, `mtp_params.h`, `sampler.hip`, `tests/test_gpu_spec.cpp`, `CMakeLists.txt`, `cmake/maavo_gpu.cmake`.
- For V1: `RoundResult::q[]` already returns the probability of each draft under the distribution it was drawn from. (Stack step e removed this field: the gate is decided on the GPU.)
- Code objects that change: `decode_mtp`, `decode_mtp_img`, `decode_mtp_q8`, `decode_mtp_q8_img`, `sampler`, plus the new `decode_mtp_smp` and `round_ops`.
- Patches: `$D/patches/final_clean.patch` (this diff) and `$D/patches/cut_catchup.patch` (the cut alone, against 504d1bf).

## Not run, not verified

- **Server replay in monitors mode.** Not run, because f5 is clear there. The six server replays queued earlier were withdrawn on the instruction before they started.
- **Timing of the final binary in monitors mode.** f5 uses build rr8, which has the same wait fix but still contains the experiment switches. The harness run on the final binary (f6) was withdrawn.
- **The full ctest.** Run it on the merged build.
- **Four process pairs per mode.** The harness gains come from one process per mode and batch, the headless server result from two process pairs.
- **A valid monitors comparison against the shipped binary** (load limit, see above).
- **Cost of the change with the switch off**, on the final build. With rr4 it was not visible in headless mode.
- **The changed Q8_0 and image variants of `decode_mtp`.** They compile. They were not run.
- **`cut_catchup.patch` on its own.** It applies and its kernel and `engine.cpp` compile. Its behaviour was tested only inside the full diff.
- **A real grid barrier timeout in the fused round.** Never triggered. Its error path was tested later with an injected failure (section "Stack", patch f).
- **Whether plain launches of the draft kernels are always safe.** M7.18 left open whether the runtime then guarantees that all workgroups are resident together. Nothing hung here. This concerns mask 20, not mask 12.
- **Headless phase profiles** (`$D/eh*.h`, `$D/t7e2.h`) ran with the load above 3 at their start or end. This report uses only the monitors ones.
