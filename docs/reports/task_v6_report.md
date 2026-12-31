# V6: remove the monolith tax of the N = 2..4 window kernels

2026-12-23. Base 854ce9c. Raw data: `bench/results/vp26/v6` (V below). Verify = one N-token window pass; round = draft + verify.

## Result
Compiling every phase of the window kernel as its own function (the "shell", `MAAVO_SHELL_KERNELS=1`, default off) makes a decode round faster in both modes. The logits are bit-identical.

| Replay A/B, 8-turn agent session (prompt grows to 31K tokens at seed 9500) | default ms/round | shell - default, ms/round | 95% t interval over process pairs | pairs | ms per token |
|---|---|---|---|---|---|
| headless (60 WGs), seeds 9400 + 9500 | 17.067 | **-1.853** (-10.9%) | [-2.019, -1.687] | 4 | -0.908 |
| headless, seed 9500 only (load <= 3 throughout) | 17.357 | -1.941 | [-2.134, -1.748] | 2 | -0.934 |
| monitors settings (52 WGs), seeds 9400 + 9500 (load <= 2.86) | 21.628 | **-1.918** (-8.9%) | [-1.937, -1.899] | 4 | -0.880 |

Verify pass alone (`ab.py`, 32K, int8 KV, ctx 131344), ms, paired rounds, 95% t interval:

| | N=2 | N=3 | N=4 | rounds | load max |
|---|---|---|---|---|---|
| headless, 185 slots | -1.292 [-1.334, -1.250] | -3.181 [-3.223, -3.139] | -2.371 [-2.436, -2.306] | 6 | 2.94 |
| monitors settings, 119 slots: NOT COUNTED | -1.270 | -2.996 | -2.243 | 3 | 3.12 |
| same, repeated: NOT COUNTED | -1.336 | -2.991 | -2.294 | 6 | 4.5 |

- Both monitors `ab.py` batches broke the load limit of 3, so there is no valid verify-pass batch for that mode. A third attempt was withdrawn on the order. The monitors evidence is the replay.
- The first headless replay batch (9400) had one load reading of 3.01 at a server start, before the session. The table shows the result with and without it.
- In the replay by window size, verify, N=2/3/4: headless -1.262 / -3.187 / -2.469, monitors -1.301 / -2.995 / -2.296. No N=1 round occurred.
- Each mode has two seeds with two process pairs each, so the intervals cover run-to-run noise, not the spread over many different sessions.
- The rounds (P, k, m, nc) are identical in both arms of every pair.
- The draft step is about 0.02 ms slower per round in every pair (+0.011 to +0.032). The draft kernel is unchanged and the cause is unknown. It is included in the round figures.

**Recommendation:** merge behind the switch (`v6_final.patch` + `v6_fix1.patch`), then decide the default on the measurement of the merged build.

## What it is
- `decode_window_phase.inc` holds the phase bodies, moved out of `decode_window.hip` and included by both builds. The default build is the old monolith.
- With `VP26_SHELL` the 27 phase kinds form 17 classes (`phase_class`, `window_common.h`). Each is a `static noinline not_tail_called` function with its own register allocation. The kernel loop keeps `gsync`, the epoch handshake and the profile marks.
- Without `not_tail_called`, LLVM marks the calls as tail calls and each call saves up to 112 callee-saved VGPRs to scratch (read in the ISA; not timed alone). This may be why M7.17's noinline attempt lost; that was not tested.
- Host: `setup_window` picks `decode_window_spec_shell` when the switch is set and logs it.

| fin1 against the default object, N=2 / 3 / 4 | default | shell |
|---|---|---|
| VGPR spills | 287 / 94 / 100 | 0 / 15 / 0 |
| scratch, bytes | 848 / 372 / 396 | 12 / 140 / 8 |

## Where the gain comes from
**This census was measured on three earlier builds, not on the delivered object** (V/census/table_h32.txt, one run per arm, 32K headless). `sh3` also has pruned tensor types and scalar metadata loads. `g_smq` keeps all types but has two extra changes.

| us per pass | N=2 | N=3 | N=4 |
|---|---|---|---|
| sh3: sum of the phases / host time | -1813 / -1816 | -3586 / -3586 | -2546 / -2543 |
| g_smq: sum of the phases / host time | -1344 / -1344 | -3327 / -3327 | -2708 / -2702 |

- The phase sums explain the whole pass in those builds. Both arms run the same count of every phase, with the same misses and zero-copy bytes. Barrier latency is 279-291 us (default) and 270-272 us (sh3).
- The gain is spread over nearly all phases. At N=3 the largest are MoE down -637, hc down -633, ssm_out -374, qkvz -340 and hc up -331 us.
- A few phases are slower: PLE inject by 16-19 us, and the router at N=4 by about 0.1 ms (sh3).
- It is larger than the phase_bench tax (1.522 / 2.855 / 1.521 ms). About 0.2 ms is phases the bench did not cover. The rest is larger gains in the covered phases, mostly short ones run many times per pass. Instruction fetch and spill reloads at phase entry would fit, but no counter was read: **not proven**.

## Correctness (all with the delivered code, `.text` f14f8ef20921f097)
| Check | Result | Raw |
|---|---|---|
| 32K int8 at 60 WG/185 slots and 52/119; 16K at 60 slots (~52 misses per token-eval); F16 at 512 and 4096; N=2,3,4 | 15 cells, 3960 positions, hashes equal; override logged in every shell run | V/exact, `python3 V/exactcheck.py fin1` |
| chat, code, math at N=2,3,4 through the real switch | 9 of 9 hashes equal; switch line in every log | V/q7.out, V/exact/sw |
| GPU tests `^window_ ^spec_ ^quick_spec ^cache_spec ^cache_miss ^specsmp_ ^backend_session` | 17 ran, 0 failed, 0 skipped, override in every log | V/exact/test_*.txt |
| CPU test `variant_window_code_objects` | passes | V/cpu_test.txt |
| Static counts of barriers, gl0/gl1 invalidations, atomics, glc loads | never lower than the default | V/sync1.txt, V/sync2.txt |
| Plain scalar loads in the phase functions | only from PGlobalW and PLayer, which the host writes once at open; the expert table is still read with atomics | V/sload.py |
| Switch off: `.text` of all 38 existing objects | equal to bin_head | V/identity_all.txt |

- `s_waitcnt_vscnt` is 53-55 against 56. Those are compiler-placed; the explicit waits in `gsync` are unchanged.
- The chat/code/math runs report 1 or 2 argmax differences from the sequential run. The default object reports the same counts.
- The independent review (`vp26/r6/REPORT.md`, a draft when I read it) found no kernel defect.

## Rejected or dropped
| Arm | Why | Raw |
|---|---|---|
| Pruned tensor types (XS), scalar metadata (SMEM), Q8_0 column halves (Q8CH) on top of the shell | Screens only: XS adds about 0.45 ms at N=2, Q8CH about 0.4 ms at N=3 and only with XS. Dropping them needs no tensor-type check in the host. Possible second step | V/q3.out, state_2021_* |
| Pruned types without the shell (xs1) | +0.18 / -0.43 / -0.46 ms | V/qp1.log |
| N=4 template for ssm_out/qsa o at N=3 (e3) | -1.28 ms at N=3, less than the shell | V/qp1.log |
| Code prefetch (CPF) | did not assemble correctly; bound from phase_bench 1.84 ms per pass at N=3, not shown for the real pass | V/state_1737.patch, V/pb/code60.txt |

The screens had 2 rounds each and started at loads of 3.26 and 3.92.

**The hypotheses:** the tax is real, and register allocation is part of it. Code size alone is not the cause: halving the code (xs1) lost time at N=2 and gave under 0.5 ms at N=3 and N=4. V5's hint that ssm_out/attn_output are Q6_K is wrong for this file; they are Q8_0.

## Merging V4 and V5
- Edit phase bodies in `decode_window_phase.inc` and helpers in `window_common.h`; both builds get the change.
- A new phase kind needs an entry in `phase_class`, a `PHASE_ONLY` line in its case and, for jobs, a `JOB_ONLY` line. If it starts a new class, add a `SHELL_CASE` and check the tile height list in `run_jobs`.
- A phase function sees only G, pos0, want_logits, il, kind, cur, pend and target. `cur` and `pend` go back through the return value. Any other state that must live across phases has to be added there or kept in LDS.
- Skipping a phase with `continue` in the outer loop works unchanged.
- V4's and V5's gains were measured on the monolith and must be measured again on the shell. They may not add up.

## Other kernels (estimates, nothing built or measured)
| Kernel | Estimate | Work |
|---|---|---|
| MTP (`decode_mtp`) | draft is 1.46 (headless) and 2.30 ms (monitors) per round; the verify pass gained 10-20%, which would give about 0.15-0.45 ms per round | own phase loop, so a new shell |
| Abliterated files (`decode_window_spec_var`) | similar to this result: same source, similar size | one new object + tests |
| Images (`*_img`), multi-session (`decode_window_ms`) | similar per window pass | per-pass tables must be passed to the functions; `#error` blocks it today |
| UD-IQ3_XXS | unknown; the LDS lookup table would be rebuilt in every MoE phase (about 1.6 us each) | new object |
| N=1 (`decode_window`) | no use for this goal: no N=1 round in the replays | |

## Not verified, open risks
- `v6_fix1.patch` (written after the review) logs three cases where the switch cannot apply: UD-IQ3_XXS, `MAAVO_NO_SPEC_KERNELS`, and sessions with an image. It compiles, and `.text` of the default, N=1 and shell objects is unchanged (V/build_fix1.log). The new log lines were not seen in a real run.
- No phase census of the delivered object by me; the reviewer has one queued.
- Sessions with images, abliterated files and UD-IQ3_XXS keep the old kernels and gain nothing.
- Stamps inside a phase are missing from `--prof` in the shell build. Phase and barrier times remain.
- The full ctest was not run. Not tested by me: a full 131K KV, or the abort path on the GPU.
- The `ab.py` logs do not hold the switch line, because it keeps only stdout. The replay logs do.
- Build: one more object, 1,566,144 bytes, about 22 s of compile time.

## Reproduce
- Verify pass: `scripts/timing_run.sh V/e1.sh h 3 _1` (`m` for the monitors settings). Replay: `scripts/timing_run.sh V/e2.sh h 9500`. Tables: `python3 V/evtab.py`.
- Correctness: `scripts/gpu_run.sh V/q5.sh fin1`, `V/q6.sh fin1`, `V/q7.sh`.
- Binaries: A = `vp26/bin_head`, B = `V/bin_fin` (built from `v6_final.patch`, without `v6_fix1.patch`).
- Patches, in order, on 854ce9c: `V/v6_final.patch`, `V/v6_fix1.patch`. `ab.py` and `maavo-long` got new options in the first one; `ab.py` also no longer counts maavo-dashboard as a competing job.
