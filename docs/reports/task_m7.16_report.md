# M7.16: exact steps 1 and 3 of the M7.14 decode redesign (D1, D4a, D4b)

**Result: none of the three steps passed the keep gate. All three are reverted. The tree is unchanged (HEAD).**
The attempt (proto patch + D1 + D4a, as implemented and measured) is saved as `docs/reports/task_m7.16_attempt.patch`.
D4b was reverted before saving; its source copy is `bench/results/m7.16/src_d4ab/` (D4a + D4b state) and its code object `co_d4b.co`.
Raw logs, code objects and scripts: `bench/results/m7.16/`.

## Method
Code objects of the window kernel: `co_base` (HEAD), `co_d1`, `co_d4a`, `co_d4b`, each step on top of the previous one. Hashes: `scripts/bench/m78_hash.sh`
(chat_1, code_1, math_1; N=1..4), twice per step, compared with the base build. Exact: `maavo-long --mode quick` (RUNS=1, N=128, 4K prefill and depth).
A/B: `scripts/bench/ab.py --rounds 6 --ns 1,2,3,4` at 4096, one lock hold per step. **Load rule not met in any A/B batch** (competing jobs on the machine; max load per batch below). A step A/B is therefore flagged INVALID by the tool. The differences are large and 6/6 in sign, but the gate is formally not satisfied by a valid batch.

## What was implemented
- **D1:** `EpConvN::store_all` the only conv epilogue path; flag `M714_CONVREG` and `EpConvN::store` removed (`gemv_v2.h`, `window_common.h`). Compiled without any other path needing the old store.
- **D4a:** new phase kind `W_RT` (router GEMV + shared gate GEMV + shared up GEMV in one job list, shared-expert gate dot on the last ntok workgroups). The router softmax + top-8 moved to the start of the gate/up phase, run by every workgroup for every token (ids kept in LDS `s_tids`, workgroup n publishes token n's ids/weights/log to global). `build_union` takes the LDS ids. One barrier per MoE layer removed (phase count 8 -> 7). `decode_mtp.hip` and `phase_bench.hip` untouched (they keep W_R / W_T).
- **D4b:** the GQ phase folded into the gate/up phase (workgroup owns groups of 4 tiles = 32 rows, hidden values through LDS `s_pv`, one wave per (group, token) quantizes; shared hidden vectors quantized by the last workgroups). Phase count 7 -> 6.

## Hashes (all N, all prompts, both runs identical to the base build)
chat_1 `5b976da7017bb9f0` (0 mismatches), code_1 `ff28d659f8b13e12` (1), math_1 `0a8fc3e6633f3be6` (2). Identical for base, D1 (twice), D4a (twice), D4b (twice). All three steps are bit-exact.

## Spec exactness
`exact = yes` for chat_1, code_1, math_1 and the 4K depth run for D1, D4a and D4b.

## A/B (B - A in ms per pass at 4K; t 95% CI; 6 ABBA rounds)
| step | N | A med | B med | mean d | t CI | verdict |
|---|--:|--:|--:|--:|---|---|
| D1 (base -> D1), load 2.64..3.72, max 3.72 INVALID | 1 | 9.834 | 9.915 | +0.089 | [+0.065, +0.113] | slower (6/6) |
| | 2 | 13.402 | 13.296 | -0.107 | [-0.153, -0.061] | faster |
| | 3 | 16.654 | 16.356 | -0.301 | [-0.338, -0.264] | faster |
| | 4 | 18.761 | 18.540 | -0.226 | [-0.285, -0.167] | faster |
| D4a (D1 -> D4a), load 3.72..7.77, max 7.77 INVALID | 1 | 9.967 | 10.274 | -0.395 | [-2.036, +1.246] | not resolved (outlier round 1 of 13.7 ms in A; the other five rounds all B slower by 0.26..0.77) |
| | 2 | 13.352 | 13.672 | +0.329 | [+0.266, +0.392] | slower (6/6) |
| | 3 | 16.393 | 17.198 | +0.813 | [+0.743, +0.884] | slower (6/6) |
| | 4 | 18.563 | 19.604 | +1.770 | [-0.113, +3.653] | not resolved (outlier round 1 of 24.06 ms in B); B slower in 6/6 rounds |
| D4b (D4a -> D4b), load 3.27..4.17, max 4.17 INVALID | 1 | 10.285 | 10.636 | +0.343 | [+0.317, +0.369] | slower (6/6) |
| | 2 | 13.681 | 14.236 | +0.549 | [+0.502, +0.596] | slower (6/6) |
| | 3 | 17.224 | 19.270 | +2.038 | [+2.009, +2.067] | slower (6/6) |
| | 4 | 19.593 | 20.059 | +0.446 | [+0.373, +0.518] | slower (6/6) |

## Verdicts
- **D1: fails.** Good at N=2/3/4 (-0.11/-0.30/-0.23 ms) but the N=1 CI is entirely on the slow side (+0.065..+0.113 ms), the +0.08 ms the design had flagged. The N=1 pass does not run the conv chain, so it is a register-allocation / layout effect in the monolith. Gate rule "not entirely on the slow side at any other N" is violated. (Batch load 3.72 > 3; a rerun at load <= 3 could change the size, not seen to change the sign in the six rounds.) A variant gating the register path per N is not possible without compile-time N dispatch of the epilogue, which was not tried.
- **D4a: fails.** Slower at N=2 and N=3 by +0.33 and +0.81 ms (expected: -0.29 ms at N=3); N=1 not resolved (outlier), five clean rounds all slower. Likely cause (not measured): the redundant top-8 runs token after token in every workgroup (about ntok sequential block-wide softmax + rank loops with several barriers each) in front of the gate/up phase, which costs more than the removed barrier saves; and the code object grew. No profile was taken.
- **D4b: fails** badly: slower at every N, +2.04 ms at N=3. Not investigated further; candidates are the coarser 32-row work unit (128 groups on 60 workgroups at N=1), the loop structure without the tile-level balance of the old path, and register pressure in the monolith (code object 7% larger).

## Not done
Full ctest, `ctest -L quick` and `quick.sh m716` were not run: no change is kept, the source tree equals HEAD. A valid-load re-measurement of D1 at N=1 was not done (the machine load was above 3 for the whole session from competing jobs).

## Files
Kept: `docs/reports/task_m7.16_report.md`, `docs/reports/task_m7.16_attempt.patch`. Source tree: unchanged. Touched during the attempt (reverted): `src/kernels/hip/{window_common.h,decode_window.hip,window_params.h,gemv_v2.h,phase_bench.hip}`, `src/engine/engine.cpp` (the last two only via the proto patch).
