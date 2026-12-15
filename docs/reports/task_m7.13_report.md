# Task M7.13: production configuration for the sampled-speculation test in the full tier: report

Build: `build_m713` (Release, MAAVO_GPU=ON, MAAVO_REF_MARCH=znver4, the same options as build_m78), `cmake --build build_m713 -j4`, clean (warnings only from the existing HIP kernels and `dequant.cpp`).
Model: UD-IQ2_XXS (the test's model). No engine or kernel source changed. No process was started, stopped or signalled outside the test runs. Every GPU command went through `scripts/gpu_run.sh`, one at a time. No "grid barrier timed out" in any log. Strata was not running (port 8080 closed; the GPU lock was free).

## What changed

Mechanism: the two settings are read from the environment by the test. The test's own defaults are the quick settings. The full-tier ctest entry sets the production values.

1. `tests/test_gpu_spec_sampling.cpp`
   - New `MAAVO_SPECSMP_VOCAB` (default 8192). `open_fx` passes it to `gputest::iq2w_options(...)`.
   - The sample count is still `MAAVO_SPECSMP_N` (default 500).
   - The header comment is corrected: it said the default N was 1000, but the code default is 500.
   - The log line now prints the engine's real draft head size (`f.eng->mtp_head_rows()`).
2. `cmake/maavo_sampling.cmake`: `gpu_spec_sampling` gets `ENVIRONMENT "MAAVO_SPECSMP_N=1000;MAAVO_SPECSMP_VOCAB=32768"`. Checked in the generated `CTestTestfile.cmake`.
3. `docs/RUNBOOK_tests.md`: a short section on the two settings.

Tiers, checked with `ctest -N`:
- `full`: `gpu_spec_sampling` (production settings), unchanged labels.
- `quick`: unchanged list (`gpu_quick`). It does not run the N-sample distribution test at all. Its one specsmp subtest, `specsmp_window_rows_follow_the_model`, uses the defaults (8192 rows). The window test samples the main model's logits, so the vocab setting does not change its numbers.

## Results (measured, this machine)

### specsmp distribution test (`specsmp_spec_distribution_equals_plain`)

Times are the test's own clock. The GPU lock wrapper adds about 1 to 2 s.

| setting | N per set | draft rows | test time | worst z, set A (T 1.0, k 2) | worst z, set B (filters, adaptive k) | joint tokens 0+1, A / B | negative control z (must exceed 3.5) | seeded runs reproduce |
|---|---|---|---|---|---|---|---|---|
| quick (defaults) | 500 | 8192 | 185.3 s | +1.15 (pos 0) | +0.54 (pos 0) | +1.03 / +0.54 | +12.64 | yes, yes |
| production (full tier) | 1000 | 32768 | 360.9 s | +2.15 (pos 0) | +1.80 (pos 3) | +0.15 / +0.97 | +17.58 | yes, yes |

Per-position detail (z):
- quick, A: +1.15, +0.95, -0.50, -0.54; B: +0.54, +0.03, -1.20, -0.36.
- production, A: +2.15, +1.42, -2.01, +0.54; B: +0.63, +0.24, +0.20, +1.80.

Acceptance and rounds (from the logs):
- quick: A 0.527 of drafts accepted (808 of 1533), 1.545 tokens per round; B 0.551 (915 of 1662), 1.514 tokens per round.
- production: A 0.551 (1664 of 3018), 1.599 tokens per round; B 0.568 (1898 of 3344), 1.568 tokens per round.

Every comparison passes (threshold z < 3.5). The negative control is rejected in both settings. As expected, the control z is smaller at N=500 (12.64) than at N=1000 (17.58), about by the sqrt(2) ratio the M7.5 comment predicted (17.58 / 12.64 = 1.39).

Window rows test (`specsmp_window_rows_follow_the_model`, 1.1 s): z -0.20, +0.02, +0.55, +0.47. Identical in both settings, as expected: it does not use the draft head.

### ctest

| run | command | result | time |
|---|---|---|---|
| quick | `ctest -L quick` (from build_m713, via gpu_run.sh) | 7/7 passed (6 CPU tests + gpu_quick) | 109.84 s total (gpu_quick 90.16 s) |
| full chunk with specsmp | `ctest -R 'gpu_(spec\|cache\|spec_sampling)$'` (via gpu_run.sh) | 3/3 passed | 820.82 s total: gpu_spec 174.72 s, gpu_cache 280.59 s, gpu_spec_sampling 365.49 s |

The full chunk held the GPU lock for 820.8 s (13.7 min), under the 15 min limit in AGENTS.md. The chunk's gpu_spec_sampling time (365.5 s) matches the direct production run (360.9 s).

Before M7.13, the full chunk's spec_sampling entry was about 196 s (M7.5 report, derived). The N=1000 and 32768-row run is about 1.8 times that, as expected.

## Caveats

- Each z value is a single run per setting. The noise of z across seeds was not measured. M7.5 also left "several seeds" open. The production numbers are not averaged over seeds.
- The quick tier still does not test the distribution. That is by design: the full tier does, and the test rule is that the full suite runs once on the final build.
- Logs: `bench/results/m7.13/` (`configure.log`, `build.log`, `specsmp_quick_500_8192.log`, `specsmp_prod_1000_32768.log` with `.time`, `ctest_quick.log`, `ctest_full_chunk_spec_cache_specsmp.log` with `.time`).

## Files changed

- `tests/test_gpu_spec_sampling.cpp`
- `cmake/maavo_sampling.cmake`
- `docs/RUNBOOK_tests.md`
- New: `docs/reports/task_m7.13_report.md` (this file), `bench/results/m7.13/` (logs). Build dir: `build_m713/`.

Not changed: engine and kernel sources, `src/platform/windows`, docs/archive/MASTER_PLAN.md.

## Summary

- The full tier's `gpu_spec_sampling` now runs the production configuration (N 1000, 32768 draft rows) through a CMake ENVIRONMENT property. The quick tier keeps its defaults (N 500, 8192 rows).
- Production run: 360.9 s, worst z +2.15 (A) and +1.80 (B), against the 3.5 threshold; the negative control is +17.58 and is rejected.
- Quick settings: 185.3 s, worst z +1.15 and +0.54; negative control +12.64.
- `ctest -L quick`: 7/7 passed in 109.84 s. The full chunk with specsmp: 3/3 passed in 820.82 s. No barrier timeouts.
