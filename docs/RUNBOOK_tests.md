# RUNBOOK: tests and quick benchmark (task M7.5)

## ctest tiers

| command | what runs | wall time (measured, build_m75) |
|---|---|---|
| `ctest -L quick` | the CPU tests plus `gpu_quick` | 112.7 s |
| `ctest -L full` | the CPU tests plus every per-area GPU entry (`gpu_gemv`, `gpu_moe`, `gpu_ops`, `gpu_forward`, `gpu_persistent`, `gpu_window`, `gpu_spec`, `gpu_cache`, `gpu_prefill`, `gpu_sampling`, `gpu_spec_sampling`, `gpu_backend`, `gpu_images`, `gpu_gemma4` and others) | see docs/reports/task_m7.5_report.md |

`gpu_quick` is ONE `maavo_gpu_tests` process with a curated, ordered subtest list (`MAAVO_GPU_QUICK_FILTER` in CMakeLists.txt). It has at least one GPU test per subsystem
(gemv, moe, ops, prefill kernels, sampling, persistent, window, spec, backend, forward, cache). It is a smoke tier, not a replacement for `full`: run `full` once on the final build.

Test engines that size themselves by the free VRAM leave room for the desktop, as `maavo start monitors` does (`tests/gpu_room.h`): what other programs hold plus 3072 MiB, at least 5120 MiB. `MAAVO_TEST_RESERVE_MIB=512` gives the old behaviour, only for a card without a desktop: on 2026-12-29 a test without this room took the VRAM of the compositor, and the desktop session ended.

When other programs need much RAM, run `ctest` in a unit without swap: `scripts/gpu_run.sh systemd-run --user --pipe --wait -q -p MemorySwapMax=0 --working-directory=$PWD ctest ...`. Otherwise the driver stops the queues while pages of the engine are swapped out, and tests that take a minute time out after 15.

Do not run GPU tests while a model server (maavo or Strata) runs. Go through `scripts/gpu_run.sh`, for example
`scripts/gpu_run.sh ctest -L quick` (from the build directory: `../scripts/gpu_run.sh ctest -L quick`). Keep one lock hold under about 15 minutes: run `full` in three chunks,
`ctest -R 'gpu_(gemv|moe|ops|forward|persistent|window|prefill|sampling|backend)$'`, `ctest -R 'gpu_(spec|cache|spec_sampling)$'` and `ctest -R 'gpu_(vision|variant|images|gemma4)$'`.

## Keeping a kernel change

A change that makes a kernel faster is kept when all of these hold:

- the output is the same from run to run, and speculation is exact against plain decode of the same build;
- it passes the KL gate against `bench/results/m2.3/ref-f32/base.kld`: mean KLD at most 0.021615 and top-1 at least 96.590%. `maavo-run --kl-base` tests only the batched prefill; for decode kernels add `--prefill teacher --kl-window 4`, and run the old and the new kernels;
- the needles pass, and prefix reuse gives the same output as a full prefill;
- `kernels_unchanged_<engine>` is updated in the same commit (`scripts/tools/kernel_fingerprint.py update BUILD ENGINE`). It fails when the compiled code of an engine changes, also through a shared header. When it fails for an engine you did not mean to change, undo that, or run this list for that engine too;
- a paired, interleaved A/B in one hold of the lock shows a gain whose 95% confidence interval excludes zero. Use `scripts/timing_run.sh`, and run the batch in a unit with `MemorySwapMax=0` (`systemd-run --user --pipe --wait -p MemorySwapMax=0 ...`), because swapping ruins the times. One valid A B B A batch per mode is enough for effects of 0.5 ms per round or more.

## When the GPU hangs

A GPU reset may interrupt the desktop. Obtain permission before attempting recovery.

## Sampled-speculation test settings (task M7.13)

`specsmp_spec_distribution_equals_plain` takes its sample count and MTP draft head from the environment: `MAAVO_SPECSMP_N` (default 500) and `MAAVO_SPECSMP_VOCAB` (default 8192, the quick settings).
The `full` ctest entry `gpu_spec_sampling` sets the production values, N 1000 and 32768 rows (cmake/maavo_sampling.cmake). The quick tier does not run that entry; its specsmp subtest (`specsmp_window_rows_follow_the_model`) uses the defaults.

## Running subtests directly

`maavo_gpu_tests <filter>`: a comma list of name substrings, run in list order; an item starting with `^` is a prefix (`^cache_`). `--list` prints nothing without a model; read the names from
`MAAVO_TEST(...)` in tests/test_gpu_*.cpp. Set `MAAVO_OPEN_PROFILE=1` to print the per-phase engine open timings.

## How engines are shared (tests/gpu_pool.h)

Subtests get an engine from a one-slot pool keyed by the options. A request with the same options returns the open engine after `Engine::reset()` (exact since M7.4c); other options close it first.
Two engines never coexist (VRAM, and RAM: a pinned expert store is 13 to 17 GB on a 30 GB machine). Subtests that test open/close or VMM cycles open their own engines through `gputest::open_engine`.
Sharing the pinned store between engines (`MAAVO_STORE_SHARE=1`) is off: it hung in the kernel's KFD map step (see the report). Do not enable it.

## Quick benchmark

`scripts/bench/quick.sh <build dir> [tag]` runs one engine process (`maavo-long --mode quick`): plain and adaptive-spec decode on chat_1, code_1 and math_1 (warm-up plus 2 counted runs),
16K batched prefill, and plain and spec decode at 32K depth. It prints one summary table and writes `bench/results/quick/<tag>/{run.log,summary.txt,open_profile.txt,info.txt}`.
It takes the GPU lock itself (`MAAVO_GPU_LOCKED=1` if the caller holds it). Environment: `RUNS`, `N`, `QPREFILL`, `QDEPTH`, `MODEL`, `MTP_FILE`, `EXTRA`.
The spec output must equal the plain output (the `exact` column).

## maavo-long state files

`maavo-long --mode depth ... --save-state <file>` writes the engine state (KV, recurrent state, positions) after the prefill; `--load-state <file>` restores it, so a long-context
measurement skips the prefill. The restored state gives bit-identical logits (checked by `maavo-long --mode statecheck` and the `window_state_roundtrip` subtest).
