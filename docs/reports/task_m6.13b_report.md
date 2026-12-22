# Task M6.13b: one staging buffer for the prefill

2026-12-22. Follows `task_m6.13a_report.md`. **Result: a 17,881-token prompt takes 5245.4 ms instead of 9137.5 ms on the desktop server (−42.6 % time, 3408.9 instead of 1956.9 tok/s). Output is bit-identical.**

## Cause

The prefill copies the experts that are not in VRAM into a staging area. The area had two buffers of 96 experts. With monitors connected, the cache has only 112 to 119 slots per layer, so more than 96 experts per layer were missing. The rest was read over PCIe by the compute kernels, which is far slower.

## Change

- The two halves are used as one buffer of 192 experts. This needs no extra VRAM.
- It is safe because the route-aware path (default since M6.6a) starts a layer's copy only after all kernels of the previous layer have finished. The old look-ahead path (`MAAVO_PF_RSTAGE=0`) still uses two halves.
- The server's timing line reports `pf_staged` and `pf_zero_copy`, so an overflow is visible from now on.
- Files: `src/engine/prefill.cpp`, `src/server/engine_backend.cpp`, `tests/test_gpu_cache.cpp`, comments in `engine.h` and `prefill.h`.

## First experiment (existing build, `--prefill-stage` 96 against 176)

23,808 tokens of `code_corpus.txt`, 119 slots, two runs per arm, one lock hold (`bench/results/m6.13/stage_*.log`):

| Arm | Staged | Read over PCIe directly | Median ms |
| --- | --- | --- | --- |
| 96 (a1, a2) | 22720 | 9953 | 10780.9, 10760.2 |
| 176 (b1, b2) | 33584 | 0 | 6633.8, 6615.4 |

The load average was between 2.34 and 3.89 there, above the limit of 3 at times, so these numbers only served to confirm the cause.

## Before and after, production settings

`build_release` (commit 83bace4) against `build_m613` (with M13 and this change), desktop mode, 5120 MiB reserve, 52 workgroups, greedy, fresh server per arm, order alternating (`bench/results/m6.13/ab_rounds1-4.jsonl`). Round 0 is left out (load average 4.43). The others had 1.39 to 2.65 and at least 9333 MiB available. Difference with 95 % t interval, n = 4:

| | Old build | New − old |
| --- | --- | --- |
| Prefill, 17,881 tokens, per 1000 tokens | 511.0168 ms | −217.6668 ms (−42.59 %), [−219.0386, −216.2950] |
| Decode, short prompts, per token | 8.8956 ms | −0.0047 ms (−0.05 %), [−0.0256, +0.0162] |
| Decode after the long prompt, per token | 10.6161 ms | +0.0186 ms (+0.17 %), [−0.0020, +0.0391] |

The replies of all prompts, the long ones included, are identical between the builds.

## Tests

`maavo_gpu_tests prefill`: 25 ran, 0 failed. `cache_prefill_route_stage_exact` compares the logits of the old path with the new one bit for bit, now also with a staging area of 32 experts, where most experts overflow: 0 of 248320 logits differ.

## Not measured

- Headless mode: about 96 experts or fewer are missing there, so little change is expected.
- Prompts above 24K tokens on the desktop.
