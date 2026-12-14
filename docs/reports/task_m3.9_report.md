# Task M3.9 report: WMMA int8 tiles for a flat-in-N verify pass

Result: **negative. No class meets the decision rule, so nothing was adopted or integrated.** The shipped window kernel is unchanged in its default configuration (all new code is behind `M39_WMMA`, default 0). The IQ4_XS types were not attempted (rule R5). The per-pass N=1..4 times are therefore unchanged from the task statement (8.462 / 11.165 / 14.260 / 16.899 ms) and were not re-measured. The IQ4_XS spec-adaptive run was not done because nothing was integrated.

## What was built

- `src/kernels/hip/gemv_wmma.h` (new): the WMMA tile `wmma_rowgroup<T,N,NMAT,COLS,Ep>` and per-type traits `W2<T>` for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS and IQ2_S.
  - Uses `v_wmma_i32_16x16x16_iu8` (the builtin `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`).
  - One wave owns 32 weight rows (lane = row). The activations (N tokens x 2 terms, up to 8 rows) are the A operand, and the dequantised int8 weights are the B operand.
  - The int32 result is exact in any order. The float epilogue is a copy of the `V2<T>::dotu` float lines. The xor-shuffle tree order of the dot4 tile is reproduced with a binary-counter merge stack.
- `src/kernels/hip/window_common.h` (edited; the only existing file I changed besides `.gitignore`):
  - `#include "gemv_wmma.h"`.
  - Macros `M39_WMMA` (bit mask: 1 = MoE gate/up, 2 = dense jobs, 4 = MoE down; default 0), `M39_MINN_GU`, `M39_MINN_DENSE`, `M39_MINN_DN`.
  - A new first branch in `moe_gu_run`, the dense pass in `run_jobs_t` (`wm_job_ok`, `wm_tasks`, `wm_job`), `DnEpW`, and a new branch in `moe_dn_run`.
  - With `M39_WMMA=0` these compile away. The default `build_m39` still builds.
  - I did not touch the MTP/head code or the engine spec loop.
- Harness, tests and scripts:
  - `bench/spikes/m3.9/DECISION_RULES.md` (written before any WMMA measurement).
  - `bench/spikes/m3.9/wmma_layout.hip`.
  - `bench/spikes/m3.9/wmma_tile_test.hip`.
  - `scripts/bench/m3_9_test.sh`, `m3_9_pb.sh`, `m3_9_tab.py`.
  - `.gitignore`: added `bench/spikes/m3.9/build/`.
- Results are in `bench/results/m3.9/`: `wmma_layout.txt`, `tile_exactness.txt`, `pb1/`, `pb2/` (tables `table_ring4.md`, `table_ring12.md`) and `ctest.txt`.
- I did not modify `src/platform/windows`, `docs/archive/MASTER_PLAN.md`, or anything outside the files listed.

## Measured facts

- **WMMA layout on gfx1101, wave32** (`bench/results/m3.9/wmma_layout.txt`): C register i of lane (h, n) holds C[row 2i+h][col n]. The two lane halves are independent 8x16x16 products. One WMMA therefore covers 8 activation rows (N<=4 tokens x 2 terms) x 32 weight rows per wave. N=5..8 would need 2 WMMAs, which I did not implement.
- **Exactness of the tile** (`bench/results/m3.9/tile_exactness.txt`): bit-identical to `gemv_wg2` on random weights in 68/68 (type, N, NMAT, cols) configs, with 0 mismatching values. The current (ring) version of the tile was re-run after the last rewrite.
- **Not verified:** exactness of the integrated paths (`M39_WMMA` 1, 2 and 4) end to end. No logit hashes were run with them, since none was adopted.

## Isolated-harness timing (`phase_bench`, cold, µs, median of repeat medians)

Full tables are in `bench/results/m3.9/pb2/table_ring4.md` and `table_ring12.md`. Noise floor per rule: nf(N) = max(range of the 5 base repeat medians, 2% of the base median). The harness runs only the kernel's `-P4` code object, so only the one tile class is the intended difference between variants.

Ring depth 4 (default `M39_RING=4`), 5 repeats each:

| class | variant | N=1 | N=2 | N=3 | N=4 |
|---|---|--:|--:|--:|--:|
| MoE gate/up (U=8/13/17/20) | current | 13.64 | 26.60 | 47.04 | 59.12 |
| | WMMA (`M39_WMMA=1`) | 40.76 | 57.20 | 119.24 | 166.56 |
| MoE down | current | 17.96 | 30.92 | 37.16 | 43.40 |
| | WMMA (`M39_WMMA=4`) | 20.72 | 31.04 | 40.92 | 48.76 |
| qkvz (Q4_K) | current | 33.88 | 47.92 | 59.96 | 67.24 |
| | WMMA dense (`M39_WMMA=2`) | 65.12 | 106.60 | 170.16 | 213.12 |
| ssm_out (Q6_K) | current | 14.28 | 18.52 | 25.68 | 28.32 |
| | WMMA dense | 67.04 | 119.68 | 206.84 | 243.36 |

Shallower rings (`M39_RING=1` or `2`; 3 repeats; base from the 5-repeat run):

| class | variant | N=1 | N=2 | N=3 | N=4 |
|---|---|--:|--:|--:|--:|
| MoE gate/up | current | 13.64 | 26.72 | 47.04 | 59.04 |
| | WMMA ring 1 | 33.00 | 50.56 | 88.04 | 107.84 |
| | WMMA ring 2 | 32.36 | 45.72 | 69.76 | 98.44 |
| qkvz | current | 33.84 | 47.80 | 59.88 | 67.04 |
| | WMMA dense ring 1 | 73.20 | 77.12 | 78.92 | 95.04 |
| ssm_out | current | 14.28 | 18.52 | 25.68 | 28.28 |
| | WMMA dense ring 1 | 36.80 | 34.96 | 41.48 | 49.64 |

Other dense classes (qsa q/k/v/idx, qsa o) were timed at ring 4: WMMA dense is 64 / 85 / 162 / 204 µs against 39 / 47 / 51 / 68 µs for qsa q/k/v/idx, and 65 / 119 / 206 / 241 µs against 11 / 16 / 22 / 25 µs for qsa o.
The head, hc down/up, router and shared-expert classes were not timed. Small-row jobs cannot fill a one-wave-per-32-rows design, so they stayed on the dot4 tile.

Caveat: the harness code object is one kernel per variant, so the register allocation of unrelated classes shifts between variants. Examples are mode 0 at N=4 (67 µs for the base, 86 µs for the `M39_WMMA=1` build) and mode 3 at N=3. Only the class a variant changes should be compared.

## Decision rule applied (`bench/spikes/m3.9/DECISION_RULES.md`)

R1: adopt a class if wm(4) <= 1.25 x wm(1) AND wm(1) <= cur(1) + nf(1). R2: per-N adoption only where wm(N) < cur(N) - nf(N).

| class | R1 flatness | R1 N=1 speed | R2 | verdict |
|---|---|---|---|---|
| MoE gate/up | passes at ring 2 (98.44/20 = 4.92 µs per union expert <= 1.25 x 32.36/8 = 5.06). Fails at ring 4 (166.56/20 = 8.33 vs 1.25 x 40.76/8 = 6.37). | fails (32.4 vs 13.6 µs) | no N wins | not adopted |
| MoE down | passes (48.76/20 = 2.44 <= 1.25 x 20.72/8 = 3.24) | fails (20.72 vs 17.96 + 0.36) | no N wins | not adopted |
| dense, qkvz | fails at ring 4 (3.3x); ring 1 gives 95.04/73.20 = 1.30 | fails (73.2 vs 33.9 µs) | no N wins | not adopted |
| dense, ssm_out / qsa o / qsa qkv | fails | fails | no N wins | not adopted |

Because R5 allows IQ4_XS types only for adopted classes, they were not touched. The whole-pass A/B, logit-hash check, 12-ctest run on a WMMA build, and the IQ4_XS spec-adaptive run were not performed, since nothing was integrated. N=8 for the tile alone was not measured (the test and harness tiles cover N<=4).

## Why it lost (diagnosis; the first point is measured, the rest are hypotheses with no counter evidence)

- Measured: the tile is register-starved. Every WMMA variant compiles to 256 VGPRs with scratch (about 0.3 to 4.6 KB per lane in the harness builds; the dot4 harness build also has 0.17 to 0.36 KB). Shallower rings reduced the loss but did not remove it (gate/up N=1: 40.8 -> 33.0 -> 32.4 µs for ring 4 -> 1 -> 2).
- Hypothesis: lane = row means each load instruction reads a small piece from 32 different rows, whereas the dot4 tile reads contiguous block bytes per wave. A coalesced version would stage weights through LDS, and the window kernel uses 31472 of 32768 B LDS, so no room exists without removing something else.
- Flatness itself is real: the WMMA tile's time grows far less with N than the dot4 tile's (dense ring 1 qkvz 73 -> 95 µs for N=1 -> 4, against 34 -> 67 µs). It is just 2x slower at N=1 and still slower at N=4.

## State left

- Default build unchanged in behaviour (`M39_WMMA=0`). `cmake --build build_m39 -j4` completed. `ctest --test-dir build_m39` (default configuration, which is the shipped kernel): 17/17 tests passed (the suite has 17 tests now, not the 12 in the task statement), total 1223.67 s; see `bench/results/m3.9/ctest.txt`.
- Rerun commands: `scripts/bench/m3_9_test.sh` (exactness, no GPU needed beyond the test run), `scripts/bench/m3_9_pb.sh build|run` and `m3_9_tab.py` (timing).
- Process note: one ctest run started before I noticed its GPU tests go through the GPU without `gpu_run.sh`. The GPU was reported idle at the time. The second run used `scripts/gpu_run.sh`.
