# Task M7.3 report: split-K (flash-decoding) QSA attention in the window and MTP kernels

Status: **implemented, partly accepted**.
- Attention per token is 4.4x (F16) and 4.8x (int8) faster at every depth. It still does not reach the 0.3 ms target.
- The final batch ran on v15 (frozen 2026-12-14 06:36), on the combined M7.3 + M7.4 tree.
- v16 is the source state left in the tree. It fixes most of v15's plain short-prompt loss (section 5). Version 16 got no final rerun here: builds of the shared tree currently fail `maavo_gpu_tests spec_` with a GPU memory fault, also with split-K compiled out (M7.4b's VMM changes, section 7). Run the full ctest and benchmark on the combined tree after M7.4c.
- Every number below is measured. Anything not measured says so.

## Summary

| target | result |
|---|---|
| attention phase <= 0.3 ms/token at 4K / 32K / 128K | **not met**. F16: 421.7 / 419.8 / 421.2 us (was 1844.2 / 1844.0 / 1839.2). int8-auto: 376.6 / 376.2 / 375.8 us (was 1801.5 / 1795.1 / 1804.7). v15, `m73_prof.sh` |
| plain decode at 4K close to short prompts | F16 4K plain 94.86 tok/s (M7.2 attention: 86.48). Short prompts: 97-100 tok/s (v15) |
| spec-adaptive >= 120 tok/s at 32K | **not met**. int8 32K: 114.09 (was 106.70). F16 32K for the new build: **not measured**, the engine bug of section 7 aborted that run |
| no short-prompt regression (m41 set) | **not met by v15**: plain -1.45 % mean (-3 to -5 % per prompt, see 5), spec -2.57 % against the same-tree M7.2 attention. v16, 3 prompts: plain -1.02 %, spec -2.54 % |
| logit parity vs M7.2 at 4K / 32K | within the measured noise floor (section 4) |
| needles 32K / 64K / 128K x 0.1 / 0.5 / 0.9 | F16 8 / 9 (128K/0.9 missed). auto: 8 found, then a barrier abort at 128K/0.9. A 128K rerun found 3 / 3 for both builds and both KV types (section 4) |
| 18 ctests | 17 / 18 on v15. The failure is `cache_vmm_regrow_cycles`, M7.4b's reproduction of the engine bug |
| speculative decoding exact | yes: 12 / 12 short prompts exact, the window tests and `spec_` pass on v15 |

## 1. Design

The old path, `qsa_attn_head`, runs one workgroup per (token, head). Each walks all cells of the token one after another. At N = 1 only 16 of the 60 workgroups are busy, and the cost grows with the cell count: up to 2051 cells, which is 512 selected 4-token blocks x 4 plus the tail. The new path splits the cells instead of the heads:

- **Unit = (token, KV group, chunk).**
  - The cells of one (token, group) are split into S chunks. `S = min(nwg/2, M73_SMAX = 32, ceil(ncell / M73_MINC = 32))`, which is 30 on 60 workgroups.
  - S depends only on the token's own cell count and the grid size, never on the window size N. So a token's attention is bit-identical alone or inside a window of up to 4 tokens. The window tests and exact speculative decoding rely on this.
  - Each unit processes the 8 query heads of its group against its chunk, with an online softmax. It writes m, l (8 floats each) and acc (8 x 256) to `PGlobalW::apart`.
  - Inside a unit, K / V loads go out without per-load branches. The cell list is padded with the tile's first real cell; padded cells get probability 0. int8 / F16 is a template parameter.
- **Merge.** After an in-phase grid barrier, one wave per (token, head, 32-dim block) merges the S partials (S <= 32, one per lane). It applies the output gate, quantizes and stores the attention output. Merge jobs are spread round-robin over the workgroups.
- **Hybrid gate, `M73_THR = 256` cells.** Tokens with fewer cells use the old per-head path inside the same pass, with no barrier when no token in the window is split. Crossover, measured as attention-only time per layer (`xover_f16_*`), split-K vs per-head:

  | cells | split-K (us/layer) | per-head (us/layer) |
  |---|---|---|
  | 128 | 31.0 | 30.3 |
  | 256 | 31.4 | 41.8 |
  | 512 | 32.3 | 64.4 |
  | 1024 | 36.5 | 109.5 |
  | 1536 | 38.5 | 154.9 |
  | 2040 | 39.2 | 187.6 |

- **The plan depends on the position only.**
  - Per-head or split, chunk count, unit bases, and whether the barrier runs all come from `qsa_ncell_max = min(nv, idx_top_blocks)*4 + tail`.
  - v12 built the plan from `nsel` with a plain uniform load. The grid barrier invalidates the vector caches but not the scalar cache, so workgroups could read a stale `nsel`, disagree on the barrier count, and time out.
  - The selected-block count actually written by the top-k (`nsel`, which can be below `idx_top_blocks`) is loaded with a coherent `s_load ... glc dlc`. It only clamps the cells of a unit; later chunks may be empty and then write m = -inf.
  - `qsa_attn_head` now uses the same coherent load. This is shared with the M7.2 path.
- **Codegen.**
  - Inlined into the persistent kernel, the split code roughly doubled the VGPR spills of `decode_window_n1` (52 -> 110), and every other phase got slower.
  - Called as noinline functions, n1 was fine, but n2..n4 went to 1522..2014 spills (spec -14.6 %).
  - Final choice: noinline for `decode_window_n1` and `decode_mtp`, inline for n2..n4 (template `qsa_attn_split<NOINL>`).
  - v16 loads `nsel` once per attention phase instead of once per unit; the per-unit load had raised n1 from 55 to 92 spills.

VGPR spills (static, from the code-object metadata):

| kernel | M7.2 path (SPLIT=0) | v12 | v15 | v16 |
|---|---|---|---|---|
| decode_window_n1 | 52 | 55 | 92 | 55 |
| decode_window_n2 | 232 | 249 | 249 | 249 |
| decode_window_n3 | 218 | 236 | 236 | 236 |
| decode_window_n4 | 75 | 87 | 160 | 159 |
| decode_mtp | 44 | 45 | 45 | 45 |

n4's 87 could only be reproduced with plain (stale-prone) `nsel` loads and no clamp. That is the v12 bug, so it is not used.

## 2. Profile before / after

v15 against the same tree with `-DM73_SPLIT=0`. In-kernel stamps from `maavo-long` prof, ms/token wall, attention in us/token. Logs: `bench/results/m7.3/final/prof_*_final2.log`.

| KV | depth | attention ref -> new | wall ref -> new |
|---|---|---|---|
| F16 | 4K | 1844.2 -> 421.7 | 12.512 -> 11.586 |
| F16 | 32K | 1844.0 -> 419.8 | 13.014 -> 12.006 |
| F16 | 128K | 1839.2 -> 421.2 | 13.874 -> 12.872 |
| auto | 4K | 1801.5 -> 376.6 | 12.608 -> 11.516 |
| auto | 32K | 1795.1 -> 376.2 | 12.880 -> 11.751 |
| auto | 128K | 1804.7 -> 375.8 | 13.799 -> 12.614 |

The prof run uses the full idx_top_blocks selection at every depth, so attention is about flat over depth.

**The non-attention phases got slower in v15:**
- F16 4K: 9696.4 -> 10166.9 us/token (+470).
- F16 32K: 10098.1 -> 10498.1 (+400).
- Largest contributors (F16 4K): moe down +94, gdn qkvz +79, moe gate/up +62, o-gemv +47, top-8 +47 us.

Spills and scratch are the likely cause (n1 scratch 200 -> 800 bytes per lane in v15; 696 in v16), but this is not proven. v16's profile is **not measured** yet.

## 3. Decode at depth

N = 256, 2 runs per cell. The tool prints the upper run of the two as the "median". Logs: `final/depth_*`.

| KV | depth | plain ref -> new | spec-adaptive ref -> new |
|---|---|---|---|
| F16 | 4K | 86.48 -> 94.86 | 113.05 -> 119.67 |
| F16 | 32K | 83.62 -> **not measured** | 113.13 -> **not measured** |
| F16 | 128K | 75.36 -> **not measured** | 96.24 -> **not measured** |
| int8 | 4K | 86.96 -> 95.78 | 109.05 -> 118.11 |
| int8 | 32K | 84.26 -> 93.12 | 106.70 -> 114.09 |
| int8 | 128K | 75.71 -> 82.86 | 101.49 -> 114.31 |

- **F16 32K / 128K, new build:** the run aborted at 32K with `eval_window: token id outside the vocabulary` (the engine bug of section 7). The only number it reached is 32K plain run 1: 84.81 tok/s.
- **Spec tok/s are confounded by acceptance:** committed/round differs between the builds because their logits are not identical. For example, int8 128K: 2.217 (ref) vs 2.452 (new).
- Single runs vary a lot at 128K (int8 new plain: 61.75 and 82.86).

## 4. Correctness

**Logit parity.** `m73_parity.sh`: 128 positions after a prefill, decode kernel vs decode kernel. Logs: `final/parity_*`.

| case | mean KL | top-1 | max abs logit diff | greedy 128 tokens |
|---|---|---|---|---|
| 4096 F16, W1, split vs M7.2 | 0.000064 | 128/128 | 0.6595 | first difference at token 91 |
| 32768 F16, W1, split vs M7.2 | 0.001367 | 127/128 | 2.0796 | identical |
| 32768 F16, W4, split vs M7.2 | 0.001367 | 127/128 | 2.0796 | identical |
| 32768 int8, W1, split vs M7.2 | 0.087303 | 118/128 | 13.4301 | first difference at token 20 |
| floor: M7.2, decode vs prefill kernel, 32K F16 | 0.105798 | 117/128 | 12.8349 | identical |
| floor: split S<=16 vs S<=30, 32K F16 | 0.001631 | 127/128 | 2.0873 | identical |
| floor: split S<=16 vs S<=30, 32K int8 | 0.123629 | 120/128 | 12.3509 | first difference at token 20 |

The split vs M7.2 difference is no larger than a summation-order change inside split-K itself (S16 vs S30). It is far below the M7.2 decode-vs-prefill floor at F16. int8 is order-sensitive in both comparisons.

**Needles.** --n 512, ctx 131600, v15 final batch:
- F16: 8 / 9. 128K/0.9 was missed: the answer was long reasoning without the tag. (128K/0.1 counts as found by the tool, but its answer text is reasoning as well.)
- auto: 8 found, then `window kernel: grid barrier timed out` at 128K/0.9. That came after "reset gave back 25 slot rows ... 198 -> 173", the reset / regrow path.
- A separate rerun of the 128K sequence (0.1, 0.5, 0.9) found 3 / 3 for both v15 and the M7.2 path, F16 and auto (`check16/`).
- So the two final-batch failures did not reproduce. I suspect the engine state after reset, but that is not proven.

**Tests on v15:** ctest 17 / 18, with only `gpu_cache` failing (`cache_vmm_regrow_cycles`, added by M7.4b, invalid first token 2147483647 in cycles 1 and 3). `window_` passes on v16 (4 / 4).

## 5. Short prompts

`m41_run` set, 12 prompts, 256 tokens. The M7.2 path is the same tree with `-DM73_SPLIT=0`, run in the same session. Logs: `final/short_*`.

| | plain mean | spec-adaptive mean | exact |
|---|---|---|---|
| v15 vs M7.2 path (12 prompts) | -1.45 % | -2.57 % | 12/12 |
| v15 vs headless run1 baseline (12 prompts) | -3.49 % | -3.12 % | |

The v15 plain mean is flattered by one outlier: chat_1 under the M7.2 path ran at 78.69 tok/s (about 101 in other sessions). The other 11 prompts are each -2.78 to -5.02 %.

3-prompt checks (chat_1, code_1, math_1, 2 runs, one session each):

| session | build | plain | spec |
|---|---|---|---|
| check16 | v12 vs refv15 | -0.25 % | -0.85 % |
| check16 | v15 vs refv15 | -3.26 % | -2.66 % |
| v16 | v12 vs refv16 | -0.27 % | -1.19 % |
| v16 | **v16 vs refv16** | **-1.02 %** | **-2.54 %** |

v16 recovers most of the plain loss (the n1 spills). The spec loss remains, probably from decode_window_n4 (159 spills vs 87 in v12) and the general non-attention slowdown. Gating split-K at a higher cell count would not help: short prompts already take the per-head path. The cost is the extra code in the persistent kernels.

## 6. The 32K F16 crash ("token id outside the vocabulary")

This is an engine bug in the reset / unretire / regrow path, not split-K. It was handed to M7.4b.
- 13 of 13 failures happened in the same engine state: slot path "reset gave back 11 rows -> 187", then 187 -> 177 -> 176. In that state the batched prefill's argmax returns 0x7fffffff.
- The M7.2 path (SPLIT=0) crashes the same way when forced into that state with `--cache-reserve 524`. Logs: `crash_build_m73_refv13_res*`.
- `cache_vmm_regrow_cycles` (M7.4b) reproduces it without the window kernel.

## 7. Open items

1. **No final run on v16.** The full ctest and benchmark on the combined tree run after M7.4c. Builds of the current shared tree fail `maavo_gpu_tests spec_` with "Memory access fault by GPU node-1 ... Page not present". This happens on both v16 and refv16; refv16 has split-K compiled out.
   - The frozen v15 binary passes 5 / 5 on the same machine at the same time.
   - Files changed since v15, apart from mine: `src/engine/engine.cpp`, `expert_cache.cpp/.h`, `prefill.cpp`, `src/gpu/vmm.h`, `tests/test_gpu_vmm.cpp` (M7.4b, 10:09-10:59).
   - Logs: `bench/results/m7.3/v16/test_spec_*`. The review attributes the fault to M7.4b's VMM changes, to be replaced in M7.4c.
   - v16 is checked only by: `window_` 4 / 4, the 3-prompt A/B (section 5), and static spill counts. Not measured on v16: ctest, parity, needles, depth, profile.
2. The 0.3 ms attention target is missed: about 0.42 ms (F16) and 0.38 ms (int8).
3. Spec-adaptive >= 120 tok/s at 32K is missed (int8: 114.09). F16 is not measured.
4. Non-attention phases are +4-5 % slower in v15 (spills / scratch in the persistent kernels); v16 not measured yet.
5. **Short prompts: spec about -2.5 % in v16** (3 prompts, -2.54 %; v12 -1.19 % in the same session). Analysis:
   - Short prompts take the per-head path, so the loss is code cost, not attention work.
   - Spec rounds run the N = 2..4 window kernels with the split code inlined. `decode_window_n4` has 159-160 VGPR spills against 87 in v12 and 75 without split-K.
   - Variants compiled for this (spill counts only, no GPU) all gave 159-160: hoisting nsel, clamping in the unit, chunking from the coherent nsel, and loading the cell counts once in `qsa_attn_split` and passing them down.
   - Only all-plain `nsel` loads with no clamp gave 87. That variant is incorrect: it is the stale scalar-cache read that broke the grid barrier in v12, and stale sel entries gave NaN after a KV regrow.
   - Ideas not tried: a separate N >= 2 kernel variant without the split code for windows whose tokens all have fewer than M73_THR cells (the host knows the positions); or reducing live state across the layer loop in `window_kernel`.
6. Debug code left in, compiled out by default:
   - `M73_DBGREC` (kernel record after the partials);
   - `MAAVO_M73_DBG` (engine.cpp prints it before throwing "token id outside the vocabulary");
   - `M73_DIAG` (timing experiments that produce wrong results).
   Remove them, or keep them as documented switches.
7. The int8 KV results are summation-order sensitive (see the floor rows in section 4).

## 8. Files touched

Source:
- `src/kernels/hip/window_common.h`: split-K units, merge, plan, coherent `nsel`, `lds_sync`.
- `src/kernels/hip/window_params.h`: `apart`, `kAttnMaxUnits`, `kAttnDbgFloats`.
- `src/kernels/hip/decode_window.hip`, `src/kernels/hip/decode_mtp.hip`: the W_Q5 phase calls `qsa_attn_split`.
- `src/engine/engine.cpp`: allocates `apart`; debug helpers on the failure paths only.
- `cmake/maavo_gpu.cmake`: `MAAVO_HIP_DEFS` for A/B builds.
- `src/tools/long/main.cpp`: `--dump-win`, prof stamps, `--cache-thread`.

Scripts: `scripts/bench/m73_*.sh`. To run:
- `m73_final2.sh` for the final batch, with NEW / REF / S16 env.
- `m73_short3.sh` for the 3-prompt A/B.
- `m73_parity.sh NEW REF L W I8`.
- `m73_prof.sh NEW REF KV SUF`.

Results: `bench/results/m7.3/`; the final batch is in `final/`, the v16 checks in `v16/` and `short3_build_m73_*v16`.

Builds: `build_m73` (source = v16), `build_m73_ref` (`-DM73_SPLIT=0`), `build_m73_s16` (`-DM73_SMAX=16`). Frozen binaries are in `build_m73_v*` / `refv*` / `s16v*`.
