# Task V3: expert misses and refills during decode

2026-12-23, UD-IQ4_XS, RX 7800 XT, base 854ce9c. Raw files: `bench/results/vp26/v3/` (below: `v3/`). Rules written before each experiment: `v3/RULES.md`. Log: `v3/NOTES.md`.

## 1. Result

**The refill copies cost about as much as the misses they repair.** Two changes make them cheaper. Both are off by default; the output does not change.

| Setting | Monitors (119 slots, 52 WGs), ms per round | Headless (185 slots, 60 WGs), ms per round |
|---|---|---|
| Base (verify + draft) | 20.15 | 17.49 |
| Refill copy with 8 workgroups instead of 64 | -0.518 [-0.647, -0.389] | -0.150 [-0.207, -0.094] |
| Admission margin 1 | -0.528 [-0.593, -0.462] | -0.127 [-0.196, -0.059] |
| **Both (recommended)** | **-0.766 [-0.904, -0.629]** | **-0.236 [-0.370, -0.102]** |

95% t intervals over process pairs, one pair per recorded session: 4 in monitors mode (`v3/cost/h2.analysis.txt`; s404 comes from the screening hold 1), 3 headless (`v3/cost/h3.analysis.txt`). The rule (at least 0.4 ms at 119 slots, interval excludes zero, headless not slower) is met by each change alone and by both.

Switch them on with `MAAVO_CACHE_REFILL_WGS=8 MAAVO_CACHE_ADMIT_MARGIN=1`, or `EngineOptions::cache_refill_wgs` / `cache_admit_margin`.

## 2. What a miss and a refill cost

Four agent sessions were recorded with token ids, routing and cache events (20K to 39K tokens of context, 10 requests each). `maavo-long --mode v3` (in the experiment patch) replays a session, so every arm evaluates the same windows with the same tokens. The argmax hash is the same in all arms of a session and mode.

To separate the two costs, refills were made to finish before each pass (S arms). Then the same number of dummy copies, into memory no kernel reads, ran beside the pass (G arms).

| Quantity | s303, 1215 windows (`cost/e1a.*`) | s404, 685 windows, reversed order (`cost/h1.*`) |
|---|---|---|
| Miss read over PCIe, ms per distinct missing expert: 110 / 150 / 185 slots against 119 | 0.059 / 0.045 / 0.043 | not run / 0.047 / 0.048 |
| Refill copies as today (64 workgroups), ms per copy | 0.0593 | 0.0563 |
| the same, ms per round | +1.67 [1.35, 2.06] | +2.22 [1.68, 2.85] |
| Refill copies with 8 workgroups, ms per copy | 0.0303 | 0.0253 |
| Refill copies by SDMA (dummy target), ms per copy | 0.0151 | 0.0107 |
| Normal operation minus "refills finished first", 119 slots, ms per round | +1.43 [1.10, 1.81] | +2.07 [1.46, 2.78] |
| the same at 185 slots | +0.56 [0.30, 0.88] | not run |

These intervals are block bootstraps over windows of one process pair, so they do not contain process-to-process noise. The one A/A pair differs by -0.026 [-0.068, +0.006] ms.

This settles the contradiction in the task. M7.21a's 0.058 ms per missed selection contains both costs, because misses cause refills. V2 saw the same effect from the draft side: the draft makes no progress while a 64-workgroup copy runs (`vp26/v2/NOTES.md`).

## 3. Choosing the settings

Width and margin, s404, one process per arm, paired per window against today's setting (`cost/h1.analysis.txt`):

| Arm | ms per round | Distinct misses | Refills per window (39.4 today) |
|---|---|---|---|
| 16 workgroups | -0.284 [-0.357, -0.220] | +0.0 | 39.4 |
| **8** | **-0.637 [-0.761, -0.530]** | +0.0 | 39.4 |
| 4 | -0.504 [-0.620, -0.399] | +0.2 | 39.4 |
| 2 | +0.505 [+0.424, +0.597] | +0.2 | 39.3 |
| 4 / 2 / 1 workgroups, four reads in flight per thread | -0.457 / +0.459 / +2.666 | +0.0 / +0.2 / +0.7 | 39.4 / 39.3 / 39.2 |
| Margin 1 | -0.548 [-0.684, -0.428] | +1.5 | 28.6 |
| 8 workgroups + margin 1 | -0.886 [-1.086, -0.708] | +1.5 | 28.6 |

The margin means: a missed expert replaces the weakest resident only if its score is higher by more than one current selection. The value 1 comes from the simulator; other values were not timed.

The simulator (`scripts/study/v3_cache_sim.cpp`) models the policy thread, copy stream, epoch rule and lending. On s101 and s303 it gives 55.1 and 46.8 missed selections per window (recorded 55.7 and 47.3) and 30.0 and 27.9 refills (30.0 and 28.0) (`sim/validate.txt`).

## 4. The five hypotheses

1. **Refills slow the pass: confirmed**, section 2.
2. **Admission: confirmed**, margin 1.
3. **Prefetch by token identity: rejected offline** (`sim/tokpred1.txt`, two sessions). On misses, the routing at the last occurrence of the same token has recall 0.27 and precision 0.13 to 0.15; the last three tokens, 0.15 to 0.17 and 0.23 to 0.24. A shader copy at 0.025 to 0.030 ms against a miss at about 0.045 needs a precision of about 0.6. Not built.
4. **Read-through: not examined.**
5. **Better eviction: no gain found** (`sim/sweep1.txt` to `sweep3.txt`, simulator only). Adding a second, shorter half-life saves at most 1% of the misses. Ranking all non-resident experts instead of the ones just used is worse (50.3 against 45.1 distinct misses). An oracle that knows the future reaches 4.2. Per-layer slot counts and a session profile were not simulated.

Audit points (V8):
- **Refills and the start of the draft.** Refills account for +0.13 ms [0.09, 0.19] of draft time per round at 119 slots on s303 and +0.16 [0.04, 0.31] on s404. This does not explain a constant of 0.42 ms.
- **No copies while a draft runs: not built.** The simulator gives +3.6% missed selections (limit 2%), and V2 shows the copies then hit the more expensive window.
- **Records of rejected drafts help.** Without them the simulator gives 48.1 instead of 45.1 distinct misses.
- **Missing seed profile of the MTP layer: not examined.**

## 5. SDMA refills: paper work only

Slot data by SDMA would save roughly another 0.015 ms per copy against 8 workgroups, or about 0.3 ms per round at 20 refills in monitors mode. That is an estimate from the dummy copies; no real refill has run by SDMA in this task.

What the sources say (`v3/ref/`, list in `SOURCES.txt`):
- LLVM AMDGPUUsage, "Memory Model GFX10-GFX11": the L0 and L1 caches are invalidated at a kernel start and by acquire fences. No L2 invalidate is listed there for a running kernel.
- ROCr `amd_blit_sdma.cpp` and `amd_gpu_agent.cpp` (develop branch; not compared with our 7.13 build): on gfx11 below minor version 5, each SDMA copy is preceded by a writeback and invalidate of GL2, GL1 and the L0 caches, and followed by a GL2 writeback.
- M. Olsak, amd-gfx, 2020-05-01, about gfx10: SDMA writes "bypass GL2 and at the same time they invalidate all cache lines they touch". I found no confirmation for gfx11. The kernel's `sdma_v6_0.c` could not be fetched (HTTP 429).

My reading (inference): slot data written by SDMA should be safe under the epoch rule, because no running kernel reads the slot between the invalidate and the publication. Table entries are different: a running kernel can reload a hot table line in that gap. The M4.1 version that failed wrote both by SDMA. So a new attempt must keep the table writes in the shader. M4.1c did not isolate the cause, so this is not proof.

The litmus test is `bench/sdma_litmus/sdma_litmus.hip`. It is compiled (`v3/bin/sdma_litmus`) and **has not been run**. Its reader loads slot numbers, not addresses, so a wrong value cannot cause a page fault. Two arms follow the refill protocol (SDMA and shader fill) and must show no wrong word. The other arms overwrite a slot or a table entry that a running kernel keeps reading; they show whether SDMA leaves stale lines.

## 6. Correctness

The cache never changes results; the switches only change which experts are resident and how a copy is launched. Slot reuse, the epoch rule and the shader table writes are untouched. Tests with the final build (`v3/gt.sh`, `v3/gt.log`, IQ2 model):

| Test | Settings | Result |
|---|---|---|
| `cache_spec_exact` (8 slots, 3 prompts, k = 2, 3, adaptive) | both switches on, table audit after every pass | 403 rounds, 0 mismatching runs, 4697 refills |
| `cache_miss_lane_bit_exact` (6 slots), variants 0 to 2 | switches off | 0 of 6952960 logits differ in each |
| the same, new variant 3 | both switches on | 0 of 6952960 logits differ, 685 refills (variant 0: 966) |

The table audit makes every refill finish before the next pass, so the first row never had a narrow copy running beside a pass. The reviewer ran `cache_spec_exact` without the audit: 405 rounds, 0 mismatching runs, 4708 refills (`r3/spec_noaudit.log`). On the merged build all 8 `cache_` tests pass with both switches and `MAAVO_SHELL_KERNELS=1`, with the audit (`merge/g1.out`) and without it (`merge/g2.out`: `cache_spec_exact` 402 rounds, 0 mismatching runs, 4696 refills).

In the timing holds, every arm of a session and mode gave the same argmax hash (`cost/h1.log`, `h2.log`, `h3.log`).

## 7. Not verified, and open points

- **Timing binary.** The timings come from `v3/bin/maavo-long-b`, which also contains the experiment code. The final diff removes that code; the final build was not timed.
- **Real server.** No server replay and no full ctest were run; both checks require the merged build. The replay uses greedy drafts, and its windows and draft lengths come from recorded sessions.
- **Miss rate.** The four sessions have 46 to 68 missed selections per window (s101, s303 recorded; s202, s404 from the simulator), the production sample about 92. The gain should grow with the number of refills, but that was not measured.
- **Restores after a prefill** keep the 64-workgroup copy. An untested switch that narrowed them too was removed at the merge.
- **Workgroup count changes the output.** The argmax hash of the same session differs between 52 and 60 workgroups, in the unchanged arm too (s303: `c93b0a714f592783` and `d4d00a7a0ed8e669`). Slot count and the new switches do not change it. I did not look for the cause and found no mention in the reports.

## 8. Files

- Engine: `src/engine/expert_cache.{h,cpp}`, `src/engine/engine.{h,cpp}`. Tests: `tests/test_gpu_cache.cpp` (new variant in `cache_miss_lane_bit_exact`), `tests/gpu_pool.h`.
- Study: `scripts/study/v3_*.py`, `scripts/study/v3_cache_sim.cpp`, `bench/sdma_litmus/`.
- Patches: `v3/patches/v3_final.patch` (this diff), `v3/patches/all_experiments.patch` (tracer, dummy copies, `--mode v3`, four-read copy kernel; against 854ce9c).
- Commands: `v3/cost/e1.sh` with the arms named in `v3/cost/e1a.log`; `v3/cost/h1.sh`; `v3/cost/h23.sh h2 52 119 s303:NWAB s202:BAWN s101:WNBA`; `v3/cost/h23.sh h3 60 185 s303:NBWA s404:ABNW s202:WANB`; all under `scripts/timing_run.sh`. Load during the holds: 1.1 to 2.8.
