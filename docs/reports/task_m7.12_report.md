# Task M7.12 report: idle-workgroup prefetch

**Result: nothing kept. The kernel sources are back at HEAD `9725b2c`.** The ceiling is large (1.7 to 1.9 ms per pass if every candidate phase started fully hot), and the prefetch works where it is aimed: the receiving phase gets faster. But the prefetch slows the phase that issues it, and no whole-pass A/B shows a gain. Every variant was equal to HEAD or slower, by 0.0 to +4.7 ms per pass at N=1 and N=3. The keep bar is -0.2 ms.

Tree: HEAD `9725b2c` plus uncommitted changes (section 9). Build dirs `build_m712` (final tree) and `build_m712_head` (`git archive HEAD`, the HEAD side of `quick.sh`). Both can be deleted. Nothing was committed and `docs/archive/MASTER_PLAN.md` was not touched. Every GPU command went through `scripts/gpu_run.sh` (`quick.sh` takes the lock itself). `scripts/memcheck.sh` never warned: MemAvailable was 22.8 to 23.2 GB and swap used about 8.7 to 9.0 GB at every lock. No "grid barrier timed out" occurred.

## 1. Ceiling (step 1)

Method: the M3.8 `phase_bench` harness (`maavo-run --phase-bench`), UD-IQ4_XS, 300 repetitions per cell, median per repetition, 60 WGs, barrier included. Script `scripts/bench/m712_ceiling.sh`, table `scripts/bench/m712_ceiling.py`. Raw: `bench/results/m7.12/ceiling/`.

- **cold:** the layer rotates every repetition, so the weights come from DRAM.
- **flush:** cold plus 256 MiB streamed through the caches first.
- **hot:** the same layer every repetition.
- **Ceiling:** (cold - hot) x instances per pass. It is an upper bound. Hot also has the weights in L0/L1 and L2, while a prefetch can only warm L2 and the Infinity Cache.

The harness refused cache mode (`resident experts only`). I relaxed that check for the dense modes (section 9). MoE gate/up and down were not measured, and nothing prefetches them (the experts are known only after the router).

N=1:

| phase | count/pass | cold us | flush us | hot us | cold-hot us | ceiling us/pass |
|---|--:|--:|--:|--:|--:|--:|
| gdn qkvz+beta | 30 | 45.00 | 44.80 | 32.84 | 12.16 | 365 |
| gdn ssm_out | 30 | 18.96 | 18.72 | 11.00 | 7.96 | 239 |
| qsa q/k/v/idx | 10 | 44.96 | 44.76 | 26.64 | 18.32 | 183 |
| qsa o | 10 | 19.24 | 19.08 | 11.24 | 8.00 | 80 |
| hc down | 81 | 8.08 | 8.56 | 4.12 | 3.96 | 321 |
| hc up+mix | 81 | 8.32 | 8.48 | 4.96 | 3.36 | 272 |
| router | 40 | 9.80 | 10.24 | 3.04 | 6.76 | 270 |
| shared gate/up (T) | 40 | 8.00 | 8.12 | 4.28 | 3.72 | 149 |
| **total** | | | | | | **1879** |

N=3:

| phase | count/pass | cold us | flush us | hot us | cold-hot us | ceiling us/pass |
|---|--:|--:|--:|--:|--:|--:|
| gdn qkvz+beta | 30 | 73.44 | 73.92 | 61.92 | 11.52 | 346 |
| gdn ssm_out | 30 | 44.24 | 59.72 | 36.56 | 7.68 | 230 |
| qsa q/k/v/idx | 10 | 62.00 | 63.92 | 43.68 | 18.32 | 183 |
| qsa o | 10 | 43.44 | 58.76 | 36.32 | 7.12 | 71 |
| hc down | 81 | 14.56 | 27.08 | 11.80 | 2.76 | 224 |
| hc up+mix | 81 | 12.08 | 14.32 | 8.44 | 3.64 | 295 |
| router | 40 | 12.96 | 22.44 | 6.88 | 6.08 | 243 |
| shared gate/up (T) | 40 | 9.96 | 10.52 | 6.84 | 3.12 | 125 |
| **total** | | | | | | **1717** |

The N=3 cold and flush columns disagree for hc down, ssm_out, qsa o and router (cold 14.6, flush 27.1 for hc down). The cause is unknown. I use cold for the ceiling.

**The ceiling is above 0.2 ms by a wide margin, so I went on.** It is not reachable in full, because it needs idle WGs in the phase before. Idle windows from the M7.8 census (`bench/results/m7.8/table_final.md`, N=1, 4K):

| phase before | busy WGs of 60 | idle window (work med / max us) | what follows |
|---|---|---|---|
| A0 prep streams (hc attn / ffn) | 16 at N<=3, 8 at N=4 | 2.2 / 5.3 (attn), 1.1 / 4.2 (ffn) | hc down |
| hc down | 33 | 7.9 / 8.5 | hc up |
| **GDN step** | 32 | 13.2 / 20.5 (N=1), 26.7 / 27.3 (N=3) | ssm_out; then hc ffn, router |
| router | 32 | 7.2 / 9.3 | T phase, shared gate/up |
| top-k blocks | ntok | 0.7 / 10.3 | attention, then o |
| QSA attention at 4K | none (min 42.8, max 43.2) | none | o |

- QSA attention has no idle WGs at 4K, because the split-K path is on.
- The qkvz and the QSA q/k/v/idx phases (the largest ceilings, 548 us) follow hc up and are preceded only by short A0/A1 windows (2 to 8 us). That is less than a 17 MB matrix needs even at full bandwidth, so they cannot be prefetched meaningfully. I did not build that variant. The M3.7 first-tile touch (inside the issuing WGs) measured -0.8 us for qkvz.
- The top-k to `o` candidate is capped at 80 us per pass (qsa o ceiling), below the keep bar on its own. I did not build it.

## 2. What was built (not kept)

All of it is in `docs/reports/task_m7.12_tried.patch` (against `9725b2c`, `git apply`-able). Every switch lives only in that patch; none is in the tree.

- `pf712`: a chunked touch loop. It issues plain `global_load_dword` loads, one per 128-byte line, 4 per thread in flight per chunk, and sinks them with an `asm volatile` consumer. The M3.6 loads were `volatile`.
- Each wave stops issuing when `wall_clock64()` passes its budget, `M712_BUDGET` ticks (10 ns each) after the WG found out it has no work. Idle WGs therefore arrive at the barrier before the busy ones.
- `M712_START`: a delayed start (`s_sleep`), so the touches avoid the GDN step's state loads.
- `pf712s`: a scalar-load variant. It uses `s_load_b32` per line, 8 or 16 per wave per round, so the touches do not use the vector memory pipe of the WGP.
- `M712_HIT`: a diagnostic with the same instruction traffic on 128 KB that stays in L2.
- `M712_PF` is a bit mask of targets:

| bit | idle WGs of | touch |
|---|---|---|
| 1 | A0 (attn, ffn) | hc down |
| 2 | A1 (attn, ffn) | hc up |
| 4 | GDN step | ssm_out |
| 8 | GDN step | hc ffn down and up, router |
| 16 | router | shared gate/up |

M712_PF=0 compiled to the HEAD code (identical code objects).

Static resources: every variant stayed at VGPR 256, LDS 31472 B. Scratch bytes per lane for n1/n2/n3/n4/ns1/ns2/ns3/ns4 were HEAD 712/968/852/432/240/856/740/332. PF=4 and the scalar variants were 712/968/856/432/240/856/740/332. The vector PF=31 variant was 856/968/848/432/240/856/764/336 (n1 +144 B). No spill problem except that one.

## 3. Per-phase effect (census, `--prof`, N=1, 4K)

These are per-phase critical-path sums, us per pass. Raw: `bench/results/m7.12/prof_*_n1.log`, script `scripts/bench/m712_prof.sh`. Each is one process, single run.

| variant (PF=4 = ssm_out from the GDN step) | step us/pass | ssm_out us/pass | sum | vs base |
|---|--:|--:|--:|--:|
| base | 650.9 | 783.5 | 1434.4 | |
| s4a: scalar, 16 loads, start 0, budget 10 us | 723.5 | 620.4 | 1343.9 | -90.5 |
| s4b: same, start 5 us (polling `wall_clock64` while waiting) | 1253.6 | 507.7 | 1761.3 | +326.9 |
| s4c: scalar, 8 loads, start 0, budget 15 us | 692.0 | 612.9 | 1304.9 | **-129.5** |
| s4d: scalar, 16, start 3 us, budget 8 us | 737.4 | 639.8 | 1377.2 | -57.2 |
| s4e: scalar, 16, start 5 us, budget 6 us | 686.8 | 643.8 | 1330.6 | -103.8 |
| s4f: scalar, 16, start 0, budget 5 us | 678.6 | 681.9 | 1360.5 | -73.9 |
| s4g: scalar, 16, start 5 us, budget 3 us | 681.3 | 703.2 | 1384.5 | -49.9 |
| h4: s4e with L2-hit-only touches (no DRAM) | 694.7 | 751.0 | 1445.7 | +11.3 |
| p4e: vector loads, start 5 us, budget 6 us | 894.8 | 597.5 | 1492.3 | +57.9 |

What this shows:
- **The prefetch works on the receiving phase.** ssm_out work median drops from 22.7 us to 13.8 to 18 us (the ceiling is 8 us per phase). That is real MALL/L2 warming.
- **It costs the issuing phase.** The busy WGs of the step take 1.4 to 3 us longer (max 21.2 us to 22.4 to 24 us). The step is a latency chain, and its busy WGs share a WGP with an idle WG (WG i and i+30; M7.10's four slow WGs 0, 1, 30, 31 fit that pairing).
- **The `h4` diagnostic** puts the same scalar traffic on L2-resident lines. It still slows the busy WGs, by about 1.4 us at max, so part of the interference is the instruction traffic and part is DRAM.
- **Vector touches cost more** than scalar ones: p4e's step is +8 us at max.
- **s4b was a bug.** The start delay polled `wall_clock64()` in a tight loop. Every read is a scalar memory request that competes with the barrier polls. The first vector variant (p4b) also slept in every idle phase (A0, A1, router) that had no target (hc attn prep streams 33 us, hc attn down 29 us). I fixed both before s4d to s4g.
- **Best census gain is s4c at 0.13 ms.** Even if it were fully real, it would be below the 0.2 ms bar. I did not A/B s4c at the pass level.

## 4. Whole-pass A/B (interleaved, same tree, 3 processes per variant, 4K)

Tool `scripts/bench/m78_ab.py`, baseline = the same source with `M712_PF=0` as a code object. Median ms per pass (min..max); positive = slower. Raw: `bench/results/m7.12/ab_s1..s4.json`. The keep bar is -0.2 ms.

| session | variant | what | N=1 delta | N=3 delta |
|---|---|---|--:|--:|
| 1 | p4 | vector, ssm_out, budget 6 us | +0.568 | +0.605 |
| 1 | p31 | vector, all targets | +0.862 | +1.544 |
| 2 | p4 | the same, after the target refactor | +0.267 | +0.273 |
| 2 | p4a | vector, ssm_out, budget 1.5 us | +0.149 | +0.234 |
| 2 | p4b | vector, start 5 us, sleep in every idle phase (bug above) | +4.694 | +3.442 |
| 3 | t4 | scalar, ssm_out, start 5 us, budget 6 us (the s4e setting) | +0.016 | -0.022 |
| 3 | t12 | scalar, ssm_out + hc ffn down/up + router (GDN step) | +0.109 | +0.024 |
| 3 | t31 | scalar, all targets | +0.300 | +0.651 |
| 4 | t1 | scalar, A0 idle, hc down | +0.610 | +0.165 |
| 4 | t2 | scalar, A1 idle, hc up | +0.133 | +0.006 |
| 4 | t16 | scalar, router idle, shared gate/up | +0.128 | +0.105 |

Notes:
- Base runs at 9.80 to 9.93 ms (N=1) and 16.64 to 16.75 ms (N=3) across sessions.
- Single processes of t12 (N=3: 24.124) and t31 (N=1: 13.286) had one outlier each. The base runs of those sessions had none. No barrier timeout. The cause is unknown; I did not investigate.
- The "ssm_out" census gain of about 0.10 ms (s4e) does not show up in the whole pass.

Best attempt (t4), all N and both depths, `bench/results/m7.12/ab_final.txt`:

| depth | N | base | t4 | delta |
|---|---|--:|--:|--:|
| 4K | 1 | 9.856 | 9.956 | +0.107 |
| 4K | 2 | 13.373 | 13.456 | +0.088 |
| 4K | 3 | 16.634 | 16.648 | +0.056 |
| 4K | 4 | 18.766 | 18.826 | +0.089 |
| 32K | 1 | 10.205 | 10.286 | +0.075 |
| 32K | 2 | 13.925 | 13.964 | +0.035 |
| 32K | 3 | 17.370 | 17.375 | +0.009 |
| 32K | 4 | 19.700 | 19.784 | +0.084 |

Not one cell is faster. The A/B noise is about +-0.1 ms, so these are "no gain", not a proven loss.

## 5. quick.sh, HEAD build and final build, same session

`scripts/bench/quick.sh build_m712_head m712_head` then `scripts/bench/quick.sh build_m712 m712` (logs `bench/results/quick/m712_head`, `bench/results/quick/m712`). The kernels are identical (the final tree changes only a harness check in `engine.cpp`), so the differences are noise.

| prompt | HEAD plain | HEAD spec | HEAD tok/round | final plain | final spec | final tok/round |
|---|--:|--:|--:|--:|--:|--:|
| chat_1 | 106.59 | 141.53 | 2.082 | 106.20 | 141.00 | 2.116 |
| code_1 | 106.16 | 130.16 | 2.297 | 105.66 | 128.68 | 2.237 |
| math_1 | 107.14 | 170.83 | 3.168 | 106.50 | 166.85 | 2.982 |
| median | 106.59 | 141.53 | | 106.20 | 141.00 | |

- Prefill L=16384: 2924.4 (HEAD) and 3049.6 (final) tok/s. L=32768: 3012.3 and 2998.7 tok/s (1 run each).
- Decode at depth 32768: plain 92.07 (HEAD) and 87.14 (final), spec 119.50 and 116.94 tok/s.
- The 32K plain difference (5%) is larger than I expected from identical kernels. I did not find the cause. The 4K plain figures agree within 0.5%.
- All exactness checks passed on both (spec == plain, restored depth runs == first run).

## 6. Correctness

- **Logit hashes (final build, default kernel; `scripts/bench/m78_hash.sh`, `hash_final.txt`):** chat_1 `5b976da7017bb9f0`, code_1 `ff28d659f8b13e12`, math_1 `0a8fc3e6633f3be6`, identical at N=1..4. These are the M7.8 and M7.9 values. The mismatch counts (0, 1, 2) are the HEAD counts.
- **Best variant:** t4 was hashed on chat_1 at N=1 and N=3 (`hash_t4.txt`) and equals the base. The other variants were not hashed. The touches discard their results through an asm sink, so no output can change.
- **KL gate (`bench/results/m7.12/kl.log`):** mean KLD 0.012322, top-1 97.5769% over 20470 positions. This is exactly the required value.
- **`ctest` on `build_m712`:**
  - chunk 1 (gemv, moe, ops, forward, persistent, window, prefill, sampling, backend): 9/9 passed, 100.2 s;
  - chunk 2 (spec, cache, spec_sampling): 3/3 passed;
  - CPU tests: 6/6 passed.
  - Logs `ctest_chunk1.log`, `ctest_chunk2.log`, `ctest_cpu.log`.

## 7. Tried and not kept (summary)

| attempt | result |
|---|---|
| vector touches from the idle GDN-step WGs to ssm_out (M3.6-style, plain loads, chunked, time-limited) | +0.15 to +0.57 ms at N=1, +0.23 to +0.61 at N=3 |
| the same with a delayed start | +4.7 ms (the sleep loop polled the clock; a bug, see section 3) |
| scalar touches (`s_load_b32`) to ssm_out | census -0.05 to -0.13 ms; A/B +0.016 / -0.022 (N=1/N=3), +0.01 to +0.11 over all N and depths |
| scalar touches of hc ffn down/up and router, from the GDN step, after ssm_out | +0.109 / +0.024 |
| hc down from the A0 idle WGs | +0.610 / +0.165 |
| hc up from the A1 idle WGs | +0.133 / +0.006 |
| shared gate/up from the router idle WGs | +0.128 / +0.105 |
| all targets | +0.300 / +0.651 (scalar), +0.862 / +1.544 (vector) |

Not built: qkvz and QSA q/k/v/idx prefetch from the A0/A1 idle WGs (the windows are too short); `o` prefetch from the top-k phase (ceiling 80 us per pass).

## 8. Why it does not pay, and what would be left

- A prefetch moves bytes, not time. The idle WGs share each WGP with a busy WG, and the busy phases are latency chains that slow by 1.4 to 3 us when they share the memory system with 9 MB of touches. That cost is about the size of what the receiving phase gains, and the pass time is flat.
- M3.7's first-tile touch lost for the mirror-image reason (the issuing WG was on the critical path). Here the issuer is a different WG, but on the same WGP.
- Open ideas, not tried:
  - Put the busy GDN step WGs on separate WGPs from the prefetching WGs. That needs a head-to-WG mapping that leaves some WGPs fully idle. 32 heads on 30 WGPs make that impossible without changing the number of WGs per head.
  - A hardware prefetch instruction. gfx11 has none that I know of; `s_prefetch_data` is gfx12. I did not check.
  - The s4c setting (8 scalar loads per round, start 0, budget 15 us) had the best census sum (-0.13 ms). It was not A/B'd, and its ceiling is below the bar.

## 9. Files

- Changed (kept): `src/engine/engine.cpp` (`Engine::phase_bench` now refuses cache mode only for the MoE modes GU, GQ and DN; the dense modes run in cache mode. A harness change; no effect on decode.)
- Reverted to HEAD: `src/kernels/hip/decode_window.hip`, `src/kernels/hip/window_common.h`. The experiment is in `docs/reports/task_m7.12_tried.patch`.
- New: `scripts/bench/m712_ceiling.sh`, `m712_ceiling.py` (ceiling), `m712_build.sh` (parallel code-object variants; the `M712_*` flags it was used with exist only in the patch), `m712_prof.sh` (per-phase census), `m712_final_a.sh` (hashes and KL), `docs/reports/task_m7.12_report.md`, `docs/reports/task_m7.12_tried.patch`.
- Results (gitignored): `bench/results/m7.12/`; the code objects in `co/` are about 3 MB each and can be deleted. Quick logs `bench/results/quick/m712_head`, `bench/results/quick/m712`.
- Not touched: `docs/archive/MASTER_PLAN.md`, `src/platform/*`.

## Summary

The ceiling is 1.88 ms (N=1) and 1.72 ms (N=3) per pass. Idle-WG prefetch warms the next phase as intended (ssm_out -5 to -9 us per layer). The cost lands on the busy WGs of the GDN step, and all 11 A/B variants were equal to HEAD or slower (best +0.016 / -0.022 ms at N=1 / N=3; the full 4K and 32K table for the best variant is all equal or slower). Nothing is kept. The final build equals HEAD (hashes, KL 0.012322 / 97.5769%, ctest 18/18). The only changed file is `src/engine/engine.cpp` (a phase_bench check), plus new scripts and the report and patch.
