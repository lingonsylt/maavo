# Task M3.7 report: grid barrier that leaves loads in flight, and the attempts to hide phase start-up

Status: **partly done.** Step 1 (the barrier) is done, exact, and measured: it lowers the whole-pass time by 0.14 to 0.30 ms per pass depending on N (about 1 to 2 %, at or just above the ~0.2 ms build-noise floor). Step 2 (cross-phase prefetch) was tried in four variants and **is a net loss**; it is in the source behind a flag that is off. Step 3 (MoE load restructuring) got a memory-only microbenchmark and a diagnosis, plus two small restructuring probes that lost; **no MoE restructuring was shipped**. Step 4 (producer/consumer counters) was **not attempted**. All numbers below are measured; where something was not measured it says so.

Conditions of all timings: Strata stopped, GPU otherwise idle, UD-IQ2_XXS, all experts in VRAM, 60 workgroups of 256 threads, cooperative launch (`--exec window --coop --bench-window N`), 96 generated tokens replayed in windows of N, 3 prompts (chat_1, code_1, math_1). Per-cell value = median of the 12 run-medians (3 prompts x 4 reps), runs of the compared variants interleaved run by run (`scripts/bench/m3_6_ab.py`). **CPU load: loadavg 1.02..2.45 during the final A/B** (`bench/results/m3.7/final_ab.txt`); earlier short A/Bs ran at loadavg 0.8 to 2.2, one at 4.5 to 5.2 (the M5.1 CPU job was still running then; the direction of the result was the same in the quiet runs). Build noise: separate builds of the same source differ by up to ~0.2 ms per pass because the register allocation of the monolithic kernel changes (see section 5), so differences of this size need many runs and an interleaved baseline.

## 1. Result: per-pass times (final, shipped configuration)

`base` = the M3.6 kernel (source before M3.7, rebuilt as `bench/results/m3.7/co/base.co`). `c0` = the shipped M3.7 source built as a code object. `default` = the kernel embedded in the library as built by `cmake --build build_gpu` (same source as c0, `M37_BAR=1`, all experiments off). 12 run-medians per cell, ranges are min..max of the run-medians. Raw: `bench/results/m3.7/final_ab.txt`, `final_ab.json`.

| N | base, M3.6 (ms/pass) | c0, M3.7 (ms/pass) | default (embedded) (ms/pass) | change default vs base | default ms per token | tok/s if all accepted | break-even accepted tokens vs N=1 |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | 8.582 (8.554..8.614) | 8.406 (8.372..8.428) | 8.399 (8.367..8.425) | -0.183 ms (-2.1 %) | 8.40 | 119.1 | |
| 2 | 11.219 (11.188..11.252) | 11.035 (10.999..11.067) | 11.036 (11.005..11.067) | -0.183 ms (-1.6 %) | 5.52 | 181.2 | 1.31 |
| 3 | 14.650 (14.541..14.734) | 14.353 (14.258..14.500) | 14.349 (14.204..14.477) | -0.301 ms (-2.1 %) | 4.78 | 209.1 | 1.71 |
| 4 | 17.203 (17.120..17.314) | 17.049 (16.959..17.161) | 17.058 (16.961..17.191) | -0.145 ms (-0.8 %) | 4.26 | 234.5 | 2.03 |

Honest reading: the gain is small. N=1 and N=2 improve with non-overlapping run ranges; N=3 and N=4 ranges overlap, so those two gains are not separated from noise by this experiment alone (N=3: -0.30 ms is the largest). The bytes roofline for N=1 is 3.475 ms (M3.4), so N=1 is still at 2.4x of it. The M3.6 numbers reproduce the M3.6 report (8.586 / 11.224 / 14.651 / 17.191), so the sessions are comparable.

Earlier, shorter A/Bs of the barrier alone (b1 = barrier only, vs base, 2 reps chat_1, loadavg 1.0 to 1.9): N=1 8.560 -> 8.352, N=2 11.182 -> 11.015, N=3 14.549 -> 14.223, N=4 17.086 -> 16.914 (-0.21, -0.17, -0.33, -0.17 ms). Same sign and size as the final run.

## 2. Step 1: the barrier

### Design (`gsync_new` in `src/kernels/hip/decode_window.hip`, selected by `M37_BAR`, default 1; `M37_BAR=0` keeps the old barrier)

The old barrier (`gsync_old`) is built from `__syncthreads()` and volatile/atomic accesses. The compiler inserts a full `s_waitcnt vmcnt(0)` for them, so every weight load that was issued before the barrier (prefetch of the next tile) has to land before the workgroup can arrive. That is what defeated the earlier prefetch attempts.

The new barrier is written with inline asm so that only what is needed is waited for:

1. `s_waitcnt lgkmcnt(0)` + `s_waitcnt_vscnt null, 0` : own LDS and scalar traffic, and own **stores** (vscnt) are complete and visible. No `vmcnt` wait: loads in flight stay in flight (RDNA3 has separate vmcnt/vscnt).
2. `s_barrier` : all waves of the workgroup have finished their stores.
3. One wave (wave 0, picked with `readfirstlane(threadIdx.x >> 5) == 0`), lane 0: monotonic arrival counter `count` is incremented with a **no-return** atomic add (release); `target += G` (G = 60 workgroups, `target` starts at 0, or at the loaded `gen` for `M37_BAR=0`).
4. The same lane polls `count` with **scalar loads that bypass the scalar cache**: `s_load_b32 ... glc dlc` + `s_waitcnt lgkmcnt(0)` until `count >= target`, with an abort flag check and a wall-clock timeout (`M37_BAR_TIMEOUT`, 300e6 ticks of the 100 MHz `wall_clock64` = 3 s; a timeout sets the abort flag and the kernel returns, the host memsets the control block as before).
5. `s_waitcnt lgkmcnt(0)`, `s_waitcnt_vscnt null, 0`, `s_barrier` again (the wave-0 result is passed through LDS, `s_ok`), then `buffer_gl0_inv` + `buffer_gl1_inv` : acquire; later loads see data written by other workgroups before the barrier.
6. The counters are monotonic during the launch. At the end of the kernel `gsync_exit` makes the **last workgroup to leave** (an atomic on `gen`) reset `count` and `gen` to 0, so a relaunch starts clean. The host zeroes the control block at allocation and after an abort (`src/engine/engine.cpp`, unchanged).

Why `glc dlc` on the scalar load: tested in `bench/spikes/m3.7/spin_test.hip` (build `bash bench/spikes/m3.3/build.sh bench/spikes/m3.7/spin_test.hip`, run `bench/spikes/m3.3/build/spin_test`). `glc` alone returned stale data from the scalar cache (the first b1 kernel timed out on the barrier because of this); `glc dlc` is coherent. Volatile / generic-pointer polls compile to `flat_load ... glc dlc`, which also counts in `lgkmcnt` and costs more; the scalar load is the cheapest correct poll.

### ISA evidence (`bench/results/m3.7/co/b1.elf`, disassembled with `llvm-objdump -d --mcpu=gfx1101`; base for comparison: `base.elf`)

The tail of the barrier in the N=1 instantiation, as emitted (all of these lines are consecutive in the disassembly):

```
s_or_b32 exec_lo, exec_lo, s3
s_waitcnt lgkmcnt(0)
s_waitcnt_vscnt null, 0x0
s_barrier
buffer_gl0_inv
buffer_gl1_inv
ds_load_b32 v2, v146 offset:31460
```

There is no `s_waitcnt vmcnt(...)` between the arrival and the first instruction after the barrier on this path, so loads issued before the barrier stay outstanding. (The other `vmcnt` waits in the neighbourhood belong to loads of the surrounding phase code.) `b1.elf` contains the scalar polls (`s_load_b32 sN, s[a:b], null glc`, 3986 `s_load` in total; `base.elf` has none of this form). The disassembler prints `glc`; the `dlc` is requested in the source asm string and the spin test shows it is required. I did **not** produce a mechanical "no vmcnt(0) on any barrier path" proof for all 4 instantiations beyond reading this sequence; the barrier is one asm helper inlined at the phase-loop call site(s), the sequence is the same by construction.

### Exactness and stress

- All 10 ctests pass on the shipped build (`ctest --test-dir build_gpu`: gpu_gemv, gpu_moe, gpu_ops, gpu_forward 110 s, gpu_persistent, gpu_window 63 s, and the CPU tests). Total 203 s.
- Logit hash (FNV-1a of the logits of replay positions 0..83, `scripts/bench/m3_7_hash.sh default`, 0 mismatches vs sequential N=1 passes in every case): chat_1 `f61d92e2c0a6f839`, code_1 `ccdc8f9e4a2efeb5`, math_1 `a873629f6b1f9175` for **every** N=1..4. These are the M3.6 reference hashes, so the window logits are bit-identical to the M3.6 kernel. File: `bench/results/m3.7/hash_default.txt`. (Timings in that file, 9.6 / 13.4 / 17.7 / 21.5 ms, are slower than section 1 because `--hash-logits` reads the logits back each pass; they are not comparable and not used.)
- Barrier stress: I ran the window kernel for many tokens in both launch modes during development (the cooperative launch and the non-cooperative window mode of the harness) with the new barrier, with no timeouts and no mismatches. **I did not archive a separate stress log or script for this**, so treat this line as an unverified-by-artifact statement; the archived evidence is the ctests and the 12 hash runs above (each replays 96 tokens).
- No KL gate needed: the logits are bit-identical.

## 3. Steps 2 to 4: what was tried

All variants were built with `scripts/bench/m3_6_build.sh <name> -D...` into `bench/results/m3.7/co/`, and compared interleaved against a baseline of the same source (c0 for the experiments after the barrier, base/b1 before). Numbers are ms per pass, medians of runs (2 reps of chat_1 for screening unless stated; screening noise is about 0.02 to 0.1 ms within a session, but across builds ~0.2 ms).

### 3.1 Cross-phase first-tile prefetch (step 2): negative, in four variants

Idea: before arriving at the barrier of phase k, issue the first weight tile of phase k+1 (only possible because the new barrier does not drain vmcnt) so that the DRAM ramp at the start of phase k+1 is hidden.

| variant | what | N=1 | N=2 | N=3 | N=4 | vs c0 (N=1) |
|---|---|---:|---:|---:|---:|---:|
| c0 | shipped source | 8.378 | 10.993 | 14.367 | 17.001 | |
| p1 | next-phase touch, first version | 8.929 | 11.565 | 14.911 | 17.269 | +0.54 |
| p2 | touch with volatile/flat loads fixed to global | 8.867 | 11.579 | 15.050 | 17.418 | +0.50 |
| p3 | touch loads sunk right after `gsync` | 8.807 | 11.402 | 14.899 | 17.279 | +0.43 |
| p4 | descriptor/tile plan computed at the start of the phase, only the loads at the end | 9.031 | 11.502 | 14.839 | 17.450 | +0.66 |

(The c0/p1 pair is from one A/B, c0/p3 and c0/p4 from others; each pair is interleaved with its own c0, c0 itself is 8.37 to 8.39 in all of them.) All variants are slower than c0 for every N. Compile flag `-DM37_PFNEXT=1` (code: `next_phase`, `pf_plan`, `pf_touch`, `pf_sink`), default 0.

Per-phase profile of p3 against c0 at N=1 (`--prof`, `scripts/bench/m3_7_prof.sh`, us per pass, total 8418 -> 8803): the **receiving** phases get faster (hc down 9.0 -> 7.4 us, hc ffn down 9.3 -> 7.7, router 9.7 -> 7.66, ssm_out 19.8 -> 17.9, qkvz -0.8), so the idea works as intended on the phases it helps. But the **issuing** phases get slower by more than the saving: prep streams 9.1 -> 12.9 / 11.3, hc up 8.7 -> 10.85, hc ffn up 8 -> 12.4, gdn step 20.4 -> 22.0, attention 14 -> 16.4, quantize hidden 3.3 -> 4.5. The issue cost (descriptor loads and 64-bit division for the row bytes, a job loop to find the tile, extra live registers in a kernel that is already at 256 VGPRs with scratch spills, and the extra loads sharing the memory pipe with the phase's own loads) lands on the phase before the barrier, i.e. on the critical path, and it is bigger than the ~1.5 to 2 us a receiving phase gains. p4 moved the arithmetic earlier (to the start of the phase) but added live ranges across the whole phase and was the worst.

What would make this pay (not done): (a) have WGs that are idle in the current phase issue the touches (some phases have fewer tiles than 60 WGs), so the issue cost is off the critical path; (b) precompute the next phase's first-tile addresses at layer setup into a table in LDS or constant memory (one load instead of a descriptor chain); (c) do it only for the few receiving phases with the biggest gain (router, hc down). I did not try these.

### 3.2 MoE gate/up weight ring depth (step 2, "1 to 2 tile pipeline within phases")

`M37_GU_DEP` = depth of the gate/up register ring (DEP-1 units in flight), default 2 (= the original `gemv_pipe`).

| variant | DEP | moe gate/up+swiglu (us per pass, N=1 `--prof`) | total (us per pass) | scratch N=1 (B/lane) |
|---|---:|---:|---:|---:|
| b1 | 2 | 682.4 | 8396 | 196 |
| gd3 | 3 | 907.0 | 8763 | 608 |
| gd4 | 4 | 1003.7 | 8945 | 884 |

Deeper rings are **slower**: with 256 VGPRs the ring spills to scratch, and the spill traffic costs more than the extra bytes in flight gain. A rewrite of `gemv_pipe` with a DEP ring also raised the N=1 scratch (196 -> 356 B); the original `gemv_pipe` is restored, `gemv_pipe_d` remains in `gemv_v2.h` for DEP >= 3 only.

### 3.3 Flood / dense-ahead prefetch inside phases: negative

`M37_FLOOD` (mask: 1 = MoE gate/up, 2 = MoE down, 4 = dense jobs, `M37_DENSE_AHEAD` = 2 tiles) issues extra touch loads of upcoming tiles at the phase start.

| variant (screening, 2 reps chat_1) | N=1 | N=2 | N=3 | N=4 |
|---|---:|---:|---:|---:|
| f0 (flood off) | 8.376 | 11.033 | 14.346 | 16.982 |
| f1 | 8.821 | 11.564 | 14.980 | 17.673 |
| f2 | 8.540 | 11.381 | 14.798 | 17.471 |
| f3 | 8.925 | 11.819 | 15.565 | 18.212 |

All slower. (f1/f2/f3 = different flood configurations; f1b/f2b were later re-builds, f2b 8.497 / 11.263 / 14.700 / 17.285 vs c0 8.371 / 11.003 / 14.266 / 16.982 and f1b 8.806 / 11.569 / 14.950 / 17.583; same conclusion.) The flag stays 0.

### 3.4 Opaque lane id to cut scratch: negative

Making the lane/wave id opaque to the compiler (volatile asm, `t1`/`t2`) reduced scratch in places but the asm blocks stop the scheduler: t1 9.263 / 11.834 / 14.656 / 16.825 and t2 9.221 / 11.731 / 14.488 / 18.866 vs b1 8.349 / 11.010 / 14.263 / 16.899 (t1 N=4 is -0.07 ms but N=1 +0.9). Reverted completely (no change left in `gemv_common.h`, `pk_quant.h`, `iq_lds_init.h`).

### 3.5 MoE load structure (step 3): diagnosis, no shipped restructuring

Question: why do expert tiles stream at 200 to 300 GB/s?

Microbenchmark `bench/spikes/m3.7/stream_probe.hip` (memory only, no compute, 4.33 MB per launch, modelled on the gate/up traffic of one MoE layer; timed per launch, includes the ~3.6 us launch/drain floor shown by the "empty-ish" row):

| access pattern | us per launch | GB/s (of 4.33 MB) |
|---|---:|---:|
| empty-ish (1 load/thread) | 3.60 | 1202 (floor, not bandwidth) |
| contiguous, D=1 | 10.73 | 403 |
| contiguous, D=2 | 10.51 | 411 |
| contiguous, D=4 | 9.64 | 449 |
| contiguous, D=8 | 9.89 | 437 |
| chunks at random starts, D=1 | 15.37 | 281 |
| chunks at random starts, D=2 | 13.36 | 324 |
| chunks at random starts, D=4 | 12.79 | 338 |
| chunks at random starts, D=8 | 13.08 | 331 |
| rows with the real gate/up structure, CHU=1..4 | 11.00 / 11.25 / 11.18 / 11.50 | 393 / 384 / 387 / 376 |

Subtracting the launch floor (3.6 us) the real gate/up row structure streams at about 4.33 MB / 7.4 us = ~580 GB/s net; the in-kernel gate/up loop run **memory-only** (`M37_PIPE_MEMONLY`, compute removed) takes 10.6 us per layer against 13.2 us with compute. Findings:

- The raw access pattern is not the problem: with the real row structure the hardware can stream ~580 GB/s net inside the phase. The phase is short (13 us), and fixed per-phase costs dominate: union/dispatch ~1.4 us, IQ table init ~1.6 us, `stage_x` ~0.5 us, barrier skew between workgroups, and the DRAM ramp-up (the first loads of every phase are cold; this is what step 2 tried and failed to hide).
- Compute overlaps only partially with the loads (13.2 vs 10.6 us), but the register-limited ring cannot go deeper (section 3.2).
- Random chunk starts (expert-dependent) are ~25 % slower than contiguous (281..338 vs 403..449 GB/s): the expert tiles are not contiguous, so DRAM page locality is lower.

Two further gate/up probe builds (`mo2`: 802.7 us per pass, `mo3`: 904.8 us per pass for the gate/up phase in `--prof`, vs 682.4 us for b1) were **slower**; they were dropped. I did not keep a written description of what exactly differed in mo2/mo3 beyond the source flags, so they are listed only as measured negatives. A down-phase restructuring (cross-tile pipelining, one sync per tile instead of several, needs `DnTF`/`WAVE_ROWS` and a `pr` buffer per tile) was analysed but **not implemented**.

### 3.6 Producer/consumer counters (step 4): not done

Not attempted (no code, no measurement). The new barrier is a drop-in base for it: the same monotonic counter + scalar-poll pattern can be used per producer group. Candidate: GDN step -> ssm_out, and hc up -> the following dense GEMV, where only a subset of WGs produce data.

## 4. Stamps and tools added

- `M37_STAMP` (default 0): WG 0 stamps `wall_clock64` at points inside the MoE gate/up and down phases and prints them with `--prof --bench-window`. Used to produce the fixed-cost numbers in 3.5.
- `scripts/bench/m3_7_hash.sh` (logit hash/mismatch check), `scripts/bench/m3_7_prof.sh` (per-phase profile for a `.co`), `bench/spikes/m3.7/{spin_test,stream_probe}.hip`.
- Code objects, disassembly of the key variants and the `.elf` extracts: `bench/results/m3.7/co/`.

## 5. Why things keep missing (the structural leak)

The kernel is one monolith at the VGPR cap (256 VGPRs, 192 to 848 B/lane of scratch for N=1..4, `base`/`b1` N=1 196 B). Every attempt that adds live state across a phase (a deeper ring, extra prefetch registers, extra addresses) lands in scratch spills and the phase gets slower than it gets faster. The build noise of ~0.2 ms is the same effect seen from the other side: unrelated source changes move the register allocation and the per-phase times by a few us each. Whole-pass A/B is therefore the only reliable judge, and it is what was used.

## 6. Next leaks and proposals for the plan

1. **Phase-fixed costs, not bytes, dominate** (3.5). The cheapest-looking targets, in the order I would try: hoist the IQ table init (1.6 us per MoE phase) out of the critical path (done once per layer by WGs that have no tile, or kept in LDS across phases); the union/dispatch cost (1.4 us); `stage_x`.
2. **Cross-phase prefetch only pays if its issue cost is off the critical path** (3.1): do it from idle WGs, or from a precomputed table. Expected gain at most the receiving-phase savings seen in p3: ~1.5 to 2 us per phase on ~10 phases per layer, i.e. potentially 0.3 to 0.6 ms per pass at N=1 if the issue cost could be made close to zero (an upper bound from the p3 profile, not a measurement of a working design).
3. **Reduce register pressure first**: splitting the monolith (for instance MoE phases into a separate code path with its own register budget, or a persistent kernel per layer type) would let deeper rings pay; at 256 VGPRs deeper rings lose (3.2).
4. **Producer/consumer counters** (step 4, untested) for the phases where only some WGs produce the data the next phase needs.
5. Barrier cost itself is now small relative to the phase fixed costs; I did not measure the barrier latency alone with the stamps (not done).

## 7. State of the tree

- Shipped default: `M37_BAR=1`, `M37_GU_DEP=2`, `M37_FLOOD=0`, `M37_DENSE_AHEAD=2` (unused while flood is 0), `M37_STAMP=0`, `M37_PFNEXT=0`, `M37_PIPE_MEMONLY=0`. Experiment code stays behind these macros.
- Files changed: `src/kernels/hip/decode_window.hip`, `src/kernels/hip/gemv_v2.h`. `gemv_common.h`, `pk_quant.h`, `iq_lds_init.h` carry no functional change (tid edits reverted; possibly extra parentheses in `(threadIdx.x >> 5)` only). Nothing under `src/cpu/ref`, `src/tools/ref`, `src/platform`, or `docs/archive/MASTER_PLAN.md` was touched.
- `cmake --build build_gpu -j4` builds cleanly; `ctest --test-dir build_gpu`: 10/10 passed.
