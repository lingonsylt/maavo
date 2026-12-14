# Task M3.8 report: attribute, then balance and fuse

Date 2026-12-12. UD-IQ2_XXS all resident for the per-pass numbers, UD-IQ4_XS cache mode for the end-to-end run. Linux only. Nothing committed; `docs/archive/MASTER_PLAN.md` not touched.

## Summary

* **No change was kept. The shipped kernel is unchanged.** The default build reproduces the shipped logit hashes (N=1..4, three prompts, 0 mismatches) and passes all 12 ctests.
* **C1 (dense pipelining probe, `MAAVO_PIPE_DENSE_MAXN=1/2`)**: no gain at any N. Rejected.
* **C2 (balanced row partition and rows-per-wave changes for hc down, router, ssm_out/attention-o, shared gate/up, shared down)**: every variant is neutral or worse (+0.07 to +4.1 ms). Rejected. One wave owns whole rows, so splitting rows over more WGs does not shorten the critical path (section 4).
* **C3 (GQ fusion into the gate/up epilogue): not built.** Even a free fusion removes at most the GQ phase: 133 / 176 / 225 / 236 us per pass at N=1..4 (1.4 to 1.6% of the pass). That is at or below the 0.2 ms noise floor at N=1,2 and could pass at N=3,4 only if the epilogue cost nothing. The D5 probe shows the grouped tile order does not lose, so the layout is not what blocks it.
* **Targets are not met** (default build, interleaved, 12 run-medians per cell): N=1 8.462 ms (target 8.45, +0.012, inside the noise floor), N=2 11.165 (10.3, +0.865), N=3 14.260 (13.2, +1.060), N=4 16.899 (15.8, +1.099).
* **The attribution says where the remaining time is** (sections 2 and 3): MoE gate/up is compute/latency bound (cache-resident time is 88 to 92% of cold), not load bound; the dense-class growth with N is in the tile code, not the monolith; the hc "prep streams" phase costs 5 to 7 us more per instance in the real kernel than alone (0.42 to 0.57 ms per pass).
* IQ4_XS end-to-end: unchanged within run-to-run noise (section 7), as expected since no kernel changed.

## 1. GPU-free checks (done)

1. **Global-to-LDS load on gfx1101: not available.** `llvm-mc -mcpu=gfx1101`: `global_load_lds_dword` "instruction not supported on this GPU" (assembles for gfx942); `buffer_..._lds` also rejected; `__builtin_amdgcn_global_load_lds` fails for gfx1101 and gfx1201 ("needs target feature vmem-to-lds-load-insts") and compiles for gfx942. Option 5's LDS-landing ring cannot be built. (Scratch files in the session scratchpad `.../scratchpad/m38/`.)
2. **Occupancy and LDS.** `bench/results/m3.8/base_resource.txt`: 256 VGPRs, occupancy 5 waves/SIMD, scratch 208 / 840 / 728 / 284 B per lane (N=1..4), LDS 31472 B per WG. Device attributes: 30 WGPs (60 CUs), `sharedMemPerBlock` = `maxSharedMemoryPerMultiProcessor` = 65536, `regsPerMultiprocessor` 196608. The grid runs 2 WGs x 8 waves per WGP = 4 waves/SIMD; the register-limited maximum is 5 (a 10-wave WG, e.g. 320 threads, would fit at 5/SIMD with LDS <= 32 KB). The 32 KB per-WG LDS limit is the 64 KB per WGP shared by the two co-resident WGs.
3. **Tile audit** (`scripts/bench/m3_8_audit.py` -> `bench/results/m3.8/audit_tiles.md`), findings that add to or differ from the design text:
   * hc down has 260 rows in the file, so **33 tiles** (not 34; 272 is the `zb` stride).
   * shared gate/up (T): 128 tiles on 52..58 WGs = 3 rounds (ideal 2.2..2.5).
   * shared down (inside DN): 256 tiles = 5 rounds, 16 WGs in the last.
   * ssm_out / attention o: 256 tiles at N=1 (5 rounds, 16 WGs in the last), 128 tiles at N>=2 (3 rounds, 8 WGs in the last).
   * hc up 64 tiles = 2 rounds on 4 WGs; QSA attention 64 jobs at N=4; GDN step 32 of 60 WGs; router 32 of 60.
   * **MoE down: a wave takes experts w, w+8, ..., so a tile costs ceil(U/8) expert rounds**: wave efficiency U/(8 ceil(U/8)) = 1.00 / 0.81 / 0.71 / 0.83 for U = 8 / 13 / 17 / 20 (new leak, not in the design text).
   * Fused-GQ layout: 12 / 16 / 20 / 24 tile rounds against 9 / 14 / 19 / 22 at U = 8 / 13 / 17 / 20 (see D5).

## 2. Attribution

* `src/kernels/hip/phase_bench.hip` (code object `phase_bench`): loops one phase of the real window code (same `run_jobs`, `a2_phase`, `moe_gu_run`, `moe_dn_run`, M3.7 grid barrier) over the real engine buffers and weights; WG 0 stamps each repetition (same definition as `--prof`). Conditions: **cold** (rotate layers and expert windows), **flush** (cold + 256 MiB streamed through the caches before every repetition, untimed), **hot** (same layer every repetition). Code-object variants: `M38_LOADS_ONLY` (raw loads xor-folded, no arithmetic), `M38_ALIAS` (weight rows aliased to 8 rows: cache-resident loads, arithmetic unchanged), `-DPB_ONLY=<mode>` ("solo": one phase compiled alone, own register budget). "full" is the all-phases object (itself a mini-monolith at 256 VGPRs).
* Host: `Engine::phase_bench`, `maavo-run --phase-bench "MODE,REPS,HOT,U,FLUSH;..." --bench-window N`. Scripts: `scripts/bench/m3_8_attrib.sh`, `m3_8_solo.sh`, `m3_8_table.py`. Synthetic expert unions U = 8 / 13 / 17 / 20 for N=1..4.
* **Rules were written before any attribution run**: `bench/spikes/m3.8/DECISION_RULES.md`.
* Full table (per phase: mono, full cold/flush/hot, solo cold/flush/hot, loads, cres, ratios) and the D1..D5 evaluation: **`bench/results/m3.8/attrib_table.md`**. Raw: `bench/results/m3.8/attrib/` (`mono_N*.txt`, `pb_{full,loads,cres,solo}_N*.txt`).
* The first attribution batch was invalid (section 8) and is kept only as `bench/results/m3.8/attrib_old_dnbug/`; every number below is from the corrected re-run.

### Real-kernel phase time per pass (`--prof`, us/pass, barrier included)

| phase | N=1 | N=2 | N=3 | N=4 |
|---|--:|--:|--:|--:|
| ple (3 phases) | 101.5 | 138.8 | 176.2 | 217.0 |
| hc attn: prep streams | 345.0 | 413.2 | 424.5 | 427.0 |
| hc attn: down | 366.1 | 413.6 | 455.3 | 670.5 |
| hc attn: up+mix+quant | 355.5 | 512.4 | 676.6 | 677.7 |
| gdn: qkvz/beta gemv+conv | 1150.7 | 1506.2 | 1951.0 | 2264.4 |
| gdn: step+norm+quant | 606.3 | 572.3 | 789.9 | 923.3 |
| gdn: ssm_out gemv | 618.2 | 763.5 | 1044.7 | 1125.3 |
| qsa: q/k/v/idx gemv | 445.6 | 543.4 | 692.5 | 804.6 |
| qsa: prep+pool, attention, o gemv | 337.5 | 407.0 | 553.0 | 637.0 |
| hc ffn: prep streams | 312.2 | 358.1 | 379.5 | 381.5 |
| hc ffn: down | 376.9 | 450.4 | 502.3 | 766.0 |
| hc ffn: up+mix+quant | 352.1 | 493.0 | 660.7 | 738.2 |
| moe: router | 403.1 | 567.2 | 662.1 | 685.4 |
| moe: top-8 + shared gate/up | 369.6 | 461.1 | 527.5 | 579.3 |
| moe: gate/up+swiglu | 693.8 | 1211.5 | 2035.2 | 2483.6 |
| moe: quantize hidden | 133.1 | 175.6 | 225.4 | 235.6 |
| moe: down+combine (+shared down) | 836.4 | 1523.0 | 1895.4 | 2242.7 |
| head (4 phases) | 698.1 | 700.9 | 837.3 | 1039.0 |
| **total** | 8501.8 | 11211.3 | 14489.1 | 16898.0 |

(Full rows in `bench/results/m3.8/mono_us_per_pass.md`. These come from the `--prof` runs, which add a small overhead; the timed medians in sections 4 and 6 are from separate runs.)

### Rule verdicts

* **D1 (monolith effect on dense classes): not a monolith effect for any class.** From N=1 to N=2 the isolated time grows by more than 5% for all eight dense classes with either reference (solo-flush ratios 1.11 to 1.83 for seven classes, the hc-down cell is anomalous, see the caveats; full-flush ratios 1.10 to 1.90 for all eight). The growth is in the tile code (latency x rounds, two-term arithmetic). **Option 7 (split the monolith for dense classes) is not justified by this data.**
* **D2 (cold ramp, hot(2) <= 0.85 x flush(2), solo kernels): justified for** qkvz+beta (0.81), qsa q/k/v/idx (0.70), hc up (0.73), router (0.25), shared gate/up (0.55) and hc down (0.42, anomalous cell); **dropped for** ssm_out (0.86) and qsa o (0.86). A cross-phase prefetch trial (option 9) therefore has a measured basis for the small cold phases; it was not in M3.8's change list and was not built.
* **D3 (MoE structure, loads-only rate against 450 GB/s): below the bound at every N >= 2.** Gate/up loads-only: 417 / 361 / 350 GB/s at N=2/3/4 (N=1: 389); down+shared down: 256 / 241 / 271 GB/s. Full-kernel cold rates are 267 / 201 / 188 GB/s (gate/up) and 161 / 168 / 165 GB/s (down). A structure loss exists in the load pattern itself; reported to M3.9, not fixed here. Option 5 is closed independently (no LDS-DMA).
* **D4 (compute exposure, loads/cold and cres/cold):**
  * **MoE gate/up is compute/latency bound**: cres/cold = 0.92 / 0.91 / 0.88 / 0.91 at N=1..4 (aliasing the rows to 8 rows, i.e. cache-resident, barely changes the time); loads-only is 0.54 to 0.64 of cold at N>=2. Its cost is dequantisation arithmetic and latency, not DRAM.
  * Down+shared down is in between (cres/cold 0.66 / 0.77 / 0.80 / 0.79).
  * qkvz is compute/latency bound at N=3,4 (cres/cold 0.82 / 0.87) and load bound at N=1 (loads/cold 0.82).
  * q/k/v/idx (loads/cold 0.99 / 0.98 / 0.96 at N=1..3) and the router (0.93 to 0.99 at all N) are load bound.
  * ssm_out and qsa o are load bound at N=1 (1.01 / 0.88), neither at N>=3.
* **D5 (fused-GQ tile order):** the grouped-order probe `GU_GROUPED` (solo flush; ordinary / grouped, us) is 13.56 / 14.32 at N=1, 25.16 / 23.28 at N=2, 43.68 / 40.32 at N=3, 56.08 / 52.60 at N=4. The grouped order loses only at N=1 (+0.76 us) and is faster at N>=2, so the extra rounds predicted by the audit (12 / 16 / 20 / 24 against 9 / 14 / 19 / 22) do not show up as a measured loss. The tile order is not what blocks the fusion; the ceiling on its benefit is (section 4, C3).

### Caveats of the attribution (reported, not hidden)

* The solo (`PB_ONLY`) kernels are not a clean "no monolith" reference in every cell: the **hc down** solo kernel is 17.2 / 23.5 us cold at N=2/3 (34 / 51 us after flush) against 7.2 at N=1 and 15.4 at N=4, i.e. about 3x slower than the real kernel (mono 10.8 / 12.0 us). Router solo flush is 18.8 to 24.7 us at N=2..4 against 10.3 at N=1 while its hot time is 4.7 to 8.6. mono-minus-solo is negative in several cells (qkvz N=2, hc down N=2/3, router). I did not find the cause (code generation of the solo object for those instantiations is the first suspect; not checked). **No decision rests on those cells**: D1 gives the same verdict with the full-kernel reference, and keep/reject decisions come from whole-pass A/B.
* Synthetic expert unions; the real unions differ per layer and token.

## 3. Where the pass goes (leaks for M3.9, measured)

Ordered by size at N=2..4.

1. **MoE gate/up + down**: 2.73 / 3.93 / 4.73 ms at N=2/3/4 (24 / 27 / 28% of the pass). Gate/up is compute/latency bound (D4) and reads at best 350 to 417 GB/s (D3). Lever: arithmetic and latency per weight byte of the gate/up tile (fewer instructions per IQ2_XXS block, more loads in flight), not DRAM scheduling. Down: wave imbalance when U is not a multiple of 8 (efficiency 0.81 / 0.71 / 0.83 at U = 13 / 17 / 20) plus a 241 to 271 GB/s loads-only rate.
2. **hc "prep streams" (A0) costs more in the real kernel than alone**: mono 8.21 / 9.64 / 10.05 / 10.11 us (mean of the attn and ffn instance) against 2.4 to 2.5 us alone (solo cold), a gap of 5.3 / 6.7 / 7.1 / 7.1 us (solo flush reference) over 80 instances per pass = **0.42 / 0.54 / 0.56 / 0.57 ms per pass**. The per-WG timeline (N=2, attn instance) shows mean work 3.2 us but slowest WG 9.9 us and 6.6 us arrival lag. Cause not determined (one slow WG, instruction-cache or dependent-read latency are candidates). Worth a per-WG trace in M3.9.
3. **hc down at N=4**: 670.5 + 766.0 us per pass (attn + ffn) against 455.3 + 502.3 at N=3, +0.48 ms for one extra token. The phase has 33 tiles of one row per wave; the N=3 to N=4 jump is unexplained.
4. **Dense classes grow with N in the tile code** (D1): qkvz 1.15 -> 2.26 ms, ssm_out 0.62 -> 1.13 ms, q/k/v/idx 0.45 -> 0.80 ms (N=1 -> 4).
5. **Cold ramp on the small dense phases** (D2): router, shared gate/up, hc up, qkvz, q/k/v/idx. A cross-phase prefetch of the next phase's first tiles has measured headroom (hot is 0.25 to 0.81 of flush).
6. **Router** is load bound with 32 of 60 WGs busy: mono 10 to 17 us per instance against 3 to 8.7 us hot; prefetch (item 5) is the lever, not a different row split (C2).
7. GQ phase (C3) is only 1.4 to 1.6% of the pass.

## 4. Changes (C1..C3) and the whole-pass A/B

Protocol: variants built with `scripts/bench/m3_6_build.sh` from the same sources the same session (`bench/results/m3.8/co/*.co`, build logs in `co/log/`), run with `scripts/bench/m3_6_ab.py` (alternating variants run by run, 3 prompts x 4 reps = 12 run-medians per cell, `--gen 96`), the whole batch under `scripts/gpu_run.sh`. The lock rule arrived while the first batch was running unlocked; I stopped that batch (my own unit) and discarded it; the table below is the complete locked re-run. Raw: `bench/results/m3.8/ab1.json`, `ab1.txt`. Keep rule: median lower by more than 0.2 ms, or lower with at least 10 of 12 paired run-medians in favour.

Medians over 12 runs, ms per pass (ranges in `ab1.txt`). `base` = the same sources built as a code object; `default` = the embedded shipped kernel (the same-binary spread is |delta| <= 0.020 ms).

| variant | flags | N=1 | N=2 | N=3 | N=4 |
|---|---|--:|--:|--:|--:|
| base | (defaults) | 8.468 | 11.164 | 14.280 | 16.898 |
| default (embedded) | | 8.462 | 11.165 | 14.260 | 16.899 |
| pd1 | `MAAVO_PIPE_DENSE_MAXN=1` | 8.561 | 11.171 | 14.217 | 16.999 |
| pd2 | `MAAVO_PIPE_DENSE_MAXN=2` | 8.561 | 11.344 | 14.218 | 17.079 |
| bal3 | `M38_BAL=3` (hc down + router balanced) | 8.649 | 11.356 | 14.332 | 17.221 |
| g3r3 | `WRPW2_G3=WRPW4_G3=3` (ssm_out, attention o at N>=2) | 8.463 | 12.025 | 14.941 | 17.157 |
| g3r5 | `WRPW_G3=WRPW2_G3=WRPW4_G3=5` | 9.075 | 12.164 | 18.351 | 17.394 |
| tr2 | `WRPW_T=WRPW2_T=WRPW4_T=2` (shared gate/up) | 8.555 | 11.232 | 14.268 | 17.070 |
| shd3 | `WRPW*_SHD=3` (shared down) | 8.819 | 12.066 | 15.023 | 17.215 |
| shd5 | `WRPW*_SHD=5` | 8.981 | 11.968 | 18.425 | 17.386 |

Median difference to base (ms), pairs in favour of the variant in brackets (of 12):

| variant | N=1 | N=2 | N=3 | N=4 |
|---|--:|--:|--:|--:|
| pd1 | +0.093 (0) | +0.007 (3) | -0.063 (9) | +0.101 (0) |
| pd2 | +0.093 (0) | +0.180 (0) | -0.062 (7) | +0.181 (0) |
| bal3 | +0.181 (0) | +0.192 (0) | +0.053 (3) | +0.323 (0) |
| g3r3 | -0.005 (8) | +0.861 (0) | +0.662 (0) | +0.259 (0) |
| g3r5 | +0.607 (0) | +1.000 (0) | +4.071 (0) | +0.496 (0) |
| tr2 | +0.087 (0) | +0.068 (0) | -0.012 (5) | +0.172 (0) |
| shd3 | +0.350 (0) | +0.902 (0) | +0.743 (0) | +0.317 (0) |
| shd5 | +0.513 (0) | +0.804 (0) | +4.145 (0) | +0.488 (0) |

(g3r3 at N=1 compiles to the same N=1 code as base, since only the N>=2 constants changed: -0.005 is run noise.)

* **C1 (dense pipelining probe): rejected.** The only favourable cell is N=3 (-0.06 ms, 9 of 12), which fails both parts of the keep rule. The build-resource log shows the N=3 and N=4 instantiations of pd1 and pd2 have the same VGPR and scratch figures as base (728 and 284 B/lane), so differences there (-0.06 to +0.18 ms) are a build-to-build floor of about 0.1 to 0.2 ms rather than an effect of the flag. At N=1 (the instantiation the flag changes, scratch 208 -> 236 B/lane) and N=2 it is neutral or worse.
* **C2 (balanced partition and rows per wave): rejected.** All variants are neutral or worse. In these tiles one wave owns whole rows (each row is reduced in a fixed per-lane block order with an xor tree, for exactness), so the critical path of a one-round phase (hc down 33 tiles, router 32 tiles) is one wave's row length, not the number of busy WGs. Spreading 33 rows over 60 WGs only changes which WGs are idle. For the multi-round phases (ssm_out 3 rounds, shared down 5 rounds), fewer larger tiles trade rounds for per-wave work and register pressure: RPW 5 (g3r5, shd5) raises scratch to 344 / 880 / 1180 / 432 B/lane at N=1..4 (`co/log/`) and costs up to +4.1 ms at N=3. The audit's unbalanced rounds are real, but removing them this way does not pay.
* **C3 (GQ fusion): not built**, for the reason in the summary. The ceiling is the GQ phase in the real kernel (133.1 / 175.6 / 225.4 / 235.6 us per pass), i.e. 1.6 / 1.6 / 1.6 / 1.4% of the pass. An epilogue that does the per-token quantisation (cross-wave reduction in LDS, barriers between 32-row groups, the shared-expert hidden) is not free, so the realised gain would be below that ceiling and could not be shown against the 0.2 ms floor at N=1,2. If implemented anyway (the D5 probe says the layout would not lose), it is a separate task.
* The harness and macros stay in the tree, all default-off; they do not change the shipped code object.

## 5. Exactness and tests

* Logit hashes with every new flag at its default, N=1..4 on chat_1 / code_1 / math_1 (`scripts/bench/m3_7_hash.sh`, `bench/results/m3.8/hash_default.txt`): `chat_1 f61d92e2c0a6f839`, `code_1 ccdc8f9e4a2efeb5`, `math_1 a873629f6b1f9175`, 0 mismatches at every N, equal to the shipped hashes.
* No variant was kept, so no variant hash check was needed. The A/B harness discards and reports any run with a non-zero mismatch count; `ab1.txt` contains no such report.
* `ctest --test-dir build_gpu`: **12 of 12 passed** (incl. gpu_spec 238.6 s and gpu_cache 38.5 s), `bench/results/m3.8/ctest_default.txt`, run on the final tree (no source edit since).

## 6. Final per-pass table (shipped default, UD-IQ2_XXS all resident)

Median of 12 run-medians (`default` row of the A/B, interleaved), ms per pass:

| N | measured | target | difference | verdict |
|--:|--:|--:|--:|---|
| 1 | 8.462 | 8.45 | +0.012 | not met strictly; inside the 0.2 ms noise floor |
| 2 | 11.165 | 10.3 | +0.865 | not met |
| 3 | 14.260 | 13.2 | +1.060 | not met |
| 4 | 16.899 | 15.8 | +1.099 | not met |

## 7. IQ4_XS end-to-end (`scripts/bench/m41_run.sh iq4xs m38_iq4xs`, locked, unit `maavo-m38-bench`)

Decode tok/s medians (3 runs each, `--n 256`, `--spec 1,2,3,a`, cache mode) against `bench/results/m4.1/m41c_iq4xs` (`bench/results/m3.8/iq4xs_compare.md`, `scripts/bench/m3_8_iq4.py`). No kernel changed, so differences are run-to-run noise.

| prompt | plain old | plain new | d plain | spec-a old | spec-a new | d spec-a |
|---|--:|--:|--:|--:|--:|--:|
| chat_1 | 103.55 | 102.32 | -1.2% | 135.34 | 136.16 | +0.6% |
| chat_2 | 104.86 | 104.36 | -0.5% | 130.42 | 130.18 | -0.2% |
| chat_3 | 104.75 | 104.29 | -0.4% | 126.68 | 126.75 | +0.1% |
| code_1 | 103.13 | 102.83 | -0.3% | 132.36 | 131.97 | -0.3% |
| code_2 | 103.81 | 103.79 | -0.0% | 135.55 | 126.57 (outlier, below) | -6.6% |
| code_3 | 103.00 | 102.60 | -0.4% | 129.40 | 130.22 | +0.6% |
| math_1 | 104.41 | 104.07 | -0.3% | 153.57 | 153.66 | +0.1% |
| math_2 | 104.33 | 103.50 | -0.8% | 147.50 | 147.77 | +0.2% |
| math_3 | 104.48 | 104.08 | -0.4% | 148.76 | 148.21 | -0.4% |
| ml_de | 104.44 | 103.75 | -0.7% | 131.10 | 130.18 | -0.7% |
| ml_zh | 102.66 | 102.10 | -0.5% | 117.11 | 117.11 | +0.0% |
| ml_sv | 103.58 | 102.76 | -0.8% | 137.88 | 137.02 | -0.6% |

* **code_2 spec-adaptive outlier:** one of the three runs was 43.96 tok/s (min) with a draft time of 11.0 ms per round against 1.0 ms; the fixed-k rows of the same prompt are normal. A repeat of the same command for code_2 (locked, `bench/results/m4.1/m38_iq4xs/code_2_rerun.txt`) gives spec-adaptive **135.55** (min 131.54, max 137.73), the same median as the old run. I attribute the outlier to a host-side stall during the batch (the unit's memory peak was 25.3 GB with a 9 GB swap peak); I did not investigate further. The table keeps the batch value and reports the repeat here rather than replacing it.
* Plain decoding is 0.0 to 1.2% below the old run on every prompt (mean -0.5%); spec-adaptive is within +-0.7% except code_2. Per-token plain latency medians: chat_1 11.018 ms (old 11.006), code_1 11.153 (11.111), math_1 10.380 (10.318).

## 8. The hang and the corrected run

The first attribution batch hung the GPU through a bug in my own harness: `phase_bench` mode DN called `build_union(G, ntok)` without the layer, so the expert pointers in LDS were stale (shader exception, `sq_intr` errors, `gpu_busy_percent` at 100). I stopped only my own unit, did not attempt recovery, and reported; work resumed after confirming the GPU was idle. Fix: `build_union(G, ntok, Ly)`. All earlier DN rows were discarded (`attrib_old_dnbug/`). Two further harness bugs were fixed before the corrected run: `pb_layer` inside the timed interval (inflated isolated times) and a race on the expert ids between WG 0 rewriting them and slow WGs still reading them (second untimed barrier). The corrected run had no hang.

## 9. Files

* New: `src/kernels/hip/phase_bench.hip`, `scripts/bench/m3_8_audit.py`, `m3_8_attrib.sh`, `m3_8_solo.sh`, `m3_8_table.py`, `m3_8_iq4.py`, `bench/spikes/m3.8/DECISION_RULES.md`, `bench/results/m3.8/*`, `bench/results/m4.1/m38_iq4xs/`.
* Edited (all new behaviour default-off): `src/kernels/hip/gemv_v2.h` (`M38_LOADS_ONLY`, `M38_ALIAS`), `window_common.h` (`JobW::trows`, `M38_BAL`, `kind_rpw_c`/`rpw_used`, RPW 3/4/5 dispatch, `WRPW*_T`, `WRPW*_SHD`, `GuTFG` and the `GRP` probe path), `window_params.h` (`PBench`), `src/engine/engine.{h,cpp}` (`phase_bench`), `src/tools/run/main.cpp` (`--phase-bench`), `cmake/maavo_gpu.cmake`.
* Not touched: `docs/archive/MASTER_PLAN.md`, `src/platform/*`.
* Open items: the solo-kernel anomalies (hc down N=2/3, router flush), the A0 prep-streams gap and the hc down N=3 -> N=4 jump are measured but their causes are not determined.
