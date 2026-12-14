# Task M6.2 report: batched prefill as default, less VRAM, speed work, correctness

Date: 2026-12-13. Builds: `build_m61` (CMake files unchanged). All numbers are measured, from the logs listed in section 9; nothing is rounded beyond what the tools printed. `docs/archive/MASTER_PLAN.md`, `src/platform/*` and every Windows file are untouched.

## 0. Summary

| Item | Result |
|---|---|
| Batched prefill is the default | **Done.** `EngineOptions::prefill_chunk` = 2048, `maavo-run` and `maavo-server` default to it (`--prefill teacher` switches it off). 2048 was the only chunk size measured in depth (1024 was tried once at 4K, no gain). |
| VRAM taken from the expert cache by batched prefill | **0 slots in decode.** Scratch (446 MiB at chunk 2048, 603 MiB at max_ctx 131080) and expert staging (192 x 1 MiB) live in the top 12 (15 at 128K) cache slots per layer, lent for the duration of a `prefill()` call (section 1). Without lending the same buffers cost 11 slots per layer (200 -> 189 slots at the same free VRAM). Decode regression: section 1.3. |
| Speed >= 3,100 tok/s at 16K and 32K | **NOT met.** Best measured: 2,663.3 tok/s at 16K and 2,624.7 tok/s at 32K (median of 3). M6.1 code today measured 2,627.4 at 16K. The chunked GDN scan was **not implemented** (section 2.3). |
| 64K / 128K | Feasible, one run each: 2,169.1 tok/s (64K), 2,031.1 tok/s (128K), VRAM table in section 2.2. |
| Per-op tests | Added and passing: hc norm/mix/combine, PLE, router tail, QSA prep/pool/score/top-k/attention. Full GPU test suite: 50 ran, 0 failed. |
| 10-chunk KL gate with batched prefill | **Pass:** mean KLD 0.012478 (gate <= 0.021615), top-1 97.5721 % (gate >= 96.590 %). |
| Final-state comparison | Done, 9 prompts UD-IQ4_XS + 3 prompts UD-IQ2_XXS + one 4096-token corpus prompt. The late greedy divergences are explained (section 3.3): rounding differences of the F16 batched path grow with depth to 1e-2..1e-1 relative error in the last-layer states, and every divergence sits at a top-1 / top-2 logit gap of 0.0011..0.114. |
| Extra findings of M9.2 | (a) fixed cost: the lend wait was 30-37 ms and is now 4.5 ms; the rest of the small-prompt time is GPU work, see 4.1. (b) cold first request: root cause found and fixed, see 4.2. (c) cancellation between chunks: done, see 4.3. |

## 1. Less VRAM for batched prefill: slot lending

### 1.1 Design

* Arena layout (`Engine::setup_cache`): per layer, `slots - K` normal slots followed by a lendable block of K slots; `K = ceil(Prefiller::required_bytes() / sum_stride)`, where `sum_stride` is the bytes of one slot over all 40 layers. K is 12 for chunk 2048 at small `max_ctx` (780 MiB lent: scratch 446 MiB + staging 192 MiB + rounding) and 15 at `max_ctx` 131080 (975 MiB, scratch 603 MiB). The lent memory is one contiguous region per layer; the Prefiller lays its scratch and then the staging buffers over it (`Prefiller::attach`).
* `ExpertCache::lend()` (called at the start of `Prefiller::run`): `sync()` the policy thread, demote every resident expert of the lent slots by a shader table write to the pinned host copy (one batched shader launch, `cache_set_entries`), exclude the slots from the policy (`slot_busy`), stream-sync. There is no pass in flight at that moment (asserted), and every earlier pass has ended, so the epoch rule holds trivially: no kernel can hold a pointer into a lent slot. `ExpertCache::unlend()` (also on every exception path, RAII guard): `sync()`, free the slots, queue the previous experts for restoration; the policy thread refills them with the normal refill operation (shader copy, table write after the data). While lent, the slots are never in any table.
* Restores that have not started when the next `lend()` arrives are parked (`restore_carry_`) instead of waited for; only operations already in flight finish. This cut the lend time from 30-37 ms to 4.5 ms back to back (section 4.1). Parked experts that are still absent are saved again and come back at the next `unlend()`.
* Safety rules of M4.1/M4.1c kept: all writes into lent memory are shaders: `hipMemsetAsync` for zeroing (**assumption, not verified at ISA level: ROCm implements device memset and D2D copy as fill/blit kernels, not SDMA**), `pf_copy_rows` for H / embedding / engram rows from the pinned staging, `pf_stage_gather` (24 blocks, low-priority copy stream) for the expert staging copies, `pf_copy_rows` for the staging index. Lending is not supported with `--cache-dma` (throws).
* **Weaker range check:** the device range check of the cache kernels (`PCacheRng`) now accepts any pointer from the arena start to the end of the whole arena (`arena_end`) instead of the end of the `slots` normal slots, because the lent block is interleaved per layer. A pointer into another layer's slots would pass, the check is therefore weaker than M4.1c by that amount. Pointer tables are still audited (`--cache-audit`: 0 mismatching pointers, 0 bad pointers in `audit4` and in the 4096-token lend run of M6.2).
* The scratch is zeroed on every lend (`hipMemsetAsync`, 0.00 ms host time).

### 1.2 Measured VRAM (UD-IQ4_XS, cache mode)

| Configuration | Cache arena | Slots / layer | Resident fraction | Source |
|---|---|---|---|---|
| M6.1 batched prefill, own buffers (base) | 11635 MiB | 179 | 69.9 % | `prefill_speed_iq4xs_cache_base.log` (free VRAM was 12152 MiB at that time) |
| `--prefill-lend 0` (own buffers) | 12285 MiB | 189 | 73.8 % | `prefill_speed_iq4xs_cache_bis_lend0.log` (free VRAM 12800 MiB) |
| default (lent), max_ctx 4104 | 13000 MiB | 200 (12 lent while prefilling) | 78.1 % | `prefill_speed_iq4xs_cache_tok_l1.log` (free VRAM 13560 MiB) |
| default (lent), max_ctx 32776, another process held about 650 MiB | 12350 MiB | 190 (12 lent) | 74.2 % | `prefill_speed_iq4xs_cache_s3.log` (free VRAM 12912 MiB) |
| default, max_ctx 131080 | 10140 MiB | 156 (15 lent) | 60.9 % | `prefill_speed_iq4xs_cache_long3.log` (free VRAM 10690 MiB, state 3277 MiB) |

"Free VRAM" is read after the Prefiller's own allocations: with own buffers (rows 1-2) the 780 MiB are already gone from it, with lending they are not. Other processes held VRAM at different times (about 650 MiB during the `s3` batch), so rows are only comparable pairwise: own buffers 12285 MiB (189 slots) against lent 13000 MiB (200 slots) on the same machine state is the 11-slot (5.5 %) cost of own buffers; lending costs no slot while decoding.

### 1.3 Decode hit rate and tok/s cost

`scripts/bench/m41_run.sh iq4xs m62` with `MAAVO_RUN=build_m61/maavo-run` (batched prefill + lending, default) against `bench/results/m4.1/m41c_iq4xs` (teacher-forced prefill, no prefill buffers); 12 prompts, plain and adaptive speculative decoding, 256 tokens, median of 3; `scripts/bench/m41_compare.py`:

| prompt | plain old | plain new | delta % | spec a old | spec a new | delta % | exact (new) |
|---|---|---|---|---|---|---|---|
| chat_1 | 103.55 | 102.98 | -0.55 | 135.34 | 134.51 | -0.61 | yes |
| chat_2 | 104.86 | 104.26 | -0.57 | 130.42 | 130.37 | -0.04 | yes |
| chat_3 | 104.75 | 103.30 | -1.38 | 126.68 | 124.68 | -1.58 | yes |
| code_1 | 103.13 | 101.92 | -1.17 | 132.36 | 130.92 | -1.09 | yes |
| code_2 | 103.81 | 103.07 | -0.71 | 135.55 | 136.77 | +0.90 | yes |
| code_3 | 103.00 | 101.70 | -1.26 | 129.40 | 128.90 | -0.39 | yes |
| math_1 | 104.41 | 103.12 | -1.24 | 153.57 | 151.73 | -1.20 | yes |
| math_2 | 104.33 | 102.95 | -1.32 | 147.50 | 146.68 | -0.56 | yes |
| math_3 | 104.48 | 103.15 | -1.27 | 148.76 | 147.79 | -0.65 | yes |
| ml_de | 104.44 | 103.04 | -1.34 | 131.10 | 129.56 | -1.17 | yes |
| ml_sv | 103.58 | 102.57 | -0.98 | 137.88 | 136.65 | -0.89 | yes |
| ml_zh | 102.66 | 102.07 | -0.57 | 117.11 | 117.03 | -0.07 | yes |

Mean delta: plain -1.03 % (min/max -1.38/-0.55), spec a -0.61 % (-1.58/+0.90). Exactness of all speculative outputs against plain greedy holds on all 12 prompts. Per-token latency of plain decode (chat_1, 511 tokens): median 10.983 ms (m41c: 11.006), p99 13.566 ms (11.885), max 43.366 ms (14.924); this is a single run, so the p99 and max differences are not conclusive.

Cache: both runs have the same arena, 189 slots per layer x 41 layers (12675 MiB, free VRAM 13196 vs 13202 MiB): **lending takes no slot away from decoding.** The trunk hit rate of the plain timed runs is identical to three decimals on all 12 prompts (e.g. chat_1 99.297 %, 2.248 misses per token-evaluation; code_3 99.093 %; ml_zh 98.958 %), the speculative runs differ by at most 0.05 percentage points (chat_1 spec a 99.553 -> 99.561 %, math_1 spec a 99.883 -> 99.897 %, ml_sv spec a 99.563 -> 99.511 %). The decode slowdown of about 1 % is therefore not a hit-rate effect; I did not isolate its cause. Candidates: the interleaved arena layout (lent block between layers), a different VRAM state between the two sessions (the m41c run is from an earlier session; free host memory differed too), run-to-run noise of the decode kernel between sessions. Not measured: the same run with `--prefill-lend 0` (189 slots: shows the cost of own buffers, 11 slots per layer) and a teacher-forced run today on the current build.

## 2. Speed

All numbers: UD-IQ4_XS, `--exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin`, chunk 2048, `scripts/bench/m6_2_prefill.sh` (corpus `bench/corpus/parity_all.txt`, 42,232 tokens, repeated cyclically for 64K/128K), warm-up call of 512 tokens before the timed runs. The GPU lock was held for each whole batch.

### 2.1 Final speed table (median of 3 runs)

| Tokens | Median | tok/s | min .. max | M6.1 code, same machine, today | Target |
|---|---|---|---|---|---|
| 4,096 | 1,479.0 ms | 2,769.5 | 1,478.7 .. 1,618.7 ms | 1,434.6 ms = 2,855.1 | - |
| 16,384 | 6,151.7 ms | **2,663.3** | 6,143.6 .. 6,162.6 ms | 6,235.9 ms = 2,627.4 | >= 3,100 (5,285 ms) |
| 32,768 | 12,484.2 ms | **2,624.7** | 12,474.9 .. 12,488.8 ms | not measurable: median 20,470.3 ms, min 14,752.7 ms, max 28,971.7 ms (host memory pressure from other jobs) | >= 3,100 (10,570 ms) |
| 65,536 (1 run) | 30,214.1 ms | 2,169.1 | - | - | - |
| 131,072 (1 run) | 64,531.9 ms | 2,031.1 | - | - | - |

UD-IQ2_XXS (experts in VRAM, own prefill buffers), same lengths, median of 3: 4K 1,500.0 ms = 2,730.7 tok/s, 16K 6,244.9 ms = 2,623.6 tok/s, 32K 12,637.4 ms = 2,592.9 tok/s (`prefill_speed_iq2xxs_vram_s3_iq2.log`).

The 4K number is 3 % slower than the M6.1 code: the expert staging copies are shader kernels now (DMA writes into lent memory are not allowed), which compete with the GEMMs for CUs and bandwidth. The cost is visible in the phases that overlap the copies (section 2.2).

### 2.2 Step-by-step (16K, median of 3, each row adds one change)

| Step | 4K ms | 16K ms | 16K tok/s | Source |
|---|---|---|---|---|
| M6.1 code (own buffers, DMA staging) | 1,434.6 | 6,235.9 | 2,627.4 | `..._base.log` |
| + lending with shader staging, FMA scores, bit-select top-k, 128x128 GEMM tiles only | 1,508.4 | 6,500.4 | 2,520.5 | `..._ab_old.log` |
| + WMMA scores (`pf_qsa_score_w`, query split into F16 hi + lo) | 1,501.1 | 6,289.0 | 2,605.2 | `..._ab_score.log` |
| + histogram top-k (`pf_qsa_topk2`, 3 radix passes over an LDS histogram, bit-identical selection) | 1,486.6 | 6,181.9 | 2,650.3 | `..._ab_score_topk.log` |
| + 64x128 GEMM tiles for GEMMs with < 200 blocks (`pf_gemm_<type>_s`, bit-identical) | 1,474.6 | 6,134.5 | 2,670.8 | `..._ab_all.log` |
| final table above (separate batch) | 1,479.0 | 6,151.7 | 2,663.3 | `..._s3.log` |

Other changes without a measurable gain (kept for the reasons given): `pf_gdn_scan` inner loops read the LDS as float4 (same arithmetic order; scan 758.5 -> 772.5 ms, i.e. no gain); `pf_hc_norm` as one wave per row (236-259 -> 276 ms: **slower**; kept, numerically identical, ~40 ms of 6150, should be reverted or retuned); the 4-lane-per-column scan variant was measured slower (1081 vs 750 ms at 16K) and removed.

Phase times at 16K (GPU ms from hipEvents, `--prefill-prof`), M6.1 base vs final:

| Phase | base | final | Phase | base | final |
|---|---|---|---|---|---|
| hc norm | 236.1 | 276.0 | moe router gemm | 154.7 | 155.1 |
| hc down gemm | 224.2 | 287.2 | moe route + sort | 83.3 | 83.5 |
| hc up gemm | 159.3 | 171.0 | moe gate/up | 832.5 | 831.8 |
| hc mix out | 268.5 | 269.2 | moe down | 584.2 | 587.4 |
| gdn gemm in | 605.5 | 652.0 | moe shared gemms | 199.0 | 277.7 |
| gdn conv + norm | 101.9 | 102.7 | moe combine | 169.1 | 167.1 |
| **gdn scan** | 758.5 | 772.5 | combine | 92.4 | 108.1 |
| gdn gemm out | 218.3 | 221.9 | qsa gemm in / out | 160.1 / 60.3 | 175.3 / 60.8 |
| **qsa score** | 271.6 | 30.3 | qsa prep + pool | 33.7 | 32.0 |
| **qsa top-k** | 120.8 | 29.7 | **qsa attn** | 790.0 | 786.0 |
| ple + head | 26.7 | 28.9 | sum | 6,150.8 | 6,106.3 |

Score + top-k fell by 332 ms; the shader staging added about 300 ms to the GEMM-heavy phases (hc down/up, gdn gemm in, shared gemms, combine) that overlap the copies, which is why the net gain at 16K is only 1.4 % over M6.1.

Why the target is not met: 3,100 tok/s at 16K means 5,285 ms; the final run is 6,152 ms, 867 ms short. The remaining time is spread over many phases: GDN scan 773 ms (12.6 %), QSA attention 786 (12.8 %), MoE gate/up + down 1,419 (23 %), the four hc phases 1,004 (16 %), GDN input GEMM 652 (10.6 %). No single remaining change would give 867 ms. The dense GEMMs run at about 42 TFLOP/s (qkvz), MoE at about 23 TFLOP/s, QSA attention moves about 620 GB/s of logical K/V traffic (bandwidth/MALL bound).

### 2.3 Chunked GDN scan: not implemented

I analysed the M6.1 WY chunked form and did not implement it. The scan splits into a state-independent precompute (W = (I+L)^-1, Dv, Opart, Qeff, Tm, Sadd) and a sequential propagation `S_{n+1} = S_n Tm_n + Sadd_n`, `o = Opart + Qeff S^T`. It costs about 4.5 M MAC per token, head and layer on WMMA, roughly twice the FLOPs of the sequential scan, and the state must be carried in F16 hi/lo pairs to keep precision (the state magnitude varies by orders of magnitude, and the final-state comparison in section 3.3 shows that precision of the GDN states is already the main source of divergence). Estimated gain: about 8 % of the scan, i.e. ~60 ms of 6,150 at 16K, with precision risk. It cannot close the 867 ms gap, so I did not build it. The float4 LDS change and the 4-lane variant (both measured) did not help either. QSA attention gather and MoE were not reworked beyond score/top-k and the small-tile GEMMs; they are the next candidates (attention is bandwidth bound at 620 GB/s of logical traffic; MoE at 23 TFLOP/s against 42 for dense GEMMs).

## 3. Correctness

### 3.1 Per-op tests (`tests/test_gpu_prefill.cpp`, run `maavo_gpu_tests prefill_`: 10 ran, 0 failed, `unit_prefill_3.log`)

* `prefill_gemm_dense_types`: all 10 quant types + bf16, WMMA GEMM vs reference; the `_s` (64x128 tile) variant is bit-equal to the 128-row variant.
* `prefill_hc_ops`: hc norm (f16 output rel 2.07e-4 against the reference, wave-per-row kernel), hc mix 'a' F32 7.32e-8 / F16 2.07e-4 / bf16 1.66e-3, combine 3.24e-8.
* `prefill_ple_vs_ref`: two chunks (13 + 7 tokens) vs `ref::ple_forward`: residual rel 5.07e-8, history 5.93e-8.
* `prefill_router_tail`: `pf_route` vs `ref::moe_route`: 0 expert ids differ, worst relative weight error 2.24e-07, shared gate 1.82e-07, `pf_moe_combine` 5.04e-08.
* `prefill_qsa_vs_ref`: two chunks (1400 + 900 tokens) vs `ref::qsa_forward`: WMMA scores vs FMA worst row 8.79e-07, histogram top-k vs bit-select 0 differing entries, worst dense y rel 4.08e-4, 0 of 249 sparse positions above 5e-3.
* `prefill_qsa_attn_wmma_vs_fma` (2.7e-4 / 3.3e-4), `prefill_gdn_scan` (output rel 1.05e-7, state 6.55e-8).
* Full suite after the changes: `maavo_gpu_tests` 50 ran, 0 failed (`unit_all_gpu.log`). The decode tests (`test_gpu_forward/spec/spec_sampling/persistent/cache/window`) now set `prefill_chunk = 0` because the engine default changed; cache tests with 6-8 slots would otherwise throw (lend > slots - 4).

### 3.2 10-chunk KL gate with batched prefill (UD-IQ4_XS, cache mode, ctx 4096)

`maavo-run ... --exec window --experts cache --cache-profile ... --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld` (prompts are prefilled by `Engine::prefill` with logits callbacks):

OVERALL over 20470 positions: **mean KLD 0.012478**, median 0.000096, p99 0.233601, p99.9 0.933728, max 2.811710, **top-1 97.5721 %**, mean nll ours 0.84434 vs base 0.84408. Gate: mean KLD <= 0.021615, top-1 >= 96.590 %: **pass**. Cache counters of that run: trunk hit 97.560 %, table audits 0 mismatching pointers, device range check 0 bad pointers (`kl_iq4xs_batched_cache.log`; an earlier run of the same gate with the previous code: mean KLD 0.012253, top-1 97.5037 %).

### 3.3 Final-state comparison and the late greedy divergences

`--cmp-state`: after the prompt, the engine state of batched prefill and teacher-forced prefill are compared (GDN S and conv state of the last ring slot, K, V, indexer raw keys and pooled keys as F32, per layer, relative L2 error), then the logits of the last prompt position, then 4 / 64 greedy tokens from each, with the top-1 minus top-2 logit gap. Per-layer tables are in `bench/results/m6.2/state/*.log`.

Relative L2 error of the states (UD-IQ4_XS, 4096-token corpus prompt, `state/cmp_default.log`): GDN S 3.3e-4 (layer 0), 7.6e-4, 1.2e-3 ... 1.5e-2 (layer 15), 3.3e-2 (layer 20) ...; K/V/indexer of the QSA layers 3.5e-3 (layer 3), 5.8e-3, 1.5e-2, 2.3e-2, 4.0e-2 (layer 19) ...; conv state 1.8e-4 growing to 4e-3 at layer 20. Last-position logits: rel L2 1.373e-2. The error therefore starts at the F16-GEMM rounding level (2e-4 .. 5e-4 in layer 0, GDN S 2.2e-4) and grows with depth by one to two orders of magnitude: it is the accumulation of the rounding of the F16 WMMA path (activations rounded to F16 before every GEMM, a different accumulation order from the decode kernels), amplified through the recurrent state; the interaction with routing (different top-8 experts when two scores are close) is a plausible further amplifier but was not isolated.

Short prompts (`bench/prompts`, UD-IQ4_XS, 64 greedy tokens each):

| Prompt | prompt tokens | last-logits rel L2 | median / last-layer GDN S | median / last-layer K | result | smallest teacher gap |
|---|---|---|---|---|---|---|
| chat_1 | 39 | 1.04e-1 | 1.2e-2 / 5.7e-2 | 2.7e-2 / 3.0e-2 | identical | 0.0526 |
| chat_2 | 51 | 2.35e-2 | 1.4e-2 / 2.8e-2 | 2.6e-2 / 3.1e-2 | identical | 0.1656 |
| chat_3 | 44 | 7.53e-3 | 2.4e-3 / 1.9e-2 | 1.8e-2 / 1.5e-2 | identical | 0.0376 |
| code_1 | 67 | 1.33e-1 | 1.5e-2 / 5.0e-2 | 2.1e-2 / 3.0e-2 | **diverges at generated token 39**: teacher 553 (gap 0.0011), batched 430 | 0.0011 |
| code_2 | 65 | 1.93e-1 | 4.0e-2 / 8.8e-2 | 3.8e-2 / 1.5e-1 | identical | 0.0233 |
| code_3 | 61 | 3.20e-2 | 8.4e-3 / 2.4e-2 | 2.1e-2 / 2.2e-2 | identical | 0.0226 |
| math_1 | 91 | 5.39e-2 | 2.0e-2 / 6.9e-2 | 3.2e-2 / 8.0e-2 | **diverges at token 48**: teacher 1597 (gap 0.1141), batched 1311 (batched gap 0.0243) | 0.1141 |
| math_2 | 59 | 1.55e-1 | 2.7e-2 / 6.6e-2 | 2.8e-2 / 4.6e-2 | identical | 0.0929 |
| math_3 | 62 | 1.06e-1 | 6.1e-3 / 3.0e-2 | 2.0e-2 / 3.2e-2 | identical | 1.3568 |

UD-IQ2_XXS (3 prompts): chat_2 identical (logits 4.7e-2), chat_3 diverges at token 26 (teacher 3511 gap 0.0091, batched 6007), math_2 diverges at token 59 (teacher 14 gap 0.0216, batched 3336). 4096-token corpus prompt (UD-IQ4_XS): teacher 26 (gap 0.0083) vs batched 0 at the very first generated token; with `MAAVO_PF_ATTN=fma` the batched path also yields 26, with the other score/top-k/tile switches it yields 0 (`state/cmp_*.log`). The `prefill-bench` line "next token 0" at 4096 tokens is this near tie, not a defect.

Explanation of the late divergences seen in M6.1: 5 of 13 comparisons diverge within the first 64 tokens, and in every case the teacher-forced top-1 / top-2 logit gap at the divergence token is small (0.0011, 0.0083, 0.0091, 0.0216, 0.114 logits) while the batched logits differ from the teacher-forced ones by 1e-2 .. 2e-1 relative L2 (short prompts have the larger relative error: 7.5e-3 .. 1.9e-1 against 1.4e-2 for the 4096-token prompt). A near tie flips under any perturbation of that size; the first divergence token therefore depends on the prompt, not on a position-dependent bug (no divergence cluster at a specific length). The batched path is not worse in quality: KL gate section 3.2, mean nll 0.84434 vs 0.84408 for the F32 reference run. What would reduce the divergence: higher activation precision in the F16 GEMMs (F16 hi/lo split of the activations, about 2x GEMM cost), not attempted.

## 4. Findings of M9.2

### 4.1 (a) Fixed cost of batched prefill for short prompts

Measured with the prefill bench (repeated identical prompt, `prefill_speed_iq4xs_cache_fixed4.log`; per-run line shows lend / unlend / scratch zero / host gathers):

| Prompt | median | run 1 .. run 5 | lend | unlend | scratch zero | host gathers |
|---|---|---|---|---|---|---|
| 38 tokens | 152.9 ms | 197.1, 176.2, 152.9, 131.9, 109.9 | 4.5 ms | 4.9-5.6 ms | 0.00 ms | 0.0-0.1 ms |
| 200 tokens | 244.1 ms | 244.5 .. 238.4 | 4.5 ms | 0.1-5.9 ms | 0.00 ms | 0.4-0.5 ms |
| 1,000 tokens | 407.4 ms | 474.5, 409.5, 407.4, 404.9, 404.3 | 4.5 ms | 0.1-5.7 ms | 0.00 ms | 1.1 ms (66.6 ms in run 1) |

Before the change the same runs had lend = 30-36 ms (38 tokens: median 178.5 ms, run 1 225.1 ms; 200 tokens: median 262.2 ms; `fixed3.log`). Almost all of it was the policy-thread sync (35.64 ms of 35.69 ms in run 1): `lend()` waited for the restore of the 480 lent slots of the previous request (780 MiB over PCIe) to finish. The change (parked restores, `restore_carry_`) removes that wait. The demotion also became one shader launch instead of 480 single-entry launches; its own contribution was not separated. Result: 38 tokens 178.5 -> 152.9 ms median, 200 tokens 262.2 -> 244.1 ms. In the server the wait is hidden whenever the gap between two requests exceeds the restore time (about 30 ms); the numbers above are the back-to-back worst case.

What remains for 38 tokens is GPU work, not setup: phases of a 38-token chunk (`fixed2.log`, run 5 of the pre-carry binary, sum about 95 ms; the phases are GPU time and not affected by the carry change): MoE gate/up 28.1 + down 18.2 ms (misses of the cache are read zero-copy; with 304 expert selections ~150 distinct experts per layer are needed), moe router gemm 11.1, hc down gemm 10.3, gdn gemm in 4.8, 2.5 ms head, 1,325 kernel launches. The batched path reads every needed expert once per layer; the teacher-forced path in M9.2 (187 ms for 38 tokens) reads the experts of each token separately. I did not measure teacher-forced prefill in this harness, so I cannot reproduce the M9.2 comparison (290 ms batched vs 187 ms); I measured 110..225 ms batched for the same prompt length with a warm cache state that improves from run to run (LFU learns the prompt's experts through the end-of-pass records). I added no size-based mode switch. Remaining possible cut (not done): overlap the restore of the lent slots with decode instead of with the next prefill (already the case when requests are spaced).

### 4.2 (b) Cold first long request

Measured (`NOWARM`: no warm-up call, 16,384 tokens, machine otherwise idle, model pages evicted from the page cache with `posix_fadvise(DONTNEED)` before the run):

| Variant | run 1 (cold) | run 2 (warm) | host embed/engram gathers run 1 | next-chunk page-in run 1 |
|---|---|---|---|---|
| old gather (1 thread) | 13,149.6 / 12,861.3 ms | 6,159.3 / 6,168.1 ms | 2,550.1 / 2,438.1 ms | 9,719.5 / 9,555.9 ms |
| 16 threads (new) | 6,630.9 / 6,451.7 ms | 6,144.8 / 6,148.8 ms | 296.9 / 320.3 ms | 1,019.0 / 826.0 ms (hidden under GPU work) |

(two repeats each, `coldB_*` logs). Cause: the `per_layer_token_embd` (engram) table is an 11.5 GB file mapping read with 16 random 72-byte rows per token (262,000 rows for 16K tokens); with 16.6 GB of pinned expert store on a 31 GB machine the page cache cannot keep it, so a cold row is a 4 KiB random read at queue depth 1 (about 46 us each). In the first run before the fix the gathers alone took 12,957 ms (13 s of 26 s total; second run 7,203 ms because other memory consumers had evicted the pages again). Fix: the embedding / engram gather of a chunk runs on up to 16 threads (`MAAVO_PF_GATHER_THREADS`, deep I/O queue), and the rows of the next chunk are touched on the same thread pool while the GPU computes the current one. First 16K request: 13.0 s -> 6.5 s (warm 6.15 s). The M9.2 observation (23.5 s cold vs 7.4 s warm) is consistent with this cause; I did not run the server.

Other measurements affected by the same shared host: while other agents ran memory-heavy jobs (a 14 GB `maavo-ref` and llama.cpp runs) the kernel log at that time shows swap-out of shmem, page allocation failures and `amdgpu_amdkfd_restore_userptr_worker` / `svm_range_restore_work` traces, and my first speed batches showed run times of 12-54 s with 4K/16K/32K minima of 1.5/6.2/16.9 s (`prefill_speed_iq4xs_cache_s1.log`, `_s2.log`). I did not isolate this further; the clean table of section 2.1 was run when no such job was running. Pinned host memory in use by the engine is 16,640 MiB; any other process using more than about 10 GB of anonymous memory makes the page cache thrash.

### 4.3 (c) Cancellation between chunks

`Engine::set_prefill_cancel(std::function<bool()>)`; `Engine::prefill` now returns the number of tokens evaluated (int, was void). The callback is checked before every chunk (2048 tokens, about 0.8 s at 16K), never inside one. After a cancelled call the engine state is that of the returned token count (`n_past` advanced by it, history/ring/MTP cache consistent), `*argmax_last` and the `want` logits are incomplete, and the caller discards or rewinds the sequence. The lent slots are returned on every exit path. `PrefillInfo` has `cancelled` and `tokens_done`. Test (`MAAVO_BENCH_CANCEL_CHUNKS=1`, 4096-token prompt, `prefill_speed_iq4xs_cache_cancel1.log`): "prefill returned 2048 tokens in 925.9 ms, n_past 2048, cancelled 1, chunks 1", followed by two full runs with the unchanged result (1,477.6 ms / 1,475.7 ms). `EngineBackend` / the server were not changed (M9.2 area): to use it, set the callback to the request's cancel flag before calling `prefill`, and on a short return reset or rewind the session.

## 5. Files

Touched (shared files marked *): `src/engine/expert_cache.h/.cpp`* (lend/unlend, `cache_set_entries`, `restore_carry_`), `src/engine/engine.h/.cpp`* (localized: default `prefill_chunk` 2048, `prefill_lend`, `setup_cache` arena layout and `attach`, `state_snapshot`, `prefill()` returns int, `set_prefill_cancel`, `PrefillInfo` timings), `src/engine/prefill.h/.cpp` (attach, lend bracketing, staging by shader, threaded gather and page-in, cancel), `src/kernels/hip/prefill_ops.hip` (`pf_qsa_score_w`, `pf_qsa_topk2`, `pf_copy_rows`, `pf_stage_gather`, float4 scan, wave `pf_hc_norm`), `src/kernels/hip/prefill_gemm.hip` (`pf_gemm_<type>_s`), `src/kernels/hip/cache_ops.hip`* (`cache_set_entries`), `src/tools/run/main.cpp` (default batched, `--prefill-lend`, `--cmp-state`, bench extensions and env switches), `src/tools/server/main.cpp`* (one line: `--prefill teacher` sets `prefill_chunk = 0`), `tests/test_gpu_prefill.cpp`, six decode test files (one line each: `prefill_chunk = 0`), `scripts/bench/m6_2_prefill.sh`, `scripts/bench/m6_2_state.sh`, `scripts/bench/m41_run.sh` (`MAAVO_RUN`). CMake files are unchanged. No OS-specific code outside the platform layer; no Windows file touched; nothing copied from Seppia.

Debug switches (env): `MAAVO_PF_SCORE=fma`, `MAAVO_PF_TOPK=bit`, `MAAVO_PF_SMALLTILE=0`, `MAAVO_PF_ATTN=fma`, `MAAVO_PF_STAGE_BLOCKS` (default 24), `MAAVO_PF_GATHER_THREADS` (default 16), bench: `MAAVO_BENCH_NOWARM`, `MAAVO_BENCH_DUMP`, `MAAVO_BENCH_CANCEL_CHUNKS`.

Results in `bench/results/m6.2/`: speed `prefill_speed_iq4xs_cache_{base,lend1,scan2,scan4,stg24,stg8,oldk,x_lend0,x_lend1,x_old,s1,s2,s3,long3,ab_old,ab_score,ab_score_topk,ab_all,fixed1..4,cold1,cold2,cold_t1,cold_t16,coldB_t1_1,coldB_t16_1,coldB_t1_2,coldB_t16_2,cancel1,bis_*,tok_l0,tok_l1,audit4,dump}.log` and `prefill_speed_iq2xxs_vram_s3_iq2.log` (earlier files such as `s1`, `scan*`, `stg*` were measured with intermediate code or under host memory pressure and are not used for conclusions except where cited), tests `unit_prefill_{1,2,3}.log`, `unit_all_gpu.log`, KL `kl_iq4xs_batched_cache.{log,json}`, `kld_iq4xs_batched_cache.tsv`, states `state/`, host state `host_state_chain3.txt`; decode `bench/results/m4.1/m62/`.

## 6. Open items

1. Speed target not met (2,663 / 2,625 tok/s against 3,100 at 16K / 32K): remaining ideas are listed in 2.2/2.3; the shader staging costs about 300 ms at 16K that DMA staging did not (DMA writes into lent slots are not allowed by the M4.1c rules; staging buffers outside the lent block would cost cache slots again).
2. `pf_hc_norm` wave-per-row is 40 ms slower than the block-per-row kernel it replaced; revert or retune.
3. The range check of the cache kernels is weaker while the lent block exists (section 1.1).
4. The shader-blit assumption for `hipMemsetAsync` into lent memory should be confirmed once at the ISA/trace level.
5. Server: use the cancel hook (4.3); the server's `--prefill` default is batched and now allocates lent memory.
