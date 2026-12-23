# Task M12.2: what a quantization format of our own could gain (D14)

2026-12-22. Study on paper and on the CPU. No GPU use, no server start, nothing built in the engine, no model file downloaded.

**Result: not worth building.** A format that passes D14's quality gate can make the experts about 8 % smaller at best. That gives an estimated +1.1 to +4.4 % decode on the desktop and +0.7 to +2.3 % headless. Larger gains need smaller experts with a larger error, and Unsloth's UD-IQ3_XXS file already offers that trade without any work.

Labels: **M** = measured on this PC, **D** = derived by arithmetic from measurements, **E** = estimate or simulation. Derived values are printed to the digits shown by the scripts. Paths under `bench/results/` are in the main checkout, except `bench/results/m12.2/`, which is in this worktree.

## 1. Where a decode round goes today

One round is one draft plus one verification pass. The split comes from a regression over the timing lines of recorded server requests (`scripts/study/m12_2_fit.py`, output `bench/results/m12.2/fit.md`): wait = a + c x drafted tokens + b x missed expert selections.

| | Desktop, 52 workgroups, 114 to 119 slots | Headless, 60 workgroups, 188 slots |
|---|---:|---:|
| Requests | 168 | 131 |
| Decode time per round (M) | 20.404 ms | 15.826 ms |
| Tokens per round (M) | 2.160 | 1.948 |
| Hit rate of expert selections (M) | 0.9103 | 0.9838 |
| Missed selections per round (M) | 78.20 | 12.94 |
| Cost per missed selection (D, regression) | 58.2 ± 1.8 µs; 39.3 ± 4.0 µs on short prompts only | 49.5 ± 4.3 µs |
| **Expert misses** (D) | **4.554 ms = 22.3 %**; short prompts 3.012 ms = 14.7 % | **0.641 ms = 4.0 %** |
| **Expert phases when everything hits** (D) | about 4.334 ms | about 3.563 ms |
| Everything else: dense layers, attention, head, draft, host (D, remainder) | about 11.5 to 13.1 ms | about 11.6 ms |

- Sources: `m7.21c/q_*_iq4.log`, `m7.21b/c_*_static*.log`, `m7.21b/g_1_final.log` (desktop) and `m11.3b/` (headless). The two columns used different prompts.
- The expert phases come from the 160-slot profile (`m7.21c/phase_160.log:39,41,101,103`), interpolated to the mean window size. For the desktop they are scaled by 60/52, which is an assumption.
- Cross-check by phase profile, 60 workgroups, N=3: the expert phases take 4552.2 µs at 119 slots and 3990.0 at 160 (`docs/reports/task_m7.21b_report.md`, "Rejected"; `docs/archive/MASTER_PLAN.md:1392`). That is about 39 µs per missed selection, the same as the short-prompt value.

**Inside the expert phases when everything hits** (N=3, 160 slots, 3990.0 µs):

| Part | Time | Basis |
|---|---:|---|
| Reading the weights at the full 616 GB/s | about 1.87 ms | D: 16.9 distinct experts x 40 layers x 1,703,936 B; `docs/archive/MASTER_PLAN.md:289,379` |
| Dequantization and dot products, at most | about 0.87 ms | E: vector instructions plus LDS waits in the thread trace, 31.2 % of gate/up and 11.1 % of down (`docs/reports/task_m7.14a_profile.md:166,168`) |
| Latency, waiting at barriers, imbalance | the rest | not separable with existing data |

Waiting for memory is 50.7 % of the traced cycles in gate/up and 60.2 % in down (same lines). The trace cannot tell dequantization from the dot product.

### The +7.03 % of UD-IQ3_XXS

Source: `docs/reports/task_m7.21b_report.md:41`, also `docs/archive/MASTER_PLAN.md:1391`. 12 prompts twice, desktop, interval +3.66 to +10.41. More than the format differed:

- 143 slots instead of 119 (`task_m7.21b_report.md:40`), and experts of 0.8125 times the mean size (file headers).
- Its dense weights are larger: 2,254,352,896 against 2,113,450,496 B (file headers).
- Its kernel lacks the later speculative-window improvements (`task_m7.17_report.md:87`, `task_m7.20_report.md:15`).
- It produced other texts, so draft acceptance differs. Prefill staging was off. Quality was not measured.

The gain came from fewer misses, not faster arithmetic. Missed selections per round fell from 78.25 to 47.66. The wait without misses did not fall: 15.985 against 15.742 ms on short prompts, although the missing kernel improvements may hide a small gain.

## 2. Upper bounds

### Check of the cache simulation

`scripts/study/m12_2_cache_sim.cpp` replays recorded routing through a model of the engine's cache: decayed usage scores, 64 refills in flight, 24 slot rows lent to each prefill, and a new domain for every request. Two traces: the M2.3 corpus (40,960 tokens) and the M10.1 agent traffic (10,451 tokens).

| Missed selections per evaluated token | 119 slots | 143 slots | 188 slots |
|---|---:|---:|---:|
| Measured (M, section 1) | 28.7 | 17.7 (UD-IQ3_XXS) | 5.18 |
| Simulated, corpus | 29.40 | 20.93 | 8.73 |
| Simulated, agent traffic | 17.81 | 11.08 | 4.76 |

- The refill delay of one pass was chosen because it matches the 119-slot value. Two passes give 42.25. So 119 slots is a fit, not a validation.
- The simulation understates what extra slots bring: 143 slots leave 71 % (corpus) or 62 % (agent) of the misses, measured 62 %.
- I therefore use only simulated *ratios*, with two ends:
  - **Low:** the smaller simulated saving, the low miss cost, no faster expert arithmetic.
  - **High:** the saving stretched to match the measured 143-slot ratio, the high miss cost, and expert phases that speed up as much as UD-IQ2_XXS showed (0.289 % less time per 1 % less data; D from `m3.8/mono_us_per_pass.md` and `m7.7/slots188.log:65,66`, different builds).

### Decode

| Design | Desktop | Headless | Label |
|---|---:|---:|---|
| **(a) All experts smaller** | | | |
| size 0.95 | +0.5 to +2.5 % | +0.5 to +1.6 % | E |
| size 0.924 (best case that passes the gate, section 3) | **+1.1 to +4.4 %** | **+0.7 to +2.3 %** | E |
| size 0.8125 (as UD-IQ3_XXS; measured +7.03 % on the desktop) | +3.2 to +10.8 % | +1.5 to +4.8 % | E |
| size 0.5337 (as UD-IQ2_XXS) | +9.7 to +30.3 % | +4.2 to +7.6 % | E |
| limit: every miss gone, nothing else faster | +17.7 to +28.7 % | +4.2 % | D |
| **(b) Same size, arithmetic completely free** | at most +4.9 % | at most +5.2 % | E |
| **(c) Mixed by hotness**, small = 0.8125 | | | |
| 128 hottest full size, rest small (mean 0.906) | +0.4 to +2.0 % | +0.6 to +1.9 % | E |
| 128 hottest small, rest full size (mean 0.906) | +2.5 to +8.5 % | +0.6 to +2.4 % | E |
| **(c) Mixed by hotness**, small = 0.5337 | | | |
| 128 hottest full size, rest small (mean 0.767) | +1.2 to +5.3 % | +0.8 to +4.8 % | E |
| 128 hottest small, rest full size (mean 0.767) | +6.1 to +18.5 % | +1.0 to +5.0 % | E |
| **(d) Dense Q8_0 weights to Q6_K** | +3.1 %, at most +6.6 % | +3.5 %, at most +7.5 % | E |

All rows: `bench/results/m12.2/bounds.md`, from `scripts/study/m12_2_bounds.py`.

- **(b)** removes all vector instructions and LDS waits, including the dot products, which any format needs. A real format gets a fraction of it.
- **(c)** Cold experts are rarely in the cache, so shrinking them frees almost no slots. Shrinking the hot ones works, but they carry the output: the 128 hottest take 92.37 % of the selections, or 81.18 % when hotness comes from other domains (D, corpus). The simulation packs mixed sizes perfectly, which a real allocator would not.
- **(d)** The 49 % response used for the first number compares two files and two builds (`m3.8/mono_us_per_pass.md`, `m7.8/table_final.md`). It also frees about 201 MB, or 2.9 slots per layer, which is not included.

### Prefill

| | Desktop, 17,881 tokens | Headless, 16K |
|---|---:|---:|
| Today (M) | 5245.4 ms, 3408.9 tok/s (`task_m6.13b_report.md:3`) | 4,629.8 tok/s (`task_m6.13a_report.md:20`) |
| Size 0.924 | about +7.4 % (E) | below the limit |
| Size 0.8125 | about +17.6 % (E) | below the limit |
| Limit | about +35.8 % (E): the headless rate | about +5.9 % (E): no visible copying |

- A smaller format helps only by copying less over PCIe. The estimate uses the copy model of `task_m6.13a_report.md` section 4: 0.0599 ms per expert, 4.27 ms per layer and chunk hidden behind other work. The 4.27 ms is itself an estimate.
- The arithmetic does not get faster: UD-IQ2_XXS with all experts in VRAM reached 2,623.6 tok/s at 16K, UD-IQ4_XS with the cache 2,663.3 on the same build (M, `task_m6.2_report.md:73,78`).

## 3. Quality

**The gate** (`docs/archive/MASTER_PLAN.md`, D14): KL against a Q8_0 or BF16 reference no worse than the UD file it replaces, at equal or smaller size.

**It cannot be run today.** On disk are UD-IQ4_XS, UD-IQ3_XXS, UD-IQ2_XXS and the abliterated AD-IQ4_XS, which is a different model. There is no Q8_0 or BF16 file. The best routed experts we have are the UD-IQ4_XS ones, and requantizing those adds a second error on top of the first.

| Cost of a proper reference | |
|---|---|
| Download, Q8_0 | 38,232,743,776 B, plus 21,760,487,616 B for its engram shard (Hugging Face listing) |
| Download, BF16 | 112,810,988,000 B in three shards |
| Disk | 916 GB free, enough |
| RAM | Q8_0 does not fit in 30 GB, so the CPU reference would re-read it from disk for every batch of 512 tokens |
| Time per KL run, 40,960 tokens | 767.6 s for UD-IQ4_XS today (M, `m2.3/ref-f32/run.log`). For Q8_0 add up to about 11 s per batch, 80 batches (E, 3.49 GB/s) |

**How small can the experts be at the same error?** I quantized 30 shared-expert matrices, which are on disk in Q8_0, with ggml (`scripts/study/m12_2_sqnr.py`, `bench/results/m12.2/sqnr.md`):

| Format | Bits per weight | Error, real weights (M) | Error, Gaussian (M) |
|---|---:|---:|---:|
| Q4_K | 4.5000 | -21.97 dB | -23.00 dB |
| IQ4_XS | 4.2500 | -21.36 dB | -22.42 dB |
| IQ3_S | 3.4375 | -16.29 dB | -17.27 dB |
| IQ3_XXS | 3.0625 | -14.18 dB | -14.82 dB |

- **Practical limit, size about 0.924 (E).** Trellis codes are among the best published. [QTIP](https://arxiv.org/html/2406.11235v4) (Table 2) reaches an error of 0.0055 on Gaussian data at 4 bits, -22.6 dB. Matching today's two formats would take about 3.97 and 4.07 bits instead of 4.25 and 4.5. This ignores all side data.
- **Theoretical limit, size about 0.827 (D).** This is the Gaussian rate-distortion bound at today's error on the real weights. Real weights are not exactly Gaussian, so it is a guide, not a proof.
- UD-IQ3_XXS experts, at 0.8125, are below even that limit. Its first 24 layers use IQ3_XXS and IQ3_S, which have 7.18 and 5.68 dB more error in the table than the IQ4_XS and Q4_K they replace. So a file of that size should not be expected to pass.
- Trellis codes decode through state and tables, which costs time in exactly the phases we want faster.
- Limits of this argument: shared experts stand in for routed ones, no importance matrix was used, and weight error is not KL.

**KL evidence we have:** UD-IQ2_XXS against UD-IQ4_XS has a mean KL of 0.320822, p99 4.100258 and 86.3068 % top-1 agreement (M, `m2.2/oracle_iq2xxs_10_write.log`), so sizes near 0.53 are out. UD-IQ3_XXS was never measured.

**By design:** (a) passes only with a better code, to about 0.924. (b) can pass if the new code is as accurate at the same size. (c) adds error wherever experts shrink; making others larger to compensate gives the slots back. (d) can only add error, because the Q8_0 weights become less exact while everything else stays.

## 4. Recommendation

**Build nothing for D14. Keep it closed unless the quality gate changes.**

| Design | Why not |
|---|---|
| (a) smaller experts | About +1 to +4 % decode for a trellis quantizer, a new kernel, and a reference download of at least 38 GB |
| (b) cheaper decoding | Below 5 % even if arithmetic were free |
| (c) mixed by hotness | Harmless where it does not help, harmful where it does |
| (d) dense Q6_K | About +3 %, and it fails the gate by construction |

M7.21b used a preset limit of 10 % for accepting a lower-quality file. No design that can pass the gate comes near it.

**No GPU measurement is needed for this decision.** If lower quality is acceptable for a faster desktop, the smallest experiment is the existing UD-IQ3_XXS file, which needs no new format:

1. **Quality, CPU only.** Run from the main checkout. Probably 13 to 17 minutes with 12 threads (E, from the two runs above). It needs more than 4 GB of RAM, so it goes through the lock:
   ```
   mkdir -p bench/results/m12.2
   nice -n 19 ionice -c 3 scripts/gpu_run.sh build_release/maavo-ref --threads 12 \
     --model ~/ai/models/gguf/unsloth-qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
     --kl-base bench/results/m2.3/ref-f32/base.kld --report bench/results/m12.2/kl_iq3xxs.json
   ```
   This gives the KL against UD-IQ4_XS, not against the original model.
2. **Speed, GPU.** Repeat the four arms of `bench/results/m7.21c/queue.sh` on a current build, without `--prefill-stage 0` and with a new output folder (`O=`; the script would overwrite the old logs). M12.1 lifted the staging limit (`task_m12.1_report.md:71,77`), so prefill should now run with staging on; that was not tested with this file. The four arms took about 9.5 minutes last time (log time stamps).

- **Acceptance:** decode at least +10 % with the interval above zero, or prefill of the 28,331-token prompt at least +10 % faster than UD-IQ4_XS, and an acceptable KL divergence.
- **Expected:** decode near the measured +7.03 %, prefill about +17.6 % (E). Effort: no code, about half an hour of machine time.

## 5. Not done

- The commands in section 4 were not run.
- Beyond QTIP's Table 2, the quantization literature was only skimmed.
- No KL was measured for any new format or mix, and no trellis code was tried on our weights.
- The simulator does not model prefetch, the MTP layer's experts or several sessions.
- Moving the attention gate weights (Q5_K, 519,045,120 B) or the output head to smaller types was not estimated separately. The gate problem of (d) applies to them too.

## 6. Addendum: the two commands of section 4 were run

2026-12-22, main at 3115a44 plus the handoff commit. Raw data in `bench/results/m12.2/kl_iq3xxs.*` and `speed_iq3xxs/`.

- **Quality of UD-IQ3_XXS against UD-IQ4_XS:** 20,470 scored positions, mean KLD 0.125786, p99 1.921849, top-1 agreement 91.8466 %.
- **Speed on the desktop,** 11 prompts, order A B B A, 119 against 143 slots, prefill staging on for both: decode +4.52 % [+1.79, +7.26]; prefill of 13,348 and 13,343 tokens 3,889.6 and 3,902.8 against 3,624.7 and 3,739.7 tok/s. `scripts/bench/m121_models.sh` was used instead of the M7.21c queue. The third run ended at load 3.54; without it +4.46 % [+1.73, +7.20].
- The acceptance test of section 4 (at least +10 %) is not met. The prefill gain was estimated at about +17.6 % for a 17,881-token prompt; measured on 13.3K tokens it is +7.3 and +4.4 %.
