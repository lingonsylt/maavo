# Task M9.6 report: hybrid CPU+GPU expert compute (study, prototype level)

Scope: question 1 (CPU expert throughput on this machine), question 2 (model of the gain for short prefill chunks and for decode), question 3
(recommendation). Nothing in `src/engine`, `src/kernels` or any production path was changed. Tags follow the plan: [MEASURED] has a result file,
[ESTIMATE] is derived and not measured on the engine.

## Summary

1. **CPU expert throughput [MEASURED].** One Zen 4 core computes one full expert (gate/up IQ4_XS, down Q4_K, SiLU-gated, two-term int8 activations as the GPU kernels
   use them) for T = 1 token in 128 µs (13.3 GB/s of weights). Six cores reach 57.6 GB/s at T = 1, which is the DDR5 streaming-read ceiling of this
   machine (58.3 GB/s, reached by a single core already). Cost then grows with T because the kernel becomes compute-bound: aggregate 29.6 / 38.7 / 65.3 / 118.6 µs
   per expert at T = 1 / 2 / 4 / 8 on 6 threads, against 60 µs per expert for PCIe (28.4 GB/s) and 63 µs for a zero-copy read. The CPU beats PCIe per
   expert only for T up to about 3 tokens, and then only with all 6 cores busy.
2. **The 209–229 ms floor of a short chunk is mostly PCIe traffic that routing does not need [MEASURED + ESTIMATE].** Chunks of 48 tokens or more stage *all*
   non-resident experts of a layer (81 per layer, 3,240 per chunk, `experts staged 3240` in the profile) one layer ahead, before the router has run. Routing of
   a 64-token chunk touches only about 2 to 10 of those 81 (128 tokens: 5 to 13; 256 tokens: 8 to 19; corpus routing and three resident-set assumptions, section 3.1). The staging copy also slows
   the main-stream kernels: the non-MoE phases cost 2.2 to 3.5× more with staging than in the zero-copy run (section 2).
3. **Recommendation: do not build the CPU lane for decode (gain at most 0.4 to 0.9% of a token), and do not build it first for short chunks.** The bigger, cheaper
   lever is a GPU-only change: fetch only the experts the chunk routes to, after the router (section 4). Estimated floor 92 to 138 ms at 64 to 128 tokens (70 to 107 ms if the fetch is hidden behind the GEMM) against
   209 to 229 ms today. A CPU lane on top of that gains a further 10 to 20 ms per chunk and costs a bit-exactness problem.

## 1. CPU expert benchmark

### 1.1 What was built

| File | Content |
| --- | --- |
| `scripts/study/m9_6_cpu_expert.cpp` | Standalone tool: AVX-512 VNNI expert kernel, correctness check, throughput, latency (rows split over threads), barrier cost, DDR streaming ceiling |
| `scripts/study/m9_6_gpu_stream.hip` | GPU kernel streaming 1.7 MB expert-sized records from a pinned host buffer, zero-copy (the concurrent condition) |
| `scripts/study/m9_6_build.sh` | Builds both (plain `g++` / `hipcc`, no CMake target) |
| `scripts/study/m9_6_measure_a.sh`, `_b.sh`, `_c.sh`, `_d.sh`, `m9_6_stream_sweep.sh`, `m9_6_gpu_window.py` | The measurement batches (one lock hold each) and the window summary |
| `scripts/study/m9_6_model.py` | The short-chunk model (real routing, measured CPU cost) |

Kernel (read from the real `UD-IQ4_XS` file, layers 10–13 copied into a 1.74 GB anonymous THP buffer in the layout of one expert record:
gate 557,056 B, up 557,056 B, down 589,824 B = 1,703,936 B; the ggml block layouts of `src/core/quant/blocks.h`, no repacking):
- Activations are quantized per 32-element block into two int8 terms (hi, and the quantized residual), the arithmetic of `quantize_x.hip` (`-ffp-contract=off`). A token is
  two virtual tokens, so cost per token is twice the single-term cost.
- IQ4_XS: nibbles looked up with `vpshufb` in a table of (kvalue + 128) as u8, `vpdpbusd` against the int8 activation, the +128 offset removed by initialising the int32
  accumulator with −128·Σx per 32-block; 6-bit sub-block scales decoded with `pdep`. Q4_K: raw nibbles as u8, scales and minima decoded with ggml's mask trick, minima
  applied in fp32 from the activation block sums.
- Tile: 4 weight rows × 2 virtual tokens in registers; weights are decoded once per tile and chunk of 2 virtual tokens. Three tile shapes were compared on
  one thread (4×2, 2×4, 4×4); 4×2 won and is the default. The kernel is not tuned further.
- SiLU uses an AVX-512 polynomial `expf` (max relative error 1.1e-7 over [−20, 20]).

### 1.2 Correctness [MEASURED, `bench/results/m9.6/check.txt`]

Three random experts, T = 1, 2, 4, 8, activations N(0,1) with three ×10 outlier channels, reference in double precision from `quant::dequantize` (the
repository's dequantizers) with fp32 activations:

| | rel. L2 error of the 2,048-vector, kernel against | |
| --- | --- | --- |
| two-term activations (default) | fp32 reference: 4.6e-5 to 4.9e-5 | against the same computation done in double on the quantized activations and the quantized h: 2.0e-7 to 2.3e-7 |
| single-term activations | fp32 reference: 1.2e-2 to 1.3e-2 | 1.9e-7 to 2.4e-7 |

So the kernel computes exactly what its quantized inputs define, to fp32 accumulation rounding (about 2e-7 relative); the remaining 4.6e-5 is the two-term activation
quantization the GPU kernels also have (single-term would be 1.3e-2, which is why M2.4 chose two terms). This is **not** bit-identical to the GPU kernels (section 4.4).

### 1.3 Throughput table [MEASURED]

Conditions: `bench/results/m9.6/batchA_run1.txt`, GPU idle, under `scripts/gpu_run.sh`, `UD-IQ4_XS` experts from a 1,024-expert pool (1.74 GB, random picks, so every
expert is cold in cache), threads pinned to logical CPUs 0..n−1 (0–5 are the 6 cores, 6–11 their SMT siblings), 2 s per cell, 0.3 s warm-up. Load average
at the start 2.91. Other (non-GPU) work on the machine was not controlled: the desktop compositor and a browser used about 0.6 and 0.5 cores.
Two-term activations. Cell = GB/s of expert weights consumed (aggregate µs per expert, i.e. wall time / experts finished):

| threads | T = 1 | T = 2 | T = 4 | T = 8 |
| --- | --- | --- | --- | --- |
| 1 | 13.3 (127.6) | 8.0 (212.4) | 4.4 (386.6) | 2.4 (708.4) |
| 2 | 25.6 (66.6) | 15.5 (109.6) | 8.9 (191.6) | 4.7 (360.1) |
| 3 | 36.9 (46.2) | 23.1 (73.7) | 13.5 (126.2) | 7.6 (224.4) |
| 4 | 46.8 (36.4) | 31.0 (54.9) | 18.2 (93.4) | 10.2 (167.4) |
| 5 | 54.5 (31.2) | 38.0 (44.8) | 22.1 (77.1) | 12.3 (138.1) |
| 6 | 57.6 (29.6) | 44.0 (38.7) | 26.1 (65.3) | 14.4 (118.6) |
| 12 | 57.0 (29.9) | 48.0 (35.5) | 27.8 (61.3) | 15.2 (111.9) |
| 6, single-term | 58.9 (28.9) | 56.1 (30.4) | 43.6 (39.1) | 26.0 (65.5) |

- **DDR5 streaming read ceiling: 58.3 GB/s** (plain AVX-512 loads over the 1.74 GB buffer; 57.2–57.5 GB/s with 1 thread, 58.0–58.7 GB/s with 2 to 12 threads). A single core
  already reaches it; more threads add nothing.
- At T = 1 the kernel is memory-bound from 5 cores on (54.5 → 57.6 GB/s). From T = 2 on it is compute-bound: about 83 µs per additional token and expert per core
  (two-term), i.e. 71 to 76 GMAC/s per core. Six cores at T = 8 deliver 14.4 GB/s, half of the PCIe rate. SMT (12 threads) adds 0 to 9%.
- Single-term activations would halve the cost per token but give 1.3e-2 error: not an option while the GPU path is two-term.
- Where the time of one expert goes on one thread, T = 1: gate+up 86 µs (12.96 GB/s), down 42 µs (13.9 GB/s), SiLU and quantization of h 0.5 µs, quantization and layout of the input
  vector 1.4 µs (once per layer, shared by all experts). At T = 8: 377 + 323 µs (`batchA_run1.txt`, "single thread split").
- Barrier cost between 6 pinned spinning threads: 0.22 µs (2 threads 0.02 µs, 4 threads 0.10 µs, 12 threads 1.8 µs); start plus finish handshake of a job 0.27 µs at 6 threads.

### 1.4 With a GPU kernel reading the pinned store concurrently [MEASURED, `batchB_run1.txt`]

`m9_6_gpu_stream` reads random 1.7 MB records of its own 1.74 GB pinned buffer (`hipHostMalloc`, default flags) with 240 workgroups. Paired runs: idle, then the same
command while the streamer runs (window of the CPU command only). **The streamer reaches 19.5 GB/s alone, not the 28 GB/s of M0.2 / M10.1.** The cause was not found:
60 to 480 workgroups, 4/8/16 loads in flight per thread and pool sizes of 128 MB to 1.74 GB all give 19.3–19.6 GB/s (`stream_sweep.txt`, `stream_sweep2.txt`). The
interference numbers below are therefore for a 19.5 GB/s GPU lane, not 28 GB/s.

| CPU command (6 threads unless noted) | CPU alone | CPU with GPU streaming | GPU stream alone → with CPU running |
| --- | --- | --- | --- |
| plain streaming read | 58.3 GB/s | 56.3 GB/s (−3.4%) | 19.5 → 16.3 GB/s (−17%) |
| expert compute T = 1 (aggregate µs per expert) | 57.97 GB/s (29.4) | 53.88 GB/s (31.6), −7% | 19.5 → 18.0 (−8%) |
| expert compute T = 2 | 43.7 GB/s (39.0) | 41.0 GB/s (41.5) | 19.5 → 19.2 |
| expert compute T = 4 | 26.4 GB/s (64.5) | 25.0 GB/s (68.1) | 19.5 → 19.5 |
| expert compute T = 8 | 14.4 GB/s (118.4) | 13.6 GB/s (125.2) | 19.5 → 19.5 |
| 12 threads, T = 1 | 56.6 GB/s | 53.6 GB/s | 19.5 → 16.9 |
| 3 threads, T = 1 | 36.2 GB/s (47.1) | 33.3 GB/s (51.1) | 19.5 → 19.5 |
| latency, 4 experts, T = 1, 6 threads | 142.5 µs | 149.5 µs | |
| latency, 4 experts, T = 1, 3 threads | 190.8 µs | 231.4 µs | |

The two lanes mostly add, but not fully: the total DDR traffic when the CPU streams at full rate is 56.3 + 16.3 = 72.6 GB/s (T = 1 expert compute: 53.9 + 18.0 = 71.9 GB/s) against 58.3 GB/s for the CPU
alone. Both lanes share the same DDR5, so with a 28 GB/s PCIe lane the CPU lane would get less than the 54–56 GB/s above (the memory total at which they saturate
is at least 73 GB/s; its limit was not found). For T ≥ 2 the CPU is compute-bound and hardly notices the GPU stream (−3 to −6%).
Load average at the start of batch B was 3.96 (above the limit of 3, caused by my own batch A just before it); the comparison is paired within the batch.

### 1.5 Latency mode: one layer call with the rows split over threads [MEASURED, `batchA_run1.txt`]

Includes quantizing the input on every thread, gate/up, SiLU, quantizing h on every thread, down, two barriers and the job dispatch. Median µs, two-term:

| experts E, tokens per expert T | 1 thread | 2 | 4 | 6 | 12 |
| --- | --- | --- | --- | --- | --- |
| E = 1, T = 1 | 128.6 | 83.7 | 43.3 | 37.8 | 34.7 |
| E = 1, T = 2 | 253.3 | 131.2 | 67.9 | 55.8 | 51.4 |
| E = 1, T = 4 | 442.1 | 231.7 | 109.1 | 90.5 | 84.5 |
| E = 1, T = 8 | 721.9 | 425.3 | 228.6 | 160.9 | 136.0 |
| E = 4, T = 1 | 521.2 | 273.7 | 167.3 | 143.7 | 127.3 |
| E = 8, T = 1 | 1,032.6 | 548.8 | 345.6 | 283.0 | 251.4 |
| E = 16, T = 1 (6 / 12 threads) | | | | 576.8 | 510.1 |
| E = 32, T = 1 (6 / 12 threads) | | | | 1,139.0 | 1,288.8 |

12 threads show long tails (p90 up to 5 to 10× the median at E ≥ 4) from SMT siblings colliding with other work; use 6 threads.

## 2. Context measured for the model

- Zero-copy and staging rates: M0.2 / M10.1 (63 µs per expert zero-copy, 72.5 µs H2D copy, 28.4 GB/s). 60 µs per expert (1.703936 MB / 28.4 GB/s) is used below.
- Chunk fixed cost: M10.1 item 6, reproduced here at depth 0 with `build_release/maavo-run`, IQ4_XS, expert cache, the production staging (`gpuprof/staged.log`):
  209.1 / 209.7 / 218.3 ms at 64 / 128 / 256 tokens.
- **Where the 209 ms go [MEASURED, `gpuprof/staged.log`, `--prefill-prof` of the last of 3 runs]** (the phase table sums to 196 ms; lend 4.6 ms and unlend 5.6 ms are separate):
  `moe route+sort` 45.8 ms (it contains the wait for the staging copy; the sort kernels themselves are a few ms), `moe gate/up` 37.1, `moe down` 24.2, `moe shared gemms` 11.2, `hc down gemm` 12.8,
  `gdn gemm in` 11.0, `moe router gemm` 9.3, `hc up+mix` 8.2, `gdn gemm out` 7.8, rest 29. At 128 tokens `moe route+sort` is 20.3 ms, at 256 tokens 6.4 ms.
  The profile ticks serialize the stream, so the phases are only a guide.
- **Staging is not routing-aware [code read, `src/engine/prefill.cpp` `prefetch()`, `prefill.h`]:** for chunks of at least `stage_min` = 48 tokens the copy stream copies every
  non-resident expert of layer il (up to `stage_cap` = 96) into a VRAM staging buffer one layer ahead, using the cache state only. The profile reports 3,240 staged per chunk = 81 per layer at every chunk size.
  81 × 1.7 MB per layer at 28.4 GB/s = 4.9 ms per layer = 195 ms per chunk, which is the floor.
- **All experts in VRAM [MEASURED, `gpuprof/iq2_vram.log`, `m9_6_measure_d.sh`]:** UD-IQ2_XXS (the plan's all-in-VRAM vehicle), `--experts vram`, batched prefill, 3 runs:
  **70.3 / 88.0 / 124.9 ms** at 64 / 128 / 256 tokens. Its experts are smaller than IQ4_XS's, so this is a lower bound for the GPU-only part G of the IQ4_XS chunk
  (G(IQ4_XS) not measured; M10.1's linear design estimate is 88 / 107 / 145 ms at 16K depth, used as the upper bound).
- **Zero-copy path (staging off) [MEASURED, `gpuprof/zerocopy.log`, `--prefill-stage 0`]:** 300.4 / 341.5 / 440.8 ms medians (min 278 / 320 / 428). The GEMM kernels then read only the experts
  the chunk routes to, straight over PCIe, and are *slower* than staging all (the MoE gate/up and down phases take 152.6 + 78.5 ms at 64 tokens), so the existing kernels do not read
  missed experts at PCIe speed at these token counts (M9.3 had found staged about 2× faster for 55 to 131 tokens). Their non-MoE phases cost 3.7 ms (hc down), 2.5 (hc up+mix), 4.9
  (gdn in), 2.4 (gdn out), 3.6 (router) against 12.8 / 8.2 / 11.0 / 7.8 / 9.3 ms in the staged run: **with the staging copy running, the unrelated main-stream kernels are 2.2 to 3.5× slower** (cause not investigated:
  contention of the 24 gather workgroups for CUs and memory is the obvious candidate).

## 3. Model of the gain

### 3.1 Short chunk, 64 to 256 tokens [MODEL on real routing; ESTIMATE for the engine]

Inputs: the routing of `bench/results/m2.3/ref-f32` (the 40,960-token corpus, teacher-forced, 10 texts of 4,096 tokens, top-8 ids of 40 layers; prompt-like routing). Resident set: top-175 or top-177
experts per layer (the engine has 256 − 81 = 175 resident normal slots at 189 slots with the lent block; 162 slots also computed). Three resident-set assumptions, per layer, chunks from the second half
of the corpus (`scripts/study/m9_6_model.py` and an inline check):

| Distinct non-resident experts a chunk routes to, per layer, resident 175 | 64 tokens | 128 | 256 |
| --- | --- | --- | --- |
| profile of the *other* half of the corpus (held-out static, pessimistic) | 9.5 | 13.3 | 18.5 |
| profile of the *same* half (oracle static) | 3.8 | 6.5 | 10.6 |
| last 1,024 tokens (what an adapted LFU cache holds) | 2.4 | 4.5 | 8.0 |
| staged today (all non-resident) | 81 | 81 | 81 |

With 162 resident (held-out): 11.7 / 16.4 / 22.8. Cross-check with M10.1 item 2: 3.91 misses per decode token at 162 slots is at most 64 × 3.91 / 40 = 6.3 per layer for 64 tokens; consistent with the lower rows.
The count touched by a real chunk is **not measured on the engine**; no counter exists. Of the touched non-resident experts at 64 tokens, 40% get 1 token, 15% 2 tokens, 13% 3–4, 11% 5–8, 21% more than 8
(held-out, 177 resident; `model_F120.txt`).

**What overlap is possible.** The MoE input of layer l is known only after layer l's attention or GDN block and the router of layer l ran on the GPU. Staging has overlapped with the previous layer only because it
needs nothing from the router. Anything that needs the routing result, which includes the CPU lane, starts after the router and sits on the layer's critical path unless the GPU has independent work
meanwhile, which is the GEMM on the resident experts (1 to 1.5 ms per layer at 64 tokens: the staged-run profile has 61 ms of MoE GEMM for 40 layers). Pipelining the CPU of layer l+1 under the GPU of layer l is impossible: layer l+1's input is layer l's output.
Per layer the CPU lane costs:
- D2H of the layer input: the GPU can write it into pinned host memory itself (64 to 256 tokens × 2,048 × 4 B = 0.5 to 2 MB, or the int8 two-term form: 0.26 to 1 MB plus scales),
  at 24–28 GB/s 20 to 80 µs;
- on the host, input layout and quantization (1.4 µs per token on one thread, parallel over 6 threads) and the expert compute;
- H2D of the per-(token, expert) results, then a flag round trip (1.72 µs, M0.2);
- the same again for each layer: 40 round trips per chunk.
I assume a fixed 120 µs per layer for these (60 µs and 200 µs also computed) [ESTIMATE: no GPU-to-host protocol was measured].

**Policies, per layer, after the router, microseconds** (`model_F120.txt`; CPU cost from the table of 1.3 with a GPU stream running: 31.6 / 41.5 / 68.1 / 125.2 µs per expert at T = 1 / 2 / 4 / 8, interpolated
linearly, extrapolated above 8 with the 4→8 slope; PCIe 60 µs per expert; resident 177, held-out profile):

| chunk | touched non-resident | PCIe only (fetch after router) | CPU only (F = 120) | best split between the lanes (oracle k) | extra ms per chunk: PCIe only / best split |
| --- | --- | --- | --- | --- | --- |
| 64 | 9.1 | 547 | 1,188 | 290 | 21.9 / 11.6 |
| 128 | 12.8 | 769 | 2,182 | 379 | 30.8 / 15.2 |
| 256 | 17.8 | 1,066 | 4,135 | 502 | 42.7 / 20.1 |

F = 60 µs gives 10.4 / 13.9 / 18.9 ms for the best split, F = 200 µs gives 13.3 / 16.9 / 21.8 ms. At 162 slots: 28.0 / 13.9 (64), 39.5 / 18.4 (128), 54.6 / 24.7 (256) ms. The CPU alone is never competitive (it
needs 2 to 4 ms per layer: the touched experts with more than 8 tokens cost 120 to 600 µs each). The split gains 10 to 22 ms per chunk over PCIe-only, all of it on the 1-to-2-token experts.

**Floor that replaces 219 ms [ESTIMATE].** Floor = G + the part of the fetch that is not hidden, with G from section 2 (70.3 / 88.0 / 124.9 ms measured with all experts resident for IQ2_XXS, to 88 / 107 / 145 ms design estimate for IQ4_XS):

| chunk | today (measured, 16K–58K) | G | + PCIe-only fetch after the router, serial | + best CPU/PCIe split, serial | + fetch fully hidden behind the resident-expert GEMM |
| --- | --- | --- | --- | --- | --- |
| 64 | 209–228 ms | 70–88 | 92–110 ms | 82–100 ms | 70–88 ms |
| 128 | 210–229 ms | 88–107 | 119–138 ms | 103–122 ms | 88–107 ms |
| 256 | 218–241 ms | 125–145 | 168–188 ms | 145–165 ms | 125–145 ms |

(depth adds about 10 ms per 16K; the lend and unlend of about 10 ms are inside G.) The estimate assumes the new fetch moves experts at the 28 GB/s of the existing gather kernel and that the staging-induced slowdown of the
other kernels disappears with a 5 to 10 times smaller copy; neither is measured. Compared with a PCIe-only touched fetch, the CPU lane is worth 10 to 22 ms per chunk (9 to 12% of the floor), and nothing if the fetch can be hidden behind the GEMM of the resident experts.

### 3.2 Decode [MODEL on measured latency; ESTIMATE]

Misses: 3.91 per token at 162 slots, 1.67 at 189 slots (M10.1 item 2), of 320 selections per token: a layer has a miss in about 10% of the tokens, usually one expert. A zero-copy miss costs about 61 to 63 µs of stall (M0.2 63 µs per
expert; M10.1 used 61 µs); a plain token pass is about 8.4 ms (M3.7, N = 1) so the miss stall is 238 µs per token (2.8%) at 162 slots and 102 µs (1.2%) at 189 slots.

CPU path per missing expert at T = 1 (6 pinned threads, spinning on a flag in pinned memory; measured parts in bold):

| step | µs |
| --- | --- |
| GPU decides on the device that the layer has a miss and writes the quantized input (two-term, 2 × 2,048 int8 + 2 × 64 scales ≈ 4.6 KB) into pinned host memory, sets a flag | 1.7 (flag round trip, M0.2) + about 1–3 for the posted writes |
| **CPU: input quantization/layout, gate/up, SiLU, down, 2 barriers** (`lat E=1 T=1`, 6 threads) | **37.8** (4 threads 43.3, 12 threads 34.7) |
| CPU writes the 8 KB result and a flag, the GPU workgroups poll it (host memory read from the GPU) | 1.7 + about 2–4 |
| total on the critical path | about 45 to 50 |

against 61 to 63 µs for the zero-copy read. The saving is 11 to 18 µs per miss event; two misses in one layer (both lanes busy at once) save up to about 45 µs. For 3.9 misses per token that is at most
about 3.9 × 18 = 70 µs per token (0.8% of 8.4 ms); at 189 slots at most about 30 µs (0.35%). Both are upper bounds that assume no extra GPU cost for polling. Against that: six cores spin at 100% for the whole decode, and the decode host thread shares the
CPU; the CPU lane's T grows with verify windows (N = 4: 2 to 4 tokens per expert: 55.8 µs at T = 2, 90.5 µs at T = 4 with 6 threads) so beyond T = 3 the CPU is slower than the PCIe lane.

The per-layer sync cost inside a persistent kernel: the existing barrier is 0.74 µs (M0.2), the flag round trip to the host 1.72 µs, so a layer that has no miss pays nothing (the check is on the device) and a layer with a miss pays at least
2 × 1.72 µs plus the data transfers, about 5 to 10 µs, on top of the 38 µs compute, i.e. 12 to 25% of the time it is meant to save is already sync cost. **Decode: not worth building.**

## 4. Recommendation

### 4.1 Build or not

- **Decode: no.** At most 0.4 to 0.9% of a token, with 6 cores spinning and a device-to-host protocol inside the persistent kernel to maintain.
- **Short prefill chunks, CPU lane: not as the first step.** Section 3.1 shows that the 209–229 ms are 81 experts per layer staged to serve 4 to 19 touched ones. The change that removes most of the floor needs no CPU at all
  (4.2). A CPU lane on top gains 10 to 22 ms per chunk (9 to 12%) at best, and nothing if the fetch can be hidden behind the resident-expert GEMM.
- **Revisit the CPU lane only if** after 4.2 the measured per-layer fetch of the touched experts is the largest remaining item and cannot be hidden. The CPU lane would then serve only the experts with 1 to 2 tokens (55% of the touched experts),
  at 30 to 40 µs aggregate each on 6 threads.

### 4.2 The GPU-only alternative the data points to [ESTIMATE, not built]

After `pf_route` and `pf_sort_count` of layer l, a small device kernel lists the non-resident experts with at least one token (it has the counts and the cache table), and `pf_stage_gather` copies exactly those (`k` read from the
device list instead of the host list) into the staging buffer on the copy stream, while the GEMM of the resident experts of the layer runs on the main stream; the GEMM of the staged experts follows. Expected: 4 to 19 experts per layer instead of 81, and PCIe traffic cut 4 to 20 times. This
needs the device-side list (the host list `h_stage_list` is filled before the router) and the two-part GEMM launch. Effort estimate: one task (3 to 5 days of agent work), including a counter of touched non-resident experts per layer (off by default) to replace the model of 3.1 by a measurement before the rest is built.

### 4.3 If the CPU lane is built anyway: design sketch

- **Where the split happens:** on the device, after `pf_sort_count`: non-resident experts with 1 to `Tcut` (2 to 3) tokens go to the CPU, the other non-resident experts to the gather, the resident ones to the GEMM as now.
- **Data movement:** the GPU writes the layer input (two-term int8 plus scales, already quantized for its own use in the decode path; in prefill the activations are f16) and the (expert, token) list into pinned host memory with ordinary stores, then a sequence flag. No `hipMemcpy` on the critical path.
- **Host threads:** 6 pinned worker threads (cores 0 to 5; not SMT siblings, which gave tails), spinning on the flag with `_mm_pause`; rows of gate/up, then of down, split over the threads as in `cmd_lat`; one barrier between phases (0.22 µs). One pool for the whole prefill; threads spin only while a chunk is in flight.
- **Return path:** per-(token, expert) results (not pre-summed: so that the GPU can add them in the same order as for resident experts) in pinned memory plus a flag; a kernel on the main stream spins on the flag, then the combine kernel reads them (zero-copy reads, 8 KB per pair).
- **Memory:** the CPU reads the pinned store in place (the same bytes the GPU reads); no extra RAM. A repacked CPU-friendly layout would need a second copy (17 GB: not available) or changing the GPU kernels.
- **Exactness with respect to fp32 rounding:** the CPU kernel gives the exact integer dots and an fp32 accumulation that differs from the GPU's only in summation order (2e-7 relative, section 1.2). That is **not bit-identical to the GPU kernels, and it would make the numerics depend on the
  cache state**, because which expert goes to which lane depends on what is resident: two runs of the same prompt could differ in the last bits of the state, and the prefix-cache and spec-versus-plain exactness guarantees (M9.5b) rely on bit-identical results. For prefill there is a second problem: its MoE GEMMs run in
  f16 WMMA with f32 accumulation (`prefill_gemm.hip`: `h16 = f16(silu(acc_g) * acc_u)`), a different arithmetic from the int8 two-term path; matching the WMMA accumulation order bit for bit is not specified by the hardware. Bit-exactness might be reachable for the decode kernels (integer dots are exact; the fp32 reduction order of
  `gemv_*` and `moe_gemv` would have to be mirrored and `expf` replaced by the same function on both sides; not examined). For prefill the realistic target is "deterministic given the same split plus within fp32 noise", which the plan's keep rule would have to be relaxed for. This cost is a reason not to start with the CPU lane.
- **Expected gain:** 10 to 22 ms per short chunk over the GPU-only touched fetch (9 to 12% of a 110–170 ms floor), none for decode.
- **Effort estimate:** kernel productionization (layouts, tile choice, f16 numerics, tests): 1 task; device split, flag protocol, combine kernel, integration and exactness tests: 1 to 2 tasks. Both after 4.2.

## 5. Limits and what is not measured

- The count of touched non-resident experts per chunk comes from corpus routing and an assumed resident set, not from the engine. Floors in 3.1 are estimates.
- G(IQ4_XS) at 64/128/256 tokens is not measured; the UD-IQ2_XXS number is a lower bound and M10.1's design fit the upper bound.
- The GPU zero-copy streamer reaches 19.5 GB/s, not 28 GB/s; the interference table is for that rate. The DDR5 total at saturation was not found.
- The device-to-host and host-to-device protocol cost (F = 120 µs per layer) is an assumption; no GPU-side flag protocol was built or timed.
- The CPU kernel is a prototype: three tile shapes, no repacking, no prefetch tuning; T = 8 compute-bound at 71 GMAC/s per core. A 1.5 to 2× faster kernel would move the T ≥ 4 rows, not the T = 1 to 2 rows that matter.
- Only IQ4_XS gate/up and Q4_K down (all 40 trunk layers have these types; the MTP block has Q5_K and is not covered).
- Batch A ran at load average 2.91 and batch B at 3.96 at start (above the limit of 3 for timing batches; B is paired). The machine had unrelated work (compositor, browser) on the pinned cores. Batch C and D ran in their own lock holds.
- `bench/results/m9.6/gpuprof/` used `build_release/maavo-run` of the main tree (not my build); the profile numbers match M10.1 (209 / 210 / 219 ms).

## 6. Files

New (all off the production path, no CMake change):
- `scripts/study/m9_6_cpu_expert.cpp`, `scripts/study/m9_6_gpu_stream.hip`, `scripts/study/m9_6_build.sh`
- `scripts/study/m9_6_measure_a.sh`, `m9_6_measure_b.sh`, `m9_6_measure_c.sh`, `m9_6_measure_d.sh`, `m9_6_stream_sweep.sh`, `m9_6_gpu_window.py`, `m9_6_model.py`
- `docs/reports/task_m9.6_report.md`

Results (in the main tree, git-ignored): `bench/results/m9.6/` — `check.txt`, `batchA_run1.txt`, `batchB_run1.txt`, `stream_sweep.txt`, `stream_sweep2.txt`, `model_F120.txt`, `model_F60.txt`, `model_F200.txt`, `gpuprof/{staged,zerocopy,iq2_vram}.log`, `bin/` (built tools).

No production file was modified; the Windows side was not touched.
