# Task M10.1 report: measurements for the concurrency design (items 2 to 6; item 1 out of scope)

Date 2026-12-16, build `build_m101` (HEAD 2e0b41a plus the off-by-default debug hooks listed at the end), production
arguments of `scripts/serve.sh` on port 8097 under `scripts/gpu_run.sh`. All raw outputs are in
`bench/results/m10.1/` (git-ignored).

Tags: **[MEASURED]** from a log or dump in `bench/results/m10.1/`; **[DERIVED]** arithmetic on measured numbers;
**[ESTIMATE]** a model output. Item 1 (N=5..8 phase_bench prototype and the paged `kv_addr` overhead) was not done: it
waits for M7.17. So the M10.5 gate is still open (section 7).

Load: the machine was shared with M7.17 batches. Counts (routes, acceptance, churn) do not depend on load. The
timing numbers of item 6 were taken at a 1-minute load average of 2.8 to 3.4 (load limit 3);
spread between the 4 runs of a size was at most 1.5% (usually below 0.5%), so the numbers are usable, but they are
marked as such below. `uptime` lines are in the logs.

## Summary of what changed in the design

| Design assumption | Measured | Effect |
| --- | --- | --- |
| Cross-session union at C=2..4 (corpus): 15.02 / 27.09 for C=2 / 4 at w=1 | 14.89 / 26.33 (real traffic) | same |
| Same-sequence window union N=2..4: 11.73 / 14.87 / 17.60 | 12.81 / 16.92 / 20.55 | larger, so the cross-session **excess** ΔU is smaller: 2.58 (design 4.04) for C=2 k=1, 5.78 (9.49) for C=4 k=0 |
| Expert misses per token grow 2.7× from C=1 to C=4 at 162 slots (2.80 → 7.50) | 1.23× (3.91 → 4.81) | the miss stall of §2.8 is about half |
| Acceptance at T=1.0 unknown | tokens per round 1.7685 / 2.2897 / 2.5912 for k = 1 / 2 / 3 | C=1 reference 120.9 tok/s (T0: 126.7) |
| Chunk time t(c) = 69.3 + 0.2966 c ms | floor of 209 to 229 ms for c ≤ 128, then linear above 1024 with an 88 to 98 ms intercept | small chunks cost 2 to 3× the design value; c = 1024 and above agree |
| Selection churn ≤ 17.9 new blocks per token per layer, 2048-block cache enough | 170 to 195 new per token per layer; a 2048-block LRU cache misses 34 (32K) / 65 (58K); 4096 blocks: 5.8 / 17.1 | the block cache works only with about 4096 blocks per layer (about 2× the design's memory) |
| D2H 24.4 GB/s assumed | 27.4 GB/s (full park, 902 MiB in 34.52 ms), 28.3 GB/s marginal | no new measurement needed |
| Small zero-copy reads "not known to be efficient" | 2 KiB random blocks reach 28.3 GB/s with 32 workgroups; 128 blocks in 14 µs over 16 workgroups | efficient |

## Item 2: cross-session expert union and miss rate on real interleaved agent traffic

**Method.**
- New off-by-default dump `MAAVO_M101_ROUTE=<file>` in `report_window_route` (`src/engine/engine.cpp`): per window pass,
  `int32 0x57, ntok, pos0` then `ntok × 40 × 8` router top-8 ids (uint8).
- Replay: `scripts/study/m10_1_routes.sh` runs `agent_replay.sh` with `AGENTS=4`, round robin, `--sessions 4`, plain decode
  (`--no-spec`, so every token is a real accepted token with its own routing), sampling at the server defaults
  (T 1.0, top_k 20, top_p 0.95).
- Run `r4b`: 30 turns × 4 agents = 120 requests, prompts 23,655 to 68,918 tokens, 25,708 decode tokens (agents: 6,426 / 5,239
  / 6,246 / 7,797). Run `r4` (10 turns, 40 requests, 10,451 tokens) gives the same unions within 0.4 and is the cross-check.
- Requests are the runs of consecutive positions in the dump, joined to agents by (prompt, completion) tokens from the replay
  jsonl; all 120 runs matched the server log.
- Analysis `scripts/study/m10_1_routes.py`. The streams are interleaved as the batched pass would take them: pass j takes
  tokens `[j·w, (j+1)·w)` of each of C sessions.
- The union is the mean over the 40 layers of the distinct experts per layer. The cache simulation is the design's B.2 (LFU with
  decay, half-life 125, layers 0, 4, …, 36, a missed expert replaces the lowest-score resident not selected by the token), with
  the first 1,000 tokens of every stream as uncounted warm-up and the residents seeded from that warm-up.
- The script reproduces the design's corpus numbers: `CORPUS` mode on `bench/results/m2.3/ref-f32` gives 11.72 / 14.78 / 17.46
  (same sequence, n = 2..4; design 11.73 / 14.87 / 17.60) and 14.95 / 27.04 (C = 2 / 4, w = 1; design 15.02 / 27.09).

**Union per layer, C sessions × w tokens each** (new, design in brackets):

| C | w=1 | w=2 | w=3 | w=4 |
| --- | --- | --- | --- | --- |
| 2 | 14.89 (15.02) | 23.14 (21.64) | 29.80 (27.32) | 35.44 (32.05) |
| 3 | 20.94 (21.39) | 31.75 (30.68) | 40.13 (38.54) | 47.00 (44.40) |
| 4 | 26.33 (27.09) | 39.11 (38.56) | 48.67 (47.68) | 56.35 (55.83) |

Same sequence, n consecutive tokens, n = 1..8 (new, design in brackets): 8.00 (8.00), 12.81 (11.73), 16.92 (14.87),
20.55 (17.60), 23.83 (19.88), 26.81 (22.14), 29.54 (24.32), 32.07 (26.10). n = 9..12: 34.48, 36.75, 38.82, 40.72.

Check against real speculative windows (the adaptive replay `accept/ad`, windows including rejected tokens): N = 2 / 3 / 4 give
12.66 / 16.89 / 19.61 distinct experts per layer, against 12.81 / 16.92 / 20.55 from accepted tokens here and 12.91 / 16.91 /
20.29 measured on the GPU in M3.6. So real decode windows share fewer experts than the corpus's teacher-forced text, and the
design's "1.29 to 1.33× the corpus excess" is now in the data itself.

Consequence: the cross-session excess ΔU = U_cross(C, k+1) − U_single(C·(k+1)) shrinks: C=2 k=1 2.58 (4.04), C=4 k=0 5.78
(9.49), C=4 k=1 7.05 (12.46), C=4 k=2 7.95 (15.06).

**Misses**, hit % / misses per token (40 layers) / misses per pass of C tokens (design §2.8 format). Design values, from §2.8,
in brackets for the C=1 and C=4 columns.

| Slots | C=1 | C=2 | C=3 | C=4 |
| --- | --- | --- | --- | --- |
| 189 | 99.479 / 1.67 / 1.67 (1.30) | 99.408 / 1.90 / 3.79 | 99.367 / 2.03 / 6.08 | 99.340 / 2.11 / 8.44 (14.17) |
| 180 | 99.289 / 2.28 / 2.28 (1.71) | 99.189 / 2.59 / 5.19 | 99.135 / 2.77 / 8.30 | 99.107 / 2.86 / 11.43 (18.68) |
| 170 | 99.033 / 3.10 / 3.10 (2.26) | 98.897 / 3.53 / 7.06 | 98.828 / 3.75 / 11.25 | 98.795 / 3.86 / 15.42 (24.55) |
| 162 | 98.779 / 3.91 / 3.91 (2.80) | 98.615 / 4.43 / 8.86 (9.55) | 98.540 / 4.67 / 14.02 (22.05) | 98.497 / 4.81 / 19.24 (30.00) |
| 140 | 97.840 / 6.91 / 6.91 (4.79) | 97.607 / 7.66 / 15.32 (16.15) | 97.492 / 8.03 / 24.08 (36.47) | 97.431 / 8.22 / 32.88 (49.91) |
| 130 | 97.258 / 8.77 / 8.77 (6.04) | 96.990 / 9.63 / 19.27 (20.18) | 96.860 / 10.05 / 30.14 (45.29) | 96.786 / 10.29 / 41.14 (61.85) |

Reading:
- Absolute misses at C=1 are higher than the corpus simulation (3.91 against 2.80 at 162 slots). 1.67 at 189 slots is inside M4.1b's
  measured 0.99 to 2.90 per token (plain, 189 slots).
- The growth with C is much smaller than the design assumed. Per-token misses at 162 slots: C=4 is 1.23× C=1 (design 2.68×).
- A pair or group of misses of different sessions coinciding in one pass (the design's "counted twice") is rare:
  the distinct (layer, expert) misses per pass differ from the per-token total by at most 0.5% (`union_miss_per_pass` in the JSON).
- **Caveat: the agents of this replay share the harness, the system prompt and the repository** (the replay builds every
  agent's tool results from this repository's files with a different seed). Real agents on different code bases may overlap
  less. So the new numbers are an optimistic bound for C ≥ 2 and the design's corpus numbers a pessimistic one. The simulation
  leaves out the prefill routing records (which also feed the policy) and the refill latency, as the design's did.

**Stall of §2.8** (extra misses over N × the C=1 value at 189 slots, × 61 µs; N = tokens in the pass; the design counted
only C tokens per pass also for k=1, the table below counts N, which is consistent). Per session at 32K, T=1.0, new unions:

| Case | Slots | Misses per pass | Stall per pass | Per session, no stall | With stall | Design (stall) |
| --- | --- | --- | --- | --- | --- | --- |
| C=2 k=1 (N=4) | 162 | 17.73 | 0.67 ms | 80.6 to 85.4 | 78.2 to 82.7 | 0.42 ms, 78.0 to 83.9 |
| C=4 k=0 (N=4) | 162 | 19.24 | 0.77 ms | 46.4 to 49.1 | 44.8 to 47.3 | 1.51 ms, 41.2 to 44.9 |
| C=4 k=0 | 140 | 32.88 | 1.60 ms | | 43.2 to 45.5 | 2.73 ms, 39.2 to 42.6 |
| C=4 k=0 | 130 | 41.14 | 2.10 ms | | 42.3 to 44.5 | 3.46 ms, 38.1 to 41.3 |
| C=4 k=1 (N=8) | 162 | 38.46 | 1.53 ms | 44.7 to 57.8 | 43.0 to 55.1 | 1.51 ms, 41.8 to 54.7 |

With the design's own accounting (C tokens per pass) C=2 k=1 at 162 slots would be 0.34 ms. The C=2 k=1 stall is higher than the
design's because the design under-counted the 4-token pass; every other case is lower.

Expert cache vs KV trade (§4.3): C=4 loses (98.497 − 97.431) / 22 = 0.048 percentage points of hit rate per slot between 162
and 140 (design 0.071), and (32.88 − 19.24) / 22 = 0.62 extra misses per pass per row, × 61 µs = 0.038 ms per pass per row
(design 0.905 and 0.055 ms).

## Item 3: acceptance at T=1.0, top_k 20, top_p 0.95

**Method.** Server defaults (the GGUF's `general.sampling.*`; the server log notes "defaults applied"), the client sends no
sampling parameters. 2 agents, round robin, 10 turns, max 384 tokens, `--sessions 4`. Fixed draft length by `--spec-sampled-k
1 / 2 / 3`, and the adaptive controller (default clock controller). Counters: new off-by-default fields in the server's
`[req N] timing` line (`MAAVO_M101_SPECSTATS=1`: reached/accepted per draft position, histogram of accepted drafts per k).
Tokens per round = 1 + mean accepted drafts of the rounds with that k. `scripts/study/m10_1_accept.py`.
Prompts 23.7K to 66K tokens. The ± is one standard error treating rounds as independent.

| k | rounds | tokens per round | agent 0 / agent 1 | conditional acceptance a1, a2, a3 | accepted-count histogram (0..k) |
| --- | --- | --- | --- | --- | --- |
| 1 | 2,514 | **1.7685 ± 0.0084** | 1.7453 / 1.7923 | 0.7685 | 582, 1932 |
| 2 | 1,046 | **2.2897 ± 0.0266** | 2.2436 / 2.4222 | 0.7333, 0.7588 | 279, 185, 582 |
| 3 | 1,629 | **2.5912 ± 0.0306** | 2.5731 / 2.6152 | 0.7201, 0.7042, 0.7179 | 456, 347, 233, 593 |
| adaptive | 2,549 | 1.9898 overall (1.725 to 2.562 per request) | 1.884 / 2.102 | 0.742, 0.743, 0.700 | k=1: 1,402 rounds, 1.7325; k=2: 1,127 rounds, 2.3159; k=3: 20 rounds |

Compared with M5.5 (T0 / T0.7): k=1 1.7895 / 1.7494, k=2 2.2990 / 2.3180, k=3 2.7155 / 2.5330. T=1.0: 1.7685 / 2.2897 /
2.5912. So T=1.0 is close to T0.7 (k=3 2.3% higher, k=2 1.2% lower) and 4.6% below T0 at k=3. The adaptive controller at this
sampling runs mostly k=1 and k=2 (k=3 in 0.8% of rounds). The design's per-session numbers (T0 column) overstate T=1.0 by
1.2% (k=1), 0.4% (k=2), 4.8% (k=3); the C=1 k=3 reference becomes 120.9 tok/s (design 126.7); at T=1.0 the best C=1 draft length
in the model is k=2 (123.2). The adaptive run's clock-driven k means it is not reproducible; the fixed-k runs are.

## Item 4: QSA block-selection churn during decode at 32K and 58K

**Method.** The window kernel keeps one selection buffer for all layers, so a per-layer decode dump would need a kernel change
(not allowed). Two off-by-default dumps instead:
- `MAAVO_M101_SEL=<file>` in the batched prefill (`src/engine/prefill.cpp`, `qsa_layer`): the selected pooled blocks of every
  token, per QSA trunk layer (10 layers: 3, 7, …, 39). Token t's selection depends only on its own query and the earlier keys, so
  it is the selection decode would make for the same token (up to rounding near ties). Run: 4096 consecutive tokens at depth
  32,768 and at 58,000, prefix state from `maavo-run --prefill-incr`, `--ctx 131344` (int8 KV like production), text = this
  repository's sources and reports (`bench/results/m10.1/m10_corpus.txt`). Script `m10_1_chunk.sh` / `m10_1_churn2.sh`.
- `MAAVO_M101_DSEL=<file>` in `eval_window` (`src/engine/engine.cpp`): the **last** QSA layer (39) on real decode tokens of a
  2-agent plain-decode replay (3,565 tokens, positions 24K to 70K). It is the check that the prefill proxy matches decode.
- Blocks are 4 positions; a token selects 512 blocks. Metrics (`scripts/study/m10_1_churn.py`, `m10_1_dsel.py`): blocks selected
  by token t that token t−1 did not select; misses per token of an LRU cache of K blocks per layer that sees every selected block
  (the first 1,024 tokens fill the cache and are not counted); median union of G consecutive tokens divided by 512 (the M6.2
  selstat metric of design B.3).

**Result** (mean over the 10 layers; ranges are layer minimum to maximum):

| | 32,768 | 58,000 |
| --- | --- | --- |
| new blocks per token per layer, mean (median, p95) | 180.4 (171, 318) | 194.7 (187, 323) |
| per layer mean | 143 to 220 | 177 to 222 |
| union / 512 at G = 4 / 8 / 16 / 32 | 1.83 / 2.55 / 3.41 / 4.31 | 1.98 / 2.98 / 4.17 / 5.48 |
| LRU misses per token per layer, K = 512 | 182.7 | 194.7 |
| K = 1024 | 97.4 | 136.7 |
| K = 2048 | 34.1 (6.7 to 79.6) | 65.4 (32.2 to 105.9) |
| K = 4096 | **5.8** (1.1 to 18.7) | **17.1** (8.6 to 32.8) |

Design B.3 (prefill at depth 12 to 14K, F16): union / 512 at G = 32 of 2.99, marginal new blocks per token per layer 17.9, "a
2,048-block cache holds more than the G=32 union". At 32K and 58K the G=32 union is 4.31 and 5.48 (2,204 and 2,804 blocks), the
marginal rate between G = 16 and 32 is 28 (32K) and 42 (58K) new blocks per token per layer, and a 2048-block cache misses
34 to 65 per token per layer. The design's churn estimate was 2 to 4× too low at depth.

Decode check (layer 39, real decode tokens): new blocks per token 157.5 (positions below 45K: 135.1, above: 163.8); the prefill
proxy gives 154.4 (32K) and 183.8 (58K) for the same layer. LRU misses at K = 4096: 8.4 (below 45K) and 25.7 (above), against
4.4 (32K) and 22.9 (58K) from the prefill dump. The decode streams are short (about 1.4K tokens per agent, warm-up 500), so the
agreement is within 10% for churn and within the cold-start effect for the LRU. The proxy is therefore good, but decode at depth
itself is measured for one layer only; the other nine layers are by proxy.

**Zero-copy small-block read rate** (short GPU hold, 3 minutes of lock including the load check; standalone tool
`scripts/study/m10_1_zc_blocks.hip`, 1 GiB pinned host source from `hipHostMalloc` default flags against the same on VRAM, random
block placement, in-kernel `wall_clock64`; log `zc_blocks.txt`, uptime at start 3.46 load, so use as a rate, not a latency
spec):

| block | WGs | host GB/s (median of 5) | µs per block per WG | VRAM GB/s |
| --- | --- | --- | --- | --- |
| 2 KiB | 1 | 1.87 | 1.09 | 3.50 |
| 2 KiB | 8 | 10.46 | 1.57 | 25.9 |
| 2 KiB | 32 | 28.49 | 2.30 | 101.9 |
| 2 KiB | 96 | 28.69 | 6.85 | 353.7 |
| 4 KiB | 32 | 28.62 | 4.58 | 245.1 |
| 64 KiB | 8 | 28.65 | 18.3 | 121.7 |
| 1.7 MB (an expert) | 8 | 28.76 | 474 | 127.5 |

- Random 2 KiB blocks from pinned host reach the PCIe ceiling (28.3 to 28.7 GB/s, the same as an expert read) from 32
  workgroups up. A single workgroup gets 1.87 GB/s.
- One launch reading m random 2 KiB blocks (net of an empty launch, 7.9 µs): m = 16 on 16 WGs 3.1 µs, m = 128 on 16 WGs 14.2 µs,
  on 96 WGs 15.6 µs, m = 512 on 96 WGs 43.1 µs. A block miss is a K block and a V block (2 KiB each) plus two 16-byte scale reads.
- **Cost of 17 misses per layer at 58K with K = 4096**: 17 blocks × 4.1 KB = 70 KB per layer, about 2.5 µs at 28.5 GB/s, if
  spread over at least 32 workgroups; with 96 workgroups the read is latency-bound at 3 to 6 µs. For the 11 QSA layers of a token:
  well below 0.1 ms, against a pass time of 10 to 20 ms. The link is shared with the expert zero-copy reads (3.9 MB per token at
  2.3 misses × 1.7 MB); the block misses add 0.77 MB per token (11 layers × 70 KB), 20%.
- Not measured: the same read inside the real decode kernel running with the expert phases (it needs a kernel change). The tool
  says only that the PCIe path itself is not a problem for 2 KiB reads.

## Item 5: D2H bandwidth for parking (derived, no new measurement)

From `docs/reports/task_m10.2b_report.md` (`copy ms`, the copy part of `park_ms`):

| Case | MiB | copy ms | GB/s |
| --- | --- | --- | --- |
| 30.2K full | 491.1 | 19.30 | 26.68 |
| 57.8K full | 882.8 | 33.80 | 27.39 |
| 59.1K full | 902.0 | 34.52 | 27.40 |
| 30.2K incremental | 147.0 | 6.55 | 23.53 |
| 57.8K incremental | 141.0 | 6.31 | 23.43 |
| 59.1K incremental | 139.0 | 6.25 | 23.32 |

Fit over the three full parks: copy ms = 1.11 + 0.03703 ms per MiB, which is **28.3 GB/s marginal** with a 1.1 ms fixed part; the
incremental park (140 MiB) is below the marginal rate because of the fixed part and of its several smaller copies (the fixed GDN,
PLE and MTP state plus the new rows). D2H therefore equals the measured H2D (24.4 to 28.4 GB/s; the unpark of 58,761 tokens in M10.2:
897 MiB at 27.5 GB/s). Park of 902 MiB = 34.5 ms copy, 38.2 ms with bookkeeping; the design's 38.1 ms (at 24.4 GB/s) stands, 32.7
ms at 28.4 GB/s is the copy. **No new measurement is needed.**

## Item 6: chunk fixed cost at 32K and 58K depth

**Method.** `maavo-run --prefill-bench 64,128,256,512,1024,2048,4096 --prefill-incr D --incr-state … --runs 4 --ctx 131344` (one chunk
of c tokens on a prefix state of D tokens; `--prefill-chunk` 4096; the chunk is the repository text of `m10_corpus.txt`),
D = 16,384 (a control at the design's depth), 32,768 and 58,000. `scripts/study/m10_1_chunk.sh`, `m10_1_fit.py`. Load average (1-minute) at
the three starts 2.84, 2.94, 2.83, and 3.40, 2.83, 2.91 at their ends; sclk median 2,388 to 2,398 MHz while busy. Median of 4 runs; max − min within a size
is at most 1.5%, usually below 0.5%.

Chunk time in ms (tok/s in brackets):

| c | 16,384 | 32,768 | 58,000 | design t(c) (16K) |
| --- | --- | --- | --- | --- |
| 64 | 208.9 (306) | 218.5 (293) | 228.1 (281) | 88 |
| 128 | 209.9 (610) | 219.5 (583) | 229.0 (559) | 107 |
| 256 | 218.7 (1,171) | 230.3 (1,111) | 240.5 (1,064) | 145 |
| 512 | 251.4 (2,037) | 262.6 (1,950) | 271.0 (1,889) | 221 |
| 1,024 | 360.1 (2,843) | 372.2 (2,751) | 383.8 (2,668) | 373 |
| 2,048 | 618.1 (3,313) | 635.3 (3,224) | 651.5 (3,144) | 677 |
| 4,096 | 1,162.5 (3,523) | 1,192.0 (3,436) | 1,222.9 (3,349) | 1,284 |

Fits t(c) = a + b·c over c ≥ 1,024 (max residual 6 to 8 ms): 16K: 87.9 + 0.2619 c; **32K: 93.8 + 0.2676 c; 58K: 98.1 + 0.2740 c**
(design: 69.3 + 0.2966 c). Over c ≥ 512 the intercepts are 106 / 113 / 118 ms with slope 0.256 to 0.268, with residuals up to 16 ms.

Findings:
- t(c) is **not linear below about 512 tokens**: for c ≤ 128 the chunk costs a flat floor of 209 / 219 / 229 ms (16K / 32K / 58K),
  about +10 ms per 16K of depth. This is the cost of reading nearly every expert of every layer once (a chunk of 64 tokens
  touches almost all 256 experts per layer, the misses go over PCIe), plus a fixed `unlend` of 5.6 to 6.0 ms. It matches the
  earlier short-turn observation (a 130-token turn on 24K = 254 ms) and is 2 to 2.5× the design's linear estimate at c = 64 to 128.
- At c ≥ 1024 the design's linear t(c) is within 3%: the 1024 chunk is 372 ms at 32K and 384 ms at 58K (design 373), i.e. the
  design's φ-share gap bound stands. Larger chunks are faster than the design, because M6.5 came after M6.3: 4096 at 3,436 tok/s
  (32K) against the design's 3,190.
- Depth costs little: +10 ms (16K → 32K) and +10 ms (32K → 58K) at c = 64, +30 ms and +31 ms at c = 4096.
- The 1024-chunk rate with decoders active: 1,024 / 0.372 = 2,751 raw tok/s at 32K, 2,668 at 58K (design 2,745).
- Control at 16K: the design's fit was made on chunks averaged over a prefill of 16K, so it is not the same quantity as a chunk
  starting at depth 16K. The shape and the 2048 and 4096 values, taken at the same depth, differ from the design by M6.5's gain.

## Re-derived numbers of §2.6 (32K), §2.8, §3, §4.1, §4.3

All scripts: `scripts/study/m10_1_model.py` (throughput model, reproduces the design's table to within 0.4%: for example
C=2 k=1 79.8 to 85.8 against the design's 79.5 to 85.6, because its random trials gave ΔU slightly larger), `m10_1_tables.py`
(stall and hit rate). Inputs now: T(N) unchanged (M7.8), unions and misses from item 2, E(k) at T=1.0 from item 3.

**§2.6, 32K, T=1.0** (per session tok/s; the design's T0 values in brackets; ratio against ideal time-slicing at the best k of the
same E table, 61.6 per session at C=2 and 30.8 at C=4):

| C | k | N | round ms | per session, no stall | per session, with the miss stall at 162 slots | aggregate (no stall) | ratio (no stall) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 4 | 21.44 | 120.9 (126.7) | | 120.9 | 0.98 (the best C=1 k is 2: 123.2) |
| 2 | 0 | 2 | 14.13 to 14.57 | 68.6 to 70.7 (66.9 to 70.1) | | 137.3 to 141.5 | 1.11 to 1.15 |
| 2 | 1 | 4 | 20.71 to 21.95 | **80.6 to 85.4** (79.5 to 85.6) | 78.2 to 82.7 (78.0 to 83.9) | 161.1 to 170.8 (159.0 to 171.3) | 1.31 to 1.39 (1.26 to 1.35) |
| 2 | 2 | 6 | 25.94 to 30.48 | 75.1 to 88.3 (73.7 to 87.8) | | 150.2 to 176.5 | 1.22 to 1.43 |
| 3 | 0 | 3 | 17.82 to 18.66 | 53.6 to 56.1 (51.5 to 55.3) | 52.1 to 54.4 | 160.8 to 168.4 | 1.30 to 1.37 |
| 3 | 1 | 6 | 25.65 to 30.80 | 57.4 to 68.9 (56.0 to 68.7) | | 172.2 to 206.8 | 1.40 to 1.68 |
| 4 | 0 | 4 | 20.36 to 21.57 | **46.4 to 49.1** (43.9 to 48.2) | 44.8 to 47.3 (41.2 to 44.9) | 185.5 to 196.5 (175.8 to 192.7) | 1.51 to 1.59 (1.39 to 1.52) |
| 4 | 1 | 8 | 30.57 to 39.57 | 44.7 to 57.8 (43.3 to 57.4) | 43.0 to 55.1 (41.8 to 54.7) | 178.8 to 231.4 (173.3 to 229.7) | 1.45 to 1.88 (1.37 to 1.81) |
| 4 | 2 | 12 | 40.55 to 56.67 | 40.4 to 56.5 (39.0 to 55.6) | | 161.6 to 225.9 | 1.31 to 1.83 |

Every case still beats ideal time-slicing per session by 1.11× to 1.88× (design 1.06× to 1.81×). The conclusions of §2.6 hold:
C=2 runs k=1 (N=4), C=3 and C=4 run k=0 (N ≤ 4); k=2 at C=2 has an upper end only 3.4% higher (88.3 against 85.4).
The N=8 break-even of M10.5 becomes: C=4 k=1 must reach a round (pass plus batched draft) below
1.7685 / 49.1 tok/s = **36.0 ms** (vs the best k=0 of 49.1) or 38.1 ms (vs its worst case 46.4); the design's 37.1 ms used T0's E(1).
The model band for the N=8 round is 30.6 to 39.6 ms, so the gate stays undecided until item 1.

**§3.2 and §3.3 numbers** that changed:
- t(c) table: 512: 221 → 251 / 263 / 271 ms; 1024: 373 → 360 / 372 / 384; 2048: 677 → 618 / 635 / 652; 4096: 1,284 → 1,163 / 1,192
  / 1,223 (16K / 32K / 58K).
- 4096 chunk rate: 3,190 → 3,523 / 3,436 / 3,349 tok/s.
- Small appends (§3.3, 60 to 2,000 tokens): a chunk of 60 to 128 tokens costs 209 to 229 ms, not 88 to 107 ms; 256 tokens 219 to
  241 ms.
- Mixing crossover (§3.2): the cost of a separate chunk for x ≤ 128 tokens is the 219 ms floor at 32K, so riding in decode passes
  beats it for x < 219 / 3.52 = 62 to 219 / 2.08 = 105 tokens (design: 39), if the N budget has room.
- §3.4 example: 3,242 tokens at 32K take about 94 + 0.2676 × 3,242 = 961 ms (design 1,031).
- Gap seen by decoders at c = 1024: 373 → 372 ms (32K), 384 ms (58K); unchanged in practice.

**§4.1:** park and unpark of a 58K session: copy 34.5 ms (902 MiB, D2H measured 27.4 GB/s; design 38.1 ms at 24.4 GB/s H2D). The
38.1 ms estimate was the right total for park (38.2 ms measured). Incremental park 140 MiB: 6.3 ms copy, about 10 ms total.

**§4.3** hit-rate column (new simulation at C = the number of resident sessions; design in brackets):

| Scenario | Slots left | Sim hit % |
| --- | --- | --- |
| C=1, 32K | 182.9 | 99.35 (99.4 to 99.5) |
| C=1, 128K | 162.0 | 98.78 (99.1) |
| C=2, 2 × 58K, both resident | 162.4 | 98.63 (98.5) |
| C=4, 4 × 32K | 153.5 | 98.14 (between 97.6 and 96.1) |
| C=4, 4 × 58K, all resident | 132.0 | 96.93 (≈ 95.2) |
| C=4, 4 × 58K, idxraw host-only | 141.2 | 97.50 (≈ 96.1) |
| C=4, 4 × 58K, block-tiered, design's 2048-block cache | 163.3 | 98.55 (≈ 97.7) |
| C=4, 4 × 58K, block-tiered, 4096-block cache | 159.3 | 98.38 |

The slots-left column is footprint arithmetic and did not change, except the last row. A block cache of 4096 blocks × 4,128 B × 11
layers is 186.0 MB, plus the pooled keys 40.8 MB: 226.8 MB = 3.24 slot rows per secondary (design 1.91). Slots left: 189 − 11.46
(primary KV) − 3 × 3.24 − 8.51 (rings) = 159.3. The MTP block's own QSA layer was not in the dump (10 trunk layers measured);
it is assumed to churn like them.

## What this means for the stages

**M10.3 (multi-sequence window kernel, N ≤ 4): proceed unchanged.** The model band is within ±3% of the design's and the
conclusions stand: C=2 k=1, C=3/4 k=0. Expected pass-ms gates in M10.3 acceptance (c) stay valid; the throughput bands above
replace the §2.6 ones. Note T=1.0 lowers every absolute number by 0.4 to 4.6% against T0.

**M10.4 (scheduler): proceed, with three changes.**
1. Do not model t(c) as 69.3 + 0.2966 c below c ≈ 512. Use the measured table: a floor of 219 ms (32K) up to 128 tokens, 230 ms at
   256, 263 ms at 512. A tool-result append of 60 to 130 tokens costs 210 to 230 ms whatever its size, so coalesce or batch small
   appends where possible. The default chunk c = 1024 (372 to 384 ms, 2,668 to 2,751 tok/s raw) and the φ = 0.5 gap bound stay.
2. Larger chunks are 7 to 8% faster than the design assumed (4096: 3,349 to 3,523 tok/s), so the no-decoder chunk of 4096 gains.
3. The expert-miss stall per pass is about half of the design's at C=4 (0.77 ms at 162 slots against 1.51 ms) but 60% larger at
   C=2 k=1 (0.67 against 0.42 ms, because N=4 tokens per pass are now counted). The §4.3 trigger "use tiering when slots would fall below about
   150" is less urgent at C=4: 140 slots cost 1.60 ms per pass (design 2.73).

**M10.5 (N ≤ 8 token groups): the gate is unchanged and undecided** (item 1 not measured). New break-even: C=4, N=8 round below 36.0 ms at
32K (38.1 ms against the worst k=0). Model band for the round: 30.6 to 39.6 ms.

**M10.7 (sparse-attention KV block cache): change, do not drop; decide after the cost/benefit.**
- The gate "steady misses ≤ 20 blocks per token per layer" fails for the design's 2048-block cache (34 at 32K, 65 at 58K) and holds
  on average only for 4096 blocks (5.8 at 32K, 17.1 at 58K), with 3 of 10 layers above 20 at 58K (worst 32.8).
- A 4096-block cache costs 226.8 MB per 58K secondary (3.24 rows) against 862.6 MB for the whole KV (12.33 rows): it still saves 9.1
  rows per secondary, but not the 10.4 rows the design assumed. At C=4 × 58K it gives 159.3 slots, 0.7 short of M10.7's acceptance
  target of "at least 160 slots" (design: 163.3 with 2048 blocks). The target would have to be restated, or combined with idxraw
  host-only (not measured here).
- The zero-copy read itself is efficient (28.3 GB/s for 2 KiB random blocks with ≥ 32 workgroups, 2.5 to 6 µs per layer for 17
  misses), so the block miss path is not the problem; the cache size is.
- Sparse-attention decode at 58K is the case with the most misses; at 32K (5.8 per layer with 4096 blocks) a cache of 2048 blocks
  would already need 34. If C=4 stays at 4 × 32K (the M10 exit target, 128K total), M10.7 is not needed: 153.5 slots at 98.14%.

**M10.6:** idxraw host-only (design §4.4a) was not measured here and stays [OPEN]. Its derived value is unchanged: 141.2 slots at
C=4 × 58K against 132.0 all resident, and the cache simulation gives 97.50% against 96.93% hit.

**Open from this task**
- Item 1 (N=5..8 and `kv_addr` paging): not done (M7.17 owns the files).
- The union and miss results are for 4 agents on one repository with a shared harness; agents on unrelated code bases could
  overlap less (between the new and the design's corpus numbers).
- Churn at depth is measured in decode for layer 39 only; the other 9 layers and the MTP block's QSA layer by the prefill proxy
  (selection function identical, text is repository source, not the model's own output).
- The cache simulation is the design's B.2 model, not the production policy with its refill latency and the prefill routing.

## Changed files

Debug hooks, all off by default (environment variable unset: one static pointer check per call site, no output change; verified
with `maavo_gpu_tests quick_spec_end_state`: 24 runs, 0 mismatching):
- `src/engine/engine.cpp`: `MAAVO_M101_ROUTE=<file>` in `report_window_route` (now takes `pos0`); `MAAVO_M101_DSEL=<file>` after
  `kvg_poll` in the window evaluation (last QSA layer's selection per token). No kernel, `phase_bench` or window phase plan file touched.
- `src/engine/prefill.cpp`: `MAAVO_M101_SEL=<file>` in `qsa_layer` (selection of every token per QSA layer; syncs the stream, so not for timing runs).
- `src/server/engine_backend.cpp`: `MAAVO_M101_SPECSTATS=1` adds `spec_committed`, `spec_reached1..3`, `spec_accepted1..3`, `spec_h<k>_<m>` to the `[req N] timing` line.

New study scripts in `scripts/study/` (no engine code): `m10_1_routes.sh`, `m10_1_routes.py` (union and cache simulation, also
`CORPUS` mode), `m10_1_accept.sh`, `m10_1_accept.py`, `m10_1_chunk.sh`, `m10_1_chunk_all.sh` (first version, the 4096-token churn
replaced by `m10_1_churn2.sh`), `m10_1_churn2.sh`, `m10_1_churn.py`, `m10_1_dsel.py`, `m10_1_fit.py`, `m10_1_model.py`,
`m10_1_tables.py`, `m10_1_zc_blocks.hip` (build: `hipcc --offload-arch=gfx1101 -O2 -c`, then link with `g++ -lamdhip64`; the
SDK has no unversioned `libamdhip64.so`, so a symlink in a private `-L` directory was used).
`m10_1_chunk_all.sh` ran the state, fit and churn (512 tokens) stages and the zero-copy tool; its 512-token churn output was
superseded by `m10_1_churn2.sh` (4096 tokens) and deleted.

Raw data and logs: `bench/results/m10.1/` (`r4b/` route dump and replay, `routes4/` the 10-turn cross-check, `accept/`, `fit/`,
`churn2/`, `churn_decode/`, `zc_blocks.txt`, `corpus_unions.json`, `m10_corpus.txt`).
