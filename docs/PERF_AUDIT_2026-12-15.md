# Performance audit: where maavo loses speed (2026-12-15)

Independent audit. No code was changed and
no GPU work was run: maavo-server held the GPU for the whole audit. Everything
below comes from the source, the task reports and benchmark results, the
compiled kernel metadata and ISA, and the live server's journal and `/proc`
counters.

Numbers marked **[EST]** are my estimates. Everything else is measured and
sourced.

## Bottom line

- **Plain decode** runs at 106.8 tok/s, 9.4–9.9 ms per pass. The bytes floor
  at 616 GB/s is about 4.6 ms (2.725 GB per token at depth 0), so the engine
  reaches about 47% of the ceiling.
- **Speculative decode is held back by the verify pass.** Going from N=1 to
  N=3 adds 6.8 ms, and about 5.8 ms of that is compute and latency, not bytes.
- **The production server loses time that the benchmarks never see.** The
  causes are engram page faults, slow short turns, and seconds of unexplained
  time on some requests.
- **Some of the shelved paths have new routes.** The plan shelved verify
  flattening and decode restructuring for lack of new ideas. There are several,
  below. The main thing blocking them is process: the bit-exact keep rule and
  the noise floor.

## 1. Where an N=1 pass goes

Critical-path µs per pass at 4K, from `bench/results/m7.8/table_final.md`,
against each phase's byte floor at 616 GB/s.

| Group | Phases | Actual µs | Byte floor µs | Excess µs |
|---|--:|--:|--:|--:|
| **Hyper-connection (hc) mixers** (stream prep, hc down, hc up+mix) | 240 | 2,016 | 517 | **1,499** |
| MoE (router, top-8/shared, gate/up, quantize, down) | 200 | 2,622 | 1,239 | **1,383** |
| Big dense GEMVs (qkvz, ssm_out, QSA q/k/v, o) | 80 | 3,076 | 1,796 | **1,280** |
| QSA prep, scores, top-k, attention | 40 | 637 | 72 | 565 |
| GDN step | 30 | 631 | 210 | 421 |
| Head + PLE | 7 | 879 | 752 | 127 |
| **Total** | **≈577** | **9,859** | **≈4,590** | **≈5,270** |

Per-phase-class detail (measured from table_final, ideal is my bytes / 616 GB/s):

| Phase class | Measured µs | Ideal µs |
|---|--:|--:|
| qkvz | 1529 | ~849 |
| ssm_out | 782 | 434 |
| qsa q/k/v/idx | 510 | 368 |
| qsa o | 255 | 145 |
| hc attn prep | 232 | 0 |
| hc down (attn / ffn) | 360 / 369 | ~148 each |
| hc up (attn / ffn) | 428 / 441 | ~112 each |
| hc ffn prep | 186 | 0 |
| router | 393 | 136 |
| top-8 + shared gate/up | 405 | 145 |
| MoE GU | 989 | 579 |
| quant hidden | 89 | 0 |
| MoE DN | 746 | 379 |
| GDN step | 631 | ~205 |
| attention at 4K | 436 | ~70 |
| top-k at 4K | 108 | |
| head | 747 | 677 |

**The pattern:** every phase pays roughly 6–10 µs of fixed cost: barrier
(release alone is 0.49 µs), cold ramp, staging, skew. Even the big GEMVs lose
40–45%. Phase count is the main enemy, and the hc mixer alone accounts for 240
of the 577 phases.

## 2. Findings, ranked by expected gain

### A. The verify pass grows with N mostly from compute, not bytes (largest lever)

From N=1 to N=3 the pass grows by 6,827 µs (9,859 → 16,686 µs):

- **MoE:** +2,844 µs, of which only about 983 µs is the inherent byte growth
  from the expert union (8 → 16.9 experts).
- **Dense GEMVs:** +1,658 µs with zero byte growth.
- **hc mixers:** +1,082 µs.

The isolated harness shows the dense tiles are not bandwidth-bound: hot-cache
qkvz takes 32.8 µs, longer than its 28 µs DRAM floor (`task_m7.12_report.md`).
Per extra token, qkvz costs about 12 µs, roughly 10× what the VALU issue rate
requires **[EST]**. The cost is latency, LDS traffic and spills.

Every window kernel runs at 256 VGPRs (from `llvm-readelf` on the unbundled
`decode_window` code object):

| Kernel | Spilled VGPRs | Scratch per lane | Instructions | Static scratch ops |
|---|--:|--:|--:|--:|
| n1 | 62 | 712 B | 44,931 | 127 |
| n2 | 256 | 968 B | 67,358 | 598 |
| n3 | 243 | 852 B | 78,233 | 668 |
| n4 | 96 | 432 B | 74,183 | 339 |

SGPR spills are 206–290 per kernel. The `ns1..ns4` variants are similar
(62 / 241 / 226 / 84 VGPR spills), and `decode_mtp` spills 45 VGPRs. The code
is far larger than the 32 KB instruction cache; M3.4 measured about 1.5 µs of
I-cache cost per phase, about 0.87 ms per pass.

Occupancy is 4 waves per SIMD; the hardware limit at 256 VGPRs is 5, and 6 at
≤240 VGPRs. Grids of 90 and 120 WGs were refused as not co-resident (M3.8).

**No one has profiled these kernels with hardware counters or thread trace
since M3.2 flagged it.** `rocprofv3`, the trace decoder and aqlprofile are all
in the SDK.

**Action:**
1. Profile the N=3 qkvz and MoE phases in the `phase_bench` harness with
   rocprofv3 thread trace (ATT) and SQ counters, to see which instructions stall.
2. Then try register-resident activations (each lane keeps its column slice of
   x across all rows, split-K inside the wave) or per-phase-class kernels with
   their own register budget. Remove scratch spills from hot loops.
3. WMMA does not help at N ≤ 4 on raw issue rate (consistent with M3.8/M3.9).

**Prize [EST]:** if dense phases stopped growing with N and the MoE reached
about 85% of bandwidth, an N=3 pass would take about 11–12 ms instead of 16.7.
That is about +30–40% speculative tok/s.

### B. Fuse phases away with "block-scale deferral" (new idea)

Activations are block-quantized with a scale per 32 elements, and block
quantization is scale-invariant. An RMS-norm factor can therefore be applied
later by rescaling the block scales, instead of needing a global reduction and
a barrier first. Several fusions follow:

- **Remove the stream-prep and hc-down phases (160 phases).** The producing
  GEMV's epilogue (ssm_out, o, MoE down) does the residual update, quantizes
  its own blocks, and writes per-workgroup hc-down partials. The hc-up phase
  sums them and applies the per-stream norm factor.
  **[EST] −0.6 to −0.9 ms at N=1.**
- **Split each GDN head across workgroups by state rows.** Rows are
  independent, and the head norm becomes a block-scale multiply in the next
  phase's staging. That uses all 60 workgroups instead of 32 (28 sit idle
  today). M7.10 rejected this only because of the bit-exact rule.
  **[EST] −0.25 to −0.3 ms at N=1**, more at N=3 (M7.10: 1 µs of step costs
  about 2.5× more at N=3).
- **Merge the router phase with the top-8/shared phase.** Both read the same
  input. Top-8 is then computed redundantly at the start of the gate/up phase.
  Bit-exact. **[EST] −0.2 to −0.35 ms.**
- **Fold "quantize hidden" (GQ) into the gate/up epilogue,** if tiles hold
  whole 32-row blocks. Bit-exact. **[EST] −0.1 to −0.2 ms.**

Together **[EST]**: about −1.2 to −1.7 ms per pass, so plain decode would reach
roughly 120–128 tok/s. The first two are deterministic but not bit-identical,
so they go through the KL gate, as M7.3 did.

### C. Production losses the benchmarks never see

The running server (PID 2575893, port 8081) had handled 19 requests at audit
time: 127,366 new prompt tokens, 2,553 generated, 107.8 s total (prefill
67.3 s, decode 25.4 s, 15.1 s in neither). It shows:

- **574,749 major page faults** (minor 4.96M). These cannot all be attributed
  to engram rows, since engine open also faults.
- **Engram rows are fetched synchronously on the critical path.**
  `eval_window` (`src/engine/engine.cpp`, around line 2315) does 16 rows per
  token with a `memcpy` from an 11.52 GB mmap. The mapping uses
  `MapAdvice::Normal` (no `MADV_RANDOM`), the file sits on btrfs with
  zstd:1 compression, and NVMe `read_ahead_kb` is 256, so each cold fault can
  read up to 256 KB to get 72 bytes. M6.2 measured cold rows at about 46 µs
  each. Prefill uses a 16-thread gather; decode does not.
- **Production prefill swings widely.** Turns of 5–8K new tokens ran at
  695–2,950 tok/s, against the benchmark's 3,190 (16K) / 3,138 (32K).
  Requests 16–18 ran at 1,074 / 956 / 695 tok/s at depth 30–50K.
- **Short turns are slow.** 32–221 new tokens take 388–1,296 ms; M6.2 measured
  110–225 ms for 38 tokens.
- **Four of 19 requests have 2.2–5.0 s outside setup, prefill and decode.**
  Those were requests 15–18, which also had the slow prefills. Cause unknown.
- **Production decode is 96–115 tok/s** at the default T=1.0, against about
  142 in the greedy benchmark. One request ran at 63 tok/s.
- Prefix checkpoints are kept in pageable `new uint8_t[]` buffers (cap
  1536 MiB, `ckpt_take`), so restore/checkpoint copies are pageable transfers.

**Action:** log per request the major-fault count, the prefill breakdown
(`pf_info`: lend, unlend, zero, prep, touch, lend_sync), and the prefix restore
and checkpoint times. Then use `MADV_RANDOM` on the engram shard and prefetch
the rows of draft tokens during the verify pass. The gain is unknown until this
is instrumented, but the variance is 2–4×.

### D. The draft costs 6–10% of every round

- A draft call takes 0.55 ms for one draft token and up to 2.06 ms for three
  (with catch-ups). Draft bytes are about 112 MB per step, about 182 µs ideal,
  so the draft runs at about 33% of the bandwidth floor
  (`bench/results/headless/run5/decode_ctx4096/*.txt`; chat_1 k=1: draft
  0.745 ms + verify 12.40 ms per round).
- **Draft weights are outside the exactness gate:** they only change
  acceptance, never the output. The MTP block and the 32K draft head can be
  compressed further and judged on acceptance alone.
- The next round's draft could also run in the tail of the verify kernel,
  which removes a launch, a sync and a host round trip. Greedy acceptance can
  already be decided on the device.

**[EST]** +3–5%.

### E. The sampler costs about 0.5 ms per round, and production always samples

`src/kernels/hip/sampler.hip` is a separate cooperative launch with 10+ grid
barriers (4-pass radix top-k plus 4-pass top-p); M5.3 measured about 0.5 ms
per draw. The server samples at its defaults (T=1.0, top_k 20, top_p 0.95).

With top_k ≤ 20 (or ≤ 64), each workgroup of the head phase can keep its own
top-k candidates, and one small single-WG step merges them and draws. That is
exact. The current general sampler stays as an explicit, logged mode for
requests without top-k. **[EST]** about +3% on the production path.

### F. Host loop and clocks: cheap experiments, gain unknown

- **Host sync:** `hipSetDeviceFlags` is never called, so
  `hipStreamSynchronize` may sleep and wake by interrupt. Try spin scheduling.
- **Embeddings:** token embedding dequant and engram gathers run on the CPU
  after each sync, before the next launch, followed by H2D copies, the
  cooperative launch, D2H of token/ctl/route log, sync, and the CPU-side
  `report_window_route`. Measure the gaps between kernels during speculative
  decode with `rocprofv3 --kernel-trace`; this has never been done for the
  window path.
- **GPU clocks:** D15 was never done (`docs/ROOT_SETUP.md` does not exist).
  The GPU runs `power_dpm_force_performance_level` = `auto` with the
  `BOOTUP_DEFAULT` power profile (COMPUTE is index 5), power cap 212 W of
  244 W max; memory and fabric clocks idle at 96 MHz and 601 MHz (mclk max
  1218 MHz, fclk up to 2301 MHz). Compare perf level `high` and the `COMPUTE`
  profile. No code change is needed, but it needs administrative approval.
  The CPU governor is already `performance` (amd_pstate active).

### G. Smaller items

- **Expert misses:** hit rate 99.3–99.6%, about 2.3–3.3 distinct misses per
  pass at about 61 µs each over PCIe (zero-copy), so roughly 1.5% at N=1.
  More at 32K depth. D5's next-layer prediction/prefetch was never built (M4.1).
- **Head skew:** 62 µs at N=1 and 169 µs at N=3. Dynamic head chunking exists
  but is off (`M36_HEAD_CHUNK=0` in `src/kernels/hip/window_common.h`).
- **Lossless head screening (research):** the output head (Q6_K, 417 MB) is
  15% of all bytes. Reading the top 2 bits of each Q6_K weight first, plus
  error bounds, could rule out most rows for argmax or top-20 without changing
  results. A CPU-only study can measure the prune rate now.
- **F32 router:** 84 MB per token. A bf16 screen plus exact refine would give a
  small gain with the same bound trick.
- **Attention fixed cost** of about 31 µs per QSA layer, and the top-k phase
  (about 10 µs) runs on only ntok WGs.
- **Adaptive k:** mean over 12 prompts is adaptive 141.86 tok/s vs best fixed k
  per prompt 143.68 (plain 106.58, k1 136.83, k2 140.23, k3 137.12). Within
  about 1.3%, so not a lever.

## 3. Process bottlenecks

1. **The bit-exact keep rule** (M7.8–M7.12) blocks most of section B. I suggest
   "deterministic + KL gate + exact speculation" for structural tasks.
2. **The keep bar of 0.2–0.3 ms sits at the ±0.1–0.2 ms noise floor.** About 1%
   wins were thrown away: −0.111, −0.114 and −0.13 ms. More repetitions and
   paired statistics would let them compound.
3. **Benchmarks don't model production.** They repeat the same prompts three
   times (warm page cache and expert cache) and decode greedily, while
   production samples at T=1.0. A replay of a real multi-turn agent trace with
   novel text is missing.
4. **No hardware counters or thread trace** have been used on the window
   kernel. The last five tasks tuned blind by wall-clock stamps.

## 4. Suggested order

1. **Now, without the GPU:** the C instrumentation, the head-screening CPU
   study, and the A design work.
2. **Next GPU window:** thread trace of the N=3 phases, the clock experiment,
   and the kernel-gap trace.
3. **Then:** the B fusions, starting with router+top-8 because it is bit-exact.
4. **Then:** A, the largest lever.

## Open decisions

- Root clock and power-profile experiment (D15).
- Relaxing the bit-exact keep rule to "deterministic + KL gate" for structural
  work (B fusions, GDN head split).
- A custom, smaller quantization for the MTP draft weights, judged on
  acceptance only.
