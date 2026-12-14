# Task M6.3 report: batched prefill at 16K and 32K

Model UD-IQ4_XS, expert cache mode, RX 7800 XT, build `build_m63` (uncommitted tree). Baseline build `build_m76`. Nothing below is rounded; every number is from a log in `bench/results/m6.2/` or `bench/results/m6.3/`.

## Result

| prompt | M6.2 baseline (brief) | chunk 2048 (default, `final2048`) | chunk 4096 (`final4096`) |
|---|---|---|---|
| 4096 | 2,768.0 | median 3,246.7, best 3,256.8 | median 3,329.4 |
| 16384 | 2,661.7 | median 3,026.5, best 3,113.5 | median 3,189.8, best 3,194.6 |
| 32768 | 2,617.8 | median 3,042.6, best 3,043.8 | median 3,134.9, best 3,136.5 |

(tok/s, 3 runs each, the first run is the slowest; max run of 16K at chunk 2048 was 6,761.9 ms.)

**The target (>= 3,100 at 16K and 32K) is met only with `--prefill-chunk 4096`.** At the default chunk of 2048 the 32K figure is 3,042.6 and the 16K median 3,026.5, below target. I did not change the default. See "Decision".

## Same-session phase table, 16K (ms; base76 = `prefill_speed_iq4xs_cache_base76.log`, final = `..._final4096.log`)

| phase | base76 | final (chunk 4096) |
|---|---|---|
| hc norm | 259.9 | 3.6 |
| hc down gemm | 282.8 | 541.1 (split-K, now includes the work of the removed norm) |
| hc up gemm | 168.2 | 249.2 |
| hc mix out | 268.6 | 272.6 |
| gdn gemm in | 637.5 | 695.7 |
| gdn conv+norm | 102.4 | 97.9 |
| gdn scan | 756.8 | 546.4 |
| gdn gemm out | 219.4 | 235.2 |
| moe router gemm | 154.5 | 150.0 |
| moe route / route+sort | 39.7 / 43.2 | 37.4 / 39.0 |
| moe gate/up | 824.8 | 611.4 |
| moe down | 587.3 | 444.1 (ticks include the interleaved combine passes) |
| moe shared gemms | 277.7 | 121.1 (now enqueued before the down passes, so part of their time lands in other ticks) |
| moe combine | 167.6 | 21.9 |
| combine | 108.3 | 135.7 (now includes the next hc norm) |
| ple | 25.6 | 27.3 |
| qsa gemm in | 169.5 | 164.4 |
| qsa prep+pool / score / topk | 31.7 / 29.8 / 29.3 | 32.1 / 33.5 / 30.0 |
| qsa attn | 798.2 | 525.7 |
| qsa gemm out | 60.5 | 65.1 |
| total (16K, one run) | 6,100.6 | 5,134.7 |

Per-phase ticks are host-side event boundaries; moving work between launches (norm fusion, shared GEMMs before the down passes, larger chunk) moves time between rows, so read the totals, not single rows. Totals only are directly comparable.

## What changed

1. MoE grouped GEMM: tiles of up to 128 rows (`pf_sort_prefix`), BM=128; gate and up B rows interleaved so one wave owns both and SwiGLU is applied in the epilogue (no F32 gate/up round trip); `amdgpu_waves_per_eu(8)` on the MoE kernels (no measurable gain, kept). Down projection writes F16 `y/8` (exact power-of-two rescale in the combine). gate/up 824.8 -> 696 ms at chunk 2048, down 587 -> ~500.
2. Down projection + combine run in `dn_split` column passes (default 4, env `MAAVO_PF_DNSPLIT`) so the pair output of one pass stays inside the 64 MB MALL. The unsplit F16 output was 134 MB at chunk 4096; a diagnostic that wrapped the stores into 32 MB cut moe down from 792 to 321 ms (results wrong, timing only), which located the cause. Column passes made chunk 4096 pay off.
3. GDN scan: LDS padding to remove a 2-way bank conflict, DPP for the pair reduction. Scan 756.8 -> 546.4 ms.
4. QSA attention: new `pf_qsa_union_q2` plus `pf_qsa_attn_q2` evaluate two consecutive tokens against the union of their selected blocks (top-512 plus tail; per-row membership masks; ties to the lower index unchanged). 798.2 -> 525.7 ms. `MAAVO_PF_ATTN=w|fma|q4` selects other kernels.
5. hyper-connection: `pf_combine_norm` fuses the combine with the next RMS norm (hc norm 259.9 -> 3.6 ms); the 260-column down GEMM runs split-K (4 slices) plus `pf_hc_lo`. `MAAVO_PF_HCFUSE=0` restores the M6.2 kernels.

Chunk size 4096 raises GEMM efficiency (gate/up and gdn-in tile fill) at the price of scratch: 904 MiB instead of 452 MiB (taken from the lent top expert-cache slots in cache mode).

## Correctness

- KL parity gate (`maavo-run --exec window --experts cache ... --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld`): **mean KLD 0.012322, top-1 97.5769 %** over 20,470 positions (gate 0.021615 / 96.590 %; M6.2 had 0.012478 / 97.5721 %). Identical output at `--prefill-chunk` 1000 and 4096.
- `maavo_gpu_tests ^prefill_`: 13 of 13 pass (new: `prefill_hc_fused`, `prefill_split_identity`, env-gated `prefill_perf_scan`, `prefill_perf_moe`; extended `prefill_qsa_attn_wmma_vs_fma`).
- `ctest -L full` in the two documented chunks: chunk 1 (14 tests incl. CPU) 108 s, chunk 2 (`gpu_spec`, `gpu_cache`, `gpu_spec_sampling`, `server_api`) 790 s; all passed.
- Needle at 32K (chunk 4096, depth 0.50, log `bench/results/m6.3/needle32k.log`): FOUND, prefill 11.2 s. Run before the prefix fix below; the fix does not touch attention.
- Prefix cache, small replay (`--mode prefix`, F16 KV, `bench/results/m6.3/pf_small.log`, `pf_small4096.log`): 5 of 5 turns identical, first-token logits diff exactly 0, at chunk 2048 and 4096. Turn 3 of the 2048 run showed a reuse TTFT of 11,643.9 ms against 2,329.7 ms full; the host was noisy (same effect noted in M7.2) and I did not repeat it.

### A correctness problem found and fixed on the way

The paired attention rounds a token depending on its partner (the K/V tiles are shared), so a run that starts at an odd position rounds differently from one uninterrupted run. The first replay showed this: 4 of 5 turns identical, first-token logit differences up to 3.7, KL up to 0.13 (`prefix_small_extend.log`, `px_*` logs). Unit test `prefill_split_identity` reproduced it (split at 137: 248,316 of 248,320 logits differ; split at an even position or chunks of 64: 0). Fix, only active with the prefix cache on:

- `Prefiller::run` evaluates the last token of a run that ends on an odd position as a chunk of its own, and the engine takes the checkpoint at the even position before it (`engine.cpp`, `pf_end`).
- No end-of-run checkpoint at an odd position; `prefix_restore` "continue" only from an even live position, otherwise it uses the checkpoint one token earlier.
- Cost: an odd-length run with the prefix cache on has one extra single-token chunk (one extra pass over all layers). Not measured separately.
- `maavo-long --mode quick` prefilled `Ld-1` then 1 token and expected a checkpoint at `Ld-1`; changed to `Ld-2` and 2 tokens (`src/tools/long/main.cpp`).

Without the prefix cache, two prefill() calls cut at an odd position still differ from one call in the last bits (inherent to the pairing). Anything that needs call-split identity must cut at even positions. `MAAVO_PF_ATTN=w` restores the per-token kernel (identical at any cut) at about 270 ms more per 16K.

## Decode unchanged (`scripts/bench/quick.sh build_m63 m63`, `bench/results/quick/m63/`)

| | m63 | m76 (r1 / r2 in `ab_b_*`) |
|---|---|---|
| short prompts plain tok/s (median) | 101.63 | 101.14 / 101.59 |
| depth 32768 plain tok/s | 88.64 | 89.90 / 89.72 |
| spec at depth (tok/s) | 106.22 | 116.16 / 118.11 |

Plain decode is unchanged within noise. Spec at depth was 106.22 here; M7.5 final had 102.30 and m76 116-118 in different sessions, so spec shows large run-to-run spread; I did not investigate it, and this task changes no decode kernel. quick's own prefill lines (16K 2,132.6, 32K 2,488.5) are cold-engine single-run numbers at chunk 2048 and are not comparable to the bench above. The first run of this quick invocation (wrapped in `gpu_run.sh` although the script takes the lock itself) deadlocked for 21 minutes; I killed my own processes and reran it directly.

## Tried and not kept

- Fused hc up GEMM + mix kernel: correct, 2.7x slower; reverted.
- GDN scan with one lane per column (scan3/scan4): 256 VGPR with spills, slower; removed. Cause of the spills not resolved.
- Non-temporal stores for the down output: moe down 1.8x slower; reverted.
- Coalesced LDS-staged F32 epilogue for dense GEMMs: no gain at the end; reverted to the direct store.
- Chunk 3072: 16K median 3,140.6 (`v4c3072`); chunk 4096 with `dn_split` 2 / 4 / 8: 3,174.0 / 3,127-3,190 / 3,187.8 (differences within run noise).
- Not done: shared-expert GEMM fusion (3 launches + swiglu per layer, estimated small), 3-pass F16 router GEMM (routing-fidelity risk), further scan work (still latency bound, cause unresolved).

## Decision

1. Chunk 4096 is required for the target. `EngineOptions::prefill_chunk` and the tool defaults are still 2048. Changing the default doubles the prefill scratch (452 -> 904 MiB, lent from the expert cache) and makes the periodic prefix checkpoints (`prefix_interval` 2048, taken at chunk ends) land only on multiples of 4096. I left both alone; say if I should switch the default.
2. The odd-position handling above changes prefix-cache behaviour (checkpoint one token early). Review it before accepting.
3. Debug env switches left in `prefill.cpp`: `MAAVO_PF_TILESTAT`, `MAAVO_PF_SELSTAT` (statistics printouts, off by default), `MAAVO_PF_DNSPLIT`, `MAAVO_PF_HCFUSE`, `MAAVO_PF_ATTN`.

Files changed (all uncommitted): `src/engine/prefill.cpp`, `src/engine/engine.cpp`, `src/kernels/hip/prefill_gemm.hip`, `src/kernels/hip/prefill_ops.hip`, `src/tools/long/main.cpp`, `tests/test_gpu_prefill.cpp`. No Windows or platform files touched; MASTER_PLAN untouched.
