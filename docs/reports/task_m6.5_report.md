# Task M6.5 report: prefill toward the hardware ceiling

Model UD-IQ4_XS, expert cache mode, chunk 4096, RX 7800 XT. Build `build_m65` (uncommitted tree on a843327). Every number below is from a log in `bench/results/m6.5/`. Nothing is rounded beyond what the logs print.

## Result

All M6.5 modes on (B) against all off (A, `MAAVO_PF_M65=0`, which is exactly the M6.4 path) in one process, paired and interleaved (ABBA) after one untimed warm-up per variant (`scripts/bench/m65_ab.sh`, which wraps `scripts/bench/m65_run.sh`, a copy of `m64_run.sh` writing to `bench/results/m6.5/`).

| case | A: M6.4, median | B: M6.5, median | mean B - A | 95% CI | pairs | load start / end | sclk median | log |
|---|---|---|---|---|---|---|---|---|
| 16384 cold | 4727.5 ms = 3,465.7 tok/s | 4478.2 ms = 3,658.6 tok/s | -247.80 ms (-5.243 %) | [-250.43, -245.17] | 6 | 2.58 / 2.97 | 2325 MHz | `ab1_m65_16k.log` |
| 8192 at a 49,152-token prefix | 2548.9 ms = 3,214.0 tok/s | 2413.5 ms = 3,394.3 tok/s | -134.41 ms (-5.275 %) | [-137.68, -131.15] | 5 | 2.97 / 3.25 | 2347 MHz | `ab1_m65_incr.log` |
| 4096 cold | 1129.7 ms = 3,625.7 tok/s | 1077.9 ms = 3,800.0 tok/s | -52.40 ms (-4.639 %) | [-54.62, -50.18] | 6 | 2.92 / 3.18 | 2330 MHz | `fin_m65_4k.log` |
| 32768 cold | 9613.7 ms = 3,408.5 tok/s | 9112.3 ms = 3,596.0 tok/s | -1661.40 ms (mean; see below) | [-6657.74, 3334.94]: includes 0 | 3 | 2.84 / 3.54 | 2335 MHz | `fin_m65_32k.log` |

The next token after the prompt is the same in A and B at 16K (535), incremental (24) and 32K (96158). **At 4K it differs: A gives 0 (as M6.4 did in both arms), B gives 26.** I traced it (`tok4k_attns.log`, `tok4k_scan3.log`: one run per arm, in-process). With attns off and scan3 on, the result is 0. With scan3 off and attns on, it is 0. Only both together give 26. A defect in one kernel would flip the token on its own, so this looks like a near-tie at the last position. For scale I compared 4K dumps (last 256 positions) against M6.4, and the accepted M6.4 upmix change against M6.3 numerics the same way:
- M6.5 against M6.4: mean KL 0.170531, top-1 agreement 208/256 = 81.250 %, max |logit diff| 9.2654 (`cmp4k_m64.log`).
- upmix on against off (both with the M6.5 modes off): 0.191228, 212/256 = 82.812 %, max 9.1077 (`cmp4k_upmix.log`).

So the 4K flip is within the model's normal last-bit sensitivity. The KL gate against the F32 reference (ctx 4096) improves slightly; see Correctness. I could not print the top-1 / top-2 gap of that bench position: `maavo-run` does not report it, and `src/tools/run` is outside my files.

**32K:** the first A run took 13129.4 ms. The other two A runs took 9613.7 and 9609.3 ms, and the B warm-up 10743.0 ms; this looks like interference from another job (the load average rose from 2.84 to 3.54 during the step). With 3 pairs, that run makes the CI include 0, so this batch does not meet the CI rule. Pairs 2 and 3 alone give B - A = -503.6 and -497.0 ms (from the run lines). I did not repeat the 32K batch to stay inside the lock-time budget; consider a clean rerun (`scripts/gpu_run.sh scripts/bench/m65_ab.sh build_m65 rerun all32`).

The 16K and incremental batches ran on the build before the final cleanup (diagnostic kernels removed, a duplicated DPP helper merged). The final build gives a 16K dump bit-identical to the dump of the A/B build (`cmp_final.log`: KL 0, max |logit diff| 0, 256/256), so those numbers carry over. The 4K and 32K batches ran on the final build.

Load: the 16K and incremental steps started at 1-minute load averages of 2.58 and 2.97 (`m65_ab.sh` waits up to 60 s for < 3). The incremental step ended at 3.25 because of competing jobs; its paired sd is 2.63 ms, and I kept it. The board sat at its power cap (211–212 W median) in every batch. The sclk in these batches (2325–2347 MHz) is lower than in M6.4 (2355–2394 MHz), so the A arm is a little slower than M6.4's B (16K: 4727.5 against 4700.9 ms). Compare A and B within one batch, not across reports.

## Ceiling (16384 cold; `ceil_16k_A.md`, `ceil_16k_B.md` from `ab1_m65_16k.log`, clock 2325 MHz)

| phase group | M6.4 (A) ms | M6.5 (B) ms | floor ms | bound | M6.5 efficiency |
|---|---|---|---|---|---|
| hc ops ×80 (+ attention-side combine_norm ×40) | 832.6 | 691.2 | 228.7 | DRAM | 33 % |
| combine + norm after the MoE ×40 | 135.7 | 135.5 | 95.9 | DRAM | 71 % |
| gdn gemm in | 709.7 | 721.8 | 348.2 | WMMA | 48 % |
| gdn conv+norm | 98.1 | 98.3 | 52.3 | DRAM | 53 % |
| gdn scan | 387.7 | 361.9 | 43.3 | VALU | 12 % |
| gdn gemm out | 239.6 | 243.3 | 115.5 | WMMA | 47 % |
| qsa gemm in (+ prep/pool) | 201.0 | 203.2 | 92.6 | WMMA | 46 % |
| qsa score | 33.9 | 34.1 | 4.8 | WMMA | 14 % |
| qsa topk | 30.4 | 30.6 | 4.4 | DRAM | 14 % |
| qsa attn | 530.4 | 414.4 | 72.3 | WMMA | 17 % |
| qsa gemm out | 64.9 | 66.1 | 38.5 | WMMA | 58 % |
| moe router + route + sort | 197.6 | 200.5 | 19.2 | VALU | 10 % |
| moe gate/up | 602.0 | 614.2 | 307.9 | WMMA | 50 % |
| moe down (+ combine) | 432.1 | 433.2 | 153.9 | WMMA | 36 % |
| moe shared | 122.1 | 123.3 | 57.7 | WMMA | 47 % |
| ple | 27.8 | 27.8 | 9.6 | WMMA | 35 % |
| other (head, end) | 3.0 | 3.1 | | | |
| **sum** | **4648.6** | **4402.5** | **1644.7** | | **37 %** |

The floor is 1644.7 ms here instead of M6.4's 1619.1 ms only because the peaks are taken at this batch's lower busy clock (2325 against 2373 MHz). Measured 3,658.6 tok/s is 36.7 % of the 9,962 tok/s floor rate (M6.4: 34.4 %).

The rows that M6.5 did not touch (gdn gemm in +12.1, moe gate/up +12.2, gdn gemm out +3.7 ms) come out a little slower in B. M6.4 saw the same thing (gdn gemm in +13.8 ms, the "unexplained +14 ms" of the task). Both are per-phase event ticks within one paired batch, with the board at its 211 W power cap. My hypothesis, not measured: when other phases get shorter, the power-capped clock drops during the GEMMs. The A/B wall time is what counts, and it includes this effect.

Incremental, 8192 tokens at 49,152 (`ceil_incr_A.md`, `ceil_incr_B.md`, clock 2347 MHz): phase sum 2506.4 → 2373.1 ms, floor 843.9 ms. hc ops 419.6 → 345.5, qsa attn 307.7 → 242.4, gdn scan 192.0 → 179.6. The depth-growing rows are unchanged: qsa score 91.5 → 92.6 (floor 15.5), qsa topk 60.7 → 61.1 (floor 14.2). Attention per token is higher at depth than cold (307.7 ms / 8K at 49K against 530.4 ms / 16K cold for the M6.4 kernel), because the union of a token pair's selections is wider there.

## What changed

Each change is a logged mode (`prefill M6.4 modes: ...; M6.5 modes: attns 1 hcx 1 scan3 1` on stderr). `MAAVO_PF_M65=0` turns all of them off. The per-mode paired A/Bs ran at 16K with the other two modes on, 5 pairs each, after a warm-up:

| mode | what | mean B - A at 16K | 95% CI | load start / end | outputs | kept |
|---|---|---|---|---|---|---|
| `MAAVO_PF_HCX` | `pf_gemm_<q8_0,q5_k>n_skx`: the hc down split-K GEMM with the 3 column tiles fastest in the grid. The tiles that read the same 64 rows of A (the 67 MB F16 normed stream at T = 4096) now run together and share them through L2, so A is no longer streamed from DRAM three times. Per-tile arithmetic is unchanged. | -116.69 ms | [-120.65, -112.72] | 2.97 / 3.80 | bit-identical (unit test) | yes |
| `MAAVO_PF_ATTNS` | `pf_qsa_attn_q2s`: wave-split pair attention, used where `pf_qsa_attn_q2` was. It uses the same union lists. Each wave owns whole 16-cell chunks: S = Q Kᵀ with the K fragments loaded straight from global memory, and an online softmax inside the wave with DPP row_xmask reductions. The O rescale is skipped once the row maxima stop changing. P goes through a wave-private LDS tile, Vᵀ through a wave-private LDS tile in 4 passes of 64 d. There is no workgroup barrier in the main loop; the 8 partial (m, l, O) are merged at the end in fixed wave order. Supports the int8 KV cache. | -107.32 ms | [-111.49, -103.15] | 2.90 / 2.97 | different summation order, deterministic | yes |
| `MAAVO_PF_SCAN3` | `pf_gdn_scan3_k4`: the GDN scan with the 128 keys of a state row split over 4 lanes (256 threads per block instead of 128), and 4-lane DPP reductions. The same template with KS = 2 is bit-identical to `pf_gdn_scan2` (unit test). | -18.13 ms | [-27.01, -9.26] | 2.84 / 2.92 | different summation order | yes (small; its CI excludes 0) |

The ceiling rows above also show the effect of each mode: hc ops 832.6 → 691.2 ms, qsa attn 530.4 → 414.4 ms, gdn scan 387.7 → 361.9 ms.

Micro benchmarks (`MAAVO_PF_PERF=1 maavo_gpu_tests`):
- `prefill_perf_qsa` (new): T = 4096 at pos0 12288, synthetic selection (384 shared plus 128 random blocks per token). `pf_qsa_attn_q2` takes 14.163–14.590 ms; `pf_qsa_attn_q2s` took 11.590–11.751 ms with shuffles and 10.929 ms with DPP reductions.
- Scan, T = 4096: `pf_gdn_scan2` 3.138–3.200 ms, `pf_gdn_scan3_k4` 2.899–2.998 ms.

### The hc down "gap" of M6.4

The 0.69 ms "isolated" time in the M6.4 report comes from `prefill_hc_fused` in perf mode, which runs at T = 2048, not 4096. The engine's 1.67 ms per call at T = 4096 (533.6 ms / 320 calls, `prof1_16k.log`) was therefore not a gap against that number: the kernel just ran at about 20 % of WMMA peak. Grid order fixed part of it (385.2 ms, `prof2_16k.log`).

### Tried and rejected (measured, not kept; one single-run `--prefill-prof` each unless stated)

- hc down with column tiles and K slices of the same rows adjacent (grid N × slice × M): 393.3 ms against 385.2 ms for the kept order (`prof3_16k.log`).
- hc down with 128-row tiles: 433.4 ms (`prof4_16k.log`, start load 3.70).
- hc down with split-K 8: 450.5 ms (`prof5_16k.log`, start load 3.38; it also changes the summation order).
- hc down with the deferred-dequantisation Q8_0 kernel: 386.5 ms against 385.2 ms (`prof6_16k_hcd.log`).
- QSA attention diagnostics, `pf_qsa_attn_q2s` variants (`prefill_perf_qsa`, removed afterwards). K read from 16 fixed rows (L0 hits): 10.493 ms. No V loads: 9.685 ms. No Vᵀ LDS writes: 11.211 ms. The full kernel took 11.679 ms in the same run. So K/V loads cost about 2 to 3 ms of 11.7 per chunk. The rest is the WMMA, LDS (Q fragments, Vᵀ) and softmax work of a 16-row tile, with occupancy limited to 4 waves per SIMD by the 247 VGPRs (128 for the O accumulator).
- GDN scan, 8 lanes per state row (`pf_gdn_scan3_k8`): 3.096–3.215 ms, no gain over k4.
- GDN scan with one lane per state row and k/q broadcast by DPP `row_share` into `v_fmac_f32_dpp` (`pf_gdn_scan4`, 1 and 2 rows per wave, 4 and 8 accumulators): 5.066–6.440 ms, slower than scan2. Removed.
- Why the scan resists: every lane needs all of its keys' k and q per token. Through LDS, the read instructions per token are the same for any split (32 heads × 128 columns × 256 values / 4 per b128 read / 32 lanes = 8,192 per token). The scan runs at about 1,730 clocks per token, against a VALU-only floor of about 546 (4 operations per state element). The chunked (WMMA) form remains the way past this; it was not implemented.
- Checked rather than assumed: the GEMM weight loaders compile to 16-byte loads (`global_load_b128`; Q5_K plain has 7 byte loads), so the dequantisation loads are not the GEMM bottleneck.

## Correctness

- **KL gate** (`maavo-run --exec window --experts cache --cache-profile ... --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld`, 20,470 positions): **mean KLD 0.011806, top-1 97.6746 %** (`kl.log`). Gate: ≤ 0.021615 and ≥ 96.590 %. Pass. (M6.4: 0.011790 / 97.5818 %.)
- **Needles** (`maavo-long --mode needle --lens 32768,65536 --positions 0.1,0.5,0.9 --ctx 65872 --no-mtp`): **6 of 6 found** (`needle.log`).
- **Prefix cache** (`--mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048`): **5 of 5 turns identical** with and without reuse (`prefix.log`).
- **Determinism**: two separate 16K dumps are identical: KL 0, max |logit diff| 0, 256/256 (`cmp_ab.log`).
- **Against M6.4** (16K dump with `MAAVO_PF_M65=0` against M6.5, last 256 positions, `cmp_m64.log`): mean KL 0.338530, top-1 agreement 227/256 = 88.672 %, max |logit diff| 15.9565. This is the same order as M6.4's own last-bit sensitivity at 16K (M6.4 against M6.3: 0.355370 / 89.062 %; M6.3 against its per-token attention kernel: 0.226104 / 90.234 %). attns and scan3 change summation order; hcx is bit-identical.
- **Unit tests** (`maavo_gpu_tests`):
  - `prefill_qsa_attn_wmma_vs_fma`: q2s against the FMA reference, rms relative 2.683e-04 to 3.246e-04. That is the same as q2 (2.683e-04 to 3.308e-04). Two runs are identical. int8 KV q2s against q2: rms relative 0 to 3.822e-04.
  - `prefill_gdn_scan`: scan3_k2 bit-identical to `pf_gdn_scan`; scan3_k4 worst rms relative 1.093e-07.
  - `prefill_gemm_dense_types`: `_sk / d_sk / n_sk / n_skx` bit-identical for Q8_0 and Q5_K.
- **ctest** on the final build, in two lock holds. `ctest -L full` without the four long tests: 14 of 14 passed (`ctest_chunk1.log`; `gpu_prefill` 20.73 s). `gpu_spec`, `gpu_cache`, `server_api`, `gpu_spec_sampling`: 4 of 4 passed (`ctest_chunk2.log`, 757.83 s). While iterating I ran the narrow `maavo_gpu_tests` filters (`prefill_qsa_attn_wmma`, `prefill_gdn_scan`, `prefill_gemm_dense_types`) after each change.
- **Final build = A/B build**: a 16K dump on the final build is bit-identical to `dumpa` from the A/B build (`cmp_final.log`).

## Files changed

- `src/kernels/hip/prefill_ops.hip`: `pf_qsa_attn_q2s` (wave-split pair attention); `gdn_scan_ks<KS>` with `pf_gdn_scan3_k2`, `pf_gdn_scan3_k4`; `dpp_xm` / `part_sum` helpers.
- `src/kernels/hip/prefill_gemm.hip`: `gemm_dense` template flag `XN` (column tiles fastest); `pf_gemm_<q8_0,q5_k>n_skx`.
- `src/engine/prefill.cpp`: M6.5 mode switches in `read_env` (`MAAVO_PF_M65`, `MAAVO_PF_ATTNS`, `MAAVO_PF_HCX`, `MAAVO_PF_SCAN3`; logged when they change), kernel selection.
- `tests/test_gpu_prefill.cpp`: q2s and int8 KV checks in `prefill_qsa_attn_wmma_vs_fma`, scan3 checks in `prefill_gdn_scan`, the `n_skx` identity check, `prefill_perf_scan` variants, and the new `prefill_perf_qsa`. This file is outside my ownership list; I only added tests for my kernels, as M6.4 did.
- New scripts:
  - `scripts/bench/m65_run.sh`: timing step, writes to `bench/results/m6.5`.
  - `scripts/bench/m65_ab.sh`: A/B steps, waits for load < 3.
  - `scripts/bench/m65_check.sh`: KL, needle, prefix, dumps, cmp.
  - `scripts/bench/m65_final.sh`: final batch.
  - `scripts/bench/m65_batch1.sh`: iteration batch.
  - `scripts/bench/m65_tok4k.sh`: 4K next token per mode.
- `dumpb.bin` and `dumpf.bin` were deleted after their comparisons (both bit-identical to `dumpa.bin`, which is kept, as are `dump0.bin` and the 4K dumps).
- Not touched: `src/platform/windows`, the server, decode/window kernels. No OS-specific code.

## What remains (biggest first; the estimates are mine, not measured)

1. **GEMM main loop** (gdn in 722, moe gate/up 614, gdn out 243, qsa in 203, shared 123 ms; 46–50 % of WMMA peak). Untouched here. A 2-stage LDS pipeline with one barrier per k step is the next thing to try. Its LDS cost limits it to 64-row or 128 × 64 tiles.
2. **GDN scan, 362 ms against a 43 ms floor.** The sequential form is bound by k/q delivery (see above). Only the chunked WY form (WMMA) gets past it; it was not implemented. It needs an F32-accuracy plan for the state (no TF32 WMMA on RDNA3). Estimate -150 to -250 ms at 16K.
3. **QSA attention, 414 ms (17 %).** q2s is now LDS- and occupancy-limited (128 VGPRs of O per wave). Next: 32-cell chunks to halve the Q-fragment LDS reads per WMMA, with K fragments software-pipelined in groups; and a Vᵀ write with packed cell pairs (b32 instead of b16 stores). Estimate -50 to -100 ms.
4. **hc down, still about 1.2 ms per call** (A read once, now about 20–30 % of WMMA peak). One-third of the blocks compute the 4 inject columns (N = 260); a 64-row × 272-column block (all columns in one workgroup) would remove that and the 3× A staging. Estimate -100 ms.
5. **Indexer at depth** (score + topk 154 ms per 8K at 49K, floor about 30 ms), **router** (200 ms, 10 %), **moe down** (36 %): unchanged from M6.4.
