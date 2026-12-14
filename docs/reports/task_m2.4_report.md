# Task M2.4 report: two-term int8 activations in all decode GEMV and MoE kernels

Status: **done. Both parity gates now pass** (UD-IQ4_XS host-pinned experts and UD-IQ2_XXS). All 8 ctests pass. The cost is +2.6% kernel time per token at N=1, but grows to +9% / +34% / +52% at N=2 / 4 / 8 (MoE-dominated); see "Open items". Nothing committed; plan, spec, Strata untouched. Strata was stopped for the session (VRAM in use 174 to 186 MiB at start of every run).

## What changed

Activation format (matches `--emulate-maavo-quant2`, i.e. int mode 3 / `roundtrip_maavo2` in `src/cpu/ref/ops.cpp`; no difference from the scheme in the task):
- per 32-block: `d1 = amax/127`, `hi = rint(x * (127/amax))`; residual `r = x - hi*d1` (product rounded to F32 first, no fma); `d2 = rmax/127`, `lo = rint(r * (127/rmax))`.
- each term has its own scale and its own integer half-sums `s0, s1` (needed for the K-quant min terms and the Q6_K -32 offset).
- dot = `d_w * (d1*dot4(w,hi) + d2*dot4(w,lo))`, exact int32 inside each term, F32 across terms and blocks.
- layout: term t of token n is "virtual token" 2n+t: `xq[ntok][2][cols]`, `xm[ntok][2][cols/32]`. `xq_bytes` / `xmeta_bytes` doubled; the engine scratch uses them.

Files:
| File | Change |
|---|---|
| `src/kernels/hip/gemv_common.h` | new `quant_block8` (shared quantizer, `#pragma clang fp contract(off)`), `GemvParams.terms`, `gemv_wg` reads both terms (N<=2: both terms' x in registers, each weight block loaded once; N=4,8: weights of the (row, matrix) pairs held in registers and terms processed one after the other). Same skeleton serves all 9 weight types, so Q8_0, Q5_K, Q6_K, Q4_K, IQ4_XS, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S are all covered (no IQ4_NL GEMV exists in the decode path; IQ4_NL engram dequant is a lookup, not a GEMV) |
| `src/kernels/hip/quantize_x.hip` | two-term quantizer (extra `terms` argument) |
| `src/kernels/hip/moe_gemv.hip` | down kernel quantizes h to two terms in LDS with the same `quant_block8` (8 lanes per block instead of one thread per block); `MoeParams.terms` |
| `src/gpu/{gemv,moe}.{h,cpp}`, `src/engine/engine.cpp` | `set_act_terms(1 or 2)` runtime A/B switch (default 2), buffer sizes |
| `tests/test_gpu_gemv.cpp`, `gemv_test_util.h`, `test_gpu_moe.cpp`, `test_gpu_forward.cpp` | see Tests |
| `bench/kernels/{gemv,moe}_bench.cpp` | `--terms 1|2` |
| `scripts/bench/{run_m2_4_kernels.sh,run_m2_4_parity.sh,m2_4_summary.py}` | session scripts |

The single-term path is kept only as that runtime flag (`terms = 1`: lo array not written or read). The engine does not expose it; it is used by the benchmarks and one test.

## Tests

`ctest --test-dir build_gpu`: 8 of 8 pass (unit_tests, tokenizer_parity, chat_template_parity, schema_validation, gpu_gemv, gpu_moe, gpu_ops, gpu_forward). gpu_ops needed no change.
- `gemv_quantize_x`: every int8, scale and half-sum of both terms identical to a CPU two-term emulation for N=1, 3, 8 (0 differing int8), including an all-zero block and a block with zero residual. (First attempt differed by 1e-6 in `d2`: the compiler fused `x - q*d` into an fma; fixed with `fp contract(off)`.)
- GEMV vs F64 reference with dequantized weights, all 9 types, all configs, N = 1..8: rel L2 about 2.2e-5 to 7e-5 (was 5e-3 to 1.9e-2 with single-term, llama.cpp-style 1e-2 to 1.9e-2). New bound: 0.1x the llama.cpp-style error and < 1e-3.
- `gemv_single_term_flag` (new): Q5_K 512x2048, rel L2 single-term 5.08e-3, two-term 3.39e-5.
- MoE (IQ4_XS+Q4_K blocks 0 and 17, Q5_K MTP block, IQ2 combinations): rel L2 4e-5 to 5.6e-5 (was 1.1e-2 to 1.5e-2); bound tightened 3e-2 -> 5e-4.
- `forward_vs_ref_iq4xs` (21 tokens vs the F32 ref): worst layer rel-rms 0.0563 (was 0.1768), worst logits rel-rms 0.1200 (was 0.2433), argmax 21/21. Bounds tightened to 0.12 / 0.25.

## Kernel timings (old vs new)

Session: `scripts/bench/run_m2_4_kernels.sh` (and the old tree by the same bench binary sources). "old" = pristine M3.1 kernels, rebuilt in a scratch copy of the repo with only the three kernel files reverted (so it is the real old code, not the flag). "1-term" = new code with `--terms 1`; "2-term" = new default. Cold weights (512 MiB rotation), batched medians, mean of two rounds per variant; the two rounds agree within about 1% (plain read 600.3 to 607.8 GB/s in all six runs). Stock 212 W cap, perf level auto. Full tables (all tensors, N = 1, 2, 4, 8): `bench/results/m2.4/kernel_compare.md`, raw JSON/logs in `bench/results/m2.4/{old,terms1,terms2}_{a,b}/`. The old and new numbers for N=1 and the per-token sums reproduce the M3.1 report (6.17 ms).

N=1, us per call (old / 1-term / 2-term):
| tensor | old | 1-term | 2-term | 2-term vs old |
|---|---|---|---|---|
| attn_qkv_gate (Q5_K 12288x2048) | 33.00 | 33.74 | 34.30 | +4.0% |
| ssm_out (Q8_0 2048x4096) | 18.64 | 18.72 | 18.77 | +0.7% |
| attn_q (Q8_0 8192x2048) | 33.41 | 33.50 | 33.54 | +0.4% |
| attn_output (Q8_0) | 18.65 | 18.74 | 18.78 | +0.7% |
| output head (Q6_K 248320x2048) | 710.08 | 724.23 | 710.58 | +0.1% |
| hc_attn_up / hc_ffn_up (Q6_K) | 4.50 / 4.49 | 4.77 / 4.77 | 4.78 / 4.78 | +6.4% / +6.5% |
| expert gate/up (IQ4_XS, 1 expert) | 4.02 | 4.25 | 4.28 | +6.4% |
| expert down (Q4_K, 1 expert) | 3.73 | 4.12 | 4.32 | +15.8% |
| synthetic IQ3_XXS 12288x2048 | 23.53 | 24.34 | 24.94 | +6.0% |
| synthetic IQ2_XXS 12288x2048 | 20.68 | 21.67 | 21.82 | +5.5% |
| synthetic IQ4_XS 12288x2048 | 26.86 | 27.27 | 27.42 | +2.1% |
| synthetic Q4_K 12288x2048 | 27.67 | 28.33 | 28.55 | +3.2% |
| quantize_x (2048..8192 cols) | 3.38 | 3.40 | 3.55 | +4.8% |

(The 1-term head number, 724.23, is an outlier of that variant; the same variant measured 711.6 in an earlier round. Small kernels of about 4 us sit on the launch floor, so +0.2 to +0.4 us shows as 5 to 10%.)

MoE layer (gate+up+SwiGLU, down, combine; random expert sets; us per layer):
| N | old | 1-term | 2-term | 2-term vs old |
|---|---|---|---|---|
| 1 | 37.49 | 38.70 | 39.43 | +5.2% |
| 2 | 64.01 | 65.43 | 71.77 | +12.1% |
| 4 | 144.24 | 161.58 | 203.54 | +41.1% |
| 8 | 399.09 | 462.64 | 627.58 | +57.3% |

**Kernel time per token** (sum of all GEMVs as in the M3.1 estimate: dense covered + 258 us estimated uncovered + 40 MoE layers; excludes GDN, attention, norms, quantize_x):
| N | old (ms) | 1-term (ms) | 2-term (ms) | 2-term vs old |
|---|---|---|---|---|
| 1 | 6.176 | 6.297 | 6.338 | **+2.6%** |
| 2 | 7.311 | 7.514 | 7.967 | +9.0% |
| 4 | 10.844 | 11.747 | 14.542 | +34.1% |
| 8 | 22.451 | 24.786 | 34.167 | +52.2% |

Reading: at N=1 the 3% rule from section 11 is met (+2.6%; the extra work is mostly latency and ALU on top of kernels that are bandwidth bound). Weights are read once for both terms, so large Q8_0 and head kernels are unchanged. At N>=4 the MoE kernels (experts 8 of the sum) and the K-quant dense kernels (register pressure; N=4 and 8 use a different loop structure than N<=2 because holding both terms' x for 4 or 8 tokens did not fit: measured, dense N=4 sum 6633 us vs 6133 us) lose clearly. Note that even the 1-term flag on the new code is slower than the old code at N>=4 (+8% at N=4, +10% at N=8), which comes from the restructured skeleton (weights hoisted into registers), not from the format.

## Parity (10 chunks, n_ctx 4096, 20470 positions, `maavo-run --kl-base`)

| model / experts | mean KL | p99 KL | max KL | top-1 | M2.2 (single-term) | gate (mean KL <= 0.021615, top-1 >= 96.590%) |
|---|---|---|---|---|---|---|
| UD-IQ4_XS, host-pinned | **0.007618** | 0.147316 | 2.993118 | **98.2071%** | 0.027220 / 96.2335% | **PASS** |
| UD-IQ2_XXS, VRAM | **0.002271** | 0.044444 | 0.511044 | **98.8617%** | 0.010689 / 96.7953% | **PASS** |

- IQ4_XS oracle `bench/results/m2.3/ref-f32/base.kld`; IQ2_XXS oracle `bench/results/m2.2/oracle_iq2xxs_10chunks.kld`. Logs and per-position output: `bench/results/m2.4/kl_*_10chunks.{log,json}`, `kld_*.tsv`.
- IQ4_XS per chunk (mean KL / top-1): 0.001455/99.805, 0.000799/99.707, 0.001548/99.707, 0.001623/99.511, 0.006851/97.899, **0.025326/96.141** (chunk 6, was 0.0810), 0.017648/96.873 (chunk 7, was 0.0753), 0.002025/99.414, 0.006975/97.997, 0.011932/95.017.
- The M2.1 base is an F32 CPU reference; KL here is the engine scored against it (same direction as the gate's llama.cpp HIP figure caveat in M2.2 does not apply since the gate number is already stated in that direction).
- Not run: per-layer error vs the CPU emulation (the gate passes, so the investigation branch was not needed). Greedy-text equality was not rerun.

## Speed (informational, `maavo-run`, chat_1 prompt, 128 new tokens, greedy, idle CPU, 3 runs each, single stream sync per token)

| model | decode tok/s (runs 1, 2, 3) | prefill tok/s (teacher-forced 1 token at a time) | launches per token | M2.2 (single-term, single run) |
|---|---|---|---|---|
| UD-IQ4_XS, host-pinned experts | 29.26, 29.27, 29.30 | 26.58, 24.48, 26.66 | 1424 | 28.63 |
| UD-IQ2_XXS, VRAM experts | 70.07, 69.36, 69.88 | 91.22, 91.54, 91.31 | 1424 | 74.20 (other prompts gave 84.6 to 85.7 in M2.2) |

Caveats: this run's prompt tokenizes to 39 tokens, M2.2's to 51, so the prompts are not the same and these are not a clean A/B. Decode on IQ2_XXS is lower than M2.2's single run and within the range spread M2.2 noted between prompts; I did not run the old binary on the same prompt (the old engine binary no longer exists; only the old kernel benches were rebuilt). Do not read a regression or gain from the table beyond what the kernel timings above show. The engine is launch-bound (1424 launches per token), so the +2.6% kernel time is partly hidden.

## Open items and notes

- **N>=2 cost.** If M5 verify windows run at N=2 to 4, the two-term cost is 9% to 34% of kernel time per token; MoE down/gate-up kernels and K-quant dense kernels at N=4 are the places to look (register pressure / loop structure). Not optimised further here.
- `quantize_x` is still a separate launch (3.55 us two-term at N=1); fusing it into RMSNorm is for the persistent-kernel work.
- The GPU quantizer is checked bit-exact against my CPU emulation in `tests/gemv_test_util.h`, which mirrors `roundtrip_maavo2`'s arithmetic. I did not compare it directly with `maavo-ref --emulate-maavo-quant2` outputs; the CPU build's `ops.cpp` could contract `x - out` differently (effect would be 1e-7 relative, not checked).
- The IQ4_NL type has no GEMV path, so nothing to convert there.
- Unchanged and still unverified from M2.2: F16 KV, 4096 context only, MTP not evaluated.
- Old-kernel scratch copy (pristine kernels with the new host code) is in the session scratchpad only and will not survive; to reproduce, revert `gemv_wg`'s main loop, `quantize_x.hip` and the down-kernel quantization to the M3.1 text.
- Bench result dirs are git-ignored like the other `bench/results/`.

## Commands
```
ctest --test-dir build_gpu
scripts/bench/run_m2_4_kernels.sh        # systemd-run --user --unit=maavo-m24-kbench ...  (terms 1 and 2, two rounds each)
scripts/bench/run_m2_4_parity.sh         # systemd-run --user --unit=maavo-m24-parity ...  (3 speed runs per model, then both 10-chunk KLs)
python3 -I scripts/bench/m2_4_summary.py bench/results/m2.4 > bench/results/m2.4/kernel_compare.md
```
