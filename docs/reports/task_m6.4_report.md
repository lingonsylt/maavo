# Task M6.4 report: prefill throughput (kernels and compute path)

Model UD-IQ4_XS, expert cache mode, chunk 4096, RX 7800 XT. Build `build_m64` (uncommitted tree on d9431e7). The baseline build is `bench/results/m6.4/src_base/build` (HEAD plus the new bench harness only). Every number below is from a log in `bench/results/m6.4/`. Nothing is rounded beyond what the logs print.

## Result

All M6.4 modes on (B) against all off (A, `MAAVO_PF_M64=0`, the M6.3 kernels) are compared in one process. The runs are paired and interleaved (ABBA), after one untimed warm-up run per variant. Each batch logs uptime and MemAvailable at its start and end, plus the sclk and power while busy.

| case | A: M6.3 path, median | B: M6.4, median | mean B - A | 95% CI | pairs | log |
|---|---|---|---|---|---|---|
| 4096 cold | 1223.2 ms = 3,348.7 tok/s | 1116.0 ms = 3,670.2 tok/s | -107.39 ms (-8.783 %) | [-109.93, -104.85] | 6 | `ab4_m64_4k.log` |
| 16384 cold | 5136.3 ms = 3,189.9 tok/s | 4700.9 ms = 3,485.3 tok/s | -435.12 ms (-8.474 %) | [-438.82, -431.42] | 6 | `ab4_m64_16k.log` |
| 32768 cold | 10416.6 ms = 3,145.8 tok/s | 9547.6 ms = 3,432.1 tok/s | -868.66 ms (-8.340 %) | [-882.20, -855.12] | 3 | `ab7_m64_32k.log` |
| 8192 at a 49,152-token prefix (incremental) | 2754.4 ms = 2,974.2 tok/s | 2532.8 ms = 3,234.4 tok/s | -219.68 ms (-7.979 %) | [-222.56, -216.80] | 5 | `ab4_m64_incr.log` |

The A arm reproduces the clean baseline build: `base_cold.log` gives 16K 5136.1 ms and 4K 1235.1 ms; `base_incr.log` gives incremental 2762.4 ms. The next token after the prompt is the same in A and B in every run (535 at 16K, 24 incremental, 96158 at 32K).

32K (`ab7_m64_32k.log`) started at a load average of 2.94 and ended at 3.90, with sclk median 2379 MHz. An earlier batch without warm-up (`ab2_m64_4k32k.log`) gave 10400.9 → 9521.5 ms (3,150.5 → 3,441.5 tok/s), mean -882.38 ms, CI [-912.18, -852.58], 3 pairs. Its start load average was 3.16, so under the 23:35 rule that batch is discarded.

Load: every batch-4 step started at a 1-minute load average between 2.88 and 2.98; `scripts/bench/m64_run.sh` waits up to 30 s for < 3. Other agents' jobs pushed the end-of-step values to between 3.08 and 3.57. I did not discard those: the start values are below 3 and the paired sd is 2.3 to 7.5 ms. Sclk median while busy was 2355 to 2394 MHz. The board sat at its 212 W power cap (power median 211 W) in every batch.

## Ceiling (work item 1)

`scripts/bench/m64_ceiling.py LOG LEN [--prefix P] [--clock MHz] [--ab A|B]` derives FLOPs and minimum DRAM bytes per phase group from the GGUF shapes and compares them with the measured phase times.

Peaks at the measured busy clock (2373 MHz, not the 2124 MHz nominal maximum):
- WMMA F16 is 512 FLOP/clk/CU × 60 CUs = 72.9 TFLOP/s. iu8 has the same rate on RDNA3; no phase uses it.
- FP32 VALU is 36.4 TFLOP/s without dual issue.
- DRAM is 616 GB/s (M0.2).

The floor of a group is max(FLOP / peak, bytes / bandwidth). It is a lower bound, not a forecast. For example, the GDN scan floor counts the sequential-form FLOPs only.

16384 tokens cold (`ceil_16k_A.md`, `ceil_16k_B.md`, from `ab4_m64_16k.log`):

| phase group | M6.3 ms | M6.4 ms | floor ms | bound | M6.4 efficiency |
|---|---|---|---|---|---|
| hc ops ×80 (+ attention-side combine_norm ×40) | 1062.8 | 836.7 | 228.7 | DRAM | 27 % |
| combine + norm after the MoE ×40 | 136.0 | 135.8 | 95.9 | DRAM | 71 % |
| gdn gemm in | 695.7 | 709.5 | 341.1 | WMMA | 48 % |
| gdn conv+norm | 97.3 | 97.7 | 52.3 | DRAM | 54 % |
| gdn scan | 547.0 | 386.5 | 42.4 | VALU | 11 % |
| gdn gemm out | 234.8 | 240.3 | 113.1 | WMMA | 47 % |
| qsa gemm in (+ prep/pool) | 199.6 | 203.2 | 90.7 | WMMA | 45 % |
| qsa score | 33.3 | 33.8 | 4.7 | WMMA | 14 % |
| qsa topk | 30.1 | 30.4 | 4.4 | DRAM | 14 % |
| qsa attn | 526.3 | 529.7 | 70.8 | WMMA | 13 % |
| qsa gemm out | 64.2 | 65.0 | 37.7 | WMMA | 58 % |
| moe router + route + sort | 224.4 | 198.2 | 18.9 | VALU | 10 % |
| moe gate/up | 611.7 | 600.4 | 301.7 | WMMA | 50 % |
| moe down (+ combine) | 467.3 | 431.5 | 150.8 | WMMA | 35 % |
| moe shared | 121.1 | 122.1 | 56.6 | WMMA | 46 % |
| ple | 27.6 | 27.4 | 9.4 | WMMA | 34 % |
| other (head, end) | 3.0 | 2.9 | | | |
| **sum** | **5082.2** | **4651.1** | **1619.1** | | **35 %** |

The floor sum is 1619.1 ms = 10,119 tok/s at 16K. Measured is 3,485.3 tok/s: 34.4 % of that bound, against 31.5 % before.

Incremental 8192 tokens at positions 49152..57343 (`ceil_incr_A.md`, `ceil_incr_B.md`): the phase sum is 2726.4 → 2507.2 ms and the floor 831.3 ms (9,854 tok/s). What grows with depth is the indexer: qsa score 90.4 → 91.5 ms (floor 15.2) and qsa topk 59.9 → 60.5 ms (floor 14.2) per 8K tokens at 49K. At 16K cold those were 33.3 and 30.1 ms. Attention itself does not grow, because it is capped at 2051 cells. The rest of the incremental table scales like the cold one: hc 532.9 → 420.9, gdn scan 272.0 → 191.8, router 113.3 → 98.3, moe down 236.2 → 216.4.

Host side: embed/engram gathers are 19 to 20 ms per 16K and next-chunk page-in about 2 ms (run lines in the logs). The phase sum is within 50 ms of wall time. Prefill at these sizes is GPU-bound.

## What changed (work item 2)

Each change is a logged mode (`prefill M6.4 modes: ...` on stderr). `MAAVO_PF_M64=0` turns all of them off. Per-mode paired A/Bs at 16K were run with the others on (`ab4_*.log`, 5 pairs each, warm-up first):

| mode | what | mean B - A at 16K | 95% CI | outputs | kept |
|---|---|---|---|---|---|
| `MAAVO_PF_UPMIX` | `pf_hc_upmix_<q6_k,q8_0,q5_k>`: the hyper-connection up GEMM with the mix as its epilogue (replaces pf_gemm up + pf_hc_mix; no 134 MB F32 gate round trip per call). Gate tile staged in LDS, coalesced H reads, column blocks fastest in the grid | -193.01 ms | [-196.46, -189.56] | not bit-exact (see correctness) | yes |
| `MAAVO_PF_SCAN2` | `pf_gdn_scan2`: the next 16-token batch (q, k, v, decay, beta) is loaded into registers while the current one is computed. The old kernel had about 25 serialised load → `s_waitcnt vmcnt(0)` round trips per batch; the new one has one wait per batch, 225 VGPRs, no spills | -138.13 ms | [-143.66, -132.60] | bit-identical | yes |
| `MAAVO_PF_DEFER` | MoE gate/up (IQ4_XS) and down (Q4_K): deferred dequantisation. The raw weight bytes of tile k+1 are loaded before the WMMAs of tile k and converted after them (`DQ_*_D` in prefill_common.h). The ISA of the old loop shows the deq waiting for its loads before the WMMAs | -53.18 ms | [-62.55, -43.82] | bit-identical | yes |
| `MAAVO_PF_SGEMMV` | `pf_sgemm_f32v` (router, F32): k-major LDS tiles read with 16-byte loads, register prefetch of the next K tile; each output is still one fmaf chain in k order | -32.10 ms | [-35.75, -28.44] | bit-identical | yes |
| `MAAVO_PF_NSKIP` | `pf_gemm_<q8_0,q5_k>n_sk`: hc down split-K GEMM skips the WMMAs of the padding columns (N = 260 in 3 tiles of 128); checks only in the partial tile | -11.53 ms | [-15.96, -7.09] | bit-identical | yes |
| (iq4p) | IQ4_XS table lookup with `v_perm_b32` instead of 32 per-lane `__constant__` byte loads, without deferral | -0.18 ms | [-8.13, 7.77] | bit-identical | **no**: removed (the lookup is kept inside the deferred kernel) |

Micro benchmarks at T = 4096 (`unit_b4.log`, `unit_b5.log`, `MAAVO_PF_PERF=1 maavo_gpu_tests`):
- hc op kernels: split-K down 0.761 ms (`n_sk` 0.694), hc_lo 0.028, up GEMM 0.654, hc_mix 0.624, upmix 0.580. Upmix replaces up + mix (1.278 ms).
- Router 4096×256×2048: 0.741 → 0.614 ms.
- MoE (T = 2048, skewed routing): gate/up IQ4_XS 2.435 → 2.227 ms deferred; down Q4_K 1.882 → 1.766 ms.

Tried and rejected (measured, not kept):
- **Fully fused hc op** (down GEMM + lo + up GEMM + mix in one kernel per 32 tokens). It was slower: "hc fused" 1231.7 ms against 1055.2 ms for the three M6.3 ticks (`ab1_hc2.log`). Only 128 workgroups of 59 KB LDS run, and every workgroup re-dequantises both weight matrices. Removed.
- **Deferred dequantisation in the dense GEMMs** (`prefill_perf_dense`): Q5_K 4096×12288×2048 went 5.199 → 5.502 ms, Q8_0 4096×2048×4096 1.641 → 1.695, Q6_K K=256 0.737 → 0.962. Not used for dense GEMMs. The kernels stay instantiated for the tests.
- **First upmix version**: 3.4 ms per call. The H reads in token-tile-fastest grid order cost 2.9 ms (a diagnostic without the H reads ran 0.567 ms). Fixed by putting column blocks fastest in the grid, which gives 0.580 ms.

Unconditional, output-identical: the BF16 copy of the attention-side mix output is written only for QSA layers (its only consumer is the QSA indexer); GDN layers pass null.

Also for item 3: `maavo-run --prefill-bench` has new options:
- `--prefill-ab VAR:A:B`: in-process paired ABBA with warm-up; prints the median per variant and the mean difference with a t-based 95% CI.
- `--prefill-incr P --incr-state FILE`: incremental prefill at depth P from a saved state.
- `--bench-text FILE`: the corpus to prefill.

`scripts/bench/m64_run.sh` wraps one timing step: it logs load, memory, power cap and the sclk/power while busy.

## Correctness

- **KL gate** (`maavo-run --exec window --experts cache --cache-profile ... --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld`, 20,470 positions). M6.4: **mean KLD 0.011790, top-1 97.5818 %** (`kl_m64.log`). With `MAAVO_PF_M64=0`: 0.012322 / 97.5769 % (`kl_m63.log`), exactly M6.3's numbers. Gate: ≤ 0.021615 and ≥ 96.590 %. Pass.
- **Needles** (`maavo-long --mode needle --lens 32768,65536 --positions 0.1,0.5,0.9`, F16 KV): **6 of 6 found** (`needle.log`).
- **Prefix cache** (`--mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048`): **5 of 5 turns identical** with and without reuse (`prefix_small.log`). The first attempt without `--prefix-mib` aborted in the reuse pass (no prefix cache configured); that was my command, not the code.
- **Determinism**: two separate 16K dumps (`--mode dump --lens 16384 --dump-n 256`) are identical: KL 0, max |logit diff| 0, 256/256 (`cmp_ab.log`).
- **Bit-exactness of the kernel modes**:
  - Unit level: `pf_gdn_scan2` against `pf_gdn_scan` 0 of 12 buffers differ. `pf_sgemm_f32v` 0 / 10,500 values. Deferred GEMMs `<type>d`, `_s`, `_sk` identical for Q8_0, Q5_K, Q6_K, Q4_K, IQ4_XS. MoE `iq4_xsd`, `q4_kd`, `q5_kd` 0 differing h and y values. `n_sk` identical.
  - End to end: a 16K dump with only upmix off is bit-identical to the M6.3 path (`cmp_noupmix_m63.log`: KL 0, max diff 0). So upmix is the only change that moves outputs.
- **Upmix numerics**: against up GEMM + `pf_hc_mix` at T = 4096 the rms relative difference is a32 5.805e-08, a16 4.238e-06, abf 1.139e-05 (`prefill_hc_upmix`). The gate values are the same; only the stream RMS scale differs. Upmix uses `rs` from `pf_combine_norm` / `pf_hc_norm`; `pf_hc_mix` recomputes it with a different reduction order.
- **Long-context sensitivity**, reported because it is large. The last 256 positions of a 16K prompt, M6.4 against M6.3, give mean KL 0.355370, top-1 agreement 89.062 %, max |logit diff| 16.8223 (`cmp_m63.log`). The only difference is the last-bit scale above, which then propagates. For scale, a control compares the M6.3 path with its own per-token attention kernel (`MAAVO_PF_ATTN=w`, another accepted numeric variant): mean KL 0.226104, top-1 90.234 %, max |logit diff| 16.5161 (`cmp_m63_attnw.log`). M6.4 against the same per-token run gives 0.335918 / 86.328 % (`cmp_m64_attnw.log`). So any last-bit change moves these 16K logits by the same order; upmix is not an outlier. The KL gate, needles and prefix identity all pass, so the keep rule is met. Consider a long-context parity check against the F32 reference before relying on bit-level agreement at 16K+.
- **ctest**: narrow `maavo_gpu_tests ^prefill_` subsets pass after every change (`unit_b3.log` to `unit_b5.log`). `ctest -L full` on the final build, two chunks under the GPU lock: chunk 1, 14 of 14 passed (`ctest_chunk1.log`; `gpu_prefill` 20.16 s); chunk 2 (`gpu_spec`, `gpu_cache`, `server_api`, `gpu_spec_sampling`), 4 of 4 passed (`ctest_chunk2.log`).

## Files changed

- `src/kernels/hip/prefill_gemm.hip`:
  - `pf_hc_upmix_*`;
  - deferred-dequant path in `mainloop` plus `*d` instantiations;
  - column skip (`NS`) and `pf_gemm_*n_sk`;
  - `pf_sgemm_f32v`;
  - `pf_moe_*_{iq4_xsd,q4_kd,q5_kd}`.
- `src/kernels/hip/prefill_common.h`: `DQ_Q8_0_D`, `DQ_K45_D` (Q4_K/Q5_K), `DQ_Q6_K_D`, `DQ_IQ4_XS_D`, `iq4nl_lut4`, load helpers.
- `src/kernels/hip/prefill_ops.hip`: `pf_gdn_scan2`.
- `src/engine/prefill.cpp`: mode switches (`read_env`, printed when they change), kernel selection, BF16 copy only for QSA.
- `src/tools/run/main.cpp`: prefill-bench corpus/incremental/paired A/B options, warm-up.
- `tests/test_gpu_prefill.cpp`:
  - new `prefill_hc_upmix` and `prefill_perf_dense`;
  - bit-identity checks in `prefill_gdn_scan`, `prefill_sgemm_f32`, `prefill_gemm_dense_types`, `prefill_moe_grouped`;
  - `prefill_perf_moe` now uses Q4_K down (the model's type).
- New: `scripts/bench/m64_run.sh` (timing step wrapper), `scripts/bench/m64_ceiling.py` (ceiling table).
- Not touched: `src/platform/windows`; no OS-specific code.

## What remains (biggest first, estimates are mine, not measured)

1. **QSA attention, 530 ms at 16K (13 % of its WMMA floor).** A tile covers 2 tokens × 8 heads (16 rows), so each 64-cell K/V tile (64 KB) is re-read from L2/MALL per token pair, about 0.5 TB per 16K. A 16-token tile (128 rows) cuts K/V traffic per token about 5× for a 2.3–2.6× larger union (M6.3 selection statistics). It needs O and Q split across workgroups (register budget). Estimate -250 to -350 ms at 16K and at depth.
2. **GDN scan, 387 ms (floor 42).** The chunked WY form (U = Ũ − W S0ᵀ, O = diag(γ) Q S0ᵀ + (M ⊙ QKᵀ) U, T = (I + A)⁻¹ per 32-token chunk, WMMA, about 56.5 KB LDS) was designed but not implemented. Estimate -150 to -200 ms; not bit-exact.
3. **hc down split-K GEMM.** It runs at about 1.2 ms per call in the engine, against 0.69 ms isolated; I did not find the difference. That is about -150 ms if closed. The attention-side combine_norm (about 136 ms per 16K, 71 % of DRAM peak) is near its floor.
4. **Generic WMMA main loop at 47–50 %** (gdn in 709 ms, moe gate/up 600, gdn out 240, qsa in 203, shared 122). Deferral did not help the dense case. The next things to try are a 2-stage LDS pipeline with one barrier per k-step and 64×64 wave tiles (less LDS traffic per WMMA). Estimate 10–20 % of about 1.9 s.
5. **Router GEMM**, 120 ms for 0.69 TFLOP (3.5 TFLOP/s). Bit-exactness pins the k order, and more register blocking (8×4 per thread) is the next step. Estimate -50 ms.
6. **Indexer at depth** (qsa score + topk 152 ms per 8K tokens at 49K, floor about 29 ms). Estimate -80 ms per 8K at depth.
7. MoE down at 35 %: short K (512) makes pipeline fill and the F16 epilogue dominate.

Not changed here (owned by M9.3): the production-only losses between the warm bench (3,234 tok/s incremental) and real sessions (1,892 tok/s).
