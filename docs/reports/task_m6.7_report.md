# Task M6.7 report: prefill WMMA GEMMs toward their compute floor

Model UD-IQ4_XS, expert cache mode, chunk 4096, RX 7800 XT (gfx1101). Build `build_m67` (uncommitted tree on 6b58328). Every number below is from a log in
`bench/results/m6.7/` (main tree), from `bench/results/m6.7/prof/` (profiles) or from a `maavo_gpu_tests` run quoted there. Nothing here is rounded beyond what the tools print.

## Summary

- A new GEMM main loop, `mainloop2`, now drives the dense quantised GEMMs, the BF16 GEMMs, the grouped MoE gate/up and down kernels, and the hc up+mix path. Every new
  kernel is **bit-identical** to the kernel it replaces: unit tests, plus a 16K end-to-end dump with KL 0, 256/256 and max |logit diff| 0 against `MAAVO_PF_M67=0`.
- Final paired A/B, `--prefill-ab MAAVO_PF_M67:0:1` (A = M6.6c kernels, B = M6.7 defaults), every CI excludes 0 in the favourable direction:

  | case | A median ms | B median ms | mean B - A ms | % | 95 % CI ms | sd | pairs | load start / end (1 min) |
  |---|---|---|---|---|---|---|---|---|
  | 4K cold | 989.8 | 900.0 | -89.42 | -9.040 | [-91.09, -87.75] | 1.59 | 6 | 2.98 / 3.30 |
  | 16K cold | 4173.1 | 3820.7 | -352.43 | -8.453 | [-356.06, -348.81] | 3.46 | 6 | 2.99 / 3.35 |
  | 32K cold | 8477.2 | 7774.1 | -693.35 | -8.186 | [-724.79, -661.92] | 12.65 | 3 | 2.94 / 3.14 |
  | 8K at 49,152 (incremental) | 2273.5 | 2112.9 | -162.47 | -7.143 | [-165.39, -159.55] | 2.35 | 5 | 2.97 / 3.24 |
  | 300 tokens at 32,768 (short turn) | 120.1 | 108.7 | -10.72 | -8.854 | [-12.52, -8.92] | 2.15 | 8 | 2.93 / 3.17 |

  Logs: `r5_4k.log`, `r5_16k.log`, `r5_32k.log`, `r5_incr.log`, `r5_short.log`. sclk medians while busy: 2302, 2280, 2292, 2328 and 2467 MHz; power 205 to 212 W.
  Next tokens are equal in both arms (26, 535, 24 and 95889 in the warm-ups).
- Load caveat: every batch started at a 1-minute load average of 3 or less (2.83 to 2.99; the last g2h run started at 2.30). The 5-minute average was 3.1 to 3.5 throughout,
  because another agent's builds and tests run on this machine. My batches held the GPU lock, so no other GPU job ran during them. The paired sd is small, but the machine was
  not quiet. See the commands at the end for a quiet rerun.
- Quality: KL gate 0.012239 / 97.6063 % (the plan's M6.6c value, identical); needles 6/6; prefix replay 5 of 5 turns identical; two 16K dumps bit-identical; `prefill_split_identity`
  passes; spec-exact logit hashes identical to `MAAVO_PF_M67=0` at N=1 and N=4; `ctest -L quick` 7/7; full ctest 20/20, in three lock holds (see Tests).

## Switches

Each switch is read in `Prefiller::Impl::read_env` and printed in the prefill mode note (`M6.7 g2d 1 g2h 1 g2g 1 g2n 1 g2x 0`).

| switch | default | selects (on) | off |
|---|---|---|---|
| `MAAVO_PF_M67` | 1 | umbrella default of g2d, g2h, g2g, g2n | the M6.6c kernels |
| `MAAVO_PF_G2D` | 1 | dense quantised and BF16 GEMMs `pf_gemm_<type>2`, `_2_s`, `pf_gemm_bf162(_s)` | `pf_gemm_<type>[d]`, `pf_gemm_bf16(_s)` |
| `MAAVO_PF_G2H` | 1 | hc up+mix with deferred dequantisation `pf_hc_upmix_<type>d` (a kernel that existed since M6.4 but was not selected) | `pf_hc_upmix_<type>` |
| `MAAVO_PF_G2G` | 1 | MoE gate/up `pf_moe_gu_<type>2` | `pf_moe_gu_<type>d` |
| `MAAVO_PF_G2N` | 1 | MoE down `pf_moe_dn_<type>2` | `pf_moe_dn_<type>d` |
| `MAAVO_PF_G2X` | 0 (opt-in, not under the umbrella) | hc down split-K `pf_gemm_<type>n_skx2` | `pf_gemm_<type>n_skx` |

## Per-switch A/B (16K cold unless stated; the other switches at their defaults of that build)

| switch | mean B - A ms | % | 95 % CI ms | sd | pairs | load start / end | log | verdict |
|---|---|---|---|---|---|---|---|---|
| g2d | -221.20 | -5.416 | [-229.68, -212.72] | 6.83 | 5 | 2.89 / 3.21 | `r2_g2d.log` | kept |
| g2g | -66.60 | -1.695 | [-74.10, -59.10] | 6.04 | 5 | 2.95 / 3.58 | `r2_g2g.log` | kept |
| g2h (upmix only) | -9.36 | -0.244 | [-12.10, -6.61] | 3.84 | 10 | 2.30 / 2.95 | `r5_g2h10.log` | kept |
| g2h (upmix only), 5 pairs | -7.88 | -0.203 | [-16.84, 1.09] | 7.22 | 5 | 2.86 / 3.77 | `r3_g2h.log` | CI included 0, so I reran with 10 pairs (above) |
| g2h (then also hc down `_skx2`), 5 pairs | -5.95 | -0.154 | [-13.11, 1.21] | 5.77 | 5 | 2.94 / 4.58 | `r2_g2h.log` | split: hc down moved to g2x |
| g2x (hc down `_skx2`) | +6.23 | +0.162 | [-0.81, 13.28] | 5.67 | 5 | 2.99 / 3.43 | `r3_g2x.log` | rejected, opt-in |
| g2n | -51.32 | -1.331 | [-55.07, -47.58] | 3.02 | 5 | 2.87 / 4.28 | `r3_g2n.log` | kept |
| g2n, 4K | -12.90 | -1.410 | [-16.00, -9.81] | 2.95 | 6 | 2.93 / 2.99 | `r4n_4k.log` | |
| g2n, 32K | -93.83 | -1.192 | [-107.31, -80.35] | 5.42 | 3 | 2.83 / 3.56 | `r4n_32k.log` | |
| g2n, 8K at 49,152 | -22.76 | -1.061 | [-26.74, -18.77] | 3.21 | 5 | 2.92 / 3.58 | `r4n_incr.log` | |
| g2n, 300 at 32,768 | -0.82 | -0.734 | [-2.72, 1.08] | 2.27 | 8 | 2.99 / 3.59 | `r4n_short.log` | neutral, not slower |

Phase evidence for the hc split (last runs of the A/B logs): with g2h on, hc up+mix went from 213.2 to 200.0 ms (`r2_g2h`) and from 213.5 to 200.5 ms (`r5_g2h10`).
hc down went from 355.8 to 360.2 ms (`r2_g2h`, `_skx2` included) and from 355.4 to 358.6 ms (`r3_g2x`).

An intermediate umbrella set without g2n (`r3_*`) gave 4K -78.31 ms [-79.46, -77.16], 16K -306.64 ms [-311.55, -301.73], 32K -595.13 ms [-631.82, -558.44], incremental
-136.50 ms [-138.27, -134.73] and short -9.20 ms [-11.34, -7.07]. The first 16K umbrella A/B (`r1_16k.log`, build before the clean-up) gave -296.95 ms [-303.07, -290.84].

## Profile findings (before the change)

Tools: `scripts/bench/m67_prof.sh` (rocprofv3 `--pmc` counter groups and `--att` on the `prefill_perf_dense` / `prefill_perf_moe` unit benchmarks),
`scripts/bench/m67_pmc_table.py`, `scripts/bench/m714_att_stats.py`. Analyses: `prof/base_att.analysis.txt`, `prof/v2a_att.analysis.txt`, `prof/v2e_att.analysis.txt`,
`prof/v2g_att.analysis.txt` (the raw ATT traces were deleted).

- **LDS bank conflicts are not the problem.** `SQC_LDS_BANK_CONFLICT` is 0 for the dense GEMMs and MoE gate/up. MoE down shows 1.221e6 against 3.77e7 `SQC_LDS_IDX_ACTIVE`
  (3.2 %), from the epilogue.
- **Global-load latency was exposed at every barrier.** `__syncthreads()` is a workgroup-scope fence plus `s_barrier`, and in WGP mode the fence compiles to
  `s_waitcnt vmcnt(0)`. The register prefetch of the next tile therefore had to land at the first barrier of the current step. ATT share of cycles, old kernels:

  | kernel | waitcnt vm | waitcnt lgkm | s_barrier | VALU |
  |---|---|---|---|---|
  | `pf_gemm_q5_k` | 25.2 % | 28.8 % | 13.9 % | 22.9 % |
  | `pf_gemm_q8_0` | 27.4 % | 21.4 % | 14.8 % | 29.4 % |
  | `pf_moe_gu_iq4_xsd` | 6.9 % (vm+lgkm) | 29.9 % | 28.5 % | 20.7 % |

- **Dequantisation VALU competes with WMMA.** On RDNA3 a WMMA 16x16x16 occupies the VALU. The Q5_K converter ran about 9.6 non-WMMA VALU ops per WMMA.
- **Occupancy.** 36,864 B of LDS per workgroup allows 3 workgroups (6 waves per SIMD) per WGP. The MoE kernels on the new loop first came out at 245 to 254 VGPRs, which allows only
  5 waves.
- After the change (`pf_gemm_q5_k2`): waitcnt vm 4.3 %, lgkm 30.5 %, barrier 20.4 %, VALU 37.5 %. `pf_gemm_q8_02`: VALU 35.5 %, barrier 25.7 %, LDS 14.6 %, lgkm 12.6 %, vm 10.3 %.
  `pf_moe_gu_iq4_xs2`: VALU 38.2 %, barrier 25.6 %, LDS 14.5 %, lgkm 11.4 %, vm+lgkm 5.2 %.

Timing-only diagnostic builds (wrong results, removed from the source after use; `unit_diag.log`, best of 10 / 20, ms):

| build | `pf_gemm_q5_k2` | `pf_gemm_q8_02` | `pf_moe_gu_iq4_xs2` |
|---|---|---|---|
| as kept | 4.201 to 4.207 | 1.574 to 1.593 | 2.076 to 2.092 |
| no barrier (lgkmcnt wait only) | 4.099 to 4.126 | 1.546 | 1.993 to 2.017 |
| no dequantisation arithmetic | 3.942 to 3.988 | 1.538 to 1.541 | 1.939 to 1.942 |
| no next-tile global loads | 4.042 to 4.049 | 1.396 to 1.415 | 1.770 |
| all three removed | 3.502 | 1.351 | 1.604 |

No single factor dominates what is left. Barriers are worth about 2 to 3 %, dequantisation about 6 %, and global loads about 4 % (Q5_K), 11 % (Q8_0) and 15 % (MoE gate/up).
Even with all three removed, the kernels stay at 3.502 / 1.351 / 1.604 ms. The rest is LDS fragment traffic and WMMA issue.

## What was kept

1. **`mainloop2`** (`src/kernels/hip/prefill_gemm.hip`), shared by every "2" kernel:
   - `bar_lds()` = `s_waitcnt lgkmcnt(0); s_barrier` instead of `__syncthreads()`. The register prefetch now stays in flight across the barrier; the compiler guards the register
     uses with its own vmcnt waits.
   - The next A tile and the next weight bytes are issued after the store barrier and before the WMMAs of the current tile. Types with a raw loader (`DQ::Raw`) convert after the
     WMMAs (deferred dequantisation, as in M6.4).
   - The wave's row-group count and column-group count are wave-uniform (`readfirstlane`), so the WMMAs of empty 16-row groups in partial tiles (MoE expert tiles, the last
     M tile) are skipped by a scalar branch.
   - Clamped row pointers (`min(row, M - 1)`) replace the per-row null checks and zero fills. Rows beyond the tile are computed and never stored.
   - The A staging registers are a native `ext_vector_type(4)` uint32 vector. A `uint4` struct array copied global to private to LDS stayed in scratch (80 / 48 B per lane).
2. **`DQ_Q4_K_E` / `DQ_Q5_K_E`** (`prefill_common.h`): a cheaper K-quant converter (4 nibbles per mask, `v_cvt_f32_ubyte*`), same values bit for bit.
3. **MoE kernels:** prefetch distance 2 for the weight bytes (`PF_MOE_PD`, compile-time default 2) and `amdgpu_waves_per_eu(6)`, which holds them at 240 VGPRs or fewer
   (6 waves) with no spills: gate/up iq4_xs 229 VGPRs, down iq4_xs 230, gate/up q4_k 240, down q4_k 234.
4. **hc up+mix:** the existing deferred `pf_hc_upmix_<type>d` (unit benchmark 0.573 to 0.578 ms against 0.597 to 0.599 ms for the plain one; the new `pf_hc_upmix_q6_k2` measured
   0.580 to 0.594 ms and is built but not selected).

Unit benchmarks of the kept kernels (best of 10 or 20, ms, ranges over repeated runs in `unit_v2*.log`, `unit_pda.log`, `unit_pda_moe.log`):

| shape | M6.6c kernel in the engine | M6.7 kernel |
|---|---|---|
| gdn qkvz Q5_K 4096x12288x2048 | `pf_gemm_q5_kd` 5.280 to 5.357 | `pf_gemm_q5_k2` 4.147 to 4.210 |
| gdn out Q8_0 4096x2048x4096 | `pf_gemm_q8_0` 1.663 to 1.675 | `pf_gemm_q8_02` 1.567 to 1.607 |
| MoE gate/up IQ4_XS (2048 tokens, 16,384 pairs) | `pf_moe_gu_iq4_xsd` 2.205 to 2.417 | `pf_moe_gu_iq4_xs2` 2.040 to 2.093 |
| MoE down Q4_K (same routing) | `pf_moe_dn_q4_kd` 1.524 to 1.570 | `pf_moe_dn_q4_k2` 1.734 to 1.765 (one run 1.529) |

MoE down is slower in the unit benchmark (2048 tokens, synthetic log-normal routing) but faster in the engine at 4K to 32K: moe down 406.8 to 356.1 ms at 16K (`r5_16k`),
814.4 to 712.1 ms at 32K (`r4n_32k`). I did not find the cause of the disagreement. The engine A/B decides, so g2n is on.

## What was rejected (with numbers)

- **hc down split-K on `mainloop2` (`_skx2`, now `MAAVO_PF_G2X`, opt-in):** unit 0.537 to 0.556 ms against `_skx` 0.580 ms, but in the engine +6.23 ms [-0.81, 13.28]. hc down was slower by
  3.2 ms (`r3_g2x`), 4.4 ms (`r2_g2h`) and 8.0 ms (`r1_16k`).
- **Weight prefetch distance 2 for dense GEMMs:** `pf_gemm_q5_k2` 4.318 to 4.342 ms and `pf_gemm_q8_02` 1.676 to 1.702 ms, against 4.147 to 4.194 and 1.572 to 1.585 ms at distance 1
  (`unit_pda.log`, same lock hold, interleaved).
- **A-row prefetch distance 2:**
  - dense: 4.334 to 4.352 ms (q5_k) and 1.606 to 1.610 ms (q8_0); with weights at 2 as well, 4.205 to 4.234 ms and 1.625 to 1.631 ms.
  - MoE gate/up: 2.098 to 2.119 ms; with weights at 2 as well, 2.318 to 2.338 ms and spills (18). The kept setting measured 2.073 to 2.086 ms (`unit_pda_moe.log`).
  - Removing the next-tile loads saves 11 to 15 % (table above), but a deeper prefetch does not recover any of it. The loads cost issue slots and VGPRs, not latency.
- **MoE weight distance 2 against 1** is a wash in the unit benchmark (gate/up 2.082 to 2.089 ms at 1, 2.073 to 2.086 ms at 2). Distance 2 is kept as built; I did not run a
  separate engine A/B for it.
- **Masked A loads for partial expert tiles (`PF_MOE_MA`, compile-time, default off):** gate/up 2.274 ms against 2.235 ms without masking (`unit_ma.log`), and `pf_moe_gu_q4_k2`
  spilled 3 VGPRs.
- **Explicit two-slice fragment pipeline in the WMMA step:** more VGPRs; it spilled under the 240 VGPR cap of 6 waves. It was removed without a timing.
- **Q6_K dense on `mainloop2`:** 0.995 to 1.31 ms against 0.726 to 0.767 ms at K = 256. Dense Q6_K is not used by this model's prefill (only through upmix), but `MAAVO_PF_G2D`
  switches every dense type. A model with Q6_K dense GEMMs would get the slower kernel. Worth a per-type rule if such a model is targeted.
- The occupancy cap without spills: the MoE kernels at 245 to 254 VGPRs ran with 5 waves. The cap first caused spills (gate/up iq4_xs2: 11). Keeping the A rows at distance 1
  while the weights stay at 2 removed them.

## Updated ceiling (16K cold, `r5_16k.log`, last run of each arm, clock 2280 MHz, `scripts/bench/m64_ceiling.py --ab A|B --clock 2280`)

| phase group | floor ms | M6.6c ms | eff. | M6.7 ms | eff. |
|---|---|---|---|---|---|
| gdn gemm in | 355.0 | 679.2 | 52 % | 500.3 | 71 % |
| moe gate/up | 314.0 | 667.4 | 47 % | 603.6 | 52 % |
| moe down (+combine) | 157.0 | 427.2 | 37 % | 377.1 | 42 % |
| gdn gemm out | 117.7 | 249.8 | 47 % | 228.6 | 52 % |
| qsa gemm in (+prep, pool) | 94.4 | 199.3 | 47 % | 185.8 | 51 % |
| moe shared | 58.9 | 123.1 | 48 % | 115.2 | 51 % |
| qsa gemm out | 39.2 | 65.7 | 60 % | 57.8 | 68 % |
| hc ops x80 (+ attn-side combine_norm x40) | 228.7 | 570.1 | 40 % | 559.0 | 41 % |
| combine (+norm, after the MoE) x40 | 95.9 | 114.2 | 84 % | 115.2 | 83 % |
| gdn conv+norm | 52.3 | 99.5 | 53 % | 101.1 | 52 % |
| gdn scan | 44.2 | 133.6 | 33 % | 134.1 | 33 % |
| qsa score | 4.9 | 34.4 | 14 % | 34.4 | 14 % |
| qsa topk | 4.4 | 31.2 | 14 % | 31.4 | 14 % |
| qsa attn | 73.7 | 419.6 | 18 % | 420.9 | 18 % |
| moe router | 19.6 | 202.6 | 10 % | 205.1 | 10 % |
| ple | 9.8 | 24.7 | 40 % | 24.5 | 40 % |
| other (start, end, head, mtp) | | 64.5 | | 58.2 | |
| **sum of phases** | 1669.6 | 4106.1 | 41 % | 3752.3 | 44 % |

Host wall medians: 4173.1 ms (3926.1 tok/s) and 3820.7 ms (4288.2 tok/s). The floor sum is 1669.6 ms (9813 tok/s). The floors in the task brief (348.2, 307.9, ...) were computed
at another clock. The full tables are `ceiling_r5_A.md` and `ceiling_r5_B.md`.

The GEMM rows are now at 51 to 71 % of the WMMA floor, except MoE down at 42 %. The biggest remaining gaps in ms are hc ops (330 ms over floor), qsa attn (347 ms over floor) and
moe gate/up (290 ms over floor). Per the diagnostics, MoE gate/up loses 15 % to the next-tile loads and 6 % to dequantisation. With all three diagnostic removals it still ran at
1.604 ms in the unit benchmark, so the rest of its gap is in the LDS fragment loads and WMMA issue. I did not find a layout change for that in this task.

## Correctness and tests

| check | result | log |
|---|---|---|
| unit bit-identity: `prefill_gemm_dense_types`, `prefill_gemm_bf16`, `prefill_moe_grouped`, `prefill_hc_upmix` | pass, 0 differing values for every "2" kernel and type | `unit_final.log` |
| `prefill_split_identity` | pass (91.8 s) | `unit_final.log` |
| end to end against M6.6c: 16K dump, `MAAVO_PF_M67=0` vs defaults | KL 0, 256/256, max \|logit diff\| 0, greedy identical over 256 | `cmp_m670.log` |
| determinism: two 16K dumps with the defaults | KL 0, 256/256, max \|logit diff\| 0 | `cmp_ab.log` |
| KL gate (ctx 4096) | 0.012239 / 97.6063 % (same as M6.6c in the plan) | `kl.log` |
| needles 32K + 64K, 3 depths | 6 of 6 | `needle.log` |
| prefix replay, 5 turns | 5 of 5 identical, first-token max \|logit diff\| 0 | `prefix.log` |
| spec exact (`m78_hash.sh`, chat_1 / code_1 / math_1, N = 1 and 4) | hashes identical for defaults and `MAAVO_PF_M67=0`, and N=1 = N=4 | `hash_def.txt`, `hash_m670.txt` |
| `ctest -L quick` | 7/7 passed (195.60 s) | `ctest_quick.log` |
| full ctest (20 tests, in three lock holds) | 20/20 passed: 17/17 without the spec/cache tests (535.74 s); gpu_spec 159.17 s and gpu_cache 248.68 s passed (`ctest_full2.log`; my 1000 s timeout, which counted the lock wait, then stopped that run inside gpu_spec_sampling); gpu_spec_sampling rerun alone passed (354.06 s) | `ctest_full1.log`, `ctest_full2.log`, `ctest_full3.log` |

The chat_1 and math_1 hashes differ from the M7.12 file (`bench/results/m7.12/hash_final.txt`). The same differences appear with `MAAVO_PF_M67=0`, so they come from changes
committed after M7.12, not from this task.

## Changed files

- `src/kernels/hip/prefill_gemm.hip`: `wmma_v`, `bar_lds`, `kstep`, `kstep_rows`, `mainloop2`. New kernels `pf_gemm_<type>2` / `_2_s` (all dense types + BF16),
  `pf_gemm_<q8_0|q5_k>n_skx2`, `pf_moe_gu_<type>2` / `pf_moe_dn_<type>2`, `pf_hc_upmix_<q6_k|q8_0|q5_k>2`. The old kernels are unchanged.
- `src/kernels/hip/prefill_common.h`: `DQ_K45_E` (`DQ_Q4_K_E`, `DQ_Q5_K_E`).
- `src/engine/prefill.cpp`: switches g2d, g2h, g2g, g2n, g2x and the umbrella `MAAVO_PF_M67`; kernel-name selection at the dense GEMM, BF16, hc down, hc upmix and MoE sites.
- `tests/test_gpu_prefill.cpp`: bit-identity checks for every new kernel; perf cases for the "2" kernels (dense, MoE, upmix, `_skx2`).
- New scripts: `scripts/bench/m67_prof.sh`, `scripts/bench/m67_pmc_table.py`, `scripts/bench/m67_ab.sh`, `scripts/bench/m67_check.sh`.
- Not touched: `src/kernels/hip/prefill_ops.hip` (M6.8), `gemv_wmma.h`, platform code, `docs/archive/MASTER_PLAN.md`.
- rocprofv3 scratch output (`.rocprofv3/`) in the worktree was deleted.

## Quiet rerun

On a quiet machine, holding the lock for each line:

```
scripts/gpu_run.sh scripts/bench/m67_ab.sh build_m67 q s4 short s16 incr
scripts/gpu_run.sh scripts/bench/m67_ab.sh build_m67 q s32 g2d g2g g2n
M65_OUT=bench/results/m6.7 scripts/gpu_run.sh scripts/bench/m65_run.sh build_m67 q_g2h10 --prefill-bench 16384 --runs 10 --prefill-prof --prefill-ab MAAVO_PF_G2H:0:1
```
