# Task M3.1 report: decode-path quantized GEMV kernels

Status: kernels, tests and benchmarks are done and run. The 85% goal at N=1 is met by two of the three large dense shapes; not met for Q8_0 `ssm_out` / `attn_output` (78%). Near-flat N=1 to 4 holds for the dense Q8_0 shapes (+4% at N=4) and Q5_K/Q6_K up to N=2; at N=4 Q5_K is +13% and the head +11%. N=8 is weak for the K-quants and the head. The MoE kernels work but are not at roofline for N>=2. Details and open items below.

Environment: RX 7800 XT (gfx1101), hipcc/HIP 7.13.99004 (`MAAVO_ROCM=~/.local/opt/rocm-sdk-7.13`), stock power cap 212 W, performance level auto, Strata stopped for the measurement session (VRAM used 183 MiB at start). Full record: `bench/results/m3.1/environment.txt`. Commit: working tree (nothing committed); the session script records `git rev-parse HEAD` plus a dirty flag.

## What was built

| Item | Files |
| --- | --- |
| GPU runtime (device selection by arch, module loader, typed launch) | `src/gpu/{hip_check.h,device.*,module.*}` |
| Offline kernel build and embedding | `cmake/maavo_gpu.cmake`, `cmake/embed_bytes.cmake`; one appended `include()` block in `CMakeLists.txt` (`MAAVO_GPU`, default ON when hipcc exists and not Windows) |
| Dense GEMV (7 types), activation quantizer | `src/kernels/hip/{gemv_common.h,gemv_*.hip,quantize_x.hip}`, host `src/gpu/gemv.*` |
| MoE decode kernels | `src/kernels/hip/moe_gemv.hip`, host `src/gpu/moe.*` |
| Device IQ tables (generated, MIT notice kept) | `scripts/tools/gen_iq_tables_dev.py` -> `src/kernels/hip/iq_tables_dev.h` |
| Tests (ctest `gpu_gemv`, `gpu_moe`; skip with a reason if no free gfx1101) | `tests/{test_gpu_gemv,test_gpu_moe,test_main_gpu}.cpp`, `tests/gemv_test_util.h` |
| Benchmarks and session script | `bench/kernels/{gemv_bench,moe_bench}.cpp`, `scripts/bench/{run_m3_1.sh,m3_1_summary.py}` |
| llama.cpp case list patch for `test-backend-ops` | `scripts/bench/ref_test_backend_ops_m31.patch` (applied to the git-ignored `ref/` copy) |

I did not edit `src/core/quant`, `src/core/model`, `src/cpu`, the plan or the spec. `src/core/quant/dequant.*` is used read-only as the dequantization reference. Build dir `build_gpu/` (added to `.gitignore`).

## Design notes

**Runtime (`src/gpu/`).** `Device` picks the HIP device whose `gcnArchName` starts with `gfx1101` and has the most VRAM (the machine also has a gfx1036 iGPU); no match is an error ("unavailable: ..."). `Module` loads a code object embedded in the binary with `hipModuleLoadData`; `Kernel<P...>` is a typed wrapper over `hipModuleLaunchKernel`. `cmake/maavo_gpu.cmake` compiles every `src/kernels/hip/<name>.hip` with `$MAAVO_ROCM/bin/hipcc --offload-arch=gfx1101 --genco -O3` (default `MAAVO_ROCM=~/.local/opt/rocm-sdk-7.13`) and embeds the result as a byte array (`cmake/embed_bytes.cmake`). The host build never invokes the HIP compiler at run time. `MAAVO_GPU` defaults to ON only on non-Windows with hipcc present; `CMakeLists.txt` got one appended `include(cmake/maavo_gpu.cmake)` block, nothing else shared was touched.

**Activation precision: int8 per 32-block, integer dot (`v_dot4_i32_iu8`).**
- Why: (1) it is what llama.cpp's CPU reference and its HIP MMVQ path do (Q8_K / Q8_1 activations), so the parity target already contains this error; measured, ours is *smaller* than the llama.cpp CPU-style quantization because we scale per 32 elements instead of per 256 (tables below). (2) ALU: an 8-weight word of a 4-bit type needs ~3 integer ops plus 2 dot4 per token, against ~30 ops for dequant-to-F32 plus 8 FMAs. With dequant-to-FP the Q5_K/Q6_K kernels would sit near the VALU limit at N=1 and fall behind for N>=2; with dot4 the ALU stays at roughly 15-35% of peak (estimate from instruction counts, not profiled).
- Cost: the error of int8 x (rel L2 about 0.5-0.9% on heavy-tailed synthetic x, see tests). The unquantized-x alternative was not built, so there is no measured number for it; this is the justification, not an A/B.
- Format: `q[n][cols]` int8 + `{float d; int16 s0, s1}` per 32 block (d = amax/127, q = rint(x*127/amax); s0/s1 = integer sums of the two 16-halves, needed for the K-quant minimum terms and the Q6_K -32 offset). `quantize_x` costs about 3.4 us batched (launch-floor, independent of N and cols) and is shared by all GEMVs reading the same x; in the real decode loop it is fused into the producer (RMSNorm) kernel.

**Dense GEMV skeleton (`gemv_common.h`).** One policy struct per type defines block size, lanes per block (LPB), how a lane loads its slice of a block and its dot. A row slot of LROW lanes (4..32, from `cols/block*LPB`) works on one row; a wave holds 32/LROW slots; each slot processes RPW rows with the same activation registers; KS waves may split the columns of the same rows (LDS reduction). Reduction uses DPP `row_xmask` + `ds_swizzle`. Tokens: instantiations for N = 1, 2, 4, 8 (N = 3, 5..7 run the next larger one; extra tokens are clamped reads and never stored, so the cost is ALU only). Weights are read once per call for all N tokens.
- Q8_0 (34 B): 2 lanes per block, 16 weights each; unaligned 16 B loads (blocks are only 2-byte aligned).
- Q4_K/Q5_K (144/176 B): 8 lanes per super-block, lane = 16 B of qs (+ its 16 B of qh for Q5_K, + the 16 B header, shared via cache); scale/min unpack as in ggml's CPU dot.
- Q6_K (210 B): 4 lanes per block, each 64 weights (16 consecutive l of the four outputs), -32 applied with the stored 16-element x sums.
- IQ4_XS (136 B): 8 lanes, one 32-element sub-block each; the 16-entry table lookup is two `v_perm_b32` + select.
- IQ3_XXS / IQ2_XXS: 8 lanes, one 32-element group each; grid and 8-byte sign-mask tables in LDS (built per workgroup from `iq_tables_dev.h`, generated from `src/core/quant/iq_tables.cpp`, MIT attribution kept); signs applied as `(g ^ m) + (m & 0x01010101)` (grid bytes are never 0, so no carry).
- Hardware finding (M3.1 experiment, `bench/` not kept): unaligned `global_load_b128` works on gfx1101 for any byte offset, but costs bandwidth: coalesced 16 B/lane streaming read at 1 GiB reached 607 GB/s aligned, 540 at 4 B offset, 525 at 8 B, 484 at 2 B, 477 at 1 B. Lane-strided 16 B loads (unit 176 B / 272 B) gave 493 / 503-570 GB/s. This is the quantitative basis of the pack v1 proposal below.

**MoE decode kernels (`moe_gemv.hip`).** Three launches per layer: (1) gate+up for all 8N (token, expert) pairs, walking both matrices in one pass (`NMAT = 2` of the same skeleton) with a SwiGLU epilogue (`silu(g)*u`, spec 3.7); (2) down: the h vector is re-quantized to int8 in LDS, then the same skeleton; (3) combine: `out[n] = sum_k w[n][k] * y[owner(ids[n][k])][n]` in selection order, no atomics, deterministic. An expert chosen by several tokens of the window is computed by its first occurrence for all N tokens (later occurrences return immediately), so its weights are read once. Experts are found through a per-expert pointer table (`ExpertPtrsHost[256]`, stand-in for the slot pool). Instantiated: IQ4_XS+Q4_K (UD-IQ4_XS trunk) and Q5_K+Q5_K (MTP block). IQ3_XXS / IQ2_XXS expert kernels are not instantiated: the UD-IQ3_XXS/IQ2_XXS per-tensor types are not known here (no tsv, local IQ3_XXS shard is marked bad); the dense kernels for those types exist and the MoE skeleton takes any policy, so adding them is two macro lines once the types are known.

## Correctness

`ctest -R gpu_`: both pass (10 tests, 0 failed; `bench/results/m3.1/gpu_tests.log`).
- Reference: F64 dot of the exact CPU dequantization (`maavo::quant::dequantize`) and the original F32 x. Metric: relative L2 error of y, and max abs error over the rms of y. Heavy-tailed synthetic x (N(0,1)*exp(0.7 N(0,1))); real activations were not available, so absolute errors on real hidden states may differ.
- Yardstick: llama.cpp's CPU activation quantization (Q8_K for K/IQ types, Q8_0 for Q8_0) emulated in the test and run through the same F64 dot.
- Typical results (kernel vs llama.cpp-style): Q8_0 7.9e-3 vs 7.9e-3 (same arithmetic, per-32 scale); Q5_K 5-8e-3 vs 1.0-1.8e-2; Q6_K 6-9e-3 vs 1.1-1.8e-2; IQ4_XS 7.5-9e-3 vs 1.2-1.9e-2; Q4_K 5-8e-3 vs 1.1-1.6e-2; IQ3_XXS and IQ2_XXS (random blocks only) 7-8e-3 vs 1.2-1.4e-2. The test fails if a kernel exceeds 1.3x the llama.cpp-style error or 2%. All 36 launch configs per type (rows-per-slot x column split) were checked at N=1 and N=4; N=2, 3, 5, 8 with two configs; odd row counts (tails) and every real shape (rows/cols table below) included.
- Real UD-IQ4_XS tensors tested: `attn_qkv_gate` (Q5_K, all 12288 rows), `ssm_out`, `attn_q`, `attn_k`, shared experts, `hc_attn_down_inject` (Q8_0), `hc_attn_up` and the first 16384 rows of `output.weight` (Q6_K), experts 7 / 200 of `ffn_gate/up_exps` (IQ4_XS), `ffn_down_exps` (Q4_K). IQ3_XXS and IQ2_XXS have **no real-weight test**: no tensor of those types exists in the UD-IQ4_XS file and the local UD-IQ3_XXS shard is marked `.bad`.
- `quantize_x` matches the CPU `rint` quantization exactly (0 differing int8 over 24576 values) and the sums/scales exactly.
- MoE (`gpu_moe`): real experts of blocks 0 and 17 (IQ4_XS gate/up + Q4_K down) and the MTP block 40 (Q5_K), N = 1, 2, 3, 4, 8, random expert sets and sets that overlap across the window (11 distinct experts). Relative L2 of the final output vs the F64 reference: 1.1e-2 to 1.5e-2 (two int8 quantization stages: x and the 512-wide intermediate). Identical for all four rows-per-slot configs.

## Results (UD-IQ4_XS shapes, real bytes)

Method: weights are rotated through >= 512 MiB (8x the 64 MiB Infinity Cache) of copies; "batched" = 32 back-to-back launches on different copies / 32, median of 60 samples; "single" = one launch between two events. GB/s = weight bytes / time; % = vs 616 GB/s (M0.2). The launch config (rows per slot, column split) is autotuned per row. **Caveats:** (1) a plain 1 GiB streaming-read kernel in the same run measured 561 GB/s (608 GB/s in an earlier run of the same code; the head kernel reached 588 GB/s in this run), so run-to-run variance is about 8% and percentages could shift by that; I did not repeat the whole session. (2) Back-to-back launches here have a floor of about 3.4 us per call (the empty-ish `quantize_x` is 3.4-3.6 us batched, 9.2 us single), so for tensors below about 2 MB the percentages measure the launch floor, not the kernel.

Time in us (batched) and % of 616 GB/s; configs are "rows-per-slot, column-split" for N=1,2,4,8:

| tensor | type | rows x cols | N=1 us / GB/s / % | N=2 us / % | N=4 us / % | N=8 us / % | cfg (rpw,ks) N=1,2,4,8 | data |
|---|---|---|---|---|---|---|---|---|
| attn_qkv_gate | q5_k | 12288x2048 | 33.04 / 524 / 85.0% | 33.8 / 83% | 37.3 / 75% | 53.7 / 52% | 11 11 11 21 | real |
| ssm_out | q8_0 | 2048x4096 | 18.58 / 480 / 77.9% | 18.7 / 77% | 19.4 / 75% | 20.6 / 70% | 21 21 24 14 | real |
| ssm_beta_alpha | q8_0 | 64x2048 | 3.56 / 39 / 6.4% | 3.6 / 6% | 3.7 / 6% | 4.0 / 6% | 14 14 14 14 | real |
| attn_q | q8_0 | 8192x2048 | 33.37 / 534 / 86.7% | 33.8 / 86% | 34.5 / 84% | 36.3 / 80% | 11 11 11 11 | real |
| attn_k | q8_0 | 512x2048 | 4.06 / 274 / 44.5% | 4.0 / 45% | 4.5 / 40% | 5.4 / 33% | 24 12 12 12 | real |
| attn_v | q8_0 | 512x2048 | 4.02 / 277 / 45.0% | 4.0 / 45% | 4.5 / 40% | 5.4 / 33% | 12 12 12 12 | real |
| attn_output | q8_0 | 2048x4096 | 18.63 / 478 / 77.7% | 18.8 / 77% | 19.3 / 75% | 20.7 / 70% | 21 21 24 14 | real |
| shexp_gate | q8_0 | 512x2048 | 4.02 / 277 / 45.0% | 4.0 / 45% | 4.5 / 40% | 5.4 / 33% | 12 12 12 12 | real |
| shexp_up | q8_0 | 512x2048 | 4.02 / 277 / 45.0% | 4.0 / 45% | 4.5 / 40% | 5.4 / 33% | 12 12 12 12 | real |
| shexp_down | q8_0 | 2048x512 | 4.01 / 277 / 45.0% | 4.0 / 45% | 4.6 / 39% | 5.8 / 31% | 21 21 11 11 | real |
| hc_attn_down_inject | q8_0 | 260x8192 | 7.47 / 303 / 49.2% | 7.5 / 49% | 7.4 / 49% | 8.0 / 46% | 14 14 14 14 | real |
| hc_ffn_down_inject | q8_0 | 260x8192 | 7.40 / 306 / 49.6% | 7.4 / 50% | 7.4 / 50% | 8.0 / 46% | 24 14 14 14 | real |
| hc_attn_up | q6_k | 8192x256 | 4.50 / 382 / 62.0% | 4.9 / 58% | 5.7 / 49% | 7.2 / 39% | 11 11 11 11 | real |
| hc_ffn_up | q6_k | 8192x256 | 4.49 / 383 / 62.1% | 4.8 / 58% | 5.6 / 50% | 7.2 / 39% | 11 11 11 11 | real |
| output_hc_down | q8_0 | 256x8192 | 7.42 / 300 / 48.7% | 7.4 / 49% | 7.5 / 49% | 7.9 / 46% | 24 14 14 14 | real |
| output_hc_up | q8_0 | 8192x256 | 7.13 / 313 / 50.7% | 7.1 / 51% | 7.3 / 50% | 8.0 / 45% | 11 11 11 11 | real |
| output (head) | q6_k | 248320x2048 | 709.89 / 588 / 95.4% | 721.9 / 94% | 789.9 / 86% | 1325.6 / 51% | 12 11 11 21 | real |
| expert_gate/up (1 expert) | iq4_xs | 512x2048 | 4.02 / 139 / 22.5% | 4.2 / 22% | 4.6 / 20% | 5.4 / 17% | 12 12 12 12 | real |
| expert_down (1 expert) | q4_k | 2048x512 | 3.73 / 158 / 25.7% | 4.0 / 24% | 4.5 / 21% | 5.7 / 17% | 11 11 11 11 | real |
| synthetic iq3_xxs 2048x512 expert | iq3_xxs | 512x2048 | 4.60 / 87 / 14.2% | 4.7 / 14% | 4.8 / 13% | 5.7 / 12% | 11 11 12 12 | synthetic |
| synthetic iq2_xxs 2048x512 expert | iq2_xxs | 512x2048 | 4.55 / 59 / 9.6% | 4.6 / 10% | 4.7 / 9% | 5.6 / 8% | 12 12 12 12 | synthetic |
| synthetic iq3_xxs 12288x2048 | iq3_xxs | 12288x2048 | 23.74 / 406 / 65.9% | 25.4 / 62% | 28.5 / 55% | 48.1 / 32% | 42 41 21 21 | synthetic |
| synthetic iq2_xxs 12288x2048 | iq2_xxs | 12288x2048 | 20.44 / 317 / 51.5% | 22.2 / 47% | 25.5 / 41% | 39.8 / 26% | 41 41 41 21 | synthetic |
| synthetic iq4_xs 12288x2048 | iq4_xs | 12288x2048 | 26.92 / 497 / 80.6% | 27.9 / 78% | 31.5 / 69% | 48.9 / 44% | 11 11 11 21 | synthetic |
| synthetic q4_k 12288x2048 | q4_k | 12288x2048 | 27.69 / 511 / 83.0% | 28.5 / 81% | 33.5 / 69% | 49.8 / 46% | 11 11 11 21 | synthetic |

Single-launch times (us, N=1/2/4/8) are in `bench/results/m3.1/gemv_results.json` (`us_single`); for example attn_qkv_gate 38.6/39.8/43.8/59.1, ssm_out 23.8/24.0/24.8/26.7, head 712.5/724.9/811.7/1331.

`quantize_x` (F32 to int8 + meta): 3.4-3.6 us batched, 9.2-9.4 us single, for cols 2048/4096/8192 and N = 1/4/8 (launch floor; in the decode loop it is fused into the RMSNorm kernel).

### Goal check (section 6 of the task)
- **>= 85% at N=1 on the large dense shapes:** head 95.4% yes; `attn_q` 86.7% yes; `attn_qkv_gate` 85.0% (borderline, within the 8% run variance); `ssm_out` and `attn_output` 77.9% / 77.7% **no**. Synthetic IQ4_XS 12288x2048 80.6%, Q4_K 83.0%, IQ3_XXS 65.9%, IQ2_XXS 51.5% (random blocks; ALU/LDS-lookup bound, not tuned further).
- **Near-flat N=1 to N=4:** Q8_0 `attn_q` +3%, `ssm_out` +4%; Q5_K `attn_qkv_gate` +13%; head +11%; IQ4_XS +17%; Q4_K +21%; IQ3_XXS +20%; IQ2_XXS +25%. So flat for Q8_0, mildly rising for the others (more ALU per token: the weight word is unpacked once but each token needs its own dot4s and x register loads). N=8 is far from flat for Q5_K/Q6_K/IQ4_XS/Q4_K (+60 to +87% over N=1, 44-52% of roofline): at N=8 the 8 token x-registers force RPW=1-2 and the kernels become issue-bound. **Not fixed.**
- Why Q8_0 `ssm_out` is at 78%: not profiled. Likely causes (hypotheses): 2-byte-misaligned 16 B loads (the alignment experiment below measured 484 vs 607 GB/s for a 2 B offset, a penalty of about this size) and few rows (2048) for 60 CUs. The autotuner picked the best of its candidate configs.

## Comparison with llama.cpp (`test-backend-ops perf`, HIP build of ref/, same GPU)

`scripts/bench/ref_test_backend_ops_m31.patch` adds our shapes as MUL_MAT / MUL_MAT_ID cases (n = 1, 2, 4, 8 tokens). Raw log: `llamacpp_test_backend_ops.log`. **Not like-for-like with our table:** the llama.cpp tool re-runs the same tensor, so anything below ~64 MB sits in the Infinity Cache (its Q5_K 12288x2048 at N=1 is "667 GB/s", above the 616 GB/s DRAM roofline). To compare fairly I also ran our benchmark with a single 1 MiB-footprint copy (hot cache, `bench/results/m3.1/hotcache/`). N=1, us per call:

| Case | llama.cpp (hot) | ours hot | ours cold (table above) |
| --- | --- | --- | --- |
| Q5_K 12288x2048 | 25.96 | 21.08 | 33.04 |
| Q8_0 8192x2048 | 27.37 | 17.44 | 33.37 |
| Q8_0 2048x4096 | 10.98 | 13.56 | 18.58 |
| Q6_K head 248320x2048 (417 MB, cold for both) | 708.3 | 712.0 | 709.9 |
| IQ4_XS 12288x2048 (synthetic ours) | 15.51 | 21.84 | 26.92 |
| Q4_K 12288x2048 (synthetic ours) | 23.35 | 18.28 | 27.69 |
| IQ3_XXS 12288x2048 (synthetic ours) | 25.01 | 24.68 | 23.74 |
| IQ2_XXS 12288x2048 (synthetic ours) | 22.75 | 23.92 | 20.44 |

Reading: on the only shape that cannot hide in the cache (the head) we equal llama.cpp (710 vs 708 us at N=1; at N=4 790 us for us vs 927 for llama.cpp; N=8 1326 vs 985, llama.cpp is better). Hot-cache, we are faster on Q5_K, Q8_0 8192x2048 and Q4_K, about equal on IQ3_XXS, and slower on Q8_0 2048x4096, IQ4_XS (21.8 vs 15.5 us) and IQ2_XXS (23.9 vs 22.8 us). llama.cpp's IQ4_XS number (15.5 us, "1.1 TB/s" equivalent) is cache-inflated, so it says nothing about the cold case; I could not run llama.cpp cold (its tool has no weight rotation).
MoE: llama.cpp MUL_MAT_ID reads one matrix (IQ4_XS gate, 8 of 256 experts, n tokens): 9.8 / 13.7 / 22.1 / 101.6 us for N = 1/2/4/8, Q4_K down 13.8 / 21.4 / 38.1 / 98.7 us. The tool appears to use the same few experts for every token, so the experts are cache-resident; treat as optimistic for llama.cpp. Gate + up + down of llama.cpp (up assumed equal to gate): about 33 us at N=1; ours measures 37.5 us (cold, random experts, three launches incl. combine). At N=4 / N=8 llama.cpp's sum is about 82 / 300 us against our 145 / 403 us on random expert sets; the sets are not comparable (our N=8 reads 57 distinct experts = 97 MB), so no conclusion beyond "not obviously worse at N=1".

## MoE benchmark (`moe_results.json`)
Real experts of 4 layers rotated, random expert sets per call ("overlap mode": the expert sets of the N tokens deliberately share experts, see `moe_bench.cpp`); time per layer for gate+up+SwiGLU, down and combine together (3 launches):

| N | expert set | distinct experts (avg) | batched us | single us | GB/s on unique bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | random | 8.0 | 37.5 | 43.2 | 364 |
| 2 | random | 15.9 | 64.1 | 69.5 | 422 |
| 4 | random | 30.6 | 145.1 | 149.6 | 359 |
| 8 | random | 57.1 | 402.9 | 406.0 | 241 |
| 2 | overlap mode | 10.0 | 46.0 | 51.4 | 371 |
| 4 | overlap mode | 13.9 | 74.4 | 79.5 | 319 |
| 8 | overlap mode | 21.8 | 175.9 | 180.1 | 211 |

At N=1 a layer costs 37.5 us against 22 us at roofline (13.6 MB at 616 GB/s): 59%. The union is read once (N=4 with 14 distinct experts: 74 us versus 145 us with 31). The N=8 rate drops to 211-241 GB/s (the same issue as the dense N=8). The 3-launch structure has about 3.4 us floor each, so about 10 of the 37.5 us at N=1 is launch floor; in a persistent kernel these become phases.

## Per-token decode estimate (`per_token_estimate.md`)
Sum over the trunk's dense GEMVs (counts: 30x qkv_gate/ssm_out/beta_alpha, 10x attn q/k/v/out, 40x shared experts, hc_* x2, head, output_hc) with the batched (N=1) or single-launch times, plus the experts (40 layers x measured MoE time), plus 159 MB of dense tensors these kernels do not cover (F32 routers, BF16 indexer, etc.) at 616 GB/s (an estimate, not measured). Excludes: GDN recurrence, attention, norms, sampling, `quantize_x`, host overhead.

| N tokens (verify window) | dense covered us (batched) | dense covered us (single launches) | uncovered dense (est.) us | experts (40 layers) us | total ms batched | total ms single | vs the 4.4 ms "all bytes at roofline" |
|---|---|---|---|---|---|---|---|
| 1 | 4418 | 6712 | 258 | 1500 | 6.17 | 8.70 | 1.40x / 1.98x |
| 2 | 4490 | 6774 | 258 | 2564 | 7.31 | 9.81 | 1.66x / 2.23x |
| 4 | 4830 | 7146 | 258 | 5802 | 10.89 | 13.39 | 2.48x / 3.04x |
| 8 | 6249 | 8559 | 258 | 16114 | 22.62 | 25.06 | 5.14x / 5.69x |

The 4.4 ms figure is the plan's all-bytes-at-roofline number; our covered GEMVs read 1954 MB plus 159 MB estimated uncovered dense plus the experts; recurrent/KV state traffic is not included in our total. Per accepted token (window size N, all accepted): N=2 3.66 ms, N=4 2.72 ms (batched) per token, i.e. the dense reuse works but expert union growth eats most of it at N>=4.
Rough attribution of the extra 1.7 ms at N=1 (batched; my own approximation from the per-shape table, not a separate measurement): about 1.0 ms is the many small dense GEMVs (45-50% of roofline each: 40x `shexp` x3, `hc_*` x4, k/v) that sit on the launch floor; about 0.5 ms the experts (59% vs 100%); the rest is the large dense kernels at 78-95%. Single-launch times (+2.3 ms) show what plain launches would cost; the persistent kernel (D4) is the way to remove both floors, which is outside this task.

## Pack v1 proposal (numbers from this task)
Raw GGUF blocks lose bandwidth to alignment: coalesced 16 B/lane reads measured 607 GB/s at 16 B alignment, 540 at a 4 B offset, 525 at 8 B, 484 at 2 B (experiment in this session, not kept as a file; reproducible with the 40-line kernel described in the design notes). Types affected by block sizes that are not multiples of 16: Q8_0 (34 B), Q6_K (210 B), IQ4_XS (136 B), IQ3_XXS (98 B), IQ2_XXS (66 B). Q4_K (144 B) and Q5_K (176 B) are 16 B multiples and already reach 83-85%.
Proposal (not prototyped): repack each affected tensor so that a wave's 16 B-per-lane loads are contiguous and aligned: for Q8_0 store the 32 int8 of each block in a separate array from the F16 scales (rows 128 B-aligned), for Q6_K and the IQ types pad each block to 16 B multiples or split scales and quants into two aligned arrays. Expected gain (an estimate from the alignment experiment only, unverified): Q8_0 `ssm_out` from 78% toward 90%, if ssm_out reached 90% it would take about 16 us instead of 18.6 us per call, i.e. roughly 0.1 ms per token over 40 layers (arithmetic on measured numbers, not a measurement of a pack layout). A repack changes bytes only by padding (Q6_K to 224 B would be +6.7%, so splitting arrays without padding is preferred). Not built because the 85% goal is met without it on 3 of 4 shapes; decide after the persistent kernel shows whether the large Q8_0 shapes matter.

## What is unverified / not done
- IQ3_XXS and IQ2_XXS were tested on random blocks only (no real tensors, no MoE kernel for them: their expert types in the UD-IQ3_XXS/IQ2_XXS files are unknown here).
- Real hidden-state activations were not used; error numbers use synthetic heavy-tailed x. End-to-end logit parity with llama.cpp is M2/M3's job and was not run.
- N=3, 5, 6, 7 run through the next larger instantiation (4 or 8); their timings equal N=4 / N=8.
- Run-to-run bandwidth variance about 8% (561 vs 608 GB/s plain read in two runs); no repeats of the full session.
- The bench excludes the F32 router, the BF16 indexer and `ple_*` tensors (no kernels here); 159 MB of them is assumed at roofline.
- The llama.cpp comparison is hot-cache and uses its own expert choice; no cold llama.cpp numbers.
- No `rocprof` / ISA-level profiling of the 78% `ssm_out` case; the explanation above is a hypothesis supported by the alignment experiment, not a profile.
- Windows build: `MAAVO_GPU` is OFF there; the code under `src/gpu` is not Windows-tested (hipcc/`.so.7` paths are Linux).
- Shared files touched: `CMakeLists.txt` (appended block), `.gitignore` (one line). A running Strata (restarted by someone else during the task) delayed the measurement session by about 10 minutes; the GPU was idle for all numbers here (VRAM used 183 MiB at start).

## Proposals (no plan/spec edits made)
1. Add `src/gpu` (runtime), `cmake/maavo_gpu.cmake` and the activation format (int8 per 32 + `{d, s0, s1}`) to `docs/spec/engine_architecture.md` section 7.
2. D4: dense kernels read x as int8; every producer of an activation for a GEMV should write that format (fuse `quantize_x` into RMSNorm / SwiGLU epilogues).
3. Next kernel work in this order: persistent-kernel fusion of the small GEMVs (about 1 ms/token on the launch floor), N=8 register/ALU fix, pack v1 for Q8_0, MoE launch fusion.
