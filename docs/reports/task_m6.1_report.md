# Task M6.1 report: batched prefill on the GPU

Status: **correct and 1.6 to 2.0 times faster than Strata on prefill, but the 3,100 tok/s target at 16K and 32K is NOT met** (best measured 2,614 tok/s at 16K and 2,484 tok/s at 32K, both UD-IQ4_XS with the expert cache). All GPU runs went through `scripts/gpu_run.sh`; Strata was stopped during the measurements.

Design: `docs/spec/prefill_design.md`. Its [ESTIMATE] numbers (8 of them) are superseded by the measurements below (I did not edit them in place).

## 1. What was built

- `src/kernels/hip/prefill_common.h`, `prefill_gemm.hip`: WMMA GEMMs (128x128x64 tile, F16 activations, weights dequantised per 32-element sub-block into LDS as F16, F32 accumulation, software-pipelined main loop). Kernels `pf_gemm_<type>` for q8_0, q5_k, q6_k, q4_k, iq4_xs, iq3_xxs, iq3_s, iq2_xxs, iq2_xs, iq2_s; `pf_gemm_bf16`; `pf_sgemm_f32` (router, 64x64 tile).
- `src/kernels/hip/prefill_ops.hip`: hyper-connection (hc) norm/mix/combine, PLE, GDN conv/norm/scan/out, QSA prep/pool/score/radix top-k/attention (WMMA, plus an FMA reference), MTP prep, router, counting sort of (token, slot) pairs by expert, SwiGLU, MoE combine, argmax.
- Grouped MoE: `pf_moe_gu_<type>` (gate/up + SwiGLU) and `pf_moe_dn_<type>` for every gate/up and down type pair of the MoeKinds in the two target files.
- `src/engine/prefill.{h,cpp}` (`Prefiller`), `Engine::prefill` (+ `prefill_available`, `prefill_info`, `set_prefill_tap`), `EngineOptions::prefill_chunk / prefill_prof / prefill_stage_experts`.
- `maavo-run`: `--prefill teacher|batched`, `--prefill-chunk`, `--prefill-prof`, `--prefill-stage`, `--prefill-bench LENS`, `--cmp-prefill`; the KL mode and generation use the batched path when selected.
- Tests: `tests/test_gpu_prefill.cpp` (6 tests). Scripts: `scripts/bench/m6_1_prefill.sh` (speed table), `scripts/bench/m6_1_greedy.sh` (greedy continuation).

Mechanism summary:
- One chunk (default 2048 tokens) is one `ExpertCache::PassGuard` pass. No DMA writes into live cache structures; the routing of the last min(n,128) prompt tokens is reported afterwards.
- Cache mode: experts of layer il+1 that are not resident are copied from the pinned store into a double-buffered staging area on a second stream (192 x 1 MiB of VRAM; capacity 96 experts per buffer, any excess is read zero-copy and counted). Without staging the cache mode was PCIe-bound at 272 tok/s. In all runs below "left zero-copy" was 0.
- Ring-slot state: reads the slot of pos0-1, writes the slot of pos0+T-1; the GDN S scan is in place. MTP cache fill (block 40) is done at the end of prefill and sets `mtp.n = n_past`.
- Scratch: 446 MiB at chunk 2048. Because it costs expert-cache slots, **`prefill_chunk` defaults to 0 (off) in `EngineOptions`**; `maavo-run --prefill batched` sets 2048.

## 2. Correctness

All run with the final binary (`bin_v5`, built from the tree as it is now).

**Per-op tests** (`maavo_gpu_tests prefill`, 6 ran, 0 failed; log `bench/results/m6.1/unit_prefill_final.log`): dense GEMM for all 10 quantised types, F32 router GEMM, BF16 GEMM, grouped MoE for all 7 MoeKinds including the sort checks (h rms rel 3.6e-4 to 3.7e-4, y rms rel 3e-5 to 2.1e-4 against a CPU reference), WMMA attention vs FMA attention (rms rel 2.7e-4 and 3.3e-4), GDN scan (output rms rel 1.0e-7, state 6.5e-8).
**Not covered by a dedicated per-op test:** hc norm/mix, PLE, QSA prep/pool/topk, router tail. They are covered only end to end (KL, greedy, the `--cmp-prefill` per-layer comparison, MTP fill below).

**KL gate, UD-IQ4_XS, 10 chunks, production config (`--exec window --experts cache`, batched prefill, staging)** (`kl_iq4xs_batched_cache.{log,json}`, `kld_iq4xs_batched_cache.tsv`):

| | measured | gate | result |
|---|---|---|---|
| mean KL | 0.012169 | <= 0.021615 | PASS |
| top-1 | 97.5183% | >= 96.590% | PASS |

Median KL 0.000090, p99 0.2204, max 2.41. Device range check: 0 bad pointers, 0 mismatching table audits. An earlier run in the host-pinned configuration gave mean KL 0.011961 and top-1 97.6356% (`kl_iq4xs_batched_host.*`). Per chunk the KL varies from 0.0023 to 0.038 (chunks 6 and 7 are the worst, top-1 about 94.5 to 95.2%); I did not investigate why.

**Greedy continuation, 64 generated tokens, teacher-forced prefill vs batched prefill, 9 prompts** (`greedy_*_final.log`). **Not bit-identical:**

| model / config | identical | different (first differing generated token) |
|---|---|---|
| UD-IQ2_XXS, VRAM, window | 6 of 9 | chat_2 (token 42), chat_3 (26), math_2 (59) |
| UD-IQ4_XS, cache, window | 7 of 9 | math_1 (48), math_2 (43) |

Every difference starts at generated token 26 or later, never in the first 25 tokens. The likely cause (not isolated by an experiment) is the numeric difference between the paths: the decode path uses two-term int8 activations, the batched path F16 activations with F32 accumulation, and a near-tie in routing or in the top-2 logits then flips. I did not run a state-equality comparison (final recurrent state vs teacher-forced) beyond the per-layer `--cmp-prefill` tool used during development.

**Decode continuation after prefill:** every greedy run above decodes 64 tokens after a batched prefill, including the MTP draft path for the IQ2_XXS run. MTP cache fill (`mtp_fill_iq2xxs.log`, 3 corpus offsets, 61 tokens): next token and three draft tokens identical between the windowed path and the batched fill in all 3.

## 3. Speed (measured, median of 3 runs, tokens/s)

Command: `scripts/gpu_run.sh scripts/bench/m6_1_prefill.sh <bin dir> v5` (logs `prefill_speed_*_v5.log`), chunk 2048, `--exec window`. IQ4_XS: expert cache with the seeded profile `bench/results/m2.3/expert_profile_iq4xs.bin` (179 slots per layer, 11,635 MiB); IQ2_XXS: all experts in VRAM.

| prompt length | UD-IQ4_XS cache | UD-IQ2_XXS VRAM | Strata (IQ4_XS, from the task) |
|---|---|---|---|
| 512 | 2,291.4 (223.4 ms) | 2,301.0 (222.5 ms) | not given |
| 4,096 | 2,835.7 (1,444.5 ms) | 2,695.1 (1,519.8 ms) | 1,411 |
| 16,384 | 2,613.5 (6,269.0 ms) | 2,492.2 (6,574.0 ms) | 1,550 |
| 32,768 | 2,484.2 (13,190.6 ms) | 2,374.8 (13,798.4 ms) | 1,574 |

Target: >= 3,100 at 16K and 32K. **Not met**: 84% (IQ4_XS, 16K) and 80% (IQ4_XS, 32K) of the target. Against Strata the IQ4_XS ratios are 2.01x (4K), 1.69x (16K), 1.58x (32K). Before the batched path, teacher-forced prefill ran at 40 to 100 tok/s (51 to 100 tok/s in the greedy runs). Run-to-run spread within a batch is small (min and median within 1%); the "max" values in the logs (up to 25 s) are the first, cold run of a batch. The 32K IQ2_XXS median in the three batches v3 and v5 differ by about 3% (13,425 ms vs 13,798 ms); I did not find the cause.

Phase breakdown at 32K, UD-IQ2_XXS VRAM (`prefill_speed_iq2xxs_vram_v5.log`, total 13,798 ms):

| phase | ms | share |
|---|---|---|
| MoE gate/up + down | 1,976 + 1,309 | 14.5% + 9.6% |
| QSA attention | 1,672 | 12.2% |
| GDN scan | 1,618 | 11.8% |
| GDN gemm in / out | 1,215 / 488 | 8.9% / 3.6% |
| QSA score + top-k | 1,076 + 341 | 7.9% + 2.5% |
| hc (norm, down gemm, up gemm, mix out) | 467 + 446 + 310 + 517 | 3.4% + 3.3% + 2.3% + 3.8% |
| MoE router gemm, route, sort, shared gemms, combine | 311 + 82 + 86 + 415 + 323 | 2.3% + 0.6% + 0.6% + 3.0% + 2.4% |
| layer combine, PLE, QSA gemm in/out, prep+pool, conv+norm, head | 176, 51, 382/138, 64, 197, 3 | 1.3%, 0.4%, 2.8%/1.0%, 0.5%, 1.4%, 0.0% |

Reaching 3,100 at 32K needs the total to fall from about 13.2 s to about 10.6 s (IQ4_XS), i.e. 20% less time.

## 4. Optimisation history (measured)

- Expert staging in cache mode: 272 tok/s (PCIe-bound) to about 1,600 to 1,860 tok/s.
- WMMA attention and the GDN scan fix to 2 lanes per state column (163 VGPRs, no scratch; 8.5 s to 1.5 s at 32K) took it to about 2,330 to 2,650.
- Last session: next-tile K/V register prefetch in the attention kernel (868 ms to 802 ms at 16K, IQ2_XXS), float4 hc norm/mix (254 to 234 ms and 288 to 258 ms at 16K). Together about 1% of total time. I stopped optimising there.

## 5. What would still be needed for the target (not done)

- GDN: the chunked WY form of the scan (designed in the design doc, **not implemented**); the scan is a sequential per-token loop and is 11.8% of the time.
- QSA attention gathers about 8.6 GB of K/V rows per chunk and layer (2048 selected cells x 2 groups per token) and is gather/latency bound; the 8 heads are padded to 16 WMMA rows (half wasted). Score (7.9% at 32K, O(T^2) in pooled keys) could use WMMA tiles and a histogram top-k.
- hc down GEMM has only 256/260 output columns (32 to 48 blocks on 30 CUs); a split-K or smaller tile would help; hc norm and mix run at roughly 260 to 330 GB/s, below the memory bandwidth.
- MoE gate/up + down is 24% at roughly 22 TFLOPs effective by my estimate (not measured with a counter).

None of these was attempted or measured, so the gain from each is unknown.

## 6. Caveats and deviations

- `MAAVO_PF_ATTN=fma` (environment variable) switches to the FMA attention kernel for A/B tests.
- Scratch 446 MiB (chunk 2048) plus staging 192 MiB come out of the VRAM that the expert cache would use; hence `prefill_chunk` defaults to 0 in `EngineOptions`.
- `Engine::prefill` rejects debug hooks and a mismatch between `mtp.n` and `n_past`.
- Shared files touched: `CMakeLists.txt` (prefill.cpp, test_gpu_prefill), `cmake/maavo_gpu.cmake` (prefill_gemm, prefill_ops), `src/engine/engine.{h,cpp}` (prefill API, setup_prefill), `src/engine/expert_cache.h` (accessor `layer_info`, currently unused by the binding), `src/tools/run/main.cpp` (flags above). No Windows files touched.
- The KL gate used the reference `bench/results/m2.3/ref-f32/base.kld`, 10 chunks, `--ctx 4096`, scored positions 2048..4094 per chunk (20,470 positions).
- Result files: `bench/results/m6.1/` (`*_final.log`, `kl_iq4xs_batched_cache.*`, `prefill_speed_*_v5.log`; v1 to v3 are earlier iterations kept for history).
