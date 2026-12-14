# Task M3.2 report: persistent decode kernel (decision D4), all-resident UD-IQ2_XXS

Status: the persistent kernel is built, correct and selectable (`--exec persistent`). Its greedy output is **identical** to the per-op path on all 9 M2.2 prompts and its 10-chunk KL is inside the gate. **It is not faster in any way that matters: 88.2 tok/s against 87.2 tok/s for the per-op path (+1.2%), which is 30.7% of the 287.77 tok/s roofline.** The expected win from removing 1423 launches per token did not appear, because the per-op path was not mainly launch-bound once it runs without the profiler (see "What the profile says"). Open issues and the biggest remaining leaks are at the end; no plan file was edited.

Environment: RX 7800 XT (gfx1101, 60 CUs / 30 WGPs), hipcc/HIP 7.13.99004, Strata stopped for the whole task, model `UD-IQ2_XXS` (2 shards), VRAM experts, `--n 64` unless noted. Working tree, nothing committed.

## What was built

| Item | Files |
| --- | --- |
| Persistent kernel (all phases, grid barrier, device-side argmax) | `src/kernels/hip/decode_persistent.hip` (new, 1227 lines), `src/kernels/hip/persistent_params.h` (new, device-side parameter block, phase enum), `src/kernels/hip/pk_quant.h` (new, wave-level quantizer and DPP helpers) |
| Engine integration (`--exec`, launch, occupancy check, prof buffer, debug taps) | `src/engine/engine.{h,cpp}`: `ExecMode`, `EngineOptions{exec, persistent_wgs, persistent_coop, persistent_prof}`, `EngineStats{barriers_last_eval, persistent_wgs, persistent_occupancy, phase_us_last_eval}` |
| CLI | `src/tools/run/main.cpp`: `--exec ops|persistent`, `--wgs N`, `--coop`, `--prof`, per-token latency line, `--taps-out/--taps-in/--cmp-token/--cmp-tap` (bisecting aids) |
| Test (ctest `gpu_persistent`) | `tests/test_gpu_persistent.cpp`, `CMakeLists.txt` (one test entry, same skip/serial rules as the other GPU tests) |
| Build | `cmake/maavo_gpu.cmake`: `decode_persistent` in `MAAVO_HIP_KERNELS` |
| Scripts | `scripts/bench/m3_2_profile.py` (rocprofv3 trace to per-op table), `scripts/bench/m3_2_roofline.py` (bytes per token from `maavo-inspect`), `scripts/bench/m3_2_compare.sh` (ops vs persistent, ids + tok/s) |
| Results | `bench/results/m3.2/` (see the list at the end) |

Touched outside the task area: `src/kernels/hip/gemv_common.h` got `IdentityRemap` / `Remap` parameters in `gemv_wg` (needed to remap hc-up rows inside the fused phase); behaviour of the existing kernels is unchanged (`gpu_gemv`, `gpu_moe`, `gpu_ops`, `gpu_forward` pass). `src/platform/` was not touched.

## Design

**One launch per token.** `decode_persistent` runs 256 threads per workgroup, 60 workgroups. All tensors, the layer table and per-token inputs are in one device parameter block (`persistent_params.h`, pointers in address space 1 so the compiler emits `global_*` and not `flat_*` instructions). The last workgroup to arrive at a barrier resets the counter and bumps a generation flag; the others spin on the flag. A spin timeout of 3 s (wall_clock64) sets an abort flag that the host turns into an error: a grid that is not co-resident fails loudly, never silently.

**Phase list per layer** (enum `PhaseKind`):

```
[PLE1 PLE2 once, before layer 0]
per layer:  A1A A2A  ( G1 G2 G3  |  Q1 Q2 Q5 Q6 )  A1F A2F  R  GU  DN
head:       A1H A2H HEAD  (+ FIN, no barrier)
```

* A1A / A1F / A1H: hc *down* projection (Q8_0 260 x 8192) of the attention half / ffn half / head.
* A2A / A2F / A2H: hc *up* projection (Q4_K / Q6_K 8192 x 256) + mixing + activation quantization of the next mixer input.
* GDN layer (30 of 40): G1 qkvz/beta/alpha GEMV with the conv + SiLU fused into the epilogue, G2 delta-rule step + norm + gate + quantization (`gdn_head`, one head per workgroup), G3 `ssm_out` GEMV.
* QSA layer (10 of 40): Q1 q/k/v/indexer GEMVs, Q2 prep + pooling, Q5 attention (one head group per workgroup), Q6 `attn_output` GEMV. Q3/Q4 (block scoring and top-k) are skipped (`full_topk` false) unless the number of pooled KV blocks exceeds the top-k size; they are implemented but did not run at the depths used here.
* R: router logits (F32 GEMV) + shared expert gate/up. GU: routed gate/up + SwiGLU (top-8 selection done redundantly by every workgroup, see below). DN: routed down + combine + shared down.
* HEAD: output GEMV with a running max (logits written for `want_logits`); FIN: workgroup 0 reduces the 60 candidates (lowest index on ties) and writes the token id on the device.

**Barriers: 415 per token** (measured, `--prof`): 30 GDN layers x 10 + 10 QSA layers x 11 + 2 (PLE) + 3 (head). That is one barrier per data dependency that crosses workgroups and no more (hc down needs the whole residual stream, every GEMV output feeds the next phase, etc.).

**Fusion (what removed launches and barriers):**
1. The previous half layer's residual update (`hc_combine` / `moe_finish`) is **not** a phase. It is applied by every workgroup while it loads the stream in the prologue of the next A1 (`load_stream`, pending state 1 or 2). Costs redundant reads (the stream is 4 x 2048 floats per workgroup) instead of a barrier.
2. RMSNorm and the two-term int8 quantization of the hc-down input are done by every workgroup in LDS, also redundantly, which removes the quantize launches and barriers. The two-term format (hi + lo int8, per-32 scale and the two 16-halves sums) is kept exactly; `quant_wave` was checked bit-identical to `quant_block8` over 1M random and tie-prone blocks.
3. hc up rows are remapped so a workgroup mixes and quantizes the same stream elements it produced (A2).
4. Router top-8 is a per-workgroup rank count over the 256 logits (no sort, no barrier); MoE down maps wave to expert; the shared expert down runs in the same phase through the job runner.
5. GDN conv is fused into the G1 epilogue; the head logits and running max in the HEAD epilogue.
6. Argmax on the device (FIN). The host feeds the next token from the device buffer; there is no per-token host reduction.

**Forward progress / co-residency.**
* HIP counts a WGP as one "multiprocessor" (30 on this GPU) and assumes 64 KB LDS each, so two workgroups per multiprocessor need LDS <= 32 KB. The kernel uses **31076 B LDS**, 256 VGPR, a small scratch (~12 B/lane) and has some SGPR spills; `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` returns **2**, so 60 workgroups fit co-resident (2 x 30). The engine checks this before launch: more workgroups than occupancy x multiprocessors fails with `unavailable: persistent grid of N workgroups does not fit co-resident (...)` (tested with 90 and 120, `bench/results/m3.2/final/wgs_launch_modes.txt`).
* `--coop` uses `hipModuleLaunchCooperativeKernel`; it accepts 60 workgroups here (device attribute checked first, otherwise `unavailable: ...`). Both launch modes produce identical results. `--coop` is consistently faster: 88.9 / 88.7 tok/s against 86.5 / 86.3 for the plain launch of the same kernel and 60 workgroups (2 runs each). I did not find out why.
* 30 workgroups also work (occupancy is a limit, not a requirement) but are much slower: 67.7 / 67.7 plain, 69.5 / 69.7 coop.
* The desktop shell keeps about 380 MiB of VRAM and shares the GPU. Over this task there was **no barrier timeout and no abort** in: the 54 benchmark runs, the 8 completed runs above, the 4 latency runs below, the 10-chunk KL run (20470 positions, 783 s) and all ctest runs. Per-token latency (host wall around one eval; 599 decode tokens each): persistent chat_1 min 11.10 / median 12.59 / p99 14.29 / max 14.36 ms; math_2 11.17 / 12.67 / 14.48 / 14.63 ms. No multi-millisecond outliers. For comparison the per-op path: chat_1 11.33 / 12.90 / 18.09 / 19.38 ms; math_2 11.36 / 12.40 / 14.94 / 15.28 ms. I conclude that the display did not cause stalls in these runs; it is not a proof that a heavy compositor load can never delay one workgroup (a delayed workgroup stalls the whole grid by design).

## What the profile says (before)

Per-op path, `rocprofv3 --kernel-trace`, 33 analysed decode tokens (`bench/results/m3.2/prof_base/`, table in `ops_profile_summary.txt`, parser `scripts/bench/m3_2_profile.py`): **9014 us/token of kernel time, 6113 us/token of gaps between kernels, 15127 us/token span, 1426 launches per token** (the profiled span of 15.1 ms/token is longer than the 11.5 ms/token the same path takes without the profiler, so the profiler's gap figure is inflated by an amount I did not separate). By group (us/token): moe 2397, hc 2027, gdn 1948, qsa 960, head 697, shexp 613, ple 174, quantize 144, hc_combine 83. Largest single ops: gdn qkvz GEMV 822, hc down GEMV 689, moe gate/up 678, head GEMV 605, moe down 595, ssm_out 538, router top-8 418, router GEMV 395, hc rmsnorm 390, hc up GEMV 359, gdn step 346. The small ops are what launch fusion should remove: router top-8 9.9 us, rmsnorm 4.9 us, gdn_step 11.5 us each, far below any GEMV of the same layer.

The unprofiled per-op path decodes at 87.2 tok/s (11.47 ms/token), the persistent kernel at 88.2 tok/s (11.33 ms/token). So in this engine the 1424 launches per token cost far less than the profile's gap figure suggests (my reading: queued launches overlap, not verified); the leak the persistent kernel has to attack is the **kernel time itself**, and there it has so far only matched the per-op kernels.

## Profile (after): persistent kernel, `--prof`, chat_1, 63 decode tokens

Source: `bench/results/m3.2/final/prof_persistent.txt` (WG0 `wall_clock64` marks; the phase time is the time between consecutive barriers as seen by WG0, `wait/each` is the part WG0 spent waiting at the barrier after finishing its own share). `mark*` rows are sub-intervals inside the next phase and are disjoint from the other rows.

| phase | us/token | per token | us each | wait each |
| --- | ---: | ---: | ---: | ---: |
| ple key/value GEMV | 92.0 | 1 | 92.04 | 6.52 |
| ple inject | 20.0 | 1 | 20.00 | 0.95 |
| hc attn down | 398.2 | 40 | 9.96 | 2.41 |
| hc attn up + mix + quant | 387.8 | 40 | 9.69 | 0.48 |
| gdn qkvz/beta GEMV + conv | 1407.2 | 30 | 46.91 | 6.53 |
| gdn step + norm + quant | 456.1 | 30 | 15.20 | 0.99 |
| gdn ssm_out GEMV | 745.6 | 30 | 24.85 | 1.20 |
| qsa q/k/v/idx GEMV | 490.2 | 10 | 49.02 | 6.51 |
| qsa prep + pool | 42.4 | 10 | 4.24 | 0.82 |
| qsa attention | 321.9 | 10 | 32.19 | 2.25 |
| qsa o GEMV | 202.2 | 10 | 20.22 | 1.95 |
| hc ffn down | 413.9 | 40 | 10.35 | 2.45 |
| hc ffn up + mix + quant | 381.3 | 40 | 9.53 | 0.48 |
| moe router + shared gate/up | 721.6 | 40 | 18.04 | 1.94 |
| moe gate/up + swiglu | 964.7 | 40 | 24.12 | 3.06 |
| moe down + combine (+ shared down) | 309.6 | 40 | 7.74 | 1.44 |
| head hc down | 10.2 | 1 | 10.24 | 3.02 |
| head hc up + mix + quant | 13.8 | 1 | 13.76 | 0.57 |
| head output GEMV | 1157.7 | 1 | 1157.68 | 131.19 |
| mark0 (A1 prologue: loads of the stream) | 427.7 | 81 | 5.28 | |
| mark1 (A1: rms) | 34.2 | 81 | 0.42 | |
| mark2 (A1: quantization) | 1043.4 | 81 | 12.88 | |
| mark4 (GU: router top-8) | 278.8 | 40 | 6.97 | |
| mark5 (GU: table init) | 40.7 | 40 | 1.02 | |
| mark6 (DN: quantize h) | 277.1 | 40 | 6.93 | |
| mark7 (DN: table init) | 50.0 | 40 | 1.25 | |
| mark8 (DN: routed down GEMV) | 472.7 | 40 | 11.82 | |
| **total** | **11161.0** | | | |

Total in-kernel time 11161 us/token against 11.28 ms/token of host wall (88.7 tok/s in that run), so about 0.1 ms/token is host-side (launch, token read-back). Barriers per token 415, summed WG0 barrier wait **1010 us/token (9.0%)** of which 131 us is the head (the last workgroups finish the 350 MB output GEMV later than WG0). Groups (rows are disjoint): A1 prologues (marks 0-2) 1505 us (13.5%), barrier waits 1010 us (9.0%), the rest are GEMV/compute work.

Note on the profile layout: because A1 does RMSNorm + quantization in its prologue, the "hc down" row is the GEMV after the prologue; the quantization (mark2, 12.9 us per half layer, 81 times per token) is the most expensive single piece of "glue" and runs on all 60 workgroups at once on the same data.

## Roofline

Bytes per token for UD-IQ2_XXS at depth 100 (`scripts/bench/m3_2_roofline.py` on `maavo-inspect` of the model, `bench/results/m3.2/roofline_iq2xxs.txt`): trunk dense weights 1,781,305,856 B + routed experts (8 of 256, 40 layers) 290,979,840 B + recurrent state read 66,158,592 B + QSA KV/indexer 2,132,480 B + embeddings 2,304 B = **2,140,579,072 B** = 1.9936 GiB. At the measured 616 GB/s (M0.2) that is **3.4750 ms/token = 287.77 tok/s** (reads only; the 66 MB state write per token is not counted).

| path | tok/s | ms/token | % of roofline |
| --- | ---: | ---: | ---: |
| per-op (`--exec ops`) | 87.2 (steady state, runs 2-3) | 11.47 | 30.3% |
| persistent (`--exec persistent --coop`) | 88.2 | 11.33 | 30.7% |
| roofline | 287.77 | 3.475 | 100% |

## Throughput measurements

Command per run: `maavo-run --model <UD-IQ2_XXS> --prompt "$(cat bench/prompts/<p>.txt)" --n 64 --ids --quiet --exec ops|persistent [--coop]`; every run is one process: one prompt of the M2.2 set (chat_1 has 39 tokens; the others were not counted here; prefill is teacher-forced one token at a time and is not the subject) followed by **63 decode tokens** (the first of the 64 comes from the prefill). 9 prompts x 3 runs x 2 modes, run back to back by `scripts/bench/m3_2_compare.sh` as a systemd unit (`maavo-m32-cmp`), raw files in `bench/results/m3.2/final/`.

| | n runs | mean tok/s | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| ops, all runs | 27 | 84.57 | 87.12 | 66.78 | 87.55 |
| ops, runs 2-3 of each prompt | 18 | 87.16 | | | |
| persistent `--coop`, all runs | 27 | 88.24 | 88.26 | 87.21 | 89.00 |

The first ops run of most prompts is slower (66.8 to 84.2 tok/s: chat_2 79.88, chat_3 80.13, code_1 81.55, code_2 82.72, code_3 84.17, math_1 83.47, math_2 66.78, math_3 68.08, chat_1 87.55); it recovers on runs 2 and 3. I did not find out why (the persistent runs, which follow the ops runs, did not show it). I therefore give both the all-runs and the runs 2-3 figures; the conclusion (+1.2% to +4%, i.e. no real difference in steady state) does not change.

Longer decode (`--n 600`, 599 decode tokens, depth up to ~640 tokens): ops 74.07 (chat_1) / 79.94 (math_2) tok/s, persistent 79.58 / 78.76 tok/s (`bench/results/m3.2/final/latency_tail.txt`). Both paths slow down with depth and the difference between them is inside the run-to-run spread. The cause of the slowdown with depth (QSA attention and indexer growth, GPU clocks) was not examined.

## Exactness

Gate: greedy ids of persistent equal ops on `bench/prompts/{chat,code,math}_*.txt`. **Result: identical on all 9 prompts, and every one of the 27 persistent runs equals every one of the 27 ops runs** (63 + 1 ids each, compared as strings).

Beyond that, the kernel is **bit-identical to the per-op path at layer level**: `--compare-ref ... --cmp-tap l_last` (the residual stream after every layer, 8192 floats, persistent replayed per layer against stored per-op taps) shows 0 differing elements in all 40 layers for tokens 0, 1, 5, 19 and 38 of the chat_1 prompt (`maavo-run --model <m> --compare-ref bench/results/m3.2/chat1_prompt_ids.txt --taps-in <taps> --exec persistent --coop --cmp-token N`). This took work: three places where the compiler contracts multiply-adds in the separate per-op kernels but not in the inlined persistent code, each fixed with explicit `__builtin_fmaf` in the same order as the per-op kernel: (1) the RMSNorm sum of squares in A1, (2) `gdn_head` pass 1 (`sum += (S*decay)*k`), (3) `gdn_head` pass 2 (`r += k*delta`, `out += r*q`). Without them the logits differed in the last bit, and at layer 5 of token 19 the router's 8th and 9th probabilities differ by only 6.2e-6 relative, so a last-bit change flips an expert and the stream differs by far more than an ulp (the per-op path itself deviates from the CPU reference through exactly such a flip; persistent does not). Reordering any reduction would put that risk back, so every reduction order in the kernel is kept as in `ops.hip`.

KL gate (10 chunks, `bench/results/m2.2/oracle_iq2xxs_10chunks.kld`; persistent, 60 workgroups, `--coop`; `bench/results/m3.2/kl_persistent_60wg.{log,json}`, `kld_persistent_60wg.tsv`): **mean KLD 0.002271 (gate <= 0.021615), top-1 98.862% (gate >= 96.590%)**, median 0.000031, p99 0.044444, p99.9 0.153379, max 0.511044, mean NLL 0.88250 against 0.88265 base, 20470 positions, 783.4 s. An earlier run of an earlier kernel version with 30 workgroups (`kl_persistent_30wg.*`: mean 0.002362, top-1 98.813%) is kept for the record only; it predates the fma fixes.

ctest (`build_gpu`): all 9 pass (`unit_tests`, `tokenizer_parity`, `chat_template_parity`, `schema_validation`, `gpu_gemv`, `gpu_moe`, `gpu_ops`, `gpu_forward`, `gpu_persistent`). `gpu_persistent` builds an ops engine and a persistent engine (coop) on the IQ2_XXS model, feeds the 39-token chat_1 prompt (ids stored in the test) and generates 24 tokens: it checks the 24 ids are equal, `launches_last_eval == 1` for persistent and > 1000 for ops, barriers > 100, and the logits agree to rel-rms < 1e-3 (it passes; before the fma fixes the same check read 7.97e-3 and failed. The threshold is kept loose so that a future legitimate reordering is judged by the KL gate; bit-identity itself is shown by the tap comparison above, not by this test).

## Honest assessment: where the time goes (persistent, per token, 11.16 ms)

Ideal GEMV time per phase at 616 GB/s, from the per-tensor bytes in `roofline_iq2xxs.txt`, against the measured phase time (which includes the barrier wait):

| phase | ideal us (bytes / 616 GB/s) | measured us | factor |
| --- | ---: | ---: | ---: |
| gdn qkvz GEMV (424.7 MB / 30 layers = 14.2 MB) | 23.0 | 46.9 | 2.0x |
| gdn ssm_out (206.4 MB / 30 = 6.9 MB) | 11.2 | 24.9 | 2.2x |
| head output GEMV (349.6 MB) | 567.6 | 1157.7 | 2.0x |
| moe router + shared gate/up (83.9 + 89.1 MB over 40 layers = 4.3 MB) | 7.0 | 18.0 | 2.6x |
| moe gate/up + down, routed (291 MB / 40 = 7.3 MB) | 11.8 | 31.9 (24.1 + 7.7) | 2.7x |

Everything that streams weights runs at roughly 40-50% of the measured bandwidth, and on top of that sit the A1 prologues (1505 us), the barrier waits (1010 us) and the non-streaming phases (gdn step 456, qsa attention 322). I did not run a counter-based analysis of why the GEMVs reach only half the bandwidth inside the persistent kernel; the M3.1 standalone kernels reached 78-85% of 616 GB/s on the large dense shapes (UD-IQ4_XS types, batched launches). Differences between those and the persistent versions are: 60 workgroups of 256 threads (8 waves per CU and 1 workgroup per CU), 256 VGPR / 31 KB LDS limiting what can be hidden, a 181 KB code object against a 32 KB instruction cache (a cold A1 pass costs 12.5 us, a warm one 9.3 us), and every phase starting from a barrier with no weight prefetch. That list is a hypothesis, not a measurement.

## Open issues

1. **The persistent kernel is not faster than the per-op path** (+1.2%). The goal of the task (maximum decode speed) is not met.
2. Per-op first-run slowness (66-84 tok/s on the first ops run of a prompt) and the 2.7% advantage of `--coop` over a plain launch are unexplained.
3. The 60-workgroup grid is bounded by 31076 B LDS (2 per WGP). More workgroups need less LDS in A1 (20 KB of `s_act` is used by the per-workgroup quantization).
4. A single workgroup that is delayed stalls everyone. No stall was seen (above), but there is no mitigation other than the 3 s abort.
5. Debug aids are still in the kernel and CLI: `PK_MARK` (WG0 timestamps, costs only when `--prof` is on), `dbg_stop` / `dbg_layer` dumps, `--taps-*`. They were used for the bit-exactness bisect and cost nothing measurable when off; they could be removed once D4 is settled.
6. `K_Q3` / `K_Q4` (QSA contexts above 512 selected entries) are implemented but the test prompts never exercise them; only depths up to ~640 were run.
7. Only UD-IQ2_XXS (moe kinds in the table) was run in persistent mode; other quant mixes were not tested.
8. The number `1.2%` is from 27 vs 27 runs on one machine; the spread within persistent is 2% (87.21 to 89.00), so I trust the sign but the effect is small.

## Next-biggest leaks (by measured size) and proposals

1. **A1 prologue, 1505 us/token (13.5%).** Quantization (mark2, 12.9 us x 81) is done 60 times redundantly. Alternative: one extra barrier per half layer and distributed quantization (each workgroup quantizes 1/60 of the stream and publishes int8 + metadata), which also frees 20 KB LDS (possibly allowing more than 60 workgroups). A micro-benchmark showed the quantizer is throughput-bound (0.4-0.6 us per 32-block per wave), so reducing the redundancy is the lever. Cost/benefit unknown: +81 barriers x ~2.4 us = ~200 us against up to ~1000 us saved.
2. **GEMV phases at ~2x ideal (qkvz 1407, ssm_out 746, head 1158, moe 1996 us/token).** Prefetching the next phase's weights into L2/MALL while the grid waits at the barrier and while A1 works (weights are independent of the barrier), and splitting each weight tile in more loads in flight per wave. This is the biggest lever and is not tried.
3. **Barrier waits, 1010 us (9.0%).** The head (131 us) is imbalance: 60 tiles of unequal cost. Others are the latency of the arrival counter (wait/each of 0.5 to 6.5 us per barrier in the table) and imbalance inside GEMVs; replacing the single counter with a hierarchical (per-WGP) counter or with per-tile flags (producer/consumer instead of a full barrier, e.g. GU -> DN) would shorten it.
4. **MoE router top-8 (279 us) and quantization of h (277 us)** are done on every workgroup; the top-8 could be done by one workgroup in R and published (one barrier already exists between R and GU).
5. **Speculation / multi-token (plan proposal).** M3.1 showed the GEMVs are near-flat from N=1 to N=4 tokens per call (+4% to +13%). A persistent kernel for N=2..4 tokens (MTP / draft verification) amortizes the same weight bytes over several tokens, so the 287.77 tok/s per-token roofline does not apply to it. With the per-token cost currently at ~2.1x ideal, this route gains more than any single leak above; the barrier count per token does not change with N, so the fixed costs also drop per token. Proposed to schedule next to M5 (speculative decoding).
6. **Plan change proposal (D4).** The plan assumed launch overhead was the main cost of the per-op path. Measured without the profiler it is not: per-op 87.2 tok/s vs persistent 88.2 tok/s with the same kernels' arithmetic. I propose to treat "persistent" as a vehicle for fusion and prefetch, not as a goal; the target for the next task should be the weight-streaming efficiency of the phases (leak 2) and the A1 redundancy (leak 1), judged against the 3.475 ms/token bytes roofline rather than against the per-op baseline.

## How to reproduce

```
cmake --build build_gpu -j4
ctest --test-dir build_gpu                      # all 9 pass
M=~/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
build_gpu/maavo-run --model $M --prompt "$(cat bench/prompts/chat_1.txt)" --n 64 --ids --exec persistent --coop --prof
scripts/bench/m3_2_compare.sh $M bench/results/m3.2/final 3 64     # via systemd-run for the full set
systemd-run --user --unit=maavo-m32-kl60 --collect --working-directory=$PWD bash -c \
  "build_gpu/maavo-run --model $M --kl-base bench/results/m2.2/oracle_iq2xxs_10chunks.kld --exec persistent --coop --report <json> --kld-out <tsv> > <log> 2>&1"
python3 -I scripts/bench/m3_2_roofline.py bench/results/m3.2/inspect_iq2xxs.txt --depth 100
```

Results in `bench/results/m3.2/`: `base_ops_{1,2}.json`, `prof_base/` (rocprof csv + `ops_profile_summary.txt`), `inspect_iq2xxs.txt`, `roofline_iq2xxs.txt`, `chat1_prompt_ids.txt`, `cmp_ops*.txt` / `cmp_persistent.txt` (earlier bisect output), `kl_persistent_60wg.{log,json}`, `kld_persistent_60wg.tsv`, `kl_persistent_30wg.*` (earlier kernel), `final/` (54 benchmark runs, `prof_persistent.txt`, `latency_tail.txt`, `wgs_launch_modes.txt`).
