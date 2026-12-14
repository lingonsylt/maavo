# Task M3.5 report: flattening the N-token window kernel

Status: partly done. Per-pass times for N = 1..4 are lower (table in section 2), the output is still bit-identical to sequential N=1 passes, all 10 ctest tests pass. The pass is not flat in N: N=4 is still 2.1x N=1 (19.3 ms vs 9.1 ms), and the biggest remaining N-scaling items (GDN step, hc down, MoE phase latency) are not fixed. I stopped when the remaining ideas needed a redesign (WMMA / lane-per-row) that did not fit the budget.

Conditions of all timings: Strata stopped, GPU otherwise idle, UD-IQ2_XXS, all experts in VRAM, 60 workgroups, cooperative launch, `--exec window --coop --bench-window N`, 96 generated tokens replayed in windows of N. **The M5.1 CPU job was running the whole time** (loadavg 6.4 to 7.3 before, during and after each run; per-run values in `bench/results/m3.5/final*/env.txt`). The M3.4 numbers were taken under the same kind of load.

## 1. Profile: where the N-scaling goes (task item 1)

Per-phase profiles with `--prof` (mean over the passes of one replay, 577 barriers per pass, time between barriers seen by WG 0). Files: `bench/results/m3.5/base/prof_N{1,2,4}.txt` (kernel as it was at the start of this task, re-measured in this session), `bench/results/m3.5/final_prof/prof_N{1,2,3,4}.txt` (final kernel). Groups in us per pass, final kernel (the start-of-task profile in the right-hand block; there is no start-of-task N=3 profile because it ran the N=4 code):

| group | N=1 | N=2 | N=3 | N=4 | | start N=1 | start N=2 | start N=4 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| ple (engram, key/value, inject) | 103 | 140 | 177 | 217 | | 108 | 144 | 215 |
| hc (prep streams, down, up+mix+quant), attn and ffn, 80 phases | 2138 | 2697 | 3326 | 3720 | | 2361 | 2732 | 3648 |
| gdn qkvz/beta gemv + conv | 1158 | 1490 | 1958 | 2291 | | 1288 | 1905 | 2962 |
| gdn step + norm + quant | 624 | 976 | 1299 | 1638 | | 658 | 996 | 1616 |
| gdn ssm_out gemv | 620 | 766 | 1010 | 1170 | | 697 | 864 | 1279 |
| qsa (q/k/v/idx, prep, attention, o) | 1150 | 1228 | 1451 | 1818 | | 1145 | 1341 | 1895 |
| moe router + top-8/shared gate-up + quantize | 960 | 1166 | 1295 | 1529 | | 1027 | 1202 | 1629 |
| moe gate/up + swiglu (expert union) | 694 | 1210 | 2340 | 3155 | | 1072 | 2069 | 3985 |
| moe down + combine | 863 | 1446 | 2071 | 2622 | | 887 | 1542 | 2946 |
| head | 696 | 700 | 1126 | 1030 | | 788 | 1061 | 1341 |
| total | 9006 | 11820 | 16053 | 19190 | | 9434 | 13262 | 20923 |

Where the +10.2 ms from N=1 to N=4 goes (final kernel, us): moe down 1759, moe gate/up 2461 (together 4.2 ms, 41%), gdn step 1014, gdn qkvz+conv 1133, hc 1582 (of which hc down 695 and hc up 708, prep streams 178), gdn ssm_out 550, qsa 668, moe router/top-8/quantize 569, head 334, ple 114.

Findings, with the evidence I have:

1. **MoE expert union is the largest part.** The gate/up phase is (expert, row-tile) tiles over the union of the window's experts. The number of tiles grows with the union size (up to 32 experts at N=4), and each tile has a fixed latency of about 6 us that is exposed per phase. I never measured the union size per pass, so the split of the growth between "more tiles" and "more work per tile" is an inference from the timing of the pipelined and non-pipelined variants, not a measured split. Gate/up and down are each read once per expert for all tokens routed to it (this was already the case in the M3.4 kernel, see section 3).
2. **Dense GEMV at N>1 was not bound by dequantization.** Hoisting the unpack out of the token and term loops (task item 2) gave no time change by itself: the compiler had already shared the dequantized values. The gain came from where the activations are read from (LDS staging) and from the two-term loop not being unrolled at N=4 (fewer live registers, smaller code).
3. **GDN step** goes 624 → 1638 us (2.6x). The step re-reads and re-writes the recurrent state once per token, in sequence. Not changed.
4. **hc down** goes 762 → 1457 us at N=1 → N=4 (Q8_0, 8192 columns). At N≥2 the activations (8192 cols x 2N virtual tokens) do not fit the 20 KB LDS stage, so it reads x from global memory. At N=4 the hc-down phase got slower than the start-of-task kernel (462 → 688 us for attn, 574 → 769 us for ffn, per 40 phases). This is a regression from my gemv_wg2 loop for the global-x case. I tried going back to the old `gemv_wg` for the global-x path: N=4 median 20.21 ms vs 19.29 ms for the kept version, so net the new loop is better overall (the other phases gain more), and I did not find a fix for this one phase. Not resolved.
5. **Register spills.** All four instantiations are at the 256-VGPR cap. Private segment (scratch) bytes per lane, `-Rpass-analysis=kernel-resource-usage`: start of task (from the M3.4 report) n1 152 B, n2 332 B, n4 820 B; final n1 192 B, n2 876 B, n3 364 B, n4 272 B. N=2 got **more** scratch (876 B) while its time still dropped. Whether the N=2 scratch costs time is not established; I did not try to remove it.
6. **LDS.** Static LDS is about 31 KB per WG now (`s_x` 20480 B aliasing the old activation buffer). The cooperative launch fails with `hipErrorCooperativeLaunchTooLarge` for ≥ 35 KB, and a 64 KB try also failed. My bisection puts the limit at about 32 KB; it is not documented anywhere I read. This limits the staging buffer and is why hc down at N≥2 and ssm_out/attn o at N≥3 read x from global memory.
7. **Head** is not flat (696 → 1126 → 1030 us for N=1,3,4); the N=3 point is noisy or the head imbalance (task item 5) is N-dependent. Not investigated.

## 2. Per-pass times, before and after (task item 6)

Median of 12 run-medians (3 prompts x 4 runs each, each run 92 / 44 / 28 / 20 passes of the replay at N = 1 / 2 / 3 / 4), `scripts/bench/m3_4_window.sh`, same prompts as M3.4 (chat_1, code_1, math_1). Before = `bench/results/m3.4/window_times` (M3.4 kernel, N=3 ran the N=4 code). After = `bench/results/m3.5/final_same`. Ranges are min..max of the 12 run-medians.

| N | before (ms/pass) | after (ms/pass) | change | after, ms per token |
|---:|---|---|---:|---:|
| 1 | 9.472 (9.301..9.581) | 9.122 (8.954..9.257) | -3.7% | 9.12 |
| 2 | 13.285 (13.159..13.368) | 11.916 (11.794..11.986) | -10.3% | 5.96 |
| 3 | 18.396 (18.201..18.628) | 16.192 (16.000..16.334) | -12.0% | 5.40 |
| 4 | 21.054 (20.827..21.203) | 19.349 (19.226..19.593) | -8.1% | 4.84 |

A second set with the prompts chat_1, chat_2, chat_3 (`bench/results/m3.5/final`): 9.001 / 11.769 / 15.963 / 19.129 ms for N = 1..4. The prompt changes the numbers by about 0.12 ms at N=1 (different expert unions). The roofline for the bytes is 3.475 ms per pass (M3.4), so N=1 is at 2.6x and N=4 at 5.6x the bytes roofline.

The M3.4 N=3 number was 18.4 ms for the N=4 instantiation; a dedicated N=3 instantiation (task item 3) gives 16.2 ms, so a 3-token window costs 2.4 ms less than before, and now sits between N=2 and N=4 as expected (N=2→3: +4.3 ms, N=3→4: +3.2 ms).

## 3. What was changed (task items 2 to 4)

All in `src/kernels/hip/` unless stated. Output is bit-identical to sequential evaluation in everything below: the FNV hash of the logits over replay positions 0..83 is `f61d92e2c0a6f839` for N = 1, 2, 3 and 4 (chat_1), and all window argmaxes equal the sequential ids (0 mismatches). The two-term int32 accumulation and the scale math are unchanged, so the KL gate was not needed and was not run.

1. **`decode_window_n3`** (new instantiation) and `src/engine/engine.cpp`: `wfn[4]`, occupancy checked over all four, kernel picked as `wfn[n - 1]`.
2. **`gemv_v2.h` (new)**: `gemv_wg2`, a drop-in dense/MoE GEMV loop that unpacks each weight block once per policy (`V2<T>::unpack`) and loops over the two terms and the N tokens with the same float expressions as `T::dot`; for N ≥ 4 the two-term loop is not unrolled (`M35_T1_MINN`, default 4).
3. **LDS staging of the activations** (`gemv_common.h`: aligned loaders; `decode_window.hip`: `s_x` 20480 B aliased with the old `s_act`, `stage_x`, `x_fits`, `tiles_ep<P,NT,RPW,XL>`): the dense job copies its x and meta to LDS once per phase when `10 * cols` bytes fit (2N virtual tokens x cols int8 + 8 B per 32-block meta), so the weight-block loop reads x from LDS instead of global memory. Q8_0 and Q6_K have a global-x instantiation for the jobs that do not fit (hc down at N≥2, ssm_out and attention o at N≥3).
4. **Host guard** (`engine.cpp`, `setup_persistent`): a dense job of any other weight type with more than 2048 columns is refused with `unsupported: persistent kernel cannot stage the activations of ...` rather than silently using the Q6_K fallback instantiation. The guard did not trigger for this model (the engine starts and all tests pass).
5. **MoE gate/up pipelined** (`GuTF` + `moe_gu_run` with `gemv_pipe`): the raw weight loads of the next (tile, chunk) unit are issued before the current unit is computed, the quantized x of the phase is staged once for all experts. Enabled for N ≤ 2 (`MAAVO_PIPE_GU_MAXN`); at N=3 and 4 it costs registers and was slower. Gate/up and down already read each union expert once for all tokens (the tile is (expert, row tile), tokens are the inner loop), so the "read once" part of item 4 was already true in M3.4; the gain here is the overlap, which is why gate/up fell 1072 → 694 us at N=1 and 2069 → 1210 us at N=2 but only 3985 → 3155 us at N=4.
6. **`src/tools/run/main.cpp`**: `--hash-logits`. **`scripts/bench/m3_5_run.sh`, `m3_5_cmp.py`**: variant builds (`MAAVO_CODE_decode_window`), hash, timing, profile.

Task item 2 as asked (WMMA int8, v_dot4 with hoisted unpack): the unpack hoist is in; v_dot4 was already used; WMMA was **not tried**. Dense pipelining across tiles (`gemv_pipe` for dense jobs, `MAAVO_PIPE_DENSE_MAXN`) exists but is off (0), see section 4.

## 4. What did not work (all measured, bit-identical in each case unless noted)

| variant | result |
|---|---|
| hoisted unpack alone (`gemv_wg2` without LDS staging) | no time change; the compiler had already shared the dequant |
| dense software pipelining at N=4 (`MAAVO_PIPE_DENSE_MAXN=4`) | 25.4 ms per pass (vs 19.3), registers and code size blow up. Left off. |
| GU pipelining at N=3, 4 | slower than non-pipelined; limited to N ≤ 2 |
| larger GU rows per wave (RPW) | slower |
| not-unrolled two-term loop at N=2 (`M35_T1_MINN=2`) | N=2 12.37 ms vs 11.85: worse; the unroll is kept below N=4 |
| global-x Q8_0/Q6_K path through the old `gemv_wg` (`M35_OLD_XG`, removed) | N=4 20.21 ms vs 19.29 ms, N=2 and 3 unchanged within noise; the per-phase effect on hc down alone was not profiled |
| `__builtin_trap()` for the impossible XL=false case | cannot be removed without a host guard; replaced by the guard of item 4 above |
| staging buffer > 32 KB | `hipErrorCooperativeLaunchTooLarge` |

Two timing-only experiment switches (`M35_XSAME`, `M35_MEMONLY`, wrong results by design) were used to split memory time from compute time and have been removed from the source. I did not keep their numbers in a file and draw no conclusion from them.

## 5. Exactness and tests (task item 6)

- Logit hash for N = 1..4 on chat_1 after the final source state: `f61d92e2c0a6f839` for all four (the value every variant built in this task reproduced; the hash is computed by `--hash-logits`, added in this task, so I have no M3.4-kernel run of it).
- `ctest --test-dir build_gpu` on the final source: 10/10 passed (unit_tests, tokenizer_parity, chat_template_parity, schema_validation, gpu_gemv, gpu_moe, gpu_ops, gpu_forward, gpu_persistent, gpu_window). `gpu_window` covers `window_matches_sequential`, `window_rollback` (4 → 1 then 3, 4 → 0 then 2 + 3, invalid rollbacks throw) and `window_long_context_topk` (positions around 2048 with the top-k indexer, rollback across 2048), all against sequential single-token passes bit for bit. It uses the embedded kernel, so it ran on a rebuilt library.
- The 10-chunk KL gate was not run: the numerics are unchanged.

## 6. Next leaks, in order of size (not done)

1. **MoE gate/up and down at N=3, 4** (3155 + 2622 us at N=4, 40 layers x 2 phases): fewer phases per MoE layer (fuse quantize-hidden into the end of gate/up), a lane-per-row/WMMA form for the expert tiles with the union tokens as the WMMA N dimension (weights dequantized once per tile into LDS or registers). This is the one that can change the N-scaling most, and was the redesign I did not attempt.
2. **GDN step** (1638 us at N=4): the recurrent state is read and written once per token; keeping the state tile in registers across the N tokens (the same sequential order and the same float ops, so still bit-identical) should remove (N-1) state round trips per layer.
3. **hc down at N≥2** (global-x Q8_0, +695 us from N=1 to N=4) and hc up (+708): split the 8192-column job into two staged halves so x fits the stage, or stage the one-term data only.
4. **Register spills** (scratch 876 B at N=2): split the monolith or `__noinline__` the rarely used phases; whether it costs time at N=2 is unknown.
5. **qkvz + conv epilogue** (+1133 us N=1 → 4) and **head** (the 73..130 us imbalance of M3.4 and the N=3 head time of 1126 us): not looked at. The 144 us GDN regression from M3.4 (task item 5) is not investigated either.

## 7. Plan proposals (MASTER_PLAN.md not edited)

- Record the per-pass numbers of section 2 as the M3.5 result for D4: N=1 9.12, N=2 11.92, N=3 16.19, N=4 19.35 ms (per token 9.12 / 5.96 / 5.40 / 4.84 ms). For speculative decoding with acceptance of a drafted token with probability p, the pass cost of 2 tokens is 1.31x the single-token pass.
- Cooperative launch limit of about 32 KB static LDS per WG is a design constraint for the window kernel (items 1 and 3 of section 6 should be designed around it).
- A dedicated N=3 instantiation is available; engine selection is by `n`.

## 8. Files

Source: `src/kernels/hip/decode_window.hip`, `gemv_v2.h` (new), `gemv_common.h`, `src/engine/engine.cpp`, `src/tools/run/main.cpp`. Scripts: `scripts/bench/m3_5_run.sh`, `m3_5_cmp.py`. Results: `bench/results/m3.5/{base,final,final_same,final_prof}`. Build: `cmake --build build_gpu -j4`. Nothing committed; `docs/archive/MASTER_PLAN.md` untouched; `src/cpu/ref` and `src/tools/ref` untouched; no `src/platform` change.
