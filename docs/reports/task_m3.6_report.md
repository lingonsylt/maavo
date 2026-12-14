# Task M3.6 report: MoE token masks, register-resident GDN, attention cell list

Status: partly done. Three changes are in and measured; each is bit-identical to the M3.5 kernel and to sequential N=1 passes. Several other ideas were measured and rejected (section 4). The MoE redesign the task asked for first (WMMA, fused phases, read-once tiles at the memory roofline) was **not** done. Only its cheap part, "compute only the tokens routed to an expert", was done. The per-pass time is lower for every N and no longer far from flat, but N=4 is still 2.0x N=1.

Conditions of all timings: Strata stopped, GPU otherwise idle, UD-IQ2_XXS, all experts in VRAM, 60 workgroups, cooperative launch, `--exec window --coop --bench-window N`, 96 generated tokens replayed in windows of N, prompts chat_1 / code_1 / math_1, as in M3.5. **The M5.1 CPU job (`maavo-ref`) was running the whole time**: loadavg 6.5 to 7.4 (`bench/results/m3.6/final_env.txt`, per-run range in `final_ab.txt`).

## 1. Result: per-pass times (median of 12 run-medians)

12 run-medians per cell = 3 prompts x 4 runs. Each run is a separate process. Both kernels were run interleaved, run by run, in the same session (`scripts/bench/m3_6_ab.py`, `bench/results/m3.6/final_ab.txt`, raw run medians in `final_runs.json`). "M3.5" is the M3.5 kernel source, rebuilt from a snapshot (resource usage identical to the M3.5 report: 192 / 876 / 364 / 272 B scratch) and loaded through `MAAVO_CODE_decode_window`. "M3.6" is the kernel embedded in the library as it is now. Ranges are min..max of the 12 run-medians.

| N | M3.5 kernel (ms/pass) | M3.6 kernel (ms/pass) | change | M3.6 ms per token | M3.6 tok/s if all accepted | break-even accepted tokens per pass vs N=1 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 9.123 (8.970..9.275) | 8.586 (8.563..8.617) | -5.9% | 8.59 | 116.5 | |
| 2 | 11.909 (11.786..11.966) | 11.224 (11.184..11.247) | -5.8% | 5.61 | 178.2 | 1.31 |
| 3 | 16.158 (15.979..16.401) | 14.651 (14.521..14.744) | -9.3% | 4.88 | 204.8 | 1.71 |
| 4 | 19.355 (19.182..19.552) | 17.191 (17.095..17.284) | -11.2% | 4.30 | 232.7 | 2.00 |

The M3.5 column reproduces the M3.5 report (9.122 / 11.916 / 16.192 / 19.349), so the two sessions are comparable. The bytes roofline is 3.475 ms per pass (M3.4): N=1 is at 2.5x and N=4 at 4.9x. Break-even = (pass time at N) / (pass time at N=1).

## 2. Per-phase profiles (`--prof`, chat_1, us per pass)

Groups as in M3.5 (sum of the phases of the group; time between barriers seen by WG 0). Files: `bench/results/m3.6/prof_m35_N{1..4}.txt`, `prof_m36_N{1..4}.txt`. `--prof` runs are a little slower than the timed runs (totals are the sum of phases), and the phase "ple" and "head" groups here contain the phases listed in the file, not the same split as the M3.5 table.

| group | M3.5 N=1 | M3.6 N=1 | M3.5 N=2 | M3.6 N=2 | M3.5 N=3 | M3.6 N=3 | M3.5 N=4 | M3.6 N=4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ple | 119 | 117 | 162 | 163 | 209 | 218 | 256 | 260 |
| hc (prep, down, up) | 2158 | 2196 | 2718 | 2755 | 3355 | 3104 | 3730 | 3656 |
| gdn qkvz+conv | 1161 | 1169 | 1491 | 1508 | 1962 | 1898 | 2275 | 2285 |
| gdn step | 633 | 620 | 990 | 569 | 1319 | 767 | 1651 | 962 |
| gdn ssm_out | 621 | 618 | 765 | 768 | 1013 | 1071 | 1168 | 1169 |
| qsa q/k/v/idx gemv | 455 | 451 | 555 | 558 | 653 | 701 | 802 | 841 |
| qsa prep + attention + o | 732 | 349 | 699 | 427 | 784 | 573 | 1053 | 666 |
| moe router + top-8/shared + quantize | 966 | 938 | 1167 | 1238 | 1298 | 1422 | 1525 | 1584 |
| moe gate/up + swiglu | 695 | 687 | 1206 | 1223 | 2342 | 2053 | 3123 | 2571 |
| moe down + combine | 864 | 845 | 1445 | 1434 | 2076 | 2023 | 2597 | 2201 |
| head (output gemv, hc) | 731 | 733 | 773 | 773 | 1184 | 925 | 1126 | 1124 |
| total | 8995 | 8611 | 11787 | 11256 | 16007 | 14550 | 19050 | 17095 |

Phases of groups that did not change differ by up to +-100 us between the two kernels (hc, router, qsa gemv, N=3 head). I attribute this to the code layout / register allocation of the monolithic kernel (section 3.4), not to code that I touched. I did not isolate it.

Mean expert-union size per MoE layer, measured in this task (counter in the kernel, chat_1 replay): **8.00 / 12.91 / 16.91 / 20.29 for N = 1..4**. At N=4 the 32 (token, expert) slots go to 20.3 distinct experts, i.e. 1.58 tokens per expert on average.

## 3. What was changed (all in `src/kernels/hip/decode_window.hip`, `gemv_v2.h` unless stated)

Each change was measured on its own against the previous state with the A/B harness (4..6 run-medians per cell, files `bench/results/m3.6/ab*.txt`). Only the totals are comparable inside one table.

### 3.1 Token masks in the MoE expert union (kept for N >= 3)

Gate/up and down tiles are (expert, rows) over the union of the window's experts, but computed all N tokens for every expert. Now `build_union` also builds a per-expert token bitmask (`s_umask`) and `gemv_wg2` / `gemv_pipe` skip the tokens that are not routed to the expert (wave-uniform branch); the quantization of the hidden vectors (GQ) skips them too. A skipped (expert, token) pair is never read later (the combine step reads only routed pairs), and the other accumulators are independent, so the result is bit-identical.

A/B (6 run-medians per cell, `ab1_mask.txt`), M3.5 kernel vs mask in all instantiations:

| N | M3.5 | mask | change |
|---:|---:|---:|---:|
| 1 | 9.119 | 9.151 | +0.03 |
| 2 | 11.917 | 12.152 | **+0.24** |
| 3 | 16.136 | 15.898 | -0.24 |
| 4 | 19.358 | 18.153 | **-1.21** |

The mask hurts N=2 (also re-tested later with all other changes in: 11.255 vs 11.545 ms, `ab9_mask_n2.txt`), so it is compiled in only for NT >= `M36_MASK_MINN` = 3. At N=4 the gate/up phase fell 3123 -> 2571 us and down 2597 -> 2201 us (table in section 2).

What this showed about the MoE phases (section 4, memory-only experiment): they are latency-bound per tile, not ALU-bound. The dot work removed (about 60% at N=4) bought only 20% of the MoE time.

### 3.2 Register-resident GDN step (kept for N >= 2)

`gdn_head_win<NT>`: thread c < 128 loads its 128-float state row (slot of position p-1) into registers once, advances it through all N tokens with exactly the float operations of `gdn_head` (same fma sequence, same order), and stores the row after every token to that token's snapshot slot (rollback is unchanged: every position keeps its snapshot). The q/k normalisations and the output norms of all tokens are batched into one block sum each (`block_sum_multi`, per value the same tree as `block_sum`). The first version let the scheduler hoist all LDS reads of ks/qs and spilled the state row to scratch (712..1048 B/lane); `__builtin_amdgcn_sched_barrier(0)` every `M36_GDN_CH` = 4 float4 iterations fixed that.

GDN step group (section 2): N=4 1651 -> 962 us, N=3 1319 -> 767, N=2 990 -> 569; at N=1 it was 633 -> 620 with the new code only in profile (N=1 keeps the old function, see below). In-kernel stamps of the last GDN layer, WG 0, N=4 (`--prof`, us after entry): state loads + u loads + first block sums 4.4, ks/qs to LDS 6.1, token loop 20.9, output block sum 21.4, epilogue 27.4. N=1: 4.5 / 4.9 / 10.9 / 11.1 / 12.0. So at N=4 about 3.7 us per token for the recurrence (a 256-step dependent fma chain is about 0.6 us), and 6 us of epilogue are left.

Whole-pass effect, on top of the mask (4 run-medians, `ab3_gdn.txt`): N=1 +0.23 (worse), N=2 -0.25, N=3 -1.19, N=4 -0.41 ms. At N=1 the new code made other phases slower (MoE gate/up +190 us in the profile), so the N=1 instantiation keeps the old per-token `gdn_head` (`M36_GDN_MINN` = 2).

### 3.3 QSA attention cell list (kept, all N)

`qsa_attn_head`: the list of cells of the head (selected blocks x 4 + tail) is written once to LDS (`cl`, up to 2051 ints, bytes 9344..17548 of the 20 KB stage) and the score loop and the value loop read cell indices from LDS, with `#pragma unroll 4` / `8`. Before, each loop iteration had a dependent global load (`sel[c>>2]`, then K or V), which made the loop one memory latency per iteration. Arithmetic and order unchanged. The attention phase at N=4 fell 614 -> 204 us per pass (10 layers; work per job 43 -> 14 us), measured with the per-workgroup profile. This one matters more at long context, where a head has up to 2051 cells instead of about 130; it was not measured there (no long-context timing run in this task, only the position-2048 test, which passes).

### 3.4 Selection per instantiation and the monolith effect

Every change moves the register allocation of the whole 256-VGPR monolith. Each instantiation has its own spills (final: 200 / 848 / 688 / 296 B scratch per lane for N = 1..4, `final_resource_usage.txt`; M3.5: 192 / 876 / 364 / 272), and phases I did not touch moved by +-100 us (up to +190 us for MoE gate/up) from one build to the next. Therefore the changes were switched on per N by the whole-pass A/B (`ab4_sel.txt`, 4 run-medians): M3.5 9.031 / 11.875 / 16.139 / 19.254, selected 8.877 / 11.516 / 14.820 / 17.587 ms. Adding the attention cell list gave 8.562 / 11.168 / 14.587 / 17.255 (`ab6_f32.txt`, a different run of the same harness).

### 3.5 Diagnostics added (cheap, kept)

- `Ctl::usum/ucnt`, `EngineStats::moe_union_sum/cnt`, line "mean expert union per MoE layer" in `--bench-window` (union size per N).
- `--prof` with `--bench-window` now also prints the per-workgroup timeline table (own work mean / slowest, lag, barrier) of the replay passes, `MAAVO_WGDUMP=<phase kind>` prints the per-workgroup work times of one phase, and `EngineStats::stamp_us_last_eval` / `M36_STAMP_A2` give in-kernel stamps of WG 0 (GDN step by default).
- `scripts/bench/m3_6_ab.py` (alternating A/B timing harness), `scripts/bench/m3_6_build.sh` (variant code objects, optional `SRCROOT` snapshot).
- Experiment switches (all off): `M36_MEMONLY`, `M36_GDN_NOSTORE`, `M36_PIPE_Q8_MAXN`, `M36_HEAD_CHUNK`, `M36_PREFETCH`, `M36_STAMP_A2`.

## 4. What did not work / experiments (all whole-pass A/B unless noted; times in ms per pass)

| experiment | result |
|---|---|
| MoE gate/up pipelined at N=4 (`MAAVO_PIPE_GU_MAXN=4`, with masks) | gate/up 2556 -> 2470 us (-86 us) but whole pass N=4 +0.35, N=3 -0.09 (`ab2_screen.txt`, 4 runs) |
| 2 rows per wave for gate/up (`WRPW_GU=2`), 2 rows per wave for down (`WRPW_DN=2`) | N=4 -0.06 / +0.51; N=3 +0.07 / +0.51; N=2 -0.02 / +0.29 |
| **memory-only MoE phases** (`M36_MEMONLY`, wrong results by design, N=4, union 21.4..22.3 because routing changes): gate/up loads only | gate/up 2554 -> 1612 us; down loads only: 2130 -> 1450 us; both: 1540 / 1440 us. So even with no dequantization and no dot work, the tile structure moves the expert bytes at only about 200 to 300 GB/s. The remaining compute adds about 1.5 ms at N=4. |
| pipelined tile loop for the dense Q8_0 jobs (hc down, shared experts), chunks of 2 / 4 / 8 iterations | worse at every N: N=4 17.76 / 18.04 / 19.10 vs 17.63 (`ab5_q8pipe.txt`) |
| `noinline` GDN function | N=4 20.5 ms (profile run), call overhead; dropped |
| GDN experiment without the intermediate snapshot stores | slower overall (compiler layout effect), no conclusion about the cost of the stores |
| F32 / BF16 row loops with unroll 4 / 8 / 16 (router, PLE, indexer) | no change within noise (`ab6_f32.txt`: N=1 8.56..8.58 vs 8.50..8.51 at unroll 16, others within +-0.1) |
| dynamic tile scheduling for the head (chunks of 4 / 8 / 16 tiles from a global counter) | The head phase improves at N=4 (982 -> 961 us, imbalance "lag" 75 -> 17 us), none at N=1, but the whole pass is +0.15 ... +0.85 ms (`ab7_head.txt`) from code layout. Not kept (`M36_HEAD_CHUNK` = 0). |
| idle workgroups prefetch the weights of the next phase into L2 (hc down in the prep phase, hc up in the down phase: bits 1 and 2) | N=4 -0.19, N=3 -0.05, N=2 +0.05, N=1 +0.06; adding ssm_out, attention o and shared expert (bits 4, 8, 16) is worse (+0.5 at every N) (`ab8_prefetch.txt`). Not kept (`M36_PREFETCH` = 0). |
| mask at N=2 | +0.24 (twice, section 3.1) |

A sweep of `MAAVO_PIPE_GU_MAXN` 1 / 3 and `M35_T1_MINN=2` for N=2 and N=3 was **not run**: my build loop dropped the `-D` flags (all binaries were identical to the default), and I did not repeat it.

Per-workgroup observations (N=4, `MAAVO_WGDUMP`):
- hc up+mix+quant: every workgroup needs about 17 us (4 workgroups 19.6), i.e. one latency-chained tile. In-kernel stamps of the (head) hc up phase: lo-vector quantization 0.5 us (N=1) / 3.7 (N=4), GEMV + sync 11.2 / 14.1, mix + quantization 0.9 / 1.3. The GEMV of 35 KB per workgroup dominates; prefetching the matrix did not help (above), so I have not established whether it is cold-DRAM, TLB or issue latency.
- hc down: only 34 of 60 workgroups have a tile (272 rows / 8 per tile), each tile 16.4 us at N=4 (about 9.5 us at N=1).
- head GEMV: workgroups 0..29 finish at about 838 us and 30..59 at about 976 us (N=4). A static tile count difference is only one tile of 3.7 us, so this looks like a speed difference between the two workgroups on a WGP (2 per WGP). Dynamic scheduling removes the skew (above) but costs in other phases.
- QSA attention at N=4 had 64 jobs for 60 workgroups (4 workgroups ran two jobs); it is 204 us now but the extra round is still there.
- ple inject: 4 workgroups (one per stream) loop over the tokens (the PLE conv history makes token n depend on token n-1), 30 us at N=4 vs 14 at N=1.

## 5. Not done (task items), with reasons

1. **MoE redesign.** Only the token mask was done. Fused quantize-hidden / combine phases, read-once tiles with the WMMA int8 form (2 terms x up to 4 tokens = 8 columns) were not implemented. Reasoning, not measurement, on WMMA: (a) the per-lane float accumulation order of the current kernel (blocks round-robin over lanes, then an xor tree over lanes) cannot be reproduced by WMMA C-tiles, so a WMMA version would not be bit-identical to M3.5 and would need the 10-chunk KL gate (it would still be window-vs-sequential exact if the same code runs at every N); (b) of about 14 instructions per (row, token, sub-block), 8 are the sdot4s that WMMA would replace, the scale math stays, so I estimated at most about 2x on the dot part and half-empty B tiles (8 of 16 columns, 1.6 average routed vtokens per expert at N=4). The memory-only experiment says the first problem is the load structure (200..300 GB/s with no compute), not the dot work, so I did not start WMMA.
2. **hc down / up at N >= 2** (+695 / +708 us from N=1 to N=4): no change kept. Chunked staging of the 8192-column activations (4 chunks of 2048 columns at N=4, which keeps every lane's block order) was designed but **not implemented**: I estimated a copy latency per chunk about equal to the saving. The only hc experiments were Q8_0 pipelining and prefetch (both rejected).
3. **Head imbalance:** measured and attacked with dynamic scheduling, not kept (section 4). N=3 head time: 1184 -> 925 us in the profile, without a change in the head code, so that point is layout noise.
4. **Register spills at N=2** (848 B scratch): not removed. The mask at N=2 brings scratch to 292 B but is slower; whether the spills cost time at N=2 is still not established. **qkvz + conv epilogue N-scaling:** not looked at (2275 us at N=4 vs 1161 at N=1).

## 6. Exactness and tests

- Logit hash (FNV-1a of the logits of replay positions 0..83), final kernel, N = 1, 2, 3, 4: chat_1 `f61d92e2c0a6f839`, code_1 `ccdc8f9e4a2efeb5` for all four N. The M3.5 kernel gives the same hashes for chat_1 (M3.5 report), code_1 and math_1 (`a873629f6b1f9175`, N=1 and N=4 checked for both kernels; the final kernel also N=1 and N=4 for math_1). All window argmaxes equal the sequential ids (0 mismatches in every run).
- `ctest --test-dir build_gpu`: 10 / 10 passed on the final source (`bench/results/m3.6/ctest_final.txt`), including `gpu_window` (window vs sequential bit for bit, rollback 4 -> 1 then 3, 4 -> 0 then 2 + 3, position 2048 top-k) and `gpu_forward`. A first intermediate state (masks + GDN, before the attention change) also passed 10 / 10.
- The 10-chunk KL gate was not run: the numerics are bit-identical to M3.5, whose KL is 0.002271 / top-1 98.8617% (M3.4 report).
- Not tested: long-context timing (the attention change is tested for exactness at 2048 only), N > 1 beyond position 2056.

## 7. Next leaks (ordered by my estimate of size, none verified except where stated)

1. **MoE gate/up + down at N=3, 4** (2571 + 2201 us at N=4 = 28% of the pass): the memory-only experiment shows the tile structure itself is the limit (about 1.5 ms floor at N=4 without compute). Needs a structure with many more bytes in flight per wave (several tiles or experts issued before the first is consumed) without blowing the register file, probably as a separately compiled phase (the `noinline` attempt for GDN failed on call overhead, so this needs a different split). Memory-bound ideal for the expert bytes at N=4 is about 1.2 ms for gate/up + down together (20.3 experts, about 0.9 MB each, 616 GB/s; the 0.9 MB average is my estimate, not read from the file).
2. **hc (3.7 ms at N=4, 21%)**: three latency-chained phases per half layer, 80 half layers. Look at the GEMV inside hc up (the stamps say it is 11 of 17 us) and at hc down's 34-workgroup limit (needs a bit-exact way to use more workgroups: the lane order of a row must stay).
3. **GDN step** (962 us at N=4): about 6 us per layer of epilogue (z loads, quantization) and 3.7 us per token of recurrence remain; coalesced state loads / stores through LDS (the state rows are 512 B apart per lane, 32 cache lines per instruction) are untested. A larger change (store only a base state plus per-token rank-1 records and replay the accepted tokens in the next pass; bit-identical in principle because each element update is `fma(k, delta, S * decay)`) would remove N-1 of the N state writes but changes `rollback` semantics; not tried.
4. **qkvz + conv** (+1.1 ms N=1 -> 4) and **ssm_out** (+0.55 ms): dense GEMVs at the ALU / bandwidth balance point at N=4 (my estimate: about 6.7 B per cycle needed per CU against about 4.9 available, from the 616 GB/s and 60 CUs; not measured).
5. Register allocation of the monolith: the +-100 us noise between builds hides every change under about 0.2 ms. Splitting the kernel into code objects per phase group, or reducing the live state across the phase loop, is a prerequisite for further tuning at that level.

## 8. Plan proposals (MASTER_PLAN.md not edited)

- Record M3.6 for D4: per pass N=1 8.586, N=2 11.224, N=3 14.651, N=4 17.191 ms (116.5 / 178.2 / 204.8 / 232.7 tok/s if all accepted); break-even accepted tokens per pass 1.31 / 1.71 / 2.00 for N = 2 / 3 / 4. A 2-token window now costs 1.31x a single-token pass.
- Expert-union sizes for the speculation model (chat_1 replay): 8.0 / 12.9 / 16.9 / 20.3 experts per layer for N = 1..4.
- Whole-pass A/B per instantiation is mandatory for kernel changes (section 3.4); changes under about 0.2 ms are not measurable in this kernel.
- The cooperative launch limit of about 32 KB static LDS per workgroup still holds (current static LDS 31,464 B).

## 9. Files

Source: `src/kernels/hip/decode_window.hip`, `gemv_v2.h`, `persistent_params.h` (Ctl: `usum`, `ucnt`, `head_next` inside the existing padding, size unchanged), `src/engine/engine.{h,cpp}` (stats only), `src/tools/run/main.cpp` (diagnostics). Scripts: `scripts/bench/m3_6_ab.py`, `m3_6_build.sh`. Results: `bench/results/m3.6/` (`final_ab.txt`, `final_runs.json`, `final_env.txt`, `final_resource_usage.txt`, `prof_m35_N*.txt`, `prof_m36_N*.txt`, `ab1..ab9*.txt`, `ctest_final.txt`, `m35_kernel.co` = the M3.5 kernel as a code object, `stage1_src/` = source after masks + GDN). Build: `cmake --build build_gpu -j4`. Nothing committed; `docs/archive/MASTER_PLAN.md`, `src/cpu/ref`, `src/tools/ref`, `src/platform` untouched. Background runs used `systemd-run --user --unit=maavo-m36-*`.
