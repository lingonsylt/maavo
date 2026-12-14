# Task M7.6 report: register pressure in the window decode kernels (spec verify path)

Status: **(a) done and kept. (b) analysed, no change adopted** (nothing measured faster; the experiment switch is left in, default off).
Every number below is measured, logs in `bench/results/m7.6/`. Tree: M7.5 + this task, build `build_m76`; reference `build_m75`. Not committed.

## Summary

| item | result |
|---|---|
| (a) N>=2 kernels without split-K for short windows | **done**: `decode_window_ns2/ns3/ns4`, spills 232 / 218 / 75 (the M7.2 values) against 249 / 236 / 159 |
| extra, not asked: N=1 variant `decode_window_ns1` | **done**: spills 52, scratch 200 B (n1: 55, 696 B). Plain decode at short context +0.7 to +1.8 % (fixed-k run), pass 11.33 -> 11.19 ms (means of the runs in section 2) |
| exactness | logits bit-identical: window logit hash equal for N=1..4 on every build and variant; `m72_exact.sh` 4096 and 128: KL 0, max logit diff 0, tokens identical; fixed-k spec: tokens/round identical to build_m75 in all 9 cells; ctest quick 7/7, full 18/18 |
| window pass time, short prompt (chat_1) | N=1 -1.3 %, N=2 -2.8 %, N=3 -1.9 %, N=4 -2.2 % against build_m75 (means of the medians in section 2, same sessions) |
| fixed-k spec, 3 prompts | +1.3 to +3.8 % in all 9 cells (mean of the 9: 139.92 -> 143.01, +2.2 %), plain +0.7 to +1.8 % (section 3) |
| spec-adaptive (quick.sh, 3 prompts) | **not distinguishable from noise** (section 3): the controller is timing-driven, tok/round differs between runs |
| (b) cut the 218-249 spills of n2/n3 | spills can be cut by 2-3x (n3: 236 -> 79, n4: 159 -> 4), **but no variant was faster**: spill count does not predict time here (section 4) |
| the full benchmark | to be run: command at the end |

## 1. What was built (a)

- `decode_window.hip`: `window_kernel<NT, SPLITK>`. `SPLITK=false` compiles the W_Q5 phase as the M7.2 per-head loop (`qsa_attn_head`, the same calls and LDS layout the split kernel uses for tokens below the threshold), with no `qsa_attn_split`, no barrier and no merge. New entry points `decode_window_ns1..ns4`; the old `n1..n4` are unchanged.
- `window_params.h`: `M73_THR` moved here (the host needs it) and `qsa_ncell_max_pos(pos, idx_top_blocks)`, the host copy of the kernel's `qsa_ncell_max`.
- `engine.cpp` (`eval_window`): the `ns` kernel is used when `qsa_ncell_max_pos(start_pos + i) < M73_THR` for every token of the window. This depends only on the positions, so it is deterministic. The occupancy check now covers all 8 kernels. `MAAVO_NO_NS_KERNELS=1` forces the old kernels (A/B and parity switch).
- Why it is bit-exact: in the split kernel a window with no token at or above `M73_THR` runs exactly the `qsa_attn_head` calls of the M7.2 path and skips the barrier (`any == false`). Only the job-to-workgroup mapping differs, and `qsa_attn_head` does not depend on the workgroup.
- Windows with a long token (>= 256 cells) still run the split-K kernels. Kernel code size grows: the `.co` now holds 4 more kernels (340 to 410 KB each for `ns2..ns4`, 250 to 260 KB for n1).

Static spills (`scripts/bench/m76_spills.sh`, code-object metadata):

| kernel | before (M7.5) | after (kernel unchanged) | ns variant | scratch B/lane (n -> ns) |
|---|---|---|---|---|
| n1 / ns1 | 55 | 55 | 52 | 696 -> 200 |
| n2 / ns2 | 249 | 249 | 232 | 940 -> 820 |
| n3 / ns3 | 236 | 236 | 218 | 824 -> 708 |
| n4 / ns4 | 159 | 159 | 75 | 460 -> 296 |

All figures re-measured at the end (`bench/results/m7.6/final_spills.txt`); n1..n4 equal the task statement. LDS 31 472 B and 5 waves/SIMD for all 8.

## 2. Window pass A/B (the low-noise measure)

`scripts/bench/m76_win.sh`: `maavo-run --exec window --bench-window N`, chat_1, 96 tokens, UD-IQ4_XS with expert cache. ms per pass, median over about 44 passes; builds interleaved in one session. All hashes equal `5b976da7017bb9f0`, 0 mismatches. Logs `win_a.txt`, `win_b.txt`, `win_c.txt`.

| N | build_m75 | build_m76 | build_m76 with MAAVO_NO_NS_KERNELS=1 |
|---|---|---|---|
| 1 | 11.304 / 11.344 / 11.351 | 11.197 / 11.186 | 11.392 / 11.387 |
| 2 | 15.578 / 15.505 / 15.569 | 15.066 / 15.167 / 15.096 | 15.608 / 15.603 |
| 3 | 19.704 | 19.280 / 19.364 / 19.366 | not run |
| 4 | 23.744 / 23.848 / 23.942 | 23.278 / 23.359 / 23.339 | 23.729 / 23.862 |

The third column confirms the gain comes from the new kernels and not from build differences: forcing the old kernels gives m75's numbers.
(Run-to-run noise on one cell is about 0.1 to 0.2 ms; one N=3 run of build_m76 had a single 2.9 s pass, which shows in its mean but not in the medians.)

## 3. Speculative decoding

**Fixed-k (exact token stream, independent of timing)** `scripts/bench/m76_spec.sh`, 3 prompts, 2 runs, `--spec 1,2,3` (windows N = 2, 3, 4). tok/s medians, build_m75 -> build_m76 (log `spec_204336/`, summary `spec_a.txt`). tokens/round are identical in every cell, so acceptance is equal.

| prompt | plain | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| chat_1 | 100.89 -> 102.10 | 133.31 -> 137.54 | 139.25 -> 141.70 | 137.83 -> 140.91 |
| code_1 | 100.27 -> 102.06 | 128.42 -> 133.23 | 126.63 -> 129.19 | 123.74 -> 126.86 |
| math_1 | 101.49 -> 102.19 | 142.08 -> 145.05 | 160.39 -> 162.48 | 167.61 -> 170.13 |

Single session, one repetition per cell (the two runs inside a cell differ by under 0.2 tok/s, except chat_1 k=3 on build_m76: min 129.75, max 140.91).
Mean over the 9 spec cells: build_m75 139.92, build_m76 143.01 (+2.2 %). Gains per cell: chat_1 +3.2 / +1.8 / +2.2 %, code_1 +3.8 / +2.0 / +2.5 %, math_1 +2.1 / +1.3 / +1.5 %; plain +1.2 / +1.8 / +0.7 %.

**Adaptive, `quick.sh`** (`m76_ab.sh`, two rounds, interleaved; logs `ab_a.txt`, `ab_b.txt`). Mean of the 3 prompts' spec tok/s:

| round | build_m75 | build_m76 |
|---|---|---|
| a1 | 141.76 | 143.43 |
| a2 | 137.37 | 143.45 |
| b1 | 142.33 | 140.62 |
| b2 | 141.11 | 140.36 |

Plain (3-prompt mean, same four rounds): 100.97 / 97.32 / 99.63 / 100.99 (m75; round a2 has two slow prompts: code_1 97.90, math_1 93.75) against 100.50 / 100.58 / 100.35 / 101.55 (m76).
**This does not show a gain.** The adaptive controller picks the draft length from measured times, so tok/round differs between runs of the same build (chat_1: 2.00 to 2.46), and tok/s moves by +-2 %. I do not claim the adaptive number moved. The 32K spec figure in the same tables (rounds a1 m75/m76, a2, b1, b2: 113.03 / 116.32, 112.26 / 111.71, 113.11 / 116.16, 116.29 / 118.11) is noisy and is not touched by this change (windows at 32K run the split-K kernels).
The 12-prompt headless number is the run; I did not measure it. The target (>= 136.08 / 132.45 on 12 prompts) is therefore **not verified**. The evidence is the fixed-k table above.

## 4. (b) attribution of the spills and experiments

Tools: `scripts/bench/m76_spills.sh` (spill table), `scripts/bench/m76_co.sh` (compile a variant code object; run it with `MAAVO_CODE_decode_window=<path>`), `scripts/bench/m76_spillmap.py` (maps `scratch_store/scratch_load` to source lines from an `-S -gline-tables-only` ISA dump).

Findings on `decode_window_ns2` (the same pattern in the other kernels):
- The kernel is one inlined function of 340 to 460 KB of machine code (n3: 457 KB) with several thousand basic blocks; branches are long (`s_getpc` sequences). Code size, not only registers, is a candidate for the 5 to 10 % that M7.3 attributed to spills (not tested).
- 158 scratch stores and 233 scratch loads. **109 of the 158 stores sit at the `il` layer-loop header (decode_window.hip:47)**: `threadIdx.x`-derived vectors (`t*4`, `t|0x400`, `t&15`, `t>>7`, ...) and `blockIdx`-derived values that LICM hoisted out of the loop. They are stored once and reloaded in the phases: gemv_v2.h (68 loads), `moe_dn_run` (39 loads at window_common.h:2362 and 10 at 2373), `build_union` (about 15), iq table init. The stores are executed once per kernel; the cost is the reloads in the MoE phases.
- 222 SGPRs are also spilled into VGPR lanes (counted in the VGPR file, not as scratch).
- Cutting them: `-DM76_TID=<mask>` (`src/kernels/hip/tid.h`, default 0 = no change) makes uses of `threadIdx.x` opaque (empty volatile asm) so they cannot be hoisted. Mask bits: 1 phases, 2 GEMV tiles, 4 MoE, 8 per-phase re-derivation of `t / w / lane`.

Spill counts (static) against time (window pass median ms, chat_1, one run each, same session as the base; logs `*.spills`, `win_b.txt`, `win_c.txt`):

| variant | n2/ns2 | n3/ns3 | n4/ns4 | N=2 | N=3 | N=4 |
|---|---|---|---|---|---|---|
| base (build_m76) | 249/232 | 236/218 | 159/75 | 15.10 | 19.36 | 23.53 |
| mask 1 | 134/106 | 164/66 | 129/44 | 15.65 | 20.65 | 23.10 |
| mask 9 | 128/60 | 168/124 | 127/29 | 15.29 | 21.03 | 23.22 |
| mask 2 | 97/48 | 144/88 | 61/42 | 15.22 | 20.59 | 23.28 |
| mask 4 | 240/140 | 103/94 | 156/72 | 15.61 | 20.56 | 23.37 |
| mask 3 | 132/103 | 61/59 | 28/5 | 15.19 | 20.53 | 23.25 |
| all uses (earlier form, tid1) | 117/88 | 85/41 | 19/0 | 15.15 | 20.46 | 23.26 |
| all uses + per-phase t (tid2) | 102/74 | 79/29 | 4/0 | 15.18 | 20.54 | 26.30 |

(Pairs are n/ns spill counts. Each variant was run once at N = 2..4 against a base run in the same batch; the base's own run-to-run spread is about 0.1 to 0.2 ms, so only the N=3 (+6 %) and tid2 N=4 (+12 %) differences are above noise.)

Result:
- **No variant is faster at all N.** Every variant is slower at N=3 by +5.7 to +8.6 % and neutral or worse at N=2. N=4 gains 1.2 to 1.8 % for masks 1, 9 and 3 and loses 12 % for tid2.
- Fewer spills did not mean less time: n3/ns3 at 29 to 124 spills is 6 % slower than at 218. Per-phase profile (N=3, prof, `prof3_base.txt` vs `prof3_tid1.txt`): GDN ssm_out -45 us, qkvz -26, attention -15 per token, but MoE gate/up +52, down +78, hc up +30, head +12. The prof run carries its own overhead (the base sums to 15.03 ms per token), so read only the differences.
- Code size did not shrink with fewer spills (ns2: 341 312 B base, 343 916 mask 1, 347 340 tid1; ns3: 406 896 / 410 272 / 412 828).
- Interpretation (not proven): the MoE tile loops are scheduled around the register budget; spills of loop invariants in them are a minor cost, while laundering the index changes the scheduling of the dot4 tile loops. The M3.8/M3.9 reports reached the same kind of conclusion for the ring depth.
- Tried and not done: moving per-token state to LDS (the kernel uses 31 472 of 32 768 B, the spill candidates are not per-token state but index values), narrowing types, noinline phase functions (M7.3: n2..n4 go to 1500 to 2000 spills).

**Adopted for (b): nothing.** `M76_TID` stays in the source with default 0 (no code change in the shipped kernels, verified: spills equal the base) so the experiment can be repeated. Drop `tid.h` and the `M76_T*` macros if unwanted.

Suggestions (not done): measure the instruction-cache cost (kernels are 340 to 460 KB; the L1 instruction cache is 32 KB per WGP); a variant that shares the MoE gate/up/down code between NT instantiations; per-N selection of the masks (mask 3 at N=4 only: 1.2 % of one pass of a window that is used in a fraction of rounds).

## 5. Verification

- `ctest -L quick`: 7/7 (112.6 s). `ctest -L full`: 18/18 (82 s + 830 s, two chunks, both through `gpu_run.sh`). Logs `ctest_quick_1.log` (first version, without ns1), `ctest_full_1.log`, `ctest_full_2.log`. The quick tier was run again after ns1 was added (7/7, 112.6 s, output not saved); the full tier ran on the final binary.
- `scripts/bench/m72_exact.sh build_m76 build_m75 4096` and `... 128`: mean KL 0, max |logit diff| 0.0000, top-1 128/128, greedy 64 tokens identical (`exact_4096.log`, `exact_128.log`). The 128 case runs the `ns` kernels; 4096 runs the split-K ones. The script overwrites `bench/results/m7.2/exact_*.log`; I copied the new logs to `bench/results/m7.6/`.
- Window logit hash `5b976da7017bb9f0` for N=1..4 on build_m75, build_m76, `MAAVO_NO_NS_KERNELS=1` and every variant `.co` listed in section 4.
- Not measured: split-K windows at depth (unchanged code path: n1..n4 are the same kernels, spills unchanged), needles, int8 KV, the Windows build.

## 6. Files

Source: `src/kernels/hip/decode_window.hip`, `window_params.h`, `window_common.h` (`M73_THR` moved out; `threadIdx.x` -> `M76_T / M76_TM`), `gemv_v2.h`, `gemv_common.h`, `pk_quant.h`, `iq_lds_init.h` (`threadIdx.x` -> `M76_TG`), new `tid.h`, `src/engine/engine.cpp`.
Scripts: `scripts/bench/m76_spills.sh`, `m76_co.sh`, `m76_spillmap.py`, `m76_win.sh`, `m76_spec.sh`, `m76_ab.sh`.

## 7. Command

`systemd-run --user --unit=maavo-headless --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/headless_full.sh build_m76 run3`

(the form in the script's header; I did not run it). Comparison: headless run1 spec 136.08 / run2 132.45 on 12 prompts at ctx 4096. The fixed-k table in section 3 is the clean A/B I have.

## 8. Open items

1. The adaptive short-prompt spec number is not verified (section 3).
2. (b) has no adopted result; the open hypothesis is instruction-cache pressure from the 340 to 460 KB kernels.
3. `decode_window_iq3` (UD-IQ3_XXS code object) compiles the same new kernels; I did not run the IQ3 model.
