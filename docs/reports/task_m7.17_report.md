# M7.17: per-class kernels for the speculative windows (M7.14 design step 2, D6 + D1)

**Result.**
- The cheap check (phase classes as `__noinline__` functions in the monolith) **fails**: +1.711 / +2.296 ms per pass at N=3 / N=4 in the real pass.
- Per-class kernels **fail** too. An extra kernel boundary between segments of the window costs about 19 µs at 4K, not the 2–3 µs the design assumed. Only qsa o gains (−0.26 ms at N=3, 4K), and it is slower at short context.
- **What is built and proposed for keeping:** a separate code object `decode_window_spec.co` with the N=2..4 window kernels. They contain D1 (conv epilogue in registers), and their pass is unchanged otherwise.
  - Plain decode (N=1) runs the unchanged `decode_window.co`. All 8 of its kernels are ISA-identical to HEAD.
  - Paired A/B against the HEAD kernels: N=3 −0.373 ms, N=4 −0.240 ms, N=2 6/6 faster but not resolved (one A outlier), N=1 no difference. **The batch is INVALID by load** (max 4.58), as every batch of this task was.
  - Bit-exact: the hashes are identical.
- The split mode and the class kernels stay in the tree behind a switch (`MAAVO_SPEC_SPLIT`, default 0), for review.

Raw files are in `R/` = `bench/results/m7.17/`. Code objects and their disassembly are in `R/co/`.

## 1. Cheap check: classes as non-inlined device functions

**Switch.** `M717_NOINL` (window_common.h; `ph_dense_ni`, `ph_gu_ni`, `ph_dn_ni`).
- Bits: 1 = ssm_out + qsa o, 2 = MoE gate/up, 4 = MoE down, 8 = qkvz.
- Per window size: `M717_NOINL_N2/N3/N4`. N=1 never uses them.
- The same code runs in phase_bench (`ph_dense_dispatch`).

**phase_bench, monolith vs all classes non-inlined.** NOINL=7 (ssm_out/qsa o, gate/up, down); no D1. Paired ABBA, 4 rounds, cold, `R/pb_ni7.txt`. **INVALID by load** (max 5.05); CIs are tight.

| N | phase | A med µs | B med µs | mean d µs | 95% t CI |
|--:|---|--:|--:|--:|---|
| 1 | qkvz | 44.90 | 42.50 | −2.32 | [−2.64, −2.00] |
| 1 | ssm_out | 18.96 | 19.40 | +0.44 | [+0.39, +0.49] |
| 1 | MoE gate/up | 20.64 | 24.54 | +3.93 | [+3.76, +4.10] |
| 1 | MoE down | 17.98 | 17.50 | −0.50 | [−0.61, −0.39] |
| 3 | qkvz | 72.78 | 90.48 | +17.66 | [+17.10, +18.22] |
| 3 | ssm_out | 45.44 | 32.96 | −12.34 | [−13.08, −11.60] |
| 3 | MoE gate/up | 48.48 | 49.10 | +0.64 | [+0.25, +1.03] |
| 3 | MoE down | 50.62 | 39.96 | −10.72 | [−11.02, −10.42] |

The solo builds of M7.14 gave MoE down −17.70 and qkvz −5.95 µs at N=3. The non-inlined function recovers 61% of the down gain. It makes qkvz slower.

**Per-class screen, with D1 at N≥2.** One process per code object, unpaired, ranking only (`R/screen1.txt`, `R/screen2.txt`; load 3.1–3.9). Medians in µs per layer.

| N | phase | D1 only | +ssm/qo+dn (v5) | +gu (v7) | gu+dn (v6) | dn (v4) | all incl. qkvz (v15) |
|--:|---|--:|--:|--:|--:|--:|--:|
| 2 | qkvz | 56.84 | 75.92 | 73.76 | 74.52 | 74.28 | 61.52 |
| 2 | ssm_out | 23.36 | 29.12 | 27.96 | 23.76 | 23.96 | 28.12 |
| 2 | qsa o | 23.40 | 28.96 | 28.00 | 23.92 | 24.04 | 28.12 |
| 2 | MoE gate/up | 32.00 | 37.08 | 39.68 | 39.44 | 33.36 | 38.80 |
| 2 | MoE down | 36.32 | 35.56 | 33.32 | 33.36 | 35.00 | 33.16 |
| 3 | qkvz | 52.04 | 65.32 | 64.40 | 64.64 | 63.48 | 72.52 |
| 3 | ssm_out | 45.00 | 30.20 | 28.92 | 51.24 | 52.80 | 29.44 |
| 3 | qsa o | 43.52 | 30.08 | 28.68 | 50.00 | 52.60 | 29.36 |
| 3 | MoE gate/up | 47.92 | 70.96 | 47.84 | 46.20 | 63.00 | 47.12 |
| 3 | MoE down | 49.80 | 40.08 | 39.64 | 39.28 | 40.24 | 37.36 |

(The v5 column is from screen 1, the others from screen 2. In screen 1, D1 only measured 57.00 / 51.56 for qkvz.)

- A non-inlined class helps itself at N=3, but it taxes the inlined classes beside it, at every N: qkvz +12 to +17 µs, gate/up up to +23 µs.
- At N=2 only MoE down gains.
- The pipelined loop inside a non-inlined ssm_out function does not help: 34.60 vs 30.20 µs at N=3.
- The pipelined qkvz inside a non-inlined function (v13pp) **hung at N=3**: the process was killed by the 300 s timeout. It was not investigated further. The same loop as a class kernel runs, and its hashes are correct (section 3).

**Real pass, v7.** `M717_NOINL_N3 = N4 = 7`, N=2 D1 only. Run with `ab.py`, 6 rounds, `R/ab_v7.txt`. **INVALID by load** (max 5.11).

| N | A med ms (HEAD) | B med ms | mean d ms | 95% t CI | d>0/n |
|--:|--:|--:|--:|---|---|
| 1 | 9.859 | 9.835 | −0.014 | [−0.064, +0.036] | 2/6 |
| 2 | 13.445 | 13.326 | −0.112 | [−0.162, −0.063] | 0/6 |
| 3 | 16.660 | 18.367 | **+1.711** | [+1.627, +1.795] | 6/6 |
| 4 | 18.767 | 21.071 | **+2.296** | [+2.251, +2.341] | 6/6 |

**Verdict: the cheap variant fails.**
- The call boundaries cost the rest of the monolith much more than the classes gain.
- Static VGPR spills of `decode_window_n3` grow from 243 to 1,944 (`R/co/dw_v5.res`), from callee-saved registers and values live across calls.
- It stays in the tree only as the `M717_NOINL*` switches, default 0. Remove them if desired.

## 2. What was built

### 2.1 Two window code objects; N=1 stays ISA-identical

**Finding.** LLVM compiles the kernels of one module with module-wide state. Any change to the N≥2 code moved instructions in `decode_window_n1` / `ns1`, even code that N=1 never instantiates:
- D1 enabled at N=2 changed n1 from 44,929 to 44,899 instructions (`R/co/dw_d1.s`).
- A module with only the N=1 kernels is stable against N≥2 changes, but it is not identical to HEAD's N=1 either (`dw_k1`).

**Fix.**
- `decode_window.co` is built from the same source with every M7.17 switch at its default (off). It is the HEAD code: the per-kernel ISA hash (`R/kh.py`) is **IDENTICAL for all 8 kernels**.
  - That covers n1..n4 and ns1..ns4: `R/co/dw_head.s` (built from `git archive HEAD`) vs `R/co/dw_final.s` (the final build).
  - The ELF files differ (`bc552941…` vs `bcf7a055…`) only outside the instructions. My hash strips addresses and encodings and keeps the instructions and branch offsets.
- New `src/kernels/hip/decode_window_spec.hip` = `decode_window.hip` with `M717_CONVREG=1`, `M717_SPLIT=1` and `M717_KSET=2` (only n2..n4, ns2..ns4 plus the class kernels).
- Engine (`setup_window`): the N≥2 kernels come from `decode_window_spec`.
  - `MAAVO_NO_SPEC_KERNELS=1` takes them from `decode_window.co`, i.e. HEAD. That is the A/B switch.
  - The UD-IQ3_XXS code object (`decode_window_iq3`) has no spec variant. With that file the windows run the old kernels, as stated in the code.

### 2.2 D1 for N≥2 only

- `EpConvN::store_all<N>` (window_common.h) is used by `gemv_wg2` and `gemv_pipe` when `M717_CONVREG && N >= M717_CONVREG_MINN (2)`.
- N=1 keeps `store()`. This is the M7.16 code, now gated per N.

### 2.3 Per-class kernels (D6), behind `MAAVO_SPEC_SPLIT`

**The monolith segment.** With `M717_SPLIT`, the window kernel runs only the phases `[PTokenW::ph_begin, ph_end)`.
- The host passes the segment's start in `PTokenW::pad`: layer | phase << 8 | cur << 16 | pend << 20 | valid bit.
- The kernel leaves right after `ph_end`.
- The first version walked the whole phase list in every segment to replay `cur`/`pend`. That cost about 126 µs per extra segment (`R/split_screen1.txt`: mask 31 at N=3, 30.303 ms against 16.456 ms, the mean of the two mask-0 rows, for 110 extra launches; my computation).
  - Host launch time was 121–136 µs for all 111 launches of a pass together (M9.4 stamps, 3 passes), so the cost was on the GPU side.
  - Neither ordinary (non-cooperative) segment launches (`MAAVO_SPEC_SEG_COOP=0`) nor `HSA_NO_SCRATCH_RECLAIM=1` changed it.

**The class kernels** (normal launches, no grid barrier; own register allocation):
- `spec_qkvz_n<N>`: qkvz + beta/alpha, D1 epilogue, pipelined loop.
- `spec_dense_n<N>`: ssm_out or qsa o, pipelined loop.
- `spec_dn_n<N>`: union rebuild, routed down + combine, shared down.
- `MAAVO_SPEC_WGS` sets the dense grid (default 90). MoE down uses the window grid (60).
- No class kernel spills (`R/co/dws_final_r.res`): VGPRs 163–252, scratch 0.

**Host side** (`eval_window`): it walks the kernel's phase sequence and launches, per cut, a segment and then the class kernel.
- Mask bits: 1 ssm_out, 2 qsa o, 4 MoE down, 8 qkvz.
- Bit 16 is a boundary-cost probe: the segment ends before the class phase and the next segment runs it.
- `--prof` together with a split is refused ("unsupported").
- No graph launch was tried; the cost is on the GPU side, not in the host launch path (see above).

### 2.4 Other

- The phase_bench harness of M7.14 (MoE modes in cache mode via `PBench::rmap`, `MAAVO_PB_WGS`, `PB_GDN`) was never committed. I re-applied it from `docs/reports/task_m7.16_attempt.patch` (engine.cpp `Engine::phase_bench`, phase_bench.hip, window_params.h).
- The PIPE template parameter is threaded through `run_jobs` → `tiles_ep`, with default 0. Plain builds are unchanged (ISA-identical, above).

## 3. Exactness

**Logit hashes** (`scripts/bench/m78_hash.sh build_m717 default`, chat_1 / code_1 / math_1, N=1..4; `R/hash_v7.txt`, `R/hash_final.txt`):
- They are identical for the HEAD kernels (`MAAVO_NO_SPEC_KERNELS=1`), the final spec kernels (two runs), v7, and split mode 2 (N=2..4).
- chat_1 `5b976da7017bb9f0` (0 mismatches), code_1 `ff28d659f8b13e12` (1), math_1 `c6fbb5f45337bad2` (2). The mismatch counts are identical to the HEAD kernels.
- math_1 differs from the M7.16 report's value (`0a8fc3e6…`) in both A and B. The engine and source have changed since M7.16; it is not caused by this task.

**Split modes** (`R/hash_split_quick.txt`, chat_1, N=2..4): masks 15, 31 and 7 give the same hash as no split. After the segment-start change, masks 0 / 31 / 15 were re-checked at N=3 (`--n 24`): hash `6df2df5bede0479f` in all three.

**Tests on the final build**, D1 spec kernels in use (`R/hash_final.txt`):
- `window_matches_sequential` ok;
- `quick_spec_exact` ok (196 rounds, 0 mismatching runs);
- `cache_spec_exact` ok (403 rounds, 0 mismatching runs).

**`maavo-long --mode quick`** (4K prefill and depth; 10 processes in total, sections 4.3): the `exact` column is `yes` for all three prompts and the depth run in every process. Every process prints "exactness: all checks passed".

**Needles** (`scripts/bench/m71_needle2.sh` commands on build_m717; `bench/results/m7.1/m717_needle_{f16,i8}.log`): 2/2 found with F16 KV and 2/2 with int8 KV at 128K. The needle mode runs `--no-mtp`, so it exercises plain decode only.

## 4. Speed

### 4.1 Split screen (real pass, 4K, one process per mask, unpaired)

`scripts/bench/m717_split_screen.sh`, ms per pass. The load was 3.1–5.4, so this is a ranking only. All rows use the segment-start version except the first block.

| mask | N=2 | N=3 | N=4 | notes |
|---|--:|--:|--:|---|
| 0 (no split, D1) | 13.373 / 13.256 | 16.488 / 16.420 | 18.613 / 18.603 | `R/split_screen3.txt`, first and last row |
| 31 (110 boundaries, no class kernel) | 15.427 | 18.603 | 20.689 | against the mean of the two mask-0 rows, +2.113 / +2.149 / +2.081 ms: **19.2 / 19.5 / 18.9 µs per added boundary** (my computation, / 110) |
| 15 (all four classes) | 15.505 | 17.951 | 20.159 | |
| 1 (ssm_out, 30 cuts) | 14.256 | 16.907 | 19.145 | |
| 2 (qsa o, 10 cuts) | 13.266 | 16.110 | 18.261 | the only gain |
| 4 (MoE down, 40 cuts) | 16.439 | 19.392 | 21.248 | +2.9 ms at N=3, not explained (see 6) |
| 8 (qkvz, 30 cuts) | 14.245 | 16.976 | 18.876 | |

- In `R/split_screen4.txt`, mask 2 at 90 WGs gave 13.332 / 16.168 / 18.352 and 13.305 / 16.152 / 18.315, against mask 0 at 13.292 / 16.446 / 18.571.
- With `MAAVO_SPEC_WGS=60`, every dense split was slower: mask 2 14.009 / 16.922 / 19.068.
- Mask 3 (ssm_out + qsa o) gave 14.449 / 17.046 / 19.399.

### 4.2 Paired A/B (`ab.py --rounds 6 --ns 1,2,3,4`, 4K, one lock hold each, A = HEAD kernels via `MAAVO_NO_SPEC_KERNELS=1`)

**Final default: D1 spec kernels, no split** (`R/ab_d1.txt`). **INVALID by load:** start 3.31, max 4.58.

| N | A med | B med | mean d | 95% t CI | bootstrap CI | d>0/n |
|--:|--:|--:|--:|---|---|---|
| 1 | 9.834 | 9.839 | −0.011 | [−0.058, +0.035] | [−0.046, +0.017] | 4/6 |
| 2 | 13.434 | 13.290 | −1.193 | [−3.849, +1.463] | [−3.271, −0.119] | 0/6 |
| 3 | 16.681 | 16.389 | −0.373 | [−0.581, −0.165] | [−0.540, −0.266] | 0/6 |
| 4 | 18.779 | 18.556 | −0.240 | [−0.277, −0.202] | [−0.264, −0.214] | 0/6 |

- N=2 is not resolved because of round 1 A: N=2 19.668, N=3 17.207.
- B is faster at N=2 in all 6 rounds. Without round 1, the mean of the other five N=2 differences is −0.160 ms (my post-hoc computation from the round lines).
- The v7 batch (section 1) measured the same D1-only N=2 code at −0.112 [−0.162, −0.063].

**Split mode 2 (D1 + qsa o class kernel)**, two batches: `R/ab_final.txt` (load max 4.49) and `R/ab_final2.txt` (load max 4.48). **Both INVALID.**

| batch | N | A med | B med | mean d | 95% t CI | d>0/n |
|---|--:|--:|--:|--:|---|---|
| 1 | 1 | 9.838 | 9.847 | +0.007 | [−0.042, +0.056] | 4/6 |
| 1 | 2 | 13.449 | 13.331 | +0.863 | [−1.359, +3.085] | 2/6 |
| 1 | 3 | 16.671 | 16.188 | −0.291 | [−0.618, +0.036] | 2/6 |
| 1 | 4 | 18.784 | 18.316 | −0.254 | [−0.627, +0.119] | 2/6 |
| 2 | 1 | 9.849 | 9.850 | +0.003 | [−0.015, +0.022] | 3/6 |
| 2 | 2 | 13.419 | 13.327 | −0.106 | [−0.149, −0.063] | 0/6 |
| 2 | 3 | 16.642 | 16.179 | +0.722 | [−2.342, +3.786] | 1/6 |
| 2 | 4 | 18.768 | 18.347 | −0.323 | [−0.645, −0.000] | 1/6 |

- Three of the 12 B processes are outliers: N=2 18.595 and 14.025 in batch 1; N=3 23.309 in batch 2. None of the 12 A processes are.
- The D1-only batch then had an A outlier, so I cannot attribute the outliers to the split.
- Short context (maavo-run `--bench-window 3`, positions below 300, cache mode, 3 interleaved pairs in one lock hold): mask 2 medians 15.234 / 15.230 / 15.898 ms against mask 0 15.037 / 15.065 / 15.088 ms. **The split is slower there.**
- **I made the default 0 (no split).**

### 4.3 End-to-end spec decode (`maavo-long --mode quick`, RUNS=2, N=128, 4K prefill and depth)

8 processes in the order A B B A A B B A, in one lock hold (`R/quick_ab2.txt`, load 2.86–3.65; logs in `bench/results/quick/m717r2_*`).

| process | short prompts plain tok/s (median) | short prompts spec tok/s (median) | depth 4K plain tok/s | depth 4K spec tok/s | depth tok/round |
|---|--:|--:|--:|--:|--:|
| A1 | 106.95 | 136.11 | 98.59 | 122.51 | 1.789 |
| B1 | 108.07 | 149.13 | 54.94 | 96.46 | 2.171 |
| B2 | 108.08 | 143.16 | 91.60 | 126.98 | 2.138 |
| A2 | 107.39 | 142.17 | 64.61 | 122.20 | 1.912 |
| A3 | 107.44 | 139.85 | 98.49 | 124.80 | 2.076 |
| B3 | 107.18 | 144.07 | 98.47 | 125.35 | 1.977 |
| B4 | 107.25 | 145.17 | 98.69 | 126.61 | 2.138 |
| A4 | 107.93 | 141.25 | 98.56 | 124.40 | 2.008 |

**Medians of the 4 processes** (my computation):
- short-prompt spec decode: A 140.55, B 144.62 tok/s (+2.9%);
- depth-4K spec decode: A 123.455, B 125.98 tok/s (+2.0%);
- plain decode (N=1): A 107.42, B 107.66 tok/s; it is the same kernel.

**Caveats:**
- B1's depth run and A2's depth plain run were disturbed; their plain tok/s of 54.94 and 64.61 are far below the other 98.5.
- tokens per round differ between processes: the draft controller is clock-driven (M9.5). This is not a paired test, and no CI is given.
- An earlier single A B pair (`R/quick_ab1.txt`, RUNS=1) had a disturbed B depth run (22.86 tok/s plain).

## 5. Tests run

- Narrow while iterating: the hash runs above, and `maavo_gpu_tests window_matches_sequential,quick_spec_exact,cache_spec_exact` (3/3 ok).
- `ctest -L quick` on the final build: **7/7 passed** (125.3 s).
- Full ctest on the final build: **19/19 passed** (965.9 s; `R/ctest_full.txt`). It ran in one lock hold of about 16 min, slightly above the 15-minute guideline.

## 6. Not done / open

- **Not a valid batch.** Every A/B ran at a load average above 3 (competing jobs). Per the measurement rule, the keep decision needs a rerun of `ab.py` A=`default+MAAVO_NO_SPEC_KERNELS=1` B=`default` on a quiet machine.
- **Why a segment boundary costs about 19 µs** and not the 2–3 µs of M0.2 is not attributed. The host launch path is excluded (1 µs per launch). Candidates I did not test:
  - the window kernel's start-up (8 waves × 60 WGs at 256 VGPRs, scratch set-up);
  - cache invalidation at the kernel boundary;
  - the cold instruction stream of a 1.2 MB code object.

  A rocprofv3 kernel trace of a split pass (`MAAVO_SPEC_SPLIT=31`) would separate the kernel durations from the gaps. That is the next step if D6 is to be pursued.
- **Why the MoE-down class kernel adds about 70 µs per layer** (mask 4) is not investigated. The phase_bench solo build was faster than the monolith there (M7.14).
- The hang of the pipelined qkvz inside a non-inlined function (v13pp, phase_bench N=3) is not investigated. That variant is not used.
- A hipGraph chain was not tried: the measured boundary cost is on the GPU side.
- D1 for N=2 only. M7.16 measured its N=3 / N=4 gains (−0.30 / −0.23 ms) inside the old monolith; here it is part of the D1-only spec build measured above.

## 7. Changed files

- `src/kernels/hip/decode_window_spec.hip` (new): the spec code object.
- `src/kernels/hip/decode_window.hip`:
  - `M717_KSET` (kernel set per code object);
  - `M717_SPLIT` segment logic (phase range, start state from the host, early exit);
  - class kernels `spec_qkvz_n*`, `spec_dense_n*`, `spec_dn_n*`;
  - `M717_NOINL` call sites.
- `src/kernels/hip/window_common.h`:
  - `EpConvN::store_all`;
  - PIPE template parameter through `run_jobs` → `tiles_ep`;
  - the non-inlined class functions and `ph_gu_body` / `ph_dn_body`.
- `src/kernels/hip/gemv_v2.h`: `HasStoreAll`, `M717_CONVREG` (default 0) and `M717_CONVREG_MINN`, the store_all path in `gemv_wg2` and `gemv_pipe`.
- `src/kernels/hip/window_params.h`:
  - `PTokenW::ph_begin` / `ph_end` (layout unchanged, from the former padding);
  - `PBench::rmap`, `PB_GDN` (M7.14 harness).
- `src/kernels/hip/phase_bench.hip`: M7.14 harness re-applied; class functions in the dense / gate-up / down modes.
- `src/engine/engine.cpp`:
  - loads `decode_window_spec` for N≥2;
  - `MAAVO_NO_SPEC_KERNELS`, `MAAVO_SPEC_SPLIT`, `MAAVO_SPEC_WGS`, `MAAVO_SPEC_SEG_COOP`;
  - the split launch sequence;
  - KV guard over the spec module;
  - phase_bench cache mode / `MAAVO_PB_WGS` (M7.14 harness).
- `cmake/maavo_gpu.cmake`: `decode_window_spec` added to the code objects.
- New scripts:
  - `scripts/bench/m717_co.sh`: build one code object + resources;
  - `m717_pb_screen.sh`: phase_bench screen;
  - `m717_split_screen.sh`: real-pass split screen;
  - `m717_quick_ab.sh`: quick benchmark A/B.
- Raw data: `R/` (`ab_*.txt/json`, `screen*.txt`, `split_screen*.txt`, `hash_*.txt`, `quick_ab*.txt`, `co/` with `.res`, `.s`, `kh.py`, `dis.sh`).
