# M7.14a: decode profile (counters, thread trace, kernel gaps, paired A/B tool)

Part 1 of M7.14. Part 2, the design, is `docs/design/m7.14_decode_redesign.md`.

Target: RX 7800 XT (gfx1101), UD-IQ4_XS, expert cache (`--no-cache-thread` for every phase_bench run, so residency stays static).
Profiler: rocprofv3 from the ROCm SDK 7.13 in `~/.local/opt/rocm-sdk-7.13`, user-level only.
All raw files are under `bench/results/m7.14/` (written `R/` below).

**Load.** Every GPU batch logged `uptime` and MemAvailable (the `runs.log` files, and the header and footer lines of the A/B files).
The 1-minute load average was above 3 during every timing batch. Two causes:
- Other agents' jobs: up to 9.2 during the thread-trace batch.
- My own engine processes, while other agents waited on the lock: the phase_bench A/B started at 2.41 and ended at 4.93 (section 5.2).

The counter and trace data are listed with their load and were not discarded; the measurement rule allows that. The timing batches that went above 3 are marked **INVALID** where they appear.

## 1. Tools built

| file | what |
|---|---|
| `scripts/bench/ab.py` | Paired, interleaved A/B of two window-kernel variants (code object, binary, or extra environment). ABBA rounds, one `maavo-long --mode passes` process per variant per round. Reports ms/pass per (L, N), the mean paired difference, a Student-t 95% CI and a paired-bootstrap 95% CI. Logs load and MemAvailable at the start, after every round and at the end; the batch is marked INVALID if the load exceeds `--max-load` (default 3). |
| `scripts/bench/m714_pb_ab.sh`, `m714_pb_ab.py` | The same protocol for phase_bench code objects. Variant = `x.co[+VAR=val]`; every listed phase is timed cold in each process. Prints the per-phase t-CI and the batch's maximum load. |
| `scripts/bench/m714_pmc.sh`, `m714_pmc_batch.sh`, `m714_pmc_table.py` | rocprofv3 `--pmc` over phase_bench dispatches or the real window kernel. Six counter groups (gfx11 limits: at most 4 GL2C counters per pass; FETCH_SIZE and WRITE_SIZE alone). Output is a markdown table per (N, phase) per repetition. |
| `scripts/bench/m714_att.sh`, `m714_att_batch.sh`, `m714_att_stats.py` | rocprofv3 `--att` thread trace of one kernel dispatch (one SIMD of one CU) and the analysis. Reports cycles per instruction class (waitcnt split into vm, lgkm and vs), cycles per code region and source line (llvm-addr2line on a `-g` build with identical instructions), and a summary that excludes the harness. |
| `scripts/bench/m714_gap.sh`, `m714_gap.py` | Kernel, memory-copy and HIP-runtime trace of `maavo-long --mode quick` (chat_1 plain and spec-adaptive, then 4K depth plain and spec-adaptive). Reports GPU idle µs per round and the host calls inside the idle time. |
| `scripts/bench/m714_solo_build.sh` | One phase_bench code object per phase (`-DPB_ONLY=<mode>`: the phase compiled alone with its own register budget) plus its resource usage. |
| `scripts/bench/m714_real_pmc.py` | Per-pass counter table of the real window kernel from `m714_real_batch.sh` output (section 6.1). |
| `scripts/bench/m714_pb.sh`, `m714_real_batch.sh`, `m714_loadwait.sh` | Single phase_bench timing runs; counters and a thread trace of the real window kernel; a wrapper that waits, inside the lock, up to N s for the load to fall below a threshold. |

Code changes for the profile (developer harness only, no production path changed):
- `phase_bench.hip`: a new mode 13 (`PB_GDN`, the GDN step + norm + quant over all V heads).
- `engine.cpp` (`Engine::phase_bench`) and `phase_bench.hip`:
  - The MoE modes now run in cache mode. Expert ids are mapped to resident experts through a per-layer ring map (`PBench::rmap`); fewer than 8·ntok+8 resident experts per layer throws.
  - `MAAVO_PB_WGS=<n>` sets the harness grid size, with a co-residency check that reports "unavailable".
- Prototype switches in the kernel headers. Both defaults produce the shipped code; the hashes in section 5.3 are identical.
  - `M714_CONVREG` (`gemv_v2.h`, default 0) together with `EpConvN::store_all` (`window_common.h`): the conv epilogue in registers.
  - `M714_XSTAGE` (`window_common.h`, default 20480): the size of the x staging area.

Two profiler setup issues were solved without touching the SDK. Each needed a symlink in `R/libshim/`, put on `LD_LIBRARY_PATH`:
- `libhsa-amd-aqlprofile64.so` points to the SDK's `.so.1`. Without it: "aqlprofile API table load failed", then SIGABRT.
- `librocprof-trace-decoder.so` points to `librocprof-trace-decoder.so.0.1.7`. Without it: "Error loading decoder: 37", then a hang.

Other limits:
- rocprofv3 exits with SIGSEGV (139) at teardown after the CSVs are written, in every run; the outputs are complete.
- Counter groups larger than these fail with error 38 ("Request exceeds the capabilities of the hardware").
- **Unavailable on gfx1101 in this SDK: I-cache counters and scratch counters.** No such counter exists in `rocprofv3 --list-avail` (`R/counters_avail.txt`). No root was needed for anything.

## 2. Static resources (no GPU)

`-Rpass-analysis=kernel-resource-usage` of the shipped kernels (`R/static/summary.txt`):

| kernel | VGPR | VGPR spill | SGPR spill | scratch B/lane | occupancy (waves/SIMD) |
|---|--:|--:|--:|--:|--:|
| decode_window_n1 / n2 / n3 / n4 | 256 | 62 / 256 / 243 / 96 | 217 / 279 / 290 / 250 | 712 / 968 / 852 / 432 | 5 |
| decode_window_ns1 / ns2 / ns3 / ns4 | 256 | 62 / 241 / 226 / 84 | 206 / 243 / 261 / 220 | 240 / 856 / 740 / 332 | 5 |
| decode_mtp | 256 | 45 | 158 | 544 | 5 |
| phase_bench_n1..n4 (all phases) | 256 | 106 / 81 / 66 / 41 | 101 / 154 / 183 / 142 | 380 / 328 / 268 / 168 | 5 |

**Each phase compiled alone** (`R/co/solo_summary.txt`, `-DPB_ONLY`):
- Every class fits at most 256 VGPRs with **zero VGPR spills**, except two: hc up at N=3 (17 spills, 48 B scratch) and MoE gate/up at N=2 (119 spills, 456 B).
- Examples, as VGPRs at N=1..4:
  - qkvz: 154 / 161 / 192 / 153.
  - ssm_out: 136 / 246 / 237 / 214.
  - GDN step: 80 / 188 / 209 / 230.
  - MoE down: 216 / 243 / 222 / 201.
  - GQ: 44.

The grid is 60 WGs × 256 threads, i.e. 8 waves on each CU and 4 per SIMD. The hardware would allow 5 at 256 VGPRs. **At ≤192 VGPRs a CU holds 2 such WGs**:
- occupancy 8 waves/SIMD = 16 per CU;
- LDS 2 × 20.5 KB is under 64 KB.

So a per-class kernel can run 120 WGs. The monolith cannot: M3.8 found 90 and 120 not co-resident.

The qkvz solo build with the pipelined dense loop (`MAAVO_PIPE_DENSE_MAXN=4`, `R/co/pipe/`) uses 211 / 192 / 236 / 256 VGPRs at N=1..4. It has no VGPR spills at N≤3 and 11 at N=4.

## 3. Hardware counters, isolated phases

Command:

```
scripts/gpu_run.sh scripts/bench/m714_pmc_batch.sh build_m714 R/pmc/pb_full
```

- Every phase is timed cold: 100 repetitions, each on a different layer.
- Expert union U = 8 at N=1 and 17 at N=3.
- The table is `python3 scripts/bench/m714_pmc_table.py R/pmc/pb_full`, saved as `R/pmc/pb_full/table.md`; the raw CSVs are in `R/pmc/pb_full/g*_N*/`.
- Load during the batch: from 1.46 to 4.90 (`runs.log`).

Values are per repetition, summed over the whole GPU:
- `us` = the dispatch duration / 100. It includes harness overhead and runs under counter collection.
- `wait%` = SQ_WAIT_ANY / SQ_WAVE_CYCLES.
- `DRAM rd` = FETCH_SIZE.
- `GB/s` = FETCH_SIZE / us.

| N | phase | us | VALU instr | LDS instr | LDS bank-conflict cyc | wait% | L2 hit% | DRAM rd MB | DRAM wr MB | DRAM rd GB/s |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | qkvz | 53.15 | 3,745,991 | 87,900 | 196,608 | 89.4 | 14.2 | 16.86 | 0.15 | 333 |
| 3 | qkvz | 81.15 | 7,203,950 | 262,620 | 589,824 | 86.8 | 34.8 | 17.06 | 0.46 | 220 |
| 1 | ssm_out | 27.13 | 501,127 | 69,564 | 0 | 95.0 | 5.6 | 8.52 | 0.02 | 329 |
| 3 | ssm_out | 52.03 | 1,218,495 | 6,684 | 0 | 94.1 | 18.3 | 8.53 | 0.06 | 172 |
| 1 | qsa q/k/v/idx | 53.32 | 1,345,481 | 159,372 | 0 | 94.6 | 6.5 | 21.65 | 0.05 | 426 |
| 3 | qsa q/k/v/idx | 70.10 | 2,934,511 | 253,836 | 0 | 92.6 | 15.9 | 21.68 | 0.15 | 324 |
| 1 | qsa o | 27.21 | 503,177 | 69,564 | 0 | 95.0 | 5.5 | 8.52 | 0.02 | 328 |
| 3 | qsa o | 52.09 | 1,227,004 | 7,250 | 0 | 95.6 | 18.3 | 8.53 | 0.06 | 172 |
| 1 | hc down | 9.54 | 142,531 | 19,284 | 0 | 91.8 | 16.6 | 2.16 | 0.01 | 237 |
| 3 | hc down | 16.50 | 410,074 | 1,332 | 0 | 92.7 | 30.2 | 2.16 | 0.04 | 137 |
| 1 | hc up+mix | 9.20 | 316,514 | 9,756 | 16,384 | 88.9 | 14.6 | 1.67 | 0.01 | 191 |
| 3 | hc up+mix | 12.63 | 676,164 | 28,471 | 49,152 | 92.8 | 29.0 | 1.67 | 0.04 | 139 |
| 1 | router | 11.09 | 74,707 | 540 | 0 | 94.0 | 16.7 | 2.00 | 0.01 | 189 |
| 3 | router | 14.96 | 134,725 | 540 | 0 | 94.7 | 26.5 | 2.00 | 0.04 | 140 |
| 1 | shared gate/up (T) | 9.10 | 180,484 | 19,340 | 0 | 89.9 | 14.8 | 2.13 | 0.01 | 245 |
| 3 | shared gate/up (T) | 11.26 | 379,164 | 56,652 | 0 | 88.6 | 24.0 | 2.13 | 0.04 | 198 |
| 1 | MoE gate/up | 23.31 | 1,813,497 | 23,208 | 15,360 | 86.6 | 8.2 | 8.54 | 0.03 | 384 |
| 3 | MoE gate/up | 50.94 | 5,190,486 | 223,928 | 393,216 | 81.6 | 16.5 | 18.14 | 0.14 | 373 |
| 1 | MoE quant hidden (GQ) | 4.23 | 53,665 | 4,260 | 0 | 86.2 | 94.2 | 0.00 | 0.00 | 0 |
| 3 | MoE quant hidden (GQ) | 5.27 | 122,366 | 5,316 | 0 | 86.6 | 93.0 | 0.00 | 0.01 | 0 |
| 1 | MoE down (+sh down) | 20.56 | 967,017 | 23,820 | 0 | 89.4 | 11.1 | 5.61 | 0.03 | 286 |
| 3 | MoE down (+sh down) | 53.28 | 2,664,705 | 99,967 | 2,048 | 91.1 | 28.9 | 11.79 | 0.09 | 232 |
| 1 | A0 prep streams | 4.73 | 49,900 | 636 | 0 | 87.6 | 94.9 | 0.01 | 0.00 | 3 |
| 3 | A0 prep streams | 5.32 | 122,271 | 828 | 0 | 87.8 | 95.4 | 0.01 | 0.02 | 3 |
| 1 | GDN step | 28.02 | 203,516 | 14,748 | 0 | 96.9 | 79.8 | 2.39 | 2.00 | 90 |
| 3 | GDN step | 33.62 | 440,164 | 41,372 | 0 | 96.5 | 45.9 | 2.15 | 6.04 | 67 |

The issue-stall share (SQ_WAIT_INST_ANY / wave cycles) is 0.4–7.6% in every phase. The waves are not issue-limited; they wait on memory, LDS and barriers.

What the counters say:

1. **Dense GEMVs read the same bytes at N=1 and N=3 and get slower.**
   - qkvz moves 16.86 vs 17.06 MB, while its time grows ×1.53 and its DRAM rate falls from 333 to 220 GB/s.
   - VALU instructions grow ×1.92. LDS instructions and LDS bank-conflict cycles grow ×3: x is read once per token per block.
2. **ssm_out, qsa o and hc down lose their LDS staging at N≥2.**
   - Their LDS instruction count falls (69,564 → 6,684 for ssm_out) while their time nearly doubles: 27.13 → 52.03 µs.
   - x is 2N × cols × 1.25 bytes. With 8192 columns that is 20,480 B at N=1, which exactly fills `kXStage` = 20,480 (`window_common.h:254`), and 61,440 B at N=3.
   - Above the limit the dot loop reads x from global memory (`x_fits`, `window_common.h:426`).
3. **The MoE phases grow with the expert-union bytes**: gate/up 8.54 → 18.14 MB; down 5.61 → 11.79 MB.
   - Gate/up holds its rate: 384 → 373 GB/s.
   - Down falls: 286 → 232 GB/s.
4. **The GDN step writes the 2 MB state once per window token**: WRITE_SIZE 2.00 MB at N=1 and 6.04 MB at N=3.
   - The extra writes are the per-token rollback snapshots: 4 MB per layer at N=3, 120 MB per pass over the 30 GDN layers.
   - That is 0.19 ms at 616 GB/s and matches the GDN growth from N=1 to N=3 in the M7.8 census (631 → 834 µs, +203 µs).
5. **GQ and A0 read nothing from DRAM** (L2 hit 93–95%). They are pure fixed cost: 4–5 µs per phase, 80 + 40 phases per pass.

## 4. Thread trace (ATT), isolated phases

Command:

```
scripts/gpu_run.sh scripts/bench/m714_att_batch.sh build_m714 R/att "<tag>:<N>:<MODE>,20,0,<U>,0 ..."
```

- One dispatch of 20 cold repetitions; the trace covers SIMD 0 of CU 1 (`--att-target-cu 1 --att-simd-select 0`).
- Analysis: `python3 scripts/bench/m714_att_stats.py R/att/<tag>/stats_*.csv --elf R/co/pb_g.elf`, saved as `R/att/<tag>.analysis.txt`.
- Load during the batch: 7.5–9.3 (competing jobs between my lock holds; `R/att/runs.log`).
- The raw `.att` files and the per-wave JSON were deleted after analysis; the stats CSV and `code.json` remain.

Shares of the traced cycles exclude the harness region (the `pb_kernel` code: layer pick, timer and next-repetition ids, outside the timed work).
- "grid barrier" = cycles inside `gsync_new` (waiting for the other WGs).
- "vm wait" and "lgkm wait" = `s_waitcnt` on vector memory and on LDS/SMEM outside the barrier.
- "WG barrier" = `s_barrier` outside `gsync_new`.

| tag | N | grid barrier | vm wait | lgkm wait | WG barrier | VALU | scratch | hottest line (share of all traced cycles) |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| qkvz1 | 1 | 6.9% | 76.1% | 2.2% | 0.2% | 12.1% | 0.0% | gemv_v2.h:102 weight-load wait 46.8% |
| t_qkvz3 | 3 | 9.6% | 66.9% | 5.1% | 0.1% | 14.7% | 0.0% | gemv_v2.h:102 30.1%; **window_common.h:366 (EpConvN reads the conv slot the previous token wrote) 16.2%** |
| ssmout3 | 3 | 11.7% | 81.9% | 0.1% | 0.0% | 4.5% | 0.0% | gemv_common.h:181 (Q8_0 `load_x`: x from global memory) 45.9% |
| gu1 | 1 | 13.6% | 60.5% | 2.5% | 7.4% | 13.6% | 0.0% | gemv_pipe weight wait (`vmcnt(3)`) 50.8% |
| gu3 | 3 | 10.2% | 50.7% | 9.7% | 3.2% | 21.5% | 0.0% | gemv_common.h:367 vm 34.7%; gemv_common.h:88 lgkm 8.7% |
| dn1 | 1 | 10.5% | 56.3% | 1.9% | 16.7% | 9.7% | 0.0% | gemv_v2.h:111 vm 28.9% |
| dn3 | 3 | 18.9% | 60.2% | 1.2% | 7.3% | 9.9% | 0.1% | gemv_common.h:95 vm 21.9%; window_common.h:2664 (combine) vm 17.4% |
| hcdown3 | 3 | **53.3%** | 41.7% | 0.1% | 0.0% | 2.8% | 0.0% | gsync s_barrier 28.8% |
| hcup3 | 3 | 29.5% | 42.2% | 1.8% | 13.1% | 9.4% | 0.0% | gemv_v2.h:152 vm 22.6% |
| gdn1 | 1 | **63.0%** | 14.7% | 0.5% | 20.1% | 0.8% | 0.0% | gsync s_barrier 24.9% |
| gdn3 | 3 | **55.8%** | 12.7% | 1.4% | 26.3% | 1.9% | 0.0% | gsync s_barrier 21.9% |

Findings:

- **The dense loop (`gemv_wg2`) is latency-bound and not software-pipelined.**
  - The ISA issues the weight loads of one block as a clause of b128 loads, then waits on them (`s_waitcnt vmcnt(N)`).
  - The next block's loads issue only after the current block's dot products, so memory latency and compute add up per block. The compute part grows with N.
  - qkvz traced cycles without the harness: 7.29M at N=1 and 11.17M at N=3 (×1.53, the same ratio as the measured time).
  - Of the +3.88M cycles:
    - EpConvN chain: +1.43M (0.625M → 2.05M);
    - VALU: +0.76M;
    - grid barrier: +0.57M;
    - lgkm waits: +0.41M;
    - other vm waits: +0.49M.
- **The EpConvN epilogue (GDN causal conv) is a per-token store → load chain.**
  - `store()` for token n reads the ring slot `pos0+n-1`, which token n-1 has just written to global memory, so every token waits on a global round trip.
  - That is 16.2% of qkvz cycles at N=3 and 7.1% at N=1. Prototype and measurement in section 5.2.
- **ssm_out (and qsa o) at N=3: 82% of cycles wait on vector memory, mostly x loads from global memory** inside the dot loop, because x no longer fits the 20 KB staging area (section 3, item 2). The staging probe in the design (section 3.2) shows this is not the whole story: unstaged ssm_out costs the same at N=2 as at N=1.
- **The MoE gate/up at N=3 has the largest VALU share** (21.5%) and lgkm waits (9.7%; LDS bank conflicts ×25 vs N=1 in section 3). Its weight loads still dominate (50.7%).
- **hc down, hc up and the GDN step are mostly grid barrier.**
  - In hc down only 33 of 60 WGs have work (M7.12 census); the traced WG spends 53% of its cycles waiting for the slowest WG.
  - In the GDN step only 32 of 60 WGs have a head (kNV = 32, `persistent_params.h:65`); the traced WG spends 56–63% in the grid barrier and 20–26% in intra-WG barriers.
- **Scratch is not a factor in these phases**: at most 0.1% of cycles on scratch loads and stores, even though phase_bench_n3 has 66 VGPR spills. The spill code sits outside the hot loops of these phases. This matches M7.6: spill counts alone do not predict time.

**The real window kernel**: section 6.

## 5. Paired A/B tool, noise floor and the conv-epilogue prototype

### 5.1 Noise floor (A vs A)

Command (`R/ab/run_chain_b.sh`; the second line, after the conv A/B of section 5.3):

```
scripts/gpu_run.sh scripts/bench/m714_loadwait.sh 2.5 120 scripts/bench/ab.py --rounds 6 --ns 1,2,3,4 \
  --out R/ab/aa.json --log-dir R/ab/aa_logs A=R/co/dw_conv0.co B=R/co/dw_conv0.co
```

- `maavo-long` passes mode at 4K: 96 passes per run, 2 runs per cell, 32 warm-up, ctx 40000; 6 ABBA rounds.
- Both sides are the same code object (the embedded `decode_window`, extracted).
- Result: `R/ab/aa1.json` (a copy of the first run's `aa.json`; the text summary of that run was overwritten when the chain was restarted).
- **Batch INVALID by load (max 4.88).**

| N | mean d (B−A) ms | 95% t CI | half-width | paired bootstrap CI |
|--:|--:|---|--:|---|
| 1 | +0.022 | [−0.021, +0.064] | 0.043 | [−0.005, +0.054] |
| 2 | +0.018 | [−0.012, +0.048] | 0.030 | [+0.001, +0.040] |
| 3 | +0.005 | [−0.021, +0.030] | 0.026 | [−0.014, +0.022] |
| 4 | +0.020 | [−0.041, +0.080] | 0.061 | [−0.025, +0.057] |

- The t CI contains zero in every cell.
- **The bootstrap CI excludes zero at N=2 (a false positive of +0.018 ms)**, so the t CI is the verdict column in ab.py, and the bootstrap is only a cross-check.
- **Second run** (same command, 08:56–09:02, `R/ab/aa.txt`, `aa.json`): load 2.48 at the start, max 3.57, so INVALID too, but the closest to the threshold of any batch.

| N | A med ms | B med ms | mean d ms | 95% t CI | half-width | bootstrap CI |
|--:|--:|--:|--:|---|--:|---|
| 1 | 9.830 | 9.819 | −0.015 | [−0.043, +0.013] | 0.028 | [−0.033, +0.004] |
| 2 | 13.384 | 13.398 | +0.005 | [−0.043, +0.053] | 0.048 | [−0.025, +0.039] |
| 3 | 16.637 | 16.652 | +0.025 | [−0.014, +0.064] | 0.039 | [−0.002, +0.052] |
| 4 | 18.716 | 18.733 | −0.004 | [−0.066, +0.057] | 0.062 | [−0.046, +0.037] |

- In both runs, all eight t CIs contain zero.
- **Noise floor of the real-pass A/B (6 rounds): t CI half-widths of 0.026–0.062 ms**, i.e. 0.2–0.5% of a pass.

### 5.2 Conv epilogue in registers (`M714_CONVREG`), phase_bench

What the prototype does:
- `EpConvN::store_all<N>` (`window_common.h`) reads the previous conv slot once and keeps the three-tap history in registers across the window's tokens.
- It writes u and the per-token slots in the same arithmetic order as `store()`, so the result should be bit-identical. The hash check is in section 5.3.
- `gemv_wg2` calls it when `M714_CONVREG=1` (default 0, so shipped behaviour is unchanged).

Code objects:
- `R/co/pb_conv0.co`: `M714_CONVREG=0`, identical to the embedded object.
- `R/co/pb_conv1.co`: `M714_CONVREG=1`.

Command:

```
scripts/gpu_run.sh scripts/bench/m714_loadwait.sh 2.5 150 scripts/bench/m714_pb_ab.sh build_m714 R/pb/ab_conv.txt R/co/pb_conv0.co R/co/pb_conv1.co 6 "1 3"
```

Six ABBA rounds, all phases cold, 100 repetitions each. Summary: `R/pb/ab_conv_summary.txt`.

**Load: 2.41 at the start, 4.93 maximum. The batch is INVALID under the measurement rule** and is reported only as a pointer for the real-pass A/B.
- During this batch the lock kept the other agents' GPU jobs out, and my build had finished 4 minutes earlier.
- So the load came mostly from my own engine processes. They show up as 2–5 running threads in `R/ab/load_samples.txt` during the next batch.
- **The rule "load ≤ 3" may not be satisfiable while one engine process runs.** This needs a design decision (section 8).

| N | phase | A med µs | B med µs | mean d (B−A) | 95% t CI | B faster in |
|--:|---|--:|--:|--:|---|--:|
| 3 | qkvz | 72.80 | 51.78 | −20.98 | [−21.49, −20.47] | 6/6 |
| 1 | qkvz | 45.12 | 45.02 | −0.07 | [−0.26, +0.11] | 4/6 |
| 3 | MoE down | 50.94 | 50.08 | −0.83 | [−1.10, −0.57] | 6/6 |
| 3 | ssm_out | 45.32 | 46.02 | +0.73 | [+0.22, +1.25] | 0/6 |
| 3 | GDN step | 26.30 | 26.98 | +0.53 | [+0.13, +0.92] | 0/6 |
| 1 | MoE gate/up | 20.82 | 20.60 | −0.25 | [−0.40, −0.10] | 6/6 |

The qkvz phase at N=3 loses 29% of its time: −21 µs × 30 GDN layers ≈ −0.63 ms per N=3 pass if it carries over.
- Smaller effects of either sign appear in phases the change does not touch (ssm_out, GDN step and MoE down at N=3). They come from register allocation and code layout of the monolith: the same effect that M7.6–M7.12 called build-to-build noise.
- The real-pass A/B: section 5.3.
- The other phase_bench probes (solo builds, pipelined loops, 90/120 WGs, 61 KB staging, GDN NOSTORE) are in the design, section 3.

### 5.3 Conv epilogue, real pass

Code objects: `R/co/dw_conv0.co` (the `decode_window` object with `M714_CONVREG=0`, identical to the embedded one) and `R/co/dw_conv1.co` (`M714_CONVREG=1`). They are loaded with `MAAVO_CODE_decode_window=<file>`.

**Hashes** (`R/ab/hash.txt`, `scripts/bench/m78_hash.sh`): chat_1 `5b976da7017bb9f0` and code_1 `ff28d659f8b13e12` are identical for conv0 and conv1 at N=1..4. **The change is bit-exact.**

Command (`R/ab/run_chain_b.sh`, first line):

```
scripts/gpu_run.sh scripts/bench/m714_loadwait.sh 2.5 120 scripts/bench/ab.py --rounds 6 --ns 1,2,3,4 \
  --out R/ab/conv.json --log-dir R/ab/conv_logs A=R/co/dw_conv0.co B=R/co/dw_conv1.co
```

**Load: 3.84 at the start, 5.82 maximum (after round 0), 3.32 at the end. INVALID.** Output: `R/ab/conv.txt`.

| N | A med ms | B med ms | mean d ms | 95% t CI | bootstrap CI | d>0 in | verdict |
|--:|--:|--:|--:|---|---|--:|---|
| 1 | 9.831 | 9.943 | +0.755 | [−0.983, +2.493] | [+0.043, +2.114] | 5/6 | not resolved |
| 2 | 13.407 | 13.332 | −0.085 | [−0.136, −0.034] | [−0.121, −0.052] | 0/6 | B faster |
| 3 | 16.648 | 16.388 | −0.289 | [−0.363, −0.214] | [−0.345, −0.243] | 0/6 | B faster |
| 4 | 18.745 | 18.553 | −0.207 | [−0.268, −0.147] | [−0.253, −0.171] | 0/6 | B faster |

- **N=1 is dominated by one outlier:** round 1 B = 13.964 ms, the round right after the load peak.
  - In the other five rounds B − A is −0.025, +0.085, +0.056, +0.144 and +0.138 ms, a mean of +0.080 ms (my computation from the round lines).
  - The N=1 window does not use the conv chain across tokens, so a real N=1 cost would be a register-allocation or code-layout effect.
  - **Needs a valid batch.**
- **At N=2..4 the gain is resolved in every round.** It is below the phase_bench prediction: −0.29 ms at N=3 against −21 µs × 30 = −0.63 ms.

## 6. Real window kernel: counters and thread trace

Command: `scripts/gpu_run.sh scripts/bench/m714_real_batch.sh build_m714 R/real`.
- It profiles `maavo-run` window passes (decode_window_ns1 and ns3, 4K) with rocprofv3, in 6 counter groups per N (`R/real/pmc/w{1..6}_N{1,3}`), then traces one WG with ATT.
- Load: 3.37 to 5.47 (counters), 4.13 to 4.98 (traces); see `R/real/*/runs.log`.
- Every run exited with SIGSEGV at rocprofv3 teardown (`hsa_signal_store_screlease`), after its outputs were written, as in section 1.

### 6.1 Counters

`python3 scripts/bench/m714_real_pmc.py R/real/pmc` → `R/real/pmc/table.md`. Medians over the profiled dispatches:

| N | dispatches | µs per pass | DRAM rd MiB | DRAM wr MiB | rd GB/s | wait % | issue-wait % | VALU insts | LDS bank-conflict cyc |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 702 | 12,588 | 2,646 | 76 | 220 | 94.7 | 1.56 | 367,081,425 | 20,746,240 |
| 3 | 78 | 20,869 | 3,581 | 348 | 180 | 92.6 | 2.90 | 862,311,219 | 76,168,960 |

- Under counter collection a pass takes longer than in the census (12.6 vs 9.86 ms at N=1, 20.9 vs 16.7 ms at N=3). The byte counts are not affected by that; the rates are lower bounds.
- **The real kernel waits 93–95% of its wave cycles, and issue waits are 1.6–2.9%.** The isolated phases (section 3) said the same.
- **From N=1 to N=3 the reads grow by 935 MiB per pass and the writes by 272 MiB.** Of the writes, 120 MB is the GDN snapshots (section 3). VALU instructions grow ×2.35 and LDS bank-conflict cycles ×3.67.

### 6.2 Thread trace

- The first traces (`win1`, `win3`) could not be line-mapped: the `-g` build of decode_window allocates registers differently from the embedded object.
- I re-traced with the `-g` object loaded as the kernel (`MAAVO_CODE_decode_window=R/co/dw_g.co`; analysis `R/real/att/win{1,3}g.analysis.txt`). Each trace covers one WG (CU 1, SIMD 0) over passes 1–2.

| | N=1 | N=3 |
|---|--:|--:|
| cycles per instruction | 15.40 | 17.35 |
| vm wait | 62.5% | 69.7% |
| grid barrier (`gsync_new`) | 19.7% | 12.5% |
| `s_barrier` class (includes the one inside `gsync_new`) | 18.7% | 13.1% |
| VALU | 5.6% | 6.5% |
| scratch load + store | 0.0% | 0.0% (85,741 cycles) |
| top region | `gemv_wg2` 43.2% | `gemv_wg2` 69.3% |
| 2nd region | `gsync_new` 19.7% | `gsync_new` 12.5% |
| 3rd region | `gemv_pipe` 17.9% (gate/up, pipelined at N≤2) | `moe_dn_run` 7.4% |

Top source lines at N=3 (vm waits unless noted):
- `gemv_v2.h:195`, the IQ4_XS unpack in the gate/up loop, waiting on the weight load: 25.8%;
- `gemv_v2.h:442`, the dense dot loop: 11.1% (+1.3% vm+lgkm);
- `window_common.h:197`, the grid barrier `s_barrier`: 7.5%; `:192`, its lgkm wait: 4.4%;
- `gemv_common.h:95` and `:181`: 6.1% and 4.5%;
- `moe_dn_run`'s workgroup barrier: 3.7%, and the combine read `window_common.h:2700`: 2.6%.

At N=1 the top lines are the pipelined gate/up wait (`gemv_v2.h:0`, 16.1%), the dense loop `:442` (13.3%) and the grid barrier (12.3% + 6.4%).

**Reading.**
- The real pass confirms the isolated-phase picture: memory waits in non-overlapped GEMV loops, plus grid barriers.
- At N=3 the non-pipelined gate/up weight wait is the largest single line. Yet the pipelined gate/up (D6 probe, design section 3.1) did not help in a solo build. That points to union bytes and occupancy, not the loop structure, as the MoE limit at N=3.

## 7. Kernel gaps in the speculative loop

Command:

```
scripts/gpu_run.sh scripts/bench/m714_gap.sh build_m714 R/gap
python3 scripts/bench/m714_gap.py R/gap/gap --rounds-csv R/gap/rounds.csv
```

The run is `maavo-long --mode quick`: chat_1 plain and spec-adaptive, a warm-up run and one timed run each, 128 tokens; then the 4K depth prompt, plain and spec-adaptive, one run each.
- Load: 3.86 at the start and 4.51 at the end.
- The trace has 33,802 kernel dispatches, 176,914 HIP calls and 1,687 copies (`R/gap/gap/*.csv`). The full output is `R/gap/gap_analysis.txt`; per-round rows are in `R/gap/rounds.csv`.
- The decode kernels run on queue 5, the cache thread's copy kernels on queue 4. "Idle" means nothing executes on the decode queue and no device copy runs.

Medians per round:

| segment | rounds | window kernel | wall µs | window µs | MTP µs | idle µs (p10 / p90) | idle share of wall |
|---|--:|---|--:|--:|--:|--:|--:|
| chat_1 plain, timed run | 126 | ns1 | 9,248.6 | 9,098.7 | — | 134.9 (124.5 / 229.0) | 1.7% |
| chat_1 spec, timed run | 52 | ns2 | 12,858.0 | 11,915.2 | 632.7 | 274.8 (264.9 / 400.3) | 2.8% (all 74 rounds) |
| | 11 | ns3 | 16,352.4 | 15,143.2 | 1,249.1 | 281.3 (237.1 / 363.5) | |
| | 11 | ns4 | 18,768.2 | 17,588.5 | 906.1 | 251.3 (222.1 / 305.9) | |
| 4K plain (first run after prefill) | 126 | n1 | 11,197.6 | 9,837.3 | — | 1,330.2 (180.8 / 1,605.4) | 9.9% |
| 4K spec | 73 | n2 | 14,453.5 | 13,118.0 | 718.7 | 386.1 (278.2 / 1,808.5) | 5.9% (all 77 rounds) |
| chat_1 plain, warm-up run | 126 | ns1 | 10,742.3 | 9,348.0 | — | 1,404.2 (743.0 / 1,535.6) | 11.8% |

What fills one typical gap: spec round 37 of the chat_1 timed run, ns2, idle 265 µs. Times are from the window start:

| µs | event |
|--:|---|
| 0.0 – 11,895.2 | decode_window_ns2 |
| 11,931.8 – 11,946.6 | three `__amd_rocclr_copyBuffer` kernels on queue 1 (the D2H copies of token / ctl / route log) |
| 11,954.0 | `hipStreamSynchronize` returns (59 µs after the window ended) |
| 11,959 – 11,972 | host: `hipMemcpyAsync` ×5, `hipModuleLaunchCooperativeKernel` (MTP draft) |
| 12,025.3 – 12,657.4 | decode_mtp (starts 61 µs after its launch call) |
| 12,692.8 – 12,710.0 | four copy kernels (D2H of the draft) |
| 12,717.5 | `hipStreamSynchronize` returns (60 µs after the MTP ended) |
| 12,721 – 12,735 | host: copies, launch of the next window |
| 12,798.2 | the next window starts (63 µs after its launch call) |

- **Per spec round the GPU idles about 265–280 µs (2.1–2.8% of the round).** It is two host round trips, each about 60 µs from kernel end to host wake-up (including the copy kernels) plus about 60–70 µs from the cooperative launch call to kernel start. The host code between calls is 10–15 µs per gap.
- **Plain decode at short context idles 135 µs per token (1.7%).**
- **The first decode run after a new prompt (warm-up runs, and the 4K run that follows its prefill) idles 1.3–1.4 ms per token, 10–12%.**
  - Most of it is host code between HIP calls (107 ms over 126 rounds in the 4K plain run), not HIP calls.
  - The cache-thread queue is busy 34.5 ms in that segment against 7 ms in the timed chat_1 plain run.
  - I did not attribute the host code further. A CPU profiler (`perf`) or host-side stamps would be needed.
- The tracer adds its own per-dispatch cost (completion signals and API interception), so these idle times are upper bounds for an untraced run.

## 8. Open points

1. **The load rule cannot be met by these batches, and the load is mostly the batch itself.**
   - Every timing batch in this task went above 3 (max 4.03–5.82), including batches that started at 2.4–2.5 after `m714_loadwait.sh` had waited for the load to drop.
   - `R/ab/load_samples.txt` (5 s samples of runnable and uninterruptible tasks per command) shows the cause during my own ab.py rounds (e.g. 08:02–08:04):
     - 1–5 `maavo-run` threads in R or D state;
     - `btrfs-endio` and `kblockd` kworkers, i.e. the model file being read at each engine open;
     - and once `kswapd0`.
   - The 1-minute load goes 2.38 → 5.24 in 90 s with no other agent's job in the samples. ab.py opens the engine once per variant per round, so the batch raises its own load.
   - The A-vs-A CIs (section 5.1) stay at 0.03–0.06 ms under that load, so the timing does not look systematically disturbed (the second A-vs-A, max load 3.57, has similar CIs). The exception is one outlier: conv batch round 1, B at N=1 = 13.964 ms, right after the load peak of 5.82 (section 5.3).
   - Possible fixes: keep one engine open per variant for the whole batch; count only foreign runnable tasks (exclude the batch's own PIDs and the kworkers they cause); or raise the threshold for the engine-open phase.
   - **Until a decision is made, every timing result in this task is marked INVALID**, and none should be used as keep evidence.
2. maavo-server instances started by other agents' benchmarks (`agent_replay.sh`) run under the lock. They show up in load samples taken while another agent holds the lock.
3. **The phase_bench gain overstates the real-pass gain** (D1: −0.63 ms predicted vs −0.29 ms measured at N=3). phase_bench is good for ranking and direction; keep decisions need ab.py.
4. Build trees left in the worktree: `build_m714` (embedded objects, phase_bench) and `build_m714b` (`MAAVO_PB_WGS` support). Code objects and raw results are under `R/co`, `R/pb`, `R/ab`, `R/real`, `R/gap`. The raw ATT files (`.att`, the decoder JSON, the code-object dumps) were deleted after analysis. The per-instruction stats CSVs and the `*.analysis.txt` files are kept.
