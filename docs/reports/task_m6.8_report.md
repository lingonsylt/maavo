# Task M6.8 report: non-GEMM prefill phases
## Integrated release build on 65b9474, 2026-12-18

The original work on 6b58328 is preserved below. These are the acceptance runs with M6.7 enabled in both arms and M6.11 recovery intact. Evidence lives in `bench/results/m6.8/integrated/`.

| Prefill | Pairs | Start load | Mean B − A (ms) | Change | 95% CI (ms) |
|---|---:|---:|---:|---:|---:|
| 4096 | 8 | 2.88 | −50.68 | −5.596% | [−51.99, −49.37] |
| 16384 | 6 | 1.96 | −248.62 | −6.502% | [−250.95, −246.30] |
| 32768 | 4 | 2.97 | −511.79 | −6.564% | [−518.74, −504.84] |
| 8192 at 49152 | 5 | 2.95 | −138.39 | −6.530% | [−140.92, −135.86] |
| 300 at 32768 | 10 | 2.95 | −2.87 | −2.601% | [−4.71, −1.04] |

One GPU lock hold, paired in-process ABBA with `MAAVO_PF_M68:0:1` and the default M6.7 settings. See `current_*.log`, `*.samples` and `timing.log`. Load rose above 3 during the run. No competing builds or engine processes were observed and artifact hashes stayed unchanged. Retain all four optimizations by default.

CTest passed 15/15 and 5/5 in `ctest1.log` and `ctest2.log`. The two focused kernel tests passed. The 16K F16, 16K int8, 300-token and repeated 16K comparisons had byte-identical dumps and token sidecars (`dumps.sha256`, `cmp*.log`). Prefix replay matched 5/5 and retrieval found 6/6 needles. Mean KLD was 0.012239 with 97.6063% top-1 agreement over 20470 positions.

## Original study

Model UD-IQ4_XS, expert cache mode, chunk 4096, RX 7800 XT (gfx1101). Build `build_m68` (uncommitted tree on 6b58328). Every number below comes from a log in
`bench/results/m6.8/` or from a `maavo_gpu_tests` / ctest run quoted here.

## Original measurements before integration with M6.7

Four new modes, all **bit-identical** to the kernels they replace and all **on by default**. `MAAVO_PF_M68=0` turns all four off; each also has its own switch.

| switch | what | 16K phase, A to B (ms) |
|---|---|---|
| `MAAVO_PF_ATTNP` | `pf_qsa_attn_q2p` / `q2p8`: QSA pair attention with software-pipelined K loads and 6 KB less LDS (3 blocks per WGP instead of 2) | qsa attn 418.1 to 289.5 |
| `MAAVO_PF_ROUTER` (+ `MAAVO_PF_RTM`) | fused router GEMM + softmax + top-8 + shared gate (`pf_router_topk32` / `topk16`); expert-sliced `pf_router_lg16` + `pf_route_w` for short chunks | moe router + route + sort 204.6 to 86.1 (with SORT2) |
| `MAAVO_PF_SORT2` | bucketed expert sort: per-block LDS histogram, one prefix block, stable ballot multisplit scatter (no memset, no global atomics on the hot path) | (in the row above) |
| `MAAVO_PF_CONVN` | `pf_gdn_convn`: GDN causal conv with the q / k L2 norm fused (drops `pf_gdn_norm` and one round trip of q, k) | gdn conv+norm 99.5 to 73.9 |

Paired A/B, `--prefill-ab MAAVO_PF_M68:0:1` (A = off, B = on); every CI excludes zero in the favourable direction, no case is slower:

| case | A median ms | B median ms | mean B - A | 95 % CI | pairs | start load (1 min) |
|---|---|---|---|---|---|---|
| 4096 cold | 990.4 | 940.3 | -49.92 ms (-5.044 %) | [-51.43, -48.42] | 8 | 2.98 |
| 16384 cold | 4168.8 | 3915.5 | -245.43 ms (-5.896 %) | [-252.00, -238.86] | 6 | 2.99 |
| 32768 cold | 8484.1 | 7972.8 | -507.16 ms (-5.985 %) | [-523.22, -491.09] | 4 | 2.98 |
| 8192 at 49,152 (incremental) | 2280.4 | 2143.0 | -136.93 ms (-6.006 %) | [-138.80, -135.06] | 5 | 2.98 |
| 300 at 32,768 (agent turn) | 120.8 | 117.0 | -3.41 ms (-2.803 %) | [-4.89, -1.93] | 10 | 2.97 |

Per-switch, 16384 cold (`--prefill-ab MAAVO_PF_<X>:0:1`, the other three modes on in both arms):

| switch | mean B - A | 95 % CI | pairs | start load |
|---|---|---|---|---|
| ATTNP | -114.49 ms (-2.829 %) | [-119.68, -109.31] | 6 | 2.93 |
| ROUTER | -75.46 ms (-1.886 %) | [-77.62, -73.29] | 6 | 2.85 |
| SORT2 | -31.17 ms (-0.787 %) | [-35.40, -26.93] | 6 | 2.97 |
| CONVN | -27.14 ms (-0.687 %) | [-32.62, -21.66] | 6 | 2.97 |

The four per-switch means add up to -248.26 ms, against -245.43 ms for all four together.

Load: every batch started below 3 (the values above, from `uptime` in each log). The batches' own threads and a steady background load (a browser process at about 0.5 core)
raised the 1-minute average to 3.0-3.4 by the end of most batches; per the 2026-12-17 02:05 refinement this counts as valid. The logs show both values.

## Profile findings (before the changes)

Kernel trace at 16K cold (`kt_base/`, rocprofv3 `--kernel-trace --stats`, one 16K run, per call at T = 4096; this run was at load 4.7 and is used for shares only, not timing):

| kernel | calls | avg µs | total ms | note |
|---|---|---|---|---|
| `pf_qsa_attn_q2s` | 50 | 8246.2 | 412.3 | 2 groups per call |
| `pf_gemm_q8_0n_skx` (hc down) | 401 | 633.8 | 254.2 | M6.7's GEMM main loop |
| `pf_combine_norm` | 390 | 591.7 | 230.7 | at the DRAM floor already |
| `pf_hc_upmix_q6_k` | 400 | 508.1 | 203.2 | |
| `pf_sgemm_f32v` (router) | 200 | 642.9 | 128.6 | |
| `pf_gdn_conv` | 150 | 437.3 | 65.6 | |
| `pf_route` | 200 | 193.1 | 38.6 | |
| `pf_sort_scatter` | 200 | 182.7 | 36.5 | |
| `pf_gdn_norm` | 150 | 230.4 | 34.6 | |

Short turn, 300 tokens at 32K (`kt_short300/`): router GEMM 91.5 µs, route 27.2 µs, scatter 17.7 µs, conv 27.7 µs + norm 17.2 µs per layer; attention 709.3 µs per call.

Findings, by phase:

- **QSA attention** (counters on `pf_qsa_attn_q2s`, `prefill_perf_qsa`, `pmc_qsa/`): SQ_WAIT_ANY 1.08e10 of SQ_WAVE_CYCLES 1.279e10 (waves wait 84 % of their life),
  SQ_WAIT_INST_LDS 4.90e8, SQC_LDS_BANK_CONFLICT 9.14e7, 145.2 M LDS and 530.4 M VALU instructions. The ISA shows why: the compiler serialises every K fragment of the
  16-step S = QKᵀ loop (`global_load_b128` ×2, `s_waitcnt vmcnt(0)`, WMMA), and each of the 4 V passes (4 loads, `vmcnt(0)`). A 16-cell chunk waits for about 20 memory round
  trips one after another, with 4 waves per SIMD to hide them. LDS (44,304 B per block: Qs 8,448, Vᵀ 24,576, P 6,144, ubs 4,104, m/l 1,024) allows only 2 blocks per WGP,
  while the 254 VGPRs would allow 6 waves per SIMD (3 blocks).
- **MoE router** (`pf_sgemm_f32v` + `pf_route`): the F32 GEMM over 256 experts re-reads A per 64-expert column tile and writes 4 MB of logits per 4096 tokens, which
  `pf_route` reads back with one block per token. A first fused version was LDS-bound (removing its FMAs halved the time): the fix was K tiles of 16, a two-pass logit staging
  (19 KB LDS) and wave-uniform A rows (scalar loads). At short T the GEMM is load-latency bound (few blocks); slicing the experts over 4 blocks fixes that.
- **Sort**: `pf_sort_scatter` (183 µs at T = 4096) is one block doing global atomics per pair, plus a memset and a count kernel.
- **GDN conv + norm**: `pf_gdn_conv` is at the DRAM floor; `pf_gdn_norm` re-reads and re-writes q and k (230 µs). The norm can run inside the conv's blocks that own the q / k
  heads.
- **hc ops** (691.2 ms in the M6.5 ceiling, 567.2 ms in this batch's A arm): synthetic `pf_gemm_q8_0n_skx` at T = 4096 takes 0.529 ms at N = 260, 0.512 at N = 256 and 0.410
  at N = 128 (`MAAVO_PF_EXP_HC` experiment in `prefill_m68_identity`). The cost is the GEMM main loop streaming A, not the extra 4-column tile; that loop is M6.7's domain
  (`prefill_gemm.hip`), so hc ops is left to M6.7. `pf_combine_norm` runs at the DRAM floor. Fusing `moe_combine` into `combine_norm` was rejected without building it: the
  134 MB `ypair` buffer does not fit in the MALL, so the fused kernel reads the same bytes.

## What was kept

### `MAAVO_PF_ATTNP`: pipelined, LDS-lean pair attention

`pf_qsa_attn_q2p` (F16 KV) and `pf_qsa_attn_q2p8` (int8 KV), selected in `qsa_layer` by the cache type, replacing `pf_qsa_attn_q2s` where `MAAVO_PF_ATTNS` is on.

- K fragment kk + 1 is loaded before the WMMA of fragment kk, and `__builtin_amdgcn_sched_barrier(0)` stops the scheduler from sinking the load back to its use. The ISA then
  keeps 2 to 3 fragments in flight (`s_waitcnt vmcnt(4)` instead of `vmcnt(0)`).
- P lives in rows 0..15 of the wave's Vᵀ tile (same pitch 24) instead of its own 6 KB tile: 38,160 B LDS per block, 3 blocks per WGP (6 waves per SIMD, which the 239-243
  VGPRs also allow). Within a wave LDS operations execute in issue order, so the Vᵀ writes after the P read and the next chunk's P writes after the last Vᵀ read are safe;
  `asm volatile("" ::: "memory")` keeps the compiler from reordering them.
- The KV type is a template parameter (no runtime `kv_i8` branches in the loops).
- Same arithmetic in the same order as q2s.

`prefill_perf_qsa` (T = 4096 at pos0 12288, synthetic selection, best of 10, final build):

| kernel | F16 KV ms | int8 KV ms |
|---|---|---|
| `pf_qsa_attn_q2` (M6.4) | 14.743 | |
| `pf_qsa_attn_q2s` (M6.5) | 10.936 / 11.049 | 13.110 / 13.096 |
| `pf_qsa_attn_q2p` / `q2p8` | 7.910 / 7.951 | 10.391 / 10.308 |

Steps on the way (same test, earlier builds): the LDS cut alone (P in the Vᵀ tile) 10.268-10.600 ms; K prefetch without the scheduling barrier 9.018-9.317 ms (the compiler
still waited `vmcnt(0)` per fragment).

### `MAAVO_PF_ROUTER`: fused router

- `pf_router_topk32` / `pf_router_topk16` (`router_gemm<TM, 16, 1>`): 256 threads, all 256 experts per block, TM tokens per block; W through transposed k-major LDS tiles
  with a register prefetch of the next tile; A rows wave-uniform (scalar loads); logits staged in LDS in passes of 16 tokens; one wave per token then replays `pf_route`
  exactly (max, exp, per-lane-group xor-tree sums in the same order, `p = e * (1 / sum)`, 8 argmax rounds with ties to the lower id, shared gate with the same F32 partials
  and the same double sum).
- `pf_router_lg16` + `pf_route_w` for short chunks: the GEMM sliced over 4 blocks of 64 experts (more blocks at small T), logits to global, then one wave per token for the
  tail.
- `MAAVO_PF_RTM` = 32 | 16 | 1 forces a variant; the default picks 32 at T ≥ 1536, 16 at T ≥ 900, else lg16 + route_w.

`prefill_m68_identity` with `MAAVO_PF_PERF=1` (final build, `m68_identity_perf.log`). Best of 10, old (`pf_sgemm_f32v` + `pf_route`) against new. In bold: the variant
the default picks at that T.

| T | old ms | topk32 | topk16 | lg16 + route_w |
|---|---|---|---|---|
| 300 | 0.123-0.124 | 0.179 | 0.164 | **0.100** |
| 600 | 0.193-0.195 | 0.241 | 0.222 | **0.178** |
| 1100 | 0.294-0.308 | 0.318 | **0.215** | 0.320 |
| 2000 | 0.462-0.544 | **0.273** | 0.365 | 0.504 |
| 4096 | 0.951-0.988 | **0.406** | 0.546 | 0.976 |

W has 40 duplicated row pairs, so the reference has exact logit ties (740 tied picks at T = 300, 9960 at T = 4096); ids, weights, shared gate and logits are bitwise equal.

### `MAAVO_PF_SORT2`: bucketed sort

`pf_sort_hist` (LDS histogram per 1024 pairs), `pf_sort_prefix2` (one block: per-block exclusive offsets, counts, offsets and the GEMM tile list as `pf_sort_prefix`),
`pf_sort_scatter2` (4 rounds of 256 pairs per block; rank inside a wave by an 8-bit ballot multisplit, across waves by per-wave counts in LDS). Stable, so `pair_tok` and
`slot_pos` are the same as the old sort's. Same run: T = 4096 0.228 to 0.027 ms, T = 300 0.040 to 0.024 ms, T = 37 0.028 to 0.025 ms.

### `MAAVO_PF_CONVN`: GDN conv with the q / k norm

`pf_gdn_convn`: the 16 blocks that own the q / k heads also L2-normalise them in registers (per-wave xor tree of v², 8 partials in LDS, head sum in the reference's order,
then `v * (1 / sqrtf(r / 128 + eps / 128)) * (1 / sqrtf(128))` as `pf_gdn_norm` computes it). Same run, T = 4096: 0.773 to 0.542 ms (conv + norm).

## What was rejected

| attempt | result | why rejected |
|---|---|---|
| attention: K in groups of 2 or 4, double-buffered, no scheduling barrier | 9.018-9.433 ms (q2s 10.85-11.0) | slower than one-fragment prefetch with the barrier (7.82-8.03) |
| attention: K groups of 2 / 4 with the barrier | 9.091-9.106 / 9.381-9.433 ms | more VGPRs (249 / 256), slower than 1 |
| attention: V pass pp + 1 double-buffered | 9.247-9.518 ms, spills 8 VGPRs | slower |
| attention: V pass pp + 1 loaded after pass pp's Vᵀ writes (one buffer, barrier) | 8.857-9.242 ms | slower than no V prefetch (b1 7.958-8.035 in the same runs) |
| attention: only V pass 0 loaded before the softmax | 9.044-9.104 ms | slower |
| router: first fused kernel (KT 64, one logit pass, 38 KB LDS) | 0.654 ms at T = 4096, slower than old at T = 300 | LDS-bound; replaced by the kept design |
| router: 8×8 register blocking (`router2`) | no gain over topk32 | removed |
| router: stride padding against L2 channel camping | no change | not the cause |
| hc: drop the 4-column third tile of hc down (N 260 to 256) | 0.529 to 0.512 ms synthetic | small; the main loop is M6.7's; left to M6.7 |
| `moe_combine` fused into `combine_norm` | not built | ypair (134 MB) does not fit the MALL, no byte saved |

All rejected variants were removed from the code.

## Updated ceiling rows

16384 cold, from `ab1_16k.log` (`ceil_16k_A.md`, `ceil_16k_B.md`, clock 2266 MHz busy median; floors as in M6.4/M6.5):

| phase group | A (M6.8 off) ms | B (M6.8 on) ms | floor ms | B efficiency |
|---|---|---|---|---|
| qsa attn | 418.1 | 289.5 | 74.1 | 26 % |
| moe router (+ route + sort) | 204.6 | 86.1 | 19.7 | 23 % |
| gdn conv+norm | 99.5 | 73.9 | 52.3 | 71 % |
| hc ops ×80 (+ attn-side combine_norm) | 567.2 | 573.4 | 228.7 | 40 % |
| combine (+norm, after the MoE) | 114.4 | 114.5 | 95.9 | 84 % |
| qsa score | 34.3 | 34.4 | 4.9 | 14 % |
| qsa topk | 31.1 | 31.3 | 4.4 | 14 % |
| ple | 24.8 | 24.7 | 9.9 | 40 % |
| **sum of phases** | 4101.1 | 3855.2 | 1677.6 | 44 % |

Host wall median 4168.8 to 3915.5 ms (3930.1 to 4184.4 tok/s); floor 9766 tok/s.

8192 at 49,152, from `ab1_incr49.log` (`ceil_incr_A.md`, `ceil_incr_B.md`, clock 2302 MHz):

| phase group | A ms | B ms | floor ms |
|---|---|---|---|
| qsa attn | 242.7 | 164.9 | 38.9 |
| moe router (+ route + sort) | 101.6 | 43.1 | 9.7 |
| gdn conv+norm | 49.8 | 36.9 | 26.1 |
| hc ops | 283.8 | 286.1 | 114.3 |
| qsa score | 92.1 | 92.7 | 15.8 |
| qsa topk | 60.8 | 61.2 | 14.2 |
| **sum of phases** | 2238.3 | 2102.0 | 856.4 |

The rows this task did not change (hc ops, combine, qsa score / topk, ple) move by under 7 ms between arms, within run-to-run spread of the profiled run.

## Original tests

These correctness runs used the original M6.8 build (logs in `bench/results/m6.8/`):

| check | how | result | log |
|---|---|---|---|
| Bit-identity, 16K, F16 KV | 16K dump (256 positions + greedy continuation) M6.8 on against `MAAVO_PF_M68=0` | KL 0, max \|logit diff\| 0, greedy identical over 256 | `cmp_m68_0.log` |
| Bit-identity, 16K, int8 KV | same, `--kv-int8 1` (runs `pf_qsa_attn_q2p8`) | KL 0, max \|logit diff\| 0, greedy identical over 256 | `cmp8.log` |
| Bit-identity, short (300 tokens, router lg16 path) | same, 300-token dump | KL 0, max \|logit diff\| 0, greedy identical over 256 | `cmp_short.log` |
| Determinism | two 16K dumps, M6.8 on | KL 0, max \|logit diff\| 0, identical | `cmp_ab.log` |
| KL gate | `m68_check.sh kl` (ctx 4096, `--kl-base`) | mean KLD 0.012239, top-1 97.6063 % (same as M6.6c) | `kl.log` |
| Needles | `m68_check.sh needle` (32K + 64K, depths 0.1 / 0.5 / 0.9; int8 KV by auto at ctx 65,872) | 6 of 6 found | `needle.log` |
| Prefix replay | `m68_check.sh prefix` (5 turns, reuse against full) | 5 of 5 turns identical, first-token max \|logit diff\| 0 | `prefix.log` |
| `prefill_split_identity` | `maavo_gpu_tests prefill_split_identity` | passed (0 differing logits in every cut) | run output, 92.6 s |
| Kernel identity | `prefill_m68_identity` (router at T 37 / 300 / 600 / 1100 / 2000 / 4096 with exact ties, sort at T 37 / 300 / 4096, conv+norm at T 3 / 300 / 4096); q2p / q2p8 against q2s in `prefill_qsa_attn_wmma_vs_fma` (pos0 3 / 5001-5003, F16 and int8) and `prefill_perf_qsa` (T 4096) | all bitwise identical | `m68_identity_perf.log` |
| `ctest -L quick` | | 7 of 7 passed (195.49 s) | `ctest_quick.log` |
| Full ctest (includes `gpu_spec`, `gpu_spec_sampling`) | | 20 of 20 passed | `ctest_full.log` |

## Changed files

- `src/kernels/hip/prefill_ops.hip`: router kernels (`router_gemm<TM, KT, EQ>`, `pf_router_topk32`, `pf_router_topk16`, `pf_router_lg16`, `pf_route_w`, `route_token`,
  DPP / permlanex16 helpers), sort kernels (`pf_sort_hist`, `pf_sort_prefix2`, `pf_sort_scatter2`), `pf_gdn_convn`, `qsa_attn_q2p<KV8>` with `pf_qsa_attn_q2p` /
  `pf_qsa_attn_q2p8`. Existing kernels unchanged (`pf_gdn_c1/c2/convstate` untouched).
- `src/engine/prefill.cpp`: switches `MAAVO_PF_M68`, `MAAVO_PF_ROUTER`, `MAAVO_PF_RTM`, `MAAVO_PF_SORT2`, `MAAVO_PF_CONVN`, `MAAVO_PF_ATTNP`; two sort scratch arrays
  in the MoE region; launch changes in `gdn_layer`, `moe_layer` and `qsa_layer` only; mode note extended.
- `tests/test_gpu_prefill.cpp`: new `prefill_m68_identity` (router, sort, conv+norm bitwise against the old kernels, with exact logit ties); q2p / q2p8 bitwise checks in
  `prefill_qsa_attn_wmma_vs_fma` and `prefill_perf_qsa` (plus int8 timing there).
- New scripts: `scripts/bench/m68_ab.sh` (A/B batch), `scripts/bench/m68_check.sh` (correctness batch), `scripts/bench/m68_kt.sh` (rocprofv3 kernel trace).

## Next steps (estimates, not measured)

1. **QSA attention** is still 3.9× its floor. Next levers: 32-cell chunks to halve the Q-fragment LDS reads per WMMA, packed (b32) Vᵀ writes, and fewer VGPRs for O
   (the 128-VGPR accumulator caps occupancy at 6 waves).
2. **qsa score / topk at depth** (154 ms per 8K at 49K, floor 30 ms) did not get attention here.
3. **hc ops**: the down GEMM main loop (M6.7).
