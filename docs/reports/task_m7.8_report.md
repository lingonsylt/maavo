# Task M7.8 report: per-phase fixed costs off the critical path

Result: two changes kept, both bit-exact against HEAD. Saving is 0.38 to 0.94 ms per pass depending on N (table 3). Everything else I tried was negative or inside the noise and has been reverted (section 5).

Tree: HEAD `8be9579` plus the uncommitted working tree. Build dir `build_m78`. Model UD-IQ4_XS, MTP file as in `scripts/bench/m78_run.sh`. Nothing was committed and `docs/archive/MASTER_PLAN.md` was not touched.

## 1. Census

Method: `maavo-long --mode passes --prof --lens 4096 --ns 1,3 --runs 2 --n 128 --warm 32 --ctx 8192`. The per-WG timeline (`wg_timeline_us`) is aggregated per phase class over all 60 WGs and all stamped passes. Column "critical path" is (work max + barrier release) x count. This is the slowest-WG path, not a sum of means. The stamped census (HEAD logic plus 4 extra `s_memtime`-style stamps) is `bench/results/m7.8/census_st.log`. The final-build census is `census_final.log`. The tables are `table_head.md` and `table_final.md` (made with `scripts/bench/m78_table.py`). The stamps cost a little themselves, so the HEAD critical-path sum is slightly inflated.

Barrier: 0.49 us release latency per phase, about 286 us per pass (N=1 and N=3, consistent with M3.7). The barrier count is the same before and after.

Fixed cost per phase, critical WG, N=1, 4K. This is the time before the phase's real work starts, from the stamps:

| phase class | count/pass | fixed cost per phase (us) | what it is | total us/pass |
|---|---:|---:|---|---:|
| barrier release (all phases) | about 577 | 0.49 | gsync_new | about 286 |
| LDS table init (IQ tables) | 0 | 0 | `LDS_BYTES = 0` for IQ4_XS/Q4_K/Q5_K, nothing to init | 0 |
| prep streams (A0) | 80 + 1 | 7.3 to 8.4 | stream load 3.1 to 3.4, block sum 0.5, quantize about 3.5 to 4.0, stores and barrier about 1.3 | about 680 (HEAD) |
| descriptor plan (job plan) | about 200 | 0.5 to 1.1 | slot0 to slot1, e.g. hc down 1.09, router 1.27, ssm_out 1.91, qsa o 3.09, head output 2.04 | about 250 |
| activation staging (stage_x) | about 190 | 1.3 to 1.55 | slot1 to slot2: hc down 1.31, ssm_out 1.52, qsa o 1.54, GU 1.55 | about 280 |
| MoE union build | 40 + 40 + 40 | GU 3.28, GQ 1.82, DN 1.43 | slot3, rebuilt from scratch in GU, GQ and DN | 40 x 6.53 = 261 (HEAD) |
| expert dispatch (T phase, expert pointers) | 40 | 7.3 (slot1 is the shared gate/up GEMV wait) | not separable from the shared GEMV | not hoisted |
| phase ramp (cold first tile) | about 400 | about 6 (first tile 8.8 vs second 2.2 for hc up) | instruction-latency-bound, not I-cache (a hot repeat still costs about 6 us) | not hoisted |
| arrival lag (last minus first WG) | about 577 | 0.1 to 10 per class | summed over classes at N=3: 2.84 ms per pass HEAD (stamped), 2.39 ms final | see logs |

N=3 per-phase fixed costs are 1.2 to 2.5x the N=1 ones for A0 (10.4 to 11.0 us) and about equal for the descriptor/stage/union parts (slot deltas 0.7 to 2.3 us; the GU union build is 4.95 us and DN 2.20 us).

Critical path per pass before and after (sum over classes of (work max + barrier) x count):

| N | HEAD (stamped) us | final us | delta |
|---|---:|---:|---:|
| 1 | 10728 | 9859 | -869 |
| 3 | 17312 | 16686 | -626 |

The deltas are larger than the interleaved A/B in section 3 because the stamped HEAD build carries the stamp overhead. Use section 3 for the real savings.

Per-class view, final build, N=1 (full tables N=1 and N=3 in `table_head.md` / `table_final.md`): prep streams 232 + 186 us (HEAD 363 + 317), moe quantize hidden 89 us (HEAD 166), moe down+combine 746 us (HEAD 919). These are the classes that changed.

## 2. Changes kept

1. `M78_A0SPLIT=1` (default). The A0 quantization is instruction-latency-bound (about 1400 dependent VALU and cross-lane instructions, about 3.5 us), and only 4 x ntok WGs did it. It is now split across `4 x ntok x AP` WGs (AP = 4 at NT <= 3, else 2). Each WG loads the stream and computes the identical sum of squares, then quantizes and stores only its own blocks. Only part 0 writes the scale. Every element is written by exactly one WG, so the result is bit-exact. Code: `a0_unit_split<NB>` in `window_common.h`, A0 case in `decode_window.hip`.
2. `M78_UNION=3` (default). GQ and DN no longer call `build_union` again. The union state (`s_U`, `s_umap`, `s_umask`, `s_uid`, `s_eptr`) lives in LDS and persists across phases within a WG, so the GU build is still valid. Bit 0 skips it in GQ, bit 1 in DN. Setting `M78_UNION=0` restores HEAD behaviour.

Supporting (diagnostic, default off): `M78_STAMP` (0 by default) with `ST78(i)` stamps, `kProf78` words in `window_params.h`, `wg_stamp78_us` in `engine.h`/`engine.cpp`, and the WGC/WG78 aggregation in `maavo-long --prof` (`src/tools/long/main.cpp`). With `M78_STAMP=0` the stamps compile to nothing.

Static resources (all instantiations not yet collected, see open items): VGPR 256 for all. LDS 31472 B, same as HEAD. Scratch bytes per lane, final vs HEAD: n1 712 vs 696, n3 852 vs 824, ns1 240 vs 200.

## 3. Before / after, ms per pass

Interleaved A/B, same session, HEAD code object (built from `git archive HEAD`, loaded via `MAAVO_CODE_decode_window`) against the final embedded kernel, 3 processes each, median of medians. `bench/results/m7.8/ab_final.txt` / `.json`, tool `scripts/bench/m78_ab.py`.

| depth | N | HEAD | M7.8 | delta |
|---|---|---:|---:|---:|
| 4K | 1 | 10.282 | 9.896 | -0.383 |
| 4K | 2 | 13.934 | 13.411 | -0.524 |
| 4K | 3 | 17.248 | 16.701 | -0.541 |
| 4K | 4 | 19.721 | 18.782 | -0.943 |
| 32K | 1 | 10.612 | 10.209 | -0.403 |
| 32K | 2 | 14.405 | 13.905 | -0.500 |
| 32K | 3 | 17.930 | 17.373 | -0.557 |
| 32K | 4 | 20.639 | 19.716 | -0.899 |

The 4K N=4 M7.8 range was 18.751..20.596; the 20.596 is one outlier run and the median is 18.782. The N=1 and N=3 savings (>= 0.3 ms, the keep criterion) are met at both depths.

Component A/B (ms per pass, N=1 / N=3, vs the same-session reference):

| variant | N=1 | N=3 |
|---|---:|---:|
| A0 split alone vs HEAD | -0.152 | -0.366 |
| union skip alone (both phases, before the A0 split) | +0.175 | -0.117 |
| GQ-only union skip, with A0 split | -0.161 | -0.029 |
| DN-only union skip, with A0 split | -0.166 | +0.047 |
| A0 split + union 3 vs A0 split alone | -0.239 | -0.042 |

Union skip alone at N=1 was positive because scratch rose to 840 B/lane (register allocation noise of about +/-0.2 ms between builds). It is kept because with the A0 split it is negative at N=1 and about neutral at N=3, and the full change beats HEAD at every N and depth.

## 4. quick.sh and correctness

`scripts/bench/quick.sh build_m78 m78` (log `bench/results/quick/m78/run.log`), max_ctx 33040, 2 runs, 256 new tokens:

| prompt | plain tok/s | spec tok/s | speedup | tok/round | exact |
|---|---:|---:|---:|---:|---|
| chat_1 | 106.18 | 138.26 | 1.302x | 1.962 | yes |
| code_1 | 105.64 | 122.10 | 1.156x | 2.032 | yes |
| math_1 | 106.53 | 169.04 | 1.587x | 3.018 | yes |
| median | 106.18 | 138.26 | 1.302x | | |

Prefill L=16384 2976.7 tok/s (2 runs), L=32768 3017.7 tok/s (1 run). Decode at depth 32768: plain 86.52, spec 116.51 tok/s (1.347x). All exactness checks passed (spec == plain, restored depth runs == first run).
Reference from M7.7: plain 101.73, spec 135.13 tok/s. I did not run a HEAD `quick.sh` in this task, so the plain/spec delta against M7.7 comes from a different session; the section 3 A/B is the controlled comparison.

Correctness:
- Logit hash (`maavo-run --hash-logits`, replay positions 0..83, `scripts/bench/m78_hash.sh`): final default equals HEAD for chat_1 `5b976da7017bb9f0`, code_1 `ff28d659f8b13e12`, math_1 `0a8fc3e6633f3be6`, at N=1..4. The "mismatch" counts of code_1 (1) and math_1 (2) exist at HEAD too.
- KL gate (`maavo-run --kl-base bench/results/m2.3/ref-f32/base.kld`, `bench/results/m7.8/kl.log`): mean KLD 0.012322, top-1 97.5769 % over 20470 positions. Limit 0.021615 / 96.590 %. Equals HEAD.
- `ctest -L full` in chunks: chunk 1 (gemv, moe, ops, forward, persistent, window, prefill, sampling, backend) 9/9 passed, 87.6 s. Chunk 2 (spec, cache, spec_sampling) 3/3 passed, 773 s. CPU tests (unit_tests, tokenizer_parity, chat_template_parity, schema_validation, server_api, sampling_cpu) 6/6 passed. Logs `ctest_chunk1.log`, `ctest_chunk2.log`, `ctest_cpu.log`.

## 5. Tried and not kept

All numbers ms per pass, N=1 / N=3, versus the same-session reference (positive is slower).

| change | N=1 | N=3 | why dropped |
|---|---:|---:|---|
| `M78_A0NORM`: norm weights loaded up front in `a0_unit` | -0.114 | -0.037 | below 0.3 ms |
| `M78_WARM` bit 1 / bits 1+2: L2 warm-up of descriptors, expert table, hc norm from idle WGs | +0.03 to +0.07 | same range | no gain |
| `M36_PREFETCH=2` / `3` / `31` with the A0 split | +0.12 / +0.20 / +0.97 | +0.35 / +0.41 / +2.41 | slower |
| `M78_STAGE`: batched-load stage_x | +3.0 (scratch 1048 B/lane) | +0.67 | register spill |
| `M36_GDN_MINN=1` (register-resident GDN at N=1) | -0.111 (scratch 1272) | not additive | below 0.3 ms |
| A0 executed twice (diagnostic, hot repeat) | n/a | n/a | showed the cost is instruction latency (about 6 us hot), not a cold I-cache |

These code paths and their switches were removed from the tree (WARM, A0NORM, STAGE, DIAG_A0TWICE). The `M36_*` ones were not touched by me.

## 6. Open items

- hc up GEMV: 64 tiles on 60 WGs, so 4 WGs do two tiles. The first tile costs 8.8 us (cold ramp), the second 2.2 us. About 2 us per hc-up phase (about 160 us per pass at N=1) is imbalance. Needs a 60-tile layout or finer tiles.
- stage_x and the descriptor plan (1.1 to 3.1 us each, about 530 us per pass at N=1) are still on the critical path. A second job in a phase re-stages the same activations.
- The GU union build (3.3 us, 131 us per pass) is not hoisted. A T-phase early expert-pointer snapshot could overlap it.
- The cold ramp of about 6 us per phase (instruction-latency-bound dependent chains) is untouched.
- Not measured here: int8 KV, N=1..4 on the short-context (`ns`) kernels (only their static scratch for n1/n3/ns1 was recorded), scratch bytes for all 8 instantiations, a HEAD `quick.sh` run.
- The census tool change handles the split-K inner barrier by inserting MARK0 before W_Q5. Rows with zero or invalid stamps are skipped, so the "sum" rows are critical-path approximations.

## 7. Files

Changed: `src/kernels/hip/window_common.h`, `src/kernels/hip/decode_window.hip`, `src/kernels/hip/window_params.h`, `src/engine/engine.h`, `src/engine/engine.cpp`, `src/tools/long/main.cpp`.
New: `scripts/bench/m78_ab.py`, `scripts/bench/m78_hash.sh`, `scripts/bench/m78_run.sh`, `scripts/bench/m78_table.py`, `docs/reports/task_m7.8_report.md`, results in `bench/results/m7.8/`.
Not committed. Scratch build dirs: `build_m78` (final tree, can stay); `build_m78_st` was removed.
