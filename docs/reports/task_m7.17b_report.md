# Task M7.17b: lean M7.17 commit (report)

Raw data: `bench/results/m7.17b/` (`R/` below).

## 1. What was removed and what was kept

Applied `docs/reports/task_m7.17_full.patch`, then removed the parts excluded from the final change. Nothing was measured for speed in this task.

**Kept**
- D1, the register-resident GDN conv epilogue: `EpConvN::store_all` (`window_common.h`) and its use in `gemv_wg2` / `gemv_pipe` (`gemv_v2.h`, `M717_CONVREG`, default 0, N >= 2 only).
- `src/kernels/hip/decode_window_spec.hip`: `decode_window.hip` with `M717_CONVREG=1`, holding only the N=2..4 kernels (`n2..n4`, `ns2..ns4`). It is in `MAAVO_HIP_KERNELS` (`cmake/maavo_gpu.cmake`).
- `Engine`: N=2..4 kernels come from `decode_window_spec.co`; `MAAVO_NO_SPEC_KERNELS=1` takes them from `decode_window.co` (A/B switch). The spec module's kv-guard is pushed and polled. The IQ3 code object has no spec variant.
- The M7.14 phase_bench harness: MoE modes in cache mode (`rmap`), `PB_GDN`, `MAAVO_PB_WGS`.
- `scripts/bench/m717_quick_ab.sh` and `m717_co.sh` (both still apply).

**Removed completely (no dead switches left)**
- The no-inline cheap check: `M717_NOINL*`, `m717_noinl`, `ph_dense_ni`, `ph_dense_dispatch`, `ph_gu_*`, `ph_dn_*` and their uses in `decode_window.hip` and `phase_bench.hip`.
- The split machinery: `MAAVO_SPEC_SPLIT`, `MAAVO_SPEC_WGS`, `MAAVO_SPEC_SEG_COOP`, `M717_SPLIT`, `M717_PIPE`, the `PIPE` template parameters in `window_common.h`, `PTokenW::ph_begin/ph_end` (the struct is back to `pad[3]`), segments and the `pad` start state, the class kernels `spec_qkvz / spec_dense / spec_dn`, the host segment loop and its state.
- `scripts/bench/m717_pb_screen.sh` and `m717_split_screen.sh` (used only for those).
- `decode_window.hip` is now HEAD plus one guard: `#ifndef M717_SPEC_ONLY` around `decode_window_n1` and `ns1` (the spec file defines it). `M717_KSET` is gone. Kernel order and text of all other kernels are unchanged.

## 2. ISA evidence (CPU only; method as in the M7.17 report: `kh.py`, per-kernel hash of the instructions, addresses and encodings stripped)

Code objects built with `scripts/bench/m717_co.sh` (same flags for all). HEAD = `git archive 323744f`.

**`decode_window.co`, this tree vs HEAD (`R/isa_dw.txt`): IDENTICAL for 8 of 8 kernels.**

| kernel | hash | instr |
|---|---|---|
| n1 / n2 / n3 / n4 | 7d19ffc5ad12 / 409cf1f4079c / 8cba592fbe81 / 426dfa8cb096 | 44929 / 67356 / 78231 / 74181 |
| ns1 / ns2 / ns3 / ns4 | c00f1d4d6009 / 65efbfa26f8c / aa85892fe824 / 2696ff5f21a0 | 45529 / 59110 / 70256 / 66485 |

The .co files are not byte-identical (the ELF differs outside the instructions, as in M7.17).

**D1 is in `decode_window_spec.co`.** Its N=2..4 kernels have fewer instructions than the HEAD kernels: n2 66885 vs 67356, n3 77550 vs 78231, n4 73236 vs 74181; ns2 58693 vs 59110, ns3 69530 vs 70256, ns4 65489 vs 66485. The spec `.co` has six kernels (no N=1).

**Spec kernels vs the M7.17 final build's (`R/isa_spec.txt`).** Compiling the full patch's `decode_window_spec.hip` as shipped (M717_SPLIT=1, segment code compiled in, dormant at the default `MAAVO_SPEC_SPLIT=0`) gives different N=2..4 kernels (e.g. n2 66997 instr, ours 66885). The difference is exactly the removed split/segment code: compiling the full patch with `-DM717_SPLIT=0` (everything else as in the final build) gives **IDENTICAL hashes for all six kernels** against this tree (`R/sp_full0.*`, same hashes as ours: n2 5ded57cd30c3, n3 746f4b6cf8c5, n4 b35fb5e09b8e, ns2 e294c6ace79c, ns3 e5e10c3cca44, ns4 42335890f314). The class kernels are gone from this build as intended. So the final build's N=2..4 kernels differ from ours only by the dormant segment code; the code that runs by default is the same.

## 3. Exactness

`scripts/bench/m78_hash.sh build_m717b default chat_1,code_1,math_1 1,2,3,4` (`R/hash_all.txt`, one lock hold, 3 passes of 12 runs):
- `run1` and `run2` (default, spec kernels): all 12 hashes identical between the two runs.
- `head` (`MAAVO_NO_SPEC_KERNELS=1`: the N>=2 kernels are the HEAD kernels, ISA-identical per section 2): identical to run1 and run2.
- Every N=1..4 gives the same hash per prompt: chat_1 `5b976da7017bb9f0` (0 mismatches), code_1 `ff28d659f8b13e12` (1), math_1 `c6fbb5f45337bad2` (2). These are the same values as `bench/results/m7.17/hash_final.txt` (M7.17 final build). No separate HEAD build was made; HEAD is represented by the HEAD-ISA kernels (`MAAVO_NO_SPEC_KERNELS=1`) and the M7.17 recorded hashes.
- No FAIL, no timeouts.

`maavo_gpu_tests window_matches_sequential,quick_spec_exact,cache_spec_exact` (`R/gpu_tests.txt`): 3 ran, 0 failed (window_matches_sequential 24/24 rows bit-identical; quick spec 202 rounds, 0 mismatching runs; cache + speculation 403 rounds, 0 mismatching runs).

`ctest -L quick` once (`R/ctest_quick.txt`): 100% passed, 7 of 7.

## 4. Commands (quiet machine; not run here)

Speed A/B, A = HEAD kernels, B = spec kernels, 6 rounds, N 1..4, 4K (default `--lens`):
```
scripts/gpu_run.sh scripts/bench/ab.py --bin build_m717b/maavo-long --rounds 6 --ns 1,2,3,4 --out bench/results/m7.17b/ab.json A=default+MAAVO_NO_SPEC_KERNELS=1 B=default
```
End-to-end, interleaved `maavo-long --mode quick` (one lock hold, order given by the third argument; `RUNS` / `N` environment, default 1 / 128; 4K prefill and depth):
```
scripts/gpu_run.sh scripts/bench/m717_quick_ab.sh build_m717b m717b "A B B A"
```
(A = `MAAVO_NO_SPEC_KERNELS=1`, B = default; outputs in `bench/results/quick/m717b_<A|B>_*`.) Use `RUNS=2 N=128` for the report-grade form.

## 5. Changed files (uncommitted)

- `cmake/maavo_gpu.cmake` (+decode_window_spec)
- `src/engine/engine.cpp` (spec module, kv-guard, phase_bench cache mode, `MAAVO_PB_WGS`)
- `src/kernels/hip/decode_window.hip` (SPEC_ONLY guard only)
- `src/kernels/hip/decode_window_spec.hip` (new)
- `src/kernels/hip/gemv_v2.h`, `window_common.h` (D1)
- `src/kernels/hip/phase_bench.hip`, `window_params.h` (M7.14 harness: `PB_GDN`, `rmap`)
- `scripts/bench/m717_co.sh`, `m717_quick_ab.sh` (new)
- `docs/reports/task_m7.17b_report.md` (this file)

No Windows or platform-layer files touched. Build: `build_m717b`.
