# Task M7.5: fast testing and benchmarking: report

Build: `build_m75`, `cmake --build build_m75 -j4`. All numbers below were measured on this machine (RX 7800 XT, 30 GB RAM) unless marked "not measured".

## Result in one table

| item | before | after |
|---|---|---|
| engine open (UD-IQ4_XS or IQ2 test model, with pinned expert store) | 90 to 108 s | 16 to 31 s (1.6 s when no store has to be pinned; quick bench open 31.2 s) |
| `gpu_forward` | 136 s | 32.2 s (ctest) |
| `gpu_spec` | 609 s | 189.2 s |
| `gpu_window` | 67 s | 19.6 s |
| `gpu_cache` | 305 s (measured with the open fixes already in; the original value was not recorded) | 325.9 s (no gain: five subtests open 2 to 4 engines each, by design) |
| `gpu_spec_sampling` | not recorded before | 196 s (derived: 711.3 s for the chunk minus gpu_spec and gpu_cache) |
| gemv / moe / ops / persistent / prefill / sampling / backend | not recorded before | 2.2 / 7.2 / 2.6 / 4.4 / 6.5 / 8.9 / 2.5 s |
| full ctest | not measured as one run before | 86.0 + 711.3 + 19.7 = 817 s (three chunks, each under 15 min of lock time); all 21 entries passed |
| `ctest -L quick` | none | 112.7 s (7 tests: 6 CPU + `gpu_quick`, 93.0 s of it GPU) |
| quick benchmark | none | 116 s wall (first version with the old open: 193 s) |

## 1. Engine open profile and what was changed

Timers (`MAAVO_OPEN_PROFILE=1`, `EngineStats::open_phases_ms`, `open_total_ms`) show that 90 to 100 of the 108 s were `hipHostMalloc` of the pinned expert store (256 experts x 41 layers),
not the copy or the GPU work. `hipHostMalloc` is slow when clean page cache or mapped model pages compete for RAM (pinned memory shows up under "Cached").
Fixes (no numeric change, the expert bytes are identical):
- pin all layers first (4 threads), copy afterwards (8 threads, `allocate()` in src/engine/engine.cpp);
- drop the competing pages first: `MADV_DONTNEED` on the mapped model (`GgufFile::release_mapped_pages`) and `posix_fadvise(DONTNEED)` (`GgufFile::evict_cache`), through new platform functions
  `release_mapped_pages` and `evict_file_cache`;
- spikes behind these decisions: bench/spikes/m7.5/{pin_probe,open_probe}.cpp. Pinning time is noisy; 4 vs other thread counts was inconclusive, I kept 4.

Not done / failed:
- **Sharing one pinned store between live engines (`MAAVO_STORE_SHARE=1`).** Implemented, but with it `cache_miss_lane_bit_exact` hung reproducibly when the third engine reused the store
  (main thread in D state in `amdgpu_amdkfd_gpuvm_map_memory_to_gpu`, GPU 0% busy). I could not debug the kernel side (no gdb/dmesg access). It is now **opt-in and off by default**
  (`find_pinned_store` in engine.cpp); the test pool then releases the store before opening the next engine. A design decision is needed if this should be pursued.
- A stuck test process from this hang was killed by me (I started it); the GPU stayed healthy afterwards (`gemv_` passed, no wedge recovery needed).

## 2. Shared engines in `maavo_gpu_tests`

`tests/gpu_pool.h`: a one-slot pool keyed by the engine options; a request with equal options gets the open engine after `Engine::reset()`. Two engines never coexist (VRAM and RAM).
Open/close tests and the VMM cycle tests (`cache_vmm_*`, `cache_miss_lane_bit_exact`, `cache_spec_exact`, backend tests) keep fresh engines via `pool_close()` / `open_engine()`.
The test framework supports `^prefix` filters (used by the per-area ctest entries, so they no longer match tests of other areas).

Coverage changes (all of them):
1. `specsmp` (tests/test_gpu_spec_sampling.cpp): sample count n 1000 -> 500; MTP vocab 32768 -> 8192. (Statistical power of the distribution check is lower; the check passes.) Re-measurement of its statistics at n=500 over several seeds was **not done**.
2. Window tests (tests/test_gpu_window.cpp) now run with the MTP block loaded (shared engine with the spec tests) and `max_ctx` 256 -> 2304.
3. Long-context fills in the window tests use the new `save_state`/`load_state` instead of a prefill.
4. New tests: `window_state_roundtrip` (save/load gives bit-identical logits, in the pool) and `quick_spec_exact` (small exact spec-vs-plain check used by the quick tier).
5. `spec_exact_reduced_head`, `spec_exact_full_head` and the VMM multi-engine counts were NOT shortened (not done; they are the main remaining cost, 100+ s each in gpu_spec / gpu_cache).
Test results are independent of order: each subtest resets the engine; I ran each area in list order only, not shuffled (shuffled order not measured).

## 3. ctest labels

`quick` = the 6 CPU tests + `gpu_quick`; `full` = the 6 CPU tests + all 12 per-area GPU entries (gpu_quick not included, its subtests are inside the areas). `gpu_quick` filter (22 subtests, 102.6 s directly, 93.0 s in ctest), grouped to keep the pooled engine open:
`gemv_quantize_x, gemv_synthetic_q4_k, gemv_synthetic_iq2_xxs, gemv_real_ud_iq4_xs, moe_real_experts_iq2_xxs, ops_rmsnorm, ops_gdn_step, ops_gemv_f32_bf16, prefill_sgemm_f32, prefill_gdn_scan, prefill_hc_ops,
smpgpu_sample_matches_cpu_reference, smpgpu_verify_matches_cpu_reference, persistent_matches_ops_iq2xxs, window_matches_sequential, window_rollback, window_state_roundtrip, quick_spec_exact,
specsmp_window_rows_follow_the_model, backend_draft_controller_settles, forward_vs_ref_iq4xs, cache_spec_exact`.
Subsystems covered: gemv, moe, ops, prefill, sampling, persistent, window, spec, spec_sampling, backend, forward, cache. The `gpu_*` platform-discovery subtests (kfd parse, dpm, pci) are not in the quick list. Documented in docs/RUNBOOK_tests.md.

## 4. Quick benchmark

`scripts/bench/quick.sh build_m75 m75_final`: 116 s wall, exit 0, all exactness checks passed. Results (bench/results/quick/m75_final/summary.txt; 2 counted runs each):
- decode, median over chat_1/code_1/math_1: plain 100.07 tok/s, spec 134.51 tok/s (1.344x); per prompt spec 134.51 / 124.53 / 162.16, plain 100.04 / 100.07 / 101.18;
- prefill: 16K 2599.4 tok/s (median of 2), 32K 2544.9 tok/s (1 run);
- decode at 32K depth: plain 89.88, spec 102.30 tok/s (1.138x). The first quick run (m75_first) gave spec 115.65 at the same depth (plain 90.31). The 13 tok/s spec difference between two runs is **unexplained**; with 2 runs per cell treat the 32K spec number as noisy.
Method: one engine process; the 32K prompt is prefilled once and later runs restore its prefix checkpoint (decode only). `scripts/bench/m72_exact.sh` is unchanged. This is not a replacement for the full benchmark.

## 5. `--save-state` / `--load-state` (optional item)

Done: `maavo-long --mode depth --save-state/--load-state <file>`; `Engine::save_state/load_state`. Exactness: `maavo-long --mode statecheck` and `window_state_roundtrip` compare logits bit for bit after load (equal).
Statecheck at 32K depth was **not re-run** after the last changes (the open path changed after it was verified).

## Platform layer

`src/platform/platform.h`, `linux/linux_platform.cpp` (real) and `windows/windows_platform.cpp` (**no-op stubs for `release_mapped_pages` and `evict_file_cache`**; a shared interface change forced touching a Windows file; untested on Windows).
`src/core/gguf/gguf.h` calls them. No `#ifdef` in shared code.

## Files

New: tests/gpu_pool.h, scripts/bench/quick.sh, docs/RUNBOOK_tests.md, bench/spikes/m7.5/, bench/results/quick/{m75_first,m75_final}/.
Changed: CMakeLists.txt, cmake/maavo_sampling.cmake, cmake/maavo_server.cmake, src/engine/engine.{h,cpp}, src/tools/long/main.cpp, src/core/gguf/gguf.h, platform files, tests/test_framework.h, tests/test_main_gpu.cpp, tests/test_gpu_*.cpp.
