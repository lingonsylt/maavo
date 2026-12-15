# Task M7.11: host-memory robustness and the KV-overrun debug guard

Build dirs: `build_m711` (final), `build_m711_head` (HEAD binaries), `build_m711_kvg` (guard build, `-DMAAVO_HIP_DEFS=-DMAAVO_KV_GUARD=1`). Results are in `bench/results/m7.11/`. No `grid barrier timed out` appeared in any run of this task (checked in the A/B, hog, KL and both ctest logs). No system setting was changed.

## 1. RAM breakdown before and after

Method: `scripts/bench/m711_ram.py` runs a command, finds the `maavo-*` child and samples `/proc/<pid>/smaps_rollup` / `smaps` (by category), `status`, `/proc/meminfo` and the amdgpu GTT/VRAM sysfs every N s. Tables: `scripts/bench/m711_table.py`. Raw: `bench/results/m7.11/ab/*.tsv`.

Process view, peaks over a whole quick.sh run (MiB), interleaved A/B (HEAD, final, HEAD, final), same session:

| Run | RssShmem (pinned) | RssAnon max | RssFile max | VmRSS max | Swap delta at open | MemAvailable min |
|---|---|---|---|---|---|---|
| head_1 | 17286 | 326 | 6406 | 22574 | +1252 | 5474 |
| final_1 | 17286 | 342 | 2236 | 19656 | +482 | 5532 |
| head_2 | 17286 | 326 | 6301 | 23105 | +713 | 5474 |
| final_2 | 17286 | 334 | 2329 | 19730 | +357 | 5561 |

Steady state after open, final build (v1 timeline plus the later staged-upload fix, each measured):

| Component | Size | Note |
|---|---|---|
| Pinned expert store (`hipHostMalloc`, counted as RssShmem) | 17072 MiB | `host_pinned_bytes`; not shrunk (task rule) |
| Other pinned buffers | about 214 MiB | prefill `h_H` 128 MiB (4096 x 8192 x 4), `h_eng`/`h_logits` 64 MiB (lazy), sampler and stage buffers. Derived from RssShmem 17286 minus the store, not itemised per buffer |
| Heap + anon | RssAnon 260 to 340 MiB | |
| Mapped GGUF pages after open | about 240 MiB RssFile (HEAD: 4.5 GB) | shard 2 (engram table, 11.5 GB file) is page-cached by design; about 1.4 GB of its hot rows are touched during 16K/32K prefill |
| MTP file mapping | 29 MiB (HEAD: 460) | |
| GTT (amdgpu) | 291 MiB | the pinned store is not in GTT |
| Staging | 32 MiB `hipHostMalloc`, freed after the dense upload | |

During open, HEAD's RssFile peaked at 6.3 to 6.4 GB; the final build peaks at 2.2 to 2.3 GB. Page cache (`Cached`) is not part of the process and is reclaimable, but at this machine's idle MemAvailable (about 22.7 to 23.1 GiB) the open still pushed other programs to swap.

Floor: MemAvailable min is about 5.3 to 5.6 GB in both builds. That is set by the 17 GB pinned store plus other processes (about 8.4 GB used, swap about 8.7 to 9 GB used by them). The change lowers the transient peak, not this floor.

## 2. What changed

1. **Source pages are released after they are copied** (`src/engine/engine.cpp`). After each layer's expert tensors (e.g/e.u/e.d) are copied into the pinned store, their mapped pages are dropped (`madvise(MADV_DONTNEED)` of whole pages inside the tensor range) and the file range is evicted from the page cache (`posix_fadvise(DONTNEED)`). Skipped for a shared store. At the end of open every dense/plan source is released and the converted copies are cleared (phase "release dense source pages"). Numerics are untouched (the same bytes are copied).
2. **Dense upload goes through a 32 MiB pinned staging buffer.** Finding: `hipMemcpy` from a pageable mmap source makes the HIP runtime pin the source pages (userptr registration). Pages dropped with `MADV_DONTNEED` were re-faulted by the KFD restore worker within about 0.5 s, so 2 GB of RssFile came back (4.5 GB after open before this fix, 242 MiB after). Copying through a small `hipHostMalloc` buffer avoids that. Traced with `m711_pagemap.py` (pagemap present bits), per-phase self-reports and time-sampled RssFile.
3. **Platform layer** (`platform.h`, `linux_platform.cpp`): `release_mapped_range`, `evict_file_range`, `process_memory()` (RssAnon/RssFile/RssShmem/VmSwap from `/proc/self/status`). `gguf.h`: `GgufFile::evict_tensor`, `evict_range`.
4. **Windows files touched.** `src/platform/windows/windows_platform.cpp` got no-op / "unavailable" stubs for the three new interface functions, because the shared interface changed. They are untested on Windows (no Windows build here). A Windows compile check is still needed.
5. **Open-time warning** (engine): one line when MemAvailable is below the pinned store plus 6 GiB headroom, with MemAvailable printed in verbose mode. It never refuses; the existing refusal floor (`exp_bytes + 4 GiB`) is unchanged.
6. **Env switches:** `MAAVO_KEEP_SOURCE_PAGES=1` keeps the old behaviour (used for A/B); `MAAVO_OPEN_PROFILE=2` prints process memory after every open phase.
7. **Free-memory guard in scripts** (`scripts/memcheck.sh`, new): prints `mem (<label>): MemAvailable X MiB, MemFree Y MiB, swap used A of B MiB` and warns below `MAAVO_MEM_WARN_MIB`. It never refuses (always exit 0). `gpu_run.sh` prints it once the lock is held (`MAAVO_NO_MEMCHECK=1` turns it off), `quick.sh` prints it at start (also in `info.txt`), `headless_full.sh` writes `memcheck.txt`.
   - Threshold 23216 MiB = pinned store 17072 + the engine refusal floor 4096 + 2048 MiB margin. Override with `MAAVO_MEM_WARN_MIB`.
   - Evidence: opens that started at 22.7 GiB swapped +0.4 to 1.3 GiB (HEAD) and +0.36 to 0.48 GiB (final), see section 1. This machine at idle is just below the threshold, so the warning fires on it today (the KL run started at 23018 MiB, also below the threshold).

Lower-availability test (self-owned 1500 MiB hog, `scripts/bench/m711_hog.sh`; start MemAvailable 21654 / 21567 MiB, above the 21168 refusal floor; the warning fired as designed). One run each, short quick (64 tokens):

| Build | Start MemAvailable | Swap used start to max | Swap delta | MemAvailable min | Engine open |
|---|---|---|---|---|---|
| final | 21654 | 8991 to 10020 | +1029 MiB | 4957 | 20.7 s |
| HEAD | 21567 | 8902 to 10810 | +1908 MiB | 4949 | 28.3 s |

The hog costs swap in both builds; the final one swaps about half as much. Single runs; not repeated.

## 3. quick.sh tok/s, HEAD and final, same session

Interleaved with `scripts/bench/m711_ab.sh build_m711_head build_m711 2 bench/results/m7.11/ab` (order head_1, final_1, head_2, final_2, 10:26 to 10:33, all exit 0). Values per run, from `bench/results/quick/m711ab_*/run.log`. Plain / spec are tok/s for chat_1 / code_1 / math_1.

| Run | Plain tok/s | Spec tok/s | Spec median | Prefill 16K / 32K | Depth-32K plain / spec | Engine open |
|---|---|---|---|---|---|---|
| head_1 | 99.64 / 105.49 / 99.80 | 141.10 / 129.53 / 172.73 | 141.10 | 3009.6 / 2803.3 | 80.46 / 119.60 | 25.0 s |
| final_1 | 106.06 / 105.63 / 106.51 | 140.69 / 128.20 / 171.27 | 140.69 | 3049.1 / 2903.3 | 92.00 / 118.98 | 17.0 s |
| head_2 | 104.84 / 105.49 / 106.38 | 132.80 / 129.57 / 170.99 | 132.80 | 2841.1 / 2934.4 | 90.69 / 114.03 | 23.5 s |
| final_2 | 105.95 / 105.60 / 106.42 | 116.45 / 129.97 / 155.56 | 129.97 | 3041.3 / 2904.0 | 90.08 / 113.28 | 18.8 s |

Plain-decode median over prompts: HEAD 99.80 / 105.49, final 106.06 / 105.95. Spec medians: HEAD 141.10 / 132.80, final 140.69 / 129.97. Reading: no slowdown from the change; differences are within the run-to-run spread seen here. head_1's low plain numbers and final_2's chat_1 spec value 116.45 (its two spec runs were 126.65 and 106.25) look like noise. The 32K spec number is known to be noisy (M7.5 report). Engine open is 6 to 8 s shorter in the final build (17.0 / 18.8 s against 25.0 / 23.5 s); it is the staged upload plus fewer pages to fault and swap, but the open time was not split further.

Earlier single runs, before the interleaved A/B: HEAD plain 106.02, spec 139.93, depth-32K 83.73 / 117.02, open 32.9 s; v1 build plain 105.82, spec 136.85, open 19.8 s.

## 4. Guard design and test

Problem: the KV VA aliases the top slot rows of the expert arena (M7.4c), so a KV position past `kv_pos` silently overwrites expert slots.

Host side (always on, no decode-time device cost): `Engine::kv_check(first, n, who)` throws `std::logic_error("KV overrun guard: ...")` when `first + n > kv_pos`, and in cache mode when `cache->retired_slots() < kv_rows_for(kv_alias_count(kv_pos))`. It runs right after every `kv_ensure` (before any `PassGuard` exists, so the expert cache is not poisoned) in `eval_persistent`, `mtp_draft`, `mtp_draft_sampled`, `eval_window`, and before `pf->run` in `Engine::prefill`. It is a few integer compares per pass on the host.

Device side (compile-time, `src/kernels/hip/kv_guard.h`, `MAAVO_KV_GUARD`, default 0): when 1 it defines `__device__ int g_kvg[8]` (limit, count, kind, value, limit, block) and `kvg_check`; sites are K/V write (kind 1), idx key write (2), pooled write (3), K/V read (4), pooled read (5), idx key read (6) in `window_common.h` (`qsa_prep_task`, score loops, `qsa_attn_head`, `qsa_attn_unit_t`) and `prefill_ops.hip` (`pf_qsa_prep`, `pf_qsa_pool`, `pf_qsa_attn`, both `load_k` lambdas). The engine pushes the limit with `kvg_push()` (in `kv_grow_to`, `kv_shrink`, end of open) and `kvg_poll(who)` after window, MTP and prefill passes throws `"KV overrun guard (device)"`. In the default build the `KVG` macro is an empty statement.

No decode-time cost in the default build, proven by an unchanged code object: sha256 of all 23 `build_m711/hip/*.co` of the default build equal HEAD's (`bench/results/m7.11/co_sha_head.txt` vs `co_sha_default_new.txt`, `diff` empty). The device module query (`Module::has_global`) finds no `g_kvg` and the poll is skipped. The quick.sh A/B in section 3 is also not slower. `m78_ab.py` was not used.

Test `cache_vmm_kvguard` (appended to `tests/test_gpu_vmm.cpp`, run by the existing `gpu_cache` ctest entry): IQ4_XS cache mode, max_ctx 40960, `kv_initial_positions` 2048.
1. `debug_kv_check` fires.
2. With `debug_skip_kv_ensure`, a prefill of 3000 tokens and a window pass at position 2048 both throw "KV overrun guard".
3. After disabling the skip the engine works again.
4. In a guard build only: the device limit is forced to 100 and prefill and `eval_window` throw "KV overrun guard (device)".

Results: default build passes in 26.0 s with "device checks not run" printed (`kvguard_default.log`); guard build passes in 29.5 s with the device checks run (`kvguard_device.log`). quick.sh on the guard build (F16 32K, and int8 at ctx 8464) exits 0 with all exactness checks passed, so no false violations in window, MTP and prefill paths.

## 5. Correctness

- KL gate on `build_m711` (`maavo-run --model <UD-IQ4_XS shard 1> --exec window --coop --kl-base bench/results/m2.3/ref-f32/base.kld`, `bench/results/m7.11/kl.log`): mean KLD 0.012322, top-1 97.5769 % over 20470 positions. Exactly the required value.
- `ctest -L full` in the documented chunks on `build_m711`: chunk 1 (gemv, moe, ops, forward, persistent, window, prefill, sampling, backend) 9/9 passed, 101.4 s; chunk 2 (spec, cache, spec_sampling) 3/3 passed, 636.3 s (`gpu_cache` 273.1 s, `gpu_spec_sampling` 189.0 s); CPU tests 6/6 passed (19.7 s). Logs `ctest_chunk1.log`, `ctest_chunk2.log`, `ctest_cpu.log`. The new `cache_vmm_kvguard` runs inside `gpu_cache`.
- Only the 18 tests in `ctest -L full` were run; other labels were not.
- The default-build device code is byte-identical to HEAD (sha256), so kernels cannot differ numerically.

## 6. Suggested system settings (proposals only)

- Close other memory-heavy programs before a measurement or a long run; with the 17 GB pinned store, about 23.2 GiB MemAvailable is wanted, and the machine idles at about 22.7 to 23.1 GiB.
- Lower `vm.swappiness` (for example 10) so the open evicts page cache rather than pushing other programs to swap. Not tested here.
- Swap is about 9 GB used by other programs at idle; more RAM (the pinned store plus the OS leaves little) is the structural fix.
- `memlock` ulimit: `VmLck` was 0 and `hipHostMalloc` worked, so no change is needed for this build; not investigated further.
- None of these were tried, so their effect is unmeasured.

## 7. Open items

- The M7.10 grid-barrier-timeout cause (host memory pressure suspected) is not proven. No timeout occurred in any run of this task, including the memory-pressure runs, so this task neither confirms nor refutes it.
- The pinned expert store (17072 MiB) is not shrunk by design; MemAvailable min of about 5.3 to 5.6 GB is its consequence.
- Prefill `h_H` is a 128 MiB pinned 4x replicated embedding; not reduced here.
- Device guard coverage excludes `decode_persistent.hip`, `ops.hip` and the prefill score kernels; the host guard covers all paths.
- The warning threshold was tested only at 21.6 GiB (hog, one run per build) and at idle (about 22.7 GiB). Its constant (23216 MiB) is derived from the pinned size, not fitted to a swap curve.
- Vram-mode `hipMemcpy` of experts is unchanged (test configuration only).
- The per-buffer split of the 214 MiB "other pinned" figure was not measured individually.
- Windows stubs are untested.
- The unrelated warning `ratio_sum` unused in `src/tools/long/main.cpp` was left alone.

## 8. Files

Changed: `scripts/bench/headless_full.sh`, `scripts/bench/quick.sh`, `scripts/gpu_run.sh`, `src/core/gguf/gguf.h`, `src/engine/engine.cpp`, `src/engine/engine.h`, `src/engine/prefill.cpp`, `src/engine/prefill.h`, `src/gpu/module.cpp`, `src/gpu/module.h`, `src/gpu/prefill_launch.h`, `src/kernels/hip/prefill_ops.hip`, `src/kernels/hip/window_common.h`, `src/platform/platform.h`, `src/platform/linux/linux_platform.cpp`, `src/platform/windows/windows_platform.cpp` (stubs only), `tests/test_gpu_vmm.cpp`.

New: `scripts/memcheck.sh`, `src/kernels/hip/kv_guard.h`, `scripts/bench/m711_ram.py`, `m711_table.py`, `m711_pagemap.py`, `m711_ab.sh`, `m711_hog.sh`, `docs/reports/task_m7.11_report.md`, `bench/results/m7.11/`. `build_m711.time` in the repo root is a build timing leftover.

## Summary

Engine open now releases mapped GGUF pages as they are copied and uploads dense weights through a small pinned staging buffer: RssFile peak 6.3 to 6.4 GB down to 2.2 to 2.3 GB, 4.5 GB down to 242 MiB after open, swap at open about half. The pinned store is untouched. quick.sh is not slower (interleaved A/B, plain median 106 against 100 to 105, spec medians within noise). Scripts print MemAvailable and swap and warn below 23216 MiB without refusing. The KV guard has host asserts on every KV path and a compile-time device check, with the default code objects byte-identical to HEAD, and a test that provokes an overrun. KL gate exactly 0.012322 / 97.5769 %, all 18 `-L full` tests pass.
