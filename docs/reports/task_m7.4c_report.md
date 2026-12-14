# Task M7.4c report: static aliasing replaces runtime VMM remapping

Machine: RX 7800 XT (gfx1101), headless, Strata server not running, UD-IQ4_XS (UD-IQ2_XXS in one test), expert-cache mode. Build `build_m74c` (Release, configured like build_m72); `build_m74c_s0` is the same tree with `-DM73_SPLIT=0` (M7.2 attention path); `build_m74c_ref` holds the binaries of the tree *before* this task (runtime VMM remapping, same M7.3 kernels), copied before the first edit and used only as a reference for exactness and decode. Logs: `bench/results/m7.4c/`. Nothing committed, `docs/archive/MASTER_PLAN.md` untouched, no OS `#ifdef`, M7.3's kernels untouched.

## Summary

| Item | Result |
|---|---|
| Driver map / unmap / create / release at runtime | **Gone.** Every mapping is made at engine open. `retire`, `unretire`, KV growth and `reset()` are purely logical. |
| One handle in two VA ranges (standalone probe first) | **Works** (section 1). |
| `cache_vmm_regrow_cycles`, un-gated, in ctest | **10 of 10** standalone runs pass, and it passed in the full ctest. **Not ≤60 s:** about 40 s of test body plus an engine open of 35 to 123 s (section 4). |
| `maavo_gpu_tests spec_` | **5 of 5** runs pass (each run is 5 subtests, `5 ran, 0 failed`). |
| M7.3 crash repro (`m73_crash.sh` family) | **14 runs, 0 crashes**: 3 × (split-K, `--cache-reserve 524`), 3 × (split-K, default reserve), 3 × (SPLIT=0, reserve 524), 5 × reserve sweep 516/520/528/536/544 (section 5). |
| Exactness vs the pre-change binaries | **Identical** at L=4096 and L=20000 (128/128 positions, max abs logit diff 0.0, 64 greedy tokens equal). |
| Full ctest, once, at the end | **18 of 18** pass (1746 s). |
| Decode check (3 prompts, plain + spec adaptive, ctx 4096) | Plain within ±0.5 % of `headless/run1`. Spec adaptive 0.2 %, 2.6 % and 2.9 % below it; the pre-change binaries in the same session are 0.2 %, 2.0 % and 1.7 % below it (section 7). |
| Slots per layer (ctx 131344) | Unchanged from M7.2: **189 / 182 / 161** at 4K / 32K / 131000 (int8 auto); F16 188 / 178 at 4K / 32K (section 8). |

## 1. Design as built

**Probe first** (`bench/spikes/m7.4c/vmm_alias_probe.hip`, log `vmm_alias_probe.log`): 64 chunks of 2 MiB, VA range a mapped to handles 0..63, VA range b to the same handles in reverse order. A shader write through one range read back through the other: 0 mismatching words of 33,554,432, in both directions. After `hipMemUnmap` of range b, range a still works. Also: `hipMemMap` of a smaller size than the handle at offset 0 succeeds, at offset ≠ 0 returns "invalid argument", so a KV chunk cannot alias a part of a bigger arena chunk. Therefore the arena now uses 2 MiB chunks (was 8 MiB), the same size as the KV chunks.

**`src/gpu/vmm.h`** (rewritten, smaller): `VmmRegion` reserves a VA range, `map_new(first, count)` creates and maps owned physical chunks, `map_alias(idx, handle)` maps a chunk to another region's handle, `set_access`. There is no `map_to` / `unmap_to` / readiness probe / counters. Unmapping happens only in `release()` (engine close).

**Mappings made at open** (`Engine::Impl`):
1. `allocate()` → `kv_map_dedicated`: every KV region (6 buffers × 10 QSA layers + MTP block) reserves VA for max_ctx and maps its first chunks (`kv_initial_positions`, default 8192) to its own physical memory. Modes without the cache (VRAM, host-pinned) map the whole max_ctx here.
2. `setup_cache()`: the arena is reserved in 2 MiB chunks and fully mapped (`map_new`), unchanged slot-major layout.
3. `kv_static_map()` (new, right after `setup_cache`), cache mode only:
   - List every KV chunk not yet mapped, with `first` = the smallest position count that needs it (binary search on the same byte formulas as before), sorted by (`first`, region, chunk). This is the order in which the KV grows.
   - The first chunks of that list go to dedicated memory as far as the free VRAM above `cache_reserve_mib` reaches (this is "whatever free VRAM covers"; 0 to 18 chunks in the runs here, because the auto arena takes everything but the reserve).
   - All later chunks alias arena chunks from the top: aliased chunk number a = arena chunk A−1−a.
   - Chunk vs row boundary: with K aliased chunks in use, the lowest arena chunk is j = A−K, and the rows that must be retired are `slots − floor(j·chunk / pitch)`; a row that is only partly covered stays in the cache. A KV chunk therefore lies entirely in retired rows (`kv_rows_for`).
   - The number of aliased chunks is capped so that at least `lend + 4` rows stay in the cache (the same limit `ExpertCache::retire` enforced at runtime). Chunks beyond the cap stay unmapped and `kv_cap_pos` is the last position count that needs none of them (`EngineStats::kv_capacity_positions`). `kv_ensure` beyond it throws `unavailable: ...` as before. At ctx 131344 the cap never bound (capacity = max_ctx in every run here).

**Runtime (all logical):**
- `kv_ensure(npos)` (range check before every launch, unchanged call sites): if npos > kv_pos then `kv_grow_to(max(npos, kv_pos + kv_grow_step))`, at most `kv_cap_pos`.
- `kv_grow_to`: compute the rows needed for the aliased chunks of the new position count; if more than are retired, `ExpertCache::retire(extra)` (drain, epoch, demote table entries, `PCacheRng` records, unchanged code), then re-attach the Prefiller's lend block below the retired rows (unchanged logic); then **zero the newly addressable bytes by shader** (`kv_zero_active`) and wait for it. Chunks are zeroed at hand-over, in the same call, because nothing is mapped late any more.
- `kv_shrink` (from `reset()`): `kv_pos` back to the initial positions; the aliased part of every region's zeroed mark is dropped so it is zeroed again next time; **all** retired rows are returned (no VRAM needed any more): the rows are zeroed by shader, then `ExpertCache::unretire`, then the lend block is re-attached.
- Removed as dead code: `VmmRegion::wait_usable` / `late_chunks` / `probe_rounds` / `map_to` / `unmap_to`, `EngineOptions::kv_grow_margin`, `EngineStats::kv_late_maps`, `Prefiller::set_pre_chunk_hook` (and its use), the per-chunk "zero later than map" machinery, the free-VRAM growth path in `kv_grow_to`, the `slot_vmm.map_to/unmap_to` calls, the `MAAVO_VMM_REGROW` gate in the test. `ExpertCache` code is unchanged except two comments.
- New stats: `kv_capacity_positions`, `kv_dedicated_bytes`, `kv_aliased_bytes`. `kv_mapped_bytes` now means addressable (handed over) KV, chunk-rounded.

**Hazard that this design adds (not exercised by any failure here):** the whole KV VA is mapped from open, so a kernel that reads or writes KV beyond `kv_pos` no longer faults. It would touch live expert slots (a write would corrupt them silently). `kv_ensure` is still the range check before every launch, and nothing in the tests suggests a kernel exceeds it, but nothing proves it either.

## 2. `maavo_gpu_tests spec_`: 5 of 5

`bench/results/m7.4c/spec_1.log` … `spec_5.log`, one run each, `5 ran, 0 failed` every time (about 10.5 min each, 12:50 to 13:47). The tree before this task failed this test with the "Page not present" fault (M7.3 report, open item 1); it was not re-run here.

## 3. Other VMM tests

- `cache_vmm_` (all three tests: `cache_vmm_multi_engine` 12 engines in one process, `cache_vmm_reset_returns_slots`, `cache_vmm_regrow_cycles`): 3 of 3 runs pass (`vmm_all_1..3.log`). `reset_returns_slots`: slots 192 at open, 179 after a 36000-token prefill, **192 after reset** (before: 191), KV addressable 88 MiB → 946 MiB → 88 MiB, logits and ids after reset bit-identical to a fresh engine and to the same engine before the growth (0 differ).
- The unit running this battery ended without its final `echo` (the unit's swap peak was 8.7 GB, per journald); the three runs each end with `3 ran, 0 failed` and exit 0 in `battery.log`.
- `--cache-audit` (device tables vs the policy view after every pass), 80 KB prompt (about 20K tokens, grows past the initial 8192 positions and retires rows), plain and spec adaptive, 2 runs: **20,424 table audits, 0 mismatching pointers, 0 bad pointers** (`audit.log`).

## 4. `cache_vmm_regrow_cycles` (the regression test)

Un-gated (the `MAAVO_VMM_REGROW` skip is deleted). Configuration unchanged: IQ4_XS, max_ctx 131344, `--cache-reserve` 524. I changed the load to make it shorter: **3 cycles** of reset → prefill **10240** tokens (past the 8192 initial positions, so every cycle retires rows) → 40 decode steps (the first one grows again, a second retire). Before: 6 cycles of 32768 tokens, which took 4:52 in total. Env knobs `MAAVO_VMM_CYCLES`, `MAAVO_VMM_PROMPT`, `MAAVO_VMM_DECODE`, `MAAVO_VMM_RESERVE` remain.
- **10 of 10 pass** (`regrow_1..10.log`), every cycle: first token 1204, slots 190 after reset, 188 after prefill. Each run: 3 cycles, `1 ran, 0 failed`.
- **Time: the ≤60 s goal is not met.** Cycle times: 23 s (cold cache), 10 s, 6.7 s, so about 40 s of body. Engine open took 35.3 to 122.7 s (page-in and pinning of 17 GB of experts; varies with what the page cache holds). The whole run took about 108 s in the 10-run batch. A smaller test body cannot get under 60 s because open alone can; making it quick needs a shared engine across tests (the M7.5).
- The failing state of M7.3 ("reset gave back 11 rows", then 187→177→176) is reproduced in the slot path of these runs (the crash repro logs show `reset gave back 11 slot rows, 188` → 178 → 177) and the first token is valid.

## 5. M7.3 crash repro

`scripts/bench/m74c_crash.sh`: `maavo-long --mode depth --lens 32768 --ctx 131344 --n 256 --runs 2 --kv-int8 0` (per run: 2 plain + 2 spec-adaptive passes, each after a reset, so 4 batched 32K prefills per run), logs `bench/results/m7.3/crash_build_m74c*_*.log`, summary `crash_summary.txt`.

| Path | Runs | Crashes (error lines / non-zero exit) |
|---|---|---|
| split-K build, `--cache-reserve 524` (the `m73_crash.sh` repro with `BUILDS=build_m74c REPS=3 EXTRA="--cache-reserve 524"`) | 3 | 0 |
| split-K build, default reserve (512) | 3 | 0 |
| SPLIT=0 build (`build_m74c_s0`), reserve 524 | 3 | 0 |
| split-K build, reserve 516 / 520 / 528 / 536 / 544 | 5 | 0 |

14 runs, 56 reset-and-prefill sequences, 0 crashes (M7.3 saw 13 failures in 30 runs on the old path). Run through `m74c_crash.sh`, which wraps `m73_crash.sh`'s command per run; I did not call `m73_crash.sh` itself (it has no per-path tag).

## 6. Exactness

`scripts/bench/m74c_exact.sh` (new): logits of the last 128 positions and 64 greedy tokens after an L-token prompt, F16 KV, no MTP, **reference = `build_m74c_ref` (the tree before this task)** against the new engine. The M7.2 reference `build_m71` has the M7.1 attention kernels and cannot be bit-compared with M7.3's split-K kernels, so I did not use it here.
- L=4096 (ctx 4224): mean KL 0, top-1 128/128, max |logit diff| 0.0000, rel L2 0, greedy tokens identical.
- L=20000 (ctx 131344, crosses two growth steps with row retirement: 199 → 194 slots in the new engine, 199 → 192 in the old one): the same result, 0.0 and identical.

## 7. Decode check (`scripts/bench/m74c_decode.sh`, ctx 4096 default, 3 prompts, 256 tokens, 3 runs, `--spec a`, MTP file, as `headless_full.sh`)

Baseline = `bench/results/headless/run1/decode_ctx4096` (build_m72). "Pre" = the pre-change binaries run in this session (`decode_ref2`; a first pre-change run `decode_ref` overlapped another project's build and has a disturbed math_1 plain number of 55.8, min 33.3: not used). "New" = `decode_new`.

| Prompt | Plain base / pre / new | Spec adaptive base / pre / new | committed per round base / pre / new |
|---|---|---|---|
| chat_1 | 101.57 / 101.11 / 101.79 | 139.04 / 138.78 / 138.77 | 2.167 / 2.421 / 2.243 |
| code_1 | 100.83 / 100.14 / 100.23 | 129.00 / 126.45 / 125.64 | 2.290 / 2.284 / 2.297 |
| math_1 | 101.23 / 101.49 / 101.65 | 167.96 / 165.18 / 163.09 | 3.024 / 3.148 / 3.122 |

New vs baseline: plain +0.2 %, −0.6 %, +0.4 %; spec −0.2 %, −2.6 %, −2.9 %. New vs pre-change binaries: plain +0.7 %, +0.1 %, +0.2 %; spec 0.0 %, −0.6 %, −1.3 %. The spec gap to the M7.2-era baseline is mostly there before this change (M7.3 reported −2.5 % short-prompt spec, its open item 5), the rest is within the run-to-run spread I have seen here (committed per round differs between sessions for the same prompt: chat_1 2.167 / 2.421 / 2.243). 3 prompts × 3 runs is a short check, not a benchmark. Deep contexts: the depth runs in section 8 give 32K int8 plain 83.2 and spec 105.8 (1 run each); not compared against M7.3's own numbers here.

## 8. VRAM and slot-count change

`scripts/bench/m74c_battery.sh … slots`: `maavo-long --mode depth`, ctx 131344, reserve 512, 1 run, 64 tokens (`slots_auto.log`, `slots_f16.log`). Slots per layer after each depth's prefill and decode (MTP loaded):

| Depth | int8 (auto), M7.4c | M7.2 report (auto) | F16, M7.4c | M7.2 report (F16) |
|---|---|---|---|---|
| 4K | 189 | 189 | 188 | 188 |
| 32K | 182 | 181 to 182 | 178 | 177 to 178 |
| 128K (131000 tokens here, 131072 in M7.2) | 161 | 161 to 162 | not measured | 140 |

So no slot-count change within one slot. VRAM used after prefill (sysfs): M7.4c 15967 / 16141 / 16141 MiB at 4K / 32K / 128K (int8 auto), M7.2 15972 / 16008 / 16058. VRAM use no longer grows with the context (everything is mapped at open), but the 32K and 128K values here are 133 and 83 MiB above M7.2's; the 4K→32K step of +174 MiB comes from allocations after the first depth (module loads and similar), which I did not look into. Open now maps about 6300 arena chunks of 2 MiB (12604 MiB arena) instead of about 1600 of 8 MiB; the extra open time is not separated from the 35 to 123 s that pinning dominates. The KV that is dedicated at ctx 131344 is 176 MiB (int8) / 242 MiB (F16, 11 chunks from free VRAM above the reserve), the aliased part is 1804 MiB (int8) / 3102 MiB (F16), at 2 MiB chunks.

## 9. Full ctest (once, at the end, final build)

`ctest_full.log`: **18 of 18 passed**, 1746.2 s. gpu_spec 619.7 s, gpu_spec_sampling 379.2 s, gpu_cache 497.0 s (now includes `cache_vmm_regrow_cycles`, which is no longer skipped), gpu_forward 116.5 s, gpu_window 65.1 s.

Build state: one statistics-only edit (`kv_dedicated_bytes` was accumulated instead of assigned in `kv_static_map`) was made after `spec_` ×5 had started. So `spec_` ×5 ran on the build before it; everything after (regrow ×10, `cache_vmm_` ×3, crash, exactness, decode, slots, audit, ctest) ran on the final `build_m74c`, and the ctest's `gpu_spec` is also on the final build.

## 10. Not tested / caveats

- The cap path (`kv_cap_pos < max_ctx`, where aliasing runs out of arena chunks) was not exercised: at ctx 131344 on this machine capacity equals max_ctx. `kv_ensure` beyond it is untested.
- Non-cache modes (all-resident VRAM, host-pinned) use the dedicated mapping only: covered by `cache_vmm_multi_engine` (IQ2, VRAM mode, 12 engines) and the unit tests, not by IQ4 runs.
- Needles, prefix cache, server (`m71_server.sh`) and `--kv-int8 1` forced at small contexts were not re-run; the int8 auto path ran in the exactness-free depth runs and the slot runs (decode only, no needle check).
- F16 at 128K was not measured; M7.2's 140 slots is the only number.
- The display was off the dGPU (headless), the Strata server was not running. Behaviour with the display attached or on Windows is untested.
- The hazard in section 1 (KV accesses beyond `kv_pos` no longer fault) is by design and untested beyond the 0 bad pointers / 0 mismatches of the `--cache-audit` run, which checks the expert tables, not KV addresses.
- A statement about why the old path failed is outside this task: M7.4b did not establish the cause, and this change removes the operations that were suspected, rather than showing which one it was.

## 11. Files and how to run

Code: `src/gpu/vmm.h` (rewritten), `src/engine/engine.h`, `src/engine/engine.cpp` (KV section: `kv_map_dedicated`, `kv_static_map`, `kv_rows_for`, `kv_zero_active`, `kv_ensure`, `kv_grow_to`, `kv_shrink`; `setup_cache` arena chunk), `src/engine/prefill.h/.cpp` (hook removed), `src/engine/expert_cache.h` (two comments), `tests/test_gpu_vmm.cpp` (gate removed, shorter, timing prints).
Probe: `bench/spikes/m7.4c/vmm_alias_probe.hip` + `.log` (build with `hipcc -c`, link with g++ against `libamdhip64.so.7`; `hipcc` alone fails to link here because there is no unversioned `libamdhip64.so`).
Scripts: `scripts/bench/m74c_battery.sh` (stages `spec5 regrow10 multi crash exact decode slots ctest`), `m74c_crash.sh`, `m74c_exact.sh`, `m74c_decode.sh`, `m74c_decode_ab.sh`, `m74c_audit.sh`.
Run, for example: `systemd-run --user --unit=maavo-m74c-<name> --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m74c_battery.sh build_m74c regrow10`.
`bench/results/m7.4c/`: `battery.log` (stage log), `spec_*.log`, `regrow_*.log`, `vmm_all_*.log`, `crash_summary.txt`, `exact_*.log`, `decode_{ref2,new}/` + `*_summary.txt`, `slots_*.log`, `audit.log`, `ctest_full.log`. Leftover: `build_m74c_ref/` (pre-change binaries), `build_m74c_s0/` (SPLIT=0 build), `build_m74c*.log`.
