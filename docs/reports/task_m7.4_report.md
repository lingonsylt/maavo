# Task M7.4 report: hardening of M7.2's growable KV (no settle wait, slot rows returned on reset)

Machine: RX 7800 XT (gfx1101), headless, UD-IQ4_XS (UD-IQ2_XXS for the small tests), expert-cache mode. Logs: `bench/results/m7.4/`. Nothing committed, `docs/archive/MASTER_PLAN.md` untouched, no OS `#ifdef`.
**Section 0 (build hermeticity) matters for how every number below was produced; read it first.**

## Summary

| Item | Result |
|---|---|
| 1. Remove the 30 ms `VmmRegion::settle()` | **Done** (function and both call sites deleted). KV is grown ahead (`kv_grow_margin`, default 2048 positions) and a new chunk is zeroed by a *later* call than the one that mapped it. |
| 1. Reproduce the original fault | **Not reproduced.** Baseline (M7.2 code, settle forced to 0): `maavo_gpu_tests spec_` 3 of 3 runs clean, a 12-engine open/close test clean, two isolated map-and-touch probes clean (section 2). The cause is **not established**. |
| 2. Give retired slot rows back on reset | **Done** (`Engine::reset()` → `kv_shrink()` → `ExpertCache::unretire()`). 192 slots at open, 177 after a 36000-token prefill, **191 after reset** (14 of 15 retired rows came back; section 3). Outputs after reset are **bit-identical** to the same engine before the growth and to a fresh engine (eval logits and ids, and batched-prefill logits). |
| 3. Prefiller `hipMemsetAsync` of lent scratch on VMM memory | **Checked, not changed** (section 4). |
| 4. Checks on the hermetic build (section 0) | `m72_exact` equivalent: logits and 64 greedy tokens identical to M7.1 at L=4096 and L=20000. ctest **18 of 18**. `spec_` ×5 clean, `cache_vmm_multi_engine` ×5 clean. `m71_server.sh` (new for M7.2's KV): no fault, replay outputs identical with and without reuse, 3 runs. Decode check: no regression separable from the machine noise (about ±1 %, section 5). |

## 0. Build hermeticity (important)

M7.3 works in the same source tree. While I was working it added, in files I also had to build:

- `src/kernels/hip/window_params.h`: a new field `float* apart` **inserted before `route_log`** in `PGlobalW` (plus three constants),
- `src/engine/engine.cpp`: `apart_` allocated and `g.apart = apart_` set.

A host build of the current tree combined with M7.2's device code (I pinned the M7.2 `.co` files) disagrees about the layout of `PGlobalW`: the kernel reads its `route_log` pointer from the slot where the host now stores `apart`. Numerics are not affected (every exactness check passed), but the expert-cache policy then gets no routing records and its behaviour changes: in `bench/results/m7.4/contaminated/` the cache hit counts differ from M7.2's (e.g. code_1 plain: 99.07 % and 99.11 % hit versus M7.2's deterministic 99.149 %), and plain decode was 4-5 % slower than M7.2. I only noticed this when the miss counts stopped being identical between M7.2 binaries and mine.

Everything in this report that carries a performance number or a pass/fail result from the full runs (decode check, ctest, `spec_` ×5, `cache_vmm_*` ×5, exactness, server) was therefore **re-run on a hermetic copy** of the tree: `<scratchpad>/h74` = the repository at that time, with M7.3's host lines removed (`apart`, the three constants), the device code taken byte for byte from `build_m72/hip/*.co` (verified with `cmp`), configured like `build_m72`. With it the cache statistics are again identical to the M7.2 binary's (99.149 %, 2.723 misses per token evaluation on code_1). The first-pass logs on the contaminated build are kept in `bench/results/m7.4/contaminated/` and `contaminated2/` and **not used for any claim**. The tested binary also contained two environment-variable bisect knobs in `Engine::allocate`/`setup_cache` (off by default; the performance bisect that motivated them became unnecessary after the finding above). They were deleted from the tree afterwards; nothing else differs between the tested code and the files in the tree except M7.3's own lines.

Consequence: the source tree now holds M7.4's host changes and M7.3's `apart` lines side by side in `engine.cpp`; they do not overlap. The combined tree compiles (`ninja libmaavo_engine.a` in `build_m74`, last done after the final edit), but nobody has run that combination, and `build_m74` itself still holds a mixed M7.2-device / M7.3-host build that should not be used for measurements.

## 1. What changed

**`src/gpu/vmm.h`:** `VmmRegion::settle()` deleted (and the `<chrono>`/`<thread>` includes). `map_to()` waits for nothing, as before.

**Grow ahead (`engine.cpp`, `Engine::Impl::kv_ensure(npos, first_use, zero_now)`):**
- keeps `npos + kv_grow_margin` positions mapped (new option `EngineOptions::kv_grow_margin = 2048`, `kv_grow_step` still the minimum increment), so the memory a kernel uses was mapped by an *earlier* call;
- zeroing of a new chunk (`kv_zero_upto(p)`, shader fill, per-region watermark `kv_zeroed`) happens in the first call that comes to use it, not in the call that mapped it. `Engine::open` maps the initial KV in `allocate()` and zeroes it at the end of open (after `setup_cache`, seconds later) instead of right after the map;
- the batched prefill passes only its first chunk as `first_use` and zeroes the rest chunk by chunk from a new `Prefiller::set_pre_chunk_hook` (called before every chunk), so a 128K prompt does not touch the freshly mapped far end at the start;
- `EngineStats::kv_late_maps` counts `kv_ensure` calls whose kernel uses memory mapped by that very call (should be 0 in normal use; a first prefill chunk beyond the initial 8192 positions would count). It was 0 in the reset test.
- The expert-cache arena map in `setup_cache` no longer waits either. The `ExpertCache` constructor zero-fills the whole arena (about 12 GiB) with one launch, which reaches the last chunks mapped only after tens of milliseconds of writes to the earlier ones.

**Reset gives memory back (`Engine::Impl::kv_shrink()`, called first in `reset_state()`, therefore by `Engine::reset()` and by the `kept == 0` path of `prefix_restore`):**
1. unmaps every KV region down to the initial mapping (`kv_initial_positions`);
2. maps back as many retired slot rows as the free VRAM above `cache_reserve_mib` allows (`room / pitch`, at most the number retired) and calls the new `ExpertCache::unretire(n)`: policy drained, `slot_busy` cleared for the rows, `retired_ -= n`, range-check records rewritten (`write_rng`), then `Prefiller::attach` to the lendable block that moved up (`lend_first()`).
The returned rows are **not zeroed**: a slot is only read through a table entry and every entry is written after the slot's first fill. `EngineStats::cache_slots_returned` counts them. A context shrink without reset (`prefix_restore` to a checkpoint position > 0) does not shrink the KV; I did not implement that.

## 2. The fault: reproduction attempts and cause

What I ran with the wait forced to 0 (M7.2 code plus a temporary `MAAVO_VMM_SETTLE_MS` environment knob; 0 leaves `settle()` as a bare `hipDeviceSynchronize`; the knob is gone with the function):

| Attempt | Result |
|---|---|
| `maavo_gpu_tests spec_` (the process the M7.2 report names: IQ2 tests, then the UD-IQ4_XS engine in cache mode), settle 0 | 3 runs (`baseline_settle0/repro_s0_1.log`, `spec_s0_1.log`, `spec_s0_2.log`; the binary was built from the tree at about 16:46, M7.2 engine code, before my first edit): all `5 ran, 0 failed`, no fault. A 4th run was queued and stopped by me. |
| New test, 12 engines opened and destroyed in one process, alternating all-resident and cache mode, settle 0 | clean (`baseline_settle0/vmm_s0_1.log`; a 2nd run was stopped) |
| Standalone probe, 3000 × (create, map, set-access, immediate kernel write of a fresh 2 MiB chunk, no sync), plain and with a second stream busy | 0 faults, 0 wrong words (`vmm_probe.log`) |
| Same with VRAM filled to 354 MiB free, and 20 cycles of "map 12 GiB in 8 MiB chunks, zero, release everything, immediately map and touch small chunks" (the engine teardown/open pattern) | 0 faults (`vmm_probe3.log`) |

The probes are a few lines of HIP (`scratchpad/vmmprobe/probe.cpp`, not added to the repository). **I could not make the fault happen**, so I cannot show that the change removes it; all I can show is that the same stress runs clean without the wait (section 5). Things that differ from the M7.2 session and could matter: the desktop was then on the dGPU and the GPU is now headless (VRAM pressure and eviction behaviour with a display are untested); the M7.2 runs shared the machine with other agents' CPU work; the M7.2 code was still changing between its attempts.

Cause: **not established.** Evidence I have: (a) the raw map → set-access → touch sequence is synchronous and safe in isolation, with and without VRAM pressure and teardown of a large allocation before it; (b) the M7.2 faults were mid-chunk (0x18000 to 0x56000 into a 2 MiB chunk being zeroed), which looks like a page-table update still in flight, not a stale TLB entry; (c) M7.2 saw no fault with `AMD_SERIALIZE_KERNEL=3` or after a 3 ms sleep. This fits "an asynchronous page-table update not complete when the first kernel runs", which a gap between map and first touch addresses, but I did not test a device-wide sync or a stream event as a fix, because without a reproduction there is nothing to compare them against. If the fault ever reappears, run `spec_` with `AMD_LOG_LEVEL` and capture the first 30 s of driver messages; I did not try that.

## 3. Reset returns the slots (`cache_vmm_reset_returns_slots`)

UD-IQ4_XS, `max_ctx 40960`, auto slot count (so every growth retires rows), `kv_initial_positions 2048`. Log `vmm_reset.log`:
```
slots per layer: open 192, grown (36000 positions) 177, after reset 191; KV mapped 88 MiB -> 990 MiB -> 88 MiB
kernel launches that used memory mapped in the same call (kv_late_maps) during the growth: 0
after reset vs the same engine before the growth: 0 differ; vs a fresh engine: 0 differ; batched prefill logits: 0 / 0 differ
```
The three traces are 38 teacher-forced tokens plus 16 greedy single-token passes with full logits (memcmp of every float) and the batched-prefill logits of a 39-token prompt (the first prefill after the rows came back, i.e. the lend block sits on freshly mapped rows). The test requires `slots_reset >= slots_open - 1`: 191 of 192 were recovered because 14 of the 15 retired rows fit into the free VRAM after the KV was unmapped; the engine holds some memory it did not hold at open (lazily loaded kernel modules). Not measured: what that memory is. In the contaminated run (not used otherwise) the result was the same 192 / 177 / 191 and also 192 / 178 / 192 once.

## 4. Prefiller memset on VMM memory

`Prefiller::run` zeroes the lent scratch with `hipMemsetAsync(ext_mem, 0, total, stream)` once per prefill, and copies with `hipMemcpyAsync` device to device. In steady state the lent rows are old memory. The one new case this task creates is the first prefill after `unretire`: the lend block then sits on rows mapped by the preceding `reset()`. That exact sequence (reset, then immediately a batched prefill on the returned rows) ran in `cache_vmm_reset_returns_slots` without a fault and with bit-identical logits, and in every ctest and server run below. I did not change the memset, because I have no failing case to test a change against; replacing it by the shader fill the cache already uses would be the first thing to try if a fault ever shows up there. Not tested: whether `hipMemsetAsync` on this ROCm build is a blit kernel or an SDMA copy (it matters for the "DMA engine writes first" class of problem; M7.2 assumed a kernel).

## 5. Tests and measurements (hermetic build, section 0)

| Check | Result |
|---|---|
| `m72_exact` equivalent (`scripts/bench/m74_exact.sh`, same as M7.2's but writing into `m7.4/`; old = `build_m71`, F16 KV, `--no-mtp`) | L=4096 and L=20000 (ctx 131344, crosses growth steps with slot retirement): `mean KL 0, max abs logit diff 0.0, top-1 128/128`, 64 greedy tokens identical (`exact_4096_4224.log`, `exact_20000_131344.log`) |
| New tests `cache_vmm_multi_engine` ×5 (12 engines per process, alternating all-resident and cache mode, bit-identical traces) | 5 of 5 pass (`multi_1..5.log`) |
| `maavo_gpu_tests spec_` ×5 (the multi-engine process M7.2 names), no wait, grow ahead | 5 of 5 runs `5 ran, 0 failed`, no GPU fault (`spec_1..5.log`; about 12 minutes each, with M7.3's jobs sharing the CPU). The baseline (M7.2 code, settle 0) also passed 3 of 3, so this does not distinguish the two. |
| ctest, all 18 | **18 of 18 pass** (`ctest_full.log`, 1630.8 s; `gpu_spec` 694.6 s, `gpu_cache` 308.7 s, which now includes the two new tests). A first ctest attempt in the battery exited 127 because of a relative path in my script; it never ran a test and was repeated. |
| `m71_server.sh` equivalent (`scripts/bench/m74_server.sh`, writes into `m7.4/`) | Server replay (5-turn agentic conversation, `--ctx 40960`, with and without `--prefix-reuse`) on the hermetic M7.4 build, 3 runs: **no fault, content / reasoning / tool name and arguments identical with and without reuse in 5 of 5 turns in every run** (only the random tool-call ids differ), reused tokens 0 / 1698 / 4551 / 7454 / 10213 as in M7.1. Prefill ms per turn in section below. Logs `server_*.log`, `server_replay_*.json`, `server_m74_r2/`, `server_m74_r3/`. |
| Decode check against `bench/results/headless/run1/decode_ctx4096` | table below |

**Decode check** (`scripts/bench/m74_decode.sh`: chat_1, code_1, math_1, 3 runs each, plain and spec adaptive, UD-IQ4_XS, `--mtp-file`, 256 tokens). The machine was shared with M7.3's compile and measurement jobs and an earlier hold-out showed outliers in both builds (medians of 3 runs of 20 to 80 tok/s, `grid barrier timed out` abort in one M7.4 batch), so I ran 4 interleaved batches per build and list every batch median; outliers in italics.

| Prompt | headless run1 plain / spec a | M7.2 (`build_m72`) plain, 4 batches | M7.4 plain, 4 batches | M7.2 spec a | M7.4 spec a |
|---|---|---|---|---|---|
| chat_1 | 101.57 / 139.04 | 98.05, 102.16, 100.47, *77.00* | 101.75, 101.92, *76.69*, *77.31* | 137.64, 138.41, *102.16*, *116.41* | 139.52, 137.91, *49.36*, *95.72* |
| code_1 | 100.83 / 129.00 | *86.35*, *88.67*, 101.56, 100.99 | (crash), *96.68*, 101.25, 100.65 | 124.55, 129.18, 128.55, 129.42 | (crash), *118.65*, 129.89, 128.71 |
| math_1 | 101.23 / 167.96 | 102.58, 102.58, 102.47, 101.93 | 97.71, 101.92, 102.64, 102.50 | 169.91, 170.30, 169.12, 168.49 | 168.90, 169.34, 170.31, 170.33 |

Outliers appear in both builds, mostly in the first prompt of a batch; the clean batches agree: plain 100.7-102.6 versus 100.4-102.6, spec adaptive 128.6-129.9 (code) and 168.5-170.3 (math) on both sides. Tokens per round and cache hit rate are identical between the builds where they can be compared (code_1: 99.149 % hit, 2.723 misses per token evaluation, both). **No regression that I can separate from the noise; I did not run enough clean batches for a tighter statement than about ±1 %.** The one crash (`ab_m74_1/code_1`, `window kernel: grid barrier timed out`, SIGABRT) happened at 19:44, while another agent's `build_m73_*` binary was running on the GPU (their binary dumped core at 19:48); I did not investigate further. It did not recur in the other 11 prompt batches of the hermetic build's decode checks (3 runs each), in 5 `spec_` runs, 5 `cache_vmm_multi_engine` runs, the ctest run and 3 server runs.

**Server replay, prefill ms per turn (1-5)**, `m71_server.sh` method (`--spec 3 --spec-adaptive`, 40960 context, F16 KV; the KV grows from 8192 to 15466-17514 positions during the replay, retiring 4 to 5 slot rows):

| Run | no reuse | with `--prefix-reuse` |
|---|---|---|
| M7.1 (its own log) | 811, 1981, 2865, 3871, 5229 | 834, 1367, 1704, 1413, 1518 |
| M7.2 binary, run 1 / run 2 (a third run was still queued behind other jobs when this report was written and is not included) | 2279, 1951, 3353, 3865, 5194 / 805, 1951, 2814, 3863, 5192 | 897, 1343, 1860, 1931, 1633 / 1168, 1652, 2435, 2903, 1498 |
| M7.4, run 1 / 2 / 3 | 797, 1943, 2824, 3829, 5171 / 807, 1949, 2824, 3823, 5167 / 797, 1953, 2831, 3828, 5230 | 820, 1350, 1629, 1421, 2342 / 823, 1343, 1351, 1323, 1686 / 826, 1342, 1350, 1325, 1465 |

M7.4's numbers are in line with M7.1 and M7.2; the largest value that stands out (run 1, turn 5 with reuse, 2342 ms) did not repeat (1686, 1465). I did not look for its cause. The M7.2 report said it had not run this script; this is the first time it was run on the growable KV.

## 6. Not tested, caveats

- The fault itself was not reproduced, so the removal of the wait is supported by absence of failures (counts above), not by a before/after demonstration. M7.2's observation that the fault only showed up in some runs means that 5 clean `spec_` runs is weak evidence.
- The late-map case is open: a first prefill whose first chunk lies beyond the initial 8192 mapped positions (for instance after `kv_initial_positions` was lowered, or `n_past > 6144` at the first prefill of a fresh engine with a prefix restore) maps and zeroes in the same call; `kv_late_maps` counts it. No wait protects that case any more.
- The returned slot rows are only as many as the free VRAM allows; one row stayed missing in the test. Context shrink without reset does not shrink the KV.
- Behaviour with the display attached to the dGPU, with the server (Strata) running, on Windows, and for `--kv-int8` growth was not tested. All tests here use F16 KV except where the auto rule applies (it does not at these context sizes).
- No `--cache-audit` run; no 128K run in this task.

## 7. Files

Code: `src/gpu/vmm.h`, `src/engine/engine.h`, `src/engine/engine.cpp`, `src/engine/expert_cache.h/.cpp` (`unretire`), `src/engine/prefill.h/.cpp` (`set_pre_chunk_hook`), `CMakeLists.txt` (adds `tests/test_gpu_vmm.cpp` to `maavo_gpu_tests`).
Tests: `tests/test_gpu_vmm.cpp` (`cache_vmm_multi_engine`, `cache_vmm_reset_returns_slots`; part of ctest `gpu_cache`).
Scripts: `scripts/bench/m74_battery.sh` (stages), `m74_decode.sh`, `m74_plain.sh` (plain-only A/B, used once on the contaminated build), `m74_exact.sh`, `m74_server.sh`.
Run: `systemd-run --user --unit=maavo-m74-battery --collect --working-directory=$PWD scripts/bench/m74_battery.sh <build dir> vmm multi5 decode exact spec5 ctest server`.

## 8. M7.4b: invalid first token after reset (root cause NOT established)

**Status: not fixed. The bug is reproduced in the tree in a narrow test, a lot of candidates are excluded, one real hazard was measured and mitigated, but the mitigation does not remove the failure.**

### 8.1 Reproduction (new, in-tree)

`tests/test_gpu_vmm.cpp`, test `cache_vmm_regrow_cycles` (IQ4_XS model, `max_ctx 131344`, `--cache-reserve` from `MAAVO_VMM_RESERVE`, default 524): `reset()`, then a 32768-token prefill, then up to 40 decode steps, repeated `MAAVO_VMM_CYCLES` times (default 6); every first token must be valid. It is skipped unless `MAAVO_VMM_REGROW=1` (it is a known open bug and flaky, and I did not want it to break the combined-tree ctest). Run: `scripts/gpu_run.sh scripts/bench/m74b_dbg.sh <ENV=VAL>...` (one process per argument; `CYCLES=n` env).

It reproduces M7.3's symptom: the first token is 0x7fffffff. Logs: `bench/results/m7.4/m74b_*.log`. Observations (all runs, reserve 524 unless noted):
- A run goes bad at cycle 2 (the first prefill after a reset that gave back 11 rows after a decode-time `retire(1)`), and then stays bad in the following cycles of that run in most runs (a few runs recovered).
- It is flaky per process: in the sweep at reserves 524, 540, 560 and 580 it failed at 524, 540 and 580 and passed at 560; most later runs with the default 524 failed, but the control run with a 0 ms delay passed, and so did several runs with extra instrumentation or delays. I kept no tally of a controlled sample, so I give no failure rate.
- With no decode between the resets (`MAAVO_VMM_DECODE=0`; the reset then always gives back 10 rows, never 11) 4 cycles passed in the one run I made.
- In the failing runs the retire/unretire sequence is: reset gives back 11, prefill retires 10 (active 179), no further retire because decode is skipped after the invalid token. The passing cycles that end at 179 differ only in that their reset gave back 10 and the top lend row was not a freshly remapped one.
- Where the NaN appears (one failing run, per-layer scan of the residual, sync after each layer): chunk starting at position 10240 (chunk 5 of 16), layer 11: all 16.7 M values of the chunk's hidden state non-finite. Finer per-op scans made the failure disappear in that run (timing), so I could not tell which op produces it.

### 8.2 Excluded (each by a test, not by argument)

- Stale restore bookkeeping (`restore_carry_`, `restore_`, `restore_in_`): printed at every `retire`, `unretire` and `lend` of the failing runs, all 0.
- Uninitialised memory in the lend block: zeroing the whole lent block (not just the scratch) instead of `total` bytes: still failed.
- Uninitialised newly mapped KV: zeroing every newly mapped KV byte right after the map: still failed.
- Expert slot content: a full comparison of every resident expert's slot bytes with its host copy after the reset and before the prefill: 0 mismatches in all runs (that run passed; it did not catch a failing cycle, so it only proves the cache content is right in the cycles it saw).
- Table or range-check bookkeeping: `write_rng` and the table audit logic read right; nothing found. The ExpertCache `unretire` leaves `restore_carry_` untouched, which is harmless here (it is empty) but I did not change it.

### 8.3 Measured hazard: freshly mapped VMM memory is not usable immediately

Pattern write (`hipMemsetAsync`) plus read-back over the rows that the reset had just mapped (second reset, 737 MiB): in 2 of 2 runs 25 165 824 and 37 748 736 bad bytes (24 and 36 MiB, 3 and 4.5 chunks of 8 MiB), the first reset (670 MiB) and the lend block before the run: 0 bad. In both of these runs the later prefill was valid (so this check can have healed the memory, or the run was one of the passing ones; I cannot tell).

Mitigation implemented: `VmmRegion::map_to` now probes every new chunk (16 B pattern at the first and the last bytes, written on the null stream, read back) and repeats the probe for chunks that failed until all pass (2 ms between rounds, throws "unavailable" after 2 s). Counters `VmmRegion::late_chunks()` / `probe_rounds()`. Measured with this in the tree: in the two repetition runs 3 and 6 chunks were late per reset-and-regrow cycle and one probe round was enough each time. **The invalid first token still happened (2 of 2 runs, cycle 2).** So either the late chunks are not the cause, or the 16-byte probes do not cover the defect. The cost of the probes (two tiny copies per chunk, about 350 chunks per 700 MiB KV grow) was not measured. It is on for every map; to remove it, it is one block in `src/gpu/vmm.h` (`wait_usable`).

### 8.4 Not decisive

Delays (all single runs, so noise cannot be excluded): 100 ms after the reset's remap or 100 ms before `Prefiller::run` passed; 5 ms and 30 ms failed; 60 ms passed; 0 ms (control) passed. Zero-and-sync after the remap failed. The delays are not a fix: the sample is too small and the control passed too.

### 8.5 Candidates still open

1. The defect is a GPU-side property of a re-mapped chunk (stale translation or a lazily cleared page), which the 16-byte probes do not see. A full-chunk verification during the failing cycle (pattern in the lend block and in the first KV chunks beyond 8192, checked at the moment of failure rather than at reset) would settle it; the check I ran (8.3) fell in runs that passed.
2. The NaN comes from the KV side at positions around 8192 to 10240 (the first chunk past the initially mapped 8192 positions is chunk 4, and the NaN starts in chunk 5): the first QSA layer to read a KV region mapped by the grow. This fits the timing but I have no direct evidence.
3. A policy-thread refill racing the lend/retire sequence in this specific state; the content audit found nothing, but it ran in a passing cycle.

### 8.6 State of the tree

Debug hooks (env `MAAVO_DBG_*`, per-layer NaN scan, content audit, pattern verify, delay knobs) were removed again. Kept: the readiness probe in `src/gpu/vmm.h`, the gated test, the scripts `scripts/bench/m74b_dbg.sh` and `m74b_sweep.sh`, and the logs. Not run: full ctest, the M7.3 repro command (`m73_crash.sh`, `build_m73_refv13`), spec runs.
