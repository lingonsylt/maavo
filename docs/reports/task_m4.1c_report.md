# Task M4.1c report: making the expert cache provably safe (fixes of `review_m4.1_cache.md`)

Status: **done, all six items.** 12 of 12 ctests pass, the DMA A/B ran (result in section 5), the M4.1b measurement reran with no speed change outside the run-to-run noise (section 6). No GPU hang: `gpu_busy_percent` 0 before every start and after the last run, no `MES failed` or `page fault` line in the kernel log during the work. Nothing committed; `docs/archive/MASTER_PLAN.md` and `src/platform/*` untouched; no OS `#ifdef` added.

What is proven and what is not, stated once: the **writes** are now single 64-bit stores (ISA checked), the **reads** are single 64-bit atomic loads (ISA checked), every table / slot the kernels read is first written by a shader, and a bad pointer cannot fault the GPU any more (it is counted and replaced). That removes the three defect classes of the review (torn pointers, DMA-written memory, no guard). It does **not** prove that the old failure had exactly one cause: see section 5.

## 1. Table pointers: one 64-bit atomic store, one 64-bit atomic load

| change | where |
|---|---|
| `cache_set_entry` writes the three pointers with `__hip_atomic_store(..., relaxed, agent)`, one per pointer | `src/kernels/hip/cache_ops.hip` |
| every table read of the window and MTP kernels is the single function `ld_expert`: three `__hip_atomic_load(..., relaxed, agent)` of 64 bits | `src/kernels/hip/window_common.h` |
| the gate/up and down phases no longer re-read the table (`Ly.experts[...]`); they use the snapshot `s_eptr[u]` that `build_union` of the same layer filled through `ld_expert` | `window_common.h` (`moe_gu_run`, `moe_dn_run`) |
| release fence at the end of the cache kernels (review finding 7) | `cache_ops.hip` |

Entry layout is **unchanged** (24 bytes = 3 x 8, each pointer 8-byte aligned, so each is naturally aligned for a b64 access); no change to `PExpert` / `ExpertPtrsHost` was needed.

**ISA** (`llvm-objdump -d --mcpu=gfx1101` of the unbundled code objects of this build; scratchpad copies, not kept in the repository):
- `cache_set_entry`: `global_store_b64 v6, v[0:1], s[4:5]`, `global_store_b64 ... offset:8`, `global_store_b64 ... offset:16`: **three b64 stores, no b128**.
- Reader, `decode_mtp`: one site, `global_load_b64 ... off glc`, `... offset:8 glc`, `... offset:16 glc`.
- Reader, `decode_window` and `decode_window_iq3`: one such triple in each of the four kernels `decode_window_n1..n4` (4 triples per code object).
- The source has no other table read: `grep experts` in `window_common.h`, `decode_window.hip`, `decode_mtp.hip` finds only the one in `ld_expert`.
- `glc` on the loads means they bypass L0; measured effect on speed: none outside noise (section 6).

Not changed, and why: `decode_persistent.hip` (M3.2 kernel) and `moe_gemv.hip` (per-op path) also read `experts[id]`, but they cannot run with the cache (the engine throws "the expert cache needs the window exec mode"); they only see the immutable tables of the Vram / host-pinned modes. Their reads are still the old struct copies.

## 2. No DMA for tables and arena contents

| was | now |
|---|---|
| `seed()`: `hipMemcpyAsync` host to slot, `hipMemcpy` of each table | slots filled by the `cache_copy` shader (source: the device-visible pinned address); each table written by the new `cache_copy_words` shader (64-bit atomic stores) from pinned staging (`ExpertCache::upload_words`) |
| engine bind: `hipMemcpy` of each table | cache mode: **no write at bind**; the cache controller writes every table (zero shader in its constructor, then the table shader in `seed()`) |
| fresh `expert_tables` / arena: uninitialised | the constructor runs the new `cache_zero` shader over every table and every layer's arena before anything else |

Host-to-pinned copies (staging, pinned store) are untouched. `--cache-dma` still uses `hipMemcpyAsync` for **runtime** refills and table writes (the A/B path), but never for `seed()` or the zeroing.

Seeding time with shader copies: 478-479 ms for 12,285 MiB (`m41c_iq4xs` logs) against 502 ms with DMA in M4.1b.

Remaining DMA writes to memory kernels read, **not addressed**: the dense weight arena, the `PLayer` / `PGlobalW` parameter blocks (`pl_dev`, `pg_dev`, `pgw_dev`) and the scratch / `Ctl` zeroing (`hipMemset`, also in the barrier-abort path) are still written by `hipMemcpy` / `hipMemset` at bind. If the stale-L2-across-engines mechanism (H3) is real, these are the same hazard for hot structures like `PLayer`.

## 3. Range check and error counter (always on, cache mode)

- Per layer a 64-byte record `PCacheRng` (host store `[lo, hi)`, arena `[lo, hi)`, stride, offsets) in a device array written by the cache controller (`ExpertCacheLayer::rng_dev`); the `PLayer` of block `il` points at it (`PLayer::xrng`, `PLayer::blk`; null outside cache mode).
- `ld_expert` checks each of the 3 pointers against both ranges. A pointer outside both is **not dereferenced**: the expert's place in the pinned host store is used for this read, `Ctl::bad_ptr` is incremented and `bad_blk / bad_id / bad_k / bad_val` record the last one (`Ctl` stays 1024 bytes, `static_assert`).
- After every window pass and every MTP launch the engine reads `Ctl` (the copy it already makes) and, if `bad_ptr != 0`, calls `ExpertCache::device_errors`, which poisons the cache and throws `expert cache: N expert table pointer(s) outside the allowed ranges ... last: block, expert, gate/up/down, value`. Not silent, not recoverable in-run.
- **Cost:** none outside noise (section 6). **Not tested by injection:** no test writes a bad pointer into a table on purpose, so the counter path and the fallback have only been run with a zero count (0 bad pointers in all runs: 12 prompt files, the A/B runs, the ctests). I did not build such a test.

Debug table audit: `EngineOptions::cache_audit` / `maavo-run --cache-audit` / env `MAAVO_CACHE_AUDIT` in `gpu_cache`. After every pass (and once at the end of `seed()`) it waits for the policy thread to be idle, copies every table back with a shader and compares all 3 x 256 pointers of all 41 layers with the policy's view; a difference poisons the cache and throws; counters `audit_runs / audit_bad` in the stats (printed by `maavo-run`). Off by default. `gpu_cache` (thread, manual and MTP variants of `cache_miss_lane_bit_exact`, and `cache_spec_exact`) passed with the audit on: 0 mismatches. Caveat: the audit drains the policy before the next pass, so it is not a valid mode for the DMA A/B (it removes the overlap).

## 4. Poison and pass guard

- `ExpertCache::poison()` / `fail()`: sets the error, stops the policy thread, wakes all waiters. Called on any exception of the policy thread (as before) **and now also** on any exception in the manual-mode `sync()`, a bad device pointer, an audit mismatch, and a pass left by an exception. Every entry (`check`, `pass_begin`, `process_batch`, `advance_ops`, `copy_bytes`, `set_entry`) refuses to issue anything once poisoned.
- `ExpertCache::PassGuard` (RAII): the constructor is `pass_begin`; `end()` is `pass_end`; leaving the scope without `end()` (for example `hipStreamSynchronize` failing between the launch and the end of the pass) poisons the cache and does **not** advance `pass_done`, because the kernel may still run: no slot is reused after that. Used in `eval_window` and in every MTP launch. `pass_begin` / `pass_end` are now private.
- One pass in flight: `pass_begin` throws `std::logic_error` if a pass is open, `pass_end` if none is (a runtime check, not `assert`, so it also holds in the release build we run). The invariant list is in the header comment of `expert_cache.h`, including the corrected wording of the "torn entry is harmless" argument (true at 8-byte granularity only).

## 5. The DMA A/B (item 5)

Both runs: `maavo_gpu_tests cache_spec_exact` (cache of 8 slots, MTP draft, plain against k = 2, 3 and adaptive on 3 prompts, 96 tokens; 3 prompts x 4 configurations per run), 6 runs each, `scripts/bench/m41c_dma_ab.sh`, GPU health checked before every run. Logs: `bench/results/m4.1c/ab_dma_quiesce*`, `ab_dma_free*`.

| mode | what | result |
|---|---|---|
| `quiesce` (**the review's A/B**) | `MAAVO_CACHE_DMA=1 MAAVO_CACHE_DMA_QUIESCE=1`: refills by `hipMemcpyAsync`; every table write by `hipMemcpyAsync` issued only while no pass is in flight and completed (stream synchronised) before `pass_begin` can return | **6 of 6 passed**, 0 mismatching runs each; 958 refills per run (the policy waits for the gaps between passes, so far fewer refills than in the shader path: 6,720 to 6,749) |
| `free` (control, extra) | `MAAVO_CACHE_DMA=1`: DMA refills and DMA table writes while passes run, as in M4.1 | **6 of 6 passed**, 409 rounds, 6,716..6,728 refills per run |

GPU after both: healthy, no kernel-log fault.

What this does and does not show:
- In M4.1 the same unquiesced DMA path failed 3 of 6 runs (and 2 of 3 earlier) and page-faulted. With this build it passes 6 of 6. **The torn-pointer hypothesis H1 is not needed to explain the old failures**, because removing the torn-write exposure (quiesce) changed nothing relative to the control: both pass.
- What changed between the failing build and the control is: `seed()` / bind / zeroing by shader (item 2), atomic 64-bit table accesses (item 1), the range check, and the unchanged DMA table writes. The control passes with the DMA writes still in place, so **the DMA table writes themselves are not the cause**; the change that fixed it is in item 1 or item 2. Item 2 (stale lines of an earlier engine's table surviving into the next engine in the same process, H3) is the more plausible one, because the old faults were at host addresses of freed engines, but **I did not separate item 1 from item 2** (that needs a build with only one of them) and I did not test for the stale-line mechanism directly.
- 6 of 6 is a small sample: if the failure rate were still 50 % per run, 6 passes in a row happens with probability 1.6 %; it cannot exclude a rate of 10 to 20 %. The range check would have turned a bad pointer into a thrown error (a failed run), and none occurred.
- So the plan text should say: the cache is safe **with shader writes, 64-bit atomic pointers, shader-initialised memory and the range check**; the cause of the M4.1 failure is "consistent with stale lines from earlier engines (H3) or torn pointers (H1), not distinguished". Do not write "L2 does not see DMA writes" as a measured fact.

## 6. Tests and speed

`ctest --test-dir build_gpu`: **12 of 12 passed** (`bench/results/m4.1c/ctest_all.log`; unit_tests 1.17 s, gpu_gemv 3.14, gpu_moe 8.11, gpu_ops 6.42, gpu_forward 59.99, gpu_persistent 5.90, gpu_window 63.88, gpu_spec 261.95, gpu_cache 39.07; total 460.59 s). `gpu_cache` also passed with `MAAVO_CACHE_AUDIT=1` (`cache_miss_lane_bit_exact` in thread / manual / MTP variants: 0 of 6,952,960 logits and 0 ids differ; `cache_spec_exact`: 392 rounds, 0 mismatching runs).

`scripts/bench/m41_run.sh iq4xs m41c_iq4xs` (via `systemd-run --user --unit=maavo-m41c-bench`): no `FAILED` line, all 12 prompts "exact" (every speculative output equals the plain greedy output). Output: `bench/results/m4.1/m41c_iq4xs/` (the script writes below `bench/results/m4.1/`); the run log is `bench/results/m4.1c/m41c_run.log`. Same configuration as `m41b_iq4xs` (189 slots per layer x 41 layers, same profile). Medians of 3 runs of 256 tokens, tok/s as printed; table made with `scripts/bench/m41_compare.py`:

| prompt | plain m41b | plain m41c | delta % | spec a m41b | spec a m41c | delta % |
|---|---|---|---|---|---|---|
| chat_1 | 103.05 | 103.55 | +0.49 | 134.12 | 135.34 | +0.91 |
| chat_2 | 104.80 | 104.86 | +0.06 | 129.45 | 130.42 | +0.75 |
| chat_3 | 105.06 | 104.75 | -0.30 | 126.65 | 126.68 | +0.02 |
| code_1 | 103.32 | 103.13 | -0.18 | 131.86 | 132.36 | +0.38 |
| code_2 | 104.48 | 103.81 | -0.64 | 133.55 | 135.55 | +1.50 |
| code_3 | 103.33 | 103.00 | -0.32 | 129.56 | 129.40 | -0.12 |
| math_1 | 104.77 | 104.41 | -0.34 | 153.33 | 153.57 | +0.16 |
| math_2 | 104.73 | 104.33 | -0.38 | 147.82 | 147.50 | -0.22 |
| math_3 | 104.74 | 104.48 | -0.25 | 146.98 | 148.76 | +1.21 |
| ml_de | 104.61 | 104.44 | -0.16 | 130.04 | 131.10 | +0.82 |
| ml_sv | 103.81 | 103.58 | -0.22 | 136.86 | 137.88 | +0.75 |
| ml_zh | 102.88 | 102.66 | -0.21 | 116.79 | 117.11 | +0.27 |

Mean delta: plain **-0.21 %** (range -0.64 .. +0.49), spec adaptive **+0.54 %** (range -0.22 .. +1.50). The plain range of the three timed runs inside one block was already about 1..2.5 tok/s in M4.1b (section 3.1 there), so these differences are inside the run-to-run spread; **I see no cost of the fixes and did not isolate a cause for the small mean shifts** (the spec gain of +0.54 % is as unexplained as the plain loss; I make no claim for either).

Per-token latency runs (`lat_*`, one cold 511-token run each): decode 91.97 / 90.91 / 95.55 tok/s against 90.54 / 91.18 / 95.53 in M4.1b; medians 11.006 / 11.111 / 10.318 ms against 11.046 / 11.066 / 10.324 ms. The 78.040 ms outlier token of chat_1 in M4.1b is not present now (max 14.924 ms); one run, so I do not claim a cause. The teacher-forced single-token **prefill** rate printed in the same files is lower than in M4.1b (41.21 / 61.93 / 63.66 tok/s against 50.29 / 69.86 / 74.17 for chat_1 / code_1 / math_1; 39..91 tokens, cold start, one run each); I did not investigate it, it is not the decode rate and the decode figures above do not show it.

Seeding: 478..479 ms (shader copies) against 502 ms (M4.1b DMA).

## 7. Files

Changed: `src/kernels/hip/{cache_ops.hip,window_common.h,persistent_params.h}`, `src/engine/{expert_cache.h,expert_cache.cpp,engine.h,engine.cpp}`, `src/tools/run/main.cpp` (`--cache-audit`, `--cache-dma-quiesce`, audit / bad-pointer counters in the cache printout), `tests/test_gpu_cache.cpp` (env `MAAVO_CACHE_AUDIT`, `MAAVO_CACHE_DMA_QUIESCE`). New: `scripts/bench/m41c_dma_ab.sh`, `scripts/bench/m41_compare.py`. Results: `bench/results/m4.1c/` (`ctest_all.log`, `ab_dma_quiesce*`, `ab_dma_free*`, `m41c_run.log`), `bench/results/m4.1/m41c_iq4xs/`.

New public API: `EngineOptions::{cache_dma_quiesce, cache_audit}`, `ExpertCacheStats::{audit_runs, audit_bad, device_bad_ptr}`, `ExpertCache::{PassGuard, poison, device_errors, audit, upload_words}`. `PLayer::pad0` became `blk`; `PLayer` gained `xrng`; `Ctl` gained `bad_ptr, bad_blk, bad_id, bad_k, bad_val` (taken from its padding).

## 8. Not done / open

- No fault-injection test of the range check / fallback (section 3); no IQ3_XXS run (the file has still never run in an engine mode); no separate test of item 1 against item 2 as the fix of the M4.1 failure (section 5); the residual DMA writes to dense weights, `PLayer` / `PGlobalW` blocks and `Ctl` (section 2).
- The persistent (M3.2) and per-op kernels still read tables with plain struct loads (they cannot run with the cache).
