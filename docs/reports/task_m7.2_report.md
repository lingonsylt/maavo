# Task M7.2 report: KV / indexer storage that grows with the context, int8 KV automatic above 64K

Machine: RX 7800 XT (gfx1101), UD-IQ4_XS, expert-cache mode, updated MTP (`--mtp-file mtp-Qwen4-35B-A3B-Q4_K.gguf`), spec decode adaptive kmax 3, 256 decoded tokens, 2 runs per row (medians as printed by `maavo-long`). Logs: `bench/results/m7.2/` (names per row). Build: `build_m72`. Nothing committed, `MASTER_PLAN.md` untouched, no OS `#ifdef`.
Prompt protocol is M7.1's (`bench/long/long_corpus.txt` + "Summarise the text above in detail"), one configuration `--ctx 131344` for every depth.

## Summary

| Item | Result |
|---|---|
| Growable KV / indexer / idxraw / pooled storage | **Done.** HIP virtual memory: per layer and buffer a virtual range for max_ctx, 2 MiB physical chunks mapped as the context grows. Memory comes from free VRAM above `cache_reserve_mib`, then from the top slot rows of the expert cache (retired for good). No kernel changed. |
| Slots per layer, one 128K-capable config (ctx 131344) | 4K: **189** (M7.1: 142) / 32K: **181-182** / 128K: **161-162** (M7.1: 163 with int8, 142 with F16) |
| idxraw ring buffer | **Not done** (section 4). |
| int8 KV automatic above 64K | **Done**: on iff max_ctx > 65536 and window exec mode, logged at open; `--kv-int8 1/0` forces it (`maavo-run`, `maavo-server`, `maavo-long`). |
| Exactness at short context | logits of the last 128 positions and 64 greedy tokens **identical** to the M7.1 engine (mean KL 0, max abs diff 0.0, 128/128) at L=4096 and at L=20000 (the latter crosses two growth steps with slot retirement). |
| ctest | **18 of 18 pass** (`ctest_full.log`). A first run failed, see section 5. |
| Needles 32K/64K/128K | F16: **9 of 9**. Auto (int8 above 64K): 8 of 9 in the batch; the miss (128K, depth 0.9) is found on a re-run with a 512-token answer budget (section 6). |
| Prefix cache | outputs identical with and without reuse, first-token logits diff exactly 0, 5 of 5 turns (small and large replay). |
| Decode at 32K, spec adaptive | **108.27 tok/s (F16)**, 106.79 (int8) in the 128K-capable config. **Target 120 not met.** |

## 1. Design

**Why virtual memory.** The kernels address KV as `base[pos * row]` in about 80 places (decode, window, MTP, batched prefill). Paging with a page table would change all of them. With HIP VMM (`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess`, probed first with a standalone test: granularity 2 MiB recommended, 4 KiB minimum, map, kernel write, unmap and remap work) each buffer keeps its contiguous address range and the same pointers; only the physical backing grows. Numerics cannot change because no kernel changed. `src/gpu/vmm.h` (new) is the helper (`VmmRegion`: reserve, `map_to`, `unmap_to`).

**KV regions** (`Engine::Impl::kv_*`, `engine.cpp`): per QSA layer (10 trunk + the MTP block) six regions: K, V, int8 scales Ks/Vs (int8 only), idxraw, pooled keys, all with the old byte formulas. `kv_ensure(npos)` is the one range check in front of every kernel launch that touches KV (`eval`, `eval_persistent`, `eval_window`, `mtp_draft`, `mtp_draft_sampled`, `prefill`): it throws if npos exceeds max_ctx, otherwise maps up to `max(npos, mapped + kv_grow_step)` positions (step 2048 = one 2 MiB chunk of K). New chunks are zeroed by a shader fill (`cache_zero`), not by the DMA engine. Modes without the cache (VRAM, host-pinned) map the whole max_ctx at open (no way to give memory back). In cache mode `kv_initial_positions` (8192, about 205 MiB F16) are mapped before the cache is sized.

**Where the memory comes from.** `need` bytes are free if `free VRAM - cache_reserve_mib >= need`. Otherwise `ExpertCache::retire(n)` retires the top `n` slot rows of every layer for good and the arena chunks above are unmapped and returned to the driver; the loop repeats until the need is covered (at most 8 tries) or throws `unavailable: ...` (no fallback; also when fewer than lend+4 slots would remain).

**Slot-major arena** (`expert_cache.*`, `setup_cache`): the cache arena changed from layer-major to slot-major: slot s of layer l at `base + s * pitch + prefix_l`, `pitch` = bytes of one slot over all 41 layers (about 66.7 MiB). Slot row s is one contiguous block, so both lending (M6.2: top K rows, contiguous scratch for the batched prefill) and retirement take whole top rows. The arena is a VmmRegion with 8 MiB chunks; chunks above the retired rows are unmapped.

**Epoch and lending rules kept** (M4.1c / M6.2): `retire()` runs only between passes, with nothing lent (asserted, `logic_error` otherwise); it drains the policy thread (`sync()`, parked restores dropped), demotes every expert held by the retired slots with a shader table write (same batched `cache_set_entries` as `lend()`), waits for the stream, checks `pass_done == launch_seq`, marks the slots busy for good (excluded from every free-slot / victim search like lent slots), then rewrites the range-check records (`PCacheRng`: `arena_hi` = end of the active rows, so retired rows, which now hold KV, are outside the allowed range). The lendable block moves down below the retired rows (`lend_first()`) and the Prefiller is re-attached there. `ExpertCache` zeroes the whole arena once with the shader at construction; all slot writes stay shaders.

**Weaker check, unchanged from M6.2:** a table pointer must lie between layer l's slot 0 and the end of the active rows, so a pointer into another layer's slot of the same arena still passes. `--cache-audit` was not run in this task.

**int8 automatic** (`Engine::open`): `EngineOptions::kv_int8` is now `-1 auto / 0 F16 / 1 int8` (was bool); auto = int8 iff `max_ctx > kv_int8_auto_ctx` (65536) and exec mode is window. Logged: `engine: KV cache int8 (auto: max_ctx 131344 > 65536)`; forced values log `(forced by the option)`. Forcing int8 outside window mode throws as before. Tools: `--kv-int8 {-1,0,1}` in `maavo-run`, `maavo-server`, `maavo-long` (default -1). Short-context tests run with max_ctx at or below 64K and therefore F16; the exactness check forces F16 with `--kv-int8 0`.

## 2. Results

Single configuration `--ctx 131344` for all depths. Spec adaptive and plain decode tok/s are medians of 2 runs, 256 tokens; slots are the per-layer slot count printed by the cache line of the spec run (after prefill, decode and growth). Logs: `depth_depth_auto.log` (auto = int8 here), `depth_depth_f16.log` (`--kv-int8 0`), `depth_depth_i8.log` (`--kv-int8 1`, same configuration as auto).

| Depth | Config | Slots/layer | Plain tok/s | Spec tok/s | committed/round | M7.1 spec (slots) |
|---|---|---|---|---|---|---|
| 4K | F16 | 188 | 86.07 | 110.90 | 2.008 | 109.49 (142) |
| 4K | int8 (auto) | 189 | 87.10 | 109.43 | 2.073 | |
| 32K | F16 | 177 (178 after prefill) | 83.33 | **108.27** | 1.796 | 106.01 (142); 113.27 with a 33K ctx (179) |
| 32K | int8 (auto) | 181 (182 after prefill) | 84.00 | 106.79 | 1.889 | 105.54 (int8, 142+) |
| 128K | F16 | 140 | 74.99 | 96.31 | 2.198 | 96.57 (142) |
| 128K | int8 (auto) | 161 (162 after prefill) | 77.37 | 101.66 | 2.217 | 101.97 (163) |

Run-level values (`run 1 / run 2`, spec): 4K F16 109.20 / 111.61 (earlier identical-config run `depth_f16a.log`), 32K F16 107.92 / 109.58 (`depth_f16a.log`), 32K auto 104.94 / 106.79, 128K auto 99.23 / 101.66, 128K F16 see `depth_depth_f16.log`.

- **Target ≥120 tok/s at 32K: not met.** Best median 108.27 (F16), best single run 109.58. M7.1's 113.27 was the second of two runs whose committed tokens per round were 1.735 and 2.277 on the same prompt (`depth_ctx33k.log`: 105.93 / 113.27); here the same prompt gives 1.711 to 1.889. So the spec acceptance of a run, not the slot count, explains most of the spread between 105 and 113, and slots are now higher than in the 33K-context row (177 to 182 vs 179) without a visible gain. I did not find a cause for the run-to-run difference in committed tokens per round.
- Slots per layer do what the task asked: 189 at short context (M6.2/M7.1: 142 at a 128K allocation), 177 to 182 at 32K (the KV needed there is 528 to 836 MiB), 140 to 162 at 128K.
- **128K** is within noise of M7.1 (96.31 vs 96.57 F16; 101.66 vs 101.97 int8): the cache has the same slots when the KV is fully grown, as expected.
- Plain decode at 4K to 32K is a little higher than in M7.1's 142-slot rows, in line with the slot count.
- Prefill tok/s in these logs varies from run to run by up to 2x (32K: 1155 to 2580 tok/s; the first run of a length includes cold page-in of the pinned expert store and the batch shared the machine with other agents' CPU work). I did not isolate it; use the prefill numbers of M6.2 for speed claims. For comparison the same binary measured 2579.9 tok/s at 32K in `depth_f16a.log`.
- Growth cost: each growth step calls `retire()` when memory has to come from the cache and always waits 30 ms in `VmmRegion::settle()` (section 5). Not measured separately; during decode that is a stall once per 2048 positions.

## 3. Exactness and tests

- `scripts/bench/m72_exact.sh` (old binary `build_m71`, new `build_m72`, `--no-mtp --kv-int8 0`, logits of the last 128 positions after L tokens plus 64 greedy tokens): L=4096 (ctx 4224) and L=20000 (ctx 131344, which maps 8192 then 20000 then 22048 positions and retires 5 then 2 slot rows: 199 to 192 slots): `CMP 128 positions: mean KL 0.000000 ... top-1 agreement 128/128, max |logit diff| 0.0000, logit rel L2 0`, greedy tokens identical (`exact_4096_4224.log`, `exact_20000_131344.log`). The spec path is covered by ctest (below), which compares speculative and plain output exactly.
- ctest: 18 of 18 passed (`ctest_full.log`, 1283.8 s; gpu_spec 609 s vs 638 s in M7.1).
- Needles (`m72_final.sh`, `--no-mtp --n 256`, same wording as M7.1): F16 9 of 9 (`needle_f16.log`). Auto (int8 above 64K, so int8 for these runs): 32K and 64K 6 of 6, 128K depth 0.1 and 0.5 found, depth 0.9 **missed** in the batch (`needle_auto.log`): the answer was still reasoning ("... No release note." for every document it walked through) when the 256-token budget ended. The same needle with `--n 512` was found (`needle_auto_n512.log`; the tag index differs between runs, so this is not the same tag). F16 found the same position in the batch; M7.1 had int8 9 of 9. One miss at one position is within what changing numerics can do, but it is a single observation either way; I did not repeat it.
- Prefix cache (`--mode prefix`, F16 KV): small replay `prefix_small_extend.log` 5 of 5 turns identical, first-token logits diff exactly 0, TTFT full vs reuse 1.41x, 1.45x, 2.42x, 3.13x, 3.93x; large replay with 60000-character tool results `prefix_large.log` 5 of 5 identical, 3.44x, 0.83x, 1.87x, 1.79x, 4.59x. Turn 2 of the large replay was slower with reuse (11116.9 ms vs 9262.4 ms full); the timings in this batch were noisy (full prefill of turn 5 took 58.3 s, 42.5 s in M7.1) and I did not repeat it. The server prefix-reuse path is exercised by ctest `gpu_backend` and `server_api` only; I did not rerun `m71_server.sh`.

## 4. idxraw ring buffer: not done

Reading the code, the raw indexer keys are read only by the pooling kernels (`qsa_pool`, the window kernel's pooling in `window_common.h`, `decode_persistent.hip`, `pf_qsa_pool`), and each reads the four rows of the block that has just completed, so the forward path needs only the last few rows plus the current prefill chunk. A ring of at least chunk+4 rows would work for decoding and prefill. Two things still need the older rows or their partial block: truncation (`prefix_restore` to a checkpoint position that is not a multiple of 4, speculative rollback across a block boundary) and `state_snapshot` ("idxraw" dumps). A correct ring therefore also needs the partial-block rows stored in every prefix checkpoint, a guard in the live-continue path and changes in the four pooling kernels or a sliding VMM window. The saving is the M7.1 estimate: 11 layers × 32 MiB = 352 MiB at 128K, which is about 5 slots per layer (+3% of the experts) and, from the int8 comparison (21 slots gave +5 tok/s at 128K), roughly +1 tok/s there and nothing at 32K. I judged the risk (GPU page faults, checkpoint exactness) too high for that gain in this task and did not implement it. A VMM-based variant (unmap the chunks behind a window of 2 chunks, no kernel change) fits the structure now.

## 5. Findings and hazards (read before relying on the VMM path)

1. **GPU memory access fault ("Page not present") on freshly mapped VMM memory.** First full ctest run: `gpu_spec` aborted with `Memory access fault by GPU node-1 ... Reason: Page not present`, reproducible in the second to fourth engine of one process (`maavo_gpu_tests spec_`), never when the failing test ran alone, never with `AMD_SERIALIZE_KERNEL=3` or `HIP_LAUNCH_BLOCKING=1`. The fault address was always inside a 2 MiB chunk that had just been mapped and was being zeroed (offset 0x18000 to 0x56000 into the chunk). What did not help: `hipDeviceSynchronize` after `hipMemSetAccess`; replacing `hipMemsetAsync` with a shader zero fill; sleeping after engine teardown; not freeing the VA. What did: a wait after the batch of maps and before the first kernel touches the memory (3 ms: 2 of 2 runs of `spec_` passed, `spec_f15_*.log`). `VmmRegion::settle()` does `hipDeviceSynchronize` plus a **30 ms** sleep and is called once per batch of maps (`kv_map_to`, and after the arena map). With it the full ctest suite passes. **The cause is not established**; page-table update latency in the driver is the working hypothesis. The margin is ten times the shortest wait that I saw pass, from a sample of two. If a similar fault ever appears in a long run, this is the first place to look.
2. `hipMemUnmap` does not wait for work in flight, unlike `hipFree`: `VmmRegion` calls `hipDeviceSynchronize` before unmapping (found while chasing 1; not the cause of it).
3. The Prefiller still zeroes its lent scratch with `hipMemsetAsync` and still has a few device-to-device `hipMemcpyAsync` into lent memory (M6.2's "assumed fill/blit kernels, not SDMA" assumption). That memory is now VMM-backed. Given finding 1 I cannot rule out that these are affected; no fault occurred in any batched prefill I ran (all depth and needle runs, ctest `gpu_prefill`, `gpu_backend`).
4. `kv_ensure` maps chunk-rounded sizes, so KV is a little above the formula (pooled: at least one 2 MiB chunk per layer and buffer). Reads past the last valid position by kernels (none observed) would fault instead of silently reading a neighbouring buffer as before; the tests and runs here saw none.
5. Retiring slots is irreversible within a run: after a 128K context the cache stays at 161 slots even when the next conversation is short. `Engine::reset()` does not give KV back. Not handled (a later task could unmap KV on reset and return rows).
6. Mid-prefill growth is not needed (the whole prompt is mapped before the first chunk), so a 128K prefill retires its slots once at the start (181 to 162 at 131072 in the auto row) and the lend block then sits below them.

## 6. Caveats

- All numbers are single sessions on a shared machine (other agents compiled and ran CPU work during some of the batch); 2 runs per row, medians of 2.
- The int8 parity question of M7.1 (KL not separable from the noise floor) is untouched; int8 above 64K is justified by the needle results only: 9 of 9 in M7.1, 8 of 9 plus a found re-run here.
- `--kv-int8` semantics changed from a bool to a tri-state; tests that set `eo.kv_int8 = true` still mean "on".
- The "old engine" of the exactness check is the `build_m71` binary as it was left by M7.1.

## 7. Files touched and how to run

Code: `src/gpu/vmm.h` (new), `src/engine/engine.h` / `engine.cpp` (growable KV, `kv_ensure`, slot-major arena setup, int8 auto, stats fields `cache_slots_initial`, `cache_slots_retired`, `kv_mapped_bytes`, `kv_positions`, `kv_int8_resolved`), `src/engine/expert_cache.h` / `.cpp` (slot-major pitch, `retire()`, `write_rng()`, lend block follows `lend_first()`), `src/tools/{run,server,long}/main.cpp` (`--kv-int8`).
Scripts: `scripts/bench/m72_depth.sh`, `m72_run.sh`, `m72_exact.sh`, `m72_final.sh`. Results: `bench/results/m7.2/` (the `spec_f12_*`, `spec_f15_*`, `spec_fault7`, `exact_blocking` logs document the fault chase in section 5).
Run (through the GPU lock): `systemd-run --user --unit=maavo-m72-final --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m72_final.sh build_m72`; exactness: `scripts/gpu_run.sh scripts/bench/m72_exact.sh build_m72 build_m71 <L> [<ctx>]`.
