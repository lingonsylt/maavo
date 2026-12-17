# Task M6.6a report: route-aware expert staging for prefill chunks

Status: built, exact, and on by default (`MAAVO_PF_RSTAGE=1`). The old path stays behind `MAAVO_PF_RSTAGE=0`. Results are in `bench/results/m6.6a/`. Every timing in this report is a paired, interleaved A/B (ABBA) inside one lock hold, with `uptime` logged at the start and the end.

## Summary

1. **Touched-expert counts [MEASURED].** The answer depends strongly on the text, and the M9.6 estimate of 2–10 holds only for prose:
   - **Prose** (`long_corpus.txt`, 32K depth): 2.7 / 1.8 / 2.3 / 6.8 of the 86 non-resident experts per layer at 64 / 128 / 256 / 512 tokens.
   - **Code-like text** (repository files): 26 / 32 / 37 / 42.
   - **Real agent-replay turns in maavo-server** (150–650 new tokens): 44–72 of about 98.
   - The old path copies all 86–98 per layer.
2. **Copy engine [MEASURED].**
   - The staging copies are neither SDMA nor ROCclr blits. They are our own shader, `pf_stage_gather` (24 workgroups). This is by design: the cache rule since M4.1/M4.1c is that only shaders write slot memory, and the staging buffers are lent cache slots.
   - The `__amd_rocclr_copyBuffer` kernels in the traces come from the small device-to-device `hipMemcpyAsync` calls. They are present in every mode and are not staging.
   - Moving the old path's staging to `hipMemcpyAsync` H2D, which rocprofv3 shows as memory copies with no extra kernels, removes the 2.2–3.5× slowdown of the other kernels (profile). It is slower where the copy is the critical path (+14.7 ms at 64 tokens) and faster where it is hidden (−59.3 ms at 1024, −34.2 ms at 4096).
   - Once staging is route-aware, DMA gives nothing at 64 / 256 tokens and costs +3.3 ms at 1024 and +25.8 ms at 4096 (host-issued variant). The shader copy is kept.
3. **Built.**
   - After the sort of each layer, a device kernel (`pf_stage_plan`) lists the routed non-resident experts.
   - A shader gather on the copy stream copies exactly those, reading the count from the device (`pf_stage_gather_n`).
   - The gate/up GEMM is split into the tiles of experts that are not staged and the tiles of staged experts. The first part and the shared expert run while the copy is in flight.
   - The host never synchronises.
4. **Exact.** The logits are bit-identical to the old path. A new ctest covers 2048- and 48-token chunks, cache-overflow (zero-copy) experts, the split and no-split variants, and both DMA variants (opt-in). The output is deterministic: the run-to-run next tokens are identical.
5. **Speed, prose at 32K depth (final A/B, load 2.04 at start, 2.76 at end):**

   | tokens | old (ms) | route-aware (ms) | B − A | 95% CI |
   | --- | --- | --- | --- | --- |
   | 64 | 214.1 | 55.1 | −159.73 ms (−74.4%) | [−161.63, −157.82] |
   | 128 | 215.0 | 72.0 | −142.93 ms (−66.5%) | [−143.05, −142.81] |
   | 256 | 218.5 | 103.8 | −116.38 ms (−52.9%) | [−120.52, −112.25] |
   | 1024 | 358.2 | 302.9 | −55.33 ms (−15.4%) | [−56.10, −54.55] |
   | 4096 | 1166.3 | 1138.3 | −26.72 ms (−2.3%) | [−31.53, −21.92] |

   - Code text: −115.9 ms at 64 tokens (220.4 → 109.0 ms).
   - Long chunks do not get slower; they gain 2–15%.
6. **Agent replay in maavo-server [MEASURED].** Greedy, 16 turns, tool results of 60–500 tokens, prefixes of 29–38K. The prompts were identical in both runs.
   - Prefill went from 4,851 to 4,750 ms in total over turns 1–15 (mean −6.7 ms per turn); TTFT went from 5.23 to 5.13 s in total.
   - The server gains little because a real turn routes to 44–72 of the about 98 non-resident experts per layer (item 1). The routed copy is then nearly as large as the old full copy, and it sits after the router instead of one layer ahead.
   - The server also has fewer experts resident than the bench: 188 slots at ctx 131K, of which the top 24 per layer are lent to the 4096-token prefill scratch. The bench has 198 slots and lends about 8.
   - See section 7 for what would help.

## 1. Touched-expert counter

`MAAVO_PF_TOUCHSTAT=<file>` (off by default; it synchronises after every layer's sort, so it is not for timing runs). It writes one line per (chunk, layer): `T pos0 layer routed routed_nonresident all_nonresident` and then the token count of each routed non-resident expert. Residency is the policy's view (`ExpertCache::resident`) at the time of the sort. The summary script is `scripts/bench/m66a_touch_summary.py`.

**Prose** (`bench/long/long_corpus.txt` at 32768, 2 runs of the same tokens, 80 (chunk, layer) rows per size; `touch_32k_summary.txt`):

| T | routed distinct | routed non-resident: mean / median / p90 / max | per chunk | all non-resident | tokens per routed non-resident expert: 1 / 2 / 3–4 / 5–8 / >8 |
| --- | --- | --- | --- | --- | --- |
| 64 | 51.7 | 2.73 / 2 / 7 / 10 | 109 | 86.0 | 59% / 19% / 20% / 1% / 0% |
| 128 | 63.6 | 1.80 / 1 / 4 / 11 | 72 | 86.0 | 71% / 11% / 13% / 3% / 1% |
| 256 | 75.7 | 2.33 / 2 / 5 / 7 | 93 | 86.0 | 69% / 17% / 11% / 2% / 0% |
| 512 | 99.5 | 6.79 / 6 / 10 / 21 | 272 | 86.0 | 58% / 19% / 12% / 8% / 3% |

**Code-like text** (`code_corpus.txt`: the repository's src, docs and script files in a seeded random order, each wrapped as a `<tool_result>`; at 32768, 1 run; `touch_code_summary.txt`):

| T | routed distinct | routed non-resident: mean / median / p90 / max | per chunk | all non-resident | 1 / 2 / 3–4 / 5–8 / >8 |
| --- | --- | --- | --- | --- | --- |
| 64 | 90.5 | 26.05 / 26 / 37 / 43 | 1042 | 86.0 | 33% / 15% / 19% / 15% / 18% |
| 128 | 119.1 | 32.02 / 34 / 48 / 53 | 1281 | 86.0 | 25% / 16% / 15% / 17% / 26% |
| 256 | 138.3 | 37.02 / 39 / 58 / 63 | 1481 | 86.0 | 22% / 13% / 14% / 15% / 35% |
| 512 | 156.2 | 42.05 / 46 / 67 / 70 | 1682 | 86.0 | 18% / 10% / 14% / 13% / 46% |

**Agent replay in maavo-server** (the `rs1touch` server of section 6, prefixes 29–38K; chunk sizes grouped by hundreds; `touch_replay.txt`). The 1-token rows are the `lone_last` chunks (M6.3), which read zero-copy.

| chunk tokens | chunks | routed distinct | routed non-resident: mean / p90 / max | all non-resident | 1 / 2 / 3–4 / 5–8 / >8 |
| --- | --- | --- | --- | --- | --- |
| 1 | 6 | 8.0 | 1.78 / 4 / 6 | 98.0 | 100% / 0 / 0 / 0 / 0 |
| 150 | 1 | 167.6 | 44.05 / 54 / 63 | 99.0 | 31% / 18% / 19% / 16% / 17% |
| 205 | 1 | 182.9 | 50.77 / 66 / 72 | 99.0 | 25% / 16% / 20% / 18% / 21% |
| 300–399 | 7 | 201.3 | 59.77 / 72 / 86 | 97.7 | 21% / 14% / 17% / 18% / 30% |
| 400–499 | 3 | 205.8 | 63.06 / 75 / 90 | 98.3 | 19% / 12% / 16% / 19% / 33% |
| 500–599 | 2 | 214.7 | 68.16 / 79 / 90 | 97.5 | 17% / 11% / 15% / 19% / 38% |
| 600–699 | 1 | 217.4 | 71.78 / 81 / 89 | 99.0 | 15% / 10% / 14% / 17% / 45% |

The M9.6 corpus model (2–10 at 64 tokens) matches prose. Code and agent turns spread over 2–4× more distinct experts per chunk, and most of the extra ones are outside the resident set. The bench text understates the routed copy by an order of magnitude for agent traffic.

## 2. Copy engine

**What the staging copy is (code + trace).**
- `prefetch()` launches `pf_stage_gather`, a 24-workgroup shader that reads the pinned store through its device-visible address and writes the staging buffer. `pf_copy_rows` (one block) copies the index table.
- No `hipMemcpyAsync` is involved. This follows the M4.1c rule (`expert_cache.h`): the staging buffers are lent expert-cache slots, and slot memory is written only by shaders. SDMA refills failed in M4.1 (wrong tokens, page faults, a MES hang); M4.1c fixed that without separating the two candidate causes.

**rocprofv3** (`--kernel-trace --memory-copy-trace`, 64 tokens at 32K, including warm-up and state load; `trace_r*_s*/`):

| mode | `pf_stage_gather` / `_n` | H2D memory copies | `__amd_rocclr_copyBuffer` |
| --- | --- | --- | --- |
| old, shader (default before this task) | 80 dispatches, median **4,939.6 µs** each (86 experts × 1.70 MB = 146.5 MB in 4.94 ms ≈ 29.7 GB/s) | 805 (median 77.6 µs; these are not staging) | 316 (median 5.8 µs) |
| old, `MAAVO_PF_STAGE_SDMA=1` | none | 5,314 (4,509 more; the staging copies take about 410 ms more copy time over 80 layer copies, about 5.1 ms per layer) | 316 |
| route-aware (shader) | `pf_stage_gather_n` 80, median **449.7 µs** (the 512-token warm-up plus the 64-token run); `pf_stage_plan` 80 × median 4.7 µs | 805 | 318 |

- With `MAAVO_PF_STAGE_SDMA=1` no extra kernel appears, so `hipMemcpyAsync` H2D from the pinned store runs on a copy engine rather than as a blit kernel.
- rocprofv3 does not name the engine. "SDMA" means "not a kernel" here.
- The `__amd_rocclr_copyBuffer` kernels are in every mode in the same number. They are the device-to-device `hipMemcpyAsync` calls (the `route_log` records and the GDN history and conv snapshots of the prefill, and the state load). I did not attribute them per call site.

**Effect on the other kernels** (`--prefill-prof`, last run, 32K depth, ms per chunk; the profile serialises the main stream, so read it as a guide; `prof_table.md`):

| phase | old shader 64 | old SDMA 64 | route 64 | old shader 1024 | old SDMA 1024 | route 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| hc down gemm | 12.6 | 4.1 | 3.8 | 22.9 | 19.2 | 18.8 |
| hc up+mix | 7.9 | 2.9 | 2.5 | 22.8 | 16.0 | 14.3 |
| gdn gemm in | 10.7 | 5.0 | 4.9 | 62.0 | 42.6 | 41.7 |
| gdn gemm out | 7.8 | 2.6 | 2.5 | 24.8 | 15.6 | 15.1 |
| moe router gemm | 8.6 | 3.8 | 3.6 | 8.2 | 8.5 | 8.3 |
| qsa attn | 17.5 | 3.2 | 3.1 | 28.7 | 30.1 | 29.2 |
| qsa score | 2.4 | 0.6 | 0.6 | 17.1 | 7.9 | 7.6 |
| moe route+sort (contains the wait for the copy in the old path) | 63.7 | 167.0 | 1.6 | 3.5 | 5.0 | 3.7 |
| moe gate/up (+ staged part) | 21.8 | 9.0 | 11.8 + 1.3 | 46.3 | 47.1 | 57.7 + 3.8 |
| experts staged per chunk | 3440 | 3440 | 95 | 3440 | 3440 | 723 |

The 2.2–3.5× slowdown of the unrelated kernels (M9.6) is caused by the 24-workgroup gather running beside them. With the DMA engine doing the same copy, or with route-aware staging copying 2.4 instead of 86 experts per layer, those kernels run at their uncontended speed. The finer mechanism (CU occupancy against fabric and PCIe-read pressure) was not separated.

**A/B of the copy engine** (`MAAVO_PF_STAGE_SDMA:0:1` with `MAAVO_PF_RSTAGE=0`, i.e. the old path; `sdma_32k.log`; load 2.88 at start, 3.75 at end, so above the limit at the end):

| tokens | shader | SDMA | B − A | 95% CI |
| --- | --- | --- | --- | --- |
| 64 | 214.2 | 229.7 | +14.71 ms | [11.97, 17.45] |
| 256 | 218.1 | 231.5 | +12.42 ms | [9.21, 15.63] |
| 1024 | 357.5 | 297.6 | −59.26 ms | [−60.83, −57.69] |
| 4096 | 1162.0 | 1127.7 | −34.19 ms | [−38.97, −29.42] |

When the copy is the critical path (short chunks), the DMA engine is slower than the gather shader (about 5.1 against 4.94 ms per 146 MB). When it is hidden, removing the contention pays.

**Route-aware with DMA copies** (`MAAVO_PF_RSTAGE=3`: the plan writes the list to pinned host memory and the host waits for the plan event after enqueuing the not-staged work, then issues `hipMemcpyAsync` per run of consecutive experts; A/B `MAAVO_PF_RSTAGE:1:3`, `ab3_r1r3.log`, load 2.88 at start, 3.18 at end):

| tokens | 64 | 256 | 1024 | 4096 |
| --- | --- | --- | --- | --- |
| B − A (ms) | −0.32 [−4.14, 3.49] | −1.46 [−6.94, 4.03] | +3.33 [2.03, 4.63] | +25.78 [20.10, 31.47] |

**Decision: shader copies stay.** With route-aware staging the copy is small enough that the contention no longer shows. The host wait per layer costs more than DMA saves. DMA would also reopen the M4.1 coherence question.

The DMA variants passed the bit-exactness test (section 4). Both remain as off-by-default experiment switches (`MAAVO_PF_STAGE_SDMA=1`, `MAAVO_PF_RSTAGE=3`); consider removing them. `HSA_ENABLE_SDMA`, `hipMemcpyWithStream` and the `hipExtMemcpy*` variants were not tried, because the shader copy already wins once the volume is small.

## 3. What was built

`src/kernels/hip/prefill_ops.hip` (appended at the end; the GDN scan kernels are not touched):
- **`pf_stage_plan`** (1 block × 256 threads, one expert each, about 4.7 µs). For layer l after `pf_sort_prefix`:
  - An expert is routed and non-resident when `counts[e] > 0` and its table gate pointer lies in the pinned host store's range (`PCacheRng.host_lo..host_hi`, 64-bit atomic load as in `pf_resolve`).
  - A prefix scan gives each such expert, in expert order, a staging record k < `stage_cap`. It writes `stage_idx[e]`, `list[k]` and the staged count. Experts beyond the cap keep `stage_idx = -1` and are read zero-copy, as in the old overflow.
  - It partitions the tile list of `pf_sort_prefix` into the tiles of experts that are not staged (A) and of staged experts (B), each in the original order, with their counts.
  - It accumulates staged and overflow counts for the statistics.
- **`pf_stage_gather_n`**: `pf_stage_gather` with the record count read from the device.

`src/engine/prefill.cpp`:
- `route_for(T)`: staging on, cache mode, `MAAVO_PF_RSTAGE` > 0 and `MAAVO_PF_RSTAGE_MIN` ≤ T ≤ `MAAVO_PF_RSTAGE_MAX`. The MIN defaults to `stage_min` = 48 and MAX is unlimited. `staging_for(T)` (the old path) now excludes route chunks, so `prefetch()` does nothing for them.
- `moe_layer` in route mode, per layer:
  1. Route, then sort.
  2. `pf_stage_plan`, and an event recorded on the main stream.
  3. On the copy stream: wait for that event, then `pf_stage_gather_n` into staging buffer `il & 1`, and record `ev_copy`.
  4. `pf_resolve` with the plan's `stage_idx`.
  5. The gate/up of the A tiles, then the shared expert.
  6. The main stream waits for `ev_copy`.
  7. The gate/up of the B tiles (grid `min(max_tiles, stage_cap + NP / 128 + 1)`).
  8. The down GEMM and combine, unchanged, over the full tile list.
- The copy for layer l starts only after layer l−1 has finished on the main stream, so the reuse of the two staging buffers needs no `ev_used` wait.
- `MAAVO_PF_RSTAGE`:
  - 0: old path (every non-resident expert one layer ahead).
  - 1 (default): route-aware, gate/up split.
  - 2: route-aware without the split (the shared expert still runs before the wait).
  - 3: as 1 with host-issued DMA copies (experiment).
- `MAAVO_PF_STAGE_SDMA=1`: the old path's copies by `hipMemcpyAsync` (experiment).
- `MAAVO_PF_TOUCHSTAT=<file>`: the counter of section 1.
- All are read per `run()`, like the other `MAAVO_PF_*` A/B switches, and the active combination is printed.
- `PrefillStats::staged_experts` and `zero_copy_experts` now also count the route path, from device counters read once at the end of the call (one extra stream sync per call when the route path ran). In route mode `zero_copy_experts` counts only routed overflow experts; in the old path it counts every non-resident expert beyond the cap.
- Scratch grows by 6 × `max_tiles` + 262 ints (about 15 KB at chunk 4096).

Defaults chosen by measurement:
- **Split versus no split:** `MAAVO_PF_RSTAGE:2:1` at 64 / 256 tokens gave −1.03 ms [−4.73, 2.66] and −1.75 ms [−7.82, 4.32] (`ab3_r1r2.log`), not separable. Mode 1 stays the default because it costs nothing measurable and hides more of a larger routed copy. Mode 2 would be the simpler code if desired.
- **`stage_min`:** route-aware staging below 48 tokens (`MAAVO_PF_RSTAGE_MIN:48:1`, `ab3_min.log`) gave +1.60 ms [−0.03, 3.23] at 1 token, +0.88 ms [0.14, 1.63] at 16 and +0.97 ms [−1.21, 3.14] at 32. It is not faster, so chunks under 48 tokens keep the zero-copy path. A 1-token chunk at 32K costs 35.5 ms and a 16-token chunk 42.1 ms.
- **`rstage_max`:** none needed. The route path wins at 512 / 1024 / 4096 (sections 5 and 6).
- **`stage_cap`:** 96 stays. The largest routed non-resident count seen was 90 (agent replay, section 1) and the old path needs up to 98 at 4096 tokens. A smaller cap would give lent slots back only during prefill. Not changed.

## 4. Exactness

New ctest **`cache_prefill_route_stage_exact`** (`tests/test_gpu_cache.cpp`):
- Setup: UD-IQ4_XS, 64 cache slots per layer, so that the routed non-resident experts overflow the 96-record buffer and the zero-copy overflow is exercised. A 100-token prompt, then a 60-token continuation. Chunk 2048 (one chunk each) and chunk 48 (several).
- Logits are compared bit for bit against `MAAVO_PF_RSTAGE=0`. Log: `test_cache_prefill.log`.

| chunk | staged / zero-copy records: old | route split | route no split | logits differing (prompt + continuation, of 248,320) |
| --- | --- | --- | --- | --- |
| 2048 | 7680 / 12736 | 5597 / 539 | 5597 / 539 | 0 + 0 (split), 0 + 0 (no split) |
| 48 | 19200 / 31872 | 9296 / 293 | 9296 / 293 | 0 + 0, 0 + 0 |
| 2048, DMA variants (opt-in `MAAVO_TEST_STAGE_DMA=1`) | old+SDMA 7680 | route+DMA 5597 | | 0 + 0, 0 + 0 |
| 48, DMA variants | old+SDMA 19200 | route+DMA 9296 | | 0 + 0, 0 + 0 |

Why it is exact by construction:
- The GEMM kernels compute each 128-row tile in its own block, with no reduction across tiles. Splitting the tile list into two launches therefore changes no rounding.
- Every expert's bytes are identical whether they are read from the slot, the staging buffer or the host store.
- The existing `cache_prefill_stage_threshold_exact` (staged against zero-copy, now running the route path) also passes.
- Every A/B and the replay printed the same next token or the same prompts for both sides. In the replay all 16 greedy turns of `rs0` and `rs1` had identical prompt and reuse counts, so the generated text was identical.

The DMA variants write lent slot memory with the copy engine, which the M4.1c rule forbids. They passed here (4 engine opens, 0 differing logits), but this is not proof of coherence. They are opt-in in the test so the default suite never runs them.

## 5. A/B tables

All at 32K depth (`--prefill-incr 32768`; state files `incr32768.state` for prose and `code32768.state` for code, made by the first run of each). Order ABBA, one untimed warm-up per side, A = `MAAVO_PF_RSTAGE=0`, B = 1. Build `build_m66a` (HEAD 331f4da plus this change).

**Final, prose, 5 pairs** (`final_ab_long.log`; load 2.04 at start, 2.76 at end):

| tokens | A median | B median | mean B − A | 95% CI | sd |
| --- | --- | --- | --- | --- | --- |
| 64 | 214.1 | 55.1 | −159.73 (−74.37%) | [−161.63, −157.82] | 1.53 |
| 128 | 215.0 | 72.0 | −142.93 (−66.49%) | [−143.05, −142.81] | 0.10 |
| 256 | 218.5 | 103.8 | −116.38 (−52.87%) | [−120.52, −112.25] | 3.33 |
| 1024 | 358.2 | 302.9 | −55.33 (−15.44%) | [−56.10, −54.55] | 0.62 |
| 4096 | 1166.3 | 1138.3 | −26.72 (−2.29%) | [−31.53, −21.92] | 3.87 |

**Code-like text, 4 pairs** (`ab6_code.log`; load 1.73 at start, 3.07 at end):

| tokens | A median | B median | mean B − A | 95% CI |
| --- | --- | --- | --- | --- |
| 64 | 220.4 | 109.0 | −115.86 (−52.59%) | [−127.16, −104.57] |
| 128 | 221.9 | 117.8 | −109.00 (−49.16%) | [−119.92, −98.07] |
| 256 | 231.0 | 140.7 | −91.64 (−39.76%) | [−97.49, −85.78] |
| 1024 | 374.3 | 344.0 | −33.55 (−8.99%) | [−39.55, −27.55] (computed from the run lines: the summary line was overwritten by interleaved engine output) |
| 4096 | 1167.7 | 1143.1 | −25.10 (−2.15%) | [−27.82, −22.39] |

Earlier prose batches (each above load 3 at the end, consistent with the final one):
- `ab1_32k_short.log`: 64 → −157.22, 128 → −140.56, 256 → −125.42 ms.
- `ab2_32k_long.log`: 512 → −76.63 [−79.46, −73.80], 1024 → −55.33, 4096 → −26.33 ms.

## 6. Agent replay (TTFT per turn)

Command: `scripts/bench/agent_replay.sh` on port 8098 with `TOOLMIN=60 TOOLMAX=500 TURNS=16 SYS_TOKENS=24000 REPLAY_ARGS="--temperature 0"`, warm.
- Servers: `rs0` (`MAAVO_PF_RSTAGE=0`), then `rs1` (`=1`), then `rs1touch` (`=1` with the counter, not timed).
- Production server arguments of `scripts/serve.sh`: ctx 131344, adaptive speculation, prefix reuse.
- Sequential, not interleaved; load 2.96 / 2.53 after the sessions.
- Comparison: `scripts/bench/m66a_replay_cmp.py`, output in `replay_cmp.md`.

| turn | prompt | new tokens | chunks | prefill old (ms) | prefill route (ms) | B − A | TTFT old (s) | TTFT route (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 29324 | 29324 | 8 | 8600 | 8750 | +150 | 8.617 | 8.766 |
| 1 | 29774 | 368 | 1 | 288 | 280 | −8 | 0.292 | 0.284 |
| 2 | 30219 | 386 | 2 | 348 | 346 | −2 | 0.356 | 0.354 |
| 3 | 30852 | 565 | 1 | 322 | 347 | +25 | 0.329 | 0.354 |
| 4 | 31491 | 508 | 2 | 370 | 390 | +20 | 0.378 | 0.398 |
| 5 | 31950 | 356 | 1 | 298 | 284 | −14 | 0.301 | 0.288 |
| 6 | 32480 | 399 | 1 | 305 | 412 | +107 | 0.313 | 0.419 |
| 7 | 32912 | 344 | 1 | 292 | 271 | −21 | 0.366 | 0.345 |
| 8 | 33887 | 464 | 2 | 371 | 366 | −5 | 0.379 | 0.374 |
| 9 | 34387 | 418 | 2 | 356 | 346 | −10 | 0.364 | 0.354 |
| 10 | 34838 | 344 | 1 | 288 | 257 | −31 | 0.293 | 0.261 |
| 11 | 35323 | 319 | 2 | 339 | 314 | −25 | 0.421 | 0.395 |
| 12 | 35866 | 205 | 1 | 286 | 223 | −63 | 0.294 | 0.231 |
| 13 | 36170 | 150 | 1 | 274 | 193 | −81 | 0.350 | 0.268 |
| 14 | 37113 | 633 | 2 | 394 | 418 | +24 | 0.398 | 0.423 |
| 15 | 37652 | 454 | 1 | 320 | 303 | −17 | 0.398 | 0.382 |

Turns 1–15:
- Prefill old 4,851 ms against route 4,750 ms; mean −6.7 ms, median −10.0 ms.
- TTFT 5.23 against 5.13 s; mean −6.7 ms.
- Single unpaired runs, so no CI. Turn 6 (+107 ms) and turn 0 are larger than the bench noise and were not investigated.

"2 chunks" turns are a chunk plus the 1-token `lone_last` chunk. The gain is largest on the smallest turns (150 and 205 tokens: −81 and −63 ms) and near zero from 300 tokens up.

**Why the server gains so little.** In the server, a 300–650-token turn routes to 60–72 non-resident experts per layer (section 1). That is about 3.6–4.3 ms of PCIe per layer at 28 GB/s, against 5.9 ms for the old path's 98. The old path's copy is overlapped one layer ahead; the routed copy can overlap only with the not-staged gate/up and the shared expert of the same layer (about 0.3 to 1 ms).

Two server-side factors make the routed set wider than in the bench:
- 24 slots per layer lent to the 1600 MiB prefill scratch (sized for 4096-token chunks), against about 8 in the bench.
- 188 instead of 198 slots (KV for ctx 131K).

## 7. Observations (not built)

- **Lend less for short chunks.** The server lends the top 24 slots per layer (9.4% of the experts) to scratch sized for 4096-token chunks, even for a 300-token turn. A smaller layout for short chunks would keep about 16 more experts per layer resident during exactly the turns that matter for TTFT. That would shrink both the routed and the old copies. Lend is fixed at `attach()` today, so this is a design change.
- **Hide the routed copy.** For agent traffic, the routed copy (about 140–170 ms per turn) is the floor that remains. The copy engine is idle from the end of layer l's copy to layer l+1's plan: down, combine, the attention block of l+1 and its router.
  - A speculative one-layer-ahead prefetch of a predicted subset into that gap would hide part of it. The plan of l+1 would then copy only the misses of the prediction.
  - Predictors: layer l+1's router applied to layer l's output (the classic predictor), or the previous chunk's routing of l+1 (`route_log`).
  - Exactness would be unaffected, because the plan still uses the true routing. Precision was not measured; the counter would need to log expert ids for that.
- **Bench text.** `long_corpus.txt` makes short chunks look 3–10× narrower in routing than agent traffic. Short-chunk work should also be measured on `code_corpus.txt` (kept in the results folder) or on the replay.
- **DMA rule.** The SDMA staging A/B (section 2) shows the contention effect is real for long chunks with the old path, but route-aware staging already removes it.

## 8. Tests

- Iteration: `maavo_gpu_tests cache_prefill` (2 tests) after every change.
  - `test_cache_prefill.log`: both pass. This run is from the build before the DMA variants were made opt-in, so the variants ran and passed.
  - In the final build the DMA part runs only with `MAAVO_TEST_STAGE_DMA=1`.
- `ctest -L quick`, final build: 7 of 7 passed (`ctest_quick.log`).
- Full `ctest`, final build: 19 of 19 passed.
  - Tests 1–16 are in `ctest_full.log`, including `gpu_cache` (296.6 s) and `gpu_prefill`.
  - That run was stopped by my 10-minute command timeout during test 17, so tests 17–19 (`gpu_sampling`, `gpu_spec_sampling`, `gpu_quick`) were rerun and passed (`ctest_full_17_19.log`).

## 9. Changed files

- `src/engine/prefill.cpp`: the route-aware path, the counter, the DMA experiment switches and the statistics.
- `src/kernels/hip/prefill_ops.hip`: `pf_stage_plan` and `pf_stage_gather_n`, appended at the end of the file.
- `tests/test_gpu_cache.cpp`: `cache_prefill_route_stage_exact`.
- New scripts:
  - `scripts/bench/m66a_run.sh`: prefill batch with an uptime log;
  - `scripts/bench/m66a_touch_summary.py`: counter summary;
  - `scripts/bench/m66a_replay_cmp.py`: per-turn replay comparison.
- `docs/reports/task_m6.6a_report.md`.

Not touched: `prefill.h` (no API change), `expert_cache.*`, the GEMM kernels, the window kernels and the Windows platform code. No OS-specific code was added.

Results in `bench/results/m6.6a/`:
- touch files and their summaries;
- `ab1`–`ab3`, `ab6`, `final_ab_long`, `sdma_32k` logs;
- `prof_*.log` and `prof_table.md`;
- `trace_*`;
- `replay/` and `replay_cmp.md`;
- `code_corpus.txt` and the two `.state` files;
- the ctest logs.
