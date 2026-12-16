# Task M10.2b: eviction policy, incremental park, warm engram shard

Results: `bench/results/m10.2b/` (main tree). Build `build_m102b` (Release, GPU). No kernel, `prefill.cpp` or platform file changed.
Timing validity: load average 2.6–4.4 at the starts of the runs (the load limit is 3); the eviction counts are not timings, the
park timings are stable across the two pairs (below).

## 1. Eviction policy (`--evict-policy predict|lru`, default predict)

- Each session keeps its last arrival time and a moving average of its inter-arrival gaps (weight 1/2 on the newest; the mean gap
  over all sessions stands in until a session has its own). The victim is the session whose predicted next request (last arrival +
  gap) is furthest away. With no estimate at all the largest image goes first.
- The live session being parked is a candidate too: if it is expected furthest away it is dropped (`dropped=sN(policy)`) instead
  of a session that runs sooner. Under round robin this is the Belady choice that LRU cannot make.
- `lru` keeps the M10.2 policy (for the comparison).

Replay: 3 agents, 5 turns, `--sessions 4 --park-mib 1024` (too small on purpose), cold start, same build, two runs each
(`bench/results/m10.2b/evict`, `AGENTS=3 TURNS=5 PORT=8093 scripts/bench/agent_replay.sh`):

| Policy | Evicted (pool) | Dropped (policy) | Failed parks | Routes unpark / fork-live / fork-parked / new | Switch TTFT mean (s) |
| --- | --- | --- | --- | --- | --- |
| lru, run 1 / 2 | 9 / 9 | 1 / 1 | 0 / 0 | 3 / 9 / 1 / 2 | 5.95 / 5.54 |
| predict, run 1 / 2 | 5 / 5 | 3 / 3 | 0 / 0 | 5 / 6 / 1 / 3 | 5.74 / 5.70 |

- Evictions 9 → 5, unparks 3 → 5. Sessions lost in total (evicted + dropped) 10 → 8. TTFT mean is not clearly better (5.5–5.9 s
  against 5.7 s): a 1 GiB pool holds one image at 30K+, so the replay still thrashes; the policy only reduces it.
- Failed parks: 0 in both. The M10.2 run had one; here neither policy hits it because the park loop now evicts or drops until the
  image fits. I cannot attribute that to the policy alone, so I do not claim it.

## 2. Incremental park

- `Engine::unpark(.., link=true)` leaves the image in the pool and links the live sequence to it; `Engine::note_write` lowers a
  low-water mark whenever a position below it can be rewritten (rollback, prefix restore, window and step evaluation, prefill start;
  reset unlinks). `Engine::park(.., prev)` with a still-linked image copies only the KV / indexer / MTP rows from the mark on, plus
  the fixed state (GDN S and conv, PLE history, MTP hidden), into the same image. The image is now a stream: fixed part, then
  per-region segments (rows [dev_off, dev_off + len) at a host offset); unpark copies all segments (still a full copy).
- Pooled-key rows: the row of a partly filled group of 4 is treated as not valid, so it is re-copied.
- A full park (new image) is used when: no or a stale link, more than 8 segments in a region, dead bytes above 25% of the stream.
- The live session now keeps its image, so the pool holds every session's image at all times. That equals the old peak (parked +
  parking + target in transit), so no larger budget is needed. `--park-full` restores the M10.2 behaviour (copy everything, free the image at unpark).
- Metrics: `park_incr=1`; `park_mib` is the bytes copied.

Replay: 2 agents × 10 turns, `--sessions 4 --park-mib 2560 --park-prealloc`, cold; order full1 incr1 incr2 full2
(`bench/results/m10.2b/incr`, `park_table.py`). Park rows grouped by depth (mean over the parks in the range):

| Depth | Mode | park ms | copy ms | MiB copied | n |
| --- | --- | --- | --- | --- | --- |
| ~30.2K tok | full (2 runs) | 21.92 / 21.93 | 19.30 / 19.29 | 491.1 | 3 + 3 |
| ~30.2K tok | incremental (2 runs) | 9.20 / 9.19 | 6.55 / 6.55 | 147.0 | 3 + 3 |
| 57.8–59.1K tok | full | 37.36 (n 3, 57.8K) / 38.16 (n 2, 59.1K) | 33.80 / 34.52 | 882.8 / 902.0 | |
| 57.8–59.1K tok | incremental | 9.96 / 9.88 (n 2 each, 59.1K and 59.0K) | 6.31 / 6.25 | 141.0 / 139.0 | |

- Park at 59K: about 38 ms → about 10 ms, 902 → 140 MiB copied. At 30K: 21.9 → 9.2 ms. The remaining ~3.5 ms of `park_ms` is
  not the copy (checkpoint move and bookkeeping); the copy is 6.3 ms, mostly the fixed GDN state (about 100+ MiB) plus the new rows.
- Switch TTFT is unchanged (mean 1.67–1.71 s in all four runs, switch n = 18): park is off the TTFT-critical part by only the
  saved ms. Unpark is a full copy, as before.
- Not measured: more than 10 turns (segment rebuild at 8 segments per region was not reached in the replay; the 10-turn runs
  reached at most 9 incremental parks per session... it is exercised only by logic, not by a test).

## 3. Exactness

`backend_session_park_exact` (UD-IQ2_XXS test engine) now also runs:
- (1b) engine level, two rounds: unpark with link → extend (round 0 appends 24 lines; round 1 rewrites the last 200 tokens, through
  `prefix_restore`, which lowers the mark) → incremental park into the same image (`io.incremental`, same image pointer; 72.3 and
  76.1 MiB copied against 95.1 MiB of the shorter full image; 3.8–4.0 ms against 5.0 ms for the full park there) → another sequence →
  unpark: history, mtp_past, checkpoint positions and `state_snapshot()` (K, V, idxraw, pooled, GDN S/conv, PLE) are byte-identical.
- (2) backend level: the interleaved `ABABAB` runs (greedy and sampled) now park incrementally from turn 3 on (park 3.5–4.6 ms in the
  log, against 28.9 ms for the fork-live full park) and the outputs still equal the non-parked references.
- Pool accounting bug found and fixed on the way (`images` counted the extra pages of an incremental park twice).

The test runs 21.6 s (it grew with 1b). It is in `MAAVO_GPU_QUICK_FILTER` (CMakeLists.txt), slightly above the 20 s guideline.

## 4. Engram shard stays warm across opens (`--evict-engram-cache` restores M7.5)

Engine open used to drop the page cache of every model file. Now the shard that holds the engram table is skipped
(`GgufFile::evict_cache_except`, `EngineOptions::evict_engram_cache`, default false; the pinned expert store's shard and the MTP
file are dropped as before). Result: **it helps only partly.**

Probe (`scripts/bench/engram_warm_probe.sh`: drop all, read the first 6.0 GiB of shard 2, open, report; 2 runs each):

| Open | shard 2 cached before | after open | shard 1 cached after | MemAvailable after | open time |
| --- | --- | --- | --- | --- | --- |
| new (default) | 6,446.6 MB | 530.6 / 1,503.5 MB | 409 / 414 MB | 11.23 / 11.26 GB | 9.58 / 9.19 s |
| old (`--evict-engram-cache`) | 6,446.6 MB | 0 / 0 | 222 / 208 MB | 11.26 / 11.27 GB | 8.55 / 8.42 s |

- The kernel reclaims most of the engram pages anyway while the 17 GB of experts are read and pinned (MemAvailable 28.2 GB before
  pinning 17.1 GB): only 0.5–1.5 GB of 6.4 GB survived. The change costs 0.6–1.0 s of open time (reclaim of that cache). MemAvailable after open
  is the same as before (11.2 GB), so the room M7.5 made for the pinned store is not reduced.
- First-session faults in the replay (1 agent, 4 turns, turn 0 majflt; `bench/results/m10.2b/engram`): old cold 660, new cold 1,859,
  new warm 569, old warm 7,899. Open times 8.6, 8.5, 9.3, 8.9 s. These counts are far below the M9.3 figure (578K for a whole cold
  session) because turn 0 only; they are noisy and prefill ms did not differ (7.7–8.0 s). I can show no
  benefit in prefill time; the only measured effect is fewer faults in the warm case (569 vs 7,899).
- To keep more of the table warm the open's expert read would have to stop competing with it (not done: that is the M7.5 design).

## 5. Tests

- `ctest -L quick`: 7/7 passed, 119.3 s (`ctest_quick.log`, includes the park test).
- Full ctest (`ctest -L full`, final build): 18/18 passed, 864.7 s (`ctest_full.log`).

## 6. Changed files

`src/engine/engine.{h,cpp}` (park image segments, plan, link, note_write, evict option), `src/core/gguf/gguf.h`
(`evict_cache_except`), `src/server/engine_backend.{h,cpp}` (policy, retained images, `park_incremental`), `src/tools/server/main.cpp`
(`--evict-policy`, `--park-full`, `--evict-engram-cache`), `tests/test_gpu_backend.cpp`, `CMakeLists.txt` (quick filter),
`scripts/bench/engram_warm_probe.sh`. No Windows or platform files.
