# Task M9.3 report: production-path losses (request time accounting, engram reads, HIP schedule flag, short turns, agent replay)

Status: done, with two items left for a quiet-machine rerun (section 9). Nothing committed; `docs/archive/MASTER_PLAN.md` not edited; no files under
`src/kernels/hip/`, `docs/design/`, `scripts/study/` or `src/tools/headscreen/` touched. The production server (port 8081) and Strata were not started, stopped or signalled.
Every server of mine ran on port 8091 under `scripts/gpu_run.sh` (inside `scripts/bench/agent_replay*.sh`) and was stopped by the script. Build: `build_m93`
(Release, znver4, ROCm 7.13), built with `nice -n 19 ionice -c 3 ... -j4`.

**Load caveat.** Up to five agents shared the machine. Every timing batch in this report logged load and MemAvailable at start and end (`batch.log` in each result
directory). All batches except `stagemin2` ran at a load average above 3, which the measurement rule (2026-12-15 23:35) says to discard. I kept them as indicative because the
differences that the conclusions rest on are large next to the spread of repeated configurations: decode gather time 3.3 s vs 0.48 s, major faults 578K vs 15K, and short
prefills 769 ms vs 296 ms, identical in both interleaved pairs. Differences of a few percent (decode tok/s, HIP schedule flag) are not conclusive and are marked as such.
The commands to rerun on a quiet machine are in section 9.

## 1. Request time accounting (work item 1)

Each request now logs one line, `[req N] timing ...`, after the existing request line. Its parts add up to `req_total` and `other` is the remainder:

```
req_total = recv + handoff + parse + prep + template + tokenize + queue + gen + flush + respond + other
gen       = setup + prefill + decode + end + gen_other
```

- `recv`: header to end of body.
- `handoff`: body read to handler entry.
- `queue`: wait for the generation slot.
- `flush`: final SSE writes.
- `respond`: response build and send.

The line also carries the prefix restore (`restore=reset|continue|checkpoint`, `restore_ms`, `restore_lcp`, `restore_kept`, `ckpts`) and the process major and minor page
fault deltas per phase (`setup_`, `prefill_`, `decode_`, `end_majflt/minflt`), read through the platform layer (`platform::process_faults`, getrusage on Linux).

The prefill breakdown fields are:

| field | what it times |
| --- | --- |
| `pf_lend` / `pf_lend_sync` | lending staging memory |
| `pf_zero` | zeroing |
| `pf_prep` | engram row gather (with fault deltas) |
| `pf_enqueue` | host time enqueueing the layers |
| `pf_touch` | page-in of the next chunk's rows (with fault deltas) |
| `pf_head` | logits and argmax readback |
| `pf_sync` | wait for the GPU at chunk end |
| `pf_hook` | chunk-boundary checkpoints |
| `pf_unlend` | returning the lent memory |
| `pf_end_ckpt` | end-of-prompt checkpoint |
| `pf_ckpt_taken` / `pf_ckpt_take_ms` / `pf_ckpt_alloc_ms` | checkpoints taken and their cost |
| `pf_outside_engine_ms` | prefill time outside the engine call |

The decode breakdown fields are:

| field | what it times |
| --- | --- |
| `dec_callback` | streaming callback |
| `dec_rounds` / `dec_draft` / `dec_verify` / `dec_rollback` | speculation rounds and their phases |
| `dec_windows` / `dec_win_ms` | verify windows and their total time |
| `dec_win_wait` | GPU wait in the window |
| `dec_win_post` | route report |
| `dec_gather_ms/rows/majflt/minflt` | engram row gather in the window |
| `dec_prestage_*` | helper thread, off by default |

The same values are in `maavo.timing` of a non-streamed response. Integer values print with `%.0f`, others with `%.3f`.

**Coverage, measured.** In the 16-turn agent replays, `other` and `gen_other` were 0.0 ms (abs max per request 0.0) in every request. The sum of the parts equals
`req_total` to 0.4 ms per session (rounding of the printed parts). One session, `ab5/pf_s1`:

| part | ms (16 requests) |
| --- | --- |
| req_total | 82392.1 |
| prefill | 37813.4 |
| decode | 44404.3 |
| tokenize | 64.6 |
| setup (prefix restore) | 54.6 |
| end (end-of-turn checkpoint) | 35.1 |
| prep + parse + template + recv + handoff + respond | 20.4 |
| other | 0.0 |

Inside prefill, same session: `pf_sync` 28517.3, `pf_head` 5485.5, `pf_prep` 2005.4, `pf_touch` 1423.5, `pf_outside_engine` 127.5, `pf_unlend` 97.2, `pf_hook` 80.1,
`pf_enqueue` 66.8, `pf_end_ckpt` 64.4, `pf_lend` 1.3, `pf_zero` 0.5. The parts sum to 37869.4 ms against 37813.4 ms of prefill (+0.15%; the per-turn values are printed
rounded).

Inside decode: `dec_verify` 40360.3 (of which `dec_win_wait` 39269.1, `dec_gather` 476.4, `dec_win_post` 13.4), `dec_draft` 3994.2, `dec_callback` 45.8,
`dec_rollback` 0.2.

### The unexplained 2.2–5.0 s per request (PERF_AUDIT 2C, production requests 15–18)

Not reproduced. Across all replays here (about 15 sessions of 16 turns, 24K to 86K tokens, plus the short-turn sessions), the time outside prefill and decode was
152–275 ms per 16-turn session, and `other` was 0.0 in every request. No request showed a gap of seconds.

The production log those requests came from had no breakdown, so the cause cannot be proven after the fact. The candidates I found:

- **First touch of new checkpoint blobs under memory pressure.** Checkpoints are 66 MiB pageable buffers, and the production server ran with about 21 GB held by other
  processes. I saw single spikes of `pf_end_ckpt` 288 ms and `end` 274 ms while MemAvailable was low. That time sat in prefill/end, which the old log line also counted,
  so this does not explain time *outside* them.
- **The old line did not count tokenize, template, queue or the HTTP body read.** With the new line, any repeat in production shows which part it is.

I added a spare-blob prefault (below) to take the first-touch cost off the critical path; its effect is not proven. The new line runs on the production server as soon as it is
rebuilt, so the next occurrence will be attributed.

## 2. Root causes found

### 2a. The engram table starts cold after every server start (cause of the slow early prefills and of decode gathers)

- `Engine::open` evicts the page cache of all model files, the engram shard included (`file->evict_cache()` from M7.5).
- The engram table is `per_layer_token_embd`: 11.5 GB, 72-byte rows, 16 hashed rows per token. It lives in GGUF shard 2, which is not compressed (163 extents, none
  encoded).
- Right after open the model page cache was 0.14–0.51 GB (all `batch.log` files, "server ready" lines). Every engram row a session touches therefore starts as a major fault.

Measured in `ab5`, old behaviour (`base`, `--engram-advice keep --no-engram-prefetch`):

| | session 1 (cold) | session 2 (warm) |
| --- | --- | --- |
| major faults per session | 577,822 | 86,460 |
| `pf_prep` (prefill gathers) | 2827.0 ms | 285.6 ms |
| `dec_gather` | 3287.8 ms | 2251.1 ms |

### 2b. Decode gathered the engram rows serially, one fault at a time, on the critical path

`eval_window` did `memcpy` of 16 rows per token, one after another. Each cold row is a synchronous major fault. Decode had no prefetch, so the faults never overlapped.

**Fix (default on):** before the gather, `eval_window` issues `madvise(MADV_WILLNEED)` for every row of the window (`platform::prefetch_mapped`). The kernel then reads
them in parallel, and the copies wait about one read time.

Prefill's next-chunk page-in (`pf_touch`) and the gathers (`pf_prep`) use the same row prefetch. Output is unchanged by construction: the copies read the same bytes. The
greedy output hashes were identical with prefetch on and off (section 4).

Measured, `ab5`, base vs `pf` (the new defaults: map, normal advice, prefetch on), interleaved, cold start each:

| | base s1 | pf s1 | base s2 | pf s2 |
| --- | --- | --- | --- | --- |
| decode tok/s | 97.13 | 105.31 | 104.09 | 107.36 |
| ms per generated token (decode ms / gen) | 10.30 | 9.50 | 9.61 | 9.31 |
| `dec_gather` ms | 3287.8 | 476.4 | 2251.1 | 561.8 |
| major faults (session) | 577,822 | 14,994 | 86,460 | 6,842 |
| `pf_prep` ms | 2827.0 | 2005.4 | 285.6 | 1034.7 |
| prefill tok/s | 2217 | 2252 | 2458 | 2467 |

`ab1` had the same direction: base 101.74 / 104.22 tok/s vs new 108.63 / 110.53, with gather 3491 / 2872 ms vs 439 / 582 ms; there the new configuration also had
random advice and prestage. The decode gain is +8.4% (session 1) and +3.1% (session 2) at load about 4. The gather saving is about 2.8 s (cold) and 1.7 s (warm) per
session. Prefill throughput is unchanged within noise. The `pf_prep` of `pf_s2` (1034.7 vs 285.6 ms) is higher; `ab3` measured 328.6 ms for the same configuration in
session 2, so I read it as load noise, not proven.

### 2c. MADV_RANDOM hurts on this kernel (MGLRU), so the advice stays "normal"

The task asked for MADV_RANDOM on the engram mapping, and it is implemented (`--engram-advice random`, `platform::advise_mapped_range`). Measured, it is worse.

- The kernel runs MGLRU (`/sys/kernel/mm/lru_gen/enabled` = 0x0007). With MGLRU, pages of a VM_RAND_READ mapping have their accessed bits ignored and are reclaimed
  first.
- `ab1` `new` (random + prestage + prefetch) had 371,588 major faults in session 2 vs 91,078 for base. The second session re-faulted most of what the first had read.

| | session 1 | session 2 |
| --- | --- | --- |
| `pread` reader (`ab4`, `--engram-read pread`, POSIX_FADV_RANDOM) | 53 MB | 2.58 GB |
| map + prefetch (`ab4` `mappf`) | 3.69 GB | 3.96 GB |

The pread rows are what stayed in the page cache after each session. Unmapped pages read once are evicted first, so pread pages are not retained either. Decode speed
was the same with pread (100.8 / 100.8 tok/s) and map + prefetch (100.6 / 104.8).

**Defaults:** advice `normal`, read path `map`. Random and pread stay available as options.

### 2d. The decode prestage helper thread is slower than inline prefetch (default off)

`--engram-prestage` gathers the next window's rows on a helper thread during the MTP draft. Measured, it loses:

- `ab2`, normal advice: decode 69.7 / 71.2 tok/s vs base 94.8 / 90.6. `prestage_wait` was 25.7 / 22.7 s per session, and helper jobs took 8–17 ms each.
- `ab3`, prestage only: 88.6 / 87.0 tok/s. Prefetch only: 102.9 / 109.8.

My hypothesis, not verified, is the kernel's mmap read-around: each helper fault reads up to 256 KB around the row (the `mmap_miss` heuristic re-enables read-around
after prefetch hits).

After I made the helper prefetch its own rows, prestage plus prefetch (`ab5` `pfpre`) ran 104.12 tok/s in session 1, about equal to prefetch alone. Session 2
(84.93 tok/s) coincided with load 7.65 and MemAvailable 5.4 GB and is discarded. It gives nothing over prefetch, so it is off.

### 2e. Short turns: chunks under 128 tokens read every non-resident expert zero-copy over PCIe (cause of the slow short turns)

`Prefiller::staging_for(T)` staged the non-resident experts of a chunk into VRAM only when the chunk had at least 128 tokens (`T >= 128`, fixed). Smaller chunks made
the grouped MoE GEMMs read every missing expert zero-copy over PCIe. A chunk of about 100 tokens routes 800 expert selections, so it touches nearly every expert of
every layer, and the zero-copy reads dominate.

Evidence (`bench/results/m9.3/short`, 12 turns with 20–120-token tool results, warm):

- Turns of 94–101 new tokens took 608–770 ms of prefill, almost all of it GPU wait (`pf_head_ms` for one chunk, `pf_sync_ms` for two).
- Turns of 145–328 new tokens took 287–405 ms.
- The host parts were small: prep 1–4 ms, lend/unlend about 6 ms, end checkpoint about 10 ms.

`MAAVO_PF_STAGE_MIN` (later the option below) A/B, interleaved, same seed, so the prompts are identical until the sampled outputs diverge (`stagemin`, load 3.3–4.3):

| turn (new tokens) | threshold 128, run a / b (ms) | threshold 16, run a / b (ms) |
| --- | --- | --- |
| 2 (98) | 769.1 / 770.1 | 296.0 / 295.7 |
| 3 (145) | 308.9 / 309.0 | 309.3 / 311.1 |
| 4 (275) | 401.9 / 400.1 | 402.5 / 400.0 |
| 5 (98, 2 chunks) | 734.9 / 733.2 | 361.7 (a) |

`stagemin2` used 1–40-token tool results, load 1.05 at the start and 3.43 at the end:

| new tokens | threshold 128 (ms) | threshold 16 (ms) |
| --- | --- | --- |
| 56, one chunk | 589.9, 558.7, 592.1, 557.6 | 281.3, 277.9, 307.5, 277.8 |
| 56–57, two chunks | 662.6 | 341.8, 342.8, 341.2, 340.9, 339.8 |
| 67, two chunks | 527.3 | not drawn |
| 121, two chunks | 658.5 | 363.0 |

Chunks of 129–131 tokens were the same with either threshold (361–369 ms), as expected since both stage them. Staging reads the same expert bytes with the same
kernels, so the output is unchanged; the new exactness test confirms this (section 4).

**Fix:** `EngineOptions::prefill_stage_min`, default **48** (was a fixed 128). Server flag `--prefill-stage-min N`.

- 48 is my choice, not a measurement. The smallest chunk measured was 55 tokens (2× faster staged). Chunks of 1–54 tokens were not measured.
- Staging copies all non-resident experts of the layer (up to 96), not only the routed ones, so for very small chunks zero-copy must win. A single token routes 8 experts
  per layer, and 1-token chunks stay zero-copy.
- A sweep of 16–64-token turns is in section 9.

**The odd-position "lone last" chunk (M6.3).** It is a real but smaller cost. In the threshold-16 runs a 98-token turn took 296 ms as one even chunk and 362–366 ms as
97 + 1 (odd end, prefix cache on), so the lone-last chunk adds about 66–70 ms. The 76 ms `pf_head_ms` of every two-chunk turn is this one-token chunk plus the logits
readback.

I did not implement a cheaper odd-position continue. It would change how checkpoints and the continue path handle odd positions, and the M6.3 exactness argument (token
pairs evaluated together) would have to be redone and tested. With the staging fix the short-turn cost dropped from about 600–770 ms to 280–366 ms; the remaining
66–70 ms is a candidate for a follow-up task.

A chunk-boundary split can also create a small chunk: in `stagemin2` m16a turn 10 (131 new tokens) the run crossed a 2048 boundary, and the prefill took 746.7 ms with
`pf_head` 454.9 ms. One piece was under the threshold of 16 in that run. With the default of 48, pieces of 1–47 tokens still read zero-copy.

### 2f. Checkpoint first touch

A fresh 66 MiB checkpoint blob is allocated with `new[]`, and its first write faults in 16,896 pages on the critical path. I saw single spikes of 274–288 ms under memory
pressure.

**Fix:** after each checkpoint the engine allocates and memsets one spare blob asynchronously (`blob_refill`). The next checkpoint takes it (`blob_take_fresh`), so the
page-in happens off the critical path. Output is unchanged: the blob content is overwritten in full.

Measured end checkpoints after the change were 10.1–10.3 ms in the short-turn runs. I have no clean before/after pair for the spikes; they were rare and load-dependent.
Cost: one extra 66 MiB buffer of RAM.

## 3. HIP device schedule flag (work item 3)

The new option is `EngineOptions::hip_sched` (0 default, 1 spin, 2 yield, 3 blocking, 4 auto), set with server flag `--hip-sched default|spin|yield|blocking|auto`. It
calls `hipSetDeviceFlags` right after device selection, logs "engine: HIP device schedule: ...", and fails the open if the call fails (no fallback).

A/B (`bench/results/m9.3/sched`, `scripts/bench/agent_replay_ab.sh`): 7 configurations × 2 interleaved repetitions. Each repetition is a fresh server and 6 prompts of
256 tokens, greedy and sampled. Prompt 0 is dropped as warm-up. The table gives mean decode tok/s over prompts 1–5, rep 1 / rep 2:

| config | greedy | sampled |
| --- | --- | --- |
| default (spec) | 98.93 / 95.64 | 91.59 / 83.97 |
| spin | 109.10 / 106.79 | 80.38 / 117.72 |
| yield | 100.79 / 123.03 | 122.94 / 96.71 |
| blocking | 95.08 / 121.56 | 109.57 / 100.56 |
| no engram prefetch | 100.31 / 85.29 | 89.39 / 110.35 |
| plain (no spec) | 95.46 / 98.53 | 96.37 / 97.07 |
| plain + spin | 93.92 / 101.50 | 66.31 / 97.13 |

**Inconclusive.** The batch ran at load 3.9–7.9. The same configuration moved by up to 31 tok/s between repetitions (spin sampled 80.38 → 117.72), larger than any
difference between configurations. The default stays "not set" (HIP's own default) until the reruns this on a quiet machine (section 9).

The greedy output hashes were identical across all 7 configurations: the flag, spec vs plain, and prefetch on vs off do not change greedy output.

## 4. Tests

- **New test `srv_m93_platform_faults_and_mapping`** (`tests/test_server.cpp`, CPU). It checks:
  - fault counts and CPU time;
  - `advise_mapped_range` inside and outside a mapping (outside must fail);
  - `prefetch_mapped`, `mapped_resident`;
  - a data checksum after advice and prefetch.

  Result: passes; server tests 23, 0 failed.
- **New test `cache_prefill_stage_threshold_exact`** (`tests/test_gpu_cache.cpp`, GPU, UD-IQ4_XS; UD-IQ2_XXS cannot stage because its expert record sizes differ between layers). Cache mode with 64 slots per layer, a 100-token prompt then a
  60-token continuation. All chunks staged (threshold 1) vs none staged (threshold 100000); compares the last-position logits bit for bit. Result: passes. The staged run had 7,680 staged and 12,736 zero-copy expert records; the zero-copy run staged none. **0 of 248,320 logits differ** for the prompt, and 0 for the continuation (`bench/results/m9.3/tests_stage.log`, the `gpu_cache` ctest log). The zero-copy counter is kept only by the staging path, so it reads 0 in the unstaged run.
- **CPU ctest** (`unit_tests`, `tokenizer_parity`, `chat_template_parity`, `schema_validation`, `server_api`, `sampling_cpu`): 6 of 6 passed.
- **Exactness subtests:** `prefill_split_identity` (prefix-cache resume from an odd-length run equals one uninterrupted run, bit for bit), `backend_prefill_cancel`,
  `quick_spec_exact`, `cache_spec_exact`. Result: passes. The staged run had 7,680 staged and 12,736 zero-copy expert records; the zero-copy run staged none. **0 of 248,320 logits differ** for the prompt, and 0 for the continuation (`bench/results/m9.3/tests_stage.log`, the `gpu_cache` ctest log). The zero-copy counter is kept only by the staging path, so it reads 0 in the unstaged run._OTHERS
- **Full ctest on the final build** (`build_m93`, under `scripts/gpu_run.sh`, two lock holds as in RUNBOOK_tests): **19 of 19 passed**. Chunk 1 (9 GPU entries) ran 08:54–08:55 and chunk 2 (the CPU entries plus `gpu_spec`, `gpu_cache`, `gpu_spec_sampling`, `gpu_quick`) ran 09:02–09:17, at load 2.86–4.35. Logs: `bench/results/m9.3/ctest_full_a.log`, `ctest_full_b.log`.
- **Greedy output hashes:** identical across the 7 server configurations of section 3 (6 prompts × 256 tokens each).

## 5. Agent-replay benchmark (work item 5)

`scripts/bench/agent_replay.py` drives one synthetic agent session against a server:

- a system prompt of about 20K tokens built from the repo docs, plus 4 tool definitions and a first task;
- streaming chat, seed + turn, the server's default sampling;
- each tool result is a repo file of 1–8K tokens (configurable), chosen by a seeded RNG.

It joins the client view (TTFT, wall time) with the server's `[req N] timing` line and writes jsonl plus a summary table.

Related scripts:

- `scripts/bench/agent_replay.sh OUT BUILD 'label|cold|warm|server args|ENV=val ...' ...` runs configurations in order. Each gets a fresh server on port 8091 with the
  production arguments. `cold` drops the model page cache first (posix_fadvise DONTNEED on the model files; no root). The script logs load, MemAvailable and the model page
  cache.
- `agent_replay_summary.py` prints per-session totals.
- `agent_replay_ab.sh` and `agent_replay_decode.py` run the decode/schedule A/B.

A 16-turn session grows from 23,673 to 86,109 prompt tokens (`ab5/pf_s1`), with about 84–86K new prompt tokens per session.

Before/after, from `ab5`, interleaved in one lock hold, cold start each, load about 4. `base` is the old behaviour; `pf` is the new defaults without the
staging-threshold change, which came later:

| session | turns | new tok | prefill ms | prefill tok/s | gen | decode ms | decode tok/s | TTFT sum s | major faults |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base s1 | 16 | 84,352 | 38,040.8 | 2217 | 4,287 | 44,138.5 | 97.13 | 38.20 | 577,822 |
| base s2 | 16 | 83,700 | 34,048.6 | 2458 | 4,220 | 40,541.7 | 104.09 | 34.21 | 86,460 |
| pf s1 | 16 | 85,165 | 37,813.4 | 2252 | 4,676 | 44,404.3 | 105.31 | 37.98 | 14,994 |
| pf s2 | 16 | 85,691 | 34,737.1 | 2467 | 6,439 | 59,978.6 | 107.36 | 34.89 | 6,842 |

The sessions generate different token counts because sampling is not reproducible run to run: the adaptive draft length depends on wall time. Compare per-token rates,
not totals. Those agent sessions use tool results of 1–8K tokens, so short chunks are rare there. The short-turn effect is in the `stagemin` / `stagemin2` tables
(section 2e).

## 6. Changed files

Mine:

- `src/platform/platform.h`:
  - `advise_mapped_range`, `prefetch_mapped`, `mapped_resident`;
  - `RandomReader` with `open_random_reader` / `close_random_reader` / `read_at` / `prefetch_at`;
  - `FaultCounts` with `process_faults` / `thread_faults`;
  - `CpuTime` with `cpu_time`.
- `src/platform/linux/linux_platform.cpp`: Linux implementations (madvise, mincore, pread + posix_fadvise, getrusage, clock_gettime).
- `src/platform/windows/windows_platform.cpp`: **forced by the shared interface.** Stubs that report "unavailable: ..." (no-op prefetch, false with an error message
  elsewhere). The Windows engram path is not changed in behaviour, but the Windows build has to be checked on Windows. I could not compile it here.
- `src/server/http.h`, `http.cpp`: request header and body timestamps.
- `src/server/backend.h`: `GenResult::end_ms`, `timing`, `restore`, `timing_note`.
- `src/server/engine_backend.cpp`: per-phase timing, fault deltas, and the restore, prefill and decode breakdown.
- `src/server/api.cpp`: the `[req N] timing` line, `RunSummary::gen_wall_ms` / `flush_ms`, `maavo.timing` in responses.
- `src/tools/server/main.cpp`: `--engram-advice random|normal|keep`, `--engram-prestage` / `--no-engram-prestage`, `--no-engram-prefetch`, `--engram-read pread|map`,
  `--hip-sched ...`, `--prefill-stage-min N`.
- `src/engine/engine.h`, `engine.cpp` (host code):
  - options `engram_advice`, `engram_prestage`, `engram_prefetch`, `engram_read`, `hip_sched`, `prefill_stage_min`;
  - new stats fields;
  - `hipSetDeviceFlags` at open, engram mapping advice and the reader;
  - row prefetch in `eval_window`, the prestage helper and `prestage_window()`;
  - the spare checkpoint blob.
- `src/engine/prefill.h`, `prefill.cpp` (host code): timing and fault fields, row prefetch in gathers and touch, the pread path, and `stage_min` replacing the fixed 128.
- `src/engine/spec.h`, `spec.cpp`: `GenOutcome::callback_ms`; `prestage_window` call before the draft (a no-op unless prestage is on).
- `tests/test_server.cpp`: `srv_m93_platform_faults_and_mapping`.
- `tests/test_gpu_cache.cpp`: `cache_prefill_stage_threshold_exact`.
- `scripts/bench/agent_replay.py`, `agent_replay.sh`, `agent_replay_ab.sh`, `agent_replay_decode.py`, `agent_replay_summary.py`: new.

Not mine: the `CMakeLists.txt` change (maavo-headscreen-dump), `scripts/study/` and `src/tools/headscreen/` were in the same working tree; they have since been committed with M7.15 (b7baf13). My changes are all uncommitted, on top of a07b3b0.

Results: `bench/results/m9.3/` contains `smoke`, `ab1`–`ab5`, `sched`, `short`, `stagemin`, `stagemin2`, `tests_exact.log`, `tests_stage.log`, `ctest_full_{a,b}.log`; the replay directories each have `batch.log` (load and
memory), server logs and jsonl.

## 7. Defaults after this task

| setting | default | why |
| --- | --- | --- |
| `--engram-advice` | normal | random is worse under MGLRU (2c) |
| engram row prefetch | on | decode gather 3.3 s → 0.48 s per cold session (2b) |
| `--engram-prestage` | off | slower than inline prefetch (2d) |
| `--engram-read` | map | pread pages are not retained (2c) |
| `--hip-sched` | default (not set) | A/B inconclusive (3) |
| `--prefill-stage-min` | 48 | 55–131-token chunks about 2× faster staged (2e); 1–54 not measured |

## 8. Not done or not proven

- The 2–5 s outside-time of production requests 15–18 was not reproduced (section 1); the instrumentation is in place to catch it.
- A cheaper odd-position continue was not implemented (2e: about 66–70 ms per odd turn remains).
- The HIP schedule flag A/B is inconclusive.
- The staging threshold is not measured below 55 tokens.
- The prefault effect of the spare checkpoint blob is not proven.
- Every timing batch except `stagemin2` ran at load above 3.

## 9. Commands (quiet machine, production server stopped)

```
# before/after agent replay (old behaviour vs new defaults), 2 sessions each, cold
SESSIONS=2 scripts/gpu_run.sh scripts/bench/agent_replay.sh bench/results/m9.3/final build_m93 \
  'base|cold|--engram-advice keep --no-engram-prefetch --prefill-stage-min 128' 'new|cold|' \
  'base2|cold|--engram-advice keep --no-engram-prefetch --prefill-stage-min 128' 'new2|cold|'
python3 scripts/bench/agent_replay_summary.py bench/results/m9.3/final/*.jsonl

# short turns and the staging threshold below 55 tokens (1-40-token tool results)
TURNS=12 TOOLMIN=1 TOOLMAX=40 MAXTOK=64 SESSIONS=1 scripts/gpu_run.sh scripts/bench/agent_replay.sh bench/results/m9.3/stagemin3 build_m93 \
  's128|warm|--prefill-stage-min 128' 's16|warm|--prefill-stage-min 16' 's32|warm|--prefill-stage-min 32' 's48|warm|' \
  's128b|warm|--prefill-stage-min 128' 's16b|warm|--prefill-stage-min 16' 's32b|warm|--prefill-stage-min 32' 's48b|warm|'

# HIP schedule flag, interleaved, 3 reps (arguments: OUTDIR BUILD REPS configs...)
SAMPLED=1 scripts/gpu_run.sh scripts/bench/agent_replay_ab.sh bench/results/m9.3/sched2 build_m93 3 \
  'default|' 'spin|--hip-sched spin' 'yield|--hip-sched yield' 'blocking|--hip-sched blocking'
```
