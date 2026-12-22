# Task M9.17a report: time to first token on an agent's follow-up turn

Research only, 2026-12-22. Nothing was built, run on the GPU, or edited except this file.
[MEASURED] = read from a log. [ESTIMATE] = arithmetic, shown. [INFERRED] = follows from the code, not observed.

## 1. Answer

**Almost all of the time is prefill of the new tokens.** Queue, tokenizing, template and streaming together take about 3 to 6 ms. The previous turn is not reprocessed: in all 60 follow-up turns of the M10.6c replays the server resumed at the end of the old conversation.

Three avoidable costs stand out:

1. **Needless chunk splits: 177 ms each** (headless, regression over 30 turns). Prefill cuts every run at absolute multiples of 4096. A 1,400-token suffix that happens to cross such a position is run as two chunks, and most of the needed experts are copied over PCIe twice. This hit 12 of the 21 turns that would have fitted in one chunk.
2. **Suffixes under 48 tokens: about 110 ms extra.** They read missing experts zero-copy. On the desktop 28 tokens took 263.5 ms, while 56 tokens took 145.7 and 155.7 ms.
3. **Session switches that grow the park pool: 14 to 174 ms per event on the desktop**, up to 1,686 ms in a replay.

The staging fix from M6.13a should also help medium suffixes on the desktop. It is not ranked again here.

**Main gap:** the desktop journal has no follow-up with 71 or more new tokens. Medium and large rows below are headless measurements (188 slots, 4096 or 1024 MiB pool), not desktop ones. Experiment B fills this gap.

## 2. Data used

| Source | Setup | Content |
| --- | --- | --- |
| Journal, `maavo-server`, 316 timing lines | Desktop, 112 to 134 slots | 108 lines with reuse. 104 are repeated benchmark prompts. **Only 4 look like real follow-ups** (`serve.sh[11075]`, req 5 to 8, `--wgs 40`) |
| `bench/results/m10.6c/replay_planner2/ram` | Headless, 188 slots, 4096 MiB pool | 3 agents, 30 follow-ups, all switched sessions, client TTFT |
| `bench/results/m10.6c/replay_planner2/disk` | Same, 1024 MiB pool | 18 NVMe restores, 12 pool restores |

- The replays predate M6.8 to M6.10, which cut prefill by a few percent. Load at the start was 2.15 and 2.83.
- The journal has 0 spills and 0 NVMe restores.
- `--wgs` does not affect prefill (M6.13a), so the 40-workgroup rows are usable.

## 3. Breakdown

Milliseconds, median [min, max].
- "Before engine" = recv, handoff, parse, prep, template, tokenize and queue.
- "Setup" = routing, park, restore and checkpoint load.
- "First delta" = client TTFT minus the server's parts.

### Desktop [MEASURED, journal]

These requests have no client TTFT, so the last column is the sum of the server parts.

| Turn | New tokens | Before engine | Setup | Prefill | Sum |
| --- | --- | --- | --- | --- | --- |
| Same session, req 8 | 56 | 3.9 | 3.5 | 145.7 | 153.1 |
| Same session, req 5 | 56 | 4.2 | 12.0 | 155.7 | 171.9 |
| Same session, req 7 | 70 | 3.3 | 2.3 | 175.3 | 180.9 |
| Fork of the live session, req 6 | 28 | 2.8 | 89.6 | 263.5 | 355.9 |
| Same prompt resent, 23,815 tokens, 114 slots, N=56 | 7 | not summed | 3.5 [3.1, 14.4] | 167.5 [144.7, 202.7] | |
| Restored from pool, tiny session, N=16 | 3 | not summed | 11.2 [10.7, 12.3] | 99.1 [97.6, 111.0] | |
| Restored from pool, tiny session, N=8 | 27 | not summed | 10.9 [10.8, 11.2] | 372.0 [369.8, 397.6] | |

- Follow-ups with more than 70 new tokens: **not in the journal**.
- A pool restore of a long session on the desktop: **not in the journal**. The tiny sessions hold about 300 tokens.

### Headless replay, switched sessions [MEASURED]

| New tokens | Restored from | N | Before engine | Setup | Prefill | First delta | Client TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000–1,999 | Pool | 11 | 3.7 [3.0, 5.1] | 44.0 [32.8, 321.5] | 566.9 [461.3, 830.9] | 0.8 | 717.8 [520.5, 883.3] |
| 2,000–4,095 | Pool | 10 | 4.2 [2.8, 5.2] | 42.3 [28.7, 370.8] | 944.5 [739.3, 1277.0] | 0.8 | 1028.9 [778.1, 1357.5] |
| 4,096–9,874 | Pool | 9 | 3.9 [2.9, 5.0] | 43.5 [31.6, 353.3] | 1721.7 [1536.8, 2936.4] | 0.7 | 1838.5 [1575.9, 3284.8] |
| 1,000–1,999 | NVMe | 5 | 3.9 [3.6, 5.1] | 164.6 [124.3, 273.9] | 567.1 [481.2, 739.2] | 0.7 | 709.8 [609.7, 1010.5] |
| 2,000–4,095 | NVMe | 5 | 4.3 [3.3, 5.2] | 278.8 [101.0, 332.7] | 950.8 [894.5, 1279.8] | 0.9 | 1234.7 [1031.2, 1602.8] |
| 4,096–9,874 | NVMe | 8 | 3.7 [3.1, 5.5] | 156.2 [100.2, 294.3] | 1709.6 [1458.0, 2961.7] | 0.7 | 1941.7 [1599.2, 3071.9] |

Medians of columns do not add up to the median TTFT.

**Same session, medium or large:** these replays always switch. Same-session setup was 2.3 to 12.0 ms in the three journal turns above, so expect the pool row minus about 30 to 40 ms [ESTIMATE].

**Desktop, medium [ESTIMATE]:** no safe single number. A one-chunk turn of 1,000 to 1,999 tokens took 461 to 570 ms headless.
- At 600 to 699 tokens a chunk routed to 71.78 of 99.0 missing experts (`task_m6.6a_report.md`). The same share of the desktop's 166 is 120.4, which is 24.4 above the staging cap of 96.
- Extra copies: (96 − 71.78) x 0.0599 x 40 = 58 ms.
- Overflow: at most 24.4 x 0.474 x 40 = 463 ms. The 0.474 comes from 4096-token chunks, so this is an upper bound.
- Result: roughly 0.52 to 1.09 s of prefill.

## 4. Stage by stage

- **Queue:** 0.0 ms in all 316 lines. The logs do not show overlapping requests, so they say nothing about contention.
- **Tokenizing and template:** maxima over the whole journal are 3.2 ms (tokenize), 1.6 (prep), 0.7 (parse) and 0.2 (template). The full prompt is tokenized every time, 1.7 to 2.0 ms at 22K to 25K tokens in the real session.
- **Checkpoint load:** 0.01 ms when the live state continues, 3 to 5 ms otherwise.
- **Pool restore:** 18.0 to 39.1 ms for 23.8K to 60.8K tokens, headless.
- **Pool growth** (`park_alloc_ms`): 69 events in the journal, median 19.677 ms, range 14.427 to 174.328. In the RAM replay, 7 follow-ups paid 163.3 to 343.6 ms, and one first turn paid 1,686.3 ms.
- **Spill:** when the pool is too small, the switching request also waits for the other session's write (107.3 to 184.2 ms) as well as for its own read. M10.6b already tried moving that write and gained nothing.
- **First decode window:** not on the path. The first token comes from the prefill logits.
- **Streaming flush:** the first delta arrives 0.6 to 1.0 ms after prefill.
  - Exception: when the reply has no reasoning, the first token is a hidden marker and text follows after 54 to 84 ms (six first turns in the replays).
  - A reply that is only a tool call shows nothing until the call is complete [INFERRED, `output_parser.cpp`]. No such reply is in the data.

### Prefix reuse

| Question | Answer |
| --- | --- |
| Tokens seen before but reprocessed, 60 replay follow-ups | 0 beyond the common prefix. At most 1 token of the old turn was not matched [MEASURED] |
| Same, the 4 real journal turns | 0, 0, 0 and 5 (the fork) [MEASURED] |
| Resent identical prompt | Up to 64: it resumes at the last multiple of 64 (7 of 23,815 here) |

The end-of-turn checkpoint sits exactly where the next prompt starts to differ, so finer checkpoints would gain nothing on normal turns.

**Where reuse can still fail [INFERRED]:** a continued or parked session keeps only its 3 newest checkpoints. If a client changes something older than those (drops old reasoning, compacts history), or a new session shares only the system prompt, everything is prefilled again. That is 13,268.7 ms for 22,461 tokens and 14,999.3 ms for 25,132 on the desktop [MEASURED, both new sessions].
- The logs cannot show whether this happens. For a new session `route_lcp` is the reusable length after the checkpoint limit, not the real common prefix.
- The template keeps old reasoning by default, so it is safe if the client sends the reasoning back.

### Where a small suffix's prefill goes

| Part | ms | Basis |
| --- | --- | --- |
| Work without copies, 64 tokens | 47 to 49 | [ESTIMATE] M6.6a at 32K: 109.0 − 26.05 x 40 x 0.0599 and 55.1 − 2.73 x 40 x 0.0599 |
| Expert copies, 56 tokens, desktop | about 83 to 93 | [ESTIMATE] 132.2 and 139.6 ms of GPU wait (`pf_head_ms`) minus the row above, about 35 to 39 experts per layer |
| Checkpoint or slot return | 5.8 and 6.6 | [MEASURED] one or the other |
| Host gathers | 2.1 and 4.0 | [MEASURED] |

So about 60% of a small turn's prefill is PCIe copying.

### Chunk splits

Fit over the 30 RAM-replay follow-ups, `prefill − pf_prep`, residual sd 37.6 ms:

| Term | Value | Standard error |
| --- | --- | --- |
| Fixed | 194.6 ms | 13.0 |
| Each extra chunk | **176.7 ms** | 15.6 |
| Each 1,000 tokens | 225.9 ms | 5.6 |

- The disk replay gives 176.1 ± 14.6 for the extra chunk. It uses the same prompts, so it repeats the timing but is not independent evidence about text.
- Direct neighbours: 1,284 tokens in one chunk took 478.5 ms and 1,274 in two took 675.7. For 1,519 and 1,511 it was 536.5 and 738.2.
- Size check [ESTIMATE]: 60 to 72 routed missing experts x 40 x 0.0599 = 144 to 173 ms, so a second round of copies explains most of it.
- M6.6c measured about 30 ms for an extra tail chunk, but on prose, which routes to few missing experts.
- The 30 turns used 57 chunks; `ceil(n / 4096)` gives 40.

## 5. Ranked improvements

### 1. Do not split a suffix that fits in one chunk
- **Gain:** 177 ms on each affected turn [MEASURED slope, headless]. Averaged over the replay's turns: 17 / 30 x 176.7 = 100 ms [ESTIMATE]. The desktop has more missing experts, so probably more there.
- **Change:** in `Prefiller::run`, if the run has at most 4096 tokens, use one chunk. For longer runs, cut at the last multiple of 64 within 4096 tokens of the chunk's start instead of at absolute multiples of 4096.
- **Risk:** medium.
  - Cuts at any multiple of 64 are already exact for the GDN scan (M6.6c).
  - Attention pairs tokens from the chunk start. For even starts the result should be bit-identical [INFERRED]. For odd starts (19 of the 30 turns) the pairing after the old cut changes, so the last bits can differ from today.
  - It needs the prefix replay, restore-path matrix and KL gate.
  - Checkpoints at multiples of 4096 inside such a run disappear; the end checkpoint remains.
- **Files:** `src/engine/prefill.cpp` (`run`, `grid_end`, `mid_M`), `src/engine/engine.cpp` (`pf_ckpt_due`, `prefill_piece_len`), `tests/test_gpu_prefill.cpp`.
- **Test:** experiment A, no code.

### 2. Stage suffixes under 48 tokens too
- **Gain [ESTIMATE]:** 108 to 118 ms at 28 tokens (263.5 minus 155.7 and 145.7, assuming 28 tokens staged cost no more than 56). For 7 tokens, unknown but smaller than its 167.5 ms total.
- **Supporting pair [MEASURED, headless]:** at the same position, 44 tokens took 238.9 and 237.7 ms, and 52 tokens took 114.7 and 113.9.
- **How often:** 1 of the 4 real follow-ups. In M9.3's test with 1 to 40-token tool results, the smallest suffix was still 56 tokens. So this mostly helps short user messages and resent prompts.
- **Risk:** low. Staged and zero-copy results are bit-identical (`cache_prefill_stage_threshold_exact`). M6.13a reports a loss of 0.9 to 1.6 ms or no clear difference below 48 tokens at 188 slots.
- **Files:** none for a trial (`--prefill-stage-min 1`); later `scripts/maavo.sh` or the default in `engine.h`.
- **Test:** experiment A, second part. It extends M6.13a's item 2 to a long prefix.

### 3. Allocate the park pool at startup
- **Gain:** removes the growth events: 14.4 to 174.3 ms each [MEASURED, desktop]. With a 2048 MiB pool there are at most 8 blocks per server start, so this removes early spikes and does not change the typical turn.
- **Risk:** low to medium. The pool never shrinks, so peak use is the same, but 2 GiB is pinned from the start even if only one session is used. Startup gets slower.
- **Files:** `scripts/maavo.sh` only (`--park-prealloc` exists).
- **Test:** experiment B.

### 4. Find out whether old-prefix reuse fails, then keep one early checkpoint
- **Gain:** 0 on normal turns, up to about 13 to 15 s when it happens. **Frequency unknown**, so log first.
- **Change:** log the true common prefix for new and reset sessions. If misses are real, keep one checkpoint near the end of the system prompt besides the 3 newest.
- **Risk:** none for the log field. The checkpoint costs about 63 MiB per session, and live, park and spill must keep the same set (M10.6c).
- **Files:** `src/server/engine_backend.cpp`; later `src/engine/engine.cpp` (`limit_session_checkpoints`, park, spill).
- **Test:** no GPU time. Add the field and read a day of normal use.

### 5. Lend fewer cache slots for short suffixes
- **Gain [ESTIMATE]:** about 13 ms per small turn: 24 of the 166 missing experts are missing only because their slots are lent, 24 / 166 x 37 x 40 x 0.0599 = 12.8. Probably somewhat more, since those experts are likely used more than the average missing one.
- **Risk:** medium to high. The scratch layout is fixed for 4096 tokens and the full context.
- **Files:** `src/engine/prefill.cpp`, `expert_cache.*`, `engine.cpp`.
- **Test:** none cheap. Do it only after 1 and 2.

### Not worth doing for this goal
- **Faster tokenizing, template or HTTP:** at most about 5 ms in total.
- **Finer checkpoints:** nothing is reprocessed on normal turns.
- **Sending the first token before the checkpoint is copied:** about 6 ms.
- **Moving the spill write:** rejected in M10.6b.

### Logging to add with the next build
- Time of the first streamed delta.
- `pf_staged` and `pf_zero_copy` (also requested in M6.13a).
- Chunk sizes, or at least the smallest chunk.
- The true common prefix for new sessions (item 4).

## 6. Experiments

Server stopped, machine quiet, one lock hold each. No build needed.

### A. Chunk split and short suffixes at the desktop cache size

A 3968-token chunk size has a boundary at 23,808 = 6 x 3968 and the next at 27,776. The same 1,408 or 2,816 tokens after 23,808 are therefore one chunk. With 4096 they are split at 24,576. The scratch is almost the same size.

```bash
export M65_OUT=bench/results/m9.17; mkdir -p $M65_OUT
scripts/gpu_run.sh bash -c '
C="--ctx 131344 --cache-slots 119 --bench-text bench/results/m6.6a/code_corpus.txt --prefill-incr 23808 --incr-state bench/results/m9.17/code23808.state"
for a in "split_a1 4096" "one_b1 3968" "one_b2 3968" "split_a2 4096"; do set -- $a
  scripts/bench/m65_run.sh build_release $1 $C --prefill-chunk $2 --prefill-bench 1408,2816 --runs 3
done
scripts/bench/m65_run.sh build_release stagemin $C --prefill-bench 7,28,40 --runs 6 --prefill-ab MAAVO_PF_RSTAGE_MIN:48:1'
rm bench/results/m9.17/code23808.state
```

- **Item 1 confirmed:** the 3968 runs are faster by 100 ms or more at both lengths. **Killed:** by less than 30 ms.
- **Item 2 confirmed:** B − A is negative and its interval excludes 0 at 28 and 40 tokens. If 7 tokens gets slower, choose a threshold between 7 and 28.
- Repeated runs use the same tokens, so the cache partly adapts to them and both effects may look smaller than in real use.
- Use a new state file as shown. The existing `code32768.state` holds a different prefix length, and the tool overwrites a state file that does not match.

### B. Desktop baseline for medium and large turns, and pool preallocation

```bash
AGENTS=3 TURNS=5 SESSION_HEADER=1 MAXTOK=128 scripts/gpu_run.sh scripts/bench/agent_replay.sh bench/results/m9.17/desktop build_release \
  'grow1|warm|--cache-reserve 5120 --wgs 52 --sessions 4 --park-mib 2048' \
  'pre1|warm|--cache-reserve 5120 --wgs 52 --sessions 4 --park-mib 2048 --park-prealloc' \
  'pre2|warm|--cache-reserve 5120 --wgs 52 --sessions 4 --park-mib 2048 --park-prealloc' \
  'grow2|warm|--cache-reserve 5120 --wgs 52 --sessions 4 --park-mib 2048'
```

- **Main value:** the missing desktop rows of section 3, with client TTFT, and the desktop cost of an extra chunk (repeat the fit of section 4).
- **Item 3 confirmed:** `park_alloc_ms` is 0 in the `pre` arms and the early switches lose that time. **Killed:** startup fails, or MemAvailable gets too low for the desktop.
- The reserve should match what `maavo start` prints that day. It raises 5120 when other programs hold more VRAM.

**Order:** A first, since it decides the only item that needs new engine code. If M6.13's staging change lands first, run A and B on that build, because it changes the cost of every medium chunk.

## 7. What the logs cannot answer

- **Desktop TTFT for medium and large follow-ups,** and any NVMe restore in desktop mode.
- **Client-side TTFT on the desktop.** The server line has no first-delta time.
- **Real traffic patterns.** Four follow-ups are too few to say how often a suffix is short, crosses a chunk boundary or switches session.
- **Staged against zero-copy counts** per request.
- **True common prefix** of sessions routed as new.
- **Queueing** with several agents at once.
- **The cost of the display** on small chunks.
