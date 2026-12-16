# M9.4: host-side idle in the first decode after a new prompt

**Result: the 1.3–1.4 ms per token idle did not reproduce, and no production turn shows it. No fix was made, so there is no A/B.**
What is left is small: about 150–200 µs per window pass of engram row gathers (page faults on rows not mapped yet) and a slightly slower first few rounds after a prefill (about 5–15 ms per turn). Both are numbers from this task's runs; the cause of the M7.14a value is not proven (see section 3).

## 1. What was added (off by default)

`MAAVO_M94_TRACE=1` makes `Engine::Impl::eval_window` print one stderr line per window pass (`M94 pos .. n .. gap .. gather .. copies .. check .. pbegin .. launch .. tail .. sync .. route .. post .. total .. minflt .. majflt ..`, µs from `steady_clock` stamps). `gap` is the time since the previous pass ended. Off, the cost is one static bool test per stamp. No kernel or prefill file was touched.

Scripts: `scripts/bench/m94_trace.sh` (maavo-long quick with stamps), `m94_kt.sh` + `m94_kt.py` (rocprofv3 kernel trace only, GPU gap between window kernels), `m94_trace_table.py`, `m94_first_n.py`, `m94_turns.py` (tables). Outputs: `bench/results/m9.4/{t1,t2,t3,k1,g1,r1}`.

## 2. Attribution

All runs: GPU free, load average 1.3–3.4 (M7.14a's gap run had 3.9–4.5), `maavo-long --mode quick`, chat_1 / 4K depth, 128 tokens, plain decode (N=1 window). Medians in µs per pass.

### 2.1 Host steps of a plain 4K decode (t2, 4 runs of the same prompt)

| run | gap to prev pass | gather | copies | check | pass_begin | launch | tail copies | sync (GPU + wake) | route report | total |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (first after prefill) | 4 | 150 | 3 | 0 | 0 | 2 | 2 | 10,123 | 2 | 10,258 |
| 2 | 4 | 15 | 2 | 0 | 0 | 1 | 2 | 9,874 | 2 | 9,897 |
| 3 | 4 | 14 | 2 | 0 | 0 | 1 | 2 | 9,845 | 2 | 9,868 |
| 4 | 3 | 14 | 2 | 0 | 0 | 1 | 2 | 9,851 | 2 | 9,872 |

- Every host step except the gather is under 5 µs. The expert-cache mutex (`check`, `pass_begin`) and the route-log processing (`route`) are 0–2 µs. They are not the cause.
- The 135 µs extra gather in run 1 is page faults: 11–14 minor faults per token (`t3`), against 0 in runs 2 and later. Runs 2–4 repeat the tokens of run 1 (greedy), so their rows are mapped already. It is first touch of engram rows of tokens not seen before, not a property of "after a prefill".
- Run 1 sync is 250 µs longer than run 2. That is GPU time (next section).

### 2.2 GPU gap between window kernels (rocprofv3 kernel trace only, `k1`, 3 plain 4K runs)

| run | kernel median | gap median, first 8 tokens | gap median, rest |
|---|--:|--:|--:|
| 1 (after prefill) | 9,924 | 417 | 294 |
| 2 | 9,678 | 147 | 144 |
| 3 | 9,658 | 150 | 142 |

- The extra gap in run 1 is about 150 µs, which is the 150 µs of gather above (the GPU waits for the host gather; plain decode has no prestage).
- The kernel itself is 246 µs (2.5%) slower in run 1. That is GPU work (expert-cache state and misses read over PCIe after the prefill), not idle.
- With `--hip-runtime-trace` as well (the M7.14a setup, `g1`): gap 308 µs median (first 8: 440). Host stamps under that trace: launch 4, tail 8 µs, against 2 and 2 without it. The HIP trace adds about 10 µs per pass here, not about 1 ms.

### 2.3 Production path (agent replay, 1 agent, 8 turns, warm page cache, spec adaptive; `r1`)

Per turn, from the server's `timing` fields (`m94_turns.py`):

| turn | new prompt tokens | gen | decode ms | ms/token | host time outside window/draft/rollback, µs per round | gather µs per window |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 23,673 | 143 | 1,356 | 9.48 | 440 | 222 |
| 1 | 3,801 | 90 | 866 | 9.62 | 186 | 174 |
| 2 | 4,903 | 94 | 819 | 8.71 | 625 | 202 |
| 3 | 2,096 | 141 | 1,298 | 9.21 | 237 | 134 |
| 4 | 1,227 | 124 | 1,089 | 8.78 | 194 | 145 |
| 5 | 2,743 | 156 | 1,497 | 9.60 | 424 | 161 |
| 6 | 5,601 | 512 | 4,547 | 8.88 | 174 | 180 |
| 7 | 1,734 | 368 | 3,218 | 8.74 | 158 | 195 |

Decode runs at 8.7–9.6 ms per token in every turn. No turn shows 1.3 ms of idle per token. The first 8 rounds of a decode against the rest (`m94_first_n.py`, gap includes the MTP draft):

| | gap | gather | sync | total |
|---|--:|--:|--:|--:|
| first 8 rounds, median | 1,954 | 197 | 15,641 | 15,802 |
| later rounds, median | 1,348 | 177 | 15,199 | 15,316 |
| first 8 rounds, mean | 2,555 | 218 | 16,332 | 16,567 |
| later rounds, mean | 1,507 | 170 | 15,738 | 15,921 |

The first rounds are about 0.5–1.0 ms slower per round, so about 5–10 ms per turn (0.2–1% of a 1–4.5 s decode). The larger first-round gaps are after the big prefills (turns 0, 2, 5; first MTP draft after a prefill), and the first-8 sync is slower by about 0.4 ms (GPU: cache state). This is a single 8-turn run, not a paired A/B; it bounds the effect, it does not measure a gain.

## 3. Why M7.14a saw 1.3 ms

I could not reproduce it: gap 308 µs and 4 µs host gaps at load 2.0–2.5 with the same tool, build family and trace flags (`g1`). What differs is the machine state: M7.14a ran at load 3.9–4.5 (other agents building), so the host thread and the cache thread compete for CPU; this is my reading, I did not test it (it would need a loaded A/B and the GPU lock for longer than the task allows). The 0.1–1.4 s per turn estimate does not hold in production: 5–10 ms per turn of excess is measured.

## 4. What was changed

Only the opt-in instrumentation above (`src/engine/engine.cpp`, `eval_window`) and the scripts. No behaviour change when `MAAVO_M94_TRACE` is unset. Candidate for a later task (not done, M9.3 already tried a prestage with no measurable gain): the gather faults, about 150–200 µs per window pass (1–1.5% of a 14 ms spec window), could be removed by populating the engram mapping, at the cost of mapping 11.5 GB of page cache; that is an architecture decision.

## 5. Tests

- `ctest -L quick`: 7 of 7 passed.
- `maavo_gpu_tests backend_`: 3 ran, 0 failed.
- `maavo_gpu_tests spec`: 7 ran, 0 failed.

Load average (1 min, start to end of each batch): t1 1.25–2.08, t2 1.68–1.92, t3 2.61–2.91, k1 2.76–3.41, g1 2.02–2.49, r1 2.37–2.78. The k1 and g1 rocprofv3 runs exit with a segfault at shutdown (rc 139, as in M7.14a's setup); the trace files were written and the runs' stdout was complete. (logged in `bench/results/m9.4/*/runs.log` and `r1/batch.log`).

## 6. Changed files

- `src/engine/engine.cpp` (trace stamps, env `MAAVO_M94_TRACE`)
- `scripts/bench/m94_trace.sh`, `m94_kt.sh`, `m94_kt.py`, `m94_trace_table.py`, `m94_first_n.py`, `m94_turns.py` (new)
- `docs/reports/task_m9.4_report.md` (new)
