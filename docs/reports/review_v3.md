# R3: review of V3 (lighter expert refills, admission margin)

Patch `v3/patches/v3_final.patch`. Line numbers below: the patch applied to a762d1b. Paths are relative to `bench/results/vp26/` unless they start with `src/`.

## Verdict

**Accept after fixes** (findings 1 to 3). The two recommended switches are correct as far as I can show, and off means no behaviour change.

## Findings

### Fix before merging

1. **Medium. Bad environment values are accepted silently.** `src/engine/engine.cpp:2605-2607` uses `atoi` / `atof`.
   - `MAAVO_CACHE_REFILL_WGS=abc` or an empty value gives 0, so the switch is off, and nothing is printed. `8x` gives 8.
   - `MAAVO_CACHE_ADMIT_MARGIN=1,5` gives 1. `inf` passes the check at `src/engine/expert_cache.cpp:54` and stops every eviction for good; only empty slots are filled.
   - Fix: parse the whole string, throw on anything left over, and require a finite margin. Only workgroups outside 0 to 64, a negative margin and NaN throw today.
2. **Medium. Remove `MAAVO_CACHE_REFILL_RESTORE`.** It is untested, and the author's own rule E3 (`v3/RULES.md`) says to remove it if it is not shown to help. Set without a refill width it also does nothing and says nothing. Remove it at `src/engine/engine.cpp:2606`, `engine.h:56`, `expert_cache.h:80`, `expert_cache.cpp:139`, in the verbose line and in the test pool key. The `restore` argument must stay, because restores keep the wide copy.
3. **Medium, evidence. The `cache_spec_exact` run does not test what the report implies.** `v3/gt.sh:4` sets `MAAVO_CACHE_AUDIT=1`. `ExpertCache::audit()` calls `sync()` after every verify pass and every draft, so every refill has landed before the next pass starts. No narrow copy ran beside a pass in those 403 rounds. The report should say so, and the merged build needs `cache_spec_exact` with the switches on and **without** the audit.
   - My run of that case: **passed.** 405 rounds, 0 mismatching runs, 4,708 refills (`r3/spec_noaudit.log`, `v3/bin_final`, both switches on, no audit). This is the author's final build, not the merged one.
   - `merge/g1.sh` also sets `MAAVO_CACHE_AUDIT=1` for the `cache_` tests, so on the merged build `cache_spec_exact` and `cache_miss_lane_bit_exact` have no copies beside a pass either. Run those two once more there without the audit (about one minute).
   - Other evidence with copies beside passes: variant 3 of `cache_miss_lane_bit_exact` (no audit, 0 logits differ), and equal argmax hashes in all arms of the timing holds. The timing binary launches the same, unchanged `cache_copy` kernel for one read per thread.

### Minor

4. **Low. Small order bias in favour of the change.** The unchanged arm ran first in the hold for s303 in both modes. In monitors mode, the first window after a prefill is 2.25 to 2.44 ms faster in all three other arms there. That is 10 of 1,215 windows, about 0.02 ms per round. The other sessions show the gain without it.
5. **Low. The replay leaves out host time between calls.** The recorded server round is 0.6 to 1.3 ms longer (mean) than replayed draft + verify (`r3/gap.py`; recorder cost included). Copies can use that gap for free, so the real gain from the narrow copy may be a little smaller. The server replay covers this.
6. **Low. The headless gain fades in long replies.** After round 200, both switches give -0.07, -0.17 and -0.05 ms per round for the three sessions.
7. **Low. The margin is slightly more than one current selection.** `S.w` is already the weight of the *next* selection (`expert_cache.cpp:409`), a factor 2^(1/125), or 0.56%, more than the last one. In effect, a missed expert enters a full layer only if it already outranked the weakest resident before this selection. A first-time expert is therefore never admitted to a full layer on one selection. Harmless, but the comment should say it.

### Not caused by this change

8. **The in-flight limit is hit constantly.** In h2/s303 the unchanged arm dropped 31,562 refills and made 32,615. `process_batch` walks the layers from 0 upwards, so late layers probably lose more often (not measured). The margin lowers the drops to 22,071.

## The objections

| Question | Answer |
|---|---|
| Does `cache_copy` copy every byte for any grid? | Yes. Thread t of group b starts at 256b + t and steps by 256 x groups, so each 16-byte index is written exactly once. The stride is rounded up to 256 bytes in `engine.cpp` for every file, so n / 16 is exact for any quantization. |
| Does anything depend on the copy's duration? | I found nothing. Publication waits for the copy's event, then a shader writes the entry. Reuse waits for the demotion's event and then for the epoch. A copy may span several passes, because none of them can hold a pointer to the slot. |
| More refills in flight? | No. Refills and drops match between 64 and 8 workgroups: h2/s303 32,615 / 31,562 against 32,613 / 31,576. The other sessions also match within 0.5%. |
| Lending, slot retirement, prefill start | `lend()`, `retire()`, `unretire()` and `unlend()` call `sync()`, which waits for all operations. Prefill total time per session changes by -217 to +16 ms with both switches; the -217 is s303, where the unchanged arm ran first. |
| Restores | They always go to empty slots, so they never reach the narrow copy in `advance_ops`. |
| Shutdown and errors | The destructor joins the thread and synchronizes the copy stream before the arena is freed. After an error, `lend()` throws before any memory is handed over. |
| Session park and restore | Read only. I found no access to cache slots outside the calls above. |
| Is the margin right after rescaling? | Yes. Scores and `S.w` are scaled together, before the comparison. |
| Can the margin freeze the cache? | No. Missed experts keep collecting score and residents decay, so the delay is about one extra selection. |
| Can it starve a layer with free slots? | No. The margin applies only when no slot is free. |
| Off = unchanged? | Yes. The width falls back to 64 and the comparison adds 0. |

## What I computed

**Gain by position in the reply** (`r3/bias.py`, `r3/bias.out`, from the logs of holds h1, h2 and h3). Both switches, ms per round, one value per session:

| Rounds after a prefill | Monitors | Headless |
|---|---|---|
| 1 to 4 | -1.18, -1.27, -1.30, -1.38 | -0.37, -0.50, -0.45 |
| 5 to 19 | -0.73, -0.86, -0.76, -1.01 | -0.28, -0.25, -0.35 |
| 50 to 99 | -0.65, -0.72, -0.77, -1.15 | -0.20, -0.36, -0.30 |
| 200 and later | -0.76, -0.68, -0.41, -0.55 | -0.07, -0.17, -0.05 |

No request got slower on average (40 monitors, 30 headless). The pooled 99th percentile falls from 44.08 to 42.25 ms (monitors) and from 31.47 to 29.59 ms (headless). Short replies gain the most.

**Margin over several conversations** (`r3/topic.cpp`, `r3/topic.out`). My own simple model of the policy on the recorded routing, four sessions in a row. "Topic change" renames the experts at each session start, so the residents are mostly wrong. Missed selections per pass, 119 slots, margin 0 / margin 1:

| Passes after the start | Recorded routing | Topic change |
|---|---|---|
| 5 to 19 | 378.9 / 374.8 | 528.4 / 490.3 |
| 50 to 99 | 331.0 / 319.6 | 343.9 / 334.1 |
| 200 to 499 | 139.8 / 141.7 | 139.9 / 142.4 |
| 500 and later | 83.1 / 85.1 | 83.1 / 85.1 |

There is no freeze: the margin is about even or better early and costs about 2% more misses later. The model has instant refills, no usage profile and no lending, and it counts the 128 routing records of a prefill as one pass. Use it only to compare the two margins, not for absolute numbers.

## Not checked

- I did not repeat the headline intervals (recomputed independently).
- No server replay, no full ctest and no timing of the final build.
- No session with several real, unrelated conversations was timed; the topic change is only modelled.
- The four recorded sessions come from one replay script and have 46 to 68 missed selections per window. The production sample has about 92, where I expect a larger gain, but nobody has measured it.
- The abliterated and other quantized files were not run. The byte-coverage argument for them is from the code.
- I did not review the SDMA litmus test or the study scripts beyond the simulator's header, the trace reader and `v3_pairs.py`.
