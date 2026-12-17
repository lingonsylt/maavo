# Task M10.6b: write-back cleaning of parked sessions

**Result: built, exact, and not a gain. Acceptance is not met.**

- With cleaning and `clean_prefer`, the synchronous spill write on the request path drops from 79.05 ms per switch to 0.
- The switch's route time (`setup_ms`) does not drop: 231.8 ms against 234.8 ms for HEAD. The switch TTFT mean is 1.579 s against 1.565 s.
- Background writes at the disk's full rate slowed plain decode in a paired benchmark: −25.6 tok/s, 95% CI [−48.1, −3.0].
- Cleaning is therefore **opt-in** (`--park-clean N`, default 0). With the default, behaviour is HEAD's.

The design needs a design decision (section 7).

## 1. What the replay actually evicts

In the M10.6a 3-agent replay (`--park-mib 1024`), 18 of the 20 synchronous spills after round 2 wrote the **live** session from VRAM (`spilled=sN(..,vram)`), not
a parked image. The 1 GiB pool holds about one image. At a switch, the predict policy picks the live session, because its next request is furthest away. That
session must leave VRAM before the target is unparked over it.

The task's design cleans the parked session that `pick_victim(kind 1)` would take, and it cannot touch the live session: that state is in VRAM, and the queued
next request overwrites it at once. As specified, a clean file would therefore almost never be used in this replay. Measured with the policy unchanged
(`--no-clean-prefer`, section 4): 14 cleans, 2 evictions that used one, 12 cleans thrown away as stale.

To give the clean files a use, I added `clean_prefer` (on by default when cleaning is on; `--no-clean-prefer` turns it off). When the policy's choice would need a
write (the live session, or a parked image that is not clean), a pool eviction takes a clean parked session first. In the replay this removes every
synchronous spill. It also changes which sessions go to disk: restores rise from 18 to 27, unparks fall from 12 to 3, and parks become full instead of
incremental. Those costs cancel the saving (section 4).

## 2. What was built

### Engine (`src/engine/engine.{h,cpp}`)

- **`spill_write` split.** It is now a capture step (`spill_capture`, on the engine thread) and a shared executor (`spill_exec`). The file format and the
  synchronous behaviour are unchanged.
- **`spill_clean_prepare` (engine thread).** Captures what a background write needs from a parked image:
  - the page pointers, segment table, history and header identity (build, model and layout fingerprints);
  - the blob pointers of the chosen checkpoints.
- **`spill_clean_run` (any thread).** Writes the file.
- **`parked_uid`.** Changes at every park into an image, including an incremental park that keeps the same object.

**Item 4, does a clean touch the GPU? Decision.** A spill write from a pool image does not need the GPU:

- Its stream chunks are the pinned pool pages themselves.
- Only checkpoint chunks went through the pinned staging slots, which the synchronous path also uses for device copies.
- A background job therefore uses no HIP call, no stream, no event and no staging slot. Its checkpoint chunks go through four 16 MiB heap buffers of its own.
- `spill_exec` refuses a background job without a pool image (`logic_error`).

So the restriction is host-only data, with the checkpoints written another way. No serialisation with the engine is needed for the GPU.

**Remaining race: the image itself.** The image must stay unchanged and alive while the job runs. The backend guarantees this:

- The worker is started after a request's prefill.
- `route()` joins it before it parks, evicts, unparks or frees anything.
- If the worker is writing the session being routed to, `route()` cancels it first; the cancel is polled between chunks.
- Nothing else touches parked images between those two points. Prefill, decode and checkpoints only use the live sequence.

**Priority.** Writer threads call the new `platform::spill_thread_background` (nice 19 and I/O class idle, per thread). This machine's NVMe scheduler is
**kyber, which ignores I/O priority classes**, so the I/O part has no effect here.

### Server (`src/server/engine_backend.{h,cpp}`)

- **Session state.** `Session::clean` holds the file and `clean_uid` the image uid it was written at.
- **Worker.** One background thread runs the prepared jobs one after another. `clean_launch` runs after the prefill, `clean_join` at the start of routing.
- **What is cleaned.** The parked sessions a pool eviction would take next and that have no valid clean file yet: `pick_victim` kind 4, `--park-clean N` of them
  per request.
- **Eviction of a clean session.** It only gives its pool pages back; the session becomes spilled with that file (tag `evict_clean=sid(..)`).
- **Staleness (item 3).**
  - A clean file is dropped when its session is routed to (`clean_stale`), since its image changes at the next park.
  - Before use, the file must match the image's current `parked_uid` and history length. Otherwise it is dropped and a synchronous spill runs instead.
  - The M10.6a header tag and checks still decide every restore.
- **Spill budget.**
  - A running clean reserves its size; a finished one counts its file bytes.
  - A clean never evicts a spilled session (it is skipped instead, `clean_skip`).
  - A synchronous spill that needs room drops clean files first, then spilled sessions.
- **Counters (item 6).** `clean`, `clean_n`, `clean_stale_n`, `evict_clean_n`, `clean_fail_n`, `clean_cancel_n`, `clean_drop_n`, `clean_skip_n`.
- **Per-request fields.**
  - Timings: `clean_wait_ms` (time `route` waited for the worker), `clean_write_ms` and `clean_mib`. The last two belong to the write that ran during the
    previous request.
  - Tags: `cleaned`, `clean_start`, `clean_prefer=cid(policy:vid)`, `clean_error`.

### Options and tools

- **Server options** (`src/tools/server/main.cpp`): `--park-clean N` (default 0), `--park-clean-threads N` (default 2), `--no-clean-prefer`.
- **`maavo-long --mode cleanbench`** (new): the decode A/B of item 5, section 5.
- **Scripts:** `scripts/bench/m10_6b_replay_ab.sh`, `m10_6b_summary.py` and `m10_6b_cleanbench.sh`.
- **Shared platform change:** `platform_spill.h` gained `spill_thread_background`, so the Windows stub needed one line
  (`windows_platform_spill.cpp`, returns `unavailable`). It was not compiled.

**Moved during the task.** The worker first started right after routing. In the first replay A/B it overlapped the prefill, and prefill was slower
(`pf_prep` 22–28 → 173–251 ms). I moved the start to after the prefill. HEAD then showed the same fault level in a later run (section 4), so that attribution is
**not confirmed**: engram page faults vary from run to run.

## 3. Tests

- **`backend_session_clean_exact`** (new, in the quick filter). Log: `bench/results/m10.6b/test_backend.log`. It ran together with
  `backend_session_spill_exact` and `backend_session_park_exact`: 3 ran, 0 failed, 52.5 s.
  - **Engine level.** A parked 1,286-token image is cleaned on a `std::thread` while the engine prefills another sequence on the test thread: 347.6 MiB,
    4 checkpoints, 107.67 ms.
    - Restoring the file gives the same history, MTP position, checkpoint positions and full `state_snapshot` as before the park.
    - Unparking the image itself gives the same snapshot.
    - A cancelled clean returns "cancelled" and leaves no file.
    - After unpark, new rows and an incremental park into the same object, `parked_uid` changes.
  - **Server level.** 9 turns, order ABCABCABC, three ways:
    - reference: 1024 MiB pool, no spill;
    - 256 MiB pool with cleaning;
    - 256 MiB pool with cleaning off.

    All 9 turns are token-identical across the three runs. The clean run had `clean_n` 7, `evict_clean_n` 3, `clean_stale_n` 3, no failures, 0 synchronous
    spills and 3 spill-restores. The off run had 3 synchronous spills.
- **`backend_session_spill_exact`** now sets `clean_sessions = 0`. It covers the synchronous path, and its injected write fault needs a synchronous write.
- **Quick tier on the final build** (cleaning default off; the new test turns it on): 7/7 passed, `gpu_quick` 167.1 s (`bench/results/m10.6b/ctest_quick.log`).
- **CPU tests:** 6/6.
- **Not run:** the full ctest.

## 4. Replay A/B (acceptance)

**Setup.**

- `scripts/bench/agent_replay.sh` with `AGENTS=3`, `TURNS=11` and `--sessions 4 --park-mib 1024`, cold start, greedy (`--temperature 0`).
- One lock hold. HEAD build: `bench/results/m10.6b/head_build`, from `git archive` of f841832.
- Final run set: `bench/results/m10.6b/replay_v2` (worker started after the prefill), order head1, prefer, noprefer, head2.
- Load at the batch start: 1.46.

| Run | Switch TTFT mean / median / max (s) | spill_ms per switch on the request path | Requests with a synchronous spill | setup_ms mean (route path) | Restores / unparks | Restore ms mean | Park ms mean | Clean evictions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| head1 | 1.565 / 1.205 / 3.601 | 79.05 | 20 | 234.8 | 18 / 12 | 99.5 | 78.5 | – |
| prefer (`--park-clean 1`) | 1.579 / 1.241 / 3.322 | **0.00** | 0 | 231.8 | 27 / 3 | 153.1 | 115.0 | 28 of 31 cleans |
| noprefer (`--park-clean 1 --no-clean-prefer`) | 1.492 / 1.182 / 3.264 | 76.86 | 18 | 232.9 | 18 / 12 | 101.5 | 78.3 | 2 of 14 cleans (12 stale) |
| head2 (INVALID: load rose to 4.77, decode 98.5 tok/s against about 115) | 1.710 / 1.218 / 8.220 | 79.57 | 20 | 239.6 | 19 / 11 | 110.1 | 76.7 | – |

**Paired, per switch, n = 32:**

- prefer − head1: TTFT +0.014 s, approximate 95% CI [−0.099, +0.127]; spill_ms −79.05 ms.
- noprefer − head2: −0.219 s, but head2 is invalid.

**Reading.**

- The cleaned path removes the spill write from the request path as intended (79 → 0 ms). `clean_wait_ms` was 0.00 in every request: each clean had finished
  before the next switch.
- The route time does not change, because `clean_prefer` replaces cheap unparks (about 11 ms) and incremental parks with restores (153 ms) and full parks
  (115 ms).
- TTFT differences between runs are dominated by prefill variance. Engram major faults per prefill were 648 in head1 and 2.4 in noprefer, from page cache state.

**Replies.** Greedy replies are not identical between runs of the same build (head1 against head2: 11 of 33). So the arms do not see identical prompts. New
tokens per switch were close in all runs (3,621–3,652). Exactness is shown by the tests in section 3, not by this replay.

**Earlier batches** (`replay_v1_clean_during_prefill`, worker started at routing, start load 4.51 from my two failed server starts):
- clean − head was +0.222 s (CI [+0.076, +0.368]) and +0.332 s (CI [+0.091, +0.573]).
- Prefill was slower in the clean runs (see "Moved during the task" in section 2).

Two batches failed to start, from a missing git-ignored expert profile and a relative `--park-spill-dir`; both were fixed. They are kept as
`replay_failed_noprofile`.

## 5. Decode during a background clean (item 5)

**Setup.**

- `scripts/bench/m10_6b_cleanbench.sh`; log `bench/results/m10.6b/cleanbench/cleanbench_L58000.log`.
- Two 58K sessions. Every block unparks session Y with `keep_image` and decodes 256 greedy plain tokens (`Engine::eval`, N = 1).
- A blocks: a worker writes clean files of the parked 896 MiB image X back to back for the whole block, 2 threads.
- B blocks: no background work.
- 4 rounds ABBA. Start load 3.35, the tail of my replay batch; no other job was found. End load 4.64.

| Round | A (clean) tok/s [files, write GB/s] | B tok/s | B tok/s | A (clean) tok/s |
| --- | --- | --- | --- | --- |
| 1 | 80.791 [12, 3.99] | 98.160 | 98.138 | 75.009 [16, 4.84] |
| 2 | 24.008 [64, 6.37] | 97.661 | 98.441 | 48.067 [30, 6.41] |
| 3 | 59.420 [4, 1.00] | 98.296 | 98.075 | 97.761 [2, 0.99] |
| 4 | 97.655 [2, 1.08] | 98.069 | 98.080 | 97.693 [2, 1.06] |

**A − B: −25.564 tok/s, 95% CI [−48.095, −3.034], 8 pairs.** Decode tokens were identical in every block.

- While the disk wrote at 4–6.4 GB/s, decode lost 18–75%.
- In rounds 3–4 the disk's write rate fell to about 1 GB/s, and the loss mostly went away. The likely cause is the drive's write cache filling up. This
  benchmark wrote about 100 GB (round 2 alone: 64 + 30 files of about 0.9 GiB).
- The mechanism is **not attributed**. Candidates:
  - the engram rows read from the model file on the same NVMe, queued behind the writes, since kyber ignores the idle class;
  - host memory or PCIe contention.
- This is the worst case (continuous writing). In the replay, one clean per request (at most about 1 GB in about 0.2 s, during a 2.3 s decode) showed no
  difference in mean decode tok/s per request: head1 115.23, prefer 115.27, noprefer 114.95. That is not a controlled A/B.

## 6. Not measured

- Disk wear and endurance cost of cleaning. Each used clean writes an image that HEAD writes too; each stale clean is an extra write (12 of 14 with
  `--no-clean-prefer`).
- A 4-agent replay, or a production pool (4 GiB). There the policy may pick parked victims, and cleaning without `clean_prefer` might be used.
- A rate-limited clean (for example, sleeping between chunks to cap the rate at 1 GB/s).
- The full ctest.

## 7. Open items and recommendation

1. **Decision needed.** Write-back cleaning works and is exact, but in this replay it gives no TTFT gain.
   - Without `clean_prefer`, the files are rarely used.
   - With it, the saved write is paid back as extra restores and full parks.

   I left it opt-in (`--park-clean 0` default). Options:
   - (a) keep it opt-in and close;
   - (b) a cost-aware victim choice that compares a restore of the clean candidate (about 150 ms) with a VRAM spill (about 80 ms) plus an unpark;
   - (c) drop `clean_prefer` and evaluate with 4 agents and a 4 GiB pool, where parked victims occur.
2. **Background NVMe writes can slow decode a lot.** Any future background disk work (cleaning, prefetching spill files) needs a rate cap and an A/B. Kyber
   ignores the I/O class, so the platform call does not protect decode on this machine. Changing the scheduler is a system setting and was not done.
3. **Greedy replay replies differ between runs of the same build** (11–12 of 33 identical). Replay A/Bs cannot assume identical prompts. Not investigated.
4. **The Windows stub** gained `spill_thread_background`. It was not compiled.

## 8. Changed files

- `src/engine/engine.{h,cpp}`: `SpillClean`, `spill_capture`, `spill_exec`, `spill_clean_prepare`, `spill_clean_run`, `parked_uid`; `spill_write` uses them.
- `src/platform/platform_spill.h`, `src/platform/linux/linux_platform_spill.cpp`, `src/platform/windows/windows_platform_spill.cpp`:
  `spill_thread_background`.
- `src/server/engine_backend.{h,cpp}`: the clean worker, its state, counters and tags; `clean_prefer`; the clean-first budget drop; the new `pick_victim`
  kinds.
- `src/tools/server/main.cpp`: `--park-clean`, `--park-clean-threads`, `--no-clean-prefer`, and the startup line.
- `src/tools/long/main.cpp`: `--mode cleanbench`.
- `tests/test_gpu_backend.cpp`: `backend_session_clean_exact`; `backend_session_spill_exact` pins `clean_sessions = 0`.
- `CMakeLists.txt`: the new test in the quick filter.
- `scripts/bench/m10_6b_replay_ab.sh`, `scripts/bench/m10_6b_summary.py`, `scripts/bench/m10_6b_cleanbench.sh` (new).

**Results:** `bench/results/m10.6b/`. It also holds `head_build` (163 MB) and `head_src`, which can be deleted after review.
