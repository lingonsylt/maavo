# Task M10.6a: NVMe tier for parked sessions

A session that the park pool must evict is now written to a spill file and is no longer lost. When a request routes to it, the file
is read back, the session is unparked and it continues. Spill, restore and continue are byte-identical to never evicting. A 58K-token
image restores in 147–151 ms (target: at most 300 ms). In the M10.2b-style replay (3 agents, `--park-mib 1024`), 0 sessions were
evicted or dropped, against 5 + 3 without the tier. The switch TTFT mean was 1.670 s, against 4.738 s with the tier off in the same
batch.

Timing validity: the load average was 3.2–4.0 at the starts of the replay and spillcheck runs (load limit: 3). The disk-rate run
started at 9.6, because of competing workloads. The numbers below are single runs or 3-run sets;
none is a paired A/B except the replay `spill1` / `off1`, which ran in one batch under one lock hold.

## 1. Design

**Where it sits.** The tier lives in the server session table (`EngineBackend`) and the engine's park section.

- `EngineBackend::spill_session` is called wherever a session would otherwise be lost:
  - `evict_session`: a pool eviction. The image is written from its pool pages, and then the pages go back to the pool.
  - `park_active`: when the live session cannot be parked (the pool has no room, or the policy drops it). The live sequence is
    written straight from VRAM.
- The session stays in the table with `Session::spill` set (path, history, tag, bytes) and no pool image. Routing treats its
  history like a parked one.
  - A prompt that continues it takes route `spill-restore`.
  - A spilled session is not a fork source.

**File format.** One file per spilled session, all of it 4 KiB-aligned and moved with O_DIRECT (`engine.cpp`, `SpillHeader`):

- **Header:** magic `MAAVOPK1`, version, build id, model fingerprint (`state_fingerprint`), image-layout fingerprint (KV, MTP and
  ring options, region sizes), a per-file tag, the history, the segment table, the checkpoint positions with their token hashes,
  and one hash per 16 MiB chunk. The header carries its own hash.
- **Image stream:** written as it lies in the pool, dead bytes included, in 16 MiB chunks (one chunk per pool page).
- **Prefix checkpoints:** `--park-spill-ckpts`, default 1. The default keeps the highest checkpoint at or below the session's anchor
  (the end of its last prompt), which is the one the next turn restores from. Each checkpoint is about 63 MiB.

**Write** (`Engine::spill_write`):

- The file is created with `fallocate` for its full size first, so a full disk fails before any data is written.
- 4 writer threads take chunks from a queue:
  - A chunk of a parked image is written straight from its pinned pool page.
  - Chunks of the live sequence (device copies) and checkpoints go through pinned staging slots (2 x 4 x 16 MiB, allocated by
    `spill_configure`).
- The header is written last. On any failure the partial file is removed and the call returns false with the reason.

**Restore** (`spill_restore_begin` / `spill_restore_finish`):

- `begin` reads and checks the header, then starts the reader threads. This happens before the live session is parked, so the reads
  overlap the park of the live session (overlap with useful work, item 2).
- The reads go into new pool pages when the pool has room for the image plus the live session's park. The image then stays in the
  pool, linked for an incremental park, as `unpark(.., link = true)` does. Otherwise the reads go into the staging slots.
- `finish` does `reset()` and the KV growth. It then copies each chunk to the device as soon as that chunk is read and its hash
  matches.
- After a successful restore the spill file is deleted, so the tier holds only sessions that are not in the pool.

**Directory and budget:**

- **Directory:** `--park-spill-dir`, default `$XDG_CACHE_HOME/maavo/park`, else `~/.cache/maavo/park`.
  - Each server run uses its own subdirectory `run-<pid>-<nonce>`, removed at exit. At start, the run directories of processes that
    no longer run are removed.
  - `spill_prepare_dir` refuses tmpfs and ramfs, where a spill would take RAM instead of freeing it. On btrfs it sets NOCOW on the
    directory, so files have no CoW, checksums or compression and direct I/O works in place. The spill directory here is btrfs with
    NOCOW set.
- **Budget:** `--park-spill-gib`, default 16; 0 turns the tier off. It only applies with `--sessions > 1`.
  - When a new spill would exceed the budget, older spilled sessions are deleted first, chosen by the eviction policy (counter
    `spill_evict_n`).
  - A spill also fails when the file system would have less than 1 GiB free after it.
  - The tier is required when `--park-spill-gib` or `--park-spill-dir` is given explicitly: a tier that cannot be set up refuses the
    server. With the defaults, it is reported as `park spill: unavailable: <reason>` at start and in `describe()`, and sessions run
    without it.
- **Threads:** `--park-spill-threads`, default 4.

**Platform layer (D11).** All OS code is in `src/platform/platform_spill.h`, with these implementations:

- `linux/linux_platform_spill.cpp`: O_DIRECT, `pread`/`pwrite`, `fallocate`, `statfs`, the btrfs NOCOW ioctl, and directory and
  process housekeeping.
- `windows/windows_platform_spill.cpp`: a stub. Every call returns `unavailable: the park spill tier is not implemented on Windows
  (M10.6a stub)`. It was written on Linux and has never been compiled. The Windows machine must verify that it builds.

io_uring was not used: plain `pread`/`pwrite` from 4 threads already reaches the disk's rate (section 2).

**Spill and restore are synchronous on the switching request.** The victim's spill and the restore are both part of that request's
TTFT. Only the restore's reads overlap the park of the live session. Moving the spill write off the request path (or into the
decode of the next request) is not done.

**Fixed along the way (park code).** `park_active` dropped a session as "empty" when its incremental park needed 0 extra bytes,
which happens when the new rows fit in the image's last pool page. This bug was in the code before M10.6a. It showed up as
`dropped=s1(empty)` in the no-spill reference run. Such a session is now parked normally.

## 2. Disk rates

`maavo-spillbench` (new tool, platform layer only, no root; `fio` is not installed): a 4 GiB file in the spill directory on btrfs
with NOCOW, O_DIRECT, fallocate first. Log: `bench/results/m10.6a/diskrate.txt`. The load average was 9.6 / 7.2 at the start
(competing workloads).

| Chunk | Threads | Write GB/s (reps) | Read GB/s (reps) |
| --- | --- | --- | --- |
| 16 MiB | 1 | 4.680, 6.493, 6.756 | 7.157, 7.174, 7.099 |
| 16 MiB | 2 | 5.624, 5.747, 4.885 | 6.906, 6.649, 7.004 |
| 16 MiB | 4 | 6.094, 6.936, 6.774 | 6.486, 7.228, 7.402 |
| 16 MiB | 8 | 6.800, 6.893, 6.982 | 6.730, 6.651, 6.844 |
| 4 MiB | 4 | 6.843, 6.867 | 7.479, 7.464 |
| 64 MiB | 4 | 6.808, 6.963 | 6.694, 6.661 |

Sequential rates on this disk are 6.5–7.5 GB/s read and 6.5–7.0 GB/s write in steady state. The first write rep of each new file
is slower (4.680 and 5.624 GB/s). I used 16 MiB chunks (one pool page) and 4 threads.

## 3. Spill and restore times

`maavo-long --mode spillcheck` (new mode) on the production model: IQ4_XS, MTP, int8 KV, ctx 131344, `--prefix-mib 1536`.

- For each L it prefills L tokens, then spills and restores 3 times each way.
- After each restore it decodes 32 plain steps and compares a hash of each step's full logits and argmax with the steps after the
  original prefill.
- Log: `bench/results/m10.6a/spillcheck.log`. Load average 3.6–3.8.

| L | File (image + 1 ckpt) | Spill from VRAM (ms) | Spill from pool (ms) | Restore, staging (ms) | Restore into pool (ms) |
| --- | --- | --- | --- | --- | --- |
| 30000 | 551.9 MiB (488.6 + ckpt) | 131.41, 96.94, 87.06 | 88.00, 83.35, 82.74 | 93.73, 91.79, 90.84 | 92.90, 87.49, 90.57 |
| 58000 | 949.1 MiB (885.8 + ckpt) | 157.51, 156.33, 151.24 | 148.11, 146.56, 141.61 | 148.19, 150.57, 150.64 | 147.26, 146.55, 147.46 |

- The 58K restore takes 146.55–150.64 ms wall time, against the 300 ms target. Of that, 137–142 ms is spent waiting for reads, the
  KV setup (reset and growth) is 3.8 ms, and the effective rate is 6.6–6.8 GB/s, which is the disk's read rate. The restore is
  disk-bound: the device copies are hidden behind the reads.
- The 30K restore is 87.49–93.73 ms.
- Restoring a file that was written from the pool (the pool-eviction path) took 103.70 ms (30K) and 165.43 ms (58K), single run.
- All 32 steps after every restore were bit-identical: `SPILLCHECK PASS`.

**In the server** (replay `deep11`, section 5), restores of 51.9K–60.6K images took the following, excluding the reads' overlap with
the live session's park:

| Image | Wait for reads after the park | Whole restore, including the overlap |
| --- | --- | --- |
| 54.4K–56.7K | 110–121 ms | 126.8 ms, and 171.2 ms when the overlap was 43 ms |
| 60.6K (986 MiB) | 128.4 ms | 297.7 ms |

The 297.7 ms case is a restore that overlapped the live session being spilled (157 ms) on the same disk.

Spill writes in that replay took 93–186 ms for 25K–73K images.

## 4. Exactness

- **`backend_session_spill_exact`** (new GPU test, 17.6 s, added to the quick tier; UD-IQ2_XXS test model). Log:
  `bench/results/m10.6a/test_spill_exact.log`.
  1. **Engine level, 1.3K tokens:**
     - Spill the live sequence from VRAM with all checkpoints, prefill another prompt over it, then restore through staging. The
       history, MTP position, checkpoint positions and the full device state snapshot (`same_state`) equal those before the spill.
     - Park the session, spill the image from the pool with checkpoints limited to a position, then restore into the pool: the same
       checks pass.
  2. **Server level:** 3 agents, 2 turns each, order ABCABC.
     - The reference is a 1024 MiB pool with no spill.
     - The spill run uses a 256 MiB pool and a 4 GiB spill budget. In it, s2 and s1 are spilled and B2 takes route `spill-restore`.
     - All 6 turns' tokens equal the reference.
- **`maavo-long --mode spillcheck`** at 30K and 58K: logits of 32 steps after each of 12 restores per length are bit-identical
  (section 3).
- **`backend_session_park_exact`** (M10.2) still passes. It runs together with the new test.

## 5. Replay

`AGENTS=3 PORT=8100 scripts/bench/agent_replay.sh` with `--sessions 4 --park-mib 1024`, cold start, under `gpu_run.sh`.

- Spill on: `--park-spill-dir bench/results/m10.6a/spill`.
- Spill off: `--park-spill-gib 0`.
- Logs: `bench/results/m10.6a/evict_pre_rename/` (5 turns, spill and off in one batch), `deep/` (9 turns), `deep11/` (11 turns).
- The `evict_pre_rename` runs used an earlier metric name (`restore_ms` for the spill restore, which clashed with the
  prefix-restore key; the route was `restore`). That rename is the only difference from the final code.

| Run | Requests | Evicted (pool) | Dropped | Spilled | Spill-restores | Failures | Switch TTFT mean / median / max (s) | New tokens per switch, mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off1 (5 turns, spill off) | 15 | 5 | 3 | – | – | – | 4.738 / 4.582 / 10.994 | 14990 |
| spill1 (5 turns) | 15 | 0 | 0 | 7 | 6 | 0 | 1.670 / 1.469 / 3.596 | 4275 |
| spill9 (9 turns) | 27 | 0 | 0 | 15 | 14 | 0 | 1.640 / 1.451 / 3.578 | 4003 |
| spill11 (11 turns) | 33 | 0 | 0 | 20 | 18 | 0 | 1.725 / 1.464 / 4.422 | 4085 |

Switch counts n = 12, 12, 24 and 30.

- **Routes, off1:** unpark 5, fork-live 6, fork-parked 1, new 3. Two of the "new" were full re-prefills of 35.5K and 36.6K tokens,
  at 10.8 s and 11.0 s TTFT.
- **Routes, spill1:** unpark 6, spill-restore 6, fork-live / fork-parked / new 1 each (only the first turns).
- **Against M10.2b** (same setup, 5 turns, `bench/results/m10.2b/evict`):
  - Switch TTFT mean 5.70–5.74 s (predict policy), with 5 evicted and 3 dropped.
  - With the tier, the same replay has no lost session.
  - Its switch TTFT mean of 1.67 s is at the level M10.2b reported for a pool large enough not to evict (1.67–1.71 s).
- What remains per switch is the prefill of the new tokens: about 4K tokens per turn, mean 4085 in `deep11`. The spill write of the
  victim and the restore are 0.1–0.3 s of that.
- `spill_evict_n` was 0 in every run: the 16 GiB default budget was never full.

## 6. Failure handling

Every failure is logged on stderr (`park spill: ...`), tagged on the request (`spill_error=` or `spill_restore_error=`, with the
reason) and counted in the request timing. The counters, since start, are `spill_n`, `spill_fail_n`, `spill_restore_n`,
`spill_restore_fail_n` and `spill_evict_n`, plus `spill_used_mib` and `spilled`.

| Case | Detection | Result | Tested |
| --- | --- | --- | --- |
| Disk full | `fallocate` (ENOSPC) before any data is written; also a free-space check (image + 1 GiB) | Partial file removed; the session is dropped, as without the tier; it re-prefills on its next request | Injected ENOSPC: engine level and server run ABCWABC (`spill_fail_n` 1, then B2 route `new`) |
| Spill budget full | `spill_used + size > budget` | Older spilled sessions are deleted first (`evicted=..(spill budget..)`, `spill_evict_n`); if none is left, the spill fails as above | Not reached in the runs |
| I/O error on read | `pread` error or short read | Readers stopped, engine reset; the session re-prefills in full (route `spill-restore-failed`) | Injected EIO: engine level and server run ABCAFBC (`spill_restore_fail_n` 1; all 6 turns still equal the reference) |
| Corrupted data | Per-chunk hash, checked before the chunk's device copy | As an I/O error | Injected bit flip in chunk 0: "checksum mismatch in chunk 0 (file offset 8192)" |
| Stale file: another build, model, layout or session | Header: build id, model fingerprint, layout fingerprint, tag, checkpoint token hashes, header hash | Refused as "stale spill file (...)"; re-prefill | Other build and wrong tag, engine level |
| Files left by a dead server | `run-<pid>-*` directories of dead processes | Removed at start, noted in the startup line | `left behind` check in the test |
| Spill directory on tmpfs, or not creatable | `statfs` / `mkdir` | Explicit options: the server refuses to start; defaults: "unavailable: <reason>", no tier | Not run |

The build id is a hash of `engine.cpp`'s `__DATE__ __TIME__`. Any rebuild of that file makes older spill files stale. The files are
per run anyway, so this only matters for a file that somehow survives across runs.

## 7. Tests

- `backend_session_spill_exact` and `backend_session_park_exact`: pass, 37.1 s together.
- `maavo-long --mode spillcheck --lens 30000,58000 --runs 3`: PASS.
- `ctest -L quick` on the final build, with the spill test now in `gpu_quick`: 7 of 7 passed, 151.73 s
  (`bench/results/m10.6a/ctest_quick.log`).
- Every test spill directory was under `bench/results/m10.6a/spill/` and is empty afterwards.

## 8. Changed files

- `src/platform/platform_spill.h`, `src/platform/linux/linux_platform_spill.cpp`, `src/platform/windows/windows_platform_spill.cpp`
  (new; Windows is a stub and was not compiled).
- `src/engine/engine.{h,cpp}`: the spill file format; `spill_configure`, `spill_write`, `spill_restore_begin` / `finish`;
  `debug_spill_fault`.
- `src/server/engine_backend.{h,cpp}`:
  - the session table (`Session::spill`), spill on pool eviction and on a failed park of the live session, the `spill-restore` route
    with the overlapped reads, the budget, the run directory, the counters and the log lines;
  - the `park_active` empty-session fix.
- `src/tools/server/main.cpp`: `--park-spill-gib`, `--park-spill-dir`, `--park-spill-ckpts`, `--park-spill-threads`, and the startup
  line.
- `src/tools/long/main.cpp`: `--mode spillcheck`.
- `src/tools/spillbench/main.cpp` (new): the disk-rate tool, `maavo-spillbench`.
- `tests/test_gpu_backend.cpp`: `backend_session_spill_exact`.
- `CMakeLists.txt`: the platform spill sources, `maavo-spillbench`, and `backend_session_spill_exact` in the quick filter.
- `scripts/bench/agent_replay.py`: `spill_ms` and `spill_rst` columns.

No kernel and no `prefill.cpp` edits.

## 9. Open

- The victim's spill write is synchronous on the switching request: 80–186 ms in the replay. It could be moved off the TTFT path.
- The Windows implementation is a stub.
