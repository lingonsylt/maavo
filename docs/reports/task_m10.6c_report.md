# M10.6c — Session restore equivalence

Based on f3b3d88. Logs below are under `bench/results/m10.6c/`. This is a correctness and byte-volume check. HTTP replay was deferred.

## Changes

- **C1** — The prompt length remains a routing anchor. It no longer filters the checkpoints in a spill. For continuations, server routing limits the live set to the same highest positions that RAM and disk keep (`src/server/engine_backend.cpp:317,187,267`, `src/engine/engine.cpp:3273–3277,3721–3723,3987–3990`). An initial quick run caught that applying this limit before routing also broke new live forks. New forks retain full live prefix search. Without the limit on continuations, a deep edit could still find a checkpoint only on the live path. The newest is the settled decode end when available. The immediately preceding prompt resume point can be the aligned checkpoint inside the last prefill chunk. No checkpoint is synthesized for an unaligned prefill end or a lagging MTP cache. Sessions require space for both checkpoints, default to three and reject a conflicting explicit spill count (`src/tools/server/main.cpp:116–120,325–329`, `src/server/engine_backend.cpp:33`, `src/engine/engine.cpp:3564–3567`). The layout fingerprint now uses the checkpoint size even before any checkpoint exists. The disk reader accepts the logical context limit itself at line 4281.
- **C2** — Pass the protected target through pool victim selection, direct writes and nested disk reclamation. The writer is never a disk candidate because it has no spill file. If no eligible disk victim exists the caller gets a counted, tagged spill refusal. Existing policy can explicitly drop the outgoing session. Both backends look up the target again after parking (`src/server/engine_backend.cpp:156–179,213,246–262,315–354,390`, `src/server/scheduler.cpp:782–808`).
- **C3** — The guard exists before worker creation. It closes the queue, wakes workers, joins them and synchronizes the device stream even if event recording or queue insertion failed. Worker exceptions propagate through the producer after joining. Failure closes and removes the partial file and reports cleanup errors (`src/engine/engine.cpp:4023–4070,4100–4119,4164–4172`).
- **I1** — Park and spill store whether the current end is a partial prefill chunk. The position and token hash derive from the restored history. The aligned checkpoint travels in the same checkpoint set. Reset and checkpoint replacement invalidate old provenance. Continuing the same timeline retains it. See `src/engine/engine.cpp:803–805,3299,3543,3717,3775,3828,4125,4435,4455`. The first poll now runs before rollback and later polls run at subsequent chunks (`engine.cpp:3150–3156`, `src/engine/prefill.cpp:1081,1149`). Both server paths expose `pf_resume_inexact` (`engine_backend.cpp:577`, `scheduler.cpp:465`).
- **Replay** — `src/server/api.cpp:612–632` hashes prompt IDs and generated IDs delivered to the callback before text parsing. The decimal strings have a leading u to prevent conversion to floating point. The erroneous comparator existed only in the archived M10.6b patch. Its replacement `scripts/bench/m106c_compare.py` matches by agent and turn, compares content, reasoning, ordered tool names and argument strings, finish reason and both token hashes. Random tool IDs are excluded. Running with `--legacy` on the saved head1/head2 JSONL gave 31 of 33 matches, differing at rows 30 and 33 (`compare.log`). Those old logs lack token hashes.

## Test matrix and measured bytes

`tests/test_gpu_backend.cpp:533–604` uses the IQ2_XXS backend fixture. Each row has live, RAM, direct-to-disk with staging restore, and park-to-disk with pool restore. Each arm builds its own source turn. A different prefill intervenes on all non-live arms. The rewrite changes the last evaluated token before appending the extension. The oracle compares kept position, a hash over every byte of the first logits row and four greedy IDs. All 32 cases passed in `quick_detail.log`.

| Source | End | Extension kept | Rewrite kept | Cases passed |
|---|---:|---:|---:|---:|
| Decode | 132 | 132 | 128 | 8/8 |
| Decode | 133 | 133 | 128 | 8/8 |
| Prefill only | 130 | 130 | 128 | 8/8 |
| Prefill only | 131 | 128 | 128 | 8/8 |

The even prefill-only extension also cancels at the first poll, checks unchanged position and history, then retries and checks that two tokens were replayed on each route. The backend ABCABC comparison checks kept positions and replies on all six turns. B2 retained 1291 tokens on disk and in RAM. The pressure run holds an extra image and restricts disk capacity to trigger the nested refusal while restoring B2. It checks one failed write, zero disk evictions and an unchanged B2 reply. The producer fault throws after submission and before recording the event. The test checks the returned error and absence of the partial file (`tests/test_gpu_backend.cpp:499–502,629–640,675–687`). A separate short-turn regression spills before the first checkpoint and restores after another timeline creates one (lines 415–427).

On the same 1286-token source, the test wrote both checkpoint counts, checked file size against bytes written and restored both files (`tests/test_gpu_backend.cpp:481–496`, `quick_detail.log`, volume rows). One checkpoint occupied 165900288 bytes. Three occupied 298283008 bytes. The two additional checkpoints cost **132382720 bytes per image, 132382720 extra bytes written and 132382720 extra bytes read**. These are application file bytes for the same format. Physical device traffic was not measured. The one-checkpoint control isolates count, using the newest checkpoint. It does not reproduce the old anchor filter.

## Gates

- The release build completed. The four decode-window code objects matched their pre-change SHA-256 digests byte for byte (`before.sha256`, `isa.log`).
- Quick CTest passed 7/7, including 30/30 GPU cases with `quick_spec_exact`, `quick_spec_end_state`, the park and spill suites and the zero-checkpoint regression (`quick_final.log`, `quick_detail.log`). The earlier `quick.log` records the fork regression before the fix.
- IQ4_XS prefix replay passed 5/5 with zero first-logit difference (`prefix.log`). Both 16384-token dumps and their token files matched with cmp (`a.log`, `b.log`, `determinism.log`). The large dumps were removed.
- `scripts/bench/m78_hash.sh` produced identical N=1 and N=4 hashes for each of chat_1, code_1 and math_1. All six lines match `bench/results/m6.7/hash_def.txt` exactly (`hash.txt`). The existing sequential-reference argmax mismatch counts are 2, 1 and 2 respectively in both arms (`src/tools/run/main.cpp:1407–1409`). Speculative versus plain generation is checked separately by the spec tests.
- Full CTest passed all 20 distinct entries with no skips, verified by test name against the generated list. The quick group and four disjoint remaining groups ran under separate GPU locks from the repository root (`quick_final.log` and `full1.log` through `full4.log`). The replay wrapper passed bash syntax validation. Synthetic comparator checks accepted an ID-only change and rejected changed or missing generation hashes.

## Remaining risks and HTTP replay

The same disk budget now holds fewer full images. The shared checkpoint cap can reduce live reuse on older edits. Existing spill files from format version 1 are refused by version 2. A session dropped after a reported capacity or I/O failure still requires fresh prefill and has no exact continuation guarantee. The matrix covers successful restores on the fixture. The original long IQ4_XS HTTP replay has not been run here. Run the following from the repository root. The script takes the GPU lock separately for each arm.

```sh
bash scripts/bench/m106c_replay.sh
```

The script requires unpark and spill-restore coverage, rejects logged session loss and compares token hashes. No Windows-specific files or platform spill interfaces changed. Windows consumes the shared engine signature changes and was not built here.

## Files touched

- `src/engine/engine.cpp`, `src/engine/engine.h`, `src/engine/prefill.cpp`, `src/engine/prefill.h`
- `src/server/api.cpp`, `src/server/engine_backend.cpp`, `src/server/engine_backend.h`, `src/server/scheduler.cpp`
- `src/tools/long/main.cpp`, `src/tools/server/main.cpp`
- `tests/test_gpu_backend.cpp`
- `scripts/bench/m106c_compare.py`, `scripts/bench/m106c_replay.sh`
- `docs/reports/task_m10.6c_report.md`
