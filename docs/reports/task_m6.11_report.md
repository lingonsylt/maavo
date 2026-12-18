# M6.11 correctness and timing evidence

Base 15121e6. Linux release build. Evidence below is relative to `bench/results/m6.11/`. No timing conclusions.

## Changes and regressions

- `src/server/engine_backend.cpp:239–253` compares the complete image with the entire pool, including pages retained by an incremental park. An oversized image goes directly from VRAM to spill before eviction. A fork keeps the live state. On write failure the result includes the spill error, pool requirement and drop. `tests/test_gpu_backend.cpp:608` checks the actual fork-live, VRAM and spill-restore tags, matching reused length, stop and generated IDs, and injects a disk failure on the outgoing fork. Passed in `backend_session_spill_exact.log`.
- `src/engine/spec.cpp:189–215` reserves the pending token before clamping draft depth. With one slot left, catch up MTP, evaluate the pending token once and save the hidden row. With no space, settle immediately. `tests/test_gpu_spec.cpp:245` passed 20/20 greedy comparisons against plain (0 through 4 free slots, k of 1, 2, 3 and adaptive). Checks include context flag, stop, IDs, history, both cursors and byte comparison of snapshot arrays. See `quick_spec_end_state.log`.
- `src/engine/prefill.cpp:743,807,1185–1214` injects failure between gather and event recording and drains both streams on exception or cancellation before returning borrowed memory. Both synchronizations are attempted before checking either result. Recovery failure poisons the expert cache and reports the cause with the original error. The test hook enters through `src/engine/engine.cpp:3138`. `tests/test_gpu_cache.cpp:285–293` checks that the injected failure is visible and another prefill after reset still fails. Passed in `cache_prefill_route_stage_exact.log`.
- `src/tools/run/main.cpp:508–515` prints the upper-middle median convention and withholds the paired interval and verdict below two pairs. The extracted reporting block passed synthetic one- and two-pair checks (`ci_fixture.log`). `scripts/bench/ab.py:197–219` uses the average of the middle two, refuses insufficient complete pairs and discards invalid batches.
- `scripts/bench/arm_hashes.py:10` records SHA-256 and paths for the executable, adjacent hip/*.co and explicit MAAVO_CODE_* overrides. `scripts/bench/ab.py:55–102,172–197` checks identity before and after each arm, logs start, arm boundaries, in-arm and final observations with load, available memory, competitors and verdict. Start load must be at most 3. Later load alone does not invalidate a run. External cmake, ninja, hipcc and maavo* jobs invalidate it. The arm and descendants are excluded. Each arm gets a JSON sidecar when --log-dir is set. Rebuilding an arm between rounds aborts the comparison. Six Python tests passed (`ab_test.log`). The changed shell scripts passed bash syntax checks and the three Python A/B entry points accepted --help.

## Gates

- CTest quick 7/7 and 20/20 distinct registered CTest entries passed. Coverage verified by test name across `quick.log`, `full1.log` and `final_*.log`. Interrupted prefill and scheduler attempts were excluded. Both groups passed on restart.
- IQ4_XS prefix 5/5 identical (`prefix.log`). Both dump SHA-256 values were `5be9276c4f486526c0bdbb2aa95d6aeb7f9466dc34aa7dbde0bf2d6b23e9848f` (`determinism.log`). Token sidecars matched.
- All four decode-window objects matched `before.sha256`. All six m78_hash rows matched `bench/results/m6.7/hash_def.txt` including the existing sequential-reference mismatches. N=1 and N=4 each gave chat_1 `422b21846727cba4` (2 mismatches), code_1 `ff28d659f8b13e12` (1), math_1 `c6fbb5f45337bad2` (2). See `hash.txt`.

## Limits

Process sampling can miss short jobs between observations. Hashes cover the build inventory and overrides, not a trace of loaded modules. Standalone historical scripts bypassing the updated launchers need explicit arm_hashes.py capture before reuse. No production timing batch, HTTP replay or Windows build was run. The fault test injects a producer error, not a hardware synchronization failure. The new context matrix uses greedy decoding.

## Files touched

- scripts/bench/ab.py
- scripts/bench/agent_replay.sh
- scripts/bench/agent_replay_ab.sh
- scripts/bench/m3_3_ab.sh
- scripts/bench/m3_6_ab.py
- scripts/bench/m41_run.sh
- scripts/bench/m64_run.sh
- scripts/bench/m65_run.sh
- scripts/bench/m66a_run.sh
- scripts/bench/m714_pb_ab.sh
- scripts/bench/m73_wait_vram.sh
- scripts/bench/m78_ab.py
- scripts/bench/quick.sh
- src/engine/engine.cpp
- src/engine/engine.h
- src/engine/prefill.cpp
- src/engine/prefill.h
- src/engine/spec.cpp
- src/server/engine_backend.cpp
- src/tools/run/main.cpp
- tests/test_gpu_backend.cpp
- tests/test_gpu_cache.cpp
- tests/test_gpu_spec.cpp
- scripts/bench/arm_hashes.py
- scripts/bench/test_ab.py
- docs/reports/task_m6.11_report.md

## Takeover review (2026-12-18)

- Verified the four saved manifests against the release binaries and their adjacent code objects. The four decode-window checksums, six spec hash rows and paired determinism token sidecars matched. The saved CTest logs contain passes for all 20 distinct entries.
- Independently reran `backend_session_spill_exact` under the GPU lock on the release build. It passed, including oversized fork restore and injected failures. See `bench/results/m6.11/takeover_backend.log`.
- Moved quick benchmark hashing inside the GPU lock and launcher hashing after the VRAM wait. The M4.1 driver now writes a manifest for each prompt and latency process. Missing or malformed VRAM readings stop the launcher with an explicit reason.
- Six CPU driver tests and shell syntax checks passed. A CPU fixture exercised quick launch through the lock and verified the executable manifest. Injected missing and malformed VRAM readings each returned status 3 before launch. No new timing measurements.
