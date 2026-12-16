# Task M10.2: multi-session support (sessions, park / unpark, prefix routing)

Design: `docs/design/m10_concurrency.md` sections 4.1, 5.1 and 7 (the M10.2 stage). No kernel changed. `src/kernels/hip/prefill*` and
`src/engine/prefill.cpp` were not touched. All results are in `bench/results/m10.2/` (main tree).

## 1. Summary

- **Switch cost.** Two agents alternating on the production configuration (UD-IQ4_XS, cache mode, ctx 131344, int8 KV, adaptive spec, prefix
  reuse), 10 turns each, prompts 23.7K → 62K tokens:

  | Run | Switch TTFT mean | Median | Max | New tokens per switch (mean) |
  | --- | --- | --- | --- | --- |
  | HEAD (a843327), sampled | 8.334 s | 8.022 s | 14.138 s | 24,258 |
  | sessions, pool on demand, sampled | 1.899 s | 1.825 s | 4.102 s | 4,015 |
  | HEAD, greedy | 8.165 s | 7.943 s | 14.135 s | 24,395 |
  | sessions, pool preallocated (2560 MiB), greedy | 1.523 s | 1.119 s | 3.349 s | 4,092 |

  n = 18 switch turns per run (turn 0 of each agent excluded). Sampled and greedy runs produce different conversations, so compare
  rows of the same kind only.
- **Unpark** at 58,761 tokens: **37.73 ms** (896.5 MiB; copy 34.16 ms, which is 27.5 GB/s H2D; KV growth 3.56 ms). The largest one measured
  was 38.58 ms at 60,346 tokens. Acceptance (b) asks for ≤ 50 ms at 58K: **met**. Park at 58,761 tokens: 37.91 ms (copy 34.31 ms, 27.4 GB/s D2H).
- **Exactness.**
  - New GPU test `backend_session_park_exact` passes: engine state is bit-identical after park → another sequence → unpark, and the
    turns of two interleaved agents equal those of non-parked runs, both greedy (adaptive k) and sampled (fixed seed, k = 2).
  - Production config, greedy: agent 0's 10 turns in the two-agent sessions run equal the single-agent run, 10 of 10. The two-agent
    HEAD run differs from turn 1 onward (18 of 20 turns). HEAD re-prefills each agent's earlier replies, so their KV rows come from
    the batched prefill instead of the decode windows, and the rounding differs. With sessions, an agent's output no longer depends
    on how its turns interleave with other agents.
- **C=1.** Paired A/B, HEAD vs `--sessions 4` with one agent, 4 pairs. Decode: −0.23 tok/s, 95% CI [−3.66, +3.21]. Prefill: −24 tok/s,
  CI [−488, +440]. Neither CI excludes zero, so no regression can be shown. Load averages were 2.6–3.9, partly above the test
  limit of 3 (section 5.3).
- **Sessions are off by default** (`--sessions 1`, same behaviour as before). Turn them on with `--prefix-reuse --sessions 4`.

## 2. Design as built

### 2.1 Engine (`src/engine/engine.{h,cpp}`)

- **`Engine::park(keep_live, keep_ckpts)`.** Copies the live sequence into a park image in a pinned host pool. The image holds the same
  set as M7.5 `save_state`:
  - the history;
  - GDN S and conv of the ring slot of the last position;
  - the PLE history and the MTP hidden state;
  - K, V, the int8 scales, idxraw and pooled keys for rows [0, n_past) of each QSA layer, and rows [0, mtp_past) of the MTP block.

  The copies are `hipMemcpyAsync` calls on the engine stream, packed back to back across 16 MiB pool pages, with one sync at the end.
  The image also takes the session's prefix checkpoints, at most `keep_ckpts` of them, the highest positions:
  - `keep_live = false`: the checkpoints are moved into the image and the engine is reset.
  - `keep_live = true` (fork): the checkpoints are copied and the engine keeps running the sequence.
- **`Engine::unpark(image, keep_image)`.** Runs `reset()` and `kv_ensure(n_past + 1)` (logical KV growth over the aliased slot rows,
  M7.4c), then the H2D copies. It restores n_past, history, mtp_past and the window bookkeeping as `load_state` does. The checkpoints
  are moved back, or copied when `keep_image` is set (a fork from a parked session). The recycled checkpoint buffers are then trimmed
  back to the prefix-cache budget.
- **Pool (`ParkPool`).** One per engine. It holds 16 MiB pages carved from 256 MiB `hipHostMalloc` blocks, which are allocated when
  first needed (or at start with `--park-prealloc`) up to the budget and never freed. A full budget throws a reason with the numbers.
- **`prefix_probe` / `park_probe`.** Read-only versions of the `prefix_restore` decision, on the live state or on an image. They are
  used to choose a fork source. The decision itself moved into one function, `Impl::restore_plan`, which `prefix_restore` now calls;
  its behaviour is unchanged.
- **Failures.** Every failure (no pool, nothing to park, budget, a foreign image, a layout mismatch) returns false or nullptr with the
  reason. A failed unpark leaves the engine reset, never half-loaded.

### 2.2 Server (`src/server/engine_backend.{h,cpp}`, `backend.h`, `api.cpp`, `src/tools/server/main.cpp`)

- **Session table.** A map from id to {park image (null when live), anchor, last_used, requests}. The live session is the engine
  state. One generation still runs at a time: request-granular scheduling, with the existing FIFO ticket queue in `ApiServer`.
- **Routing (design 5.1)**, in `EngineBackend::route`, before `prefix_restore`:
  - An `X-Maavo-Session` header names the session. A new name creates a session.
  - Otherwise, a session **owns** the prompt when the prompt keeps that session's whole previous prompt. Formally: LCP(prompt,
    session history) ≥ anchor, where anchor = the prompt length of the session's last request (n_past if it was cancelled earlier).
    That is the normal agent turn: the end-of-prompt checkpoint serves it. The longest owning match wins, and ties go to the most
    recently used.
  - Owner is the live session → `live`. This is the C=1 path, identical to before plus the match (0.002–0.031 ms measured).
  - Owner is parked → `unpark`. The live session is parked first (detached). Then `prefix_restore` runs as before on the unparked
    state, using the live state or one of the session's checkpoints.
  - No owner → a new session, started from the session that gives the longest reusable prefix (`*_probe`):
    - `fork-live`: the live session is parked with `keep_live`, and the new session continues on the live state;
    - `fork-parked`: the live session is parked and the source is unparked with `keep_image`;
    - `new`: no reusable prefix.

    A second agent that shares the system prompt therefore starts from the first agent's checkpoint at the end of that shared prefix.
- **Why ownership is tested.** Without it, agent B's first request (about 20K shared tokens with A) would take over A's session and
  truncate it. Agents then ping-pong, which is the HEAD behaviour.
- **Eviction.** Parking needs pool room. The least recently used parked session is evicted until the image fits, never the session
  being unparked or forked from. Evicted sessions are erased together with their checkpoints. The session count is capped by
  `--sessions` with the same LRU rule.
- **When a park fails** (for example, the image is larger than the free budget after every allowed eviction), the session is dropped
  and the log says so: `park_error="..." dropped=sN(park failed)`.
- **Deviation from the design text.** The design says an evicted session falls back "to the session's host checkpoints or a reset".
  Checkpoints hold only the recurrent state, and they need the session's own KV rows in VRAM, which other sessions have overwritten.
  So an evicted session's checkpoints cannot serve. The fallback is a reset (full prefill), and the checkpoints are freed with the
  session. Partial-match restores from checkpoints still happen after an unpark, because the image brings the KV back.
- **Cancellation.** A prefill cancelled between chunks keeps the session with the prefix evaluated so far (anchor = n_past). An engine
  error resets the engine; the empty session is then dropped at the next switch (`dropped=sN(empty)`).
- **Metrics.** These fields go on the `[req N] timing` line and in `maavo.timing` of JSON bodies. The GenResult string fields are new
  (`tags`).
  - `session`, `route` (live, unpark, fork-live, fork-parked, new, unpark-failed, fork-parked-failed), `match` (prefix, header, none),
    `parked`, `fork_from`, `evicted=id(reason,tokens,MiB)`, `dropped`, `park_error` / `unpark_error`;
  - `park_ms`, `park_copy_ms`, `park_alloc_ms`, `park_mib`, `park_tok`, `park_ckpts`;
  - `unpark_ms`, `unpark_kv_ms`, `unpark_copy_ms`, `unpark_mib`, `unpark_tok`;
  - `route_lcp`, `sessions`, `pool_used_mib`, `pool_alloc_mib`, `route_ms`.

  The startup log has a line `sessions: up to N, park pool budget ..., X MiB pinned at start (Y ms)`. The session table is not in
  `/health`: `describe()` runs on the HTTP thread while a generation may be running, and reading the table there would be a data race.
- **Options.**
  - `--sessions N`: default 1 (off); needs `--prefix-reuse`. If the engine cannot park, startup is refused with the reason, with no
    silent single-session fallback.
  - `--park-mib N` (default 4096), `--park-prealloc`, `--park-ckpts N` (default 3, about 63.1 MiB each, pageable).

## 3. Acceptance

### (a) Bit-identical park → unpark → continue

New test `backend_session_park_exact` (filter `backend_session`, part of the `gpu_backend` ctest entry). It runs on the UD-IQ2_XXS
window + MTP engine: max_ctx 4096 (F16 KV), batched prefill in 256-token chunks, checkpoints every 512 positions. Run time 18.1 s.
1. **Engine level.** Prefill a 1,267-token prompt and decode 20 tokens with adaptive spec. Then park, prefill another sequence (1,276
   tokens), and unpark. Afterwards `state_snapshot()` (K, V, idxraw and pooled of every QSA layer, GDN S and conv, PLE history) is
   byte-identical to the state before the park. History, mtp_past and the checkpoint positions are equal too. Park took 20.53 ms
   (95.1 MiB, of which 15.75 ms allocating the first pool block); unpark took 4.93 ms.
2. **Backend level.** Two agents share a 600-token prefix. The run A1 B1 A2 B2 A3 B3 through one backend with `--sessions 4` is
   compared with the reference runs A1 A2 A3 and A1 B1 B2 B3 (sessions off, prefix reuse on). B1 forks from A's state in both. Each
   turn's tokens are equal:
   - greedy with adaptive k ≤ 3;
   - sampled at T=1.0 / top_k 20 / top_p 0.95 with fixed seeds and a fixed k = 2. With adaptive k a sampled run is not reproducible
     even without parking: the distribution is exact, the tokens are not.

   The routes come out as new, fork-live, unpark × 4. The decode after the unpark took both the `continue` and the `checkpoint`
   restore paths.
3. **Header routing.** A new name forks, the same name routes `live`, an unnamed prompt that both sessions own equally goes to the
   most recent one, and the first session's id unparks it.
4. **Production config, greedy** (`bench/results/m10.2/greedy1`, `greedy2`, server `--no-default-sampling`). Agent 0 of the two-agent
   sessions run (10 unparks, up to 60,346 tokens) gives the same reply as the single-agent run in **10 of 10 turns**. The hash covers
   content, reasoning and tool-call names and arguments; tool-call ids are random per server and not in the prompt.

### (b) Two-agent replay: switch TTFT is unpark plus new tokens

`bench/results/m10.2/two1` (sampled, server defaults) and `greedy2` (greedy). Each is HEAD vs sessions, `AGENTS=2 TURNS=10`, cold start.
- With sessions, every switch after the first round routes `unpark`, and the prefill covers only the new tokens:
  - the reply re-rendered (thinking stripped) plus the tool result;
  - on average 4,015 new tokens (sampled) and 4,092 (greedy), against 24,258 and 24,395 for HEAD. HEAD restores the shared
    system-prompt checkpoint at about 20.5K and re-prefills the rest of each conversation.
- **TTFT − prefill** with sessions and a preallocated pool: park + unpark is 36.5–77.5 ms per switch (each 18.1–39.8 ms). The rest of
  TTFT is the prefill of the new tokens and the first visible token. The client's TTFT counts the first streamed delta, and HEAD has
  the same gap.
- **Unpark against depth** (greedy2; the 23,751-token row is from two1):

  | Tokens | Unpark ms | KV growth ms | Copy ms | MiB |
  | --- | --- | --- | --- | --- |
  | 23,751 | 18.04 | 2.38 | 15.66 | 400.0 |
  | 56,243 | 36.30 | 3.46 | 32.83 | 860.8 |
  | 58,761 | 37.73 | 3.56 | 34.16 | 896.5 |
  | 60,346 | 38.58 | 3.56 | 35.01 | 919.0 |

  At 58K the image is 896.5 MiB = 940.1 MB. The design estimated 928.7 MB and 38.1 ms at 24.4 GB/s. The measured H2D rate is 27.5 GB/s.
- **Pool growth on demand stalls the switch.** In the sampled run the pool grew six times, by 256–512 MiB each time. Each growth
  added 286–1,402 ms to that park (`park_alloc_ms`: 1034.8, 1112.8, 653.0, 1401.9, 505.1, 286.0), about 0.4–0.9 GB/s of pinning on
  this host. With `--park-prealloc`, parks cost 18–40 ms. The exception is a fork-live park, 76.5 ms, which also copies three 63.1 MiB
  checkpoints in pageable memory. Preallocating 4096 MiB at startup took 7,705 ms (`conc` run).
- **Concurrent requests** (`conc`: 2 agents, each in its own thread, 6 turns, preallocated pool). Requests queue FIFO, and the route
  per request is still correct (unpark at every switch). TTFT then includes the queue wait for the other agent's turn: queue 1.0–3.8 s
  per request after the first, and 8.7 s for the first, which waited for the other agent's 23.7K cold prefill.
- **Eviction** (`evict`: 3 agents, `--park-mib 1024`, deliberately too small). 9 LRU evictions, one park that failed for budget (logged
  with the numbers, then the session was dropped), 1 fork-parked. Under round robin, LRU always evicts the agent that runs next, so a
  budget below the total of all images thrashes. Section 6 covers budget sizing.

### (c) C=1 unchanged

`bench/results/m10.2/c1ab1` (order h1 s1 s2 h2) and `c1ab2` (order s3 h3 h4 s4); summary script `bench/results/m10.2/ab_c1.py` →
`ab_c1.txt`. One agent, 16 turns, 23.7K → 86K tokens, sampled, cold start. HEAD build (`git archive a843327`, built into a scratch dir that was deleted afterwards; rebuild it for a rerun) against this build with
`--sessions 4`. The sessions runs routed `live` on all 60 requests after the first (`new`) and allocated no pool memory.

| Pair | Decode tok/s HEAD / sessions | Prefill tok/s HEAD / sessions |
| --- | --- | --- |
| 1 | 107.38 / 109.15 | 2,571.68 / 2,778.42 |
| 2 | 109.22 / 108.75 | 2,718.67 / 2,769.04 |
| 3 | 106.98 / 106.89 | 2,816.11 / 2,508.51 |
| 4 | 107.90 / 105.78 | 2,787.92 / 2,741.77 |
| Mean diff (95% CI) | −0.23 [−3.66, +3.21] | −24.16 [−488.42, +440.11] |

- **Excluding turn 0** (the cold start): decode −0.04 [−3.36, +3.28], prefill −78.71 [−477.01, +319.60].
- **The prefill spread is host page-fault bursts,** not the code path:
  - s3 turn 5: 2,801 major faults, `pf_prep_ms` 2,072, prefill 4,568 ms against 2,543 ms in h3;
  - h1 turn 0: 14,968 faults.

  MemAvailable was about 9.2 GB during the runs.
- **Load averages** were 2.58–3.90 across the two batches. Batch 2 was above 3 for most of its runs, so under the measurement rule it
  is indicative only. The server's own host threads count in the load average.
- **The only code on the C=1 path** is the match in `route()`: 0.002–0.031 ms per request, measured.

### Tests

- `ctest -L quick`: 7/7 passed, 107.1 s (`bench/results/m10.2/ctest_quick.log`).
- Full ctest: 18/18 passed, 869.9 s (section 7).

## 4. RAM use (MemAvailable, from the replay batch logs; the machine has 30 GiB)

| Server state | Ready | After the session |
| --- | --- | --- |
| HEAD, 1 agent | 10.74–11.04 GB | 9.18–9.31 GB |
| sessions, 1 agent (no parks, no pool) | 10.88–10.99 GB | 9.18–9.27 GB |
| HEAD, 2 agents × 10 turns | 10.90 GB | 9.56–9.70 GB |
| sessions, 2 agents, pool on demand (grew to 2,048 MiB, peak use 960 MiB) | 10.96 GB | 7.76 GB |
| sessions, 2 agents, `--park-mib 2560 --park-prealloc` | 8.32 GB | 7.43 GB |
| sessions, 2 agents concurrent, `--park-prealloc` (4096 MiB) | 6.65 GB | 5.76 GB |
| sessions, 3 agents, `--park-mib 1024` | 10.94 GB | 8.68 GB |

- **Pinned pool:** exactly the budget when preallocated, otherwise what has grown. The pool peak equals the images of every session
  at the moment of a switch: the parked ones, the one being parked, and the target, which is held until its copy ends.
- **Pageable, per parked session:** up to `--park-ckpts` checkpoints of 66,191,360 B (63.1 MiB), 189 MiB at the default of 3. The live
  session's checkpoints and the recycled buffers stay within `--prefix-cache-mib` (1536) as before.

## 5. Open items and notes

1. **Production defaults.** A 4096 MiB preallocated pool leaves about 5.8–6.7 GB MemAvailable with the server running. That is close
   to the 4 GiB floor of the build rule while other agents build.
   - Two agents up to about 60K need about 2.8 GB: two images plus the one in transit (943 MiB at 62K).
   - Four agents at 58K need 4 × 0.94 GB = 3.75 GB, which fits 4096 MiB only barely.
   - Options: preallocate a smaller budget (2560 MiB served two agents), or grow on demand and accept a 0.3–1.4 s stall on each
     growth. A middle way, not built: grow in the background after a park when the free pages fall below the largest image.
2. **Interleaving policy under a small budget.** LRU evicts exactly the next agent under round robin. M10.4's scheduler could prefer
   evicting the session with the longest idle time relative to its turn period, or spill to NVMe (M10.6).
3. **Incremental park (not built).** KV is append-only, so an image kept after unpark could be topped up with only the rows written
   since. A park would then cost about 3 ms plus the delta instead of 18–40 ms. That needs a low-water mark of overwritten positions
   (rollback and prefix_restore lower it) and a byte-compare test. Not built because the full copy already meets the target, and
   exactness was the priority.
4. **The fork-live park** copies its checkpoints (76.5 ms for 3 × 63.1 MiB, once per new agent).
5. **Ownership rule.** A prompt that rewrites part of the previous prompt (compaction, edited history) does not own the session. It
   becomes a fork, costing one park of about 20–40 ms, and the old session ages out by LRU. In the C=1 replay every turn owned its
   session (60/60 `live`).
6. **Timing validity.** The C=1 A/B ran at load 2.6–3.9 (section 3c). A rerun on a quiet machine:
   `PORT=8092 scripts/gpu_run.sh scripts/bench/agent_replay.sh OUT BUILD 'h1|cold|||HEAD_BUILD' 's1|cold|--sessions 4|' 's2|cold|--sessions 4|' 'h2|cold|||HEAD_BUILD'`,
   then `python3 bench/results/m10.2/ab_c1.py` with the pair paths adjusted.
7. **Not tested:** a cancelled request in the middle of a multi-session run, the `unpark-failed` path, max context (131K) images, and
   F16 KV in production (it doubles the image size).
8. **The new test is in the `full` tier only** (`gpu_backend`, 18 s). Adding `backend_session_park_exact` to `MAAVO_GPU_QUICK_FILTER`
   is the call.

## 6. Replay harness changes (`scripts/bench/agent_replay.py`, `agent_replay.sh`)

- **New `agent_replay.py` options:**
  - `--agents N` (1..4): agent i > 0 gets its own first task and its own tool-file RNG (`--seed + 7919 i`), and shares the system
    prompt.
  - `--agent-salt`: every agent gets its own system prompt.
  - `--concurrent`: one thread per agent.
  - `--session-header`: sends `X-Maavo-Session: agent<i>`.
- **Unchanged for one agent:** `--agents 1` produces the same requests as before (same seeds, salt and RNG).
- **Joining the server log:** with several agents, each turn is matched to the server log by its prompt and completion token counts.
  A turn is a "switch" when the previous request in server order belonged to another agent. The summary prints a table per request
  (route, restore, park and unpark ms, queue ms) and the switch / no-switch TTFT statistics.
- **`agent_replay.sh`:** new env `AGENTS`, `CONCURRENT`, `AGENT_SALT`, `SESSION_HEADER`, and an optional fifth spec field with another
  build dir (for HEAD in an A/B). `PORT=8092` was used for every run here.

## 7. Tests run

- `maavo_gpu_tests backend_session_park_exact`: pass, 18.1 s.
- `ctest -L quick`: 7/7, 107.1 s.
- Full ctest (`ctest -L full`) on the final build: 18/18 passed, 869.9 s (`bench/results/m10.2/ctest_full.log`; gpu_backend 21.3 s with the new test).

## 8. Changed files

- `src/engine/engine.h`, `src/engine/engine.cpp`: ParkPool, `Engine::ParkedState`, park / unpark / probes, `restore_plan` (prefix_restore
  refactor).
- `src/server/backend.h`: `GenOptions::session`, `GenResult::tags`.
- `src/server/api.cpp`: the `X-Maavo-Session` header goes to GenOptions; tags are printed in the timing line and JSON.
- `src/server/engine_backend.h`, `src/server/engine_backend.cpp`: session table, routing, park and evict, metrics.
- `src/tools/server/main.cpp`: `--sessions`, `--park-mib`, `--park-prealloc`, `--park-ckpts`, the startup line.
- `tests/test_gpu_backend.cpp`: `backend_session_park_exact`.
- `scripts/bench/agent_replay.py`, `scripts/bench/agent_replay.sh`: multi-agent mode.
- No Windows or platform files changed. Nothing in the shared code is OS-specific: the pool uses `hipHostMalloc` inside the engine,
  like the other pinned buffers.
