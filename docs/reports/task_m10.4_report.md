# Task M10.4: concurrent scheduler in maavo-server

Build dir `build_m104` (Release, MAAVO_GPU on).
Raw data: `bench/results/m10.4/` (git-ignored).

## 0. Summary

- **Built:**
  - `ConcurrentBackend` (`src/server/scheduler.{h,cpp}`), behind the new `--concurrent N` flag (2..4), with:
    - continuous batching (k = 0 shared `eval_ms` passes);
    - a single-launch batched sampler with per-row parameters;
    - prefill interleave (SRPT with aging, bounded wait, φ time share, 1024-token pieces);
    - solo speculation at C = 1;
    - session lifecycle (vacate, residents, promotion, cancellation);
    - per-request and `/health` counters.
  - Engine support for the above:
    - `prefill_part`;
    - `ms_load_extend`;
    - `mtp_catchup`;
    - `window_hidden_to_host`;
    - `sample_rows`;
    - a decode yield/resume hook and a draft controller that persists across a request's decode calls.
- **Exactness holds everywhere it was tested.**
  - GPU tests: 2 and 4 agents, multi-turn, staggered joins. Modes: greedy with adaptive speculation, seeded sampled with plain decode, and mixed greedy plus seeded sampled with `--spec-sampled-k 2`. Also a page pool too small for all decoders, and client cancels mid-decode and mid-prefill. Every turn equals the agent served alone.
  - Production replays (UD-IQ4_XS, greedy): every turn of every agent is identical across time-sliced and concurrent servers:
    - C = 2: 12/12 turns per run, 6 runs;
    - C = 4: 16/16 turns per run, 5 runs;
    - C = 1: 8/8 turns per run, 6 runs.
- **Acceptance is not met.** All runs below had load averages of 2.1–4.9 (section 4.0), so by the measurement rule these are indicative, not valid timing results.

  | Gate | Target | Measured | Verdict |
  | --- | --- | --- | --- |
  | C = 2 aggregate tok/s | ≥ 1.2× time-sliced | 0.69× | fails |
  | C = 2 TTFT | ≤ 1.5× time-sliced | worst per-agent mean 1.40× | passes |
  | C = 4 aggregate | ≥ 1.2× time-sliced (the gate is stated for C = 2) | 0.60× | fails |
  | C = 4 TTFT | ≤ 1.5× time-sliced | 1.48–1.72× | fails |
  | C = 1 unchanged | no change | aggregate −10.8 tok/s (95% CI [−19.3, −2.3]) | fails |

  Two causes, each measured:
  1. **VRAM carve-out.** The secondaries' rings and page pool are a fixed reserve taken from the expert cache: 188 → 153 expert slots per layer at `--concurrent 2`.
     - Time-sliced with the same reserve loses the same amount (0.76× aggregate at C = 2).
     - At C = 1, `--concurrent` against time-sliced with the same reserve is 1.0018×, 95% CI [−6.0, +6.2] tok/s. The scheduler's own C = 1 path costs nothing measurable; the reserve costs prefill −31% and decode −6.5%.
  2. **k = 0 shared passes don't pay off on this workload.**
     - Agent decodes rarely overlap: mean C per pass was 1.19–1.37, because the turns are prefill-dominated.
     - A C = 2 k = 0 pass makes 2 tokens in ≈ 22 ms, no better than solo speculation (≈ 105 tok/s).
     - Prefill in 1024-token pieces is slower than one call: 1,644 against 2,009 tok/s at the same reserve, C = 4.
     - With the reserve held equal, concurrent is 0.90× time-sliced at C = 2 and 0.80× at C = 4.
- **Not built:**
  - k = 1 in shared passes (batched MTP and `spec_verify` of secondaries' rows);
  - pages lent from the expert cache on demand (section 6);
  - small appends riding in decode passes (rejected: it breaks exactness, section 5.3).

## 1. What was built

### 1.1 Engine (`src/engine/engine.{h,cpp}`, `prefill.{h,cpp}`)

- **`prefill_part(tokens, n, run, argmax_last, want)`.** Evaluates one piece of a prefill run `[run.pos0, run.end)`. Consecutive pieces give exactly the state, last token, logits and prefix-checkpoint positions of one uninterrupted `prefill()` of the run.
  - Checkpoints are taken only where the uninterrupted call takes them: chunk ends of the run's grid that are multiples of `prefix_interval`, and the run end. This is `pf_ckpt_due`.
  - The lone-last-token rule (odd end, M6.3 pairing) applies only to the final piece (`Prefiller::run(..., final_piece)`).
  - Every piece boundary must be an even offset from `run.pos0`.
  - A piece that starts off the run's chunk grid (multiples of `prefill_chunk` from `run.pos0`) is evaluated as sub-calls split at the grid. A piece that starts on the grid is one call.
  - The split was first unconditional. It made a 24K whole-prompt prefill six `prefill()` calls and cost about a third of the prefill rate (smoke run: 2,051 against ≈ 3,000 tok/s), so it now splits only off-grid.
- **`ms_load_extend(sid)`.** The live sequence, whose history is a prefix of secondary `sid`'s, becomes `sid`'s sequence without a reset.
  - Copied: only the KV rows the secondary added (trunk QSA layers, and the MTP block's rows from `min(live mtp_n, sid mtp_n)`), the GDN S/conv state, `ple_hist` and `hprev`.
  - Kept: the live sequence's prefix checkpoints and its M10.2b park link.
  - An empty live sequence makes it `ms_load`.
- **`window_hidden_to_host(row, dst)`** copies the hidden state of a window or `eval_ms` pass row to the host. **`hidden_size()`** returns HD.
- **`mtp_catchup(rows, n)`** catches the MTP cache up from `mtp_past()` to `n_past()` with host hidden states the caller logged (batches of 8, through an `hsrc` override in `mtp_draft`). Afterwards `mtp_past() == n_past()` and the kept hidden state is h_{n_past−1}, as after a speculative round that settled there.
- **`sample_rows(rows, n, sp[], hist[], n_hist[], seed[], index[], out)`.** Draws from 1..4 rows of the last `eval_ms_keep` / `eval_window_keep` pass in ONE sampler launch, each row with its own parameters, penalty history, seed and RNG index.
  - Kernel (`sampler.hip`, `sampler_params.h`): `SmpArgs::per_row` (mode 0 only) with `RowDesc::prm` / `seed` per row.
  - Launch-wide stages (top-k / top-p descent, the kept-weight pass) run when any row needs them. A row that does not need them discards the result. The barrier sequence stays uniform.
  - `per_row = 0` is the old path unchanged: plain draws, draft steps, verify.

### 1.2 Decode loop (`src/engine/spec.{h,cpp}`)

- **`GenHooks::yield`.** At a round boundary (speculative) or after a delivered token (plain), `decode` returns `GenStop::Yield` with `GenOutcome::pending`.
  - The speculative path settles first (`settle(n_past)`), so the engine is where plain decode would be and the MTP cache is in step.
- **`GenParams::resume` / `resume_done`** continue a request whose pending token was already delivered: the RNG index and the max_new count go on.
- **`GenParams::ctl`.** A `DraftController` owned by the caller, so a request that yields and resumes chooses the same draft lengths as one uninterrupted call.

### 1.3 Server

- **`ConcurrentBackend`** (`src/server/scheduler.{h,cpp}`) is a `GenerateBackend` wrapping an `EngineBackend` with sessions.
  - One scheduler thread owns the engine. Request threads enqueue a job and wait; their token callbacks run on the scheduler thread, as they do inside `engine::decode` today.
- **Admission: SRPT.** The key is remaining prompt tokens (longest prefix match against the sessions' histories) minus 3 × wait ms (`srpt_aging`). The rest of admission:
  - A finished session still in a secondary slot (a resident) that the request continues is made live first.
  - Then `EngineBackend::route` and `prefix_restore`, the same code as `generate`.
  - A decoding primary that holds the live sequence is first moved into a free slot (`ms_store`; its park image is taken by the route's `park_active`).
- **Bounded wait.** A new prompt waits up to `prefill_wait_ms` (default 1000 ms, the design's W_max) while sessions decode.
  - A lone decoding primary keeps its solo speculative decode meanwhile and yields at the deadline or on a new arrival.
  - If no slot or no pages are free for the primary, admission retries every 50 ms and the primary decodes meanwhile.
- **Prefill pieces.**
  - Nobody decoding: the whole remaining prompt in one `prefill_part` call, which is today's path.
  - Sessions decoding: φ time share. One piece of `chunk` tokens (default 1024), then decode passes for `piece_ms × (1 − φ) / φ` of measured wall time.
  - The share uses each piece's measured time, not a model: no linear fit and no chunk table.
  - Prefill never shares a pass with decode.
- **Shared passes.** One `eval_ms` / `eval_ms_keep` pass carries one pending token per decoding session, up to 4, with k = 0.
  - Greedy rows use the pass argmax.
  - Sampled rows are drawn with the session's own history, seed and RNG index = tokens delivered so far, as in plain decode. Two or more sampled rows use one `sample_rows` launch (`--conc-no-batched-sampler` turns this off).
  - Each row's hidden state is logged to the host (32 KiB per token per session, at most 16,384 rows; the overflow is counted) for the MTP catch-up. This happens only with speculation on.
- **Solo path.** With exactly one decoder and no admission pending, it is made live if needed and runs `engine::decode` with the backend's `SpecConfig`: the same speculation as `EngineBackend::generate`.
- **Bound sessions.** A sampled request with a reproducible speculative realization (`--spec-sampled-k > 0` or `--spec-static-cost`) never rides in shared passes.
  - As the primary, its solo rounds (one round per yield) alternate with the others' shared passes. Its draws follow the solo k-sequence.
  - With adaptive (clock-driven) k, a sampled solo run is itself not reproducible (M9.5), so such requests do share passes at k = 0. Their realization is plain decode's from the join on; the distribution is exact.
- **Promotion (`make_live`).** A decoding session in a secondary slot becomes the live sequence:
  - its park image (taken when it left the live sequence, with its prefix checkpoints) is unparked, or restored from spill, through the route's target branch;
  - `ms_load_extend` adds the rows decoded since;
  - `mtp_catchup` replays the logged hidden states.
  - The result is the state a solo turn has at that point.
- **Residents.** A session that finishes in a slot keeps its final state there. When the live sequence is free, the next scheduler step materializes it, the same way as a promotion, and takes the end-of-turn checkpoint. The next route parks it, so idle sessions go to the M10.2 pool and spill tier as before.
- **Cancellation.** A client cancel is checked before every shared pass, between prefill chunks (the engine's prefill cancel hook) and inside solo decode. A cancelled session's state stays valid for its next request.
- **Page exhaustion.**
  - A decoder that needs a new page per QSA layer when fewer than 11 are free waits (`stalls` counter).
  - If no row can run and the live sequence is free, a waiting decoder is promoted (its pages return to the pool).
  - Admission waits while the primary cannot be moved out.
- **API (`api.cpp`).** Admission keeps the FIFO ticket order but lets up to `max_concurrent()` requests run.
  - `/health` gains a `concurrency` object with the scheduler counters:
    - jobs, decoding, prefilling, residents;
    - passes, pass_rows, mean_c, pass_ms_mean;
    - prefill_pieces, solo_decode_calls, yields, vacates, materializations, catchup_rows;
    - admitted, finished, stalls, hidden_log_overflow, ckpts_lost;
    - pages_peak, pages.
- **Per-request timing tags (server log and response `timing`):**
  - queue, passes and mean C: `conc_queue_ms`, `conc_passes`, `conc_mean_c`, `conc_pass_ms`;
  - prefill pieces and their waits: `conc_pieces`, `conc_piece_ms`, `conc_chunk_waits`, `conc_prefill_wait_ms`;
  - solo decode: `conc_solo_calls`, `conc_solo_ms`, `conc_yields`, `conc_stalls`;
  - moves between live and slots: `conc_vacate_ms`, `conc_materialize_ms`, `conc_catchup_rows`;
  - `conc_ttft_ms`, the time to the first delivered token;
  - tag `conc=solo|shared|mixed`.
- **CLI (`src/tools/server/main.cpp`).**
  - Flags: `--concurrent N`, `--conc-pool-mib` (default 2048), `--conc-chunk` (1024), `--conc-phi` (0.5), `--conc-prefill-wait-ms` (1000), `--conc-no-batched-sampler`.
  - `--cache-reserve` is raised by pool + N × 2 × 64 MiB rings + 64 MiB (logged at start).
  - `create()` refuses unless all of these hold:
    - sessions are on;
    - `--sessions ≥ N`;
    - window exec;
    - batched prefill.
  - Secondary slots = N (ring 2).

### 1.4 Not changed

- `src/platform/*`, Windows scripts: no changes.
- `engine_backend.cpp`: one line, the `GenStop::Yield` switch case, which is never reached there. `engine_backend.h`: a friend declaration for `ConcurrentBackend`. No overlap with M10.6b's spill work beyond this.
- `EngineBackend::generate`: unchanged. Without `--concurrent` the server is the M10.2 server.

## 2. Exactness argument

A session's tokens depend on:
- (a) the KV and recurrent state rows of every position;
- (b) the sampled RNG index;
- (c) which positions were computed by prefill and which by decode, since a later turn restores from the newest checkpoint at or below its common prefix and re-prefills from there.

The scheduler keeps all three as in a solo run:
- M10.3: a pass row is bit-identical to the session's own N = 1 window pass.
- `prefill_part` pieces equal one `prefill()`, state and checkpoints included.
- Promotion restores the park image plus the rows added since. The checkpoints are those the session had when it left the live sequence, as in M10.2.
- The MTP cache is caught up exactly. Drafts after the catch-up equal those of the per-position settle path, checked by test.
- The end-of-turn checkpoint is taken on the same state, with the MTP cache in step only where a solo turn has it in step: with speculation. With plain decode the MTP cache lags and the checkpoint is declined, as in solo.

Inherited from M10.2, not new: a parked session keeps only its 3 highest checkpoints (`--park-ckpts`), and a session evicted from the pool and spill tier re-prefills. A turn that restores below those checkpoints differs from a never-parked solo run. This is counted as `ckpts_lost` when the scheduler hits it; it was 0 in every test.

## 3. Tests

All GPU tests ran through `scripts/gpu_run.sh` from the repo root.

### 3.1 New: `tests/test_gpu_scheduler.cpp` (ctest `gpu_scheduler`)

All four use one pooled UD-IQ2_XXS engine: batched prefill chunk 256, prefix cache, interval 512, max_ctx 4096.

- **`sched_prefill_part_exact`** (quick). A 2,008-token run cut into pieces. All five cases: same last token, same checkpoint positions, same `mtp_past`, 0 state tensors differ.

  | Run start | Pieces | Count |
  | --- | --- | --- |
  | 0 | 128 | 16 |
  | 0 | 1024 | 2 |
  | 301 (odd) | 200 | 9 |
  | 300 | 366 | 5 |
  | 0 | 2, then 1024 | 3 |

  The last case found the off-grid checkpoint bug (1 checkpoint against 4) that the grid split fixed.
- **`sched_extend_catchup_exact`** (quick). Prefill, `ms_store`, 13 tokens decoded in a secondary with `eval_ms`. The hidden rows equal those of the live N = 1 passes bit for bit. `ms_load_extend` + `mtp_catchup` give:
  - 0 state tensors differ;
  - the same checkpoint positions;
  - the same MTP drafts (13 198 2380) as the natural per-position path (`mtp_draft` + `mtp_keep_hidden` after every pass) and as live decode + catch-up.
- **`sched_concurrent_exact`** (quick, 19.3 s). Two agents, two turns each; B joins when A has 4 tokens.
  - Three modes:
    - greedy with adaptive speculation;
    - seeded sampled (T 0.8, top_k 40, top_p 0.95), plain decode;
    - A greedy and B seeded sampled with `--spec-sampled-k 2` (B decodes in solo rounds; bounded wait 40 ms).
  - In every mode, every turn equals the agent served alone.
  - Cancellation scenario: B is cancelled after 5 tokens during shared passes, C during its prefill; both return `Cancelled`, and A's two turns equal A alone.
- **`sched_agents4_full`** (full tier, 59.2 s). Four agents, three turns each, staggered. Prompts from 4 lines of text to 150 lines (the long one is prefilled in pieces while the others decode). One agent has no shared prefix.
  - Four modes: the three above, plus greedy with a 110 MiB page pool (too small for every decoder, so admissions wait).
  - 12/12 turns equal in every mode.
  - Counters, greedy mode: 173 passes, 391 rows (mean C 2.26), 22 pieces, 10 vacates, 10 materializations, 391 catch-up rows, `ckpts_lost` 0.

### 3.2 New: `smpgpu_sample_rows_batched` (`tests/test_gpu_sampling.cpp`, quick, no model)

- 60 launches of 1..4 rows (150 draws) with random per-row parameters: greedy rows among sampled ones, top-k / top-p / min-p / penalties / temperature_last mixed.
- 0 draws differ from `sample_row` on the same row, and 0 from the CPU reference.
- Host wall time inside the test, all 60 launches: 11.13 ms batched against 19.34 ms per-row. An in-test reading, not a measurement session.
- `smpgpu_timing` (same run): one plain sampled draw costs 508–576 µs. At C = 4 with sampled rows, per-row calls would add ≈ 1.5–2 ms per pass; this is not measured in a pass.

### 3.3 Final full ctest on the final build (`build_m104`)

- CPU tests: 6/6 passed (`unit_tests`, `tokenizer_parity`, `chat_template_parity`, `schema_validation`, `server_api`, `sampling_cpu`), 19.7 s.
- GPU hold 1: 11/11 passed, 458.0 s (`bench/results/m10.4/ctest_hold1.log`):

  | Test | Time |
  | --- | --- |
  | gpu_gemv | 2.4 s |
  | gpu_moe | 7.3 s |
  | gpu_ops | 2.6 s |
  | gpu_forward | 16.6 s |
  | gpu_persistent | 9.1 s |
  | gpu_window | 73.0 s |
  | gpu_prefill | 22.4 s |
  | gpu_backend | 41.3 s |
  | gpu_scheduler | 91.7 s |
  | gpu_sampling | 9.7 s |
  | gpu_quick | 182.0 s |

  `gpu_quick` now includes `smpgpu_sample_rows_batched`, `sched_prefill_part_exact`, `sched_extend_catchup_exact` and `sched_concurrent_exact`.
- GPU holds 2 and 3 (`gpu_spec`, `gpu_cache`, `gpu_spec_sampling`): all passed, section 3.4.

### 3.4 Holds 2 and 3

- Hold 2: `gpu_spec` passed (158.0 s), `gpu_cache` passed (257.7 s); 415.7 s in all.
- Hold 3: `gpu_spec_sampling` passed (355.7 s).
- Log: `bench/results/m10.4/ctest_hold23.log`.

**Full ctest on the final build: 20/20 passed** (6 CPU + 14 GPU, in three lock holds).

## 4. Measurements

**Setup.**
- Production server arguments, from `scripts/bench/agent_replay.sh`: UD-IQ4_XS, expert cache, ctx 131344 (int8 KV), adaptive speculation k ≤ 3, prefix reuse.
- Every run adds `--sessions 4` (6 at C = 4), `--park-prealloc` and `--no-default-sampling` (greedy). Greedy means every server variant generates the same tokens, so the work is identical and the aggregate is comparable; the replies were checked equal.
- Same build (`build_m104`), warm page cache, `CONCURRENT=1 AGENTS=N`, `MAXTOK=512`. Aggregate tok/s = completion tokens / client wall time from the first send to the last turn end.
- Summaries: `scripts/bench/m104_summary.py`, outputs `summary_*.txt` in each result directory.
- Variants:
  - **ts** = time-sliced: M10.2 sessions, no `--concurrent`, reserve 512.
  - **tsr** = time-sliced with `--cache-reserve` equal to the concurrent server's raised reserve.
  - **cc** = `--concurrent N`.

### 4.0 Load: every batch is indicative only

The 1-minute load average during the batches was 2.1–4.9. Every batch has readings above 3, and the server's own host threads count. Under the measurement rule (discard at load > 3) **none of these is a valid timing result**; rerun them in a measurement session (section 7). They are recorded because the effects are large (10–40%) and consistent across the interleaved pairs.

### 4.1 C = 2 (`bench/results/m10.4/c2`, order ts1 cc1 tsr1 tsr2 cc2 ts2, AGENTS=2 TURNS=6)

| Run | Aggregate tok/s | Agent 0 mean TTFT | Agent 1 mean TTFT |
| --- | --- | --- | --- |
| ts1 / ts2 | 49.71 / 48.88 | 5.630 / 4.854 s | 4.691 / 5.662 s |
| tsr1 / tsr2 (reserve 3008) | 38.31 / 37.02 | | |
| cc1 / cc2 | 34.04 / 33.85 | 7.332 / 7.390 s | 6.861 / 6.932 s |

- cc / ts:
  - aggregate 0.6886 (gate ≥ 1.2: **fails**);
  - per-agent mean TTFT 1.4043 and 1.3322 (gate ≤ 1.5: passes);
  - per-turn ratios range 0.68–1.99.
- cc / tsr: aggregate 0.9012; TTFT 1.0058 and 0.9539.
- Replies: 12/12 turns equal in all 6 runs.
- Scheduler, mean per request (cc1): conc_mean_c 1.37, passes 119.7, pieces 2.33, chunk waits 0.83, queue 2,531 ms.
- Not measured: the M10.2 report's own `conc` run (`bench/results/m10.2/conc`, other HEAD, sampled, 6 turns) is not comparable. The time-sliced baseline here is this build without `--concurrent`, run in the same lock hold.

### 4.2 C = 4 (`bench/results/m10.4/c4`, order ts1 cc1 tsr1 cc2 ts2, AGENTS=4 TURNS=4, `--sessions 6`)

| Run | Aggregate tok/s |
| --- | --- |
| ts1 / ts2 | 46.27 / 46.33 |
| tsr1 (reserve 3136) | 35.08 |
| cc1 / cc2 | 28.38 / 27.60 |

- cc / ts: aggregate 0.6045; per-agent mean TTFT 1.5726, 1.6608, 1.4763, 1.7156.
- cc / tsr: aggregate 0.7979; TTFT 1.18, 1.41, 1.02, 1.19.
- Replies 16/16 equal in all 5 runs. Mean C per request 1.19 / 1.26.
- Where the time goes (cc1 against tsr1, same 90,479 prompt tokens and 2,384 generated):
  - prefill pieces 55.0 s (1,644 tok/s) against 45.0 s in tsr1 (2,009 tok/s, server `prefill_ms` sum);
  - shared passes: 1,871 session-passes (a pass counted once per session in it), 14.27 ms per pass (sum of `conc_pass_ms` / sum of `conc_passes`);
  - solo decode 4.6 s; vacates 0.5 s;
  - tsr1 decode: 22.2 s (107.3 tok/s).

### 4.3 C = 1 (`bench/results/m10.4/c1`, order off1 on1 offr1 offr2 on2 off2, AGENTS=1 TURNS=8)

Same 55,967 prefilled and 1,717 generated tokens in every run; replies 8/8 equal.

| Run | Aggregate tok/s | Prefill tok/s | Decode tok/s | Expert slots / layer |
| --- | --- | --- | --- | --- |
| off1 / off2 | 49.99 / 49.35 | 2,930.7 / 2,870.5 | 113.54 / 113.19 | 188 |
| offr1 / offr2 (reserve 2880) | 38.92 / 38.65 | 2,014.9 / 1,994.8 | 105.94 / 106.34 | 153 |
| on1 / on2 (`--concurrent 2`) | 38.51 / 39.20 | 1,977.2 / 2,050.0 | 106.30 / 105.03 | 153 |

- Paired differences, n = 2, t(1), `c1/ab_ci.txt`:
  - on − offr (scheduler code path, same cache):
    - aggregate +0.068, 95% CI [−6.048, +6.185];
    - prefill +8.7 [−581, +599];
    - decode −0.473 [−11.07, +10.13].

    No difference shown; the CI is wide at n = 2.
  - on − off (the flag as shipped):
    - aggregate −10.815 [−19.293, −2.336];
    - prefill −887.0 [−1,731, −43];
    - decode −7.695 [−13.56, −1.83].

    **"C = 1 unchanged" fails** because of the fixed VRAM reserve, not because of the code path.
- At C = 1 the scheduler runs exactly today's engine calls: one `prefill_part` call that equals `prefill()` (tested), then `engine::decode` with the same `SpecConfig`. The only additions are an atomic yield check per round and the scheduler thread hand-off.

### 4.4 Policy sensitivity, C = 2 (`bench/results/m10.4/c2pol`, ccw1 tsr1 ccw2)

Settings: `--conc-pool-mib 1024 --conc-prefill-wait-ms 5000 --conc-chunk 4096`; reserve 1856, 168 expert slots per layer.

| Run | Aggregate tok/s |
| --- | --- |
| tsr1 | 45.11 |
| ccw1 / ccw2 | 42.50 / 44.99 |

- Ratio 0.9698; TTFT 1.0885 and 0.9398; replies equal.
- With a long wait and full chunks the scheduler mostly time-slices (mean C 0.67 per request: most requests decode solo).
- Across batches (not paired): the 1856 reserve cost 49.30 → 45.11 (−8.5%) against ts at C = 2; the 3008 reserve cost −24%.

### 4.5 Smoke run (`bench/results/m10.4/smoke`)

The first production run found the unconditional grid split in `prefill_part`: prefill 2,051 tok/s, fixed in section 1.1. It also showed a decoder at C = 1 in `eval_ms` while another prompt prefills (14.4 ms per token), which led to the bounded wait.

## 5. Deviations and decisions

1. **The C = 2 gate looks out of reach on this workload with k = 0 passes.**
   - In ts at C = 2, decode is 18.2 s of the 42.5 s / 43.2 s wall time (42.8% / 42.1%, server `decode_ms` sums); prefill is 23.8 s / 24.4 s.
   - The design's C2k1 pass (21.8 ms for 2 × (1 + accepted) tokens) would speed decode ≈ 1.5×, and only while two agents decode at once. Even if every decode token got that speed and nothing was carved out, the run would take 23.8 + 18.2 / 1.5 + 0.5 ≈ 36.4 s, ≈ 1.17×. This is an [ESTIMATE] from the M10.1/M10.3 pass times, not measured.
   - So meeting 1.2× needs both k = 1 shared passes and pages that do not cost expert slots.
2. **Bound sessions (section 1.3).** Sampled requests with `--spec-sampled-k` or `--spec-static-cost` decode in solo rounds, never in shared passes. This keeps them exact, but they get no batching. Adaptive-k sampled requests (the production default, which is non-reproducible even solo) share passes at k = 0.
3. **Small appends riding in decode passes: not built.** A small append evaluated in `eval_ms` rows is computed by the window kernel, while a solo turn computes it with batched prefill. The rows differ (M6.x cut-invariance covers prefill cuts only), so the next turn's tokens would not be bit-identical to solo. The task's exactness rule rules it out unless the rule changes.
4. **Chunk table.** The time share uses each piece's measured wall time, not the M10.1 table and not a linear fit. SRPT orders by tokens with aging, not by predicted time.
5. **Default `--conc-pool-mib 2048` is my choice, not the design's.** Section 4.4 suggests a smaller pool loses less (1024: 168 slots against 153), at the cost of stalls or deferred admissions at depth. A 32K int8 secondary takes 363 pages = 476 MiB.

## 6. Open items

- **Pages from the expert cache on demand** (design: "pre-growth before lending pages"): not built.
  - The page pool and the rings are a fixed reserve at open (`--cache-reserve` raised).
  - Lending them from the expert arena, the way KV growth retires slot rows, collides with the KV's static alias map: the KV at max_ctx already owns the arena's top chunks (1,786 MiB aliased at ctx 131344). It needs a new arena layout. This is the main cause of every throughput result above.
- **k = 1 in shared passes:** batched MTP for secondaries, `spec_verify` of pass rows, a joint controller. Not built.
- **A decoder that is not the primary decodes at k = 0 while a prompt prefills.** Swapping it live per φ cycle (park/unpark ≈ 20–40 ms each) is not built.
- **Hidden-state log.** It costs 32 KiB per token per session in host RAM (16,384 rows = 512 MiB max per session). Beyond the cap, the MTP catch-up uses the last row for the missing positions: drafts differ, greedy output does not. Counted; never hit in tests.
- **`--sessions` should be ≥ N + 2.** A decoding session can be evicted by another request's route; promotion then falls back to `ms_load` and the session loses its checkpoints (`ckpts_lost`). Not observed.
- **`pf_*` timing tags of a piece split at the grid** report the last sub-call only.

## 7. Commands for the measurement session (server stopped, load < 3)

```
# C = 2 (ABBA + same-reserve control); add 'tsr' with --cache-reserve <logged raised value>
AGENTS=2 CONCURRENT=1 TURNS=6 MAXTOK=512 scripts/gpu_run.sh scripts/bench/agent_replay.sh OUT build_m104 \
  'ts1|warm|--sessions 4 --park-prealloc --no-default-sampling' \
  'cc1|warm|--sessions 4 --park-prealloc --no-default-sampling --concurrent 2' \
  'cc2|warm|--sessions 4 --park-prealloc --no-default-sampling --concurrent 2' \
  'ts2|warm|--sessions 4 --park-prealloc --no-default-sampling'
python3 -I scripts/bench/m104_summary.py OUT/ts1_s1.jsonl OUT/ts2_s1.jsonl -- OUT/cc1_s1.jsonl OUT/cc2_s1.jsonl
# C = 4: AGENTS=4 TURNS=4, --sessions 6, --concurrent 4. C = 1: AGENTS=1 TURNS=8, off against --concurrent 2.
```

## 8. Files

- New:
  - `src/server/scheduler.h`
  - `src/server/scheduler.cpp`
  - `tests/test_gpu_scheduler.cpp`
  - `scripts/bench/m104_summary.py`
- Changed, engine and kernels:
  - `src/engine/engine.{h,cpp}`
  - `src/engine/prefill.{h,cpp}`
  - `src/engine/spec.{h,cpp}`
  - `src/engine/sampler.{h,cpp}`
  - `src/kernels/hip/sampler.hip`
  - `src/kernels/hip/sampler_params.h`
- Changed, server:
  - `src/server/api.{h,cpp}`
  - `src/server/backend.h`
  - `src/server/engine_backend.{h,cpp}` (one line plus a friend declaration)
  - `src/tools/server/main.cpp`
- Changed, tests and build:
  - `tests/test_gpu_sampling.cpp`
  - `cmake/maavo_server.cmake`
  - `CMakeLists.txt` (quick filter)
