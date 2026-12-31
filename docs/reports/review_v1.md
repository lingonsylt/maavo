# Review r1 of V1 (confidence gate, `MAAVO_SPEC_GATE`)

Reviewed: `v1/final.patch` on 854ce9c (my worktree's base, and identical to the diff in the author's worktree). Line numbers are those after the patch. Paths without a prefix are in `vp26/`.

## Verdict: accept after fixes

I found no error in sampling, in the state left after a dropped draft, or with concurrent sessions. The fixes are small: F1 (check the switch at startup) before anyone sets it in production, F2 to F4 are wording. The patch can be merged switched off as it is.

## Findings

| # | Severity | Where | Finding |
|---|---|---|---|
| F1 | low, fix before use | `src/engine/spec.cpp:98-110`, `:182` | The switch is first parsed at the first sampled adaptive request. A bad value (`true`, `0.9`) lets the server start and serve greedy requests, then **every sampled request fails**. With `--concurrent` the exception reaches `ConcurrentBackend::loop`, which fails all requests in flight and erases their sessions, each time. Read from the code, not run. Parse it at server start and refuse. |
| F2 | low | `src/engine/sampler.h:46` | The comment "draft states of the last k draft_step calls" is no longer true. Verify uses steps 0..k-1. The code is right, the comment would mislead V2's author. |
| F3 | low | report section 1 | The long-reply A/B is **not held out by prompt**. Its 12 prompts are also in es1 (`main1.sh`, last field 7000), the trace used to pick 0.9 / 0.7; only the seeds differ. The report should say so. |
| F4 | low | `src/server/engine_backend.cpp:689`, `spec.cpp:289` | "Nothing changes when off" is not literally true, see claim 3. |
| F5 | note | `src/server/scheduler.cpp:759-761` | Under `--concurrent` the timing has no `dec_draft_steps`. `dec_drafted` and `dec_accepted` were already missing there, so the gate cannot be watched in that mode. |
| F6 | note | `spec.cpp:182` | With the variable set, no caller can turn the gate off through `SpecConfig`, and one process has one value. Two engines or an A/B inside one process cannot differ unless both set `SpecConfig::gate`. |
| F7 | note | `spec.cpp:211` | `kmax` 0 would end the request as context-limited, where the controller drafts 1. The server always passes 1 to 3; only a hand-written `maavo-run` option could reach it. |

## Claim 1, exactness: holds

**The reused random number.** Uniforms are indexed by (role, position). Let the next round start at position n.
- Whether a round ends at n, and all it committed, is decided by uniforms of positions below n: m = 0 needs only position i, m = 1 only i and i + 1, and so on.
- The gate reads q1 (committed text) and q2 (text and x1, so position i). It never reads x2.
- So when draft 2 is dropped and draft 1 is rejected, nothing has used the *value* of the uniform at (draft, i + 1). It is still uniform and independent when the next round takes it.
- If draft 1 is accepted, the next round starts at i + 2 and that number is never used again.
- The old controller already reuses numbers the same way when draft 1 of 2 or 3 is rejected.

**Penalties** change q1, q2 and the target only through tokens already fixed at that point, so the argument is the same. The patch reads the weight before it appends the next history token, and it returns before that append when it stops.
**Shared passes** use role 0, once per position. When a request is interrupted depends on arrivals and time, not on drafts.

| Check | Result |
|---|---|
| Author's CPU enumeration, rebuilt by me | 5.55e-17; peeking rule off by at least 0.0017 (`r1/cpu_gate.log`) |
| **New:** exact enumeration over several rounds, engine's own indexing with reuse, history-dependent p and q (`r1/rng_reuse.py`) | 200 models, 4 tokens: gated law equals plain in all 200. Peeking rule differs in 93, by up to 0.25 |
| **New, GPU:** each gated round against the ungated round of the same length and seed (`specsmp_gate_replays_ungated`, `r1/g2_replay.out`) | 881 rounds, 0 differ. 36 runs, 0 end states differ (KV, recurrent state, MTP cache) |
| Author's GPU distribution test, 1,500 runs | Log read, not rerun: gated worst z +1.23, peeking +7.42 |

The author's three failed controls were a matter of power: the bound was not lowered, and the log of every attempt is there.

## Objections

- **State after an early stop or a dropped draft.** Verify indexes states, draft tokens and rows from 0 (`sampler.hip`, `A.qst[j]`), so 2 computed and 1 verified is right. The MTP length advances only over catch-up tokens; later rows are rewritten. Routes are counted per launch, so the expert cache gets those of the steps that ran. Statistics count verified drafts. In the GPU replay 91 rounds dropped a draft, and in 30 of them draft 1 was rejected as well.
- **Concurrent sessions.** Which path a sampled request takes:

| Server option | Path | Gate |
|---|---|---|
| `--concurrent` alone | plain in shared passes, speculative when it decodes alone | active only when alone |
| plus `--spec-static-cost` | never shares, solo rounds | active in every round |
| plus `--spec-sampled-k` | fixed draft length | off |

  New test `gated_sessions_concurrent`, two agents with three turns each (`r1/g1_sessions.out`, round trace in `.err`):

| Case | Result |
|---|---|
| Greedy agent and gated agent, interrupted every round (87 solo calls) | 6 of 6 turns equal the agent alone |
| Two gated agents | 6 of 6 equal |
| Default options, top_k 1 (one possible token), 135 shared passes and 6 solo calls | 6 of 6 equal, and equal to greedy |
| Default options, T 0.8 | completes; gated solo rounds seen (14 / 6 / 5 with 1 computed / 2 computed and 1 kept / 3 kept). **Tokens and distribution not checked** in this case |

  The first run of this test failed on my own wrong expectation of the number of interruptions with two gated agents (4, I asked for more than 4). All tokens were equal. I corrected that check and reran (`r1/g1_sessions_run1.*`).
- **Context limit.** Limits of 0 to 9 positions after the prompt: the gated request ends with the same length, position and reason as plain sampling, MTP cache in step. Maximum draft lengths 1, 2 and 3 are covered by the replay.
- **Stop tokens inside drafts.** The commit loop is unchanged; read only.
- **JSON or grammar constraints** do not exist: `response_format` with a schema and `logit_bias` are refused (`api.cpp:190-197`).
- **Held-out data.** By the file times and `main*.sh`, es3 was recorded at 17:47, after the gate binary with its thresholds was built (17:36). I found no sign of tuning on es3 or on the replay A/B seeds. That the thresholds were fixed on es1 rests on the author's notes and those times.

## Claim 2, speed: the design does not favour the gate

I did not recompute the figures. `r1/content.py` reads the raw round lines and also gives -5.90, -8.34, -3.80 and -3.38 %.

- **Length:** in the replay, arm b produced fewer tokens in headless (0.82 to 0.90 times) and more in monitors (1.02 to 1.87 times), and won in both. Leaving out the first 4 or 25 rounds keeps the gain (`v1/out/ab1.txt`). In the long replies both arms produced the same amount of text (ratio 1.00).
- **Content:** no sign that arm b got easier text. Its first-draft acceptance was lower on average in all four sets (-0.006 to -0.019). This is weak evidence, because the gate also changes which positions become a first draft. Better evidence is the simulation, which runs both policies on the same text: -7.50 / -7.07 % on es3.
- **Setup:** same binary, order a b b a a b b a, one lock hold per mode, server options as in `scripts/serve.sh`. The engine sources are older than the binary.
- **Independence:** the long-reply runs in the two modes are the same text, so they are one sample of tokens per round. The report says this.
- **Expect less than the headline on free text:** real -3.80 / -3.38 % against -5.05 / -4.70 % simulated on those prompts, and about 0 for the Swedish prompt.

## Claim 3, off by default: yes, with these visible differences when off

- `dec_draft_steps` is added to each request's timing (log line, metrics, dashboard data). It equals `dec_drafted`.
- The opt-in round trace has a new field `steps=`. The repository's parser reads fields by name and is not affected.
- 32 bytes of pinned memory per sampler.

I found no change to drafting, verification or sampling when off. The author's quick GPU tier with the gate off: 31 ran, 0 failed (log read, not rerun).

## Not checked

- Distribution at T > 0 with shared passes and the gate mixed: argued above, not measured.
- Images and the abliterated model with the gate on. My GPU tests used UD-IQ2_XXS with 8,192 draft rows.
- Speed under `--concurrent`, and any speed on the merged build. V6 makes longer windows cheaper, so the thresholds need another look there.
- F1 was read, not run. Full ctest not run.

## Deliverables

`r1/r1_tests.patch` (tests and one ctest entry only, applies on top of `final.patch`):
- `gated_sessions_concurrent`, about 35 s. It needs its own process with `MAAVO_SPEC_GATE=1`; the entry `gpu_gated_sessions` sets it. Without the variable it prints "not run".
- `specsmp_gate_replays_ungated`, about 41 s, no variable needed.
