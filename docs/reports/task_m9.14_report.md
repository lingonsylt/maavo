# M9.14 — read sampled draft tokens into pinned memory

With penalties, the next draft's distribution needs the previous sampled token. Previously the host waited for the stream and then performed a separate synchronous device-to-host copy to a stack variable. Now the stream copies that token to the corresponding slot in the pinned M9.12 reply before the wait. The host appends the token after synchronization. Earlier route records use a separate area, and the final reply replaces the intermediate tokens only after the history has consumed them. The penalty-free path stays unchanged.

## Paired replay

Local evidence under `bench/results/m9.14/`. Within one loaded RX 7800 XT engine, compare the old and new copies on the M9.13 sampler. UD-IQ4_XS, Q4_K MTP, 32768 draft rows, int8 KV, seeded expert cache, fixed k=3, T=1, top-k 20, top-p 0.95, presence penalty 0.1 over the last 64 positions, seed 9300. Start load 0.78, peak observed 1.41, initial MemAvailable 28938964 kB. No competing jobs observed. One GPU lock covered all arms. See `replay/observations` and the per-arm hashes.

One warm-up pair and 24 alternating pairs per prompt. All 144 measured responses matched the reference from the old copy path. Each response had 96 tokens. Chat, code and math used 39, 29 and 30 speculative rounds respectively in each arm. For each pair index, average the three prompt differences before computing the paired mean and 95% t interval. No outliers excluded.

| Measurement | Mean B − A | 95% t interval |
|---|---:|---|
| Draft ms/response | -0.561258163717058 | [-0.9505215749179905, -0.17199475251612545] |
| Decode s/response | -0.0033449360049433163 | [-0.009309157251131834, 0.0026192852412452016] |

Retain for the reduction in draft time with penalties. Mean total decode time was unresolved, with a large verification excursion on math. See `summary` and `replay/run.log`.

To reproduce in an isolated checkout of this commit, apply `git apply docs/reports/task_m9.14_replay.patch` and build the optional `maavo-mtp-readback` target. Use the same model paths and cache profile as M9.12 and run under the GPU lock at idle priority with the servers stopped. The benchmark-only switch selects the old copy for arm 0 and the pinned copy for arm 1. Each pair line gives the prompt, pair index (−1 for warm-up), arm, output length, round count, decode seconds, draft milliseconds and verify milliseconds.
