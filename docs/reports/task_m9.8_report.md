# M9.8 — long-window penalty counts

Accepted against M9.7 (2cd1590). The sampler previously sorted every valid token in each penalty window before grouping equal IDs. For windows of at least 4096 positions where the vocabulary is at most 16 times the window length, count directly and track occupied IDs in a bitmap. Enumerating low bits first in ascending words produces the same sorted unique entries. Invalid IDs still consume a history position. Short windows and sparse ranges retain the sort path. The thresholds bound scratch relative to input and are tuning choices, not measured crossover points.

At vocabulary size 248320 the extra arrays occupy 1024320 bytes per call in place of the sorted token buffer. The operation has no cross-request state. GPU kernels, floating point operations, sampling parameters and RNG indexing are unchanged.

## Paired server measurement

Local evidence in `bench/results/m9.8/`. The baseline server was copied before rebuilding. All code object SHA256 values match across arms. Only the executable changed. `monitor.py` ran `replay.sh` under one GPU lock, logged uptime and MemAvailable and sampled competing jobs via `ab.py` every 0.5 seconds. Start load 1.45, peak logged 3.81, competing set empty. Four alternating pairs AB BA AB BA with two salted single-turn sessions per fresh server, no explicit page cache drop. IQ4_XS, fixed sampled k=3, draft vocabulary 32768, seed 9300, temperature 1, presence penalty 0.1, penalty_last_n −1. Each prompt had 41288 tokens, completions had 84 and 113 tokens in 28 and 36 rounds. All 16 records agreed across builds on input and generated token hashes, usage, sampling settings, finish and rounds for their session.

Each process supplies one observation, total decode time divided by 195 post-first tokens. B − A in ms/token from `result.json`:

| Pair | Order | Difference |
|---:|:---:|---:|
| 1 | AB | -1.0933333333333337 |
| 2 | BA | -1.3456410256410276 |
| 3 | AB | -0.30974358974359006 |
| 4 | BA | -1.1153846153846168 |

Mean -0.966025641025642 ms/token, paired 95% t interval [-1.685402422594659, -0.24664885945662485]. Recompute with `python3 -B scripts/bench/compare_replay.py bench/results/m9.8/replay --sessions 2 --pairs 4`. This measures server decode with full-history penalties. Default sampling has no such penalty. No default throughput gain claimed.

## CPU checks

`count.cpp` compared both implementations including entry order at vocabulary 248320 using the tokenized parity corpus (cycled as needed), uniform random IDs and a repeated ID at 16384, 41288 and 131072 positions. Each of the nine cases had 12 alternating pairs and a negative upper bound on the paired 95% t interval for B − A. See `count.log` and `measure.sh`. The new unit test uses a reverse-scan map oracle, covers both dispatch boundaries, bitmap edges, counts above 65535, invalid tokens, output reuse and tiny inputs with INT_MAX vocabulary.

The rebuilt release passed all eight filtered sampling unit tests and seven CTest entries (unit, tokenizer, chat template, schema, server API, CPU sampling, GPU sampling). See `unit.log` and `ctest.log`. The 20-entry suite ran on M9.7 before this change. The full-history replay exercised the dense path in the rebuilt server.
