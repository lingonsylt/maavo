# M9.7 — sampled speculative history copies

Base fe6b547. The sampled draft and verification paths each staged the full committed history every round, including with the model's default sampling settings (penalties disabled, M9.2). This change removes those two history copies when no penalty is active. The first draft reads the caller's history directly. Later drafts stage only the suffix used by the configured penalty window. Verification stages the same suffix and appends exactly one more draft before each successive row.

For a positive window N, no exposed row can need a committed token earlier than the last N. The original `build_entries` still computes its window on each extended prefix, so earlier drafts displace older committed tokens. A window of −1 retains all committed tokens. Zero disables penalties. No change to GPU kernels, synchronization, draft mapping, seeds, RNG indices or acceptance arithmetic. Draft steps that need previous sampled tokens still wait for them as before. Full-history penalties still require processing the complete history.

## Validation

The CPU test compares staged suffix counts with full-history counts at each draft prefix, including a 131072-token history. GPU verification adds deterministic cases whose winning tokens change as the penalty window slides. All 150 randomized verify rounds matched the CPU reference. See `bench/results/m9.7/check.log`.

## Isolated staging cost

Local evidence under `bench/results/m9.7/`. Compile `stage.cpp` with `c++ -O3 -DNDEBUG -std=c++20 -Isrc` and run `measure.py` on the executable under the GPU lock. The harness reproduces the previous vector operations and uses the new helper for B. It keeps verifier capacity across rounds, creates fresh draft storage, and passes each row pointer and length through an opaque compiler barrier. This excludes counting, sampling, GPU work and overlap. Twelve alternating AB/BA pairs per case, three drafts, start load 1.68, no competing build or maavo job detected. Paired mean differences in nanoseconds per round from `stage.log`:

| Tokens | Penalties | B − A | 95% t interval |
|---:|---|---:|---|
| 41288 | off | -3861.385806451613 | [-3939.6363351256473, -3783.1352777775787] |
| 131072 | off | -15285.23924180328 | [-15383.313083137044, -15187.165400469516] |
| 131072 | last 64 | -22783.412397540986 | [-22811.004277812805, -22755.820517269167] |
| 131072 | all | -7634.318989071037 | [-7660.416382112701, -7608.221596029373] |

## Server replay

`replay.sh` used IQ4_XS, fixed sampled k=3, temperature 1, seed 9300, three single-turn sessions per server, ABBA. All 12 records matched across builds on prompt and generated hashes, finish, rounds and token counts. Each process generated 283 post-first tokens. The two paired decode observations gave a 95% t interval of [-2.8579063604240273, 3.3155035335689034] ms/token. Start load 0.94, peak logged 4.08, competing jobs unrecorded. Use this replay for parity only. No end-to-end speedup established. Keep for the isolated staging win and bounded temporary storage.

Recheck with `python3 -B scripts/bench/compare_replay.py bench/results/m9.7/replay --sessions 3`.

All 20 CTest entries passed on this build, split 1–15 and 16–20 under separate GPU locks. See `ctest1.log` and `ctest2.log` in the same results directory.
