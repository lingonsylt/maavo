# M9.12 — one readback per decode window

Base `78a8319`. Trunk windows (including multi-session passes) and the MTP draft block now lay out control, token IDs and routing records consecutively. A single pinned transfer reads through the last required field. The cache path also transfers the gap between the last token and the route log to keep each device region aligned. Without cache feedback, only control and the requested tokens are copied. The MTP head uses its existing window token storage instead of a separate device allocation. Kernel code, timeout checks and synchronization stay unchanged.

The sampled chain still saves each launch's routes before the next launch overwrites the device log. The final control and token copy ends before those saved routes. A new tiny-cache test compares the three sampled launches at zero temperature with one greedy chain, checking token equality, record and selection counts, and the number of distinct experts. It does not compare the exact sequence of route IDs.

## Paired timings

Local evidence in `bench/results/m9.12/`. Two batches on the RX 7800 XT, one GPU lock per batch, no competing job observed. Start load and available memory were 0.58 and 28932928 kB for greedy, 1.01 and 28940176 kB for sampled. Peak observed loads were 0.99 and 1.67. Both used UD-IQ4_XS, Q4_K MTP, 32768 draft rows, int8 KV, 131344 context capacity, seeded expert cache and fixed k=3. Sampled used temperature 1, top-k 20, top-p 0.95 and seed 9300.

A benchmark-only switch alternated separate copies (A) and combined readback (B) within the same engine, holding the new scratch layout constant. This isolates transfer count. It does not measure the effect of relocating scratch buffers relative to M9.11. The greedy probe used an aligned route member. For the release and sampled probe, explicit padding puts routes at the same offset without imposing an over-alignment requirement on pinned host storage.

Each mode used chat_1, code_1 and math_1. Each prompt had one warm-up pair and 24 timed AB/BA pairs. Each response had 96 tokens. All 144 timed greedy outputs matched plain greedy and all 144 sampled outputs matched the fixed-seed separate-copy speculative reference. Round counts matched in every pair (greedy 36, 35, 29 and sampled 34, 29, 28). Timings exclude prefill.

For each pair index, average B − A across all three prompts. The primary metric was mean decode seconds across those 24 differences. All observations retained. Negative values favor combined readback.

| Mode | Mean seconds | Paired 95% t interval | Faster pairs by prompt |
|---|---:|---|---|
| Greedy | -0.00021821203496720664 | [-0.0010990043285562456, 0.0006625802586218324] | 23, 21, 20 |
| Sampled | -0.002581292432215483 | [-0.007214141069578603, 0.002051556205147637] | 23, 22, 23 |

The mean improved with a 95% t interval below zero for greedy chat and code, and sampled chat and math. Greedy math and sampled code had large timing excursions. Neither overall mean was resolved. See `summary` and `sampled-summary` for all intervals.

As a secondary check after seeing the timing excursions, take the median across the same 24 differences. The exact sign interval uses ordered differences 7 and 18 (one-based), giving 0.9773441553115845 coverage under independent continuous draws with a common median.

| Mode | Median seconds | Sign interval | Faster three-prompt averages |
|---|---:|---|---:|
| Greedy | -0.00047937868038812803 | [-0.0005663336912791195, -0.0003654603163401419] | 22/24 |
| Sampled | -0.00036963568131131996 | [-0.00041093373298650704, -0.0002959359486897813] | 23/24 |

Keep for the consistent reduction in typical latency and fewer transfers. No conclusion about mean server throughput or long-context performance.

## Reproduction

In an isolated checkout of this revision apply `git apply docs/reports/task_m9.12_replay.patch` and build the optional `maavo-mtp-readback` target with the release GPU configuration. Use the same model paths and cache profile as M9.11. Run from the repository root with model servers stopped, under `scripts/gpu_run.sh`, at idle priority. Pass the IQ4_XS and Q4_K MTP files as the two arguments. Leave `MAAVO_BENCH_SAMPLE` unset for greedy or set it to 1 for sampled. The patch changes only the experimental checkout.

The local launcher `measure.py` records observations and arm hashes alongside each run log. Lines beginning with `pair` contain prompt, pair index (−1 for warm-up), arm, token count, rounds, decode seconds, draft milliseconds and verify milliseconds. See `analyze.py` and `sign.py` in the same results directory.

## Release tests

All 20 CTest entries passed in three lock holds (`ctest1.log`, `ctest2.log`, `ctest3.log`). Full and reduced heads reported zero mismatching runs across 962 and 4976 speculative rounds respectively. The tiny-cache test passed including the chained sampler feedback check. The replay patch applied cleanly in a scratch directory and both patched sources passed C++20 syntax checks.
