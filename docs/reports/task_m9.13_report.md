# M9.13 — wave scans in the GPU sampler

Base 88144f8. The 256-thread radix suffix scan and the token walk's prefix scan previously ran eight shared-memory steps with two workgroup barriers each. Each wave now scans its 32 values with shuffles, publishes one total, and adds the wave totals on the appropriate side. The same helper handles block sums. This preserves vocabulary order and exact integer masses. The suffix above the current bin is its inclusive sum minus the bin itself. No change to floating point weights, RNG, grid barriers or acceptance arithmetic.

## Measurement

Local evidence in `bench/results/m9.13/scan/`. RX 7800 XT, one lock hold, start load 0.08 and MemAvailable 28725168 kB. No competing jobs observed. The paired sampler driver ran eight alternating AB/BA process pairs, each reporting medians of 200 calls per case. Each arm's hashes, logs and load samples accompany `summary.json`. Results for temperature 0.7, top-k 20, top-p 0.95 in µs per call:

| Operation | Mean B − A | Paired 95% t interval |
|---|---:|---|
| Plain draw | -3.8625000000000114 | [-4.894287517653151, -2.830712482346872] |
| Draft step | -4.187500000000002 | [-5.294473667408049, -3.0805263325919547] |
| Two-draft verification | -4.737500000000001 | [-6.102643810901239, -3.3723561890987623] |

Eleven of fifteen cases improved with an upper bound below zero. Four were unresolved. The draft step includes a stream synchronization. The benchmark measures isolated calls, with CPU work between iterations, and does not establish server throughput.

`scan.check` recorded 960 single draws, 150 batched draws and 150 verification rounds with no CPU mismatches. The added boundary test exercises tied bins, both sides of wave boundaries, exact top-p mass cutoffs and combined filters.

The focused GPU test passed (`boundary.log`). Full integration testing follows the batch.
