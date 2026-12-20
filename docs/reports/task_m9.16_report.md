# M9.16 — reduce sampler maxima across waves

After each wave writes its local maximum and token ID, the first wave now combines the eight winners in three shuffle steps. All 32 lanes participate, with the same eight values replicated across four subgroups. The comparison still chooses the lowest token ID on ties. The single-workgroup regression includes equal maxima on either side of all seven internal wave boundaries.

## Isolated trials

Both trials used M9.15 as A on the RX 7800 XT. Each held the GPU lock across eight alternating process pairs using `scripts/bench/ab_sampler.py`, comparing process medians of 200 calls. Both passed the five focused GPU checks. See `bench/results/m9.16/` for the logs, load observations and hashes. No competing jobs observed.

* `init/`, start load 0.66 and MemAvailable 28752844 kB. Clear only histograms in use and omit the first grid barrier when there are no penalties. All 15 paired 95% t intervals included zero. Discarded.
* `maxwave/`, start load 0.87 and MemAvailable 28786880 kB. Parallelize the final comparison of the eight slice maxima. At T=0.7 with top-p 0.95, two-draft verification improved by 1.3874999999999993 µs on average, 95% t interval [0.09488593540930301, 2.6801140645906956] µs saved. With top-k 20 also enabled, verification improved by 1.1124999999999972 µs, interval [0.031084977756078658, 2.1939150222439157]. The other 13 cases were unresolved. These are small effects with individual intervals, without a multiple-comparison correction.

## Combined comparison against M9.12

Only the sampler code object changed among the 25 GPU objects. The baseline SHA256 was `3b1d165b7697c8baf96586463465e9d00d79ff971b459e506bcf0186df4b4312` and the final one was `f1557b1796522ef05fa30087509e632abf7a7f31f9111cac2e5a07bc8bd6ac18`. The two comparisons below each held one GPU lock, logged uptime and memory, saved hashes and detected no competing job.

The eight-pair microbenchmark (`bench/results/m9.16/overall/`, start load 1.08, MemAvailable 29039984 kB) resolved improvements in 12 of 15 cases. Three were unresolved, including the greedy draft with a repeat penalty that had regressed in M9.15 in isolation. For that case B − A was -0.28750000000000053 µs, 95% t interval [-1.171766849457284, 0.5967668494572828]. At T=0.7, top-k 20 and top-p 0.95 the synchronous draft step saved 6.45 µs and two-draft verification saved 8.050000000000002 µs on average.

The model-backed replay (`bench/results/m9.15/combined/`, start load 0.87, peak 1.13, MemAvailable 28917960 kB) selected either sampler kernel in one loaded IQ4_XS engine. The replay used Q4_K MTP, 32768 draft rows, int8 KV, 131344 context capacity, a seeded expert cache, fixed k=3, T=1, top-k 20, top-p 0.95, seed 9300 and no penalties. Thus it measured M9.13, M9.15 and M9.16 together. M9.14's penalty path was inactive.

One warm-up pair and 24 alternating AB/BA pairs per prompt. All 144 timed responses matched the fixed-seed baseline exactly. Each generated 96 tokens, with 34 rounds for chat, 29 for code and 28 for math. The final sampler was faster in 70 of 72 pairs. Mean engine decode time fell from 0.5957999324997266 to 0.5951180138405826 seconds per response. Prefill and HTTP serving are outside this timing.

| Decode seconds per response | Mean B − A | 95% t interval |
|---|---:|---|
| Chat | -0.0008723232795794881 | [-0.0009731008737920495, -0.0007715456853669266] |
| Code | -0.0005302157650391298 | [-0.00065502381095514, -0.00040540771912311966] |
| Math | -0.0006432169328133378 | [-0.0008609375852483691, -0.0004254962803783065] |
| Three-prompt average | -0.0006819186591439853 | [-0.0007787513249973078, -0.0005850859932906628] |

The pooled estimate averages the three prompt differences at each of 24 indices, retaining every observation. An additional check groups each three consecutive indices and takes the median for each arm and prompt, giving eight paired indices. The mean paired difference there was -0.0006406510372956679 seconds, 95% t interval [-0.0007683687457141599, -0.0005129333288771758]. See `combined-mean` and `combined-med` in the M9.15 results directory.

## Reproduction

In an isolated checkout of this revision apply `git apply docs/reports/task_m9_sampler_replay.patch` and build the optional `maavo-mtp-readback` release target with GPU support. Use the same cache profile and models as M9.12. With the model servers stopped, set `MAAVO_BENCH_SAMPLE=1` and `MAAVO_CODE_sampler_base` to the absolute path of the M9.12 sampler code object. Run the target under `scripts/gpu_run.sh` at idle priority from the repository root with the IQ4_XS and Q4_K MTP paths as arguments. The experimental switch loads both sampler modules. In the output, pair −1 is warm-up, arm 0 uses the old kernel and arm 1 the embedded one. The final three fields are decode seconds, draft milliseconds and verification milliseconds.

The engine's logit-producing kernels were unchanged. The earlier KL and needle measurements were not repeated. The sampler-specific checks cover random and adversarial CPU parity, seeded replay, speculative distributions and greedy tie breaks.

## Final build validation

The CPU and GPU agreed on all 960 single draws, 150 batched draws and 150 verification rounds. The wave-boundary and seven-workgroup tests passed. The speculative distribution test used `MAAVO_SPECSMP_N=1000` and `MAAVO_SPECSMP_VOCAB=32768`. The worst reported z scores were +2.15 and +1.80 against a threshold of 3.5. The negative control exceeded the threshold at +17.58.

Both replay patches applied independently to clean copies of the affected files and passed C++20 syntax checks with the release build's HIP headers.

All 20 CTest entries passed in three consecutive runs covering entries 1–12, 13–18 and 19–20. See `bench/results/m9.16/ctest{1,2,3}.log`. Optional DMA staging variants and prefill performance probes were disabled.
