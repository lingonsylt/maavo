# M9.10 — one penalty upload per sampler launch

Base `c8734d4`. Linux release build on the RX 7800 XT, kernel 7.3.7-2-cachyos, HIP SDK 7.13, power cap 212000000 µW. The GPU clock was dynamic, with a sysfs sample of 1669 MHz during the batch.

The verifier used to enqueue a pinned host-to-device copy for every nonempty row. With two drafts and a populated history that meant three copies. The verifier and batched sampler now write the same entries consecutively and upload them once. An empty batch sends nothing. Each row still has its original entry limit and its own count. Draft steps retain separate pinned staging ranges because they can be queued asynchronously. No kernel changes or extra allocations.

## Measurement

Local evidence in `bench/results/m9.10/paired/`. Run with both model servers stopped, from the project root, using separate release build directories.

```sh
nice -n 19 ionice -c 3 scripts/gpu_run.sh scripts/bench/ab_sampler.py --log-dir bench/results/m9.10/repeat BUILD_A BUILD_B
```

Eight alternating AB/BA pairs under one lock, start load 0.14, MemAvailable 28777624 kB, no competing job detected. Each arm records executable and code object hashes. Each observation is the median of 200 calls in the synthetic sampler harness. The table gives paired mean differences in microseconds for two-draft verification with a 64-token history.

| Profile | B − A | 95% t interval |
|---|---:|---|
| T=0.7, top-k 20, top-p 0.95, min-p 0.05, repeat 1.1 and presence 0.5 | -7.874999999999998 | [-10.171325923680662, -5.578674076319335] |
| Greedy, repeat 1.1 | -6.637500000000001 | [-8.177954678175698, -5.097045321824304] |

The other three verification profiles had penalties off. Their intervals and all single-draw and draft-step intervals included zero. Server throughput and concurrent batch speed were not measured.

## Correctness

The focused GPU tests matched the CPU reference on 150 verification rounds and 150 draws in 60 batches. A deterministic four-row regression puts a disabled penalty and an empty history between two different nonempty lists. All four outputs must match the expected winners. Existing verification cases cover sliding windows and full history with three accepted drafts.

Full release CTest passed 20/20 under separate GPU locks for entries 1–14 and 15–20 (`ctest1,14.log` and `ctest15,20.log`). The GPU sampling group also matched the CPU reference on 960 single draws.
