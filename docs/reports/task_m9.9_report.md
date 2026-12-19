# M9.9 — single sampler readback

Base 4910085. Each synchronous draw, batch or verification copied its output to pinned memory and then copied the grid timeout flag to a stack variable. Both copies used the same stream. The new implementation stores results beside the flag in unused scratch padding and reads both into one pinned reply. The stream still synchronizes before any host access. The caller checks the flag before returning results and clears scratch on failure. Asynchronous draft output still goes to the existing device chain buffers.

The flag stays at byte offset 512. The 24-byte reply includes five integer slots, so the fourth batched draw stays separate from the flag. The scratch size and subsequent fields are unchanged. Both builds produced the same sampler.co SHA256, `3b1d165b7697c8baf96586463465e9d00d79ff971b459e506bcf0186df4b4312`.

## Correctness

Local artifacts under `bench/results/m9.9/`. In `check.log`, 960 single draws, 150 draws in 60 batches and 150 verification rounds matched the CPU reference. Verification now checks the residual-empty flag and bounds the acceptance count before using it as a histogram index.

The separate `inject.sh` test build set the device abort field once just before readback, required the expected exception, restored the input logits and continued on the same sampler. All 960 subsequent draws matched the CPU reference (`fault.log`). This exercises flag propagation and recovery. It does not simulate a real GPU hang.

## Timing

`paired.py` ran eight alternating AB/BA pairs of `maavo_gpu_tests smpgpu_timing` under one GPU lock. Per-arm hashes, raw logs and `paired.log` are in the results directory. Start load 2.10, MemAvailable 28709892 kB, no competing job detected. Each arm reports the median of 200 calls per case. The CPU reference work between iterations affects GPU idle time. These measurements apply to synchronous sampler calls in this harness. Server tokens per second were not measured.

For temperature 0.7, top-k 20 and top-p 0.95, times in microseconds:

| Operation | Median A | Median B | Paired mean B − A | 95% t interval |
|---|---:|---:|---:|---|
| Single draw | 527.85 | 509.9 | -17.212500000000006 | [-18.61481701581163, -15.81018298418838] |
| Verify two drafts | 127.85 | 109.55 | -17.475 | [-19.069496911114467, -15.880503088885535] |

Both operations improved across all five tested sampling configurations, with every paired upper confidence bound below zero. No draft-step gain claimed.

All 20 CTest entries passed, split 1–15 and 16–20 under separate GPU locks (`ctest1.log`, `ctest2.log`). For future A/B runs use `scripts/gpu_run.sh scripts/bench/ab_sampler.py --log-dir bench/results/<new-dir> BUILD_A BUILD_B` with the servers stopped. The new driver reproduced the comparison from all 16 saved logs. Its lock check and eight CPU tests passed.
