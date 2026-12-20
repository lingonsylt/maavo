# M9.11 — greedy MTP readback

Base `4362b2f`. The host consumes token IDs only. The draft kernel still writes its device-side row indices. Greedy drafting now reads only the requested token IDs and skips both result transfers on catch-up. The control, cache, profiling and synchronization paths stay intact. The pinned token allocation drops from eight ints to four. Sampled drafting already read only token IDs and still fits. The two builds' `decode_mtp.co` hashes match.

## Evidence

Local logs under `bench/results/m9.11/`. Linux, RX 7800 XT, HIP SDK 7.13, dynamic clock with 2124 MHz maximum and 212000000 µW power cap. Both experiments used UD-IQ4_XS, Q4_K MTP, 32768 draft rows, 131344 context capacity, int8 KV and the seeded expert cache. Each experiment held one GPU lock. The launcher sampled uptime, available memory and competing jobs, and recorded executable and code object hashes.

* Separate release libraries (`paired/`, `paired.log`). Eight AB/BA pairs, start load 0.14, MemAvailable 28630200 kB. Load reached 3.88 during repeated model opens with no competing job observed. For each count 0 through 4, replay one position 550 times, discard 49 calls and take the median. All token IDs matched across processes. The synthetic input produced repetitive tokens. All five paired 95% t intervals included zero. Retained all pairs.
* Same-process replay (`replay/run.log`, `summary`). Start load 2.26, maximum observed 2.70, MemAvailable 28997216 kB at start. No competing job observed. A benchmark-only switch selected the old or new transfers with the larger host allocation held constant. One warm-up pair and 12 alternating timed pairs per prompt on chat_1, code_1 and math_1. Fixed three drafts. All 72 timed outputs matched the 96-token plain greedy reference for their prompt. Round counts were 36, 35 and 29 respectively in both arms. After each response, repeat one position for 111 calls per draft count and take the median after 10 warm-ups. Every draft ID matched, including the fourth token.

For each pair index, average the three prompt differences before calculating the paired mean and 95% Student t interval across the 12 indices. Negative values favor the change.

| Measurement | Mean B − A | 95% interval |
|---|---:|---|
| Catch-up only, µs/call | -7.094500000000003 | [-7.845512900047918, -6.343487099952087] |
| Three drafts, µs/call | -3.693527777777768 | [-4.796114342894432, -2.5909412126611038] |
| Draft stage, ms/response | -0.0833271774980757 | [-0.11070719026895007, -0.05594716472720133] |
| Total decode, s/response | -0.0001276584565639406 | [-0.0003887621010058868, 0.0001334451878780056] |

The draft stage improved on each prompt. The total decode interval includes zero. No throughput gain established. These measurements cover short greedy responses at fixed draft length.

## Reproduction

Use an isolated release checkout with the GPU build enabled, the model servers stopped, and the same cache profile and vocabulary files. The optional target runs the separate-process probe. To reproduce the in-process experiment instead, apply `git apply docs/reports/task_m9.11_replay.patch` in the isolated checkout before building. The patch restores the eight-int allocation and adds the timing switch only for the experiment.

```sh
nice -n 19 ionice -c 3 cmake --build build_release -j4 --target maavo-mtp-readback
nice -n 19 ionice -c 3 scripts/gpu_run.sh bash -ec '
    uptime
    grep MemAvailable /proc/meminfo
    python3 scripts/bench/arm_hashes.py build_release/maavo-mtp-readback
    exec build_release/maavo-mtp-readback "$1" "$2"
' replay "$IQ4" "$MTP"
```

The patched probe prints prompt, pair index (−1 is warm-up), arm (0 old, 1 new), output length, round count, decode seconds, draft milliseconds and the five median call times in µs. The local analysis command is `python3 -B bench/results/m9.11/analyze.py bench/results/m9.11/replay/run.log`.

## Release tests

All 20 distinct CTest entries passed. The first process exited with status 143 during prefill after entries 1–12 passed. The source of the signal is unknown. Entries 13–18 and 19–20 passed in fresh lock holds on the same build. See `ctest1,14.log`, `ctest13,18.log` and `ctest19,20.log`. Both full and reduced vocabulary tests now replay counts 0–4 and check output boundaries and cache position. The existing greedy parity tests reported 4974 reduced-head and 964 full-head speculative rounds with zero mismatching runs.
