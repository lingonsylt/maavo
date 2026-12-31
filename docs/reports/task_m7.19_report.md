# M7.19 — batch expert down projections in four-token verification

Base `d4f370c`, Linux, RX 7800 XT, amdgpu on 7.3.7-2-cachyos, HIP headers 7.13.99004, automatic clocks and 212000000 µW power cap. Local evidence under `bench/results/m7.19/`.

## Change

The down projection used to finish one tile of eight rows at a time. Each wave computed every eighth expert in the union. All eight waves waited before the combine step, even when only one wave had another expert to process.

For the four-token speculative kernels, assign successive (tile, expert) pairs to waves in rotation. A wave finishing its last expert in a tile can begin the next tile without waiting. The step is capped at the union size and excess waves are idle for a union smaller than eight. Up to five tiles fit in the existing activation buffer (5 × 32 experts × 4 tokens × 8 rows × 4 bytes = 20480 bytes). Each tile has a separate slice. The first workgroup barrier makes all partials visible. One wave per tile then sums the original eight router terms in order. The second barrier protects scratch reuse. The default 60 workgroups process 256 tiles in one batch per workgroup. Smaller grids repeat the loop as needed.

## Selection

Each exploratory variant ran one warm-up pair and two alternating timed pairs per prompt on chat, code and math, IQ4_XS, Q4_K MTP, 96 output tokens. These small screens guided selection. Timing differences below are mean B − A in seconds per response. All experiments held the GPU lock at idle priority with the servers stopped.

| Run | Change | Drafts | Start load | Mean difference |
|---|---|---:|---:|---:|
| cache3 | Cache router weights in LDS | 3 | 0.60 | +0.004285688181718206 |
| four3 | Four tiles | 3 | 1.61 | -0.005666046619415258 |
| five3 | Five tiles | 3 | 1.49 | -0.007494881470998138 |
| five2 | Five tiles | 2 | 1.80 | +0.00902637054522833 |
| five1 | Five tiles | 1 | 1.21 | -0.02397303368647894 |

With one draft the interval crossed zero and five of six pairs favored the original. The baseline had one chat response taking 0.86025394606590277 seconds. No observation was dropped. With two drafts the trial regressed. Neither smaller window uses batching in the final build. An earlier four-tile prototype assumed at least eight distinct experts. The guarded version above also handles smaller unions.

## Isolation

The release build changed only `decode_window_spec.co` of the 25 GPU objects. The baseline SHA256 is `8aaabd0d087f4954ca6cf065ee7eec1402b453062a836545e9009f6bd3d84da5`, the new one is `5e7d00c8dec2a622149e3fc82d2b42131720832a3eee7c7d961e116d3715092b`. Normalized disassembly matched the baseline for n2, ns2, n3 and ns3. Both n4 and ns4 matched the five-tile trial. See `old.sha`, `new.sha` and `isa.log`. Plain decode, draft kernels, prefill and multi-session kernels were unchanged.

## Verification timing at depth

The production `maavo-long` ran six alternating AB/BA process pairs at depth 4096 on IQ4_XS with 188 expert slots per layer. Each process replayed the same continuation in two runs of 32 warm-up tokens and 192 measured tokens (48 timed four-token passes per run). The tool reports the upper middle run mean for each process. See `depth.json` and `depth.log`. Load started at 2.00 with MemAvailable 29043284 kB and reached 3.83 during the batch. No competing jobs were detected. The batch meets the starting-load rule.

| Pair | Base ms/pass | Candidate ms/pass |
|---:|---:|---:|
| 1 | 18.494 | 18.137 |
| 2 | 18.417 | 18.139 |
| 3 | 18.407 | 18.093 |
| 4 | 18.336 | 18.145 |
| 5 | 18.366 | 18.069 |
| 6 | 18.307 | 18.042 |

Mean saving 0.28366666666666634 ms per verification pass. Paired 95% t interval [0.22533398100073765, 0.34199935233259504] ms saved. Paired bootstrap interval [0.24149999999999908, 0.32133333333333286] ms saved.

## Logit parity

In a single loaded IQ4_XS engine, replay a window with one kernel, roll back and replay with the other, alternating which goes first. Compare all argmax IDs and every byte of the logits. The fixed inputs repeat the tokenized chat, code or math prompt to the requested depth and supply 108 continuation tokens. Each test covers 12 repetitions of window sizes 2, 3 and 4.

All 1944 rows matched across the three prompts, three depths (64, 4096 and 32768) and two grid sizes. The default 60 workgroups exercise four- and five-tile batches. With 40 workgroups each group must reuse the scratch buffer for another batch of one or two tiles. See `exact.log` and `exact40.log`. The plain one-token kernels used by the earlier KL and needle runs are unchanged. Those measurements were not repeated.

## Short-prompt decode on the final build

The replay used one IQ4_XS engine with Q4_K MTP, 32768 draft rows, int8 KV, 131344 context capacity, a seeded expert cache, the server's non-cooperative launch mode, fixed k=3 and seed 9300. Temperature 1, top-k 20, top-p 0.95, no penalties. It loaded both code objects. `final/run.log` records both overrides. Each prompt had one warm-up pair and 12 alternating timed pairs. All 72 timed responses matched the reference token for token. The number of rounds stayed at 34 for chat, 29 for code and 28 for math.

| Prompt | Base tok/s | New tok/s | Faster pairs |
|---|---:|---:|---:|
| chat_1 | 142.6500537040624 | 145.05206730133816 | 12/12 |
| code_1 | 160.6464116701519 | 163.44535865569466 | 12/12 |
| math_1 | 170.7315451614527 | 173.74197856895782 | 12/12 |
| Pooled | 157.13254749794615 | 159.84663055975471 | 36/36 |

Each response has 95 tokens after the first. Divide the total post-first token count by total engine decode seconds in each arm. The arithmetic mean time fell from 0.6045851194593642 to 0.5943196904891067 seconds per response. At each of the 12 pair indices, average the three prompt differences before computing the 95% t interval. No outliers excluded.

| Measurement per response | Mean B − A | 95% t interval |
|---|---:|---|
| Decode seconds | -0.010265428970257454 | [-0.010659273466760313, -0.009871584473754596] |
| Verification ms | -10.307968199253082 | [-10.537347003629735, -10.07858939487643] |
| Draft ms | +0.042046023739708796 | [-0.1568534287307316, 0.24094547621014917] |

Start load 2.25, peak 2.69, MemAvailable 29224076 kB. No competing jobs observed. See `final/observations` and `final/summary`. This measures sampled engine decode at fixed k. HTTP throughput, adaptive draft selection and long-context generation speed were not measured.

## Reproduction

Save the baseline `build_release/hip/decode_window_spec.co` from d4f370c as an absolute path in `BASE`. Save the new code object as `NEW`. With model servers stopped, from the project root on the new unmodified release build, run the depth benchmark with both `MAAVO_NO_SPEC_KERNELS` and `MAAVO_NO_NS_KERNELS` unset.

```bash
nice -n 19 ionice -c 3 scripts/gpu_run.sh python3 -B scripts/bench/ab.py \
    --bin build_release/maavo-long --rounds 6 --runs 2 --n 192 --warm 32 --ns 4 --lens 4096 \
    --log-dir bench/results/m7.19/recheck --out bench/results/m7.19/recheck.json \
    "A=default+MAAVO_CODE_decode_window_spec=$BASE" B=default
```

For the in-process replay only, apply `git apply docs/reports/task_m7.19_replay.patch` in an isolated copy of the revision and build the optional GPU release target `maavo-mtp-readback`. Use the M9.16 models, draft vocabulary and cache profile. Set both overrides explicitly to distinct files. The patch is a single-threaded experiment. It selects a loaded module immediately before launch and leaves occupancy validation on the baseline, so use it only for these checked variants.

```bash
unset MAAVO_NO_SPEC_KERNELS MAAVO_NO_NS_KERNELS TEST_WGS CHECK_LOGITS PLAIN_LAUNCH
export MAAVO_CODE_decode_window_spec="$BASE" MAAVO_CODE_window_trial="$NEW"
export MAAVO_BENCH_SAMPLE=1 DRAFTS=3 PAIRS=12
PLAIN_LAUNCH=1 nice -n 19 ionice -c 3 scripts/gpu_run.sh build_release/maavo-mtp-readback "$MODEL" "$MTP"
CHECK_LOGITS=1 nice -n 19 ionice -c 3 scripts/gpu_run.sh build_release/maavo-mtp-readback "$MODEL" "$MTP"
TEST_WGS=40 CHECK_LOGITS=1 nice -n 19 ionice -c 3 scripts/gpu_run.sh build_release/maavo-mtp-readback "$MODEL" "$MTP"
```

The pair fields are task, index (−1 is warm-up), arm (0 baseline, 1 candidate), length, rounds, decode seconds, draft ms and verification ms.

## Regression tests

The final release build passed all 20 CTest entries under three GPU lock holds (1–12, 13–18, 19–20). On IQ2_XXS, window sizes 2, 3 and 4 each matched 24/24 sequential logit rows bit for bit. Rollback, long-context top-k, speculative exactness with reduced and full heads, cache, scheduler and sampling distribution tests passed. Optional DMA staging and prefill performance probes were disabled. See `ctest1.log`, `ctest2.log` and `ctest3.log`. The build still reports HIP unroll and occupancy warnings.
